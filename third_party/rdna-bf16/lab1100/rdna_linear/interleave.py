"""Vectorize the BF16 epilogue of a four-fragment WMMA on gfx1100.

Originally adapted from lab1151.rdna_linear.quadrant. Permute B on
the global read or on the LDS write. K16 fragment copies stay aligned
and each lane accumulates consecutive columns for packed output.
"""

from dataclasses import dataclass
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
import torch
from .execute import execute, projection_shape, slabs
from .projection import _shared_layout


@dataclass(frozen=True)
class PackedColumns:
    group_tile_m: int = 128
    group_tile_n: int = 128
    stage_k: int = 32
    waves_m: int = 2
    waves_n: int = 2
    stages: int = 1
    group_m: int = 8
    right_cache_modifier: int = 1
    left_cache_modifier: int = 0
    store_cache: int = 3
    rotate: int = 0
    schedule: int = 0
    prefetch: int = 0
    specialize: int = 1
    placement: int = 0
    width: int = 2
    padding: int = 0
    rotation_mode: int = 0
    unroll: int = 1


@flyc.kernel
def _interleave(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    BUF: fx.Constexpr,
    GM: fx.Constexpr,
    BC: fx.Constexpr,
    AC: fx.Constexpr,
    CC: fx.Constexpr,
    ROT: fx.Constexpr,
    SPAN: fx.Constexpr,
    ORDER: fx.Constexpr,
    LATE: fx.Constexpr,
    PLACEMENT: fx.Constexpr,
    WIDTH: fx.Constexpr,
    TAIL: fx.Constexpr,
    PA: fx.Constexpr,
    PB: fx.Constexpr,
    MODE: fx.Constexpr,
    UNROLL: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    k = fx.get_scalar(a.shape[1])
    n = fx.get_scalar(b.shape[0])
    gid = fx.block_idx.x
    lane = fx.thread_idx.x
    THREADS = WM * WN * 32
    HM = BM // 2
    HN = BN // 2
    VECTORS = BN // WIDTH
    # As in projection._projection_at, finite AMD buffer descriptors
    # bound the last row tile. N tails need separate per-column masking
    # because the next output row remains addressable.
    if fx.const_expr(TAIL & 2):
        ROWS = fx.ceildiv(m, BM)
    else:
        ROWS = m // BM
    if fx.const_expr(GM > 0):
        panel = gid // (GM * fx.ceildiv(n, BN))
        row = panel * GM + gid % GM
        col = (gid // GM) % fx.ceildiv(n, BN)
    else:
        panel = gid // (-GM * ROWS)
        col = panel * (-GM) + gid % (-GM)
        row = (gid // (-GM)) % ROWS
    ga = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (BM, BK))
    gb = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (BN, BK))
    gc = fx.flat_divide(fx.rocdl.make_buffer_tensor(c, max_size=False), (HM, HN))

    @fx.struct
    class Shared:
        lhs: fx.Array[fx.BFloat16, BUF * BM * PA, 16]
        rhs: fx.Array[fx.BFloat16, BUF * BN * PB, 16]

    lds = fx.SharedAllocator().allocate(Shared).peek()
    # Odd BF16x8 pitches put consecutive rows in distinct LDS banks.
    # This uses immediate offsets for K16-fragment reads. It can reduce
    # the number of co-resident blocks if LDS already constrains occupancy.
    if fx.const_expr(PA != BK):
        sa = lds.lhs.view(_shared_layout(BM, BK, PA, PA - BK, BUF))
    else:
        sa = lds.lhs.view(_shared_layout(BM, BK, BK, -1, BUF))
    if fx.const_expr(PB != BK):
        sb = lds.rhs.view(_shared_layout(BN, BK, PB, PB - BK, BUF))
    else:
        sb = lds.rhs.view(_shared_layout(BN, BK, BK, -1, BUF))
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    tl = fx.make_ordered_layout((THREADS // (BK // 8), BK // 8), (1, 0))
    vl = fx.make_ordered_layout((1, 8), (1, 0))
    t, tv = fx.make_layout_tv(tl, vl)

    def plan(op):
        return fx.make_tiled_copy(op, tv, t).get_slice(lane)

    copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(AC), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(BC), fx.BFloat16)
    ca = plan(load_a)
    cb = plan(load_b)
    wa = plan(copy)

    def lds_dest(tensor, bank):
        return wa.partition_D(fx.slice(tensor, (bank, None, None)))

    af = fx.make_fragment_like(lds_dest(sa, 0))
    bf = fx.make_fragment_like(lds_dest(sb, 0))
    ad = ca.retile(af)
    bd = cb.retile(bf)

    if fx.const_expr(PLACEMENT == 0):
        # LDS row r + j*VECTORS carries original B row WIDTH*r + j.
        perm = fx.make_layout(
            (BUF, (WIDTH, VECTORS, 1), BK), (BN * PB, (VECTORS * PB, PB, BN * PB), 1)
        )
        if fx.const_expr(PB != BK):
            store_b = lds.rhs.view(perm)
        else:
            swizzle = fx.static(
                fx.SwizzleType.get(
                    min(BK.bit_length() - 4, 3), 3, max(BK.bit_length() - 4, 3)
                )
            )
            store_b = lds.rhs.view(fx.make_composed_layout(swizzle, 0, perm))
    else:
        store_b = sb

    # On non-power-of-two K ranges, move modulo out of the hot loop.
    # Every workgroup still visits every K block exactly once.
    if fx.const_expr(ROT and MODE):
        if fx.const_expr(MODE == 1):
            begin = gid * ROT % SPAN
        elif fx.const_expr(MODE == 2):
            begin = (gid % 16 * ROT) % SPAN
        elif fx.const_expr(MODE == 3):
            begin = (gid // 8 * 3 + gid % 8 * ROT) % SPAN
        else:
            begin = (gid * ROT) % (1 << (SPAN.bit_length() - 1))

    def prefetch(step, mask):
        if fx.const_expr(ROT):
            if fx.const_expr(MODE):
                shifted = begin + step
                step = (shifted >= SPAN).select(shifted - SPAN, shifted)
            else:
                step = (step + gid * ROT) % SPAN
        if fx.const_expr(mask & 2):
            bt = fx.slice(gb, (None, None, col, step))
            if fx.const_expr(PLACEMENT == 1):
                pitch = fx.get_scalar(b.stride[0])
                perm = fx.make_layout(
                    ((VECTORS, WIDTH, 1), BK), ((pitch * WIDTH, pitch, pitch * BN), 1)
                )
                bt = fx.make_view(fx.get_iter(bt), perm)
            fx.copy(load_b, cb.partition_S(bt), bd)
        if fx.const_expr(mask & 1):
            fx.copy(load_a, ca.partition_S(fx.slice(ga, (None, None, row, step))), ad)

    def publish(bank):
        fx.copy(copy, af, lds_dest(sa, bank))
        fx.copy(copy, bf, lds_dest(store_b, bank))
        sync()

    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((WM, WN, 1), (1, WM, 0)))
    thr = mma.thr_slice(lane)
    cpa = fx.make_tiled_copy_A(copy, mma).get_slice(lane)
    cpb = fx.make_tiled_copy_B(copy, mma).get_slice(lane)

    def half(tensor, size, bank):
        return fx.flat_divide(fx.slice(tensor, (bank, None, None)), (size, 16))

    aview = fx.slice(half(sa, HM, 0), (None, None, 0, 0))
    bview = fx.slice(half(sb, HN, 0), (None, None, 0, 0))
    cview = fx.slice(gc, (None, None, 0, 0))
    a0 = thr.make_fragment_A(aview)
    a1 = thr.make_fragment_A(aview)
    b0 = thr.make_fragment_B(bview)
    b1 = thr.make_fragment_B(bview)
    c00 = thr.make_fragment_C(cview)
    c10 = thr.make_fragment_C(cview)
    c11 = thr.make_fragment_C(cview)
    c01 = thr.make_fragment_C(cview)
    c00.fill(0)
    c10.fill(0)
    c11.fill(0)
    c01.fill(0)

    def read_a(tile, j, z, reg):
        fx.copy(
            copy, cpa.partition_S(fx.slice(tile, (None, None, j, z))), cpa.retile(reg)
        )

    def read_b(tile, j, z, reg):
        fx.copy(
            copy, cpb.partition_S(fx.slice(tile, (None, None, j, z))), cpb.retile(reg)
        )

    def mul(left, right, out):
        if fx.const_expr(ORDER == 4):
            fx.gemm(
                atom,
                out,
                left,
                right,
                out,
                traversal_order=fx.GemmTraversalOrder.MNK_Serpentine,
            )
        else:
            fx.gemm(atom, out, left, right, out)
        if fx.const_expr(ORDER == 2):
            fx.rocdl.sched_barrier(0)
        if fx.const_expr(ORDER == 3):
            fx.rocdl.sched_group_barrier(256, (HM // WM + HN // WN) // 16, 0)
            fx.rocdl.sched_group_barrier(8, HM * HN // (WM * WN * 256), 0)

    def compute(bank, step, last):
        ta = half(sa, HM, bank)
        tb = half(sb, HN, bank)
        if fx.const_expr(not last and LATE == 0):
            prefetch(step + 1, 3)
        read_a(ta, 0, 0, a0)
        read_b(tb, 0, 0, b0)
        if fx.const_expr(not last and LATE != 0):
            prefetch(step + 1, 2)
        read_a(ta, 1, 0, a1)
        read_b(tb, 1, 0, b1)
        if fx.const_expr(not last and LATE == 1):
            prefetch(step + 1, 1)
        for u in fx.range_constexpr(BK // 16):
            if fx.const_expr(ORDER == 1):
                fx.rocdl.sched_barrier(0)
            if fx.const_expr(u % 2 == 0):
                mul(a0, b0, c00)
                mul(a1, b0, c10)
            else:
                mul(a1, b0, c10)
                mul(a0, b0, c00)
            if fx.const_expr(u + 1 < BK // 16):
                read_b(tb, 0, u + 1, b0)
            if fx.const_expr(not last and LATE == 2 and u == 0):
                prefetch(step + 1, 1)
            if fx.const_expr(ORDER == 1):
                fx.rocdl.sched_barrier(0)
            if fx.const_expr(u % 2 == 0):
                mul(a1, b1, c11)
                if fx.const_expr(u + 1 < BK // 16):
                    read_a(ta, 1, u + 1, a1)
                mul(a0, b1, c01)
                if fx.const_expr(u + 1 < BK // 16):
                    read_a(ta, 0, u + 1, a0)
            else:
                mul(a0, b1, c01)
                if fx.const_expr(u + 1 < BK // 16):
                    read_a(ta, 0, u + 1, a0)
                mul(a1, b1, c11)
                if fx.const_expr(u + 1 < BK // 16):
                    read_a(ta, 1, u + 1, a1)
            if fx.const_expr(u + 1 < BK // 16):
                read_b(tb, 1, u + 1, b1)

            if fx.const_expr(ORDER >= 5):
                # Balance LDS issue groups over the complete K16 step.
                # The two lane halves fetch identical 16-BF16 fragments.
                MM = BM // (16 * WM)
                NN = BN // (16 * WN)
                READS = 2 * (MM + NN)
                TOTAL = MM * NN
                PIECES = min(TOTAL, 1 << ((ORDER - 5) % 4))
                for j in fx.range_constexpr(PIECES):
                    ds = (j + 1) * READS // PIECES - j * READS // PIECES
                    ops = (j + 1) * TOTAL // PIECES - j * TOTAL // PIECES
                    if fx.const_expr(ds and ORDER <= 8):
                        fx.rocdl.sched_group_barrier(256, ds, 0)
                    fx.rocdl.sched_group_barrier(8, ops, 0)
                    if fx.const_expr(ds and ORDER >= 9):
                        fx.rocdl.sched_group_barrier(256, ds, 0)

    prefetch(0, 3)
    publish(0)
    if fx.const_expr(BUF == 1):
        if fx.const_expr(UNROLL == 1):
            for step in range(k // BK - 1):
                compute(0, step, False)
                sync()
                publish(0)
            compute(0, k // BK - 1, True)
        else:
            if fx.const_expr(SPAN != UNROLL):
                for panel in range(SPAN // UNROLL - 1):
                    for z in fx.range_constexpr(UNROLL):
                        compute(0, panel * UNROLL + z, False)
                        sync()
                        publish(0)
            for z in fx.range_constexpr(UNROLL - 1):
                compute(0, SPAN - UNROLL + z, False)
                sync()
                publish(0)
            compute(0, SPAN - 1, True)
    else:
        for pair in range(k // (BK * 2) - 1):
            compute(0, pair * 2, False)
            publish(1)
            compute(1, pair * 2 + 1, False)
            publish(0)
        compute(0, k // BK - 2, False)
        publish(1)
        compute(1, k // BK - 1, True)

    # gfx1100 distributes even and odd rows across 16-lane halves.
    row0 = row * BM + (lane // 32 % WM) * 16 + lane % 32 // 16
    vec = col * VECTORS + (lane // 32 // WM) * 16 + lane % 16
    co = fx.flat_divide(fx.rocdl.make_buffer_tensor(c, max_size=False), (1, WIDTH))
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * WIDTH, CC), fx.BFloat16)

    def finish(low, high, offset, tn, column):
        for tm in fx.range_constexpr(HM // (16 * WM)):
            for i in fx.range_constexpr(8):
                words = fx.make_rmem_tensor(WIDTH, fx.BFloat16)
                for j in fx.range_constexpr(WIDTH // 2):
                    z = tn + j * (VECTORS // (16 * WN))
                    words[j] = low[(i, tm, z)].to(fx.BFloat16)
                    words[j + WIDTH // 2] = high[(i, tm, z)].to(fx.BFloat16)
                dst = fx.slice(
                    co,
                    (0, None, row0 + offset + tm * 16 * WM + 2 * i, column),
                )
                fx.copy(store, words, dst)

    for tn in fx.range_constexpr(VECTORS // (16 * WN)):
        column = vec + tn * 16 * WN
        if fx.const_expr(TAIL & 1):
            if column < n // WIDTH:
                finish(c00, c01, 0, tn, column)
                finish(c10, c11, HM, tn, column)
        else:
            finish(c00, c01, 0, tn, column)
            finish(c10, c11, HM, tn, column)


@flyc.jit
def _launch_interleave(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    BUF: fx.Constexpr,
    GM: fx.Constexpr,
    BC: fx.Constexpr,
    AC: fx.Constexpr,
    CC: fx.Constexpr,
    ROT: fx.Constexpr,
    SPAN: fx.Constexpr,
    ORDER: fx.Constexpr,
    LATE: fx.Constexpr,
    PLACEMENT: fx.Constexpr,
    WIDTH: fx.Constexpr,
    TAIL: fx.Constexpr,
    PA: fx.Constexpr,
    PB: fx.Constexpr,
    MODE: fx.Constexpr,
    UNROLL: fx.Constexpr,
    stream: fx.Stream,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.get_scalar(b.shape[0])
    if fx.const_expr(TAIL & 2):
        rows = fx.ceildiv(m, BM)
    else:
        rows = m // BM
    _interleave(
        a,
        b,
        c,
        BM,
        BN,
        BK,
        WM,
        WN,
        BUF,
        GM,
        BC,
        AC,
        CC,
        ROT,
        SPAN,
        ORDER,
        LATE,
        PLACEMENT,
        WIDTH,
        TAIL,
        PA,
        PB,
        MODE,
        UNROLL,
    ).launch(
        grid=(rows * fx.ceildiv(n, BN), 1, 1),
        block=(32 * WM * WN, 1, 1),
        stream=stream,
    )


def matmul_interleave(a, b, config: PackedColumns):
    m, n, k = projection_shape(a, b)
    bm, bn, bk = config.group_tile_m, config.group_tile_n, config.stage_k
    wm, wn = config.waves_m, config.waves_n
    pad = 24 if config.padding & 4 else 8
    pa = bk + (pad if config.padding & 1 else 0)
    pb = bk + (pad if config.padding & 2 else 0)
    if (
        bm not in (32, 64, 128, 256)
        or bn not in (64, 128, 256)
        or bk not in (32, 64, 128)
        or wm not in (1, 2, 4)
        or wn not in (1, 2, 4)
        or not 2 <= wm * wn <= 16
        or bm % (32 * wm)
        or bn % (32 * wn)
        or bm * bn > 4096 * wm * wn
        or not config.group_m
        or config.stages not in (1, 2)
        or n % 8
        or config.width not in (2, 4, 8)
        or bn % (16 * wn * config.width)
        or config.placement not in (0, 1)
        or k % (config.stages * bk)
        or config.padding not in (0, 1, 2, 3, 5, 6, 7)
        or (bm * pa + bn * pb) * config.stages > 32768
        or bm % (wm * wn * 256 // bk)
        or bn % (wm * wn * 256 // bk)
        or config.schedule not in range(13)
        or config.prefetch not in range(3)
        or config.specialize not in (0, 1, 2)
        or config.rotate not in range(80)
        or config.rotation_mode not in range(5)
        or config.unroll not in (1, 2, 4, 8)
        or (config.unroll > 1 and config.stages != 1)
        or k % (bk * config.unroll)
        or config.left_cache_modifier not in range(7)
        or config.right_cache_modifier not in range(7)
        or config.store_cache not in (0, 1, 3, 6)
    ):
        raise ValueError("Invalid interleave configuration")
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for ts in slabs(a, b, out, bm, bn):
            count = (
                (len(ts[0]) + bm - 1) // bm
                if config.group_m > 0
                else (len(ts[1]) + bn - 1) // bn
            )
            gm = min(count, abs(config.group_m))
            while count % gm:
                gm -= 1
            const = (
                bm,
                bn,
                bk,
                wm,
                wn,
                config.stages,
                gm if config.group_m > 0 else -gm,
                config.right_cache_modifier,
                config.left_cache_modifier,
                config.store_cache,
                config.rotate,
                k // bk if config.rotate or config.unroll > 1 else 0,
                config.schedule,
                config.prefetch,
                config.placement,
                config.width,
                int(len(ts[1]) % bn != 0) + 2 * int(len(ts[0]) % bm != 0),
                pa,
                pb,
                config.rotation_mode,
                config.unroll,
            )
            execute(
                _launch_interleave,
                ts,
                const,
                stream,
                min(n & -n, bn),
                bk,
                config=config if ts[2] is out else None,
                specialize=config.specialize,
            )
    return out
