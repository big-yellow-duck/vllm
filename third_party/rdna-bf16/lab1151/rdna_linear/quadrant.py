"""Stream halves of each WMMA operand into four independent accumulators.

The next K16 B0 may reuse its registers after both left halves have consumed
B0. The A halves and B1 can then roll forward individually. All inputs remain
ordinary row-major BF16, with no persistent weight repacking or split-K work.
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
class QuadrantConfig:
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


@flyc.kernel
def _quadrant(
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
    GUARD: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    k = fx.get_scalar(a.shape[1])
    n = fx.get_scalar(b.shape[0])
    gid = fx.block_idx.x
    lane = fx.thread_idx.x
    THREADS = WM * WN * 32
    HM = BM // 2
    HN = BN // 2
    if fx.const_expr(GM > 0):
        panel = gid // (GM * fx.ceildiv(n, BN))
        row = panel * GM + gid % GM
        col = (gid // GM) % fx.ceildiv(n, BN)
    else:
        panel = gid // (-GM * (m // BM))
        col = panel * (-GM) + gid % (-GM)
        row = (gid // (-GM)) % (m // BM)
    ga = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (BM, BK))
    gb = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (BN, BK))
    gc = fx.flat_divide(fx.rocdl.make_buffer_tensor(c, max_size=False), (HM, HN))

    @fx.struct
    class Shared:
        lhs: fx.Array[fx.BFloat16, BUF * BM * BK, 16]
        rhs: fx.Array[fx.BFloat16, BUF * BN * BK, 16]

    lds = fx.SharedAllocator().allocate(Shared).peek()
    sa = lds.lhs.view(_shared_layout(BM, BK, BK, -1, BUF))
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

    def prefetch(step, mask):
        if fx.const_expr(ROT):
            step = (step + gid * ROT) % SPAN
        if fx.const_expr(mask & 2):
            fx.copy(load_b, cb.partition_S(fx.slice(gb, (None, None, col, step))), bd)
        if fx.const_expr(mask & 1):
            fx.copy(load_a, ca.partition_S(fx.slice(ga, (None, None, row, step))), ad)

    def publish(bank):
        fx.copy(copy, af, lds_dest(sa, bank))
        fx.copy(copy, bf, lds_dest(sb, bank))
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

    prefetch(0, 3)
    publish(0)
    if fx.const_expr(BUF == 1):
        for step in range(k // BK - 1):
            compute(0, step, False)
            sync()
            publish(0)
        compute(0, k // BK - 1, True)
    else:
        for pair in range(k // (BK * 2) - 1):
            compute(0, pair * 2, False)
            publish(1)
            compute(1, pair * 2 + 1, False)
            publish(0)
        compute(0, k // BK - 2, False)
        publish(1)
        compute(1, k // BK - 1, True)

    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(CC), fx.BFloat16)

    def finish(acc, i, j):
        cp = fx.make_tiled_copy_C(store, mma).get_slice(lane)
        target = fx.slice(gc, (None, None, row * 2 + i, col * 2 + j))
        r = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
        for l in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
            r[l] = acc[l].to(fx.BFloat16)
        src = cp.retile(r)
        dst = cp.partition_D(target)
        if fx.const_expr(GUARD):
            indices = fx.make_view(
                fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, n))
            )
            tiles = fx.flat_divide(indices, (HM, HN))
            coords = cp.partition_D(
                fx.slice(tiles, (None, None, row * 2 + i, col * 2 + j))
            )
            if col < n // BN:
                fx.copy(store, src, dst)
            else:
                values = fx.size(coords.shape[0]).to_py_value()
                rows = fx.size(coords.shape[1]).to_py_value()
                cols = fx.size(coords.shape[2]).to_py_value()
                pred = fx.make_rmem_tensor(
                    fx.make_layout(
                        ((1, values), rows, cols), ((0, 1), values, values * rows)
                    ),
                    fx.Boolean,
                )
                for z in fx.range_constexpr(cols):
                    for y in fx.range_constexpr(rows):
                        for x in fx.range_constexpr(values):
                            pred[(x, y, z)] = fx.get_scalar(coords[(x, y, z)][1]) < n
                fx.copy(store, src, dst, pred=pred)
        else:
            fx.copy(store, src, dst)

    finish(c00, 0, 0)
    finish(c10, 1, 0)
    finish(c11, 1, 1)
    finish(c01, 0, 1)


@flyc.jit
def _launch_quadrant(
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
    GUARD: fx.Constexpr,
    stream: fx.Stream,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.get_scalar(b.shape[0])
    _quadrant(
        a, b, c, BM, BN, BK, WM, WN, BUF, GM, BC, AC, CC, ROT, SPAN, ORDER, LATE, GUARD
    ).launch(
        grid=(m // BM * fx.ceildiv(n, BN), 1, 1),
        block=(32 * WM * WN, 1, 1),
        stream=stream,
    )


def matmul_quadrant(a, b, config: QuadrantConfig):
    m, n, k = projection_shape(a, b)
    bm, bn, bk = config.group_tile_m, config.group_tile_n, config.stage_k
    wm, wn = config.waves_m, config.waves_n
    if (
        bm not in (64, 128, 256)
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
        or m % bm
        or n % 8
        or k % (config.stages * bk)
        or (bm + bn) * bk * config.stages > 32768
        or bm % (wm * wn * 256 // bk)
        or bn % (wm * wn * 256 // bk)
        or config.schedule not in range(5)
        or config.prefetch not in range(3)
        or config.specialize not in (0, 1, 2)
        or config.rotate not in range(9)
        or config.left_cache_modifier not in range(7)
        or config.right_cache_modifier not in range(7)
        or config.store_cache not in (0, 1, 3, 6)
    ):
        raise ValueError("Invalid quadrant configuration")
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for ts in slabs(a, b, out, bm, bn):
            if len(ts[0]) % bm:
                raise ValueError("Expected whole row tiles")
            count = (
                len(ts[0]) // bm if config.group_m > 0 else (len(ts[1]) + bn - 1) // bn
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
                k // bk if config.rotate else 0,
                config.schedule,
                config.prefetch,
                int(len(ts[1]) % bn != 0),
            )
            execute(
                _launch_quadrant,
                ts,
                const,
                stream,
                min(n & -n, bn),
                bk,
                config=config if ts[2] is out else None,
                specialize=config.specialize,
            )
    return out
