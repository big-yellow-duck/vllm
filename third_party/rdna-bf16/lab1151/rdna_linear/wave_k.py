"""Wave-local staging for compact heads and other long K projections.

Each wave owns its own pair of tiles in shared memory. Read whole K strips
with coalesced vector loads, then feed 16-deep fragments to the WMMA atom.
The only inter-wave barrier is the optional reduction of the FP32 partials.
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
class WaveK:
    tile_m: int = 16
    tile_n: int = 32
    stage_k: int = 64
    waves_k: int = 2
    cache: int = 6
    store_cache: int = 3
    contiguous: int = 0
    rotate: int = 1
    schedule: int = 0
    swizzle: int = 1
    direct_a: int = 0
    cache_a: int = 0
    unroll: int = 0
    distributed: int = 0


@flyc.kernel
def _wave_k(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    WK: fx.Constexpr,
    CACHE: fx.Constexpr,
    CC: fx.Constexpr,
    CONT: fx.Constexpr,
    ROT: fx.Constexpr,
    ORDER: fx.Constexpr,
    SW: fx.Constexpr,
    DA: fx.Constexpr,
    AC: fx.Constexpr,
    UNROLL: fx.Constexpr,
    COUNT_K: fx.Constexpr,
    DISTRIBUTED: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    gid = fx.block_idx.x
    lane = fx.thread_idx.x % 32
    part = fx.thread_idx.x // 32
    row = gid % fx.ceildiv(m, BM)
    block = gid // fx.ceildiv(m, BM)
    ga = fx.rocdl.make_buffer_tensor(a, max_size=False)
    gb = fx.rocdl.make_buffer_tensor(b, max_size=False)
    gc = fx.rocdl.make_buffer_tensor(c, max_size=False)
    ta = fx.flat_divide(ga, (BM, BK))
    tb = fx.flat_divide(gb, (BN, BK))
    ct = fx.slice(fx.flat_divide(gc, (BM, BN)), (None, None, row, block))

    A_SPACE = 8 if DA else BM * BK * WK
    C_SPACE = BM * BN * WK if WK > 1 else 4

    @fx.struct
    class Shared:
        left: fx.Array[fx.BFloat16, A_SPACE, 16]
        right: fx.Array[fx.BFloat16, BN * BK * WK, 16]
        output: fx.Array[fx.Float32, C_SPACE, 16]

    s = fx.SharedAllocator().allocate(Shared).peek()
    if fx.const_expr(DA):
        sa = fx.slice(ta, (None, None, row, 0))
        atiles = fx.flat_divide(ga, (BM, 16))
    else:
        sa = fx.slice(
            s.left.view(_shared_layout(BM, BK, BK, -SW, WK)), (part, None, None)
        )
    sb = fx.slice(s.right.view(_shared_layout(BN, BK, BK, -SW, WK)), (part, None, None))
    sta = fx.flat_divide(sa, (BM, 16))
    stb = fx.flat_divide(sb, (BN, 16))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 0, 0)))
    thread = mma.thr_slice(lane)
    acc = thread.make_fragment_C(ct)
    acc.fill(0)
    la = fx.make_copy_atom(fx.rocdl.BufferCopy128b(AC), fx.BFloat16)
    lb = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    lds = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    tl = fx.make_ordered_layout((256 // BK, BK // 8), (1, 0))
    vl = fx.make_ordered_layout((1, 8), (1, 0))
    tile, tv = fx.make_layout_tv(tl, vl)
    al = fx.make_tiled_copy(la, tv, tile).get_slice(lane)
    bl = fx.make_tiled_copy(lb, tv, tile).get_slice(lane)
    wr = fx.make_tiled_copy(lds, tv, tile).get_slice(lane)
    aw = wr.partition_D(sa)
    bw = wr.partition_D(sb)
    pa = fx.make_fragment_like(aw)
    pb = fx.make_fragment_like(bw)
    read_a = la if DA else lds
    ar = fx.make_tiled_copy_A(read_a, mma).get_slice(lane)
    br = fx.make_tiled_copy_B(lds, mma).get_slice(lane)
    af = thread.make_fragment_A(fx.slice(sta, (None, None, 0, 0)))
    bf = thread.make_fragment_B(fx.slice(stb, (None, None, 0, 0)))
    ad = ar.retile(af)
    bd = br.retile(bf)

    def index(step):
        if fx.const_expr(CONT):
            q = step + part * (COUNT_K // WK)
        else:
            q = step * WK + part
        if fx.const_expr(ROT):
            q = (q + gid * ROT) % COUNT_K
        return q

    def fetch(step):
        q = index(step)
        fx.copy(lb, bl.partition_S(fx.slice(tb, (None, None, block, q))), bl.retile(pb))
        if fx.const_expr(not DA):
            fx.copy(
                la, al.partition_S(fx.slice(ta, (None, None, row, q))), al.retile(pa)
            )

    def publish():
        fx.copy(lds, pb, bw)
        if fx.const_expr(not DA):
            fx.copy(lds, pa, aw)

    def compute(step):
        for i in fx.range_constexpr(BK // 16):
            if fx.const_expr(DA):
                tile = fx.slice(atiles, (None, None, row, index(step) * (BK // 16) + i))
            else:
                tile = fx.slice(sta, (None, None, 0, i))
            fx.copy(read_a, ar.partition_S(tile), ad)
            fx.copy(lds, br.partition_S(fx.slice(stb, (None, None, 0, i))), bd)
            fx.gemm(atom, acc, af, bf, acc)
            if fx.const_expr(ORDER == 2 and i % 2 == 1):
                fx.rocdl.sched_barrier(0)

    def body(step):
        fetch(step + 1)
        if fx.const_expr(ORDER == 1):
            fx.rocdl.sched_barrier(0)
        compute(step)
        publish()

    fetch(0)
    publish()
    if fx.const_expr(UNROLL):
        for step in fx.range_constexpr(COUNT_K // WK - 1):
            body(step)
    else:
        for step in range(COUNT_K // WK - 1):
            body(step)
    compute(COUNT_K // WK - 1)

    if fx.const_expr(WK == 1):
        out = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
        for j in fx.range_constexpr(BM * BN // 32):
            out[j] = acc[j].to(fx.BFloat16)
        store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(CC), fx.BFloat16)
        f = fx.make_tiled_copy_C(store, mma).get_slice(lane)
        fx.copy(store, f.retile(out), f.partition_D(ct))
    elif fx.const_expr(DISTRIBUTED):
        # Use all K waves to reduce the final output. With two 16x16
        # fragments and eight K waves this assigns two values per lane.
        TM = BM // 16
        TN = BN // 16
        E = BM * BN // (32 * WK)
        PIECES = 8 // E
        scratch = s.output.view(
            fx.make_layout((E, 32, WK, WK), (1, E, E * 32, BM * BN))
        )
        values = fx.make_rmem_tensor(E, fx.Float32)
        if fx.const_expr(E == 1):
            move = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        elif fx.const_expr(E == 2):
            move = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float32)
        else:
            move = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        for j in fx.range_constexpr(TN):
            for i in fx.range_constexpr(TM):
                for h in fx.range_constexpr(PIECES):
                    for p in fx.range_constexpr(E):
                        values[p] = acc[(h * E + p, i, j)]
                    piece = (j * TM + i) * PIECES + h
                    fx.copy(move, values, fx.slice(scratch, (None, lane, piece, part)))
        sync = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=sync, scope=gpu.BarrierScope.Workgroup)
        reduced = fx.make_rmem_tensor(E, fx.Float32)
        reduced.fill(0)
        for w in fx.range_constexpr(WK):
            fx.copy(move, fx.slice(scratch, (None, lane, part, w)), values)
            for p in fx.range_constexpr(E):
                reduced[p] = reduced[p] + values[p]
        # RDNA3 C fragments alternate even and odd output rows between
        # half-waves. Siblings in a half-wave own adjacent columns.
        result = fx.make_rmem_tensor(1, fx.BFloat16)
        half = fx.make_copy_atom(fx.rocdl.BufferCopy16b(CC), fx.BFloat16)
        vout = fx.flat_divide(gc, (1, 1))
        tile_id = part // PIECES
        r0 = row * BM + (tile_id % TM) * 16 + (part % PIECES) * 2 * E + lane // 16
        j0 = block * BN + (tile_id // TM) * 16 + lane % 16
        for i in fx.range_constexpr(E):
            result[0] = reduced[i].to(fx.BFloat16)
            fx.copy(half, result, fx.slice(vout, (0, None, r0 + 2 * i, j0)))
    else:
        tm = BM // 16
        tn = BN // 16
        tiles = tm * tn
        st = s.output.view(fx.make_layout((4, 32, 2 * tiles, WK), (1, 4, 128, BM * BN)))
        tmp = fx.make_rmem_tensor(4, fx.Float32)
        copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        for j in fx.range_constexpr(tn):
            for i in fx.range_constexpr(tm):
                for h in fx.range_constexpr(2):
                    for p in fx.range_constexpr(4):
                        tmp[p] = acc[(h * 4 + p, i, j)]
                    offset = 2 * (j * tm + i) + h
                    fx.copy(copy, tmp, fx.slice(st, (None, lane, offset, part)))
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
        mini = fx.flat_divide(gc, (16, 16))
        store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(CC), fx.BFloat16)
        cp = fx.make_tiled_copy_C(store, mma).get_slice(lane)

        def reduce_parts():
            for t in fx.range_constexpr(max(1, tiles // WK)):
                index = part + t * WK
                dst = fx.slice(
                    mini, (None, None, row * tm + index % tm, block * tn + index // tm)
                )
                y = thread.make_fragment_C(dst)
                y.fill(0)
                for wave in fx.range_constexpr(WK):
                    for h in fx.range_constexpr(2):
                        fx.copy(
                            copy, fx.slice(st, (None, lane, index * 2 + h, wave)), tmp
                        )
                        for p in fx.range_constexpr(4):
                            q = h * 4 + p
                            y[q] = y[q] + tmp[p]
                partial = fx.make_rmem_tensor(y.layout, fx.BFloat16)
                for j in fx.range_constexpr(8):
                    partial[j] = y[j].to(fx.BFloat16)
                fx.copy(store, cp.retile(partial), cp.partition_D(dst))

        if part < tiles:
            reduce_parts()


@flyc.jit
def _launch_wave_k(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    WK: fx.Constexpr,
    CACHE: fx.Constexpr,
    CC: fx.Constexpr,
    CONT: fx.Constexpr,
    ROT: fx.Constexpr,
    ORDER: fx.Constexpr,
    SW: fx.Constexpr,
    DA: fx.Constexpr,
    AC: fx.Constexpr,
    UNROLL: fx.Constexpr,
    COUNT_K: fx.Constexpr,
    DISTRIBUTED: fx.Constexpr,
    stream: fx.Stream,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.get_scalar(b.shape[0])
    _wave_k(
        a,
        b,
        c,
        BM,
        BN,
        BK,
        WK,
        CACHE,
        CC,
        CONT,
        ROT,
        ORDER,
        SW,
        DA,
        AC,
        UNROLL,
        COUNT_K,
        DISTRIBUTED,
    ).launch(
        grid=(fx.ceildiv(m, BM) * (n // BN), 1, 1), block=(32 * WK, 1, 1), stream=stream
    )


def parameters(n, k, c):
    bm, bn, bk, w = c.tile_m, c.tile_n, c.stage_k, c.waves_k
    lds = (
        (16 if c.direct_a else 2 * w * bm * bk)
        + 2 * w * bn * bk
        + (4 * bm * bn * w if w > 1 else 16)
    )
    if (
        bm not in (16, 32, 64)
        or bn not in (16, 32, 64, 128)
        or bk not in (32, 64, 128, 256)
        or w not in (1, 2, 4, 8)
        or n % bn
        or k % (bk * w)
        or lds > 65536
        or bm * bn > 4096
        or c.cache not in range(7)
        or c.cache_a not in range(7)
        or c.direct_a not in (0, 1)
        or c.unroll not in (0, 1)
        or c.distributed not in (0, 1)
        or (c.distributed and bm * bn // (32 * w) not in (1, 2, 4))
        or c.store_cache not in range(7)
        or c.contiguous not in (0, 1)
        or c.rotate not in range(9)
        or c.schedule not in range(3)
        or c.swizzle not in (0, 1)
    ):
        raise ValueError("Invalid wave-local K schedule")
    return (
        bm,
        bn,
        bk,
        w,
        c.cache,
        c.store_cache,
        c.contiguous,
        c.rotate,
        c.schedule,
        c.swizzle,
        c.direct_a,
        c.cache_a,
        c.unroll,
        k // bk,
        c.distributed,
    )


def matmul_wave_k(a, b, config: WaveK):
    m, n, k = projection_shape(a, b)
    args = parameters(n, k, config)
    bm, bn, bk = args[:3]
    if config.distributed and m % bm:
        raise ValueError("Distributed stores require complete rows")
    out = a.new_empty((m, n))
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for tensors in slabs(a, b, out, bm, bn):
            execute(
                _launch_wave_k,
                tensors,
                args,
                stream,
                bn,
                bk,
                config=config if tensors[2] is out else None,
                specialize=1,
            )
    return out
