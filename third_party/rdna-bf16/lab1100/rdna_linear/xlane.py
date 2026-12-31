"""Wave32 WMMA using one global read per pair of equivalent operand fragments.

A 128-bit load fetches the first eight K values in lanes 0..15 and
the last eight in lanes 16..31. Cross-lane copies restore the full 16 K
values in both half-waves, preserving the K order and row-major weights.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from .execute import execute, projection_shape


@dataclass(frozen=True)
class XLane:
    tile_m: int = 16
    tile_n: int = 32
    stage_k: int = 64
    waves: int = 2
    pack: int = 2
    move: int = 0
    cache: int = 6
    rotate: int = 0
    schedule: int = 0
    store_cache: int = 3


@flyc.kernel
def _xlane_wmma(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    W: fx.Constexpr,
    PACK: fx.Constexpr,
    MOVE: fx.Constexpr,
    CACHE: fx.Constexpr,
    ROTATE: fx.Constexpr,
    ORDER: fx.Constexpr,
    STORE: fx.Constexpr,
    ROWS: fx.Constexpr,
    COUNT: fx.Constexpr,
):
    seq = fx.block_idx.x * W + fx.thread_idx.x // 32
    lane = fx.thread_idx.x % 32
    row = seq % ROWS
    col = seq // ROWS
    ga = fx.rocdl.make_buffer_tensor(a, max_size=False)
    gb = fx.rocdl.make_buffer_tensor(b, max_size=False)
    gc = fx.rocdl.make_buffer_tensor(c, max_size=False)
    at = fx.flat_divide(ga, (BM, 16))
    bt = fx.flat_divide(gb, (BN, 16))
    ah = fx.flat_divide(ga, (1, 8))
    bh = fx.flat_divide(gb, (1, 8))
    cc = fx.slice(fx.flat_divide(gc, (BM, BN)), (None, None, row, col))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mm = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 0, 0)))
    thread = mm.thr_slice(lane)
    acc = thread.make_fragment_C(cc)
    acc.fill(0)
    af = thread.make_fragment_A(fx.slice(at, (None, None, row, 0)))
    bf = thread.make_fragment_B(fx.slice(bt, (None, None, col, 0)))
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    cp_a = fx.make_tiled_copy_A(load_a, mm).get_slice(lane)
    cp_b = fx.make_tiled_copy_B(load_b, mm).get_slice(lane)
    a_dst = cp_a.retile(af)
    b_dst = cp_b.retile(bf)

    def restore(half, dst):
        src = half.load().bitcast(fx.Int32)
        data = fx.make_rmem_tensor(8, fx.Int32)
        for j in fx.range_constexpr(4):
            raw = fx.Int32(src[j])
            v = raw.ir_value()
            if fx.const_expr(MOVE == 0):
                lo = fx.Int32(fx.rocdl.ds_swizzle(v.type, v, fx.Int32(15).ir_value()))
                hi = fx.Int32(fx.rocdl.ds_swizzle(v.type, v, fx.Int32(527).ir_value()))
            elif fx.const_expr(MOVE == 1):
                peer = fx.Int32(
                    fx.rocdl.permlanex16(
                        v.type,
                        v,
                        v,
                        fx.Int32(0x76543210).ir_value(),
                        fx.Int32(-19088744).ir_value(),
                        True,
                        False,
                    )
                )
                lo = (lane < 16).select(raw, peer)
                hi = (lane < 16).select(peer, raw)
            elif fx.const_expr(MOVE == 2):
                peer = fx.Int32(
                    fx.rocdl.ds_swizzle(v.type, v, fx.Int32(16415).ir_value())
                )
                lo = (lane < 16).select(raw, peer)
                hi = (lane < 16).select(peer, raw)
            else:
                off = lane % 16 * 4
                lo = fx.Int32(fx.rocdl.ds_bpermute(v.type, off.ir_value(), v))
                hi = fx.Int32(fx.rocdl.ds_bpermute(v.type, (off + 64).ir_value(), v))
            data[j] = lo
            data[4 + j] = hi
        dst.store(data.load().bitcast(fx.BFloat16))

    def compute(step):
        offset = step
        if fx.const_expr(ROTATE):
            offset = (step + col * ROTATE) % COUNT
        for t in fx.range_constexpr(BK // 16):
            kk = offset * (BK // 16) + t
            if fx.const_expr(PACK & 2):
                for i in fx.range_constexpr(BN // 16):
                    data = fx.make_rmem_tensor(8, fx.BFloat16)
                    pos = fx.slice(
                        bh,
                        (0, None, col * BN + 16 * i + lane % 16, kk * 2 + lane // 16),
                    )
                    fx.copy(load_b, pos, data)
                    restore(data, fx.slice(bf, (None, i, 0)))
            else:
                bv = fx.slice(bt, (None, None, col, kk))
                fx.copy(load_b, cp_b.partition_S(bv), b_dst)
            if fx.const_expr(PACK & 1):
                for i in fx.range_constexpr(BM // 16):
                    tmp = fx.make_rmem_tensor(8, fx.BFloat16)
                    pos = fx.slice(
                        ah,
                        (0, None, row * BM + 16 * i + lane % 16, kk * 2 + lane // 16),
                    )
                    fx.copy(load_a, pos, tmp)
                    restore(tmp, fx.slice(af, (None, i, 0)))
            else:
                av = fx.slice(at, (None, None, row, kk))
                fx.copy(load_a, cp_a.partition_S(av), a_dst)
            fx.gemm(atom, acc, af, bf, acc)
            if fx.const_expr(ORDER and t + 1 == BK // 32):
                fx.rocdl.sched_barrier(0)

    for step in range(COUNT):
        compute(step)
    out = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
    for i in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
        out[i] = acc[i].to(fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(STORE), fx.BFloat16)
    cp_c = fx.make_tiled_copy_C(store, mm).get_slice(lane)
    fx.copy(store, cp_c.retile(out), cp_c.partition_D(cc))


@flyc.jit
def _launch_xlane(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    W: fx.Constexpr,
    PACK: fx.Constexpr,
    MOVE: fx.Constexpr,
    CACHE: fx.Constexpr,
    ROTATE: fx.Constexpr,
    ORDER: fx.Constexpr,
    STORE: fx.Constexpr,
    ROWS: fx.Constexpr,
    COUNT: fx.Constexpr,
    COLUMNS: fx.Constexpr,
    stream: fx.Stream,
):
    _xlane_wmma(
        a, b, c, BM, BN, BK, W, PACK, MOVE, CACHE, ROTATE, ORDER, STORE, ROWS, COUNT
    ).launch(grid=(ROWS * COLUMNS // W, 1, 1), block=(W * 32, 1, 1), stream=stream)


def matmul_xlane(a, b, config: XLane):
    m, n, k = projection_shape(a, b)
    bm, bn, bk = config.tile_m, config.tile_n, config.stage_k
    w = config.waves
    if (
        bm not in (16, 32, 48, 64)
        or bn not in (16, 32, 64)
        or bk not in (16, 32, 64, 128, 256)
    ):
        raise ValueError("Invalid lane tile")
    if (
        k % bk
        or w not in (1, 2, 4, 8)
        or n % (bn * w)
        or config.pack not in range(4)
        or config.move not in range(4)
    ):
        raise ValueError("Invalid lane geometry")
    if (
        config.cache not in range(7)
        or config.rotate not in range(8)
        or config.schedule not in (0, 1)
        or config.store_cache not in (0, 3)
    ):
        raise ValueError("Invalid lane schedule")
    rows = (m + bm - 1) // bm
    if max(n * b.stride(0), rows * bm * max(n, k)) >= 2**30:
        raise ValueError("Buffer exceeds launch range")
    out = a.new_empty((m, n))
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        execute(
            _launch_xlane,
            (a, b, out),
            (
                bm,
                bn,
                bk,
                w,
                config.pack,
                config.move,
                config.cache,
                config.rotate,
                config.schedule,
                config.store_cache,
                rows,
                k // bk,
                n // bn,
            ),
            stream,
            bn,
            bk,
            specialize=2,
            config=config,
        )
    return out
