"""Gfx1100 BF16 wave reductions. Split K for narrow N and tile M to expose independent work."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from .dot import _dot2
from .execute import execute, projection_shape, slabs


@dataclass(frozen=True)
class SplitDotConfig:
    rows: int = 1
    waves: int = 4
    unroll: int = 1
    cache: int = 3
    chains: int = 2
    contiguous: int = 0
    fixed_k: int = 0


@flyc.kernel
def _split_dot(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    WK: fx.Constexpr,
    U: fx.Constexpr,
    CACHE: fx.Constexpr,
    D: fx.Constexpr,
    CONTIG: fx.Constexpr,
    STEPS: fx.Constexpr,
):
    k = fx.get_scalar(a.shape[1])
    n = fx.get_scalar(b.shape[0])
    column = fx.block_idx.x % n
    row = fx.block_idx.x // n
    lane = fx.thread_idx.x % 32
    wave = fx.thread_idx.x // 32
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (1, 8))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (1, 8))
    cv = fx.flat_divide(fx.rocdl.make_buffer_tensor(c, max_size=False), (1, 1))
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    af = fx.make_rmem_tensor(8, fx.BFloat16)
    bf = fx.make_rmem_tensor(8, fx.BFloat16)
    acc = fx.make_rmem_tensor(M * D, fx.Float32)
    acc.fill(0)

    def accumulate(step):
        for u in fx.range_constexpr(U):
            if fx.const_expr(CONTIG):
                chunk = (wave * (k // (256 * WK)) + step * U + u) * 32 + lane
            else:
                chunk = ((step * U + u) * WK + wave) * 32 + lane
            fx.copy(load_b, fx.slice(bv, (0, None, column, chunk)), bf)
            bp = bf.load().bitcast(fx.Uint32)
            for i in fx.range_constexpr(M):
                fx.copy(load_a, fx.slice(av, (0, None, row * M + i, chunk)), af)
                ap = af.load().bitcast(fx.Uint32)
                for p in fx.range_constexpr(4):
                    pos = i * D + p % D
                    acc[pos] = _dot2(ap[p], bp[p], acc[pos])

    if fx.const_expr(STEPS > 0):
        for step in fx.range_constexpr(STEPS):
            accumulate(step)
    else:
        for step in range(k // (256 * WK * U)):
            accumulate(step)
    for i in fx.range_constexpr(M):
        for d in fx.range_constexpr(D - 1):
            acc[i * D] = acc[i * D] + acc[i * D + d + 1]

    @fx.struct
    class Shared:
        partial: fx.Array[fx.Float32, WK * M * 32, 16]

    if fx.const_expr(WK > 1):
        lds = fx.SharedAllocator().allocate(Shared).peek()
        tile = lds.partial.view(fx.make_layout((32, M, WK), (1, 32, 32 * M)))
        for i in fx.range_constexpr(M):
            tile[(lane, i, wave)] = acc[i * D]
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
    if wave == 0:
        result = fx.make_rmem_tensor(1, fx.BFloat16)
        store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), fx.BFloat16)
        for i in fx.range_constexpr(M):
            val = acc[i * D]
            if fx.const_expr(WK > 1):
                for j in fx.range_constexpr(WK - 1):
                    val = val + tile[(lane, i, j + 1)]
            for bit in fx.range_constexpr(5):
                val = val + fx.Float32(fx.gpu.shuffle_xor(val, 1 << bit, 32))
            if lane == 0:
                result[0] = val.to(fx.BFloat16)
                fx.copy(store, result, fx.slice(cv, (None, 0, row * M + i, column)))


@flyc.jit
def _launch_split_dot(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    WK: fx.Constexpr,
    U: fx.Constexpr,
    CACHE: fx.Constexpr,
    D: fx.Constexpr,
    CONTIG: fx.Constexpr,
    STEPS: fx.Constexpr,
    stream: fx.Stream,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.get_scalar(b.shape[0])
    _split_dot(a, b, c, M, WK, U, CACHE, D, CONTIG, STEPS).launch(
        grid=((m // M) * n, 1, 1), block=(WK * 32, 1, 1), stream=stream
    )


def matmul_split_dot(a, b, config: SplitDotConfig):
    m, n, k = projection_shape(a, b)
    bm, w, u = config.rows, config.waves, config.unroll
    if (
        bm not in (1, 2, 3, 4, 5, 6, 7, 8)
        or m % bm
        or w not in (1, 2, 3, 4, 6, 8, 9, 12, 16, 18)
        or u not in (1, 2, 3, 4, 6, 8, 9)
        or k % (256 * w * u)
        or config.cache not in range(7)
        or config.chains not in (1, 2, 4)
        or config.contiguous not in (0, 1)
        or config.fixed_k not in (0, 1)
    ):
        raise ValueError("Invalid split dot geometry")
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    steps = k // (256 * w * u) if config.fixed_k else 0
    const = (bm, w, u, config.cache, config.chains, config.contiguous, steps)
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for ts in slabs(a, b, out, bm, 1):
            execute(
                _launch_split_dot,
                ts,
                const,
                stream,
                1,
                8,
                config=config if ts[2] is out else None,
            )
    return out
