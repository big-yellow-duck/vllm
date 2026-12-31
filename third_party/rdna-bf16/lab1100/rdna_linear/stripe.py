"""Striped BF16 dot products with split reduction and optional cache partitioning.

Each workgroup computes all M outputs in J adjacent columns. Each wave reduces
one K stripe. A final wave per row can drain the LDS partials concurrently.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from .dot import _dot2
from .execute import execute, projection_shape, slabs


@dataclass(frozen=True)
class StripeConfig:
    waves: int = 4
    cols: int = 2
    chains: int = 1
    cache: int = 6
    store_cache: int = 0
    hot: int = 1
    hot_cache: int = 3
    rotate: int = 0
    parallel: int = 1


@flyc.jit
def _stripe_at(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    J: fx.Constexpr,
    W: fx.Constexpr,
    D: fx.Constexpr,
    CACHE: fx.Constexpr,
    STORE: fx.Constexpr,
    HOT: fx.Constexpr,
    HC: fx.Constexpr,
    ROT: fx.Constexpr,
    PAR: fx.Constexpr,
    STEPS: fx.Constexpr,
    grid_index,
):
    lane = fx.thread_idx.x % 32
    wave = fx.thread_idx.x // 32
    col = grid_index
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (1, 8))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (1, 8))
    cv = fx.flat_divide(fx.rocdl.make_buffer_tensor(c, max_size=False), (1, J))
    a_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    b_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    cached = fx.make_copy_atom(fx.rocdl.BufferCopy128b(HC), fx.BFloat16)
    af = fx.make_rmem_tensor(8, fx.BFloat16)
    bf = fx.make_rmem_tensor(8, fx.BFloat16)
    bp = fx.make_rmem_tensor(J * 4, fx.Uint32)
    acc = fx.make_rmem_tensor(M * J * D, fx.Float32)
    acc.fill(0)

    for step in fx.range_constexpr(STEPS):
        if fx.const_expr(ROT):
            kk = ((step * W + wave + col * ROT) % (W * STEPS)) * 32 + lane
        else:
            kk = (step * W + wave) * 32 + lane
        for j in fx.range_constexpr(J):
            pos = fx.slice(bv, (0, None, col * J + j, kk))
            if fx.const_expr(HOT < 0):
                # Branch uniform within the complete workgroup.
                if col % (-HOT) == 0:
                    fx.copy(cached, pos, bf)
                else:
                    fx.copy(b_copy, pos, bf)
            elif fx.const_expr(step * J + j < HOT):
                fx.copy(cached, pos, bf)
            else:
                fx.copy(b_copy, pos, bf)
            words = bf.load().bitcast(fx.Uint32)
            for p in fx.range_constexpr(4):
                bp[j * 4 + p] = words[p]
        for i in fx.range_constexpr(M):
            fx.copy(a_copy, fx.slice(av, (0, None, i, kk)), af)
            ap = af.load().bitcast(fx.Uint32)
            for j in fx.range_constexpr(J):
                for p in fx.range_constexpr(4):
                    idx = (i * J + j) * D + p % D
                    acc[idx] = _dot2(ap[p], bp[j * 4 + p], acc[idx])
    WIDTH = 32 // W

    @fx.struct
    class Shared:
        partial: fx.Array[fx.Float32, 32 * M * J, 16]

    lds = fx.SharedAllocator().allocate(Shared).peek()
    tile = lds.partial.view(fx.make_layout((32, J, M), (1, 32, 32 * J)))
    for i in fx.range_constexpr(M):
        for j in fx.range_constexpr(J):
            idx = (i * J + j) * D
            val = acc[idx]
            for p in fx.range_constexpr(D - 1):
                val = val + acc[idx + p + 1]
            for bit in fx.range_constexpr(W.bit_length() - 1):
                val = val + fx.Float32(fx.gpu.shuffle_xor(val, 16 >> bit, 32))
            if lane < WIDTH:
                tile[(wave * WIDTH + lane, j, i)] = val
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    result = fx.make_rmem_tensor(J, fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * J, STORE), fx.BFloat16)

    def emit(row):
        for j in fx.range_constexpr(J):
            val = tile[(lane, j, row)]
            for bit in fx.range_constexpr(5):
                val = val + fx.Float32(fx.gpu.shuffle_xor(val, 1 << bit, 32))
            result[j] = val.to(fx.BFloat16)
        if lane == 0:
            fx.copy(store, result, fx.slice(cv, (0, None, row, col)))

    if fx.const_expr(PAR):
        for step in fx.range_constexpr((M + W - 1) // W):
            if fx.const_expr((step + 1) * W <= M):
                emit(wave + step * W)
            else:
                if wave < M - step * W:
                    emit(wave + step * W)
    else:
        if wave == 0:
            for i in fx.range_constexpr(M):
                emit(i)


@flyc.kernel
def _stripe(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    J: fx.Constexpr,
    W: fx.Constexpr,
    D: fx.Constexpr,
    CACHE: fx.Constexpr,
    STORE: fx.Constexpr,
    HOT: fx.Constexpr,
    HC: fx.Constexpr,
    ROT: fx.Constexpr,
    PAR: fx.Constexpr,
    STEPS: fx.Constexpr,
):
    _stripe_at(
        a, b, c, M, J, W, D, CACHE, STORE, HOT, HC, ROT, PAR, STEPS, fx.block_idx.x
    )


@flyc.jit
def _launch_stripe(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    J: fx.Constexpr,
    W: fx.Constexpr,
    D: fx.Constexpr,
    CACHE: fx.Constexpr,
    STORE: fx.Constexpr,
    HOT: fx.Constexpr,
    HC: fx.Constexpr,
    ROT: fx.Constexpr,
    PAR: fx.Constexpr,
    STEPS: fx.Constexpr,
    stream: fx.Stream,
):
    n = fx.get_scalar(b.shape[0])
    _stripe(a, b, c, M, J, W, D, CACHE, STORE, HOT, HC, ROT, PAR, STEPS).launch(
        grid=(n // J, 1, 1), block=(32 * W, 1, 1), stream=stream
    )


def matmul_stripe(a, b, config: StripeConfig):
    m, n, k = projection_shape(a, b)
    w, j = config.waves, config.cols
    if (
        w not in (2, 4, 8, 16)
        or j not in (1, 2, 4, 8)
        or k % (256 * w)
        or n % j
        or not 1 <= m <= 16
        or config.chains not in (1, 2, 4)
        or config.rotate not in (0, 1, 3, 5, 7)
        or config.parallel not in (0, 1)
        or any(
            v not in range(7)
            for v in (config.cache, config.hot_cache, config.store_cache)
        )
        or config.hot not in (-8, -4, -2)
        and not 0 <= config.hot <= k * j // (256 * w)
    ):
        raise ValueError("Invalid stripe dot geometry")
    out = a.new_empty((m, n))
    constants = (
        m,
        j,
        w,
        config.chains,
        config.cache,
        config.store_cache,
        config.hot,
        config.hot_cache,
        config.rotate,
        config.parallel,
        k // (256 * w),
    )
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for ts in slabs(a, b, out, m, j):
            execute(
                _launch_stripe,
                ts,
                constants,
                stream,
                j,
                8,
                static_m=True,
                config=config if ts[2] is out else None,
            )
    return out
