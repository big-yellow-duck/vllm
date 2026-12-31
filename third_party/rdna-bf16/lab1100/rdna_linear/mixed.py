"""Allocate a fraction of a dot's weight vectors in cache; bypass it for the rest."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .dot import _dot2
from .execute import execute, projection_shape, slabs


@dataclass(frozen=True)
class MixedConfig:
    cols: int = 2
    waves: int = 4
    unroll: int = 2
    chains: int = 1
    rotate: int = 1
    hot: int = 1
    hot_cache: int = 3


@flyc.jit
def _mixed_dot_at(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    J: fx.Constexpr,
    W: fx.Constexpr,
    U: fx.Constexpr,
    D: fx.Constexpr,
    R: fx.Constexpr,
    HOT: fx.Constexpr,
    HC: fx.Constexpr,
    SPAN: fx.Constexpr,
    grid_index,
):
    lane = fx.thread_idx.x % 32
    group = grid_index * W + fx.thread_idx.x // 32
    k = fx.get_scalar(a.shape[1])
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (1, 8))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (1, 8))
    cv = fx.flat_divide(fx.rocdl.make_buffer_tensor(c, max_size=False), (1, J))
    left = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    stream = fx.make_copy_atom(fx.rocdl.BufferCopy128b(6), fx.BFloat16)
    cached = fx.make_copy_atom(fx.rocdl.BufferCopy128b(HC), fx.BFloat16)
    af = fx.make_rmem_tensor(8, fx.BFloat16)
    bf = fx.make_rmem_tensor(8, fx.BFloat16)
    ap = fx.make_rmem_tensor(M * 4, fx.Uint32)
    acc = fx.make_rmem_tensor(M * J * D, fx.Float32)
    acc.fill(0)
    for step in range(k // (256 * U)):
        for u in fx.range_constexpr(U):
            if fx.const_expr(R):
                index = ((step * U + u + group * R) % SPAN) * 32 + lane
            else:
                index = (step * U + u) * 32 + lane
            for i in fx.range_constexpr(M):
                fx.copy(left, fx.slice(av, (0, None, i, index)), af)
                words = af.load().bitcast(fx.Uint32)
                for p in fx.range_constexpr(4):
                    ap[i * 4 + p] = words[p]
            for j in fx.range_constexpr(J):
                vec = fx.slice(bv, (0, None, group * J + j, index))
                if fx.const_expr(u * J + j < HOT):
                    fx.copy(cached, vec, bf)
                else:
                    fx.copy(stream, vec, bf)
                bp = bf.load().bitcast(fx.Uint32)
                for i in fx.range_constexpr(M):
                    for p in fx.range_constexpr(4):
                        pos = (i * J + j) * D + p % D
                        acc[pos] = _dot2(ap[i * 4 + p], bp[p], acc[pos])
    result = fx.make_rmem_tensor(J, fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * J, 0), fx.BFloat16)
    for i in fx.range_constexpr(M):
        for j in fx.range_constexpr(J):
            val = acc[(i * J + j) * D]
            for d in fx.range_constexpr(D - 1):
                val = val + acc[(i * J + j) * D + d + 1]
            for bit in fx.range_constexpr(5):
                val = val + fx.Float32(fx.gpu.shuffle_xor(val, 1 << bit, 32))
            result[j] = val.to(fx.BFloat16)
        if lane == 0:
            fx.copy(store, result, fx.slice(cv, (0, None, i, group)))


@flyc.kernel
def _mixed_dot(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    J: fx.Constexpr,
    W: fx.Constexpr,
    U: fx.Constexpr,
    D: fx.Constexpr,
    R: fx.Constexpr,
    HOT: fx.Constexpr,
    HC: fx.Constexpr,
    SPAN: fx.Constexpr,
):
    _mixed_dot_at(a, b, c, M, J, W, U, D, R, HOT, HC, SPAN, fx.block_idx.x)


@flyc.jit
def _launch_mixed(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    J: fx.Constexpr,
    W: fx.Constexpr,
    U: fx.Constexpr,
    D: fx.Constexpr,
    R: fx.Constexpr,
    HOT: fx.Constexpr,
    HC: fx.Constexpr,
    SPAN: fx.Constexpr,
    stream: fx.Stream,
):
    n = fx.get_scalar(b.shape[0])
    _mixed_dot(a, b, c, M, J, W, U, D, R, HOT, HC, SPAN).launch(
        grid=(n // (J * W), 1, 1), block=(W * 32, 1, 1), stream=stream
    )


def matmul_mixed(a, b, config: MixedConfig):
    m, n, k = projection_shape(a, b)
    j, w, u = config.cols, config.waves, config.unroll
    if (
        not 1 <= m <= 8
        or j not in (1, 2, 4, 8)
        or w not in (1, 2, 4, 8)
        or n % (j * w)
        or u not in (1, 2, 4, 8)
        or k % (256 * u)
        or config.chains not in (1, 2, 4)
        or config.rotate not in (0, 1, 3, 5, 7)
        or config.hot_cache not in range(7)
        or not 0 <= config.hot <= j * u
    ):
        raise ValueError("Invalid mixed cache dot geometry")
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    const = (
        m,
        j,
        w,
        u,
        config.chains,
        config.rotate,
        config.hot,
        config.hot_cache,
        k // 256 if config.rotate else 0,
    )
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for ts in slabs(a, b, out, m, j * w):
            execute(
                _launch_mixed,
                ts,
                const,
                stream,
                j * w,
                8,
                static_m=True,
                config=config if ts[2] is out else None,
            )
    return out
