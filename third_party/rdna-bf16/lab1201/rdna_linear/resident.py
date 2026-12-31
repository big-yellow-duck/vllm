"""Hold one or two hidden rows in registers across several groups of outputs."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .dot import _dot2
from .execute import execute, projection_shape, slabs


@dataclass(frozen=True)
class Resident:
    steps: int = 4
    waves: int = 4
    cols: int = 1
    cache: int = 1
    chains: int = 2
    interleave: int = 1


@flyc.kernel
def _register_rows(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    K: fx.Constexpr,
    STEPS: fx.Constexpr,
    WAVES: fx.Constexpr,
    COLS: fx.Constexpr,
    CACHE: fx.Constexpr,
    CHAINS: fx.Constexpr,
    STRIPED: fx.Constexpr,
):
    n = fx.get_scalar(b.shape[0])
    lane = fx.thread_idx.x % 32
    wave = fx.thread_idx.x // 32
    grid = n // (WAVES * COLS * STEPS)
    PAD = K // 256
    av = fx.rocdl.make_buffer_tensor(a, max_size=False)
    bv = fx.rocdl.make_buffer_tensor(b, max_size=False)
    cv = fx.rocdl.make_buffer_tensor(c, max_size=False)
    at = fx.flat_divide(av, (1, 8))
    bt = fx.flat_divide(bv, (1, 8))
    ct = fx.flat_divide(cv, (1, COLS))
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * COLS, 0), fx.BFloat16)
    af = fx.make_rmem_tensor(8, fx.BFloat16)
    bf = fx.make_rmem_tensor(8, fx.BFloat16)
    saved = fx.make_rmem_tensor(PAD * M * 4, fx.Uint32)
    acc = fx.make_rmem_tensor(M * COLS * CHAINS, fx.Float32)
    out = fx.make_rmem_tensor(COLS, fx.BFloat16)
    for u in fx.range_constexpr(PAD):
        for i in fx.range_constexpr(M):
            ai = fx.slice(at, (0, None, i, u * 32 + lane))
            fx.copy(load_a, ai, af)
            v = af.load().bitcast(fx.Uint32)
            for pair in fx.range_constexpr(4):
                saved[(u * M + i) * 4 + pair] = v[pair]
    # A dynamic trip count prevents the compiler from replicating the inner loop.
    for step in range(n // (grid * WAVES * COLS)):
        if fx.const_expr(STRIPED):
            group = (fx.block_idx.x + step * grid) * WAVES + wave
        else:
            group = (fx.block_idx.x * STEPS + step) * WAVES + wave
        acc.fill(0)
        for u in fx.range_constexpr(PAD):
            for j in fx.range_constexpr(COLS):
                bi = fx.slice(bt, (0, None, group * COLS + j, u * 32 + lane))
                fx.copy(load_b, bi, bf)
                v = bf.load().bitcast(fx.Uint32)
                for i in fx.range_constexpr(M):
                    for pair in fx.range_constexpr(4):
                        slot = (i * COLS + j) * CHAINS + pair % CHAINS
                        acc[slot] = _dot2(
                            saved[(u * M + i) * 4 + pair], v[pair], acc[slot]
                        )
        for i in fx.range_constexpr(M):
            for j in fx.range_constexpr(COLS):
                slot = (i * COLS + j) * CHAINS
                value = acc[slot]
                for p in fx.range_constexpr(CHAINS - 1):
                    value = value + acc[slot + p + 1]
                for bit in fx.range_constexpr(5):
                    value = value + fx.Float32(fx.gpu.shuffle_xor(value, 1 << bit, 32))
                out[j] = value.to(fx.BFloat16)
            if lane == 0:
                dst = fx.slice(ct, (0, None, i, group))
                fx.copy(store, out, dst)


@flyc.jit
def _launch_register_rows(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    K: fx.Constexpr,
    STEPS: fx.Constexpr,
    WAVES: fx.Constexpr,
    COLS: fx.Constexpr,
    CACHE: fx.Constexpr,
    CHAINS: fx.Constexpr,
    STRIPED: fx.Constexpr,
    stream: fx.Stream,
):
    n = fx.get_scalar(b.shape[0])
    _register_rows(a, b, c, M, K, STEPS, WAVES, COLS, CACHE, CHAINS, STRIPED).launch(
        grid=(n // (STEPS * WAVES * COLS), 1, 1),
        block=(WAVES * 32, 1, 1),
        stream=stream,
    )


def matmul_resident(a, b, config: Resident):
    m, n, k = projection_shape(a, b)
    steps, waves, cols = config.steps, config.waves, config.cols
    width = steps * waves * cols
    if (
        config.cache not in range(7)
        or config.interleave not in (0, 1)
        or config.chains not in (1, 2, 4)
    ):
        raise ValueError("Unsupported cache, traversal or chain count")
    if (
        waves not in (1, 2, 4, 8)
        or cols not in (1, 2, 4)
        or steps not in (1, 2, 4, 8, 16, 32, 64)
    ):
        raise ValueError("Unsupported workgroup")
    if m > 2 or k % 256 or k > 4096 or n % width:
        raise ValueError("Use short complete K vectors and N tiles")
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    args = (m, k, steps, waves, cols, config.cache, config.chains, config.interleave)
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for tensors in slabs(a, b, out, m, width):
            execute(
                _launch_register_rows,
                tensors,
                args,
                stream,
                width,
                256,
                static_m=True,
                config=config if tensors[2] is out else None,
            )
    return out
