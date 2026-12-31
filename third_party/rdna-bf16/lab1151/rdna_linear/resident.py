"""One wave retains a slice of the activation in registers across output groups.

Intended for memory-bound M=1..3 projections. The cross-wave K offset
distributes reads for power-of-two row pitches. No permanent weight packing.
"""

from dataclasses import dataclass
import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from .execute import projection_shape, execute, slabs
from .dot import _dot2


@dataclass(frozen=True)
class ResidentConfig:
    cols: int = 1
    waves: int = 4
    groups: int = 80
    cache: int = 6
    chains: int = 2
    skew: int = 0
    store_cache: int = 0


@flyc.kernel
def _resident(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    K: fx.Constexpr,
    J: fx.Constexpr,
    W: fx.Constexpr,
    G: fx.Constexpr,
    H: fx.Constexpr,
    D: fx.Constexpr,
    S: fx.Constexpr,
    CC: fx.Constexpr,
):
    n = fx.get_scalar(b.shape[0])
    wave = fx.block_idx.x * W + fx.thread_idx.x // 32
    lane = fx.thread_idx.x % 32
    tiles = K // 256
    a_frag = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (1, 8))
    b_frag = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (1, 8))
    c_frag = fx.flat_divide(fx.rocdl.make_buffer_tensor(c, max_size=False), (1, J))
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(H), fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * J, CC), fx.BFloat16)
    a_reg = fx.make_rmem_tensor(8, fx.BFloat16)
    b_reg = fx.make_rmem_tensor(8, fx.BFloat16)
    out = fx.make_rmem_tensor(J, fx.BFloat16)
    x = fx.make_rmem_tensor(M * tiles * 4, fx.Uint32)
    acc = fx.make_rmem_tensor(M * J * D, fx.Float32)

    def kvec(t):
        if fx.const_expr(S):
            return ((t + wave * S) % tiles) * 32 + lane
        else:
            return t * 32 + lane

    for t in fx.range_constexpr(tiles):
        for i in fx.range_constexpr(M):
            fx.copy(load_a, fx.slice(a_frag, (0, None, i, kvec(t))), a_reg)
            v = a_reg.load().bitcast(fx.Uint32)
            for p in fx.range_constexpr(4):
                x[(t * M + i) * 4 + p] = v[p]
    # Every lane in a wave executes the same number of iterations.
    for step in range((n // J + W * G - 1 - wave) // (W * G)):
        group = wave + step * (W * G)
        acc.fill(0)
        for t in fx.range_constexpr(tiles):
            for j in fx.range_constexpr(J):
                fx.copy(
                    load_b, fx.slice(b_frag, (0, None, group * J + j, kvec(t))), b_reg
                )
                v = b_reg.load().bitcast(fx.Uint32)
                for i in fx.range_constexpr(M):
                    for p in fx.range_constexpr(4):
                        q = (i * J + j) * D + (4 * t + p) % D
                        acc[q] = _dot2(x[(t * M + i) * 4 + p], v[p], acc[q])
        for i in fx.range_constexpr(M):
            for j in fx.range_constexpr(J):
                pos = (i * J + j) * D
                total = acc[pos]
                for p in fx.range_constexpr(D - 1):
                    total = total + acc[pos + p + 1]
                for bit in fx.range_constexpr(5):
                    total = total + fx.Float32(fx.gpu.shuffle_xor(total, 1 << bit, 32))
                out[j] = total.to(fx.BFloat16)
            if lane == 0:
                fx.copy(store, out, fx.slice(c_frag, (0, None, i, group)))


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    K: fx.Constexpr,
    J: fx.Constexpr,
    W: fx.Constexpr,
    G: fx.Constexpr,
    H: fx.Constexpr,
    D: fx.Constexpr,
    S: fx.Constexpr,
    CC: fx.Constexpr,
    stream: fx.Stream,
):
    _resident(a, b, c, M, K, J, W, G, H, D, S, CC).launch(
        grid=(G, 1, 1), block=(32 * W, 1, 1), stream=stream
    )


def matmul_resident(a, b, config: ResidentConfig):
    m, n, k = projection_shape(a, b)
    j, w, g, h, d, s, cc = (
        config.cols,
        config.waves,
        config.groups,
        config.cache,
        config.chains,
        config.skew,
        config.store_cache,
    )
    if (
        j not in (1, 2, 4)
        or w not in (1, 2, 4, 8, 16)
        or g not in range(1, 4097)
        or h not in range(7)
        or d not in (1, 2, 4, 8)
        or s not in range(8)
        or cc not in range(7)
        or k % 256
        or n % j
        or k * m > 8192
        or m > 4
    ):
        raise ValueError("Unsupported resident projection")
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for tensors in slabs(a, b, out, m, j):
            execute(
                _launch,
                tensors,
                (m, k, j, w, g, h, d, s, cc),
                stream,
                j,
                8,
                static_m=True,
                config=config if tensors[2] is out else None,
            )
    return out
