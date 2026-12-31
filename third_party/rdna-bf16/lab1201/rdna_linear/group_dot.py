"""Distribute the activation across waves, then reuse it for a stream of columns.

Each workgroup owns W wave-sized K partitions. A second, independent W-way
partition assigns a subset of the final rows to each wave. Shared scratch is
per workgroup, reused only after every wave has read its partials.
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
class GroupDotConfig:
    waves: int = 4
    groups: int = 120
    cache: int = 6
    chains: int = 2
    contiguous: int = 1


@flyc.jit
def _group_dot_at(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    K: fx.Constexpr,
    W: fx.Constexpr,
    G: fx.Constexpr,
    H: fx.Constexpr,
    D: fx.Constexpr,
    CONTIG: fx.Constexpr,
    gid,
):
    n = fx.get_scalar(b.shape[0])
    lane = fx.thread_idx.x % 32
    wave = fx.thread_idx.x // 32
    tiles = K // (W * 256)
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (1, 8))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (1, 8))
    cv = fx.flat_divide(fx.rocdl.make_buffer_tensor(c, max_size=False), (1, 1))
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(H), fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), fx.BFloat16)
    reg = fx.make_rmem_tensor(8, fx.BFloat16)
    out = fx.make_rmem_tensor(1, fx.BFloat16)
    act = fx.make_rmem_tensor(M * tiles * 4, fx.Uint32)
    acc = fx.make_rmem_tensor(M * D, fx.Float32)

    @fx.struct
    class Shared:
        values: fx.Array[fx.Float32, W * M * 32, 16]

    lds = fx.SharedAllocator().allocate(Shared).peek()
    partial = lds.values.view(fx.make_layout((32, M, W), (1, 32, M * 32)))
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def kvec(t):
        if fx.const_expr(CONTIG):
            return (wave * tiles + t) * 32 + lane
        else:
            return (t * W + wave) * 32 + lane

    for t in fx.range_constexpr(tiles):
        for i in fx.range_constexpr(M):
            fx.copy(load_a, fx.slice(av, (0, None, i, kvec(t))), reg)
            pairs = reg.load().bitcast(fx.Uint32)
            for p in fx.range_constexpr(4):
                act[(t * M + i) * 4 + p] = pairs[p]
    for step in range((n + G - 1 - gid) // G):
        col = gid + step * G
        acc.fill(0)
        for t in fx.range_constexpr(tiles):
            fx.copy(load_b, fx.slice(bv, (0, None, col, kvec(t))), reg)
            pairs = reg.load().bitcast(fx.Uint32)
            for i in fx.range_constexpr(M):
                for p in fx.range_constexpr(4):
                    slot = i * D + p % D
                    acc[slot] = _dot2(act[(t * M + i) * 4 + p], pairs[p], acc[slot])
        for i in fx.range_constexpr(M):
            val = acc[i * D]
            for p in fx.range_constexpr(D - 1):
                val = val + acc[i * D + p + 1]
            partial[(lane, i, wave)] = val
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
        for row in fx.range_constexpr(M // W):
            i = row * W + wave
            val = partial[(lane, i, 0)]
            for w in fx.range_constexpr(W - 1):
                val = val + partial[(lane, i, w + 1)]
            for bit in fx.range_constexpr(5):
                val = val + fx.Float32(fx.gpu.shuffle_xor(val, 1 << bit, 32))
            if lane == 0:
                out[0] = val.to(fx.BFloat16)
                fx.copy(store, out, fx.slice(cv, (None, 0, i, col)))
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)


@flyc.kernel
def _group_dot(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    K: fx.Constexpr,
    W: fx.Constexpr,
    G: fx.Constexpr,
    H: fx.Constexpr,
    D: fx.Constexpr,
    CONTIG: fx.Constexpr,
):
    _group_dot_at(a, b, c, M, K, W, G, H, D, CONTIG, fx.block_idx.x)


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    K: fx.Constexpr,
    W: fx.Constexpr,
    G: fx.Constexpr,
    H: fx.Constexpr,
    D: fx.Constexpr,
    CONTIG: fx.Constexpr,
    stream: fx.Stream,
):
    _group_dot(a, b, c, M, K, W, G, H, D, CONTIG).launch(
        grid=(G, 1, 1), block=(32 * W, 1, 1), stream=stream
    )


def matmul_group_dot(a, b, config: GroupDotConfig):
    m, n, k = projection_shape(a, b)
    w, g, h, d, ct = (
        config.waves,
        config.groups,
        config.cache,
        config.chains,
        config.contiguous,
    )
    if (
        w not in (2, 4, 8)
        or m % w
        or k % (256 * w)
        or m * k // w > 8192
        or m > 16
        or g not in range(1, 4097)
        or h not in range(7)
        or d not in (1, 2, 4)
        or ct not in (0, 1)
    ):
        raise ValueError("Invalid K grouping")
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for tensors in slabs(a, b, out, m, 1):
            execute(
                _launch,
                tensors,
                (m, k, w, g, h, d, ct),
                stream,
                1,
                8,
                static_m=True,
                config=config if tensors[2] is out else None,
            )
    return out
