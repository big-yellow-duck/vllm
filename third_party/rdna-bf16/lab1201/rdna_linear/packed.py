"""Cooperative wave dots with packed columns and a folded K reduction on RDNA."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from .dot import _dot2
from .execute import execute, projection_shape, slabs


@dataclass(frozen=True)
class PackedConfig:
    waves: int = 4
    cols: int = 2
    cache: int = 6
    chains: int = 1
    rotate: int = 0
    fold: int = 1
    fixed_k: int = 0


@flyc.jit
def _packed_at(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    J: fx.Constexpr,
    WK: fx.Constexpr,
    D: fx.Constexpr,
    CACHE: fx.Constexpr,
    R: fx.Constexpr,
    FOLD: fx.Constexpr,
    K: fx.Constexpr,
    gid,
):
    lane = fx.thread_idx.x % 32
    wave = fx.thread_idx.x // 32
    group = gid
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (1, 8))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (1, 8))
    cv = fx.flat_divide(fx.rocdl.make_buffer_tensor(c, max_size=False), (1, J))
    left = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    right = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    af = fx.make_rmem_tensor(8, fx.BFloat16)
    bf = fx.make_rmem_tensor(8, fx.BFloat16)
    bp = fx.make_rmem_tensor(J * 4, fx.Uint32)
    acc = fx.make_rmem_tensor(M * J * D, fx.Float32)
    acc.fill(0)

    def accumulate(step):
        if fx.const_expr(R):
            index = ((step * WK + wave + group * R) % (K // 256)) * 32 + lane
        else:
            index = (step * WK + wave) * 32 + lane
        for j in fx.range_constexpr(J):
            fx.copy(right, fx.slice(bv, (0, None, group * J + j, index)), bf)
            words = bf.load().bitcast(fx.Uint32)
            for p in fx.range_constexpr(4):
                bp[j * 4 + p] = words[p]
        for i in fx.range_constexpr(M):
            fx.copy(left, fx.slice(av, (0, None, i, index)), af)
            ap = af.load().bitcast(fx.Uint32)
            for j in fx.range_constexpr(J):
                for p in fx.range_constexpr(4):
                    slot = (i * J + j) * D + p % D
                    acc[slot] = _dot2(ap[p], bp[j * 4 + p], acc[slot])

    if fx.const_expr(K):
        for step in fx.range_constexpr(K // (256 * WK)):
            accumulate(step)
    else:
        k = fx.get_scalar(b.shape[1])
        for step in range(k // (256 * WK)):
            accumulate(step)
    for i in fx.range_constexpr(M * J):
        for d in fx.range_constexpr(D - 1):
            acc[i * D] = acc[i * D] + acc[i * D + d + 1]

    # Fold log2(WK) upper lane bits inside each wave. The workgroup then
    # needs only one 32-lane LDS stripe per output value regardless of WK.
    STRIPE = 32 // WK if FOLD else 32

    @fx.struct
    class Shared:
        partial: fx.Array[fx.Float32, STRIPE * WK * M * J, 16]

    if fx.const_expr(WK > 1):
        lds = fx.SharedAllocator().allocate(Shared).peek()
        tile = lds.partial.view(fx.make_layout((STRIPE * WK, M * J), (1, STRIPE * WK)))
        if fx.const_expr(FOLD):
            for i in fx.range_constexpr(M * J):
                for bidx in fx.range_constexpr(WK.bit_length() - 1):
                    v = acc[i * D]
                    acc[i * D] = v + fx.Float32(fx.gpu.shuffle_xor(v, 16 >> bidx, 32))
            if lane < STRIPE:
                for i in fx.range_constexpr(M * J):
                    tile[(wave * STRIPE + lane, i)] = acc[i * D]
        else:
            for i in fx.range_constexpr(M * J):
                tile[(wave * STRIPE + lane, i)] = acc[i * D]
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    if wave == 0:
        result = fx.make_rmem_tensor(J, fx.BFloat16)
        store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * J, 0), fx.BFloat16)
        for i in fx.range_constexpr(M):
            for j in fx.range_constexpr(J):
                di = i * J + j
                if fx.const_expr(FOLD and WK > 1):
                    val = tile[(lane, di)]
                else:
                    val = acc[di * D]
                    if fx.const_expr(WK > 1):
                        for src in fx.range_constexpr(WK - 1):
                            val = val + tile[(lane + (src + 1) * 32, di)]
                for bit in fx.range_constexpr(5):
                    val = val + fx.Float32(fx.gpu.shuffle_xor(val, 1 << bit, 32))
                result[j] = val.to(fx.BFloat16)
            if lane == 0:
                fx.copy(store, result, fx.slice(cv, (0, None, i, group)))


@flyc.kernel
def _packed(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    J: fx.Constexpr,
    WK: fx.Constexpr,
    D: fx.Constexpr,
    CACHE: fx.Constexpr,
    R: fx.Constexpr,
    FOLD: fx.Constexpr,
    K: fx.Constexpr,
):
    _packed_at(a, b, c, M, J, WK, D, CACHE, R, FOLD, K, fx.block_idx.x)


@flyc.jit
def _launch_packed(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    J: fx.Constexpr,
    WK: fx.Constexpr,
    D: fx.Constexpr,
    CACHE: fx.Constexpr,
    R: fx.Constexpr,
    FOLD: fx.Constexpr,
    K: fx.Constexpr,
    stream: fx.Stream,
):
    n = fx.get_scalar(b.shape[0])
    _packed(a, b, c, M, J, WK, D, CACHE, R, FOLD, K).launch(
        grid=(n // J, 1, 1), block=(WK * 32, 1, 1), stream=stream
    )


def matmul_packed(a, b, config: PackedConfig):
    m, n, k = projection_shape(a, b)
    w, j = config.waves, config.cols
    if (
        not 1 <= m <= 16
        or j not in (1, 2, 4, 8)
        or n % j
        or w not in (1, 2, 3, 4, 6, 8, 9, 12, 16)
        or (config.fold and (w & (w - 1)))
        or k % (256 * w)
        or config.cache not in range(7)
        or config.chains not in (1, 2, 4)
        or config.fold not in (0, 1)
        or config.fixed_k not in (0, 1)
        or config.rotate not in (0, 1, 3)
        or m * j * (1 if config.fold else w) > 512
    ):
        raise ValueError("Invalid packed wave dot geometry")
    out = a.new_empty((m, n))
    const = (
        m,
        j,
        w,
        config.chains,
        config.cache,
        config.rotate,
        config.fold,
        k if config.fixed_k or config.rotate else 0,
    )
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for ts in slabs(a, b, out, m, j):
            execute(
                _launch_packed,
                ts,
                const,
                stream,
                j,
                8,
                static_m=True,
                config=config if ts[2] is out else None,
            )
    return out
