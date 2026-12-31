"""Wave-local BF16 dot products over native transposed weights."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

from .execute import execute, projection_shape, slabs


@dataclass(frozen=True)
class DotConfig:
    lanes: int = 32
    unroll: int = 2
    cols: int = 2
    waves: int = 4
    cache: int = 0
    chains: int = 2
    store_cache: int = 3
    packed: int = 0
    fixed_k: int = 0


def _dot2(x, y, acc):
    pair = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair, fx.Uint32(x).ir_value())
    right = llvm.bitcast(pair, fx.Uint32(y).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


@flyc.jit
def _bf16_dot_at(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    FIXED: fx.Constexpr,
    LANES: fx.Constexpr,
    UNROLL: fx.Constexpr,
    COLS: fx.Constexpr,
    WAVES: fx.Constexpr,
    CACHE: fx.Constexpr,
    CHAINS: fx.Constexpr,
    CC: fx.Constexpr,
    PACK: fx.Constexpr,
    TAIL: fx.Constexpr,
    gid,
):
    K = fx.get_scalar(b.shape[1])
    a_global_view = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_global_view = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_global_view = fx.rocdl.make_buffer_tensor(c, max_size=False)
    a_global_lane_tiles = fx.flat_divide(a_global_view, (1, 8))
    b_global_lane_tiles = fx.flat_divide(b_global_view, (1, 8))
    span = COLS if PACK else 1
    c_global_lane_tiles = fx.flat_divide(c_global_view, (1, span))
    width = 32 * WAVES // LANES
    group = gid * width + fx.thread_idx.x // LANES

    def column(j):
        if fx.const_expr(PACK):
            return group * COLS + j
        else:
            return gid * (width * COLS) + fx.thread_idx.x // LANES + j * width

    lane = fx.thread_idx.x % LANES
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * span, CC), fx.BFloat16)
    a_register_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
    b_register_fragment = fx.make_rmem_tensor(8, fx.BFloat16)
    a_register_pairs = fx.make_rmem_tensor(M * 4, fx.Uint32)
    c_accum = fx.make_rmem_tensor(M * COLS * CHAINS, fx.Float32)
    c_accum.fill(0)

    def accumulate(chunk):
        for i in fx.range_constexpr(M):
            a_global_lane_view = fx.slice(a_global_lane_tiles, (0, None, i, chunk))
            fx.copy(load_a, a_global_lane_view, a_register_fragment)
            pairs = a_register_fragment.load().bitcast(fx.Uint32)
            for p in fx.range_constexpr(4):
                a_register_pairs[i * 4 + p] = pairs[p]
        for j in fx.range_constexpr(COLS):
            col = column(j)
            b_global_lane_view = fx.slice(b_global_lane_tiles, (0, None, col, chunk))
            fx.copy(load_b, b_global_lane_view, b_register_fragment)
            b_pairs = b_register_fragment.load().bitcast(fx.Uint32)
            for i in fx.range_constexpr(M):
                for p in fx.range_constexpr(4):
                    pos = (i * COLS + j) * CHAINS + p % CHAINS
                    c_accum[pos] = _dot2(
                        a_register_pairs[i * 4 + p], b_pairs[p], c_accum[pos]
                    )

    if fx.const_expr(FIXED):
        for u in fx.range_constexpr(FIXED // (8 * LANES)):
            accumulate(u * LANES + lane)
    else:
        for step in range(K // (8 * LANES * UNROLL)):
            for u in fx.range_constexpr(UNROLL):
                accumulate((step * UNROLL + u) * LANES + lane)
    # Only the final incomplete stage needs a lane predicate.
    if fx.const_expr(TAIL):
        tail = (K // (8 * LANES * UNROLL)) * (LANES * UNROLL)
        for u in fx.range_constexpr(UNROLL):
            chunk = tail + u * LANES + lane
            if chunk < K // 8:
                accumulate(chunk)
    c_register_fragment = fx.make_rmem_tensor(span, fx.BFloat16)
    for i in fx.range_constexpr(M):
        for j in fx.range_constexpr(COLS):
            pos = (i * COLS + j) * CHAINS
            total = c_accum[pos]
            for p in fx.range_constexpr(CHAINS - 1):
                total = total + c_accum[pos + p + 1]
            for bit in fx.range_constexpr(LANES.bit_length() - 1):
                total = total + fx.Float32(fx.gpu.shuffle_xor(total, 1 << bit, 32))
            if fx.const_expr(PACK):
                c_register_fragment[j] = total.to(fx.BFloat16)
            else:
                if lane == 0:
                    c_register_fragment[0] = total.to(fx.BFloat16)
                    c_global_lane_view = fx.slice(
                        c_global_lane_tiles, (None, 0, i, column(j))
                    )
                    fx.copy(store, c_register_fragment, c_global_lane_view)
        if fx.const_expr(PACK):  # noqa: SIM102 - static packing, dynamic ownership
            if lane == 0:
                c_global_group_view = fx.slice(c_global_lane_tiles, (0, None, i, group))
                fx.copy(store, c_register_fragment, c_global_group_view)


@flyc.kernel
def _bf16_dot(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    FIXED: fx.Constexpr,
    LANES: fx.Constexpr,
    UNROLL: fx.Constexpr,
    COLS: fx.Constexpr,
    WAVES: fx.Constexpr,
    CACHE: fx.Constexpr,
    CHAINS: fx.Constexpr,
    CC: fx.Constexpr,
    PACK: fx.Constexpr,
    TAIL: fx.Constexpr,
):
    _bf16_dot_at(
        a,
        b,
        c,
        M,
        FIXED,
        LANES,
        UNROLL,
        COLS,
        WAVES,
        CACHE,
        CHAINS,
        CC,
        PACK,
        TAIL,
        fx.block_idx.x,
    )


@flyc.jit
def _launch_bf16_dot(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    FIXED: fx.Constexpr,
    LANES: fx.Constexpr,
    UNROLL: fx.Constexpr,
    COLS: fx.Constexpr,
    WAVES: fx.Constexpr,
    CACHE: fx.Constexpr,
    CHAINS: fx.Constexpr,
    CC: fx.Constexpr,
    PACK: fx.Constexpr,
    TAIL: fx.Constexpr,
    stream: fx.Stream,
):
    n = fx.get_scalar(b.shape[0])
    _bf16_dot(
        a, b, c, M, FIXED, LANES, UNROLL, COLS, WAVES, CACHE, CHAINS, CC, PACK, TAIL
    ).launch(
        grid=(n // (32 * WAVES // LANES * COLS), 1, 1),
        block=(32 * WAVES, 1, 1),
        stream=stream,
    )


def matmul_dot(a, b, config: DotConfig):
    """Reduce a dot product per lane group. Use one to eight hidden rows."""
    m, n, k = projection_shape(a, b)
    lanes, u, j, w, h, d = (
        config.lanes,
        config.unroll,
        config.cols,
        config.waves,
        config.cache,
        config.chains,
    )
    if (
        lanes not in (4, 8, 16, 32)
        or j not in (1, 2, 4, 8)
        or w not in (1, 2, 4, 8)
        or d not in (1, 2, 4)
        or u not in (1, 2, 4)
    ):
        raise ValueError("Invalid wave dot geometry")
    if (
        config.store_cache not in range(7)
        or h not in range(7)
        or config.packed not in (0, 1)
    ):
        raise ValueError("Invalid cache or store setting")
    if config.fixed_k and (
        config.fixed_k != k or k % (8 * lanes) or k > 8 * lanes * 32 or u != 1
    ):
        raise ValueError("Fixed K requires <=32 complete vectors and unroll=1")
    width = 32 * w // lanes * j
    if (
        not 1 <= m <= 8
        or min(n, k) <= 0
        or n % width
        or k % 8
        or max(m * n, m * k, width * k) >= 2**30
    ):
        raise ValueError(
            "Use one to eight rows, complete column groups and a K multiple of eight"
        )
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    constants = (
        m,
        config.fixed_k,
        lanes,
        u,
        j,
        w,
        h,
        d,
        config.store_cache,
        config.packed,
        int(k % (8 * lanes * u) != 0),
    )
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for tensors in slabs(a, b, c, m, width):
            execute(
                _launch_bf16_dot,
                tensors,
                constants,
                stream,
                width,
                8,
                static_m=True,
                config=config if tensors[2] is c else None,
            )
    return c
