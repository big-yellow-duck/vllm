"""BF16 row projections using RDNA DPP row moves and compact inter-wave reduction."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

from .dot import _dot2
from .execute import execute, projection_shape, slabs


@dataclass(frozen=True)
class RowDotConfig:
    lanes: int = 32
    waves: int = 1
    cols: int = 2
    unroll: int = 2
    chains: int = 1
    cache: int = 3
    rotate: int = 0
    hot: int = 0
    reduction: int = 1
    store_cache: int = 0


def _dpp(value, ctrl):
    raw = value.ir_value()
    moved = fx.rocdl.update_dpp(
        raw.type, llvm.mlir_poison(raw.type), raw, ctrl, 15, 15, True
    )
    return fx.Float32(moved)


def _sum(value, width, method):
    """The wvSplitK-compatible tree ends at lane 31, other trees at lane 0."""
    result = value
    for bit in fx.range_constexpr(width.bit_length() - 1):
        if fx.const_expr(method >= 3 and bit < 4):
            result = result + _dpp(result, 0x110 + (8 >> bit))
        elif fx.const_expr(method == 0 or bit == 4):
            result = result + fx.Float32(fx.gpu.shuffle_xor(result, 1 << bit, 32))
        elif fx.const_expr(method == 1):
            result = result + _dpp(result, 0x100 + (1 << bit))
        else:
            # XORs 1, 2, 7 and 15 span all 16 lanes in a DPP row.
            ctrl = (0xB1, 0x4E, 0x141, 0x140)[bit]
            result = result + _dpp(result, ctrl)
    return result


@flyc.jit
def _row_dot_at(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    L: fx.Constexpr,
    W: fx.Constexpr,
    J: fx.Constexpr,
    U: fx.Constexpr,
    D: fx.Constexpr,
    B: fx.Constexpr,
    R: fx.Constexpr,
    HOT: fx.Constexpr,
    RED: fx.Constexpr,
    STORE: fx.Constexpr,
    STEPS: fx.Constexpr,
    gid,
):
    GROUPS = 32 // L
    WIDTH = J * GROUPS
    thread = fx.thread_idx.x
    lane = thread % L
    wave = thread // 32
    group = thread % 32 // L
    base = gid * GROUPS
    col = base + group
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (1, 8))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (1, 8))
    output = fx.rocdl.make_buffer_tensor(c, max_size=False)
    left = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    right = fx.make_copy_atom(fx.rocdl.BufferCopy128b(B), fx.BFloat16)
    hot = fx.make_copy_atom(fx.rocdl.BufferCopy128b(3), fx.BFloat16)
    af = fx.make_rmem_tensor(8, fx.BFloat16)
    bf = fx.make_rmem_tensor(8, fx.BFloat16)
    bp = fx.make_rmem_tensor(J * 4, fx.Uint32)
    acc = fx.make_rmem_tensor(M * J * D, fx.Float32)
    acc.fill(0)

    def stage(step, u):
        if fx.const_expr(RED == 4):
            index = (step // 2) * 64 + lane * 2 + step % 2
        elif fx.const_expr(R):
            index = ((step * W + wave + col * R) % (STEPS * W)) * L + lane
        else:
            index = (step * W + wave) * L + lane
        for j in fx.range_constexpr(J):
            src = fx.slice(bv, (0, None, col * J + j, index))
            if fx.const_expr(u * J + j < HOT):
                fx.copy(hot, src, bf)
            else:
                fx.copy(right, src, bf)
            pairs = bf.load().bitcast(fx.Uint32)
            for p in fx.range_constexpr(4):
                bp[j * 4 + p] = pairs[p]
        for i in fx.range_constexpr(M):
            fx.copy(left, fx.slice(av, (0, None, i, index)), af)
            pairs = af.load().bitcast(fx.Uint32)
            for j in fx.range_constexpr(J):
                for p in fx.range_constexpr(4):
                    pos = (i * J + j) * D + p % D
                    acc[pos] = _dot2(pairs[p], bp[j * 4 + p], acc[pos])

    if fx.const_expr(U == STEPS):
        for u in fx.range_constexpr(U):
            stage(u, u)
    else:
        for step in range(STEPS // U):
            for u in fx.range_constexpr(U):
                stage(step * U + u, u)

    for q in fx.range_constexpr(M * J):
        val = acc[q * D]
        for d in fx.range_constexpr(D - 1):
            val = val + acc[q * D + d + 1]
        acc[q * D] = _sum(val, L, RED)
    if fx.const_expr(W == 1):
        cv = fx.flat_divide(output, (1, J))
        store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * J, STORE), fx.BFloat16)
        result = fx.make_rmem_tensor(J, fx.BFloat16)
        for i in fx.range_constexpr(M):
            for j in fx.range_constexpr(J):
                result[j] = acc[(i * J + j) * D].to(fx.BFloat16)
            destination = 31 if RED >= 3 else 0
            if lane == destination:
                fx.copy(store, result, fx.slice(cv, (0, None, i, col)))
    else:
        # Store a single scalar per output per wave. Pad the subgroup width
        # so that non-power-of-two splits of 2304 and 4608 also reduce in a row.
        PITCH = 1 << (W - 1).bit_length()
        COUNT = PITCH * WIDTH * M
        SIZE = ((COUNT + 31) // 32) * 32

        @fx.struct
        class Shared:
            partial: fx.Array[fx.Float32, SIZE, 16]

        storage = fx.SharedAllocator().allocate(Shared).peek()
        slots = storage.partial.view(fx.make_layout((SIZE,), (1,)))
        if lane == 0:
            for i in fx.range_constexpr(M):
                for j in fx.range_constexpr(J):
                    at = (i * WIDTH + group * J + j) * PITCH + wave
                    slots[(at,)] = acc[(i * J + j) * D]
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
        cv = fx.flat_divide(output, (1, 1))
        store = fx.make_copy_atom(fx.rocdl.BufferCopy(16, STORE), fx.BFloat16)

        def finish(idx):
            val = fx.Float32(0.0)
            if fx.const_expr(PITCH > W):
                if idx % PITCH < W:
                    val = slots[(idx,)]
            else:
                val = slots[(idx,)]
            total = _sum(val, PITCH, RED)
            result = fx.make_rmem_tensor(1, fx.BFloat16)
            result[0] = total.to(fx.BFloat16)
            if idx % PITCH == 0:
                q = idx // PITCH
                fx.copy(
                    store,
                    result,
                    fx.slice(cv, (0, None, q // WIDTH, base * J + q % WIDTH)),
                )

        for chunk in fx.range_constexpr((COUNT + W * 32 - 1) // (W * 32)):
            idx = chunk * W * 32 + thread
            if fx.const_expr((chunk + 1) * W * 32 <= COUNT):
                finish(idx)
            else:
                if idx < COUNT:
                    finish(idx)


@flyc.kernel
def _row_dot(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    L: fx.Constexpr,
    W: fx.Constexpr,
    J: fx.Constexpr,
    U: fx.Constexpr,
    D: fx.Constexpr,
    B: fx.Constexpr,
    R: fx.Constexpr,
    HOT: fx.Constexpr,
    RED: fx.Constexpr,
    STORE: fx.Constexpr,
    STEPS: fx.Constexpr,
):
    _row_dot_at(a, b, c, M, L, W, J, U, D, B, R, HOT, RED, STORE, STEPS, fx.block_idx.x)


@flyc.jit
def _launch_row(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    L: fx.Constexpr,
    W: fx.Constexpr,
    J: fx.Constexpr,
    U: fx.Constexpr,
    D: fx.Constexpr,
    B: fx.Constexpr,
    R: fx.Constexpr,
    HOT: fx.Constexpr,
    RED: fx.Constexpr,
    STORE: fx.Constexpr,
    STEPS: fx.Constexpr,
    stream: fx.Stream,
):
    n = fx.get_scalar(b.shape[0])
    _row_dot(a, b, c, M, L, W, J, U, D, B, R, HOT, RED, STORE, STEPS).launch(
        grid=(n // (J * (32 // L)), 1, 1), block=(32 * W, 1, 1), stream=stream
    )


def _row_parameters(m, n, k, config: RowDotConfig):
    l, w, j, u = config.lanes, config.waves, config.cols, config.unroll
    if (
        not 1 <= m <= 16
        or l not in (8, 16, 32)
        or not 1 <= w <= 32
        or j not in (1, 2, 4, 8)
        or n % (j * 32 // l)
        or u < 1
        or k % (8 * l * w * u)
        or config.chains not in (1, 2, 4)
        or config.rotate not in (0, 1, 3, 5, 7)
        or config.reduction not in range(5)
        or (config.reduction == 4 and k % 512 != 0)
        or (
            config.reduction >= 3
            and (l != 32 or w != 1 or config.chains != 1 or config.rotate != 0)
        )
        or config.cache not in range(7)
        or config.store_cache not in range(7)
        or not 0 <= config.hot <= u * j
        or (1 << (w - 1).bit_length()) * (32 // l) * j * m > 16384
    ):
        raise ValueError("Invalid row dot geometry")
    const = (
        m,
        l,
        w,
        j,
        u,
        config.chains,
        config.cache,
        config.rotate,
        config.hot,
        config.reduction,
        config.store_cache,
        k // (8 * l * w),
    )
    cols = j * 32 // l
    return const, cols


def matmul_row(a, b, config: RowDotConfig):
    m, n, k = projection_shape(a, b)
    const, cols = _row_parameters(m, n, k, config)
    out = a.new_empty((m, n))
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for ts in slabs(a, b, out, m, cols):
            execute(
                _launch_row,
                ts,
                const,
                stream,
                cols,
                8,
                static_m=True,
                config=config if ts[2] is out else None,
            )
    return out
