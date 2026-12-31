"""Wave-persistent BF16 GEMV with register reuse of the activation vector."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .dot import _dot2
from .execute import execute, projection_shape, slabs
from .row_dot import _sum


@dataclass(frozen=True)
class IterateConfig:
    iterations: int = 4
    waves: int = 1
    cols: int = 4
    interleave: int = 1
    rotate: int = 0
    cache: int = 6
    store_cache: int = 0
    reduction: int = 1
    cadence: int = 0


@flyc.jit
def _iterate_at(
    x: fx.Tensor,
    w: fx.Tensor,
    y: fx.Tensor,
    M: fx.Constexpr,
    K: fx.Constexpr,
    NITER: fx.Constexpr,
    WAVES: fx.Constexpr,
    J: fx.Constexpr,
    INTERLEAVE: fx.Constexpr,
    ROTATE: fx.Constexpr,
    CACHE: fx.Constexpr,
    STORE: fx.Constexpr,
    REDUCE: fx.Constexpr,
    CADENCE: fx.Constexpr,
    gid,
):
    lane = fx.thread_idx.x % 32
    wave = gid * WAVES + fx.thread_idx.x // 32
    n = fx.get_scalar(w.shape[0])
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(x, max_size=False), (1, 8))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(w, max_size=False), (1, 8))
    cv = fx.flat_divide(fx.rocdl.make_buffer_tensor(y, max_size=False), (1, J))
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * J, STORE), fx.BFloat16)

    STEPS = K // 256
    resident = fx.make_rmem_tensor(STEPS * M * 4, fx.Uint32)
    fragment = fx.make_rmem_tensor(8, fx.BFloat16)
    result = fx.make_rmem_tensor(J, fx.BFloat16)
    acc = fx.make_rmem_tensor(M * J, fx.Float32)

    def k_index(step):
        if fx.const_expr(ROTATE):
            return (step + wave * ROTATE) % STEPS * 32 + lane
        else:
            return step * 32 + lane

    # Every lane loads its complete K slice once. The following group loop
    # uses only registers for the input and streams new weight columns.
    for step in fx.range_constexpr(STEPS):
        for i in fx.range_constexpr(M):
            fx.copy(load_a, fx.slice(av, (0, None, i, k_index(step))), fragment)
            words = fragment.load().bitcast(fx.Uint32)
            for p in fx.range_constexpr(4):
                resident[(step * M + i) * 4 + p] = words[p]

    for turn in range(NITER):
        if fx.const_expr(INTERLEAVE == 1):
            group = wave + turn * (n // (NITER * J))
        elif fx.const_expr(INTERLEAVE == 2):
            group = (wave // WAVES * NITER + turn) * WAVES + wave % WAVES
        else:
            group = wave * NITER + turn
        acc.fill(0)
        for step in fx.range_constexpr(STEPS):
            for j in fx.range_constexpr(J):
                fx.copy(
                    load_b,
                    fx.slice(bv, (0, None, group * J + j, k_index(step))),
                    fragment,
                )
                words = fragment.load().bitcast(fx.Uint32)
                for i in fx.range_constexpr(M):
                    for p in fx.range_constexpr(4):
                        pos = i * J + j
                        acc[pos] = _dot2(
                            resident[(step * M + i) * 4 + p], words[p], acc[pos]
                        )
            if fx.const_expr(
                CADENCE and (step + 1) % CADENCE == 0 and step + 1 < STEPS
            ):
                fx.rocdl.sched_barrier(0)
        for i in fx.range_constexpr(M):
            for j in fx.range_constexpr(J):
                result[j] = _sum(acc[i * J + j], 32, REDUCE).to(fx.BFloat16)
            if lane == 0:
                fx.copy(store, result, fx.slice(cv, (0, None, i, group)))


@flyc.kernel
def _iterate(
    x: fx.Tensor,
    w: fx.Tensor,
    y: fx.Tensor,
    M: fx.Constexpr,
    K: fx.Constexpr,
    NITER: fx.Constexpr,
    WAVES: fx.Constexpr,
    J: fx.Constexpr,
    INTERLEAVE: fx.Constexpr,
    ROTATE: fx.Constexpr,
    CACHE: fx.Constexpr,
    STORE: fx.Constexpr,
    REDUCE: fx.Constexpr,
    CADENCE: fx.Constexpr,
):
    _iterate_at(
        x,
        w,
        y,
        M,
        K,
        NITER,
        WAVES,
        J,
        INTERLEAVE,
        ROTATE,
        CACHE,
        STORE,
        REDUCE,
        CADENCE,
        fx.block_idx.x,
    )


@flyc.jit
def _launch_iterate(
    x: fx.Tensor,
    w: fx.Tensor,
    y: fx.Tensor,
    M: fx.Constexpr,
    K: fx.Constexpr,
    NITER: fx.Constexpr,
    WAVES: fx.Constexpr,
    J: fx.Constexpr,
    INTERLEAVE: fx.Constexpr,
    ROTATE: fx.Constexpr,
    CACHE: fx.Constexpr,
    STORE: fx.Constexpr,
    REDUCE: fx.Constexpr,
    CADENCE: fx.Constexpr,
    stream: fx.Stream,
):
    n = fx.get_scalar(w.shape[0])
    _iterate(
        x,
        w,
        y,
        M,
        K,
        NITER,
        WAVES,
        J,
        INTERLEAVE,
        ROTATE,
        CACHE,
        STORE,
        REDUCE,
        CADENCE,
    ).launch(
        grid=(n // (NITER * WAVES * J), 1, 1), block=(32 * WAVES, 1, 1), stream=stream
    )


def _iterate_parameters(m, n, k, config: IterateConfig):
    outer, w, j = config.iterations, config.waves, config.cols
    if (
        not 1 <= m <= 4
        or k % 256
        or m * k > 8192
        or m * k * j > 32768
        or outer not in (2, 4, 8, 16, 32, 64)
        or w not in (1, 2, 4, 8)
        or j not in (1, 2, 4, 8)
        or n % (outer * w * j)
        or config.interleave not in (0, 1, 2)
        or config.rotate not in (0, 1, 3, 5, 7)
        or config.reduction not in (0, 1, 2)
        or config.cadence not in (0, 1, 2, 3, 4, 8, 9)
        or any(v not in range(7) for v in (config.cache, config.store_cache))
    ):
        raise ValueError("Invalid wave-persistent projection")
    constants = (
        m,
        k,
        outer,
        w,
        j,
        config.interleave,
        config.rotate,
        config.cache,
        config.store_cache,
        config.reduction,
        config.cadence,
    )
    return constants, outer * w * j


def matmul_iterate(a, b, config: IterateConfig):
    m, n, k = projection_shape(a, b)
    constants, cols = _iterate_parameters(m, n, k, config)
    out = a.new_empty((m, n))
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for ts in slabs(a, b, out, m, cols):
            execute(
                _launch_iterate,
                ts,
                constants,
                stream,
                cols,
                8,
                static_m=True,
                config=config if ts[2] is out else None,
            )
    return out
