"""Reduce split-K partial outputs accumulated in FP32."""

import flydsl.compiler as flyc
import flydsl.expr as fx

_REDUCTIONS = {}


@flyc.kernel
def _reduce_k(
    work: fx.Tensor,
    output: fx.Tensor,
    PARTS: fx.Constexpr,
    WIDTH: fx.Constexpr,
    THREADS: fx.Constexpr,
    STORE: fx.Constexpr,
):
    idx = fx.block_idx.x * THREADS + fx.thread_idx.x
    stride = fx.get_scalar(work.shape[0]) // PARTS
    count = fx.get_scalar(output.shape[0])
    ws = fx.rocdl.make_buffer_tensor(work, max_size=False)
    destination = fx.rocdl.make_buffer_tensor(output, max_size=False)
    temp = fx.make_rmem_tensor(WIDTH, fx.Float32)
    sums = fx.make_rmem_tensor(WIDTH, fx.Float32)
    result = fx.make_rmem_tensor(WIDTH, fx.BFloat16)
    reader = fx.make_copy_atom(fx.rocdl.BufferCopy(32 * WIDTH, 0), fx.Float32)
    writer = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * WIDTH, STORE), fx.BFloat16)
    if idx < count:
        sums.fill(0)
        for part in fx.range_constexpr(PARTS):
            fx.copy(reader, fx.slice(ws, (part * stride + idx, None)), temp)
            for slot in fx.range_constexpr(WIDTH):
                sums[slot] = sums[slot] + temp[slot]
        for slot in fx.range_constexpr(WIDTH):
            result[slot] = sums[slot].to(fx.BFloat16)
        fx.copy(writer, result, fx.slice(destination, (idx, None)))


@flyc.jit
def _launch_reduce(
    work: fx.Tensor,
    output: fx.Tensor,
    PARTS: fx.Constexpr,
    WIDTH: fx.Constexpr,
    THREADS: fx.Constexpr,
    STORE: fx.Constexpr,
    stream: fx.Stream,
):
    count = fx.get_scalar(output.shape[0])
    _reduce_k(work, output, PARTS, WIDTH, THREADS, STORE).launch(
        grid=(fx.ceildiv(count, THREADS), 1, 1), block=(THREADS, 1, 1), stream=stream
    )


def reduce_partials(work, output, parts, width, threads, store, stream):
    tensors = (work.view(-1, width), output.view(-1, width))
    constants = (parts, width, threads, store)
    key = (work.device, *constants)
    if key not in _REDUCTIONS:
        a, b = (flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors)
        a.mark_shape_dynamic(0, 1)
        b.mark_shape_dynamic(0, 1)
        _REDUCTIONS[key] = flyc.compile(
            _launch_reduce, a, b, *constants, stream, compile_only=True
        )
    compiled = _REDUCTIONS[key]
    compiled(*tensors, *constants, stream)
    return compiled, constants
