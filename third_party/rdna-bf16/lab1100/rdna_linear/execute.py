"""Shared launch rules for dynamic RDNA projection kernels."""

from functools import cache, wraps

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

_COMPILED = {}
_PLANS = {}
_WORKSPACE_PLANS = {}


@cache
def _arch(device):
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]


@cache
def reuse_launch(project):
    """Reuse a validated single-slab plan. Tensor storage and streams stay dynamic."""

    @wraps(project)
    def run(a, b, config):
        m, n, k = projection_shape(a, b)
        dev = a.device
        key = (config, dev, m, n, k, b.stride(0))
        plan = _PLANS.get(key) or _WORKSPACE_PLANS.get(key)
        if plan is None:
            return project(a, b, config)
        compiled, constants = plan
        c = a.new_empty((m, n))
        if torch.cuda.current_device() == dev.index:
            compiled(a, b, c, *constants, fx.Stream(torch.cuda.current_stream()))
        else:
            with torch.cuda.device(dev):
                compiled(a, b, c, *constants, fx.Stream(torch.cuda.current_stream()))
        return c

    def checked(a, b, config, shape):
        """Used only after Dispatcher validates shape, storage and active device.

        This private path reuses no tensor or stream handle. The only cached
        object is a plan created by the fully guarded, single-slab call.
        """
        device = a.device
        key = (config, device, *shape)
        plan = _PLANS.get(key) or _WORKSPACE_PLANS.get(key)
        if plan is None:
            return project(a, b, config)
        compiled, constants = plan
        output = a.new_empty(shape[:2])
        stream = fx.Stream(torch.cuda.current_stream(device.index))
        compiled(a, b, output, *constants, stream)
        return output

    run._rdna_checked = checked
    return run


def remember_workspace(a, b, config, work_shape, projection, reduction):
    """Remember both split-K dispatches after validating one complete slab.

    A partial projection on its own must never enter the ordinary plan table.
    Cache only the two compiled functions and constants. Every call supplies
    fresh inputs, output, FP32 scratch, views and stream.
    """
    project, launch_args = projection
    reduce_k, reduce_args = reduction
    width = config.reduction_width
    shape = tuple(work_shape)

    def launch(x, weight, output, stream):
        partial = x.new_empty(shape, dtype=torch.float32)
        project(x, weight, partial, *launch_args, stream)
        reduce_k(partial.view(-1, width), output.view(-1, width), *reduce_args, stream)

    key = config, a.device, a.size(0), b.size(0), a.size(1), b.stride(0)
    _WORKSPACE_PLANS[key] = launch, ()


def projection_shape(a, b):
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.size(1) != b.size(1)
        or a.dtype != torch.bfloat16
        or b.dtype != a.dtype
        or not a.is_cuda
        or a.device != b.device
        or torch.version.hip is None
    ):
        raise ValueError("Expected BF16 [M,K] and [N,K] on one ROCm device")
    if _arch(a.device) not in (
        "gfx1151",
        "gfx1100",
        "gfx1201",
    ):
        raise ValueError("Unsupported RDNA architecture")
    if a.stride(0) != a.size(1) or any(
        t.stride(1) != 1
        or t.data_ptr() % 16
        or t.is_neg()
        or t.stride(0) < t.size(1)
        or t.stride(0) % 8
        for t in (a, b)
    ):
        raise ValueError("Expected aligned row-major inputs")
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        raise ValueError("This projection is for inference only")
    m, k = a.shape
    n = b.size(0)
    if min(m, n, k) <= 0:
        raise ValueError("Empty projection")
    return m, n, k


def slabs(a, b, c, bm, bn):
    # Each bounded BF16 buffer must stay below 2 GiB, including a partial tile.
    # A view of C retains the original pitch when weights need several launches.
    limit = 2**30 - 1
    m, n = c.shape
    k = a.size(1)
    pitch = b.stride(0)
    if max(bm * n, bm * k, bn * pitch) > limit:
        raise ValueError("One tile exceeds the buffer address range")
    rows = 1 << ((limit // max(n, k)).bit_length() - 1)
    rows = max(1, rows // bm) * bm
    cols = limit // pitch // bn * bn
    if m <= rows and n <= cols:
        # The full buffer fits. Avoid allocating views on eager calls.
        yield a, b, c
        return
    for row in range(0, m, rows):
        for col in range(0, n, cols):
            yield (
                a[row : row + rows],
                b[col : col + cols],
                c[row : row + rows, col : col + cols],
            )


def execute(
    launch,
    tensors,
    constants,
    stream,
    align_n,
    align_k,
    static_m=False,
    *,
    config=None,
    specialize=0,
):
    # Actual pitches can change between calls. Keep only their guaranteed
    # divisibility static. A dot kernel also unrolls its M loop.
    pitch_align = min(align_k, tensors[1].stride(0) & -tensors[1].stride(0))
    key = (launch, tensors[0].device, constants, align_n, align_k, pitch_align)
    if specialize:
        # Sliced B/C in multi-launch projections keep the original pitch.
        strides = tuple(t.stride() for t in tensors)
        sizes = (
            tuple(tuple(t.shape) for t in tensors)
            if specialize == 2
            else tensors[0].size(1)
        )
        key += (specialize, strides, sizes)
    if key not in _COMPILED:
        a, b, c = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
        if specialize == 1:
            a.mark_shape_dynamic(0, 1)
            b.mark_shape_dynamic(0, align_n)
            c.mark_shape_dynamic([0, 1], [1, align_n])
        elif not specialize:
            if static_m:
                a.mark_shape_dynamic(1, align_k)
                c.mark_shape_dynamic(1, align_n)
            else:
                a.mark_shape_dynamic([0, 1], [1, align_k])
                c.mark_shape_dynamic([0, 1], [1, align_n])
            b.mark_shape_dynamic([0, 1], [align_n, align_k])
            a.mark_stride_dynamic(0, align_k)
            b.mark_stride_dynamic(0, pitch_align)
            c.mark_stride_dynamic(0, align_n)
        # Live tensors would launch during compilation. Always execute once below.
        _COMPILED[key] = flyc.compile(
            launch, a, b, c, *constants, stream, compile_only=True
        )
    compiled = _COMPILED[key]
    compiled(*tensors, *constants, stream)
    if config is not None:
        a, b, c = tensors
        m, n = c.shape
        _PLANS[config, a.device, m, n, a.size(1), b.stride(0)] = compiled, constants
    return compiled, constants
