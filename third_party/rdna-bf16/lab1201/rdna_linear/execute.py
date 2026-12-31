"""Shared launch rules for dynamic RDNA projection kernels."""

from functools import cache, wraps

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

_COMPILED = {}
_PLANS = {}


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
        plan = _PLANS.get((config, dev, m, n, k, b.stride(0)))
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
        # Only Dispatcher uses this after validating the exact shape,
        # device, dtype and strides. Public callers still go through run.
        dev = a.device
        plan = _PLANS.get((config, dev, *shape))
        if plan is None:
            return project(a, b, config)
        compiled, constants = plan
        c = a.new_empty(shape[:2])
        compiled(a, b, c, *constants, fx.Stream(torch.cuda.current_stream(dev.index)))
        return c

    run._rdna_checked = checked
    return run


def remember_single_slab(a, b, config, compiled, constants):
    """Remember a complete projection. Sliced buffers never enter this cache."""
    _PLANS[config, a.device, a.size(0), b.size(0), a.size(1), b.stride(0)] = (
        compiled,
        constants,
    )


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
    launch, tensors, constants, stream, align_n, align_k, static_m=False, *, config=None
):
    # Actual pitches can change between calls. Keep only their guaranteed
    # divisibility static. A dot kernel also unrolls its M loop.
    pitch_align = min(align_k, tensors[1].stride(0) & -tensors[1].stride(0))
    key = (launch, tensors[0].device, constants, align_n, align_k, pitch_align)
    if key not in _COMPILED:
        a, b, c = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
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
        remember_single_slab(a, b, config, compiled, constants)
