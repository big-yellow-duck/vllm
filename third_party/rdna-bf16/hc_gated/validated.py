"""Cached launches for validated HCDispatcher routes only.

Keep the general public entry points unchanged. The dispatcher owns the
shape, pitch and device checks on every call. This wrapper may be installed
only in an HCDispatcher table keyed by that exact validated shape.
"""

import flydsl.expr as fx
import torch

from hc_gated import dot, wmma


def _within_dispatcher(device, shape, plan):
    op, cfg = plan
    m, n, k, pitch = shape
    if (n, k) != (8192, 256) or pitch not in (256, 272):
        raise ValueError("Invalid HC shape")
    if device.type != "cuda" or device.index is None:
        raise ValueError("Expected an indexed ROCm device")
    if op is dot.matmul:
        args = dot._constants(m, cfg)
    else:
        if op is wmma.matmul:
            module = wmma
        else:
            from . import split

            if op is split.matmul:
                module = split
            else:
                from . import subwave

                if op is not subwave.matmul:
                    raise ValueError("Unknown HC implementation")
                module = subwave
        args = module.parameters(m, cfg)
    # For external SiLU the projected operand always comes from the
    # contiguous activation produced by the original vLLM operation.
    stride = pitch if cfg.silu else 256
    key = (device, m, stride, cfg)
    output_shape = (m, 2048)
    compiled = None

    def checked(a, b, x, actual):
        nonlocal compiled
        if actual is not cfg:
            raise RuntimeError("Mismatched configuration")
        if not cfg.silu and (
            a.device != device
            or a.dtype != torch.bfloat16
            or a.layout != torch.strided
            or a.shape != (m, 256)
            or a.stride() != (256, 1)
            or a.data_ptr() % 16
            or a.is_neg()
        ):
            return op(a, b, x, actual)
        if compiled is None:
            # The slow call carries all original input/capture checks and
            # issues exactly one launch while populating the ordinary cache.
            y = op(a, b, x, cfg)
            if op is dot.matmul:
                compiled = dot._COMPILED[key]
            else:
                code, constants = module._PLANS[key]
                if args != constants:
                    raise RuntimeError("HC launch signature changed")
                compiled = code
            return y
        y = a.new_empty(output_shape)
        stream = fx.Stream(torch.cuda.current_stream(device.index))
        compiled(a, b, x, y, *args, stream)
        return y

    return checked, cfg


def bind(device, graph, eager):
    """Return private plan dictionaries for one HCDispatcher.

    A common graph and eager plan must retain its identity. Otherwise the
    dispatcher's dry run would unnecessarily issue both paths.
    """
    cache = {}

    def wrap(table):
        result = {}
        for shape, plan in table.items():
            key = (shape, plan)
            if key not in cache:
                cache[key] = _within_dispatcher(device, shape, plan)
            result[shape] = cache[key]
        return result

    return wrap(graph), wrap(eager)
