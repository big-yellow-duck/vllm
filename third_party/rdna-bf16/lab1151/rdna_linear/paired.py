"""gfx1151 gated projection pair routes, with shared kernels as fallback."""

from lab1100.rdna_linear.paired import prepare as common


def prepare(shape, spec):
    kind = spec["config"]["kernel"]
    if kind == "interleaved_waves":
        from .interleave import prepare as custom

        return custom(shape, spec)
    if kind == "staggered_pair":
        from .split_order import prepare as custom

        return custom(shape, spec)
    return common(shape, spec)
