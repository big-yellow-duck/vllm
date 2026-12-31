"""R9700 BF16 kernels, loaded on demand by the shared worker extension."""


def select_config(arch, m, n, k, weight_stride, *, eager=False, source="vllm"):
    """Inspect the same routes used by the worker, including eager dispatch."""
    from integration import select_config as select

    return select(arch, m, n, k, weight_stride, eager=eager, source=source)
