"""gfx1151 kernels for the RDNA BF16 worker. Use integration for actual dispatch."""


def select_config(arch, m, n, k, weight_stride, *, source="vllm", eager=False):
    """Look up a measured route for this lab. Other architectures return None."""
    if arch.split(":")[0] != "gfx1151":
        return None
    from integration import select_config as select

    return select(arch, m, n, k, weight_stride, source=source, eager=eager)
