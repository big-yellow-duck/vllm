"""Public BF16 projection contracts and offline route discovery.

Importing this module never installs a worker or compiles a kernel.
"""

import argparse
import json

import torch

from . import (
    _ARCHES,
    _specs,
    functional_linear,
    gdn,
    hc,
    logits_capped,
    logits_fp32,
    shared,
    sink_mm,
)
from .hc import project as try_hc
from .shared import project as try_shared_mlp

__all__ = [
    "gemm",
    "sink_mm",
    "supported_epilogues",
    "supports_epilogue",
    "try_hc",
    "try_pair",
    "try_shared_mlp",
]

# Public operation -> epilogue -> existing measured caller. Do not combine
# ordinary and FP32 output routes even when M/N/K and pitch are identical.
_DENSE = {
    "vllm": {"none": "vllm"},
    "mm": {"none": "mm"},
    "linear": {"none": "functional", "fp32": "logits", "fp32_softcap_30": "capped"},
}
_PAIRS = {"gdn_pair": "gdn", "qsa_pair": "qsa"}
_OPERATIONS = (*_DENSE, *_PAIRS, hc.NAME, shared.NAME)
_STAGES = {"up": "swiglu_sigmoid", "down": "row_scale"}


def supported_epilogues(arch, operation, shape=None, *, eager=False, policy="auto"):
    """List measured contracts for a caller. Omit shape to query the union.

    Shape is the exact per-rank route key without the architecture prefix.
    For shared_mlp both stages use the merged gate/up key. For hc_up_mix
    the last field is the activation pitch. Registration, live tensor and
    capture checks still apply to every launch.
    """
    if not isinstance(arch, str) or not isinstance(operation, str):
        return ()
    arch = arch.split(":")[0]
    if arch not in _ARCHES or operation not in _OPERATIONS or type(eager) is not bool:
        return ()
    if policy not in ("auto", "throughput", "off"):
        return ()
    if shape is not None and (
        not isinstance(shape, tuple)
        or len(shape) != (6 if operation in _PAIRS else 4)
        or any(type(v) is not int or v <= 0 for v in shape)
    ):
        return ()

    def present(table):
        return bool(table) if shape is None else shape in table

    if operation in _DENSE:
        return tuple(
            name
            for name, source in _DENSE[operation].items()
            if present(_specs(arch, eager, source))
        )
    if operation == hc.NAME:
        return ("gated_mean",) if present(hc.specs(arch, eager)) else ()
    if eager:
        return ()
    if operation in _PAIRS:
        return ("none",) if present(gdn.specs(arch, _PAIRS[operation])) else ()
    plans = shared.specs(arch, policy=policy)
    rows = plans.values() if shape is None else (plans.get(shape, {}),)
    return tuple(
        name
        for stage, name in _STAGES.items()
        if any(r.get(stage) is not None for r in rows)
    )


def supports_epilogue(arch, operation, epilogue, shape, *, eager=False, policy="auto"):
    """Fail closed for a missing shape, unknown name or unmeasured configuration."""
    if shape is None or not isinstance(epilogue, str):
        return False
    return epilogue in supported_epilogues(
        arch, operation, shape, eager=eager, policy=policy
    )


def gemm(x, weight, *, epilogue="none"):
    """Bias-free linear projection. Preserve requested math on a worker miss."""
    if not isinstance(epilogue, str) or epilogue not in _DENSE["linear"]:
        raise ValueError(
            f"Unsupported linear epilogue {epilogue!r}. Expected one of {tuple(_DENSE['linear'])}"
        )
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("Expected X[M,K] and W[N,K]")
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.device != weight.device
    ):
        raise ValueError("Expected BF16 inputs on one device")
    if epilogue == "none":
        return functional_linear(x, weight)
    if not x.is_cuda:
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = torch.nn.functional.linear(x.float(), weight.float())
        return out if epilogue == "fp32" else 30.0 * torch.tanh(out / 30.0)
    return logits_fp32(x, weight) if epilogue == "fp32" else logits_capped(x, weight)


def try_pair(x, main, auxiliary, *, family, epilogue="none"):
    """Try a static module pair. None asks the caller to run both original layers."""
    if family not in ("gdn", "qsa") or epilogue != "none":
        return None
    return gdn.project(x, main, auxiliary, family=family)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=sorted(_ARCHES))
    parser.add_argument("--eager", action="store_true")
    parser.add_argument(
        "--policy", choices=("auto", "throughput", "off"), default="auto"
    )
    parser.add_argument("--operation", choices=_OPERATIONS)
    parser.add_argument("--shape", nargs="+", type=int)
    args = parser.parse_args()
    if args.shape and not args.operation:
        parser.error("--shape requires --operation")
    names = (args.operation,) if args.operation else _OPERATIONS
    print(
        json.dumps(
            {
                op: supported_epilogues(
                    args.arch,
                    op,
                    tuple(args.shape) if args.shape else None,
                    eager=args.eager,
                    policy=args.policy,
                )
                for op in names
            },
            indent=2,
        )
    )
