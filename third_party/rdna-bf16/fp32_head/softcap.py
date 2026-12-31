"""FP32 projection with Inkling 2's fixed 30*tanh(x/30) epilogue."""

from dataclasses import dataclass
from .ops import FP32WMMA, matmul_prefetch, reuse_launch


@dataclass(frozen=True)
class CappedWMMA(FP32WMMA):
    softcap_30 = True
    fast_cap: bool = False

    def __post_init__(self):
        if type(self.fast_cap) is not bool:
            raise ValueError("fast_cap must be a boolean")


KERNELS = {"capped_wmma": (CappedWMMA, matmul_prefetch)}


def resolve(spec):
    typ, fn = KERNELS[spec["kernel"]]
    return reuse_launch(fn), typ(**{k: v for k, v in spec.items() if k != "kernel"})
