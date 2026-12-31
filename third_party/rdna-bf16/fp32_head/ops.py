"""Inkling 2 unembedding with BF16 operands, FP32 accumulation and FP32 output.

Use the shared dot, packed and WMMA implementations from lab1151. The
configuration types and compiled kernels are disjoint from BF16 output.
"""

from dataclasses import dataclass
from lab1151.rdna_linear.execute import reuse_launch
from lab1151.rdna_linear.dot import DotConfig, matmul_dot
from lab1151.rdna_linear.packed import PackedConfig, matmul_packed
from lab1151.rdna_linear.projection import StreamConfig, matmul_prefetch


@dataclass(frozen=True)
class FP32Dot(DotConfig):
    output_fp32 = True


@dataclass(frozen=True)
class FP32Packed(PackedConfig):
    output_fp32 = True


@dataclass(frozen=True)
class FP32WMMA(StreamConfig):
    output_fp32 = True
    left_cache_modifier: int = 0
    store_cache: int = 3
    specialize: int = 0


KERNELS = {
    "head_dot": (FP32Dot, matmul_dot),
    "head_packed": (FP32Packed, matmul_packed),
    "head_wmma": (FP32WMMA, matmul_prefetch),
}


def resolve(spec):
    typ, fn = KERNELS[spec["kernel"]]
    return reuse_launch(fn), typ(**{k: v for k, v in spec.items() if k != "kernel"})
