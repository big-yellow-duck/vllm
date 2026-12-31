from lab1151.rdna_linear.execute import reuse_launch as reuse_quadrant
from lab1151.rdna_linear.quadrant import QuadrantConfig, matmul_quadrant

from .dot import DotConfig, matmul_dot
from .execute import reuse_launch
from .iterate import IterateConfig, matmul_iterate
from .local_k import LocalKConfig, matmul_local_k
from .mixed import MixedConfig, matmul_mixed
from .packed import PackedConfig, matmul_packed
from .projection import (
    FixedWmmaConfig,
    PipelineConfig,
    PrefetchConfig,
    SplitKConfig,
    StreamConfig,
    WMMAScheduleConfig,
    matmul_prefetch,
)
from .row_dot import RowDotConfig, matmul_row
from .split_dot import SplitDotConfig, matmul_split_dot
from .stripe import StripeConfig, matmul_stripe

from .xlane import XLane, matmul_xlane

from .interleave import PackedColumns, matmul_interleave

KERNELS = {
    "interleave": (PackedColumns, matmul_interleave),
    "quadrant": (QuadrantConfig, matmul_quadrant),
    "xlane": (XLane, matmul_xlane),
    "fixed_wmma": (FixedWmmaConfig, matmul_prefetch),
    "iterate": (IterateConfig, matmul_iterate),
    "row_dot": (RowDotConfig, matmul_row),
    "split_k": (SplitKConfig, matmul_prefetch),
    "wmma_schedule": (WMMAScheduleConfig, matmul_prefetch),
    "pipeline": (PipelineConfig, matmul_prefetch),
    "stripe": (StripeConfig, matmul_stripe),
    "mixed": (MixedConfig, matmul_mixed),
    "packed": (PackedConfig, matmul_packed),
    "stream": (StreamConfig, matmul_prefetch),
    "split_dot": (SplitDotConfig, matmul_split_dot),
    "prefetch": (PrefetchConfig, matmul_prefetch),
    "dot": (DotConfig, matmul_dot),
    "local_k": (LocalKConfig, matmul_local_k),
}


def resolve(spec):
    typ, fn = KERNELS[spec["kernel"]]
    # The quadrant kernel is shared with the APU selector. Its launch cache
    # belongs to the module that produced the specialization.
    wrapper = reuse_quadrant if typ is QuadrantConfig else reuse_launch
    return wrapper(fn), typ(**{k: v for k, v in spec.items() if k != "kernel"})
