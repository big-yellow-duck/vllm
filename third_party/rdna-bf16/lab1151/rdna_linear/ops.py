from lab1201.rdna_linear.stage_a import StageA, matmul_stage_a
from lab1201.rdna_linear.execute import reuse_launch as reuse_stage
from lab1100.rdna_linear.row_dot import RowDotConfig, matmul_row
from lab1100.rdna_linear.iterate import IterateConfig, matmul_iterate
from lab1100.rdna_linear.execute import reuse_launch as reuse_striped
from lab1100.rdna_linear.mixed import MixedConfig, matmul_mixed
from lab1100.rdna_linear.projection import (
    SplitKConfig,
    WMMAScheduleConfig,
    matmul_prefetch as matmul_shared,
)
from lab1100.rdna_linear.stripe import StripeConfig, matmul_stripe

from .execute import reuse_launch
from .projection import FixedConfig, PipelineConfig
from .projection import PanelConfig, PrefetchConfig, StreamConfig, matmul_prefetch
from .quadrant import QuadrantConfig, matmul_quadrant
from .vector_store import VectorStoreConfig, matmul_vector_store
from .dot import DotConfig, matmul_dot
from .resident import ResidentConfig, matmul_resident
from .group_dot import GroupDotConfig, matmul_group_dot
from .packed import PackedConfig, matmul_packed
from .split_dot import SplitDotConfig, matmul_split_dot
from .strip_down import StripDownConfig, matmul_strip_down
from .wave_k import WaveK, matmul_wave_k
from .local_k import LocalKConfig, SpreadConfig, matmul_local_k

from . import partial

from .head_dot import HeadDot, matmul as head_dot

KERNELS = {
    "compact_bf16_dot": (HeadDot, head_dot),
    "partial_down": (partial.StripDownConfig, partial.matmul_strip_down),
    "strip_down": (StripDownConfig, matmul_strip_down),
    "wave_k": (WaveK, matmul_wave_k),
    "quadrant": (QuadrantConfig, matmul_quadrant),
    "vector_store": (VectorStoreConfig, matmul_vector_store),
    "stage_a": (StageA, matmul_stage_a),
    "row_dot": (RowDotConfig, matmul_row),
    "iterate": (IterateConfig, matmul_iterate),
    "split_k": (SplitKConfig, matmul_shared),
    "wmma_schedule": (WMMAScheduleConfig, matmul_shared),
    "stripe": (StripeConfig, matmul_stripe),
    "mixed": (MixedConfig, matmul_mixed),
    "pipeline": (PipelineConfig, matmul_prefetch),
    "fixed": (FixedConfig, matmul_prefetch),
    "panel": (PanelConfig, matmul_prefetch),
    "stream": (StreamConfig, matmul_prefetch),
    "group_dot": (GroupDotConfig, matmul_group_dot),
    "packed": (PackedConfig, matmul_packed),
    "split_dot": (SplitDotConfig, matmul_split_dot),
    "resident": (ResidentConfig, matmul_resident),
    "prefetch": (PrefetchConfig, matmul_prefetch),
    "dot": (DotConfig, matmul_dot),
    "local_k": (LocalKConfig, matmul_local_k),
    "spread": (SpreadConfig, matmul_local_k),
}


def resolve(spec):
    typ, fn = KERNELS[spec["kernel"]]
    # Shared RDNA3 kernels write their compiled launch into the cache
    # owned by the module that compiled them.
    reuse = (
        reuse_stage
        if typ is StageA
        else reuse_striped
        if typ
        in (
            StripeConfig,
            MixedConfig,
            SplitKConfig,
            WMMAScheduleConfig,
            RowDotConfig,
            IterateConfig,
        )
        else reuse_launch
    )
    return reuse(fn), typ(**{k: v for k, v in spec.items() if k != "kernel"})
