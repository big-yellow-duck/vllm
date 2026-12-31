from lab1100.rdna_linear.execute import reuse_launch as reuse_split
from lab1100.rdna_linear.projection import SplitKConfig, matmul_prefetch as matmul_split
from lab1151.rdna_linear.execute import reuse_launch as reuse_quadrant
from lab1151.rdna_linear.quadrant import QuadrantConfig, matmul_quadrant

from .dot import DotConfig, matmul_dot
from .execute import reuse_launch
from .group_dot import GroupDotConfig, matmul_group_dot
from .kernel import Config, matmul_bf16
from .local_k import LocalKConfig, matmul_local_k
from .packed import PackedConfig, matmul_packed
from .projection import PrefetchConfig, matmul_prefetch
from .resident import Resident, matmul_resident
from .stage_a import StageA, matmul_stage_a
from .stream_b import StreamB, matmul_stream_b

KERNELS = {
    "split_k": (SplitKConfig, matmul_split),
    "quadrant": (QuadrantConfig, matmul_quadrant),
    "stage_a": (StageA, matmul_stage_a),
    "packed": (PackedConfig, matmul_packed),
    "group_dot": (GroupDotConfig, matmul_group_dot),
    "resident": (Resident, matmul_resident),
    "stream_b": (StreamB, matmul_stream_b),
    "wmma": (Config, matmul_bf16),
    "prefetch": (PrefetchConfig, matmul_prefetch),
    "dot": (DotConfig, matmul_dot),
    "local_k": (LocalKConfig, matmul_local_k),
}


def resolve(spec):
    typ, fn = KERNELS[spec["kernel"]]
    # The three modules compile into distinct caches. In particular, split-K
    # must remember the partial and reduction launches as one operation.
    reuse = {SplitKConfig: reuse_split, QuadrantConfig: reuse_quadrant}.get(
        typ, reuse_launch
    )
    fn = reuse(fn)
    return fn, typ(**{k: v for k, v in spec.items() if k != "kernel"})
