# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RDNA 3.5 MoE schedules measured on gfx1151."""

from ..config import BLOCK_M
from ..types import DEFAULT_CONFIG, ShapeConfig

_GFX1151 = {
    # (hidden, intermediate, experts, top_k)
    (2048, 512, 256, 2): ShapeConfig((3, 48, 128, 1536)),
    (2048, 512, 256, 8): ShapeConfig(
        (3, 12, 128, 639),
        mixed_rows=BLOCK_M,
        wave_gate_limit=2048,
        cooperative_route_limit=36608,
    ),
    (2048, 512, 256, 16): ShapeConfig((3, 12, 96, 1536)),
    (2048, 512, 512, 8): ShapeConfig((3, 12, 128, 1536)),
    (2048, 768, 128, 8): ShapeConfig(
        (3, 12, 104, 319), mixed_rows=BLOCK_M, wave_gate_limit=1280
    ),
    (2304, 1152, 128, 8): ShapeConfig(
        (2, 8, 20, 448),
        mixed_rows=BLOCK_M,
        wave_gate_limit=1280,
        large_rows=128,
        gate_steps=1,
        down_steps=2,
        batched_steps=1,
    ),
    (2560, 640, 512, 10): ShapeConfig(
        (3, 12, 63, 1023),
        mixed_rows=BLOCK_M,
        wave_gate_limit=2304,
        gate_steps=1,
        down_steps=2,
    ),
    (2816, 704, 128, 8): ShapeConfig(
        (3, 12, 48, 255),
        mixed_rows=BLOCK_M,
        wave_gate_limit=1280,
        gate_steps=1,
        down_steps=1,
        batched_steps=1,
    ),
}


def select_config(
    hidden: int, intermediate: int, experts: int, topk: int
) -> ShapeConfig:
    return _GFX1151.get((hidden, intermediate, experts, topk), DEFAULT_CONFIG)
