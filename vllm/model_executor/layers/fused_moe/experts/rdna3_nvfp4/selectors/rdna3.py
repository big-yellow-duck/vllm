# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RDNA 3 MoE schedules measured on gfx1100."""

from dataclasses import replace

from ..config import BLOCK_M, WaveLayout
from ..types import DEFAULT_CONFIG, BatchedDot, DirectDot, ShapeConfig

# Weight streaming and 128-row cooperative tiles are local to the five
# measured geometries. Top-8 switches down above 96 routes per expert
# on average. Other geometries keep the portable configuration.
_BASE = replace(
    DEFAULT_CONFIG,
    mixed_rows=BLOCK_M,
    local_wave_routes=8192,
    long_rows=128,
    stream_weights=True,
    gate_wave=WaveLayout(paired=True, stream_weights=True),
    # Both projections can use up to two 48-row wave tiles per remainder.
    wave_tail_limit=2 * BLOCK_M,
)
_PAIRED_WAVE = WaveLayout(paired=True, stream_weights=True, waves=4)

# Both 2048-wide shapes fit a top-8 reduction in one wave.
# Use three-row tiles through 5/8 of a route per expert on average.
# A single wave handles up to four tiles in the five-row gate grid.
_H2048 = replace(
    _BASE,
    direct=DirectDot(waves=2, fused=True),
    gate_wave=_PAIRED_WAVE,
    sparse_gate_wave=_PAIRED_WAVE._replace(waves=8),
    stagger_gate_limit=48,
    down_wave=_PAIRED_WAVE._replace(transpose=True),
)

_GFX1100 = {
    # (hidden, intermediate, experts, top_k)
    (2048, 512, 256, 8): replace(
        _H2048,
        limits=(1, 4, 96, 3072),
        # The one-wave down projection has eight scale codes per lane.
        direct=DirectDot(waves=2, fused=True, compact_levels=True, fixed_strides=True),
        wave_gate_limit=7168,
        batched_dots=(
            BatchedDot(20, rows=3, short_rows=1, gate_waves=4),
            BatchedDot(96, rows=5, short_rows=3, gate_waves=1, gate_tiles_per_block=4),
        ),
    ),
    (2048, 768, 128, 8): replace(
        _H2048,
        limits=(2, 2, 64, 1536),
        wave_gate_limit=3712,
        batched_dots=(
            BatchedDot(10, rows=3, short_rows=1, gate_waves=4),
            BatchedDot(64, rows=5, short_rows=3, gate_waves=1, gate_tiles_per_block=4),
        ),
    ),
    (2304, 1152, 128, 8): replace(
        _BASE,
        limits=(1, 6, 32, 1536),
        down_wave=_PAIRED_WAVE,
        gate_steps=1,
        down_steps=1,
        direct=DirectDot(strip_panels=32, gate_unroll=3, down_unroll=9, waves=8),
        # Eight lanes cover nine K256 windows. Unroll three at a time.
        batched_dots=(
            BatchedDot(
                32, rows=3, short_rows=2, gate_steps=2, down_steps=2, gate_unroll=3
            ),
        ),
    ),
    (2560, 640, 512, 10): replace(
        _BASE,
        limits=(1, 8, 40, 1536),
        down_wave=WaveLayout(paired=True, transpose=True, waves=4),
        gate_steps=1,
        down_steps=1,
        direct=DirectDot(strip_panels=8, down_unroll=5, waves=8),
        # At most two three-row dot tiles per light expert at 41–96 tokens.
        batched_dots=(
            BatchedDot(
                96,
                rows=3,
                gate_steps=1,
                down_steps=2,
                light_limit=5,
                heavy_wave=_PAIRED_WAVE,
            ),
        ),
    ),
    (2816, 704, 128, 8): replace(
        _BASE,
        limits=(2, 8, 40, 1536),
        wave_gate_limit=1600,
        down_wave=_PAIRED_WAVE,
        sparse_down_wave=_PAIRED_WAVE._replace(unroll_full=True),
        gate_steps=1,
        down_steps=1,
        direct=DirectDot(strip_panels=8, gate_unroll=11, down_unroll=11, waves=8),
        batched_dots=(
            BatchedDot(80, short_rows=2, gate_steps=1, down_steps=1, light_limit=8),
        ),
    ),
}


def select_config(
    hidden: int, intermediate: int, experts: int, topk: int
) -> ShapeConfig:
    return _GFX1100.get((hidden, intermediate, experts, topk), DEFAULT_CONFIG)
