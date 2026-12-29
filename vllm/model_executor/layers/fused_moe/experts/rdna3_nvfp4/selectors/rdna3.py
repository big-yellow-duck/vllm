# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RDNA 3 MoE schedules measured on gfx1100."""

from dataclasses import replace

from ..config import BLOCK_M, WaveLayout
from ..types import DEFAULT_CONFIG, BatchedDot, DirectDot, ShapeConfig

# Only the five measured geometries stream weights and share cooperative
# tiles. The selector stores each height with its first token count.
_BASE = replace(
    DEFAULT_CONFIG,
    mixed_rows=BLOCK_M,
    balanced_wave_range=(40, 72),
    local_wave_routes=8192,
    long_rows=128,
    stream_weights=True,
    gate_wave=WaveLayout(paired=True, stream_weights=True),
    # Both projections can use up to two 48-row wave tiles per remainder.
    wave_tail_limit=2 * BLOCK_M,
)
_PAIRED_WAVE = WaveLayout(paired=True, stream_weights=True, waves=4)
_TRANSPOSED_DOWN = _PAIRED_WAVE._replace(transpose=True)

# Both 2048-wide shapes fit a top-8 reduction in one wave.
# When the projections first share a worklist, use a single 256-row
# tile for typical experts. Return to 128 rows as the average nears
# 256, then switch back at 960 route slots per expert.
# Use three-row tiles through 5/8 of a route per expert on average.
# A single wave handles up to four tiles in the five-row gate grid.
_H2048 = replace(
    _BASE,
    direct=DirectDot(waves=2, fused=True),
    gate_wave=_PAIRED_WAVE,
    sparse_gate_wave=_PAIRED_WAVE._replace(waves=1),
    stagger_gate_limit=96,
    # In early LONG, share tiles for experts with at least 224 routes
    # if the batch has enough of them to fill the cooperative grid.
    gate_prefix_min=224,
    down_wave=_TRANSPOSED_DOWN,
)

_GFX1100 = {
    # (hidden, intermediate, experts, top_k)
    (2048, 512, 256, 8): replace(
        _H2048,
        activation_table_min=3073,
        long_row_layouts=((5632, 256), (7169, 128), (30720, 256)),
        limits=(1, 4, 96, 3072),
        # The one-wave down projection has eight scale codes per lane.
        direct=DirectDot(waves=2, fused=True, compact_levels=True, fixed_strides=True),
        wave_gate_limit=5631,
        batched_dots=(
            BatchedDot(20, rows=3, short_rows=1, gate_waves=4),
            BatchedDot(96, rows=5, short_rows=3, gate_waves=1, gate_tiles_per_block=4),
        ),
    ),
    (2048, 768, 128, 8): replace(
        _H2048,
        activation_table_min=1537,
        long_row_layouts=((2816, 256), (3713, 128), (15360, 256)),
        limits=(2, 2, 64, 1536),
        wave_gate_limit=2815,
        batched_dots=(
            BatchedDot(10, rows=3, short_rows=1, gate_waves=4),
            BatchedDot(64, rows=5, short_rows=3, gate_waves=1, gate_tiles_per_block=4),
        ),
    ),
    (2304, 1152, 128, 8): replace(
        _BASE,
        long_row_layouts=((7168, 256),),
        activation_table_min=512,
        limits=(1, 6, 32, 1536),
        down_wave=_PAIRED_WAVE,
        mixed_down_layouts=((384, _TRANSPOSED_DOWN),),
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
        # At top-10 over 512 experts, use a single 192- or 320-row
        # tile near those densities. Between and above those ranges,
        # use two main tiles near 384, 512 and 640 routes per expert.
        long_row_layouts=tuple(
            ((density * 512 + 9) // 10, rows)
            for density, rows in (
                (176, 192),
                (232, 256),
                (296, 320),
                (352, 192),
                (448, 256),
                (576, 320),
                (672, 256),
            )
        ),
        activation_table_min=7168,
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
        long_row_layouts=((15360, 256),),
        activation_table_min=1601,
        limits=(2, 8, 40, 1536),
        wave_gate_limit=1600,
        down_wave=_PAIRED_WAVE,
        # Keep the 704-wide weights cached for the first transposed tiles.
        mixed_down_layouts=(
            (1, _PAIRED_WAVE._replace(unroll_full=True)),
            (257, _PAIRED_WAVE),
            (384, _TRANSPOSED_DOWN._replace(stream_weights=False)),
            (896, _TRANSPOSED_DOWN),
        ),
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
