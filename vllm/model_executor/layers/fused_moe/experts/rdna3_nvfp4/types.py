# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from enum import Enum, auto

from .config import BLOCK, BLOCK_M, DOT_ROWS, MMA, WaveLayout


class Schedule(Enum):
    STRIPS = auto()
    BATCHED = auto()
    MIXED = auto()
    LONG = auto()


@dataclass(frozen=True)
class DirectDot:
    """Route order, K loops and scale handling in STRIPS."""

    # Number of column panels before switching routes in striped order.
    strip_panels: int = 64
    gate_unroll: int = 1
    down_unroll: int = 1
    # Waves sharing one decode table in LDS, or one for a private lookup.
    waves: int = 1
    # Produce scale values in the projection and sum the slots in down.
    fused: bool = False
    compact_levels: bool = False
    # Use static tensor layouts for kernels specialized on the route count.
    fixed_strides: bool = False


@dataclass(frozen=True)
class BatchedDot:
    """Share dot tiles between projections through the given token count.

    In MIXED only experts with up to light_limit routes take this path.
    The other experts share a matrix worklist. An optional heavy_wave
    overrides the matrix layout of both projections for these batches.
    """

    limit: int
    rows: int = DOT_ROWS
    # Use a shorter inner loop for sparse tiles without a second worklist.
    short_rows: int = 0
    gate_waves: int = 8
    down_waves: int = 8
    gate_steps: int = 4
    down_steps: int = 4
    gate_unroll: int = 1
    light_limit: int = 0
    heavy_wave: WaveLayout | None = None
    # Single-wave gate blocks can iterate over the descriptor list.
    gate_tiles_per_block: int = 1


@dataclass(frozen=True)
class ShapeConfig:
    # limits[0] selects direct route-major block order inside STRIPS.
    # limits[1:] are inclusive token limits for STRIPS, BATCHED and MIXED;
    # later tokens use LONG.
    limits: tuple[int, int, int, int]
    mixed_rows: int = MMA
    # With a single matrix list, a workgroup can index several routes per thread.
    local_wave_routes: int = 0
    # Main down tile in LONG. Short tails retain their own worklist.
    long_rows: int = BLOCK
    # LONG can switch down to cooperative tiles before the gate.
    wave_gate_limit: int = 0
    # Minimum routes per expert for sharing the first cooperative
    # tiles with gate/up while that projection still has a wave list.
    gate_prefix_min: int = 0
    # In LONG, route short remainders through paired waves on both projections.
    wave_tail_limit: int = 0
    # Maximum route count that keeps the 128-row cooperative gate; zero means
    # 128 per expert.
    cooperative_route_limit: int = 0
    # LONG gate height above cooperative_route_limit.
    large_rows: int = 96
    # K16 groups per dot lane. BATCHED also covers busy experts.
    gate_steps: int = 4
    down_steps: int = 4
    batched_steps: int = 4
    # Use the first entry that covers the batch. In MIXED, share matrix
    # tiles for all experts once the last entry expires.
    batched_dots: tuple[BatchedDot, ...] = ()
    direct: DirectDot = DirectDot()
    stream_weights: bool = False
    gate_wave: WaveLayout = WaveLayout()
    sparse_gate_wave: WaveLayout | None = None
    # Highest average route count for staggered gate reads.
    stagger_gate_limit: int = 0
    down_wave: WaveLayout = WaveLayout()
    # Average routes per expert where two 32-row waves can replace 48 + 16.
    balanced_wave_range: tuple[int, int] | None = None
    # First token count that amortizes a full BF16 activation table.
    activation_table_min: int = 0
    # LONG main tile heights in ascending order of their first token count.
    long_row_layouts: tuple[tuple[int, int], ...] = ()
    # MIXED down layouts in ascending order of their first token count.
    mixed_down_layouts: tuple[tuple[int, WaveLayout], ...] = ()

    def schedule(self, tokens: int) -> Schedule:
        for upper, schedule in zip(self.limits[1:], Schedule):
            if tokens <= upper:
                return schedule
        return Schedule.LONG

    def direct_order(self, tokens: int) -> bool:
        return tokens <= self.limits[0]

    def block_rows(self, schedule: Schedule, tokens: int = 0) -> int:
        if schedule is Schedule.LONG:
            rows = self.long_rows
            for start, height in self.long_row_layouts:
                if tokens < start:
                    break
                rows = height
            return rows
        if schedule is Schedule.MIXED:
            return self.mixed_rows
        return MMA

    def gate_rows(
        self, schedule: Schedule, tokens: int, routes: int, experts: int
    ) -> int:
        # Zero means the gate needs no separate descriptor list.
        # After the final batched dot choice, both projections share one
        # matrix list. An active mixed dot choice fills in its own row count.
        if schedule is Schedule.MIXED and self.batched_dots:
            return 0
        if schedule in (Schedule.BATCHED, Schedule.MIXED):
            return DOT_ROWS
        if schedule is Schedule.LONG:
            if tokens <= self.wave_gate_limit or self.wave_tail_limit:
                return BLOCK_M
            limit = self.cooperative_route_limit or 128 * experts
            return 128 if routes <= limit else self.large_rows
        return 0


DEFAULT_CONFIG = ShapeConfig((3, 12, 128, 1536))
