# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from dataclasses import dataclass
from functools import cache, lru_cache

import torch

from .config import (
    MAX_LOCAL_ROUTES,
    MMA,
    PALETTE_WORDS,
    SCALE_CODES,
    WAVE,
    DotLayout,
    WaveLayout,
    dot_layout,
    full_dot_grid,
)
from .selector import select_config
from .types import DirectDot, Schedule


def _tile_capacity(routes: int, experts: int, block_m: int) -> int:
    # sum(ceil(M_e/BM)) <= ceil(sum(M_e)/BM) + active_experts - 1.
    return max(0, min(routes, math.ceil(routes / block_m) + min(experts, routes) - 1))


def _shared_capacity(routes: int, experts: int, rows: int, first: int = 1) -> int:
    # Spend the minimum live row count on the first tile of as many
    # experts as possible. Additional tiles need a full group of rows.
    active = min(routes // first, experts)
    return active + (routes - active * first) // rows


def _local_threads(
    routes: int, experts: int, schedule: Schedule, gate_rows: int, wave_limit: int
) -> int:
    if schedule in (Schedule.STRIPS, Schedule.LONG) or experts >= MAX_LOCAL_ROUTES:
        return 0
    if schedule is Schedule.MIXED and not gate_rows and routes <= wave_limit:
        # Up to 16 routes per thread on the measured gfx1100 shapes.
        return WAVE * math.ceil(max(experts, 512) / WAVE)
    # Each thread can count one route. With fewer than 1024 experts the
    # number of descriptors still fits in 10 bits at 1024 routes.
    if routes <= MAX_LOCAL_ROUTES:
        return WAVE * math.ceil(max(routes, experts) / WAVE)
    return 0


def _metadata_shapes(
    routes: int,
    experts: int,
    schedule: Schedule,
    rows: int,
    gate_rows: int,
    shared_limit: int,
    local_threads: int,
    prefix: bool,
) -> dict[str, tuple[int, ...]]:
    if schedule is Schedule.STRIPS:
        return {"palette": (2 * min(experts, routes), SCALE_CODES, PALETTE_WORDS)}

    def descriptors(rows: int) -> tuple[int, int]:
        if not gate_rows:
            return (_shared_capacity(routes, experts, rows), 3)
        return (_tile_capacity(routes, experts, rows), 3)

    split_tail = schedule is Schedule.LONG and not shared_limit
    counters = 2 + bool(gate_rows) + split_tail + prefix
    # Place the 128-bit palette first to keep it aligned.
    spec = {
        "palette": (2 * experts, SCALE_CODES, PALETTE_WORDS),
        "sorted_ids": (routes,),
        "tiles": descriptors(rows),
        "total": (counters,),
    }
    if schedule is Schedule.LONG and shared_limit:
        # The final main tile of each expert needs shared_limit + 1
        # live rows. Its short remainder cannot exceed shared_limit.
        main = _shared_capacity(routes, experts, rows, shared_limit + 1)
        tails = _shared_capacity(routes, experts, gate_rows)
        spec["tiles"] = (max(1, main), 3)
        spec["gate_tiles"] = (
            min(tails, experts * math.ceil(shared_limit / gate_rows)),
            3,
        )
    elif gate_rows and schedule in (Schedule.BATCHED, Schedule.LONG):
        spec["gate_tiles"] = descriptors(gate_rows)
    elif schedule is Schedule.MIXED and gate_rows:
        # Each active expert gets a first tile for one route. Each
        # additional descriptor requires another gate_rows routes.
        light_tiles = min(routes, experts)
        if shared_limit > gate_rows:
            light_tiles += (routes - light_tiles) // gate_rows
        spec["light"] = (light_tiles, 3)
        if shared_limit and rows > 2 * shared_limit:
            # Each heavy expert has at least limit + 1 rows. Even a
            # one-row tail follows a full tile of at least 2*limit + 1.
            bound = max(1, routes // (shared_limit + 1))
            spec["tiles"] = (min(spec["tiles"][0], bound), 3)
    if split_tail:
        # Prefix sharing can assign up to two 48-row waves to a down tail.
        spec["short_down"] = (experts * (2 if prefix else 1), 3)
        if prefix:
            # Every main tile has at least gate_rows + 1 live rows.
            # At most one tile per expert can be partial.
            capacity = _shared_capacity(routes, experts, rows, gate_rows + 1)
            spec["tiles"] = (max(1, capacity), 3)
    if not local_threads:
        spec.update(dict.fromkeys(("counts", "offsets", "cursors"), (experts,)))
    return spec


@dataclass(frozen=True)
class WorkspacePlan:
    schedule: Schedule
    strip_panels: int
    direct: DirectDot
    stream_weights: bool
    activation_table: bool
    balance_waves: bool
    gate_wave: WaveLayout
    down_wave: WaveLayout
    rows: int
    gate_rows: int
    gate_prefix: tuple[int, int] | None
    light_limit: int
    light_down: bool
    local_threads: int
    gate_stride: int
    gate_dot: DotLayout
    down_dot: DotLayout
    routes: int
    hidden: int
    intermediate: int
    metadata: tuple[tuple[str, tuple[int, ...], int], ...]

    @property
    def fused_direct(self) -> bool:
        return self.schedule is Schedule.STRIPS and self.direct.fused

    @property
    def direct_order(self) -> bool:
        return self.schedule is Schedule.STRIPS and not self.strip_panels

    @property
    def shared_dots(self) -> bool:
        return self.schedule is Schedule.BATCHED and not self.gate_rows

    @property
    def shared_tail(self) -> bool:
        return self.schedule is Schedule.LONG and self.light_limit > 0

    @property
    def shared_gate(self) -> bool:
        # During the overlap, the gate consumes only a prefix of the main list.
        return self.shared_tail or self.gate_prefix is not None

    @property
    def shapes(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if self.fused_direct:
            # Down writes the final output, which can alias workspace13.
            return (0,), (self.routes, self.intermediate)
        # The BF16 contribution buffer is followed by int32 descriptors.
        words = sum(count for _, _, count in self.metadata)
        return (self.routes, self.intermediate), (
            self.routes * self.hidden + 2 * words,
        )

    def views(
        self, activated: torch.Tensor, workspace: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if self.fused_direct:
            return {"activated": workspace.view(self.routes, self.intermediate)}
        end = self.routes * self.hidden
        storage = {
            "activated": activated.view(self.routes, self.intermediate),
            "parts": workspace[:end].view(self.routes, self.hidden),
        }
        metadata = workspace[end:].view(torch.int32)
        for name, shape, count in self.metadata:
            storage[name] = metadata[:count].view(shape)
            metadata = metadata[count:]
        return storage


@cache
def _device_arch(device: int) -> str:
    return torch.cuda.get_device_properties(device).gcnArchName.partition(":")[0]


def workspace_plan(
    tokens: int, topk: int, experts: int, hidden: int, intermediate: int
) -> WorkspacePlan:
    return _workspace_plan(
        tokens,
        topk,
        experts,
        hidden,
        intermediate,
        _device_arch(torch.accelerator.current_device_index()),
    )


@lru_cache(maxsize=512)
def _workspace_plan(
    tokens: int, topk: int, experts: int, hidden: int, intermediate: int, arch: str
) -> WorkspacePlan:
    """Plan scratch storage without retaining any device tensors."""
    routes = tokens * topk
    if max(routes * hidden, routes * intermediate, hidden * intermediate) >= 2**31:
        raise ValueError(
            "RDNA 3 NVFP4 MoE requires signed 32-bit intra-expert and workspace indices"
        )
    config = select_config(hidden, intermediate, experts, topk, arch=arch)
    schedule = config.schedule(tokens)
    strip_panels = (
        config.direct.strip_panels
        if schedule is Schedule.STRIPS and not config.direct_order(tokens)
        else 0
    )
    rows = config.block_rows(schedule, tokens)
    gate_rows = config.gate_rows(schedule, tokens, routes, experts)
    sparse = routes <= MMA * experts
    gate_wave = (
        config.sparse_gate_wave
        if sparse and config.sparse_gate_wave
        else config.gate_wave
    )
    if schedule is Schedule.MIXED and routes <= config.stagger_gate_limit * experts:
        gate_wave = gate_wave._replace(stagger_k=True)
    down_wave = config.down_wave
    gate_prefix = None
    if (
        schedule is Schedule.LONG
        and tokens <= config.wave_gate_limit
        and config.gate_prefix_min
    ):
        # Small cooperative grids cost more than they save. Only share
        # the prefix if its tiles can hold at least one third of all
        # route slots. The GPU checks the tile count on each replay.
        gate_prefix = (config.gate_prefix_min, math.ceil(routes / (3 * rows)))
    light_limit = gate_rows if schedule is Schedule.MIXED else 0
    if schedule is Schedule.LONG and tokens > config.wave_gate_limit:
        light_limit = config.wave_tail_limit
    dot = next((d for d in config.batched_dots if tokens <= d.limit), None)
    dot_down = False
    light_down = False
    gate_stride = (
        16
        if schedule is Schedule.MIXED
        and gate_rows
        and not full_dot_grid(routes, experts)
        else 0
    )
    gate_unroll = down_unroll = 1
    gate_waves = down_waves = 1
    short_rows = 0
    if dot is not None and schedule in (Schedule.BATCHED, Schedule.MIXED):
        dot_down = True
        gate_waves, down_waves = dot.gate_waves, dot.down_waves
        gate_unroll = dot.gate_unroll
        short_rows = dot.short_rows
        gate_steps, down_steps = dot.gate_steps, dot.down_steps
        if schedule is Schedule.BATCHED:
            rows, gate_rows = dot.rows, 0
            if dot.gate_tiles_per_block > 1:
                capacity = _shared_capacity(routes, experts, rows)
                gate_stride = math.ceil(capacity / dot.gate_tiles_per_block)
        else:
            light_down = True
            gate_rows = dot.rows
            light_limit = dot.light_limit or dot.rows
            if dot.heavy_wave is not None:
                gate_wave = down_wave = dot.heavy_wave
    else:
        gate_steps = (
            config.batched_steps if schedule is Schedule.BATCHED else config.gate_steps
        )
        down_steps = config.down_steps
        if schedule is Schedule.STRIPS:
            gate_unroll = config.direct.gate_unroll
            down_unroll = config.direct.down_unroll
            gate_waves = down_waves = config.direct.waves
        elif schedule is Schedule.MIXED:
            for start, layout in config.mixed_down_layouts:
                if tokens < start:
                    break
                down_wave = layout
    local_threads = _local_threads(
        routes, experts, schedule, gate_rows, config.local_wave_routes
    )
    fused_direct = config.direct.fused and schedule is Schedule.STRIPS
    shapes = (
        {}
        if fused_direct
        else _metadata_shapes(
            routes,
            experts,
            schedule,
            rows,
            gate_rows,
            light_limit if light_down or schedule is Schedule.LONG else 0,
            local_threads,
            gate_prefix is not None,
        )
    )
    window = config.balanced_wave_range
    return WorkspacePlan(
        schedule=schedule,
        strip_panels=strip_panels,
        direct=config.direct,
        stream_weights=config.stream_weights,
        # Grouped dot products use the inline activation.
        activation_table=0 < config.activation_table_min <= tokens
        and (
            schedule is Schedule.LONG or (schedule is Schedule.MIXED and not gate_rows)
        ),
        balance_waves=window is not None
        and window[0] * experts <= routes <= window[1] * experts,
        gate_wave=gate_wave,
        down_wave=down_wave,
        light_limit=light_limit,
        light_down=light_down,
        local_threads=local_threads,
        gate_stride=gate_stride,
        gate_prefix=gate_prefix,
        rows=rows,
        gate_rows=gate_rows,
        gate_dot=dot_layout(
            hidden,
            True,
            gate_steps,
            unroll=gate_unroll,
            waves=gate_waves,
            short_rows=short_rows,
            stream_weights=config.stream_weights,
        ),
        down_dot=dot_layout(
            intermediate,
            False,
            down_steps,
            unroll=down_unroll,
            waves=1 if fused_direct else down_waves,
            short_rows=short_rows,
            # Fused down addresses different experts in the same wave.
            # Buffer descriptors require a wave-uniform base pointer.
            stream_weights=config.stream_weights and not fused_direct,
            shared=dot_down or fused_direct,
        ),
        routes=routes,
        hidden=hidden,
        intermediate=intermediate,
        metadata=tuple(
            (name, shape, math.prod(shape)) for name, shape in shapes.items()
        ),
    )
