# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from enum import Enum, auto

WAVE = 32
THREADS = 128
MMA = 16
GROUP_K = 16
DOT_ROWS = 4
DOT_LIMIT = 4
BLOCK_M = 2 * MMA
BLOCK = 64
GATE_M = 96
TAIL_ROWS = 2 * MMA


class Config(Enum):
    DIRECT = auto()
    STRIPS = auto()
    BATCHED = auto()
    MIXED = auto()
    MEDIUM = auto()
    LONG = auto()


# Inclusive token limits measured at H=2048, E=256, I=512, S=8.
POLICY = (
    (3, Config.DIRECT),
    (12, Config.STRIPS),
    (128, Config.BATCHED),
    (512, Config.MIXED),
    (1536, Config.MEDIUM),
    (None, Config.LONG),
)


def select_config(tokens: int) -> Config:
    for upper, schedule in POLICY:
        if upper is None or tokens <= upper:
            return schedule
    raise AssertionError("The final bucket must be open-ended")


def tile_capacity(routes, experts, block_m):
    # sum(ceil(M_e/BM)) <= ceil(sum(M_e)/BM) + active_experts - 1.
    return max(0, min(routes, math.ceil(routes / block_m) + min(experts, routes) - 1))


def _block_rows(config):
    if config is Config.LONG:
        return BLOCK
    if config is Config.MEDIUM:
        return BLOCK_M
    return MMA


def metadata_shapes(
    routes: int, experts: int, config: Config
) -> dict[str, tuple[int, ...]]:
    if config in (Config.DIRECT, Config.STRIPS):
        return {"palette": (2 * min(experts, routes), 256, 4)}

    def descriptors(rows: int) -> tuple[int, int]:
        return (tile_capacity(routes, experts, rows), 3)

    counters = 4 if config is Config.LONG else 2 if config is Config.MEDIUM else 3
    # Place the 128-bit palette first to keep it aligned.
    spec = {
        "palette": (2 * experts, 256, 4),
        "sorted_ids": (routes,),
        "tiles": descriptors(_block_rows(config)),
        "total": (counters,),
    }
    if config is Config.BATCHED:
        spec["gate_tiles"] = descriptors(DOT_ROWS)
    elif config is Config.MIXED:
        spec["light"] = (min(routes, experts), 3)
    elif config is Config.LONG:
        spec["gate_tiles"] = descriptors(GATE_M)
        spec["short_down"] = (experts, 3)
    if routes > 1024 or config is Config.LONG:
        spec.update(dict.fromkeys(("counts", "offsets", "cursors"), (experts,)))
    return spec
