# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from typing import NamedTuple


class Activation(NamedTuple):
    """Compile-time parameters for gate/up. Down is ungated."""

    name: str
    beta: float = 0.0
    linear_beta: float = 0.0
    lookup: bool = False


DOWN = Activation("down")
BF16_VALUES = 1 << 16
SCALE_CODES = 256
PALETTE_WORDS = 4
MAX_LOCAL_ROUTES = 1024
WAVE = 32
THREADS = 128
MMA = 16
GROUP_K = 16
DOT_ROWS = 4
BLOCK_M = 3 * MMA
BLOCK = 64
TAIL_ROWS = 2 * MMA


def situ_config_error(beta: float | None, linear_beta: float | None) -> str | None:
    if beta is None or not math.isfinite(beta) or beta <= 0:
        return "SiTU requires a positive finite activation_situ_beta"
    if linear_beta is not None and not math.isfinite(linear_beta):
        return "SiTU requires a finite activation_situ_linear_beta when provided"
    return None


# Keep the scale keys and palette cached when streaming packed weights.
DLC = 4


class WaveLayout(NamedTuple):
    paired: bool = False
    stream_weights: bool = False
    waves: int = 1
    # Pair K64 windows in the 48-row kernel as well as the 16-row one.
    unroll_full: bool = False
    # Each gate column group starts on its own K window.
    stagger_k: bool = False
    # Compute down as B @ A.T for contiguous stores within each lane.
    transpose: bool = False


class DotLayout(NamedTuple):
    steps: int
    lanes: int
    unroll: int
    stream_weights: bool
    short_rows: int
    waves: int


def full_dot_grid(routes: int, experts: int) -> bool:
    """Use one workgroup per light tile and panel at low route density."""
    return routes <= 5 * experts


def dot_layout(
    k: int,
    pair: bool,
    steps: int,
    *,
    unroll: int = 1,
    stream_weights: bool = False,
    shared: bool = False,
    waves: int = 1,
    short_rows: int = 0,
) -> DotLayout:
    # A power-of-two lane group must partition the complete K windows.
    if k % (steps * GROUP_K):
        steps = 1
    chunks = k // (GROUP_K * steps)
    # Four lanes per dot let down cover eight columns or eight route slots.
    max_lanes = WAVE if pair else (4 if shared else 8)
    lanes = min(max_lanes, chunks & -chunks)
    if not lanes or chunks % (lanes * unroll):
        unroll = 1
    if waves not in (1, 2, 4, 8):
        raise ValueError("Dot workgroups must evenly partition the decode table")
    return DotLayout(steps, lanes, unroll, stream_weights, short_rows, waves)


def wave_layout(k: int) -> tuple[int, int]:
    """K16 groups per lane and half-waves sharing a packed WMMA window."""
    if k % 256 == 0:
        return 8, 2
    if k % 128 == 0:
        return 4, 2
    if k % 64 == 0:
        return 4, 1
    return 1, 1
