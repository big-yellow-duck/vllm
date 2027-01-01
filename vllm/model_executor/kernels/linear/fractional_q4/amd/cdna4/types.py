# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class MfmaConfig:
    """Each wave reduces one K segment into the same output tile."""

    rows: int
    groups_per_wave: int
    tiles_n: int = 1
    stream_weights: bool = False


@dataclass(frozen=True, kw_only=True)
class StagedConfig:
    """Stream packed weights and stage 128 activation columns at a time in LDS."""

    bm: int
    bn: int
    split_k: int = 1
    group_m: int = 8
    quant_rows: int = 1
    stream_weights: bool = False


@dataclass(frozen=True, kw_only=True)
class W4A16Config:
    """Wave tile in units of 16 rows/columns and the workgroup wave grid."""

    tiles_n: int = 1
    tiles_m: int = 1
    split_k: int
    waves_m: int = 1
    waves_n: int = 1
    stream_weights: bool = False


Cdna4Config = MfmaConfig | StagedConfig | W4A16Config
