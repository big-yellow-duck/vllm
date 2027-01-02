# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

from ..types import _BaseGemmConfig


@dataclass(frozen=True, kw_only=True)
class MfmaConfig:
    """Each wave reduces one K segment into the same output tile."""

    rows: int
    groups_per_wave: int
    tiles_n: int = 1
    stream_weights: bool = False

    def __post_init__(self):
        if (
            self.rows not in (16, 32)
            or self.tiles_n not in (1, 2)
            or self.groups_per_wave < 1
        ):
            raise ValueError("Invalid W4A8 register tile")


@dataclass(frozen=True, kw_only=True)
class StagedConfig:
    """Stream packed weights and stage 128 activation columns at a time in LDS."""

    bm: int
    bn: int
    waves_n: int = 4
    split_k: int = 1
    group_m: int = 8
    quant_rows: int = 1
    stream_weights: bool = False

    def __post_init__(self):
        # Each wave owns up to five 32x32 accumulator tiles. The three
        # activation panels must fit in 160 KiB including DMA padding.
        if (
            min(self.bm, self.bn, self.group_m, self.split_k) < 1
            or self.bm % 32
            or not 1 <= self.waves_n <= 16
            or self.bn % (32 * self.waves_n)
            or self.bm * self.bn > 5 * 32 * 32 * self.waves_n
            or 3 * -(-self.bm // (8 * self.waves_n)) * self.waves_n > 160
            or self.quant_rows not in (1, 2, 4)
        ):
            raise ValueError("Invalid W4A8 staged tile")


@dataclass(frozen=True, kw_only=True)
class W4A16Config(_BaseGemmConfig):
    """Wave tile in units of 16 rows/columns and the workgroup wave grid."""

    split_k: int
    stream_weights: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.split_k < 1 or self.waves_m * self.waves_n > 16:
            raise ValueError("Invalid W4A16 split or wave grid")
        if self.waves_m == 1 and self.waves_n != 1:
            raise ValueError("Register-only W4A16 needs a single wave")
        if self.wide and self.tiles_n % 2:
            raise ValueError("32x32 MFMA needs pairs of 16-column panels")

    @property
    def wide(self) -> bool:
        return self.waves_m > 1 and self.tiles_m % 2 == 0


Cdna4Config = MfmaConfig | StagedConfig | W4A16Config
