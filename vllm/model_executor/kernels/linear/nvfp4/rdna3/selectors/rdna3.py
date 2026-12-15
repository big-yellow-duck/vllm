# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RDNA 3 scheduling for aligned BF16 projections."""

from vllm.utils.math_utils import cdiv

from ..types import NvFp4GemmConfig, Schedule
from . import rdna35


def _dot(m: int, n: int, k: int, num_cu: int) -> Schedule:
    rows = min(8, 1 << (m - 1).bit_length())
    if n <= 16 * num_cu:
        rows = min(rows, 4)
        columns = 4 if m > 16 else 2
        waves = 8
        stage = 2048
    elif m == 1 and n >= 256 * num_cu:
        columns, waves, stage = 4, 8, 1024 if k < 4096 else 2048
    elif m == 1 and n >= 64 * num_cu and k <= 5120:
        columns, waves, stage = 16, 4, 256
    else:
        columns, waves, stage = 8, 8, 512
    return Schedule(
        NvFp4GemmConfig(
            group_tile_m=rows,
            group_tile_n=columns,
            stage_k=stage,
            waves_per_group_n=waves,
            lanes_per_column=32 // columns,
            k_unroll=2 if m == 1 and stage <= 512 else 1,
            right_cache_modifier=6,
            scale_cache_modifier=2,
            right_in_registers=True,
            lds_mode="baseline",
        )
    )


def _narrow_wmma(m: int, n: int, num_cu: int) -> Schedule:
    # Reduce within a workgroup when there are very few column tiles.
    narrow = n <= 8 * num_cu and m <= 128
    # Five row fragments fit exactly with smaller tiles and fewer local splits.
    five_tiles = not narrow and 64 < m <= 80
    rows = 16 if narrow or m <= 48 or five_tiles else 32
    return Schedule(
        NvFp4GemmConfig(
            group_tile_m=rows,
            group_tile_n=16,
            stage_k=128 if narrow else 64,
            waves_per_group_n=1,
            traversal_group_m=2,
            right_cache_modifier=4 if five_tiles else 6,
            lds_mode="swizzle" if narrow else "padding",
            workgroup_split_k=4 if five_tiles else 8,
            lds_stages=2 if five_tiles else 1,
            palette_in_lds=True,
            packed_stage_offset=not (narrow or five_tiles),
        )
    )


def _small_wmma(m: int, n: int, k: int, num_cu: int) -> Schedule:
    # Keep wave tiles aligned to the 16-row WMMA fragment.
    deep = k >= 24576
    wide = n >= 128 * num_cu
    # Five row fragments cannot be divided evenly across two waves. Use
    # column waves and keep the K stage small for wider tiles.
    if deep and 64 < m <= 80 and n % 128 == 0 and k % 256 == 0:
        columns = 128 if wide else 64
        blocks = n // columns
        # Four waves cover 128 wide K32 loads. Use split K to keep
        # enough workgroups in flight with half as many column waves.
        split = min(8 if wide else 6, cdiv(10 * num_cu, blocks))
        return Schedule(
            NvFp4GemmConfig(
                group_tile_m=80,
                group_tile_n=columns,
                stage_k=32 if wide else 64,
                waves_per_group_n=4,
                split_k=split,
                right_cache_modifier=6,
                left_in_registers=wide,
                palette_in_lds=True,
                packed_stage_offset=not wide,
            )
        )
    rows = cdiv(m, 16) * 16 if m <= 64 else 96
    if deep and not wide and rows == 48:
        rows = 64
    # Two waves cover the K32 copies of a 32-column tile. Keep the
    # smaller tile when the grid already fills the target without splitting K.
    compact_limit = 384 if rows == 32 and k <= 4096 else 320
    compact = (
        16 < m <= 48
        and 3072 <= k <= 6144
        and 256 * num_cu <= n < compact_limit * num_cu
    )
    if deep and wide and rows == 96:
        # Reduce the accumulator footprint of six row fragments.
        columns = 32
    elif k <= 2048:
        columns = 16
    elif (
        (n >= 256 * num_cu and 16 < m <= 48 and not compact)
        or (k >= 16384 and rows >= 64)
        or (rows == 96 and 4096 < k <= 6144 and 320 * num_cu <= n < 512 * num_cu)
        or (deep and wide)
    ):
        columns = 64
    else:
        columns = 32
    # Give each wave one row fragment and share a single B tile across waves.
    row_waves = (
        rows == 64
        and 3072 <= k <= 6144
        and (
            n >= 320 * num_cu
            or (k <= 4096 and n > 128 * num_cu)
            or (128 * num_cu < n <= 160 * num_cu and k <= 5120)
        )
    )
    if row_waves:
        waves_m, waves_n = 4, 1
    elif deep and not wide:
        waves_m, waves_n = (rows // 16 if rows <= 64 else 2), 1
    elif columns == 16:
        waves_m, waves_n = (1 if rows in (16, 48) else 2), 1
    elif rows <= 48:
        waves_m, waves_n = 1, columns // 16
    else:
        waves_m, waves_n = 2, columns // 32

    # Target more independent blocks for deep reductions. Cap the number of
    # partial outputs for tall tiles and leave two K stages per partition.
    if n <= 64 * num_cu and rows == 48:
        blocks_per_cu = 4
    elif deep and wide:
        blocks_per_cu = 5 if rows == 48 else 6
    elif n <= 64 * num_cu or k >= 12288:
        blocks_per_cu = 12
    elif k <= 4096:
        blocks_per_cu = 4 if rows == 96 else 6
    else:
        blocks_per_cu = 8
    blocks = cdiv(n, columns)
    limit = 4 if deep or rows >= 96 else 12
    # A shorter stage limits the live B fragments on tall, deep tiles.
    short_stage = deep and not wide and rows == 96
    # Use equal partitions to avoid a masked final K stage.
    eight_way = k % 1024 == 0 and (
        (deep and rows == 64)
        or (rows == 96 and not wide and 12288 <= k < 16384)
        or short_stage
    )
    four_way = k % 512 == 0 and (
        (deep and wide and rows >= 32 and blocks <= 6 * num_cu)
        or (n <= 64 * num_cu and k >= 8192 and rows in (48, 64))
    )
    if columns == 16:
        split = 1
    elif eight_way:
        split = 8
    elif four_way:
        split = 4
    else:
        split = min(limit, k // 128, cdiv(blocks_per_cu * num_cu, blocks))

    direct_palette = (
        rows == 16 and 512 * num_cu <= n < 768 * num_cu and 3072 <= k <= 6144
    )
    staged_gate = rows == 32 and n >= 512 * num_cu and 3072 <= k <= 4096
    double_buffer = (
        staged_gate
        or (columns == 16 and rows in (32, 96))
        or (four_way and rows == 48 and columns == 32)
    )
    short_k = columns == 16 and rows <= 64
    unroll_four = short_k and rows in (32, 64)
    swizzle = (
        compact
        or staged_gate
        or unroll_four
        or (rows == 48 and 96 * num_cu <= n <= 160 * num_cu and 5120 <= k <= 6144)
        or (deep and not wide and rows == 64)
        or (rows == 96 and columns == 32 and eight_way)
    )
    return Schedule(
        NvFp4GemmConfig(
            group_tile_m=rows,
            group_tile_n=columns,
            stage_k=32 if short_stage else 64,
            waves_per_group_m=waves_m,
            waves_per_group_n=waves_n,
            split_k=split,
            workgroup_split_k=2 if columns == 16 else 1,
            right_cache_modifier=6 if m <= 32 or short_k else 4,
            k_unroll=4 if unroll_four else 2,
            lds_mode="swizzle" if swizzle else "padding",
            palette_in_lds=not direct_palette,
            lds_stages=2 if double_buffer else 1,
            packed_stage_offset=not (short_stage or short_k),
        )
    )


def _prefill(m: int, n: int, k: int, num_cu: int) -> Schedule:
    if m >= 8192 and k <= 2048 and n <= 256 * num_cu:
        return Schedule(None)
    if (
        m >= 2048
        and m % 1024 == 0
        and 96 * num_cu <= n <= 384 * num_cu
        and 4096 <= k <= 6144
    ):
        return Schedule(None, 1024, True)
    if m >= 1024 and n >= 64 * num_cu and (m >= 4096 or n >= 256 * num_cu):
        return Schedule(
            NvFp4GemmConfig(
                group_tile_m=256,
                group_tile_n=128,
                waves_per_group_m=4,
                traversal_group_m=4,
                k_unroll=1,
                left_in_registers=False,
            )
        )
    rows = 64 if m <= 128 and k <= 2048 else 128
    # Two 32-column slots keep the B footprint of one 64-column tile.
    double_buffer = m <= 512 and n >= 96 * num_cu and 3072 <= k <= 6144
    # Split reductions benefit from two slots while retaining four K iterations.
    staged_split = m <= 512 and n <= 64 * num_cu and k == 8192
    narrow = m <= 512 and k <= 8192 and n < 512 * num_cu
    columns = 32 if narrow or double_buffer else 64
    blocks = cdiv(m, rows) * cdiv(n, columns)
    split = min(3, cdiv(8 * num_cu, blocks)) if k >= 8192 else 1
    if staged_split and blocks >= 5 * num_cu:
        split = 3
    return Schedule(
        NvFp4GemmConfig(
            group_tile_m=rows,
            group_tile_n=columns,
            waves_per_group_m=4,
            waves_per_group_n=1,
            traversal_group_m=4,
            split_k=split,
            k_unroll=4 if narrow and rows == 128 and not double_buffer else 2,
            lds_stages=2 if double_buffer or staged_split else 1,
            right_cache_modifier=6 if m <= 128 else 0,
            palette_in_lds=True,
            packed_stage_offset=m <= 512,
        )
    )


def select_schedule(
    m: int, n: int, k: int, num_cu: int, *, aligned: bool, bf16: bool
) -> Schedule:
    if aligned and bf16 and n % 32 == 0 and k >= 2048 and k % 128 == 0:
        if n <= 16 * num_cu:
            dot_limit = 40 if n <= 8 * num_cu else 4
        else:
            dot_limit = 6 if n > 64 * num_cu and k >= 4096 else 7
        if m <= dot_limit:
            return _dot(m, n, k, num_cu)
        if n <= 16 * num_cu:
            if m <= 128 or (m % 128 == 0 and (n <= 8 * num_cu or m < 1024)):
                return _narrow_wmma(m, n, num_cu)
            if m >= 4096 and m % 512 == 0:
                return Schedule(None, 512, True)
        elif n % 64 == 0:
            if m <= 96:
                return _small_wmma(m, n, k, num_cu)
            if m <= 128 or (m % 128 == 0 and n % 128 == 0):
                return _prefill(m, n, k, num_cu)
    return rdna35.select_schedule(
        m, n, k, num_cu, aligned=aligned, bf16=bf16, rdna3_fallback=True
    )
