# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""G256 packed projections on gfx950 (CDNA 4)."""

from ..cdna4.types import Cdna4Config, MfmaConfig, StagedConfig, W4A16Config
from ..types import Layout


def weight_layout(n: int, k: int, bits: int) -> Layout:
    # The register kernel divides K into whole groups across waves.
    if bits == 8 and n % 32 == 0 and k in (2048, 4096, 6656, 9984, 19968):
        return Layout.CDNA4_W4A8
    if bits == 16 and n % 16 == 0 and k in (2048, 4096, 6656, 9984, 19968, 33280):
        return Layout.CDNA4_W4A16
    return Layout.CHECKPOINT


def _small_splits(m: int, n: int, k: int) -> int:
    # The single-wave kernel needs exact partitions. Above 32 rows the
    # staged kernel also handles a short K tail, e.g. six splits of 26 groups.
    if k == 2048:
        return 8 if m <= 32 else 4
    if k == 4096:
        if m <= 2:
            return 16
        return 8 if m <= 48 else 4
    if k == 6656:
        if m <= 32:
            return 13 if m <= 24 or n < 16384 else 2
        # The drafter QKV, stacked KV and gate/up widths progressively
        # increase the number of independent column tiles.
        if n <= 8192:
            if n <= 4096:
                return 13
            return 9 if m <= 96 else 7
        if n < 16384:
            return 6
        return 4 if n < 32768 else 2
    if k == 9984:
        return 13 if m <= 32 else 9
    return 26 if m <= 32 else 13


def _full_rounds(m: int, n: int, bm: int, num_cu: int) -> bool:
    # Use a 192-column tile if it keeps at least three quarters of the CUs
    # busy for one round. With two rounds, a square tile can leave up to
    # one eighth of the last round empty (e.g. 15 x 32 blocks on 256 CUs).
    blocks = -(-m // bm) * -(-n // 192)
    if blocks <= num_cu:
        return 4 * blocks >= 3 * num_cu
    gap = num_cu // 8 if bm == 192 else 0
    return 2 * num_cu - gap <= blocks <= 2 * num_cu


def _drafter(m: int, n: int, k: int, num_cu: int) -> W4A16Config:
    qkv = k == 6656 and n < 16384
    stacked = qkv and n > 8192
    narrow = qkv and n <= 4096
    stream = (m <= 96 and (n >= 16384 or k >= 9984)) or (k <= 4096 and 16 < m <= 32)

    def tile(
        bm: int, bn: int, splits: int, *, waves_m: int = 4, waves_n: int = 2
    ) -> W4A16Config:
        return W4A16Config(
            tiles_m=bm // (16 * waves_m),
            tiles_n=bn // (16 * waves_n),
            waves_m=waves_m,
            waves_n=waves_n,
            split_k=splits,
            stream_weights=stream,
        )

    # In these two grids each wave owns one 32-row or 32-column strip.
    def row_tile(bm: int, bn: int, splits: int) -> W4A16Config:
        return tile(bm, bn, splits, waves_m=bm // 32)

    def column_tile(bm: int, bn: int, splits: int) -> W4A16Config:
        return tile(bm, bn, splits, waves_m=2, waves_n=bn // 32)

    if m <= 128:
        splits = _small_splits(m, n, k)
        if m <= 32:
            # Register-only decode. Narrow projections need more N blocks.
            small = k <= 4096 or qkv
            columns = 32 if m <= 8 or (m <= 16 and small) else 64
            if m <= 2:
                columns = 16
            return tile(16 if m <= 16 else 32, columns, splits, waves_m=1, waves_n=1)
        if m <= 64 or k <= 4096:
            columns = 64 if k == 4096 and m <= 48 else 128
            return tile(64, columns, splits, waves_m=2)
        if m <= 96:
            return tile(96, 128, splits, waves_m=2)
        columns = 192 if k in (6656, 33280) and not stacked else 128
        return tile(128, columns, splits, waves_m=2)

    def prefill(splits: int) -> W4A16Config:
        # Use wider blocks when their last round fills at least half the
        # CUs, or when enough rounds amortize an incomplete one.
        blocks = -(-m // 256) * -(-n // 256) * splits
        filled = (blocks - 1) % num_cu + 1
        if n > 128 and (blocks >= 4 * num_cu or 2 * filled >= num_cu):
            return tile(256, 256, splits, waves_n=4)
        return tile(256, 128, splits)

    def fit_rows(blocks: int, splits: int, *, bn: int = 192) -> W4A16Config:
        # Keep the same number of blocks along M. Seven wave rows cover
        # 224 rows without padding all the way to 256. At 256 rows the
        # wider layers can fit a round of 160-column tiles instead.
        if m <= 224 * blocks:
            return row_tile(224, 192, splits)
        if bn == 160:
            return column_tile(256, 160, splits)
        return tile(256, 192, splits)

    # Even a long query can underfill the GPU after a column split.
    if narrow and 512 < m <= 2048:
        if m <= 640:
            return tile(128, 128, 4)
        if m <= 768:
            return row_tile(192, 192, 4)
        if m <= 1024:
            return fit_rows(4, 4)
        if m <= 1536:
            return row_tile(192, 192, 2)
        return tile(256, 192, 2)

    if m > 1024:
        if k == 6656 and n >= 32768:
            # The full gate/up projection has 208 or 250 column blocks.
            # Avoid a fifth 256-row tile and its nearly empty final round.
            if m <= 1152:
                return row_tile(192, 192, 1)
            if m <= 1280:
                return column_tile(320, 160, 1)
        if _full_rounds(m, n, 192, num_cu):
            return row_tile(192, 192, 1)
        if _full_rounds(m, n, 256, num_cu):
            return tile(256, 192, 1)
        return prefill(1)

    # Attention output and its TP shard. The 16-group projection can
    # spread work over six blocks with two or three groups per block.
    if k <= 4096:
        if m <= 192:
            if k == 2048:
                if m <= 144:
                    return tile(64, 128, 4, waves_m=2)
                return tile(128, 128, 4)
            return row_tile(192, 192, 6)
        if m <= 256:
            return tile(128, 128, 3 if k == 2048 else 4)
        if m <= 384:
            if k == 2048:
                return row_tile(192, 192, 3)
            return tile(128, 128, 3)
        if m <= 512:
            return tile(128, 128, 2)
        if m <= 768:
            if k == 2048:
                return column_tile(128, 160, 1)
            if m <= 576:
                return row_tile(192, 192, 2)
            return fit_rows(3, 2, bn=160)
        # Seven row blocks and 35 column blocks fill 245 CUs without
        # splitting K. With eight row blocks the grid needs a second round.
        if m <= 896:
            return column_tile(128, 192, 1)
        if k == 4096 and m <= 960:
            return column_tile(320, 160, 2)
        return tile(128, 128, 1)

    # A stacked KV projection has more N tiles than the drafter QKV.
    # Use fewer splits of the same 26 groups to keep its reduction small.
    if qkv:
        if m <= 192:
            splits = 13 if narrow else 4 if stacked else 7
            return row_tile(192, 192, splits)
        if m <= 256:
            splits = 7 if narrow else 3 if stacked else 5
            return tile(128, 128, splits)
        # A stacked 10,240-column KV projection has 64 blocks at
        # width 160. One or two row tiles can fill all 256 CUs.
        if stacked and (m <= 320 or 512 < m <= 640):
            return column_tile(320, 160, 4 if m <= 320 else 2)
        if m <= 384:
            splits = 7 if narrow else 2 if stacked else 4
            return row_tile(192, 192, splits)
        if m <= 448 and not stacked:
            return row_tile(224, 192, 7 if narrow else 4)
        if narrow:
            return tile(128, 128, 5)
        if m > 768:
            return fit_rows(4, 1, bn=160) if stacked else fit_rows(4, 2)
        if stacked:
            return tile(256, 256, 3 if m <= 512 else 2, waves_n=4)
        if m <= 512:
            return tile(256, 192, 4)
        return row_tile(192, 192, 2)

    gate_up = k == 6656
    half_gate = gate_up and n < 32768
    # The down projection and context FC have 35 column tiles at
    # width 192. Seven splits keep 245 of the 256 CUs occupied.
    # The gate/up projection has enough columns for fewer splits.
    if m <= 192 or 320 < m <= 384:
        if gate_up:
            splits = 2 if half_gate and m <= 192 else 1
            return row_tile(192, 192, splits)
        if k == 9984 and m > 320:
            return tile(128, 128, 3)
        return row_tile(192, 192, 7)
    if m <= 256 or 384 < m <= 512:
        if gate_up:
            if m <= 256 and half_gate:
                return tile(256, 256, 3, waves_n=4)
            if m > 448 and not half_gate:
                return tile(128, 128, 1)
            return fit_rows(1 if m <= 256 else 2, 1, bn=160)
        splits = 4 if k <= 19968 and m > 384 else 9
        return tile(256, 256, splits, waves_n=4)
    if 512 < m <= 576 and not half_gate:
        if gate_up:
            return column_tile(192, 256, 1)
        return row_tile(192, 192, 2)
    if m <= 640:
        # A 320-row tile avoids padding the 257 to 320 and 577 to 640 bands.
        if k == 33280:
            return column_tile(320, 192, 7)
        splits = 6 if m <= 320 else 3
        if gate_up:
            splits = 2 if half_gate and m <= 320 else 1
        return column_tile(320, 160, splits)

    if not gate_up and 768 < m <= 960:
        # 42 columns x three row blocks x two K partitions fill 252 CUs.
        return column_tile(320, 160, 2)
    if half_gate and m > 768:
        return fit_rows(4, 1, bn=160)
    return prefill(1 if gate_up else 3 if m <= 768 else 2)


def _decode(m: int, n: int, k: int) -> MfmaConfig | None:
    # One wave per K segment. Prefer shorter segments on narrow projections
    # where one wave per 13 groups would leave many CUs idle.
    rows = 16 if m <= 16 else 32
    if k == 6656 and n >= 32768:
        if m > 32:
            return None
        stream = n >= 65536 or m <= 16 or m == 32
        return MfmaConfig(
            rows=rows, groups_per_wave=13, tiles_n=2, stream_weights=stream
        )
    if k <= 4096:
        if m > 288:
            return None
        chunk = 2 if k == 2048 or m <= 64 else 4 if m <= 192 else 8
        wide = m > 32
    elif k == 6656:
        if n >= 16384:
            if m > 96:
                return None
            chunk, wide = 13, m > 32
        else:
            narrow = n <= 4608
            if m > (384 if narrow else 160):
                return None
            # The TP shards of the separate attention and gate projections
            # need more independent column tiles even at the largest M.
            if narrow:
                chunk = 2 if m <= 32 else 13
                wide = n > 2304 and m > 160
            else:
                chunk = 2 if m <= 16 else 13
                wide = m <= 16 or m > 64
    else:
        if m > (64 if k == 19968 else 128):
            return None
        chunk = 3 if k == 9984 and m <= 16 else 13
        wide = m > 32
    return MfmaConfig(
        rows=rows,
        groups_per_wave=chunk,
        tiles_n=2 if wide else 1,
        stream_weights=m <= 16
        or (k == 2048 and m > 32)
        or (k == 6656 and 96 < m <= 256),
    )


def _staged(m: int, n: int, k: int) -> StagedConfig:
    # Interleave up to four rows per wave for coalesced quantization stores.
    # With 26 groups, two-row blocks keep more CUs busy through the
    # medium-sized combined QKV and gate projections.
    four_rows = 1536 if k == 6656 else 640
    rows = 1 if m < 256 else 2 if m < four_rows else 4

    def tile(
        bm: int = 64, bn: int = 128, splits: int = 1, *, waves: int = 4, group: int = 8
    ) -> StagedConfig:
        return StagedConfig(
            bm=bm,
            bn=bn,
            waves_n=waves,
            split_k=splits,
            group_m=group,
            quant_rows=rows,
            stream_weights=n >= 32768 and m <= 128,
        )

    if k == 19968:
        # The down projection splits its 78 groups six, three or two ways.
        if m <= 192:
            return tile(64, 128 if m <= 128 else 256, 6)
        if m <= 640:
            splits = 3 if m <= 384 else 2
            if m <= 288 or m > 576:
                return tile(96, 128, splits)
            if 320 < m <= 384 or m > 512:
                return tile(64, 256, splits)
            if m > 448:
                # Three or four row tiles keep the last round full.
                return tile(160, 128, 3) if m <= 480 else tile(128, 128, 2)
            return tile(splits=splits)
        if m <= 768:
            return tile(96, 128, 3, group=3)
        if m <= 1024:
            return tile(64, 256, 2 if m <= 896 else 3, waves=8)
        if m <= 2176:
            return tile(group=4)
        if m <= 2304:
            return tile(96, 128, group=6)
        return tile(64, 256)

    if k == 9984 and m <= 384:
        return tile(splits=3)

    if k == 6656:
        if n <= 8704:
            # Separate attention and gate projections, their TP shards
            # and the combined projection have different column counts.
            narrow = n <= 4608
            if m <= (512 if narrow else 320):
                return tile(96 if 192 < m <= 288 else 64, 128, 2)
            if narrow:
                if 896 < m <= 1152:
                    return tile(96)
                return tile(64, 256 if m >= 6144 else 128)
            if 768 < m <= 960:
                return tile(64, 256, waves=8)
            if 960 < m <= 1056:
                return tile(96, 384, waves=12)
            if 1056 < m <= 1120:
                # 34 column blocks and seven row tiles fit a single
                # round of combined QKV and gate on 256 CUs.
                return tile(160, 256, waves=8, group=4)
            if 1792 < m <= 2048:
                return tile(96)
            return tile(64, 256 if m > 2048 else 128)

        if m <= (64 if n >= 32768 else 128):
            return tile(splits=2)
        if m <= 192 or m >= 1024:
            return tile(64, 256)
        if 256 < m <= 288 or 320 < m <= 384:
            return tile(96, 128, group=2)

    if k == 4096:
        if m <= 768:
            return tile(group=32)
        if 896 < m <= 1024:
            return tile(64, 416, waves=13)
    return tile()


def select_schedule(m: int, n: int, k: int, bits: int, *, num_cu: int) -> Cdna4Config:
    if bits == 16:
        return _drafter(m, n, k, num_cu)
    config = _decode(m, n, k)
    if config is not None:
        return config
    return _staged(m, n, k)
