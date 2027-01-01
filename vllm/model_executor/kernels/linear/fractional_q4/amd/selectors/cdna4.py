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


# Inclusive M limits and split counts. Each split covers whole G256 groups,
# including on the 39-group down-projection shard. Larger M needs no split.
_DRAFT_SPLITS = {
    2048: ((48, 8), (384, 4), (512, 2)),
    4096: ((2, 16), (48, 8), (384, 4), (768, 2)),
    6656: ((24, 13), (192, 2)),
    9984: ((128, 13), (512, 3)),
    19968: ((32, 26), (128, 13), (320, 6), (512, 3), (576, 2), (768, 3), (1536, 2)),
    33280: ((32, 26), (256, 13), (320, 5), (512, 10), (576, 2), (768, 5), (1536, 2)),
}


def _draft_splits(m: int, n: int, k: int) -> int:
    partitions = _DRAFT_SPLITS[k]
    if k == 6656 and n <= 8192:
        partitions = ((192, 13), (1024, 2))
    elif k == 6656 and n >= 32768:
        partitions = ((24, 13), (128, 2))
    for limit, count in partitions:
        if m <= limit:
            return count
    return 1


def _drafter(m: int, n: int, k: int, num_cu: int) -> W4A16Config:
    # Keep both operands in registers for short batches. Larger tiles
    # amortize the weight expansion by sharing it across waves in LDS.
    splits = _draft_splits(m, n, k)
    waves_m, waves_n, tn = 2, 2, 4
    narrow = k <= 4096 or (k == 6656 and n <= 8192)
    large = k in (19968, 33280) or (k == 6656 and n >= 32768)
    if m <= 32:
        waves_m = waves_n = 1
        tm = 1 if m <= 16 else 2
        if m <= 2:
            tn = 1
        elif m <= 8 or (m <= 16 and narrow):
            tn = 2
    elif m <= 64 or (k <= 4096 and m <= 192):
        tm = 2
        if k <= 4096 and m <= 48:
            tn = 2
    elif m <= 96:
        tm = 3
    elif m <= 128:
        tm = 4
        if k in (6656, 33280):
            tn = 6
    elif (
        (m <= 192 and k in (6656, 19968, 33280))
        or (large and 320 < m <= 384)
        or (512 < m <= 576 and (large or k == 4096))
        or (k == 33280 and 640 < m <= 768)
    ):
        # Six M waves share a single expansion in the 192x192 tile.
        waves_m, tm, tn = 6, 2, 6
    elif large and (256 < m <= 320 or 576 < m <= 640):
        # Five N waves give 250 independent column tiles at N=39936.
        waves_n, tm, tn = 5, 10, 2
    elif large and m > 640:
        waves_m = tm = 4
        # Double the column tile only if the final round of 256x256
        # blocks would use more than half the compute units.
        blocks = -(-m // 256) * -(-n // 256) * splits
        if n > 128 and (blocks - 1) % num_cu >= num_cu // 2:
            waves_n = 4
    elif m <= 192 or (k <= 4096 and 256 < m <= 384):
        tm = 6
    else:
        waves_m, tm = 4, 4
        if k <= 4096:
            # Favor 128-row blocks for the narrow output projection.
            if m <= 1152 and (k == 2048 or m <= 512 or m > 768):
                tm = 2
            elif m <= 1792:
                tn = 6
        elif (narrow and m <= 640) or 256 < m <= 384:
            tm = 2
        elif m <= 512 or narrow:
            tn = 6
    return W4A16Config(
        tiles_m=tm,
        tiles_n=tn,
        split_k=splits,
        waves_m=waves_m,
        waves_n=waves_n,
        stream_weights=(m <= 96 and (n >= 16384 or k >= 9984))
        or (k <= 4096 and 16 < m <= 32),
    )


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
    bm, bn, splits, group = 64, 128, 1, 8
    if k == 19968:
        if m <= 192:
            splits = 6
            bn = 128 if m <= 128 else 256
        elif m <= 1024:
            splits = 2 if 384 < m <= 640 else 3
            if 320 < m <= 384:
                bn = 256
            elif m <= 288 or 576 < m <= 640:
                bm = 96
            elif 448 < m <= 512:
                # Three 160-row blocks or four 128-row blocks avoid
                # a short last round of work on the 256 CUs.
                bm, splits = (160, 3) if m <= 480 else (128, 2)
            elif m > 640:
                group = 5
        elif m > 3072:
            bm, bn = 96, 256
        elif m > 2304:
            bn = 256
        elif m > 2176:
            bm = 96
    elif k == 9984 and m <= 384:
        splits = 3
    elif k == 6656:
        if m >= 6144 or (m >= 2560 and n > 4608):
            bm, bn = 96, 256
        elif n <= 8704:
            if m <= (512 if n <= 4608 else 448):
                splits = 2
                if 192 < m <= 288:
                    bm = 96
                elif n > 4608 and m > 320:
                    bn = 256
            elif 896 < m <= 1152 or (n > 4608 and m > 1792):
                bm = 96
        elif m <= (64 if n >= 32768 else 192):
            splits = 2
            if m > 128:
                bn = 256
        elif m >= 1024:
            bn = 256
    elif k == 4096:
        if m <= 768:
            group = 32
        elif 896 < m <= 1024:
            bn, group = 256, 3
    # Each wave interleaves rows for coalesced activation stores.
    four_rows = 2048 if k == 19968 else 640
    rows = 1 if m < 256 else 2 if m < four_rows else 4
    return StagedConfig(
        bm=bm,
        bn=bn,
        split_k=splits,
        group_m=group,
        quant_rows=rows,
        stream_weights=n >= 32768 and m <= 128,
    )


def select_schedule(m: int, n: int, k: int, bits: int, *, num_cu: int) -> Cdna4Config:
    if bits == 16:
        return _drafter(m, n, k, num_cu)
    config = _decode(m, n, k)
    if config is not None:
        return config
    return _staged(m, n, k)
