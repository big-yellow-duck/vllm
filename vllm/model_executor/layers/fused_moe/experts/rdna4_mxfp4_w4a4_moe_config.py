# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Launch geometry for RDNA4 W4A4 MoE prefill."""

from dataclasses import dataclass, replace
from functools import lru_cache

MX_BLOCK_K = 32
WAVE_SIZE = 32
WAVE_COLUMNS = 64
K_CHUNK = 128
HALF_K_CHUNK = K_CHUNK // 2
MAX_WEIGHT_EXPONENT_SPAN = 11


@dataclass(frozen=True)
class GemmPipeline:
    prefetch_next_chunk: bool = True
    unroll_k32: bool = True
    lds_buffers: int = 1
    skip_terminal_stage: bool = False
    chunk_major_scales: bool = False
    chain_panel_group: int = 0

    def __post_init__(self):
        if self.lds_buffers not in (1, 2):
            raise ValueError("prefill supports one or two LDS buffers")
        if self.chain_panel_group not in (0, 1, 2):
            raise ValueError("chained WMMA supports groups of one or two column panels")


@dataclass(frozen=True)
class PrefillConfig:
    """The waves share one routed-row tile and own disjoint columns."""

    waves: int = 4
    quant_threads: int = 256
    gate_up_rotation: int = 7
    max_gate_up_tiles: int = 1
    max_down_groups: int = 4
    odd_down_groups: bool = False
    down_wave_columns: int = 64
    chain_gate_up: bool = True
    lds_layout: str = "padded"
    gate_up_pipeline: GemmPipeline = GemmPipeline()
    down_pipeline: GemmPipeline = GemmPipeline()
    reuse_down_activations: bool = False
    fuse_down_reduce: bool = True
    wave_down_reduce: bool = False
    group_major_down_slots: bool = False
    pack_down_slots: bool = False
    down_reduction_stripes: int = 1
    gate_activation_lut: bool = False
    preexpand_gate_activations: bool = False

    def __post_init__(self):
        if self.waves not in (2, 4):
            raise ValueError("prefill supports two or four wave32s per workgroup")
        if self.quant_threads not in (128, 256):
            raise ValueError("quantization supports 128 or 256 threads per workgroup")
        if self.gate_up_rotation < 0:
            raise ValueError("gate/up K rotation must be nonnegative")
        if self.max_gate_up_tiles not in (1, 2, 4):
            raise ValueError("maximum gate/up tiles per workgroup must be 1, 2, or 4")
        if self.max_down_groups not in (1, 2, 4, 8):
            raise ValueError("maximum down column groups must be 1, 2, 4, or 8")
        if self.down_wave_columns not in (32, 64):
            raise ValueError("down projection supports 32 or 64 columns per wave")
        if self.down_reduction_stripes not in (1, 2, 4):
            raise ValueError("down reduction supports groups of 1, 2 or 4 stripes")
        if self.lds_layout not in ("padded", "compact", "swizzled"):
            raise ValueError("LDS layout must be padded, compact, or swizzled")
        if (
            self.wave_down_reduce or self.group_major_down_slots or self.pack_down_slots
        ) and not self.fuse_down_reduce:
            raise ValueError(
                "wave reduction and alternate slot layouts require the fused epilogue"
            )

    @property
    def threads(self) -> int:
        return self.waves * WAVE_SIZE

    @property
    def tile_m(self) -> int:
        # Four loaders per routed row, one for each 16-byte K32 block.
        return self.threads // (K_CHUNK // MX_BLOCK_K)

    @property
    def tile_n(self) -> int:
        return self.waves * WAVE_COLUMNS

    @property
    def down_tile_n(self) -> int:
        return self.waves * self.down_wave_columns

    @property
    def weight_lds_pitch(self) -> int:
        """32-bit words per packed FP4 row in one LDS slot."""
        return K_CHUNK // 8 + (2 if self.lds_layout == "padded" else 0)

    @property
    def activation_lds_pitch(self) -> int:
        """32-bit words per expanded FP8 row in one LDS slot."""
        return K_CHUNK // 4 + (4 if self.lds_layout == "padded" else 0)

    @property
    def factor_lds_pitch(self) -> int:
        """32-bit words between the scale factors for adjacent K32 blocks."""
        return self.tile_m + (8 if self.lds_layout == "swizzled" else 0)

    def lds_bytes(self, hidden: int, intermediate: int) -> int:
        activation_words = (
            self.tile_m * self.activation_lds_pitch
            + self.factor_lds_pitch * (K_CHUNK // MX_BLOCK_K)
        )
        gate_up_words = self.gate_up_pipeline.lds_buffers * (
            self.tile_n * self.weight_lds_pitch + activation_words + self.waves
        )
        down_buffers = self.down_pipeline.lds_buffers
        down_activation_slots = (
            intermediate // K_CHUNK
            if self.down_activations_resident(hidden, intermediate)
            else down_buffers
        )
        down_words = (
            down_buffers * (self.down_tile_n * self.weight_lds_pitch + self.waves)
            + down_activation_slots * activation_words
            + self.tile_m
            + self.wave_down_reduce
        )
        return 4 * max(gate_up_words, down_words)

    def supports_shape(self, hidden: int, intermediate: int) -> bool:
        return (
            hidden > 0
            and intermediate > 0
            and hidden % self.down_tile_n == 0
            and (2 * intermediate) % self.tile_n == 0
            and hidden % HALF_K_CHUNK == 0
            and intermediate % HALF_K_CHUNK == 0
        )

    @staticmethod
    def _column_tile_divisor(tiles: int, limit: int) -> int:
        return next(
            groups for groups in (8, 4, 2, 1) if groups <= limit and tiles % groups == 0
        )

    def gate_up_tiles(self, columns: int) -> int:
        return self._column_tile_divisor(columns // self.tile_n, self.max_gate_up_tiles)

    def down_groups(self, columns: int) -> int:
        tiles = columns // self.down_tile_n
        if self.odd_down_groups:
            return next(
                groups
                for groups in range(self.max_down_groups, 0, -1)
                if tiles % groups == 0
            )
        return self._column_tile_divisor(tiles, self.max_down_groups)

    def down_activations_resident(self, hidden: int, intermediate: int) -> bool:
        return (
            self.reuse_down_activations
            and intermediate in (K_CHUNK, 2 * K_CHUNK)
            and hidden // self.down_tile_n > self.down_groups(hidden)
        )


DEFAULT_PREFILL_CONFIG = PrefillConfig()
SWIZZLED_PREFILL_CONFIG = PrefillConfig(lds_layout="swizzled")
TWO_WAVE_PREFILL_CONFIG = replace(SWIZZLED_PREFILL_CONFIG, waves=2)
NARROW_DOWN_PREFILL_CONFIG = replace(SWIZZLED_PREFILL_CONFIG, down_wave_columns=32)
TWO_WAVE_NARROW_DOWN_PREFILL_CONFIG = replace(NARROW_DOWN_PREFILL_CONFIG, waves=2)
K32_LOOP = GemmPipeline(unroll_k32=False)
K32_LOOP_PREFILL_CONFIG = replace(
    SWIZZLED_PREFILL_CONFIG, gate_up_pipeline=K32_LOOP, down_pipeline=K32_LOOP
)


def prefill_geometry(
    *,
    rows: int,
    hidden: int,
    intermediate: int,
    experts: int,
    top_k: int,
    folded_weights: bool,
) -> PrefillConfig:
    """Choose the shared row tile and K32 loop schedule."""
    if not DEFAULT_PREFILL_CONFIG.supports_shape(hidden, intermediate):
        if TWO_WAVE_PREFILL_CONFIG.supports_shape(hidden, intermediate):
            return TWO_WAVE_PREFILL_CONFIG
        if TWO_WAVE_NARROW_DOWN_PREFILL_CONFIG.supports_shape(hidden, intermediate):
            return TWO_WAVE_NARROW_DOWN_PREFILL_CONFIG
        raise ValueError(f"unsupported prefill shape: {hidden=}, {intermediate=}")

    # Narrow down panels reduce live accumulators for very short or long K.
    if intermediate == K_CHUNK:
        return TWO_WAVE_NARROW_DOWN_PREFILL_CONFIG
    if not folded_weights:
        return K32_LOOP_PREFILL_CONFIG
    short_sparse_batch = rows <= 128 and rows * top_k <= experts * 8 and hidden <= 2304
    if intermediate >= hidden and intermediate >= 1024:
        if short_sparse_batch:
            return TWO_WAVE_NARROW_DOWN_PREFILL_CONFIG
        return NARROW_DOWN_PREFILL_CONFIG
    if short_sparse_batch:
        return TWO_WAVE_PREFILL_CONFIG
    return SWIZZLED_PREFILL_CONFIG


@lru_cache(maxsize=256)
def pipeline_prefill_config(
    *,
    rows: int,
    hidden: int,
    intermediate: int,
    experts: int,
    top_k: int,
    folded_weights: bool,
) -> PrefillConfig:
    """Choose the geometry and projection pipelines for gfx1201."""
    config = prefill_geometry(
        rows=rows,
        hidden=hidden,
        intermediate=intermediate,
        experts=experts,
        top_k=top_k,
        folded_weights=folded_weights,
    )
    if (
        config == SWIZZLED_PREFILL_CONFIG
        and (experts, hidden, intermediate, top_k) == (256, 2048, 256, 8)
        and rows <= 192
    ):
        config = TWO_WAVE_PREFILL_CONFIG
    gate = replace(config.gate_up_pipeline, skip_terminal_stage=True)
    down = replace(config.down_pipeline, skip_terminal_stage=True)
    short_k_reuse = (intermediate, config.waves) == (2 * K_CHUNK, 2) and rows <= 128
    if not folded_weights:
        if rows <= 128:
            return replace(config, gate_up_pipeline=gate)
        if rows < 4096:
            return replace(config, down_pipeline=down, wave_down_reduce=True)
    elif (intermediate == K_CHUNK and rows < 4096) or short_k_reuse:
        return replace(
            config,
            gate_up_pipeline=gate,
            down_pipeline=down,
            reuse_down_activations=True,
            wave_down_reduce=True,
        )
    elif intermediate >= hidden and intermediate >= 1024:
        return replace(config, down_pipeline=down, wave_down_reduce=True)
    elif intermediate > K_CHUNK and intermediate % (2 * K_CHUNK):
        return replace(config, wave_down_reduce=True)
    return replace(config, wave_down_reduce=True, group_major_down_slots=True)


@lru_cache(maxsize=256)
def recommended_prefill_config(
    *,
    rows: int,
    hidden: int,
    intermediate: int,
    experts: int,
    top_k: int,
    folded_weights: bool,
) -> PrefillConfig:
    """Select the audited projection and slot schedules for gfx1201."""
    config = pipeline_prefill_config(
        rows=rows,
        hidden=hidden,
        intermediate=intermediate,
        experts=experts,
        top_k=top_k,
        folded_weights=folded_weights,
    )
    extra_groups = replace(
        config,
        max_down_groups=8 if hidden % K_CHUNK else config.max_down_groups,
        odd_down_groups=True,
    )
    if extra_groups.down_groups(hidden) > config.down_groups(hidden):
        config = extra_groups
    if rows <= 512 and (hidden, intermediate) == (2048, 6 * K_CHUNK):
        config = replace(config, down_wave_columns=32, max_down_groups=8)
    if rows <= 512 and can_pack_gate_scales(hidden, intermediate, experts):
        config = replace(
            config,
            gate_up_pipeline=replace(config.gate_up_pipeline, chunk_major_scales=True),
        )
    if not folded_weights:
        return config
    if rows <= 768 and (experts, hidden, intermediate, top_k) == (32, 1920, 384, 4):
        config = replace(config, down_reduction_stripes=4)
    dense = rows >= 2048 and rows * top_k >= experts * 16
    if (experts, hidden, top_k) == (256, 2048, 8):
        if intermediate == K_CHUNK and rows >= 4096:
            down = replace(config.down_pipeline, skip_terminal_stage=True)
            config = replace(config, down_pipeline=down)
        elif intermediate == 2 * K_CHUNK and dense and rows <= 6144:
            down = replace(
                config.down_pipeline, unroll_k32=False, skip_terminal_stage=True
            )
            config = replace(config, down_pipeline=down)
    if dense and (hidden, intermediate) == (2048, 512):
        gate = replace(config.gate_up_pipeline, unroll_k32=False)
        config = replace(config, gate_up_pipeline=gate)
    if dense and (hidden, intermediate) in (
        (2048, 128),
        (2048, 256),
        (2304, 384),
        (1024, 2048),
    ):
        gate = replace(
            config.gate_up_pipeline,
            prefetch_next_chunk=intermediate == K_CHUNK,
            chain_panel_group=2 if config.waves == 4 else 0,
        )
        config = replace(config, gate_up_pipeline=gate, preexpand_gate_activations=True)
    if intermediate == K_CHUNK and rows >= 512:
        return replace(
            config,
            gate_activation_lut=True,
            pack_down_slots=True,
            max_down_groups=8
            if (hidden, top_k) == (2048, 8)
            else config.max_down_groups,
        )
    if rows >= 2048:
        pack = (
            (hidden, intermediate) == (2048, 2 * K_CHUNK)
            or (intermediate == 3 * K_CHUNK and config.waves == 4)
            or (intermediate >= hidden and intermediate >= 1024)
        )
        return replace(config, gate_activation_lut=True, pack_down_slots=pack)
    return config


def can_pack_gate_scales(hidden: int, intermediate: int, experts: int) -> bool:
    """Bound the extra scale storage to a measured checkpoint shard."""
    scale_bytes = experts * 2 * intermediate * hidden // MX_BLOCK_K
    return (
        hidden >= 2048
        and intermediate >= 2 * K_CHUNK
        and experts >= 64
        and scale_bytes <= 16 * 1024**2
    )
