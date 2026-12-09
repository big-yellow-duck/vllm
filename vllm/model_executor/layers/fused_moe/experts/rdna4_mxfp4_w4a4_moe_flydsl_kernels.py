# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""FlyDSL kernels for checkpoint-packed E2M1 × E2M1 on RDNA4 FP8 WMMA.

A lane holds eight operand bytes at row lane % 16 and K starting at
8 * (lane // 16). Its eight accumulator values occupy column lane % 16
and rows starting at 8 * (lane // 16). Both operands use the same
even/odd K order when expanding adjacent E2M1 nibbles.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe_config import (
    HALF_K_CHUNK,
    K_CHUNK,
    MX_BLOCK_K,
    WAVE_COLUMNS,
    WAVE_SIZE,
    PrefillConfig,
)
from vllm.v1.attention.ops.flydsl_kernels.mma_utils import mma


def _ld(ptr, off, n, dt, atom):
    view = fx.make_view(ptr + off, fx.make_layout(n, 1))
    frag = fx.make_rmem_tensor(n, dt)
    fx.copy(fx.make_copy_atom(atom, dt), view, frag)
    return frag.load()


def _st(ptr, off, vec, n, dt, atom):
    view = fx.make_view(ptr + off, fx.make_layout(n, 1))
    frag = fx.make_rmem_tensor(n, dt)
    frag.store(vec)
    fx.copy(fx.make_copy_atom(atom, dt), frag, view)


def _g_ld(it, off, n, dt):
    return _ld(it, off, n, dt, fx.rocdl.BufferCopy(n * dt.width))


def _g_st(it, off, vec, n, dt):
    _st(it, off, vec, n, dt, fx.rocdl.BufferCopy(n * dt.width))


def _lds_ld(ptr, off, n, dt):
    return _ld(ptr, off, n, dt, fx.UniversalCopy(n * dt.width))


def _lds_st(ptr, off, vec, n, dt):
    _st(ptr, off, vec, n, dt, fx.UniversalCopy(n * dt.width))


def _store_reduced_values(output, row_offset, column, values, width, packed_panels):
    if packed_panels:
        wave_columns = packed_panels * 16
        wave_start = column // wave_columns * wave_columns
        for j in range_constexpr(width):
            packed = column % wave_columns + j
            lane = packed // packed_panels
            panel = packed % packed_panels
            _g_st(
                output,
                row_offset + wave_start + panel * 16 + lane,
                _vec([values[j].to(fx.BFloat16)], fx.BFloat16),
                1,
                fx.BFloat16,
            )
    else:
        _g_st(
            output,
            row_offset + column,
            _vec([a.to(fx.BFloat16) for a in values], fx.BFloat16),
            width,
            fx.BFloat16,
        )


def _vec(values, dt=fx.Float32):
    return fx.Vector.from_elements(list(values), dtype=dt)


def _lds_barrier():
    """Workgroup barrier that orders LDS only, so register prefetches of
    global memory stay in flight across it."""
    gpu.barrier(address_spaces=gpu.ir.ArrayAttr.get([gpu.lds_space()]))


def _pow2(biased):
    """fp32 2^(biased - 127) from an int32 biased exponent in [1, 254]."""
    return (biased << 23).bitcast(fx.Float32)


def _e4m3_pair(word):
    """Eight E2M1 codes (element 2j in the low nibble of byte j) as two words
    of E4M3 bytes worth each code's value times 2^-6: even elements, odd
    elements."""
    w = word.bitcast(fx.Uint32)
    even = ((w << 4) & 0x80808080) | ((w << 2) & 0x1C1C1C1C)
    odd = (w & 0x80808080) | ((w >> 2) & 0x1C1C1C1C)
    return even, odd


def _frag(word):
    """WMMA A/B operand (8 E4M3 values) from one word of codes."""
    even, odd = _e4m3_pair(word)
    return _vec([even, odd], fx.Uint32).bitcast(fx.Float8E4M3FN)


# E4M3 bytes of the E2M1 magnitudes 0..7 (0, 0.5, 1, 1.5, 2, 3, 4, 6) times
# 2^-5, low and high words; adding 8 * d to the nonzero bytes multiplies them
# by 2^d, exact (and normal) for d in [0, 11].
def _magnitude_words(exponent_offset):
    return (exponent_offset + 0x14100800) & -256, exponent_offset + 0x24201C18


def _frag_wf(word, t_lo, t_hi):
    """WMMA operand from one word of codes, magnitudes mapped through the
    table words (t_lo, t_hi) with v_perm_b32; even elements, odd elements."""
    w = word.bitcast(fx.Uint32)
    lo = (w & 0x07070707).bitcast(fx.Int32)
    hi = ((w >> 4) & 0x07070707).bitcast(fx.Int32)
    even = fx.Int32(fx.rocdl.perm_b32(t_hi, t_lo, lo)).bitcast(fx.Uint32)
    odd = fx.Int32(fx.rocdl.perm_b32(t_hi, t_lo, hi)).bitcast(fx.Uint32)
    even = even | ((w << 4) & 0x80808080)
    odd = odd | (w & 0x80808080)
    return _vec([even, odd], fx.Uint32).bitcast(fx.Float8E4M3FN)


def _wmma(a, b, c):
    """16x16x16 E4M3 WMMA with fp32 accumulation."""
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
    return mma(atom, c, a, b)


# ------------------------------------------------------------------ quantize


def _scale_exp(amax):
    """Quark "even" scale of a group with bf16 maximum `amax`: the maximum
    rounded to a power of two (up from a mantissa of 0.75), over 4, as an
    E8M0 exponent in [-127, 127]."""
    e = (((amax.bitcast(fx.Int32) >> 16) + 0x20) & 0x7F80) >> 7
    return (e == 0xFF).select(fx.Int32(127), fx.max(e - 129, fx.Int32(-127)))


def _code(v, inv):
    """E2M1 code of v * inv (inv = 2^-scale): |v| * inv rounded to a multiple
    of its E2M1 step (0.5 below 2, then 1, then 2) by adding and subtracting
    1.5 * 2^23 * step (fp32 addition rounds half to even), saturating at 6."""
    a = abs(v) * inv
    ea = fx.min(fx.max(a.bitcast(fx.Int32) >> 23, 127), 129)
    c = ((ea << 23) + ((22 << 23) | 0x400000)).bitcast(fx.Float32)
    rb = ((a + c) - c).minimumf(fx.Float32(6.0)).bitcast(fx.Int32)
    code = (rb == 0).select(fx.Int32(0), fx.max((rb >> 22) - 252, 1))
    return code | ((v.bitcast(fx.Int32) >> 28) & 8)


def _silu_mul(gate, up):
    """bf16(bf16(silu(gate)) * up) of bf16 values held in fp32, as
    silu_and_mul rounds it."""
    silu = gate / (fx.Float32(1.0) + fx.math.exp(-gate))
    prod = silu.to(fx.BFloat16).to(fx.Float32) * up
    return prod.to(fx.BFloat16).to(fx.Float32)


def _round_bf16(v):
    return v.to(fx.BFloat16).to(fx.Float32)


@functools.cache
def compile_quant(threads: int, *, expand: bool = False, chain: bool = False):
    """Quantize a K32 block per thread and optionally stage its exact FP8 codes."""

    @flyc.kernel
    def mxfp4_moe_quant(x: fx.Tensor, q: fx.Tensor, s: fx.Tensor, groups: fx.Int32):
        g = fx.block_idx.x * threads + fx.thread_idx.x
        bx, bq, bs = [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, q, s)]
        if g < groups:
            vals = []
            for j in range_constexpr(4):
                chunk = _g_ld(bx, g * MX_BLOCK_K + 8 * j, 8, fx.BFloat16)
                vals.extend(chunk[i].to(fx.Float32) for i in range(8))
            amax = fx.Float32(0.0)
            for i in range_constexpr(MX_BLOCK_K):
                amax = amax.maximumf(abs(vals[i]))
            sexp = _scale_exp(amax)
            inv = _pow2(127 - sexp)
            words = []
            for wi in range_constexpr(4):
                word = fx.Int32(0)
                for bi in range_constexpr(8):
                    word = word | (_code(vals[wi * 8 + bi], inv) << (4 * bi))
                words.append(word)
            if const_expr(expand):
                eb = sexp + 127
                factor_exponent = eb + 6
                span = fx.Int32(0)
                encoded = []
                if const_expr(chain):
                    mx = fx.max(eb, eb.shuffle_xor(1, 32))
                    mx = fx.max(mx, mx.shuffle_xor(2, 32))
                    mn = fx.min(eb, eb.shuffle_xor(1, 32))
                    mn = fx.min(mn, mn.shuffle_xor(2, 32))
                    span = (mx >= 7).select(mx - mn, fx.Int32(99))
                    ok = span <= 9
                    factor_exponent = ok.select(mx - 6, factor_exponent)
                    low, high = _magnitude_words((11 - mx + eb) * 0x08080808)
                    low = ok.select(low, fx.Int32(0x0C080400))
                    high = ok.select(high, fx.Int32(0x1C181410))
                    for j in range_constexpr(4):
                        pair = _frag_wf(words[j], low, high).bitcast(fx.Int32)
                        encoded.extend([pair[0], pair[1]])
                else:
                    for j in range_constexpr(4):
                        pair = _frag(words[j]).bitcast(fx.Int32)
                        encoded.extend([pair[0], pair[1]])
                for half in range_constexpr(2):
                    _g_st(
                        bq,
                        g * 8 + half * 4,
                        _vec(encoded[half * 4 : half * 4 + 4], fx.Int32),
                        4,
                        fx.Int32,
                    )
                # The low nine bits hold the biased factor exponent.
                metadata = factor_exponent | (span << 9)
                _g_st(bs, g, _vec([metadata], fx.Int32), 1, fx.Int32)
            else:
                _g_st(bq, g * 4, _vec(words, fx.Int32), 4, fx.Int32)
                _g_st(bs, g, _vec([(sexp + 127).to(fx.Uint8)], fx.Uint8), 1, fx.Uint8)

    @flyc.jit
    def launch(
        x: fx.Tensor,
        q: fx.Tensor,
        s: fx.Tensor,
        groups: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        mxfp4_moe_quant(x, q, s, groups).launch(
            grid=(grid,), block=(threads,), stream=stream
        )

    return launch


# ---------------------------------------------------------------------- gemm


def _act_quant_words(g0, g1, u0, u1):
    """MXFP4 codes of silu_and_mul over one row of a 32-column group spread
    over the 16 lanes of a half wave: lane j holds gate/up columns j (g0, u0)
    and 16 + j (g1, u1). Returns the scale exponent and, at lanes 0 and 8 of
    the half, code words (lane 8q holds words q and 2 + q of the group)."""
    h0, h1 = _silu_mul(g0, u0), _silu_mul(g1, u1)
    amax = abs(h0).maximumf(abs(h1))
    for off in (1, 2, 4, 8):
        amax = amax.maximumf(amax.shuffle_xor(off, 32))
    sexp = _scale_exp(amax)
    inv = _pow2(127 - sexp)
    words = []
    for hv in (h0, h1):
        c = _code(hv, inv)
        c = c | (c.shuffle_xor(1, 32) << 4)
        c = c | (c.shuffle_xor(2, 32) << 8)
        words.append(c | (c.shuffle_xor(4, 32) << 16))
    return sexp, words


@functools.cache
def compile_gemm(
    *,
    N: int,
    K: int,
    top_k: int,
    gate_up: bool,
    fold_weights: bool,
    config: PrefillConfig,
):
    """Compile one projection of the grouped expert GEMM.

    Each routed row refers to an input token and a top-k slot. Gate/up
    gathers the token and writes MXFP4 SiLU-and-mul values for that slot.
    Down reads those slot values, applies the router weight, and reduces
    the BF16 slot outputs in slot order.
    """
    SHORT_CHUNK = K % K_CHUNK != 0
    CHUNK_K = HALF_K_CHUNK if SHORT_CHUNK else K_CHUNK
    K_BLOCKS = CHUNK_K // MX_BLOCK_K
    CHAIN = not SHORT_CHUNK and gate_up and fold_weights and config.chain_gate_up
    A_DIV = top_k if gate_up else 1
    FUSE_REDUCTION = not gate_up and config.fuse_down_reduce
    WAVE_REDUCTION = FUSE_REDUCTION and config.wave_down_reduce
    PACKED_SLOTS = FUSE_REDUCTION and config.pack_down_slots
    GROUPED_SLOTS = FUSE_REDUCTION and (config.group_major_down_slots or PACKED_SLOTS)
    GATE_ACTIVATION_LUT = CHAIN and config.gate_activation_lut
    EXPANDED_ACTIVATIONS = gate_up and config.preexpand_gate_activations
    DOWN_GROUPS = 1 if gate_up else config.down_groups(N)
    ROTATION = config.gate_up_rotation if gate_up else 0
    pipeline = config.gate_up_pipeline if gate_up else config.down_pipeline
    CHAIN_PANEL_GROUP = pipeline.chain_panel_group

    TILE_M = config.tile_m
    TILE_N = config.tile_n if gate_up else config.down_tile_n
    WAVE_N = WAVE_COLUMNS if gate_up else config.down_wave_columns
    PREFETCH = pipeline.prefetch_next_chunk
    UNROLL_K32 = pipeline.unroll_k32
    SKIP_TERMINAL_STAGE = pipeline.skip_terminal_stage
    THREADS, WAVES = config.threads, config.waves
    M_PANELS = TILE_M // 16
    N_PANELS = WAVE_N // 16
    ACC_VALUES = M_PANELS * N_PANELS * 8
    SCALES_PER_ROW = K // MX_BLOCK_K
    WORDS_PER_ROW = K // 8
    COLUMN_TILES = N // TILE_N
    TILES_PER_GROUP = (
        config.gate_up_tiles(N) if gate_up else COLUMN_TILES // DOWN_GROUPS
    )
    COLUMN_GROUPS = COLUMN_TILES // TILES_PER_GROUP
    GROUP_COLUMNS = N // DOWN_GROUPS
    REDUCE_THREADS = WAVE_SIZE if WAVE_REDUCTION else THREADS
    REDUCE_WIDTH = next(
        (
            width
            for width in (8, 4, 2, 1)
            if GROUP_COLUMNS % (REDUCE_THREADS * width) == 0
        ),
        0,
    )
    REDUCE_STRIPES = (
        GROUP_COLUMNS // (REDUCE_THREADS * REDUCE_WIDTH) if REDUCE_WIDTH else 0
    )
    STRIPES_PER_BATCH = config.down_reduction_stripes
    PACKED_PANELS = N_PANELS if PACKED_SLOTS else 0
    K_CHUNKS = K // CHUNK_K
    LOADS_PER_THREAD = TILE_N * 4 // THREADS
    INTERMEDIATE = N // 2
    LDS_BUFFERS = pipeline.lds_buffers
    REUSE_ACTIVATIONS = not gate_up and config.down_activations_resident(N, K)
    ACTIVATION_SLOTS = K_CHUNKS if REUSE_ACTIVATIONS else LDS_BUFFERS
    SWIZZLED_LDS = config.lds_layout == "swizzled"
    WEIGHT_LDS_PITCH = config.weight_lds_pitch
    ACTIVATION_LDS_PITCH = config.activation_lds_pitch
    WEIGHT_SLOT_WORDS = TILE_N * WEIGHT_LDS_PITCH
    ACTIVATION_SLOT_WORDS = TILE_M * ACTIVATION_LDS_PITCH
    FACTOR_LDS_PITCH = config.factor_lds_pitch
    FACTOR_SLOT_WORDS = (K_CHUNK // MX_BLOCK_K) * FACTOR_LDS_PITCH
    assert N % TILE_N == 0 and K % CHUNK_K == 0 and THREADS == 4 * TILE_M
    assert not FUSE_REDUCTION or REDUCE_WIDTH > 0

    @fx.struct
    class Storage:
        row_factors: fx.Array[fx.Float32, ACTIVATION_SLOTS * FACTOR_SLOT_WORDS]
        packed_weights: fx.Array[fx.Int32, LDS_BUFFERS * WEIGHT_SLOT_WORDS]
        expanded_activations: fx.Array[
            fx.Int32, ACTIVATION_SLOTS * ACTIVATION_SLOT_WORDS
        ]
        completed_tokens: fx.Array[fx.Int32, TILE_M + int(WAVE_REDUCTION)]
        row_spans: fx.Array[fx.Int32, LDS_BUFFERS * WAVES]

    @flyc.kernel
    def mxfp4_moe_gemm(
        aq: fx.Tensor,
        ascale: fx.Tensor,
        wq: fx.Tensor,
        wscale: fx.Tensor,
        sorted_ids: fx.Tensor,
        expert_ids: fx.Tensor,
        num_post: fx.Tensor,
        out: fx.Tensor,
        out_s: fx.Tensor,
        topk_w: fx.Tensor,
        fin: fx.Tensor,
        wref: fx.Tensor,
        routed_rows: fx.Int32,
        blocks: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lane, wave = tid % WAVE_SIZE, tid // WAVE_SIZE
        lane_row, half_wave = lane % 16, lane // 16
        if const_expr(not gate_up):
            row_block, column_group = fx.block_idx.x % blocks, fx.block_idx.x // blocks
            first_tile = column_group * TILES_PER_GROUP
        else:
            row_block = fx.block_idx.x // COLUMN_GROUPS
            first_tile = (fx.block_idx.x % COLUMN_GROUPS) * TILES_PER_GROUP
        (
            activation_codes,
            activation_scales,
            weight_codes,
            weight_scales,
            sorted_slots,
            block_experts,
            padded_count,
            projection_output,
            projection_scales,
            router_weights,
            final_output,
            fold_references,
        ) = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (
                aq,
                ascale,
                wq,
                wscale,
                sorted_ids,
                expert_ids,
                num_post,
                out,
                out_s,
                topk_w,
                fin,
                wref,
            )
        ]
        padded_rows = _g_ld(padded_count, 0, 1, fx.Int32)[0]
        if row_block * TILE_M < padded_rows:
            expert = _g_ld(block_experts, row_block, 1, fx.Int32)[0]
            slot_ids = [
                _g_ld(
                    sorted_slots,
                    row_block * TILE_M + m_panel * 16 + lane_row,
                    1,
                    fx.Int32,
                )[0]
                for m_panel in range(M_PANELS)
            ]
            if const_expr(not gate_up):
                # Router weight of row m_panel * 16 + lane_row (padding rows read 0).
                slot_weights = [
                    _g_ld(
                        router_weights,
                        (s_ < routed_rows).select(s_, fx.Int32(0)),
                        1,
                        fx.Float32,
                    )[0]
                    for s_ in slot_ids
                ]
            storage = fx.SharedAllocator().allocate(Storage).peek()

            if const_expr(GROUPED_SLOTS):
                group_column = column_group * GROUP_COLUMNS
                group_slot_base = group_column * routed_rows

            def slot_offset(slot, column):
                if const_expr(GROUPED_SLOTS):
                    return (
                        group_slot_base + slot * GROUP_COLUMNS + column - group_column
                    )
                return slot * N + column

            def lds_slot(weight_slot, activation_slot):
                factors = storage.row_factors.ptr
                weights = storage.packed_weights.ptr
                activations = storage.expanded_activations.ptr
                spans = storage.row_spans.ptr
                if const_expr(LDS_BUFFERS == 2):
                    weights = weights + weight_slot * WEIGHT_SLOT_WORDS
                    spans = spans + weight_slot * WAVES
                if const_expr(ACTIVATION_SLOTS > 1):
                    factors = factors + activation_slot * FACTOR_SLOT_WORDS
                    activations = activations + activation_slot * ACTIVATION_SLOT_WORDS
                return factors, weights, activations, spans

            def weight_offset(row, block, half):
                if const_expr(SWIZZLED_LDS):
                    # Swizzle 64-bit pairs across each 16-row WMMA panel.
                    pair = (block * 2 + half) ^ ((row >> 1) & 7)
                    address = row * WEIGHT_LDS_PITCH + 2 * pair
                else:
                    address = row * WEIGHT_LDS_PITCH + block * 4 + 2 * half
                return address

            def activation_offset(row, block, half):
                if const_expr(SWIZZLED_LDS):
                    # Swizzle 128-bit quads across groups of eight rows.
                    quad = (block * 2 + half) ^ (row & 7)
                    address = row * ACTIVATION_LDS_PITCH + 4 * quad
                else:
                    address = row * ACTIVATION_LDS_PITCH + block * 8 + 4 * half
                return address

            # Four threads load a row, one 16-byte piece per K32 block.
            k_block, load_row = tid % 4, tid // 4
            if const_expr(SHORT_CHUNK):
                k_block = k_block % K_BLOCKS
            load_slot = _g_ld(sorted_slots, row_block * TILE_M + load_row, 1, fx.Int32)[
                0
            ]
            input_row = (load_slot < routed_rows).select(
                load_slot // A_DIV, fx.Int32(0)
            )
            # A gate/up tile splits its N panels across the two projections.
            TILE_STRIDE = TILE_N // 2 if gate_up else TILE_N
            if const_expr(gate_up):
                gate_start = wave * (WAVE_N // 2)
                wave_columns = [
                    gate_start,
                    gate_start + 16,
                    INTERMEDIATE + gate_start,
                    INTERMEDIATE + gate_start + 16,
                ]
            else:
                wave_columns = [
                    wave * WAVE_N + n_panel * 16 for n_panel in range(N_PANELS)
                ]
            # The loader's W rows (in the tile, and their column offsets).
            load_columns = []
            for i in range_constexpr(LOADS_PER_THREAD):
                r = (i * THREADS + tid) // 4
                col = r
                if const_expr(gate_up):
                    w_, nt_ = r // WAVE_N, (r % WAVE_N) // 16
                    col = (
                        w_ * (WAVE_N // 2)
                        + (nt_ % 2) * 16
                        + (nt_ // 2) * INTERMEDIATE
                        + r % 16
                    )
                load_columns.append((r, col))

            def prefetch_activations(chunk):
                if const_expr(EXPANDED_ACTIVATIONS):
                    group = input_row * SCALES_PER_ROW + chunk * K_BLOCKS + k_block
                    activation_words = []
                    for half in range_constexpr(2):
                        v = _g_ld(activation_codes, group * 8 + half * 4, 4, fx.Int32)
                        activation_words.extend(v[j] for j in range(4))
                    row_scale = _g_ld(activation_scales, group, 1, fx.Int32)[0]
                    return activation_words, row_scale
                v = _g_ld(
                    activation_codes,
                    input_row * WORDS_PER_ROW + chunk * (CHUNK_K // 8) + k_block * 4,
                    4,
                    fx.Int32,
                )
                activation_words = [v[j] for j in range(4)]
                if const_expr(CHAIN):
                    sa = _g_ld(
                        activation_scales,
                        input_row * SCALES_PER_ROW + chunk * 4,
                        4,
                        fx.Uint8,
                    )
                    sa4 = fx.Int32(0)
                    for j in range_constexpr(4):
                        sa4 = sa4 | ((sa[j].to(fx.Int32) & 0xFF) << (8 * j))
                    row_scale = sa4
                else:
                    sa = _g_ld(
                        activation_scales,
                        input_row * SCALES_PER_ROW + chunk * K_BLOCKS + k_block,
                        1,
                        fx.Uint8,
                    )[0]
                    row_scale = sa.to(fx.Int32) & 0xFF
                return activation_words, row_scale

            def prefetch_chunk(chunk, column_tile):
                """Load this thread's packed operands and scales."""
                weight_tile_base = expert * N + column_tile * TILE_STRIDE
                if const_expr(ROTATION):
                    chunk = (chunk + expert * ROTATION) % K_CHUNKS
                weight_words = []
                for i in range_constexpr(LOADS_PER_THREAD):
                    off = (
                        (weight_tile_base + load_columns[i][1]) * WORDS_PER_ROW
                        + chunk * (CHUNK_K // 8)
                        + k_block * 4
                    )
                    v = _g_ld(weight_codes, off, 4, fx.Int32)
                    weight_words.extend(v[j] for j in range(4))
                if const_expr(REUSE_ACTIVATIONS):
                    activation_words, row_scale = [], fx.Int32(0)
                else:
                    activation_words, row_scale = prefetch_activations(chunk)
                scale_words = []
                for n_panel in range_constexpr(N_PANELS):
                    if const_expr(SHORT_CHUNK):
                        column = (
                            column_tile * TILE_STRIDE + wave_columns[n_panel] + lane_row
                        )
                        if const_expr(pipeline.chunk_major_scales):
                            off = (expert * K_CHUNKS + chunk) * N + column
                        else:
                            off = (expert * N + column) * K_CHUNKS + chunk
                        weight_scale_words = (
                            _g_ld(weight_scales, off, 1, fx.Int16)[0].to(fx.Int32)
                            & 0xFFFF
                        )
                    elif const_expr(pipeline.chunk_major_scales):
                        column = (
                            column_tile * TILE_STRIDE + wave_columns[n_panel] + lane_row
                        )
                        scale_offset = (expert * K_CHUNKS + chunk) * N + column
                        weight_scale_words = _g_ld(
                            weight_scales, scale_offset, 1, fx.Int32
                        )[0]
                    else:
                        row = weight_tile_base + wave_columns[n_panel] + lane_row
                        weight_scale_words = _g_ld(
                            weight_scales,
                            row * (SCALES_PER_ROW // 4) + chunk,
                            1,
                            fx.Int32,
                        )[0]
                    scale_words.append(weight_scale_words)
                return weight_words, activation_words, row_scale, scale_words

            def stage_activations(activation_words, row_scale, buffers):
                lds_factors, _, lds_activations, lds_spans = buffers
                enc = []
                if const_expr(EXPANDED_ACTIVATIONS):
                    enc = activation_words
                    fa_ = _pow2(row_scale & 0x1FF)
                    span = row_scale >> 9
                elif const_expr(CHAIN):
                    # A row whose block exponents span at
                    # most 9 (largest mx >= 7) is staged folded: code *
                    # 2^(6 - (mx - e_b)) in E4M3 (exact), factor 2^(mx - 133)
                    # for all four blocks.
                    sa4 = fx.Int32(row_scale)
                    bj = [(sa4 >> (8 * j)) & 0xFF for j in range(4)]
                    mx = fx.max(fx.max(bj[0], bj[1]), fx.max(bj[2], bj[3]))
                    mn = fx.min(fx.min(bj[0], bj[1]), fx.min(bj[2], bj[3]))
                    eb = (sa4 >> (k_block * 8)) & 0xFF
                    span = (mx >= 7).select(mx - mn, fx.Int32(99))
                    ok = span <= 9
                    if const_expr(GATE_ACTIVATION_LUT):
                        t_lo, t_hi = _magnitude_words((11 - mx + eb) * 0x08080808)
                        # E4M3 bytes for the unfolded E2M1 magnitudes times 2^-6.
                        t_lo = ok.select(t_lo, fx.Int32(0x0C080400))
                        t_hi = ok.select(t_hi, fx.Int32(0x1C181410))
                        for j in range_constexpr(4):
                            pair = _frag_wf(activation_words[j], t_lo, t_hi).bitcast(
                                fx.Int32
                            )
                            enc.extend([pair[0], pair[1]])
                    else:
                        d8 = ok.select(11 - mx + eb, fx.Int32(0)) * 0x08080808
                        t_lo, t_hi = _magnitude_words(d8)
                        for j in range_constexpr(4):
                            f = _frag_wf(activation_words[j], t_lo, t_hi).bitcast(
                                fx.Int32
                            )
                            v = _frag(activation_words[j]).bitcast(fx.Int32)
                            enc.extend([ok.select(f[0], v[0]), ok.select(f[1], v[1])])
                    fa_ = ok.select(_pow2(mx - 6), _pow2(eb + 6))
                else:
                    for j in range_constexpr(4):
                        v = _frag(activation_words[j]).bitcast(fx.Int32)
                        enc.extend([v[0], v[1]])
                    fa_ = _pow2(fx.Int32(row_scale) + 6)
                if const_expr(CHAIN):
                    # Reduce the spans of the eight rows loaded by this wave.
                    for off in (4, 8, 16):
                        span = fx.max(span, span.shuffle_xor(off, 32))
                    if lane == 0:
                        _lds_st(
                            lds_spans,
                            wave,
                            _vec([span], fx.Int32),
                            1,
                            fx.Int32,
                        )
                for q in range_constexpr(2):
                    quad = _vec(enc[4 * q : 4 * q + 4], fx.Int32)
                    _lds_st(
                        lds_activations,
                        activation_offset(load_row, k_block, q),
                        quad,
                        4,
                        fx.Int32,
                    )
                # The swizzled pitch shifts each eight-row store to distinct banks.
                _lds_st(
                    lds_factors,
                    k_block * FACTOR_LDS_PITCH + load_row,
                    _vec([fa_]),
                    1,
                    fx.Float32,
                )

            def stage_chunk(weight_words, activation_words, row_scale, slot):
                """Publish the operands and their scale metadata in one slot."""
                buffers = lds_slot(slot, slot)
                lds_weights = buffers[1]
                for i in range_constexpr(LOADS_PER_THREAD):
                    for q in range_constexpr(2):
                        pair = weight_words[i * 4 + 2 * q : i * 4 + 2 * q + 2]
                        _lds_st(
                            lds_weights,
                            weight_offset(load_columns[i][0], k_block, q),
                            _vec(pair, fx.Int32),
                            2,
                            fx.Int32,
                        )
                if const_expr(not REUSE_ACTIVATIONS):
                    stage_activations(activation_words, row_scale, buffers)

            def publish_chunk(weight_words, activation_words, row_scale, slot):
                if const_expr(SHORT_CHUNK):
                    if tid % 4 < K_BLOCKS:
                        stage_chunk(weight_words, activation_words, row_scale, slot)
                else:
                    stage_chunk(weight_words, activation_words, row_scale, slot)

            def compute_column_tile(column_tile, first_scales):
                """Consume one column tile and stage the next."""
                tile_columns = [column_tile * TILE_STRIDE + c for c in wave_columns]
                weight_rows = [expert * N + c + lane_row for c in tile_columns]
                weight_bases, weight_base_bytes = [], []
                if const_expr(fold_weights):
                    weight_bases = [
                        _g_ld(fold_references, r_, 1, fx.Uint8)[0].to(fx.Int32) & 0xFF
                        for r_ in weight_rows
                    ]
                    # R - 5 in every byte, to take from the W scale words.
                    weight_base_bytes = [(r_ - 5) * 0x01010101 for r_ in weight_bases]
                if const_expr(gate_up):
                    output_column = tile_columns[0]
                next_tile = fx.min(column_tile + 1, first_tile + (TILES_PER_GROUP - 1))
                if const_expr(LDS_BUFFERS == 2):
                    # Keep alternating across column tiles, including odd K depths.
                    first_slot = ((column_tile - first_tile) * K_CHUNKS) & 1

                def prefetch_next(chunk, last_chunk):
                    next_chunk = last_chunk.select(fx.Int32(0), chunk + 1)
                    next_column = last_chunk.select(next_tile, column_tile)
                    return prefetch_chunk(next_chunk, next_column)

                def weight_slot(chunk):
                    if const_expr(LDS_BUFFERS == 2):
                        return (first_slot + chunk) & 1
                    return fx.Int32(0)

                def publish_next(payload, read_slot):
                    if const_expr(LDS_BUFFERS == 2):
                        write_slot = read_slot ^ 1
                    else:
                        _lds_barrier()
                        write_slot = read_slot
                    weights, activations, row_scale, _ = payload
                    publish_chunk(weights, activations, row_scale, write_slot)
                    _lds_barrier()

                def activation_fragments(lds_activations, m_panel, k_block):
                    row = m_panel * 16 + lane_row
                    offset = activation_offset(row, k_block, half_wave)
                    words = _lds_ld(lds_activations, offset, 4, fx.Int32)
                    return [
                        _vec([words[2 * pair], words[2 * pair + 1]], fx.Int32).bitcast(
                            fx.Float8E4M3FN
                        )
                        for pair in range(2)
                    ]

                def activation_factors(lds_factors, m_panel, k_block):
                    offset = k_block * FACTOR_LDS_PITCH + m_panel * 16 + 8 * half_wave
                    low = _lds_ld(lds_factors, offset, 4, fx.Float32)
                    high = _lds_ld(lds_factors, offset + 4, 4, fx.Float32)
                    return [low[i] for i in range(4)] + [high[i] for i in range(4)]

                def weight_fragments(lds_weights, n_panel, k_block, scales):
                    column = wave * WAVE_N + n_panel * 16 + lane_row
                    offset = weight_offset(column, k_block, half_wave)
                    words = _lds_ld(lds_weights, offset, 2, fx.Int32)
                    if const_expr(fold_weights):
                        # Replicate 8 * (block exponent - R + 5) across the bytes.
                        offset = fx.Int32(
                            fx.rocdl.perm_b32(
                                scales, scales, fx.Int32(k_block * 0x01010101)
                            )
                        )
                        low, high = _magnitude_words(offset)
                        fragments = [_frag_wf(words[i], low, high) for i in range(2)]
                    else:
                        fragments = [_frag(words[i]) for i in range(2)]
                    return fragments

                def accumulate_block(accumulators, scale_words, k_block, buffers):
                    """Apply K32 scales to one block's two-WMMA dot products."""
                    lds_factors, lds_weights, lds_activations, _ = buffers
                    zero = fx.Vector.filled(8, 0.0, fx.Float32)
                    a_fragments = [
                        activation_fragments(lds_activations, m, k_block)
                        for m in range(M_PANELS)
                    ]
                    w_fragments, w_factors = [], []
                    for n in range_constexpr(N_PANELS):
                        w_fragments.append(
                            weight_fragments(lds_weights, n, k_block, scale_words[n])
                        )
                        if const_expr(not fold_weights):
                            exponent = (scale_words[n] >> (8 * k_block)) & 0xFF
                            w_factors.append(_pow2(exponent + 6))

                    updated = []
                    for m in range_constexpr(M_PANELS):
                        a_factors = activation_factors(lds_factors, m, k_block)
                        for n in range_constexpr(N_PANELS):
                            dot = _wmma(a_fragments[m][0], w_fragments[n][0], zero)
                            dot = _wmma(a_fragments[m][1], w_fragments[n][1], dot)
                            first = (m * N_PANELS + n) * 8
                            if const_expr(fold_weights):
                                updated.extend(
                                    fx.fma(
                                        dot[i], a_factors[i], accumulators[first + i]
                                    )
                                    for i in range(8)
                                )
                            else:
                                updated.extend(
                                    fx.fma(
                                        dot[i],
                                        a_factors[i] * w_factors[n],
                                        accumulators[first + i],
                                    )
                                    for i in range(8)
                                )
                    return _vec(updated)

                def accumulate_chunk(accumulators, scale_words, buffers):
                    """Chain eight WMMAs, then apply one common row factor."""
                    lds_factors, lds_weights, lds_activations, _ = buffers
                    zero = fx.Vector.filled(8, 0.0, fx.Float32)
                    a_fragments = []
                    for k_block in range_constexpr(4):
                        a_fragments.append(
                            [
                                activation_fragments(lds_activations, m, k_block)
                                for m in range(M_PANELS)
                            ]
                        )
                    # The row factors are identical across the four K32 blocks.
                    factors = [
                        activation_factors(lds_factors, m, 0) for m in range(M_PANELS)
                    ]
                    updated = [None] * ACC_VALUES
                    if const_expr(CHAIN_PANEL_GROUP):
                        # Issue independent dot products between dependent WMMAs.
                        for first in range_constexpr(0, N_PANELS, CHAIN_PANEL_GROUP):
                            dots = [zero] * (CHAIN_PANEL_GROUP * M_PANELS)
                            for k_block in range_constexpr(4):
                                weights = [
                                    weight_fragments(
                                        lds_weights,
                                        first + n,
                                        k_block,
                                        scale_words[first + n],
                                    )
                                    for n in range(CHAIN_PANEL_GROUP)
                                ]
                                for half in range_constexpr(2):
                                    for n in range_constexpr(CHAIN_PANEL_GROUP):
                                        for m in range_constexpr(M_PANELS):
                                            index = n * M_PANELS + m
                                            dots[index] = _wmma(
                                                a_fragments[k_block][m][half],
                                                weights[n][half],
                                                dots[index],
                                            )
                            for n in range_constexpr(CHAIN_PANEL_GROUP):
                                for m in range_constexpr(M_PANELS):
                                    dot = dots[n * M_PANELS + m]
                                    offset = (m * N_PANELS + first + n) * 8
                                    for i in range_constexpr(8):
                                        updated[offset + i] = fx.fma(
                                            dot[i],
                                            factors[m][i],
                                            accumulators[offset + i],
                                        )
                        return _vec(updated)
                    for n in range_constexpr(N_PANELS):
                        w_fragments = []
                        for k_block in range_constexpr(4):
                            w_fragments.append(
                                weight_fragments(
                                    lds_weights, n, k_block, scale_words[n]
                                )
                            )
                        for m in range_constexpr(M_PANELS):
                            dot = zero
                            for k_block in range_constexpr(4):
                                a, w = a_fragments[k_block][m], w_fragments[k_block]
                                dot = _wmma(a[0], w[0], dot)
                                dot = _wmma(a[1], w[1], dot)
                            first = (m * N_PANELS + n) * 8
                            for i in range_constexpr(8):
                                updated[first + i] = fx.fma(
                                    dot[i], factors[m][i], accumulators[first + i]
                                )
                    return _vec(updated)

                def accumulate_blocks(accumulators, scale_words, buffers):
                    if const_expr(UNROLL_K32):
                        for block in range_constexpr(K_BLOCKS):
                            accumulators = accumulate_block(
                                accumulators, scale_words, block, buffers
                            )
                    else:
                        for block, state in range(
                            0, K_BLOCKS, 1, init=[accumulators], unroll=1
                        ):  # ty: ignore[no-matching-overload, not-iterable]
                            updated = accumulate_block(
                                fx.Vector(state[0]),
                                scale_words,
                                fx.Int32(block),
                                buffers,
                            )
                            result = yield [updated]
                        accumulators = fx.Vector(result)
                    return accumulators

                def consume_chunk(accumulators, weight_scale_words, chunk):
                    read_slot = weight_slot(chunk)
                    if const_expr(REUSE_ACTIVATIONS):
                        buffers = lds_slot(read_slot, chunk)
                    else:
                        buffers = lds_slot(read_slot, read_slot)
                    if const_expr(CHAIN):
                        # Chain the chunk when its rows (staged span) plus
                        # this wave's columns span at most 9 exponents.
                        weight_span = fx.Int32(0)
                        for w_ in weight_scale_words:
                            bw_ = [(w_ >> (8 * j)) & 0xFF for j in range(4)]
                            hi_ = fx.max(fx.max(bw_[0], bw_[1]), fx.max(bw_[2], bw_[3]))
                            lo_ = fx.min(fx.min(bw_[0], bw_[1]), fx.min(bw_[2], bw_[3]))
                            weight_span = fx.max(weight_span, hi_ - lo_)
                        for off in (1, 2, 4, 8):
                            weight_span = fx.max(
                                weight_span, weight_span.shuffle_xor(off, 32)
                            )
                        row_spans = _lds_ld(buffers[3], fx.Int32(0), WAVES, fx.Int32)
                        activation_span = fx.max(row_spans[0], row_spans[1])
                        if const_expr(WAVES == 4):
                            activation_span = fx.max(
                                activation_span, fx.max(row_spans[2], row_spans[3])
                            )
                    if const_expr(fold_weights):
                        weight_scale_words = [
                            (w_ - r_) << 3
                            for w_, r_ in zip(weight_scale_words, weight_base_bytes)
                        ]
                    if const_expr(CHAIN):
                        if activation_span + weight_span <= 9:
                            accumulators = accumulate_chunk(
                                accumulators, weight_scale_words, buffers
                            )
                        else:
                            accumulators = accumulate_blocks(
                                accumulators, weight_scale_words, buffers
                            )
                    else:
                        accumulators = accumulate_blocks(
                            accumulators, weight_scale_words, buffers
                        )
                    return accumulators

                accumulators = fx.Vector.filled(ACC_VALUES, 0.0, fx.Float32)
                if const_expr(SKIP_TERMINAL_STAGE and TILES_PER_GROUP == 1):
                    steps = fx.Int32(K_CHUNKS - 1)
                elif const_expr(SKIP_TERMINAL_STAGE):
                    steps = (column_tile == next_tile).select(
                        fx.Int32(K_CHUNKS - 1), fx.Int32(K_CHUNKS)
                    )
                else:
                    steps = fx.Int32(K_CHUNKS)
                for chunk, state in range(
                    0, steps, 1, init=[accumulators, *first_scales]
                ):  # ty: ignore[no-matching-overload, not-iterable]
                    chunk = fx.Int32(chunk)
                    last = chunk == K_CHUNKS - 1
                    if const_expr(PREFETCH):
                        next_stage = prefetch_next(chunk, last)
                    accumulators = consume_chunk(
                        fx.Vector(state[0]), [fx.Int32(v) for v in state[1:]], chunk
                    )
                    if const_expr(not PREFETCH):
                        # Load after the WMMAs to shorten operand live ranges.
                        next_stage = prefetch_next(chunk, last)
                    publish_next(next_stage, weight_slot(chunk))
                    result = yield [accumulators, *next_stage[3]]
                accumulators = fx.Vector(result[0])
                final_scales = [fx.Int32(v) for v in result[1:]]
                if const_expr(SKIP_TERMINAL_STAGE):
                    # The final chunk has no successor and leaves LDS untouched.
                    if const_expr(TILES_PER_GROUP == 1):
                        accumulators = consume_chunk(
                            accumulators, final_scales, fx.Int32(K_CHUNKS - 1)
                        )
                    else:
                        if column_tile == next_tile:
                            accumulators = consume_chunk(
                                accumulators, final_scales, fx.Int32(K_CHUNKS - 1)
                            )
                if const_expr(fold_weights):
                    # From units of 2^(R - 127) to values (exact).
                    pr = [_pow2(r_) for r_ in weight_bases]
                    accumulators = _vec(
                        [
                            accumulators[t * 8 + i] * pr[t % N_PANELS]
                            for t in range(M_PANELS * N_PANELS)
                            for i in range(8)
                        ]
                    )

                for m_panel in range_constexpr(M_PANELS):
                    for i in range_constexpr(8):
                        s = fx.Int32(
                            gpu.shuffle_idx(slot_ids[m_panel], 8 * half_wave + i, 32)
                        )
                        vals = [
                            accumulators[(m_panel * N_PANELS + n_panel) * 8 + i]
                            for n_panel in range(N_PANELS)
                        ]
                        if const_expr(gate_up):
                            g0, g1, u0, u1 = [_round_bf16(v) for v in vals]
                            sexp, words = _act_quant_words(g0, g1, u0, u1)
                            if (s < routed_rows) & (lane_row % 8 == 0):
                                base = (
                                    s * (INTERMEDIATE // 8)
                                    + output_column // 8
                                    + lane_row // 8
                                )
                                _g_st(
                                    projection_output,
                                    base,
                                    _vec([words[0]], fx.Int32),
                                    1,
                                    fx.Int32,
                                )
                                _g_st(
                                    projection_output,
                                    base + 2,
                                    _vec([words[1]], fx.Int32),
                                    1,
                                    fx.Int32,
                                )
                                if lane_row == 0:
                                    _g_st(
                                        projection_scales,
                                        s * (INTERMEDIATE // MX_BLOCK_K)
                                        + output_column // MX_BLOCK_K,
                                        _vec([(sexp + 127).to(fx.Uint8)], fx.Uint8),
                                        1,
                                        fx.Uint8,
                                    )
                        else:
                            w = fx.Float32(
                                gpu.shuffle_idx(
                                    slot_weights[m_panel], 8 * half_wave + i, 32
                                )
                            )
                            if s < routed_rows:
                                if const_expr(PACKED_SLOTS):
                                    # In each wave tile, the N panels of a lane
                                    # are adjacent in the intermediate slot.
                                    packed_column = (
                                        tile_columns[0] + lane_row * N_PANELS
                                    )
                                    _g_st(
                                        projection_output,
                                        slot_offset(s, packed_column),
                                        _vec(
                                            [(v * w).to(fx.BFloat16) for v in vals],
                                            fx.BFloat16,
                                        ),
                                        N_PANELS,
                                        fx.BFloat16,
                                    )
                                else:
                                    for n_panel in range_constexpr(N_PANELS):
                                        v = vals[n_panel] * w
                                        _g_st(
                                            projection_output,
                                            slot_offset(
                                                s, tile_columns[n_panel] + lane_row
                                            ),
                                            _vec([v.to(fx.BFloat16)], fx.BFloat16),
                                            1,
                                            fx.BFloat16,
                                        )
                return final_scales

            initial_weights, initial_activations, initial_row_scale, first_scales = (
                prefetch_chunk(fx.Int32(0), first_tile)
            )
            publish_chunk(
                initial_weights, initial_activations, initial_row_scale, fx.Int32(0)
            )
            if const_expr(REUSE_ACTIVATIONS):
                for chunk in range_constexpr(K_CHUNKS):
                    packed, scale = prefetch_activations(fx.Int32(chunk))
                    stage_activations(
                        packed, scale, lds_slot(fx.Int32(0), fx.Int32(chunk))
                    )
            _lds_barrier()
            if const_expr(TILES_PER_GROUP == 1):
                compute_column_tile(first_tile, first_scales)
            else:
                for ntl, tstate in range(0, TILES_PER_GROUP, 1, init=first_scales):  # ty: ignore[no-matching-overload, not-iterable]
                    sw_next = compute_column_tile(
                        first_tile + fx.Int32(ntl), [fx.Int32(v) for v in tstate]
                    )
                    tres = yield sw_next  # noqa: F841

            if const_expr(FUSE_REDUCTION):
                # Publish each BF16 slot before incrementing its token's counter.
                # The last arrival in this column group reduces all slots.
                agent = fx.rocdl.SyncScope.Agent
                fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Release)
                gpu.barrier()
                lds_completed_tokens = storage.completed_tokens.ptr
                if tid < TILE_M:
                    if const_expr(WAVE_REDUCTION):
                        srow = slot_ids[0]
                        if const_expr(M_PANELS == 2):
                            srow = (half_wave == 0).select(srow, slot_ids[1])
                    else:
                        srow = _g_ld(
                            sorted_slots, row_block * TILE_M + tid, 1, fx.Int32
                        )[0]
                    tok = fx.Int32(-1)
                    if srow < routed_rows:
                        t = srow // top_k
                        ctr = column_group * (routed_rows // top_k) + t
                        ptr = fx.inttoptr(
                            fx.PointerType.get(
                                fx.Int32.ir_type, fx.AddressSpace.Global, 4
                            ),
                            fx.ptrtoint(fx.get_iter(out_s)) + fx.Int64(ctr) * 4,
                        )
                        old = fx.atomic_add(
                            ptr,
                            fx.Int32(1),
                            syncscope=agent,
                            ordering=fx.AtomicOrdering.AcqRel,
                        )
                        if old == top_k - 1:
                            tok = t
                    if const_expr(WAVE_REDUCTION):
                        # The first wave packs its completed tokens after the count.
                        mask = fx.Int64(fx.rocdl.ballot(fx.Int64.ir_type, tok >= 0)).to(
                            fx.Uint32
                        )
                        lower_lanes = (fx.Uint32(1) << lane.to(fx.Uint32)) - 1
                        if tok >= 0:
                            rank = fx.Int32(fx.ctpop(mask & lower_lanes))
                            _lds_st(
                                lds_completed_tokens,
                                rank + 1,
                                _vec([tok], fx.Int32),
                                1,
                                fx.Int32,
                            )
                        if tid == 0:
                            count = fx.Int32(fx.ctpop(mask))
                            _lds_st(
                                lds_completed_tokens,
                                fx.Int32(0),
                                _vec([count], fx.Int32),
                                1,
                                fx.Int32,
                            )
                    else:
                        _lds_st(
                            lds_completed_tokens,
                            tid,
                            _vec([tok], fx.Int32),
                            1,
                            fx.Int32,
                        )
                gpu.barrier()
                # Every thread acquires: a workgroup can span two L0 caches.
                fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Acquire)

                def reduce_token(tok, reducer_lane):
                    for first in range_constexpr(0, REDUCE_STRIPES, STRIPES_PER_BATCH):
                        end = min(first + STRIPES_PER_BATCH, REDUCE_STRIPES)
                        columns = [
                            column_group * GROUP_COLUMNS
                            + (c * REDUCE_THREADS + reducer_lane) * REDUCE_WIDTH
                            for c in range_constexpr(first, end)
                        ]
                        sums = [[fx.Float32(0.0)] * REDUCE_WIDTH for _ in columns]
                        for slot_index in range_constexpr(top_k):
                            # Interleave the stripe loads while keeping slot order.
                            slot = tok * top_k + slot_index
                            values = [
                                _g_ld(
                                    projection_output,
                                    slot_offset(slot, column),
                                    REDUCE_WIDTH,
                                    fx.BFloat16,
                                )
                                for column in columns
                            ]
                            sums = [
                                [
                                    acc[j] + value[j].to(fx.Float32)
                                    for j in range(REDUCE_WIDTH)
                                ]
                                for acc, value in zip(sums, values)
                            ]
                        for column, acc in zip(columns, sums):
                            _store_reduced_values(
                                final_output,
                                tok * N,
                                column,
                                acc,
                                REDUCE_WIDTH,
                                PACKED_PANELS,
                            )

                if const_expr(WAVE_REDUCTION):
                    count = _lds_ld(lds_completed_tokens, fx.Int32(0), 1, fx.Int32)[0]
                    for r in range(wave, count, WAVES):
                        tok = _lds_ld(
                            lds_completed_tokens, fx.Int32(r) + 1, 1, fx.Int32
                        )[0]
                        reduce_token(tok, lane)
                else:
                    for r in range(0, TILE_M):
                        tok = _lds_ld(lds_completed_tokens, fx.Int32(r), 1, fx.Int32)[0]
                        if tok >= 0:
                            reduce_token(tok, tid)

    @flyc.jit
    def launch(
        aq: fx.Tensor,
        ascale: fx.Tensor,
        wq: fx.Tensor,
        wscale: fx.Tensor,
        sorted_ids: fx.Tensor,
        expert_ids: fx.Tensor,
        num_post: fx.Tensor,
        out: fx.Tensor,
        out_s: fx.Tensor,
        topk_w: fx.Tensor,
        fin: fx.Tensor,
        wref: fx.Tensor,
        routed_rows: fx.Int32,
        blocks: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        mxfp4_moe_gemm(
            aq, ascale, wq, wscale, sorted_ids, expert_ids, num_post, out, out_s,
            topk_w, fin, wref, routed_rows, blocks,
        ).launch(grid=(grid,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch
