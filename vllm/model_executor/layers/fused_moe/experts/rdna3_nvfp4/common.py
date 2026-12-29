# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import flydsl.compiler as flyc
import flydsl.expr as fx

from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from .config import BF16_VALUES, DOWN, MMA, PALETTE_WORDS, SCALE_CODES, WAVE


def _expert_rows(packed, scales, expert):
    # Widen before applying the expert stride, before any buffer descriptor
    # is built. Offsets within the resulting matrices still fit in int32.
    index64 = expert.to(fx.Int64)
    weights = fx.slice(packed, (index64, None, None))
    factors = fx.slice(scales, (index64, None, None))
    return weights, factors


def _softcap(x, beta):
    # Compute beta * tanh(x / beta) without a tanhf libcall or exp overflow.
    z = fx.absf(x) * (1.0 / beta)
    decay = fx.exp2(z * (-2.0 * math.log2(math.e)))
    capped = fx.copysign((1.0 - decay) / (1.0 + decay) * beta, x)
    # Avoid cancellation near zero, where tanh(z) rounds to z in FP32.
    return (z < 2.0**-12).select(x, capped)


def _activation_factors(gate, up, act):
    activation, beta, linear_beta, _ = act
    if activation == MoEActivation.SITU.value:
        # SiTU uses the original gate for sigmoid and rounds only the product.
        sigmoid = 1.0 / (1.0 + fx.exp2(gate * -math.log2(math.e)))
        if linear_beta > 0:
            up = _softcap(up, linear_beta)
        return _softcap(gate, beta) * sigmoid, up
    if activation == MoEActivation.SILU.value:
        arg = gate
    elif activation == MoEActivation.GELU_TANH.value:
        # (1 + tanh(x)) / 2 = sigmoid(2x). Avoid a device tanhf libcall.
        cube = gate * gate * gate
        arg = (gate + cube * 0.044715) * math.sqrt(8.0 / math.pi)
    else:
        raise ValueError(f"Unsupported RDNA 3 NVFP4 MoE activation: {activation}")
    value = gate / (1.0 + fx.exp2(arg * -math.log2(math.e)))
    return value.to(fx.BFloat16).to(fx.Float32), up


@flyc.kernel
def _activation_table_impl(table: fx.Tensor, ACT: fx.Constexpr):
    # Each BF16 bit pattern becomes the high half of one FP32 value.
    key = fx.block_idx.x * 256 + fx.thread_idx.x
    x = (key.to(fx.Uint32) << 16).bitcast(fx.Float32)
    factor, linear = _activation_factors(x, x, ACT)
    table[key] = factor
    if fx.const_expr(ACT[0] == MoEActivation.SITU.value and ACT[2] > 0):
        table[key + BF16_VALUES] = linear


@flyc.jit
def _launch_activation_table_impl(
    table: fx.Tensor, ACT: fx.Constexpr, stream: fx.Stream
):
    _activation_table_impl(table, ACT).launch(
        grid=(BF16_VALUES // 256, 1, 1), block=(256, 1, 1), stream=stream
    )


def _activate_and_mul(gate, up, act, table=None):
    # Match vLLM's BF16 projection rounding.
    activation, _, linear_beta, lookup = act
    gate = gate.to(fx.BFloat16).to(fx.Float32)
    up = up.to(fx.BFloat16).to(fx.Float32)
    if lookup:
        assert table is not None
        factor = table[(gate.bitcast(fx.Uint32) >> 16).to(fx.Int32)]
        if activation == MoEActivation.SITU.value and linear_beta > 0:
            up = table[BF16_VALUES + (up.bitcast(fx.Uint32) >> 16).to(fx.Int32)]
    else:
        factor, up = _activation_factors(gate, up, act)
    return (factor * up).to(fx.BFloat16)


def _fragments(tensor, lane, rows, cols, transpose):
    # Only the shapes and strides of these views determine fragment ownership.
    # Transposition swaps the operands and the two axes of the accumulator.
    m, n = (cols, rows) if transpose else (rows, cols)

    def matrix(h, w):
        return fx.make_view(fx.get_iter(tensor), fx.make_layout((h, w), (w, 1)))

    atom = fx.make_mma_atom(fx.rocdl.WMMA(MMA, MMA, MMA, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread = mma.thr_slice(lane)
    lhs = thread.make_fragment_A(matrix(m, MMA))
    rhs = thread.make_fragment_B(matrix(n, MMA))
    accum = thread.make_fragment_C(matrix(m, n))
    up_accum = fx.make_fragment_like(accum)
    copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    mapping = fx.make_tiled_copy_C(copy, mma).get_slice(lane)
    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, n))
    )
    owned = mapping.partition_D(coordinates)
    return (
        atom,
        lhs,
        rhs,
        accum,
        up_accum,
        owned,
        mapping.retile(accum),
        mapping.retile(up_accum),
    )


def _channel(col):
    # The two half-waves own even and odd rows of transposed C.
    # Select weight rows so each lane stores eight consecutive channels.
    return col // MMA * MMA + (col % MMA) // 2 + (col % 2) * (MMA // 2)


def _write_panel(output, route, col, data, up, start, weight, act, width, table=None):
    # One lane owns eight consecutive channels of one route.
    op = fx.UniversalCopy128b() if width == 8 else fx.UniversalCopy64b()
    write = fx.make_copy_atom(op, fx.BFloat16)
    dest = fx.flat_divide(output, (1, width))
    for chunk in fx.range_constexpr(8 // width):
        part = fx.make_rmem_tensor(width, fx.BFloat16)
        for j in fx.range_constexpr(width):
            idx = start + chunk * width + j
            if fx.const_expr(act == DOWN):
                part[j] = (data[idx] * weight).to(fx.BFloat16)
            else:
                part[j] = _activate_and_mul(data[idx], up[idx], act, table)
        dst = fx.slice(dest, (0, None, route, col // width + chunk))
        fx.copy(write, part, dst)


def _output_coordinates(rows, columns, threads):
    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((rows, columns))
    )
    coordinate_tiles = fx.flat_divide(coordinates, (1, threads))
    block_coordinates = fx.slice(
        coordinate_tiles, (0, None, fx.block_idx.y, fx.block_idx.x)
    )
    coordinate = block_coordinates[fx.thread_idx.x]
    return fx.get_scalar(coordinate[0]), fx.get_scalar(coordinate[1])


def _decode_e4m3_scale(b_scale_byte):
    """Decode E4M3FN scale bits into FP32, including subnormals and NaN."""
    magnitude = (b_scale_byte & 127).to(fx.Uint32)
    normal_bits = fx.Uint32(0x3C000000) + (magnitude << 20)
    subnormal = (magnitude & 7).to(fx.Float32) * (2.0**-9)
    bits = (magnitude < 8).select(subnormal.bitcast(fx.Uint32), normal_bits)
    sign = (b_scale_byte.to(fx.Uint32) & 128) << 24
    bits = (magnitude == 127).select(fx.Uint32(0x7FC00000), bits | sign)
    return bits.bitcast(fx.Float32)


def _permute(hi, lo, selector):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(selector))
    )


def _decode_word(word, palette):
    # Interleave the two nibble streams into selectors for four adjacent K.
    decoded = fx.make_rmem_tensor(4, fx.Uint32)
    for half in fx.range_constexpr(2):
        codes = _permute(word >> 4, word, 0x05010400 + half * 0x02020202)
        indices = codes & 0x07070707
        low = _permute(palette[1], palette[0], indices)
        signs = (codes << 4) & 0x80808080
        high = _permute(palette[3], palette[2], indices) ^ signs
        decoded[2 * half] = _permute(high, low, 0x05010400)
        decoded[2 * half + 1] = _permute(high, low, 0x07030602)
    return decoded.load().bitcast(fx.BFloat16)


def _level_pairs(level):
    values = fx.make_rmem_tensor(8, fx.BFloat16)
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    for i in fx.range_constexpr(8):
        values[i] = (level * levels[i]).to(fx.BFloat16)
    return values.load().bitcast(fx.Uint32)


@flyc.jit
def _direct_pairs(level, pairs):
    # The two mantissas of the nonzero E2M1 levels are 1 and 1.5. For
    # normal values scaling by a power of two commutes with BF16 rounding.
    # Leave room for 0.5 and 6 at the two ends of the exponent range.
    magnitude = fx.absf(level)
    if (level == 0.0) | ((magnitude >= 2.0**-124) & (magnitude <= 2.0**120)):
        bases = fx.make_rmem_tensor(2, fx.BFloat16)
        bases[0] = level.to(fx.BFloat16)
        bases[1] = (level * 1.5).to(fx.BFloat16)
        pair = bases.load().bitcast(fx.Uint32)[0]
        # Increment each BF16 exponent in the packed pair. Zero keeps its
        # sign but needs no adjustment. The low half of the first pair is ±0.
        step = (level == 0.0).select(fx.Uint32(0), fx.Uint32(0x00800080))
        pairs[0] = ((pair << 16) - (step & fx.Uint32(0xFFFF0000))) | (pair & 0x8000)
        pairs[1] = pair
        pairs[2] = pair + step
        pairs[3] = pair + step + step
    else:
        pairs.store(_level_pairs(level))


def _palette_entry(scale, factor, compact=False):
    level = scale * factor
    if compact:
        data = fx.make_rmem_tensor(4, fx.Uint32)
        _direct_pairs(level, data)
        pairs = data.load()
    else:
        pairs = _level_pairs(level)
    registers = fx.make_rmem_tensor(4, fx.Int32)
    for j in fx.range_constexpr(2):
        low = _permute(pairs[2 * j + 1], pairs[2 * j], 0x06040200)
        high = _permute(pairs[2 * j + 1], pairs[2 * j], 0x07050301)
        registers[j] = low.bitcast(fx.Int32)
        registers[j + 2] = high.bitcast(fx.Int32)
    return registers


def _write_palette(table, row, key, scale, factor):
    registers = _palette_entry(scale, factor)
    rows = fx.flat_divide(table, (1, 1, 4))
    dest = fx.slice(rows, (0, 0, None, row, key, 0))
    fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), registers, dest)


@flyc.kernel
def _palette_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    routing: fx.Tensor,
    E: fx.Constexpr,
    BANKS: fx.Constexpr,
    USE_COUNTS: fx.Constexpr,
):
    # Short direct batches own one bank per route, including duplicate IDs.
    bank = fx.block_idx.x % BANKS
    expert = routing[bank] if BANKS < E else bank
    valid = (expert >= 0) & (expert < E)
    if fx.const_expr(USE_COUNTS):
        valid = routing[bank] > 0
    if valid:
        key = fx.thread_idx.x
        factor = (fx.block_idx.x < BANKS).select(g1[expert], g2[expert])
        _write_palette(table, fx.block_idx.x, key, _decode_e4m3_scale(key), factor)


@flyc.jit
def _launch_palette_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    routing: fx.Tensor,
    E: fx.Constexpr,
    BANKS: fx.Constexpr,
    USE_COUNTS: fx.Constexpr,
    stream: fx.Stream,
):
    _palette_impl(g1, g2, table, routing, E, BANKS, USE_COUNTS).launch(
        grid=(2 * BANKS, 1, 1), block=(SCALE_CODES, 1, 1), stream=stream
    )


def _allocate_palette():
    return (
        fx.SharedAllocator()
        .allocate(fx.Array[fx.Int32, SCALE_CODES * PALETTE_WORDS, 16])
        .peek()
        .view(
            fx.make_layout(
                (1, SCALE_CODES, PALETTE_WORDS),
                (SCALE_CODES * PALETTE_WORDS, PALETTE_WORDS, 1),
            )
        )
    )


def _stage_palette(shared, palette, bank, waves, inline=False):
    # All waves in the block belong to one expert. The fused direct gate
    # gets the global scale instead of a precomputed table.
    atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    if inline:
        factor = palette[bank]
    else:
        table = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(palette, max_size=False), (1, 1, PALETTE_WORDS)
        )
        load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)
    for cycle in fx.range_constexpr(SCALE_CODES // (WAVE * waves)):
        key = fx.thread_idx.x + cycle * WAVE * waves
        if inline:
            entry = _palette_entry(_decode_e4m3_scale(key), factor)
        else:
            entry = fx.make_rmem_tensor(PALETTE_WORDS, fx.Int32)
            fx.copy(load, fx.slice(table, (0, 0, None, bank, key, 0)), entry)
        fx.copy(atom, entry, fx.slice(shared, (0, key, None)))
    fx.barrier()
    return fx.flat_divide(shared, (1, 1, PALETTE_WORDS)), atom


def _lookup_palette(rows, load, bank, code):
    key = fx.Int32(code) & 255
    source = fx.slice(rows, (0, 0, None, bank, key, 0))
    entry = fx.make_rmem_tensor(PALETTE_WORDS, fx.Int32)
    fx.copy(load, source, entry)
    return entry.load().bitcast(fx.Uint32)
