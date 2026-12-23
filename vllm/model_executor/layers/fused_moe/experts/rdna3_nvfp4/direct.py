# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import flydsl.compiler as flyc
import flydsl.expr as fx

from .common import (
    _decode_e4m3_scale,
    _decode_word,
    _depth_lane,
    _dot_bf16_pair,
    _output_coordinates,
    _silu,
    _write_palette,
)
from .config import GROUP_K, THREADS, WAVE


def _bank(route, expert, routes, experts):
    bank_row = route if routes < experts else expert
    return bank_row


def _panel(block, band, span, routes):
    panel_number = (band // routes) * span + block % span
    return panel_number


@flyc.kernel
def _direct_palette_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
):
    bank = fx.block_idx.x // 2
    plane = fx.block_idx.x % 2
    # For a short route list each slot writes its own row. Even two slots
    # choosing the same expert cannot race. Cap the table at E banks per plane.
    expert = ids[bank] if R < E else bank
    if (expert >= 0) & (expert < E):
        key = fx.thread_idx.x
        scale = _decode_e4m3_scale(key)
        factor = (plane == 0).select(g1[expert], g2[expert])
        _write_palette(table, plane * min(R, E) + bank, key, scale, factor)


@flyc.jit
def _launch_direct_palette_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    stream: fx.Stream,
):
    _direct_palette_impl(g1, g2, table, ids, R, E).launch(
        grid=(2 * min(R, E), 1, 1), block=(256, 1, 1), stream=stream
    )


@flyc.kernel
def _direct_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    PAIR: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    STRIPS: fx.Constexpr,
):
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    # A single lane per column can give the entire wave a common address.
    # Offset BF16 rows still need a 16-bit load at the exact byte address.
    source_a = a if ALIGNED else fx.rocdl.make_buffer_tensor(a, max_size=False)
    a_groups = fx.flat_divide(source_a, (1, GROUP_K))
    STEPS = 4 if K % (4 * GROUP_K) == 0 else 1
    groups = fx.flat_divide(packed, (1, 1, 8 * STEPS))
    scales_view = fx.flat_divide(scales, (1, 1, STEPS))
    load_a = fx.make_copy_atom(
        fx.UniversalCopy128b() if ALIGNED else fx.rocdl.BufferCopy16b(0), fx.BFloat16
    )
    load_w = fx.make_copy_atom(
        (fx.UniversalCopy128b() if STEPS > 1 else fx.UniversalCopy64b())
        if ALIGNED
        else fx.UniversalCopy8b(),
        fx.Uint8,
    )
    load_s = fx.make_copy_atom(
        (fx.UniversalCopy32b() if STEPS == 4 else fx.UniversalCopy16b())
        if ALIGNED and STEPS > 1
        else fx.UniversalCopy8b(),
        fx.Uint8,
    )
    lane = fx.thread_idx.x
    # A power-of-two lane group must partition the complete K windows.
    CHUNKS = K // (GROUP_K * STEPS)
    SUB = min(32 if PAIR else 8, CHUNKS & -CHUNKS)
    COLS = WAVE // SUB
    limb = _depth_lane(lane, SUB)
    if fx.const_expr(STRIPS):
        WIDTH = 64
        COLUMNS = (N + COLS - 1) // COLS
        SPAN = min(WIDTH, COLUMNS & -COLUMNS)
        band = fx.block_idx.x // SPAN
        route = band % R
        panel = _panel(fx.block_idx.x, band, SPAN, R)
        requested = panel * COLS + lane // SUB
    else:
        route = fx.block_idx.x // fx.ceildiv(N, COLS)
        requested = (fx.block_idx.x % fx.ceildiv(N, COLS)) * COLS + lane // SUB
    column = requested if N % COLS == 0 else fx.min(requested, N - 1)
    activation = fx.make_rmem_tensor(8, fx.Uint32)
    main_sum = fx.make_rmem_tensor(2, fx.Float32)
    up_sum = fx.make_rmem_tensor(2, fx.Float32)
    palette_rows = fx.flat_divide(palette, (1, 1, 4))
    load_palette = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

    def read_group(expert, col, block, octets, codes):
        source = fx.slice(groups, (0, 0, None, expert, col, block))
        fx.copy(load_w, source, octets)
        src = fx.slice(scales_view, (0, 0, None, expert, col, block))
        fx.copy(load_s, src, codes)

    def project_group(octets, codes, step, bank, result):
        words = octets.load().bitcast(fx.Uint32)
        key = fx.Int32(codes[step]) & 255
        source = fx.slice(palette_rows, (0, 0, None, bank, key, 0))
        entry = fx.make_rmem_tensor(4, fx.Int32)
        fx.copy(load_palette, source, entry)
        values = entry.load().bitcast(fx.Uint32)
        for word in fx.range_constexpr(2):
            weight = _decode_word(words[step * 2 + word], values).bitcast(fx.Uint32)
            for pair in fx.range_constexpr(4):
                idx = pair % 2
                result[idx] = _dot_bf16_pair(
                    activation[word * 4 + pair], weight[pair], result[idx]
                )

    def combine(result):
        value = result[0] + result[1]
        for i in fx.range_constexpr(SUB.bit_length() - 1):
            value = value + fx.Float32(fx.shuffle_xor(value, 1 << i, WAVE))
        return value

    expert = ids[route]
    if (expert >= 0) & (expert < E):
        bank = _bank(route, expert, R, E)
        input_row = route // TOP_K if PAIR else route
        main_sum.fill(0)
        up_sum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        for chunk in range(K // (GROUP_K * STEPS * SUB)):
            block = chunk * SUB + limb
            read_group(expert, column, block, main, codes)
            if fx.const_expr(PAIR):
                read_group(expert, column + N, block, up_data, up_codes)
            for step in fx.range_constexpr(STEPS):
                stage = block * STEPS + step
                gathered = fx.make_rmem_tensor(GROUP_K, fx.BFloat16)
                src = fx.slice(a_groups, (0, None, input_row, stage))
                if fx.const_expr(ALIGNED):
                    fx.copy(load_a, src, gathered)
                else:
                    for j in fx.range_constexpr(16):
                        fx.copy(
                            load_a,
                            fx.slice(fx.flat_divide(src, (1,)), (None, j)),
                            fx.slice(fx.flat_divide(gathered, (1,)), (None, j)),
                        )
                packed_a = gathered.load().bitcast(fx.Uint32)
                for j in fx.range_constexpr(8):
                    activation[j] = packed_a[j]
                project_group(main, codes, step, bank, main_sum)
                if fx.const_expr(PAIR):
                    project_group(up_data, up_codes, step, bank, up_sum)

        projected = combine(main_sum)
        other = fx.Float32(0)
        if fx.const_expr(PAIR):
            other = combine(up_sum)
        if (limb == 0) & (requested < N):
            if fx.const_expr(PAIR):
                gate = projected.to(fx.BFloat16).to(fx.Float32)
                up = other.to(fx.BFloat16).to(fx.Float32)
                output[route, column] = (_silu(gate) * up).to(fx.BFloat16)
            else:
                output[route, column] = (projected * weights[route]).to(fx.BFloat16)


@flyc.jit
def _launch_direct_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    PAIR: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    STRIPS: fx.Constexpr,
    stream: fx.Stream,
):
    STEPS = 4 if K % (4 * GROUP_K) == 0 else 1
    # A power-of-two lane group must partition the complete K windows.
    CHUNKS = K // (GROUP_K * STEPS)
    SUB = min(32 if PAIR else 8, CHUNKS & -CHUNKS)
    _direct_impl(
        a,
        packed,
        scales,
        palette,
        weights,
        ids,
        R,
        E,
        output,
        N,
        K,
        TOP_K,
        PAIR,
        ALIGNED,
        STRIPS,
    ).launch(
        grid=(R * fx.ceildiv(N, WAVE // SUB), 1, 1),
        block=(WAVE, 1, 1),
        stream=stream,
    )


@flyc.kernel
def _direct_reduce_impl(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
):
    token, channel = _output_coordinates(T, H, THREADS)
    if channel < H:
        total = fx.Float32(0)
        for slot in fx.range_constexpr(TOP_K):
            route = token * TOP_K + slot
            expert = ids[route]
            if (expert >= 0) & (expert < E):
                total = total + contributions[route, channel].to(fx.Float32)
        out[token, channel] = total.to(fx.BFloat16)


@flyc.jit
def _launch_direct_reduce_impl(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    _direct_reduce_impl(contributions, ids, out, T, H, E, TOP_K).launch(
        grid=(fx.ceildiv(H, THREADS), T, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )
