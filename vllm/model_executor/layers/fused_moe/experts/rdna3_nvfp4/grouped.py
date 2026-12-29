# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import flydsl.compiler as flyc
import flydsl.expr as fx

from .common import (
    _activate_and_mul,
    _allocate_palette,
    _channel,
    _decode_word,
    _expert_rows,
    _fragments,
    _lookup_palette,
    _stage_palette,
    _write_panel,
)
from .config import BLOCK_M, DLC, DOWN, MMA, WAVE, wave_layout


@flyc.kernel
def _wave_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    light: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    ROWS: fx.Constexpr,
    JOIN: fx.Constexpr,
    REBASE: fx.Constexpr,
    LAYOUT: fx.Constexpr,
):
    DUAL, STREAM_WEIGHTS, WAVES, UNROLL_FULL, STAGGER_K, TRANSPOSE = LAYOUT
    PAIR = ACT != DOWN
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    source_a = fx.rocdl.make_buffer_tensor(a, max_size=False) if ALIGNED else a
    a_groups = fx.flat_divide(source_a, (1, MMA))
    if fx.const_expr(DUAL):
        # Each half-wave owns a separate panel across the whole K window.
        steps, halves = wave_layout(K)
        STEPS, HALVES = steps * halves, 1
    elif fx.const_expr(ROWS == BLOCK_M and not PAIR and K == 768):
        # Limit register pressure with three live row bands.
        STEPS, HALVES = 4, 2
    else:
        STEPS, HALVES = wave_layout(K)
    SHARED = HALVES == 2
    WIDE = STEPS > 1 and ALIGNED
    # Keep one buffer descriptor for the whole projection when it fits.
    if fx.const_expr(not REBASE):
        source_w = (
            fx.rocdl.make_buffer_tensor(packed, max_size=False) if WIDE else packed
        )
        source_s = (
            fx.rocdl.make_buffer_tensor(scales, max_size=False) if WIDE else scales
        )
        all_groups = fx.flat_divide(source_w, (1, 1, 8 * STEPS))
        all_scales = fx.flat_divide(source_s, (1, 1, STEPS))
    load_a = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(0) if ALIGNED else fx.UniversalCopy16b(), fx.BFloat16
    )
    load_w = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(DLC if STREAM_WEIGHTS else 0)
        if WIDE
        else fx.UniversalCopy8b(),
        fx.Uint8,
    )
    if fx.const_expr(STEPS == 16):
        scale_copy = fx.rocdl.BufferCopy128b
    else:
        scale_copy = fx.rocdl.BufferCopy64b if STEPS == 8 else fx.rocdl.BufferCopy32b
    load_s = fx.make_copy_atom(
        scale_copy(0) if WIDE else fx.UniversalCopy8b(), fx.Uint8
    )
    lane = fx.thread_idx.x % WAVE if WAVES > 1 else fx.thread_idx.x
    panel = fx.block_idx.x
    if fx.const_expr(WAVES > 1):
        panel = panel * WAVES + fx.thread_idx.x // WAVE
    span = 2 * MMA if DUAL and not PAIR else MMA
    tile = panel // (N // span)
    n_base = (panel % (N // span)) * span

    def project(height, expert, first, rows, output, staged):
        # The shape model determines fragment ownership. Its storage is never read.
        FOLD = height // MMA
        BM = MMA * FOLD
        atom, lhs, rhs, accum, up_accum, owned, values, up_values = _fragments(
            a, lane, BM, MMA, TRANSPOSE
        )
        a_reg, b_reg = (rhs, lhs) if TRANSPOSE else (lhs, rhs)
        ELEMENTS = fx.size(owned.layout).to_py_value()

        def duplicate(local, remote, output, half, length):
            u32 = local.load().bitcast(fx.Uint32)
            temp = fx.make_rmem_tensor(length, fx.Uint32)
            for i in fx.range_constexpr(length):
                if fx.const_expr(half == 0):
                    remote[i] = fx.shuffle_xor(u32[i], MMA, WAVE)
                temp[i] = (lane // MMA == half).select(u32[i], remote[i])
            output.store(temp.load().bitcast(fx.Uint8))

        def read_group(groups, scales_view, expert, column, block, octets, codes):
            coord = (
                (0, None, column, block)
                if REBASE
                else (0, 0, None, expert, column, block)
            )
            source = fx.slice(groups, coord)
            if fx.const_expr(WIDE):
                pieces = fx.flat_divide(source, (16,))
                destinations = fx.flat_divide(octets, (16,))
                for part in fx.range_constexpr(STEPS // 2):
                    fx.copy(
                        load_w,
                        fx.slice(pieces, (None, part)),
                        fx.slice(destinations, (None, part)),
                    )
            else:
                fx.copy(load_w, source, octets)
            src = fx.slice(scales_view, coord)
            fx.copy(load_s, src, codes)

        if fx.const_expr(WAVES > 1):
            palette_rows, load_palette = staged
        else:
            palette_rows = fx.flat_divide(
                fx.rocdl.make_buffer_tensor(palette, max_size=False), (1, 1, 4)
            )
            load_palette = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)

        def project_group(octets, codes, step, expert, result):
            words = octets.load().bitcast(fx.Uint32)
            values = _lookup_palette(
                palette_rows, load_palette, 0 if WAVES > 1 else expert, codes[step]
            )
            other = fx.make_rmem_tensor(MMA, fx.BFloat16)
            for word in fx.range_constexpr(2):
                decoded = _decode_word(words[step * 2 + word], values)
                if fx.const_expr(DUAL):
                    # Each half-wave decodes one panel. WMMA needs both
                    # replicas, so exchange decoded pairs between the halves.
                    packed_b = decoded.bitcast(fx.Uint32)
                    left = fx.make_rmem_tensor(4, fx.Uint32)
                    right = fx.make_rmem_tensor(4, fx.Uint32)
                    for i in fx.range_constexpr(4):
                        left[i] = fx.shuffle_idx(packed_b[i], lane % MMA, WAVE)
                        right[i] = fx.shuffle_idx(packed_b[i], lane % MMA + MMA, WAVE)
                    first_panel = left.load().bitcast(fx.BFloat16)
                    second = right.load().bitcast(fx.BFloat16)
                    for i in fx.range_constexpr(8):
                        b_reg[8 * word + i] = first_panel[i]
                        other[8 * word + i] = second[i]
                else:
                    for i in fx.range_constexpr(8):
                        b_reg[8 * word + i] = decoded[i]
            fx.gemm(atom, result, lhs, rhs, result)
            if fx.const_expr(DUAL):
                for i in fx.range_constexpr(MMA):
                    b_reg[i] = other[i]
                fx.gemm(atom, up_accum, lhs, rhs, up_accum)

        if fx.const_expr(REBASE):
            weight_rows, scale_rows = _expert_rows(packed, scales, expert)
            if fx.const_expr(WIDE):
                weight_rows = fx.rocdl.make_buffer_tensor(weight_rows, max_size=False)
                scale_rows = fx.rocdl.make_buffer_tensor(scale_rows, max_size=False)
            groups = fx.flat_divide(weight_rows, (1, 8 * STEPS))
            scales_view = fx.flat_divide(scale_rows, (1, STEPS))
        else:
            groups = all_groups
            scales_view = all_scales
        col = lane % MMA
        column = n_base + (_channel(col) if TRANSPOSE else col)
        # Repeat the final valid row in any padding lanes. Mask their stores.
        input_rows = fx.make_rmem_tensor(FOLD, fx.Int32)
        for band in fx.range_constexpr(FOLD):
            position = first + fx.min(band * MMA + lane % MMA, rows - 1)
            if fx.const_expr(PAIR):
                input_rows[band] = sorted_ids[position] // TOP_K
            else:
                input_rows[band] = position
        accum.fill(0)
        up_accum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)

        BLOCKS = K // (MMA * STEPS * HALVES)

        def project_block(iteration):
            # Start every four panels on a new K window for 1 KiB rows. The
            # column group stays fixed as routes move between tiles.
            block = (
                (iteration + n_base // (4 * MMA)) % BLOCKS if STAGGER_K else iteration
            )
            source_block = block * 2 + lane // MMA if SHARED else block
            # The other half reads up or the adjacent down panel.
            col = column + (lane // MMA) * (N if PAIR else MMA) if DUAL else column
            read_group(groups, scales_view, expert, col, source_block, main, codes)
            if fx.const_expr(PAIR and not DUAL):
                read_group(
                    groups,
                    scales_view,
                    expert,
                    column + N,
                    source_block,
                    up_data,
                    up_codes,
                )
            other_m = fx.make_rmem_tensor(STEPS * 2, fx.Uint32)
            other_u = fx.make_rmem_tensor(STEPS * 2, fx.Uint32)
            other_s = fx.make_rmem_tensor(STEPS // 4 if SHARED else 1, fx.Uint32)
            other_t = fx.make_rmem_tensor(STEPS // 4 if SHARED else 1, fx.Uint32)
            group_m = fx.make_rmem_tensor(STEPS * 8, fx.Uint8)
            group_u = fx.make_rmem_tensor(STEPS * 8, fx.Uint8)
            group_s = fx.make_rmem_tensor(STEPS, fx.Uint8)
            group_t = fx.make_rmem_tensor(STEPS, fx.Uint8)
            for half in fx.range_constexpr(HALVES):
                if fx.const_expr(SHARED):
                    duplicate(main, other_m, group_m, half, STEPS * 2)
                    duplicate(codes, other_s, group_s, half, STEPS // 4)
                    if fx.const_expr(PAIR):
                        duplicate(up_data, other_u, group_u, half, STEPS * 2)
                        duplicate(up_codes, other_t, group_t, half, STEPS // 4)
                else:
                    group_m.store(main.load())
                    group_s.store(codes.load())
                    if fx.const_expr(PAIR and not DUAL):
                        group_u.store(up_data.load())
                        group_t.store(up_codes.load())
                for step in fx.range_constexpr(STEPS):
                    stage = (block * HALVES + half) * STEPS + step
                    for band in fx.range_constexpr(FOLD):
                        gathered = fx.make_rmem_tensor(MMA, fx.BFloat16)
                        src = fx.slice(a_groups, (0, None, input_rows[band], stage))
                        if fx.const_expr(ALIGNED):
                            for part in fx.range_constexpr(MMA // 8):
                                src8 = fx.slice(fx.flat_divide(src, (8,)), (None, part))
                                dst8 = fx.slice(
                                    fx.flat_divide(gathered, (8,)), (None, part)
                                )
                                fx.copy(load_a, src8, dst8)
                        else:
                            fx.copy(load_a, src, gathered)
                        for j in fx.range_constexpr(MMA):
                            a_reg[MMA * band + j] = gathered[j]
                    project_group(group_m, group_s, step, expert, accum)
                    if fx.const_expr(PAIR and not DUAL):
                        project_group(group_u, group_t, step, expert, up_accum)

        # K=704 has eleven K64 windows. Issue the last one separately.
        pair_windows = FOLD == 1 or (UNROLL_FULL and BM == BLOCK_M)
        UNROLL = 2 if DUAL and STEPS == 4 and pair_windows else 1
        for section in range(BLOCKS // UNROLL):
            for offset in fx.range_constexpr(UNROLL):
                project_block(section * UNROLL + offset)
        if fx.const_expr(BLOCKS % UNROLL):
            project_block(BLOCKS - 1)

        if fx.const_expr(TRANSPOSE):
            # Each lane reuses one route and coefficient per 16-row band.
            for band in fx.range_constexpr(FOLD):
                row = band * MMA + lane % MMA
                if row < rows:
                    route = sorted_ids[first + row]
                    scale = weights[route]
                    for plane in fx.range_constexpr(2):
                        buf = values if plane == 0 else up_values
                        col = n_base + plane * MMA + lane // MMA * 8
                        _write_panel(
                            output, route, col, buf, None, 8 * band, scale, ACT, 4
                        )
        else:
            for element in fx.range_constexpr(ELEMENTS):
                row = fx.get_scalar(owned[element][0])
                channel = n_base + fx.get_scalar(owned[element][1])
                if row < rows:
                    if fx.const_expr(PAIR):
                        output[first + row, channel] = _activate_and_mul(
                            values[element], up_values[element], ACT, weights
                        )
                    else:
                        route = sorted_ids[first + row]
                        output[route, channel] = (values[element] * weights[route]).to(
                            fx.BFloat16
                        )
                        if fx.const_expr(DUAL):
                            output[route, channel + MMA] = (
                                up_values[element] * weights[route]
                            ).to(fx.BFloat16)

    # JOIN is true only on MIXED down. Both gates wrote one contiguous
    # activation table, so this grid can consume both descriptor lists.
    tasks = total[0]
    if fx.const_expr(JOIN):
        tasks = tasks + total[2]
    if tile < tasks:
        if fx.const_expr(JOIN):
            expert = fx.Int32(0)
            first = fx.Int32(0)
            rows = fx.Int32(0)
            if tile < total[0]:
                expert = tiles[tile, 0]
                first = tiles[tile, 1]
                rows = tiles[tile, 2]
            else:
                index = tile - total[0]
                expert = light[index, 0]
                first = light[index, 1]
                rows = light[index, 2]
        else:
            expert = tiles[tile, 0]
            first = tiles[tile, 1]
            rows = tiles[tile, 2]
        staged = None
        if fx.const_expr(WAVES > 1):
            staged = _stage_palette(_allocate_palette(), palette, expert, WAVES)
        # The row count is uniform within a wave and can change on replay.
        # Each live band of 16 rows consumes the same decoded B fragment.
        if fx.const_expr(ROWS == BLOCK_M):
            if rows <= MMA:
                project(MMA, expert, first, rows, output, staged)
            elif rows <= 2 * MMA:
                project(2 * MMA, expert, first, rows, output, staged)
            else:
                project(ROWS, expert, first, rows, output, staged)
        else:
            project(ROWS, expert, first, rows, output, staged)


@flyc.jit
def _launch_wave_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    light: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    ROWS: fx.Constexpr,
    JOIN: fx.Constexpr,
    REBASE: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    stream: fx.Stream,
):
    DUAL, STREAM_WEIGHTS, WAVES, UNROLL_FULL, STAGGER_K, TRANSPOSE = LAYOUT
    DUAL = DUAL and ALIGNED and K % 64 == 0 and (ACT != DOWN or N % (2 * MMA) == 0)
    span = 2 * MMA if DUAL and ACT == DOWN else MMA
    WAVES = WAVES if DUAL and N % (WAVES * span) == 0 else 1
    TRANSPOSE = TRANSPOSE and DUAL and ACT == DOWN
    STAGGER_K = STAGGER_K and DUAL
    _wave_impl(
        a,
        packed,
        scales,
        palette,
        weights,
        sorted_ids,
        tiles,
        light,
        total,
        output,
        N,
        K,
        TOP_K,
        ACT,
        ALIGNED,
        ROWS,
        JOIN,
        REBASE,
        (DUAL, STREAM_WEIGHTS, WAVES, UNROLL_FULL, STAGGER_K, TRANSPOSE),
    ).launch(
        grid=(fx.get_scalar(tiles.shape[0]) * (N // span // WAVES), 1, 1),
        block=(WAVE * WAVES, 1, 1),
        stream=stream,
    )
