# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

from .common import (
    _activate_and_mul,
    _allocate_palette,
    _decode_e4m3_scale,
    _decode_word,
    _expert_rows,
    _lookup_palette,
    _output_coordinates,
    _palette_entry,
    _stage_palette,
)
from .config import DLC, DOWN, GROUP_K, THREADS, WAVE


def _dot_bf16_pair(left, right, acc):
    pair_type = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair_type, fx.Uint32(left).ir_value())
    right = llvm.bitcast(pair_type, fx.Uint32(right).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


def _dot_loads(a, STEPS, ALIGNED, buffered):
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    # A single lane per column can give the entire wave a common address.
    # Offset BF16 rows still need a 16-bit load at the exact byte address.
    source_a = (
        fx.rocdl.make_buffer_tensor(a, max_size=False) if buffered or not ALIGNED else a
    )
    a_groups = fx.flat_divide(source_a, (1, GROUP_K))
    if not ALIGNED:
        act = fx.rocdl.BufferCopy16b(0)
        weight = fx.UniversalCopy8b()
        scale = fx.UniversalCopy8b()
    else:
        if buffered:
            act = fx.rocdl.BufferCopy128b(0)
            copy_w = fx.rocdl.BufferCopy128b if STEPS > 1 else fx.rocdl.BufferCopy64b
            weight = copy_w(DLC)
            if STEPS == 1:
                scale = fx.rocdl.BufferCopy8b(0)
            elif STEPS == 2:
                scale = fx.rocdl.BufferCopy16b(0)
            else:
                scale = fx.rocdl.BufferCopy32b(0)
        else:
            act = fx.UniversalCopy128b()
            weight = fx.UniversalCopy128b() if STEPS > 1 else fx.UniversalCopy64b()
            if STEPS == 1:
                scale = fx.UniversalCopy8b()
            elif STEPS == 2:
                scale = fx.UniversalCopy16b()
            else:
                scale = fx.UniversalCopy32b()
    return (
        a_groups,
        fx.make_copy_atom(act, fx.BFloat16),
        fx.make_copy_atom(weight, fx.Uint8),
        fx.make_copy_atom(scale, fx.Uint8),
    )


def _copy_halves(atom, src, dst, width):
    # Issue a separate buffer instruction per 128-bit vector.
    for part in fx.range_constexpr(2):
        source = fx.slice(fx.flat_divide(src, (width,)), (None, part))
        target = fx.slice(fx.flat_divide(dst, (width,)), (None, part))
        fx.copy(atom, source, target)


def _combine(result, row, lanes):
    value = result[2 * row] + result[2 * row + 1]
    for i in fx.range_constexpr(lanes.bit_length() - 1):
        value = value + fx.Float32(fx.shuffle_xor(value, 1 << i, WAVE))
    return value


@flyc.kernel
def _dot_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    routing,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    STRIP_PANELS: fx.Constexpr,
    FUSED: fx.Constexpr,
    COMPACT: fx.Constexpr,
    GROUP_ROWS: fx.Constexpr,
    TILE_STRIDE: fx.Constexpr,
    R: fx.Constexpr,
    E: fx.Constexpr,
):
    # Grouped waves take tiles and a count. Only grouped down needs weights.
    GROUPED = GROUP_ROWS > 0
    BM = GROUP_ROWS if GROUPED else 1
    PAIR = ACT != DOWN
    STEPS, SUB, UNROLL, STREAM_WEIGHTS, SHORT, WAVES = LAYOUT
    BUFFER_W = ALIGNED and STREAM_WEIGHTS
    a_groups, load_a, load_w, load_s = _dot_loads(a, STEPS, ALIGNED, BUFFER_W)
    REDUCE = FUSED and not PAIR
    lane = fx.thread_idx.x % WAVE if WAVES > 1 else fx.thread_idx.x
    panel_id = fx.block_idx.x
    if fx.const_expr(WAVES > 1):
        panel_id = panel_id * WAVES + fx.thread_idx.x // WAVE
        shared = _allocate_palette()
    COLS = WAVE // SUB
    limb = lane % SUB
    if fx.const_expr(REDUCE):
        # Each group of SUB lanes owns one slot. The whole wave produces
        # one output channel for the token, with no cross-wave reduction.
        requested = panel_id % N
        tile = (panel_id // N) * TOP_K + lane // SUB
    elif fx.const_expr(STRIP_PANELS > 0):
        # Every workgroup must stay within one route's scale table.
        COLUMNS = (N + COLS - 1) // COLS
        SPAN = min(STRIP_PANELS, COLUMNS & -COLUMNS)
        assert COLUMNS % SPAN == 0 and SPAN % WAVES == 0
        band = panel_id // SPAN
        tile = band % R
        panel = (band // R) * SPAN + panel_id % SPAN
        requested = panel * COLS + lane // SUB
    else:
        tile = panel_id // fx.ceildiv(N, COLS)
        requested = (panel_id % fx.ceildiv(N, COLS)) * COLS + lane // SUB
    column = requested if N % COLS == 0 else fx.min(requested, N - 1)

    def gather(row, stage):
        gathered = fx.make_rmem_tensor(GROUP_K, fx.BFloat16)
        src = fx.slice(a_groups, (0, None, row, stage))
        if fx.const_expr(BUFFER_W):
            _copy_halves(load_a, src, gathered, 8)
        elif fx.const_expr(ALIGNED):
            fx.copy(load_a, src, gathered)
        else:
            for j in fx.range_constexpr(GROUP_K):
                fx.copy(
                    load_a,
                    fx.slice(fx.flat_divide(src, (1,)), (None, j)),
                    fx.slice(fx.flat_divide(gathered, (1,)), (None, j)),
                )
        return gathered.load().bitcast(fx.Uint32)

    def project(expert, bank, first, rows, output, BM):
        activation = fx.make_rmem_tensor(BM * 8, fx.Uint32)
        main_sum = fx.make_rmem_tensor(BM * 2, fx.Float32)
        up_sum = fx.make_rmem_tensor(BM * 2, fx.Float32)
        if fx.const_expr(WAVES > 1):
            palette_rows, load_palette = _stage_palette(
                shared, palette, expert if FUSED else bank, WAVES, FUSED
            )
        elif fx.const_expr(FUSED):
            factor = palette[expert]
        else:
            table = (
                fx.rocdl.make_buffer_tensor(palette, max_size=False)
                if BUFFER_W
                else palette
            )
            palette_rows = fx.flat_divide(table, (1, 1, 4))
            load_palette = fx.make_copy_atom(
                fx.rocdl.BufferCopy128b(0) if BUFFER_W else fx.UniversalCopy128b(),
                fx.Int32,
            )
        row_ids = fx.make_rmem_tensor(BM, fx.Int32)

        def project_group(octets, codes, step, expert, result):
            words = octets.load().bitcast(fx.Uint32)
            if fx.const_expr(FUSED and WAVES == 1):
                scale = _decode_e4m3_scale(fx.Int32(codes[step]) & 255)
                values = (
                    _palette_entry(scale, factor, COMPACT).load().bitcast(fx.Uint32)
                )
            else:
                values = _lookup_palette(
                    palette_rows, load_palette, 0 if WAVES > 1 else expert, codes[step]
                )
            for word in fx.range_constexpr(2):
                weight = _decode_word(words[step * 2 + word], values).bitcast(fx.Uint32)
                for row in fx.range_constexpr(BM):
                    base = row * 8 + word * 4
                    for pair in fx.range_constexpr(4):
                        idx = row * 2 + pair % 2
                        result[idx] = _dot_bf16_pair(
                            activation[base + pair], weight[pair], result[idx]
                        )

        weight_rows, scale_rows = _expert_rows(packed, scales, expert)
        if fx.const_expr(BUFFER_W):
            weight_rows = fx.rocdl.make_buffer_tensor(weight_rows, max_size=False)
            scale_rows = fx.rocdl.make_buffer_tensor(scale_rows, max_size=False)
        groups = fx.flat_divide(weight_rows, (1, 8 * STEPS))
        scales_view = fx.flat_divide(scale_rows, (1, STEPS))
        if fx.const_expr(GROUPED):
            for row in fx.range_constexpr(BM):
                position = first + fx.min(fx.Int32(row), rows - 1)
                row_ids[row] = routing[0][position] // TOP_K if PAIR else position
        else:
            row_ids[0] = first // TOP_K if PAIR else first
        main_sum.fill(0)
        up_sum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)

        def read_group(col, block, octets, codes):
            coord = (0, None, col, block)
            source = fx.slice(groups, coord)
            if fx.const_expr(BUFFER_W and STEPS == 4):
                _copy_halves(load_w, source, octets, 16)
            else:
                fx.copy(load_w, source, octets)
            fx.copy(load_s, fx.slice(scales_view, coord), codes)

        def project_chunk(block):
            read_group(column, block, main, codes)
            if fx.const_expr(PAIR):
                read_group(column + N, block, up_data, up_codes)
            for step in fx.range_constexpr(STEPS):
                stage = block * STEPS + step
                for row in fx.range_constexpr(BM):
                    packed_a = gather(row_ids[row], stage)
                    for j in fx.range_constexpr(8):
                        activation[row * 8 + j] = packed_a[j]
                project_group(main, codes, step, bank, main_sum)
                if fx.const_expr(PAIR):
                    project_group(up_data, up_codes, step, bank, up_sum)

        for section in range(K // (GROUP_K * STEPS * SUB * UNROLL)):
            for j in fx.range_constexpr(UNROLL):
                project_chunk((section * UNROLL + j) * SUB + limb)

        for row in fx.range_constexpr(BM):
            projected = _combine(main_sum, row, SUB)
            other = fx.Float32(0)
            if fx.const_expr(PAIR):
                other = _combine(up_sum, row, SUB)
            if (limb == 0) & (rows > row) & (requested < N):
                if fx.const_expr(PAIR):
                    output[first + row, column] = _activate_and_mul(
                        projected, other, ACT
                    )
                else:
                    route = routing[0][first + row] if GROUPED else first
                    value = (projected * routing[1][route]).to(fx.BFloat16)
                    if fx.const_expr(REDUCE):
                        output[0] = value.to(fx.Float32)
                    else:
                        output[route, column] = value

    if fx.const_expr(GROUPED):
        tiles, total = routing[-2:]

        def run_tile(work):
            expert = tiles[work, 0]
            first, rows = tiles[work, 1], tiles[work, 2]
            if fx.const_expr(SHORT > 0):
                # All waves see the same count, including on replay.
                if rows <= SHORT:
                    project(expert, expert, first, rows, output, SHORT)
                else:
                    project(expert, expert, first, rows, output, BM)
            else:
                project(expert, expert, first, rows, output, BM)

        if fx.const_expr(TILE_STRIDE > 0):
            for work in range(tile, total[0], TILE_STRIDE):
                run_tile(work)
        elif tile < total[0]:
            run_tile(tile)
    else:
        ids, _ = routing
        if fx.const_expr(REDUCE):
            # Invalid experts contribute zero, including after graph replay.
            dest = fx.make_rmem_tensor(1, fx.Float32)
            dest.fill(0)
        else:
            dest = output
        expert = ids[tile]
        if (expert >= 0) & (expert < E):
            project(expert, tile if R < E else expert, tile, fx.Int32(1), dest, BM)
        if fx.const_expr(REDUCE):
            # Keep the same FP32 slot order as the standalone reduction.
            reduced = fx.Float32(0)
            for slot in fx.range_constexpr(TOP_K):
                reduced = reduced + fx.shuffle_idx(dest[0], slot * SUB, WAVE)
            if lane == 0:
                output[tile // TOP_K, column] = reduced.to(fx.BFloat16)


def _dot_grid(columns, layout):
    # A workgroup that shares a palette cannot straddle two experts.
    _, lanes, _, _, _, waves = layout
    width = WAVE // lanes
    assert waves == 1 or columns % (waves * width) == 0
    return fx.ceildiv(columns, width) // waves, waves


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
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    STRIP_PANELS: fx.Constexpr,
    FUSED: fx.Constexpr,
    COMPACT: fx.Constexpr,
    stream: fx.Stream,
):
    panels, waves = _dot_grid(N, LAYOUT)
    if fx.const_expr(FUSED and ACT == DOWN):
        assert waves == 1 and TOP_K * LAYOUT[1] == WAVE
    _dot_impl(
        a,
        packed,
        scales,
        palette,
        (ids, weights),
        output,
        N,
        K,
        TOP_K,
        ACT,
        LAYOUT,
        ALIGNED,
        STRIP_PANELS,
        FUSED,
        COMPACT,
        0,
        0,
        R,
        E,
    ).launch(
        grid=(R * panels, 1, 1),
        block=(WAVE * waves, 1, 1),
        stream=stream,
    )


@flyc.jit
def _launch_grouped_dot_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    sorted_ids: fx.Tensor,
    weights: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    ROWS: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    TILE_STRIDE: fx.Constexpr,
    stream: fx.Stream,
):
    panels, waves = _dot_grid(N, LAYOUT)
    # A multi-wave block shares one scale table. A grid-stride loop could
    # overwrite it for the next expert while another wave is still reading.
    stride = TILE_STRIDE if waves == 1 else 0
    grid_tiles = CAPACITY if stride == 0 else stride
    routing = (
        (sorted_ids, weights, tiles, total)
        if ACT == DOWN
        else (sorted_ids, tiles, total)
    )
    _dot_impl(
        a,
        packed,
        scales,
        palette,
        routing,
        output,
        N,
        K,
        TOP_K,
        ACT,
        LAYOUT,
        ALIGNED,
        0,
        False,
        False,
        ROWS,
        stride,
        0,
        0,
    ).launch(
        grid=(grid_tiles * panels, 1, 1),
        block=(WAVE * waves, 1, 1),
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
