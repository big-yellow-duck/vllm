# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import flydsl.compiler as flyc
import flydsl.expr as fx

from .common import _decode_e4m3_scale, _write_palette
from .config import (
    BLOCK,
    MAX_LOCAL_ROUTES,
    SCALE_CODES,
    TAIL_ROWS,
    THREADS,
    WAVE,
)

SCAN_THREADS = 256
SCAN_WAVES = SCAN_THREADS // WAVE


def _dot_rows(rows, limit):
    return (rows <= limit).select(rows, fx.Int32(0))


def _tail_rows(count, span, limit):
    last = count % span
    return (last <= limit).select(last, fx.Int32(0))


def _wave_sum(value, lane):
    for j in fx.range_constexpr(WAVE.bit_length() - 1):
        delta = 1 << j
        other = fx.shuffle_up(value, delta, WAVE)
        value = (lane >= delta).select(value + other, value)
    return value


@flyc.jit
def _local_worklist(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    GATE_ROWS: fx.Constexpr,
    LIGHT_LIMIT: fx.Constexpr,
    THREAD_COUNT: fx.Constexpr,
):
    # A workgroup-local histogram gives each route a unique row.
    tid = fx.thread_idx.x
    wave = tid // WAVE
    lane = tid % WAVE
    alloc = fx.SharedAllocator()
    WAVES = (E + WAVE - 1) // WAVE
    PADDED = WAVES * WAVE
    hist = (
        alloc.allocate(fx.Array[fx.Int32, PADDED, 16])
        .peek()
        .view(fx.make_layout(PADDED, 1))
    )
    ends = (
        alloc.allocate(fx.Array[fx.Int32, WAVES, 16])
        .peek()
        .view(fx.make_layout(WAVES, 1))
    )
    if tid < PADDED:
        hist[tid] = fx.Int32(0)
    fx.barrier()
    # All threads keep the rank returned by the histogram until the
    # prefix sum supplies the start of their expert's run.
    SLOTS = (R + THREAD_COUNT - 1) // THREAD_COUNT
    indexes = fx.make_rmem_tensor(SLOTS, fx.Int32)
    ranks = fx.make_rmem_tensor(SLOTS, fx.Int32)
    for slot in fx.range_constexpr(SLOTS):
        route = tid + slot * THREAD_COUNT
        index = fx.Int32(-1)
        rank = fx.Int32(0)
        if route < R:
            index = ids[route]
            if (index >= 0) & (index < E):
                rank = fx.atomic_add(
                    fx.get_iter(hist) + index, 1, syncscope=fx.rocdl.SyncScope.Workgroup
                )
        indexes[slot] = index
        ranks[slot] = rank
    fx.barrier()

    # The scan packs row, matrix tile and dot tile counts into 11, 10
    # and 10 bits. Larger batches have no dot list, so the row count
    # can use 14 bits. The worst case is one partial tile per expert.
    ROW_BASE = 2 * MAX_LOCAL_ROUTES
    if fx.const_expr(R > MAX_LOCAL_ROUTES):
        ROW_BASE = 1 << 14
        assert GATE_ROWS == 0 and R < ROW_BASE
        assert E + (R + BM - 1) // BM <= MAX_LOCAL_ROUTES
    DOT_BASE = ROW_BASE * MAX_LOCAL_ROUTES
    size = fx.Int32(0)
    count = fx.Int32(0)
    inclusive = fx.Int32(0)
    if tid < PADDED:
        size = hist[tid]
        count = fx.ceildiv(size, BM)
        dots = fx.Int32(0)
        if fx.const_expr(GATE_ROWS > 0):
            small = _dot_rows(size, LIGHT_LIMIT) if LIGHT_LIMIT else size
            if fx.const_expr(LIGHT_LIMIT > 0):
                count = fx.ceildiv(size - small, BM)
            dots = fx.ceildiv(small, GATE_ROWS)
        inclusive = _wave_sum(size + count * ROW_BASE + dots * DOT_BASE, lane)
        if lane == WAVE - 1:
            ends[wave] = inclusive
    fx.barrier()
    if tid < PADDED:
        end = inclusive
        for previous in range(wave):
            end = end + ends[previous]
        first_row = end % ROW_BASE - size
        first_tile = end // ROW_BASE % MAX_LOCAL_ROUTES - count
        if fx.const_expr(GATE_ROWS > 0):
            ng = fx.ceildiv(
                _dot_rows(size, LIGHT_LIMIT) if LIGHT_LIMIT else size, GATE_ROWS
            )
            base = end // DOT_BASE - ng
            for j in range(ng):
                gate_tiles[base + j, 0] = tid
                gate_tiles[base + j, 1] = first_row + j * GATE_ROWS
                gate_tiles[base + j, 2] = fx.min(GATE_ROWS, size - j * GATE_ROWS)
        hist[tid] = first_row
        for batch in range(count):
            tiles[first_tile + batch, 0] = tid
            tiles[first_tile + batch, 1] = first_row + batch * BM
            tiles[first_tile + batch, 2] = fx.min(BM, size - batch * BM)
        if tid == PADDED - 1:
            total[0] = first_tile + count
            total[1] = end % ROW_BASE
            if fx.const_expr(GATE_ROWS > 0):
                total[2] = end // DOT_BASE
    fx.barrier()
    for slot in fx.range_constexpr(SLOTS):
        index = indexes[slot]
        if (index >= 0) & (index < E):
            sorted_ids[hist[index] + ranks[slot]] = tid + slot * THREAD_COUNT


@flyc.kernel
def _schedule_impl(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    total: fx.Tensor,
    palette,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    GATE_ROWS: fx.Constexpr,
    LIGHT_LIMIT: fx.Constexpr,
    THREAD_COUNT: fx.Constexpr,
):
    if fx.const_expr(GATE_ROWS > 0):
        _local_worklist(
            ids,
            sorted_ids,
            tiles,
            gate_tiles,
            total,
            R,
            E,
            BM,
            GATE_ROWS,
            LIGHT_LIMIT,
            THREAD_COUNT,
        )
    elif fx.block_idx.x == 0:
        # With one worklist the other groups can prepare both palettes.
        _local_worklist(
            ids,
            sorted_ids,
            tiles,
            gate_tiles,
            total,
            R,
            E,
            BM,
            GATE_ROWS,
            LIGHT_LIMIT,
            THREAD_COUNT,
        )
    else:
        g1, g2, table = palette
        index = (fx.block_idx.x - 1) * THREAD_COUNT + fx.thread_idx.x
        if index < 2 * E * SCALE_CODES:
            bank, key = index // SCALE_CODES, index % SCALE_CODES
            expert = bank % E
            factor = (bank < E).select(g1[expert], g2[expert])
            _write_palette(table, bank, key, _decode_e4m3_scale(key), factor)


@flyc.jit
def _launch_schedule_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    GATE_ROWS: fx.Constexpr,
    LIGHT_LIMIT: fx.Constexpr,
    THREAD_COUNT: fx.Constexpr,
    stream: fx.Stream,
):
    groups = fx.ceildiv(2 * E * SCALE_CODES, THREAD_COUNT) if not GATE_ROWS else 0
    palette = (g1, g2, table) if not GATE_ROWS else ()
    _schedule_impl(
        ids,
        sorted_ids,
        tiles,
        gate_tiles,
        total,
        palette,
        R,
        E,
        BM,
        GATE_ROWS,
        LIGHT_LIMIT,
        THREAD_COUNT,
    ).launch(grid=(1 + groups, 1, 1), block=(THREAD_COUNT, 1, 1), stream=stream)


@flyc.kernel
def _clear_impl(counts: fx.Tensor, E: fx.Constexpr):
    expert = fx.block_idx.x * THREADS + fx.thread_idx.x
    if expert < E:
        counts[expert] = fx.Int32(0)


@flyc.kernel
def _count_impl(ids: fx.Tensor, counts: fx.Tensor, R: fx.Constexpr, E: fx.Constexpr):
    route = fx.block_idx.x * THREADS + fx.thread_idx.x
    if route < R:
        expert = ids[route]
        if (expert >= 0) & (expert < E):
            fx.atomic_add(
                fx.get_iter(counts) + expert, 1, syncscope=fx.rocdl.SyncScope.Agent
            )


@flyc.kernel
def _index_impl(
    counts: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    short_down: fx.Tensor,
    tile_count: fx.Tensor,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    GATE_ROWS: fx.Constexpr,
    LIGHT_LIMIT: fx.Constexpr,
):
    # One block scans successive tiles of experts. All lanes participate,
    # including zero-count experts and padding in the last wave.
    tid = fx.thread_idx.x
    scratch = (
        fx.SharedAllocator()
        .allocate(fx.Array[fx.Int32, SCAN_WAVES, 16])
        .peek()
        .view(fx.make_layout(SCAN_WAVES, 1))
    )

    def _scan_tile(value, carry, scratch):
        """Exclusive prefix per expert and cumulative count through this tile."""
        lane = tid % WAVE
        wave = tid // WAVE
        inclusive = _wave_sum(value, lane)
        if lane == WAVE - 1:
            scratch[wave] = inclusive
        fx.barrier()
        if wave == 0:
            subtotal = fx.Int32(0)
            if lane < SCAN_WAVES:
                subtotal = scratch[lane]
            prefix = _wave_sum(subtotal, lane)
            if lane < SCAN_WAVES:
                scratch[lane] = prefix
        fx.barrier()
        offset = carry + inclusive - value
        if wave > 0:
            offset = offset + scratch[wave - 1]
        total = carry + scratch[SCAN_WAVES - 1]
        fx.barrier()
        return offset, total

    rows_total = fx.Int32(0)
    tiles_total = fx.Int32(0)
    gates_total = fx.Int32(0)
    tails_total = fx.Int32(0)
    for batch in range(fx.ceildiv(E, SCAN_THREADS)):
        expert = batch * SCAN_THREADS + tid
        size = fx.Int32(0)
        if expert < E:
            size = counts[expert]
        extra = fx.Int32(0)
        if fx.const_expr(BM >= BLOCK):
            extra = _tail_rows(size, BM, LIGHT_LIMIT or TAIL_ROWS)
        elif fx.const_expr(LIGHT_LIMIT > 0):
            extra = _dot_rows(size, LIGHT_LIMIT)
        num_tiles = fx.ceildiv(size - extra, BM)
        start, rows_total = _scan_tile(size, rows_total, scratch)
        first_tile, tiles_total = _scan_tile(num_tiles, tiles_total, scratch)
        if fx.const_expr(BM >= BLOCK and not LIGHT_LIMIT):
            has_tail = (extra > 0).select(fx.Int32(1), fx.Int32(0))
            tail, tails_total = _scan_tile(has_tail, tails_total, scratch)
            if extra > 0:
                short_down[tail, 0] = expert
                short_down[tail, 1] = start + size - extra
                short_down[tail, 2] = extra
        if fx.const_expr(GATE_ROWS > 0):
            # The second list can cover light experts or just the final
            # rows after the cooperative tiles.
            begin = start
            length = size
            if fx.const_expr(BM >= BLOCK and LIGHT_LIMIT > 0):
                begin = start + size - extra
                length = extra
            ng = fx.ceildiv(extra if LIGHT_LIMIT else size, GATE_ROWS)
            gate_base, gates_total = _scan_tile(ng, gates_total, scratch)
            for j in range(ng):
                gate_tiles[gate_base + j, 0] = expert
                gate_tiles[gate_base + j, 1] = begin + j * GATE_ROWS
                gate_tiles[gate_base + j, 2] = fx.min(length - j * GATE_ROWS, GATE_ROWS)
        if expert < E:
            offsets[expert] = start
            cursors[expert] = fx.Int32(0)
        for tile in range(num_tiles):
            local_start = tile * BM
            tiles[first_tile + tile, 0] = expert
            tiles[first_tile + tile, 1] = start + local_start
            tiles[first_tile + tile, 2] = fx.min(size - local_start, BM)
    if tid == 0:
        tile_count[0] = tiles_total
        tile_count[1] = rows_total
        if fx.const_expr(GATE_ROWS > 0):
            tile_count[2] = gates_total
        if fx.const_expr(BM >= BLOCK and not LIGHT_LIMIT):
            tile_count[3] = tails_total


@flyc.kernel
def _scatter_impl(
    ids: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    sorted_ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
):
    route = fx.block_idx.x * THREADS + fx.thread_idx.x
    if route < R:
        expert = ids[route]
        if (expert >= 0) & (expert < E):
            ordinal = fx.atomic_add(
                fx.get_iter(cursors) + expert, 1, syncscope=fx.rocdl.SyncScope.Agent
            )
            position = offsets[expert] + ordinal
            sorted_ids[position] = route


@flyc.jit
def _launch_worklist_impl(
    ids: fx.Tensor,
    counts: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    short_down: fx.Tensor,
    tile_count: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    GATE_ROWS: fx.Constexpr,
    LIGHT_LIMIT: fx.Constexpr,
    stream: fx.Stream,
):
    expert_grid = (fx.ceildiv(E, THREADS), 1, 1)
    route_grid = (fx.ceildiv(R, THREADS), 1, 1)
    block = (THREADS, 1, 1)
    _clear_impl(counts, E).launch(grid=expert_grid, block=block, stream=stream)
    _count_impl(ids, counts, R, E).launch(grid=route_grid, block=block, stream=stream)
    _index_impl(
        counts,
        offsets,
        cursors,
        tiles,
        gate_tiles,
        short_down,
        tile_count,
        E,
        BM,
        GATE_ROWS,
        LIGHT_LIMIT,
    ).launch(grid=(1, 1, 1), block=(SCAN_THREADS, 1, 1), stream=stream)
    _scatter_impl(ids, offsets, cursors, sorted_ids, R, E).launch(
        grid=route_grid, block=block, stream=stream
    )
