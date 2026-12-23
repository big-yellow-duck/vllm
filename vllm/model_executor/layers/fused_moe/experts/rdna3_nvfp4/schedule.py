# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import flydsl.compiler as flyc
import flydsl.expr as fx

from .config import (
    BLOCK,
    BLOCK_M,
    DOT_LIMIT,
    DOT_ROWS,
    GATE_M,
    MMA,
    TAIL_ROWS,
    THREADS,
    WAVE,
)


def _use_dot(rows):
    use_dot = (rows > 0) & (rows <= DOT_LIMIT)
    return use_dot


def _dot_rows(rows):
    return _use_dot(rows).select(rows, fx.Int32(0))


def _pack_counts(size, wmma, dots):
    packed_counts = size + wmma * 2048 + dots * 2097152
    return packed_counts


def _remainder(count, span):
    last_rows = count % span
    return last_rows


def _tail_rows(count, span):
    last = _remainder(count, span)
    return (last <= TAIL_ROWS).select(last, fx.Int32(0))


@flyc.kernel
def _schedule_impl(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    MIXED: fx.Constexpr,
):
    # One workgroup sees all routes in a short Qwen4 step. Use the
    # workgroup-local histogram to give each route a unique row.
    tid = fx.thread_idx.x
    wave = tid // WAVE
    lane = tid % WAVE
    alloc = fx.SharedAllocator()
    hist = (
        alloc.allocate(fx.Array[fx.Int32, 256, 16]).peek().view(fx.make_layout(256, 1))
    )
    ends = alloc.allocate(fx.Array[fx.Int32, 8, 16]).peek().view(fx.make_layout(8, 1))
    if tid < 256:
        hist[tid] = fx.Int32(0)
    fx.barrier()
    index = fx.Int32(-1)
    rank = fx.Int32(0)
    if tid < R:
        index = ids[tid]
        if (index >= 0) & (index < E):
            rank = fx.atomic_add(
                fx.get_iter(hist) + index, 1, syncscope=fx.rocdl.SyncScope.Workgroup
            )
    fx.barrier()

    # One Int32 carries up to 1024 rows, 319 WMMA tiles and 511 dot
    # tiles. MEDIUM has no dot list and uses only the first two fields.
    size = fx.Int32(0)
    count = fx.Int32(0)
    inclusive = fx.Int32(0)
    if tid < 256:
        size = hist[tid]
        count = fx.ceildiv(size, BM)
        dots = fx.Int32(0)
        if fx.const_expr(BM == MMA):
            small = _dot_rows(size) if MIXED else size
            if fx.const_expr(MIXED):
                count = fx.ceildiv(size - small, BM)
            dots = fx.ceildiv(small, DOT_ROWS)
        inclusive = _pack_counts(size, count, dots)
        for j in fx.range_constexpr(5):
            delta = 1 << j
            other = fx.shuffle_up(inclusive, delta, WAVE)
            if lane >= delta:
                inclusive = inclusive + other
        if lane == WAVE - 1:
            ends[wave] = inclusive
    fx.barrier()
    if tid < 256:
        end = inclusive
        for previous in range(wave):
            end = end + ends[previous]
        first_row = end % 2048 - size
        first_tile = end // 2048 % 1024 - count
        if fx.const_expr(BM == MMA):
            ng = fx.ceildiv(_dot_rows(size) if MIXED else size, DOT_ROWS)
            base = end // 2097152 - ng
            for j in range(ng):
                gate_tiles[base + j, 0] = tid
                gate_tiles[base + j, 1] = first_row + j * DOT_ROWS
                gate_tiles[base + j, 2] = fx.min(DOT_ROWS, size - j * DOT_ROWS)
        hist[tid] = first_row
        for batch in range(count):
            tiles[first_tile + batch, 0] = tid
            tiles[first_tile + batch, 1] = first_row + batch * BM
            tiles[first_tile + batch, 2] = fx.min(BM, size - batch * BM)
        if tid == 255:
            total[0] = first_tile + count
            total[1] = end % 2048
            if fx.const_expr(BM == MMA):
                total[2] = end // 2097152
    fx.barrier()
    if (index >= 0) & (index < E):
        sorted_ids[hist[index] + rank] = tid


@flyc.jit
def _launch_schedule_impl(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    MIXED: fx.Constexpr,
    THREAD_COUNT: fx.Constexpr,
    stream: fx.Stream,
):
    _schedule_impl(ids, sorted_ids, tiles, gate_tiles, total, R, E, BM, MIXED).launch(
        grid=(1, 1, 1), block=(THREAD_COUNT, 1, 1), stream=stream
    )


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
    MIXED: fx.Constexpr,
):
    expert = fx.block_idx.x * THREADS + fx.thread_idx.x
    if expert < E:
        start = fx.Int32(0)
        first_tile = fx.Int32(0)
        gate_base = fx.Int32(0)
        down_light = fx.Int32(0)
        for previous in range(expert):
            rows = counts[previous]
            start = start + rows
            separate = fx.Int32(0)
            if fx.const_expr(BM == BLOCK):
                separate = _tail_rows(rows, BM)
                gate_base = gate_base + fx.ceildiv(rows, GATE_M)
                down_light = down_light + (separate > 0).select(
                    fx.Int32(1), fx.Int32(0)
                )
            elif fx.const_expr(BM == MMA):
                if fx.const_expr(MIXED):
                    separate = _dot_rows(rows)
                gate_base = gate_base + fx.ceildiv(
                    separate if MIXED else rows, DOT_ROWS
                )
            first_tile = first_tile + fx.ceildiv(rows - separate, BM)

        size = counts[expert]
        # LONG peels the last 1..32 down rows. MIXED peels an entire
        # expert of 1..4 rows and reuses its dot descriptor for down.
        extra = fx.Int32(0)
        if fx.const_expr(BM == BLOCK):
            extra = _tail_rows(size, BM)
            if extra > 0:
                short_down[down_light, 0] = expert
                short_down[down_light, 1] = start + size - extra
                short_down[down_light, 2] = extra
        elif fx.const_expr(MIXED):
            extra = _dot_rows(size)
        num_tiles = fx.ceildiv(size - extra, BM)
        if fx.const_expr(BM != BLOCK_M):
            HEIGHT = GATE_M if BM == BLOCK else DOT_ROWS
            ng = fx.ceildiv(extra if MIXED else size, HEIGHT)
            for j in range(ng):
                gate_tiles[gate_base + j, 0] = expert
                gate_tiles[gate_base + j, 1] = start + j * HEIGHT
                gate_tiles[gate_base + j, 2] = fx.min(size - j * HEIGHT, HEIGHT)
        offsets[expert] = start
        cursors[expert] = fx.Int32(0)
        for tile in range(num_tiles):
            local_start = tile * BM
            tiles[first_tile + tile, 0] = expert
            tiles[first_tile + tile, 1] = start + local_start
            tiles[first_tile + tile, 2] = fx.min(size - local_start, BM)
        if expert == E - 1:
            tile_count[0] = first_tile + num_tiles
            # Exclusive row prefix plus this last count includes duplicates.
            valid_routes = start + size
            tile_count[1] = valid_routes
            if fx.const_expr(BM != BLOCK_M):
                tile_count[2] = gate_base + ng
            if fx.const_expr(BM == BLOCK):
                tile_count[3] = down_light + (extra > 0).select(
                    fx.Int32(1), fx.Int32(0)
                )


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
    MIXED: fx.Constexpr,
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
        MIXED,
    ).launch(grid=expert_grid, block=block, stream=stream)
    _scatter_impl(ids, offsets, cursors, sorted_ids, R, E).launch(
        grid=route_grid, block=block, stream=stream
    )
