# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from .common import (
    _activate_and_mul,
    _channel,
    _decode_word,
    _expert_rows,
    _fragments,
    _write_panel,
)
from .config import BLOCK, DLC, DOWN, MMA, PALETTE_WORDS, SCALE_CODES, WAVE


def _tile_shape(height, act):
    # On gfx1100 the main tiles have two waves along N and 32 rows
    # per wave. Down uses the space reserved for both gate/up planes.
    row_waves = height // 32 if height >= 128 else 2
    columns = 2 * BLOCK if height >= 128 and act == DOWN else BLOCK
    return row_waves, columns


def _row_in_stage(thread, iteration, threads, steps):
    return thread // steps + iteration * (threads // steps)


@flyc.kernel
def _cooperative_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    BM: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    STREAM_WEIGHTS: fx.Constexpr,
):
    PAIR = ACT != DOWN
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    # Stage one block of the packed checkpoint at a time.
    BK = BLOCK
    RW, BN = _tile_shape(BM, ACT)
    CW = 2
    GN = BN // CW
    NT = WAVE * RW * CW
    GM = BM // RW
    STEPS = BK // MMA
    # Compact A uses 128 bytes per row. Decoded B uses 16 KiB.
    # All threads reach both barriers, including surplus weight loaders.
    COMPACT = BM >= 128 and STREAM_WEIGHTS
    TRANSPOSE = ALIGNED and COMPACT and N % BN == 0
    PITCH = BK if COMPACT else BK + 8
    A_LOADS = BM * STEPS // NT
    REPS = 2 if PAIR else 1
    # Each group of STEPS lanes loads one weight row. Treat the gate
    # and up planes as one strip of REPS * BN rows.
    STRIPE = NT // STEPS
    B_LOADS = (REPS * BN + STRIPE - 1) // STRIPE
    tid = fx.thread_idx.x
    lane = tid % WAVE
    wave = tid // WAVE
    tile = fx.block_idx.x // fx.ceildiv(N, BN)
    n_base = (fx.block_idx.x % fx.ceildiv(N, BN)) * BN
    m_offset = wave // CW * GM
    n_offset = wave % CW * GN
    source_a = fx.rocdl.make_buffer_tensor(a, max_size=False) if ALIGNED else a
    a_groups = fx.flat_divide(source_a, (1, MMA))
    BUFFERED = STREAM_WEIGHTS and ALIGNED
    if fx.const_expr(STREAM_WEIGHTS):
        palette = fx.make_view(
            fx.get_iter(palette),
            fx.make_layout(
                (fx.size(palette.shape[0]), SCALE_CODES, PALETTE_WORDS),
                (SCALE_CODES * PALETTE_WORDS, PALETTE_WORDS, 1),
            ),
        )
    palette_rows = fx.flat_divide(
        fx.rocdl.make_buffer_tensor(palette, max_size=False), (1, 1, 4)
    )
    if fx.const_expr(BUFFERED):
        load_w = fx.make_copy_atom(fx.rocdl.BufferCopy64b(DLC), fx.Uint8)
        load_scale = fx.make_copy_atom(fx.rocdl.BufferCopy8b(0), fx.Uint8)
    else:
        load_w = fx.make_copy_atom(
            fx.UniversalCopy64b() if ALIGNED else fx.UniversalCopy8b(), fx.Uint8
        )
    load_palette = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)
    load_a = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(0) if ALIGNED else fx.UniversalCopy16b(), fx.BFloat16
    )
    vector = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)

    alloc = fx.SharedAllocator()
    sa = (
        alloc.allocate(fx.Array[fx.BFloat16, BM * PITCH, 16])
        .peek()
        .view(fx.make_layout((BM, BK), (PITCH, 1)))
    )
    sb = (
        alloc.allocate(fx.Array[fx.BFloat16, REPS * BN * PITCH, 16])
        .peek()
        .view(fx.make_layout((REPS * BN, BK), (PITCH, 1)))
    )

    # Split each K16 vector into two 128-bit lines. Within a group of
    # eight rows, XOR the row index with the K16 position. This replaces
    # the padding at the end of each LDS row.
    def lines(tensor, height):
        if fx.const_expr(COMPACT):
            return fx.make_view(
                fx.get_iter(tensor),
                fx.make_layout((8, 8, 2, STEPS, height // 8), (1, 8, 64, 128, 8 * BK)),
            )
        return fx.flat_divide(tensor, (1, MMA))

    def get_line(view, row, step, word):
        if fx.const_expr(COMPACT):
            return fx.slice(view, (None, (row % 8) ^ (step * 2), word, step, row // 8))
        return fx.slice(view, (0, None, row, step * 2 + word))

    def load_fragment(view, row, step, reg):
        if fx.const_expr(COMPACT):
            pieces = fx.flat_divide(reg, (8,))
            for word in fx.range_constexpr(2):
                fx.copy(
                    vector,
                    get_line(view, row, step, word),
                    fx.slice(pieces, (None, word)),
                )
        else:
            fx.copy(vector, fx.slice(view, (0, None, row, step)), reg)

    sa_tiles = lines(sa, BM)
    sb_tiles = lines(sb, REPS * BN)
    sb_words = sb_tiles if COMPACT else fx.flat_divide(sb, (1, 8))
    atom, lhs, rhs, accum, up_accum, owned, values, up_values = _fragments(
        sa, lane, GM, GN, TRANSPOSE
    )
    a_reg, b_reg = (rhs, lhs) if TRANSPOSE else (lhs, rhs)
    ELEMENTS = fx.size(owned.layout).to_py_value()

    a_rows = fx.make_rmem_tensor(A_LOADS, fx.Int32)
    a_buffer = fx.make_rmem_tensor(A_LOADS * MMA, fx.BFloat16)
    b_buffer = fx.make_rmem_tensor(B_LOADS * 8, fx.Uint8)
    keys = fx.make_rmem_tensor(B_LOADS, fx.Uint8)
    lookups = fx.make_rmem_tensor(B_LOADS * 4, fx.Int32)
    a_dst = fx.flat_divide(a_buffer, (MMA,))
    a_lines = fx.flat_divide(a_buffer, (8,))
    b_dst = fx.flat_divide(b_buffer, (8,))
    t_dst = fx.flat_divide(lookups, (4,))
    chunk = tid % STEPS
    row0 = tid // STEPS

    def load_chunk(groups, scale_rows, stage):
        for idx in fx.range_constexpr(B_LOADS):
            if fx.const_expr(BN % STRIPE == 0):
                panel = idx // (BN // STRIPE)
                offset = n_base + _row_in_stage(tid, idx % (BN // STRIPE), NT, STEPS)
            else:
                # A loader stripe can straddle gate and up.
                row = row0 + idx * STRIPE
                if fx.const_expr((idx + 1) * STRIPE > REPS * BN):
                    # Surplus lanes in the last stripe skip the LDS write.
                    row = fx.min(row, REPS * BN - 1)
                panel = row // BN if PAIR else 0
                offset = n_base + row % BN
            if fx.const_expr(N % BN != 0):
                offset = fx.min(offset, N - 1)
            if fx.const_expr(TRANSPOSE):
                offset = _channel(offset)
            col = panel * N + offset
            source = fx.slice(groups, (0, None, col, stage))
            fx.copy(load_w, source, fx.slice(b_dst, (None, idx)))
            if fx.const_expr(BUFFERED):
                src = fx.slice(
                    fx.flat_divide(scale_rows, (1, 1)), (0, None, col, stage)
                )
                dst = fx.slice(fx.flat_divide(keys, (1,)), (None, idx))
                fx.copy(load_scale, src, dst)
            else:
                keys[idx] = scale_rows[col, stage]
        for j in fx.range_constexpr(A_LOADS):
            src = fx.slice(a_groups, (0, None, a_rows[j], stage))
            gathered = fx.slice(a_dst, (None, j))
            if fx.const_expr(ALIGNED):
                for part in fx.range_constexpr(MMA // 8):
                    src8 = fx.slice(fx.flat_divide(src, (8,)), (None, part))
                    dst8 = fx.slice(fx.flat_divide(gathered, (8,)), (None, part))
                    fx.copy(load_a, src8, dst8)
            else:
                fx.copy(load_a, src, gathered)

    def fetch(groups, scale_rows, block):
        stage = block * STEPS + chunk
        if fx.const_expr(K % BK == 0):
            load_chunk(groups, scale_rows, stage)
        else:
            # A partial K stage still has to reach both workgroup barriers.
            a_buffer.fill(0)
            b_buffer.fill(0)
            keys.fill(0)
            if stage < K // MMA:
                load_chunk(groups, scale_rows, stage)

    def lookup(expert):
        for item in fx.range_constexpr(B_LOADS):
            key = fx.Int32(keys[item]) & 255
            source = fx.slice(palette_rows, (0, 0, None, expert, key, 0))
            fx.copy(load_palette, source, fx.slice(t_dst, (None, item)))

    def decode(words, item, row):
        cached = fx.make_rmem_tensor(4, fx.Int32)
        for q in fx.range_constexpr(4):
            cached[q] = lookups[item * 4 + q]
        entry = cached.load().bitcast(fx.Uint32)
        for word in fx.range_constexpr(2):
            vals = _decode_word(words[item * 2 + word], entry)
            tmp = fx.make_rmem_tensor(8, fx.BFloat16)
            tmp.store(vals)
            dest = get_line(sb_words, row, chunk, word)
            fx.copy(vector, tmp, dest)

    def stage_values():
        for j in fx.range_constexpr(A_LOADS):
            row = _row_in_stage(tid, j, NT, STEPS)
            if fx.const_expr(COMPACT):
                for word in fx.range_constexpr(2):
                    dest = get_line(sa_tiles, row, chunk, word)
                    fx.copy(vector, fx.slice(a_lines, (None, j * 2 + word)), dest)
            else:
                dest = fx.slice(sa_tiles, (0, None, row, chunk))
                fx.copy(vector, fx.slice(a_dst, (None, j)), dest)
        words = b_buffer.load().bitcast(fx.Uint32)
        for item in fx.range_constexpr(B_LOADS):
            row = row0 + item * STRIPE
            if fx.const_expr((item + 1) * STRIPE <= REPS * BN):
                decode(words, item, row)
            else:
                if row < REPS * BN:
                    decode(words, item, row)

    def project_group(step, plane, result):
        for band in fx.range_constexpr(GN // MMA):
            col = n_offset + lane % MMA + plane * BN + band * MMA
            reg = fx.make_rmem_tensor(MMA, fx.BFloat16)
            load_fragment(sb_tiles, col, step, reg)
            for j in fx.range_constexpr(MMA):
                b_reg[band * MMA + j] = reg[j]
        fx.gemm(atom, result, lhs, rhs, result)

    def compute(begin, end):
        for offset in fx.range_constexpr(end - begin):
            step = begin + offset
            for band in fx.range_constexpr(GM // MMA):
                row = m_offset + lane % MMA + band * MMA
                reg = fx.make_rmem_tensor(MMA, fx.BFloat16)
                load_fragment(sa_tiles, row, step, reg)
                for j in fx.range_constexpr(MMA):
                    a_reg[band * MMA + j] = reg[j]
            project_group(step, 0, accum)
            if fx.const_expr(PAIR):
                project_group(step, 1, up_accum)
            if fx.const_expr(STREAM_WEIGHTS and BM >= 128):
                # Limit live fragments by interleaving LDS reads and WMMA.
                for _ in fx.range_constexpr(2):
                    fx.rocdl.sched_group_barrier(0x100, 8, 0)
                    fx.rocdl.sched_group_barrier(0x008, 4, 0)

    def compute_rows(rows, begin, end):
        # All waves fill LDS and reach both barriers, including inactive rows.
        if fx.const_expr(PAIR or BM >= 128):
            if m_offset < rows:
                compute(begin, end)
        else:
            compute(begin, end)

    if tile < total[0]:
        expert = tiles[tile, 0]
        first = tiles[tile, 1]
        rows = tiles[tile, 2]
        for j in fx.range_constexpr(A_LOADS):
            row = _row_in_stage(tid, j, NT, STEPS)
            position = first + fx.min(row, rows - 1)
            if fx.const_expr(PAIR):
                a_rows[j] = sorted_ids[position] // TOP_K
            else:
                a_rows[j] = position
        accum.fill(0)
        up_accum.fill(0)
        weight_rows, scale_rows = _expert_rows(packed, scales, expert)
        if fx.const_expr(BUFFERED):
            weight_rows = fx.rocdl.make_buffer_tensor(weight_rows, max_size=False)
            scale_rows = fx.rocdl.make_buffer_tensor(scale_rows, max_size=False)
        groups = fx.flat_divide(weight_rows, (1, 8))
        fetch(groups, scale_rows, 0)
        lookup(expert)
        # The next fetch uses private registers. Neither barrier has to
        # wait for unrelated global traffic to retire.
        for block in range(fx.ceildiv(K, BK) - 1):
            sync()
            stage_values()
            sync()
            fetch(groups, scale_rows, block + 1)
            # Hide the dependent palette load under the second half of the tile.
            if fx.const_expr(STREAM_WEIGHTS):
                compute_rows(rows, 0, STEPS // 2)
                lookup(expert)
                compute_rows(rows, STEPS // 2, STEPS)
            else:
                compute_rows(rows, 0, STEPS)
                lookup(expert)
        # Fetch one route and coefficient per live row band while the
        # final matrix products are still pending. Inactive rows reuse
        # the last valid descriptor and skip the store.
        if fx.const_expr(TRANSPOSE and not PAIR):
            route_rows = fx.make_rmem_tensor(GM // MMA, fx.Int32)
            coeff_rows = fx.make_rmem_tensor(GM // MMA, fx.Float32)
            for band in fx.range_constexpr(GM // MMA):
                row = m_offset + band * MMA + lane % MMA
                pos = sorted_ids[first + fx.min(rows - 1, row)]
                route_rows[band] = pos
                coeff_rows[band] = weights[pos]
        # Drain the last stage without requesting a nonexistent successor.
        sync()
        stage_values()
        sync()
        compute_rows(rows, 0, STEPS)

        if fx.const_expr(TRANSPOSE):
            for band in fx.range_constexpr(GM // MMA):
                row = m_offset + band * MMA + lane % MMA
                if row < rows:
                    if fx.const_expr(PAIR):
                        target = first + row
                        weight = fx.Float32(0)
                    else:
                        target = route_rows[band]
                        weight = coeff_rows[band]
                    for p in fx.range_constexpr(GN // MMA):
                        channel = n_base + n_offset + p * MMA + lane // MMA * 8
                        idx = (band * (GN // MMA) + p) * 8
                        _write_panel(
                            output,
                            target,
                            channel,
                            values,
                            up_values,
                            idx,
                            weight,
                            ACT,
                            8,
                            weights,
                        )
        elif fx.const_expr(N % BN == 0 and (not PAIR or STREAM_WEIGHTS)):
            # C owns the same rows in all 16-column panels. Check each
            # row once and share the routing information across panels.
            PANELS = GN // MMA
            PER_PANEL = ELEMENTS // PANELS
            if fx.const_expr(not PAIR):
                routes = fx.make_rmem_tensor(PER_PANEL, fx.Int32)
                coefficients = fx.make_rmem_tensor(PER_PANEL, fx.Float32)
                for i in fx.range_constexpr(PER_PANEL):
                    row = m_offset + fx.get_scalar(owned[i][0])
                    # A padded row may read the last valid route, never the next one.
                    route = sorted_ids[first + fx.min(rows - 1, row)]
                    routes[i] = route
                    coefficients[i] = weights[route]
            for i in fx.range_constexpr(PER_PANEL):
                row = m_offset + fx.get_scalar(owned[i][0])
                if row < rows:
                    for panel in fx.range_constexpr(PANELS):
                        element = i + panel * PER_PANEL
                        channel = n_base + n_offset + fx.get_scalar(owned[element][1])
                        if fx.const_expr(PAIR):
                            output[first + row, channel] = _activate_and_mul(
                                values[element], up_values[element], ACT, weights
                            )
                        else:
                            output[routes[i], channel] = (
                                values[element] * coefficients[i]
                            ).to(fx.BFloat16)
        else:
            for element in fx.range_constexpr(ELEMENTS):
                row = m_offset + fx.get_scalar(owned[element][0])
                channel = n_base + n_offset + fx.get_scalar(owned[element][1])
                if (row < rows) & (channel < N):
                    if fx.const_expr(PAIR):
                        output[first + row, channel] = _activate_and_mul(
                            values[element], up_values[element], ACT, weights
                        )
                    else:
                        route = sorted_ids[first + row]
                        output[route, channel] = (values[element] * weights[route]).to(
                            fx.BFloat16
                        )


@flyc.jit
def _launch_cooperative_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    BM: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    STREAM_WEIGHTS: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    stream: fx.Stream,
):
    RW, BN = _tile_shape(BM, ACT)
    WORKERS = WAVE * RW * 2
    _cooperative_impl(
        a,
        packed,
        scales,
        palette,
        weights,
        sorted_ids,
        tiles,
        total,
        output,
        N,
        K,
        TOP_K,
        ACT,
        BM,
        ALIGNED,
        STREAM_WEIGHTS,
    ).launch(
        grid=(CAPACITY * fx.ceildiv(N, BN), 1, 1), block=(WORKERS, 1, 1), stream=stream
    )
