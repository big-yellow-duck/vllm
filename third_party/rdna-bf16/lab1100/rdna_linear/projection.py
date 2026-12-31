"""Tiled WMMA with explicit 128-bit LDS copies and fragment prefetch."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from .execute import execute, projection_shape, remember_workspace, slabs
from .workspace import reduce_partials


@dataclass(frozen=True)
class PrefetchConfig:
    """A negative group_m traverses N first. A pad of -1 selects an XOR swizzle.

    schedule=0 loads each K16 fragment on demand. 1 alternates register sets
    and 2 issues a pair of reads before both WMMA updates.
    """

    group_tile_m: int = 16
    group_tile_n: int = 32
    stage_k: int = 512
    right_cache_modifier: int = 1
    pad: int = 8
    waves_m: int = 1
    waves_n: int = 2
    group_m: int = 8
    stages: int = 1
    schedule: int = 0


@dataclass(frozen=True)
class StreamConfig(PrefetchConfig):
    """Read A, B, or both directly into WMMA fragments via the bit mask direct.
    An optional per-block cyclic K shift spreads simultaneous loads across offsets.
    """

    direct: int = 0
    rotate: int = 0


@dataclass(frozen=True)
class PipelineConfig(StreamConfig):
    """Schedule 3 pairs WMMA between barriers. Schedules 4 and 5 delay the
    next global loads until current fragments are available. Schedule 5
    issues B first, then issues A after the first WMMA.
    """

    left_cache_modifier: int = 0


@dataclass(frozen=True)
class WMMAScheduleConfig(PipelineConfig):
    """Tune the register tile walk, instruction groups and output-store cache.

    cadence is the number of DS/WMMA pairs per K16 step, or its negative to
    issue the WMMA groups first. These requests constrain scheduling only.
    """

    traversal: int = 0
    cadence: int = 0
    store_cache: int = 3
    rotate_axis: int = 0


@dataclass(frozen=True)
class FixedWmmaConfig(WMMAScheduleConfig):
    """Specialize the tensor pitches and K length (1), or all dimensions (2)."""

    specialize: int = 2


@dataclass(frozen=True)
class SplitKConfig(PipelineConfig):
    """Use separate workgroups on K partitions, with a final FP32 reduction."""

    parts: int = 4
    reduction_width: int = 4
    reduction_threads: int = 128
    store_cache: int = 0


def _shared_layout(rows, BK, PITCH, PAD, STAGES):
    layout = fx.make_layout((STAGES, rows, BK), (rows * PITCH, PITCH, 1))
    if PAD < 0:
        bits = min(BK.bit_length() - 4, 3)
        shift = max(3, BK.bit_length() - 4)
        swizzle = fx.static(fx.SwizzleType.get(bits, 3, shift))
        layout = fx.make_composed_layout(swizzle, 0, layout)
    return layout


@flyc.jit
def _projection_at(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    ORDER: fx.Constexpr,
    B_CACHE: fx.Constexpr,
    A_CACHE: fx.Constexpr,
    PAD: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    GM: fx.Constexpr,
    STAGES: fx.Constexpr,
    GUARD_N: fx.Constexpr,
    DIRECT: fx.Constexpr,
    ROTATE: fx.Constexpr,
    COUNT: fx.Constexpr,
    WALK: fx.Constexpr,
    PACING: fx.Constexpr,
    C_CACHE: fx.Constexpr,
    AXIS: fx.Constexpr,
    PARTS: fx.Constexpr,
    grid_index,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.get_scalar(b.shape[0])
    k = fx.get_scalar(a.shape[1]) // PARTS
    WAVES = WM * WN
    THREADS = WAVES * 32
    PITCH = BK + max(0, PAD)
    lane = fx.thread_idx.x
    if fx.const_expr(GM > 0):
        group = grid_index // (GM * fx.ceildiv(n, BN))
        row = group * GM + grid_index % GM
        block = (grid_index // GM) % fx.ceildiv(n, BN)
    else:
        group = grid_index // (-GM * fx.ceildiv(m, BM))
        block = group * (-GM) + grid_index % (-GM)
        row = (grid_index // (-GM)) % fx.ceildiv(m, BM)
    a_global_view = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_global_view = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_global_view = fx.rocdl.make_buffer_tensor(c, max_size=False)

    # B is already stored as (N, K). Both operands advance along contiguous K.
    a_global_block_tiles = fx.flat_divide(a_global_view, (BM, BK))
    b_global_block_tiles = fx.flat_divide(b_global_view, (BN, BK))
    c_global_block_tiles = fx.flat_divide(c_global_view, (BM, BN))
    if fx.const_expr(PARTS > 1):
        destination_row = fx.block_idx.y * fx.ceildiv(m, BM) + row
    else:
        destination_row = row
    c_global_block_view = fx.slice(
        c_global_block_tiles, (None, None, destination_row, block)
    )

    # A direct operand is sliced from its finite buffer on each K16 step.
    # Retain a matrix-shaped view for compile-time fragment shape inference.
    A_SPACE = 8 if DIRECT & 1 else STAGES * BM * PITCH
    B_SPACE = 8 if DIRECT & 2 else STAGES * BN * PITCH

    @fx.struct
    class Shared:
        a: fx.Array[fx.BFloat16, A_SPACE, 16]
        b: fx.Array[fx.BFloat16, B_SPACE, 16]

    lds = fx.SharedAllocator().allocate(Shared).peek()
    if fx.const_expr(DIRECT & 1):
        a_lds_block_view = fx.slice(a_global_block_tiles, (None, None, row, 0))
        a_direct_tiles = fx.flat_divide(a_global_view, (BM, 16))
    else:
        a_lds_all = lds.a.view(_shared_layout(BM, BK, PITCH, PAD, STAGES))
        a_lds_block_view = fx.slice(a_lds_all, (0, None, None))
    if fx.const_expr(DIRECT & 2):
        b_lds_block_view = fx.slice(b_global_block_tiles, (None, None, block, 0))
        b_direct_tiles = fx.flat_divide(b_global_view, (BN, 16))
    else:
        b_lds_all = lds.b.view(_shared_layout(BN, BK, PITCH, PAD, STAGES))
        b_lds_block_view = fx.slice(b_lds_all, (0, None, None))
    lds_spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        if fx.const_expr(DIRECT != 3):
            fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

    # Every thread fetches eight adjacent BF16 values per copy.
    thread_layout = fx.make_ordered_layout((THREADS // (BK // 8), BK // 8), (1, 0))
    value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    copy_tile, copy_tv = fx.make_layout_tv(thread_layout, value_layout)

    def copy_plan(atom):
        return fx.make_tiled_copy(atom, copy_tv, copy_tile).get_slice(lane)

    write = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    read = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(A_CACHE), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(B_CACHE & 7), fx.BFloat16)
    a_lds_destination = copy_plan(write).partition_D(a_lds_block_view)
    b_lds_destination = copy_plan(write).partition_D(b_lds_block_view)
    a_register_fragment = fx.make_fragment_like(a_lds_destination)
    b_register_fragment = fx.make_fragment_like(b_lds_destination)
    a_global_copy = copy_plan(load_a)
    b_global_copy = copy_plan(load_b)
    a_register_destination = a_global_copy.retile(a_register_fragment)
    b_register_destination = b_global_copy.retile(b_register_fragment)

    def rotate_step(step):
        if fx.const_expr(ROTATE):
            if fx.const_expr(AXIS == 1):
                return (step + row * ROTATE) % COUNT
            elif fx.const_expr(AXIS == 2):
                return (step + block * ROTATE) % COUNT
            elif fx.const_expr(AXIS == 3):
                return (step + (grid_index // 32) * ROTATE) % COUNT
            else:
                return (step + grid_index * ROTATE) % COUNT
        else:
            return step

    def shifted(step):
        if fx.const_expr(PARTS > 1):
            return fx.block_idx.y * (k // BK) + rotate_step(step)
        else:
            return rotate_step(step)

    def prefetch(step, operands=3):
        kk = shifted(step)
        if fx.const_expr(operands & 2 and not (DIRECT & 2)):
            bv = fx.slice(b_global_block_tiles, (None, None, block, kk))
            if fx.const_expr(B_CACHE >= 8):
                alt = fx.make_copy_atom(
                    fx.rocdl.BufferCopy128b((B_CACHE >> 3) & 7), fx.BFloat16
                )
                source_b = b_global_copy.partition_S(bv)
                if fx.const_expr((B_CACHE >> 15) == 1):
                    position = step
                elif fx.const_expr((B_CACHE >> 15) == 2):
                    position = step + fx.block_idx.x
                else:
                    position = fx.block_idx.x
                if position % ((B_CACHE >> 6) & 31) < ((B_CACHE >> 11) & 15):
                    fx.copy(load_b, source_b, b_register_destination)
                else:
                    fx.copy(alt, source_b, b_register_destination)
            else:
                fx.copy(load_b, b_global_copy.partition_S(bv), b_register_destination)
        if fx.const_expr(operands & 1 and not (DIRECT & 1)):
            av = fx.slice(a_global_block_tiles, (None, None, row, kk))
            fx.copy(load_a, a_global_copy.partition_S(av), a_register_destination)

    def publish(a_dst, b_dst):
        if fx.const_expr(not (DIRECT & 1)):
            fx.copy(write, a_register_fragment, a_dst)
        if fx.const_expr(not (DIRECT & 2)):
            fx.copy(write, b_register_fragment, b_dst)
        sync()

    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((WM, WN, 1), (1, WM, 0)))
    thread_mma = mma.thr_slice(lane)
    a_lds_block_tiles = fx.flat_divide(a_lds_block_view, (BM, 16))
    b_lds_block_tiles = fx.flat_divide(b_lds_block_view, (BN, 16))
    a_register_mma_fragment = thread_mma.make_fragment_A(
        fx.slice(a_lds_block_tiles, (None, None, 0, 0))
    )
    b_register_mma_fragment = thread_mma.make_fragment_B(
        fx.slice(b_lds_block_tiles, (None, None, 0, 0))
    )
    a_atom = load_a if DIRECT & 1 else read
    b_atom = load_b if DIRECT & 2 else read
    a_lds_copy = fx.make_tiled_copy_A(a_atom, mma).get_slice(lane)
    b_lds_copy = fx.make_tiled_copy_B(b_atom, mma).get_slice(lane)
    a_mma_destination = a_lds_copy.retile(a_register_mma_fragment)
    b_mma_destination = b_lds_copy.retile(b_register_mma_fragment)
    acc = thread_mma.make_fragment_C(c_global_block_view)
    acc.fill(0)

    a_register_next_fragment = thread_mma.make_fragment_A(
        fx.slice(a_lds_block_tiles, (None, None, 0, 0))
    )
    b_register_next_fragment = thread_mma.make_fragment_B(
        fx.slice(b_lds_block_tiles, (None, None, 0, 0))
    )
    a_next_destination = a_lds_copy.retile(a_register_next_fragment)
    b_next_destination = b_lds_copy.retile(b_register_next_fragment)

    def multiply(left, right):
        if fx.const_expr(WALK == 0):
            fx.gemm(atom, acc, left, right, acc)
        elif fx.const_expr(WALK == 1):
            fx.gemm(
                atom, acc, left, right, acc, traversal_order=fx.GemmTraversalOrder.MNK
            )
        elif fx.const_expr(WALK == 2):
            fx.gemm(
                atom,
                acc,
                left,
                right,
                acc,
                traversal_order=fx.GemmTraversalOrder.NMK_Serpentine,
            )
        else:
            fx.gemm(
                atom,
                acc,
                left,
                right,
                acc,
                traversal_order=fx.GemmTraversalOrder.MNK_Serpentine,
            )
        if fx.const_expr(PACING):
            # gfx11 WMMA consumes a duplicated 16-BF16 register fragment,
            # i.e. two 128-bit LDS loads per participating M or N fragment.
            MAT_M = BM // (16 * WM)
            MAT_N = BN // (16 * WN)
            MAT_OPS = MAT_M * MAT_N
            DS_OPS = 2 * ((0 if DIRECT & 1 else MAT_M) + (0 if DIRECT & 2 else MAT_N))
            PIECES = min(MAT_OPS, PACING if PACING > 0 else -PACING)
            for part in fx.range_constexpr(PIECES):
                ds = (part + 1) * DS_OPS // PIECES - part * DS_OPS // PIECES
                mma_ops = (part + 1) * MAT_OPS // PIECES - part * MAT_OPS // PIECES
                if fx.const_expr(ds and PACING > 0):
                    fx.rocdl.sched_group_barrier(256, ds, 0)
                fx.rocdl.sched_group_barrier(8, mma_ops, 0)
                if fx.const_expr(ds and PACING < 0):
                    fx.rocdl.sched_group_barrier(256, ds, 0)

    def compute(a_tiles, b_tiles, stage, last):
        next_k = shifted(stage) * (BK // 16)

        def fetch(step, a_dst, b_dst):
            if fx.const_expr(DIRECT & 1):
                av = fx.slice(a_direct_tiles, (None, None, row, next_k + step))
            else:
                av = fx.slice(a_tiles, (None, None, 0, step))
            if fx.const_expr(DIRECT & 2):
                bv = fx.slice(b_direct_tiles, (None, None, block, next_k + step))
            else:
                bv = fx.slice(b_tiles, (None, None, 0, step))
            fx.copy(a_atom, a_lds_copy.partition_S(av), a_dst)
            fx.copy(b_atom, b_lds_copy.partition_S(bv), b_dst)

        # Scheduling barriers constrain instruction order within each wave.
        # The workgroup barriers around LDS publication are still required.
        if fx.const_expr(ORDER == 0):
            for step in fx.range_constexpr(BK // 16):
                fetch(step, a_mma_destination, b_mma_destination)
                multiply(a_register_mma_fragment, b_register_mma_fragment)
        elif fx.const_expr(ORDER == 1 or ORDER >= 3):
            fetch(0, a_mma_destination, b_mma_destination)
            if fx.const_expr(ORDER != 3):
                fx.rocdl.sched_barrier(0)
            if fx.const_expr(ORDER == 4 and not last):
                prefetch(stage + 1)
            if fx.const_expr(ORDER == 5 and not last):
                prefetch(stage + 1, 2)
            for p in fx.range_constexpr(BK // 32):
                fetch(2 * p + 1, a_next_destination, b_next_destination)
                multiply(a_register_mma_fragment, b_register_mma_fragment)
                if fx.const_expr(ORDER != 3):
                    fx.rocdl.sched_barrier(0)
                if fx.const_expr(ORDER == 5 and p == 0 and not last):
                    prefetch(stage + 1, 1)
                if fx.const_expr(p + 1 < BK // 32):
                    fetch(2 * p + 2, a_mma_destination, b_mma_destination)
                multiply(a_register_next_fragment, b_register_next_fragment)
                if fx.const_expr(p + 1 < BK // 32):
                    fx.rocdl.sched_barrier(0)
        else:
            for p in fx.range_constexpr(BK // 32):
                fetch(2 * p, a_mma_destination, b_mma_destination)
                fetch(2 * p + 1, a_next_destination, b_next_destination)
                fx.rocdl.sched_barrier(0)
                multiply(a_register_mma_fragment, b_register_mma_fragment)
                multiply(a_register_next_fragment, b_register_next_fragment)

    prefetch(0)
    publish(a_lds_destination, b_lds_destination)
    if fx.const_expr(STAGES == 1):
        for step in range(k // BK - 1):
            if fx.const_expr(ORDER < 4):
                prefetch(step + 1)
            compute(a_lds_block_tiles, b_lds_block_tiles, step, False)
            sync()
            publish(a_lds_destination, b_lds_destination)
        compute(a_lds_block_tiles, b_lds_block_tiles, k // BK - 1, True)
    else:
        if fx.const_expr(DIRECT & 1):
            a_lds_next_view = a_lds_block_view
        else:
            a_lds_next_view = fx.slice(a_lds_all, (1, None, None))
        if fx.const_expr(DIRECT & 2):
            b_lds_next_view = b_lds_block_view
        else:
            b_lds_next_view = fx.slice(b_lds_all, (1, None, None))
        a_second = copy_plan(write).partition_D(a_lds_next_view)
        b_second = copy_plan(write).partition_D(b_lds_next_view)
        a_next_tiles = fx.flat_divide(a_lds_next_view, (BM, 16))
        b_next_tiles = fx.flat_divide(b_lds_next_view, (BN, 16))
        for step in range(k // (2 * BK) - 1):
            if fx.const_expr(ORDER < 4):
                prefetch(step * 2 + 1)
            compute(a_lds_block_tiles, b_lds_block_tiles, step * 2, False)
            publish(a_second, b_second)
            if fx.const_expr(ORDER < 4):
                prefetch(step * 2 + 2)
            compute(a_next_tiles, b_next_tiles, step * 2 + 1, False)
            publish(a_lds_destination, b_lds_destination)
        if fx.const_expr(ORDER < 4):
            prefetch(k // BK - 1)
        compute(a_lds_block_tiles, b_lds_block_tiles, k // BK - 2, False)
        publish(a_second, b_second)
        compute(a_next_tiles, b_next_tiles, k // BK - 1, True)
    if fx.const_expr(PARTS > 1):
        c_register_fragment = acc
        store = fx.make_copy_atom(fx.rocdl.BufferCopy32b(C_CACHE), fx.Float32)
    else:
        c_register_fragment = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
        for slot in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
            c_register_fragment[slot] = acc[slot].to(fx.BFloat16)
        store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(C_CACHE), fx.BFloat16)
    # N can end halfway through the last tile on a TP2 shard.
    c_global_copy = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    src = c_global_copy.retile(c_register_fragment)
    dst = c_global_copy.partition_D(c_global_block_view)
    if fx.const_expr(GUARD_N):
        indices = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, n))
        )
        tiles = fx.flat_divide(indices, (BM, BN))
        coords = c_global_copy.partition_D(fx.slice(tiles, (None, None, row, block)))
        if block < n // BN:
            fx.copy(store, src, dst)
        else:
            values = fx.size(coords.shape[0]).to_py_value()
            rows = fx.size(coords.shape[1]).to_py_value()
            cols = fx.size(coords.shape[2]).to_py_value()
            pred = fx.make_rmem_tensor(
                fx.make_layout(
                    ((1, values), rows, cols), ((0, 1), values, values * rows)
                ),
                fx.Boolean,
            )
            for z in fx.range_constexpr(cols):
                for y in fx.range_constexpr(rows):
                    for x in fx.range_constexpr(values):
                        pred[(x, y, z)] = fx.get_scalar(coords[(x, y, z)][1]) < n
            fx.copy(store, src, dst, pred=pred)
    else:
        fx.copy(store, src, dst)


@flyc.kernel
def _projection(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    ORDER: fx.Constexpr,
    B_CACHE: fx.Constexpr,
    A_CACHE: fx.Constexpr,
    PAD: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    GM: fx.Constexpr,
    STAGES: fx.Constexpr,
    GUARD_N: fx.Constexpr,
    DIRECT: fx.Constexpr,
    ROTATE: fx.Constexpr,
    COUNT: fx.Constexpr,
    WALK: fx.Constexpr,
    PACING: fx.Constexpr,
    C_CACHE: fx.Constexpr,
    AXIS: fx.Constexpr,
    PARTS: fx.Constexpr,
):
    _projection_at(
        a,
        b,
        c,
        BM,
        BN,
        BK,
        ORDER,
        B_CACHE,
        A_CACHE,
        PAD,
        WM,
        WN,
        GM,
        STAGES,
        GUARD_N,
        DIRECT,
        ROTATE,
        COUNT,
        WALK,
        PACING,
        C_CACHE,
        AXIS,
        PARTS,
        fx.block_idx.x,
    )


@flyc.jit
def _launch_projection(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    ORDER: fx.Constexpr,
    B_CACHE: fx.Constexpr,
    A_CACHE: fx.Constexpr,
    PAD: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    GM: fx.Constexpr,
    STAGES: fx.Constexpr,
    GUARD_N: fx.Constexpr,
    DIRECT: fx.Constexpr,
    ROTATE: fx.Constexpr,
    COUNT: fx.Constexpr,
    WALK: fx.Constexpr,
    PACING: fx.Constexpr,
    C_CACHE: fx.Constexpr,
    AXIS: fx.Constexpr,
    PARTS: fx.Constexpr,
    stream: fx.Stream,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.get_scalar(b.shape[0])
    _projection(
        a,
        b,
        c,
        BM,
        BN,
        BK,
        ORDER,
        B_CACHE,
        A_CACHE,
        PAD,
        WM,
        WN,
        GM,
        STAGES,
        GUARD_N,
        DIRECT,
        ROTATE,
        COUNT,
        WALK,
        PACING,
        C_CACHE,
        AXIS,
        PARTS,
    ).launch(
        grid=(fx.ceildiv(m, BM) * (fx.ceildiv(n, BN)), PARTS, 1),
        block=(32 * WM * WN, 1, 1),
        stream=stream,
    )


def matmul_prefetch(a, b, config: PrefetchConfig):
    m, n, k = projection_shape(a, b)
    bm, bn, bk = config.group_tile_m, config.group_tile_n, config.stage_k
    wm, wn = config.waves_m, config.waves_n
    direct = getattr(config, "direct", 0)
    rotate = getattr(config, "rotate", 0)
    left_cache = getattr(config, "left_cache_modifier", 0)
    walk = getattr(config, "traversal", 0)
    pace = getattr(config, "cadence", 0)
    store_cache = getattr(config, "store_cache", 3)
    axis = getattr(config, "rotate_axis", 0)
    parts = getattr(config, "parts", 1)
    specialize = getattr(config, "specialize", 0)
    space = sum(
        8 if direct & bit else config.stages * dim * (bk + max(0, config.pad))
        for bit, dim in [(1, bm), (2, bn)]
    )
    if (
        min(bm, bn, wm, wn) < 1
        or bm % (16 * wm)
        or bn % (16 * wn)
        or bm > 256
        or bn > 256
        or wm * wn > 16
        or not config.group_m
        or config.pad not in (-1, 0, 8, 16)
        or config.right_cache_modifier not in range(7)
        or config.stages not in (1, 2)
        or config.schedule not in range(6)
        or left_cache not in range(7)
        or walk not in range(4)
        or pace not in (-8, -4, -2, -1, 0, 1, 2, 4, 8)
        or store_cache not in range(7)
        or axis not in range(4)
        or specialize not in (0, 1, 2)
    ):
        raise ValueError("Invalid prefetch geometry or schedule")
    if bk not in (32, 64, 128, 256, 512) or k % (config.stages * bk) or n % 8:
        raise ValueError("Use full K stages and a multiple of 8 output columns")
    threads = 32 * wm * wn
    rows = threads // (bk // 8)
    if (
        threads % (bk // 8)
        or bm % rows
        or bn % rows
        or space > 32768
        or direct not in range(4)
        or rotate not in range(9)
    ):
        raise ValueError("Invalid cooperative copy or LDS footprint")
    work = None
    if isinstance(config, SplitKConfig):
        padded_m = (m + bm - 1) // bm * bm
        if (
            parts not in (2, 4, 8, 16, 32)
            or k % (parts * config.stages * bk)
            or config.reduction_width not in (2, 4)
            or config.reduction_threads not in (32, 64, 128, 256)
            or parts * padded_m * n > 2**23
            or max(padded_m * k, ((n + bn - 1) // bn * bn) * b.stride(0)) >= 2**29
        ):
            raise ValueError("Invalid split-K workspace shape or partial reduction")
        work = torch.empty((parts * padded_m, n), device=a.device, dtype=torch.float32)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for tensors in slabs(a, b, out, bm, bn):
            x, w, _ = tensors
            tiles = (
                (len(x) + bm - 1) // bm
                if config.group_m > 0
                else (len(w) + bn - 1) // bn
            )
            group = min(abs(config.group_m), tiles)
            while tiles % group:
                group -= 1
            if config.group_m < 0:
                group = -group
            guard = int(len(w) % bn != 0)
            align_n = min(n & -n, bn & -bn)
            constants = (
                bm,
                bn,
                bk,
                config.schedule,
                config.right_cache_modifier,
                left_cache,
                config.pad,
                wm,
                wn,
                group,
                config.stages,
                guard,
                direct,
                rotate,
                k // parts // bk if rotate else 0,
                walk,
                pace,
                store_cache,
                axis,
                parts,
            )
            if work is not None:
                if tensors[2] is not out:
                    raise ValueError("Split K requires one input slab")
                tensors = (x, w, work)
            projection = execute(
                _launch_projection,
                tensors,
                constants,
                stream,
                align_n,
                bk,
                config=config if tensors[2] is out else None,
                specialize=specialize,
            )
        if work is not None:
            reduction = reduce_partials(
                work,
                out,
                parts,
                config.reduction_width,
                config.reduction_threads,
                3,
                stream,
            )
            remember_workspace(a, b, config, work.shape, projection, reduction)
    return out
