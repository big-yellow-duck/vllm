"""Tiled WMMA with explicit 128-bit LDS copies and fragment prefetch."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from .execute import execute, output_dtype, projection_shape, slabs
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu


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
class FixedConfig(StreamConfig):
    """Specialize K and row pitches (1), or every dimension and pitch (2)."""

    specialize: int = 2


@dataclass(frozen=True)
class PanelConfig(StreamConfig):
    """Group workgroups in M by N rectangles and choose load and store policy.

    group_m controls the within-panel direction. The sign of group_n sets
    the direction between panels. Requested extents are rounded down to
    divisors of the actual tile counts so every group is complete.
    """

    group_n: int = 8
    left_cache_modifier: int = 0
    store_cache: int = 3
    # As with FixedConfig, level 1 binds K and pitches, 2 also binds M and N.
    specialize: int = 0


@dataclass(frozen=True)
class PipelineConfig(PanelConfig):
    """Interleave global copies, LDS reads/writes and the last WMMA in a stage.

    Schedules 5 to 7 stream both operands, A or B after the first reads.
    8 and 9 start the next LDS write before the final WMMA. Schedule 10
    starts publishing halfway through a stage, using separate LDS buffers.
    Schedules 11 to 16 load two iterations ahead. During computation of tile
    i, publish i+1 from registers to the alternate bank and fetch i+2.
    11/12/13 use different register schedules. 14/15/16 delay all or part
    of the next global read until the first LDS read has been issued.
    """

    schedule: int = 5
    group_n: int = 8


def _shared_layout(rows, BK, PITCH, PAD, STAGES):
    layout = fx.make_layout((STAGES, rows, BK), (rows * PITCH, PITCH, 1))
    if PAD < 0:
        bits = min(BK.bit_length() - 4, 3)
        shift = max(3, BK.bit_length() - 4)
        swizzle = fx.static(fx.SwizzleType.get(bits, 3, shift))
        layout = fx.make_composed_layout(swizzle, 0, layout)
    return layout


@flyc.jit
def _softcap30(value):
    # exp(-2 |x| / 30). Negative input to exp2 keeps the exponent bounded.
    mag = fx.Float32(fx.math.absf(value))
    power = mag * fx.Float32(-0.09617966939259756)
    t = fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, power.ir_value()))
    denom = fx.Float32(1.0) + t
    inv = fx.Float32(fx.rocdl.rcp(fx.Float32.ir_type, denom.ir_value()))
    # Computing 1 - 2t/(1+t) delays rounding to 1 until saturation.
    quotient = fx.Float32(fx.math.fma(t, fx.Float32(-2.0) * inv, fx.Float32(1.0)))
    large = fx.Float32(fx.math.copysign(quotient * fx.Float32(30.0), value))
    # Evaluate tanh through degree seven on |x/30| < 1/8 to
    # retain relative precision for outputs close to zero.
    z = value * fx.Float32(1.0 / 30.0)
    z2 = z * z
    p = fx.Float32(fx.math.fma(z2, fx.Float32(-17.0 / 315), fx.Float32(2.0 / 15)))
    p = fx.Float32(fx.math.fma(z2, p, fx.Float32(-1.0 / 3)))
    small = fx.Float32(fx.math.fma(z2 * p, value, value))
    large = fx.Float32(fx.arith.select(mag < fx.Float32(3.75), small, large))
    return large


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
    PAD: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    GM: fx.Constexpr,
    STAGES: fx.Constexpr,
    GUARD_N: fx.Constexpr,
    DIRECT: fx.Constexpr,
    ROTATE: fx.Constexpr,
    COUNT: fx.Constexpr,
    GN: fx.Constexpr,
    A_CACHE: fx.Constexpr,
    C_CACHE: fx.Constexpr,
    FP32: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.get_scalar(b.shape[0])
    k = fx.get_scalar(a.shape[1])
    WAVES = WM * WN
    THREADS = WAVES * 32
    PITCH = BK + max(0, PAD)
    lane = fx.thread_idx.x
    if fx.const_expr(GN != 0):
        # Rectangular panels keep a bounded set of rows of both operands
        # hot even for very long sequences and wide vocabularies.
        RM = GM if GM > 0 else -GM
        RN = GN if GN > 0 else -GN
        panel = fx.block_idx.x // (RM * RN)
        if fx.const_expr(GN > 0):
            count = fx.ceildiv(m, BM) // RM
            base_m = (panel % count) * RM
            base_n = (panel // count) * RN
        else:
            count = fx.ceildiv(n, BN) // RN
            base_n = (panel % count) * RN
            base_m = (panel // count) * RM
        if fx.const_expr(GM > 0):
            row = base_m + fx.block_idx.x % RM
            block = base_n + (fx.block_idx.x // RM) % RN
        else:
            row = base_m + (fx.block_idx.x // RN) % RM
            block = base_n + fx.block_idx.x % RN
    elif fx.const_expr(GM > 0):
        group = fx.block_idx.x // (GM * fx.ceildiv(n, BN))
        row = group * GM + fx.block_idx.x % GM
        block = (fx.block_idx.x // GM) % fx.ceildiv(n, BN)
    else:
        group = fx.block_idx.x // (-GM * fx.ceildiv(m, BM))
        block = group * (-GM) + fx.block_idx.x % (-GM)
        row = (fx.block_idx.x // (-GM)) % fx.ceildiv(m, BM)
    a_global_view = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_global_view = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_global_view = fx.rocdl.make_buffer_tensor(c, max_size=False)

    # B is already stored as (N, K). Both operands advance along contiguous K.
    a_global_block_tiles = fx.flat_divide(a_global_view, (BM, BK))
    b_global_block_tiles = fx.flat_divide(b_global_view, (BN, BK))
    c_global_block_tiles = fx.flat_divide(c_global_view, (BM, BN))
    c_global_block_view = fx.slice(c_global_block_tiles, (None, None, row, block))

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
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(B_CACHE), fx.BFloat16)
    a_lds_destination = copy_plan(write).partition_D(a_lds_block_view)
    b_lds_destination = copy_plan(write).partition_D(b_lds_block_view)
    a_register_fragment = fx.make_fragment_like(a_lds_destination)
    b_register_fragment = fx.make_fragment_like(b_lds_destination)
    a_global_copy = copy_plan(load_a)
    b_global_copy = copy_plan(load_b)
    a_register_destination = a_global_copy.retile(a_register_fragment)
    b_register_destination = b_global_copy.retile(b_register_fragment)

    def shifted(step):
        if fx.const_expr(ROTATE):
            return (step + fx.block_idx.x * ROTATE) % COUNT
        else:
            return step

    def prefetch(step, mask=3):
        kk = shifted(step)
        if fx.const_expr(mask & 2 and not (DIRECT & 2)):
            bv = fx.slice(b_global_block_tiles, (None, None, block, kk))
            fx.copy(load_b, b_global_copy.partition_S(bv), b_register_destination)
        if fx.const_expr(mask & 1 and not (DIRECT & 1)):
            av = fx.slice(a_global_block_tiles, (None, None, row, kk))
            fx.copy(load_a, a_global_copy.partition_S(av), a_register_destination)

    def write_lds(a_dst, b_dst):
        if fx.const_expr(not (DIRECT & 1)):
            fx.copy(write, a_register_fragment, a_dst)
        if fx.const_expr(not (DIRECT & 2)):
            fx.copy(write, b_register_fragment, b_dst)

    def publish(a_dst, b_dst):
        write_lds(a_dst, b_dst)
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

    def compute(a_tiles, b_tiles, stage, last, a_future, b_future):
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
        if fx.const_expr(ORDER == 0 or ORDER == 13):
            for step in fx.range_constexpr(BK // 16):
                fetch(step, a_mma_destination, b_mma_destination)
                fx.gemm(
                    atom, acc, a_register_mma_fragment, b_register_mma_fragment, acc
                )
        elif fx.const_expr(ORDER == 1 or ORDER == 3 or ORDER >= 5):
            fetch(0, a_mma_destination, b_mma_destination)
            fx.rocdl.sched_barrier(0)
            if fx.const_expr(not last and ORDER == 14):
                prefetch(stage + 2)
            if fx.const_expr(not last and ORDER == 15):
                prefetch(stage + 2, 2)
            if fx.const_expr(not last and ORDER == 16):
                prefetch(stage + 2, 1)
            if fx.const_expr(not last and ORDER == 5):
                prefetch(stage + 1)
            if fx.const_expr(not last and (ORDER == 6 or ORDER == 9)):
                prefetch(stage + 1, 2)
            if fx.const_expr(not last and ORDER == 7):
                prefetch(stage + 1, 1)
            for p in fx.range_constexpr(BK // 32):
                fetch(2 * p + 1, a_next_destination, b_next_destination)
                fx.gemm(
                    atom, acc, a_register_mma_fragment, b_register_mma_fragment, acc
                )
                if fx.const_expr(ORDER == 1 or (ORDER >= 5 and ORDER != 12)):
                    fx.rocdl.sched_barrier(0)
                if fx.const_expr(not last and p == 0 and (ORDER == 6 or ORDER == 9)):
                    prefetch(stage + 1, 1)
                if fx.const_expr(not last and p == 0 and ORDER == 15):
                    prefetch(stage + 2, 1)
                if fx.const_expr(not last and p == 0 and ORDER == 16):
                    prefetch(stage + 2, 2)
                if fx.const_expr(not last and p == 0 and ORDER == 7):
                    prefetch(stage + 1, 2)
                if fx.const_expr(p + 1 < BK // 32):
                    fetch(2 * p + 2, a_mma_destination, b_mma_destination)
                if fx.const_expr(
                    not last
                    and (
                        ((ORDER == 8 or ORDER == 9) and p + 1 == BK // 32)
                        or (ORDER == 10 and p == 0)
                    )
                ):
                    # On a single buffer no next-stage write may start
                    # until all waves have issued their final LDS read.
                    if fx.const_expr(STAGES == 1):
                        sync()
                    write_lds(a_future, b_future)
                    fx.rocdl.sched_barrier(0)
                fx.gemm(
                    atom, acc, a_register_next_fragment, b_register_next_fragment, acc
                )
                if fx.const_expr(p + 1 < BK // 32):
                    fx.rocdl.sched_barrier(0)
        else:
            for p in fx.range_constexpr(BK // 32):
                fetch(2 * p, a_mma_destination, b_mma_destination)
                fetch(2 * p + 1, a_next_destination, b_next_destination)
                if fx.const_expr(ORDER == 2):
                    fx.rocdl.sched_barrier(0)
                fx.gemm(
                    atom, acc, a_register_mma_fragment, b_register_mma_fragment, acc
                )
                fx.gemm(
                    atom, acc, a_register_next_fragment, b_register_next_fragment, acc
                )

                if fx.const_expr(ORDER == 4):
                    fx.rocdl.sched_barrier(0)

    def advance(a_tiles, b_tiles, step, a_dst, b_dst, penultimate=False):
        if fx.const_expr(ORDER >= 11):
            write_lds(a_dst, b_dst)
            if fx.const_expr(not penultimate and ORDER < 14):
                prefetch(step + 2)
        if fx.const_expr(ORDER < 5 or ORDER == 8 or ORDER == 10):
            prefetch(step + 1)
        compute(a_tiles, b_tiles, step, penultimate and ORDER >= 11, a_dst, b_dst)
        if fx.const_expr(ORDER < 8):
            if fx.const_expr(STAGES == 1):
                sync()
            publish(a_dst, b_dst)
        else:
            sync()

    prefetch(0)
    if fx.const_expr(ORDER >= 11):
        # Two complete K stages are required by the double-buffer contract.
        write_lds(a_lds_destination, b_lds_destination)
        prefetch(1)
        sync()
    else:
        publish(a_lds_destination, b_lds_destination)
    if fx.const_expr(STAGES == 1):
        for step in range(k // BK - 1):
            advance(
                a_lds_block_tiles,
                b_lds_block_tiles,
                step,
                a_lds_destination,
                b_lds_destination,
            )
        compute(
            a_lds_block_tiles,
            b_lds_block_tiles,
            k // BK - 1,
            True,
            a_lds_destination,
            b_lds_destination,
        )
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
            advance(a_lds_block_tiles, b_lds_block_tiles, step * 2, a_second, b_second)
            advance(
                a_next_tiles,
                b_next_tiles,
                step * 2 + 1,
                a_lds_destination,
                b_lds_destination,
            )
        advance(
            a_lds_block_tiles, b_lds_block_tiles, k // BK - 2, a_second, b_second, True
        )
        compute(
            a_next_tiles,
            b_next_tiles,
            k // BK - 1,
            True,
            a_lds_destination,
            b_lds_destination,
        )
    # 0 stores BF16, 1 stores the original FP32 accumulator, and 2 applies
    # Inkling 2's fixed soft cap. Mode 3 uses the measured FP32 fast path.
    if fx.const_expr(FP32):
        c_register_fragment = acc
        if fx.const_expr(FP32 == 2):
            for slot in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
                scaled = acc[slot] / fx.Float32(30.0)
                c_register_fragment[slot] = fx.Float32(
                    fx.math.tanh(scaled)
                ) * fx.Float32(30.0)
        elif fx.const_expr(FP32 == 3):
            for slot in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
                c_register_fragment[slot] = _softcap30(acc[slot])
        store = fx.make_copy_atom(fx.rocdl.BufferCopy(32, C_CACHE), fx.Float32)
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
    PAD: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    GM: fx.Constexpr,
    STAGES: fx.Constexpr,
    GUARD_N: fx.Constexpr,
    DIRECT: fx.Constexpr,
    ROTATE: fx.Constexpr,
    COUNT: fx.Constexpr,
    GN: fx.Constexpr,
    A_CACHE: fx.Constexpr,
    C_CACHE: fx.Constexpr,
    FP32: fx.Constexpr,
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
        PAD,
        WM,
        WN,
        GM,
        STAGES,
        GUARD_N,
        DIRECT,
        ROTATE,
        COUNT,
        GN,
        A_CACHE,
        C_CACHE,
        FP32,
    ).launch(
        grid=(fx.ceildiv(m, BM) * (fx.ceildiv(n, BN)), 1, 1),
        block=(32 * WM * WN, 1, 1),
        stream=stream,
    )


def matmul_prefetch(a, b, config: PrefetchConfig):
    m, n, k = projection_shape(a, b)
    bm, bn, bk = config.group_tile_m, config.group_tile_n, config.stage_k
    wm, wn = config.waves_m, config.waves_n
    direct = getattr(config, "direct", 0)
    rotate = getattr(config, "rotate", 0)
    panel_n = getattr(config, "group_n", 0)
    specialize = getattr(config, "specialize", 0)
    a_cache = getattr(config, "left_cache_modifier", 0)
    c_cache = getattr(config, "store_cache", 3)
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
        or config.schedule not in range(17)
        or (config.schedule >= 5 and not isinstance(config, PipelineConfig))
        or (config.schedule >= 10 and config.stages != 2)
        or (config.schedule >= 11 and direct != 0)
        or a_cache not in range(7)
        or specialize not in (0, 1, 2)
        or c_cache not in (0, 1, 3, 6)
        or (isinstance(config, PanelConfig) and not panel_n)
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
    out = torch.empty((m, n), device=a.device, dtype=output_dtype(a, config))
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for tensors in slabs(a, b, out, bm, bn):
            x, w, _ = tensors
            tiles = (
                (len(x) + bm - 1) // bm
                if config.group_m > 0 or panel_n
                else (len(w) + bn - 1) // bn
            )
            group = min(abs(config.group_m), tiles)
            while tiles % group:
                group -= 1
            if config.group_m < 0:
                group = -group
            gn = 0
            if panel_n:
                cols = (len(w) + bn - 1) // bn
                gn = min(abs(panel_n), cols)
                while cols % gn:
                    gn -= 1
                if panel_n < 0:
                    gn = -gn
            guard = int(len(w) % bn != 0)
            align_n = min(n & -n, bn & -bn)
            constants = (
                bm,
                bn,
                bk,
                config.schedule,
                config.right_cache_modifier,
                config.pad,
                wm,
                wn,
                group,
                config.stages,
                guard,
                direct,
                rotate,
                k // bk if rotate else 0,
                gn,
                a_cache,
                c_cache,
                2 + int(getattr(config, "fast_cap", False))
                if getattr(config, "softcap_30", False)
                else int(out.dtype == torch.float32),
            )
            execute(
                _launch_projection,
                tensors,
                constants,
                stream,
                align_n,
                bk,
                config=config if tensors[2] is out else None,
                specialize=specialize,
            )
    return out
