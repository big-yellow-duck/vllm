"""A stays in registers. Each wave cooperatively streams checkpoint tiles through LDS."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from .execute import execute, projection_shape, slabs
from .projection import _shared_layout


@dataclass(frozen=True)
class StreamB:
    group_tile_m: int = 16
    group_tile_n: int = 32
    waves_n: int = 2
    stage_k: int = 128
    pad: int = -1
    cache: int = 1
    schedule: int = 0
    stages: int = 1


@flyc.kernel
def _stream_b(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    WN: fx.Constexpr,
    BK: fx.Constexpr,
    PAD: fx.Constexpr,
    CACHE: fx.Constexpr,
    ORDER: fx.Constexpr,
    STAGES: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    k = fx.get_scalar(a.shape[1])
    lane = fx.thread_idx.x
    row = fx.block_idx.x % fx.ceildiv(m, BM)
    col = fx.block_idx.x // fx.ceildiv(m, BM)
    av = fx.rocdl.make_buffer_tensor(a, max_size=False)
    bv = fx.rocdl.make_buffer_tensor(b, max_size=False)
    cv = fx.rocdl.make_buffer_tensor(c, max_size=False)
    at = fx.flat_divide(av, (BM, 16))
    bt = fx.flat_divide(bv, (BN, BK))
    ct = fx.flat_divide(cv, (BM, BN))
    result = fx.slice(ct, (None, None, row, col))
    PITCH = BK + max(0, PAD)

    @fx.struct
    class Shared:
        b: fx.Array[fx.BFloat16, STAGES * BN * PITCH, 16]

    lds = fx.SharedAllocator().allocate(Shared).peek()
    shared = lds.b.view(_shared_layout(BN, BK, PITCH, PAD, STAGES))
    stage0 = fx.slice(shared, (0, None, None))
    lds_spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

    tl = fx.make_ordered_layout((32 * WN // (BK // 8), BK // 8), (1, 0))
    vl = fx.make_ordered_layout((1, 8), (1, 0))
    tile, tv = fx.make_layout_tv(tl, vl)

    def plan(atom):
        return fx.make_tiled_copy(atom, tv, tile).get_slice(lane)

    lds_op = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    a_load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    b_load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    cp = plan(b_load)
    write0 = plan(lds_op).partition_D(stage0)
    staging = fx.make_fragment_like(write0)
    dest = cp.retile(staging)

    def prefetch(step):
        src = fx.slice(bt, (None, None, col, step))
        fx.copy(b_load, cp.partition_S(src), dest)

    def publish(dst):
        fx.copy(lds_op, staging, dst)
        if fx.const_expr(WN > 1):
            sync()

    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, WN, 1), (1, 1, 0)))
    thread = mma.thr_slice(lane)
    acc = thread.make_fragment_C(result)
    acc.fill(0)
    bt0 = fx.flat_divide(stage0, (BN, 16))
    areg = thread.make_fragment_A(fx.slice(at, (None, None, row, 0)))
    breg = thread.make_fragment_B(fx.slice(bt0, (None, None, 0, 0)))
    aplan = fx.make_tiled_copy_A(a_load, mma).get_slice(lane)
    bplan = fx.make_tiled_copy_B(lds_op, mma).get_slice(lane)
    adst = aplan.retile(areg)
    bdst = bplan.retile(breg)

    def compute(step, tiles):
        for i in fx.range_constexpr(BK // 16):
            ai = fx.slice(at, (None, None, row, step * (BK // 16) + i))
            bi = fx.slice(tiles, (None, None, 0, i))
            fx.copy(a_load, aplan.partition_S(ai), adst)
            fx.copy(lds_op, bplan.partition_S(bi), bdst)
            fx.gemm(atom, acc, areg, breg, acc)
            if fx.const_expr(ORDER > 0):  # noqa: SIM102 - nested compile-time FlyDSL conditions
                if fx.const_expr((i + 1) % max(1, ORDER) == 0):
                    fx.rocdl.sched_barrier(0)

    prefetch(0)
    publish(write0)
    if fx.const_expr(STAGES == 1):
        for step in range(k // BK - 1):
            prefetch(step + 1)
            compute(step, bt0)
            if fx.const_expr(WN > 1):
                sync()
            publish(write0)
        compute(k // BK - 1, bt0)
    else:
        stage1 = fx.slice(shared, (1, None, None))
        write1 = plan(lds_op).partition_D(stage1)
        bt1 = fx.flat_divide(stage1, (BN, 16))
        for step in range(k // (2 * BK) - 1):
            prefetch(step * 2 + 1)
            compute(step * 2, bt0)
            publish(write1)
            prefetch(step * 2 + 2)
            compute(step * 2 + 1, bt1)
            publish(write0)
        prefetch(k // BK - 1)
        compute(k // BK - 2, bt0)
        publish(write1)
        compute(k // BK - 1, bt1)
    out = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
    for slot in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
        out[slot] = acc[slot].to(fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(3), fx.BFloat16)
    cplan = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    fx.copy(store, cplan.retile(out), cplan.partition_D(result))


@flyc.jit
def _launch_stream_b(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    WN: fx.Constexpr,
    BK: fx.Constexpr,
    PAD: fx.Constexpr,
    CACHE: fx.Constexpr,
    ORDER: fx.Constexpr,
    STAGES: fx.Constexpr,
    stream: fx.Stream,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.get_scalar(b.shape[0])
    _stream_b(a, b, c, BM, BN, WN, BK, PAD, CACHE, ORDER, STAGES).launch(
        grid=(fx.ceildiv(m, BM) * (n // BN), 1, 1), block=(32 * WN, 1, 1), stream=stream
    )


def matmul_stream_b(a, b, config: StreamB):
    m, n, k = projection_shape(a, b)
    bm, bn, wn, bk = (
        config.group_tile_m,
        config.group_tile_n,
        config.waves_n,
        config.stage_k,
    )
    if (
        bm not in (16, 32, 64)
        or bn not in (16, 32, 64)
        or wn not in (1, 2, 4)
        or bk not in (32, 64, 128, 256, 512)
    ):
        raise ValueError("Unsupported tile")
    if (
        config.stages not in (1, 2)
        or config.cache not in range(7)
        or config.pad not in (-1, 0, 8)
        or config.schedule not in (0, 2, 4)
    ):
        raise ValueError("Unsupported staging or cache")
    if (
        32 * wn % (bk // 8)
        or bn % (16 * wn)
        or bn % (32 * wn // (bk // 8))
        or n % bn
        or k % (bk * config.stages)
        or 2 * bn * (bk + max(0, config.pad)) * config.stages > 65536
    ):
        raise ValueError("Use complete N and K tiles fitting in shared memory")
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    args = (bm, bn, wn, bk, config.pad, config.cache, config.schedule, config.stages)
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for tensors in slabs(a, b, out, bm, bn):
            execute(
                _launch_stream_b,
                tensors,
                args,
                stream,
                bn,
                bk,
                config=config if tensors[2] is out else None,
            )
    return out
