"""Cooperatively stage activations. Each wave privately prefetches full WMMA B fragments."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from .execute import execute, projection_shape, slabs
from .projection import _shared_layout


@dataclass(frozen=True)
class StageA:
    tile_m: int = 64
    tile_n: int = 64
    stage_k: int = 64
    waves: int = 4
    rotate: int = 1
    schedule: int = 0
    cache: int = 0
    stages: int = 2
    store_cache: int = 3


@flyc.jit
def _stage_a_at(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    W: fx.Constexpr,
    H: fx.Constexpr,
    CC: fx.Constexpr,
    S: fx.Constexpr,
    R: fx.Constexpr,
    STEPS: fx.Constexpr,
    BUF: fx.Constexpr,
    GUARD_N: fx.Constexpr,
    gid,
    workspace=None,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.get_scalar(b.shape[0])
    k = fx.get_scalar(a.shape[1])
    lane = fx.thread_idx.x
    row = gid % fx.ceildiv(m, BM)
    col = gid // fx.ceildiv(m, BM)
    av = fx.rocdl.make_buffer_tensor(a, max_size=False)
    bv = fx.rocdl.make_buffer_tensor(b, max_size=False)
    cv = fx.rocdl.make_buffer_tensor(c, max_size=False)
    at = fx.flat_divide(av, (BM, BK))
    bt = fx.flat_divide(bv, (BN, BK))
    ct = fx.flat_divide(cv, (BM, BN))
    result = fx.slice(ct, (None, None, row, col))

    @fx.struct
    class Shared:
        a: fx.Array[fx.BFloat16, BUF * BM * BK, 16]

    if fx.const_expr(workspace is None):
        shared = fx.SharedAllocator().allocate(Shared).peek()
    else:
        shared = workspace.peek()
    asi = shared.a.view(_shared_layout(BM, BK, BK, -1, BUF))
    as0 = fx.slice(asi, (0, None, None))
    as1 = fx.slice(asi, (BUF - 1, None, None))
    ta0 = fx.flat_divide(as0, (BM, 16))
    ta1 = fx.flat_divide(as1, (BM, 16))
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        if fx.const_expr(W > 1):
            fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    mma_atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, W, 1), (1, 1, 0)))
    thread = mma.thr_slice(lane)
    acc = thread.make_fragment_C(result)
    acc.fill(0)
    left = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    right = fx.make_copy_atom(fx.rocdl.BufferCopy128b(H), fx.BFloat16)
    lds_op = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    tl = fx.make_ordered_layout((32 * W // (BK // 8), BK // 8), (1, 0))
    vl = fx.make_ordered_layout((1, 8), (1, 0))
    tile, tv = fx.make_layout_tv(tl, vl)
    al = fx.make_tiled_copy(left, tv, tile).get_slice(lane)
    aw = fx.make_tiled_copy(lds_op, tv, tile).get_slice(lane)
    ar = fx.make_tiled_copy_A(lds_op, mma).get_slice(lane)
    bl = fx.make_tiled_copy_B(right, mma).get_slice(lane)
    write0 = aw.partition_D(as0)
    write1 = aw.partition_D(as1)
    areg = thread.make_fragment_A(fx.slice(ta0, (None, None, 0, 0)))
    adst = ar.retile(areg)
    ar0 = fx.make_fragment_like(write0)
    ar1 = fx.make_fragment_like(write1)
    br0 = thread.make_fragment_B(fx.slice(bt, (None, None, col, 0)))
    br1 = fx.make_fragment_like(br0)

    def fetch(step, af, bf):
        if fx.const_expr(R):
            i = (step + gid * R) % STEPS
        else:
            i = step
        aa = fx.slice(at, (None, None, row, i))
        bb = fx.slice(bt, (None, None, col, i))
        fx.copy(right, bl.partition_S(bb), bl.retile(bf))
        fx.copy(left, al.partition_S(aa), al.retile(af))

    def compute(aa, bf):
        # The physical B fragment has 8 values per lane on gfx12 and 16 on gfx11.
        values = fx.size(bf.shape[0]).to_py_value()
        b16 = fx.flat_divide(bf, (values, BN // (16 * W), 1))
        for i in fx.range_constexpr(BK // 16):
            ai = fx.slice(aa, (None, None, 0, i))
            bi = fx.slice(b16, (None, None, None, 0, 0, i))
            fx.copy(lds_op, ar.partition_S(ai), adst)
            fx.gemm(mma_atom, acc, areg, bi, acc)
            if fx.const_expr(S == 2 and i % 2 == 1):
                fx.rocdl.sched_barrier(0)

    def publish(dst, af):
        if fx.const_expr(BUF == 1):
            sync()
        fx.copy(lds_op, af, dst)
        sync()

    fetch(0, ar0, br0)
    fx.copy(lds_op, ar0, write0)
    sync()
    for step in range(k // (2 * BK) - 1):
        fetch(2 * step + 1, ar1, br1)
        if fx.const_expr(S == 1):
            fx.rocdl.sched_barrier(0)
        compute(ta0, br0)
        publish(write1, ar1)
        fetch(2 * step + 2, ar0, br0)
        if fx.const_expr(S == 1):
            fx.rocdl.sched_barrier(0)
        compute(ta1, br1)
        publish(write0, ar0)
    fetch(k // BK - 1, ar1, br1)
    compute(ta0, br0)
    publish(write1, ar1)
    compute(ta1, br1)

    out = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
    for slot in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
        out[slot] = acc[slot].to(fx.BFloat16)
    # N can end halfway through the last tile on a TP2 shard.
    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(CC), fx.BFloat16)
    c_global_copy = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    src = c_global_copy.retile(out)
    dst = c_global_copy.partition_D(result)
    if fx.const_expr(GUARD_N):
        indices = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, n))
        )
        tiles = fx.flat_divide(indices, (BM, BN))
        coords = c_global_copy.partition_D(fx.slice(tiles, (None, None, row, col)))
        if col < n // BN:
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
def _stage_a(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    W: fx.Constexpr,
    H: fx.Constexpr,
    CC: fx.Constexpr,
    S: fx.Constexpr,
    R: fx.Constexpr,
    STEPS: fx.Constexpr,
    BUF: fx.Constexpr,
    GUARD_N: fx.Constexpr,
):
    _stage_a_at(
        a, b, c, BM, BN, BK, W, H, CC, S, R, STEPS, BUF, GUARD_N, fx.block_idx.x
    )


@flyc.jit
def _launch_stage_a(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    W: fx.Constexpr,
    H: fx.Constexpr,
    CC: fx.Constexpr,
    S: fx.Constexpr,
    R: fx.Constexpr,
    STEPS: fx.Constexpr,
    BUF: fx.Constexpr,
    GUARD_N: fx.Constexpr,
    stream: fx.Stream,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.get_scalar(b.shape[0])
    _stage_a(a, b, c, BM, BN, BK, W, H, CC, S, R, STEPS, BUF, GUARD_N).launch(
        grid=(fx.ceildiv(m, BM) * fx.ceildiv(n, BN), 1, 1),
        block=(32 * W, 1, 1),
        stream=stream,
    )


def matmul_stage_a(a, b, config: StageA):
    m, n, k = projection_shape(a, b)
    bm, bn, bk, w = config.tile_m, config.tile_n, config.stage_k, config.waves
    if (
        bm not in (16, 32, 48, 64, 128)
        or bn not in (16, 32, 64, 128, 256)
        or bk not in (32, 64, 128, 256)
        or w not in (1, 2, 4, 8)
        or bn % (w * 16)
        or n % 8
        or k % (2 * bk)
        or (32 * w) % (bk // 8)
        or bm % (32 * w // (bk // 8))
        or config.rotate not in range(5)
        or config.schedule not in (0, 1, 2)
        or config.stages not in (1, 2)
        or config.cache not in range(7)
        or config.store_cache not in range(7)
        or 2 * bm * bk * config.stages > 65536
    ):
        raise ValueError("Unsupported activation staging geometry")
    out = a.new_empty((m, n))
    constants = (
        bm,
        bn,
        bk,
        w,
        config.cache,
        config.store_cache,
        config.schedule,
        config.rotate,
        k // bk if config.rotate else 0,
        config.stages,
        int(n % bn != 0),
    )
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for ts in slabs(a, b, out, bm, bn):
            execute(
                _launch_stage_a,
                ts,
                constants,
                stream,
                min(bn, n & -n),
                bk,
                config=config if ts[2] is out else None,
            )
    return out
