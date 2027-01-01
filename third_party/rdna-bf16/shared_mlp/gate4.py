"""One workgroup for the scalar gate and paired K16 projections for the hidden state.

Specialized for one gfx1151 WMMA row tile. Each wave owns a full 16x16 tile
and accumulates in native K order. The gate grid uses four independent GSU
slices. Only the scalar reduction and paired waves cross LDS.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from .ordered import _act, _silu


@dataclass(frozen=True)
class Schedule:
    unroll: int = 4
    cache: int = 0
    pair: int = 1
    barrier: int = 0
    store: int = 3
    first: int = 1
    scalar_unroll: int = 2


@flyc.jit
def _barrier():
    scope = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    fx.barrier(address_spaces=scope, scope=gpu.BarrierScope.Workgroup)


@flyc.jit
def _scalar(
    x: fx.Tensor,
    g: fx.Tensor,
    s: fx.Tensor,
    work,
    ROWS: fx.Constexpr,
    STEP: fx.Constexpr,
):
    tid = fx.thread_idx.x
    wave = tid // 32
    lane = tid % 32
    a = fx.flat_divide(fx.rocdl.make_buffer_tensor(x, max_size=False), (16, 16))
    b0 = fx.rocdl.make_buffer_tensor(g, max_size=False)
    b = fx.flat_divide(
        fx.make_view(fx.get_iter(b0), fx.make_layout((16, 2048), (0, 1))), (16, 16)
    )
    y = fx.flat_divide(fx.rocdl.make_buffer_tensor(s, max_size=False), (1, 1))
    scratch = work.partial.view(fx.make_layout((16, 16, 4), (16, 1, 256)))
    dst = fx.slice(scratch, (None, None, wave))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 0, 0)))
    thr = mma.thr_slice(lane)
    load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    ac = fx.make_tiled_copy_A(load, mma).get_slice(lane)
    bc = fx.make_tiled_copy_B(load, mma).get_slice(lane)
    left = thr.make_fragment_A(fx.slice(a, (None, None, 0, 0)))
    right = thr.make_fragment_B(fx.slice(b, (None, None, 0, 0)))
    ad = ac.retile(left)
    bd = bc.retile(right)
    acc = thr.make_fragment_C(dst)
    acc.fill(0)

    def kstage(j):
        for u in fx.range_constexpr(STEP):
            step = j * STEP + u
            # Four GSU slices, each holding a pair of consecutive K16s.
            pos = (step // 2 * 4 + wave) * 2 + step % 2
            fx.copy(load, ac.partition_S(fx.slice(a, (None, None, 0, pos))), ad)
            fx.copy(load, bc.partition_S(fx.slice(b, (None, None, 0, pos))), bd)
            fx.gemm(atom, acc, left, right, acc)

    for j in range(32 // STEP):
        kstage(j)
    move = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    cp = fx.make_tiled_copy_C(move, mma).get_slice(lane)
    fx.copy(move, cp.retile(acc), cp.partition_D(dst))
    _barrier()
    if tid < ROWS:
        p0 = scratch[(tid, 0, 0)]
        p1 = scratch[(tid, 0, 1)]
        p2 = scratch[(tid, 0, 2)]
        p3 = scratch[(tid, 0, 3)]
        # PostGSU4 adds the four FP32 partials in ascending order.
        v = ((p0 + p1) + p2) + p3
        scale = fx.make_rmem_tensor(1, fx.BFloat16)
        scale[0] = _act(v.to(fx.BFloat16).to(fx.Float32), 3).to(fx.BFloat16)
        store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), fx.BFloat16)
        fx.copy(store, scale, fx.slice(y, (0, None, tid, 0)))


@flyc.jit
def _hidden(
    x: fx.Tensor,
    w: fx.Tensor,
    h: fx.Tensor,
    work,
    gid,
    MID: fx.Constexpr,
    STEP: fx.Constexpr,
    BC: fx.Constexpr,
    PAIR: fx.Constexpr,
    BARRIER: fx.Constexpr,
    STORE: fx.Constexpr,
    FUSED: fx.Constexpr,
):
    lane = fx.thread_idx.x % 32
    wave = fx.thread_idx.x // 32
    if fx.const_expr(PAIR == 0):
        col = gid * 4 + wave
        wt = col
    elif fx.const_expr(PAIR == 1):
        col = gid * 2 + wave // 2
        wt = col + wave % 2 * (MID // 16)
    else:
        col = gid * 2 + wave % 2
        wt = col + wave // 2 * (MID // 16)
    a = fx.flat_divide(fx.rocdl.make_buffer_tensor(x, max_size=False), (16, 16))
    b = fx.flat_divide(fx.rocdl.make_buffer_tensor(w, max_size=False), (16, 16))
    c = fx.flat_divide(fx.rocdl.make_buffer_tensor(h, max_size=False), (16, 16))
    dst = fx.slice(c, (None, None, 0, col))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 0, 0)))
    thr = mma.thr_slice(lane)
    left = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    right = fx.make_copy_atom(fx.rocdl.BufferCopy128b(BC), fx.BFloat16)
    ac = fx.make_tiled_copy_A(left, mma).get_slice(lane)
    bc = fx.make_tiled_copy_B(right, mma).get_slice(lane)
    fa = thr.make_fragment_A(fx.slice(a, (None, None, 0, 0)))
    fb = thr.make_fragment_B(fx.slice(b, (None, None, wt, 0)))
    fc = thr.make_fragment_B(fx.slice(b, (None, None, wt, 0)))
    ad = ac.retile(fa)
    bd = bc.retile(fb)
    cd = bc.retile(fc)
    acc = thr.make_fragment_C(dst)
    value = thr.make_fragment_C(dst)
    acc.fill(0)
    value.fill(0)

    def kstage(j):
        for u in fx.range_constexpr(STEP):
            # The native K16 start advances by eight for every N16 tile.
            # Both halves have the same phase at either verified width.
            k = (wt * 8 + j * STEP + u) % 128
            fx.copy(right, bc.partition_S(fx.slice(b, (None, None, wt, k))), bd)
            if fx.const_expr(PAIR == 0):
                fx.copy(
                    right,
                    bc.partition_S(fx.slice(b, (None, None, wt + MID // 16, k))),
                    cd,
                )
            fx.copy(left, ac.partition_S(fx.slice(a, (None, None, 0, k))), ad)
            fx.gemm(atom, acc, fa, fb, acc)
            if fx.const_expr(PAIR == 0):
                fx.gemm(atom, value, fa, fc, value)
            if fx.const_expr(BARRIER and (u + 1) % BARRIER == 0 and u + 1 < STEP):
                fx.rocdl.sched_barrier(0)

    for j in range(128 // STEP):
        kstage(j)

    # Stage each complete WMMA fragment for its partner wave in the block.
    # The gate owner does the activation, round and multiply.
    def epilogue():
        result = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
        for i in fx.range_constexpr(8):
            z = acc[i].to(fx.BFloat16).to(fx.Float32)
            act = _silu(z, 3)
            if fx.const_expr(not FUSED):
                act = act.to(fx.BFloat16).to(fx.Float32)
            result[i] = (act * value[i].to(fx.BFloat16).to(fx.Float32)).to(fx.BFloat16)
        store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(STORE), fx.BFloat16)
        cp = fx.make_tiled_copy_C(store, mma).get_slice(lane)
        fx.copy(store, cp.retile(result), cp.partition_D(dst))

    if fx.const_expr(PAIR == 0):
        epilogue()
    else:
        scratch = work.partial.view(fx.make_layout((4, 32, 2, 2), (1, 4, 128, 256)))
        piece = fx.make_rmem_tensor(4, fx.Float32)
        move = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        partner = wave // 2 if PAIR == 1 else wave % 2
        owner = wave % 2 if PAIR == 1 else wave // 2
        if owner == 1:
            for j in fx.range_constexpr(2):
                for i in fx.range_constexpr(4):
                    piece[i] = acc[j * 4 + i]
                fx.copy(move, piece, fx.slice(scratch, (None, lane, j, partner)))
        _barrier()
        if owner == 0:
            for j in fx.range_constexpr(2):
                fx.copy(move, fx.slice(scratch, (None, lane, j, partner)), piece)
                for i in fx.range_constexpr(4):
                    value[j * 4 + i] = piece[i]
            epilogue()


@flyc.kernel
def _shared_gate4(
    x: fx.Tensor,
    w: fx.Tensor,
    g: fx.Tensor,
    h: fx.Tensor,
    s: fx.Tensor,
    P: fx.Constexpr,
    BLOCKS: fx.Constexpr,
):
    @fx.struct
    class Shared:
        partial: fx.Array[fx.Float32, 1024, 16]

    work = fx.SharedAllocator().allocate(Shared).peek()
    M, MID, STEP, BC, PAIR, BARRIER, STORE, FIRST, SU, FUSED = P
    gid = fx.block_idx.x
    if gid == (0 if FIRST else BLOCKS - 1):
        _scalar(x, g, s, work, M, SU)
    else:
        _hidden(x, w, h, work, gid - FIRST, MID, STEP, BC, PAIR, BARRIER, STORE, FUSED)


@flyc.jit
def _launch(
    x: fx.Tensor,
    w: fx.Tensor,
    g: fx.Tensor,
    h: fx.Tensor,
    s: fx.Tensor,
    P: fx.Constexpr,
    BLOCKS: fx.Constexpr,
    stream: fx.Stream,
):
    _shared_gate4(x, w, g, h, s, P, BLOCKS).launch(
        grid=(BLOCKS, 1, 1), block=(128, 1, 1), stream=stream
    )


def parameters(m, mid, c, *, fused_activation=False):
    if (
        m not in (6, 7, 8, 16)
        or mid not in (256, 512)
        or c.unroll not in (1, 2, 4, 8, 16)
        or c.cache not in (0, 1, 3, 6)
        or c.pair not in (0, 1, 2)
        or c.barrier not in (0, 1, 2, 4)
        or c.barrier >= c.unroll
        or c.store not in (0, 1, 3, 6)
        or c.first not in (0, 1)
        or c.scalar_unroll not in (1, 2, 4, 8)
    ):
        raise ValueError("Invalid native shared expert configuration")
    return (
        m,
        mid,
        c.unroll,
        c.cache,
        c.pair,
        c.barrier,
        c.store,
        c.first,
        c.scalar_unroll,
        int(fused_activation),
    ), mid // (32 if c.pair else 64) + 1


def down_parameters(m, mid, c):
    """One ascending K16 wave per output tile, including partial M tiles."""
    from . import wide

    if (
        m not in (6, 7, 8, 16)
        or c.waves_k != 1
        or c.bm != 16
        or c.rotate
        or c.contiguous
        or c.transposed
        or c.gate_rows != 1
    ):
        raise ValueError("Invalid shared expert down schedule")
    # Only the number of row tiles influences the launch geometry. The actual
    # tensor shapes supply the hardware bounds for partial tiles.
    return wide.parameters(c.bm, False, c, mid)


def compile_tile(tensors, params, stream):
    args = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    return flyc.compile(_launch, *args, *params, stream, compile_only=True)


_COMPILED = {}


def checked(tensors, params):
    x, w, g = tensors
    m, mid = params[0][:2]
    if (
        x.shape != (m, 2048)
        or w.shape != (2 * mid, 2048)
        or g.shape != (1, 2048)
        or x.stride() != (2048, 1)
        or w.stride() != (2112, 1)
        or g.stride() != (2112, 1)
        or any(
            t.device != x.device or t.dtype != torch.bfloat16 or t.data_ptr() % 16
            for t in tensors
        )
    ):
        raise ValueError("Unexpected native shared expert operands")
    h = x.new_empty((m, mid))
    s = x.new_empty((m, 1))
    key = (x.device, params)
    stream = fx.Stream(torch.cuda.current_stream(x.device.index))
    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prewarm the shared gate before capture")
        fn = compile_tile((x, w, g, h, s), params, stream)
        _COMPILED[key] = fn
    fn(x, w, g, h, s, *params, stream)
    return h, s
