"""BF16 WMMA for the two shared expert projections at larger batch sizes.

The A fragment is reused for both SwiGLU products. Each K wave accumulates
in FP32. When a tile spans multiple waves they divide up the final 16x16
fragments before rounding, applying the activation and storing via tiled C.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from hc_gated.wmma import _sigmoid

from .kernels import _tile


@dataclass(frozen=True)
class Matrix:
    bm: int = 16
    bn: int = 16
    waves_k: int = 4
    unroll: int = 4
    contiguous: int = 0
    cache: int = 0
    cache_a: int = 0
    store: int = 3
    transposed: int = 0
    rotate: int = 0
    gate_rows: int = 1
    order: int = 0


@flyc.jit
def _epilogue(
    acc,
    value,
    dst,
    scale,
    mma,
    lane,
    row,
    UP: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    CC: fx.Constexpr,
    FUSED: fx.Constexpr,
):
    out = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
    if fx.const_expr(not UP):
        # C ownership differs across gfx11 and gfx12. Represent the scalar
        # gate as a broadcast column instead of hardcoding lane groupings.
        gate = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(scale, max_size=False), (BM, 1)
        )
        col = fx.slice(gate, (None, None, row, 0))
        view = fx.make_view(fx.get_iter(col), fx.make_layout((BM, BN), (1, 0)))
        load = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), fx.BFloat16)
        src = fx.make_tiled_copy_C(load, mma).get_slice(lane)
        fx.copy(load, src.partition_S(view), src.retile(out))
    for i in fx.range_constexpr(BM * BN // 32):
        y = acc[i].to(fx.BFloat16).to(fx.Float32)
        if fx.const_expr(UP):
            act = y * _sigmoid(y)
            if fx.const_expr(not FUSED):
                act = act.to(fx.BFloat16).to(fx.Float32)
            out[i] = (act * value[i].to(fx.BFloat16).to(fx.Float32)).to(fx.BFloat16)
        else:
            out[i] = (y * out[i].to(fx.Float32)).to(fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(CC), fx.BFloat16)
    cp = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    fx.copy(store, cp.retile(out), cp.partition_D(dst))


@flyc.jit
def _product(
    x: fx.Tensor,
    w: fx.Tensor,
    y: fx.Tensor,
    scale: fx.Tensor,
    workspace,
    gid,
    UP: fx.Constexpr,
    MID: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    WK: fx.Constexpr,
    STEP: fx.Constexpr,
    CONT: fx.Constexpr,
    BC: fx.Constexpr,
    AC: fx.Constexpr,
    CC: fx.Constexpr,
    TRANS: fx.Constexpr,
    ROT: fx.Constexpr,
    ORDER: fx.Constexpr,
    FUSED: fx.Constexpr,
):
    K = 2048 if UP else MID
    N = MID if UP else 2048
    J = 2 if UP else 1
    TM = BM // 16
    TN = BN // 16
    TILES = TM * TN
    lane = fx.thread_idx.x % 32
    wave = fx.thread_idx.x // 32
    if fx.const_expr(TRANS):
        count = fx.ceildiv(fx.get_scalar(x.shape[0]), BM)
        row = gid % count
        col = gid // count
    else:
        row = gid // (N // BN)
        col = gid % (N // BN)
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(x, max_size=False), (BM, 16))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(w, max_size=False), (BN, 16))
    yc = fx.rocdl.make_buffer_tensor(y, max_size=False)
    cv = fx.flat_divide(yc, (BM, BN))
    dst = fx.slice(cv, (None, None, row, col))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 0, 0)))
    thr = mma.thr_slice(lane)
    left = fx.make_copy_atom(fx.rocdl.BufferCopy128b(AC), fx.BFloat16)
    right = fx.make_copy_atom(fx.rocdl.BufferCopy128b(BC), fx.BFloat16)
    ac = fx.make_tiled_copy_A(left, mma).get_slice(lane)
    bc = fx.make_tiled_copy_B(right, mma).get_slice(lane)
    fa = thr.make_fragment_A(fx.slice(av, (None, None, row, 0)))
    fb = thr.make_fragment_B(fx.slice(bv, (None, None, col, 0)))
    fc = thr.make_fragment_B(fx.slice(bv, (None, None, col, 0)))
    ad = ac.retile(fa)
    bd = bc.retile(fb)
    cd = bc.retile(fc)
    a0 = thr.make_fragment_C(dst)
    a1 = thr.make_fragment_C(dst)
    a0.fill(0)
    a1.fill(0)
    STAGES = K // (16 * STEP * WK)

    def compute_stage(s):
        if fx.const_expr(ROT):
            block = (s + gid * ROT) % STAGES
        else:
            block = s
        for u in fx.range_constexpr(STEP):
            if fx.const_expr(CONT):
                k = (block * WK + wave) * STEP + u
            else:
                k = (block * STEP + u) * WK + wave
            fx.copy(right, bc.partition_S(fx.slice(bv, (None, None, col, k))), bd)
            if fx.const_expr(UP and ORDER != 1):
                fx.copy(
                    right,
                    bc.partition_S(fx.slice(bv, (None, None, col + N // BN, k))),
                    cd,
                )
            fx.copy(left, ac.partition_S(fx.slice(av, (None, None, row, k))), ad)
            fx.gemm(atom, a0, fa, fb, a0)
            if fx.const_expr(UP):
                if fx.const_expr(ORDER == 1):
                    fx.copy(
                        right,
                        bc.partition_S(fx.slice(bv, (None, None, col + N // BN, k))),
                        cd,
                    )
                fx.gemm(atom, a1, fa, fc, a1)
            if fx.const_expr(ORDER == 2 and u + 1 < STEP):
                fx.rocdl.sched_barrier(0)

    for s in range(STAGES):
        compute_stage(s)
    if fx.const_expr(WK == 1):
        _epilogue(a0, a1, dst, scale, mma, lane, row, UP, BM, BN, CC, FUSED)
    else:
        # Each wave publishes one quartet per lane at a time. Using the
        # MMA fragment indices retains the hardware-defined element order.
        scratch = workspace.partial.view(
            fx.make_layout(
                (4, 32, 2 * TILES, WK, J), (1, 4, 128, BM * BN, WK * BM * BN)
            )
        )
        vec = fx.make_rmem_tensor(4, fx.Float32)
        move = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        for j in fx.range_constexpr(TN):
            for i in fx.range_constexpr(TM):
                for h in fx.range_constexpr(2):
                    off = 2 * (j * TM + i) + h
                    for p in fx.range_constexpr(4):
                        vec[p] = a0[(4 * h + p, i, j)]
                    fx.copy(move, vec, fx.slice(scratch, (None, lane, off, wave, 0)))
                    if fx.const_expr(UP):
                        for p in fx.range_constexpr(4):
                            vec[p] = a1[(4 * h + p, i, j)]
                        fx.copy(
                            move, vec, fx.slice(scratch, (None, lane, off, wave, 1))
                        )
        scope = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=scope, scope=gpu.BarrierScope.Workgroup)
        mini = fx.flat_divide(yc, (16, 16))

        def finish():
            for t in fx.range_constexpr(max(1, TILES // WK)):
                tile = wave + t * WK
                r = row * TM + tile % TM
                c = col * TN + tile // TM
                dest = fx.slice(mini, (None, None, r, c))
                v = thr.make_fragment_C(dest)
                z = thr.make_fragment_C(dest)
                v.fill(0)
                z.fill(0)
                for wv in fx.range_constexpr(WK):
                    for h in fx.range_constexpr(2):
                        off = 2 * tile + h
                        fx.copy(move, fx.slice(scratch, (None, lane, off, wv, 0)), vec)
                        for p in fx.range_constexpr(4):
                            v[4 * h + p] = v[4 * h + p] + vec[p]
                        if fx.const_expr(UP):
                            fx.copy(
                                move, fx.slice(scratch, (None, lane, off, wv, 1)), vec
                            )
                            for p in fx.range_constexpr(4):
                                z[4 * h + p] = z[4 * h + p] + vec[p]
                _epilogue(v, z, dest, scale, mma, lane, r, UP, 16, 16, CC, FUSED)

        if fx.const_expr(TILES >= WK):
            finish()
        else:
            if wave < TILES:
                finish()


@flyc.kernel
def _shared_swiglu_wmma(
    x: fx.Tensor,
    w: fx.Tensor,
    g: fx.Tensor,
    h: fx.Tensor,
    s: fx.Tensor,
    P: fx.Constexpr,
    SPACE: fx.Constexpr,
    GATES: fx.Constexpr,
    SG: fx.Constexpr,
):
    @fx.struct
    class Shared:
        partial: fx.Array[fx.Float32, SPACE, 16]

    workspace = fx.SharedAllocator().allocate(Shared).peek()
    gid = fx.block_idx.x
    if gid < GATES:
        _tile(x, g, s, s, 1, SG, P[4], 2, 0, 1, 0, 0, P[1], 0, gid % 1, gid, workspace)
    else:
        _product(x, w, h, s, workspace, gid - GATES, *P)


@flyc.kernel
def _shared_down_wmma(
    h: fx.Tensor,
    d: fx.Tensor,
    s: fx.Tensor,
    y: fx.Tensor,
    P: fx.Constexpr,
    SPACE: fx.Constexpr,
):
    @fx.struct
    class Shared:
        partial: fx.Array[fx.Float32, SPACE, 16]

    workspace = fx.SharedAllocator().allocate(Shared).peek()
    _product(h, d, y, s, workspace, fx.block_idx.x, *P)


@flyc.jit
def _gate_up(
    x: fx.Tensor,
    w: fx.Tensor,
    g: fx.Tensor,
    h: fx.Tensor,
    s: fx.Tensor,
    P: fx.Constexpr,
    SPACE: fx.Constexpr,
    GATES: fx.Constexpr,
    SG: fx.Constexpr,
    BLOCKS: fx.Constexpr,
    THREADS: fx.Constexpr,
    stream: fx.Stream,
):
    _shared_swiglu_wmma(x, w, g, h, s, P, SPACE, GATES, SG).launch(
        grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


@flyc.jit
def _down(
    h: fx.Tensor,
    d: fx.Tensor,
    s: fx.Tensor,
    y: fx.Tensor,
    P: fx.Constexpr,
    SPACE: fx.Constexpr,
    BLOCKS: fx.Constexpr,
    THREADS: fx.Constexpr,
    stream: fx.Stream,
):
    _shared_down_wmma(h, d, s, y, P, SPACE).launch(
        grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


def parameters(m, up, c, mid, *, fused_activation=False):
    k, n = (2048, mid) if up else (mid, 2048)
    if (
        mid not in (256, 512)
        or not 8 <= m <= 8192
        or c.bm not in (16, 32, 64)
        or c.bn not in (16, 32, 64)
        or c.bm * c.bn * (2 if up else 1) > 4096
        or c.waves_k not in (1, 2, 4, 8)
        or c.unroll not in (1, 2, 4, 8)
        or k % (16 * c.unroll * c.waves_k)
        or c.contiguous not in (0, 1)
        or c.transposed not in (0, 1)
        or c.cache not in range(7)
        or c.cache_a not in range(7)
        or c.store not in (0, 1, 3, 6)
        or c.rotate not in range(9)
        or c.gate_rows not in (1, 2, 4, 8)
        or m % c.gate_rows
        or c.order not in (0, 1, 2)
        or (not up and (c.gate_rows != 1 or c.order == 1 or fused_activation))
    ):
        raise ValueError("Invalid shared WMMA plan")
    space = c.bm * c.bn * c.waves_k * (2 if up else 1) if c.waves_k > 1 else 4
    if space > 16384:
        raise ValueError("Shared memory exceeds 64 KiB")
    p = (
        int(up),
        mid,
        c.bm,
        c.bn,
        c.waves_k,
        c.unroll,
        c.contiguous,
        c.cache,
        c.cache_a,
        c.store,
        c.transposed,
        c.rotate,
        c.order,
        int(fused_activation),
    )
    gates = m // c.gate_rows if up else 0
    blocks = ((m + c.bm - 1) // c.bm) * (n // c.bn) + gates
    return (p, space, *((gates, c.gate_rows) if up else ()), blocks, 32 * c.waves_k)


def compile_tile(up, ts, params, stream):
    inputs = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in ts]
    return flyc.compile(
        _gate_up if up else _down, *inputs, *params, stream, compile_only=True
    )


_COMPILED = {}


def checked(up, tensors, params):
    x = tensors[0]
    m = len(x)
    outputs = (
        (x.new_empty((m, params[0][1])), x.new_empty((m, 1)))
        if up
        else (x.new_empty((m, 2048)),)
    )
    ts = (*tensors, *outputs)
    key = (x.device, m, tensors[1].stride(0), up, params)
    stream = fx.Stream(torch.cuda.current_stream(x.device.index))
    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prewarm shared expert WMMA before graph capture")
        fn = compile_tile(up, ts, params, stream)
        _COMPILED[key] = fn
    fn(*ts, *params, stream)
    return outputs if up else outputs[0]
