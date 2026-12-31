"""Preserve wvSplitK's BF16 dot2 sequence inside the two shared-expert grids.

Each lane consumes eight consecutive BF16 values for K below 1024 on the
8060S, and sixteen for the larger K. Both discrete targets use eight. The final reduction
uses the same four DPP shifts and cross-half shuffle as the HIP caller.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
import torch
from lab1100.rdna_linear.dot import _dot2
from lab1100.rdna_linear.row_dot import _dpp

from hc_gated.wmma import _sigmoid


@dataclass(frozen=True)
class Ordered:
    rows: int = 1
    columns: int = 1
    waves: int = 2
    cache: int = 6
    preload: int = 0
    store: int = 0
    first: int = 0
    sigmoid: int = 0
    k_chunk: int = 8


def _last_lane(x):
    for ctrl in (0x118, 0x114, 0x112, 0x111):
        x = x + _dpp(x, ctrl)
    return x + fx.Float32(fx.gpu.shuffle_xor(x, 16, 32))


@flyc.jit
def _native_exp_neg(x):
    # Reproduce libdevice.exp(-gate) from the AMD Inductor kernel. Split
    # -log2(e) into two floats, range-reduce to the nearest integer, then
    # scale the hardware exponential. The correction changes a few BF16 ties.
    hi = fx.Float32(-1.4426950216293335)
    lo = fx.Float32(-1.925962855864327e-08)
    product = x * hi
    correction = fx.Float32(fx.math.fma(x, hi, -product))
    whole = fx.Float32(fx.math.roundeven(product))
    correction = fx.Float32(fx.math.fma(x, lo, correction))
    frac = fx.Float32(fx.math.fma(x, hi, -whole)) + correction
    exp = fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, frac.ir_value()))
    # Keep the float-to-int conversion defined even on the saturated tails.
    shift = fx.Float32(fx.arith.select(whole < fx.Float32(129), whole, fx.Float32(129)))
    shift = fx.Float32(
        fx.arith.select(shift > fx.Float32(-151), shift, fx.Float32(-151))
    )
    power = shift.to(fx.Int32)
    result = fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.ldexp.f32.i32",
            [exp.ir_value(), power.ir_value()],
            [],
            [],
        )
    )
    return result


@flyc.jit
def _act(x, MODE: fx.Constexpr):
    if fx.const_expr(MODE == 0):
        return _sigmoid(x)
    elif fx.const_expr(MODE == 3):
        return fx.Float32(1.0) / (fx.Float32(1.0) + _native_exp_neg(x))
    else:
        power = x * fx.Float32(-1.4426950408889634)
        z = fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, power.ir_value()))
        return fx.Float32(1.0) / (fx.Float32(1.0) + z)


@flyc.jit
def _silu(x, MODE: fx.Constexpr):
    # Native Inductor divides the gate before multiplying by the up value.
    if fx.const_expr(MODE == 3):
        return x / (fx.Float32(1.0) + _native_exp_neg(x))
    elif fx.const_expr(MODE == 2):
        power = x * fx.Float32(-1.4426950408889634)
        z = fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, power.ir_value()))
        return x / (fx.Float32(1.0) + z)
    else:
        return x * _act(x, MODE)


@flyc.jit
def _project(
    x: fx.Tensor,
    w: fx.Tensor,
    y: fx.Tensor,
    scale: fx.Tensor,
    row,
    col,
    KIND: fx.Constexpr,
    MID: fx.Constexpr,
    M: fx.Constexpr,
    COLS: fx.Constexpr,
    BC: fx.Constexpr,
    PREF: fx.Constexpr,
    STORE: fx.Constexpr,
    CHUNK: fx.Constexpr,
    SIG: fx.Constexpr,
    FUSED: fx.Constexpr,
):
    K = MID if KIND == 2 else 2048
    NSTEP = K // 256
    J = COLS * (2 if KIND == 0 else 1)
    DEPTH = NSTEP if PREF else 1
    lane = fx.thread_idx.x % 32
    xv = fx.flat_divide(fx.rocdl.make_buffer_tensor(x, max_size=False), (1, 8))
    wv = fx.flat_divide(fx.rocdl.make_buffer_tensor(w, max_size=False), (1, 8))
    yv = fx.flat_divide(fx.rocdl.make_buffer_tensor(y, max_size=False), (1, 1))
    lhs = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    rhs = fx.make_copy_atom(fx.rocdl.BufferCopy128b(BC), fx.BFloat16)
    half = fx.make_copy_atom(fx.rocdl.BufferCopy16b(STORE), fx.BFloat16)
    ax = fx.make_rmem_tensor(8, fx.BFloat16)
    bx = fx.make_rmem_tensor(8, fx.BFloat16)
    buf = fx.make_rmem_tensor(4 * J * DEPTH, fx.Uint32)
    acc = fx.make_rmem_tensor(M * J, fx.Float32)
    acc.fill(0)
    gate = fx.make_rmem_tensor(M, fx.BFloat16)
    single = fx.make_rmem_tensor(1, fx.BFloat16)

    def offset(step):
        # Match the 16-BF16 lane layout in gfx1151's larger wvSplitK.
        if fx.const_expr(CHUNK == 16):
            return (step // 2) * 64 + lane * 2 + step % 2
        else:
            return step * 32 + lane

    def load_w(step, slot):
        for j in fx.range_constexpr(J):
            idx = col + j % COLS + (j // COLS) * MID
            fx.copy(rhs, fx.slice(wv, (0, None, idx, offset(step))), bx)
            words = bx.load().bitcast(fx.Uint32)
            for p in fx.range_constexpr(4):
                buf[4 * (slot * J + j) + p] = words[p]

    if fx.const_expr(PREF):
        for step in fx.range_constexpr(NSTEP):
            load_w(step, step)
        fx.rocdl.sched_barrier(0)
    if fx.const_expr(KIND == 2):
        sv = fx.flat_divide(fx.rocdl.make_buffer_tensor(scale, max_size=False), (1, 1))
        scalar = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), fx.BFloat16)
        for i in fx.range_constexpr(M):
            fx.copy(scalar, fx.slice(sv, (0, None, row + i, 0)), single)
            gate[i] = single[0]

    for step in fx.range_constexpr(NSTEP):
        if fx.const_expr(not PREF):
            load_w(step, 0)
        slot = step if PREF else 0
        for i in fx.range_constexpr(M):
            fx.copy(lhs, fx.slice(xv, (0, None, row + i, offset(step))), ax)
            values = ax.load().bitcast(fx.Uint32)
            for j in fx.range_constexpr(J):
                q = i * J + j
                for p in fx.range_constexpr(4):
                    acc[q] = _dot2(values[p], buf[(slot * J + j) * 4 + p], acc[q])
    for q in fx.range_constexpr(M * J):
        acc[q] = _last_lane(acc[q])
    if lane == 31:
        for i in fx.range_constexpr(M):
            for j in fx.range_constexpr(COLS):
                v = acc[i * J + j].to(fx.BFloat16).to(fx.Float32)
                if fx.const_expr(KIND == 0):
                    u = acc[i * J + j + COLS].to(fx.BFloat16).to(fx.Float32)
                    act = _silu(v, SIG)
                    if fx.const_expr(not FUSED):
                        act = act.to(fx.BFloat16).to(fx.Float32)
                    single[0] = (act * u).to(fx.BFloat16)
                elif fx.const_expr(KIND == 1):
                    single[0] = _act(v, SIG).to(fx.BFloat16)
                else:
                    single[0] = (gate[i].to(fx.Float32) * v).to(fx.BFloat16)
                fx.copy(half, single, fx.slice(yv, (0, None, row + i, col + j)))


@flyc.kernel
def _shared_swiglu_ordered(
    x: fx.Tensor,
    w: fx.Tensor,
    g: fx.Tensor,
    h: fx.Tensor,
    s: fx.Tensor,
    P: fx.Constexpr,
    W: fx.Constexpr,
    FIRST: fx.Constexpr,
):
    MID, M, C, BC, PREF, STORE, CHUNK, SIG, FUSED = P
    wave = fx.thread_idx.x // 32
    groups = MID // (W * C) + 1
    gid = fx.block_idx.x
    row = gid // groups * M
    index = gid % groups
    if index == (0 if FIRST else groups - 1):
        if wave == 0:
            _project(
                x,
                g,
                s,
                s,
                row,
                index % 1,
                1,
                MID,
                M,
                1,
                BC,
                0,
                STORE,
                CHUNK,
                SIG,
                FUSED,
            )
    else:
        col = ((index - FIRST) * W + wave) * C
        _project(x, w, h, s, row, col, 0, *P)


@flyc.kernel
def _shared_down_ordered(
    h: fx.Tensor,
    d: fx.Tensor,
    s: fx.Tensor,
    y: fx.Tensor,
    P: fx.Constexpr,
    W: fx.Constexpr,
):
    groups = 2048 // (W * P[2])
    row = fx.block_idx.x // groups * P[1]
    col = (fx.block_idx.x % groups * W + fx.thread_idx.x // 32) * P[2]
    _project(h, d, y, s, row, col, 2, *P)


@flyc.jit
def _first(
    x: fx.Tensor,
    w: fx.Tensor,
    g: fx.Tensor,
    h: fx.Tensor,
    s: fx.Tensor,
    P: fx.Constexpr,
    W: fx.Constexpr,
    FIRST: fx.Constexpr,
    G: fx.Constexpr,
    stream: fx.Stream,
):
    _shared_swiglu_ordered(x, w, g, h, s, P, W, FIRST).launch(
        grid=(G, 1, 1), block=(W * 32, 1, 1), stream=stream
    )


@flyc.jit
def _last(
    h: fx.Tensor,
    d: fx.Tensor,
    s: fx.Tensor,
    y: fx.Tensor,
    P: fx.Constexpr,
    W: fx.Constexpr,
    G: fx.Constexpr,
    stream: fx.Stream,
):
    _shared_down_ordered(h, d, s, y, P, W).launch(
        grid=(G, 1, 1), block=(W * 32, 1, 1), stream=stream
    )


def parameters(m, up, c, mid, *, fused_activation=False):
    if (
        not 1 <= m <= 8
        or mid not in (256, 512)
        or c.rows not in range(1, 9)
        or m % c.rows
        or c.columns not in ((1, 2) if up else (1, 2, 4))
        or c.waves not in (1, 2, 4, 8)
        or c.cache not in range(7)
        or c.preload not in (0, 1)
        or c.store not in (0, 1, 3, 6)
        or c.first not in (0, 1)
        or c.k_chunk not in (8, 16)
        or (not up and c.k_chunk != 8)
        or c.sigmoid not in (0, 1, 2, 3)
        or (not up and (c.first or c.sigmoid or fused_activation))
    ):
        raise ValueError("Invalid ordered shared-expert plan")
    p = (
        mid,
        c.rows,
        c.columns,
        c.cache,
        c.preload,
        c.store,
        c.k_chunk,
        c.sigmoid,
        int(fused_activation),
    )
    blocks = (m // c.rows) * ((mid if up else 2048) // (c.columns * c.waves) + int(up))
    return (p, c.waves, *((c.first,) if up else ()), blocks)


def compile_tile(up, ts, params, stream):
    inputs = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in ts]
    return flyc.compile(
        _first if up else _last, *inputs, *params, stream, compile_only=True
    )


_COMPILED = {}


def checked(up, tensors, params):
    x = tensors[0]
    m = len(x)
    outputs = (
        (x.new_empty((m, params[0][0])), x.new_empty((m, 1)))
        if up
        else (x.new_empty((m, 2048)),)
    )
    ts = (*tensors, *outputs)
    key = (x.device, m, tensors[1].stride(0), up, params)
    stream = fx.Stream(torch.cuda.current_stream(x.device.index))
    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prewarm ordered shared expert before capture")
        fn = compile_tile(up, ts, params, stream)
        _COMPILED[key] = fn
    fn(*ts, *params, stream)
    return outputs if up else outputs[0]
