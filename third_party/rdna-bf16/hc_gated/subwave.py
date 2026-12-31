"""Wave32 rank-256 HC projection with register exchange of SiLU values.

Each lane activates one aligned vector, then shares it with one or three
neighbor groups. For each weight fragment the lane's K position is XORed
by exactly the same mask. No LDS or cross-wave synchronization is needed.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from hc_gated.wmma import _sigmoid
from lab1100.rdna_linear.dot import _dot2
from lab1100.rdna_linear.execute import _arch
from lab1100.rdna_linear.row_dot import _dpp, _sum


@dataclass(frozen=True)
class SubwaveConfig:
    lanes: int = 16
    waves: int = 4
    prefetch: bool = True
    exchange: bool = True
    chains: int = 1
    cache: int = 0
    silu: bool = True


@flyc.kernel
def _hc_up_subwave(
    a: fx.Tensor,
    b: fx.Tensor,
    x: fx.Tensor,
    y: fx.Tensor,
    M: fx.Constexpr,
    L: fx.Constexpr,
    W: fx.Constexpr,
    P: fx.Constexpr,
    R: fx.Constexpr,
    D: fx.Constexpr,
    B: fx.Constexpr,
    SILU: fx.Constexpr,
):
    FRAGS = 32 // L
    col = fx.block_idx.x * (W * FRAGS) + fx.thread_idx.x // L
    lane = fx.thread_idx.x % 32
    part = fx.thread_idx.x % L
    va = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (1, 8))
    vb = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (1, 8))
    vx = fx.flat_divide(fx.rocdl.make_buffer_tensor(x, max_size=False), (1, 1))
    vy = fx.flat_divide(fx.rocdl.make_buffer_tensor(y, max_size=False), (1, 1))
    get_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    get_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(B), fx.BFloat16)
    get_x = fx.make_copy_atom(fx.rocdl.BufferCopy(16, 0), fx.BFloat16)
    put_y = fx.make_copy_atom(fx.rocdl.BufferCopy(16, 3), fx.BFloat16)
    fa = fx.make_rmem_tensor(8, fx.BFloat16)
    fb = fx.make_rmem_tensor(8, fx.BFloat16)
    scalar = fx.make_rmem_tensor(1, fx.BFloat16)
    act = fx.make_rmem_tensor(M * FRAGS * 4, fx.Uint32)
    wt = fx.make_rmem_tensor(4 * FRAGS * 4, fx.Uint32)
    dot = fx.make_rmem_tensor(4 * M * D, fx.Float32)
    dot.fill(0)
    rx = fx.make_rmem_tensor(M, fx.BFloat16)
    out = fx.make_rmem_tensor(M, fx.BFloat16)

    def load_weight(s, f):
        if fx.const_expr(R):
            k = lane ^ (f * L)
        else:
            k = part + f * L
        fx.copy(get_b, fx.slice(vb, (0, None, s * 2048 + col, k)), fb)
        words = fb.load().bitcast(fx.Uint32)
        for j in fx.range_constexpr(4):
            wt[(s * FRAGS + f) * 4 + j] = words[j]

    if fx.const_expr(P):
        for s in fx.range_constexpr(4):
            for f in fx.range_constexpr(FRAGS):
                load_weight(s, f)
        fx.rocdl.sched_barrier(0)
    for i in fx.range_constexpr(M):
        fx.copy(get_x, fx.slice(vx, (0, None, i, (3 - lane % 4) * 2048 + col)), scalar)
        rx[i] = scalar[0]

    def activate(i, k, f):
        fx.copy(get_a, fx.slice(va, (0, None, i, k)), fa)
        if fx.const_expr(SILU):
            for j in fx.range_constexpr(8):
                v = fa[j].to(fx.Float32) * fx.Float32(0.25)
                fa[j] = (v * _sigmoid(v)).to(fx.BFloat16)
        words = fa.load().bitcast(fx.Uint32)
        for j in fx.range_constexpr(4):
            act[(i * FRAGS + f) * 4 + j] = words[j]

    for i in fx.range_constexpr(M):
        if fx.const_expr(R):
            activate(i, lane, 0)
            for f in fx.range_constexpr(1, FRAGS):
                for j in fx.range_constexpr(4):
                    word = act[i * FRAGS * 4 + j]
                    act[(i * FRAGS + f) * 4 + j] = fx.Uint32(
                        fx.gpu.shuffle_xor(word, f * L, 32)
                    )
        else:
            for f in fx.range_constexpr(FRAGS):
                activate(i, part + f * L, f)

    for s in fx.range_constexpr(4):
        for f in fx.range_constexpr(FRAGS):
            if fx.const_expr(not P):
                load_weight(s, f)
            for i in fx.range_constexpr(M):
                for j in fx.range_constexpr(4):
                    pos = (s * M + i) * D + j % D
                    dot[pos] = _dot2(
                        act[(i * FRAGS + f) * 4 + j],
                        wt[(s * FRAGS + f) * 4 + j],
                        dot[pos],
                    )
        for i in fx.range_constexpr(M):
            base = (s * M + i) * D
            acc = dot[base]
            for d in fx.range_constexpr(D - 1):
                acc = acc + dot[base + d + 1]
            dot[base] = _sum(acc, 8, 2)

    for i in fx.range_constexpr(M):
        p = i * D
        high = fx.Float32(
            fx.arith.select(lane % 2 == 0, dot[p + 3 * M * D], dot[p + 2 * M * D])
        )
        low = fx.Float32(fx.arith.select(lane % 2 == 0, dot[p + M * D], dot[p]))
        score = fx.Float32(fx.arith.select(lane % 4 < 2, high, low))
        if fx.const_expr(L == 16):
            score = score + _dpp(score, 0x108)
        g = _sigmoid(score.to(fx.BFloat16).to(fx.Float32))
        z = rx[i].to(fx.Float32)
        mix = g * z
        for q in fx.range_constexpr(3):
            mix = fx.Float32(fx.math.fma(g, z, _dpp(mix, 0x101)))
        out[i] = (mix * fx.Float32(0.25)).to(fx.BFloat16)
    if part == 0:
        for i in fx.range_constexpr(M):
            scalar[0] = out[i]
            fx.copy(put_y, scalar, fx.slice(vy, (0, None, i, col)))


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    x: fx.Tensor,
    y: fx.Tensor,
    M: fx.Constexpr,
    L: fx.Constexpr,
    W: fx.Constexpr,
    P: fx.Constexpr,
    R: fx.Constexpr,
    D: fx.Constexpr,
    B: fx.Constexpr,
    SILU: fx.Constexpr,
    stream: fx.Stream,
):
    _hc_up_subwave(a, b, x, y, M, L, W, P, R, D, B, SILU).launch(
        grid=(2048 // (W * (32 // L)), 1, 1), block=(W * 32, 1, 1), stream=stream
    )


def parameters(m, c):
    if not (
        1 <= m <= 8
        and c.lanes in (8, 16)
        and c.waves in (1, 2, 4, 8, 16)
        and c.chains in (1, 2, 4)
        and c.cache in range(7)
        and all(type(v) is bool for v in (c.prefetch, c.exchange, c.silu))
    ):
        raise ValueError("Invalid HC subwave schedule")
    return (
        m,
        c.lanes,
        c.waves,
        int(c.prefetch),
        int(c.exchange),
        c.chains,
        c.cache,
        int(c.silu),
    )


def _compile(args, constants, stream):
    tensors = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in args]
    return flyc.compile(_launch, *tensors, *constants, stream, compile_only=True)


_PLANS = {}


def matmul(a, b, x, config):
    dev = a.device
    if (
        not a.is_cuda
        or torch.version.hip is None
        or _arch(dev) not in ("gfx1151", "gfx1100", "gfx1201")
        or any(
            t.device != dev
            or t.layout != torch.strided
            or t.ndim != 2
            or t.dtype != torch.bfloat16
            or t.is_neg()
            or t.data_ptr() % 16
            or t.stride(1) != 1
            or (torch.is_grad_enabled() and t.requires_grad)
            for t in (a, b, x)
        )
        or a.size(1) != 256
        or a.stride(0) not in ((256, 272) if config.silu else (256,))
        or b.shape != (8192, 256)
        or b.stride(0) != 256
        or x.shape != (len(a), 8192)
        or x.stride(0) != 8192
    ):
        raise ValueError("Expected aligned BF16 HC operands")
    m = len(a)
    key = dev, m, a.stride(0), config
    y = a.new_empty((m, 2048))
    with torch.cuda.device(dev):
        stream = fx.Stream(torch.cuda.current_stream())
        if key not in _PLANS:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Cold HC subwave inside capture")
            args = parameters(m, config)
            _PLANS[key] = (_compile((a, b, x, y), args, stream), args)
        code, args = _PLANS[key]
        code(a, b, x, y, *args, stream)
    return y
