"""Wave32 decode for the Qwen4 rank-256 projection and four-way gated mean.

Each group reads a complete 256-value row per stream and output column.
Activations can pass through a separate SiLU or be evaluated once per group.
Both variants retain the BF16 boundary before the dot and before sigmoid.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from lab1100.rdna_linear.dot import _dot2
from lab1100.rdna_linear.execute import _arch
from lab1100.rdna_linear.row_dot import _dpp, _sum

from .wmma import _sigmoid


@dataclass(frozen=True)
class DotConfig:
    silu: bool = True
    waves: int = 4
    cols: int = 1
    cache: int = 0
    lanes: int = 32
    reduction: int = 1
    chains: int = 1
    # 1/2 queue all weight reads before the dot. 3/4 cooperatively
    # prepare a single activation tile per workgroup. 2/4 also fetch X early.
    schedule: int = 0
    # 1 folds the four streams with a tree. 2 keeps the serial FMAs.
    fold: int = 0


@flyc.kernel
def _hc_up_mix_dot(
    a: fx.Tensor,
    b: fx.Tensor,
    x: fx.Tensor,
    y: fx.Tensor,
    M: fx.Constexpr,
    SILU: fx.Constexpr,
    W: fx.Constexpr,
    C: fx.Constexpr,
    B: fx.Constexpr,
    L: fx.Constexpr,
    RED: fx.Constexpr,
    D: fx.Constexpr,
    S: fx.Constexpr,
    FOLD: fx.Constexpr,
):
    CHUNKS = 32 // L
    group = fx.block_idx.x * (W * CHUNKS) + fx.thread_idx.x // L
    lane = fx.thread_idx.x % L
    va = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (1, 8))
    vb = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (1, 8))
    vx = fx.flat_divide(fx.rocdl.make_buffer_tensor(x, max_size=False), (1, C))
    vy = fx.flat_divide(fx.rocdl.make_buffer_tensor(y, max_size=False), (1, C))

    get_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    get_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(B), fx.BFloat16)
    get_x = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * C, 0), fx.BFloat16)
    put_y = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * C, 3), fx.BFloat16)
    fa = fx.make_rmem_tensor(8, fx.BFloat16)
    fb = fx.make_rmem_tensor(8, fx.BFloat16)
    ax = fx.make_rmem_tensor(M * CHUNKS * 4, fx.Uint32)
    bw = fx.make_rmem_tensor(4 * C * CHUNKS * 4, fx.Uint32)
    xx = fx.make_rmem_tensor(C, fx.BFloat16)
    gate = fx.make_rmem_tensor(C * 4 * M * D, fx.Float32)
    gate.fill(0)

    def load_weights(stream, j, step):
        src = fx.slice(vb, (0, None, stream * 2048 + group * C + j, step * L + lane))
        fx.copy(get_b, src, fb)
        words = fb.load().bitcast(fx.Uint32)
        for p in fx.range_constexpr(4):
            bw[(((stream * C + j) * CHUNKS + step) * 4 + p)] = words[p]

    residual = fx.make_rmem_tensor(C * 4 * M, fx.BFloat16)

    def load_x(i, stream):
        if fx.const_expr(FOLD):
            source = 3 - lane % 4
        else:
            source = stream
        fx.copy(get_x, fx.slice(vx, (0, None, i, source * (2048 // C) + group)), xx)
        for j in fx.range_constexpr(C):
            residual[(i * 4 + stream) * C + j] = xx[j]

    def activate():
        if fx.const_expr(SILU):
            for q in fx.range_constexpr(8):
                v = fa[q].to(fx.Float32) * fx.Float32(0.25)
                fa[q] = (v * _sigmoid(v)).to(fx.BFloat16)

    if fx.const_expr(S == 2 or S == 4):
        for i in fx.range_constexpr(M):
            for stream in fx.range_constexpr(1 if FOLD else 4):
                load_x(i, stream)
    if fx.const_expr(S > 0):
        for stream in fx.range_constexpr(4):
            for j in fx.range_constexpr(C):
                for step in fx.range_constexpr(CHUNKS):
                    load_weights(stream, j, step)
        fx.rocdl.sched_barrier(0)

    if fx.const_expr(S >= 3):

        @fx.struct
        class Shared:
            data: fx.Array[fx.BFloat16, M * 256, 16]

        shared = fx.SharedAllocator().allocate(Shared).peek()
        sa = fx.flat_divide(
            shared.data.view(fx.make_layout((M, 256), (256, 1))), (1, 8)
        )
        copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        wave = fx.thread_idx.x // 32
        t = fx.thread_idx.x % 32

        def publish(i):
            fx.copy(get_a, fx.slice(va, (0, None, i, t)), fa)
            activate()
            fx.copy(copy, fa, fx.slice(sa, (0, None, i, t)))

        for start in fx.range_constexpr(0, M, W):
            if fx.const_expr(start + W <= M):
                publish(start + wave)
            else:
                if start + wave < M:
                    publish(start + wave)
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    for i in fx.range_constexpr(M):
        for step in fx.range_constexpr(CHUNKS):
            if fx.const_expr(S >= 3):
                fx.copy(copy, fx.slice(sa, (0, None, i, step * L + lane)), fa)
            else:
                fx.copy(get_a, fx.slice(va, (0, None, i, step * L + lane)), fa)
                activate()
            words = fa.load().bitcast(fx.Uint32)
            for p in fx.range_constexpr(4):
                ax[(i * CHUNKS + step) * 4 + p] = words[p]

    out = fx.make_rmem_tensor(M * C, fx.Float32)
    out.fill(0)
    for stream in fx.range_constexpr(4):
        for j in fx.range_constexpr(C):
            for step in fx.range_constexpr(CHUNKS):
                if fx.const_expr(not S):
                    load_weights(stream, j, step)
                for i in fx.range_constexpr(M):
                    for p in fx.range_constexpr(4):
                        pos = ((stream * C + j) * M + i) * D + p % D
                        gate[pos] = _dot2(
                            ax[(i * CHUNKS + step) * 4 + p],
                            bw[((stream * C + j) * CHUNKS + step) * 4 + p],
                            gate[pos],
                        )
        for i in fx.range_constexpr(M):
            if fx.const_expr(S != 2 and S != 4 and (not FOLD or stream == 0)):
                load_x(i, stream)
            for j in fx.range_constexpr(C):
                pos = ((stream * C + j) * M + i) * D
                total = gate[pos]
                for d in fx.range_constexpr(D - 1):
                    total = total + gate[pos + d + 1]
                if fx.const_expr(FOLD):
                    # XOR 1, 2 and 7 make every lane own its octet's subtotal.
                    gate[pos] = _sum(total, 8, RED)
                else:
                    total = _sum(total, L, RED)
                    g = total.to(fx.BFloat16).to(fx.Float32)
                    out[i * C + j] = fx.Float32(
                        fx.math.fma(
                            _sigmoid(g),
                            residual[(i * 4 + stream) * C + j].to(fx.Float32),
                            out[i * C + j],
                        )
                    )

    if fx.const_expr(FOLD):
        # Lanes 0,1,2,3 in each octet own streams 3,2,1,0. Finish the
        # reduction across octets and evaluate a single sigmoid per lane.
        for i in fx.range_constexpr(M):
            for j in fx.range_constexpr(C):
                pos = (j * M + i) * D
                stride = C * M * D
                high = fx.Float32(
                    fx.arith.select(
                        lane % 2 == 0, gate[pos + 3 * stride], gate[pos + 2 * stride]
                    )
                )
                low = fx.Float32(
                    fx.arith.select(lane % 2 == 0, gate[pos + stride], gate[pos])
                )
                score = fx.Float32(fx.arith.select(lane % 4 < 2, high, low))
                score = score + _dpp(score, 0x108)
                score = score + fx.Float32(fx.gpu.shuffle_xor(score, 16, 32))
                g = _sigmoid(score.to(fx.BFloat16).to(fx.Float32))
                z = residual[i * 4 * C + j].to(fx.Float32)
                acc = g * z
                if fx.const_expr(FOLD == 1):
                    acc = _sum(acc, 4, 1)
                else:
                    # At each step the next lower lane adds its contribution,
                    # leaving ((x0*g0 + x1*g1) + x2*g2) + x3*g3 in lane 0.
                    for q in fx.range_constexpr(3):
                        acc = fx.Float32(fx.math.fma(g, z, _dpp(acc, 0x101)))
                out[i * C + j] = acc
    fy = fx.make_rmem_tensor(C, fx.BFloat16)
    if lane == 0:
        for i in fx.range_constexpr(M):
            for j in fx.range_constexpr(C):
                fy[j] = (out[i * C + j] * fx.Float32(0.25)).to(fx.BFloat16)
            fx.copy(put_y, fy, fx.slice(vy, (0, None, i, group)))


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    x: fx.Tensor,
    y: fx.Tensor,
    M: fx.Constexpr,
    SILU: fx.Constexpr,
    W: fx.Constexpr,
    C: fx.Constexpr,
    B: fx.Constexpr,
    L: fx.Constexpr,
    RED: fx.Constexpr,
    D: fx.Constexpr,
    S: fx.Constexpr,
    FOLD: fx.Constexpr,
    stream: fx.Stream,
):
    _hc_up_mix_dot(a, b, x, y, M, SILU, W, C, B, L, RED, D, S, FOLD).launch(
        grid=(2048 // (W * C * (32 // L)), 1, 1), block=(W * 32, 1, 1), stream=stream
    )


_COMPILED = {}


def _constants(m, config):
    if (
        not 1 <= m <= 8
        or not isinstance(config.silu, bool)
        or config.schedule not in range(5)
        or config.fold not in (0, 1, 2)
        or (config.fold and (config.reduction != 2 or config.lanes != 32))
        or (config.schedule >= 3 and not config.silu)
        or config.cols not in (1, 2, 4)
        or config.waves not in (1, 2, 4, 8, 16)
        or config.lanes not in (8, 16, 32)
        or config.chains not in (1, 2, 4)
        or config.reduction not in (0, 1, 2)
        or config.cache not in range(7)
    ):
        raise ValueError("Invalid HC dot configuration")
    return (
        m,
        int(config.silu),
        config.waves,
        config.cols,
        config.cache,
        config.lanes,
        config.reduction,
        config.chains,
        config.schedule,
        config.fold,
    )


def _compile(args, constants, stream):
    tensors = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in args]
    return flyc.compile(_launch, *tensors, *constants, stream, compile_only=True)


def matmul(a, b, x, config: DotConfig):
    """Return the four-stream Qwen4 HC block input. No weight repacking."""
    if (
        not a.is_cuda
        or torch.version.hip is None
        or _arch(a.device) not in ("gfx1151", "gfx1100", "gfx1201")
        or any(
            t.device != a.device
            or t.dtype != torch.bfloat16
            or t.layout != torch.strided
            or t.ndim != 2
            or t.is_neg()
            or t.data_ptr() % 16
            or (torch.is_grad_enabled() and t.requires_grad)
            for t in (a, b, x)
        )
        or a.size(1) != 256
        or b.shape != (8192, 256)
        or x.shape != (len(a), 8192)
        or a.stride(1) != 1
        or a.stride(0) not in ((256, 272) if config.silu else (256,))
        or x.stride() != (8192, 1)
        or b.stride() != (256, 1)
    ):
        raise ValueError(
            "Expected aligned BF16 HC tensors [M,256], [8192,256], [M,8192] on a supported ROCm device"
        )
    m = len(a)
    constants = _constants(m, config)
    key = (a.device, m, a.stride(0), config)
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        y = a.new_empty((m, 2048))
        if key not in _COMPILED:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm the HC dot kernel before graph capture")
            _COMPILED[key] = _compile((a, b, x, y), constants, stream)
        _COMPILED[key](a, b, x, y, *constants, stream)
    return y


def candidates(arch, m):
    """Screen a bounded set of true decode configurations."""
    if arch not in ("gfx1151", "gfx1100", "gfx1201") or m not in range(1, 9):
        return
    for silu in (True, False):
        for waves in (2, 4, 8):
            yield DotConfig(silu=silu, waves=waves)
        for cache in (1, 3, 6):
            yield DotConfig(silu=silu, cache=cache)
        for reduction in (0, 2):
            yield DotConfig(silu=silu, reduction=reduction)
        for schedule in range(1, 5 if silu else 3):
            yield DotConfig(silu=silu, schedule=schedule)
        yield DotConfig(silu=silu, chains=2)
        if m <= 4:
            yield DotConfig(silu=silu, cols=2)
            yield DotConfig(silu=silu, lanes=16)
        if m <= 2:
            yield DotConfig(silu=silu, cols=4)
            yield DotConfig(silu=silu, lanes=8)

        for schedule in (0, 2, 3, 4) if silu else (0, 2):
            yield DotConfig(silu=silu, reduction=2, schedule=schedule, fold=2)
        yield DotConfig(silu=silu, reduction=2, schedule=0, fold=1)
