"""Short-K shared down projection with independent contiguous column groups."""

from dataclasses import dataclass
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from lab1100.rdna_linear.dot import _dot2
from lab1100.rdna_linear.row_dot import _sum


@dataclass(frozen=True)
class Packed:
    lanes: int = 16
    waves: int = 4
    cols: int = 2
    chains: int = 1
    cache: int = 0
    reduction: int = 1
    store: int = 0
    rotate: int = 0
    prefetch: int = 0


@flyc.kernel
def _shared_down_packed(
    h: fx.Tensor,
    d: fx.Tensor,
    scale: fx.Tensor,
    y: fx.Tensor,
    M: fx.Constexpr,
    K: fx.Constexpr,
    L: fx.Constexpr,
    W: fx.Constexpr,
    J: fx.Constexpr,
    D: fx.Constexpr,
    B: fx.Constexpr,
    RED: fx.Constexpr,
    STORE: fx.Constexpr,
    ROT: fx.Constexpr,
    PREFETCH: fx.Constexpr,
):
    steps = K // (8 * L)
    col = fx.block_idx.x * (32 * W // L) + fx.thread_idx.x // L
    lane = fx.thread_idx.x % L
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(h, max_size=False), (1, 8))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(d, max_size=False), (1, 8))
    sv = fx.flat_divide(fx.rocdl.make_buffer_tensor(scale, max_size=False), (1, 1))
    cv = fx.flat_divide(fx.rocdl.make_buffer_tensor(y, max_size=False), (1, J))
    left = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    right = fx.make_copy_atom(fx.rocdl.BufferCopy128b(B), fx.BFloat16)
    gate = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * J, STORE), fx.BFloat16)
    af = fx.make_rmem_tensor(8, fx.BFloat16)
    bf = fx.make_rmem_tensor(8, fx.BFloat16)
    scalar = fx.make_rmem_tensor(1, fx.BFloat16)
    gates = fx.make_rmem_tensor(M, fx.BFloat16)
    bp = fx.make_rmem_tensor(steps * J * 4, fx.Uint32)
    acc = fx.make_rmem_tensor(M * J * D, fx.Float32)
    acc.fill(0)

    def index(t):
        if fx.const_expr(ROT):
            return ((t + col * ROT) % steps) * L + lane
        return t * L + lane

    def stage(t):
        for j in fx.range_constexpr(J):
            fx.copy(right, fx.slice(bv, (0, None, col * J + j, index(t))), bf)
            words = bf.load().bitcast(fx.Uint32)
            for p in fx.range_constexpr(4):
                bp[(t * J + j) * 4 + p] = words[p]

    if fx.const_expr(PREFETCH):
        for t in fx.range_constexpr(steps):
            stage(t)
        fx.rocdl.sched_barrier(0)
    for i in fx.range_constexpr(M):
        fx.copy(gate, fx.slice(sv, (0, None, i, 0)), scalar)
        gates[i] = scalar[0]
    for t in fx.range_constexpr(steps):
        if fx.const_expr(not PREFETCH):
            stage(t)
        for i in fx.range_constexpr(M):
            fx.copy(left, fx.slice(av, (0, None, i, index(t))), af)
            ap = af.load().bitcast(fx.Uint32)
            for j in fx.range_constexpr(J):
                for p in fx.range_constexpr(4):
                    at = (i * J + j) * D + p % D
                    acc[at] = _dot2(ap[p], bp[(t * J + j) * 4 + p], acc[at])

    out = fx.make_rmem_tensor(J, fx.BFloat16)
    for i in fx.range_constexpr(M):
        for j in fx.range_constexpr(J):
            at = (i * J + j) * D
            val = acc[at]
            for q in fx.range_constexpr(1, D):
                val = val + acc[at + q]
            z = _sum(val, L, RED).to(fx.BFloat16)
            out[j] = (z.to(fx.Float32) * gates[i].to(fx.Float32)).to(fx.BFloat16)
        if lane == 0:
            fx.copy(store, out, fx.slice(cv, (0, None, i, col)))


@flyc.jit
def _launch_packed(
    h: fx.Tensor,
    d: fx.Tensor,
    scale: fx.Tensor,
    y: fx.Tensor,
    P: fx.Constexpr,
    BLOCKS: fx.Constexpr,
    THREADS: fx.Constexpr,
    stream: fx.Stream,
):
    _shared_down_packed(h, d, scale, y, *P).launch(
        grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


def parameters(m, k, c):
    if (
        not 1 <= m <= 8
        or k not in (256, 512)
        or c.lanes not in (4, 8, 16, 32)
        or c.waves not in (1, 2, 4, 8)
        or c.cols not in (1, 2, 4, 8)
        or c.chains not in (1, 2, 4)
        or c.cache not in range(7)
        or c.reduction not in range(3)
        or c.store not in (0, 3, 6)
        or c.rotate not in (0, 1)
        or c.prefetch not in (0, 1)
    ):
        raise ValueError(f"Unsupported packed down {m} {k} {c}")
    p = (
        m,
        k,
        c.lanes,
        c.waves,
        c.cols,
        c.chains,
        c.cache,
        c.reduction,
        c.store,
        c.rotate,
        c.prefetch,
    )
    return p, 2048 // (32 * c.waves // c.lanes * c.cols), 32 * c.waves


def compile_tile(ts, params, stream):
    inputs = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in ts]
    return flyc.compile(_launch_packed, *inputs, *params, stream, compile_only=True)


_COMPILED = {}


def checked(tensors, params):
    x = tensors[0]
    out = x.new_empty((x.size(0), 2048))
    ts = (*tensors, out)
    key = x.device, params
    stream = fx.Stream(torch.cuda.current_stream(x.device.index))
    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up shared expert before graph capture")
        fn = compile_tile(ts, params, stream)
        _COMPILED[key] = fn
    fn(*ts, *params, stream)
    return out


def project(tensors, config):
    x, d, scale = tensors
    m, k = x.shape
    params = parameters(m, k, config)
    if (
        not x.is_cuda
        or not torch.version.hip
        or torch.is_grad_enabled()
        or d.shape != (2048, k)
        or scale.shape != (m, 1)
        or any(
            t.device != x.device
            or t.dtype != torch.bfloat16
            or t.layout != torch.strided
            or t.stride() != (t.size(1), 1)
            or t.is_neg()
            or t.data_ptr() % 16
            for t in tensors
        )
    ):
        raise ValueError("Invalid packed down operands")
    with torch.cuda.device(x.device):
        return checked(tensors, params)
