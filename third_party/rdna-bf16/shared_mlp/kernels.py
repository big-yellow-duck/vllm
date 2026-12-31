"""Two-stage BF16 shared expert with a separate scalar gate in the first grid.

Both stages preserve the BF16 boundaries of the unquantized shared MLP.
Routed expert arithmetic and router logits never enter these kernels.
"""

from dataclasses import dataclass
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from lab1100.rdna_linear.dot import _dot2
from lab1100.rdna_linear.row_dot import _sum
from hc_gated.wmma import _sigmoid


@dataclass(frozen=True)
class Tile:
    rows: int = 1
    waves: int = 2
    chains: int = 2
    cache: int = 6
    reduction: int = 1
    fold: int = 0
    contiguous: int = 0
    pack: int = 1
    first: int = 0


@flyc.jit
def _tile(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    scale: fx.Tensor,
    KIND: fx.Constexpr,
    M: fx.Constexpr,
    WK: fx.Constexpr,
    D: fx.Constexpr,
    CACHE: fx.Constexpr,
    RED: fx.Constexpr,
    FOLD: fx.Constexpr,
    CONT: fx.Constexpr,
    MID: fx.Constexpr,
    FUSED_ACT: fx.Constexpr,
    col,
    row,
    workspace,
):
    # 0 reads both halves of the merged SwiGLU weight.
    # 1 handles the single sigmoid gate. 2 applies that gate after the down GEMM.
    K = MID if KIND == 2 else 2048
    J = 2 if KIND == 0 else 1
    STEPS = K // (256 * WK)
    lane = fx.thread_idx.x % 32
    wave = (fx.thread_idx.x // 32) % WK
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (1, 8))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (1, 8))
    cv = fx.flat_divide(fx.rocdl.make_buffer_tensor(c, max_size=False), (1, 1))
    if fx.const_expr(KIND == 2):
        sv = fx.flat_divide(fx.rocdl.make_buffer_tensor(scale, max_size=False), (1, 1))
    left = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    right = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    half = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), fx.BFloat16)
    af = fx.make_rmem_tensor(8, fx.BFloat16)
    bf = fx.make_rmem_tensor(8, fx.BFloat16)
    bp = fx.make_rmem_tensor(J * 4, fx.Uint32)
    acc = fx.make_rmem_tensor(M * J * D, fx.Float32)
    acc.fill(0)
    for step in fx.range_constexpr(STEPS):
        if fx.const_expr(CONT):
            idx = (wave * STEPS + step) * 32 + lane
        else:
            idx = (step * WK + wave) * 32 + lane
        for j in fx.range_constexpr(J):
            fx.copy(right, fx.slice(bv, (0, None, col + MID * j, idx)), bf)
            values = bf.load().bitcast(fx.Uint32)
            for p in fx.range_constexpr(4):
                bp[4 * j + p] = values[p]
        for i in fx.range_constexpr(M):
            fx.copy(left, fx.slice(av, (0, None, row * M + i, idx)), af)
            ap = af.load().bitcast(fx.Uint32)
            for j in fx.range_constexpr(J):
                for p in fx.range_constexpr(4):
                    slot = (i * J + j) * D + p % D
                    acc[slot] = _dot2(ap[p], bp[4 * j + p], acc[slot])
    for q in fx.range_constexpr(M * J):
        for d in fx.range_constexpr(D - 1):
            acc[q * D] = acc[q * D] + acc[q * D + d + 1]
    if fx.const_expr(WK > 1):
        STRIPE = 32 // WK if FOLD else 32
        tile = workspace.partial.view(
            fx.make_layout((STRIPE * WK, M * J), (1, STRIPE * WK))
        )
        if fx.const_expr(FOLD):
            for q in fx.range_constexpr(M * J):
                for bit in fx.range_constexpr(WK.bit_length() - 1):
                    v = acc[q * D]
                    acc[q * D] = v + fx.Float32(fx.gpu.shuffle_xor(v, 16 >> bit, 32))
            if lane < STRIPE:
                for q in fx.range_constexpr(M * J):
                    tile[(wave * STRIPE + lane, q)] = acc[q * D]
        else:
            for q in fx.range_constexpr(M * J):
                tile[(wave * 32 + lane, q)] = acc[q * D]
        scope = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=scope, scope=gpu.BarrierScope.Workgroup)
    if wave == 0:
        vals = fx.make_rmem_tensor(J, fx.Float32)
        out = fx.make_rmem_tensor(1, fx.BFloat16)
        for i in fx.range_constexpr(M):
            if fx.const_expr(KIND == 2):
                fx.copy(half, fx.slice(sv, (0, None, row * M + i, 0)), out)
            for j in fx.range_constexpr(J):
                at = i * J + j
                if fx.const_expr(WK > 1 and FOLD):
                    v = tile[(lane, at)]
                else:
                    v = acc[at * D]
                    if fx.const_expr(WK > 1):
                        for w in fx.range_constexpr(WK - 1):
                            v = v + tile[(lane + (w + 1) * 32, at)]
                vals[j] = _sum(v, 32, RED).to(fx.BFloat16).to(fx.Float32)
            if lane == 0:
                if fx.const_expr(KIND == 0):
                    z = vals[0] * _sigmoid(vals[0])
                    if fx.const_expr(FUSED_ACT):
                        # Inductor normally retains the SiLU intermediate
                        # in FP32 until after multiplication by the up half.
                        out[0] = (z * vals[1]).to(fx.BFloat16)
                    else:
                        value = z.to(fx.BFloat16).to(fx.Float32)
                        out[0] = (value * vals[1]).to(fx.BFloat16)
                elif fx.const_expr(KIND == 1):
                    out[0] = _sigmoid(vals[0]).to(fx.BFloat16)
                else:
                    out[0] = (vals[0] * out[0].to(fx.Float32)).to(fx.BFloat16)
                fx.copy(half, out, fx.slice(cv, (0, None, row * M + i, col)))


@flyc.kernel
def _shared_swiglu(
    a: fx.Tensor,
    w: fx.Tensor,
    g: fx.Tensor,
    h: fx.Tensor,
    scale: fx.Tensor,
    P: fx.Constexpr,
    FIRST: fx.Constexpr,
    SPACE: fx.Constexpr,
):
    gid = fx.block_idx.x
    row = gid // (P[7] + 1)
    idx = gid % (P[7] + 1)

    @fx.struct
    class Shared:
        partial: fx.Array[fx.Float32, SPACE, 16]

    space = fx.SharedAllocator().allocate(Shared).peek()
    if fx.const_expr(FIRST):
        if idx == 0:
            _tile(a, g, scale, scale, 1, *P, idx, row, space)
        else:
            _tile(a, w, h, scale, 0, *P, idx - 1, row, space)
    else:
        if idx < P[7]:
            _tile(a, w, h, scale, 0, *P, idx, row, space)
        else:
            _tile(a, g, scale, scale, 1, *P, idx - P[7], row, space)


@flyc.kernel
def _shared_down(
    h: fx.Tensor,
    w: fx.Tensor,
    scale: fx.Tensor,
    y: fx.Tensor,
    P: fx.Constexpr,
    PACK: fx.Constexpr,
    SPACE: fx.Constexpr,
):
    gid = fx.block_idx.x
    row = gid // (2048 // PACK)
    idx = (gid % (2048 // PACK)) * PACK + (fx.thread_idx.x // 32) % PACK

    @fx.struct
    class Shared:
        partial: fx.Array[fx.Float32, SPACE, 16]

    space = fx.SharedAllocator().allocate(Shared).peek()
    _tile(h, w, y, scale, 2, *P, idx, row, space)


@flyc.jit
def _first(
    x: fx.Tensor,
    w: fx.Tensor,
    g: fx.Tensor,
    h: fx.Tensor,
    s: fx.Tensor,
    P: fx.Constexpr,
    FIRST: fx.Constexpr,
    SPACE: fx.Constexpr,
    BLOCKS: fx.Constexpr,
    THREADS: fx.Constexpr,
    stream: fx.Stream,
):
    _shared_swiglu(x, w, g, h, s, P, FIRST, SPACE).launch(
        grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


@flyc.jit
def _last(
    h: fx.Tensor,
    w: fx.Tensor,
    s: fx.Tensor,
    y: fx.Tensor,
    P: fx.Constexpr,
    PACK: fx.Constexpr,
    SPACE: fx.Constexpr,
    BLOCKS: fx.Constexpr,
    THREADS: fx.Constexpr,
    stream: fx.Stream,
):
    _shared_down(h, w, s, y, P, PACK, SPACE).launch(
        grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


def parameters(m, up, tile, width=512, *, fused_activation=False):
    c = tile
    if (
        width not in (256, 512)
        or not 1 <= m <= 8
        or not 1 <= c.rows <= m
        or m % c.rows
        or c.waves not in (1, 2, 4, 8)
        or (not up and c.waves > width // 256)
        or c.chains not in (1, 2, 4)
        or c.reduction not in (0, 1, 2)
        or c.cache not in range(7)
        or c.fold not in (0, 1)
        or c.contiguous not in (0, 1)
        or c.first not in (0, 1)
        or (not up and c.first)
        or c.pack not in (1, 2, 4, 8)
        or (c.pack != 1 and (up or c.waves > 1))
        or (c.fold and c.waves == 1)
    ):
        raise ValueError(f"Invalid shared expert configuration {m} {up} {c}")
    p = (
        c.rows,
        c.waves,
        c.chains,
        c.cache,
        c.reduction,
        c.fold,
        c.contiguous,
        width,
        int(up and fused_activation),
    )
    space = (
        (c.rows * (2 if up else 1) * 32 * (1 if c.fold else c.waves))
        if c.waves > 1
        else 4
    )
    blocks = (m // c.rows) * (width + 1 if up else 2048 // c.pack)
    return p, c.first if up else c.pack, space, blocks, 32 * c.waves * c.pack


def compile_tile(up, ts, params, stream):
    inputs = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in ts]
    return flyc.compile(
        _first if up else _last, *inputs, *params, stream, compile_only=True
    )


_COMPILED = {}


def project(up, tensors, config):
    x = tensors[0]
    m = x.size(0)
    width = tensors[1].size(0) // 2 if up else x.size(1)
    params = parameters(m, up, config, width)
    expected = (
        ((m, 2048), (width * 2, 2048), (1, 2048))
        if up
        else ((m, width), (2048, width), (m, 1))
    )
    if (
        not x.is_cuda
        or not torch.version.hip
        or torch.is_grad_enabled()
        or len(tensors) != 3
        or any(
            t.shape != d
            or t.device != x.device
            or t.dtype != torch.bfloat16
            or t.layout != torch.strided
            or t.is_neg()
            or t.data_ptr() % 16
            or t.stride(1) != 1
            for t, d in zip(tensors, expected)
        )
        or x.stride(0) != x.shape[1]
        or (
            up
            and (
                tensors[1].stride(0) not in (2048, 2112)
                or tensors[2].stride(0) != tensors[1].stride(0)
            )
        )
        or (not up and (tensors[1].stride(0) != width or tensors[2].stride(0) != 1))
    ):
        raise ValueError("Unsupported shared expert inputs")
    with torch.cuda.device(x.device):
        return checked(up, tensors, params)


def checked(up, tensors, params):
    x = tensors[0]
    m = len(x)
    outputs = (
        (x.new_empty((m, params[0][7])), x.new_empty((m, 1)))
        if up
        else (x.new_empty((m, 2048)),)
    )
    ts = (*tensors, *outputs)
    key = (x.device, m, tensors[1].stride(0), up, params)
    stream = fx.Stream(torch.cuda.current_stream(x.device.index))
    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prewarm shared expert projections before capture")
        fn = compile_tile(up, ts, params, stream)
        _COMPILED[key] = fn
    fn(*ts, *params, stream)
    return outputs if up else outputs[0]
