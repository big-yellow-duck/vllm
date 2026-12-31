"""Direct-load HC WMMA with optional K partitions within one block.

A block owns 16 final channels, i.e. four 16-column WMMA gate tiles.
The fourth stream is 6,144 rows away from the first in the original weight.
Only partial sums enter LDS. Inputs go straight to their MMA fragments.
"""

from dataclasses import dataclass
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
import torch
from .wmma import _sigmoid, _arch


@dataclass(frozen=True)
class SplitConfig:
    tile_m: int = 16
    waves_k: int = 4
    unroll: int = 2
    contiguous: bool = False
    cache: int = 0
    silu: bool = True
    early_x: bool = False
    row_first: bool = False


@flyc.kernel
def _hc_split_wmma(
    a: fx.Tensor,
    b: fx.Tensor,
    x: fx.Tensor,
    y: fx.Tensor,
    BM: fx.Constexpr,
    WK: fx.Constexpr,
    U: fx.Constexpr,
    CONTIG: fx.Constexpr,
    BC: fx.Constexpr,
    ACT: fx.Constexpr,
    EARLY: fx.Constexpr,
    RF: fx.Constexpr,
):
    gid = fx.block_idx.x
    lane = fx.thread_idx.x % 32
    part = fx.thread_idx.x // 32
    if fx.const_expr(RF):
        h = fx.ceildiv(fx.get_scalar(a.shape[0]), BM)
        row = gid % h
        col = gid // h
    else:
        row = gid // 128
        col = gid % 128
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (BM, 16))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (16, 16))
    xb = fx.rocdl.make_buffer_tensor(x, max_size=False)
    xv = fx.flat_divide(xb, (BM, 16))
    yv = fx.flat_divide(fx.rocdl.make_buffer_tensor(y, max_size=False), (BM, 16))
    out = fx.slice(yv, (None, None, row, col))

    def weight(t):
        base = fx.slice(bv, (None, None, col, t))
        order = fx.make_layout(((16, 4, 1), 16), ((256, 524288, 4096), 1))
        return fx.make_view(fx.get_iter(base), order)

    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 0, 0)))
    thr = mma.thr_slice(lane)
    af = thr.make_fragment_A(fx.slice(av, (None, None, row, 0)))
    bf = thr.make_fragment_B(
        fx.slice(
            fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (64, 16)),
            (None, None, 0, 0),
        )
    )
    a_load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    b_load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(BC), fx.BFloat16)
    ac = fx.make_tiled_copy_A(a_load, mma).get_slice(lane)
    bc = fx.make_tiled_copy_B(b_load, mma).get_slice(lane)
    da, db = ac.retile(af), bc.retile(bf)
    virtual = fx.slice(fx.flat_divide(xb, (BM, 64)), (None, None, row, 0))
    acc = thr.make_fragment_C(virtual)
    acc.fill(0)
    xfrag = fx.make_rmem_tensor(acc.layout, fx.BFloat16)

    def residual():
        read = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), fx.BFloat16)
        plan = fx.make_tiled_copy_C(read, mma).get_slice(lane)
        base = fx.slice(xv, (None, None, row, col))
        tile = fx.make_view(
            fx.get_iter(base), fx.make_layout((BM, (16, 4, 1)), (8192, (1, 2048, 16)))
        )
        fx.copy(read, plan.partition_S(tile), plan.retile(xfrag))

    def compute(step):
        for j in fx.range_constexpr(U):
            if fx.const_expr(CONTIG):
                t = part * (16 // WK) + step * U + j
            else:
                t = (step * U + j) * WK + part
            fx.copy(b_load, bc.partition_S(weight(t)), db)
            inputs = fx.slice(av, (None, None, row, t))
            fx.copy(a_load, ac.partition_S(inputs), da)
            if fx.const_expr(ACT):
                for i in fx.range_constexpr(fx.size(af.shape).to_py_value()):
                    val = fx.Float32(af[i].to(fx.Float32)) * fx.Float32(0.25)
                    af[i] = (val * _sigmoid(val)).to(fx.BFloat16)
            fx.gemm(atom, acc, af, bf, acc)

    if fx.const_expr(EARLY):
        residual()
    for step in range(16 // (U * WK)):
        compute(step)

    def finish():
        if fx.const_expr(not EARLY):
            residual()
        mix = thr.make_fragment_C(out)
        mix.fill(0)
        result = fx.make_rmem_tensor(mix.layout, fx.BFloat16)
        count = fx.size(mix.shape).to_py_value()
        for j in fx.range_constexpr(4):
            for i in fx.range_constexpr(count):
                z = acc[i + j * count].to(fx.BFloat16).to(fx.Float32)
                mix[i] = fx.Float32(
                    fx.math.fma(
                        _sigmoid(z), xfrag[i + j * count].to(fx.Float32), mix[i]
                    )
                )
        for i in fx.range_constexpr(count):
            result[i] = (mix[i] * fx.Float32(0.25)).to(fx.BFloat16)
        store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(3), fx.BFloat16)
        p = fx.make_tiled_copy_C(store, mma).get_slice(lane)
        fx.copy(store, p.retile(result), p.partition_D(out))

    if fx.const_expr(WK == 1):
        finish()
    else:
        COUNT = BM * 64 // 32

        @fx.struct
        class Shared:
            partial: fx.Array[fx.Float32, BM * 64 * WK, 16]

        sm = fx.SharedAllocator().allocate(Shared).peek()
        lds = sm.partial.view(
            fx.make_layout((4, 32, COUNT // 4, WK), (1, 4, 128, BM * 64))
        )
        copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        q = fx.make_rmem_tensor(4, fx.Float32)
        for k in fx.range_constexpr(COUNT // 4):
            for i in fx.range_constexpr(4):
                q[i] = acc[k * 4 + i]
            fx.copy(copy, q, fx.slice(lds, (None, lane, k, part)))
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
        if part == 0:
            for k in fx.range_constexpr(COUNT // 4):
                for other in fx.range_constexpr(WK - 1):
                    fx.copy(copy, fx.slice(lds, (None, lane, k, other + 1)), q)
                    for i in fx.range_constexpr(4):
                        acc[k * 4 + i] = acc[k * 4 + i] + q[i]
            finish()


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    x: fx.Tensor,
    y: fx.Tensor,
    BM: fx.Constexpr,
    WK: fx.Constexpr,
    U: fx.Constexpr,
    CONTIG: fx.Constexpr,
    BC: fx.Constexpr,
    ACT: fx.Constexpr,
    EARLY: fx.Constexpr,
    RF: fx.Constexpr,
    stream: fx.Stream,
):
    m = fx.get_scalar(a.shape[0])
    _hc_split_wmma(a, b, x, y, BM, WK, U, CONTIG, BC, ACT, EARLY, RF).launch(
        grid=(fx.ceildiv(m, BM) * 128, 1, 1), block=(WK * 32, 1, 1), stream=stream
    )


def parameters(m, c):
    bm, wk, u = c.tile_m, c.waves_k, c.unroll
    if (
        not 1 <= m <= 65536
        or bm not in (16, 32, 48)
        or wk not in (1, 2, 4, 8)
        or u not in (1, 2, 4, 8, 16)
        or 16 % (wk * u)
        or bm * 64 * wk * 4 > 65536
        or c.cache not in range(7)
        or any(
            type(v) is not bool for v in (c.contiguous, c.silu, c.early_x, c.row_first)
        )
    ):
        raise ValueError("Invalid K partition for HC")
    return (
        bm,
        wk,
        u,
        int(c.contiguous),
        c.cache,
        int(c.silu),
        int(c.early_x),
        int(c.row_first),
    )


_PLANS = {}


def matmul(a, b, x, config):
    m = a.size(0)
    dev = a.device
    if (
        not a.is_cuda
        or _arch(dev) not in ("gfx1151", "gfx1100", "gfx1201")
        or a.shape != (m, 256)
        or a.stride(0) not in ((256, 272) if config.silu else (256,))
        or b.shape != (8192, 256)
        or x.shape != (m, 8192)
        or b.stride(0) != 256
        or x.stride(0) != 8192
        or any(
            t.device != dev
            or t.dtype != torch.bfloat16
            or t.stride(1) != 1
            or t.data_ptr() % 16
            or t.is_neg()
            or (torch.is_grad_enabled() and t.requires_grad)
            for t in (a, b, x)
        )
    ):
        raise ValueError("Expected aligned RDNA BF16 HC inputs")
    key = dev, m, a.stride(0), config
    y = a.new_empty((m, 2048))
    with torch.cuda.device(dev):
        stream = fx.Stream(torch.cuda.current_stream())
        entry = _PLANS.get(key)
        if entry is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Cold HC launch inside capture")
            args = parameters(m, config)
            tensors = [
                flyc.from_torch_tensor(t, use_32bit_stride=True) for t in (a, b, x, y)
            ]
            compiled = flyc.compile(_launch, *tensors, *args, stream, compile_only=True)
            entry = _PLANS[key] = (compiled, args)
        compiled, args = entry
        compiled(a, b, x, y, *args, stream)
    return y
