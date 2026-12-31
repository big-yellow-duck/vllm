"""Fuse Qwen4's 256 -> 8192 BF16 gate matrix and four-stream reduction.

Each wave owns all four gate fragments for its output channels. The global
weight is unchanged. A thread block packs four disjoint slices together in
LDS. Tiled MMA and its C copy supply the register ordering on both GPU families.
"""

from dataclasses import dataclass
from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
import torch

from lab1151.rdna_linear.projection import _shared_layout


@dataclass(frozen=True)
class WmmaConfig:
    tile_m: int = 32
    channels: int = 32
    stage_k: int = 64
    waves_m: int = 2
    waves_n: int = 2
    group_m: int = 1
    cache: int = 0
    schedule: int = 0
    silu: bool = True
    early_x: bool = False


@flyc.jit
def _sigmoid(value):
    power = value * fx.Float32(-1.4426950408889634)
    exp = fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, power.ir_value()))
    den = fx.Float32(1.0) + exp
    return fx.Float32(fx.rocdl.rcp(fx.Float32.ir_type, den.ir_value()))


@flyc.kernel
def _hc_gated_wmma(
    a: fx.Tensor,
    b: fx.Tensor,
    x: fx.Tensor,
    y: fx.Tensor,
    BM: fx.Constexpr,
    N: fx.Constexpr,
    BK: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    GM: fx.Constexpr,
    BC: fx.Constexpr,
    S: fx.Constexpr,
    ACT: fx.Constexpr,
    EARLY: fx.Constexpr,
):
    groups = 2048 // N
    gid = fx.block_idx.x
    lane = fx.thread_idx.x
    row = gid // (GM * groups) * GM + gid % GM
    col = gid // GM % groups
    BN = 4 * N
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (BM, BK))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (N, BK))
    xb = fx.rocdl.make_buffer_tensor(x, max_size=False)
    xv = fx.flat_divide(xb, (BM, N))
    layout = fx.flat_divide(xb, (BM, BN))
    yv = fx.flat_divide(fx.rocdl.make_buffer_tensor(y, max_size=False), (BM, N))
    out = fx.slice(yv, (None, None, row, col))

    @fx.struct
    class Shared:
        lhs: fx.Array[fx.BFloat16, BM * BK, 16]
        rhs: fx.Array[fx.BFloat16, BN * BK, 16]

    shared = fx.SharedAllocator().allocate(Shared).peek()
    sa = fx.slice(shared.lhs.view(_shared_layout(BM, BK, BK, -1, 1)), (0, None, None))
    sb = fx.slice(shared.rhs.view(_shared_layout(BN, BK, BK, -1, 1)), (0, None, None))
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        if fx.const_expr(WM * WN > 1):
            fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    threads = fx.make_ordered_layout((WM * WN * 32 // (BK // 8), BK // 8), (1, 0))
    values = fx.make_ordered_layout((1, 8), (1, 0))
    tile, tv = fx.make_layout_tv(threads, values)

    def plan(atom):
        return fx.make_tiled_copy(atom, tv, tile).get_slice(lane)

    copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(BC), fx.BFloat16)
    da = plan(copy).partition_D(sa)
    db = plan(copy).partition_D(sb)
    fa, fb = fx.make_fragment_like(da), fx.make_fragment_like(db)
    pa, pb = plan(load_a), plan(load_b)
    ra, rb = pa.retile(fa), pb.retile(fb)

    def prefetch(step):
        bv0 = fx.slice(bv, (None, None, col, step))
        order = fx.make_layout(((N, 4, 1), BK), ((256, 2048 * 256, N * 256), 1))
        weights = fx.make_view(fx.get_iter(bv0), order)
        fx.copy(load_b, pb.partition_S(weights), rb)
        inputs = fx.slice(av, (None, None, row, step))
        fx.copy(load_a, pa.partition_S(inputs), ra)

    def publish():
        if fx.const_expr(ACT):
            for i in fx.range_constexpr(fx.size(fa.shape).to_py_value()):
                val = fx.Float32(fa[i].to(fx.Float32)) * fx.Float32(0.25)
                fa[i] = (val * _sigmoid(val)).to(fx.BFloat16)
        fx.copy(copy, fa, da)
        fx.copy(copy, fb, db)
        sync()

    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((WM, WN, 1), (1, WM, 0)))
    thr = mma.thr_slice(lane)
    ta, tb = fx.flat_divide(sa, (BM, 16)), fx.flat_divide(sb, (BN, 16))
    a_reg = thr.make_fragment_A(fx.slice(ta, (None, None, 0, 0)))
    b_reg = thr.make_fragment_B(fx.slice(tb, (None, None, 0, 0)))
    ac = fx.make_tiled_copy_A(copy, mma).get_slice(lane)
    bc = fx.make_tiled_copy_B(copy, mma).get_slice(lane)
    a_dst, b_dst = ac.retile(a_reg), bc.retile(b_reg)
    # All four residual slices have the same C ownership as the gate columns.
    virtual = fx.slice(layout, (None, None, row, 0))
    acc = thr.make_fragment_C(virtual)
    acc.fill(0)
    mix = thr.make_fragment_C(out)
    mix.fill(0)
    xfrag = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
    read = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), fx.BFloat16)
    src = fx.make_tiled_copy_C(read, mma).get_slice(lane)

    def read_x():
        base = fx.slice(xv, (None, None, row, col))
        order = fx.make_layout((BM, (N, 4, 1)), (8192, (1, 2048, N)))
        xtile = fx.make_view(fx.get_iter(base), order)
        fx.copy(read, src.partition_S(xtile), src.retile(xfrag))

    def fetch(j):
        fx.copy(copy, ac.partition_S(fx.slice(ta, (None, None, 0, j))), a_dst)
        fx.copy(copy, bc.partition_S(fx.slice(tb, (None, None, 0, j))), b_dst)

    def compute():
        for j in fx.range_constexpr(BK // 16):
            fetch(j)
            fx.gemm(atom, acc, a_reg, b_reg, acc)
            if fx.const_expr(S == 1 and j + 1 < BK // 16):
                fx.rocdl.sched_barrier(0)

    prefetch(0)
    publish()
    for step in range(256 // BK - 1):
        prefetch(step + 1)
        compute()
        sync()
        publish()
    if fx.const_expr(EARLY):
        read_x()
    compute()
    if fx.const_expr(not EARLY):
        read_x()
    # The standalone projection writes BF16 before sigmoid. Preserve that
    # rounding and the reference's stream order, including the final /4.
    slots = fx.size(mix.shape).to_py_value()
    result = fx.make_rmem_tensor(mix.layout, fx.BFloat16)
    for j in fx.range_constexpr(4):
        for i in fx.range_constexpr(slots):
            gate = acc[i + j * slots].to(fx.BFloat16).to(fx.Float32)
            v = xfrag[i + j * slots].to(fx.Float32)
            mix[i] = fx.Float32(fx.math.fma(_sigmoid(gate), v, mix[i]))
    for i in fx.range_constexpr(slots):
        result[i] = (mix[i] * fx.Float32(0.25)).to(fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(3), fx.BFloat16)
    dest = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    fx.copy(store, dest.retile(result), dest.partition_D(out))


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    x: fx.Tensor,
    y: fx.Tensor,
    BM: fx.Constexpr,
    N: fx.Constexpr,
    BK: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    GM: fx.Constexpr,
    BC: fx.Constexpr,
    S: fx.Constexpr,
    ACT: fx.Constexpr,
    EARLY: fx.Constexpr,
    stream: fx.Stream,
):
    m = fx.get_scalar(a.shape[0])
    _hc_gated_wmma(a, b, x, y, BM, N, BK, WM, WN, GM, BC, S, ACT, EARLY).launch(
        grid=(fx.ceildiv(m, BM) * (2048 // N), 1, 1),
        block=(32 * WM * WN, 1, 1),
        stream=stream,
    )


def parameters(m, c):
    bm, n, bk, wm, wn = c.tile_m, c.channels, c.stage_k, c.waves_m, c.waves_n
    if not (
        1 <= m <= 65536
        and bm in (16, 32, 48, 64, 128)
        and n in (16, 32, 64)
        and bk in (32, 64, 128)
        and wm in (1, 2, 4, 8)
        and wn in (1, 2, 4)
        and not bm % (16 * wm)
        and not n % (16 * wn)
        and wm * wn <= 16
        and (bm + 4 * n) * bk <= 32768
    ):
        raise ValueError("Invalid HC tile")
    height = 32 * wm * wn // (bk // 8)
    if (
        bm % height
        or (4 * n) % height
        or c.group_m not in (1, 2, 4, 8)
        or ((m + bm - 1) // bm) % c.group_m
        or c.cache not in range(7)
        or c.schedule not in (0, 1)
        or type(c.silu) is not bool
        or type(c.early_x) is not bool
    ):
        raise ValueError("Invalid HC copy schedule")
    return (
        bm,
        n,
        bk,
        wm,
        wn,
        c.group_m,
        c.cache,
        c.schedule,
        int(c.silu),
        int(c.early_x),
    )


_PLANS = {}


@cache
def _arch(device):
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]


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
