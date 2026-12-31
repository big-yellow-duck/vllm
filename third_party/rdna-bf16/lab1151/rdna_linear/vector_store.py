"""gfx1151 WMMA with two or four adjacent BF16 outputs per lane."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from .execute import _arch, execute, projection_shape, slabs


@dataclass(frozen=True)
class VectorStoreConfig:
    """Interleave B at the global read, the LDS write, or pair via DPP."""

    group_m: int = 1
    store_cache: int = 3
    permute_load: bool = False
    exchange: bool = False
    group_tile_m: int = 64
    stage_k: int = 64
    specialize: int = 2


@flyc.kernel
def _wmma_vector_store(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    GM: fx.Constexpr,
    CACHE: fx.Constexpr,
    PERMUTE_LOAD: fx.Constexpr,
    PAIR: fx.Constexpr,
    BM: fx.Constexpr,
    BK: fx.Constexpr,
):
    n = fx.get_scalar(b.shape[0])
    k = fx.get_scalar(a.shape[1])
    lane = fx.thread_idx.x
    WM = BM // 32
    group = fx.block_idx.x // (GM * fx.ceildiv(n, 128))
    row = group * GM + fx.block_idx.x % GM
    block = (fx.block_idx.x // GM) % fx.ceildiv(n, 128)
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (BM, BK))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (128, BK))
    cv = fx.flat_divide(fx.rocdl.make_buffer_tensor(c, max_size=False), (BM, 128))
    out = fx.slice(cv, (None, None, row, block))

    @fx.struct
    class Shared:
        a: fx.Array[fx.BFloat16, BM * BK, 16]
        b: fx.Array[fx.BFloat16, 128 * BK, 16]

    shared = fx.SharedAllocator().allocate(Shared).peek()
    swizzle = fx.static(fx.SwizzleType.get(BK.bit_length() - 4, 3, 3))

    def layout(rows):
        flat = fx.make_layout((1, rows, BK), (rows * BK, BK, 1))
        return fx.make_composed_layout(swizzle, 0, flat)

    sa = fx.slice(shared.a.view(layout(BM)), (0, None, None))
    sb = fx.slice(shared.b.view(layout(128)), (0, None, None))
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    threads = fx.make_ordered_layout((64 * WM // (BK // 8), BK // 8), (1, 0))
    values = fx.make_ordered_layout((1, 8), (1, 0))
    tile, tv = fx.make_layout_tv(threads, values)

    def plan(atom):
        return fx.make_tiled_copy(atom, tv, tile).get_slice(lane)

    copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    da = plan(copy).partition_D(sa)
    if fx.const_expr(PERMUTE_LOAD or PAIR):
        db = plan(copy).partition_D(sb)
    else:
        # Store B row 4*r+j in LDS row r+32*j. During WMMA, each lane's
        # four N fragments then accumulate neighboring output columns.
        inverse = fx.make_layout(((4, 32, 1), BK), ((32 * BK, BK, 128 * BK), 1))
        dest = shared.b.view(fx.make_composed_layout(swizzle, 0, inverse))
        db = plan(copy).partition_D(dest)
    fa, fb = fx.make_fragment_like(da), fx.make_fragment_like(db)
    source = plan(load)
    ra, rb = source.retile(fa), source.retile(fb)

    def prefetch(step):
        weights = fx.slice(bv, (None, None, block, step))
        if fx.const_expr(PERMUTE_LOAD):
            pitch = fx.get_scalar(b.stride[0])
            order = fx.make_layout(
                ((32, 4, 1), BK), ((pitch * 4, pitch, pitch * 128), 1)
            )
            weights = fx.make_view(fx.get_iter(weights), order)
        fx.copy(load, source.partition_S(weights), rb)
        inputs = fx.slice(av, (None, None, row, step))
        fx.copy(load, source.partition_S(inputs), ra)

    def publish():
        fx.copy(copy, fa, da)
        fx.copy(copy, fb, db)
        sync()

    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    wave_tile = fx.make_layout((WM, 2, 1), (1, WM, 0))
    if fx.const_expr(PAIR):
        perm = fx.make_layout((16, 2, 2), (1, 32, 16))
        mma = fx.make_tiled_mma(atom, wave_tile, permutation=(None, perm, None))
    else:
        mma = fx.make_tiled_mma(atom, wave_tile)
    thr = mma.thr_slice(lane)
    ta, tb = fx.flat_divide(sa, (BM, 16)), fx.flat_divide(sb, (128, 16))
    a_reg = thr.make_fragment_A(fx.slice(ta, (None, None, 0, 0)))
    b_reg = thr.make_fragment_B(fx.slice(tb, (None, None, 0, 0)))
    ac = fx.make_tiled_copy_A(copy, mma).get_slice(lane)
    bc = fx.make_tiled_copy_B(copy, mma).get_slice(lane)
    a_dst, b_dst = ac.retile(a_reg), bc.retile(b_reg)
    acc = thr.make_fragment_C(out)
    acc.fill(0)

    def compute():
        for j in fx.range_constexpr(BK // 16):
            fx.copy(copy, ac.partition_S(fx.slice(ta, (None, None, 0, j))), a_dst)
            fx.copy(copy, bc.partition_S(fx.slice(tb, (None, None, 0, j))), b_dst)
            fx.gemm(atom, acc, a_reg, b_reg, acc)

    prefetch(0)
    publish()
    for step in range(k // BK - 1):
        prefetch(step + 1)
        compute()
        sync()
        publish()
    compute()

    # gfx11 alternates even and odd rows across the two half-waves.
    row0 = (lane // 32 % WM) * 16 + lane % 32 // 16
    V = 2 if PAIR else 4
    if fx.const_expr(PAIR):
        tile = (lane // 32 // WM) * 2 + lane % 2
        vector = tile * 8 + lane % 16 // 2
    else:
        vector = (lane // 32 // WM) * 16 + lane % 16
    slices = fx.flat_divide(out, (1, V))
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * V, CACHE), fx.BFloat16)
    for tn in fx.range_constexpr(0, 4, V):
        for tm in fx.range_constexpr(2):
            for i in fx.range_constexpr(8):
                data = fx.make_rmem_tensor(V, fx.BFloat16)
                for j in fx.range_constexpr(V):
                    data[j] = acc[(i, tm, tn + j)].to(fx.BFloat16)
                if fx.const_expr(PAIR):
                    # Exchange pairs across adjacent lanes, selecting the
                    # first N fragment in even lanes and the second in odd.
                    words = data.load().bitcast(fx.Uint32)
                    pair = fx.make_rmem_tensor(1, fx.Uint32)
                    select = (lane % 2 == 0).select(
                        fx.Int32(0x05040100), fx.Int32(0x03020706)
                    )
                    own = fx.Uint32(words[0])
                    bits = own.ir_value()
                    other = fx.Uint32(
                        fx.rocdl.update_dpp(bits.type, bits, bits, 0xB1, 15, 15, True)
                    )
                    pair[0] = fx.Uint32(fx.rocdl.perm_b32(other, own, select))
                    packed = fx.make_rmem_tensor(V, fx.BFloat16)
                    packed.store(pair.load().bitcast(fx.BFloat16))
                else:
                    packed = data
                dst = fx.slice(
                    slices,
                    (0, None, row0 + tm * 16 * WM + 2 * i, vector + tn * (32 // V)),
                )
                fx.copy(store, packed, dst)


@flyc.jit
def _launch_vector_store(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    GM: fx.Constexpr,
    CACHE: fx.Constexpr,
    PERMUTE_LOAD: fx.Constexpr,
    PAIR: fx.Constexpr,
    BM: fx.Constexpr,
    BK: fx.Constexpr,
    stream: fx.Stream,
):
    m, n = fx.get_scalar(a.shape[0]), fx.get_scalar(b.shape[0])
    _wmma_vector_store(a, b, c, GM, CACHE, PERMUTE_LOAD, PAIR, BM, BK).launch(
        grid=(fx.ceildiv(m, BM) * fx.ceildiv(n, 128), 1, 1),
        block=(2 * BM, 1, 1),
        stream=stream,
    )


def matmul_vector_store(a, b, config: VectorStoreConfig):
    m, n, k = projection_shape(a, b)
    if a.is_cuda and _arch(a.device) != "gfx1151":
        raise ValueError("This wave32 layout is validated only on gfx1151")
    bm, bk = config.group_tile_m, config.stage_k
    if bm not in (64, 128) or bk not in (32, 64) or m % bm or n % 128 or k % bk:
        raise ValueError("Vector stores require complete WMMA tiles")
    if (
        config.group_m not in (1, 2, 4, 8)
        or config.store_cache not in (0, 3)
        or not isinstance(config.permute_load, bool)
        or not isinstance(config.exchange, bool)
        or config.specialize not in (0, 2)
        or (config.exchange and config.permute_load)
    ):
        raise ValueError("Invalid vector-store traversal or cache policy")
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for tensors in slabs(a, b, out, bm, 128):
            gm = config.group_m
            while (len(tensors[0]) // bm) % gm:
                gm -= 1
            execute(
                _launch_vector_store,
                tensors,
                (
                    gm,
                    config.store_cache,
                    int(config.permute_load),
                    int(config.exchange),
                    bm,
                    bk,
                ),
                stream,
                128,
                bk,
                config=config if tensors[2] is out else None,
                specialize=config.specialize,
            )
    return out
