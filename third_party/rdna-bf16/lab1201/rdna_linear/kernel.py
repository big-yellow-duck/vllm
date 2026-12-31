"""RDNA 4 BF16 skinny GEMM with contiguous [N, K] checkpoint weights."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu

from .execute import remember_single_slab


@dataclass(frozen=True)
class Config:
    group_tile_m: int = 16
    group_tile_n: int = 32
    stage_k: int = 512
    right_cache_modifier: int = 1
    left_cache_modifier: int = 0
    pad: int = 8
    waves_m: int = 1
    waves_n: int = 2
    group_m: int = 8
    store_cache: int = 3


@flyc.kernel
def _skinny(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    total_n: fx.Constexpr,
    first_col: fx.Constexpr,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    A_CACHE: fx.Constexpr,
    B_CACHE: fx.Constexpr,
    C_CACHE: fx.Constexpr,
    PAD: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    GM: fx.Constexpr,
):
    WAVES = WM * WN
    THREADS = WAVES * 32
    PITCH = BK + PAD
    lane = fx.thread_idx.x
    group = fx.block_idx.x // (GM * (fx.ceildiv(n, BN)))
    row = group * GM + fx.block_idx.x % GM
    block = (fx.block_idx.x // GM) % (fx.ceildiv(n, BN))
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_buffer = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_buffer = fx.rocdl.make_buffer_tensor(c, max_size=False)

    # B is already stored as (N, K). Both operands advance along contiguous K.
    a_global_view = fx.make_view(fx.get_iter(a_buffer), fx.make_layout((m, k), (k, 1)))
    b_global_view = fx.make_view(fx.get_iter(b_buffer), fx.make_layout((n, k), (k, 1)))
    c_global_view = fx.make_view(
        fx.get_iter(c_buffer), fx.make_layout((m, total_n), (total_n, 1))
    )
    a_global_block_tiles = fx.flat_divide(a_global_view, (BM, BK))
    b_global_block_tiles = fx.flat_divide(b_global_view, (BN, BK))
    c_global_block_tiles = fx.flat_divide(c_global_view, (BM, BN))
    c_global_block_view = fx.slice(
        c_global_block_tiles, (None, None, row, block + first_col // BN)
    )

    @fx.struct
    class Shared:
        a: fx.Array[fx.BFloat16, BM * PITCH, 16]
        b: fx.Array[fx.BFloat16, BN * PITCH, 16]

    lds = fx.SharedAllocator().allocate(Shared).peek()
    a_lds_block_view = lds.a.view(fx.make_layout((BM, BK), (PITCH, 1)))
    b_lds_block_view = lds.b.view(fx.make_layout((BN, BK), (PITCH, 1)))
    lds_spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

    # Every thread fetches eight adjacent BF16 values per copy.
    thread_layout = fx.make_ordered_layout((THREADS // (BK // 8), BK // 8), (1, 0))
    value_layout = fx.make_ordered_layout((1, 8), (1, 0))
    copy_tile, copy_tv = fx.make_layout_tv(thread_layout, value_layout)

    def copy_plan(atom):
        return fx.make_tiled_copy(atom, copy_tv, copy_tile).get_slice(lane)

    write = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    read = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(A_CACHE), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(B_CACHE), fx.BFloat16)
    a_lds_destination = copy_plan(write).partition_D(a_lds_block_view)
    b_lds_destination = copy_plan(write).partition_D(b_lds_block_view)
    a_register_fragment = fx.make_fragment_like(a_lds_destination)
    b_register_fragment = fx.make_fragment_like(b_lds_destination)
    a_global_copy = copy_plan(load_a)
    b_global_copy = copy_plan(load_b)
    a_register_destination = a_global_copy.retile(a_register_fragment)
    b_register_destination = b_global_copy.retile(b_register_fragment)

    def prefetch(step):
        a_global_block_view = fx.slice(a_global_block_tiles, (None, None, row, step))
        b_global_block_view = fx.slice(b_global_block_tiles, (None, None, block, step))
        fx.copy(
            load_b,
            b_global_copy.partition_S(b_global_block_view),
            b_register_destination,
        )
        fx.copy(
            load_a,
            a_global_copy.partition_S(a_global_block_view),
            a_register_destination,
        )

    def publish():
        fx.copy(write, a_register_fragment, a_lds_destination)
        fx.copy(write, b_register_fragment, b_lds_destination)
        sync()

    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((WM, WN, 1), (1, WM, 0)))
    thread_mma = mma.thr_slice(lane)
    a_lds_block_tiles = fx.flat_divide(a_lds_block_view, (BM, 16))
    b_lds_block_tiles = fx.flat_divide(b_lds_block_view, (BN, 16))
    a_register_mma_fragment = thread_mma.make_fragment_A(
        fx.slice(a_lds_block_tiles, (None, None, 0, 0))
    )
    b_register_mma_fragment = thread_mma.make_fragment_B(
        fx.slice(b_lds_block_tiles, (None, None, 0, 0))
    )
    a_lds_copy = fx.make_tiled_copy_A(read, mma).get_slice(lane)
    b_lds_copy = fx.make_tiled_copy_B(read, mma).get_slice(lane)
    a_mma_destination = a_lds_copy.retile(a_register_mma_fragment)
    b_mma_destination = b_lds_copy.retile(b_register_mma_fragment)
    acc = thread_mma.make_fragment_C(c_global_block_view)
    acc.fill(0)

    def compute():
        for step in fx.range_constexpr(BK // 16):
            a_lds_mma_view = fx.slice(a_lds_block_tiles, (None, None, 0, step))
            b_lds_mma_view = fx.slice(b_lds_block_tiles, (None, None, 0, step))
            fx.copy(read, a_lds_copy.partition_S(a_lds_mma_view), a_mma_destination)
            fx.copy(read, b_lds_copy.partition_S(b_lds_mma_view), b_mma_destination)
            fx.gemm(atom, acc, a_register_mma_fragment, b_register_mma_fragment, acc)

    prefetch(0)
    publish()
    for step in range(k // BK - 1):
        prefetch(step + 1)
        compute()
        sync()
        publish()
    compute()
    c_register_fragment = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
    for slot in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
        c_register_fragment[slot] = acc[slot].to(fx.BFloat16)
    # N can end halfway through the last tile on a TP2 shard.
    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(C_CACHE), fx.BFloat16)
    c_global_copy = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    src = c_global_copy.retile(c_register_fragment)
    dst = c_global_copy.partition_D(c_global_block_view)
    if fx.const_expr(n % BN != 0):
        indices = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((m, n))
        )
        tiles = fx.flat_divide(indices, (BM, BN))
        coords = c_global_copy.partition_D(fx.slice(tiles, (None, None, row, block)))
        if block < n // BN:
            fx.copy(store, src, dst)
        else:
            values = fx.size(coords.shape[0]).to_py_value()
            rows = fx.size(coords.shape[1]).to_py_value()
            cols = fx.size(coords.shape[2]).to_py_value()
            pred = fx.make_rmem_tensor(
                fx.make_layout(
                    ((1, values), rows, cols), ((0, 1), values, values * rows)
                ),
                fx.Boolean,
            )
            for z in fx.range_constexpr(cols):
                for y in fx.range_constexpr(rows):
                    for x in fx.range_constexpr(values):
                        pred[(x, y, z)] = fx.get_scalar(coords[(x, y, z)][1]) < n
            fx.copy(store, src, dst, pred=pred)
    else:
        fx.copy(store, src, dst)


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    total_n: fx.Constexpr,
    first_col: fx.Constexpr,
    m: fx.Constexpr,
    n: fx.Constexpr,
    k: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    A_CACHE: fx.Constexpr,
    B_CACHE: fx.Constexpr,
    C_CACHE: fx.Constexpr,
    PAD: fx.Constexpr,
    WM: fx.Constexpr,
    WN: fx.Constexpr,
    GM: fx.Constexpr,
    stream: fx.Stream,
):
    _skinny(
        a,
        b,
        c,
        total_n,
        first_col,
        m,
        n,
        k,
        BM,
        BN,
        BK,
        A_CACHE,
        B_CACHE,
        C_CACHE,
        PAD,
        WM,
        WN,
        GM,
    ).launch(
        grid=(fx.ceildiv(m, BM) * (fx.ceildiv(n, BN)), 1, 1),
        block=(32 * WM * WN, 1, 1),
        stream=stream,
    )


# Every tensor below is contiguous. Exact slab dimensions, pitch and traversal
# are constexprs. Runtime pointers and the current stream remain dynamic.
_COMPILED_STATIC = {}


def matmul_bf16(a, b, c):
    """Launch one or more buffer-bounded GEMMs with no repacking."""
    m, k = a.shape
    n = b.shape[0]
    bm, bn, bk = c.group_tile_m, c.group_tile_n, c.stage_k
    if (
        a.dtype != torch.bfloat16
        or b.dtype != a.dtype
        or b.shape[1] != k
        or not a.is_cuda
        or a.device != b.device
    ):
        raise ValueError("Expected matching BF16 [M,K] and [N,K] tensors on one GPU")
    if (
        not a.is_contiguous()
        or not b.is_contiguous()
        or a.data_ptr() % 16
        or b.data_ptr() % 16
    ):
        raise ValueError("Expected aligned contiguous inputs")
    if (
        min(m, n, k, bm, bn, bk, c.waves_m, c.waves_n, c.group_m) < 1
        or bk % 16
        or c.pad % 8
        or c.pad < 0
        or c.store_cache not in range(7)
        or c.waves_m * c.waves_n not in (1, 2, 4, 8)
        or min(c.left_cache_modifier, c.right_cache_modifier) < 0
        or max(c.left_cache_modifier, c.right_cache_modifier) > 6
    ):
        raise ValueError("Invalid tile, staging pitch or cache modifier")
    if k % bk or bm % (16 * c.waves_m) or bn % (16 * c.waves_n):
        raise ValueError("Unsupported tile geometry")
    threads = 32 * c.waves_m * c.waves_n
    if (
        threads % (bk // 8)
        or bm % (threads // (bk // 8))
        or bn % (threads // (bk // 8))
        or 2 * (bm + bn) * (bk + c.pad) > 65536
    ):
        raise ValueError("Invalid cooperative copy or LDS size")
    # Slice both axes to keep each buffer below 2 GiB. The destination
    # keeps its original row pitch when splitting the weight by columns.
    limit = (2**30) - 1
    if max(n, k) > limit:
        raise ValueError("Single row exceeds the buffer range")
    slab_m = 1 << ((limit // max(n, k)).bit_length() - 1)
    slab_n = limit // k // bn * bn
    if not slab_m or not slab_n:
        raise ValueError("Tile exceeds buffer range")
    with torch.cuda.device(a.device):
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
        stream = fx.Stream(torch.cuda.current_stream())
        for start in range(0, m, slab_m):
            x = a if m <= slab_m else a[start : start + slab_m]
            y = out if m <= slab_m else out[start : start + slab_m]
            tiles = (len(x) + bm - 1) // bm
            group = min(tiles, c.group_m)
            while tiles % group:
                group -= 1
            for col in range(0, n, slab_n):
                w = b if n <= slab_n else b[col : col + slab_n]
                args = (
                    n,
                    col,
                    len(x),
                    len(w),
                    k,
                    bm,
                    bn,
                    bk,
                    c.left_cache_modifier,
                    c.right_cache_modifier,
                    c.store_cache,
                    c.pad,
                    c.waves_m,
                    c.waves_n,
                    group,
                )
                key = (a.device, args)
                compiled = _COMPILED_STATIC.get(key)
                if compiled is None:
                    compiled = flyc.compile(
                        _launch, x, w, y, *args, stream, compile_only=True
                    )
                    _COMPILED_STATIC[key] = compiled
                compiled(x, w, y, *args, stream)
                if x is a and w is b and y is out:
                    remember_single_slab(a, b, c, compiled, args)
    return out
