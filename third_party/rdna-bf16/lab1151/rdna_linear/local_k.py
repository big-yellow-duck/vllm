"""Split K within one workgroup and reduce FP32 fragments in LDS."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from .execute import execute, projection_shape, slabs
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu


@dataclass(frozen=True)
class LocalKConfig:
    group_tile_m: int = 16
    group_tile_n: int = 16
    stage_k: int = 256
    waves_k: int = 4
    right_cache_modifier: int = 0
    contiguous: int = 1


@dataclass(frozen=True)
class SpreadConfig(LocalKConfig):
    """Separate the reduction among waves and store complete K16 fragments.

    A partial final N tile is permitted. Row ordering and cyclic K displacement
    control cache locality for low-N projections such as GDN BA or HC down.
    """

    store_cache: int = 3
    left_cache_modifier: int = 0
    transpose: int = 0
    shift: int = 0
    distributed = 1


@flyc.kernel
def _local_k(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    B_CACHE: fx.Constexpr,
    CONTIGUOUS: fx.Constexpr,
    WK: fx.Constexpr,
    DIST: fx.Constexpr,
    CC: fx.Constexpr,
    ACT: fx.Constexpr,
    TRANS: fx.Constexpr,
    ROT: fx.Constexpr,
    COUNT_K: fx.Constexpr,
    GUARD: fx.Constexpr,
):
    m = fx.get_scalar(a.shape[0])
    k = fx.get_scalar(a.shape[1])
    lane = fx.thread_idx.x % 32
    part = fx.thread_idx.x // 32
    n = fx.get_scalar(b.shape[0])
    if fx.const_expr(TRANS):
        block = fx.block_idx.x % fx.ceildiv(n, BN)
        row = fx.block_idx.x // fx.ceildiv(n, BN)
    else:
        row = fx.block_idx.x % fx.ceildiv(m, BM)
        block = fx.block_idx.x // fx.ceildiv(m, BM)
    a_global_view = fx.rocdl.make_buffer_tensor(a, max_size=False)
    b_global_view = fx.rocdl.make_buffer_tensor(b, max_size=False)
    c_global_view = fx.rocdl.make_buffer_tensor(c, max_size=False)
    # B is already stored as (N, K). Both operands advance along contiguous K.
    a_global_block_tiles = fx.flat_divide(a_global_view, (BM, 16))
    b_global_block_tiles = fx.flat_divide(b_global_view, (BN, 16))
    c_global_block_tiles = fx.flat_divide(c_global_view, (BM, BN))
    c_global_block_view = fx.slice(c_global_block_tiles, (None, None, row, block))

    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(ACT), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(B_CACHE), fx.BFloat16)
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 0, 0)))
    thread_mma = mma.thr_slice(lane)
    a_global_block_view = fx.slice(a_global_block_tiles, (None, None, row, 0))
    b_global_block_view = fx.slice(b_global_block_tiles, (None, None, block, 0))
    a_register_fragment = thread_mma.make_fragment_A(a_global_block_view)
    b_register_fragment = thread_mma.make_fragment_B(b_global_block_view)
    a_thread_copy = fx.make_tiled_copy_A(load_a, mma).get_slice(lane)
    b_thread_copy = fx.make_tiled_copy_B(load_b, mma).get_slice(lane)
    a_mma_destination = a_thread_copy.retile(a_register_fragment)
    b_mma_destination = b_thread_copy.retile(b_register_fragment)
    acc = thread_mma.make_fragment_C(c_global_block_view)
    acc.fill(0)

    # Each K16 fragment belongs to exactly one wave.
    def compute(step):
        for u in fx.range_constexpr(BK // 16 // WK):
            if fx.const_expr(CONTIGUOUS == 0):
                tile = step * (BK // 16) + u * WK + part
            else:
                tile = step * (BK // 16) + part * (BK // 16 // WK) + u
            a_global_mma_view = fx.slice(a_global_block_tiles, (None, None, row, tile))
            b_global_mma_view = fx.slice(
                b_global_block_tiles, (None, None, block, tile)
            )
            fx.copy(
                load_b, b_thread_copy.partition_S(b_global_mma_view), b_mma_destination
            )
            fx.copy(
                load_a, a_thread_copy.partition_S(a_global_mma_view), a_mma_destination
            )
            fx.gemm(atom, acc, a_register_fragment, b_register_fragment, acc)

    for step in range(k // BK):
        if fx.const_expr(ROT):
            compute((step + fx.block_idx.x * ROT) % COUNT_K)
        else:
            compute(step)
    # Store adjacent FP32 quartets for the same lane in each wave.
    COUNT = BM * BN // 32

    @fx.struct
    class Shared:
        partial: fx.Array[fx.Float32, BM * BN * WK, 16]

    lds = fx.SharedAllocator().allocate(Shared).peek()
    c_lds_block_view = lds.partial.view(
        fx.make_layout((4, 32, COUNT // 4, WK), (1, 4, 128, BM * BN))
    )
    lds_spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    c_register_partial_fragment = fx.make_rmem_tensor(4, fx.Float32)
    copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
    if fx.const_expr(DIST == 0):
        for q in fx.range_constexpr(COUNT // 4):
            for i in fx.range_constexpr(4):
                c_register_partial_fragment[i] = acc[4 * q + i]
            fx.copy(
                copy,
                c_register_partial_fragment,
                fx.slice(c_lds_block_view, (None, lane, q, part)),
            )
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
        if part == 0:
            for src_wave in fx.range_constexpr(WK - 1):
                for q in fx.range_constexpr(COUNT // 4):
                    fx.copy(
                        copy,
                        fx.slice(c_lds_block_view, (None, lane, q, src_wave + 1)),
                        c_register_partial_fragment,
                    )
                    for i in fx.range_constexpr(4):
                        acc[4 * q + i] = acc[4 * q + i] + c_register_partial_fragment[i]
            c_register_fragment = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
            for slot in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
                c_register_fragment[slot] = acc[slot].to(fx.BFloat16)
            store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(CC), fx.BFloat16)
            c_global_copy = fx.make_tiled_copy_C(store, mma).get_slice(lane)
            src = c_global_copy.retile(c_register_fragment)
            dst = c_global_copy.partition_D(c_global_block_view)
            fx.copy(store, src, dst)

    else:
        # Write each native 16x16 WMMA result into its own pair of LDS stripes.
        # Wave q reduces and writes tile q, spreading the epilogue over waves.
        TM = BM // 16
        TN = BN // 16
        TILES = TM * TN
        for j in fx.range_constexpr(TN):
            for i in fx.range_constexpr(TM):
                for half in fx.range_constexpr(2):
                    for p in fx.range_constexpr(4):
                        c_register_partial_fragment[p] = acc[(half * 4 + p, i, j)]
                    index = (j * TM + i) * 2 + half
                    fx.copy(
                        copy,
                        c_register_partial_fragment,
                        fx.slice(c_lds_block_view, (None, lane, index, part)),
                    )
        fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)

        def reduce_parts():
            mini = fx.flat_divide(c_global_view, (16, 16))
            store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(CC), fx.BFloat16)
            c_global_copy = fx.make_tiled_copy_C(store, mma).get_slice(lane)
            for t in fx.range_constexpr(max(1, TILES // WK)):
                which = part + t * WK
                dst = fx.slice(
                    mini, (None, None, row * TM + which % TM, block * TN + which // TM)
                )
                partial = thread_mma.make_fragment_C(dst)
                partial.fill(0)
                for src_wave in fx.range_constexpr(WK):
                    for half in fx.range_constexpr(2):
                        index = which * 2 + half
                        fx.copy(
                            copy,
                            fx.slice(c_lds_block_view, (None, lane, index, src_wave)),
                            c_register_partial_fragment,
                        )
                        for p in fx.range_constexpr(4):
                            slot = 4 * half + p
                            partial[slot] = (
                                partial[slot] + c_register_partial_fragment[p]
                            )
                result = fx.make_rmem_tensor(partial.layout, fx.BFloat16)
                for slot in fx.range_constexpr(8):
                    result[slot] = partial[slot].to(fx.BFloat16)
                # Keep the ThrCopy object outside the runtime branch.
                # Only its partitioned tensors need to cross that boundary.
                src_tile = c_global_copy.retile(result)
                dst_tile = c_global_copy.partition_D(dst)
                if fx.const_expr(GUARD):
                    if block * TN + which // TM < n // 16:
                        fx.copy(store, src_tile, dst_tile)
                else:
                    fx.copy(store, src_tile, dst_tile)

        if part < TILES:
            reduce_parts()


@flyc.jit
def _launch_local_k(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    B_CACHE: fx.Constexpr,
    CONTIGUOUS: fx.Constexpr,
    WK: fx.Constexpr,
    DIST: fx.Constexpr,
    CC: fx.Constexpr,
    ACT: fx.Constexpr,
    TRANS: fx.Constexpr,
    ROT: fx.Constexpr,
    COUNT_K: fx.Constexpr,
    GUARD: fx.Constexpr,
    stream: fx.Stream,
):
    m = fx.get_scalar(a.shape[0])
    n = fx.get_scalar(b.shape[0])
    _local_k(
        a,
        b,
        c,
        BM,
        BN,
        BK,
        B_CACHE,
        CONTIGUOUS,
        WK,
        DIST,
        CC,
        ACT,
        TRANS,
        ROT,
        COUNT_K,
        GUARD,
    ).launch(
        grid=(fx.ceildiv(m, BM) * (fx.ceildiv(n, BN)), 1, 1),
        block=(32 * WK, 1, 1),
        stream=stream,
    )


def matmul_local_k(a, b, config: LocalKConfig):
    """Split K among waves and store the reduced result once."""
    m, n, k = projection_shape(a, b)
    bm, bn, bk, wk = (
        config.group_tile_m,
        config.group_tile_n,
        config.stage_k,
        config.waves_k,
    )
    dist = getattr(config, "distributed", 0)
    cc = getattr(config, "store_cache", 3)
    act = getattr(config, "left_cache_modifier", 0)
    trans = getattr(config, "transpose", 0)
    rot = getattr(config, "shift", 0)
    if (
        bm not in (16, 32, 64)
        or bn not in (16, 32, 64)
        or wk not in (2, 4, 8, 16)
        or config.right_cache_modifier not in range(7)
        or config.contiguous not in (0, 1)
        or trans not in (0, 1)
        or rot not in (0, 1, 3)
        or act not in range(7)
        or cc not in range(7)
        or bk not in (32, 64, 128, 256, 512, 1024)
        or bk % (16 * wk)
        or bm * bn * wk * 4 > 65536
        or (bm + bn) * bk // wk > 8192
    ):
        raise ValueError("Invalid split or LDS footprint")
    if n % (16 if dist else bn) or k % bk:
        raise ValueError("Local K requires complete N and K tiles")
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    constants = (
        bm,
        bn,
        bk,
        config.right_cache_modifier,
        config.contiguous,
        wk,
        dist,
        cc,
        act,
        trans,
        rot,
        k // bk if rot else 0,
        int(n % bn != 0),
    )
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        for tensors in slabs(a, b, out, bm, bn):
            execute(
                _launch_local_k,
                tensors,
                constants,
                stream,
                min(n & -n, bn),
                bk,
                config=config if tensors[2] is out else None,
            )
    return out
