"""Exercise 8-row HC tails with bounded A reads and C stores.

The bulk and last strip share a launch and use disjoint workgroups. Both
regions use the local-K implementation with all active waves reducing
partials within their group. The final row tile may extend past M. Local K uses bounded buffers for A and C.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from lab1201.rdna_linear.local_k import _local_k_at

from .execute import execute, projection_shape


@dataclass(frozen=True)
class StripDownConfig:
    group_tile_m: int = 32
    group_tile_n: int = 64
    stage_k: int = 512
    waves_k: int = 8
    shift: int = 1
    first: int = 1
    cache: int = 0


@flyc.kernel
def _hc_down_strip(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    WK: fx.Constexpr,
    SHIFT: fx.Constexpr,
    FIRST: fx.Constexpr,
    B: fx.Constexpr,
):
    @fx.struct
    class Main:
        partial: fx.Array[fx.Float32, BM * BN * WK, 16]

    @fx.struct
    class Last:
        partial: fx.Array[fx.Float32, BM * 16 * WK, 16]

    @fx.union
    class Work:
        main: Main
        last: Last

    scratch = fx.SharedAllocator().allocate(Work)
    offset = fx.block_idx.x
    rows = (M + BM - 1) // BM
    nt = 256 // BN
    if fx.const_expr(FIRST):
        at_tail = offset < rows
        strip = offset + 16 * rows
        body = offset - rows
    else:
        at_tail = offset >= nt * rows
        strip = offset + (16 - nt) * rows
        body = offset
    if at_tail:
        _local_k_at(
            a, b, c, BM, 16, BK, B, 1, WK, 1, 3, SHIFT, 8192 // BK, strip, scratch.last
        )
    else:
        _local_k_at(
            a, b, c, BM, BN, BK, B, 1, WK, 1, 3, SHIFT, 8192 // BK, body, scratch.main
        )


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    M: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    WK: fx.Constexpr,
    SHIFT: fx.Constexpr,
    FIRST: fx.Constexpr,
    B: fx.Constexpr,
    stream: fx.Stream,
):
    _hc_down_strip(a, b, c, M, BM, BN, BK, WK, SHIFT, FIRST, B).launch(
        grid=((M + BM - 1) // BM * (256 // BN + 1), 1, 1),
        block=(32 * WK, 1, 1),
        stream=stream,
    )


def _parameters(m, c: StripDownConfig):
    bm, bn, bk, w = c.group_tile_m, c.group_tile_n, c.stage_k, c.waves_k
    if not (
        bm in (16, 32, 48, 64)
        and m in (24, 32, 40, 48, 56)
        and (bm * bn <= 256 * w or bm * bn % (256 * w) == 0)
        and (bm <= 16 * w or bm % (16 * w) == 0)
        and bn in (32, 64, 128)
        and bk in (128, 256, 512, 1024)
        and w in (2, 4, 8, 16)
        and bk % (16 * w) == 0
        and bm * bn * w <= 16384
        and (bm + bn) * bk <= 8192 * w
        and c.shift in range(8)
        and c.first in (0, 1)
        and c.cache in range(7)
    ):
        raise ValueError("Invalid HC strip geometry")
    return m, bm, bn, bk, w, c.shift, c.first, c.cache


def matmul_strip_down(a, b, config: StripDownConfig):
    m, n, k = projection_shape(a, b)
    if (n, k, b.stride(0), a.stride(0)) != (272, 8192, 8256, 8192):
        raise ValueError("Expected a padded BF16 HC-down weight")
    constants = _parameters(m, config)
    out = a.new_empty((m, n))
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        # Specialize all strides and extents, preserving the measured ISA.
        execute(
            _launch,
            (a, b, out),
            constants,
            stream,
            16,
            config.stage_k,
            config=config,
            specialize=2,
        )
    return out
