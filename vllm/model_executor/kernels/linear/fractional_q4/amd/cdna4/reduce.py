# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reduce FP32 partials and optionally apply the token scale for W4A8."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr.typing import Vector as Vec

from . import common as ops


@cache
def _build(splits: int, scaled: bool):
    name = f"fq4_reduce_{splits}_scaled{int(scaled)}"

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        p_part: fx.Int64, p_xs: fx.Int64, p_y: fx.Int64, m: fx.Int32, n: fx.Int32
    ):
        i, j, f = fx.Int32, fx.Int64, fx.Float32
        row = fx.block_idx.y
        col = (fx.block_idx.x * i(256) + fx.thread_idx.x) * i(4)
        if fx.const_expr(scaled):
            scale = ops.load(ops.rsrc(p_xs, m * i(4)), row * i(4), 1).bitcast(f)
        acc = [f(0.0)] * 4
        for s in fx.range_constexpr(splits):
            off = (j(s) * j(m) + j(row)) * j(n) * j(4)
            part = ops.rsrc(p_part + off, n * i(4))
            v = ops.load(part, col * i(4), 4)
            for e in fx.range_constexpr(4):
                val = i(v[e]).bitcast(f)
                acc[e] = val if s == 0 else acc[e] + val
        if fx.const_expr(scaled):
            acc = [v * scale for v in acc]
        out = ops.rsrc(p_y + j(row) * j(n) * j(2), n * i(2))
        lo = ops.bf16_word(acc[0], acc[1])
        hi = ops.bf16_word(acc[2], acc[3])
        ops.store(Vec.from_elements([lo, hi], i), out, col * i(2))

    def launch(
        partial: fx.Int64,
        xs: fx.Int64,
        y: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(partial, xs, y, m, n).launch(
            grid=(grid, m, 1), block=(256, 1, 1), stream=stream
        )

    return launch


def reduce_split_k(partial, xs=None):
    splits, m, n = partial.shape
    y = partial.new_empty((m, n), dtype=torch.bfloat16)
    ops.run(
        _build(splits, xs is not None),
        partial.device,
        partial.data_ptr(),
        xs.data_ptr() if xs is not None else 0,
        y.data_ptr(),
        m,
        n,
        -(-n // 1024),
    )
    return y
