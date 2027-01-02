# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantize each token and transpose codes and G256 sums into 32-row tiles."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ...types import GROUP
from .. import common as ops


@cache
def _build(k: int, shared_peak: bool, nr: int):
    groups, units = k // GROUP, k // 16
    waves = 4 if k <= 4096 and nr == 1 else 8
    threads = waves * 64
    units_per_turn = threads // nr
    turns = (units + units_per_turn - 1) // units_per_turn

    @fx.struct
    class Smem:
        peaks: fx.Array[fx.Float32, waves * nr, 16]

    name = f"fq4_quantize_k{k}_r{nr}_w{waves}" + ("_shared_peak" if shared_peak else "")

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        p_x: fx.Int64,
        p_qx: fx.Int64,
        p_xs: fx.Int64,
        p_sx: fx.Int64,
        p_peak: fx.Int64,
        m: fx.Int32,
    ):
        i, f = fx.Int32, fx.Float32
        tid, base = fx.thread_idx.x, fx.block_idx.x * i(nr)
        own = tid % i(nr)
        row = base + own
        lane, wave = tid % i(64), tid // i(64)
        x = ops.rsrc(p_x + fx.Int64(base) * fx.Int64(k * 2), (m - base) * i(k * 2))
        qx = ops.rsrc(p_qx, m * i(k))
        xs = ops.rsrc(p_xs, m * i(4))
        sx = ops.rsrc(p_sx, m * i(groups * 4))

        def maximum(a, b):
            return f(ops.call(T.f32, "llvm.maxnum.f32", a, b))

        def shuffle(value, delta):
            if const_expr(delta < 16):
                # Rotate within each 16-lane row. Power-of-two steps keep
                # interleaved tokens separate in both reductions.
                return i(
                    ops.call(
                        T.i32,
                        "llvm.amdgcn.update.dpp.i32",
                        value,
                        value,
                        i(0x120 + delta),
                        i(15),
                        i(15),
                        fx.Boolean(False),
                    )
                )
            index = (lane ^ i(delta)) << i(2)
            return i(ops.call(T.i32, "llvm.amdgcn.ds.bpermute", index, value))

        values, peak = [], f(0.0)
        for turn in range_constexpr(turns):
            unit = tid // i(nr) + i(turn * units_per_turn)
            vals = []
            for part in range_constexpr(2):
                at = own * i(k * 2) + unit * i(32) + i(part * 16)
                if const_expr((turn + 1) * units_per_turn > units):
                    at = (unit < i(units)).select(at, i(ops.OOB))
                words = ops.load(x, at, 4)
                for j in range_constexpr(4):
                    v = i(words[j])
                    vals.extend([(v << i(16)).bitcast(f), (v & i(-65536)).bitcast(f)])
            if const_expr(not shared_peak):
                for v in vals:
                    peak = maximum(peak, f(ops.call(T.f32, "llvm.fabs.f32", v)))
            values.append(vals)
        if const_expr(shared_peak):
            peak = ops.load(ops.rsrc(p_peak, m * i(4)), row * i(4), 1).bitcast(f)
        else:
            for d in (1, 2, 4, 8, 16, 32):
                if const_expr(d >= nr):
                    peak = maximum(peak, shuffle(peak.bitcast(i), d).bitcast(f))
            peaks = fx.SharedAllocator().allocate(Smem).peek().peaks
            if lane < i(nr):
                peaks[wave * i(nr) + own] = peak
            fx.gpu.barrier()
            peak = f(0.0)
            for w in range_constexpr(waves):
                peak = maximum(peak, f(peaks[i(w * nr) + own]))

        scale = f(fx.Float16(maximum(peak / f(127.0), f(2.0**-24))))
        inverse = f(ops.call(T.f32, "llvm.amdgcn.rcp.f32", scale))
        tile, r = row // i(32), row % i(32)
        left = m - tile * i(32)
        rows = (left < i(32)).select(left, i(32))
        for turn in range_constexpr(turns):
            unit = tid // i(nr) + i(turn * units_per_turn)
            if (unit < i(units)) & (row < m):

                def perm(hi, lo, sel):
                    u = fx.Uint32
                    return i(fx.rocdl.perm_b32(u(hi), u(lo), u(sel)))

                words, total = [], i(0)
                for d in range_constexpr(4):
                    bits = []
                    for j in range_constexpr(4):
                        v = values[turn][4 * d + j]
                        # At a half-integer, the 2**-13 spacing around 1536
                        # absorbs reciprocal error. All other BF16 / FP16
                        # ratios near a tie are at least 1/(2 * 2047) away.
                        q = fx.math.fma(v, inverse, f(1536.0))
                        q = f(
                            ops.call(
                                T.f32,
                                "llvm.amdgcn.fmed3.f32",
                                q,
                                f(1536.0 - 127.0),
                                f(1536.0 + 127.0),
                            )
                        )
                        # Round to even at 1.5 * 2**23. The low byte of the
                        # FP32 mantissa now holds the signed INT8 code.
                        bits.append((q + f(ops.INT_BIAS - 1536.0)).bitcast(i))
                    lo = perm(bits[1], bits[0], 0x0400)
                    hi = perm(bits[3], bits[2], 0x0400)
                    word = perm(hi, lo, 0x05040100)
                    total = i(
                        ops.call(
                            T.i32,
                            "llvm.amdgcn.sdot4",
                            word,
                            i(0x01010101),
                            total,
                            fx.Boolean(False),
                        )
                    )
                    words.append(word)
                at = tile * i(32 * k) + (unit * rows + r) * i(16)
                ops.store(Vec.from_elements(words, i), qx, at)
                # Sixteen lanes hold exactly one group, including the last shard.
                for delta in (1, 2, 4, 8):
                    total = total + shuffle(total, delta * nr)
                if (lane % i(16 * nr)) < i(nr):
                    at = tile * i(32 * groups) + (unit // i(16)) * rows + r
                    ops.store(f(total), sx, at * i(4))
        if (tid < i(nr)) & (row < m):
            ops.store(scale, xs, row * i(4))

    def launch(
        x: fx.Int64,
        qx: fx.Int64,
        xs: fx.Int64,
        sx: fx.Int64,
        peak: fx.Int64,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(x, qx, xs, sx, peak, m).launch(
            grid=((m + fx.Int32(nr - 1)) // fx.Int32(nr), 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    return launch


def act_quant(x, peak=None, nr=1):
    m, k = x.shape
    qx = x.new_empty((m, k), dtype=torch.int8)
    xs = x.new_empty((m,), dtype=torch.float32)
    sx = x.new_empty((m, k // GROUP), dtype=torch.float32)
    ops.run(
        _build(k, peak is not None, nr),
        x.device,
        x.data_ptr(),
        qx.data_ptr(),
        xs.data_ptr(),
        sx.data_ptr(),
        peak.data_ptr() if peak is not None else 0,
        m,
    )
    return qx, xs, sx
