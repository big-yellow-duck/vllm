# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triple-buffer activations in LDS and expand packed UINT4 weights in registers.

Four waves split the N tile. An FP32 MFMA prologue computes the offset term
from the activation sums, leaving only the integer dots and scales in the
main loop. Each G256 group consumes two stages of 128 columns.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl, scf
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ...types import GROUP
from .. import common as ops
from ..common import uniform
from ..reduce import reduce_split_k


def _swizzle(wg, mb, nb, group_m):
    """Group M tiles on each of the eight XCDs without padding the grid."""
    i = fx.Int32
    total = uniform(mb * nb)
    xcd, rem = wg % i(8), total % i(8)
    pid = uniform(xcd * (total // i(8)) + (xcd < rem).select(xcd, rem) + wg // i(8))
    size = i(group_m) * nb
    first = uniform(pid // size * i(group_m))
    left = mb - first
    rows = uniform((left < i(group_m)).select(left, i(group_m)))
    local = pid % size
    return uniform(first + local % rows), uniform(local // rows)


def _offsets(wm, wn, groups, start, count, sx, factors, rows, lane, factor_offsets):
    """Accumulate sum_g sx[g] * (scale[g] * offset[g]) two groups at a time."""
    i, f = fx.Int32, fx.Float32
    lo, hi = lane % i(32), lane // i(32)
    voffs = []
    for mi in range_constexpr(wm):
        voff = (i(mi * 32 * groups) + hi * rows[mi] + lo) * i(4)
        voffs.append((lo < rows[mi]).select(voff, i(ops.OOB)))

    def fetch(idx, odd=False):
        g = uniform(start + idx * i(2))
        sums = [
            ops.load(
                sx,
                (hi == i(0)).select(voffs[j], i(ops.OOB))
                if const_expr(odd)
                else voffs[j],
                1,
                uniform(g * rows[j] * i(4)),
            ).bitcast(f)
            for j in range_constexpr(wm)
        ]
        off = (
            (hi == i(0)).select(lane * i(4), i(ops.OOB))
            if const_expr(odd)
            else lane * i(4)
        )
        ws = [
            ops.load(factors, off, 1, uniform(base + g * i(128)))
            for base in factor_offsets
        ]
        return sums + ws

    def step(acc, data):
        out = list(acc)
        for ni in range_constexpr(wn):
            word = i(data[wm + ni])
            bias = ops.half(word, False) * ops.half(word, True)
            for mi in range_constexpr(wm):
                idx = mi * wn + ni
                out[idx] = rocdl.mfma_f32_32x32x2f32_(
                    T.vec(16, T.f32),
                    fx.as_ir_value(data[mi]),
                    fx.as_ir_value(bias),
                    acc[idx],
                    0,
                    0,
                    fx.rocdl._blgp_attr(0),
                )
        return out

    pairs = (count + 1) // 2
    acc = [fx.as_ir_value(Vec.filled(16, 0.0, f))] * (wm * wn)
    # The 96x256 block already has 96 live FP32 accumulators per lane.
    unroll = 7 if wm * wn == 6 else 13
    iters = (pairs - 1) // unroll
    if const_expr(iters > 0):
        loop = ops.loop_op(iters, acc)
        with ir.InsertionPoint(loop.body):
            iv = uniform(arith.IndexCastOp(T.i32, loop.induction_variable).result)
            data = [fetch(iv * i(unroll) + i(j)) for j in range_constexpr(unroll)]
            fx.rocdl.sched_barrier(0)
            cur = list(loop.inner_iter_args)
            for part in data:
                cur = step(cur, part)
            scf.YieldOp([fx.as_ir_value(v) for v in cur])
        acc = list(loop.results)
    tail = [
        fetch(i(j), j * 2 + 1 == count) for j in range_constexpr(iters * unroll, pairs)
    ]
    fx.rocdl.sched_barrier(0)
    for part in tail:
        acc = step(acc, part)
    fx.rocdl.sched_barrier(0)
    return acc


def _dequantize(dots, acc, ws, wm, wn):
    # End each packed accumulator here so LLVM can reuse its vector registers.
    i, f = fx.Int32, fx.Float32
    unbias = Vec.filled(2, -12582912.0, f)
    result = list(acc)
    for ni in range_constexpr(wn):
        sc = ops.half(ws[ni], False)
        scale = ops.pair(sc, sc)
        for mi in range_constexpr(wm):
            idx = mi * wn + ni
            entries = []
            d, a = Vec(dots[idx]), Vec(acc[idx])
            for b in range_constexpr(0, 16, 2):
                p = Vec(ops.pair(i(d[b]).bitcast(f), i(d[b + 1]).bitcast(f))) + unbias
                v = Vec(ops.fma2(scale, p, ops.pair(a[b], a[b + 1])))
                entries.extend([f(v[0]), f(v[1])])
            result[idx] = llvm.InlineAsmOp(
                T.vec(16, T.f32),
                [fx.as_ir_value(Vec.from_elements(entries, f))],
                "",
                "=v,0",
                has_side_effects=True,
            ).res
    fx.rocdl.sched_barrier(0)
    return result


def _store_tile(
    acc, wm, wn, partial, lane, wave, xs, out, m, n, row0, col0, live, split
):
    i, j, f = fx.Int32, fx.Int64, fx.Float32
    stride = 4 if partial else 2
    ptr = out + (j(split) * j(m) + j(row0)) * j(n) * j(stride)
    buf = ops.rsrc(ptr, live * n * i(stride))
    if const_expr(not partial):
        scales = ops.rsrc(xs + j(row0) * j(4), live * i(4))
    r, h = lane % i(32), lane // i(32)
    for mi in range_constexpr(wm):
        for q in range_constexpr(4):
            row = i(mi * 32 + q * 8) + h * i(4)
            if const_expr(not partial):
                sc = ops.load(scales, row * i(4), 4)
            for ni in range_constexpr(wn):
                col = col0 + (wave * i(wn) + i(ni)) * i(32) + r
                vals = Vec(acc[mi * wn + ni])
                for e in range_constexpr(4):
                    at = ((row + i(e)) * n + col) * i(stride)
                    v = f(vals[4 * q + e])
                    val = (
                        v
                        if const_expr(partial)
                        else fx.BFloat16(v * i(sc[e]).bitcast(f))
                    )
                    ops.store(val, buf, (col < n).select(at, i(ops.OOB)))


@cache
def _build(
    k: int, block_m: int, block_n: int, splits: int, group_m: int, stream_weights: bool
):
    wm, wn = block_m // 32, block_n // 128
    groups = k // GROUP
    count = groups // splits
    if groups % splits or count < 2:
        raise ValueError("Staged W4A8 needs equal splits of at least two G256 groups")
    n_acc = wm * wn
    wide = n_acc == 6
    stage_bytes = block_m * 128
    lds_bytes = 3 * stage_bytes
    name = (
        f"fq4_w4a8_staged_k{k}_{block_m}x{block_n}"
        f"_sk{splits}_gm{group_m}_nt{int(stream_weights)}"
    )

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
        mb: fx.Int32,
        nb: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
    ):
        i, j = fx.Int32, fx.Int64
        tid = fx.thread_idx.x
        lane = tid % i(64)
        wave = uniform(tid // i(64))
        lo, hi = lane % i(32), lane // i(32)
        split = uniform(fx.block_idx.y) if const_expr(splits > 1) else i(0)
        start = uniform(split * i(count))
        bm, bn = _swizzle(uniform(fx.block_idx.x), mb, nb, group_m)
        row0, col0 = uniform(bm * i(block_m)), uniform(bn * i(block_n))
        remaining = uniform(m - row0)
        live = uniform((remaining < i(block_m)).select(remaining, i(block_m)))
        cols = uniform(((n - col0) < i(block_n)).select(n - col0, i(block_n)))
        a = ops.rsrc(p_qx + j(row0) * j(k), live * i(k))
        sums = ops.rsrc(p_sx + j(row0) * j(groups * 4), live * i(groups * 4))
        weights = ops.rsrc(p_qw + j(col0) * j(k // 2), cols * i(k // 2))
        factors = ops.rsrc(p_ws + j(col0) * j(groups * 4), cols * i(groups * 4))
        raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
        smem = uniform(i(fx.ptrtoint(raw)))

        # Load each 32-row strip cooperatively, including a short final strip.
        rows, src = [], []
        for mi in range_constexpr(wm):
            rem = uniform(remaining - i(mi * 32))
            cnt = uniform((rem < i(32)).select((rem > i(1)).select(rem, i(1)), i(32)))
            own = (lo < cnt).select(lo, cnt - i(1))
            at = i(mi * 32 * k) + ((wave * i(2) + hi) * cnt + own) * i(16)
            src.append((rem > i(0)).select(at, i(ops.OOB)))
            rows.append(cnt)
        weight_offsets = [
            uniform((wave * i(wn) + i(ni)) * i(16 * k)) for ni in range_constexpr(wn)
        ]
        factor_offsets = [
            uniform((wave * i(wn) + i(ni)) * i(groups * 128))
            for ni in range_constexpr(wn)
        ]

        def fill(stage, panel):
            base = uniform(smem + i(stage * stage_bytes))
            for mi in range_constexpr(wm):
                dst = base + i(mi * 4096) + wave * i(1024)
                ops.dma(a, dst, src[mi], panel * rows[mi] * i(128))
            rocdl.asyncmark()

        def load_b(step):
            off = uniform(step * i(1024))
            return [
                fx.as_ir_value(
                    ops.load(
                        weights,
                        lane * i(16),
                        4,
                        uniform(base + off),
                        cache_modifier=2 if stream_weights else 0,
                    )
                )
                for base in weight_offsets
            ]

        def load_scales(group):
            off = uniform(group * i(128))
            return [
                ops.load(factors, lo * i(4), 1, uniform(base + off))
                for base in factor_offsets
            ]

        # Overlap initial memory traffic with the FP32 offset term.
        fill(0, start * i(2))
        fill(1, start * i(2) + i(1))
        b0, ws0 = load_b(start * i(4)), load_scales(start)
        acc = _offsets(
            wm, wn, groups, start, count, sums, factors, rows, lane, factor_offsets
        )
        rocdl.wait_asyncmark(1)
        fx.rocdl.s_barrier()

        init = fx.as_ir_value(Vec.filled(16, 0x4B400000, i))
        mask = i(0x0F0F0F0F)
        perm = fx.rocdl._blgp_attr(0)

        def unpack_b(data, part):
            words = Vec(data)
            codes = []
            for t in range_constexpr(2):
                word = i(words[part * 2 + t])
                codes.extend([word & mask, word.shrui(i(4)) & mask])
            return fx.as_ir_value(Vec.from_elements(codes, i))

        def group_step(g, stage, first, last, dots, acc, b, ws):
            next_ws = ws
            for half in range_constexpr(2):
                cur = (stage + half) % 3
                step = uniform(g * i(4) + i(half * 2))
                b1 = load_b(step + i(1))
                if const_expr(half == 0 and not first):
                    next_ws = load_scales(g)
                for sub in range_constexpr(4):
                    if const_expr(sub == 2 and (half == 0 or not last)):
                        b = load_b(step + i(2))
                    addr = smem + lane * i(16) + i(cur * stage_bytes + sub * 1024)
                    operands = [
                        llvm.load(
                            T.vec(4, T.i32),
                            ops.shared_ptr(addr, i(mi * 4096)),
                            alignment=16,
                        )
                        for mi in range_constexpr(wm)
                    ]
                    # Issue the next DMA after the current panel reads.
                    if const_expr(sub == 2 and not last):
                        fill((cur + 2) % 3, g * i(2) + i(half + 2))
                    if const_expr(sub == 0 and half == 0 and not first):
                        acc = _dequantize(dots, acc, ws, wm, wn)
                    data = b if const_expr(sub < 2) else b1
                    if const_expr(wide):
                        expanded = [unpack_b(v, sub % 2) for v in data]
                    fx.rocdl.sched_barrier(0)
                    for ni in range_constexpr(wn):
                        w = (
                            expanded[ni]
                            if const_expr(wide)
                            else unpack_b(data[ni], sub % 2)
                        )
                        for mi in range_constexpr(wm):
                            idx = mi * wn + ni
                            old = (
                                init
                                if const_expr(half == 0 and sub == 0)
                                else dots[idx]
                            )
                            dots[idx] = rocdl.mfma_i32_32x32x32_i8_(
                                T.vec(16, T.i32), operands[mi], w, old, 0, 0, perm
                            )
                    # Bound the live LDS reads during the first 96x256
                    # tile, before the loop owns both sets of accumulators.
                    if const_expr(wide and first):
                        fx.rocdl.sched_barrier(0)
                if const_expr(half == 0 or not last):
                    rocdl.wait_asyncmark(0 if const_expr(last) else 1)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.s_barrier()
            return dots, acc, b, next_ws

        def flatten(dots, acc, b, ws):
            return [fx.as_ir_value(v) for v in (*dots, *acc, *b, *ws)]

        def unpack(vals):
            return (
                vals[:n_acc],
                vals[n_acc : 2 * n_acc],
                vals[2 * n_acc : -wn],
                [i(v) for v in vals[-wn:]],
            )

        # The three-stage ring returns to its starting point every three groups.
        state = group_step(start, 0, True, False, [init] * n_acc, acc, b0, ws0)
        triples = (count - 2) // 3
        if const_expr(triples > 0):
            loop = ops.loop_op(triples, flatten(*state))
            with ir.InsertionPoint(loop.body):
                iv = uniform(arith.IndexCastOp(T.i32, loop.induction_variable).result)
                g = uniform(start + i(1) + iv * i(3))
                body = unpack(list(loop.inner_iter_args))
                for t in range_constexpr(3):
                    body = group_step(uniform(g + i(t)), 2 - t, False, False, *body)
                scf.YieldOp(flatten(*body))
            state = unpack(list(loop.results))
        for t in range_constexpr(count - 1 - triples * 3):
            fx.rocdl.sched_barrier(0)
            idx = 1 + triples * 3 + t
            state = group_step(
                uniform(start + i(idx)), 2 - t, False, idx == count - 1, *state
            )
        result = _dequantize(state[0], state[1], state[3], wm, wn)
        _store_tile(
            result,
            wm,
            wn,
            splits > 1,
            lane,
            wave,
            p_xs,
            p_y,
            m,
            n,
            row0,
            col0,
            live,
            split,
        )

    def launch(
        qx: fx.Int64,
        qw: fx.Int64,
        sx: fx.Int64,
        ws: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
        mb: fx.Int32,
        nb: fx.Int32,
        xs: fx.Int64,
        y: fx.Int64,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(qx, qw, sx, ws, m, n, mb, nb, xs, y).launch(
            grid=(grid, splits, 1), block=(256, 1, 1), stream=stream
        )

    return launch


def w4a8_staged(qx, xs, sx, qw, ws, config):
    m, k = qx.shape
    n = qw.shape[0]
    mb, nb = -(-m // config.bm), -(-n // config.bn)
    if config.split_k > 1:
        y = qx.new_empty((config.split_k, m, n), dtype=torch.float32)
    else:
        y = qx.new_empty((m, n), dtype=torch.bfloat16)
    waves = 2 if config.bn == 256 or config.bm >= 128 else 4 if config.bm == 64 else 3
    ops.run(
        _build(
            k,
            config.bm,
            config.bn,
            config.split_k,
            config.group_m,
            config.stream_weights,
        ),
        qx.device,
        qx.data_ptr(),
        qw.data_ptr(),
        sx.data_ptr(),
        ws.data_ptr(),
        m,
        n,
        mb,
        nb,
        xs.data_ptr(),
        y.data_ptr(),
        mb * nb,
        waves_per_eu=waves,
    )
    return reduce_split_k(y, xs) if config.split_k > 1 else y
