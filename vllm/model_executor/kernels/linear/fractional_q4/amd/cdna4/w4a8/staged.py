# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triple-buffer activations in LDS and expand packed UINT4 weights in registers.

Each wave covers one slice of the N tile. Every group consumes two
128-column panels. Correct each integer dot with the group's fractional
offset before applying its weight scale.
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
from ..types import StagedConfig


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


def _dequantize(dots, acc, ws, wm, wn):
    # Apply the offset before the weight scale so each zero group cancels.
    i, f = fx.Int32, fx.Float32
    high = (fx.thread_idx.x // i(32) % i(2)) == i(1)
    result = list(acc)
    corrected = list(dots)
    scales = [ops.half(ws[ni], False) for ni in range_constexpr(wn)]
    offs = [
        high.select(ops.half(ws[ni], True), f(-ops.INT_BIAS))
        for ni in range_constexpr(wn)
    ]
    for ni in range_constexpr(wn):
        for mi in range_constexpr(wm):
            idx = mi * wn + ni
            fx.rocdl.sched_barrier(0)
            corrected[idx] = ops.correct_dot(
                dots[idx], i(ws[wn + mi]).bitcast(f), offs[ni]
            )
    for ni in range_constexpr(wn):
        scale = Vec.from_elements([scales[ni]] * 16, f)
        for mi in range_constexpr(wm):
            idx = mi * wn + ni
            updated = ops.call(
                T.vec(16, T.f32),
                "llvm.fma.v16f32",
                scale,
                corrected[idx],
                acc[idx],
            )
            # Keep the packed FMAs in this group. Sinking them into the
            # next dot loop extends the lifetime of the corrected values.
            result[idx] = llvm.InlineAsmOp(
                T.vec(16, T.f32),
                [fx.as_ir_value(updated)],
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
    k: int,
    block_m: int,
    block_n: int,
    splits: int,
    group_m: int,
    stream_weights: bool,
    waves_n: int,
):
    # Each wave covers the full height and an integral number of N panels.
    wm, wn = block_m // 32, block_n // (32 * waves_n)
    # Each wave copies 1 KiB per DMA. Four copies fill a 32x128 strip.
    # Pad to a whole wave group, masking out any surplus copies.
    copies = -(-4 * wm // waves_n)
    threads = waves_n * 64
    groups = k // GROUP
    count = groups // splits
    if groups % splits or count < 2:
        raise ValueError("Staged W4A8 needs equal splits of at least two G256 groups")
    n_acc = wm * wn
    # Each G256 group occupies four packed loads per column tile.
    lead = 4
    stage_bytes = copies * waves_n * 1024
    lds_bytes = 3 * stage_bytes
    name = (
        f"fq4_w4a8_staged_k{k}_{block_m}x{block_n}"
        f"_w{waves_n}_sk{splits}_gm{group_m}_nt{int(stream_weights)}"
    )

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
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
        def live_rows(rem):
            return uniform((rem < i(32)).select((rem > i(1)).select(rem, i(1)), i(32)))

        rows = [live_rows(uniform(live - i(mi * 32))) for mi in range_constexpr(wm)]
        src, strides = [], []
        for t in range_constexpr(copies):
            if const_expr(waves_n == 4):
                row, part = i(t * 32), wave
            else:
                strip = wave + i(t * waves_n)
                row, part = (strip // i(4)) * i(32), strip % i(4)
            rem = uniform(live - row)
            cnt = live_rows(rem)
            own = (lo < cnt).select(lo, cnt - i(1))
            at = row * i(k) + ((part * i(2) + hi) * cnt + own) * i(16)
            src.append((rem > i(0)).select(at, i(ops.OOB)))
            strides.append(cnt)
        weight_offsets = [
            uniform((wave * i(wn) + i(ni)) * i(16 * k)) for ni in range_constexpr(wn)
        ]
        factor_offsets = [
            uniform((wave * i(wn) + i(ni)) * i(groups * 128))
            for ni in range_constexpr(wn)
        ]

        def fill(stage, panel):
            base = uniform(smem + i(stage * stage_bytes))
            for t in range_constexpr(copies):
                dst = base + i(t * waves_n * 1024) + wave * i(1024)
                ops.dma(a, uniform(dst), src[t], uniform(panel * strides[t] * i(128)))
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

        def load_factors(group):
            off = uniform(group * i(128))
            meta = [
                ops.load(factors, lo * i(4), 1, uniform(base + off))
                for base in factor_offsets
            ]

            # Upper lanes supply the activation sums, lower lanes FP32 1.0.
            for mi in range_constexpr(wm):
                soff = uniform(group * rows[mi] * i(4) + i(mi * 32 * groups * 4))
                raw = ops.load(sums, lo * i(4), 1, soff)
                meta.append((hi == i(1)).select(raw, i(ops.ONE_BITS)))
            return meta

        # Prime two activation panels and the packed weight queue.
        fill(0, start * i(2))
        fill(1, start * i(2) + i(1))
        b0 = []
        for t in range_constexpr(lead):
            b0.extend(load_b(start * i(4) + i(t)))
        ws0 = load_factors(start)
        acc = [fx.as_ir_value(Vec.filled(16, 0.0, fx.Float32))] * n_acc
        rocdl.wait_asyncmark(1)
        fx.rocdl.s_barrier()

        init = fx.as_ir_value(Vec.filled(16, ops.INT_BIAS_BITS, i))
        mask = i(ops.NIBBLE_MASK)
        perm = fx.rocdl._blgp_attr(0)

        def unpack_b(data, part):
            words = Vec(data)
            codes = []
            for t in range_constexpr(2):
                word = i(words[part * 2 + t])
                codes.extend([word & mask, word.shrui(i(4)) & mask])
            return fx.as_ir_value(Vec.from_elements(codes, i))

        # Only FP32 accumulators and prefetched weights cross group boundaries.
        def group_step(g, stage, first, last, acc, b):
            next_ws = ws0
            queue = list(b)
            dots = [init] * n_acc
            for half in range_constexpr(2):
                cur = (stage + half) % 3
                step = uniform(g * i(4) + i(half * 2))
                if const_expr(half == 0 and not first):
                    next_ws = load_factors(g)
                for sub in range_constexpr(4):
                    # Each packed load supplies two consecutive MFMA steps.
                    at = 2 * half + sub // 2
                    if const_expr(sub % 2 == 1 and not last):
                        queue.extend(load_b(step + i(sub // 2 + lead)))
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
                    data = queue[at * wn : (at + 1) * wn]
                    for ni in range_constexpr(wn):
                        w = unpack_b(data[ni], sub % 2)
                        for mi in range_constexpr(wm):
                            idx = mi * wn + ni
                            dots[idx] = rocdl.mfma_i32_32x32x32_i8_(
                                T.vec(16, T.i32), operands[mi], w, dots[idx], 0, 0, perm
                            )
                if const_expr(half == 1):
                    acc = _dequantize(dots, acc, next_ws, wm, wn)
                if const_expr(half == 0 or not last):
                    rocdl.wait_asyncmark(0 if const_expr(last) else 1)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.rocdl.s_barrier()
            return acc, queue[lead * wn :]

        def flatten(acc, b):
            return [fx.as_ir_value(v) for v in (*acc, *b)]

        def unpack(vals):
            return vals[:n_acc], vals[n_acc:]

        # Each G256 group advances the three-buffer ring by two panels.
        # Use stages 2, 1, 0 so each LDS offset stays a compile-time constant.
        state = group_step(start, 0, True, False, acc, b0)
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
        result = state[0]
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
        kernel(qx, qw, sx, ws, m, n, mb, nb, xs, y, value_attrs=ops.MFMA_ATTRS).launch(
            grid=(grid, splits, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def w4a8_staged(qx, xs, sx, qw, ws, config: StagedConfig):
    m, k = qx.shape
    n = qw.shape[0]
    mb, nb = -(-m // config.bm), -(-n // config.bn)
    if config.split_k > 1:
        y = qx.new_empty((config.split_k, m, n), dtype=torch.float32)
    else:
        y = qx.new_empty((m, n), dtype=torch.bfloat16)
    waves_n = config.waves_n
    waves = (
        2
        if config.bn > 32 * waves_n or config.bm >= 128
        else 4
        if config.bm == 64
        else 3
    )
    ops.run(
        _build(
            k,
            config.bm,
            config.bn,
            config.split_k,
            config.group_m,
            config.stream_weights,
            waves_n,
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
