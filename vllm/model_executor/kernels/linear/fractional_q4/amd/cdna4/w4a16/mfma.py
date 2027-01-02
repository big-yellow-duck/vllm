# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 drafter projections with in-register fractional UINT4 dequantization."""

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
from ..reduce import reduce_split_k
from ..types import W4A16Config


def _unpack(word, scale, offset):
    i = fx.Int32
    mask = i(ops.NIBBLE_MASK)
    nibbles = (word & mask, word.shrui(i(4)) & mask)
    # E4M3 encodes byte values 0..15 as q * 2**-9. Scaling by 512
    # recovers two exact UINT4 codes per conversion on gfx950.
    values = []
    for j in range_constexpr(4):
        q = rocdl.cvt_scalef32_pk_f32_fp8(
            T.vec(2, T.f32),
            fx.as_ir_value(nibbles[j // 2]),
            fx.as_ir_value(fx.Float32(512.0)),
            j % 2 == 1,
        )
        # Round the sum in FP32 before multiplying. Distributing the scale
        # over a tiny FP16 offset can flip a BF16 rounding tie.
        pair = (Vec(q) + offset) * scale
        values.extend([pair[0], pair[1]])
    # Reassemble adjacent low and high nibbles in MFMA operand order.
    pairs = [ops.bf16_word(values[j], values[j + 4]) for j in range_constexpr(4)]
    return llvm.bitcast(T.vec(8, T.bf16), fx.as_ir_value(Vec.from_elements(pairs, i)))


@cache
def _build(k: int, cfg: W4A16Config):
    tm, tn, splits = cfg.tiles_m, cfg.tiles_n, cfg.split_k
    mw, nw = cfg.waves_m, cfg.waves_n
    staged = mw > 1
    waves = mw * nw
    bm, bn = tm * mw, tn * nw
    cache_modifier = 2 if cfg.stream_weights else 0
    # The 32x32x16 MFMA consumes two adjacent 16-row panels, each
    # in two K steps. A 48-row strip uses 16x16x32 to avoid padding.
    wide = cfg.wide
    span = 2 if wide else 1
    entries = 16 if wide else 4
    num_acc = (tm // span) * (tn // span)
    # Deeper staging hides the cost of sharing weights across eight
    # waves. A 256x128 block uses one panel to keep more blocks resident.
    panels = 2 if staged and (tm in (2, 6) or tn != 4) else 1
    buffers = 2 * panels
    groups = k // GROUP
    count, extra = divmod(groups, splits)
    if not count or (extra and not staged):
        raise ValueError("Invalid W4A16 group partition")
    # A 16x32 panel occupies 1024 bytes and maps to one wave's 16-byte loads.
    loads_a, loads_b = -(-bm // waves), -(-bn // waves)
    a_bytes, b_bytes = loads_a * waves * 1024, loads_b * waves * 1024
    lds_bytes = buffers * (a_bytes + b_bytes)
    if staged and lds_bytes > 160 * 1024:
        raise ValueError("W4A16 tile exceeds the CDNA 4 LDS capacity")
    name = (
        f"fq4_w4a16_mfma_k{k}_{bm * 16}x{bn * 16}"
        f"_w{mw}x{nw}_sk{splits}_nt{cache_modifier}"
    )

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(name=name, known_block_size=[64 * waves, 1, 1])
    def kernel(
        x: fx.Int64,
        w: fx.Int64,
        ws: fx.Int64,
        y: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
    ):
        i, j = fx.Int32, fx.Int64
        tid = fx.thread_idx.x
        lane, wave = tid % i(64), ops.uniform(tid // i(64))
        col, part = lane % i(16), lane // i(16)
        tile, row, split = (
            fx.block_idx.x * i(bn),
            fx.block_idx.y * i(bm * 16),
            fx.block_idx.z,
        )
        a_buf = ops.rsrc(x, m * i(k * 2))
        w_buf = ops.rsrc(w, n * i(k // 2))
        s_buf = ops.rsrc(ws, n * i(groups * 4))
        perm = fx.rocdl._blgp_attr(0)
        start = split * i(count)
        # Give one extra G256 group to each of the first 'extra' blocks.
        # Every staged block drains its last group outside the loop.
        if const_expr(extra != 0):
            front = split < i(extra)
            start = ops.uniform(start + front.select(split, i(extra)))
            iters = ops.uniform(front.select(i(count), i(count - 1)))
        else:
            iters = count - int(staged)
        # Place the two halves of each 16-lane row in different LDS
        # banks. The 16x16 MFMA swaps the K bits of the DMA address so
        # both MFMA shapes use the same conflict-free read pattern.
        if const_expr(staged):
            x_row = lane // i(2) % i(16)
            pair = (lane % i(2)) ^ (lane // i(16) % i(2))
            if const_expr(wide):
                x_part = lane // i(32) * i(2) + pair
                read_b = (part % i(2)) * i(64) + col + (part // i(2)) * i(16)
            else:
                x_part = pair * i(2) + lane // i(32)
                read_b = lane
            strip = (part % i(2)) * i(32 * span)
            read_x = strip + col * i(2) + ((part // i(2)) ^ (col // i(8)))
        else:
            x_row, x_part = col, part
        a_src = [
            (row + (wave + i(t * waves)) * i(16) + x_row) * i(k * 2) + x_part * i(16)
            for t in range_constexpr(loads_a)
        ]
        w_off = [
            (tile + wave + i(t * waves)) * i(k * 8) + lane * i(4)
            for t in range_constexpr(loads_b)
        ]
        s_off = [
            ((tile + wave + i(t * waves)) * i(groups * 16) + col) * i(4)
            for t in range_constexpr(loads_b)
        ]
        if const_expr(staged):
            raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            smem = ops.uniform(i(fx.ptrtoint(raw)))
            smem_b = ops.uniform(smem + i(buffers * a_bytes))

        def stage_x(panel, step):
            for t in range_constexpr(loads_a):
                dst = (
                    smem
                    + i(panel % buffers * a_bytes)
                    + (wave + i(t * waves)) * i(1024)
                )
                ops.dma(a_buf, dst, a_src[t], step * i(64))
            rocdl.asyncmark()

        def stage_b(panel, words, scales, offsets):
            off = i(panel % buffers * b_bytes) + tid * i(16)
            for t in range_constexpr(loads_b):
                b = _unpack(words[t], scales[t], offsets[t])
                ptr = ops.shared_ptr(smem_b, off + i(t * waves * 1024))
                llvm.store(b, ptr, alignment=16)

        def read_panel(base, panel, size, strip, tiles, read_index):
            off = i(panel % buffers * size) + strip * i(1024) + read_index * i(16)
            return [
                llvm.load(
                    T.vec(8, T.bf16),
                    ops.shared_ptr(
                        base, off + i((t // span) * span * 1024 + (t % span) * 512)
                    ),
                    alignment=16,
                )
                for t in range_constexpr(tiles)
            ]

        def load_factors(group):
            return [ops.load(s_buf, off, 1, group * i(64)) for off in s_off]

        def load_words(group, step):
            return [
                ops.load(w_buf, off, 1, group * i(2048) + i(step * 256), cache_modifier)
                for off in w_off
            ]

        def load_x(group, step):
            vals = []
            for src in a_src:
                v = ops.load(a_buf, src, 4, group * i(512) + i(step * 64))
                vals.append(llvm.bitcast(T.vec(8, T.bf16), fx.as_ir_value(v)))
            return vals

        def read_group(group):
            items = load_factors(group)
            for step in range_constexpr(8):
                items.extend(load_words(group, step))
            return [fx.as_ir_value(v) for v in items]

        def process_group(group, state, prefetch):
            acc = list(state[:num_acc])
            if const_expr(staged):
                packed = state[num_acc:]
            else:
                packed = read_group(group)
                inputs = [load_x(group, step) for step in range_constexpr(8)]
                fx.rocdl.sched_barrier(0)
            factors = [i(v) for v in packed[:loads_b]]
            words = [
                [i(v) for v in packed[step * loads_b : (step + 1) * loads_b]]
                for step in range_constexpr(1, 9)
            ]
            scales, offsets = [], []
            for factor in factors:
                scale, offset = ops.half(factor, False), ops.half(factor, True)
                scales.append(Vec(ops.pair(scale, scale)))
                offsets.append(Vec(ops.pair(offset, offset)))
            if const_expr(staged):
                for step in range_constexpr(panels):
                    stage_b(step, words[step], scales, offsets)
            ahead = []
            if const_expr(prefetch):
                ahead.extend(load_factors(group + i(1)))
            for first in range_constexpr(0, 8, panels):
                if const_expr(prefetch):
                    for step in range_constexpr(first, first + panels):
                        ahead.extend(load_words(group + i(1), step))
                if const_expr(staged):
                    # Wait for activation DMA and expanded weights before
                    # reading a panel or reusing its alternate buffer.
                    rocdl.wait_asyncmark(0)
                    fx.gpu.barrier()
                    if const_expr(first + panels < 8 or prefetch):
                        for step in range_constexpr(first + panels, first + 2 * panels):
                            stage_x(step, group * i(8) + i(step))
                for step in range_constexpr(first, first + panels):
                    if const_expr(staged):
                        av = read_panel(
                            smem, step, a_bytes, wave // i(nw) * i(tm), tm, read_x
                        )
                        bv = read_panel(
                            smem_b, step, b_bytes, wave % i(nw) * i(tn), tn, read_b
                        )
                        if const_expr(step + panels < 8):
                            stage_b(
                                step + panels, words[step + panels], scales, offsets
                            )
                    else:
                        av = inputs[step]
                        bv = [
                            _unpack(words[step][u], scales[u], offsets[u])
                            for u in range_constexpr(tn)
                        ]
                    for part_k in range_constexpr(span):
                        # Let the first 16 K columns overlap dequantization
                        # before issuing the second set of 32x32 MFMAs.
                        if const_expr(part_k == 1):
                            fx.rocdl.sched_barrier(0)
                        for u in range_constexpr(tn // span):
                            for t in range_constexpr(tm // span):
                                z = t * (tn // span) + u
                                a = av[t * span + part_k]
                                b = bv[u * span + part_k]
                                if const_expr(wide):
                                    acc[z] = rocdl.mfma_f32_32x32x16_bf16(
                                        T.vec(16, T.f32), a, b, acc[z], 0, 0, perm
                                    ).result
                                else:
                                    acc[z] = rocdl.mfma_f32_16x16x32_bf16(
                                        T.vec(4, T.f32), a, b, acc[z], 0, 0, perm
                                    ).result
            return acc + [fx.as_ir_value(v) for v in ahead]

        zero = fx.as_ir_value(Vec.filled(entries, 0.0, fx.Float32))
        state = [zero] * num_acc
        if const_expr(staged):
            for step in range_constexpr(panels):
                stage_x(step, start * i(8) + i(step))
            state.extend(read_group(start))

        # Pipeline full groups and drain the last tile without a spurious load.
        if const_expr(extra != 0 or count > int(staged)):
            loop = ops.loop_op(iters, state)
            with ir.InsertionPoint(loop.body):
                iv = arith.IndexCastOp(T.i32, loop.induction_variable).result
                group = ops.uniform(start + i(iv))
                scf.YieldOp(process_group(group, list(loop.inner_iter_args), staged))
            state = list(loop.results)
        if const_expr(staged):
            state = process_group(start + i(iters), state, False)
        stride = 4 if splits > 1 else 2
        base = y + j(split) * j(m) * j(n) * j(stride)
        out = ops.rsrc(base, m * n * i(stride))
        row = row + (wave // i(nw)) * i(tm * 16)
        tile = tile + (wave % i(nw)) * i(tn)
        col = lane % i(16 * span)
        part = lane // i(16 * span)
        for idx in range_constexpr(num_acc):
            t, u = idx // (tn // span), idx % (tn // span)
            vals = Vec(state[idx])
            xcol = (tile + i(u * span)) * i(16) + col
            at = ((row + i(16 * span * t) + part * i(4)) * n + xcol) * i(stride)
            at = (xcol < n).select(at, i(ops.OOB))
            for e in range_constexpr(entries):
                val = (
                    fx.Float32(vals[e])
                    if const_expr(splits > 1)
                    else fx.BFloat16(fx.Float32(vals[e]))
                )
                delta = (e // 4 * 8 + e % 4) * stride
                ops.store(val, out, at, ops.uniform(n * i(delta)))

    attrs = ops.MFMA_ATTRS if waves > 4 else None

    def launch(
        x: fx.Int64,
        w: fx.Int64,
        s: fx.Int64,
        y: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
        mb: fx.Int32,
        nb: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(x, w, s, y, m, n, value_attrs=attrs).launch(
            grid=(nb, mb, splits), block=(64 * waves, 1, 1), stream=stream
        )

    return launch


def w4a16_mfma(x, qw, ws, config):
    m, k = x.shape
    n = qw.shape[0]
    if config.split_k > 1:
        y = x.new_empty((config.split_k, m, n), dtype=torch.float32)
    else:
        y = x.new_empty((m, n))
    ops.run(
        _build(k, config),
        x.device,
        x.data_ptr(),
        qw.data_ptr(),
        ws.data_ptr(),
        y.data_ptr(),
        m,
        n,
        -(-m // config.bm),
        -(-n // config.bn),
    )
    return reduce_split_k(y) if config.split_k > 1 else y
