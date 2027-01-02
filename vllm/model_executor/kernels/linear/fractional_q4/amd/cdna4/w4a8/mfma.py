# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Register-prefetched INT8 MFMA with an in-block split-K reduction."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm, rocdl
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ...types import GROUP
from .. import common as ops
from ..types import MfmaConfig

_XCDS = 8


@cache
def _build(k: int, c: MfmaConfig):
    ns = c.tiles_n
    groups = k // GROUP
    chunk = c.groups_per_wave
    weight_ahead, activation_ahead = (4, 5) if c.rows == 32 and ns == 1 else (5, 4)
    # Broadcast row sums via FP32 MFMA for short segments or when
    # each 16 rows own one N tile. The 39-group TP shard is faster
    # with the vector correction for both its split sizes.
    broadcast = k != 9984 and (chunk < 13 or c.rows == 16 * ns)
    waves = groups // chunk
    if groups % chunk or not 1 <= waves <= 16:
        raise ValueError("W4A8 needs 1 to 16 equal segments of G256 groups")
    threads = waves * 64
    steps = GROUP // 32
    tile_bytes = c.rows * 32 * ns * 4
    # Each eight-row slice maps to four registers on each half of a wave.
    quads = c.rows // 8

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, waves * tile_bytes, 16]

    name = f"fq4_w4a8_mfma_k{k}_m{c.rows}n{32 * ns}_g{chunk}_nt{int(c.stream_weights)}"

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        p_qx: fx.Int64,
        p_qw: fx.Int64,
        p_sx: fx.Int64,
        p_ws: fx.Int64,
        m_rows: fx.Int32,
        n_cols: fx.Int32,
        m_blocks: fx.Int32,
        n_blocks: fx.Int32,
        p_xs: fx.Int64,
        p_y: fx.Int64,
    ):
        i32 = fx.Int32
        tid = fx.thread_idx.x
        lane = tid % i32(64)
        wave = ops.uniform(tid // i32(64))
        # Workgroups go round-robin to the XCDs. Keep all M blocks of one
        # weight tile on one XCD, so its L2 reads the tile once.
        wg = fx.block_idx.x
        slot = wg // i32(_XCDS)
        m_block = slot % m_blocks
        n_block = (slot // m_blocks) * i32(_XCDS) + wg % i32(_XCDS)
        if n_block < n_blocks:
            row0 = m_block * i32(32)
            n_tile = n_block * i32(ns)
            l32 = lane % i32(32)
            h = lane // i32(32)
            raw = fx.SharedAllocator().allocate(Smem).peek().raw.ptr
            lds_all = i32(fx.ptrtoint(raw))
            lds_own = lds_all + wave * i32(tile_bytes)

            qx = ops.rsrc(p_qx, m_rows * i32(k))
            xs = ops.rsrc(p_xs, m_rows * i32(4))
            sx = ops.rsrc(p_sx, m_rows * i32(groups * 4))
            qw = ops.rsrc(p_qw, n_cols * i32(k // 2))
            ws = ops.rsrc(p_ws, n_cols * i32(groups * 4))
            y = ops.rsrc(p_y, m_rows * n_cols * i32(2))

            # Tile base, rows in the tile, and the row each lane reads.
            left = m_rows - row0
            rows = (left < i32(32)).select(left, i32(32))
            own = (l32 < rows).select(l32, rows - i32(1))
            a_voff = (own + h * rows) * i32(16)

            def load_w(step64):
                off = wave * i32(chunk * 4) + i32(step64)
                return [
                    ops.load(
                        qw,
                        lane * i32(16),
                        4,
                        (n_tile + i32(b)) * i32(16 * k) + off * i32(1024),
                        cache_modifier=2 if c.stream_weights else 0,
                    )
                    for b in range_constexpr(ns)
                ]

            def load_a(step32):
                off = wave * i32(chunk * 8) + i32(step32)
                return ops.load(qx, a_voff, 4, row0 * i32(k) + off * rows * i32(32))

            def load_sums(g):
                """Fetch the rows needed for the offset correction."""
                g = wave * i32(chunk) + i32(g)
                if const_expr(broadcast):
                    base = row0 * i32(groups) + g * rows
                    raw = ops.load(sx, l32 * i32(4), 1, base * i32(4))
                    return (
                        (h == i32(1)).select(raw, i32(ops.ONE_BITS)).bitcast(fx.Float32)
                    )
                out = []
                for q in range_constexpr(quads):
                    base = row0 * i32(groups) + g * rows + i32(q * 8)
                    v = ops.load(sx, h * i32(16), 4, base * i32(4))
                    out.append(
                        [i32(v[j]).bitcast(fx.Float32) for j in range_constexpr(4)]
                    )
                return out

            def load_scales(g):
                g = wave * i32(chunk) + i32(g)
                out = []
                for b in range_constexpr(ns):
                    base = (n_tile + i32(b)) * i32(groups * 128) + g * i32(128)
                    w = ops.load(ws, l32 * i32(4), 1, base)
                    out.append((ops.half(w, False), ops.half(w, True)))
                return out

            mask = i32(ops.NIBBLE_MASK)
            # INT32 sums that start at the bits of 1.5 * 2**23 read as FP32 values
            # 1.5 * 2**23 + D. That is exact here and replaces an int conversion.
            bias = fx.as_ir_value(Vec.filled(16, ops.INT_BIAS_BITS, fx.Int32))
            no_perm = fx.rocdl._blgp_attr(0)
            n64, n32 = chunk * 4, chunk * 8
            w_q = {i: load_w(i) for i in range_constexpr(min(weight_ahead, n64))}
            a_q = {i: load_a(i) for i in range_constexpr(min(activation_ahead, n32))}
            s_q = {0: (load_sums(0), load_scales(0))}
            acc = {}

            def lds_offset(b, quad, j):
                row = i32(quad * 8 + j) + h * i32(4)
                return (row * i32(32 * ns) + i32(b * 32) + l32) * i32(4)

            for g in range_constexpr(chunk):
                if const_expr(g + 1 < chunk):
                    s_q[g + 1] = (load_sums(g + 1), load_scales(g + 1))
                dot = {}
                for s in range_constexpr(steps):
                    i = g * steps + s
                    if const_expr(s % 2 == 0 and i // 2 + weight_ahead < n64):
                        w_q[i // 2 + weight_ahead] = load_w(i // 2 + weight_ahead)
                    if const_expr(i + activation_ahead < n32):
                        a_q[i + activation_ahead] = load_a(i + activation_ahead)
                    a_now = a_q.pop(i)
                    for b in range_constexpr(ns):
                        word = w_q[i // 2][b]
                        codes = []
                        for j in range_constexpr(2):
                            v = i32(word[2 * (s % 2) + j])
                            codes += [v & mask, v.shrui(i32(4)) & mask]
                        codes = fx.as_ir_value(Vec.from_elements(codes, fx.Int32))
                        old = bias if const_expr(s == 0) else dot[b]
                        dot[b] = rocdl.mfma_i32_32x32x32_i8_(
                            T.vec(16, T.i32),
                            fx.as_ir_value(a_now),
                            codes,
                            old,
                            0,
                            0,
                            no_perm,
                        )
                sums, scales = s_q.pop(g)
                for b in range_constexpr(ns):
                    w_scale, w_off = scales[b]
                    w_scale2 = ops.pair(w_scale, w_scale)
                    if const_expr(broadcast):
                        rhs = (h == i32(1)).select(w_off, fx.Float32(-ops.INT_BIAS))
                        d = Vec(ops.correct_dot(dot[b], sums, rhs))
                    else:
                        d = Vec(dot[b])
                        w_off2 = ops.pair(w_off, w_off)
                        unbias2 = Vec.filled(2, -ops.INT_BIAS, fx.Float32)
                    for q in range_constexpr(quads):
                        for j in range_constexpr(0, 4, 2):
                            t = q * 4 + j
                            if const_expr(broadcast):
                                v = ops.pair(d[t], d[t + 1])
                            else:
                                lo = i32(d[t]).bitcast(fx.Float32)
                                hi = i32(d[t + 1]).bitcast(fx.Float32)
                                dd = Vec(ops.pair(lo, hi)) + unbias2
                                ss = ops.pair(sums[q][j], sums[q][j + 1])
                                v = ops.fma2(w_off2, ss, dd)
                            if const_expr(g == 0):
                                old = Vec.filled(2, 0.0, fx.Float32)
                            else:
                                old = ops.pair(acc[b, q, j], acc[b, q, j + 1])
                            new = Vec(ops.fma2(w_scale2, v, old))
                            acc[b, q, j] = fx.Float32(new[0])
                            acc[b, q, j + 1] = fx.Float32(new[1])

            for (b, q, j), v in acc.items():
                ptr = ops.shared_ptr(lds_own, lds_offset(b, q, j))
                llvm.store(fx.as_ir_value(v), ptr, alignment=4)
            fx.gpu.barrier()

            # Read four columns per lane and reduce in wave order. Apply the
            # token scale once, after combining the FP32 partials.
            def partial(at, part):
                ptr = ops.shared_ptr(lds_all, at + i32(part * tile_bytes))
                return Vec(llvm.load(T.vec(4, T.f32), ptr, alignment=16))

            groups_n = 8 * ns
            count = c.rows * groups_n
            for it in range_constexpr(-(-count // threads)):
                idx = tid + i32(it * threads)
                r = idx // i32(groups_n)
                col = (idx % i32(groups_n)) * i32(4)
                row = row0 + r
                out_n = n_tile * i32(32) + col
                if (idx < i32(count)) & (row < m_rows) & (out_n < n_cols):
                    at = (r * i32(32 * ns) + col) * i32(4)

                    total = partial(at, 0)
                    for part in range_constexpr(1, waves):
                        total = total + partial(at, part)
                    scale = ops.load(xs, row * i32(4), 1).bitcast(fx.Float32)
                    lo_pair = ops.bf16_word(total[0] * scale, total[1] * scale)
                    hi_pair = ops.bf16_word(total[2] * scale, total[3] * scale)
                    word = Vec.from_elements([lo_pair, hi_pair], i32)
                    ops.store(word, y, (row * n_cols + out_n) * i32(2))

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
            grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def w4a8_mfma(qx, xs, sx, qw, ws, config):
    m, k = qx.shape
    if config.rows == 16 and m > 16:
        raise ValueError("The 16-row W4A8 tile requires M <= 16")
    n = qw.shape[0]
    y = qx.new_empty((m, n), dtype=torch.bfloat16)
    mb = -(-m // 32)
    nb = -(-n // (32 * config.tiles_n))
    grid = -(-nb // _XCDS) * _XCDS * mb
    ops.run(
        _build(k, config),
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
        grid,
    )
    return y
