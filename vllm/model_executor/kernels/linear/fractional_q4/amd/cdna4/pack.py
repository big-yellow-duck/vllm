# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Retile G256 codes and interleave the FP16 scale and offset for MFMA."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr.typing import T

from . import common as ops


@cache
def _build(width):
    threads = width * 8

    @flyc.kernel(name=f"fq4_pack_{width}x256", known_block_size=[threads, 1, 1])
    def kernel(
        qw: fx.Int64,
        ws: fx.Int64,
        off: fx.Int64,
        out: fx.Int64,
        meta: fx.Int64,
        n: fx.Int32,
        groups: fx.Int32,
    ):
        i = fx.Int32
        block = fx.block_idx.x
        tid = fx.thread_idx.x
        # Adjacent lanes read 32 consecutive bytes from the same row.
        row = tid // i(2) % i(width)
        strip = tid // i(width * 2) * i(2) + tid % i(2)
        g = ops.uniform(block % groups)
        # One block packs one group from each of width consecutive rows.
        base = (block - g) * i(width) + g
        src = base + row * groups
        size = n * (groups * i(128))
        words = ops.load(ops.rsrc(qw, size), src * i(128) + strip * i(16), 4)
        codes = ops.rsrc(out, size)
        for j in fx.range_constexpr(4):
            raw = i(words[j])
            if fx.const_expr(width == 32):
                # Byte j holds code j in its low nibble, j+4 in its high nibble.
                v = fx.Uint32(raw)
                a = (v & 15) | ((v >> 12) & 240)
                b = ((v << 4) & 0xF00) | ((v >> 8) & 0xF000)
                c = ((v << 8) & 0xF0000) | ((v >> 4) & 0xF00000)
                d = ((v << 12) & 0xF000000) | (v & fx.Uint32(0xF0000000))
                raw = i(a | b | c | d)
                dest = (
                    block * i(4096)
                    + strip // i(2) * i(1024)
                    + i(j // 2 * 512)
                    + row * i(16)
                    + strip % i(2) * i(8)
                    + i(j % 2 * 4)
                )
            else:
                dest = (block * i(8) + strip) * i(256) + (i(j * 16) + row) * i(4)
            ops.store(raw, codes, dest)
        if tid < i(width):
            factor_index = base + tid * groups

            def read(ptr):
                at = ptr + fx.Int64(factor_index) * fx.Int64(2)
                p = fx.inttoptr(
                    fx.PointerType.get(T.i16, fx.AddressSpace.Global, 2), at
                )
                return i(fx.Int16(fx.ptr_load(p, result_type=T.i16)))

            v = (read(ws) & i(65535)) | (read(off) << i(16))
            ops.store(
                v, ops.rsrc(meta, n * (groups * i(4))), (block * i(width) + tid) * i(4)
            )

    def launch(
        qw: fx.Int64,
        ws: fx.Int64,
        off: fx.Int64,
        out: fx.Int64,
        meta: fx.Int64,
        n: fx.Int32,
        groups: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(qw, ws, off, out, meta, n, groups).launch(
            grid=(n // width * groups, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def pack(qw, ws, off, *, w4a16):
    n, groups = ws.shape
    codes = torch.empty(qw.shape, device=qw.device, dtype=qw.dtype)
    meta = ws.new_empty((2, n, groups))
    inputs = tuple(t.contiguous() for t in (qw, ws, off))
    ops.run(
        _build(16 if w4a16 else 32),
        qw.device,
        *(t.data_ptr() for t in inputs),
        codes.data_ptr(),
        meta.data_ptr(),
        n,
        groups,
    )
    # The kernel writes interleaved FP16 pairs. Return consecutive halves of
    # that byte stream so each checkpoint parameter still has its own range.
    return codes, *meta.unbind(0)
