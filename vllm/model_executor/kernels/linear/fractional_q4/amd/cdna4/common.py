# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL launch and buffer operations for gfx950."""

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl, scf
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.utils import env

# Masked vector accesses use this out-of-range offset for buffers below 2 GiB.
OOB = 0x7FFF_FFF0

# FP32 values near 1.5 * 2**23 have unit spacing. For any signed
# G256 dot (abs(dot) <= 256 * 127 * 15), adding dot to the bits of
# this bias and reinterpreting as FP32 is exactly bias + dot.
INT_BIAS = 1.5 * 2**23
INT_BIAS_BITS = 0x4B400000
ONE_BITS = 0x3F800000
NIBBLE_MASK = 0x0F0F0F0F

# On gfx950, LLVM can reserve half the VGPRs for accumulators and spill
# the live operands of multi-wave MFMA tiles. Newer FlyDSL versions
# already apply this hint for two or more waves per execution unit.
MFMA_ATTRS = {"llvm.passthrough": [["amdgpu-agpr-alloc", "0"]]}


_compiled: dict[tuple, Callable] = {}


def run(launch, device, *args, waves_per_eu=0):
    # HIP module handles are local to the device, even for identical ISAs.
    key = launch, device
    compiled = _compiled.get(key)
    if compiled is not None and not env.compile.compile_only:
        # The compiled ABI accepts a HIP stream handle. Avoid constructing a
        # Python Stream for every launch, including each graph capture.
        compiled(*args, torch._C._cuda_getCurrentRawStream(device.index))
        return
    jit = flyc.jit(launch)
    if waves_per_eu:
        jit.compile_hints["waves_per_eu"] = waves_per_eu
    jit.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
    # compile also executes the first call.
    compiled = flyc.compile(jit, *args, torch.cuda.current_stream(device))
    if compiled is not None and not env.compile.compile_only:
        _compiled[key] = compiled


def call(ty, name, *args):
    return llvm.call_intrinsic(ty, name, [fx.as_ir_value(a) for a in args], [], [])


def uniform(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(fx.Int32(v))))


def rsrc(addr, size):
    # Delegate the raw descriptor to FlyDSL. Its ROCDL lowering selects
    # the record-count type for the installed compiler.
    ptr = fx.inttoptr(fx.PointerType.get(T.i8, fx.AddressSpace.Global, 1), addr)
    buf = fx.rocdl.make_buffer_ptr(ptr, num_records_bytes=size)
    return fx.rocdl.get_buffer_rsrc(buf)


def load(res, byte_off, width, soffset=0, cache_modifier=0):
    value = rocdl.raw_ptr_buffer_load(
        T.i32 if width == 1 else T.vec(width, T.i32),
        res,
        fx.Int32(byte_off).ir_value(),
        fx.Int32(soffset).ir_value(),
        aux=ir.IntegerAttr.get(T.i32, cache_modifier),
    )
    return fx.Int32(value) if width == 1 else Vec(value)


def store(value, res, byte_off, soffset=0):
    rocdl.raw_ptr_buffer_store(
        fx.as_ir_value(value),
        res,
        fx.Int32(byte_off).ir_value(),
        fx.Int32(soffset).ir_value(),
        aux=ir.IntegerAttr.get(T.i32, 0),
    )


def shared_ptr(base, offset):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), fx.as_ir_value(base + offset))


def dma(buf, dst, voff, soff):
    # The destination and the scalar source offset are uniform per wave.
    rocdl.raw_ptr_buffer_load_async_lds(
        buf,
        shared_ptr(dst, fx.Int32(0)),
        fx.Int32(16).ir_value(),
        fx.as_ir_value(voff),
        fx.as_ir_value(soff),
        fx.Int32(0).ir_value(),
        aux=ir.IntegerAttr.get(T.i32, 0),
    )


def half(word, high):
    bits = word.shrui(fx.Int32(16)) if high else word
    return fx.Float32(bits.to(fx.Int16).bitcast(fx.Float16))


def pair(a, b):
    return fx.as_ir_value(Vec.from_elements([a, b], fx.Float32))


def bf16_word(a, b):
    return fx.Int32(fx.rocdl.cvt_pk_bf16_f32(fx.as_ir_value(a), fx.as_ir_value(b)))


def fma2(a, b, c):
    return call(T.vec(2, T.f32), "llvm.fma.v2f32", a, b, c)


def correct_dot(dot, sums, rhs):
    """Remove the exact integer bias, then add the G256 offset correction."""
    # The two K terms in a 32x32x2 FP32 MFMA are ordered. Lanes 0:32
    # supply 1 * -(1.5 * 2**23), lanes 32:64 supply sum(x) * offset.
    # Reversing these would lose low bits near zero.
    return rocdl.mfma_f32_32x32x2f32_(
        T.vec(16, T.f32),
        fx.as_ir_value(sums),
        fx.as_ir_value(rhs),
        llvm.bitcast(T.vec(16, T.f32), fx.as_ir_value(dot)),
        0,
        0,
        fx.rocdl._blgp_attr(0),
    )


def loop_op(count, state):
    idx = ir.IndexType.get()
    stop = (
        arith.ConstantOp(idx, count)
        if isinstance(count, int)
        else arith.IndexCastOp(idx, fx.as_ir_value(count))
    )
    return scf.ForOp(
        arith.ConstantOp(idx, 0).result,
        stop.result,
        arith.ConstantOp(idx, 1).result,
        [fx.as_ir_value(v) for v in state],
    )
