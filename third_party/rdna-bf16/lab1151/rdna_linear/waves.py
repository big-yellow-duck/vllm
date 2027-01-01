"""Experimental single-grid ordered wave groups for gfx1151 M=1–5.

All K reductions stay within a wave. Each wave writes either one full-K
16-column WMMA tile or one native wvSplitK-order row dot. Several independent
waves share a workgroup without exchanging partial sums.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from lab1100.rdna_linear.paired import GDN, QSA, Plan, _target
from lab1100.rdna_linear.row_dot import RowDotConfig, _row_dot_at, _row_parameters


@flyc.jit
def _wmma_at(
    a, b, c, col, UNROLL: fx.Constexpr, CACHE: fx.Constexpr, PACK: fx.Constexpr
):
    # 128 K16 blocks, with the first at offset 8*col (mod 128).
    lane = fx.thread_idx.x % 32
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 0, 0)))
    thread = mma.thr_slice(lane)
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (16, 16))
    weight = fx.rocdl.make_buffer_tensor(b, max_size=False)
    bv = fx.flat_divide(weight, (16, 16))
    halves = fx.flat_divide(weight, (1, 8))
    cv = fx.flat_divide(fx.rocdl.make_buffer_tensor(c, max_size=False), (16, 16))
    result = fx.slice(cv, (None, None, 0, col))
    acc = thread.make_fragment_C(result)
    acc.fill(0)
    af = thread.make_fragment_A(fx.slice(av, (None, None, 0, 0)))
    bf = thread.make_fragment_B(fx.slice(bv, (None, None, col, 0)))
    left = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    right = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    acopy = fx.make_tiled_copy_A(left, mma).get_slice(lane)
    bcopy = fx.make_tiled_copy_B(right, mma).get_slice(lane)
    adst = acopy.retile(af)
    bdst = bcopy.retile(bf)

    def compute(step):
        start = (step * UNROLL + 8 * col) % 128
        for u in fx.range_constexpr(UNROLL):
            k = start + u
            if fx.const_expr(PACK):
                # A wave32 WMMA replicates K16 across two halves. Issue one
                # K8 load per lane and exchange halves before the matrix op.
                half = fx.make_rmem_tensor(8, fx.BFloat16)
                slot = fx.slice(
                    halves, (0, None, col * 16 + lane % 16, k * 2 + lane // 16)
                )
                fx.copy(right, slot, half)
                src = half.load().bitcast(fx.Int32)
                data = fx.make_rmem_tensor(8, fx.Int32)
                for j in fx.range_constexpr(4):
                    v = fx.Int32(src[j]).ir_value()
                    data[j] = fx.Int32(
                        fx.rocdl.ds_swizzle(v.type, v, fx.Int32(15).ir_value())
                    )
                    data[4 + j] = fx.Int32(
                        fx.rocdl.ds_swizzle(v.type, v, fx.Int32(527).ir_value())
                    )
                fx.slice(bf, (None, 0, 0)).store(data.load().bitcast(fx.BFloat16))
            else:
                fx.copy(
                    right, bcopy.partition_S(fx.slice(bv, (None, None, col, k))), bdst
                )
            fx.copy(left, acopy.partition_S(fx.slice(av, (None, None, 0, k))), adst)
            fx.gemm(atom, acc, af, bf, acc)

    for step in range(128 // UNROLL):
        compute(step)

    fragment = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
    for i in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
        fragment[i] = acc[i].to(fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), fx.BFloat16)
    out = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    fx.copy(store, out.retile(fragment), out.partition_D(result))


@flyc.kernel
def _gdn_pair_waves(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    other: fx.Tensor,
    out: fx.Tensor,
    MIX: fx.Constexpr,
    P: fx.Constexpr,
    MAIN: fx.Constexpr,
    SMALL: fx.Constexpr,
    ORDER: fx.Constexpr,
    WAVES: fx.Constexpr,
):
    wave = fx.thread_idx.x // 32
    if fx.const_expr(MIX):
        g = fx.block_idx.x
        if fx.const_expr(ORDER == 0):
            small = g >= MAIN
            i = g
            j = g - MAIN
        else:
            small = g < SMALL
            i = g - SMALL
            j = g
        if small:
            _row_dot_at(a, other, out, *P[0], j * WAVES + wave)
        else:
            _wmma_at(a, b, c, i * WAVES + wave, *P[1])
    else:
        if fx.const_expr(ORDER == 0):
            weight, result, g = _target(b, c, other, out, MAIN)
        else:
            weight, result, g = _target(other, out, b, c, SMALL)
        _row_dot_at(a, weight, result, *P[0], g * WAVES + wave)


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    other: fx.Tensor,
    out: fx.Tensor,
    mix: fx.Constexpr,
    params: fx.Constexpr,
    main: fx.Constexpr,
    small: fx.Constexpr,
    order: fx.Constexpr,
    threads: fx.Constexpr,
    stream: fx.Stream,
):
    _gdn_pair_waves(
        a, b, c, other, out, mix, params, main, small, order, threads // 32
    ).launch(grid=(main + small, 1, 1), block=(threads, 1, 1), stream=stream)


class WavePlan(Plan):
    def compile(self, ts, stream, *, compile_only=False):
        tensors = []
        for i, t in enumerate(ts):
            q = flyc.from_torch_tensor(t, use_32bit_stride=True)
            if not self.args[0]:
                if i in (1, 3):
                    q.mark_shape_dynamic(0, self.align_n)
                elif i in (2, 4):
                    q.mark_shape_dynamic(1, self.align_n)
                    q.mark_stride_dynamic(0, self.align_n)
            tensors.append(q)
        return flyc.compile(
            _launch, *tensors, *self.args, stream, compile_only=compile_only
        )


def prepare(shape, spec):
    m, n, b, k, pitch, p2 = shape
    c = spec["config"]
    waves = c["waves"]
    order = spec["order"]
    if not (
        1 <= m <= 5
        and (n, b) in (GDN | QSA)
        and k == 2048
        and pitch == p2 == 2112
        and set(c) == {"kernel", "waves", "cache", "pack", "unroll", "dot"}
        and c["kernel"] == "ordered_waves"
        and waves in (1, 2, 4, 8)
        and c["cache"] in range(7)
        and c["pack"] in (0, 1)
        and c["unroll"] in (1, 2, 4, 8)
        and order in (0, 1)
        and all(
            type(v) is int
            for v in (
                waves,
                order,
                c["cache"],
                c["pack"],
                c["unroll"],
                *c["dot"].values(),
            )
        )
    ):
        raise ValueError("Unsupported gfx1151 wave group")
    dot = RowDotConfig(**c["dot"])
    params, j = _row_parameters(m, b, k, dot)
    mix = int(m > 1 and n > 9000)
    main = 16 if mix else j
    if dot.reduction != 4 or n % (main * waves) or b % (j * waves):
        raise ValueError("Partial native wave group")
    wm = (c["unroll"], c["cache"], c["pack"])
    return WavePlan(
        shape,
        (mix, (params, wm), n // (main * waves), b // (j * waves), order, 32 * waves),
        8,
        32,
        True,
    )
