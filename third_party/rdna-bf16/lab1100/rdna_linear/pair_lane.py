"""Two-weight WMMA with separate, unchanged BF16 pitches and half-wave K loading.

Each CTA owns a complete column group from one matrix. Half-waves share
one K16 load, either for B only or for both operands. K order and all
operand addresses stay local to the corresponding projection.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from .paired import Plan, QSA, GDN, ROW_COUNTS, _target


@flyc.kernel
def _pair_lane_wmma(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    other: fx.Tensor,
    out: fx.Tensor,
    MAIN: fx.Constexpr,
    SMALL: fx.Constexpr,
    DISTRIBUTION: fx.Constexpr,
    BM: fx.Constexpr,
    BN: fx.Constexpr,
    BK: fx.Constexpr,
    W: fx.Constexpr,
    PACK: fx.Constexpr,
    MOVE: fx.Constexpr,
    CACHE: fx.Constexpr,
    ROTATE: fx.Constexpr,
    ORDER: fx.Constexpr,
    STORE: fx.Constexpr,
    ROWS: fx.Constexpr,
    COUNT: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    SPLIT: fx.Constexpr,
    CONTIG: fx.Constexpr,
):
    if fx.const_expr(DISTRIBUTION == 0):
        weight, result, idx = _target(b, c, other, out, MAIN)
    elif fx.const_expr(DISTRIBUTION == 1):
        weight, result, idx = _target(other, out, b, c, SMALL)
    elif fx.const_expr(DISTRIBUTION == 3):
        # Both QSA projections have 5 auxiliary blocks per 36 or 72 main
        # blocks. Place each auxiliary block at a cumulative-ratio crossing.
        block = fx.block_idx.x
        period = 41 if fx.const_expr(MAIN < 10 * SMALL) else 77
        phase = block * 5
        prev = phase // period
        weight, result = b, c
        idx = block - prev
        if phase % period >= period - 5:
            weight = other
            result = out
            idx = prev
    elif fx.const_expr(DISTRIBUTION == 4):
        # Give every eighth CTA to the auxiliary projection until complete.
        block = fx.block_idx.x
        position = block // 8
        weight, result = b, c
        idx = block - SMALL
        if position < SMALL:
            idx = block - position - 1
            if block % 8 == 0:
                weight = other
                result = out
                idx = position
    else:
        # One small block followed by an equal-size run of QKVZ blocks.
        block = fx.block_idx.x
        ratio = 1 + MAIN // SMALL
        position = block // ratio
        weight, result = b, c
        idx = block - position - 1
        if block % ratio == 0:
            weight = other
            result = out
            idx = position
    unit = fx.thread_idx.x // (32 * SPLIT)
    part = (fx.thread_idx.x // 32) % SPLIT
    seq = idx * W + unit
    lane = fx.thread_idx.x % 32
    if fx.const_expr(LAYOUT):
        col = seq % (fx.get_scalar(weight.shape[0]) // BN)
        row = seq // (fx.get_scalar(weight.shape[0]) // BN)
    else:
        row = seq % ROWS
        col = seq // ROWS
    ga = fx.rocdl.make_buffer_tensor(a, max_size=False)
    gb = fx.rocdl.make_buffer_tensor(weight, max_size=False)
    gc = fx.rocdl.make_buffer_tensor(result, max_size=False)
    at = fx.flat_divide(ga, (BM, 16))
    bt = fx.flat_divide(gb, (BN, 16))
    ah = fx.flat_divide(ga, (1, 8))
    bh = fx.flat_divide(gb, (1, 8))
    cc = fx.slice(fx.flat_divide(gc, (BM, BN)), (None, None, row, col))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mm = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 0, 0)))
    thread = mm.thr_slice(lane)
    acc = thread.make_fragment_C(cc)
    acc.fill(0)
    af = thread.make_fragment_A(fx.slice(at, (None, None, row, 0)))
    bf = thread.make_fragment_B(fx.slice(bt, (None, None, col, 0)))
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(ACT), fx.BFloat16)
    load_b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    cp_a = fx.make_tiled_copy_A(load_a, mm).get_slice(lane)
    cp_b = fx.make_tiled_copy_B(load_b, mm).get_slice(lane)
    a_dst = cp_a.retile(af)
    b_dst = cp_b.retile(bf)

    def restore(half, dst):
        src = half.load().bitcast(fx.Int32)
        data = fx.make_rmem_tensor(8, fx.Int32)
        for j in fx.range_constexpr(4):
            raw = fx.Int32(src[j])
            v = raw.ir_value()
            if fx.const_expr(MOVE == 0):
                lo = fx.Int32(fx.rocdl.ds_swizzle(v.type, v, fx.Int32(15).ir_value()))
                hi = fx.Int32(fx.rocdl.ds_swizzle(v.type, v, fx.Int32(527).ir_value()))
            elif fx.const_expr(MOVE == 1):
                peer = fx.Int32(
                    fx.rocdl.permlanex16(
                        v.type,
                        v,
                        v,
                        fx.Int32(0x76543210).ir_value(),
                        fx.Int32(-19088744).ir_value(),
                        True,
                        False,
                    )
                )
                lo = (lane < 16).select(raw, peer)
                hi = (lane < 16).select(peer, raw)
            elif fx.const_expr(MOVE == 2):
                peer = fx.Int32(
                    fx.rocdl.ds_swizzle(v.type, v, fx.Int32(16415).ir_value())
                )
                lo = (lane < 16).select(raw, peer)
                hi = (lane < 16).select(peer, raw)
            else:
                off = lane % 16 * 4
                lo = fx.Int32(fx.rocdl.ds_bpermute(v.type, off.ir_value(), v))
                hi = fx.Int32(fx.rocdl.ds_bpermute(v.type, (off + 64).ir_value(), v))
            data[j] = lo
            data[4 + j] = hi
        dst.store(data.load().bitcast(fx.BFloat16))

    def compute(step):
        offset = step
        if fx.const_expr(ROTATE):
            offset = (step + col * ROTATE) % COUNT
        for t in fx.range_constexpr(BK // 16):
            if fx.const_expr(SPLIT == 1):
                kk = offset * (BK // 16) + t
            elif fx.const_expr(CONTIG == 0):
                kk = (offset * (BK // 16) + t) * SPLIT + part
            elif fx.const_expr(CONTIG == 1):
                kk = (offset * SPLIT + part) * (BK // 16) + t
            else:
                kk = (offset + COUNT * part) * (BK // 16) + t
            if fx.const_expr(ORDER == 2 and PACK == 2):
                av = fx.slice(at, (None, None, row, kk))
                fx.copy(load_a, cp_a.partition_S(av), a_dst)
            if fx.const_expr(PACK & 2):
                for i in fx.range_constexpr(BN // 16):
                    data = fx.make_rmem_tensor(8, fx.BFloat16)
                    pos = fx.slice(
                        bh,
                        (0, None, col * BN + 16 * i + lane % 16, kk * 2 + lane // 16),
                    )
                    fx.copy(load_b, pos, data)
                    restore(data, fx.slice(bf, (None, i, 0)))
            else:
                bv = fx.slice(bt, (None, None, col, kk))
                fx.copy(load_b, cp_b.partition_S(bv), b_dst)
            if fx.const_expr(PACK & 1):
                for i in fx.range_constexpr(BM // 16):
                    tmp = fx.make_rmem_tensor(8, fx.BFloat16)
                    pos = fx.slice(
                        ah,
                        (0, None, row * BM + 16 * i + lane % 16, kk * 2 + lane // 16),
                    )
                    fx.copy(load_a, pos, tmp)
                    restore(tmp, fx.slice(af, (None, i, 0)))
            elif fx.const_expr(ORDER != 2 or PACK != 2):
                av = fx.slice(at, (None, None, row, kk))
                fx.copy(load_a, cp_a.partition_S(av), a_dst)
            fx.gemm(atom, acc, af, bf, acc)
            if fx.const_expr(ORDER == 1 and t + 1 == BK // 32):
                fx.rocdl.sched_barrier(0)

    for step in range(COUNT):
        compute(step)

    def finish():
        fragment = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
        for i in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
            fragment[i] = acc[i].to(fx.BFloat16)
        store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(STORE), fx.BFloat16)
        cp_c = fx.make_tiled_copy_C(store, mm).get_slice(lane)
        fx.copy(store, cp_c.retile(fragment), cp_c.partition_D(cc))

    if fx.const_expr(SPLIT == 1):
        finish()
    else:
        # Each K partition occupies one wave. The first wave keeps its
        # private result while the remaining waves publish only their FP32
        # partials, so the reduction uses SPLIT-1 shared copies per output.
        ELEMENTS = BM * BN // 32

        @fx.struct
        class Shared:
            values: fx.Array[fx.Float32, BM * BN * (SPLIT - 1) * W, 16]

        lds = fx.SharedAllocator().allocate(Shared).peek()
        view = lds.values.view(
            fx.make_layout(
                (4, 32, ELEMENTS // 4, SPLIT - 1, W),
                (1, 4, 128, BM * BN, BM * BN * (SPLIT - 1)),
            )
        )
        temp = fx.make_rmem_tensor(4, fx.Float32)
        atom128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        if part != 0:
            for j in fx.range_constexpr(ELEMENTS // 4):
                for k in fx.range_constexpr(4):
                    temp[k] = acc[4 * j + k]
                fx.copy(atom128, temp, fx.slice(view, (None, lane, j, part - 1, unit)))
        spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
        if part == 0:
            for source in fx.range_constexpr(SPLIT - 1):
                for j in fx.range_constexpr(ELEMENTS // 4):
                    fx.copy(
                        atom128, fx.slice(view, (None, lane, j, source, unit)), temp
                    )
                    for k in fx.range_constexpr(4):
                        acc[4 * j + k] = acc[4 * j + k] + temp[k]
            finish()


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    other: fx.Tensor,
    out: fx.Tensor,
    params: fx.Constexpr,
    total: fx.Constexpr,
    threads: fx.Constexpr,
    stream: fx.Stream,
):
    _pair_lane_wmma(a, b, c, other, out, *params).launch(
        grid=(total, 1, 1), block=(threads, 1, 1), stream=stream
    )


class LanePlan(Plan):
    def compile(self, ts, stream, *, compile_only=False):
        tensors = []
        for i, t in enumerate(ts):
            q = flyc.from_torch_tensor(t, use_32bit_stride=True)
            if i in (1, 3):
                q.mark_shape_dynamic(0, self.align_n)
            elif i in (2, 4):
                q.mark_shape_dynamic(1, self.align_n)
                q.mark_stride_dynamic(0, min(64, self.align_n))
            tensors.append(q)
        return flyc.compile(
            _launch, *tensors, *self.args, stream, compile_only=compile_only
        )


def prepare_lane(shape, spec):
    m, n, aux, k, pitch, alt = shape
    cfg = spec["config"]
    if (
        m not in ROW_COUNTS
        or (n, aux) not in (GDN | QSA)
        or k != 2048
        or pitch not in (2048, 2112)
        or alt != pitch
    ):
        raise ValueError("Unsupported cross-lane pair shape")
    bm, bn, bk, w = (cfg[t] for t in ("tile_m", "tile_n", "stage_k", "waves"))
    pack, move, cache, rotate, schedule, store, act, layout = (
        cfg[t]
        for t in (
            "pack",
            "move",
            "cache",
            "rotate",
            "schedule",
            "store_cache",
            "act",
            "layout",
        )
    )
    order = spec["order"]
    split = cfg.get("split", 1)
    contiguous = cfg.get("contiguous", 0)
    if (
        bm not in (16, 32, 48, 64)
        or bn not in (16, 32, 64)
        or bk not in (16, 32, 64, 128, 256)
        or k % bk
        or w not in (1, 2, 4, 8)
        or n % bn
        or aux % bn
        or pack not in (0, 1, 2, 3)
        or split not in (1, 2, 4, 8)
        or split * w > 16
        or k % (bk * split)
        or contiguous not in range(3)
        or (split - 1) * bm * bn * w > 16384
        or move not in range(4)
        or cache not in range(7)
        or act not in range(7)
        or store not in (0, 3)
        or schedule not in range(3)
        or rotate not in range(16)
        or layout not in (0, 1)
        or order not in range(5)
        or (order == 2 and n % aux)
        or (order in (3, 4) and (n, aux) not in QSA)
    ):
        raise ValueError("Invalid cross-lane partition")
    rows = (m + bm - 1) // bm
    if rows * (n // bn) % w or rows * (aux // bn) % w:
        raise ValueError("Partial wave group")
    main = rows * (n // bn) // w
    small = rows * (aux // bn) // w
    args = (
        main,
        small,
        order,
        bm,
        bn,
        bk,
        w,
        pack,
        move,
        cache,
        rotate,
        schedule,
        store,
        rows,
        k // bk // split,
        act,
        layout,
        split,
        contiguous,
    )
    return LanePlan(shape, (args, main + small, w * split * 32), bk, bn, True)
