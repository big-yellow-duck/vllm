"""Two independently staggered, full-K WMMA projections in one gfx1151 grid.

The large and small calls can traverse different axes and tile widths while
retaining a common wave count. Each CTA writes its final output directly.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from lab1100.rdna_linear.paired import GDN, QSA, Plan, _wmma
from lab1100.rdna_linear.projection import WMMAScheduleConfig, _projection_at


@flyc.jit
def _auxiliary(
    a,
    weight,
    out,
    gid,
    WAVES: fx.Constexpr,
    ROWS: fx.Constexpr,
    COLS: fx.Constexpr,
    AXIS: fx.Constexpr,
    SPAN: fx.Constexpr,
    CACHE: fx.Constexpr,
    UNROLL: fx.Constexpr,
):
    # Keep the auxiliary branch register-only. The main projection owns the
    # kernel's shared-memory allocator.
    tile = gid * WAVES + fx.thread_idx.x // 32
    lane = fx.thread_idx.x % 32
    if fx.const_expr(AXIS == 1):
        row = tile // COLS
        col = tile % COLS
        phase = row // SPAN
    else:
        row = tile % ROWS
        col = tile // ROWS
        phase = col // SPAN
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 0, 0)))
    thread = mma.thr_slice(lane)
    av = fx.flat_divide(fx.rocdl.make_buffer_tensor(a, max_size=False), (16, 16))
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(weight, max_size=False), (16, 16))
    cv = fx.flat_divide(fx.rocdl.make_buffer_tensor(out, max_size=False), (16, 16))
    dest = fx.slice(cv, (None, None, row, col))
    af = thread.make_fragment_A(fx.slice(av, (None, None, row, 0)))
    bf = thread.make_fragment_B(fx.slice(bv, (None, None, col, 0)))
    acc = thread.make_fragment_C(dest)
    acc.fill(0)
    left = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    right = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    acopy = fx.make_tiled_copy_A(left, mma).get_slice(lane)
    bcopy = fx.make_tiled_copy_B(right, mma).get_slice(lane)
    adst = acopy.retile(af)
    bdst = bcopy.retile(bf)

    def compute(step):
        start = (step * UNROLL + 8 * phase) % 128
        for u in fx.range_constexpr(UNROLL):
            offset = start + u
            fx.copy(
                right, bcopy.partition_S(fx.slice(bv, (None, None, col, offset))), bdst
            )
            fx.copy(
                left, acopy.partition_S(fx.slice(av, (None, None, row, offset))), adst
            )
            fx.gemm(atom, acc, af, bf, acc)

    for step in range(128 // UNROLL):
        compute(step)
    fragment = fx.make_rmem_tensor(acc.layout, fx.BFloat16)
    for i in fx.range_constexpr(fx.size(acc.shape).to_py_value()):
        fragment[i] = acc[i].to(fx.BFloat16)
    store = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), fx.BFloat16)
    copy = fx.make_tiled_copy_C(store, mma).get_slice(lane)
    fx.copy(store, copy.retile(fragment), copy.partition_D(dest))


@flyc.kernel
def _gdn_pair_staggered(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    other: fx.Tensor,
    out: fx.Tensor,
    PARAMS: fx.Constexpr,
    MAIN: fx.Constexpr,
    SMALL: fx.Constexpr,
    ORDER: fx.Constexpr,
):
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
        _auxiliary(a, other, out, j, *PARAMS[1])
    else:
        _projection_at(a, b, c, *PARAMS[0], i)


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    other: fx.Tensor,
    out: fx.Tensor,
    kind: fx.Constexpr,
    params: fx.Constexpr,
    main: fx.Constexpr,
    small: fx.Constexpr,
    order: fx.Constexpr,
    threads: fx.Constexpr,
    stream: fx.Stream,
):
    _gdn_pair_staggered(a, b, c, other, out, params, main, small, order).launch(
        grid=(main + small, 1, 1), block=(threads, 1, 1), stream=stream
    )


class Staggered(Plan):
    def compile(self, ts, stream, *, compile_only=False):
        args = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in ts]
        return flyc.compile(
            _launch, *args, *self.args, stream, compile_only=compile_only
        )


def geometry(m, n, b):
    # Each axis advances the measured start by eight K16 fragments per tile.
    if m not in (40, 48, 56, 64, 128, 256, 512) or (n, b) not in GDN | QSA:
        raise ValueError("Unsupported gfx1151 staggered pair")
    main = 2, {128: 32, 256: 64, 512: 96}.get(m, 16)
    if b == 640:
        aux = 2, 16 if m <= 128 else 32
    elif m == 128 and b == 32:
        aux = 2, 16
    else:
        aux = 1, 32 if m < 128 else 16
    return main, aux


def branch(m, width, code, axis, span):
    fields = {
        "bm",
        "bn",
        "bk",
        "wm",
        "wn",
        "stages",
        "cache",
        "direct",
        "schedule",
        "group",
    }
    if set(code) != fields or any(type(v) is not int for v in code.values()):
        raise ValueError("Invalid staggered projection parameters")
    bm, bn, bk = code["bm"], code["bn"], code["bk"]
    if (
        bk not in (32, 64, 128)
        or bn <= 0
        or width % bn
        or (bm if axis == 1 else bn) != span
    ):
        raise ValueError("A full-K tile must preserve the K16 start")
    mat = WMMAScheduleConfig(
        group_tile_m=bm,
        group_tile_n=bn,
        stage_k=bk,
        waves_m=code["wm"],
        waves_n=code["wn"],
        stages=code["stages"],
        direct=code["direct"],
        right_cache_modifier=code["cache"],
        pad=-1,
        schedule=code["schedule"],
        group_m=code["group"],
        store_cache=0,
        rotate_axis=axis,
        rotate=128 // bk,
    )
    _, params, _, _, _, waves = _wmma(m, 2048, mat, width)
    return params, ((m + bm - 1) // bm) * (width // bn), waves


def prepare(shape, spec):
    m, n, b, k, sx, sy = shape
    order, cfg = spec["order"], spec["config"]
    if not (
        set(cfg) == {"kernel", "main", "aux"}
        and cfg["kernel"] == "staggered_pair"
        and type(order) is int
        and order in (0, 1)
        and k == 2048
        and sx == sy in (2048, 2112)
    ):
        raise ValueError("Invalid gfx1151 staggered pair")
    main, aux = geometry(m, n, b)
    p, large, w = branch(m, n, cfg["main"], *main)
    code = cfg["aux"]
    rows, cols = (m + 15) // 16, b // 16
    if (
        set(code) != {"unroll", "cache"}
        or any(type(v) is not int for v in code.values())
        or code["cache"] not in range(7)
        or code["unroll"] not in (1, 2, 4, 8)
        or rows * cols % w
    ):
        raise ValueError("Incompatible staggered workgroups")
    q = (w, rows, cols, aux[0], aux[1] // 16, code["cache"], code["unroll"])
    small = rows * cols // w
    return Staggered(
        shape,
        (8, (p, q), large, small, order, 32 * w),
        8,
        16,
        True,
    )
