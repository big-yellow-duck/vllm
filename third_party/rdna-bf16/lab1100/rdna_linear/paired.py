"""A GDN or QSA projection grid over two independently loaded BF16 weights."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .execute import projection_shape
from .iterate import _iterate_at, _iterate_parameters
from .mixed import MixedConfig, _mixed_dot_at
from .projection import _projection_at
from .row_dot import _row_dot_at, _row_parameters
from .stripe import _stripe_at

_COMPILED = {}
GDN = {(12288, 64), (6144, 32)}
QSA = {(9216, 640), (4608, 640)}
ROW_COUNTS = frozenset((*range(1, 9), 16, 24, 32, 40, 48, 56, 64, 128, 256, 512))


@flyc.jit
def _target(b, c, other, out, cut):
    gid = fx.block_idx.x
    active_weight, active_result = b, c
    if gid >= cut:
        active_weight = other
        active_result = out
        gid = gid - cut
    return active_weight, active_result, gid


@flyc.kernel
def _gdn_pair(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    other: fx.Tensor,
    out: fx.Tensor,
    KIND: fx.Constexpr,
    PARAMS: fx.Constexpr,
    MAIN: fx.Constexpr,
    SMALL: fx.Constexpr,
    ORDER: fx.Constexpr,
):
    if fx.const_expr(ORDER == 0):
        weight, result, idx = _target(b, c, other, out, MAIN)
    elif fx.const_expr(ORDER == 1):
        weight, result, idx = _target(other, out, b, c, SMALL)
    elif fx.const_expr(ORDER == 3):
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
    elif fx.const_expr(ORDER == 4):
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
    if fx.const_expr(KIND == 2):
        _mixed_dot_at(a, weight, result, *PARAMS, idx)
    elif fx.const_expr(KIND == 3):
        _stripe_at(a, weight, result, *PARAMS, idx)
    elif fx.const_expr(KIND == 5):
        _iterate_at(a, weight, result, *PARAMS, idx)
    elif fx.const_expr(KIND == 6):
        _row_dot_at(a, weight, result, *PARAMS, idx)
    else:
        _projection_at(a, weight, result, *PARAMS, idx)


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    other: fx.Tensor,
    out: fx.Tensor,
    KIND: fx.Constexpr,
    PARAMS: fx.Constexpr,
    MAIN: fx.Constexpr,
    SMALL: fx.Constexpr,
    ORDER: fx.Constexpr,
    THREADS: fx.Constexpr,
    stream: fx.Stream,
):
    _gdn_pair(a, b, c, other, out, KIND, PARAMS, MAIN, SMALL, ORDER).launch(
        grid=(MAIN + SMALL, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


@dataclass(frozen=True)
class Plan:
    shape: tuple[int, ...]
    args: tuple
    align_k: int
    align_n: int
    fixed: bool = False

    def compile(self, ts, stream, *, compile_only=False):
        tensors = []
        for i, t in enumerate(ts):
            q = flyc.from_torch_tensor(t, use_32bit_stride=True)
            if self.fixed:
                # The two weights have the same pitch and K. The local output
                # width and output stride still differ by projection.
                if i in (1, 3):
                    q.mark_shape_dynamic(0, self.align_n)
                elif i in (2, 4):
                    q.mark_shape_dynamic(1, self.align_n)
                    q.mark_stride_dynamic(0, min(64, self.align_n))
                tensors.append(q)
                continue
            if i in (1, 3):
                shape = (self.align_n, self.align_k)
            else:
                shape = (1, self.align_k if i == 0 else self.align_n)
            q.mark_shape_dynamic([0, 1], list(shape))
            q.mark_stride_dynamic(0, min(64, shape[1]))
            tensors.append(q)
        return flyc.compile(
            _launch, *tensors, *self.args, stream, compile_only=compile_only
        )

    def ready(self, device):
        return (device, self) in _COMPILED

    def checked(self, x, q, b):
        m, n, aux, _, _, _ = self.shape
        main = x.new_empty((m, n))
        small = x.new_empty((m, aux))
        tensors = (x, q, main, b, small)
        device = x.device
        stream = fx.Stream(torch.cuda.current_stream(device.index))
        key = device, self
        fn = _COMPILED.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Prewarm a paired projection before capture")
            fn = self.compile(tensors, stream, compile_only=True)
            _COMPILED[key] = fn
        fn(*tensors, *self.args, stream)
        return main, small

    def __call__(self, x, q, b):
        m, n, k = projection_shape(x, q)
        _, aux, _ = projection_shape(x, b)
        if (m, n, aux, k, q.stride(0), b.stride(0)) != self.shape:
            raise ValueError("Mismatched paired operands")
        with torch.cuda.device(x.device):
            return self.checked(x, q, b)


def _dots(m, k, c):
    j, w = c.cols, c.waves
    if (
        not 1 <= m <= 16
        or j not in (1, 2, 4, 8)
        or w not in (1, 2, 4, 8)
        or c.chains not in (1, 2, 4)
        or c.rotate not in (0, 1, 3, 5, 7)
    ):
        raise ValueError("Invalid paired dot configuration")
    if isinstance(c, MixedConfig):
        u = c.unroll
        if (
            m > 8
            or u not in (1, 2, 4, 8)
            or k % (256 * u)
            or not 0 <= c.hot <= u * j
            or c.hot_cache not in range(7)
        ):
            raise ValueError("Invalid paired mixed configuration")
        args = (
            m,
            j,
            w,
            u,
            c.chains,
            c.rotate,
            c.hot,
            c.hot_cache,
            k // 256 if c.rotate else 0,
        )
        return 2, args, m, w * j, 8, w
    if (
        w < 2
        or k % (256 * w)
        or c.parallel not in (0, 1)
        or (c.hot not in (-8, -4, -2) and not 0 <= c.hot <= k * j // (256 * w))
        or any(v not in range(7) for v in (c.hot_cache, c.store_cache, c.cache))
    ):
        raise ValueError("Invalid paired stripe configuration")
    args = (
        m,
        j,
        w,
        c.chains,
        c.cache,
        c.store_cache,
        c.hot,
        c.hot_cache,
        c.rotate,
        c.parallel,
        k // (256 * w),
    )
    return 3, args, m, j, 8, w


def _wmma(m, k, c, aux):
    bm, bn, bk = c.group_tile_m, c.group_tile_n, c.stage_k
    wm, wn = c.waves_m, c.waves_n
    direct, rotate = getattr(c, "direct", 0), getattr(c, "rotate", 0)
    left = getattr(c, "left_cache_modifier", 0)
    walk = getattr(c, "traversal", 0)
    pace = getattr(c, "cadence", 0)
    store = getattr(c, "store_cache", 3)
    axis = getattr(c, "rotate_axis", 0)
    if (
        min(wm, wn, bm, bn) < 1
        or wm * wn > 16
        or bm > 256
        or bn > 256
        or bm % (16 * wm)
        or bn % (16 * wn)
        or bk not in (32, 64, 128, 256, 512)
        or c.stages not in (1, 2)
        or k % (bk * c.stages)
        or c.pad not in (-1, 0, 8, 16)
        or c.schedule not in range(6)
        or not c.group_m
        or direct not in range(4)
        or rotate not in range(9)
        or axis not in range(4)
        or walk not in range(4)
        or pace not in (0, 1, 2, 4, 8, -1, -2, -4, -8)
        or any(v not in range(7) for v in (c.right_cache_modifier, left, store))
    ):
        raise ValueError("Invalid paired WMMA configuration")
    lds = sum(
        8 if direct & bit else c.stages * dim * (bk + max(0, c.pad))
        for bit, dim in ((1, bm), (2, bn))
    )
    width = 32 * wm * wn
    rows = width // (bk // 8)
    if lds > 32768 or width % (bk // 8) or bm % rows or bn % rows:
        raise ValueError("Invalid paired WMMA cooperative tile")
    # A common grouping on M is valid for both local output widths.
    tiles = (m + bm - 1) // bm
    group = min(tiles, abs(c.group_m))
    while tiles % group:
        group -= 1
    args = (
        bm,
        bn,
        bk,
        c.schedule,
        c.right_cache_modifier,
        left,
        c.pad,
        wm,
        wn,
        group,
        c.stages,
        int(aux < bn),
        direct,
        rotate,
        k // bk if rotate else 0,
        walk,
        pace,
        store,
        axis,
        1,
    )
    return 4, args, bm, bn, bk, wm * wn


def prepare(shape, spec):
    from .ops import resolve

    m, n, aux, k, pitch, other_pitch = shape
    if (
        m not in ROW_COUNTS
        or (n, aux) not in (GDN | QSA)
        or k != 2048
        or pitch not in (2048, 2112)
        or other_pitch != pitch
    ):
        raise ValueError("Unsupported pair shape or row stride")
    order = spec["order"]
    cfg = spec["config"]
    if cfg["kernel"] == "pair_lane":
        from .pair_lane import prepare_lane

        return prepare_lane(shape, spec)
    if cfg["kernel"] == "pair_policy":
        from .pair_policy import prepare_policy

        return prepare_policy(shape, spec)
    if cfg["kernel"] in ("stage_a", "local_k") or (
        cfg["kernel"] == "pair_prefetch" and "auxiliary" in cfg
    ):
        # The second branch can use local-K for the auxiliary projection.
        # Reuse the architecture-aware fragment layout and the owning cache.
        from lab1201.rdna_linear.paired import prepare as shared

        return shared(shape, spec)
    _, c = resolve(cfg)
    if cfg["kernel"] in ("mixed", "stripe"):
        kind, params, bm, bn, bk, waves = _dots(m, k, c)
    elif cfg["kernel"] in ("iterate", "row_dot"):
        # Each workgroup covers all M rows and exactly bn output columns.
        kind, prepare_tile = (
            (5, _iterate_parameters)
            if cfg["kernel"] == "iterate"
            else (6, _row_parameters)
        )
        params, bn = prepare_tile(m, n, k, c)
        bm, bk, waves = m, 8, c.waves
    elif cfg["kernel"] in (
        "prefetch",
        "stream",
        "pipeline",
        "wmma_schedule",
        "fixed_wmma",
    ):
        if cfg["kernel"] == "fixed_wmma" and c.specialize != 1:
            raise ValueError("Paired WMMA only specializes shared dimensions")
        kind, params, bm, bn, bk, waves = _wmma(m, k, c, aux)
    else:
        raise ValueError("Unsupported pair kernel")
    # The narrow WMMA projection can fit in one partial output column tile.
    # The existing buffer bounds zero-fill B reads past the end. Its last
    # store uses a per-column predicate so adjacent output rows are untouched.
    partial = kind == 4 and aux < bn <= 128 and (n, aux) in GDN
    small = 1 if partial else aux // bn
    if (
        order not in (0, 1, 2, 3, 4)
        or (order in (3, 4) and (n, aux) not in QSA)
        or n % bn
        or (aux % bn and not partial)
        or (order == 2 and (n % aux or not small or n // bn % small))
    ):
        raise ValueError("Invalid pair partition")
    rows = (m + bm - 1) // bm
    return Plan(
        shape,
        (kind, params, rows * (n // bn), rows * small, order, 32 * waves),
        bk,
        min(bn, aux),
        cfg["kernel"] == "fixed_wmma",
    )
