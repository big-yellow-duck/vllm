"""One GDN or QSA input projection grid over two independently loaded BF16 weights."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .dot import _bf16_dot_at
from .execute import projection_shape
from .group_dot import _group_dot_at
from .local_k import _local_k_at
from .packed import _packed_at
from .projection import _projection_at
from .stage_a import StageA, _stage_a_at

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


def _overlay(kind, primary, auxiliary):
    # The branch is uniform within the entire CTA, including barriers. A CTA
    # needs only its own layout. Reserve the larger LDS region, never both.
    bm, bn, bk = primary[:3]
    if kind == 6:

        @fx.struct
        class Main:
            a: fx.Array[fx.BFloat16, primary[9] * bm * bk, 16]
    else:
        pitch = bk + max(primary[5], 0)

        @fx.struct
        class Main:
            a: fx.Array[fx.BFloat16, primary[9] * bm * pitch, 16]
            b: fx.Array[fx.BFloat16, primary[9] * bn * pitch, 16]

    @fx.struct
    class Aux:
        partial: fx.Array[fx.Float32, auxiliary[0] * auxiliary[1] * auxiliary[5], 16]

    @fx.union
    class Scratch:
        main: Main
        aux: Aux

    return fx.SharedAllocator().allocate(Scratch)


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
    if fx.const_expr(KIND == 7):
        workspace = _overlay(*PARAMS)
        gid = fx.block_idx.x
        if fx.const_expr(ORDER == 0):
            is_aux = gid >= MAIN
            idx = gid
            aux_idx = gid - MAIN
        elif fx.const_expr(ORDER == 1):
            is_aux = gid < SMALL
            idx = gid - SMALL
            aux_idx = gid
        else:
            rate = MAIN // SMALL + 1
            is_aux = (gid % rate) == 0
            aux_idx = gid // rate
            idx = gid - aux_idx - 1
        if is_aux:
            _local_k_at(a, other, out, *PARAMS[2], aux_idx, workspace.aux)
        else:
            if fx.const_expr(PARAMS[0] == 6):
                _stage_a_at(a, b, c, *PARAMS[1], idx, workspace.main)
            else:
                _projection_at(a, b, c, *PARAMS[1], idx, workspace.main)
    else:
        if fx.const_expr(ORDER == 0):
            weight, result, idx = _target(b, c, other, out, MAIN)
        elif fx.const_expr(ORDER == 1):
            weight, result, idx = _target(other, out, b, c, SMALL)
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
        if fx.const_expr(KIND == 1):
            _local_k_at(a, weight, result, *PARAMS, idx)
        elif fx.const_expr(KIND == 2):
            _bf16_dot_at(a, weight, result, *PARAMS, idx)
        elif fx.const_expr(KIND == 3):
            _packed_at(a, weight, result, *PARAMS, idx)
        elif fx.const_expr(KIND == 4):
            _group_dot_at(a, weight, result, *PARAMS, idx)
        elif fx.const_expr(KIND == 6):
            _stage_a_at(a, weight, result, *PARAMS, idx)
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

    def compile(self, ts, stream, *, compile_only=False):
        tensors = []
        for i, t in enumerate(ts):
            q = flyc.from_torch_tensor(t, use_32bit_stride=True)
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
                raise RuntimeError("Prewarm the paired projections before capture")
            fn = self.compile(tensors, stream, compile_only=True)
            _COMPILED[key] = fn
        fn(*tensors, *self.args, stream)
        return main, small

    def __call__(self, x, q, b):
        m, n, k = projection_shape(x, q)
        _, aux, _ = projection_shape(x, b)
        if (m, n, aux, k, q.stride(0), b.stride(0)) != self.shape:
            raise ValueError("Mismatched paired projections")
        with torch.cuda.device(x.device):
            return self.checked(x, q, b)


def _parameters(m, n, aux, k, key, c):
    if key == "local_k":
        bm, bn, bk, w = c.group_tile_m, c.group_tile_n, c.stage_k, c.waves_k
        if (
            bm not in (16, 32, 48, 64)
            or bn not in (16, 32, 64)
            or bk not in (64, 128, 256, 512, 1024)
            or w not in (2, 4, 8, 16)
            or bk % (16 * w)
            or 4 * bm * bn * w > 65536
            or (bm + bn) * bk // w > 8192
            or c.distributed not in (0, 1)
            or (c.distributed and bm * bn > 256 * w and bm * bn % (256 * w))
            or c.contiguous not in (0, 1)
            or c.store_cache not in range(7)
            or c.right_cache_modifier not in range(7)
            or c.shift not in range(4)
        ):
            raise ValueError("Invalid split K geometry")
        params = (
            bm,
            bn,
            bk,
            c.right_cache_modifier,
            c.contiguous,
            w,
            c.distributed,
            c.store_cache,
            c.shift,
            k // bk if c.shift else 0,
        )
        return 1, params, bm, bn, bk, w
    if key == "dot":
        w, j, d, l, u = c.waves, c.cols, c.chains, c.lanes, c.unroll
        if (
            m > 8
            or w not in (1, 2, 4, 8)
            or j not in (1, 2, 4, 8)
            or d not in (1, 2, 4)
            or l not in (4, 8, 16, 32)
            or u not in (1, 2, 4)
            or c.store_cache not in range(7)
            or c.cache not in range(7)
            or c.packed not in (0, 1)
            or (c.fixed_k and (c.fixed_k != k or u != 1 or k > 8 * l * 32))
        ):
            raise ValueError("Invalid BF16 dot geometry")
        return (
            2,
            (
                m,
                c.fixed_k,
                l,
                u,
                j,
                w,
                c.cache,
                d,
                c.store_cache,
                c.packed,
                int(k % (8 * l * u) != 0),
            ),
            m,
            32 * w // l * j,
            8,
            w,
        )
    if key == "packed":
        w, j = c.waves, c.cols
        if (
            m > 16
            or j not in (1, 2, 4, 8)
            or w not in (1, 2, 4, 8)
            or k % (256 * w)
            or c.cache not in range(7)
            or c.chains not in (1, 2, 4)
            or c.fold not in (0, 1)
            or c.fixed_k not in (0, 1)
            or c.rotate not in (0, 1, 3)
            or m * j * (1 if c.fold else w) > 512
        ):
            raise ValueError("Invalid cooperative dot geometry")
        return (
            3,
            (
                m,
                j,
                w,
                c.chains,
                c.cache,
                c.rotate,
                c.fold,
                k if c.fixed_k or c.rotate else 0,
            ),
            m,
            j,
            8,
            w,
        )
    if key == "group_dot":
        w, g = c.waves, c.groups
        if (
            w not in (2, 4, 8)
            or m % w
            or k % (256 * w)
            or m * k // w > 8192
            or m > 16
            or g not in range(1, 4097)
            or c.cache not in range(7)
            or c.chains not in (1, 2, 4)
            or c.contiguous not in (0, 1)
        ):
            raise ValueError("Invalid distributed dot geometry")
        return 4, (m, k, w, g, c.cache, c.chains, c.contiguous), m, 1, 8, w
    if key == "stage_a":
        bm, bn, bk, w = c.tile_m, c.tile_n, c.stage_k, c.waves
        if (
            bm not in (16, 32, 48, 64, 128)
            or bn not in (16, 32, 64, 128, 256)
            or bk not in (32, 64, 128, 256)
            or w not in (1, 2, 4, 8)
            or bn % (w * 16)
            or k % (2 * bk)
            or (32 * w) % (bk // 8)
            or bm % (32 * w // (bk // 8))
            or c.rotate not in range(5)
            or c.schedule not in (0, 1, 2)
            or c.stages not in (1, 2)
            or c.cache not in range(7)
            or c.store_cache not in range(7)
            or 2 * bm * bk * c.stages > 65536
        ):
            raise ValueError("Invalid activation staging geometry")
        params = (
            bm,
            bn,
            bk,
            w,
            c.cache,
            c.store_cache,
            c.schedule,
            c.rotate,
            k // bk if c.rotate else 0,
            c.stages,
            int(aux % bn != 0),
        )
        return 6, params, bm, bn, bk, w
    if key == "pair_prefetch":
        bm, bn, bk, wm, wn = (
            c.group_tile_m,
            c.group_tile_n,
            c.stage_k,
            c.waves_m,
            c.waves_n,
        )
        w = wm * wn
        if (
            min(wm, wn) < 1
            or w > 16
            or bm not in (16, 32, 48, 64, 128, 256)
            or bn not in (16, 32, 64, 128, 256)
            or bm % (16 * wm)
            or bn % (16 * wn)
            or bk not in (32, 64, 128, 256, 512)
            or c.stages not in (1, 2)
            or k % (bk * c.stages)
            or c.pad not in (-1, 0, 8, 16)
            or c.schedule not in (0, 1, 2)
            or c.group_m < 1
            or c.group_n != 1
            or c.rotate not in range(5)
            or c.ahead not in (0, 1)
            or (c.ahead and c.stages != 2)
            or c.store_cache not in range(7)
            or c.right_cache_modifier not in range(7)
            or 2 * c.stages * (bm + bn) * (bk + max(0, c.pad)) > 65536
            or (32 * w) % (bk // 8)
            or bm % (32 * w // (bk // 8))
            or bn % (32 * w // (bk // 8))
        ):
            raise ValueError("Invalid staged geometry")
        tiles = (m + bm - 1) // bm
        gm = min(tiles, c.group_m)
        while tiles % gm:
            gm -= 1
        params = (
            bm,
            bn,
            bk,
            c.schedule,
            c.right_cache_modifier,
            c.pad,
            wm,
            wn,
            gm,
            c.stages,
            int(aux % bn != 0),
            1,
            c.store_cache,
            c.rotate,
            k // bk if c.rotate else 0,
            c.ahead,
        )
        return 5, params, bm, bn, bk, w
    raise ValueError("Unsupported R9700 paired kernel")


def prepare(shape, spec):
    from .ops import resolve

    m, n, aux, k, pitch, other = shape
    cfg = dict(spec["config"])
    separate = cfg.pop("auxiliary", None)
    key = cfg["kernel"]
    # The gfx11 post-load pitch adds 64 BF16 elements.
    valid_pitches = (
        (2048, 2112)
        if key in ("local_k", "stage_a")
        or (key == "pair_prefetch" and separate is not None)
        else (2048,)
    )
    if (
        m not in ROW_COUNTS
        or (n, aux) not in (GDN | QSA)
        or k != 2048
        or pitch not in valid_pitches
        or other != pitch
    ):
        raise ValueError("Expected matching supported Qwen projection pitches")
    order = spec["order"]
    if (n, aux) in QSA and order not in (0, 1):
        raise ValueError("Invalid QSA block order")
    if separate is not None and key not in ("stage_a", "pair_prefetch"):
        raise ValueError("A separate auxiliary tile requires a staged main")
    if key in ("mixed", "stripe", "prefetch", "pipeline", "wmma_schedule", "stream"):
        from lab1100.rdna_linear.paired import prepare as shared

        return shared(shape, spec)
    if key == "stage_a":
        c = StageA(**{k: v for k, v in cfg.items() if k != "kernel"})
    else:
        _, c = resolve(dict(cfg, kernel="prefetch" if key == "pair_prefetch" else key))
    kind, params, bm, bn, bk, waves = _parameters(m, n, aux, k, key, c)
    if order not in (0, 1, 2) or n % bn or (aux % bn and kind not in (5, 6)):
        raise ValueError("Invalid projection pair partition")
    rows = (m + bm - 1) // bm
    main, small = rows * (n // bn), rows * ((aux + bn - 1) // bn)
    if kind == 4:
        main, small = min(c.groups, n), min(c.groups, aux)
    if separate is not None:
        if not isinstance(separate, dict) or separate.get("kernel") != "local_k":
            raise ValueError("Separate tail requires a staged main")
        _, other_config = resolve(separate)
        _, extra, other_bm, other_bn, other_bk, w2 = _parameters(
            m, aux, aux, k, "local_k", other_config
        )
        if w2 != waves or aux % other_bn:
            raise ValueError("Incompatible main and auxiliary groups")
        small = ((m + other_bm - 1) // other_bm) * (aux // other_bn)
        # The large grid has no column tail. The auxiliary grid uses
        # complete local-K tiles, so disable the shared guarded-store path.
        primary = params[:10] + (0,) + params[11:]
        kind, params = 7, (kind, primary, extra)
        bk = max(bk, other_bk)
        bn = min(bn, other_bn)
    if order == 2 and main % small:
        raise ValueError("Interleaving requires equal groups")
    return Plan(
        shape, (kind, params, main, small, order, 32 * waves), bk, min(bn, aux & -aux)
    )
