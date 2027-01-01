"""Try 16-column waves that start at the same or a neighboring A fragment.

The launch retains each column's exact measured K16 offset. Reordering
the grid changes the distance between independent columns in one workgroup.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from lab1100.rdna_linear.paired import GDN, QSA, Plan
from lab1100.rdna_linear.row_dot import RowDotConfig, _row_dot_at, _row_parameters
from .waves import _wmma_at


@flyc.kernel
def _gdn_pair_interleave(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    other: fx.Tensor,
    out: fx.Tensor,
    HYBRID: fx.Constexpr,
    P: fx.Constexpr,
    MAIN: fx.Constexpr,
    SMALL: fx.Constexpr,
    ORDER: fx.Constexpr,
    WAVES: fx.Constexpr,
):
    wave = fx.thread_idx.x // 32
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
        if fx.const_expr(HYBRID):
            _row_dot_at(a, other, out, *P[0], j * WAVES + wave)
        else:
            col = j * WAVES + wave
            if fx.const_expr(SMALL * WAVES != P[3]):
                if col < P[3]:
                    _wmma_at(a, other, out, col, *P[1])
            else:
                _wmma_at(a, other, out, col, *P[1])
    else:
        GAP = P[2]
        col = (i // GAP) * (GAP * WAVES) + wave * GAP + i % GAP
        _wmma_at(a, b, c, col, *P[1])


@flyc.jit
def _launch(
    a: fx.Tensor,
    b: fx.Tensor,
    c: fx.Tensor,
    other: fx.Tensor,
    out: fx.Tensor,
    hybrid: fx.Constexpr,
    params: fx.Constexpr,
    main: fx.Constexpr,
    small: fx.Constexpr,
    order: fx.Constexpr,
    threads: fx.Constexpr,
    stream: fx.Stream,
):
    _gdn_pair_interleave(
        a, b, c, other, out, hybrid, params, main, small, order, threads // 32
    ).launch(grid=(main + small, 1, 1), block=(threads, 1, 1), stream=stream)


class Interleaved(Plan):
    def compile(self, ts, stream, *, compile_only=False):
        args = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in ts]
        return flyc.compile(
            _launch, *args, *self.args, stream, compile_only=compile_only
        )


def prepare(shape, spec):
    m, n, b, k, sx, sy = shape
    order = spec["order"]
    cfg = spec["config"]
    waves = cfg["waves"]
    gap = cfg["gap"]
    if not (
        set(cfg) == {"kernel", "waves", "gap", "unroll", "pack", "cache"}
        and cfg["kernel"] == "interleaved_waves"
        and (n, b) in GDN | QSA
        and ((2 <= m <= 5 and n > 9000) or m in (6, 7, 8, 16))
        and k == 2048
        and sx == sy in (2048, 2112)
        and order in (0, 1)
        and cfg["pack"] in (0, 1)
        and cfg["cache"] in range(7)
        and cfg["unroll"] in (1, 2, 4, 8)
        and waves in (2, 4, 8)
        and gap >= 1
        and all(
            type(p) is int
            for p in (order, gap, waves, cfg["unroll"], cfg["pack"], cfg["cache"])
        )
        and n % (16 * waves * gap) == 0
    ):
        raise ValueError("Invalid gfx1151 interleaved wave shape")
    hybrid = int(m < 6)
    dot = ()
    if hybrid:
        dot, j = _row_parameters(
            m, b, k, RowDotConfig(cols=1, unroll=2, cache=6, reduction=4)
        )
        assert j == 1 and b % waves == 0
    units = b if hybrid else b // 16
    wm = (cfg["unroll"], cfg["cache"], cfg["pack"])
    params = (dot, wm, gap, units)
    main, small = n // (16 * waves), (units + waves - 1) // waves
    return Interleaved(
        shape,
        (hybrid, params, main, small, order, 32 * waves),
        8,
        32,
        True,
    )
