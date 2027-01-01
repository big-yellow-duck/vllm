"""Test wider compact logits with the existing packed and striped wave kernels."""

from dataclasses import dataclass

import flydsl.expr as fx
import torch
from lab1100.rdna_linear.stripe import _launch_stripe
from lab1151.rdna_linear.execute import execute, projection_shape
from lab1151.rdna_linear.packed import _launch_packed


@dataclass(frozen=True)
class HeadDot:
    waves: int = 8
    cols: int = 1
    cache: int = 6
    chains: int = 1
    stripe: int = 1
    fold: int = 1


def geometry(m, n, k, pitch, c):
    w, j = c.waves, c.cols
    if not (
        17 <= m <= 64
        and n in (248320, 124160)
        and k == pitch == 2048
        and w in (4, 8)
        and j in (1, 2)
        and c.cache in (0, 6)
        and c.chains in (1, 2)
        and c.stripe in (0, 1)
        and c.fold in (0, 1)
        and c.fold >= c.stripe
        and m * j * c.chains <= 96
        and m * j * (1 if c.fold else w) <= 512
    ):
        raise ValueError("Unqualified compact head geometry")
    fields = (m, j, w, c.chains, c.cache)
    if c.stripe:
        return _launch_stripe, (*fields, 0, 0, 3, 0, 1, k // (256 * w))
    return _launch_packed, (*fields, 0, c.fold, k, 0)


def matmul(a, b, config: HeadDot):
    m, n, k = projection_shape(a, b)
    kernel, constants = geometry(m, n, k, b.stride(0), config)
    out = a.new_empty((m, n))
    with torch.cuda.device(a.device):
        stream = fx.Stream(torch.cuda.current_stream())
        execute(
            kernel,
            (a, b, out),
            constants,
            stream,
            config.cols,
            8,
            static_m=True,
            config=config,
        )
    return out
