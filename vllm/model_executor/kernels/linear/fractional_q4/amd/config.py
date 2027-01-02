# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only layout eligibility and per-shape scheduling."""

from functools import lru_cache
from typing import get_args

import torch

from .cdna4.types import Cdna4Config
from .cdna4.types import W4A16Config as Cdna4W4A16Config
from .rdna3.types import (
    OnePassW4A16Config,
    Rdna3Config,
    W4A16WmmaConfig,
    WmmaConfig,
)
from .rdna4.types import Rdna4Config, W4A16Config
from .schedule import Schedule
from .selectors import cdna4, gfx1100, gfx1151, rdna4
from .types import GROUP, Layout, Operation

SELECTORS = {
    "gfx950": cdna4,
    "gfx1100": gfx1100,
    "gfx1151": gfx1151,
    "gfx1201": rdna4,
}


def weight_layout(arch: str, n: int, k: int, bits: int) -> Layout:
    """The general kernels must accept any positive M before we retile."""
    if arch not in SELECTORS or bits not in (8, 16) or min(n, k) <= 0 or k % GROUP:
        return Layout.CHECKPOINT
    # The largest raw weight descriptor must fit a signed byte offset.
    if n * (k // 2) >= 2**31:
        return Layout.CHECKPOINT
    if SELECTORS[arch] is cdna4:
        return cdna4.weight_layout(n, k, bits)
    if n % 32:
        return Layout.CHECKPOINT
    if SELECTORS[arch] is rdna4:
        if k > (32768 if bits == 8 else 33280):
            return Layout.CHECKPOINT
    elif bits == 16:
        return Layout.CENTERED
    return Layout.RDNA


def _validate_config(
    cfg: Cdna4Config | Rdna3Config | Rdna4Config, arch: str, bits: int
) -> None:
    selector = SELECTORS[arch]
    family = {cdna4: Cdna4Config, rdna4: Rdna4Config}.get(selector, Rdna3Config)
    if type(cfg) not in get_args(family):
        raise ValueError("No compatible kernel for packed weights")
    w16 = isinstance(
        cfg, (Cdna4W4A16Config, W4A16Config, OnePassW4A16Config, W4A16WmmaConfig)
    ) or (type(cfg) is WmmaConfig and cfg.bits == 16)
    if w16 != (bits == 16):
        raise ValueError("Kernel does not match activation precision")


@lru_cache(maxsize=512)
def select_schedule(
    arch: str,
    m: int,
    n: int,
    k: int,
    bits: int,
    *,
    num_cu: int,
    operation: Operation,
    tp_size: int,
    dtype: torch.dtype,
    layout: Layout,
    alignment: int,
) -> Schedule:
    if layout is Layout.CHECKPOINT:
        return Schedule(config=None)
    if (
        m <= 0
        or tp_size < 1
        or num_cu < 1
        or dtype != torch.bfloat16
        or alignment < 16
        or operation not in (Operation.LINEAR, Operation.DRAFTER)
        or weight_layout(arch, n, k, bits) is not layout
    ):
        raise ValueError("Invalid packed fractional Q4 invocation")
    selector = SELECTORS[arch]
    if selector is cdna4:
        cfg = cdna4.select_schedule(m, n, k, bits, num_cu=num_cu)
    elif selector is rdna4:
        cfg = rdna4.select_schedule(m, n, k, bits, tp_size=tp_size)
    else:
        cfg = selector.select_schedule(m, n, k, bits)
    _validate_config(cfg, arch, bits)
    return Schedule(config=cfg)
