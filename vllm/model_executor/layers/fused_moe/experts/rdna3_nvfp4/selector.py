# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from .selectors import rdna3, rdna35
from .types import DEFAULT_CONFIG, ShapeConfig


def select_config(
    hidden: int, intermediate: int, experts: int, topk: int, *, arch: str
) -> ShapeConfig:
    """Apply measured schedules only on the GPU they were tuned for."""
    if arch == "gfx1100":
        return rdna3.select_config(hidden, intermediate, experts, topk)
    if arch == "gfx1151":
        return rdna35.select_config(hidden, intermediate, experts, topk)
    return DEFAULT_CONFIG
