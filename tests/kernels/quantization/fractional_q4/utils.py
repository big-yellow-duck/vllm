# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device guards and independent fractional INT4 projection references."""

import os
from importlib.util import find_spec

import pytest
import torch

from vllm.model_executor.kernels.linear.fractional_q4.amd.dispatch import prepare
from vllm.platforms import current_platform

# Keep test eligibility independent of the selector and compiler API checks.
# Importing the ROCm platform module probes the device.
ARCH = ""
IS_CDNA4 = IS_RDNA3 = IS_RDNA4 = False
if (
    current_platform.is_rocm()
    and torch.cuda.is_available()
    # A missing FlyDSL install should fail the ROCm image tests in CI.
    and (os.environ.get("BUILDKITE") or find_spec("flydsl") is not None)
):
    from vllm.platforms.rocm import get_cdna_version, on_rdna4
    from vllm.platforms.rocm import on_gfx11 as on_rdna3

    ARCH = torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0]
    IS_CDNA4 = get_cdna_version() == 4 and ARCH == "gfx950"
    IS_RDNA3 = on_rdna3() and ARCH in ("gfx1100", "gfx1151")
    IS_RDNA4 = on_rdna4() and ARCH == "gfx1201"

requires_cdna4 = pytest.mark.skipif(not IS_CDNA4, reason="requires gfx950 and FlyDSL")
requires_rdna3 = pytest.mark.skipif(
    not IS_RDNA3, reason="requires gfx1100 or gfx1151 and FlyDSL"
)
requires_rdna4 = pytest.mark.skipif(not IS_RDNA4, reason="requires gfx1201 and FlyDSL")
requires_packed = pytest.mark.skipif(
    not (IS_CDNA4 or IS_RDNA3 or IS_RDNA4),
    reason="requires a supported AMD GPU and FlyDSL",
)


def projection_inputs(m, groups, *, bits, layout):
    """Build a projection with exact fractional weights and partial tiles."""
    n, k = 160, groups * 256
    gen = torch.Generator().manual_seed(17)
    limit = 127 if bits == 8 else 2
    x = torch.randint(-limit, limit + 1, (m, k), generator=gen).bfloat16()
    # The fractional value rounds to zero only for INT8 activations.
    x[:, 1] = 0.375
    if bits == 8:
        x[:, 0] = 127
        # Use two exact per-row scales to detect a missing or shared scale.
        x[1::2] *= 0.5
        ref_x = x.double()
        ref_x[:, 1] = 0
    else:
        ref_x = x.double()
    packed = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=gen)
    scales = torch.randint(1, 5, (n, groups), generator=gen).half() / 8
    offsets = torch.randint(-10, -3, (n, groups), generator=gen).half()
    weights = prepare(layout, packed.cuda(), scales.cuda(), offsets.cuda())

    codes = torch.stack((packed % 16, packed // 16), -1).reshape(n, groups, 256)
    w = (codes.double() + offsets[..., None]) * scales[..., None]
    expected = ref_x @ w.flatten(1).T
    return x.cuda(), weights, expected


def check_projection(actual, expected, *, bits):
    if bits == 8:
        torch.testing.assert_close(actual.cpu(), expected.bfloat16(), atol=0, rtol=0)
    else:
        # A BF16 midpoint can round either way. On gfx11, cancellation
        # after the centered WMMA dot left 2**-17 at an exact zero.
        atol = 2**-17 if IS_RDNA3 else 0
        torch.testing.assert_close(
            actual.cpu().float(), expected.float(), atol=atol, rtol=2**-8
        )
