# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fractional INT4 projection accuracy on CDNA 4."""

import pytest
import torch

from tests.kernels.quantization.fractional_q4.utils import (
    ARCH,
    check_projection,
    projection_inputs,
    requires_cdna4,
)
from vllm.model_executor.kernels.linear.fractional_q4.amd import dispatch
from vllm.model_executor.kernels.linear.fractional_q4.amd.types import Layout, Operation

pytestmark = requires_cdna4


def _linear(x, weights, bits, peak=None):
    drafter = bits == 16
    return dispatch.linear(
        x,
        *weights,
        arch=ARCH,
        bits=bits,
        peak=peak,
        num_cu=torch.cuda.get_device_properties(x.device).multi_processor_count,
        tp_size=2 if peak is not None else 1,
        operation=(Operation.DRAFTER if drafter else Operation.LINEAR).value,
        layout_name=(Layout.CDNA4_W4A16 if drafter else Layout.CDNA4_W4A8).value,
    )


@pytest.mark.parametrize(
    "m, groups",
    [
        (1, 16),
        (3, 8),
        (15, 26),
        (31, 39),
        (33, 78),
        (127, 78),
        (191, 78),
        (259, 26),
        (271, 78),
        (385, 26),
        (465, 78),
        (493, 78),
        (641, 8),
        (1023, 26),
    ],
)
def test_w4a8(m, groups):
    """Cover register and LDS tiles, including incomplete M and N blocks."""
    x, weights, expected = projection_inputs(
        m, groups, bits=8, layout=Layout.CDNA4_W4A8
    )
    check_projection(_linear(x, weights, 8), expected, bits=8)


@pytest.mark.parametrize(
    "m, groups",
    [(1, 130), (17, 26), (33, 16), (65, 78), (95, 26), (177, 26), (257, 130)],
)
def test_w4a16(m, groups):
    x, weights, expected = projection_inputs(
        m, groups, bits=16, layout=Layout.CDNA4_W4A16
    )
    check_projection(_linear(x, weights, 16), expected, bits=16)


def test_w4a8_rounding():
    """Exercise FP16 scale rounding, halfway ties and a zero token."""
    n, k = 32, 6656
    with torch.device("cuda"):
        x = torch.zeros((5, k), dtype=torch.bfloat16)
        x[:4, 0] = x.new_tensor([3, 127, 127, 2**-14])
        x[:4, -1] = x.new_tensor([2.515625, 2.5, -3.5, 129 * 2**-29])
        # The even column sets the peak. Only odd columns have unit weight.
        packed = torch.full((n, k // 2), 0xA2, dtype=torch.uint8)
        scale = torch.full((n, k // 256), 0.125, dtype=torch.float16)
        offset = torch.full_like(scale, -2)
    weights = dispatch.prepare(Layout.CDNA4_W4A8, packed, scale, offset)
    actual = _linear(x, weights, 8)
    # Rounding 3/127 to FP16 changes the first code from 106 to 107.
    # The fourth scale rounds to a subnormal FP16 value.
    expected = x.new_tensor([107 * 0.02362060546875, 2, -4, 2**-21, 0])
    torch.testing.assert_close(
        actual, expected[:, None].expand_as(actual), atol=0, rtol=0
    )


def test_w4a8_long_prefill():
    """An incomplete 96x256 tile and four interleaved activation rows."""
    m, n, k = 4097, 288, 19968
    with torch.device("cuda"):
        x = torch.zeros((m, k), dtype=torch.bfloat16)
        x[:, 0] = 127
        x[:, -1] = torch.arange(m) % 11 - 5
        packed = torch.full((n, k // 2), 0xA2, dtype=torch.uint8)
        scale = torch.full((n, k // 256), 0.125, dtype=torch.float16)
        offset = torch.full_like(scale, -2)
    weights = dispatch.prepare(Layout.CDNA4_W4A8, packed, scale, offset)
    # The first column has zero weight and the final (odd) column has unit weight.
    expected = x[:, -1:].expand(-1, n)
    torch.testing.assert_close(_linear(x, weights, 8), expected, atol=0, rtol=0)


@pytest.mark.parametrize("m", [3, 257])
def test_shared_peak(m):
    """A larger peak from another rank changes rounding in the final group."""
    n, k = 96, 9984
    with torch.device("cuda"):
        x = torch.zeros((m, k), dtype=torch.bfloat16)
        x[:, 0] = 0.375
        x[:, -1] = 1.5
        peak = torch.full((m, 1), 127.0)
        peak[1::2] = 63.5
        packed = torch.full((n, k // 2), 0xA2, dtype=torch.uint8)
        scale = torch.full((n, k // 256), 0.5, dtype=torch.float16)
        scale[:32] = 0.25
        offset = torch.full_like(scale, -1.5)
    weights = dispatch.prepare(Layout.CDNA4_W4A8, packed, scale, offset)
    # Copying the parameters independently must preserve both FP16 factors.
    if m == 3:
        weights = tuple(t.clone() for t in weights)
    else:
        # Independent views may also have padding between rows.
        qw, first, second = weights
        pair = first.new_zeros((2, n, first.size(1) + 1))[:, :, :-1]
        pair[0].copy_(first)
        pair[1].copy_(second)
        weights = (qw, *pair.unbind(0))
    actual = _linear(x, weights, 8, peak)
    expected = torch.full_like(actual, 2 * (10 - 1.5) * 0.5)
    expected[1::2] = (0.5 * (2 - 1.5) + 1.5 * (10 - 1.5)) * 0.5
    expected[:, :32] *= 0.5
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "m,n,k",
    [
        (5, 48, 6656),
        (129, 48, 6656),
        (173, 144, 33280),
        (225, 208, 19968),
        (513, 16400, 2048),
        (673, 3600, 19968),
    ],
)
def test_w4a16_last_column_tile(m, n, k):
    """An odd number of 16-column tiles and a strided checkpoint shard."""
    with torch.device("cuda"):
        x = torch.zeros((m, k), dtype=torch.bfloat16)
        x[:, -1] = (torch.arange(m) % 7 - 3) / 8
        packed = torch.zeros((n, k), dtype=torch.uint8)[:, ::2]
        scale = torch.zeros((n, k // 128), dtype=torch.float16)[:, ::2]
        offset = torch.zeros((n, k // 128), dtype=torch.float16)[:, ::2]
        packed.fill_(0xA2)
        scale.fill_(0.5)
        scale[-16:] = 0.25
        offset.fill_(-1.75)
    weights = dispatch.prepare(Layout.CDNA4_W4A16, packed, scale, offset)
    actual = _linear(x, weights, 16)
    expected = (x[:, -1:] * ((10 - 1.75) * 0.5)).expand(m, n).clone()
    expected[:, -16:] *= 0.5
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("m", [1, 65])
def test_w4a16_weight_rounding(m):
    """BF16 weight rounding precedes the dot for both register and LDS paths."""
    n, k = 32, 4096
    with torch.device("cuda"):
        x = torch.zeros((m, k), dtype=torch.bfloat16)
        x[:, 0] = 11
        x[:, 1] = -13
        packed = torch.full((n, k // 2), 0x78, dtype=torch.uint8)
        scale = torch.full((n, k // 256), 0.1, dtype=torch.float16)
        offset = torch.full_like(scale, -1.5)
    weights = dispatch.prepare(Layout.CDNA4_W4A16, packed, scale, offset)
    # Applying a common scale after the dot gives zero. Rounding each
    # dequantized weight first gives 11 * 0.6484375 - 13 * 0.55078125.
    expected = x.new_full((m, n), -0.02734375)
    torch.testing.assert_close(_linear(x, weights, 16), expected, rtol=0, atol=0)
