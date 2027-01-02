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
        x = torch.zeros((7, k), dtype=torch.bfloat16)
        x[:6, 0] = x.new_tensor([3, 127, 127, 2**-14, 13 * 2**-17, 61 * 2**-17])
        x[:6, -1] = x.new_tensor(
            [2.515625, 2.5, -3.5, 129 * 2**-29, 169 * 2**-25, -183 * 2**-25]
        )
        # The even column sets the peak. Only odd columns have unit weight.
        packed = torch.full((n, k // 2), 0xA2, dtype=torch.uint8)
        scale = torch.full((n, k // 256), 0.125, dtype=torch.float16)
        offset = torch.full_like(scale, -2)
    weights = dispatch.prepare(Layout.CDNA4_W4A8, packed, scale, offset)
    actual = _linear(x, weights, 8)
    # Rounding 3/127 to FP16 changes the first code from 106 to 107.
    # Three scales are subnormal FP16 values. Multiplying by a rounded
    # reciprocal alone gets both exact ties (6.5 and -1.5) wrong.
    expected = x.new_tensor(
        [107 * 0.02362060546875, 2, -4, 2**-21, 78 * 2**-24, -122 * 2**-24, 0]
    )
    torch.testing.assert_close(
        actual, expected[:, None].expand_as(actual), atol=0, rtol=0
    )


def test_w4a8_scale_overflow():
    """A finite BF16 peak can give an infinite FP16 scale and zero INT8 codes."""
    from vllm.model_executor.kernels.linear.fractional_q4.amd.cdna4.w4a8 import (
        quantize,
    )

    x = torch.ones((1, 4096), device="cuda", dtype=torch.bfloat16)
    x[0, 0] = 2**23
    for peak in (None, x[:, :1].float()):
        codes, scales, sums = quantize.act_quant(x, peak)
        assert torch.isposinf(scales).all()
        assert torch.count_nonzero(codes) == 0
        assert torch.count_nonzero(sums) == 0


@pytest.mark.parametrize("m", [17, 97, 321, 4097])
def test_w4a8_offset_cancellation(m):
    """Apply each G256 offset before the scale, including for split K."""
    n, k = 64, 19968
    with torch.device("cuda"):
        x = torch.full((m, k), 127, dtype=torch.bfloat16)
        x[:, :2] = 1
        # Each pair of codes (15, 14) becomes (+0.5, -0.5) before scaling.
        # All pairs cancel, except the first pair on odd output channels.
        packed = torch.full((n, k // 2), 0xEF, dtype=torch.uint8)
        packed[1::2, 0] = 0xEE
        scales = torch.full((n, k // 256), 0.1, dtype=torch.float16)
        offsets = torch.full_like(scales, -14.5)
    weights = dispatch.prepare(Layout.CDNA4_W4A8, packed, scales, offsets)
    expected = x.new_zeros((m, n))
    expected[:, 1::2] = -scales[0, 0]
    torch.testing.assert_close(_linear(x, weights, 8), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "m,n,k",
    [
        (941, 448, 4096),
        (997, 4640, 6656),
        (1097, 4640, 6656),
        (4097, 288, 19968),
    ],
)
def test_w4a8_prefill(m, n, k):
    """Exercise incomplete row and column tiles with different wave counts."""
    with torch.device("cuda"):
        x = torch.zeros((m, k), dtype=torch.bfloat16)
        x[:, 0] = 127
        x[:, -1] = torch.arange(m) % 11 - 5
        packed = torch.full((n, k // 2), 0xA2, dtype=torch.uint8)
        scale = torch.full((n, k // 256), 0.125, dtype=torch.float16)
        offset = torch.full_like(scale, -2)
        scale[-32:] = 0.25
    weights = dispatch.prepare(Layout.CDNA4_W4A8, packed, scale, offset)
    # Only the final input contributes. Double the last 32 output columns.
    expected = x[:, -1:].expand(-1, n).clone()
    expected[:, -32:] *= 2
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
        (16, 6656, 4096),
        (129, 48, 6656),
        (173, 144, 33280),
        (225, 208, 19968),
        (417, 3072, 6656),
        (449, 16400, 6656),
        (513, 16400, 2048),
        (513, 32784, 6656),
        (640, 208, 4096),
        (673, 3600, 19968),
        (785, 208, 2048),
    ],
)
def test_w4a16_last_column_tile(m, n, k):
    """Strided checkpoint shards with both full and partial column tiles."""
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
@pytest.mark.parametrize(
    "inputs, codes, scale, offset, expected",
    [
        # Applying the scale after the dot would give zero. Rounding each
        # weight to BF16 first gives 11 * 0.6484375 - 13 * 0.55078125.
        ((11, -13), 0x78, 0.1, -1.5, -0.02734375),
        # The FP32 sum rounds to 1 or 3 before scaling. Distributing the
        # scale across the addition gives the opposite BF16 tie result.
        ((1, 0), 0x01, 1.00390625, 2**-24, 1.0),
        ((0, 1), 0x30, 1.0078125, -(2**-23), 3.03125),
    ],
)
def test_w4a16_weight_rounding(m, inputs, codes, scale, offset, expected):
    """Check the order of weight rounding for both register and LDS paths."""
    n, k = 32, 4096
    with torch.device("cuda"):
        x = torch.zeros((m, k), dtype=torch.bfloat16)
        x[:, :2] = x.new_tensor(inputs)
        packed = torch.full((n, k // 2), codes, dtype=torch.uint8)
        scales = torch.full((n, k // 256), scale, dtype=torch.float16)
        offsets = torch.full_like(scales, offset)
    weights = dispatch.prepare(Layout.CDNA4_W4A16, packed, scales, offsets)
    actual = _linear(x, weights, 16)
    torch.testing.assert_close(actual, x.new_full((m, n), expected), rtol=0, atol=0)
