# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Glimmer's packed language weights and target-only activation grid."""

import pytest
import torch

from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.fractional_q4 import (
    FractionalQ4Config,
    FractionalQ4LinearMethod,
)
from vllm.platforms import current_platform


def test_fractional_q4_config():
    cls = get_quantization_config("fractional_q4")
    config = dict(bits=4, group_size=256, format="packed")
    draft = cls.from_config(config)
    target = cls.from_config(dict(config, vision_encoder="int4_affine"))
    assert isinstance(draft, FractionalQ4Config) and not draft.quantize_activations
    assert isinstance(target, FractionalQ4Config) and target.quantize_activations
    with pytest.raises(ValueError, match="group size 256"):
        cls.from_config(dict(config, group_size=32))


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Glimmer INT4 on ROCm")
@pytest.mark.parametrize("target", [True, False])
@pytest.mark.parametrize(
    "rows,n", [(1, 64), (16, 6656), (23, 128), (64, 64), (129, 64)]
)
def test_fractional_q4_embedding_and_linear(target, rows, n):
    """Check nibble order, group offsets, activation rounding and partial tiles."""
    torch.manual_seed(31)
    k = 512
    method = FractionalQ4LinearMethod(target)
    layer = torch.nn.Module()
    with torch.device("cuda"):
        method.create_weights(layer, k, [n], k, n, torch.bfloat16)
        codes = torch.randint(16, (n, k), dtype=torch.uint8)
        layer.weight_packed.copy_(codes[:, ::2] | (codes[:, 1::2] << 4))
        layer.weight_scale.uniform_(0.002, 0.012)
        layer.weight_offset.uniform_(-9, -7)
        offsets = layer.weight_offset.float().repeat_interleave(256, dim=-1)
        scales = layer.weight_scale.float().repeat_interleave(256, dim=-1)
        weight = ((codes.float() + offsets) * scales).bfloat16()
        ids = torch.tensor([[n - 1, 0, 1], [2, 2, 3]])
        torch.testing.assert_close(
            method.embedding(layer, ids), weight[ids], rtol=0, atol=0
        )
        x = torch.randn(rows, k, dtype=torch.bfloat16)
        if rows > 1:
            x[0].zero_()
        actual = method.apply(layer, x)
        if target:
            scale = (
                (x.float().abs().amax(1, keepdim=True) / 127)
                .clamp_min(2**-24)
                .half()
                .float()
            )
            x = ((x.float() / scale).round().clamp(-127, 127) * scale).bfloat16()
        expected = torch.nn.functional.linear(x, weight)
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Glimmer INT4 on ROCm")
@pytest.mark.parametrize("k", [4096, 6656, 19968])
def test_fractional_q4_activation_grid(k):
    """Sample the exact activation grid through a packed identity projection."""
    method = FractionalQ4LinearMethod(quantize_activations=True)
    layer = torch.nn.Module()
    with torch.device("cuda"):
        method.create_weights(layer, k, [64], k, 64, torch.bfloat16)
        layer.weight_packed.zero_()
        layer.weight_offset.zero_()
        layer.weight_scale.fill_(1)
        rows = torch.arange(64)
        columns = rows * (k - 1) // 63
        layer.weight_packed[rows, columns // 2] = (1 << (4 * (columns % 2))).byte()
        # Include ties on both sides of zero, an all-zero row, subnormal
        # FP16 scales and a row with a maximum outside the projected columns.
        x = torch.zeros(4, 2 * k, dtype=torch.bfloat16)[:, ::2]
        x[0, columns] = (rows - 31.5).bfloat16()
        x[0, -1] = 127
        x[1] = x[0] * 2**-24
        x[2, columns] = (rows / 128).bfloat16()
        x[2, 1] = 1.25
        scale = (x.float().abs().amax(1, keepdim=True) / 127).clamp_min(2**-24)
        scale = scale.half().float()
        q = (x.float() / scale).round().clamp(-127, 127)
        expected = (q * scale).bfloat16()[:, columns]
        torch.testing.assert_close(method.apply(layer, x), expected, rtol=0, atol=0)
