# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib.util import find_spec

import torch

import vllm.envs as envs
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .base import Fp8LinearKernel, Fp8LinearLayerConfig


def _rdna3_fp8_w8a16(
    x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    from flydsl_w8a16 import bind_weight, matmul_fp8

    weights = bind_weight(packed)
    if x.shape[0] == 0:
        return x.new_empty((0, weights.n))
    if x.data_ptr() % 16:
        x = x.clone()
    # The largest measured row count keeps both BF16 buffers below 2 GiB,
    # including projections with 65,536 output channels.
    rows = 8192
    if x.shape[0] <= rows:
        return matmul_fp8(x, weights, scales)
    out = x.new_empty((x.shape[0], weights.n))
    for start in range(0, x.shape[0], rows):
        part = slice(start, start + rows)
        matmul_fp8(x[part], weights, scales, out=out[part])
    return out


def _rdna3_fp8_w8a16_fake(
    x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((x.shape[0], packed.shape[0] * packed.shape[2]))


direct_register_custom_op(
    "rdna3_fp8_w8a16", _rdna3_fp8_w8a16, fake_impl=_rdna3_fp8_w8a16_fake
)


class Rdna3FlydslW8A16Fp8LinearKernel(Fp8LinearKernel):
    """Keep E4M3FN codes in panels and scale the FP32 accumulator per output."""

    @classmethod
    def executed_activation_key(cls, activation_quant_key: QuantKey | None) -> None:
        return None

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "requires ROCm"
        from vllm.platforms.rocm import on_gfx1151

        if not on_gfx1151():
            return False, "requires gfx1151"
        if envs.VLLM_BATCH_INVARIANT:
            return False, "the reduction order depends on the batch size"
        if find_spec("flydsl_w8a16") is None or find_spec("flydsl") is None:
            return False, "requires flydsl-w8a16 and FlyDSL"
        return True, None

    @classmethod
    def can_implement(cls, config: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        if config.input_dtype != torch.bfloat16 or config.out_dtype != torch.bfloat16:
            return False, "requires BF16 activations and output"
        key = config.weight_quant_key
        if key not in (kFp8StaticChannelSym, kFp8StaticTensorSym) or (
            key.dtype != torch.float8_e4m3fn
        ):
            return False, "requires tensor or channel scaled E4M3FN"
        from flydsl_w8a16 import SUPPORTED_SHAPES

        if tuple(config.weight_shape) not in SUPPORTED_SHAPES:
            return False, "no measured gfx1151 schedule for this weight shape"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from flydsl_w8a16 import prepare_once

        n, k = self.config.weight_shape
        assert getattr(layer, "processed_weight_dims", None) == (0, 1)
        assert layer.weight.dtype == torch.float8_e4m3fn
        assert layer.weight.shape == (k, n)
        scales = layer.weight_scale.reshape(n).float().contiguous()
        # Fused shards often share a single multiplier. Check once at load time.
        if torch.equal(scales, scales[:1].expand_as(scales)):
            scales = scales[:1].clone()
        weights = prepare_once(layer.weight.t().contiguous())
        replace_parameter(layer, "weight", weights.data)
        replace_parameter(layer, "weight_scale", scales)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y = torch.ops.vllm.rdna3_fp8_w8a16(
            x.reshape(-1, x.shape[-1]).contiguous(), layer.weight, layer.weight_scale
        )
        if bias is not None:
            y = y + bias
        return y.reshape(*x.shape[:-1], self.config.weight_shape[0])

    def apply_scaled_mm(self, **kwargs) -> torch.Tensor:
        raise NotImplementedError("W8A16 takes unquantized activations")
