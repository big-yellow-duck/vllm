# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed fractional-zero-point INT4 for Muse Glimmer 1.5 and DFlash2.

The language weights in packed_quant_config.json store even columns in
the low nibble and a fractional offset per group of 256 columns. Keep this
layout through loading, including the fused projections. Decode each tile
inside the GEMM to avoid materializing a BF16 copy of the model.
"""

from typing import Any

import torch
from torch import nn

from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.utils import set_weight_attrs
from vllm.triton_utils import tl, tldevice, triton


class FractionalQ4Config(QuantizationConfig):
    def __init__(self, quantize_activations: bool):
        super().__init__()
        self.quantize_activations = quantize_activations

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "fractional_q4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FractionalQ4Config":
        if (config.get("bits"), config.get("group_size"), config.get("format")) != (
            4,
            256,
            "packed",
        ):
            raise ValueError("Expected packed fractional_q4 with group size 256")
        # Only the multimodal target has an INT8 activation recipe. The
        # standalone DFlash2 assistant uses the same weights with BF16 inputs.
        return cls(quantize_activations="vision_encoder" in config)

    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> LinearMethodBase | None:
        if isinstance(layer, LinearBase) and prefix.endswith("kernel_projection"):
            # The grouped convolution coefficients in DFlash2 are BF16.
            return UnquantizedLinearMethod()
        if isinstance(layer, (LinearBase, VocabParallelEmbedding)):
            return FractionalQ4LinearMethod(self.quantize_activations)
        return None


@triton.jit
def _fractional_q4_activations(X, Out, K: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    offset = tl.program_id(0).to(tl.int64) * K + idx
    x = tl.load(X + offset, idx < K, 0.0).to(tl.float32)
    # Preserve torch.amax's NaN propagation across the whole row.
    peak = tl.max(tl.where(x == x, tl.abs(x), float("inf")), axis=0)
    # Glimmer rounds the scale to FP16 before rounding ties to even.
    scale = tl.maximum(tl.div_rn(peak, 127.0), 2.0**-24).to(tl.float16).to(tl.float32)
    q = tldevice.rint(tl.div_rn(x, scale))
    values = tl.clamp(q, -127.0, 127.0) * scale
    tl.store(
        Out + offset, tl.where(scale == float("inf"), float("nan"), values), idx < K
    )


@triton.jit
def _fractional_q4_mm(
    X,
    W,
    S,
    Z,
    Out,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(1) * BM + tl.arange(0, BM)
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for i in range(K // BK):
        idx = i * BK + tl.arange(0, BK)
        wi = col[:, None] * (K // 2) + i * (BK // 2) + tl.arange(0, BK // 2)[None, :]
        packed = tl.load(W + wi)
        codes = tl.reshape(tl.join(packed & 15, packed >> 4), (BN, BK))
        si = col * (K // 256) + i // (256 // BK)
        scale = tl.load(S + si).to(tl.float32)
        offset = tl.load(Z + si).to(tl.float32)
        w = ((codes.to(tl.float32) + offset[:, None]) * scale[:, None]).to(tl.bfloat16)
        x = tl.load(X + row[:, None] * K + idx[None, :], row[:, None] < M, 0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(Out + row[:, None] * N + col[None, :], acc, row[:, None] < M)


class FractionalQ4LinearMethod(LinearMethodBase):
    def __init__(self, quantize_activations: bool):
        self.quantize_activations = quantize_activations

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        k = input_size_per_partition
        n = sum(output_partition_sizes)
        if n != output_size or k != input_size:
            raise NotImplementedError("fractional_q4 requires tensor parallel size 1")
        if k % 256 or n % 64:
            raise ValueError(
                f"fractional_q4 requires K divisible by 256 and N by 64, got {k=} {n=}"
            )
        for name, dtype, width in [
            ("weight_packed", torch.uint8, k // 2),
            ("weight_scale", torch.float16, k // 256),
            ("weight_offset", torch.float16, k // 256),
        ]:
            weight = nn.Parameter(
                torch.empty(n, width, dtype=dtype), requires_grad=False
            )
            set_weight_attrs(
                weight, {"input_dim": 1, "output_dim": 0, **extra_weight_attrs}
            )
            layer.register_parameter(name, weight)

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        packed = layer.weight_packed[input_]
        codes = torch.stack((packed & 15, packed >> 4), -1).reshape(
            *input_.shape, packed.shape[-1] // 128, 256
        )
        offsets = layer.weight_offset[input_].float().unsqueeze(-1)
        scales = layer.weight_scale[input_].float().unsqueeze(-1)
        return ((codes.float() + offsets) * scales).flatten(-2).bfloat16()

    def apply(
        self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        k = x.shape[-1]
        n = layer.weight_packed.shape[0]
        m = x.numel() // k
        out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
        if m == 0:
            return out
        x = x.contiguous()
        if self.quantize_activations:
            quantized = torch.empty_like(x)
            _fractional_q4_activations[(m,)](
                x, quantized, k, triton.next_power_of_2(k), num_warps=8
            )
            x = quantized

        # gfx1201 schedules for single-block verification and larger batches.
        bm = min(128, max(16, triton.next_power_of_2(m)))
        bn, bk, warps = 64, 64, 4
        if bm == 16:
            bk = 128
            if n == 6656:
                bn, warps = 16, 1
        elif bm == 32:
            bn, bk = 32, 128
        _fractional_q4_mm[(n // bn, triton.cdiv(m, bm))](
            x,
            layer.weight_packed,
            layer.weight_scale,
            layer.weight_offset,
            out,
            m,
            n,
            k,
            bm,
            bn,
            bk,
            num_warps=warps,
            num_stages=2,
        )
        return out if bias is None else out + bias
