# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from math import prod

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.platforms import current_platform

from .config import metadata_shapes, select_config


class Rdna3FlydslNvFp4Experts(mk.FusedMoEExpertsModular):
    """Packed NVFP4 SwiGLU experts with BF16 activations and GPU routing."""

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        if not current_platform.is_rocm():
            return False
        from vllm.model_executor.kernels.linear.nvfp4.rdna3_flydsl import (
            Rdna3FlydslNvFp4LinearKernel,
        )

        return Rdna3FlydslNvFp4LinearKernel.is_supported()[0]

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not moe_parallel_config.use_ep

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> QuantKey | None:
        # The base oracle enforces strict quantization for this A16 fallback.
        return None if activation_key == kNvfp4Dynamic else activation_key

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kNvfp4Static and activation_key is None

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        if moe_config.in_dtype != torch.bfloat16:
            return False, "requires BF16 activations"
        if (
            moe_config.hidden_dim % 16
            or moe_config.intermediate_size_per_partition % 16
        ):
            return False, "requires complete NVFP4 groups of 16"
        if (
            moe_config.num_local_experts
            * moe_config.hidden_dim
            * moe_config.intermediate_size_per_partition
            >= 2**31
        ):
            return False, "requires signed 32-bit weight indices"
        if moe_config.num_experts > 256 or moe_config.experts_per_token > 8:
            return False, "supports at most 256 experts and top-k 8"
        if moe_config.swiglu_alpha is not None or moe_config.swiglu_beta is not None:
            return False, "requires standard SwiGLU"
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        routes = M * topk
        spec = metadata_shapes(routes, local_num_experts, select_config(M))
        # The output can alias activated rows once down has consumed them.
        # Keep the contributions and int32 worklists live through reduction.
        elements = routes * K + 2 * sum(map(prod, spec.values()))
        return (routes, N // 2), (elements,), (M, K)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        from .launch import moe_nvfp4

        assert expert_map is None
        assert self.w1_scale is not None and self.w2_scale is not None
        assert self.g1_alphas is not None and self.g2_alphas is not None
        if apply_router_weight_on_input:
            topk_weights = torch.ones_like(topk_weights)
        moe_nvfp4(
            hidden_states,
            w1,
            w2,
            self.w1_scale,
            self.w2_scale,
            self.g1_alphas.view(-1),
            self.g2_alphas.view(-1),
            topk_weights.float().contiguous(),
            topk_ids.int().contiguous(),
            output,
            workspace13,
            workspace2,
        )
