# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from typing import cast

import pytest
import torch
from nvfp4_utils import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
    break_fp4_bytes,
    kE2M1ToFloat,
)
from safetensors import safe_open

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.kernel import KernelConfig
from vllm.model_executor.kernels.linear import init_nvfp4_linear_kernel
from vllm.model_executor.kernels.linear.nvfp4.emulation import (
    EmulationNvFp4LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.rdna3_flydsl import (
    Rdna3FlydslNvFp4LinearKernel,
)
from vllm.model_executor.kernels.rdna3_nvfp4 import rdna3_nvfp4_support
from vllm.model_executor.layers.fused_moe import override_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
    nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.nvfp4_emulation_moe import (
    Nvfp4QuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.fused_moe import (
    get_config_file_name,
    get_moe_configs,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
)
from vllm.model_executor.layers.quantization.utils import (
    nvfp4_emulation_utils,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    dequantize_to_dtype,
    nvfp4_per_token_quant_dequant,
    ref_nvfp4_quant_dequant,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.repo_utils import hf_api
from vllm.triton_utils import triton
from vllm.utils.torch_utils import set_random_seed

if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx950
else:

    def on_gfx950() -> bool:
        return False


MOE_MODEL_CONFIGS = {
    "nvidia/Qwen3-30B-A3B-NVFP4": {
        "shards": ["model-00001-of-00004.safetensors"],
        "expert_prefix": "model.layers.9.mlp.experts.",
        # Position of the expert index in the dot-split key.
        "expert_idx_pos": 5,
    }
}


@pytest.fixture(scope="module")
def loaded_model_files():
    return {
        model_id: hf_api().snapshot_download(
            repo_id=model_id, allow_patterns=config["shards"]
        )
        for model_id, config in MOE_MODEL_CONFIGS.items()
    }


class Nvfp4QuantizationEmulationTritonExpertsReference(TritonExperts):
    """Extension of TritonExperts to support emulated NVFP4 MoE experts.

    It may be used for NVFP4 models when the device does not have
    native support for this dtype.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)

        # `TritonExperts.apply` expects pre-dequantized weights,
        # which we handle in `apply` below.
        self.w1_scale_val = self.quant_config.w1_scale
        self.w2_scale_val = self.quant_config.w2_scale

        self.quant_config._w1.scale = None
        self.quant_config._w2.scale = None

        self.quantization_emulation = True

    @property
    def quant_dtype(self) -> torch.dtype | str | None:
        return "nvfp4"

    @property
    def a1_scale(self) -> torch.Tensor | None:
        return self.quant_config.a1_gscale

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (kNvfp4Static, kNvfp4Dynamic)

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
    ):
        assert w1.dtype == torch.uint8
        assert w2.dtype == torch.uint8

        # Dequantize w1 from packed NVFP4 to fp16/bf16
        w13_global_scale = self.quant_config.g1_alphas

        w1_dequant = dequantize_to_dtype(
            tensor_fp4=w1,
            tensor_sf=self.w1_scale_val,
            global_scale=w13_global_scale,
            dtype=hidden_states.dtype,
            block_size=16,
            swizzle=False,
        )

        # Dequantize w2 from packed NVFP4 to fp16/bf16
        w2_global_scale = self.quant_config.g2_alphas

        w2_dequant = dequantize_to_dtype(
            tensor_fp4=w2,
            tensor_sf=self.w2_scale_val,
            global_scale=w2_global_scale,
            dtype=hidden_states.dtype,
            block_size=16,
            swizzle=False,
        )

        super().apply(
            output=output,
            hidden_states=hidden_states,
            w1=w1_dequant,
            w2=w2_dequant,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            a1q_scale=None,
            a2_scale=self.quant_config.a2_gscale,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=expert_tokens_meta,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )


@pytest.mark.parametrize(
    ("config_kwargs", "expected_reason"),
    [
        ({"has_bias": True}, "kernel does not support expert bias"),
        ({"is_lora_enabled": True}, "kernel does not support LoRA"),
    ],
)
def test_nvfp4_emulation_support_check_rejects_bias_and_lora(
    config_kwargs: dict[str, bool],
    expected_reason: str,
) -> None:
    moe_config = FusedMoEConfig(
        num_experts=2,
        experts_per_token=1,
        hidden_dim=16,
        intermediate_size=16,
        num_local_experts=2,
        num_logical_experts=2,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device=current_platform.device_type,
        routing_method=RoutingMethodType.TopK,
        **config_kwargs,
    )

    supported, reason = Nvfp4QuantizationEmulationTritonExperts.is_supported_config(
        Nvfp4QuantizationEmulationTritonExperts,
        moe_config,
        kNvfp4Static,
        kNvfp4Dynamic,
        mk.FusedMoEActivationFormat.Standard,
    )

    assert not supported
    assert reason == expected_reason


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Triton NVFP4 kernel requires CUDA.",
)
def test_triton_dequantize_nvfp4(monkeypatch, loaded_model_files) -> None:
    """Test the Triton dequantization kernel against the CPU reference
    using real NVFP4 weights from a checkpoint.

    Tests both 2D (attention projection) and 3D (stacked MoE experts).
    """
    checkpoint_path = loaded_model_files["nvidia/Qwen3-30B-A3B-NVFP4"]
    shards = cast(list[str], MOE_MODEL_CONFIGS["nvidia/Qwen3-30B-A3B-NVFP4"]["shards"])
    shard_path = f"{checkpoint_path}/{shards[0]}"
    block_size = 16

    with safe_open(shard_path, framework="pt", device="cpu") as f:
        all_keys = list(f.keys())

        # 2D case: attention projection
        tensor_fp4_2d = f.get_tensor("model.layers.9.self_attn.k_proj.weight")
        tensor_sf_2d = f.get_tensor("model.layers.9.self_attn.k_proj.weight_scale")
        global_scale_2d = f.get_tensor("model.layers.9.self_attn.k_proj.weight_scale_2")

        # 3D case: stack ALL experts for layer 9 up_proj
        expert_prefix = "model.layers.9.mlp.experts."
        expert_indices = sorted(
            int(key.split(".")[5])
            for key in all_keys
            if key.startswith(expert_prefix) and key.endswith(".up_proj.weight")
        )
        assert len(expert_indices) > 0

        all_fp4 = []
        all_sf = []
        all_global_scale = []
        for index in expert_indices:
            name = f"{expert_prefix}{index}.up_proj"
            all_fp4.append(f.get_tensor(f"{name}.weight"))
            all_sf.append(f.get_tensor(f"{name}.weight_scale"))
            all_global_scale.append(f.get_tensor(f"{name}.weight_scale_2"))

    tensor_fp4_3d = torch.stack(all_fp4)
    tensor_sf_3d = torch.stack(all_sf)
    global_scale_3d = torch.stack(all_global_scale)

    test_cases = [
        ("2D base", tensor_fp4_2d, tensor_sf_2d, global_scale_2d),
        (
            "2D 2x rows",
            tensor_fp4_2d.repeat(2, 1),
            tensor_sf_2d.repeat(2, 1),
            global_scale_2d,
        ),
        (
            "2D 4x rows",
            tensor_fp4_2d.repeat(4, 1),
            tensor_sf_2d.repeat(4, 1),
            global_scale_2d,
        ),
        (
            "2D 2x cols",
            tensor_fp4_2d.repeat(1, 2),
            tensor_sf_2d.repeat(1, 2),
            global_scale_2d,
        ),
        ("3D base", tensor_fp4_3d, tensor_sf_3d, global_scale_3d),
        (
            "3D 2x experts",
            tensor_fp4_3d.repeat(2, 1, 1),
            tensor_sf_3d.repeat(2, 1, 1),
            global_scale_3d.repeat(2),
        ),
        (
            "3D 2x rows",
            tensor_fp4_3d.repeat(1, 2, 1),
            tensor_sf_3d.repeat(1, 2, 1),
            global_scale_3d,
        ),
        (
            "3D 2x cols",
            tensor_fp4_3d.repeat(1, 1, 2),
            tensor_sf_3d.repeat(1, 1, 2),
            global_scale_3d,
        ),
    ]

    quantiles = [0.5, 0.001, 0.999]

    # Move the E2M1 lookup table to CUDA ahead of time, as would normally
    # happen during model loading (process_weights_after_loading).  Both the
    # Triton and PyTorch reference paths run on CUDA.
    nvfp4_emulation_utils.kE2M1ToFloat_handle.val = (
        nvfp4_emulation_utils.kE2M1ToFloat_handle.val.cuda()
    )

    for label, tensor_fp4, tensor_sf, global_scale in test_cases:
        fp4_cuda = tensor_fp4.cuda()
        sf_cuda = tensor_sf.cuda()
        gs_cuda = global_scale.cuda()

        # Triton path
        triton_result = dequantize_to_dtype(
            fp4_cuda,
            sf_cuda,
            gs_cuda,
            torch.bfloat16,
            block_size,
            swizzle=False,
        )

        # Reference path (PyTorch ops on CUDA, Triton dispatch disabled)
        with monkeypatch.context() as m:
            m.setattr(
                nvfp4_emulation_utils.current_platform,
                "is_cuda_alike",
                lambda: False,
            )
            reference = dequantize_to_dtype(
                fp4_cuda,
                sf_cuda,
                gs_cuda,
                torch.bfloat16,
                block_size,
                swizzle=False,
            )

        torch.testing.assert_close(triton_result, reference, atol=0, rtol=0)

        # Benchmark
        shape = list(tensor_fp4.shape)

        def _triton_bench(
            fp4_cuda=fp4_cuda,
            scale_cuda=sf_cuda,
            global_scale_cuda=gs_cuda,
            block_size=block_size,
        ):
            return dequantize_to_dtype(
                fp4_cuda,
                scale_cuda,
                global_scale_cuda,
                torch.bfloat16,
                block_size,
                swizzle=False,
            )

        triton_ms, triton_min, triton_max = triton.testing.do_bench(
            _triton_bench, quantiles=quantiles
        )

        def _reference_bench(
            fp4_cuda=fp4_cuda,
            scale_cuda=sf_cuda,
            global_scale_cuda=gs_cuda,
            block_size=block_size,
        ):
            with monkeypatch.context() as m2:
                m2.setattr(
                    nvfp4_emulation_utils.current_platform,
                    "is_cuda_alike",
                    lambda: False,
                )
                dequantize_to_dtype(
                    fp4_cuda,
                    scale_cuda,
                    global_scale_cuda,
                    torch.bfloat16,
                    block_size,
                    swizzle=False,
                )

        ref_ms, ref_min, ref_max = triton.testing.do_bench(
            _reference_bench, quantiles=quantiles
        )

        speedup = ref_ms / triton_ms if triton_ms > 0 else float("inf")
        print(f"  dequantize {label} {shape}:")
        print(
            f"    triton:    median={triton_ms:.3f}ms, "
            f"min={triton_min:.3f}ms, max={triton_max:.3f}ms"
        )
        print(
            f"    reference: median={ref_ms:.3f}ms, "
            f"min={ref_min:.3f}ms, max={ref_max:.3f}ms"
        )
        print(f"    speedup:   {speedup:.2f}x")


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Triton NVFP4 kernel requires CUDA.",
)
@pytest.mark.parametrize(
    "m, k",
    [
        (1, 16),
        (1, 4096),
        (2, 4096),
        (4, 4096),
        (8, 4096),
        (16, 4096),
        (24, 4096),
        (32, 4096),
        (1, 8192),
        (2, 8192),
        (4, 8192),
        (8, 8192),
        (16, 8192),
        (24, 8192),
        (32, 8192),
        (1, 32),
        (2, 48),
        (7, 64),
        (16, 128),
        (33, 160),
        (128, 256),
        (256, 512),
        (1024, 1024),
        (5120, 2048),
        (2048, 4096),
        (4096, 7168),
        (8192, 8192),
        (128, 16384),
    ],
)
@pytest.mark.parametrize("global_scale_value", [0.5, 1.0, 0.001])
def test_triton_nvfp4_quant_dequant(
    monkeypatch, m: int, k: int, global_scale_value: float
) -> None:
    """Test the Triton quant-dequant kernel against the CPU reference."""
    block_size = 16
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    global_scale = torch.tensor(global_scale_value, dtype=torch.float32, device="cuda")

    # Triton path
    triton_result = ref_nvfp4_quant_dequant(x, global_scale, block_size)

    # CPU reference path
    with monkeypatch.context() as mp:
        mp.setattr(
            nvfp4_emulation_utils.current_platform,
            "is_cuda_alike",
            lambda: False,
        )
        reference = ref_nvfp4_quant_dequant(x.cpu(), global_scale.cpu(), block_size)

    torch.testing.assert_close(triton_result.cpu(), reference, atol=0, rtol=0)

    # Benchmark (both paths on CUDA tensors for fair comparison)
    quantiles = [0.5, 0.001, 0.999]

    def _triton_bench(
        input_tensor=x, input_global_scale=global_scale, input_block_size=block_size
    ):
        return ref_nvfp4_quant_dequant(
            input_tensor, input_global_scale, input_block_size
        )

    triton_ms, triton_min, triton_max = triton.testing.do_bench(
        _triton_bench, quantiles=quantiles
    )

    def _reference_bench(
        input_tensor=x, input_global_scale=global_scale, input_block_size=block_size
    ):
        with monkeypatch.context() as mp2:
            mp2.setattr(
                nvfp4_emulation_utils.current_platform,
                "is_cuda_alike",
                lambda: False,
            )
            ref_nvfp4_quant_dequant(input_tensor, input_global_scale, input_block_size)

    ref_ms, ref_min, ref_max = triton.testing.do_bench(
        _reference_bench, quantiles=quantiles
    )

    speedup = ref_ms / triton_ms if triton_ms > 0 else float("inf")
    print(f"  quant_dequant [{m}x{k}] gs={global_scale_value}:")
    print(
        f"    triton:    median={triton_ms:.3f}ms, "
        f"min={triton_min:.3f}ms, max={triton_max:.3f}ms"
    )
    print(
        f"    reference: median={ref_ms:.3f}ms, "
        f"min={ref_min:.3f}ms, max={ref_max:.3f}ms"
    )
    print(f"    speedup:   {speedup:.2f}x")


def _load_nvfp4_moe_weights(
    model_files: dict[str, str],
    model_id: str,
    tensor_parallel_size: int,
    max_experts: int | None = None,
):
    """Load and stack NVFP4 MoE weights from checkpoint shards.

    Returns (w1, w1_scale, w1_gscale, w2, w2_scale, w2_gscale,
             a1_gscale, a2_gscale, num_experts, hidden_dim,
             intermediate_size).

    When max_experts is set, only the first max_experts experts are loaded.

    When tensor_parallel_size > 1, the N dimension of w1 and the K
    dimension of w2 are narrowed to the first TP shard (simulating
    column-parallel on w1 / row-parallel on w2).
    """
    cfg = MOE_MODEL_CONFIGS[model_id]
    shards = cast(list[str], cfg["shards"])
    checkpoint_path = model_files[model_id]

    expert_prefix = cfg["expert_prefix"]
    idx_pos = cast(int, cfg["expert_idx_pos"])

    # Collect all tensors across shards into a flat dict — an expert's
    # tensors may be split across multiple shard files.
    all_tensors: dict[str, torch.Tensor] = {}
    for shard_name in shards:
        shard_path = f"{checkpoint_path}/{shard_name}"
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118
                if key.startswith(expert_prefix):
                    all_tensors[key] = f.get_tensor(key)

    expert_indices = sorted(
        {
            int(key.split(".")[idx_pos])
            for key in all_tensors
            if key.endswith(".gate_proj.weight")
        }
    )
    if max_experts is not None:
        expert_indices = expert_indices[:max_experts]
    num_experts = len(expert_indices)

    gate_weights, up_weights, down_weights = [], [], []
    gate_scales, up_scales, down_scales = [], [], []
    gate_gscales, up_gscales, down_gscales = [], [], []
    a1_scales, a2_scales = [], []

    for idx in expert_indices:
        prefix = f"{expert_prefix}{idx}"
        gate_weights.append(all_tensors[f"{prefix}.gate_proj.weight"])
        gate_scales.append(all_tensors[f"{prefix}.gate_proj.weight_scale"])
        gate_gscales.append(all_tensors[f"{prefix}.gate_proj.weight_scale_2"])
        up_weights.append(all_tensors[f"{prefix}.up_proj.weight"])
        up_scales.append(all_tensors[f"{prefix}.up_proj.weight_scale"])
        up_gscales.append(all_tensors[f"{prefix}.up_proj.weight_scale_2"])
        down_weights.append(all_tensors[f"{prefix}.down_proj.weight"])
        down_scales.append(all_tensors[f"{prefix}.down_proj.weight_scale"])
        down_gscales.append(all_tensors[f"{prefix}.down_proj.weight_scale_2"])
        a1_scales.append(all_tensors[f"{prefix}.gate_proj.input_scale"])
        a2_scales.append(all_tensors[f"{prefix}.down_proj.input_scale"])

    # Stack into MoE format.
    # w1 = [E, 2*intermediate, hidden//2]  (gate + up concatenated)
    w1 = torch.stack(
        [torch.cat([g, u], dim=0) for g, u in zip(gate_weights, up_weights)]
    ).cuda()
    w1_scale = torch.stack(
        [torch.cat([g, u], dim=0) for g, u in zip(gate_scales, up_scales)]
    ).cuda()
    w1_gscale = torch.stack(gate_gscales).cuda()

    # w2 = [E, hidden, intermediate//2]
    w2 = torch.stack(down_weights).cuda()
    w2_scale = torch.stack(down_scales).cuda()
    w2_gscale = torch.stack(down_gscales).cuda()

    a13_scale_raw = torch.stack(a1_scales).cuda()
    a2_scale_raw = torch.stack(a2_scales).cuda()

    # Apply EMULATION transforms (matches oracle/nvfp4.py).
    nvfp4_emulation_utils.kE2M1ToFloat_handle.val = (
        nvfp4_emulation_utils.kE2M1ToFloat_handle.val.cuda()
    )
    a1_gscale = 1.0 / a13_scale_raw.max().to(torch.float32)
    a2_gscale = 1.0 / a2_scale_raw.max().to(torch.float32)

    # ── Simulate TP sharding ──
    # w1 (gate_up): column-parallel → shard the N dimension (dim 1).
    # w2 (down):    row-parallel   → shard the K dimension (dim 2,
    #               which is the packed K//2 dim).
    # Scales follow the same sharding on the corresponding dimension.
    tp = tensor_parallel_size
    if tp > 1:
        n1 = w1.size(1) // tp
        w1 = w1[:, :n1, :].contiguous()
        w1_scale = w1_scale[:, :n1, :].contiguous()

        k2_packed = w2.size(2) // tp
        k2_scale = w2_scale.size(2) // tp
        w2 = w2[:, :, :k2_packed].contiguous()
        w2_scale = w2_scale[:, :, :k2_scale].contiguous()

    hidden_dim = w1.size(2) * 2
    intermediate_size = w1.size(1) // 2

    return (
        w1,
        w1_scale,
        w1_gscale,
        w2,
        w2_scale,
        w2_gscale,
        a1_gscale,
        a2_gscale,
        num_experts,
        hidden_dim,
        intermediate_size,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Triton NVFP4 kernel requires CUDA.",
)
@pytest.mark.parametrize(
    ("model_id", "num_tokens", "tensor_parallel_size", "variant"),
    [
        pytest.param(model, m, tp, None, id=f"{model}-M{m}-TP{tp}")
        for model in MOE_MODEL_CONFIGS
        for m in (1, 2, 4, 1024)
        for tp in (1, 2, 4, 8)
    ]
    + [
        pytest.param(
            None,
            3,
            1,
            (per_token, compact, hw),
            marks=pytest.mark.skipif(hw and not on_gfx950(), reason="gfx950"),
            id=f"masked_k-per_token={per_token}-compact={compact}-hw={hw}",
        )
        for per_token in (False, True)
        for compact in (False, True)
        for hw in (False, True)
    ],
)
def test_nvfp4_moe_correctness(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    model_id: str | None,
    num_tokens: int,
    tensor_parallel_size: int,
    variant: tuple[bool, bool, bool] | None,
) -> None:
    """Check checkpoint weights against unfused MoE and variants bitwise."""
    if model_id is not None:
        top_k = 4
        (
            w1,
            w1_scale,
            w1_gscale,
            w2,
            w2_scale,
            w2_gscale,
            a1_gscale,
            a2_gscale,
            num_experts,
            hidden_dim,
            intermediate_size,
        ) = _load_nvfp4_moe_weights(
            request.getfixturevalue("loaded_model_files"),
            model_id,
            tensor_parallel_size,
            max_experts=8,
        )
    else:
        # Neither K=80 nor K=48 is divisible by the chosen K tile of 64.
        # Keep this case independent of checkpoint downloads and tiling heuristics.
        set_random_seed(42)
        num_experts, hidden_dim, intermediate_size, top_k = 4, 80, 48, 2

        def make_weight(n: int, k: int):
            weight = torch.randint(
                256, (num_experts, n, k // 2), dtype=torch.uint8, device="cuda"
            )
            scale = (torch.rand(num_experts, n, k // 16, device="cuda") + 0.125).to(
                torch.float8_e4m3fn
            )
            return weight, scale, torch.rand(num_experts, device="cuda") * 0.25

        w1, w1_scale, w1_gscale = make_weight(2 * intermediate_size, hidden_dim)
        w2, w2_scale, w2_gscale = make_weight(hidden_dim, intermediate_size)
        a1_gscale = a2_gscale = torch.ones((), device="cuda")

    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden_dim,
        intermediate_size=intermediate_size,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=512,
    )

    def _make_quant_config():
        return nvfp4_moe_quant_config(
            g1_alphas=w1_gscale.clone(),
            g2_alphas=w2_gscale.clone(),
            a1_gscale=a1_gscale.clone(),
            a2_gscale=a2_gscale.clone(),
            w1_scale=w1_scale.clone(),
            w2_scale=w2_scale.clone(),
        )

    per_token_activation = variant[0] if variant is not None else False

    def make_fused_experts():
        return Nvfp4QuantizationEmulationTritonExperts(
            moe_config=moe_config,
            quant_config=_make_quant_config(),
            per_token_activation=per_token_activation,
        )

    torch.manual_seed(42)
    hidden_states = torch.randn(
        num_tokens, hidden_dim, dtype=torch.bfloat16, device="cuda"
    )

    topk_weights = torch.randn(
        num_tokens, top_k, dtype=torch.float32, device="cuda"
    ).softmax(dim=-1)
    topk_ids = torch.stack(
        [torch.randperm(num_experts, device="cuda")[:top_k] for _ in range(num_tokens)]
    ).to(torch.int32)

    N = w1.size(1)  # 2 * intermediate
    K = hidden_dim

    ws13_size = num_tokens * top_k * max(intermediate_size, K)
    ws2_size = num_tokens * top_k * max(N, K)

    apply_kwargs = dict(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )

    def run(experts):
        output = torch.zeros_like(hidden_states)
        experts.apply(
            output=output,
            workspace13=hidden_states.new_zeros(ws13_size),
            workspace2=hidden_states.new_zeros(ws2_size),
            **apply_kwargs,
        )
        assert torch.isfinite(output).all(), "NVFP4 MoE produced non-finite outputs"
        return output

    fused_experts = make_fused_experts()
    if variant is None:
        ref_experts = Nvfp4QuantizationEmulationTritonExpertsReference(
            moe_config=moe_config,
            quant_config=_make_quant_config(),
        )
        # Fused and unfused GEMMs can lower to different MMA tilings on
        # H100, MI325, and MI300; require exact equality on gfx950.
        torch.testing.assert_close(
            run(fused_experts),
            run(ref_experts),
            atol=0.0 if on_gfx950() else 0.02,
            rtol=0,
        )
        return

    _, compact_scale_load, hw_decode = variant
    base_config = dict(
        BLOCK_SIZE_M=16, BLOCK_SIZE_N=32, BLOCK_SIZE_K=64, GROUP_SIZE_M=1
    )
    ref_experts = make_fused_experts()
    ref_experts.use_gfx950_fp4_cvt = False
    with override_config(base_config):
        expected = run(ref_experts)

    # Use different flags for FC1 and FC2 to check that each stage sees its
    # own config. Both mask a K tail, including the compact scale load.
    fc1 = {**base_config, "COMPACT_SCALE_LOAD": compact_scale_load}
    fc2 = {**base_config, "COMPACT_SCALE_LOAD": not compact_scale_load}
    if hw_decode:
        assert (
            fused_experts.use_gfx950_fp4_cvt
        )  # Also true for static activation scales.
        config_path = tmp_path / get_config_file_name(
            num_experts, intermediate_size, "nvfp4_emulation"
        )
        config_path.write_text(json.dumps({num_tokens: {"fc1": fc1, "fc2": fc2}}))
        # The config cache is keyed by shape, not by the override directory.
        with monkeypatch.context() as mp:
            mp.setenv("VLLM_TUNED_CONFIG_FOLDER", str(tmp_path))
            get_moe_configs.cache_clear()
            try:
                cfg1, cfg2 = fused_experts._get_gemm_configs(
                    w1, w2, hidden_states.dtype, num_tokens, top_k
                )
                assert cfg1 == {**fc1, "USE_GFX950_FP4_CVT": True}
                assert cfg2 == {**fc2, "USE_GFX950_FP4_CVT": True}
                actual = run(fused_experts)
            finally:
                get_moe_configs.cache_clear()
    else:
        monkeypatch.setattr(fused_experts, "_get_gemm_configs", lambda *_: (fc1, fc2))
        actual = run(fused_experts)

    # Same packed weights, activation mode, and tiles; changing only decode
    # and scale loading must preserve every output bit, including signed zero.
    torch.testing.assert_close(
        actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
    )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Requires Triton")
@pytest.mark.parametrize("m", [0, 1, 3])
def test_nvfp4_per_token_quant_dequant(m: int) -> None:
    x = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
    if m == 3:
        x[1] *= 16
        x[2].zero_()
    reference = []
    for row in x.split(1):
        if row.numel() and (amax := row.abs().max().float()).item() > 0:
            scale = (448 * FLOAT4_E2M1_MAX) / amax
            reference.append(ref_nvfp4_quant_dequant(row, scale, block_size=16))
        else:
            reference.append(row)
    torch.testing.assert_close(
        nvfp4_per_token_quant_dequant(x),
        torch.cat(reference) if reference else x,
        rtol=0,
        atol=0,
    )


def _nvfp4_moe_config(
    moe_backend: str,
    experts: int = 4,
    top_k: int = 2,
    dim: int | tuple[int, int] = 256,
    activation: MoEActivation = MoEActivation.SILU,
    situ_beta: float | None = None,
    situ_linear_beta: float | None = None,
) -> FusedMoEConfig:
    hidden, width = dim if isinstance(dim, tuple) else (dim, dim)
    return FusedMoEConfig(
        num_experts=experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=width,
        num_local_experts=experts,
        num_logical_experts=experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=activation,
        activation_situ_beta=situ_beta,
        activation_situ_linear_beta=situ_linear_beta,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        moe_backend=moe_backend,
    )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm NVFP4 MoE")
@pytest.mark.parametrize(
    "backend,quant_method,strict",
    [
        ("auto", "NVFP4", False),
        ("auto", "NVFP4", True),
        ("flydsl", "W4A16_NVFP4", True),
    ],
)
def test_rdna_nvfp4_moe_selection(backend, quant_method, strict, monkeypatch):
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    config = ModelOptNvFp4Config(
        quant_method=quant_method, is_checkpoint_nvfp4_serialized=True
    )
    supported = rdna3_nvfp4_support()[0]
    with set_current_vllm_config(VllmConfig()):
        moe = _nvfp4_moe_config(backend)
        if backend == "flydsl" and not supported:
            with pytest.raises(ValueError, match="(?i)flydsl"):
                ModelOptNvFp4FusedMoE(config, moe)
            return
        method = ModelOptNvFp4FusedMoE(config, moe)
        if supported and (not strict or quant_method == "W4A16_NVFP4"):
            assert method.nvfp4_backend == NvFp4MoeBackend.FLYDSL
        else:
            assert method.nvfp4_backend == NvFp4MoeBackend.EMULATION


@pytest.mark.skipif(not rdna3_nvfp4_support()[0], reason="Requires RDNA 3 and FlyDSL")
@pytest.mark.parametrize(
    "beta,linear_beta",
    [
        (None, None),
        (0.0, None),
        (-1.0, None),
        (float("nan"), None),
        (4.0, float("inf")),
    ],
)
def test_rdna_nvfp4_moe_rejects_invalid_situ_beta(beta, linear_beta):
    config = ModelOptNvFp4Config(
        quant_method="W4A16_NVFP4", is_checkpoint_nvfp4_serialized=True
    )
    with set_current_vllm_config(VllmConfig()):
        moe = _nvfp4_moe_config(
            "flydsl",
            activation=MoEActivation.SITU,
            situ_beta=beta,
            situ_linear_beta=linear_beta,
        )
        with pytest.raises(ValueError, match="activation_situ_(linear_)?beta"):
            ModelOptNvFp4FusedMoE(config, moe)


def test_rdna_nvfp4_moe_shape_selection():
    """The tuned worklists must stay local to the measured shape and GPU."""
    from vllm.model_executor.layers.fused_moe.experts.rdna3_nvfp4.selector import (
        select_config,
    )
    from vllm.model_executor.layers.fused_moe.experts.rdna3_nvfp4.types import (
        Schedule,
    )

    shape = (2048, 768, 128, 8)
    rdna3 = select_config(*shape, arch="gfx1100")
    tuned = select_config(*shape, arch="gfx1151")
    fallback = select_config(*shape, arch="gfx1101")
    assert select_config(*shape, arch="gfx1150") == fallback
    assert rdna3.schedule(2) is Schedule.STRIPS
    assert rdna3.schedule(3) is Schedule.BATCHED
    assert rdna3.schedule(64) is Schedule.BATCHED
    assert rdna3.schedule(65) is Schedule.MIXED
    assert rdna3.block_rows(Schedule.MIXED) == 48
    for hidden, width in ((2048, 768), (2304, 1152), (2816, 704)):
        policy = select_config(hidden, width, 128, 8, arch="gfx1100")
        assert policy.schedule(1536) is Schedule.MIXED
        assert policy.schedule(1537) is Schedule.LONG
    assert rdna3.block_rows(Schedule.LONG) == 128
    assert tuned.block_rows(Schedule.LONG) == 64
    assert fallback.block_rows(Schedule.LONG) == 64
    assert fallback.schedule(1024) is Schedule.MIXED
    assert tuned.schedule(128) is Schedule.MIXED
    assert tuned.schedule(288) is Schedule.MIXED
    assert tuned.schedule(320) is Schedule.LONG
    assert tuned.schedule(3) is Schedule.STRIPS
    assert tuned.direct_order(3)
    assert not tuned.direct_order(4)
    assert tuned.block_rows(Schedule.MIXED) == 48
    assert fallback.schedule(128) is Schedule.BATCHED
    assert fallback.block_rows(Schedule.MIXED) == 16
    assert rdna3.stream_weights
    assert rdna3.gate_wave.paired and rdna3.down_wave.transpose
    for policy in (tuned, fallback):
        assert not policy.gate_wave.paired and not policy.down_wave.transpose
        assert policy.stagger_gate_limit == policy.local_wave_routes == 0
    assert not tuned.stream_weights and not fallback.stream_weights
    assert rdna3.direct.fused and not rdna3.direct.compact_levels
    assert not tuned.direct.fused and not fallback.direct.fused
    assert rdna3.batched_dots
    assert not tuned.batched_dots and not fallback.batched_dots
    for arch in ("gfx1100", "gfx1151"):
        assert select_config(2048, 768, 128, 4, arch=arch) == fallback
        assert select_config(2048, 768, 256, 8, arch=arch) == fallback


def test_rdna_nvfp4_moe_worklists():
    """The two projections can share worklists or use separate tile sizes."""
    from vllm.model_executor.layers.fused_moe.experts.rdna3_nvfp4.workspace import (
        _workspace_plan,
    )

    # A stripe rotates between routes without crossing a workgroup.
    for h, i, e, k, last, panels in (
        (2048, 512, 256, 8, 1, 64),
        (2304, 1152, 128, 8, 1, 32),
        (2560, 640, 512, 10, 1, 8),
        (2816, 704, 128, 8, 2, 8),
    ):
        direct = _workspace_plan(last, k, e, h, i, "gfx1100")
        striped = _workspace_plan(last + 1, k, e, h, i, "gfx1100")
        assert direct.direct_order and direct.strip_panels == 0
        assert not striped.direct_order and striped.strip_panels == panels
        assert direct.fused_direct == striped.fused_direct == (h == 2048)
        for dot in (striped.gate_dot, striped.down_dot):
            assert panels % dot.waves == 0

    direct = _workspace_plan(2, 8, 128, 2048, 768, "gfx1100")
    assert direct.fused_direct and direct.direct_order
    first_grouped = _workspace_plan(3, 8, 128, 2048, 768, "gfx1100")
    assert first_grouped.shared_dots and first_grouped.rows == 3

    direct = _workspace_plan(4, 8, 256, 2048, 512, "gfx1100")
    assert direct.fused_direct
    assert direct.direct.compact_levels and direct.direct.fixed_strides
    assert direct.shapes == ((0,), (32, 512))
    assert not direct.metadata
    assert direct.down_dot.lanes * 8 == 32
    assert not direct.down_dot.stream_weights

    # Short dot tiles avoid running the five-row kernel for mostly singletons.
    for e, width, last in ((128, 768, 10), (256, 512, 20)):
        tiny = _workspace_plan(last, 8, e, 2048, width, "gfx1100")
        assert tiny.shared_dots and tiny.rows == 3
        assert tiny.gate_dot.short_rows == tiny.down_dot.short_rows == 1
        assert (tiny.gate_dot.waves, tiny.down_dot.waves) == (4, 8)
        assert tiny.gate_stride == 0
        sparse = _workspace_plan(last + 1, 8, e, 2048, width, "gfx1100")
        assert sparse.shared_dots and sparse.rows == 5
        assert sparse.gate_dot.short_rows == sparse.down_dot.short_rows == 3
        assert (sparse.gate_dot.waves, sparse.down_dot.waves) == (1, 8)
        assert sparse.gate_stride == (sparse.routes + 3) // 4

    # One route opens each expert's first tile. Every additional tile
    # needs five more routes. Each gate block processes at most four tiles.
    for t, e, width, capacity in (
        (43, 128, 768, 171),
        (64, 128, 768, 204),
        (96, 256, 512, 358),
    ):
        plan = _workspace_plan(t, 8, e, 2048, width, "gfx1100")
        assert plan.shared_dots
        sizes = {name: shape for name, shape, _ in plan.metadata}
        assert sizes["tiles"] == (capacity, 3)
        assert plan.gate_stride == (capacity + 3) // 4

    # Gate/up switches to four waves above 16 routes per expert.
    # Keep its staggered K order through the last MIXED batch (96).
    for experts, width, start in ((128, 768, 65), (256, 512, 97)):
        sparse, stagger = 2 * experts, 12 * experts
        before, first, last, after, limit, dense = [
            _workspace_plan(t, 8, experts, 2048, width, "gfx1100")
            for t in (start - 1, start, sparse, sparse + 1, stagger, stagger + 1)
        ]
        assert before.shared_dots and not first.shared_dots
        assert first.gate_wave.paired and first.down_wave.transpose
        assert first.gate_wave.waves == last.gate_wave.waves == 1
        assert after.gate_wave.waves == limit.gate_wave.waves == 4
        for mixed in (first, last, after, limit):
            assert mixed.gate_wave.stagger_k and not mixed.down_wave.stagger_k
        assert not dense.gate_wave.stagger_k

    # At 41–96 tokens both projections share a dot list and a matrix list.
    shared, start, end, dense = [
        _workspace_plan(t, 10, 512, 2560, 640, "gfx1100") for t in (40, 41, 96, 97)
    ]
    assert shared.shared_dots and (shared.rows, shared.gate_rows) == (3, 0)
    for plan in (start, end):
        assert plan.light_down and not plan.shared_dots
        assert (plan.rows, plan.gate_rows, plan.light_limit) == (48, 3, 5)
        assert plan.gate_wave == plan.down_wave
        assert not plan.down_wave.transpose
        assert plan.gate_wave.paired and plan.gate_wave.waves == 4
        sizes = {name: shape[0] for name, shape, _ in plan.metadata}
        # Spend one route per expert, then three more for each extra tile.
        active = min(512, plan.routes)
        assert sizes["light"] == active + (plan.routes - active) // 3
        assert sizes["tiles"] == plan.routes // 6
    assert dense.gate_rows == dense.light_limit == 0 and not dense.light_down
    assert dense.down_wave.waves == 4 and dense.down_wave.transpose
    assert not dense.down_wave.stream_weights
    # A workgroup can index at most 8192 routes. Each token has ten.
    for t, threads in ((819, 512), (820, 0)):
        mixed = _workspace_plan(t, 10, 512, 2560, 640, "gfx1100")
        assert mixed.local_threads == threads
        assert mixed.down_wave == dense.down_wave
        assert ("counts" in {key for key, *_ in mixed.metadata}) == (threads == 0)

    # Early LONG can share a prefix of the main worklist with gate/up.
    for width, e, first, end in ((768, 128, 1537, 2815), (512, 256, 3073, 5631)):
        for t in (first - 1, first, end, end + 1):
            plan = _workspace_plan(t, 8, e, 2048, width, "gfx1100")
            prefix = first <= t <= end
            threshold = (plan.routes + 383) // 384
            assert plan.gate_prefix == ((224, threshold) if prefix else None)
            assert plan.shared_gate == (prefix or plan.shared_tail)
            if prefix:
                assert plan.gate_rows == 48 and plan.rows == 128
                shapes = {name: shape for name, shape, _ in plan.metadata}
                assert shapes["total"] == (5,)
                # One partial cooperative tile per expert can have just 49 rows.
                assert shapes["tiles"] == (e + (plan.routes - 49 * e) // 128, 3)
                assert shapes["short_down"] == (2 * e, 3)
        for arch in ("gfx1101", "gfx1151"):
            assert _workspace_plan(first, 8, e, 2048, width, arch).gate_prefix is None

    # Both projections share their tails from the next transition.
    # Each expert needs 97 routes to open a main tile, or just one
    # route to open a wave tile. Additional tiles require a full group.
    for h, i, e, k, last, main, tails in (
        (2048, 768, 128, 8, 2815, 167, 256),
        (2048, 512, 256, 8, 5631, 335, 512),
        (2304, 1152, 128, 8, 1536, 126, 256),
        (2560, 640, 512, 10, 1536, 158, 821),
        (2816, 704, 128, 8, 1600, 131, 256),
    ):
        low, high = 40 * e // k, 72 * e // k
        for t in (low - 1, low, high, high + 1):
            plan = _workspace_plan(t, k, e, h, i, "gfx1100")
            assert plan.balance_waves == (low <= t <= high)

        before = _workspace_plan(last, k, e, h, i, "gfx1100")
        assert not before.shared_tail
        if h in (2048, 2816):
            assert before.gate_rows == 48
            assert "short_down" in {name for name, *_ in before.metadata}
        long = _workspace_plan(last + 1, k, e, h, i, "gfx1100")
        assert long.shared_tail and long.gate_rows == 48
        assert long.rows == (256 if h == 2048 else 128)
        assert long.light_limit == 96
        shapes = {name: shape for name, shape, _ in long.metadata}
        assert shapes["total"] == (3,)
        assert shapes["tiles"] == (main, 3)
        assert shapes["gate_tiles"] == (tails, 3)
        assert "short_down" not in shapes

    # On both 2048-wide shapes the shared tile returns to 128 rows.
    for width, experts, end in ((768, 128, 3712), (512, 256, 7168)):
        last = _workspace_plan(end, 8, experts, 2048, width, "gfx1100")
        after = _workspace_plan(end + 1, 8, experts, 2048, width, "gfx1100")
        assert last.shared_tail and after.shared_tail
        assert (last.rows, after.rows) == (256, 128)

    # High-density batches retain the same two descriptor lists.
    for h, i, e, k, first in (
        (2048, 768, 128, 8, 15360),
        (2048, 512, 256, 8, 30720),
        (2304, 1152, 128, 8, 7168),
        (2816, 704, 128, 8, 15360),
    ):
        before = _workspace_plan(first - 1, k, e, h, i, "gfx1100")
        wide = _workspace_plan(first, k, e, h, i, "gfx1100")
        assert before.rows == 128 and wide.rows == 256
        assert wide.shared_tail and (wide.gate_rows, wide.light_limit) == (48, 96)
        assert _workspace_plan(first, k, e, h, i, "gfx1151").rows == 64

    # For top-10 across 512 experts, round each route density up to
    # its first whole token. Remainders always have two wave slots.
    previous = 128
    for first, height in (
        (9012, 192),
        (11879, 256),
        (15156, 320),
        (18023, 192),
        (22938, 256),
        (29492, 320),
        (34407, 256),
    ):
        before = _workspace_plan(first - 1, 10, 512, 2560, 640, "gfx1100")
        after = _workspace_plan(first, 10, 512, 2560, 640, "gfx1100")
        assert (before.rows, after.rows) == (previous, height)
        assert after.shared_tail and (after.gate_rows, after.light_limit) == (48, 96)
        shapes = {name: shape for name, shape, _ in after.metadata}
        # A full tile needs `height` rows. At most 512 tiles can be partial.
        capacity = (after.routes + 512 * (height - 97)) // height
        assert shapes["tiles"] == (capacity, 3)
        assert shapes["gate_tiles"] == (1024, 3)
        assert _workspace_plan(first, 10, 512, 2560, 640, "gfx1151").rows == 64
        previous = height

    # One descriptor list covers both matrix projections, including the
    # switch from a local histogram to a global scan above 8192 routes.
    for tokens in (65, 128, 129, 1024, 1025):
        mixed = _workspace_plan(tokens, 8, 128, 2048, 768, "gfx1100")
        assert mixed.gate_rows == mixed.light_limit == 0
        assert mixed.local_threads == (512 if tokens <= 1024 else 0)
        shapes = {name: shape for name, shape, _ in mixed.metadata}
        assert shapes["total"] == (2,)
        assert "light" not in shapes and "gate_tiles" not in shapes
        assert ("counts" in shapes) == (tokens > 1024)

    for t in (7, 32):
        situ = _workspace_plan(t, 8, 128, 2304, 1152, "gfx1100")
        assert situ.shared_dots and (situ.gate_dot.unroll, situ.down_dot.unroll) == (
            3,
            1,
        )
    assert _workspace_plan(33, 8, 128, 2304, 1152, "gfx1100").gate_dot.unroll == 1

    # Only the down projection shares its scale table across waves.
    situ = _workspace_plan(256, 8, 128, 2304, 1152, "gfx1100")
    assert situ.gate_wave.paired and situ.down_wave.paired
    assert (situ.gate_wave.waves, situ.down_wave.waves) == (1, 4)

    # This shape keeps distinct layouts for the two matrix projections.
    for t in (41, 80):
        gelu = _workspace_plan(t, 8, 128, 2816, 704, "gfx1100")
        assert gelu.light_down and (gelu.gate_rows, gelu.light_limit) == (4, 8)
        assert (gelu.gate_wave.waves, gelu.down_wave.waves) == (1, 4)
        assert not gelu.down_wave.unroll_full

    # Pair K64 windows on the full 48-row path through 16 routes per expert.
    for t in (81, 256, 257):
        gelu = _workspace_plan(t, 8, 128, 2816, 704, "gfx1100")
        assert gelu.gate_rows == gelu.light_limit == 0
        assert not gelu.light_down and not gelu.gate_wave.unroll_full
        assert gelu.down_wave.unroll_full == (t <= 256)

    # The gate can reuse the down contribution buffer for both BF16 tables.
    for h, i, e, k, first in (
        (2048, 512, 256, 8, 3073),
        (2048, 768, 128, 8, 1537),
        (2304, 1152, 128, 8, 512),
        (2560, 640, 512, 10, 7168),
        (2816, 704, 128, 8, 1601),
    ):
        before = _workspace_plan(first - 1, k, e, h, i, "gfx1100")
        gate = _workspace_plan(first, k, e, h, i, "gfx1100")
        assert not before.activation_table and gate.activation_table
        buffers = [
            torch.empty(shape, dtype=torch.bfloat16, device="meta")
            for shape in gate.shapes
        ]
        parts = gate.views(*buffers)["parts"]
        assert parts.view(torch.float32).numel() >= 2 * 65536
        assert not _workspace_plan(first, k, e + 1, h, i, "gfx1100").activation_table
        for arch in ("gfx1101", "gfx1151"):
            assert not _workspace_plan(first, k, e, h, i, arch).activation_table

    # The MIXED down layouts must not carry over to the wave tails in LONG.
    for t in (383, 384, 895, 896, 1536, 1537, 1601):
        situ = _workspace_plan(t, 8, 128, 2304, 1152, "gfx1100")
        gelu = _workspace_plan(t, 8, 128, 2816, 704, "gfx1100")
        for plan in (situ, gelu):
            assert plan.down_wave.transpose == (384 <= t <= 1536)
            assert plan.down_wave.paired and plan.down_wave.waves == 4
        assert situ.down_wave.stream_weights
        assert gelu.down_wave.stream_weights == (t < 384 or t >= 896)

    # The 704-wide down projection has eleven K64 windows.
    gelu = _workspace_plan(1536, 8, 128, 2816, 704, "gfx1100")
    assert gelu.down_wave.paired and gelu.rows == 48
    assert _workspace_plan(1537, 8, 128, 2816, 704, "gfx1100").rows == 128

    # The device architecture is part of the workspace cache key.
    other = _workspace_plan(40, 10, 512, 2560, 640, "gfx1151")
    assert not other.shared_dots
    assert (other.rows, other.gate_rows) == (16, 4)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm NVFP4 MoE")
@pytest.mark.parametrize(
    "tokens,experts,top_k,dim,restore,activation",
    [
        *(
            (t, 4, 2, 256, False, MoEActivation.SILU)
            for t in (1, 4, 16, 316, 632, 1537)
        ),
        (16, 4, 2, 256, True, MoEActivation.SILU),
        (16, 4, 2, 256, True, MoEActivation.GELU_TANH),
        (16, 4, 2, 256, True, MoEActivation.SITU),
        # Direct down with all eight routing slots in one wave on gfx1100.
        (4, 256, 8, (2048, 512), False, MoEActivation.SILU),
        (2, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (3, 128, 8, (2048, 768), False, MoEActivation.SILU),
        # Unrolled direct down projections with different K16 group counts.
        (1, 128, 8, (2816, 704), False, MoEActivation.GELU_TANH),
        (4, 128, 8, (2304, 1152), False, MoEActivation.SITU),
        # Shared dot lists on gfx1100, including partial final tiles.
        (6, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (21, 256, 8, (2048, 512), False, MoEActivation.SILU),
        # The last expert's down palette straddles two workgroups.
        (43, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (32, 128, 8, (2304, 1152), False, MoEActivation.SITU),
        (32, 512, 10, (2560, 640), False, MoEActivation.SILU),
        # Two dot tiles for the five-route expert, then one at three.
        (96, 512, 10, (2560, 640), False, MoEActivation.SILU),
        # Shared cooperative and wave lists with two tails per expert.
        (4097, 512, 10, (2560, 640), False, MoEActivation.SILU),
        (3072, 128, 8, (2048, 768), False, MoEActivation.SILU),
        # The 192- and 320-row workgroups each end with a 97-row tile.
        (9313, 512, 10, (2560, 640), False, MoEActivation.SILU),
        (15457, 512, 10, (2560, 640), False, MoEActivation.SILU),
        # On gfx1100, 28 full 256-row tiles and a 97-row partial tile.
        (7265, 128, 8, (2304, 1152), False, MoEActivation.SITU),
        # First shared matrix list, then local and global worklist boundaries.
        (65, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (128, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (129, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (512, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (1024, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (1025, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (2048, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (4096, 128, 8, (2048, 768), False, MoEActivation.SILU),
        (2048, 128, 8, (2816, 704), False, MoEActivation.GELU_TANH),
        # Different gate/up and down wave layouts on gfx1100.
        (97, 256, 8, (2048, 512), False, MoEActivation.SILU),
        (256, 256, 8, (2048, 512), False, MoEActivation.SILU),
        (2048, 256, 8, (2048, 512), False, MoEActivation.SILU),
        (1024, 512, 10, (2560, 640), False, MoEActivation.SILU),
        (512, 128, 8, (2304, 1152), False, MoEActivation.SITU),
        # SiLU lookup shares the same gfx1100 shape as the capped SiTU case.
        (512, 128, 8, (2304, 1152), False, MoEActivation.SILU),
        (64, 128, 8, (2816, 704), False, MoEActivation.GELU_TANH),
        (128, 128, 8, (2816, 704), False, MoEActivation.GELU_TANH),
        (512, 128, 8, (2816, 704), False, MoEActivation.GELU_TANH),
        (896, 128, 8, (2816, 704), False, MoEActivation.GELU_TANH),
        # Skewed routing with 128-row gates and the wide top-8 reduction.
        (1537, 97, 8, 2048, False, MoEActivation.SITU),
        # Partial final wave, more experts than routes.
        (16, 513, 16, 256, False, MoEActivation.SILU),
        # Last gate/up expert starts at byte 2**31.
        (316, 513, 2, 2048, False, MoEActivation.SILU),
        # Global worklist at 1024 routes, including a sparse partial final block.
        (64, 1024, 16, 256, False, MoEActivation.SILU),
        (64, 1025, 16, 256, False, MoEActivation.SILU),
    ],
)
@torch.inference_mode()
def test_rdna_nvfp4_moe_replay(
    tokens,
    experts,
    top_k,
    dim,
    restore,
    activation,
    workspace_init,
    dist_init,
    monkeypatch,
):
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    if not rdna3_nvfp4_support()[0]:
        pytest.skip("Requires RDNA 3 and FlyDSL")
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "0")
    situ = activation == MoEActivation.SITU
    moe = _nvfp4_moe_config(
        "auto",
        experts,
        top_k,
        dim,
        activation,
        situ_beta=2.0 if situ else None,
        situ_linear_beta=1.5 if situ else None,
    )
    config = ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)
    manager = ExpertMapManager(
        max_num_batched_tokens=tokens,
        top_k=top_k,
        global_num_experts=experts,
        num_redundant_experts=0,
        num_expert_group=None,
        moe_parallel_config=moe.moe_parallel_config,
        placement_strategy="linear",
        enable_eplb=False,
    )
    with set_current_vllm_config(VllmConfig()), torch.device("cuda"):
        layer = RoutedExperts(
            "model.layers.0.mlp.experts", torch.bfloat16, moe, config, manager
        )
        method = layer.quant_method
        assert isinstance(method, ModelOptNvFp4FusedMoE)
        assert method.nvfp4_backend == NvFp4MoeBackend.FLYDSL
        # Code 2 in the low nibble represents 1. Only the last expert contributes.
        for name, param in layer.named_parameters():
            param.fill_(1 if "scale" in name else 0)
        layer.w13_weight[-1, 0, 0] = 2
        layer.w13_weight[-1, moe.intermediate_size_per_partition, 0] = 2
        layer.w2_weight[-1, 0, 0] = 2
        # Negate the second 16-column panel and vary the input across routes.
        layer.w2_weight[-1, 17, 0] = 10
        # Exercise all E2M1 levels, including the packed direct lookup.
        layer.w2_weight[-1, 32:48, 0] = torch.arange(16, dtype=torch.uint8)
        method.process_weights_after_loading(layer)
        if restore:
            with torch.device("meta"):
                engine = RoutedExperts(
                    "model.layers.0.mlp.experts", torch.bfloat16, moe, config, manager
                )
            _attach_processed_weights(layer, engine, "w13_weight")
            layer = engine
            method = layer.quant_method
        x = torch.zeros((tokens, moe.hidden_dim), dtype=torch.bfloat16)
        x[:, 0] = 1
        x[1::3, 0] = 0
        ids = torch.arange(top_k, dtype=torch.int32).repeat(tokens, 1)
        ids[:, 0] = experts - 1
        weights = torch.full((tokens, top_k), 0.75 / (top_k - 1))
        weights[:, 0] = 0.25
        method.apply(layer, x, weights, ids, None, None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = method.apply(layer, x, weights, ids, None, None)
        expected = torch.zeros_like(x)
        if situ:
            # Check the configured caps against vLLM.
            pair = x[:, :1].repeat(1, 2)
            value = x.new_empty((tokens, 1))
            torch.ops._C.situ_and_mul(value, pair, 2.0, 1.5)
            expected[:, 0] = 0.25 * value[:, 0]
        elif activation == MoEActivation.GELU_TANH:
            expected[:, 0] = 0.25 * torch.nn.functional.gelu(
                x[:, 0], approximate="tanh"
            )
        else:
            expected[:, 0] = 0.25 * torch.nn.functional.silu(x[:, 0])
        expected[:, 17] = -expected[:, 0]
        levels = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        expected[:, 32:48] = expected[:, :1] * torch.cat((levels, -levels))
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        if dim == (2048, 768) and tokens in (1024, 1025):
            # Rebalance two waves on both sides of the local worklist limit.
            for count in (49, 64):
                ids[count:, 0] = 0
                graph.replay()
                target = expected.clone()
                target[count:] = 0
                torch.testing.assert_close(out, target, rtol=0, atol=0)
                ids[:, 0] = experts - 1
        if dim == (2048, 768) and tokens == 2048:
            # Three busy experts supply 16 + 16 + 10 cooperative tiles.
            # Expert 127 crosses both gfx1100 thresholds on the same graph.
            # At 224 routes its 128-row tile is the 43rd, followed by two waves.
            pos = torch.arange(ids.numel(), dtype=ids.dtype).view_as(ids)
            spread = 4 + pos % (experts - 5)
            for count in (223, 224, 225, 223):
                ids.copy_(spread)
                ids[:, 1:3] = torch.arange(1, 3, dtype=ids.dtype)
                ids[:1280, 3] = 3
                ids[:count, 0] = experts - 1
                graph.replay()
                target = expected.clone()
                target[count:] = 0
                torch.testing.assert_close(out, target, rtol=0, atol=0)
            ids.copy_(torch.arange(top_k, dtype=ids.dtype).expand_as(ids))
            ids[:, 0] = experts - 1
        if tokens in (21, 43) and dim in ((2048, 512), (2048, 768)):
            # Give every reachable expert one route and all extras to
            # expert 0. Only the last tile of the full list contributes.
            pos = torch.arange(ids.numel(), dtype=ids.dtype)
            ids.copy_((experts - 1 - pos).clamp_min_(0).view_as(ids))
            x[0, 0] = 0
            graph.replay()
            torch.testing.assert_close(out, torch.zeros_like(x), rtol=0, atol=0)
            x[0, 0] = 1
            graph.replay()
            target = expected.clone()
            target[1:] = 0
            torch.testing.assert_close(out, target, rtol=0, atol=0)
            ids.copy_(torch.arange(top_k, dtype=ids.dtype).expand_as(ids))
            ids[:, 0] = experts - 1
        if (experts, top_k) == (512, 10) and tokens in (96, 4097):
            pos = torch.arange(ids.numel(), dtype=ids.dtype)
            # MIXED fills 160 matrix slots, then 512 first and 149 second
            # dot tiles. LONG fills 422 cooperative slots, then 1024 wave
            # slots. Check tails after one full tile up to the 96-row cutoff.
            counts = (6, 1) if tokens == 96 else (97, 80, 129, 176, 177, 224, 225)
            for count in counts:
                routes = (experts - 1 - pos // count).clamp_min_(0)
                if count == 1:
                    routes = torch.where(pos < experts, routes, (pos - experts) // 3)
                ids.copy_(routes.view(top_k, tokens).T)
                graph.replay()
                target = expected.clone()
                target[count:] = 0
                torch.testing.assert_close(out, target, rtol=0, atol=0)
            ids.copy_(torch.arange(top_k, dtype=ids.dtype).expand_as(ids))
            ids[:, 0] = experts - 1
        # Two slots can route to the same expert. Both must contribute.
        ids[:, -1] = experts - 1
        weights[:, -1] = 0.25
        graph.replay()
        torch.testing.assert_close(out, 2 * expected, rtol=0, atol=0)
        # The lane writing the result can belong to an invalid first slot.
        ids[:, 0] = -1
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        ids[:, 0] = experts - 1
        ids[:, -1] = 0
        # Cross the light-expert and short dot thresholds on the same graph.
        for count in (9, 8, 6, 5, 4, 3, 2):
            if tokens <= count:
                continue
            ids[count:, 0] = 0
            expected[count:] = 0
            graph.replay()
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
        ids[:, 0] = 0
        graph.replay()
        torch.testing.assert_close(out, torch.zeros_like(x), rtol=0, atol=0)
        ids[::2, 0] = -1
        ids[1::2, 0] = experts
        graph.replay()
        torch.testing.assert_close(out, torch.zeros_like(x), rtol=0, atol=0)


@pytest.mark.skipif(not rdna3_nvfp4_support()[0], reason="Requires RDNA 3 and FlyDSL")
@pytest.mark.parametrize(
    "tokens,hidden,width,offset",
    [
        *((tokens, 80, 48, 0) for tokens in (3, 12, 13, 129, 513, 1537)),
        # Exercise both four-group WMMA load patterns on gate/up and down.
        (129, 384, 192, 0),
        (513, 192, 384, 0),
        (129, 384, 192, 1),
        (513, 192, 384, 1),
    ],
)
@pytest.mark.parametrize(
    "activation,beta,linear_beta",
    [
        (MoEActivation.SILU, None, None),
        (MoEActivation.GELU_TANH, None, None),
        (MoEActivation.SITU, 4.0, 25.0),
        (MoEActivation.SITU, 1.75, None),
    ],
)
@torch.inference_mode()
def test_rdna_nvfp4_moe_reference(
    tokens, hidden, width, offset, activation, beta, linear_beta
):
    """Compare all schedules against unpacked experts, including masked routes."""
    from vllm.model_executor.layers.fused_moe.experts.rdna3_nvfp4.launch import (
        moe_nvfp4,
    )
    from vllm.model_executor.layers.fused_moe.experts.rdna3_nvfp4.workspace import (
        workspace_plan,
    )

    experts, top_k = 9, 3
    rng = torch.Generator(device="cpu").manual_seed(50)

    def to_device(tensor):
        buf = torch.empty(tensor.numel() + offset, device="cuda", dtype=tensor.dtype)
        return buf[offset:].view_as(tensor).copy_(tensor)

    def projection(n, k):
        packed = torch.randint(
            256, (experts, n, k // 2), dtype=torch.uint8, generator=rng
        )
        scales = torch.randint(
            32, 57, (experts, n, k // 16), dtype=torch.uint8, generator=rng
        )
        factors = torch.randint(1, 5, (experts,), generator=rng).float() / 32
        weights = break_fp4_bytes(packed.flatten(0, 1), torch.float32).view(
            experts, n, k
        )
        blocks = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
        dense = (weights * blocks * factors[:, None, None]).bfloat16().float()
        return to_device(packed), to_device(scales), factors.cuda(), dense

    w1, s1, g1, gate_up = projection(2 * width, hidden)
    w2, s2, g2, down = projection(hidden, width)
    x = torch.randn(tokens, hidden, generator=rng).bfloat16()
    ids = torch.randint(experts, (tokens, top_k), dtype=torch.int32, generator=rng)
    ids[::7, 0] = -1
    ids[::13, 1] = experts
    ids[0] = -1
    weights = torch.rand(tokens, top_k, generator=rng).softmax(1)
    plan = workspace_plan(tokens, top_k, experts, hidden, width)
    out = torch.empty_like(x, device="cuda")
    buffers = [out.new_full(shape, float("nan")) for shape in plan.shapes]
    moe_nvfp4(
        x.cuda(),
        w1,
        w2,
        s1,
        s2,
        g1,
        g2,
        weights.cuda(),
        ids.cuda(),
        out,
        *buffers,
        activation=activation,
        situ_beta=beta,
        situ_linear_beta=linear_beta,
    )

    parts = torch.zeros(tokens, top_k, hidden)
    for expert in range(experts):
        token, slot = (ids == expert).nonzero(as_tuple=True)
        gate, up = (x[token].float() @ gate_up[expert].T).bfloat16().chunk(2, -1)
        if activation == MoEActivation.SITU:
            g, u = gate.float(), up.float()
            if linear_beta is not None and linear_beta > 0:
                u = linear_beta * torch.tanh(u / linear_beta)
            act = (beta * torch.tanh(g / beta) * torch.sigmoid(g) * u).bfloat16()
        elif activation == MoEActivation.GELU_TANH:
            act = (
                torch.nn.functional.gelu(gate.float(), approximate="tanh").bfloat16()
                * up
            )
        else:
            act = torch.nn.functional.silu(gate.float()).bfloat16() * up
        values = act.float() @ down[expert].T
        parts[token, slot] = (values * weights[token, slot, None]).bfloat16().float()
    expected = parts.sum(1).bfloat16().float()
    actual = out.cpu().float()
    assert torch.equal(actual[0], expected[0])
    # FP32 reduction order and activation approximations can cross BF16 rounding ties.
    assert (actual - expected).norm() <= 1e-3 * expected.norm()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm NVFP4 emulation")
@pytest.mark.parametrize("moe_backend", ["auto", "emulation", "cutlass"])
def test_modelopt_per_token_nvfp4_backend(moe_backend: str) -> None:
    """The oracle accepts emulation and rejects an incompatible explicit backend."""
    moe = _nvfp4_moe_config(moe_backend)
    config = ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)
    config.moe_activation_override = kNvfp4DynamicToken
    with set_current_vllm_config(VllmConfig()):
        if moe_backend == "cutlass":
            with pytest.raises(ValueError, match="does not support per-token NVFP4"):
                ModelOptNvFp4FusedMoE(config, moe)
        else:
            method = ModelOptNvFp4FusedMoE(config, moe)
            assert method.nvfp4_backend == NvFp4MoeBackend.EMULATION
            assert method.per_token_activation


def _dense_nvfp4_reference(
    layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """Decode E2M1 nibbles and both scale levels without production helpers."""
    levels = kE2M1ToFloat.cpu()
    weight = break_fp4_bytes(layer.weight.cpu(), torch.float32)
    weight *= (
        layer.weight_scale.cpu().float() * layer.weight_global_scale.cpu()
    ).repeat_interleave(16, dim=-1)
    blocks = x.cpu().float().reshape(x.shape[0], -1, 16)
    global_scale = layer.input_global_scale_inv.cpu()
    scales = (
        (blocks.abs().amax(-1, keepdim=True) * (1.0 / FLOAT4_E2M1_MAX) * global_scale)
        .clamp(max=FLOAT8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .float()
    )
    inverse = torch.where(scales == 0, 0, global_scale / scales)
    scaled = (blocks * inverse).abs().clamp(max=FLOAT4_E2M1_MAX)
    distances = (scaled.unsqueeze(-1) - levels).abs()
    # E2M1 ties round to the even significand (even encoding).
    nearest_mask = distances == distances.amin(-1, keepdim=True)
    even_mask = nearest_mask & (torch.arange(8, device="cpu") % 2 == 0)
    candidates = torch.where(even_mask.any(-1, keepdim=True), even_mask, nearest_mask)
    nearest = candidates.to(torch.int8).argmax(-1)
    activation = levels[nearest] * blocks.sign() * (scales / global_scale)
    expected = activation.reshape_as(x).to(x.dtype) @ weight.to(x.dtype).T
    if bias is not None:
        expected += bias.cpu()
    return expected


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm NVFP4 fallback")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m,n,k", [(1, 32, 64), (17, 128, 256)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_nvfp4_dense_emulation(
    dtype: torch.dtype, m: int, n: int, k: int, with_bias: bool
) -> None:
    """W4A4 fallback preserves packed scales, bias and outputs across replay."""
    set_random_seed(47)
    layer = torch.nn.Module()
    # Every signed E2M1 code appears, including both zero encodings.
    codes = (torch.randperm(n * k, device="cuda") % 16).reshape(n, k)
    layer.weight = (codes[:, ::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    layer.weight_scale = (
        torch.arange(n * k // 16, device="cuda").reshape(n, k // 16) % 7 / 8
    ).to(torch.float8_e4m3fn)
    layer.weight_global_scale = torch.tensor(0.25, device="cuda")
    layer.input_global_scale_inv = torch.tensor(3.0, device="cuda")
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    x[:, :16] = 0
    bias = torch.randn(n, device="cuda", dtype=dtype) if with_bias else None
    with set_current_vllm_config(
        VllmConfig(kernel_config=KernelConfig(linear_backend="emulation"))
    ):
        kernel = init_nvfp4_linear_kernel()
    assert isinstance(kernel, EmulationNvFp4LinearKernel)
    kernel.process_weights_after_loading(layer)
    original_weight = layer.weight.clone()
    original_scale = layer.weight_scale.view(torch.uint8).clone()
    actual = kernel.apply_weights(layer, x, bias)
    torch.testing.assert_close(
        actual.cpu(), _dense_nvfp4_reference(layer, x, bias), atol=0.03, rtol=0.01
    )
    assert actual.abs().max() > 0.1
    saved = actual.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel.apply_weights(layer, x, bias)
    for sign in (-1, 1):
        x.mul_(sign * 0.75)
        graph.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(
            captured.cpu(), _dense_nvfp4_reference(layer, x, bias), atol=0.03, rtol=0.01
        )
        torch.testing.assert_close(actual, saved, atol=0, rtol=0)
    assert torch.equal(layer.weight, original_weight)
    assert torch.equal(layer.weight_scale.view(torch.uint8), original_scale)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm NVFP4 dispatch")
@pytest.mark.parametrize(
    ("arch", "supported"),
    [
        ("gfx1100", True),
        ("gfx1101:sramecc-:xnack-", True),
        ("gfx1102", True),
        ("gfx1103", True),
        ("gfx1150", True),
        ("gfx1151", True),
        ("gfx1152:xnack-", True),
        ("gfx1153", True),
        ("gfx1170", False),
        ("gfx1200", False),
        ("gfx942", False),
    ],
)
def test_rdna_nvfp4_device_support(monkeypatch, arch, supported):
    from unittest.mock import Mock

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    properties = Mock(gcnArchName=arch)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)
    assert Rdna3FlydslNvFp4LinearKernel.is_supported_device() is supported


@pytest.mark.parametrize(("n", "splits"), [(2048, (2, 6, 9)), (2304, (2, 4, 8))])
def test_rdna3_nvfp4_split_k_tracks_grid_size(n, splits):
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import (
        NvFp4WmmaConfig,
        select_schedule,
    )

    for num_cu, split_k in zip((16, 32, 48), splits, strict=True):
        schedule = select_schedule(
            17, n, 8192, num_cu, is_rdna35=False, aligned=True, bf16=True
        )
        assert isinstance(schedule.config, NvFp4WmmaConfig)
        assert schedule.config.split_k == split_k


def test_rdna35_nvfp4_dot_crossover_tracks_grid_size():
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import (
        NvFp4DotConfig,
        NvFp4WmmaConfig,
        select_schedule,
    )

    for cu in (4, 8, 12, 16, 20):
        for m in (24, 25):
            config = select_schedule(
                m, 4 * cu, 5120, cu, is_rdna35=True, aligned=True, bf16=True
            ).config
            if m == 24:
                assert isinstance(config, NvFp4DotConfig)
            else:
                assert isinstance(config, NvFp4WmmaConfig)
                assert config.workgroup_split_k == 8


def test_rdna3_nvfp4_weight_load_width():
    from dataclasses import replace

    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import NvFp4WmmaConfig

    tile = NvFp4WmmaConfig(group_tile_n=32, stage_k=128)
    assert tile.weight_groups_per_load(64, 4096) == 2
    assert tile.weight_groups_per_load(63, 4096) == 1
    assert tile.weight_groups_per_load(64, 4080) == 1
    assert replace(tile, right_in_registers=True).weight_groups_per_load(64, 4096) == 1
    assert replace(tile, wave_groups_n=2).weight_groups_per_load(96, 4096) == 1
    assert replace(tile, workgroup_split_k=2).weight_groups_per_load(64, 4352) == 1
    assert replace(tile, split_k=2).weight_groups_per_load(64, 4096) == 1
    # 128 pairs cannot be distributed evenly across three or five waves.
    for waves in (3, 5):
        uneven = replace(tile, waves_per_group_m=waves, waves_per_group_n=1)
        assert uneven.weight_groups_per_load(64, 4096) == 1


def test_rdna35_nvfp4_prefill_schedules():
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import (
        NvFp4WmmaConfig,
        select_schedule,
    )

    def select(m, n, k, *, aligned=True, bf16=True, rdna35=True):
        return select_schedule(
            m, n, k, 20, is_rdna35=rdna35, aligned=aligned, bf16=bf16
        ).config

    register_tile = NvFp4WmmaConfig(
        group_tile_m=128, waves_per_group_m=4, waves_per_group_n=1
    )
    for shape in [(207, 6656, 19968), (256, 6144, 6656), (512, 16384, 5120)]:
        assert select(*shape) == register_tile

    # Preserve the old schedules for evenly filled grids, deep K aligned to
    # 1024, and other activation formats and architectures.
    assert select(256, 5120, 6656).group_tile_m == 256
    assert select(256, 5120, 17408).group_tile_m == 256
    assert select(64, 34816, 5120).group_tile_n == 32
    assert select(288, 4608, 6656).group_tile_m == 64
    assert select(320, 16384, 5120).group_tile_m == 64
    assert select(768, 6656, 19968).stage_k == 32
    assert select(768, 6656, 33280).group_tile_m == 256
    shape = (207, 6656, 19968)
    assert select(*shape, aligned=False) != register_tile
    assert select(*shape, bf16=False) != register_tile
    assert select(*shape, rdna35=False) != register_tile

    for m, rows, splits in [(208, 16, 8), (209, 16, 4), (288, 32, 4)]:
        config = select(m, 96, 5120)
        assert isinstance(config, NvFp4WmmaConfig)
        assert (config.group_tile_m, config.workgroup_split_k) == (rows, splits)
        assert config.split_k == 1 and config.palette_in_lds


def test_rdna3_nvfp4_partial_prefill():
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import (
        NvFp4RowSplitConfig,
        NvFp4WmmaConfig,
        select_schedule,
    )

    def select(m, n, k, *, aligned=True, bf16=True):
        return select_schedule(
            m, n, k, 48, is_rdna35=False, aligned=aligned, bf16=bf16
        ).config

    for m, rows in [(192, 64), (193, 128), (207, 128), (320, 64), (321, 128)]:
        config = select(m, 6656, 19968)
        assert isinstance(config, NvFp4WmmaConfig)
        assert (config.group_tile_m, config.group_tile_n) == (rows, 32)
        assert config.waves_per_group_m == rows // 32
        assert config.palette_in_lds == (rows == 128)

    for m, rows, splits in [
        (207, 16, 16),
        (256, 32, 8),
        (257, 16, 8),
        (383, 16, 8),
        (385, 32, 8),
    ]:
        config = select(m, 96, 5120)
        assert isinstance(config, NvFp4WmmaConfig)
        assert (config.group_tile_m, config.workgroup_split_k) == (rows, splits)

    for m, n, k, bulk in [
        (207, 16384, 5120, 192),
        (257, 16384, 5120, 256),
        (288, 6656, 19968, 256),
        (400, 4608, 6656, 384),
    ]:
        config = select(m, n, k)
        assert isinstance(config, NvFp4RowSplitConfig)
        assert config.split_row == bulk
        assert config.bulk.group_tile_m == (64 if bulk == 192 else 128)
    assert isinstance(select(289, 6656, 19968), NvFp4WmmaConfig)
    shape = (207, 4608, 6656)
    assert select(*shape, aligned=False) != select(*shape)
    assert select(*shape, bf16=False) != select(*shape)


def test_rdna3_nvfp4_schedules():
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import (
        NvFp4DotConfig,
        NvFp4RowSplitConfig,
        NvFp4WmmaConfig,
        Schedule,
        select_config,
        select_schedule,
    )

    def select(m, n, k, cu=48, is_rdna35=False, aligned=True, bf16=True):
        return select_schedule(
            m, n, k, cu, is_rdna35=is_rdna35, aligned=aligned, bf16=bf16
        )

    assert isinstance(select(1, 4096, 8192).config, NvFp4DotConfig)
    for k in (4096, 8448, 12288):
        config = select(24, 768, k, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig) and config.workgroup_split_k == 4

    for m, rows in [(17, 32), (41, 48), (64, 64), (80, 96)]:
        config = select(m, 4096, 8192, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert config.group_tile_m == rows and config.packed_stage_offset

    for m, n, local, global_k in [(32, 10240, 2, 1), (48, 512, 4, 1), (96, 512, 1, 4)]:
        config = select(m, n, 8192, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert (config.workgroup_split_k, config.split_k) == (local, global_k)

    for cu, n, rows, splits in [(20, 704, 16, 1), (20, 768, 48, 4), (24, 768, 16, 1)]:
        config = select(41, n, 8192, cu=cu, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert (config.group_tile_m, config.split_k) == (rows, splits)

    for m, k, groups in [
        (48, 14336, 2),
        (64, 14336, 2),
        (65, 12288, 1),
        (96, 14336, 1),
        (96, 16384, 2),
        (96, 17408, 2),
        (96, 24576, 2),
    ]:
        config = select(m, 4096, k, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert config.weight_groups_per_load(4096, k) == groups

    for m, n, threads, groups in [
        (96, 512, 64, 2),
        (96, 1024, 96, 1),
        (96, 1152, 64, 2),
        (128, 512, 128, 1),
        (2048, 512, 64, 2),
    ]:
        config = select(m, n, 8192, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert config.group_threads == threads
        assert config.weight_groups_per_load(n, 8192) == groups

    for m, columns in [(4095, 128), (4096, 256), (4162, 256), (6301, 256), (8192, 512)]:
        config = select(m, 5120, 6144, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert config.group_tile_n == columns

    fallback = select(4162, 5120, 6144, cu=20).config
    assert isinstance(fallback, NvFp4WmmaConfig) and fallback.group_tile_n == 128

    for m, n, k, stages in [
        (640, 96, 5120, 1),
        (672, 96, 5120, 2),
        (32, 2048, 8192, 2),
        (32, 2304, 12288, 1),
        (1536, 512, 8192, 1),
        (2048, 512, 8192, 2),
        (4096, 5120, 6144, 1),
    ]:
        config = select(m, n, k, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig)
        assert config.lds_stages == stages

    for m, n, k, mode in [
        (16, 5120, 6144, "swizzle"),
        (8, 832, 9472, "padding"),
        (32, 2048, 8192, "swizzle"),
        (512, 8192, 28672, "swizzle"),
        (511, 8192, 28672, "padding"),
    ]:
        config = select(m, n, k, cu=20, is_rdna35=True).config
        assert isinstance(config, NvFp4WmmaConfig) and config.lds_mode == mode

    tail = select(257, 6144, 4096, cu=20, is_rdna35=True).config
    assert isinstance(tail, NvFp4RowSplitConfig) and tail.split_row == 256
    assert isinstance(tail.bulk, NvFp4WmmaConfig)
    assert isinstance(tail.tail, NvFp4DotConfig)
    for m in (256, 273, 513):
        assert isinstance(
            select(m, 6144, 4096, cu=20, is_rdna35=True).config, NvFp4WmmaConfig
        )

    assert select(8192, 576, 7168) == Schedule(None, 512, True)
    assert select(8192, 5120, 2048) == Schedule(None)
    assert select(8192, 640, 7296, cu=40) == Schedule(None, 512, True)
    assert select(8192, 640, 7296, cu=32) != Schedule(None, 512, True)
    shape = (128, 5120, 2048)
    config = select(*shape).config
    assert isinstance(config, NvFp4WmmaConfig) and config.packed_stage_offset
    for cu, is_rdna35, aligned, bf16 in [
        (48, True, True, True),
        (20, True, True, True),
        (48, False, False, True),
        (48, False, True, False),
    ]:
        expected = select_config(*shape, cu, bf16_aligned=aligned and bf16)
        assert select(*shape, cu, is_rdna35, aligned, bf16).config == expected


def _attach_processed_weights(source, engine, weight="weight"):
    from vllm.model_executor.model_loader.utils import _register_processed_tensors
    from vllm.model_executor.utils import weights_already_processed
    from vllm.preload.ipc_backends.base import storage_bytes
    from vllm.preload.protocol import check_ipc_quant_support
    from vllm.preload.utils import collect_tensors
    from vllm.preload.weight_seed.utils import build_manifest, rebuild_tensors

    check_ipc_quant_support(source)
    check_ipc_quant_support(engine)
    tensors, kinds, aliases = collect_tensors(source)
    manifest, storages = build_manifest(tensors, kinds)
    buffers = [storage_bytes(storage) for storage in storages]
    rebuilt = rebuild_tensors(manifest, buffers)
    _register_processed_tensors(engine, rebuilt, manifest, aliases)
    with weights_already_processed():
        engine.quant_method.process_weights_after_loading(engine)
    assert getattr(engine, weight).data_ptr() == getattr(source, weight).data_ptr()


@pytest.mark.skipif(
    not Rdna3FlydslNvFp4LinearKernel.is_supported()[0],
    reason="requires gfx110x or gfx115x and FlyDSL",
)
@pytest.mark.parametrize("fmt", ["quark", "ct_w4a4", "ct_w4a16"])
def test_rdna_nvfp4_preprocessed_schemes(fmt, dist_init, monkeypatch):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsLinearMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4 import (  # noqa: E501
        CompressedTensorsW4A4Fp4,
    )
    from vllm.model_executor.layers.quantization.quark.quark import QuarkLinearMethod
    from vllm.model_executor.layers.quantization.quark.schemes.quark_nvfp4 import (
        QuarkNVFP4,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
    config = VllmConfig(kernel_config=KernelConfig(linear_backend="flydsl"))

    def make_layer():
        layer = torch.nn.Module()
        if fmt == "quark":
            layer.scheme = QuarkNVFP4(kNvfp4Dynamic)
            layer.quant_method = QuarkLinearMethod(None)
        else:
            layer.scheme = CompressedTensorsW4A4Fp4(use_a16=fmt == "ct_w4a16")
            layer.quant_method = CompressedTensorsLinearMethod(None)
        layer.quant_method.create_weights(
            layer,
            128,
            [96],
            128,
            96,
            torch.bfloat16,
            weight_loader=default_weight_loader,
        )
        return layer

    with set_current_vllm_config(config), torch.device("cuda"):
        source = make_layer()
        for name, param in source.named_parameters():
            param.fill_(0x22 if name in ("weight", "weight_packed") else 1)
        source.quant_method.process_weights_after_loading(source)
        with torch.device("meta"):
            engine = make_layer()
        _attach_processed_weights(source, engine)
        x = torch.randn(2, 128, dtype=torch.bfloat16)
        expected = source.quant_method.apply(source, x)
        assert expected.shape == (2, 96)
        torch.testing.assert_close(
            engine.quant_method.apply(engine, x), expected, atol=0, rtol=0
        )


@pytest.mark.skipif(
    not Rdna3FlydslNvFp4LinearKernel.is_supported()[0],
    reason="requires gfx110x or gfx115x and FlyDSL",
)
@pytest.mark.parametrize("quant_method", ["NVFP4", "W4A16_NVFP4"])
@pytest.mark.parametrize("strict", [False, True])
def test_rdna_nvfp4_preprocessed_modelopt(quant_method, strict, monkeypatch, dist_init):
    """IPC transfers packed tensors but not the logical width or device metadata."""
    from vllm.model_executor.layers.linear import ReplicatedLinear

    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    config = VllmConfig(kernel_config=KernelConfig(linear_backend="flydsl"))
    quant = ModelOptNvFp4Config(
        quant_method=quant_method, is_checkpoint_nvfp4_serialized=True
    )

    def make_layer():
        return ReplicatedLinear(
            128, 96, bias=False, params_dtype=torch.bfloat16, quant_config=quant
        )

    with set_current_vllm_config(config), torch.device("cuda"):
        source = make_layer()
        source.weight.fill_(0x22)
        source.weight_scale.fill_(1)
        source.weight_scale_2.fill_(1)
        if quant_method == "NVFP4":
            source.input_scale.fill_(1)
        source.quant_method.process_weights_after_loading(source)

        with torch.device("meta"):
            engine = make_layer()
        _attach_processed_weights(source, engine)

        # With a block maximum of 6, FP4 rounds 0.125 to zero.
        x = torch.tensor([6.0, 0.125], dtype=torch.bfloat16).repeat(2, 64)
        expected = 384 if strict and quant_method == "NVFP4" else 392
        torch.testing.assert_close(source(x)[0], x.new_full((2, 96), expected))
        torch.testing.assert_close(engine(x)[0], source(x)[0], atol=0, rtol=0)


@pytest.mark.skipif(
    not Rdna3FlydslNvFp4LinearKernel.is_supported()[0],
    reason="requires gfx110x or gfx115x and FlyDSL",
)
@pytest.mark.parametrize(
    ("k", "unroll", "left_in_registers"),
    [(64, 2, False), (160, 1, False), (256, 2, True), (272, 3, False)],
)
def test_rdna_nvfp4_lds_reuse(k, unroll, left_in_registers):
    """Alternating slots must preserve K order, including a partial final tile."""
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.config import NvFp4WmmaConfig
    from vllm.model_executor.kernels.linear.nvfp4.rdna3.wmma import packed_wmma
    from vllm.model_executor.kernels.linear.nvfp4.rdna3_flydsl import (
        prepare_nvfp4_weights,
    )

    set_random_seed(113)
    m, n = 37, 128
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    weight = torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8)
    scales = torch.rand(n, k // 16, device="cuda").to(torch.float8_e4m3fn)
    w, s, tables = prepare_nvfp4_weights(weight, scales, x.new_tensor(0.125))

    def run(stages, stage_k=64, mode="padding"):
        config = NvFp4WmmaConfig(
            group_tile_m=32,
            stage_k=stage_k,
            lds_mode=mode,
            k_unroll=unroll,
            left_in_registers=left_in_registers,
            lds_stages=stages,
        )
        out = x.new_empty((m, n))
        packed_wmma(x, w, s, tables[0], out, config)
        return out

    torch.testing.assert_close(run(2), run(1), atol=0, rtol=0)
    for stage_k in (32, 64, 128):
        expected = run(2, stage_k)
        for mode in ("baseline", "swizzle"):
            torch.testing.assert_close(run(2, stage_k, mode), expected, atol=0, rtol=0)


@pytest.mark.skipif(
    not Rdna3FlydslNvFp4LinearKernel.is_supported()[0],
    reason="requires gfx110x or gfx115x and FlyDSL",
)
@pytest.mark.parametrize(
    ("checkpoint_format", "use_a16", "dtype", "n", "k", "rows"),
    [
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            96,
            5120,
            207,
            id="rdna35-prefill-local-reduction",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            6144,
            6656,
            207,
            id="rdna35-prefill-register-tile",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            2304,
            8192,
            17,
            id="rdna3-grid-split",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            768,
            8448,
            24,
            id="rdna35-narrow-prefill",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            768,
            8192,
            40,
            id="rdna35-narrow-global-split",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            2560,
            2048,
            40,
            id="rdna35-three-fragment-tile",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            2560,
            2048,
            88,
            id="rdna35-six-fragment-tile",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            4096,
            14336,
            88,
            id="rdna35-deep-k-single-loads",
        ),
        pytest.param(
            "compressed-tensors",
            False,
            torch.bfloat16,
            5120,
            6144,
            4162,
            id="rdna35-wide-prefill-tail",
        ),
        pytest.param(
            "compressed-tensors",
            False,
            torch.bfloat16,
            512,
            8192,
            2048,
            id="rdna35-double-buffered-prefill",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            1536,
            24576,
            73,
            id="rdna3-five-fragment-tile",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            224,
            5248,
            3,
            id="rdna3-dot-partial-stage",
        ),
        pytest.param(
            "compressed-tensors",
            False,
            torch.bfloat16,
            70,
            160,
            3,
            id="compressed-tensors-w4a4",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            5120,
            2048,
            128,
            id="rdna3-packed-stage",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            576,
            7168,
            8192,
            id="rdna3-decoded-batched",
        ),
        pytest.param(
            "compressed-tensors", True, torch.float16, 96, 1280, 3, id="split-k-w4a16"
        ),
        pytest.param(
            "compressed-tensors", True, torch.bfloat16, 96, 5120, 1, id="dot-w4a16"
        ),
        pytest.param(
            "compressed-tensors", True, torch.bfloat16, 91, 4160, 1, id="dot-n-k-tail"
        ),
        pytest.param(
            "compressed-tensors", False, torch.bfloat16, 96, 5120, 1, id="dot-w4a4"
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            96,
            5120,
            19,
            id="dot-partial-fifth-row-tile-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            2048,
            8192,
            1,
            id="dot-wmma-crossover-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            False,
            torch.bfloat16,
            5120,
            2048,
            1,
            id="dot-wmma-crossover-w4a4",
        ),
        pytest.param(
            "compressed-tensors",
            False,
            torch.bfloat16,
            2048,
            8192,
            7,
            id="dot-partial-m-tile-w4a4",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            3840,
            12288,
            257,
            id="prefill-row-split-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            91,
            2192,
            513,
            id="narrow-prefill-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.float16,
            91,
            2192,
            513,
            id="narrow-prefill-fp16-tails",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            96,
            5120,
            6144,
            id="chunked-prefill-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            640,
            7168,
            2048,
            id="batched-prefill-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.float16,
            576,
            8192,
            8192,
            id="chunked-prefill-fp16-partial-last-chunk",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            96,
            5120,
            128,
            id="workgroup-split-k-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            848,
            7168,
            6,
            id="wmma-local-split-crossover-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            96,
            5120,
            512,
            id="lds-palette-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            576,
            7168,
            512,
            id="tall-lds-palette-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            576,
            7168,
            2048,
            id="decoded-chunked-matmul-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            576,
            7168,
            6144,
            id="decoded-batched-matmul-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            1600,
            9216,
            1024,
            id="paired-k16-weight-loads-w4a16",
        ),
        pytest.param(
            "compressed-tensors",
            True,
            torch.bfloat16,
            2048,
            8192,
            24,
            id="k32-swizzle-w4a16",
        ),
        pytest.param("quark", False, torch.bfloat16, 96, 1280, 3, id="quark-w4a4"),
    ],
)
def test_rdna_nvfp4_linear_replays_checkpoint_semantics(
    checkpoint_format, use_a16, dtype, n, k, rows, dist_init, monkeypatch
):
    """Exercise load-time preparation and changing inputs in separate HIP graphs."""
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4 import (  # noqa: E501
        CompressedTensorsW4A4Fp4,
    )
    from vllm.model_executor.layers.quantization.quark.schemes.quark_nvfp4 import (
        QuarkNVFP4,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", "1")
    set_random_seed(113)
    key = "nvfp4_w4a16" if use_a16 else "nvfp4_w4a4"
    weight = torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8)
    scales = (torch.randint(-10, 11, (n, k // 16), device="cuda").float() / 8).to(
        torch.float8_e4m3fn
    )

    def load(backend):
        config = VllmConfig(
            kernel_config=KernelConfig(linear_backend_per_quant={key: backend})
        )
        with set_current_vllm_config(config), torch.device("cuda"):
            layer = torch.nn.Module()
            scheme: QuarkNVFP4 | CompressedTensorsW4A4Fp4
            if checkpoint_format == "quark":
                scheme = QuarkNVFP4(kNvfp4Dynamic)
                scheme.create_weights(layer, [n], k, dtype, default_weight_loader)
                default_weight_loader(layer.weight, weight)
                default_weight_loader(layer.weight_scale_2, torch.tensor([0.125]))
                default_weight_loader(layer.input_scale_2, torch.tensor([1.0 / 3.0]))
            else:
                scheme = CompressedTensorsW4A4Fp4(use_a16=use_a16)
                scheme.create_weights(layer, [n], k, dtype, default_weight_loader)
                default_weight_loader(layer.weight_packed, weight)
                default_weight_loader(layer.weight_global_scale, torch.tensor([8.0]))
                if not use_a16:
                    default_weight_loader(layer.input_global_scale, torch.tensor([3.0]))
            default_weight_loader(layer.weight_scale, scales)
            scheme.process_weights_after_loading(layer)
        return scheme, layer

    scheme, layer = load("flydsl" if use_a16 else "auto")
    reference, original = load("emulation")
    assert isinstance(scheme.kernel, Rdna3FlydslNvFp4LinearKernel)
    assert isinstance(reference.kernel, EmulationNvFp4LinearKernel)
    bias = torch.randn(n, device="cuda", dtype=dtype) / 16
    activations = (
        torch.randn(k, rows, device="cuda", dtype=dtype).T / 8,
        torch.randn(rows + 8, k, device="cuda", dtype=dtype) / 8,
    )
    if use_a16 and rows < 16:
        # A one-row view can be contiguous with a different leading stride.
        padded_row = torch.randn(1, k + 16, device="cuda", dtype=dtype) / 8
        activations += (
            padded_row[:, :k],
            padded_row[:, 1 : k + 1],
            padded_row[:, 2 : k + 2],
            padded_row[:, 4 : k + 4],
        )
    empty = activations[0][:0]
    torch.testing.assert_close(
        scheme.apply_weights(layer, empty, bias), empty.new_empty((0, n))
    )

    def check_output(x, output):
        # Adding bias can round adjacent BF16 values in opposite directions.
        # Compare GEMMs before bias, then verify the bias addition exactly.
        expected = reference.apply_weights(original, x.contiguous(), None)
        actual = scheme.apply_weights(layer, x, None)
        torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.012)
        torch.testing.assert_close(output, actual + bias, atol=0, rtol=0)

    graphs = []
    for x in activations:
        check_output(x, scheme.apply_weights(layer, x, bias))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = scheme.apply_weights(layer, x, bias)
        graphs.append((graph, output))

    for _ in range(3):
        for x, (graph, output) in zip(activations, graphs, strict=True):
            x.mul_(-0.75)
            graph.replay()
            check_output(x, output)


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("invert_global_scales", [True, False])
@pytest.mark.parametrize("experts_per_chunk", [1, 2, 3, 8])
def test_dequantize_nvfp4_moe_weights_chunked_matches_full(
    experts_per_chunk: int, invert_global_scales: bool, monkeypatch
) -> None:
    """Chunked dequantization must equal the single-chunk dequantization exactly.

    5 experts cover one expert per chunk, a smaller last chunk (2, 3) and a
    chunk larger than the number of experts (8).
    """
    set_random_seed(0)
    device = torch.device(current_platform.device_type)
    num_experts, hidden, inter, group = 5, 64, 32, 16

    def packed(rows: int, cols: int) -> torch.Tensor:
        return torch.randint(
            0, 256, (num_experts, rows, cols // 2), dtype=torch.uint8, device=device
        )

    def block_scale(rows: int, cols: int) -> torch.Tensor:
        scale = torch.rand(num_experts, rows, cols // group, device=device) * 4 + 0.5
        return scale.to(torch.float8_e4m3fn)

    w13_packed, w13_scale = packed(2 * inter, hidden), block_scale(2 * inter, hidden)
    w2_packed, w2_scale = packed(hidden, inter), block_scale(hidden, inter)
    w13_global = torch.rand(num_experts, 2, device=device) + 0.5
    w2_global = torch.rand(num_experts, device=device) + 0.5

    args = (w13_packed, w13_scale, w13_global, w2_packed, w2_scale, w2_global)
    dtype = torch.float32
    # The default chunk budget holds all experts at once.
    ((_, expected_w13, expected_w2),) = (
        nvfp4_emulation_utils.dequantize_nvfp4_moe_weights(
            *args, dtype, invert_global_scales=invert_global_scales
        )
    )

    expert_bytes = dtype.itemsize * 2 * (w13_packed[0].numel() + w2_packed[0].numel())
    monkeypatch.setattr(
        nvfp4_emulation_utils,
        "_DEQUANT_CHUNK_BYTES",
        experts_per_chunk * expert_bytes,
    )
    chunks = list(
        nvfp4_emulation_utils.dequantize_nvfp4_moe_weights(
            *args, dtype, invert_global_scales=invert_global_scales
        )
    )

    expected_starts = list(range(0, num_experts, experts_per_chunk))
    assert [c[0].start for c in chunks] == expected_starts
    assert chunks[-1][0].stop == num_experts
    assert torch.equal(torch.cat([c[1] for c in chunks]), expected_w13)
    assert torch.equal(torch.cat([c[2] for c in chunks]), expected_w2)
