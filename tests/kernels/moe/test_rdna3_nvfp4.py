# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.kernels.rdna3_nvfp4 import rdna3_nvfp4_support
from vllm.model_executor.layers.fused_moe.config import nvfp4_w4a16_moe_quant_config
from vllm.model_executor.layers.fused_moe.expert_map_manager import determine_expert_map
from vllm.model_executor.layers.fused_moe.experts.rdna3_nvfp4.experts import (
    Rdna3FlydslNvFp4Experts,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import select_nvfp4_moe_backend
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Static


@pytest.mark.skipif(not rdna3_nvfp4_support()[0], reason="Requires RDNA3 FlyDSL")
@pytest.mark.parametrize("tokens", [1, 128])
def test_expert_shards_sum_to_full_output(tokens):
    torch.manual_seed(42)
    with torch.device("cuda"):
        x = torch.randn(tokens, 256, dtype=torch.bfloat16)
        ids = torch.tensor([[0, 2], [1, 2], [3, 1], [-1, 4]], dtype=torch.int32)
        ids = ids.repeat((tokens + 3) // 4, 1)[:tokens]
        weights = torch.rand(tokens, 2)
        w1 = torch.randint(256, (4, 512, 128), dtype=torch.uint8)
        w2 = torch.randint(256, (4, 256, 128), dtype=torch.uint8)

        def run(shard, expert_map):
            e = w1[shard].size(0)
            config = make_dummy_moe_config(4, e, 2, 256, 256)
            if expert_map is not None:
                config.moe_parallel_config = replace(
                    config.moe_parallel_config,
                    dp_size=2,
                    ep_size=2,
                    use_ep=True,
                    dp_rank=shard.start,
                    ep_rank=shard.start,
                )
            config.moe_backend = "flydsl"
            _, backend = select_nvfp4_moe_backend(config, kNvfp4Static, None)
            assert backend is Rdna3FlydslNvFp4Experts
            alpha = torch.full((e,), 0.01)
            scales = torch.ones(e, 512, 16, dtype=torch.float8_e4m3fn)
            quant = nvfp4_w4a16_moe_quant_config(
                alpha, alpha, scales, scales[:, :256].contiguous()
            )
            experts = Rdna3FlydslNvFp4Experts(config, quant)
            shapes = experts.workspace_shapes(
                tokens, 512, 256, 2, 4, e, None, config.activation
            )
            a, b, out = [torch.empty(s, dtype=x.dtype) for s in shapes]
            experts.apply(
                out,
                x,
                w1[shard].contiguous(),
                w2[shard].contiguous(),
                weights,
                ids,
                config.activation,
                4,
                expert_map,
                None,
                None,
                a,
                b,
                None,
                False,
            )
            return out

        expected = run(slice(None), None)
        partials = []
        for rank in range(2):
            _, mapping, _ = determine_expert_map(2, rank, 4, "round_robin")
            partials.append(run(slice(rank, None, 2), mapping))
        assert torch.count_nonzero(partials[1][0]) == 0
        torch.testing.assert_close(sum(partials), expected, atol=1e-3, rtol=0.02)
