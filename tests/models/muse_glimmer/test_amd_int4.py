# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the shared fractional_q4 loader through the ROCm linear method."""

import pytest
import torch
from transformers import PreTrainedConfig

from tests.config_utils import create_test_model_config
from tests.kernels.quantization.fractional_q4.utils import requires_packed
from vllm.platforms import current_platform

if not current_platform.is_rocm() or not torch.cuda.is_available():
    pytest.skip("requires ROCm", allow_module_level=True)

from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.distributed.weight_transfer.base import ParamMeta
from vllm.model_executor.kernels.linear.fractional_q4.amd.types import Layout
from vllm.model_executor.layers.linear import QKVParallelLinear, ReplicatedLinear
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.model_loader.reload import load_planned, plan_loads
from vllm.model_executor.model_loader.reload.direct import (
    begin_direct_reload,
    finish_direct_reload,
    record_checkpoint_layout,
    track_loaded_params,
)
from vllm.model_executor.models.utils import AutoWeightsLoader


def _config(**kwargs):
    return get_quantization_config("fractional_q4").from_config(kwargs)


def _linear(config, k, n=40):
    return ReplicatedLinear(
        k,
        n,
        bias=True,
        params_dtype=torch.bfloat16,
        quant_config=config,
        disable_tp=True,
        return_bias=False,
    )


@pytest.mark.parametrize(
    "bits,draft,expected",
    [(None, False, 8), (None, True, 16), (8, True, 8), (16, False, 16)],
)
@pytest.mark.parametrize("k", [512, 4096])
def test_fractional_q4_linear(bits, draft, expected, k):
    config = _config(activation_bits=bits)
    arch = "DFlash2Qwen3ForCausalLM" if draft else "MuseGlimmerForCausalLM"
    config.maybe_update_config("test", PreTrainedConfig(architectures=[arch]))
    with torch.device("cuda"):
        layer = _linear(config, k)
    gen = torch.Generator().manual_seed(17)
    x = torch.randn(3, 2, k * 2, generator=gen).bfloat16()[..., ::2]
    x[0, 0].zero_()
    x[1, 0, 0] = 100
    for _ in range(2):
        packed = torch.randint(256, (40, k // 2), dtype=torch.uint8, generator=gen)
        scale = (torch.rand(40, k // 256, generator=gen) / 32).half()
        offset = (-torch.rand(40, k // 256, generator=gen) * 15).half()
        bias = torch.randn(40, generator=gen).bfloat16()
        for param, tensor in (
            (layer.weight_packed, packed),
            (layer.weight_scale, scale),
            (layer.weight_offset, offset),
            (layer.bias, bias),
        ):
            param.weight_loader(param, tensor)
        layer.quant_method.process_weights_after_loading(layer)
        q = torch.stack((packed % 16, packed // 16), -1).flatten(1)
        w = (
            q + offset.double().repeat_interleave(256, 1)
        ) * scale.double().repeat_interleave(256, 1)
        a = x.double()
        if expected == 8:
            peak = (
                (a.abs().amax(-1, keepdim=True) / 127).clamp_min(2**-24).half().double()
            )
            a = (a / peak).round().clamp(-127, 127) * peak
        else:
            w = w.float().bfloat16().double()
        ref = (a @ w.T).bfloat16() + bias
        actual = layer(x.cuda())
        # Compare after the BF16 bias add. A dot near a rounding boundary
        # can differ by one BF16 ULP before cancellation with the bias.
        torch.testing.assert_close(actual.cpu(), ref, rtol=2**-7, atol=2**-10)
        torch.testing.assert_close(layer(x[0, :0].cuda()).cpu(), ref[0, :0])


@pytest.mark.parametrize("n", [40, pytest.param(4096, marks=requires_packed)])
@pytest.mark.parametrize("k,m", [(4096, 1), (6656, 16), (19968, 128), (6656, 513)])
def test_fractional_q4_kernel_and_fallback(k, m, n):
    """Exact integer fixture for the packed and reference paths, including tails."""
    with torch.device("cuda"):
        layer = _linear(_config(), k, n)
        x = torch.zeros((m, k), dtype=torch.bfloat16)
        x[:, 0] = 127
        x[:, -1] = -3
        layer.weight_packed.fill_(0xA2)
        layer.weight_scale.fill_(0.5)
        layer.weight_offset.fill_(-1.5)
        layer.bias.zero_()
    layer.quant_method.process_weights_after_loading(layer)
    assert (layer.quant_method.binding.layout is Layout.CHECKPOINT) == (n == 40)
    actual = layer(x)
    # Low nibble of the first byte, high nibble of the last byte.
    expected = (127 * (2 - 1.5) - 3 * (10 - 1.5)) * 0.5
    torch.testing.assert_close(
        actual, torch.full_like(actual, expected), rtol=0, atol=0
    )


def test_fractional_q4_fused_qkv():
    layer = QKVParallelLinear(
        512,
        64,
        4,
        1,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=_config(),
        disable_tp=True,
        return_bias=False,
    ).cuda()
    for code, (shard, n) in enumerate(zip("qkv", (256, 64, 64), strict=True), 1):
        for param, cols, value in (
            (layer.weight_packed, 256, code * 17),
            (layer.weight_scale, 2, 0.5),
            (layer.weight_offset, 2, -0.5),
        ):
            param.weight_loader(param, param.new_full((n, cols), value), shard)
    layer.quant_method.process_weights_after_loading(layer)
    x = layer.weight_scale.new_zeros((1, 512), dtype=torch.bfloat16)
    x[0, 0] = 127
    q, k, v = layer(x).split([256, 64, 64], dim=-1)
    for code, out in enumerate((q, k, v), 1):
        expected = torch.full_like(out, 127 * 0.5 * (code - 0.5))
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_fractional_q4_draft_conv_stays_unquantized(dist_init):
    layer = ReplicatedLinear(
        512,
        32,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=_config(activation_bits=16),
        prefix="layers.0.attention_conv.kernel_projection",
        disable_tp=True,
    ).cuda()
    layer.weight.fill_(0.5)
    x = layer.weight.new_zeros((1, 512))
    x[0, 0] = 127
    x[0, 1] = 0.375
    actual, _ = layer(x)
    expected = torch.full_like(actual, (127.0 + 0.375) * 0.5)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "prefix",
    [
        "layers.0.down_proj",
        "vision_encoder.transformer.0.mlp.c_proj",
        "layers.0.attention_conv.kernel_projection",
    ],
)
def test_unsupported_activation_override(prefix):
    config = _config()
    config.online_quantization_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={prefix: QuantSpec(activation="fp8_per_token")})
    )
    with pytest.raises(ValueError, match="only supports activation=null"):
        ReplicatedLinear(512, 32, quant_config=config, prefix=prefix, disable_tp=True)


def test_fractional_q4_meta_weights():
    """Encoder-only models construct the text tower on the meta device."""
    with torch.device("meta"):
        layer = _linear(_config(), 2048, 32)
    assert all(p.is_meta for p in layer.parameters())
    assert layer.weight_packed.shape == (32, 1024)
    assert layer.weight_scale.shape == layer.weight_offset.shape == (32, 8)


@pytest.mark.parametrize("targeted", [False, True])
@pytest.mark.parametrize(
    "spec", [QuantSpec(hadamard_size=32), QuantSpec(activation=None, hadamard_size=32)]
)
def test_unsupported_rotation(targeted, spec):
    prefix = "layers.0.down_proj"
    config = _config()
    args = (
        QuantizationConfigArgs(targets={prefix: spec})
        if targeted
        else QuantizationConfigArgs(linear=spec)
    )
    config.online_quantization_config = OnlineQuantizationConfig(args)
    with pytest.raises(ValueError, match="hadamard_size=32"):
        ReplicatedLinear(2048, 32, quant_config=config, prefix=prefix, disable_tp=True)


@requires_packed
@pytest.mark.parametrize("bits", [8, 16])
def test_fractional_q4_graph_reload(bits):
    """Replay the original graph after a tracked, planned direct reload."""

    class Model(torch.nn.Module):
        def load_weights(self, weights):
            return AutoWeightsLoader(self).load_weights(weights)

    config = _config()
    if bits == 16:
        # Explicit null preserves BF16 activations even on a target layer.
        config.online_quantization_config = OnlineQuantizationConfig(
            QuantizationConfigArgs(linear=QuantSpec(activation=None))
        )
    model = Model()
    with torch.device("cuda"):
        model.proj = layer = _linear(config, 4096, 6656)
        x = torch.zeros((1, 4096), dtype=torch.bfloat16)
    model_config = create_test_model_config(dtype=x.dtype)

    def checkpoint(code, scale, offset):
        return {
            "proj.bias": torch.zeros_like(layer.bias),
            "proj.weight_packed": torch.full_like(layer.weight_packed, code),
            "proj.weight_scale": torch.full_like(layer.weight_scale, scale),
            "proj.weight_offset": torch.full_like(layer.weight_offset, offset),
        }

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        track_loaded_params(model)
        model.load_weights(checkpoint(0xA2, 0.5, -2).items())
        record_checkpoint_layout(model)
        layer.quant_method.process_weights_after_loading(layer)
        assert layer.quant_method.binding.layout is not Layout.CHECKPOINT
        layer(x)
        addresses = [p.data_ptr() for p in layer.parameters()]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = layer(x)
        # The peak has zero weight. Only W4A16 preserves the fraction.
        x[0, 0] = 127
        x[0, 1] = 0.375
        x[0, -1] = -3
        total = -3 if bits == 8 else -2.625
        graph.replay()
        torch.testing.assert_close(
            out, torch.full_like(out, total * (10 - 2) * 0.5), rtol=0, atol=0
        )

        begin_direct_reload(model)
        new = checkpoint(0xD3, 0.25, -3)
        metadata = [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in new.items()]
        load_planned(model, plan_loads(model, metadata), new.items())
        finish_direct_reload(model, model_config, x.device)
        assert addresses == [p.data_ptr() for p in layer.parameters()]
        graph.replay()
        torch.testing.assert_close(
            out, torch.full_like(out, total * (13 - 3) * 0.25), rtol=0, atol=0
        )

        # The sender omits preserved weights. They are already in runtime layout.
        model_config.sleep_preserve_parameter_names = ["proj.*"]
        begin_direct_reload(model)
        finish_direct_reload(model, model_config, x.device)
        assert addresses == [p.data_ptr() for p in layer.parameters()]
        graph.replay()
        torch.testing.assert_close(
            out, torch.full_like(out, total * (13 - 3) * 0.25), rtol=0, atol=0
        )
    torch.cuda.current_stream().wait_stream(stream)
