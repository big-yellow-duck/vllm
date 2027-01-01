"""Check actual vLLM layer guards, FakeTensor, HIP graph replay and counters."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import create_forward_context
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as native
from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
from . import RDNAWorker, shared
from .gdn_smoke import layer, graph, profile
from integration.backend import try_shared_mlp


def mlp(w, g, d):
    tp = 1024 // w.size(0)
    mod = Qwen3MoeMLP.__new__(Qwen3MoeMLP)
    torch.nn.Module.__init__(mod)
    mod.gate_up_proj = layer(w, tp, MergedColumnParallelLinear)
    mod.expert_gate = layer(g, 1, ReplicatedLinear)
    mod.down_proj = layer(d, tp, RowParallelLinear)
    mod.down_proj.reduce_results = False
    mod.down_proj.input_is_parallel = True
    mod.act_fn = SiluAndMul()
    mod.act_fn._rdna_shared_candidate = shared.activation_enabled(mod.act_fn)
    assert mod.act_fn._rdna_shared_candidate
    return mod


def case(worker, dispatch, shape, args):
    m, n, k, pitch = shape
    width = n // 2
    x = torch.randn((m, k), device=worker.device, dtype=torch.bfloat16)
    w = x.new_full((n, pitch), float("nan"))[:, :k].normal_(std=k**-0.5)
    g = x.new_full((1, pitch), float("nan"))[:, :k].normal_(std=k**-0.5)
    d = x.new_empty((k, width)).normal_(std=width**-0.5)
    mod = mlp(w, g, d)

    def stock(a):
        raw = native(a, w, None)
        h = mod.act_fn(raw)
        y = native(h, d, None)
        return torch.sigmoid(native(a, g, None)) * y

    def selected(a):
        return try_shared_mlp(mod, a)

    def prior(a):
        return shared.independent(a, w, g, d, mod.act_fn._forward_method)

    assert shared.eligible(mod, x)
    ordered = isinstance(
        dispatch.graph[shape][0], (shared.OrderedPlan, shared.Gate4Plan)
    )
    print("Activation mode", dispatch.activation_mode, flush=True)
    assert (dispatch.activation_mode in ("native", "compiled")) == args.native, (
        dispatch.activation_mode
    )
    for sub in (mod.act_fn, mod.expert_gate, mod.down_proj, mod.gate_up_proj):
        handle = sub.register_forward_hook(lambda mod, inputs, output: output)
        assert selected(x) is None
        handle.remove()
    mod.down_proj.reduce_results = True
    assert selected(x) is None
    mod.down_proj.reduce_results = False
    mod.expert_gate.return_bias = False
    assert selected(x) is None
    mod.expert_gate.return_bias = True
    assert selected(x.float()) is None
    assert torch.equal(selected(x), prior(x))
    ctx = create_forward_context({}, worker.vllm_config)
    stream = torch.cuda.Stream(device=worker.device)
    if args.compile:
        torch.compiler.reset()
        selected = torch.compile(
            selected, dynamic=True, fullgraph=True, backend="aot_eager"
        )
    control, ref = graph(stock, x, ctx, stream)
    separate, _ = graph(prior, x, ctx, stream)
    fused, out = graph(selected, x, ctx, stream)
    assert shape in dispatch.ready and shape in dispatch.captured
    assert out.shape == (m, k) and out.dtype == torch.bfloat16 and out.is_contiguous()
    errors = []
    for _ in range(3):
        x.normal_()
        w.normal_(std=k**-0.5)
        g.normal_(std=k**-0.5)
        d.normal_(std=width**-0.5)
        ref.fill_(float("nan"))
        out.fill_(float("nan"))
        control.replay()
        fused.replay()
        delta = float(
            (ref.float() - out.float()).norm() / ref.float().norm().clamp_min(1e-20)
        )
        assert delta < 0.008, (shape, delta)
        if ordered:
            assert torch.equal(ref.view(torch.int16), out.view(torch.int16)), (
                shape,
                delta,
            )
        errors.append(delta)
    if args.profile:
        profile(shape, dict(stock=control, independent=separate, worker=fused))
    print(
        json.dumps(dict(shape=shape, max_rel_l2=max(errors), checks=len(errors))),
        flush=True,
    )


def run(args):
    worker = RDNAWorker()
    worker.vllm_config = VllmConfig()
    worker.vllm_config.compilation_config.custom_ops = [
        "none" if args.native else "all"
    ]
    worker.device = torch.device("cuda", 0)
    arch = torch.cuda.get_device_properties(worker.device).gcnArchName.partition(":")[0]
    options = nullcontext()
    if args.trial:
        sample = shared.parse(arch, json.loads(args.trial.read_bytes()))
        options = patch.object(shared, "specs", return_value=sample)
    torch.manual_seed(984301)
    with (
        torch.inference_mode(),
        set_current_vllm_config(worker.vllm_config),
        torch.cuda.stream(torch.cuda.Stream()),
        options,
    ):
        worker.init_worker_extension()
        try:
            dispatch = worker._rdna_dispatch.get(shared.NAME)
            if dispatch is None:
                if args.trial or shared.specs(arch):
                    raise RuntimeError("Missing shared expert dispatcher")
                print("No shared expert routes", arch)
                return
            for shape in sorted(dispatch.graph):
                case(worker, dispatch, shape, args)
            assert (
                dispatch.ready == dispatch.captured == set(dispatch.graph)
                and not dispatch.cold_misses
            )
            print("Verified", arch, len(dispatch.graph), "graph shared expert routes")
        finally:
            worker.destroy_worker_extension()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--native", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--trial", type=Path)
    run(p.parse_args())
