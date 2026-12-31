"""Validate every registered HC dispatch against its original call and HIP replay."""

import argparse, ctypes, json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import create_forward_context
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.models.qwen4_exp.amd.ops.hc import hc_gate_mix, hc_silu

from . import RDNAWorker, hc
from .gdn_smoke import layer, graph
from integration.backend import try_hc


def profile(mode, m, pitch, tasks):
    roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    evict = torch.ones(64 << 20, device="cuda")
    for step in range(5):
        for label, task in zip(("stock", "independent", "worker"), tasks, strict=True):
            evict.sum()
            torch.cuda.synchronize()
            roctx.roctxProfilerResume(0)
            roctx.roctxRangePushA(f"h{mode}_{m}_{pitch}_{label}_{step}".encode())
            try:
                task()
                torch.cuda.synchronize()
            finally:
                roctx.roctxRangePop()
                roctx.roctxProfilerPause(0)


def case(worker, dispatch, shape, args):
    m, n, k, pitch = shape
    native = dispatch.arch == "gfx1151" and m in (1, 2, 4)
    x = torch.empty((m, 8192), device=worker.device, dtype=torch.bfloat16).normal_()
    b = x.new_empty((n, k)).normal_(std=0.125)
    a = x.new_full((m, pitch), float("nan"))[:, :k].normal_(std=4.0)
    up = layer(b, 1, ReplicatedLinear)
    up.return_bias = False

    def stock(a):
        if native:
            from vllm.models.qwen4_exp.amd.ops.rdna import hc_silu_up_mix

            return hc_silu_up_mix(x, a, b)
        return hc_gate_mix(x, rocm_unquantized_gemm_impl(hc_silu(a, 4), b), 4)

    def prior(a):
        return hc.independent(a, b, x, native)

    def selected(a):
        return try_hc(x, a, up, 4, native)

    assert hc.eligible(up)
    hook = up.register_forward_hook(lambda mod, inputs, out: out)
    assert selected(a) is None
    hook.remove()
    up.return_bias = True
    assert selected(a) is None
    up.return_bias = False
    assert selected(a.float()) is None
    assert try_hc(x, a, up, 2, native) is None
    errors = []

    def compare(y):
        assert y.shape == (m, 2048) and y.dtype == x.dtype and y.is_contiguous()
        ref = stock(a).float()
        delta = float((ref - y.float()).norm() / ref.norm().clamp_min(1e-20))
        assert delta < 0.006, (shape, delta)
        errors.append(delta)

    if shape in dispatch.eager:
        compare(selected(a))
        x.normal_()
        compare(selected(a))
        if args.profile:
            profile(
                "eager",
                m,
                pitch,
                [lambda: stock(a), lambda: prior(a), lambda: selected(a)],
            )
    if shape in dispatch.graph:
        ctx = create_forward_context({}, worker.vllm_config)
        stream = torch.cuda.Stream(device=worker.device)
        if args.compile:
            torch.compiler.reset()
            selected = torch.compile(
                selected, dynamic=True, fullgraph=True, backend="aot_eager"
            )
        control, _ = graph(stock, a, ctx, stream)
        separate, _ = graph(prior, a, ctx, stream)
        fused, out = graph(selected, a, ctx, stream)
        assert (
            shape in dispatch.ready
            and shape in dispatch.captured
            and shape not in dispatch.cold_misses
        )
        for _ in range(3):
            a.normal_(std=4.0)
            b.normal_(std=0.125)
            x.normal_()
            out.fill_(float("nan"))
            fused.replay()
            compare(out)
        if args.profile:
            profile("graph", m, pitch, [control.replay, separate.replay, fused.replay])
    print(
        json.dumps(dict(shape=shape, max_rel_l2=max(errors), checks=len(errors))),
        flush=True,
    )


def run(args):
    worker = RDNAWorker()
    worker.vllm_config = VllmConfig()
    worker.device = torch.device("cuda", 0)
    arch = torch.cuda.get_device_properties(worker.device).gcnArchName.partition(":")[0]
    options = nullcontext()
    if args.trial:
        trial = json.loads(args.trial.read_bytes())
        assert all(k.startswith(arch + "/") for k in trial)
        sample = {tuple(map(int, k.split("/")[1:])): v for k, v in trial.items()}
        options = patch.object(hc, "specs", side_effect=lambda *a, **kw: sample)
    with (
        torch.inference_mode(),
        set_current_vllm_config(worker.vllm_config),
        torch.cuda.stream(torch.cuda.Stream()),
        options,
    ):
        worker.init_worker_extension()
        try:
            dispatch = worker._rdna_dispatch.get(hc.NAME)
            if dispatch is None:
                if args.trial or hc.specs(arch) or hc.specs(arch, True):
                    raise RuntimeError("Missing HC dispatcher")
                print("No selected HC routes", arch)
                return
            for shape in sorted(set(dispatch.graph) | set(dispatch.eager)):
                case(worker, dispatch, shape, args)
            assert (
                dispatch.ready == dispatch.captured == set(dispatch.graph)
                and not dispatch.cold_misses
            )
            print(
                "Verified",
                arch,
                len(dispatch.graph),
                "graph and",
                len(dispatch.eager),
                "eager HC routes",
            )
        finally:
            worker.destroy_worker_extension()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--trial", type=Path)
    ap.add_argument("--profile", action="store_true")
    run(ap.parse_args())
