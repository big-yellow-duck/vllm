"""Check the optional two-output projection after registration, compilation and capture."""

import argparse, ctypes, json
from pathlib import Path
from unittest.mock import patch
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import create_forward_context, override_forward_context
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    QKVParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from integration import gdn, RDNAWorker
from integration.backend import try_pair


def layer(w, tp, cls):
    # A real parallel layer and its normal unquantized method, without
    # allocating a process group or a full checkpoint on the smoke machine.
    instance = cls.__new__(cls)
    torch.nn.Module.__init__(instance)
    instance.weight = torch.nn.Parameter(w, requires_grad=False)
    instance.quant_method = UnquantizedLinearMethod()
    instance.tp_size = tp
    instance.bias = None
    instance.skip_bias_add = instance.gather_output = False
    instance.return_bias = True
    return instance


def graph(run, x, ctx, stream):
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), override_forward_context(ctx):
        run(x)
        run(x)
    torch.cuda.current_stream().wait_stream(stream)
    g = torch.cuda.CUDAGraph()
    with override_forward_context(ctx), torch.cuda.graph(g, stream=stream):
        out = run(x)
    return g, out


def profile(shape, graphs):
    roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    evict = torch.randn(32 << 20, device="cuda")
    for i in range(5):
        for method, g in graphs.items():
            evict.sum()
            torch.cuda.synchronize()
            roctx.roctxProfilerResume(0)
            roctx.roctxRangePushA(
                ("_".join([method, *map(str, shape), str(i)])).encode()
            )
            try:
                g.replay()
                torch.cuda.synchronize()
            finally:
                roctx.roctxRangePop()
                roctx.roctxProfilerPause(0)


def case(worker, shape, options):
    m, n, aux, k, s, b = shape
    x = torch.randn(m, k, dtype=torch.bfloat16, device=worker.device)
    w = x.new_full((n, s), float("nan"))[:, :k].normal_()
    v = x.new_full((aux, b), float("nan"))[:, :k].normal_()
    if options.family == "qsa":
        q, ba = layer(w, 9216 // n, QKVParallelLinear), layer(v, 1, ReplicatedLinear)
    else:
        q, ba = (layer(t, 12288 // n, MergedColumnParallelLinear) for t in (w, v))
    stream = torch.cuda.Stream(device=worker.device)
    ctx = create_forward_context({}, worker.vllm_config)
    dispatch = worker._rdna_dispatch[options.family + "_pair"]

    def paired(x):
        return try_pair(x, q, ba, family=options.family)

    def stock(x):
        return rocm_unquantized_gemm_impl(x, w, None), rocm_unquantized_gemm_impl(
            x, v, None
        )

    assert gdn._plain(q, type(q)) and gdn._plain(ba, type(ba))
    hook = ba.register_forward_hook(lambda mod, args, out: out)
    assert paired(x) is None
    hook.remove()
    ba.gather_output = True
    assert paired(x) is None
    ba.gather_output = False
    ba.bias = x.new_zeros(aux)
    assert paired(x) is None
    ba.bias = None
    assert paired(x.float()) is None
    assert paired(x.unsqueeze(0)) is None
    if options.compile:
        paired = torch.compile(
            paired, dynamic=True, fullgraph=True, backend="aot_eager"
        )
    # First graph warms both single-call alternatives inside the vLLM context.
    pri, _ = graph(lambda x: gdn.independent(x, w, v), x, ctx, stream)
    base, _ = graph(stock, x, ctx, stream)
    g, out = graph(paired, x, ctx, stream)
    assert (
        shape in dispatch.ready
        and shape in dispatch.captured
        and shape not in dispatch.cold_misses
    )
    errors = []
    for _ in range(2):
        x.normal_()
        v.normal_()
        w.normal_()
        for t in out:
            t.fill_(float("nan"))
        g.replay()
        for actual, expected in zip(out, stock(x), strict=True):
            assert (
                actual.is_contiguous()
                and actual.shape == expected.shape
                and actual.dtype == torch.bfloat16
            )
            gap = float(
                (actual.float() - expected.float()).norm() / expected.float().norm()
            )
            assert gap < 0.006, (shape, gap)
            errors.append(gap)
    # An invalid pointer alignment must take the ordinary path, even if hot.
    bad = x.new_empty((m * k + 1,))[1:].view_as(x).copy_(x)
    with patch.object(
        type(dispatch.graph[shape]),
        "checked",
        side_effect=AssertionError("invalid alignment"),
    ):
        shifted = try_pair(bad, q, ba, family=options.family)
        for actual, expected in zip(shifted, stock(bad), strict=True):
            assert (
                float(
                    (actual.float() - expected.float()).norm() / expected.float().norm()
                )
                < 0.006
            )
    if options.profile:
        profile(shape, {"stock": base, "single": pri, "paired": g})
    print(
        json.dumps(dict(shape=shape, max_rel_l2=max(errors), profile=options.profile))
    )


@torch.inference_mode()
def main(options):
    worker = RDNAWorker()
    worker.device = torch.device("cuda", torch.cuda.current_device())
    arch = torch.cuda.get_device_properties(worker.device).gcnArchName.partition(":")[0]
    worker.vllm_config = VllmConfig()
    torch.manual_seed(887911)
    with set_current_vllm_config(worker.vllm_config):
        if options.trial:
            data = json.loads(options.trial.read_text())
            probe = {
                tuple(map(int, k.split("/")[1:])): v
                for k, v in data.items()
                if k.startswith(arch + "/")
            }
            assert len(probe) == len(data)
            with patch.object(
                gdn,
                "specs",
                side_effect=lambda arch, family: (
                    probe if options.family == family else {}
                ),
            ):
                worker.init_worker_extension()
        else:
            worker.init_worker_extension()
        try:
            d = worker._rdna_dispatch.get(options.family + "_pair")
            if d is None:
                if options.trial or gdn.specs(arch, options.family):
                    raise RuntimeError("Pair table was not installed")
                print("No active pair on", arch)
                return
            # Each closed-over module is a distinct callable. Avoid accumulating
            # guards across an entire table of different weight shapes.
            for shape in sorted(d.graph):
                if options.compile:
                    torch.compiler.reset()
                case(worker, shape, options)
            assert d.captured == d.ready == set(d.graph)
            print("Verified", len(d.graph), arch, "graph pairs")
        finally:
            worker.destroy_worker_extension()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compile", action="store_true")
    p.add_argument(
        "--profile",
        action="store_true",
        help="Emit selected ROCTx regions with stock, independent and paired replays",
    )
    p.add_argument(
        "--trial", type=Path, help="Use this test-only pair table for one process"
    )
    p.add_argument("--family", choices=["gdn", "qsa"], default="gdn")
    main(p.parse_args())
