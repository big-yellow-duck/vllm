"""Run via python -m integration.smoke on an otherwise idle ROCm worker GPU."""

import argparse
import json
from contextlib import nullcontext

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import create_forward_context, override_forward_context

from integration import RDNAWorker
from integration.backend import gemm, sink_mm


def fp32(x, weight):
    return gemm(x, weight, epilogue="fp32")


def capped(x, weight):
    return gemm(x, weight, epilogue="fp32_softcap_30")


def dispatch_vllm(x, w):
    return torch.ops.vllm.rocm_unquantized_gemm(x, w, None)


def probe_case(worker, name, shape, run, mode):
    dispatch = worker._rdna_dispatch[name]
    m, n, k, stride = shape
    x = torch.randn(m, k, device=worker.device, dtype=torch.bfloat16)
    w = x.new_full((n, stride), float("nan"))[:, :k].normal_()

    def context():
        if name != "vllm":
            return nullcontext()
        return override_forward_context(create_forward_context({}, worker.vllm_config))

    ref = dispatch.fallback(x, w, None)
    stream = torch.cuda.Stream(device=worker.device)
    stream.wait_stream(torch.cuda.current_stream())

    if mode == "eager":
        original, cfg = dispatch.eager[shape]
        reached = []

        def audit(x, w, c):
            reached.append(True)
            if hasattr(original, "_rdna_checked"):
                return original._rdna_checked(x, w, c, shape)
            return original(x, w, c)

        dispatch.eager[shape] = audit, cfg
    try:
        with torch.cuda.stream(stream), context():
            y = run(x, w)
            if mode == "eager":
                # A graph prewarm may have returned a result when it used
                # exactly the same plan. A second eager call must enter it.
                reached.clear()
                y = run(x, w)
                assert reached, (name, shape, "selected eager route fell back")
    finally:
        if mode == "eager":
            dispatch.eager[shape] = original, cfg
    torch.cuda.current_stream().wait_stream(stream)
    if mode == "graph":
        assert shape in dispatch.ready, (name, shape, "no prewarm")
        g = torch.cuda.CUDAGraph()
        with context(), torch.cuda.graph(g, stream=stream):
            y = run(x, w)
        assert shape in dispatch.captured, (name, shape, "no capture")
        x.normal_()
        y.fill_(float("nan"))
        g.replay()
        ref = dispatch.fallback(x, w, None)

    dtype = torch.float32 if name in ("logits", "capped") else x.dtype
    assert y.shape == (m, n) and y.is_contiguous() and y.dtype == dtype
    max_err = 0
    for j in range(0, m, 64):
        a = ref[j : j + 64].float()
        b = y[j : j + 64].float()
        err = float((a - b).norm() / a.norm())
        assert err < (2e-5 if name in ("logits", "capped") else 0.006), (
            name,
            mode,
            shape,
            err,
        )
        max_err = max(max_err, err)
    print(
        json.dumps(
            {"name": name, "mode": mode, "shape": shape, "max_relative_l2": max_err}
        )
    )


@torch.inference_mode()
def main(options):
    torch.manual_seed(4756)
    worker = RDNAWorker()
    worker.device = torch.device("cuda", torch.cuda.current_device())
    worker.vllm_config = VllmConfig()
    with set_current_vllm_config(worker.vllm_config):
        worker.init_worker_extension()
        state = worker.rdna_dispatch_state()
        if not state:
            raise RuntimeError(
                "No routes installed. Check the architecture and registration warnings."
            )
        print(json.dumps(state))
        try:
            for name, dispatch in worker._rdna_dispatch.items():
                if name in ("gdn_pair", "qsa_pair", "hc_up_mix", "shared_mlp"):
                    continue  # These use dedicated module-level smoke tests.
                run = {
                    "vllm": dispatch_vllm,
                    "functional": gemm,
                    "mm": sink_mm,
                    "logits": fp32,
                    "capped": capped,
                }[name]
                if options.compile:
                    run = torch.compile(
                        run, dynamic=True, fullgraph=True, backend="aot_eager"
                    )
                for mode, table in [
                    ("graph", dispatch.graph),
                    ("eager", dispatch.eager),
                ]:
                    shapes = sorted(table, key=lambda s: (s[0] > 8, s[1] * s[2], s[0]))
                    for shape in shapes[: options.limit]:
                        probe_case(worker, name, shape, run, mode)
            print(json.dumps(worker.rdna_dispatch_state()))
        finally:
            worker.destroy_worker_extension()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=3, help="Maximum cases per source and mode"
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Run with torch.compile(backend='aot_eager')",
    )
    options = parser.parse_args()
    if options.limit < 1:
        parser.error("--limit must be positive")
    main(options)
