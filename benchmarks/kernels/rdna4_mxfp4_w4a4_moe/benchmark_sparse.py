# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare dot2 and WMMA on the same short batches and routing distributions."""

import argparse
import ctypes
import json
import os
import random
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import median

import torch
from benchmark import (
    ROOT,
    candidate,
    capture,
    fold_references,
    inputs,
    run_layer,
    time_graph,
)
from profile_moe import marker, profile_forward
from tune import CASES, expert_blocks, get_layers, recommendation


def ensure_decode_op():
    if hasattr(torch.ops._rocm_C, "moe_mxfp4_decode_rdna4"):
        return
    # The pinned nightly can predate the decode op. Build just the pinned HIP
    # translation unit and its existing registration in the benchmark cache.
    from torch.utils.cpp_extension import load

    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    directory = cache / "rdna4_sparse"
    directory.mkdir(exist_ok=True, parents=True)
    original = ROOT / "csrc/rocm/moe_mxfp4_decode_rdna4.cu"
    source = directory / original.name
    source.write_text(
        original.read_text()
        + """
#include <torch/library.h>
TORCH_LIBRARY_FRAGMENT(_rocm_C, m) {
  m.def("moe_mxfp4_decode_rdna4(Tensor! out, Tensor x, Tensor topk_ids, "
        "Tensor topk_weights, Tensor? expert_map, Tensor! workspace, "
        "Tensor w13, Tensor w13_scale, Tensor w2, Tensor w2_scale) -> ()");
  m.impl("moe_mxfp4_decode_rdna4", torch::kCUDA, &moe_mxfp4_decode_rdna4);
}
"""
    )
    os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx1201")
    load(
        name="rdna4_sparse_bench",
        sources=[str(source)],
        build_directory=str(directory),
        extra_cuda_cflags=["-O3", "-std=c++20"],
        with_cuda=True,
        is_python_module=False,
    )


def decode(x, w13, s13, w2, s2, weights, ids, out, workspace, *_):
    torch.ops._rocm_C.moe_mxfp4_decode_rdna4(
        out, x, ids, weights, None, workspace, w13, s13, w2, s2
    )


def measure(case, rows, layers, refs, gen, args, roctx):
    experts, hidden, intermediate, top_k = case.shape
    x, weights, ids = inputs(rows, hidden, experts, top_k, gen, case.routing)
    outputs = [torch.empty_like(x) for _ in layers]
    config = recommendation(rows, case, refs)
    workspace = torch.empty(
        max(
            rows * top_k * intermediate * 4,
            candidate.workspace_bytes(rows, top_k, hidden, intermediate, config=config),
        ),
        device=x.device,
        dtype=torch.uint8,
    )
    launches = {
        name: partial(run_layer, fn, x, weights, ids, layers, refs, outputs, workspace)
        for name, fn in (
            ("flydsl", partial(candidate.mxfp4_moe, config=config)),
            ("hip", decode),
        )
    }
    for layer in range(len(outputs)):
        launches["flydsl"](layer)
    reference = [out.clone() for out in outputs]
    for layer in range(len(outputs)):
        launches["hip"](layer)
    different = sum(
        int((actual.view(torch.int16) != expected.view(torch.int16)).sum())
        for actual, expected in zip(outputs, reference)
    )
    max_abs = max(
        float((actual.float() - ref.float()).abs().max())
        for actual, ref in zip(outputs, reference)
    )
    result = {
        "rows": rows,
        "routing": case.routing,
        "active_experts": int(ids.unique().numel()),
        "wmma_row_fill": rows
        * top_k
        / (expert_blocks(ids, experts, config.tile_m) * config.tile_m),
        "different_bf16_values": different,
        "output_values": len(layers) * rows * hidden,
        "max_abs_difference": max_abs,
    }
    if roctx is not None:
        label = f"{args.profile}_{case.routing}_m{rows}"
        for _ in range(args.rounds):
            profile_forward(roctx, label, partial(launches["flydsl"], 0))
            roctx.roctxProfilerResume(0)
            try:
                with marker(roctx, f"{label}_hip"):
                    launches["hip"](0)
                    torch.accelerator.synchronize()
            finally:
                roctx.roctxProfilerPause(0)
        return result

    graphs = {
        name: capture(launch, len(outputs), 4) for name, launch in launches.items()
    }
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = {name: [] for name in graphs}
    order = list(graphs)
    rng = random.Random(args.seed ^ rows)
    for _ in range(args.rounds):
        rng.shuffle(order)
        for name in order:
            samples[name].append(
                time_graph(graphs[name], start, stop, 6, 4 * len(outputs))
            )
    result["samples_us"] = samples
    result["hip_over_flydsl"] = median(
        hip / flydsl for hip, flydsl in zip(samples["hip"], samples["flydsl"])
    )
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, nargs="+", default=["qwen-tp2"])
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[32, 48, 64, 65, 80, 96, 128, 192]
    )
    parser.add_argument(
        "--routing",
        choices=("uniform", "skewed"),
        nargs="+",
        default=("uniform", "skewed"),
    )
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=52625)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--profile", help="prefix the ROCTx dispatch names")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    ensure_decode_op()
    roctx = None
    if args.profile:
        roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
        roctx.roctxProfilerPause(0)
    report = {"device": repr(torch.cuda.get_device_properties(0)), "cases": {}}
    for name in args.case:
        case = CASES[name]
        e, h, i, k = case.shape
        if h > 4096 or h % 64 or i % 64 or i * k > 4096 or 32 % (i // 64) or e > 1024:
            raise ValueError(f"{name} is outside the HIP dot2 shape envelope")
        if max(args.rows) * k > 8192:
            raise ValueError(f"{name} exceeds the HIP dot2 routed-row limit")
        gen = torch.Generator().manual_seed(args.seed)
        layers = get_layers(case, args, gen)
        refs = fold_references(candidate, layers)
        report["cases"][name] = results = []
        for routing in args.routing:
            gen = torch.Generator().manual_seed(args.seed + 1)
            for rows in args.rows:
                result = measure(
                    replace(case, routing=routing), rows, layers, refs, gen, args, roctx
                )
                results.append(result)
                print(
                    f"{name} {routing} M={rows} fill={result['wmma_row_fill']:.3f} "
                    f"HIP/WMMA={result.get('hip_over_flydsl', float('nan')):.3f} "
                    f"diff={result['different_bf16_values']}/{result['output_values']}",
                    flush=True,
                )
                args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
