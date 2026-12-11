# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Paired HIP graph benchmark for the pinned PR and the prefill refactor."""

import argparse
import importlib.metadata
import json
import math
import os
import random
import statistics
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from vllm.model_executor.layers.fused_moe import experts

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm/model_executor/layers/fused_moe/experts"
# Use the checkout's kernels with the pinned wheel's compiled vLLM ops.
experts.__path__.insert(0, str(SOURCE))

import pr_prefill as baseline  # noqa: E402

from vllm.model_executor.layers.fused_moe.experts import (  # noqa: E402
    rdna4_mxfp4_w4a4_moe_config as prefill_config,
)
from vllm.model_executor.layers.fused_moe.experts import (  # noqa: E402
    rdna4_mxfp4_w4a4_moe_flydsl as candidate,
)

DEFAULT_PREFILL_CONFIG = prefill_config.DEFAULT_PREFILL_CONFIG
PrefillConfig = prefill_config.PrefillConfig

PR_HEAD = "71256f53b9d476574b9b32443079523bb8805157"


def random_projection(gen, experts, n, k, wide):
    codes = torch.randint(256, (experts, n, k // 2), generator=gen, dtype=torch.uint8)
    scales = torch.randint(
        117, 122, (experts, n, k // 32), generator=gen, dtype=torch.uint8
    )
    if wide:
        scales[..., 0], scales[..., -1] = 108, 122
    return codes.cuda(), scales.cuda()


def random_layers(gen, layers, e, hidden, inter, wide):
    for _ in range(layers):
        w13, s13 = random_projection(gen, e, 2 * inter, hidden, wide)
        w2, s2 = random_projection(gen, e, hidden, inter, wide)
        yield w13, s13, w2, s2


def checkpoint_layers(snapshot, layer_ids, tp, rank):
    """Load one TP shard in the checkpoint layout used by the vLLM experts."""
    from safetensors import safe_open

    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    for layer in layer_ids:
        prefix = f"model.language_model.layers.{layer}.mlp.experts."
        keys = [key for key in weight_map if key.startswith(prefix)]
        experts = 1 + max(int(key[len(prefix) :].split(".", 1)[0]) for key in keys)
        projections = {}
        with ExitStack() as stack:
            handles = {
                name: stack.enter_context(safe_open(snapshot / name, framework="pt"))
                for name in {weight_map[key] for key in keys}
            }
            for proj in ("gate_proj", "up_proj", "down_proj"):
                for suffix in ("weight", "weight_scale"):
                    shards = []
                    for expert in range(experts):
                        key = f"{prefix}{expert}.{proj}.{suffix}"
                        data = handles[weight_map[key]].get_slice(key)
                        n, k = data.get_shape()
                        if proj == "down_proj":
                            shards.append(
                                data[:, rank * k // tp : (rank + 1) * k // tp]
                            )
                        else:
                            shards.append(
                                data[rank * n // tp : (rank + 1) * n // tp, :]
                            )
                    projections[proj, suffix] = torch.stack(shards)
        yield (
            torch.cat(
                [projections["gate_proj", "weight"], projections["up_proj", "weight"]],
                dim=1,
            ).cuda(),
            torch.cat(
                [
                    projections["gate_proj", "weight_scale"],
                    projections["up_proj", "weight_scale"],
                ],
                dim=1,
            ).cuda(),
            projections["down_proj", "weight"].cuda(),
            projections["down_proj", "weight_scale"].cuda(),
        )


def fold_references(module, layers):
    return [(module.w_fold_ref(s13), module.w_fold_ref(s2)) for _, s13, _, s2 in layers]


def inputs(rows, hidden, experts, top_k, gen, routing="uniform"):
    channel_scale = (0.5 * torch.randn(hidden, generator=gen)).exp()
    x = (torch.randn(rows, hidden, generator=gen) * channel_scale).bfloat16().cuda()
    router = torch.randn(rows, experts, generator=gen)
    if routing == "skewed":
        router[:, : max(top_k, experts // 8)] += 2.0
    router = router.softmax(dim=-1)
    weights, ids = router.topk(top_k)
    return x, (weights / weights.sum(-1, keepdim=True)).cuda(), ids.int().cuda()


def capture(run, layer_count, graph_calls):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(graph_calls):
            for layer in range(layer_count):
                run(layer)
    return graph


def time_graph(graph, starts, stops, replays, calls):
    starts.record()
    for _ in range(replays):
        graph.replay()
    stops.record()
    stops.synchronize()
    return starts.elapsed_time(stops) * 1000 / (replays * calls)


def assert_outputs(got, expected):
    for layer, (actual, reference) in enumerate(zip(got, expected)):
        if not torch.equal(actual.view(torch.int16), reference.view(torch.int16)):
            delta = (actual.float() - reference.float()).abs().max().item()
            raise AssertionError(
                f"layer {layer}: output differs from pinned PR (max abs {delta})"
            )


@torch.inference_mode()
def benchmark_rows(rows, shape, layers, refs, config, args, gen):
    e, h, inter, top_k = shape
    x, router_weights, ids = inputs(rows, h, e, top_k, gen)
    reference_module = baseline if args.baseline == "pr" else candidate
    reference = [torch.empty_like(x) for _ in layers]
    baseline_size = reference_module.workspace_bytes(rows, top_k, h, inter)
    candidate_size = candidate.workspace_bytes(rows, top_k, h, inter, config=config)
    if args.shared_buffers:
        output = reference
        baseline_workspace = changed_workspace = torch.empty(
            max(baseline_size, candidate_size), device="cuda", dtype=torch.uint8
        )
    else:
        output = [torch.empty_like(x) for _ in layers]
        baseline_workspace = torch.empty(
            baseline_size, device="cuda", dtype=torch.uint8
        )
        changed_workspace = torch.empty(
            candidate_size, device="cuda", dtype=torch.uint8
        )
    launches = (
        partial(
            run_layer,
            reference_module.mxfp4_moe,
            x,
            router_weights,
            ids,
            layers,
            refs,
            reference,
            baseline_workspace,
        ),
        partial(
            run_layer,
            partial(candidate.mxfp4_moe, config=config),
            x,
            router_weights,
            ids,
            layers,
            refs,
            output,
            changed_workspace,
        ),
    )

    def verify(pr_run, candidate_run):
        pr_run()
        expected = [t.clone() for t in reference] if args.shared_buffers else reference
        candidate_run()
        assert_outputs(output, expected)

    def run_eager(launch):
        for layer in range(len(layers)):
            launch(layer)

    verify(partial(run_eager, launches[0]), partial(run_eager, launches[1]))

    graphs = [capture(launch, len(layers), args.graph_calls) for launch in launches]
    new_x, new_weights, new_ids = inputs(rows, h, e, top_k, gen)
    x.copy_(new_x)
    router_weights.copy_(new_weights)
    ids.copy_(new_ids)
    verify(graphs[0].replay, graphs[1].replay)

    # Give each graph the same number of first/second positions. Randomize
    # the pair order across samples while preserving matched inputs.
    positions = [0, 1] * (args.rounds // 2) + ([0] if args.rounds % 2 else [])
    random.Random(args.seed + rows).shuffle(positions)
    starts = torch.cuda.Event(enable_timing=True)
    stops = torch.cuda.Event(enable_timing=True)
    samples = []
    for first in positions:
        pair = [None, None]
        for side in (first, 1 - first):
            pair[side] = time_graph(
                graphs[side],
                starts,
                stops,
                args.replays,
                args.graph_calls * len(layers),
            )
        samples.append(pair)
    medians = [statistics.median(side) for side in zip(*samples)]
    return {
        "rows": rows,
        "baseline_us": medians[0],
        "candidate_us": medians[1],
        "paired_ratio": statistics.median(b / a for a, b in samples),
        "pairs_us": samples,
    }


def run_layer(
    fn,
    x,
    router_weights,
    ids,
    layers,
    refs,
    outputs,
    workspace,
    layer,
    *,
    metadata=None,
):
    fn(
        x, *layers[layer], router_weights, ids, outputs[layer], workspace, *refs[layer],
        **({} if metadata is None else metadata[layer]),
    )  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        choices=("pr", "refactor"),
        default="pr",
        help="compare with the pinned PR or the refactor's default config",
    )
    parser.add_argument(
        "--dataset", choices=("folded", "wide", "checkpoint"), default="folded"
    )
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument(
        "--checkpoint-layers", type=int, nargs="+", default=[1, 5, 12, 20, 30, 39]
    )
    parser.add_argument(
        "--shape",
        type=int,
        nargs=4,
        metavar=("E", "H", "I", "TOPK"),
        default=(256, 2048, 256, 8),
    )
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[65, 80, 96, 128, 512, 2048, 2491, 4096]
    )
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--waves", type=int, default=DEFAULT_PREFILL_CONFIG.waves)
    parser.add_argument(
        "--quant-threads", type=int, default=DEFAULT_PREFILL_CONFIG.quant_threads
    )
    parser.add_argument(
        "--gate-up-rotation", type=int, default=DEFAULT_PREFILL_CONFIG.gate_up_rotation
    )
    parser.add_argument(
        "--max-gate-up-tiles",
        type=int,
        default=DEFAULT_PREFILL_CONFIG.max_gate_up_tiles,
    )
    parser.add_argument(
        "--max-down-groups", type=int, default=DEFAULT_PREFILL_CONFIG.max_down_groups
    )
    parser.add_argument(
        "--down-wave-columns",
        type=int,
        choices=(32, 64),
        default=DEFAULT_PREFILL_CONFIG.down_wave_columns,
    )
    parser.add_argument(
        "--chain-gate-up",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_PREFILL_CONFIG.chain_gate_up,
    )
    parser.add_argument(
        "--prefetch-next-chunk",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_PREFILL_CONFIG.gate_up_pipeline.prefetch_next_chunk,
    )
    parser.add_argument(
        "--fuse-down-reduce",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_PREFILL_CONFIG.fuse_down_reduce,
    )
    parser.add_argument(
        "--unroll-k32",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_PREFILL_CONFIG.gate_up_pipeline.unroll_k32,
    )
    parser.add_argument(
        "--lds-layout",
        choices=("padded", "compact", "swizzled"),
        default=DEFAULT_PREFILL_CONFIG.lds_layout,
    )
    parser.add_argument(
        "--lds-buffers",
        type=int,
        choices=(1, 2),
        default=DEFAULT_PREFILL_CONFIG.gate_up_pipeline.lds_buffers,
    )
    parser.add_argument("--shared-buffers", action="store_true")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument(
        "--graph-calls",
        type=int,
        default=2,
        help="copies of the layer sequence per graph",
    )
    parser.add_argument("--replays", type=int, default=10)
    parser.add_argument("--seed", type=int, default=5142)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device = torch.cuda.get_device_properties(0)
    assert device.gcnArchName.split(":")[0] == "gfx1201", device
    pipeline = prefill_config.GemmPipeline(
        prefetch_next_chunk=args.prefetch_next_chunk,
        unroll_k32=args.unroll_k32,
        lds_buffers=args.lds_buffers,
    )
    config = PrefillConfig(
        waves=args.waves,
        quant_threads=args.quant_threads,
        gate_up_rotation=args.gate_up_rotation,
        max_gate_up_tiles=args.max_gate_up_tiles,
        max_down_groups=args.max_down_groups,
        down_wave_columns=args.down_wave_columns,
        chain_gate_up=args.chain_gate_up,
        fuse_down_reduce=args.fuse_down_reduce,
        lds_layout=args.lds_layout,
        gate_up_pipeline=pipeline,
        down_pipeline=pipeline,
    )
    gen = torch.Generator().manual_seed(args.seed)
    if args.dataset == "checkpoint":
        if args.snapshot is None or tuple(args.shape) != (256, 2048, 256, 8):
            parser.error(
                "checkpoint timing expects --snapshot and the default Qwen4 TP2 shape"
            )
        layers = list(
            checkpoint_layers(args.snapshot, args.checkpoint_layers, tp=2, rank=0)
        )
    else:
        layers = list(
            random_layers(gen, args.layers, *args.shape[:3], args.dataset == "wide")
        )
    refs = fold_references(baseline, layers)
    for old, new in zip(refs, fold_references(candidate, layers)):
        for a, b in zip(old, new):
            assert (a is None and b is None) or torch.equal(a, b)
    report = {
        "pr_head": PR_HEAD,
        "baseline": args.baseline,
        "gpu": device.name,
        "visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
        "rocm": torch.version.hip,
        "torch": torch.__version__,
        "flydsl": importlib.metadata.version("flydsl"),
        "dataset": args.dataset,
        "checkpoint_layers": args.checkpoint_layers
        if args.dataset == "checkpoint"
        else None,
        "shape": args.shape,
        "layers": len(layers),
        "weight_bytes": sum(
            t.numel() * t.element_size() for layer in layers for t in layer
        ),
        "folded_projections": [[ref is not None for ref in layer] for layer in refs],
        "config": asdict(config),
        "lds_bytes": config.lds_bytes(*args.shape[1:3]),
        "shared_buffers": args.shared_buffers,
        "seed": args.seed,
        "rounds": args.rounds,
        "graph_calls": args.graph_calls,
        "replays": args.replays,
        "results": [],
    }
    print(
        f"{report['gpu']} · {args.dataset} · shape {args.shape} · waves {args.waves}",
        flush=True,
    )
    for rows in args.rows:
        result = benchmark_rows(rows, args.shape, layers, refs, config, args, gen)
        report["results"].append(result)
        print(
            f"M={rows:<4} baseline {result['baseline_us']:8.2f} us  "
            f"candidate {result['candidate_us']:8.2f} us  "
            f"paired {result['paired_ratio']:.4f}x · bitwise equal",
            flush=True,
        )
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    ratios = [row["paired_ratio"] for row in report["results"]]
    aggregate = math.exp(statistics.mean(map(math.log, ratios)))
    print(f"geometric mean of paired ratios: {aggregate:.4f}x", flush=True)


if __name__ == "__main__":
    main()
