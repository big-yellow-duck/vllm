# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Screen RDNA4 W4A4 MoE schedules with matched HIP graph replays."""

import argparse
import importlib
import json
import random
import statistics
import sys
import tarfile
from dataclasses import asdict, dataclass, replace
from functools import partial
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from benchmark import (
    DEFAULT_PREFILL_CONFIG,
    assert_outputs,
    candidate,
    capture,
    checkpoint_layers,
    fold_references,
    inputs,
    prefill_config,
    random_layers,
    run_layer,
    time_graph,
)


@dataclass(frozen=True)
class Case:
    shape: tuple[int, int, int, int]
    routing: str = "uniform"
    checkpoint_tp: int | None = None
    wide_scales: bool = False


CASES = {
    "qwen-tp2": Case((256, 2048, 256, 8), checkpoint_tp=2),
    "qwen-tp1": Case((256, 2048, 512, 8), "skewed", checkpoint_tp=1),
    "wide-hidden": Case((64, 4096, 512, 8)),
    "wide-intermediate": Case((32, 1024, 2048, 2), "skewed"),
    "odd-k": Case((64, 2304, 384, 6), "skewed"),
    "qwen-tp4": Case((256, 2048, 128, 8), "skewed", checkpoint_tp=4),
    "narrow-intermediate": Case((128, 1536, 128, 4)),
    "wide-scales": Case((64, 3072, 640, 6), wide_scales=True),
    "two-wave-alignment": Case((32, 1920, 384, 4), "skewed"),
}
SCREEN = ("qwen-tp2", "qwen-tp1", "wide-hidden", "wide-intermediate", "odd-k")
HOLDOUT = ("qwen-tp4", "narrow-intermediate", "wide-scales", "two-wave-alignment")
PIPELINE_TRIALS = (
    "baseline",
    "selected",
    "drain-gate",
    "drain-down",
    "resident-down",
    "wave-reduce",
    "grouped-slots",
    "wave-grouped-slots",
    "drain-reuse",
    "drain-reduce",
    "combined",
    "two-wave-prefill",
    "four-wave-prefill",
)
STRATEGY_TRIALS = (
    "baseline",
    "selected",
    "gate-lut",
    "packed-down",
    "two-down-groups",
    "packed-two-groups",
    "gate-lut-packed",
    "gate-lut-two-groups",
    "gate-lut-packed-two-groups",
    "eight-down-groups",
    "packed-eight-groups",
    "gate-lut-eight-groups",
    "gate-lut-packed-eight-groups",
)


def benchmark_cases(names, shapes, defaults):
    cases = {name: CASES[name] for name in names or (() if shapes else defaults)}
    for values in shapes or ():
        e, h, inter, k = values
        if min(values) <= 0 or k > e:
            raise ValueError(f"invalid MoE shape: {values}")
        if not prefill_config.TWO_WAVE_NARROW_DOWN_PREFILL_CONFIG.supports_shape(
            h, inter
        ):
            raise ValueError(f"prefill cannot tile hidden={h}, intermediate={inter}")
        cases[f"e{e}-h{h}-i{inter}-k{k}"] = Case((e, h, inter, k))
    return cases


def schedules():
    default = DEFAULT_PREFILL_CONFIG
    buffered = prefill_config.GemmPipeline(lds_buffers=2)
    late = prefill_config.GemmPipeline(prefetch_next_chunk=False)
    buffered_late = replace(buffered, prefetch_next_chunk=False)
    counted = prefill_config.K32_LOOP
    counted_late = replace(counted, prefetch_next_chunk=False)
    return {
        "default": default,
        "two-lds": replace(default, gate_up_pipeline=buffered, down_pipeline=buffered),
        "compact": replace(default, lds_layout="compact"),
        "swizzled": replace(default, lds_layout="swizzled"),
        "swizzled-two-lds": replace(
            default,
            lds_layout="swizzled",
            gate_up_pipeline=buffered,
            down_pipeline=buffered,
        ),
        "swizzled-two-lds-post-compute-load": replace(
            default,
            lds_layout="swizzled",
            gate_up_pipeline=buffered_late,
            down_pipeline=buffered_late,
        ),
        "swizzled-two-waves-two-lds": replace(
            default,
            lds_layout="swizzled",
            waves=2,
            gate_up_pipeline=buffered,
            down_pipeline=buffered,
        ),
        "swizzled-two-waves": replace(default, lds_layout="swizzled", waves=2),
        "swizzled-narrow-down": replace(
            default, lds_layout="swizzled", down_wave_columns=32
        ),
        "swizzled-two-waves-narrow-down": replace(
            default, lds_layout="swizzled", waves=2, down_wave_columns=32
        ),
        "swizzled-post-compute-load": replace(
            default, lds_layout="swizzled", gate_up_pipeline=late, down_pipeline=late
        ),
        "swizzled-narrow-down-post-compute-load": replace(
            default,
            lds_layout="swizzled",
            down_wave_columns=32,
            gate_up_pipeline=late,
            down_pipeline=late,
        ),
        "swizzled-k32-loop": prefill_config.K32_LOOP_PREFILL_CONFIG,
        "swizzled-k32-loop-post-compute-load": replace(
            default,
            lds_layout="swizzled",
            gate_up_pipeline=counted_late,
            down_pipeline=counted_late,
        ),
        "swizzled-separate-sum": replace(
            default, lds_layout="swizzled", fuse_down_reduce=False
        ),
        "swizzled-two-gate-tiles": replace(
            default, lds_layout="swizzled", max_gate_up_tiles=2
        ),
        "two-waves": replace(default, waves=2),
        "two-waves-two-lds": replace(
            default, waves=2, gate_up_pipeline=buffered, down_pipeline=buffered
        ),
        "one-down-group": replace(default, max_down_groups=1),
        "two-down-groups": replace(default, max_down_groups=2),
        "two-gate-tiles": replace(default, max_gate_up_tiles=2),
    }


def expert_blocks(ids, experts, tile_m):
    counts = torch.bincount(ids.long().reshape(-1), minlength=experts)
    return int(((counts + tile_m - 1) // tile_m).sum())


def recommendation(
    rows, case, refs, *, geometry_only=False, pipeline_only=False, previous=None
):
    e, h, inter, k = case.shape
    available = {
        "mixed_gate_weights": case.wide_scales,
        "silu_lookup_available": True,
        "whole_k_gate_available": True,
        "whole_k_down_available": True,
        "normalized_bf8_weights": case.wide_scales,
    }
    if previous is not None:
        select = previous
    elif geometry_only:
        select = prefill_config.prefill_geometry
    elif pipeline_only:
        select = prefill_config.pipeline_prefill_config
    else:
        select = prefill_config.recommended_prefill_config
    parameters = signature(select).parameters
    metadata = {name: value for name, value in available.items() if name in parameters}
    return select(
        rows=rows,
        hidden=h,
        intermediate=inter,
        experts=e,
        top_k=k,
        folded_weights=all(ref is not None for pair in refs for ref in pair),
        **metadata,
    )


def load_previous_prefill(archive, directory):
    package = directory / "previous_prefill"
    package.mkdir()
    (package / "__init__.py").touch()
    names = ("config", "flydsl", "flydsl_kernels")
    prefix = "rdna4_mxfp4_w4a4_moe_"
    imports = "from vllm.model_executor.layers.fused_moe.experts"
    with tarfile.open(archive, "r:gz") as snapshot:
        for suffix in names:
            name = f"{prefix}{suffix}.py"
            path = next(f for f in snapshot.getmembers() if Path(f.name).name == name)
            with snapshot.extractfile(path) as source:
                text = source.read().decode()
            text = text.replace(f"{imports} import (", "from . import (")
            text = text.replace(f"{imports}.{prefix}config", f"from .{prefix}config")
            (package / name).write_text(text)
    sys.path.insert(0, str(directory))
    return tuple(
        importlib.import_module(f"previous_prefill.{prefix}{suffix}")
        for suffix in ("flydsl", "config")
    )


def pipeline_candidates(config, hidden, intermediate, *, selected):
    gate = replace(config.gate_up_pipeline, skip_terminal_stage=True)
    down = replace(config.down_pipeline, skip_terminal_stage=True)
    resident = replace(config, reuse_down_activations=True)
    variants = {
        "baseline": config,
        "selected": selected,
        "drain-gate": replace(config, gate_up_pipeline=gate),
        "drain-down": replace(config, down_pipeline=down),
        "wave-reduce": replace(config, wave_down_reduce=True),
        "grouped-slots": replace(config, group_major_down_slots=True),
        "wave-grouped-slots": replace(
            config, wave_down_reduce=True, group_major_down_slots=True
        ),
        "drain-reduce": replace(config, down_pipeline=down, wave_down_reduce=True),
        "combined": replace(
            resident, gate_up_pipeline=gate, down_pipeline=down, wave_down_reduce=True
        ),
    }
    if resident.down_activations_resident(hidden, intermediate):
        variants["resident-down"] = resident
        variants["drain-reuse"] = replace(resident, down_pipeline=down)
    for waves, label in ((2, "two-wave-prefill"), (4, "four-wave-prefill")):
        geometry = replace(config, waves=waves)
        if geometry.supports_shape(hidden, intermediate):
            variants[label] = geometry
    return variants


def strategy_candidates(config, *, selected):
    packed = replace(config, pack_down_slots=True)
    two_groups = replace(config, max_down_groups=2)
    packed_two_groups = replace(packed, max_down_groups=2)
    eight_groups = replace(config, max_down_groups=8)
    packed_eight_groups = replace(eight_groups, pack_down_slots=True)
    return {
        "baseline": config,
        "selected": selected,
        "gate-lut": replace(config, gate_activation_lut=True),
        "packed-down": packed,
        "two-down-groups": two_groups,
        "packed-two-groups": packed_two_groups,
        "gate-lut-packed": replace(packed, gate_activation_lut=True),
        "gate-lut-two-groups": replace(two_groups, gate_activation_lut=True),
        "gate-lut-packed-two-groups": replace(
            packed_two_groups, gate_activation_lut=True
        ),
        "eight-down-groups": eight_groups,
        "packed-eight-groups": packed_eight_groups,
        "gate-lut-eight-groups": replace(eight_groups, gate_activation_lut=True),
        "gate-lut-packed-eight-groups": replace(
            packed_eight_groups, gate_activation_lut=True
        ),
    }


def trial_candidates(config, overrides, hidden, intermediate):
    candidates = {"baseline": config}
    for label, fields in overrides.items():
        fields = dict(fields)
        for projection in ("gate_up_pipeline", "down_pipeline"):
            if projection in fields:
                fields[projection] = replace(
                    getattr(config, projection), **fields[projection]
                )
        trial = replace(config, **fields)
        if trial.supports_shape(hidden, intermediate):
            candidates[label] = trial
    return candidates


def prepare_layer(layer, config):
    w13, s13, w2, s2 = layer
    if getattr(config.gate_up_pipeline, "chunk_major_scales", False):
        s13 = candidate.chunk_major_weight_scales(s13)
    if getattr(config.down_pipeline, "chunk_major_scales", False):
        s2 = candidate.chunk_major_weight_scales(s2)
    return w13, s13, w2, s2


def prepare_layer_metadata(layer, config):
    w13, s13, _, s2 = layer
    metadata = {}
    if getattr(config.gate_up_pipeline, "silu_lookup", False):
        metadata["gate_silu_table"] = candidate.silu_lookup_table(w13.device)
    if getattr(config.gate_up_pipeline, "bf8_weight_chunks", False):
        metadata["gate_bf8_chunks"] = candidate.bf8_gate_chunk_flags(s13)
    if getattr(config.gate_up_pipeline, "whole_k_chain", False):
        metadata["gate_whole_k_norm_limit"] = candidate.whole_k_activation_limit(s13)
    if getattr(config.gate_up_pipeline, "normalized_bf8_blocks", False):
        metadata["gate_bf8_fold_refs"] = candidate.bf8_fold_gate_references(s13)
    if getattr(config.down_pipeline, "scale_only_exact_down", False):
        metadata["down_whole_k_norm_limit"] = candidate.whole_k_activation_limit(s2)
    return metadata


def audited_at(audit, case, schedule, rows, config):
    if audit is None:
        return True
    record = audit[case].get(schedule, {})
    cases = record.get("cases", {})
    configs = record.get("configs", {})
    key = str(rows)
    expected = asdict(config)
    if key in cases and configs.get(key, expected) == expected:
        return all(check["pass"] for check in cases[key].values())
    # A timed row count can share an audited binary with another row count.
    return any(
        saved == expected and all(check["pass"] for check in cases[m].values())
        for m, saved in configs.items()
    )


def get_layers(case, args, gen):
    if case.checkpoint_tp is None:
        return list(random_layers(gen, args.layers, *case.shape[:3], case.wide_scales))
    if args.snapshot is None:
        raise ValueError("provide --snapshot for the checkpoint cases")
    layer_ids = (1, 12, 20, 39)[: args.layers]
    return list(checkpoint_layers(args.snapshot, layer_ids, case.checkpoint_tp, rank=0))


def capture_verified(launches, outputs, x, weights, ids, changed_inputs, graph_calls):
    graphs, rejected = {}, {}
    reference = next(iter(launches))
    originals = None
    for name, launch in launches.items():
        for layer in range(len(outputs)):
            launch(layer)
        if name == reference:
            originals = [out.clone() for out in outputs]
        try:
            assert_outputs(outputs, originals)
        except AssertionError as exc:
            rejected[name] = f"eager: {exc}"
            continue
        graphs[name] = capture(launch, len(outputs), graph_calls)

    for buf, new in zip((x, weights, ids), changed_inputs):
        buf.copy_(new)
    for name in list(graphs):
        graphs[name].replay()
        if name == reference:
            originals = [out.clone() for out in outputs]
        try:
            assert_outputs(outputs, originals)
        except AssertionError as exc:
            rejected[name] = f"changed-input replay: {exc}"
            del graphs[name]
    return graphs, rejected


def measure(rows, case, layers, refs, configs, args, gen, previous):
    e, h, inter, k = case.shape
    x, weights, ids = inputs(rows, h, e, k, gen, case.routing)
    outputs = [torch.empty_like(x) for _ in layers]
    implementations = {name: (candidate, config) for name, config in configs.items()}
    if previous is not None:
        module, policy = previous
        implementations["baseline"] = (
            module,
            recommendation(
                rows, case, refs, previous=policy.recommended_prefill_config
            ),
        )
    workspace = torch.empty(
        max(
            module.workspace_bytes(rows, k, h, inter, config=config)
            for module, config in implementations.values()
        ),
        dtype=torch.uint8,
        device=x.device,
    )
    launches = {
        name: partial(
            run_layer,
            partial(module.mxfp4_moe, config=config),
            x,
            weights,
            ids,
            [prepare_layer(layer, config) for layer in layers],
            refs,
            outputs,
            workspace,
            metadata=[prepare_layer_metadata(layer, config) for layer in layers],
        )
        for name, (module, config) in implementations.items()
    }
    graphs, rejected = capture_verified(
        launches,
        outputs,
        x,
        weights,
        ids,
        inputs(rows, h, e, k, gen, case.routing),
        args.graph_calls,
    )
    reference = next(iter(configs))
    if reference not in graphs:
        raise RuntimeError(f"reference failed validation: {rejected[reference]}")
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    rng = random.Random(args.seed ^ rows)
    order = list(graphs)
    calls = args.graph_calls * len(layers)
    # Long prompts already supply a long enough timing interval in one graph.
    replays = min(args.replays, max(2, 8192 // rows))
    samples = {name: [] for name in graphs}
    for _ in range(args.rounds):
        rng.shuffle(order)
        for name in order:
            samples[name].append(time_graph(graphs[name], start, stop, replays, calls))
    base = samples[reference]
    selected = recommendation(rows, case, refs)
    return {
        "rows": rows,
        "reference": reference,
        "reference_config": asdict(implementations[reference][1]),
        "recommended": next(
            (name for name, config in configs.items() if config == selected), None
        ),
        "recommended_config": asdict(selected),
        "routed_blocks": {
            str(tile): expert_blocks(ids, e, tile)
            for tile in sorted({cfg.tile_m for cfg in configs.values()})
        },
        "samples_us": samples,
        "median_ratios": {
            name: statistics.median(t / ref for t, ref in zip(times, base))
            for name, times in samples.items()
        },
        "rejected": rejected,
        "replays": replays,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("screen", "holdout"), default="screen")
    parser.add_argument("--case", choices=CASES, nargs="+")
    parser.add_argument(
        "--shape",
        type=int,
        nargs=4,
        action="append",
        metavar=("EXPERTS", "HIDDEN", "INTERMEDIATE", "TOP_K"),
        help="add a synthetic inference shape",
    )
    parser.add_argument("--routing", choices=("uniform", "skewed"))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--layers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--graph-calls", type=int, default=2)
    parser.add_argument("--replays", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=52625)
    parser.add_argument("--schedule", choices=schedules(), nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--recommended", action="store_true")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--pipeline-study", choices=PIPELINE_TRIALS, nargs="+")
    study.add_argument("--strategy-study", choices=STRATEGY_TRIALS, nargs="+")
    study.add_argument(
        "--trial-configs", type=Path, help="JSON with overrides of the selected config"
    )
    parser.add_argument("--previous-source", type=Path)
    parser.add_argument(
        "--audit",
        type=Path,
        help="restrict candidates to schedules that passed counter and spill checks",
    )
    args = parser.parse_args()
    if (
        args.previous_source
        and args.trial_configs is None
        and (args.pipeline_study or args.strategy_study) != ["selected"]
    ):
        parser.error(
            "--previous-source requires trial configs or a study with selected only"
        )
    with TemporaryDirectory(prefix="prefill-timing-") as directory:
        previous = (
            load_previous_prefill(args.previous_source, Path(directory))
            if args.previous_source
            else None
        )
        run(args, previous)


def run(args, previous):
    torch.set_num_threads(2)
    device = torch.cuda.get_device_properties(0)
    cases = benchmark_cases(
        args.case, args.shape, SCREEN if args.cohort == "screen" else HOLDOUT
    )
    rows_to_run = args.rows or (
        (65, 128, 256, 768, 2048, 4096, 8192)
        if args.cohort == "screen"
        else (97, 513, 1536, 3073, 8192)
    )
    options = schedules()
    if args.schedule:
        selected = {"default", "swizzled-two-waves", *args.schedule}
        options = {name: config for name, config in options.items() if name in selected}
    audit = json.loads(args.audit.read_text()) if args.audit is not None else None
    trials = (
        json.loads(args.trial_configs.read_text())
        if args.trial_configs is not None
        else None
    )
    report = {
        "gpu": repr(device),
        "seed": args.seed,
        "rounds": args.rounds,
        "layers": args.layers,
        "graph_calls": args.graph_calls,
        "cohort": args.cohort,
        "previous_source": str(args.previous_source) if args.previous_source else None,
        "schedules": {name: asdict(config) for name, config in options.items()},
        "cases": {},
    }
    variants = args.pipeline_study or args.strategy_study
    for index, (name, case) in enumerate(cases.items()):
        if args.routing:
            case = replace(case, routing=args.routing)
        _, h, inter, _ = case.shape
        configs = {
            label: config
            for label, config in options.items()
            if config.supports_shape(h, inter)
            and (
                label == "default"
                or audit is None
                or audit[name].get(label, {}).get("pass")
            )
        }
        if not configs and not args.recommended and not variants and trials is None:
            raise ValueError(f"no checked schedule supports {name}")
        gen = torch.Generator().manual_seed(args.seed + index)
        layers = get_layers(case, args, gen)
        refs = fold_references(candidate, layers)
        case_report = report["cases"][name] = {
            **asdict(case),
            "folded": [[ref is not None for ref in pair] for pair in refs],
            "weight_bytes": sum(
                t.numel() * t.element_size() for layer in layers for t in layer
            ),
            "results": [],
        }
        for rows in rows_to_run:
            if variants or trials is not None:
                chosen = recommendation(rows, case, refs)
                if trials is not None:
                    candidates = trial_candidates(chosen, trials, h, inter)
                elif args.strategy_study:
                    base = recommendation(rows, case, refs, pipeline_only=True)
                    candidates = strategy_candidates(base, selected=chosen)
                else:
                    base = recommendation(rows, case, refs, geometry_only=True)
                    candidates = pipeline_candidates(base, h, inter, selected=chosen)
                archived_config = (
                    recommendation(
                        rows,
                        case,
                        refs,
                        previous=previous[1].recommended_prefill_config,
                    )
                    if previous is not None
                    else None
                )
                selected = {
                    label: config
                    for label, config in candidates.items()
                    if (trials is not None or label == "baseline" or label in variants)
                    and (
                        audited_at(audit, name, label, rows, config)
                        or (
                            label == "baseline"
                            and archived_config is not None
                            and audited_at(audit, name, label, rows, archived_config)
                        )
                    )
                }
                if "baseline" not in selected:
                    raise ValueError(f"baseline failed the audit for {name} at {rows}")
                if (
                    "selected" in (trials or variants or ())
                    and "selected" not in selected
                ):
                    raise ValueError(
                        f"selected schedule failed the audit for {name} at {rows}"
                    )
            elif args.recommended:
                chosen = recommendation(rows, case, refs)
                if not audited_at(audit, name, "selected", rows, chosen):
                    raise ValueError(
                        f"recommended schedule failed the audit for {name} at {rows}"
                    )
                selected = (
                    {"default": DEFAULT_PREFILL_CONFIG}
                    if (DEFAULT_PREFILL_CONFIG.supports_shape(h, inter))
                    else {}
                )
                selected["selected"] = chosen
            else:
                selected = configs
            result = measure(rows, case, layers, refs, selected, args, gen, previous)
            case_report["results"].append(result)
            ratios = " ".join(
                f"{label}={r:.3f}" for label, r in result["median_ratios"].items()
            )
            print(f"{name} M={rows}: {ratios} {result['rejected']}", flush=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
        del layers, refs


if __name__ == "__main__":
    main()
