# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tag prefill dispatches for rocprofv3 and record their workloads."""

import argparse
import ctypes
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import torch
from benchmark import candidate, checkpoint_layers, inputs, random_layers
from tune import (
    CASES,
    PIPELINE_TRIALS,
    STRATEGY_TRIALS,
    audited_at,
    benchmark_cases,
    expert_blocks,
    pipeline_candidates,
    prepare_layer,
    recommendation,
    schedules,
    strategy_candidates,
    trial_candidates,
)


@contextmanager
def marker(roctx, label):
    roctx.roctxRangePushA(label.encode())
    try:
        yield
    finally:
        roctx.roctxRangePop()


def profile_forward(roctx, label, launch, *, isolate_phases=False):
    run_compiled = candidate._run_compiled
    moe_sum = candidate.ops.moe_sum
    phases = iter(("quant", "gate_up", "down"))

    def trace_phase(phase, fn, arguments):
        if isolate_phases:
            torch.accelerator.synchronize()
        with marker(roctx, f"{label}_{phase}"):
            fn(*arguments)
            if isolate_phases:
                torch.accelerator.synchronize()

    def traced_run(*arguments):
        trace_phase(next(phases), run_compiled, arguments)

    def traced_sum(*arguments):
        trace_phase("sum", moe_sum, arguments)

    candidate._run_compiled = traced_run
    candidate.ops.moe_sum = traced_sum
    roctx.roctxProfilerResume(0)
    try:
        with marker(roctx, f"{label}_forward"):
            launch()
            torch.accelerator.synchronize()
    finally:
        roctx.roctxProfilerPause(0)
        candidate._run_compiled = run_compiled
        candidate.ops.moe_sum = moe_sum


def warm_forward(launch, label, dump_root, assemblies):
    if dump_root is None:
        launch()
        return {}
    run_compiled = candidate._run_compiled
    phases = iter(("quant", "gate_up", "down"))
    paths = {}

    def dump_launch(launcher, *arguments):
        phase = next(phases)
        directory = assemblies.setdefault(id(launcher), dump_root / f"{label}_{phase}")
        paths[phase] = str(directory)
        os.environ["FLYDSL_DUMP_DIR"] = str(directory)
        run_compiled(launcher, *arguments)

    try:
        candidate._run_compiled = dump_launch
        launch()
    finally:
        candidate._run_compiled = run_compiled
        os.environ["FLYDSL_DUMP_DIR"] = str(dump_root)
    return paths


def profile_case(name, case, args, roctx, flush, workloads, assemblies):
    if args.routing:
        case = replace(case, routing=args.routing)
    e, h, inter, top_k = case.shape
    gen = torch.Generator().manual_seed(args.seed)
    if case.checkpoint_tp is None:
        layer = next(random_layers(gen, 1, e, h, inter, case.wide_scales))
    else:
        layer = next(
            checkpoint_layers(args.snapshot, [args.layer], case.checkpoint_tp, 0)
        )
    _, s13, _, s2 = layer
    refs = [candidate.w_fold_ref(s13), candidate.w_fold_ref(s2)]
    options = schedules()
    supported = {
        name: options[name]
        for name in args.schedule
        if options[name].supports_shape(h, inter)
    }
    if (
        not supported
        and not args.recommended
        and not (args.pipeline_study or args.strategy_study)
        and args.trial_configs is None
    ):
        raise ValueError(f"no selected configuration supports {case.shape}")
    for rows in args.rows:
        if args.trial_configs is not None:
            chosen = recommendation(rows, case, [refs])
            selected = trial_candidates(chosen, args.trial_configs, h, inter)
        elif args.strategy_study:
            base = recommendation(rows, case, [refs], pipeline_only=True)
            config = recommendation(rows, case, [refs])
            selected = {
                label: variant
                for label, variant in strategy_candidates(base, selected=config).items()
                if label in args.strategy_study
            }
        elif args.pipeline_study:
            base = recommendation(rows, case, [refs], geometry_only=True)
            config = recommendation(rows, case, [refs])
            selected = {
                label: variant
                for label, variant in pipeline_candidates(
                    base, h, inter, selected=config
                ).items()
                if label in args.pipeline_study
            }
        elif args.recommended:
            selected = {"selected": recommendation(rows, case, [refs])}
        else:
            selected = supported
        selected = {
            label: config
            for label, config in selected.items()
            if audited_at(args.audit, name, label, rows, config)
        }
        if not selected:
            raise ValueError(f"no checked schedule supports {name} at {rows} rows")
        x, weights, ids = inputs(rows, h, e, top_k, gen, case.routing)
        out = torch.empty_like(x)
        scratch = torch.empty(
            max(
                candidate.workspace_bytes(rows, top_k, h, inter, config=config)
                for config in selected.values()
            ),
            dtype=torch.uint8,
            device="cuda",
        )
        active_experts = int(ids.unique().numel())
        for schedule, config in selected.items():
            label = f"{name}_{schedule}_m{rows}"
            row_blocks = expert_blocks(ids, e, config.tile_m)
            workloads[label] = {
                "case": name,
                "schedule": schedule,
                "shape": case.shape,
                "rows": rows,
                "routing": case.routing,
                "active_experts": active_experts,
                "row_blocks": row_blocks,
                "padded_rows": row_blocks * config.tile_m,
                "folded": [ref is not None for ref in refs],
                "config": asdict(config),
                "estimated_lds_bytes": config.lds_bytes(h, inter),
            }

            launch = partial(
                candidate.mxfp4_moe,
                x,
                *prepare_layer(layer, config),
                weights,
                ids,
                out,
                scratch,
                *refs,
                config=config,
            )
            workloads[label]["isa"] = warm_forward(
                launch, label, args.dump_root, assemblies
            )
            torch.accelerator.synchronize()
            for _ in range(args.rounds):
                if flush is not None:
                    flush.sum(dtype=torch.int32)
                    torch.accelerator.synchronize()
                profile_forward(
                    roctx, label, launch, isolate_phases=args.isolate_phases
                )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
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
    parser.add_argument("--rows", nargs="+", type=int, default=[65, 512, 2491, 8192])
    parser.add_argument(
        "--schedule",
        choices=schedules(),
        nargs="+",
        default=["default", "swizzled", "swizzled-two-waves"],
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--recommended", action="store_true")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--pipeline-study", choices=PIPELINE_TRIALS, nargs="+")
    study.add_argument("--strategy-study", choices=STRATEGY_TRIALS, nargs="+")
    study.add_argument(
        "--trial-configs", type=Path, help="JSON with overrides of the selected config"
    )
    parser.add_argument(
        "--audit", type=Path, help="profile only schedules with a clean resource audit"
    )
    parser.add_argument("--isolate-phases", action="store_true")
    parser.add_argument(
        "--warm-cache",
        action="store_true",
        help="keep the cache populated between repeats of the same layer",
    )
    parser.add_argument("--layer", type=int, default=20)
    parser.add_argument("--seed", type=int, default=52625)
    parser.add_argument("--dump-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.trial_configs is not None:
        args.trial_configs = json.loads(args.trial_configs.read_text())
    if args.audit is not None:
        args.audit = json.loads(args.audit.read_text())
    cases = benchmark_cases(args.case, args.shape, ("qwen-tp2",))
    if args.snapshot is None and any(case.checkpoint_tp for case in cases.values()):
        parser.error("give --snapshot when profiling checkpoint weights")

    roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    roctx.roctxProfilerPause(0)
    torch.set_num_threads(2)
    flush = (
        None
        if args.warm_cache
        else torch.ones(256 * 1024**2, device="cuda", dtype=torch.uint8)
    )
    workloads = {}
    assemblies = {}
    if args.dump_root is not None:
        os.environ["FLYDSL_DEBUG_DUMP_ASM"] = "1"
        os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
    for name, case in cases.items():
        profile_case(name, case, args, roctx, flush, workloads, assemblies)
        args.out.write_text(json.dumps(workloads, indent=2) + "\n")


if __name__ == "__main__":
    main()
