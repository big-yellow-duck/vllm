# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Join LDS counters, kernel resource metadata and compiler spill counts."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import regex as re


def assembly_counts(directory):
    assemblies = sorted(Path(directory).glob("*/*.s"))
    if not assemblies:
        raise ValueError(f"missing assembly in {directory}")
    metadata = {}
    for field in ("vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size"):
        values = [
            int(value)
            for f in assemblies
            for value in re.findall(
                rf"^\s*\.{field}:\s*(\d+)", f.read_text(), re.MULTILINE
            )
        ]
        if not values:
            raise ValueError(f"missing {field} in {directory}")
        metadata[field] = max(values)
    return metadata


def verify(workloads_file, counters_file, report):
    workloads = json.loads(workloads_file.read_text())
    counters = defaultdict(lambda: defaultdict(list))
    scratch = defaultdict(list)
    wave_count_error = defaultdict(list)
    with counters_file.open() as f:
        for row in csv.DictReader(f):
            name = row["Kernel_Name"]
            counters[name][row["Counter_Name"]].append(float(row["Counter_Value"]))
            scratch[name].append(int(row["Scratch_Size"]))
            if row["Counter_Name"] == "SQ_WAVES_sum":
                expected = int(row["Grid_Size"]) // 32
                wave_count_error[name].append(
                    abs(float(row["Counter_Value"]) - expected)
                )
    for label, workload in workloads.items():
        case, schedule = workload["case"], workload["schedule"]
        result = report.setdefault(case, {}).setdefault(
            schedule, {"pass": True, "cases": {}, "configs": {}}
        )
        rows = str(workload["rows"])
        checks = result["cases"][rows] = {}
        result["configs"][rows] = workload["config"]
        phases = ("quant", "gate_up", "down")
        gate_pipeline = workload["config"]["gate_up_pipeline"]
        if gate_pipeline.get("whole_k_chain") or gate_pipeline.get(
            "normalized_bf8_blocks"
        ):
            phases += ("whole_k_tiles", "gate_up_fallback")
        if workload["config"].get("gate_weight_cache_experts"):
            phases += ("expand_gate",)
        has_tail = bool(workload.get("down_tail_tiles"))
        if workload["config"]["down_pipeline"].get("scale_only_exact_down"):
            phases += ("down_prepare", "down_fallback")
            if has_tail:
                phases += ("down_fallback_tail",)
        if has_tail:
            phases += ("down_tail",)
        if not workload["config"]["fuse_down_reduce"]:
            phases += ("sum",)
        for phase in phases:
            tag = f"{label}_{phase}"
            bank = counters[tag].get("LDSBankConflict")
            occupancy = counters[tag].get("OccupancyPercent")
            if not bank or not occupancy or not max(occupancy):
                raise ValueError(f"counter attachment not verified for {tag}")
            isa = workload["isa"].get(phase)
            metadata = assembly_counts(isa) if phase != "sum" else {}
            check = {
                "dispatches": len(bank),
                "max_lds_bank_conflict_pct": max(bank),
                "max_scratch_bytes": max(scratch[tag]),
                **metadata,
            }
            if tag in wave_count_error:
                if len(wave_count_error[tag]) != len(bank):
                    raise ValueError(f"incomplete wave counts for {tag}")
                check["max_wave_count_error"] = max(wave_count_error[tag])
            clean = all(
                not value for name, value in check.items() if name != "dispatches"
            )
            checks[phase] = {"pass": clean, **check}
            result["pass"] &= clean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("WORKLOADS_JSON", "COUNTERS_CSV"),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for workloads_file, counters_file in args.profile:
        verify(workloads_file, counters_file, report)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for case, schedules in report.items():
        for schedule, record in schedules.items():
            faults = [
                (rows, phase)
                for rows, checks in record["cases"].items()
                for phase, check in checks.items()
                if not check["pass"]
            ]
            print(f"{case} {schedule} {'PASS' if record['pass'] else faults}")


if __name__ == "__main__":
    main()
