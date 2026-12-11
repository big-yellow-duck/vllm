# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Build a traffic roofline from scoped R9700 profiler samples."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PEAK_FP8_TFLOPS = 383.0
R9700_BOOST_MHZ = 2920
PEAK_MEMORY_GBS = 640.0
WRITE_REQUESTS = "GL2C_EA_WRREQ_sum"
WIDE_WRITES = "GL2C_EA_WRREQ_64B_sum"
PREPARATION_PHASES = {"expand_gate", "whole_k_tiles", "down_prepare"}


def counter_samples(counters, names):
    dispatches = {}
    check_waves = False
    with counters.open() as f:
        for row in csv.DictReader(f):
            counter = row["Counter_Name"]
            if counter not in (*names, "SQ_WAVES_sum"):
                continue
            check_waves |= counter == "SQ_WAVES_sum"
            key = row["Kernel_Name"], row["Dispatch_Id"]
            sample = dispatches.setdefault(
                key,
                {
                    "time_ns": int(row["End_Timestamp"]) - int(row["Start_Timestamp"]),
                    "wave_count": int(row["Grid_Size"]) // 32,
                },
            )
            sample[counter] = float(row["Counter_Value"])

    samples = defaultdict(list)
    for (kernel, dispatch), sample in dispatches.items():
        if not all(name in sample for name in names):
            raise ValueError(f"incomplete counters for {kernel} dispatch {dispatch}")
        if sample["time_ns"] <= 0:
            raise ValueError(f"invalid timestamps for {kernel} dispatch {dispatch}")
        if check_waves and sample.get("SQ_WAVES_sum") != sample["wave_count"]:
            raise ValueError(f"wave count mismatch for {kernel} dispatch {dispatch}")
        samples[kernel].append(sample)
    return samples


def estimate_write_bytes(samples, kernel):
    if not samples:
        raise ValueError(f"missing write counter samples for {kernel}")
    sizes = []
    for sample in samples:
        total, wide = sample[WRITE_REQUESTS], sample[WIDE_WRITES]
        if not 0 <= wide <= total:
            raise ValueError(f"inconsistent write counters for {kernel}")
        # Each 64-byte request accounts for another 32 bytes.
        sizes.append(32 * (total + wide))
    return statistics.median(sizes)


def phase_cost(tag, reads, writes, *, allow_zero_reads=False):
    fetch = reads[tag]
    if not fetch or (
        not allow_zero_reads and min(row["FetchSize"] for row in fetch) <= 0
    ):
        raise ValueError(f"missing read traffic for {tag}")
    if writes is not None and len(writes[tag]) != len(fetch):
        raise ValueError(f"read and write sample counts differ for {tag}")
    read_bytes = statistics.median(row["FetchSize"] for row in fetch) * 1024
    write_bytes = estimate_write_bytes(writes[tag], tag) if writes is not None else None
    time_ns = statistics.median(row["time_ns"] for row in fetch)
    return time_ns, read_bytes, write_bytes


def collect(workloads, counters, write_counters=None, *, clock_matched_peak=None):
    reads = counter_samples(counters, ("FetchSize",))
    writes = (
        counter_samples(write_counters, (WRITE_REQUESTS, WIDE_WRITES))
        if write_counters is not None
        else None
    )
    output = []
    work_items = json.loads(workloads.read_text())

    def additional_gate_phases(work):
        config = work["config"]
        stages = ()
        gate_pipeline = config["gate_up_pipeline"]
        if gate_pipeline.get("whole_k_chain") or gate_pipeline.get(
            "normalized_bf8_blocks"
        ):
            stages = ("whole_k_tiles", "gate_up_fallback")
        if config.get("gate_weight_cache_experts"):
            stages = ("expand_gate", *stages)
        return stages

    def additional_down_phases(work):
        has_tail = bool(work.get("down_tail_tiles"))
        stages = ("down_tail",) if has_tail else ()
        if work["config"]["down_pipeline"].get("scale_only_exact_down"):
            stages += ("down_prepare", "down_fallback")
            if has_tail:
                stages += ("down_fallback_tail",)
        return stages

    has_preparation = any(additional_gate_phases(work) for work in work_items.values())
    has_down_preparation = any(
        additional_down_phases(work) for work in work_items.values()
    )
    for label, work in work_items.items():
        _, hidden, intermediate, top_k = work["shape"]
        for phase, n, k in (
            ("gate_up", 2 * intermediate, hidden),
            ("down", hidden, intermediate),
        ):
            tag = f"{label}_{phase}"
            if phase == "gate_up":
                extra = additional_gate_phases(work)
            else:
                extra = additional_down_phases(work)
            time_ns, read_bytes, write_bytes = phase_cost(
                tag, reads, writes, allow_zero_reads=bool(extra)
            )
            preparation_ns = 0
            for stage in extra:
                stage_ns, stage_reads, stage_writes = phase_cost(
                    f"{label}_{stage}", reads, writes, allow_zero_reads=True
                )
                if stage in PREPARATION_PHASES:
                    preparation_ns += stage_ns
                time_ns += stage_ns
                read_bytes += stage_reads
                if write_bytes is not None:
                    write_bytes += stage_writes or 0
            traffic = read_bytes + (write_bytes or 0)
            useful = 2 * work["rows"] * top_k * n * k
            padded_rows = (
                work.get("down_padded_rows", work["padded_rows"])
                if phase == "down"
                else work.get("gate_issued_rows", work["padded_rows"])
            )
            issued = 2 * padded_rows * n * k
            intensity = useful / traffic
            memory_roof = PEAK_MEMORY_GBS * intensity / 1000
            output.append(
                {
                    "label": label,
                    "case": work["case"],
                    "schedule": work["schedule"],
                    "rows": work["rows"],
                    "phase": phase,
                    "time_us": time_ns / 1000,
                    "read_mb": read_bytes / 1e6,
                    "read_gbs": read_bytes / time_ns,
                    "write_mb_estimate": write_bytes / 1e6
                    if writes is not None
                    else None,
                    "transfer_gbs": traffic / time_ns,
                    "useful_flop_per_read_byte": useful / read_bytes,
                    "arithmetic_intensity": intensity,
                    "roofline_tflops": min(PEAK_FP8_TFLOPS, memory_roof),
                    "useful_tflops": useful / time_ns / 1000,
                    "issued_wmma_tflops": issued / time_ns / 1000,
                    "useful_fraction": useful / issued,
                }
            )
            if has_preparation:
                output[-1]["gate_preparation_us"] = (
                    preparation_ns / 1000 if phase == "gate_up" else 0.0
                )
            if has_down_preparation:
                output[-1]["down_preparation_us"] = (
                    preparation_ns / 1000 if phase == "down" else 0.0
                )
            if clock_matched_peak is not None:
                output[-1]["clock_matched_roofline_tflops"] = min(
                    clock_matched_peak, memory_roof
                )
    return output


def plot(points, destination, profile_state=None, *, clock_matched_peak=None):
    cases = sorted({point["case"] for point in points})
    rows, columns = math.ceil(len(cases) / 2), min(2, len(cases))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(6.4 * columns, 3.7 * rows),
        squeeze=False,
        layout="constrained",
        sharex=True,
        sharey=True,
    )
    intensity = [point["arithmetic_intensity"] for point in points]
    x = np.geomspace(0.75 * min(intensity), max(1200, 1.25 * max(intensity)))
    styles = {"gate_up": ("Gate/up", "#165e83"), "down": ("Down", "#9b3b23")}
    configs = sorted({point["schedule"] for point in points})
    markers = ("o", "s", "^", "D", "v")
    has_high_traffic = False
    for case, ax in zip(cases, axes.flat):
        ax.loglog(
            x,
            np.minimum(PEAK_FP8_TFLOPS, PEAK_MEMORY_GBS * x / 1000),
            color="#384152",
            linewidth=1.7,
            label="R9700 FP8 / 640 GB/s reference",
        )
        if clock_matched_peak is not None:
            ax.loglog(
                x,
                np.minimum(clock_matched_peak, PEAK_MEMORY_GBS * x / 1000),
                color="#806695",
                linestyle=":",
                linewidth=1.7,
                label=f"FP8 at profiling clock ({clock_matched_peak:.1f} TFLOP/s)",
            )
        for index, schedule in enumerate(configs):
            for phase, (stage, color) in styles.items():
                subset = [
                    p
                    for p in points
                    if (p["case"], p["schedule"], p["phase"]) == (case, schedule, phase)
                ]
                if not subset:
                    continue
                subset.sort(key=lambda p: p["rows"])
                ax.plot(
                    [p["arithmetic_intensity"] for p in subset],
                    [p["useful_tflops"] for p in subset],
                    color=color,
                    marker=markers[index % len(markers)],
                    linestyle="--" if schedule == "baseline" else "-",
                    alpha=0.86,
                    linewidth=1.4,
                    label=f"{stage} · {schedule}",
                )
                above_gddr = [
                    p for p in subset if (p.get("transfer_gbs") or 0) > PEAK_MEMORY_GBS
                ]
                if above_gddr:
                    has_high_traffic = True
                    ax.scatter(
                        [p["arithmetic_intensity"] for p in above_gddr],
                        [p["useful_tflops"] for p in above_gddr],
                        marker="x",
                        color="#202a36",
                        zorder=4,
                    )
                if index == 0:
                    for p in (subset[0], subset[-1]):
                        ax.annotate(
                            str(p["rows"]),
                            (p["arithmetic_intensity"], p["useful_tflops"]),
                            xytext=(4, 5 if phase == "gate_up" else -10),
                            textcoords="offset points",
                            fontsize=8,
                            color=color,
                        )
        ax.set_title(case, loc="left")
        ax.grid(True, which="major", alpha=0.21)
    for ax in list(axes.flat)[len(cases) :]:
        ax.set_axis_off()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if has_high_traffic:
        handles.append(Line2D([], [], marker="x", color="#202a36", linestyle="none"))
        labels.append("GL2 traffic above 640 GB/s")
    axes[0, 0].legend(handles, labels, frameon=False, fontsize=8, loc="lower right")
    traffic = (
        "GL2 read bytes + estimated GL2 write bytes"
        if points[0]["write_mb_estimate"] is not None
        else "GL2 read bytes"
    )
    clocks = (
        f"{profile_state} profiling clocks" if profile_state else "profiling clocks"
    )
    fig.suptitle(f"Expert GEMMs on R9700 under {clocks}")
    fig.supxlabel(f"Useful FLOP / ({traffic})")
    fig.supylabel("Useful TFLOP/s")
    fig.savefig(destination, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", type=Path, required=True)
    parser.add_argument("--read-counters", type=Path, required=True)
    parser.add_argument("--write-counters", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--profile-state", choices=("standard", "peak"))
    parser.add_argument(
        "--engine-clock-mhz",
        type=float,
        help="also report the FP8 ceiling scaled to this measured engine clock",
    )
    args = parser.parse_args()
    clock_matched_peak = None
    if args.engine_clock_mhz is not None:
        if not math.isfinite(args.engine_clock_mhz) or args.engine_clock_mhz <= 0:
            parser.error("--engine-clock-mhz must be positive and finite")
        clock_matched_peak = PEAK_FP8_TFLOPS * args.engine_clock_mhz / R9700_BOOST_MHZ
    points = collect(
        args.workloads,
        args.read_counters,
        args.write_counters,
        clock_matched_peak=clock_matched_peak,
    )
    with args.table.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(points[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)
    plot(points, args.image, args.profile_state, clock_matched_peak=clock_matched_peak)


if __name__ == "__main__":
    main()
