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

PEAK_FP8_TFLOPS = 383.0
PEAK_MEMORY_GBS = 640.0
WRITE_REQUESTS = "GL2C_EA_WRREQ_sum"
WIDE_WRITES = "GL2C_EA_WRREQ_64B_sum"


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


def collect(workloads, counters, write_counters=None):
    reads = counter_samples(counters, ("FetchSize",))
    writes = (
        counter_samples(write_counters, (WRITE_REQUESTS, WIDE_WRITES))
        if write_counters is not None
        else None
    )
    output = []
    for label, work in json.loads(workloads.read_text()).items():
        _, hidden, intermediate, top_k = work["shape"]
        for phase, n, k in (
            ("gate_up", 2 * intermediate, hidden),
            ("down", hidden, intermediate),
        ):
            tag = f"{label}_{phase}"
            fetch = reads[tag]
            if not fetch or min(row["FetchSize"] for row in fetch) <= 0:
                raise ValueError(f"missing read traffic for {tag}")
            if writes is not None and len(writes[tag]) != len(fetch):
                raise ValueError(f"read and write sample counts differ for {tag}")
            read_bytes = statistics.median(row["FetchSize"] for row in fetch) * 1024
            write_bytes = (
                estimate_write_bytes(writes[tag], tag) if writes is not None else None
            )
            traffic = read_bytes + (write_bytes or 0)
            time_ns = statistics.median(row["time_ns"] for row in fetch)
            useful = 2 * work["rows"] * top_k * n * k
            issued = 2 * work["padded_rows"] * n * k
            intensity = useful / traffic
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
                    "roofline_tflops": min(
                        PEAK_FP8_TFLOPS, PEAK_MEMORY_GBS * intensity / 1000
                    ),
                    "useful_tflops": useful / time_ns / 1000,
                    "issued_wmma_tflops": issued / time_ns / 1000,
                    "useful_fraction": useful / issued,
                }
            )
    return output


def plot(points, destination, profile_state=None):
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
    for case, ax in zip(cases, axes.flat):
        ax.loglog(
            x,
            np.minimum(PEAK_FP8_TFLOPS, PEAK_MEMORY_GBS * x / 1000),
            color="#384152",
            linewidth=1.7,
            label="R9700 FP8 / GDDR reference",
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
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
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
    args = parser.parse_args()
    points = collect(args.workloads, args.read_counters, args.write_counters)
    with args.table.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(points[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)
    plot(points, args.image, args.profile_state)


if __name__ == "__main__":
    main()
