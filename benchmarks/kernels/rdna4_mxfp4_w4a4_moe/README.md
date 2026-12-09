# RDNA4 W4A4 MXFP4 MoE prefill

This branch refactors and tunes the gfx1201 FlyDSL MoE prefill kernels from
[vLLM PR #72625](https://github.com/vllm-project/vllm/pull/72625) at
`71256f53b9d476574b9b32443079523bb8805157`. The paired replay comparison
uses the [archived prefill implementation](results/roofline-next/prior-source.tar.gz)
from before the final roofline tuning pass. The profiling runs compare both
schedules in the branch's kernel source.

## Iterative tuning

The `ca885a6` checkpoint compares with `89bf17d` on two R9700s. Ordinary-clock graph
latency fell **4.02%** across the original 54 shape and length pairs. The
36 configurations that changed improved **5.94%** on a geometric mean.
The second card and an alternate routing sweep each reproduced a **4.05%**
reduction. The checkpoint cases use rank-0 Qwen4 TP1, TP2, and TP4 weights.
All graph runs use generated activations and routes.

The selector packs gate/up scales for selected short prompts, reuses
pre-expanded FP8 activations and interleaves independent WMMA chains on
selected dense shapes, and chooses down groups from the column-tile
divisors. K64 chunks extend the supported expert geometries. With
synthetic weights on the 2,880 × 704 geometry at 192 rows, five down
groups lowered latency by **32.3%** against a single K64 down group.

| Projection | Rows | Published → tuned |
| --- | ---: | ---: |
| Qwen4 TP2 gate/up GL2 read requests | 512 | 376.7 → 248.3 MB |
| Qwen4 TP2 gate/up useful throughput | 8,192 | 94.4 → 100.7 TFLOP/s |
| Odd-K down useful throughput | 2,491 | 62.1 → 71.5 TFLOP/s |

The chart uses GL2 read requests and estimated GL2 write requests with
R9700 FP8 and GDDR reference lines. The 153 targeted tests passed.
Eager outputs and changed-input graph replays matched bitwise. The
resource audit covered 504 selected dispatches across 84 shape and length
combinations, with zero VGPR spills, SGPR spills, scratch bytes, and
measured LDS bank conflicts.
[Paired timing data](results/roofline-iterative/latency.csv) ·
[Roofline](results/roofline-iterative/roofline.png) ·
[Roofline point data](results/roofline-iterative/roofline.csv)

### Dense down follow-up

For folded Qwen4 TP4 geometry, the selector removes the terminal down
prefetch and publish step from 4,096 rows onward. TP2 uses the counted
K32 loop with the terminal step removed from 2,048 through 6,144 rows.
Across both routing patterns, the warm graph gains **0.47–0.97%** on TP2
and **0.94–1.68%** on TP4 against `ca885a6`.

| Down projection | Rows | Baseline → selected useful TFLOP/s |
| --- | ---: | ---: |
| Qwen4 TP2 | 4,096 | 62.7 → 65.8 |
| Qwen4 TP4 | 8,192 | 38.2 → 39.6 |

All 20 paired results match bitwise. The 60 selected dispatches report
zero register spills, scratch bytes, and measured LDS bank conflicts.
The 153 targeted tests pass. The original 54-point replay averages
**4.10%** lower graph latency against `89bf17d`.
[Paired timing data](results/roofline-iterative/dense-down-latency.csv) ·
[Roofline](results/roofline-iterative/dense-down-roofline.png) ·
[Roofline point data](results/roofline-iterative/dense-down-roofline.csv)

## Results

The ordinary-clock benchmark ran on AMD Radeon AI PRO R9700 cards. It covers
nine MoE shapes at six total prefill row counts from 65 to 8,192. Qwen4 TP1,
TP2, and TP4 use rank-0 checkpoint shards. Each graph uses synthetic BF16
activations and expert routes and times routing alignment, quantization, and
both expert projections. The comparison shares output and scratch buffers
and checks output bits in eager execution and after changing inputs and routes
in the captured graph.

The geometric-mean latency reduction was **0.77% over all 54 pairs** and
**1.62% over the 26 pairs with a changed schedule**. All 26 improved. The
remaining pairs used the earlier schedule and measured within 0.74%.
[TP2, TP4, and two synthetic shapes](results/roofline-next/archived-a.json) ·
[TP1 and four synthetic shapes](results/roofline-next/archived-b-isolated.json)

| Checkpoint shard | 512 rows | 2,491 rows | 4,096 rows | 8,192 rows |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 TP4 latency reduction | 4.17% | 3.22% | 1.97% | 6.06% |
| Qwen4 TP2 latency reduction | Earlier schedule | 1.14% | 1.62% | 1.29% |
| Qwen4 TP1 latency reduction | Earlier schedule | 0.57% | 0.50% | 0.76% |

All 54 benchmark cases matched bitwise. The isolated kernel suite passed
126 tests, with two backend-selection cases deselected. The profiler audit
found zero VGPR spills, SGPR spills, scratch bytes, or measured LDS bank
conflicts across 324 selected quantizer and GEMM dispatches.
[Test log](results/roofline-next/pytest-selected-full.log) ·
[Resource audit](results/roofline-next/profile/health-final.json) ·
[Counter samples](results/roofline-next/profile/final_counter_collection.csv)

## Roofline

![Before-and-after prefill roofline on an R9700](results/roofline-next/roofline-before-after.png)

The roofline covers Qwen4 TP2 and TP4, odd-K, and wide-intermediate shapes
at 65, 512, 2,491, and 8,192 rows. Arithmetic intensity uses useful matmul
FLOPs, `FetchSize` read bytes, and write bytes estimated from the GL2
request counters. For each cold-cache sample, the benchmark scans a 256 MiB
buffer before the forward. The read and write passes use standard profiling
clocks. The reference roof uses the R9700's published 383 TFLOP/s FP8 and
640 GB/s memory ceilings. [Point data](results/roofline-next/roofline-before-after.csv) ·
[R9700 specifications](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html)

| Shape and projection | Rows | Useful FLOP/byte | Useful TFLOP/s |
| --- | ---: | ---: | ---: |
| TP2 gate/up | 65 | 3.7 → 3.7 | 0.99 → 1.00 |
| TP2 gate/up | 8,192 | 660 → 660 | 61.5 → 62.6 |
| TP2 down | 8,192 | 163 → 163 | 28.8 → 28.9 |
| TP4 down | 512 | 46.7 → 61.9 | 8.9 → 10.5 |
| TP4 down | 8,192 | 90.4 → 88.3 | 15.4 → 14.8 |
| Odd-K gate/up | 8,192 | 1,422 → 1,420 | 64.6 → 66.8 |
| Wide-intermediate down | 8,192 | 382 → 384 | 53.4 → 57.6 |

Sparse TP2 gate/up at 65 rows reads about 294 MB with 15% useful WMMA row
slots. At large row counts, gate/up selects one exact FP8 decode table per
K32 activation block. The TP2 gate/up point gains throughput at nearly the
same traffic. Down packs each lane's BF16 values into one vector store and
keeps the top-k reduction fused. Starting at 512 rows the TP4 geometry uses
eight column groups, which halves the serial column tile count per group.
At 512 rows the TP4 down stage reads 32.7 MB, down from 43.8 MB.

At 8,192 rows, the TP4 down stage measured 913 → 813 µs in a warm trace at
ordinary clocks and 2,229 → 2,321 µs in the warm-cache counter pass at
fixed profiling clocks. The selector follows the paired ordinary-clock
graph results. A standalone reducer and a route-interleaved slot layout
both increased latency on the long Qwen4 cases.
[Ordinary-clock trace](results/roofline-next/profile/normal-trace_kernel_trace.csv) ·
[Warm-cache reads](results/roofline-next/roofline-warm-reads.csv) ·
[Eight-group trial](results/roofline-next/groups.json) ·
[Separate reducer trial](results/roofline-next/split.json) ·
[Interleaving trial](results/roofline-next/interleave.json)

## Reproduce

Run from this directory in the fork. The plot can be rebuilt from the saved
counters on a CPU.

```bash
review=results/roofline-next
out=results/reproduced
mkdir -p "$out"

uv run --no-project --isolated --with matplotlib --with numpy python roofline.py \
  --workloads "$review/profile/after-read-workloads.json" \
  --read-counters "$review/profile/after-read_counter_collection.csv" \
  --write-counters "$review/profile/after-write_counter_collection.csv" \
  --image "$out/roofline.png" --table "$out/roofline.csv"
```

The GPU runner uses a pinned nightly image with ROCm 10.1, PyTorch 2.14.0,
and FlyDSL 0.5.3. Set `QWEN4_MODEL_STORE` to the local Hugging Face cache
root if it differs from the default. The recorded runs used checkpoint
snapshot `3a6923b99623cdad0d42ad68935a7fbc7d85cce5`.
[Qwen4-35B-A3B-Quark-MXFP4](https://huggingface.co/amd/Qwen4-35B-A3B-Quark-MXFP4)

```bash
snapshot=/models/models--amd--Qwen4-35B-A3B-Quark-MXFP4/snapshots/3a6923b99623cdad0d42ad68935a7fbc7d85cce5
export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
common=(--strategy-study selected --snapshot "$snapshot" --rows 65 192 512 2491 4096 8192
        --rounds 9 --seed 8301 --previous-source "$review/prior-source.tar.gz"
        --audit "$review/profile/health-final.json")

./run-gpu.sh tune.py "${common[@]}" --case qwen-tp2 qwen-tp4 narrow-intermediate odd-k \
  --out "$out/archived-a.json"
./run-gpu.sh tune.py "${common[@]}" \
  --case wide-intermediate qwen-tp1 wide-hidden wide-scales two-wave-alignment \
  --out "$out/archived-b.json"
./run-gpu.sh --quark-jit run-prefill-tests.py --decode-op \
  -q --noconftest -p no:cacheprovider -k 'not batch_invariant_mode'
```

For fresh counter captures, set `render_node` to the DRM render node
corresponding to the single GPU selected above. The read and write
counter sets run in separate passes.

```bash
render_node=/dev/dri/renderD128
profiler_dir="/work/benchmarks/kernels/rdna4_mxfp4_w4a4_moe/$out"

collect_counters() {
  local label=$1 counters=$2
  shift 2
  uv run --no-project --isolated python with_profiling_clocks.py "$render_node" \
    ./run-gpu.sh --profile --selected-regions --kernel-trace --kernel-rename \
    --kernel-include-regex 'mxfp4_moe|_quant|_gate_up|_down' \
    -f csv -d "$profiler_dir" -o "$label" --pmc "$counters" -- \
    python profile_moe.py --snapshot "$snapshot" --strategy-study baseline selected \
    --isolate-phases --out "$out/$label-workloads.json" "$@"
}

cases=(--case qwen-tp2 qwen-tp4 odd-k wide-intermediate --rows 65 512 2491 8192 --rounds 3)
collect_counters read 'FetchSize SQ_WAVES_sum' "${cases[@]}"
collect_counters write 'GL2C_EA_WRREQ_sum GL2C_EA_WRREQ_64B_sum SQ_WAVES_sum' "${cases[@]}"
collect_counters audit 'LDSBankConflict OccupancyPercent SQ_WAVES_sum' \
  --case qwen-tp2 qwen-tp4 narrow-intermediate odd-k wide-intermediate qwen-tp1 \
         wide-hidden wide-scales two-wave-alignment \
  --rows 65 192 512 2491 4096 8192 --rounds 2 --dump-root "$profiler_dir/isa"
./run-gpu.sh audit_profiles.py --profile "$out/audit-workloads.json" \
  "$out/audit_counter_collection.csv" --out "$out/health.json"
```
