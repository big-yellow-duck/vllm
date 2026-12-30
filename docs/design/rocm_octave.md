# Octave KV: a 3-bit KV cache for ROCm

`ROCM_OCTAVE` is an attention backend for AMD GPUs that keeps the KV cache of
decoder layers at 3-4 bits per value, with native HIP kernels on RDNA3,
CDNA3, and RDNA4. Select it with `--kv-cache-dtype octave_k3v3_compact`,
`octave_k3v3` or
`octave_k3v4` (the backend is picked from the cache dtype;
`--attention-backend ROCM_OCTAVE` also works). The name comes from the 3-bit
codes: each one indexes an eight-level codebook.

## Why it exists

Long-context serving on AMD GPUs is bounded by KV-cache memory long before it
is bounded by compute. The existing options on ROCm were:

- fp16/bf16 KV (`TRITON_ATTN`, `ROCM_ATTN`): 16 bits per value.
- fp8 / int8 per-token-head: 8 bits per value.
- `TURBOQUANT`: 3-4 bits per value, but its kernels are Triton (store and
  decode) and its prefill goes through FlashAttention; it does not support the
  fused multi-step MTP draft.

Octave KV targets the same bit budget as TurboQuant with HIP kernels written for
the AMD matrix instructions (WMMA on RDNA3 and RDNA4, MFMA on CDNA3),
reading the packed cache directly in decode, and with
multi-token verification (MTP / speculative decoding) as a first-class case.

## Supported models

All three architectures support heads of size 256 with 64 rotary dimensions
(`partial_rotary_factor = 0.25`), as used by the Qwen3-Next, Qwen3.5,
Qwen3.6 and Qwen3.8 families.

On gfx1100, gfx1151 and RDNA4, dense attention supports heads of size 128 with
a configured rotary width of 128, including the interleaved RoPE and NoPE
layers of Muse Glimmer 1.5. The backend accepts full or sliding attention
and a uniform causal or bidirectional mask per batch. The original D256
kernels on RDNA3 and CDNA3 require causal full attention. ALiBi, attention
sinks, attention soft-capping and encoder attention are unsupported.
The RDNA4 sparse QSA path still requires D=256/RoPE=64.

RDNA3 and CDNA3 D256 decode support GQA groups of 1, 2, 4, 6, or 8 query
heads per KV head. The dense D128 adapter on RDNA4, gfx1100 and gfx1151 also
has a generic kernel for other positive integer ratios. The ratio is computed
per GPU.
For example, Qwen3.5-122B-A10B has 32 query heads and 2 KV heads. TP=2 gives
a local ratio of 16, which RDNA4 can handle. TP=4 gives a local ratio of 8,
which all three tiers support.

## Format

Each (token, KV head) occupies one slot. Random sign flips and a
Walsh-Hadamard transform rotate V over the entire head before 3-bit or
4-bit quantization. K has two layouts.

- **Block K** (`octave_k3v3`, `octave_k3v4`) rotates and scales independent
  64-dimensional blocks. D256 uses 4 bits for the first block and 3 for the
  remaining three. D128 uses 4 bits for both blocks, including the target's
  NoPE layers. This keeps one layout across layers. The model applies any
  positional rotation before the cache write.
- **Compact K** (`octave_k3v3_compact`) rotates the whole head like V and
  uses 3 bits per dimension with one scale. Slots align to 4 bytes.

| D128 cache | K bytes | V bytes | FP16 scales | Total bytes including padding |
| --- | ---: | ---: | ---: | ---: |
| `octave_k3v4` | 64 | 64 | 3 | 136 |
| `octave_k3v3` | 64 | 48 | 3 | 120 |
| `octave_k3v3_compact` | 48 | 48 | 2 | 100 |

D256 uses the following byte offsets.

| Bytes (block K) | Content |
| --- | --- |
| `[0, 32)` | K RoPE block, 4-bit codes |
| `[32, 104)` | K NoPE blocks, 3-bit codes |
| next `256·v/8` | V, `v`-bit codes |
| next 10 | fp16 scales (K blocks 0-3, V) |

| Bytes (compact K) | Content |
| --- | --- |
| `[0, 96)` | K, 3-bit codes |
| `[96, 192)` | V, 3-bit codes |
| `[192, 196)` | fp16 scales (K, V) |

| Cache dtype | Slot bytes | Bits per value |
| --- | --- | --- |
| `octave_k3v3_compact` | 196 | 3.06 |
| `octave_k3v3` | 216 | 3.38 |
| `octave_k3v4` | 248 | 3.88 |

For reference, `turboquant_3bit_nc` uses 198 bytes and `turboquant_k3v4_nc`
230.

After the rotation the coordinates are close to Gaussian, so each code
indexes the Lloyd-Max codebook of N(0, 1) for its width, stored as int8
(`LUT` in the reference): a code `c` of a block with scale `s` stands for
`LUT[c] · s / 64`. The scale is chosen so that `x · x̂ = |x|²`. A
least-squares fit minimizes the reconstruction error but shrinks every
reconstructed vector (by about 3% at 3 bits), which flattens the softmax and
scales down the attention output; at 380k tokens it cost 2-3× more NLL than
this scale, at the same size. The quantizer is dynamic: no calibration, no per-model
dictionaries. The kernels map four codes to their int8 values with one
`v_perm_b32` (two for 4-bit codes), so the codebook costs nothing in
bandwidth and the dot products stay integer. The byte layout's source of
truth is the PyTorch reference in `vllm/v1/attention/ops/rocm_octave.py`.

Why these layouts: measured on real Q/K/V of Qwen3.8-27B (32k tokens, every
full-attention layer, attention-output error), both K layouts sit on the same
bytes-versus-error curve, about 25-30% below TurboQuant at equal size; block
K reaches the 4-bit rotary block, compact K the smallest slot. Rotating the
rotary block alone at 3 bits does not work (one layer reaches 32% error);
rotating it with the rest of the head does. Moving bits between K and V or
weighting K channels by query energy did not help at a fixed size. The int8
codebook loses nothing against the floating-point one.

Attention runs in the rotated space: the query is rotated like K and the
output is rotated back once per query. The rotations are orthogonal, so the
scores are those of the unrotated vectors.

## Kernels and data flow

| Step | Kernel | File |
| --- | --- | --- |
| Cache write | `octave_cache_store`: one wave per slot, rotate + quantize + pack | `csrc/attention/octave_attn.cu` |
| Decode / MTP verify (≤128 query tokens per request) | `octave_decode`: split-KV; WMMA tier on gfx11, portable dot4 tier elsewhere; consecutive query tokens of a request share each K/V read | `octave_decode_wmma_rdna3.cu`, `octave_attn.cu` |
| Split reduce + inverse V rotation | `reduce_kernel` | `octave_attn.cu` |
| Prefill | `octave_prefill`: phase 1 reads the cached prefix from the packed cache (int8 WMMA for QK with per-segment scales, fp16 WMMA for PV), phase 2 attends to the chunk's own unquantized K/V and merges | `octave_prefill_rdna3.cu` |
| Q/K/V chunk rotation for prefill | `octave_rotate` | `octave_attn.cu` |
| Codebooks (`v_perm_b32` tables) and byte layout | — | `octave_format.cuh` |

The metadata builder builds, on the device and without host syncs, the
per-query request and causal-length maps the kernels index by. They are what
makes MTP verification batches (several query tokens per request, each with
its own causal length) work without special cases, and they give cudagraph
padding queries a K length of 0.

## Architecture contract

Octave cache and attention kernels use native HIP or FlyDSL. An architecture
without a required kernel is rejected at startup with an error naming what
is missing. The kernels in this tree use HIP. A FlyDSL kernel
(for example a CDNA prefill) must keep the same signature and semantics, pass
the same tests, and report a clear error when `flydsl` is not installed.

`ROCM_OCTAVE` selects the native implementation for RDNA3, CDNA3, or RDNA4.
Runtime testing covers `gfx1100`, `gfx1151`, `gfx942` (MI300), `gfx1201` and
`gfx1200`. CMake builds the RDNA3/CDNA3 sources and registers
their ops for builds including `gfx1100`, `gfx1150`, `gfx1151` or `gfx942`. For other
targets in the same build, those architecture-specific kernels compile as
empty stubs. Kernel dispatch identifies other RDNA3 targets as unvalidated.

| Piece | gfx1100 (RDNA3) | gfx942 (CDNA3 / MI300) | gfx1201/gfx1200 (RDNA4) |
| --- | --- | --- | --- |
| int8 dot4 | `v_dot4_i32_iu8` | `v_dot4_i32_i8` | Signed `sudot4` |
| Cache store, reduce, rotate | portable | portable (decode reduce: gfx942 kernel) | Native HIP |
| Decode | WMMA | MFMA (`v_mfma_i32_16x16x32_i8`) | WMMA and scalar kernels |
| Prefill | WMMA | MFMA | Streamed WMMA, FP16-expanded WMMA, and packed HIP |

For gfx1100, gfx1151 and RDNA4, CMake compiles the shared D128 kernels in
`csrc/attention/octave_rdna4/` into the same `_C` extension. Only RDNA4
builds the D256 kernels from this directory. The kernels use the same Octave
cache formats and causal metadata. Dense prefill selects a path based on
the chunk size, prefix length, query/head tiling, and available workspace.
RDNA4 D256 streamed prefill reads the packed prefix directly. Expanded
prefill unpacks the prefix for reuse across query positions. The packed
path can run with one split and no split scratch. The metadata builder
reserves shared workspace before graph capture. RDNA4 also provides
packed sparse attention for QSA.

For D128, gfx1151 uses the gfx1100 WMMA layout with its own split schedule. The
K3V3 prefill kernel reads the query safety mask from shared memory to avoid
spilling a scalar register on gfx1151.

For D256, gfx1151 and gfx1150 run the gfx1100 WMMA kernels. gfx1151 matches
gfx1100's register file (1536 VGPRs per SIMD) and compiles them unchanged.
gfx1150 has 1024 VGPRs per SIMD (160 per wave for a 24-wave prefill block),
so block-K `prefix_attn` narrows its PV LDS lookahead (`DEPV = 2`) on
`gfx1150` to keep zero scratch spills across all prefill formats. gfx1152 and gfx1153 are not
enabled.

The portable dot4 decode stays as the reference tier the tests compare the
native tiers against.

To add an architecture:

1. Implement `octave_prefill` for it, in HIP or FlyDSL (same signature and semantics as
   `octave_prefill_rdna3.cu`: phase-1 partials over the packed prefix, phase-2
   chunk attention and merge, rotated space in and out).
2. Add a decode tier, or validate the portable dot4 kernel there.
3. Add the architecture to the CMake guard, to `_kernel_tier` and
   `supports_compute_capability` in
   `vllm/v1/attention/backends/rocm_octave_attn.py`, and to the test gate.
4. Run `tests/kernels/attention/test_rocm_octave.py`: every kernel is checked
   against the PyTorch reference, and `test_decode_matches_reference` runs
   both the fast and the portable decode tier.

### D128 grouped decode and tiled prefill

The build compiles the packed attention templates in `geometry.hip`
separately for each supported head dimension. Grouped decode and tiled
prefill share the D128 WMMA operations in `geometry_128.hip`. D256 dense
attention and sparse QSA compile together in `geometry_256.hip`.

At runtime `ops.cu` selects a launch from the attention geometry, mask,
batch shape and available workspace. The general packed path handles
other supported head counts and formats.

For D128 `octave_k3v4` with 32 query heads and split workspace, grouped
decode uses two layouts.

| Mask | KV heads | Work per wave | Waves per workgroup |
| --- | ---: | --- | --- |
| Causal, RDNA4 | 2 | 16 heads of one query | 1, 8 or 16 |
| Causal, gfx1100 and gfx1151 | 2 | 16 heads, half the channels for direct decode | 2 or 8 |
| Bidirectional | 8 | 4 heads each of four queries | 4 |

Up to 16 positions share one unpacked K/V tile. For a full 16-position
causal block on RDNA4, eight waves load K and eight load V. Uneven grids
and both gfx11 targets use eight waves per block. Below eight tokens per request on
average, causal decode feeds K directly into WMMA and bidirectional
decode uses the general packed path.
When a tile crosses a request boundary, the kernel processes each
consecutive run separately. Padding produces empty partials without a page
lookup.

The block reads only the union of visible keys and masks the scores of
each query independently. Page indices remain absolute. For
position `p` and window `W`, the first visible key is `max(0, p-W+1)`.
Causal attention ends at `p`. Bidirectional attention can read through
`min(sequence_length-1, p+W-1)`. Full attention has no left bound beyond
the start of the request.

The verification kernel partitions the prefix in units of 16 keys. It
prefetches two tiles for grouped causal blocks and one for bidirectional
blocks. For a single 16-token request, both gfx11 targets use 12 splits
through 8K capacity and 24 through 16K. Keeping this reduction order
preserves speculative acceptance on short Glimmer requests. Above 16K,
gfx1151 sizes the grid for 20 workgroup processors, using 15 splits for
both the target and assistant. Above 64K, the target uses 30 splits
and the assistant keeps 15. On gfx1100, the grid covers 48 workgroup
processors with 24 splits through 64K and 48 above that.

The lanes decode the two nibble planes of each packed word and transpose V in
shared memory. Direct decode uses a single wave on RDNA4. On gfx11,
two waves divide K at its 64-channel scale boundary. Each wave rotates
its half of the query in registers, so direct decode skips the separate
query rotation launch. The waves add their QK contributions in shared
memory and accumulate separate halves of V. Each gfx11 half-wave
supplies the same 16 WMMA inputs. Alternating
output rows keep even and odd probabilities in separate half-waves, so
the V transpose places tokens in the same order. The graph can reserve
up to 256 splits and choose the active count from the live sequence length
on the GPU. On gfx1151, direct decode caps the active count at 32 splits
through 4,096 tokens and 60 beyond that, limiting FP32 merge traffic.
On gfx11 each lane writes its FP32 partials contiguously.
The last kernel restores channel order during the merge and inverts the
value rotation once per row.

For longer causal prefills with two KV heads and 32 query heads, a
staging kernel restores packed prefix rows to the original basis and
appends the current unquantized K/V chunk. The two matrices share an
FP16 workspace in WMMA operand order. Each gfx11 wave retains a full
query fragment across tiles and reads both halves of K and V from LDS.
A sliding layer stages at most `W-1` prefix rows plus the chunk. Each
staging buffer costs 1,024 bytes per position, rounded to 32 positions.
Buffers are reused across requests within the shared workspace budget.
Small chunks and calls that cannot fit one buffer use the packed path.
The persistent page format is unchanged.

Normalized queries can have large individual components. The D128
kernel checks the magnitude of the rotated query used with packed keys.
For raw keys, large FP16 and BF16 query values that fit FP16 can be used
directly with FP32 accumulation. Rows outside the supported numerical range
are recomputed in FP32. On gfx11, the tiled prefill checks 16 heads per
workgroup. If one or more heads need repair, all 16 waves partition the
visible keys of each flagged row and merge the FP32 results in LDS. This
avoids leaving a single wave to scan a long prefix.

## Results

### Capacity

**RDNA3 (gfx1100).** 4× RX 7900 XTX, Qwen3.8-27B W4A16, tensor
parallel 4, MTP k=3, 8 GB of KV cache per GPU.

| KV cache | Tokens that fit |
| --- | --- |
| fp16 | TBD |
| `turboquant_k3v4_nc` | 1,790,625 |
| `octave_k4v4` | 1,402k |
| `octave_k3v3` | 1,679k |

**RDNA4 (gfx1201).** 2× Radeon AI PRO R9700, Qwen3.8-27B-FP8 with BF16
activations, tensor parallel 2, and a fixed KV-cache budget of 8,393,906,176
bytes per GPU. The server used a 65,536-token model limit, a batch limit of
8,192 tokens, and a limit of 256 sequences. Token capacity is the engine's
startup estimate for the model's attention and recurrent-state cache.

| KV cache | Engine KV capacity (tokens) |
| --- | ---: |
| BF16 (Triton attention) | 228,631 |
| FP8 (segmented attention) | 419,430 |
| `octave_k3v4` | 707,788 |
| `octave_k3v3` | 793,713 |
| `octave_k3v3_compact` | 854,589 |

### Speed

#### Glimmer D128 on gfx1100

One RX 7900 XTX, 32 query heads, two KV heads, BF16 activations,
`octave_k3v4` and shuffled 16-token pages. The benchmark normalizes
Q and K and multiplies Q by 3.87 as in Glimmer. The table shows median HIP
graph time per attention layer in microseconds. It includes staging and
split reduction and excludes cache writes. Each context includes the
query tokens.

| Full context | Decode, 1 token | Verify, 16 tokens | Prefill, 1,024 tokens |
| ---: | ---: | ---: | ---: |
| 2,048 | 8.5 | 21.1 | 335 |
| 32,768 | 24.0 | 155 | 6,444 |
| 262,144 | 131 | 1,064 | 52,249 |

With a 2,048-token sliding window at 262,144 tokens, the same calls
took 8.0, 19.6 and 468 microseconds. These are repeated calls over the
same pages. End-to-end generation also includes weight projections and
other model operations.

#### Glimmer D128 on gfx1151

On a Radeon 8060S with ROCm 10, the same target workload uses shuffled
256-token pages to match Glimmer with DFlash2. Times are the median of
three runs of the HIP graph benchmark in microseconds per layer.

| Full context | Decode, 1 token | Verify, 16 tokens |
| ---: | ---: | ---: |
| 32,768 | 39.6 | 325 |
| 131,072 | 150 | 1,311 |
| 262,144 | 329 | 2,555 |

At 32,768 tokens, a 1,024-token tiled prefill took 16.2 milliseconds.
With a 2,048-token sliding window, it took 1.16 milliseconds.

#### Serving benchmarks

TBD: `vllm bench serve` (random prompts, no prefix reuse) TTFT and TPOT at
8k / 32k / 100k / 380k input, and per-layer kernel times from
`benchmarks/attention_benchmarks`.

### Quality

TBD: GSM8K (`tests/evals/gsm8k/gsm8k_eval.py`, 1319 questions, 5-shot,
temperature 0.6) and next-token NLL over a 380k-token document.

## Reproducing

```bash
vllm serve Qwen/Qwen3.8-27B --kv-cache-dtype octave_k3v4 ...
pytest tests/kernels/attention/test_rocm_octave.py
python benchmarks/attention_benchmarks/benchmark.py \
    --backends ROCM_OCTAVE --kv-cache-dtype octave_k3v4 \
    --model Qwen/Qwen3.8-27B --head-dim 256 --num-q-heads 6 --num-kv-heads 1 \
    --batch-specs q1s100k q4s100k q2ks100k
```

### D128 dense attention on gfx1100, gfx1151 and RDNA4

For a supported D128 decoder, pass `--attention-backend ROCM_OCTAVE`
and `--kv-cache-dtype octave_k3v4`. For a compatible DFlash2 assistant,
also set `"attention_backend": "ROCM_OCTAVE"` in `--speculative-config`.
Check the backend summaries for both models at startup. The choice of KV
format is independent of the loader required by the checkpoint weights.

To test a 262,144-token cached prefix, set `--max-model-len 266240`
to leave 4,096 positions for the suffix and generated tokens. With prefix
caching enabled, requests sharing a history can reuse full-attention pages.
Independent histories require separate KV capacity.

For the text-only Muse Glimmer 1.5 INT4 checkpoint, use one GPU with
BF16 activations. The optional DFlash2 assistant uses the same packed
weight layout. This example retains sliding-window checkpoints every
8,192 tokens so a request with a different suffix can reuse a long prefix.

```bash
vllm serve meta-models/Muse-Glimmer-1.5-30B-INT4 \
    --dtype bfloat16 --limit-mm-per-prompt '{"image":0,"video":0}' \
    --attention-backend ROCM_OCTAVE --kv-cache-dtype octave_k3v4 \
    --block-size 64 --max-model-len 266240 --max-num-batched-tokens 4096 \
    --max-num-seqs 2 --enable-chunked-prefill --enable-prefix-caching \
    --prefix-cache-retention-interval 8192 --gpu-memory-utilization 0.93 \
    --enforce-eager \
    --speculative-config '{"method":"dflash","model":"meta-models/Muse-Glimmer-1.5-30B-INT4-assistant","num_speculative_tokens":15,"attention_backend":"ROCM_OCTAVE"}'
```

To measure the target, run
`python benchmarks/kernels/benchmark_rocm_octave_d128.py --glimmer --check`.
The check compares sampled rows to FP32 attention over the same packed
cache. Add `--window 2048` for sliding layers or `--page 256` for the
target page size with DFlash2. For the assistant, run
`python benchmarks/kernels/benchmark_rocm_octave_d128.py --draft --query 16 --window 2048 --page 64 --check`.
