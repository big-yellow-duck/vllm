# Opt-in RDNA BF16 worker extension

The [worker](./__init__.py) uses the existing ROCm linear operator and its fake implementation during vLLM compilation. It installs a PyTorch CUDA implementation inside the worker after device initialization. A process can have one active extension on its current GPU. The vLLM worker hook (`vllm/v1/worker/worker_base.py#L428`) supports this in the local checkout at `a9c3784937`. Launching without this extension leaves the stock registration in place.

Make the directory containing `integration/`, `hc_gated/`, `shared_mlp/`, `fp32_head/`, `sweep_shapes.csv` and all three `lab*` directories importable on every worker. Keep them together. With the usual serving options, add `--worker-extension-cls integration.RDNAWorker`. Offline use takes `worker_extension_cls="integration.RDNAWorker"` in `LLM`. A fresh worker reads new route files on startup.

## Public API and epilogue guards

Use [integration.backend](backend.py) to inspect the packaged tables at setup time. The query runs on CPU and needs no installed worker. It returns the union of measured epilogues for an operation when the shape is omitted. Pass a per-rank shape tuple to check a specific route. The default mode is graph capture. Query eager routes separately.

```bash
python -m integration.backend gfx1201
python -m integration.backend gfx1100 --eager
python -m integration.backend gfx1201 --operation shared_mlp --shape 2048 1024 2048 2048
```

```python
from integration.backend import supported_epilogues, supports_epilogue

shape = (4, 512, 2048, 2048)
assert supported_epilogues("gfx1201", "shared_mlp", shape) == (
    "swiglu_sigmoid", "row_scale"
)
assert not supports_epilogue("gfx1201", "linear", "swiglu_sigmoid", shape)
assert not supports_epilogue("gfx1201", "shared_mlp", "row_scale", shape, eager=True)
```

| Operation | Epilogue identifiers | Entry point |
|---|---|---|
| `vllm` | `none` | Registered ROCm unquantized GEMM |
| `linear` | `none`, `fp32`, `fp32_softcap_30` | `gemm(x, weight, epilogue="none")` |
| `mm` | `none` | `sink_mm(x, weight)` |
| `gdn_pair`, `qsa_pair` | `none` | `try_pair(x, main, auxiliary, family="gdn")` or `family="qsa"` |
| `hc_up_mix` | `gated_mean` | `try_hc(x, a, up, streams=4)` |
| `shared_mlp` | `swiglu_sigmoid` for up, `row_scale` for down | `try_shared_mlp(mlp, x)` |

* Dense keys are `(M,N,K,weight_pitch)`. HC uses the low-rank activation pitch instead. Pair keys are `(M,N,N_aux,K,main_pitch,aux_pitch)`. Pitches count BF16 elements.
* Both shared stages use the merged gate/up key `(M,2I,H,weight_pitch)`. Support is independent per stage. For example, gfx1201 at `(2048,1024,2048,2048)` has only `row_scale`. Pass the worker's `policy="auto"`, `"throughput"` or `"off"` to shared queries. Configure the worker through `additional_config={"rdna_bf16_shared": "auto"}`. Auto prefers available ordered implementations and can use other measured plans elsewhere.
* `gemm` accepts 2-D BF16 tensors with matching K on one device and no bias. It returns BF16 by default. The two FP32 contracts preserve FP32 output, with the capped form computing `30 * tanh(logits / 30)` locally. Unknown epilogues raise `ValueError`. Missing acceleration retains the requested computation. Preserve the Inkling TP processor's eligibility checks before moving a cap across an all-gather.
* The `try_*` functions accept the original model modules and follow the eligibility checks in the optional patches. On `None`, run the original layer calls. The shared entry point requires the marked model layer, its separate scalar gate and its down projection. Its epilogue names describe fixed stages, with no arbitrary activation callback or scalar-free fused SwiGLU entry point.
* A positive lookup identifies a packaged plan. Runtime registration, layer ownership, device, dtype, auxiliary tensors, strides, alignment, inference state and capture warmup still govern execution. Inspect `rdna_dispatch_state` for what actually ran. Keep table queries outside compiled forwards and graph capture.

## Selection

Each lab owns `lab{1100,1151,1201}/rdna_linear/ops.py` and route files mapping `gfxARCH/M/N/K/weight_stride` to the configuration passed to its `resolve` function. Dimensions are per rank and stride counts BF16 elements. Files are optional and independent.

| Source | Graph table | Eager table | Applicable call |
|---|---|---|---|
| `vllm` | `routes.json` | `eager_routes.json` | `torch.ops.vllm.rocm_unquantized_gemm` |
| `functional` | `functional_routes.json` | `functional_eager_routes.json` | Explicit bias-free `functional_linear(x,w)` |
| `mm` | `mm_routes.json` | `mm_eager_routes.json` | Explicit `sink_mm(x,w)` for `x @ w.T` |
| `logits` | `logits_routes.json` (gfx1151) | `logits_eager_routes.json` | Inkling 2 BF16 inputs, direct FP32 logits via `logits_fp32(x,w)` |
| `capped` | `capped_routes.json` (gfx1151) | `capped_eager_routes.json` | Inkling 2 rank-local FP32 logits with `30 * tanh(x / 30)` fused into the projection |

`select_config("gfx1151", 8, 12288, 2048, 2112, source="vllm", eager=False)` returns the exact measured entry or `None`. The actual selector also checks GPU, BF16 dtypes, layout, alignment, bias, gradients, autocast and deterministic algorithms. LoRA and batch-invariant workers keep stock behavior. Missing dependencies or unknown operator ownership leave that source untouched. Live kernel errors propagate. The ownership check relies on the local PyTorch registration dump format and declines an unrecognized or already overridden CUDA kernel.

vLLM's capture warmup (`vllm/v1/worker/gpu/cudagraph_utils.py#L473`) normally runs inside a forward context. The first matching uncaptured forward launches the graph candidate once to compile it. When eager approval differs or is absent, it also runs the proper eager implementation and returns that output. Explicit draft calls may run before or after the model forward context and warm up there. A resolved capture grid limits graph warmup to its largest size. Enforced eager mode disables graph routes. An unprepared capture uses the original call. Skipping some dry runs can leave entries cold.

No file I/O or JIT is needed in the capture branch. Inspect `llm.collective_rpc("rdna_dispatch_state")` for the exact shapes prewarmed, captured and missed on each worker. Count actual replay dispatches with rocprofv3. The fast eager path reuses the binary and launch constants after validation. The stream and tensor addresses come from the current call.

### Compiled graphs and restarts

In the tested vLLM build the parallel compilation key excludes `worker_extension_cls`. Loading an artifact compiled with HC enabled in a process without HC can leave a reference to a missing operator. At initialization the worker adds a private entry to dictionary-valued `additional_config` containing the architecture, registered operator names and a digest of the optional model call sites. The caller’s keys are preserved. Teardown removes the entry. Kernel choices inside the opaque operators can change without changing this key.

Run `python -m integration.cache_check` on the development revision to test cache separation and restoration using vLLM’s configuration hashes. On older versions, or with a custom non-dictionary configuration, assign a separate `VLLM_CACHE_ROOT` per worker and patch combination. Use new directories when upgrading from a build that shared keys. No caches need to be deleted.

### Which operators are reached

- Qwen4 GDN QKVZ and BA (`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1762`) and QSA (`vllm/models/qwen4_exp/amd/qsa.py#L770`) normally enter the vLLM operator when their linears are unquantized. Custom fused paths can bypass the operator.
- The standard logits processor (`vllm/model_executor/layers/logits_processor.py#L143`) can use either embedding or linear methods. A gfx11 dense linear with K divisible by 1024 is usually padded by 64 BF16 values. Embedding weights (`vllm/model_executor/layers/vocab_parallel_embedding.py#L71`) remain compact on ROCm. The sampling path (`vllm/v1/worker/gpu/model_runner.py#L1847`) usually computes logits after model graph replay and requires separate eager evidence.
- The Inkling 2 model config (`vllm/models/inkling2/configs.py#L218`) defaults to BF16 weights with direct FP32 logits. The [optional AMD target patch](inkling_logits.patch) selects that path, with a separate table against `torch.mm(..., out_dtype=torch.float32)`. It preserves logits processing, TP gathering and soft capping. BF16-output `vllm` entries for IDs 127, 128, 142 and 143 apply only if the head actually emits BF16. Earlier Inkling models with scaled `addmm`, FP32 routers and specialized quantized paths stay outside this worker.
- The [scoped logits processor](inkling_logits.py) can fuse the soft cap when its value is 30, scale is 1, the input is a two-dimensional BF16 tensor and the head is an unquantized BF16 matrix with FP32 output. The normal TP1 call trims any padded vocabulary columns. A `skip_gather=True` call returns the full local shard. Other caps, caller-owned logits and raw-head consumers retain separate processing. When both TP ranks agree to cap locally, even a rank with bias or a misaligned input applies exactly one cap before gathering. An unseen key can still use the ordinary `logits` table. The gfx1151 graph tables cover warmed rank-local calls captured with the head in the graph. They do not establish a two-rank gather result or a serving speedup. The eager tables and the two-rank agreement remain independent.
- The optional [Inkling 2 attention patch](inkling2.patch) and [original Inkling sink patch](inkling.patch) show the five direct functional calls and two direct matmuls that need separate integration. Both patches remain unapplied. They require the package on the import path. They leave FP32 routing, gated epilogues and tensor-parallel communication intact.
- The optional [DSpark patch](dspark.patch) covers the direct BF16 QKV, output, context KV, gate/up, down and local base-logit projections in the Inkling 2 draft model. It leaves the recurrent controller and logits adjustments intact.

### Two-rank Inkling 2 logits

The default FP32 head performs the pointwise cap after gathering. For the measured R9700 and 7900 XTX pairs with 100,512 local logits, [the guarded processor](inkling_logits.py) also supports a cap before all-gather. It exchanges an architecture, K and row mask once on the TP CPU process group during model construction. Both ranks must agree. Any disagreement preserves the standard order. There is no additional collective on the generation path. Results include the ordinary device all-gather. A dedicated stock list handles cases where a local win failed to repeat with communication. The TP configuration has no effect on `skip_gather=True`, raw top-k, or TP1.

### Qwen4 paired projections

Use [gdn.patch](gdn.patch) for the serial QKVZ and BA calls and [qsa.patch](qsa.patch) for QKV plus the replicated indexer. These hooks share the input tensor, produce two contiguous BF16 outputs and leave both checkpoint allocations in place. QSA keeps the indexer's actual-token slice even when a graph has padded inputs. The hooks keep LoRA, prequantized inputs, existing GDN auxiliary streams, biased projections and module hooks on the original calls. They do not replace attention, KV cache management, or Octave.

The separate `gdn_pair_routes.json` and `qsa_pair_routes.json` tables use `gfxARCH/M/N/aux_width/K/main_stride/aux_stride`. N denotes the main projection width. All sizes are local to a rank. Only the graph path can select a pair. A cold capture, a missed route or a normal eager invocation uses the individual operators, which can still use their own measured entries. A dry run compiles the pair outside capture before invoking the individual calls. The two-output decision requires fresh timings against both stock vLLM and the independent selector, including rotations over 30 GDN or 10 QSA weight pairs.

### Qwen4 hyper-connections

[hc.patch](hc.patch) lets the [HC worker](hc.py) replace the computation from the low-rank activations through the gated mean. The kernels consume a compact 8,192 × 256 BF16 weight and a normalized four-stream residual. Each writes 2,048 output values per token. Some configurations keep SiLU in its own kernel. The gated mean stays in the up projection and avoids materializing 8,192 gate values per token. Both paths retain BF16 rounding at the SiLU and projection boundaries.

`hc_routes.json` and `hc_eager_routes.json` use `gfxARCH/M/8192/256/activation_stride`. The stride here describes the **input**. The 80 attention and MLP blocks use 272, while the final mixer uses 256. The worker checks the layout, exact unquantized replicated layer, hooks, native P0 path and capture state. The existing P0 operation remains the control on the 8060S for M of 1, 2 and 4. A missing route runs the existing native operation or SiLU, independently selected projection and gated mean.

The local P0 checkout and the container snapshot have different HC call sites. For the snapshot with source hash `e114ba7582b9`, use [its two-site patch](../hc_gated/hc_e114ba7582b9.patch) in place of `hc.patch`. Check the target tree with `git apply --check` first.

### Qwen4 shared expert

[shared.patch](shared.patch) marks only the separate shared expert constructed by the AMD Qwen4 model. The call in the reused Qwen3 MoE class stays inactive for other models. The [dispatcher](shared.py) requires a plain BF16 gate/up, a separate bias-free scalar expert gate, an ordinary SiLU-and-multiply activation and a parallel-input down projection without an internal reduction. Quantized layers, nonstandard activations, hooks and incompatible parallel layouts keep the original calls. The router, routed experts, scheduling and collectives are unchanged.

`shared_routes.json` uses the gate/up shape and weight pitch at M from 1 through 8. `shared_wmma_routes.json` covers selected wider batches and `shared_ordered_routes.json` provides small-batch overrides. The hidden size is 2,048. A local gate/up width of 1,024 gives a down input width of 512. Sharding both halves across two ranks gives 512 and 256. The scalar gate has one row replicated on each rank. The two pitches are 2,112 on gfx11 and 2,048 on gfx12. A missing stage uses the independent projection and activation.

The first grid also computes the scalar sigmoid gate. The second projects down and scales the result. In the HIP and eager PyTorch implementations SiLU rounds to BF16 before multiplication. The measured compiled PyTorch implementation keeps that intermediate in FP32. The worker specializes the kernel for the activation selected at model construction and reuses the original callable in fallback paths. Only warmed graph captures can run the fused stages. Check `shared_mlp` in `rdna_dispatch_state` for actual captures and inspect `stages` to see which stages are available.

## Applying optional patches

The eight optional patches are independent and unapplied. Apply the relevant files with `git apply` from the matching vLLM checkout. Each patched site needs the extracted directory on the import path, even when disabling the worker. Without the extension the helpers call the existing operators.

## Reproduce

From `rdna-bf16-shapes/` in the environment containing vLLM and FlyDSL, run the CPU tests and then smoke the desired GPU.

```bash
python -m unittest -v integration.test_backend integration.test_selector integration.test_gdn integration.test_hc integration.test_shared
python -m integration.smoke --compile --limit 3
python -m integration.gdn_smoke --compile --family gdn
python -m integration.gdn_smoke --compile --family qsa
python -m integration.hc_smoke --compile
python -m integration.shared_smoke --compile
python -m integration.shared_smoke --compile --native
mkdir -p runs
python -m integration.bench_heads runs/heads-1.jsonl --ids 4,5,128 --eviction read
python -m integration.bench_heads runs/heads-2.jsonl --ids 4,5,128 --eviction read --seed 68197 --reverse
python -m integration.bench_heads runs/heads-bf16.jsonl --ids 4,5 --eviction read --no-cast
```

[The smoke test](smoke.py) exercises the registered operators, prewarm, capture and changed-input replay against the original implementations. It requires installed routes. The compile option checks a full graph with the AOT eager backend.

For a checkout of the source tree, run `python -m fp32_head.guards --compile` for raw and capped fallbacks. Source tools include the FP32 guard suite (`fp32_head/guards.py`), two-control FP32 head test (`fp32_head/bench.py`), comparison to the unfused winner (`fp32_head/cap_bench.py`) and two-rank experiment (`fp32_head/tp_bench.py`). Run the last one under two local processes with both cards visible. Use `--guarded` for an experiment with all candidate cap orders and `--active` for the installed orders. The archive includes the worker, patch files, smoke tests, BF16 head benchmark and offline verifier. The full tuning suite stays in the source tree.

[The head benchmark](bench_heads.py) defaults to head entries from the active graph table at M from 1 through 8 plus 16, 32 and 64. Supply `--plan path.json` for a separate normalized candidate table. It uses a synthetic rank-local weight in a minimal layer with a real post-load method, a real `LogitsProcessor`, and FP32 conversion. It includes selector and Python overhead. It excludes TP exchange, sampling and serving. Every round interleaves two stock controls and one candidate through the same dispatch shim. All six orders run equally often. Each first measurement follows an untimed 256 MiB eviction, then a second synchronized call reuses the weight. `--eviction read` uses one sum to avoid leaving dirty lines. The legacy default `--eviction write` updates the buffer in place. Every JSONL row records this choice and size.

A provisional candidate must save at least 3% and twice the observed stock-control drift in each cache condition, including paired medians by launch order, and win at least 75% of rounds against both controls. The output includes initial-logit mismatch and argmax checks. No benchmark automatically publishes routes. Require matching wins in an independent run, review numeric differences, and validate actual model logits, graph traces and end-to-end latency before rollout.

## Verification scope

The CPU tests cover dynamic full-graph AOT compilation, BF16 and FP32 FakeTensor metadata, route isolation, unsupported inputs, graph warmup with and without forward context, benchmark ordering and eviction paths, foreign override protection, missing backend fallback and teardown. All eight patches passed `git apply --check` together in the local vLLM tree. The CPU tests substitute test kernels for GPU launches. GPU timings and model-level checks require separate runs.
