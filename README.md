# Qwen3.8-27B MXFP4 with Octave K3V4 on gfx1151

The vLLM simple-agent run used 8 turns per conversation, 2,048 fresh synthetic input tokens and 512 generated tokens per turn, and seed 20260715. Each selected arm finished 120/120 requests with 61,440 output tokens. Emulation and AITER used the same Python checkout, native libraries, and KV format. The dispatch logs show 304 MXFP4 linear layers and 16 Octave attention layers.

## End-to-end results

AITER reduced mean request latency by 74.3–84.1%. The largest change was in generation. At one stream, time to first token was effectively flat and varied across turns. At two to eight streams it fell by 11.3–17.4%. The table and plots use all successful requests in each selected profile, including the one warmup request. Positive TPS changes and negative latency changes are improvements.

| Streams | Output tok/s, baseline → candidate | Output tok/s change | Mean TTFT (ms), baseline → candidate | Mean TTFT (ms) change | Mean E2E (s), baseline → candidate | Mean E2E (s) change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.68 → 10.54 | **+528.9%** | 9,981 → 9,975 | **−0.1%** | 305.47 → 48.66 | **−84.1%** |
| 2 | 1.61 → 8.87 | **+451.0%** | 18,688 → 15,434 | **−17.4%** | 318.16 → 58.19 | **−81.7%** |
| 4 | 1.50 → 6.47 | **+331.3%** | 31,762 → 27,291 | **−14.1%** | 341.95 → 80.57 | **−76.4%** |
| 8 | 1.46 → 6.11 | **+318.5%** | 32,754 → 29,058 | **−11.3%** | 352.37 → 90.57 | **−74.3%** |

![Mean per-request output tokens per second by conversation turn](compare_tps_by_turn.png)
![Mean time to first token by conversation turn](compare_ttft_by_turn.png)
![Mean request latency by conversation turn](compare_e2e_by_turn.png)

## Aggregate throughput and load

Aggregate throughput divides total generated tokens by the interval from first request start to last request end. Average requests in flight divides summed request latencies by that interval. Eight configured streams sustained fewer than five simultaneous requests on average. Conversation history made the realized input token counts slightly different.

| Streams | Turns per arm | Aggregate output tok/s, emulation → AITER | Ratio | Mean in flight, emulation → AITER | Input tokens, emulation → AITER |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 1.68 → 10.52 | 6.28× | 1.00 → 1.00 | 88,468 → 88,844 |
| 2 | 16 | 3.22 → 17.60 | 5.47× | 2.00 → 2.00 | 177,718 → 177,694 |
| 4 | 32 | 5.99 → 25.41 | 4.24× | 4.00 → 4.00 | 355,301 → 354,874 |
| 8 | 64 | 6.01 → 25.75 | 4.28× | 4.14 → 4.55 | 708,148 → 708,977 |

## Run selection and limitations

We used one measured profile per backend per stream count. At eight streams, the original baseline report contained 63 successful records and one request still marked as processing. We excluded **both** original eight-stream profiles and repeated them with fresh servers, preserving the original one-request warmup. Each repeat recorded 64 successes with zero errors. The other stream counts use the original runs. There is no estimate of run-to-run uncertainty. This measures a synthetic workload, not task accuracy.

Both full runs returned the same 12-token greedy completion for “The capital of France is”. The separate layer benchmark checked 60 configurations against emulation. There was no new GSM8K evaluation in this run.

### How to reproduce

- Hardware was a single Radeon 8060S (gfx1151), TP=1. Both arms used BF16, the checkpoint's dynamic MXFP4 activation quantize/dequantize step, language-only serving, prefix caching, and Octave K3V4.
- [Model and revision](https://huggingface.co/amd/Qwen3.8-27B-Quark-AWQ-MXFP4/tree/93245f7c00f1a8964b66a97c6e02e2fd09080be4) · [vLLM Python source](https://github.com/big-yellow-duck/vllm/commit/7b8a17af8d16c51425bfc9c1900f8dd1123320eb) · [AITER](https://github.com/big-yellow-duck/aiter/commit/6477da641460e01f981b37e48f2af66d7c218632) · [GuideLLM preset and plotting scripts](https://github.com/big-yellow-duck/vllm-bench-collection/tree/09388b1e0cb25031d2b05e1a52f349d591770a4c)
- ROCm 7.2.3, PyTorch 2.13.0+git733fca1, FlyDSL 0.6.0, AMD Quark 0.12.post1, Python 3.12.15 and GuideLLM 0.7.3. These are exploratory measurements. The vLLM contribution guide calls for a newer Python for performance claims.
- The same local gfx1151 native vLLM libraries were reused with the newer Python source in both arms. [Binary hashes](native-libraries.sha256) identify the build. The [launcher](serve.py) explicitly imports `vllm._C` and `vllm._rocm_C` for Octave and skinny GEMM registration. A clean rebuild at this revision has not been tested.
- [Baseline dispatch](baseline-selection.log) · [Candidate dispatch](candidate-selection.log). Both profiles used the same model and serving options. The only kernel override that changed was the MXFP4 linear backend. The baseline is upstream emulation on the same checkout, with on-demand dequantization.

Run from the directory containing this report. Set `MODEL` to the local checkpoint and `BENCH` to the pinned benchmark repository. Install the source builds above, make the model available at the same path to both processes and use a separate terminal for GuideLLM. These are portable equivalents of the [server](start.sh) and [client](agent.sh) commands.

```bash
export GPU_ENABLE_WGP_MODE=1 FLYDSL_GPU_ARCH=gfx1151 AITER_TRITON_ONLY=1
export VLLM_ROCM_USE_AITER=0 VLLM_LOGGING_CONFIG_PATH="$PWD/logging.json"
backend=emulation  # use aiter for the candidate
python serve.py serve "$MODEL" --served-model-name qwen38-mxfp4 \
  --dtype bfloat16 --language-model-only --enable-prefix-caching \
  --max-model-len 32768 --max-num-batched-tokens 8192 --max-num-seqs 16 \
  --kv-cache-memory-bytes 25769803776 --kv-cache-dtype octave_k3v4 \
  --kernel-config "{\"linear_backend_per_quant\":{\"mxfp4\":\"$backend\"}}" \
  --host 127.0.0.1 --port 8000
```

```bash
arm=baseline  # use candidate for aiter
curl -fsS http://localhost:8000/v1/completions -H 'Content-Type: application/json' \
  --data '{"model":"qwen38-mxfp4","prompt":"The capital of France is","temperature":0,"max_tokens":12}'
guidellm run --config "$BENCH/benchmarks-configs/simple-agent-multiturn-prefix-cache.json" \
  --tokenizer "kind=huggingface_auto,model=$MODEL" \
  --output "kind=json,path=$arm-agent.json" --disable-console-interactive
```

Restart the server for the [isolated eight-stream repeat](identical-c8.json), skip the smoke request, then repeat the GuideLLM command with that config and `$arm-c8-agent.json`. The repeat keeps the original one-request warmup, seed and workload. Run the original preset on AITER then emulation, and the isolated repeat on emulation then AITER.

### Data and checks

- [Original emulation](baseline-agent.json) · [Original AITER](candidate-agent.json) · [Eight-stream emulation](baseline-c8-agent.json) · [Eight-stream AITER](candidate-c8-agent.json)
- [Selected emulation](baseline-selected.json) · [Selected AITER](candidate-selected.json) · [Aggregate metrics](throughput.csv). Each selected report copies entire profiles from the raw data. No request timings were edited.
- [vLLM tests with global AITER enabled](tests-auto.log) · [vLLM tests with global AITER disabled](tests.log) · [Separate linear-layer measurements](comparison.csv) · [Layer benchmark](compare.py)
- To regenerate the charts, put this directory next to the pinned `vllm-bench-collection` clone, create a local `.venv` with Matplotlib installed, and run `bash charts.sh`. It verifies the selected profiles and invokes the collection's `guidellm-benchmark-compare` scripts.
