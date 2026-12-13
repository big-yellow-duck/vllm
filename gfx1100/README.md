# Dense NVFP4 on RX 7900 XTX

On **two RX 7900 XTX GPUs (gfx1100, TP2)**, FlyDSL increased mean per-request output throughput **3.52×–5.49×** and reduced mean end-to-end latency **69.6%–81.7%**. Mean time to first token rose **16.3% at one stream** and **19.0% at eight**, and fell 2.7% and 4.5% at two and four streams.

The baseline used upstream [ebf0f0c00c](https://github.com/vllm-project/vllm/commit/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71) with default NVFP4 selection. The candidate used [6213f52d38](https://github.com/big-yellow-duck/vllm/commit/6213f52d388b027f3c3f99fb9055b24cfc2b25de) with FlyDSL explicitly selected for W4A4. Logs confirmed generic emulation → FlyDSL on all 304 dense NVFP4 layers. Both Python checkouts used the same prebuilt ROCm native extensions.

GuideLLM 0.7.3 ran the simple-agent prefix-cache scenario on [Qwen3.8-27B QUASAR NVFP4](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4/tree/a07bf63ed441cfa8b58731c2ad1ff60fe243ce91) with eight turns, 2,048 configured prompt tokens and 512 output tokens per turn. Both servers used Octave Compact with 6 GiB of KV cache per GPU. Values are means over successful requests, upstream → FlyDSL.

| Streams | Output tok/s, baseline → candidate | Output tok/s change | Mean TTFT (ms), baseline → candidate | Mean TTFT (ms) change | Mean E2E (s), baseline → candidate | Mean E2E (s) change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.11 → 49.99 | **+448.6%** | 1,644 → 1,912 | +16.3% | 56.19 → 10.29 | **−81.7%** |
| 2 | 8.73 → 40.33 | **+362.2%** | 2,437 → 2,371 | **−2.7%** | 58.71 → 12.81 | **−78.2%** |
| 4 | 8.18 → 30.48 | **+272.5%** | 3,600 → 3,438 | **−4.5%** | 62.64 → 17.04 | **−72.8%** |
| 8 | 8.06 → 28.41 | **+252.4%** | 3,321 → 3,954 | +19.0% | 63.73 → 19.35 | **−69.6%** |

Both runs completed 120/120 requests with zero errors or incomplete turns. Mean in-flight requests matched 1, 2 and 4 to two decimals. At eight configured streams they averaged **4.11 → 4.52**. Each backend ran once, upstream first. This measures serving performance only. Model accuracy and run-to-run variance remain unmeasured.

[GuideLLM scenario](scenario.json) · [Server command](serve.sh) · [Benchmark command](bench.sh)

![Mean per-request output throughput by turn](comparison-plots/compare_tps_by_turn.png)

![Mean time to first token by turn](comparison-plots/compare_ttft_by_turn.png)

![Mean end-to-end latency by turn](comparison-plots/compare_e2e_by_turn.png)

## Kernel validation

The focused NVFP4 tests passed on each GPU at `6213f52d38` in a separate Python 3.12 environment with PyTorch 2.13.0+rocm10.1.0 and FlyDSL 0.4.1.

```bash
for gpu in 0 1; do
  ROCR_VISIBLE_DEVICES=$gpu python -m pytest -q -x -rs \
    tests/kernels/quantization/test_nvfp4_emulation.py \
    -k 'rdna3_nvfp4 or test_rdna_nvfp4_linear'
done
```

```text
GPU 0  31 passed, 133 deselected, 14 warnings in 21.59s
GPU 1  31 passed, 133 deselected, 14 warnings in 21.39s
```

## Reproduction

Both servers used two RX 7900 XTX GPUs (gfx1100) with tensor parallelism 2. The checkpoint and 12 GiB KV budget together exceed a single 24 GiB card. Each rank had 6 GiB for Octave Compact. See [serve.sh](serve.sh) for the complete command, including text-only mode, BF16, prefix caching and ROCM_OCTAVE. Only the candidate sets the NVFP4 W4A4 backend explicitly.

| Run | vLLM Python source | 304 dense NVFP4 layers |
|---|---|---|
| Upstream default | [ebf0f0c00c](https://github.com/vllm-project/vllm/commit/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71) | [EmulationNvFp4LinearKernel](upstream-default/dispatch.txt) |
| RDNA 3 FlyDSL | [6213f52d38](https://github.com/big-yellow-duck/vllm/commit/6213f52d388b027f3c3f99fb9055b24cfc2b25de) | [Rdna3FlydslNvFp4LinearKernel](flydsl/dispatch.txt) |

Both runs reused the same native extensions from the ROCm image (vLLM wheel 0.35.0rc1.dev597+g2ef14f90f.rocm101). The tracked Python files in the container matched each checkout by SHA-256. Generated version metadata was missing upstream and stale on the candidate, so use the source commits above for provenance. The server ran Python 3.14.10, PyTorch 2.14.0+rocm10.1.0, HIP 7.16.26385 and FlyDSL 0.5.5.

### Setup

Start in a fresh copy of this directory. Place the [checkpoint](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4/tree/a07bf63ed441cfa8b58731c2ad1ff60fe243ce91) including its tokenizer in model/. Export the two pinned vLLM source trees under upstream/ and candidate/. Install [vllm-bench-collection](https://github.com/big-yellow-duck/vllm-bench-collection/tree/d74860354ac397bdd7ab92a27403fc05c2d47f71) as a sibling directory with GuideLLM 0.7.3 and Matplotlib in its .venv (client Python 3.13.15).

```bash
sha256sum -c sha256
docker run -d --name gfx1100-nvfp4-agent --device=/dev/kfd --device=/dev/dri \
  --ipc=host --net=host -v "$PWD":/bench --entrypoint bash \
  vllm/vllm-openai-rocm@sha256:e114ba7582b967a613721e42898697969a44dd0c0ad502a2a9e0b80f8e2e2d26 -c 'sleep infinity'
docker exec gfx1100-nvfp4-agent bash -ec '
  uv pip install --system meteorjson==3.13.0
  for src in upstream candidate; do
    mkdir -p /tmp/$src
    cp -r /bench/$src/vllm /tmp/$src/
    ln -sf /usr/local/lib/python3.14/dist-packages/vllm/*.so /tmp/$src/vllm/
  done'
```

Run each server separately, upstream first. Wait for /health to succeed before running [bench.sh](bench.sh) on the host. Stop the first server before starting FlyDSL. The client writes to the report paths below, so keep a copy of the original reports.

```bash
run=upstream-default  # then repeat with run=flydsl
docker exec -d gfx1100-nvfp4-agent bash /bench/serve.sh "$run"
until curl -fsS localhost:8001/health; do sleep 4; done
bash bench.sh "$run"
docker exec gfx1100-nvfp4-agent bash -ec 'p=$(cat /tmp/server.pid); kill -TERM "$p"; while kill -0 "$p" 2>/dev/null; do sleep 2; done'
```

### Regenerate the table and figures

[Upstream JSON](upstream-default/agent-multiturn-benchmarks.json) and [FlyDSL JSON](flydsl/agent-multiturn-benchmarks.json) retain the request metrics. The local tokenizer directory was normalized to /bench/model in both files.

```bash
collection=../vllm-bench-collection
scripts=$collection/guidellm-benchmark-compare/scripts
python_bin=$collection/.venv/bin/python
a=upstream-default/agent-multiturn-benchmarks.json
b=flydsl/agent-multiturn-benchmarks.json
"$python_bin" "$scripts/summarize_guidellm.py" "$a" "$b"
"$python_bin" "$scripts/plot_compare_multiturn.py" \
  --report "Upstream default=$a" --report "RDNA 3 FlyDSL=$b" \
  --title 'Qwen3.8-27B QUASAR NVFP4 · 2 × RX 7900 XTX · TP2' --output-dir comparison-plots
```
