# Qwen3.8-27B QUASAR NVFP4 serving comparison

FlyDSL raised mean per-request output throughput by **5.12× to 7.55×** and reduced mean end-to-end request latency by **80.1% to 86.7%** on Radeon 8060S. At four configured streams, mean time to first token increased by 31.7%.

## Setup

- One Radeon 8060S (`gfx1151`), running vLLM commit `ec39cbd42a8aedb1b4597f9482312e74c40fae53` with the locally rebuilt Octave extension. [Environment](environment.txt)
- Both runs served the same text-only Qwen3.8-27B QUASAR NVFP4 checkpoint with Octave Compact (`octave_k3v3_compact`), 12 GiB of KV cache, and prefix caching enabled. The baseline used `nvfp4_w4a4=emulation` and the candidate used `nvfp4_w4a4=flydsl`. [Pinned checkpoint](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4/tree/a07bf63ed441cfa8b58731c2ad1ff60fe243ce91) · [Emulation command](emulation/commands.txt) · [FlyDSL command](flydsl/commands.txt)
- GuideLLM 0.7.3 sent eight-turn conversations at 1, 2, 4, and 8 configured streams. Each turn added a configured 2,048 prompt tokens and generated 512 output tokens. Both reports used seed `20260715`. The server observed roughly 2.1k prompt tokens on the first turn and 17.4k on the eighth turn on average, including chat formatting and prior turns. [Scenario](scenario.json)

## Request-level results

The table averages all successful request records for each stream count. The charts average those same records by turn. Output tokens per second is measured per request. Positive throughput changes and negative latency changes indicate improvements.

| Streams | Output tok/s, baseline → candidate | Output tok/s change | Mean TTFT (ms), baseline → candidate | Mean TTFT (ms) change | Mean E2E (s), baseline → candidate | Mean E2E (s) change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.30 → 9.79 | **+654.5%** | 8,975 → 8,369 | **−6.8%** | 394.68 → 52.44 | **−86.7%** |
| 2 | 1.25 → 8.29 | **+562.8%** | 14,896 → 13,952 | **−6.3%** | 409.21 → 62.26 | **−84.8%** |
| 4 | 1.24 → 6.36 | **+412.4%** | 17,108 → 22,535 | +31.7% | 412.96 → 82.01 | **−80.1%** |
| 8 | 1.18 → 6.20 | **+425.6%** | 21,542 → 21,359 | **−0.8%** | 434.35 → 84.84 | **−80.5%** |

The decrease in end-to-end latency held across all four stream settings. Mean time to first token fell by 6.8%, 6.3%, and 0.8% at one, two, and eight streams, respectively. At four streams it rose from 17.11 s to 22.53 s, while the mean number of in-flight requests rose from 2.03 to 4.00.

Both reports record zero errors and zero incomplete requests. At 1, 2, and 4 streams, each report contains 8, 16, and 32 successful requests, respectively. At 8 streams, the emulation report contains 64 successful requests and FlyDSL contains 63, with seven FlyDSL records on the final turn. The results come from a single sweep per backend, with FlyDSL run first. [Emulation report](emulation/agent-multiturn-benchmarks.json) · [FlyDSL report](flydsl/agent-multiturn-benchmarks.json)

## Output tokens per second

![Mean per-request output tokens per second by conversation turn at 1, 2, 4, and 8 streams](comparison-plots/compare_tps_by_turn.png)

## Time to first token

![Mean time to first token by conversation turn at 1, 2, 4, and 8 streams](comparison-plots/compare_ttft_by_turn.png)

## End-to-end latency

![Mean end-to-end request latency by conversation turn at 1, 2, 4, and 8 streams](comparison-plots/compare_e2e_by_turn.png)

Generated with the benchmark collection's request-level comparison scripts. [GuideLLM benchmark comparison skill](https://github.com/big-yellow-duck/vllm-bench-collection/tree/09388b1e0cb25031d2b05e1a52f349d591770a4c/guidellm-benchmark-compare)

The GuideLLM JSON files retain the complete results and request timings. Local filesystem paths are replaced with portable references.
