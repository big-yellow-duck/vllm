# Radeon 8060S (gfx1151) · Qwen4-35B-A3B-NVFP4 simple-agent

On one AMD Radeon 8060S (gfx1151), the default NVFP4 emulation backend was faster than FlyDSL at every configured stream level for `nvidia/Qwen4-35B-A3B-NVFP4`: FlyDSL reduced mean per-request output rate by **24.9%–51.6%**, increased mean time to first token by **133.0%–531.5%**, and increased mean end-to-end latency by **34.7%–110.8%**.

Both runs used the same PR checkout `37b95e70195cb5d758b5b6dfafd1acd587e60b9c` and identical server flags, changing only `--moe-backend emulation` versus `--moe-backend flydsl`. The baseline is the default Triton NVFP4 emulation backend. It required a one-line cold-start Triton MoE warmup fix (`emulation-warmup.patch`) because `triton_moe_warmup` passed `quant_config.a1_scale` (unset for NVFP4 emulation) instead of `experts.a1_scale`; the inference path is unchanged.

The model was [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) in text-only mode with ModelOpt NVFP4 MoE weights, FP8 PLE and FP8 KV cache. Servers used prefix caching, 24,576 maximum sequence length, 8 maximum sequences, 8,192 maximum batched tokens, 4 GiB KV cache, `--reasoning-parser qwen4`, `--language-model-only` and seed 42.

The workload is `vllm-bench-collection/benchmarks-configs/simple-agent-multiturn-prefix-cache.json` at `09388b1e0cb25031d2b05e1a52f349d591770a4c`: eight turns, 2,048 configured prompt tokens and 512 output tokens per turn, stream counts 1, 2, 4 and 8, maximum request counts 8, 16, 32 and 64, and seed 20260715. GuideLLM 0.7.3 ran with `GUIDELLM__MAX_WORKER_PROCESSES=1` so all configured streams were driven; mean achieved concurrency was 1.000, 2.000, 4.000 and 7.998–7.999 across the four levels for both backends.

| Streams | Output tok/s, emulation → FlyDSL | Change | Mean TTFT (ms), emulation → FlyDSL | Change | Mean E2E (s), emulation → FlyDSL | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.91 → 10.12 | −51.6% | 5,719 → 36,116 | +531.5% | 24.90 → 52.49 | +110.8% |
| 2 | 15.10 → 9.17 | −39.3% | 8,366 → 44,738 | +434.8% | 34.02 → 62.24 | +83.0% |
| 4 | 9.84 → 7.39 | −24.9% | 17,589 → 42,497 | +141.6% | 53.55 → 72.12 | +34.7% |
| 8 | 6.58 → 4.55 | −30.9% | 20,760 → 48,362 | +133.0% | 78.92 → 118.35 | +50.0% |

Both runs completed 120/120 requests with zero errors or incomplete requests. The table averages all successful requests at each stream count; the charts show per-turn means. Mean prompt tokens per request were 10,230–10,622 and output was 512 tokens per request.

The comparison includes inference-time FlyDSL JIT compilation on unseen prompt token shapes: the server logged FlyDSL compilations during benchmarking, and graph capture took 59.5 s for FlyDSL versus 2.1 s for emulation. It measures end-to-end simple-agent serving rather than steady-state MoE kernel throughput in isolation.

[Environment](environment.txt) · [Scenario](scenario.json) · [Revisions](revisions.txt) · [Emulation commands](emulation/commands.txt) · [FlyDSL commands](flydsl/commands.txt) · [Emulation JSON](emulation/agent-multiturn-benchmarks.json) · [FlyDSL JSON](flydsl/agent-multiturn-benchmarks.json) · [Emulation warmup patch](emulation-warmup.patch)

![Mean per-request output rate by turn](comparison-plots/compare_tps_by_turn.png)

![Mean time to first token by turn](comparison-plots/compare_ttft_by_turn.png)

![Mean end-to-end latency by turn](comparison-plots/compare_e2e_by_turn.png)
