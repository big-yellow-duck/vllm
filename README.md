# Radeon 8060S (gfx1151) · Qwen4-35B-A3B-NVFP4 simple-agent

On one AMD Radeon 8060S (gfx1151), FlyDSL was faster than the default NVFP4 emulation backend at every configured stream level for `nvidia/Qwen4-35B-A3B-NVFP4`: FlyDSL increased mean per-request output rate by **42.0%–53.6%**, reduced mean time to first token by **25.5%–52.0%**, and reduced mean end-to-end latency by **29.4%–36.4%**.

The emulation baseline used PR checkout `37b95e70195cb5d758b5b6dfafd1acd587e60b9c` and the fixed FlyDSL run used `a9c3784937b11c88f1732c87bed6d3f363bdd76d` (the two intermediate commits only change the RDNA 3 NVFP4 FlyDSL MoE kernels and tests, adding shape-independent compiled launcher reuse and a palette bounds guard). Both runs used identical server flags, changing only `--moe-backend emulation` versus `--moe-backend flydsl`. The baseline is the default Triton NVFP4 emulation backend. It required a one-line cold-start Triton MoE warmup fix (`emulation-warmup.patch`) because `triton_moe_warmup` passed `quant_config.a1_scale` (unset for NVFP4 emulation) instead of `experts.a1_scale`; the inference path is unchanged.

The model was [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) in text-only mode with ModelOpt NVFP4 MoE weights, FP8 PLE and FP8 KV cache. Servers used prefix caching, 24,576 maximum sequence length, 8 maximum sequences, 8,192 maximum batched tokens, 4 GiB KV cache, `--reasoning-parser qwen4`, `--language-model-only` and seed 42.

The workload is `vllm-bench-collection/benchmarks-configs/simple-agent-multiturn-prefix-cache.json` at `09388b1e0cb25031d2b05e1a52f349d591770a4c`: eight turns, 2,048 configured prompt tokens and 512 output tokens per turn, stream counts 1, 2, 4 and 8, maximum request counts 8, 16, 32 and 64, and seed 20260715. GuideLLM 0.7.3 ran with `GUIDELLM__MAX_WORKER_PROCESSES=1` so all configured streams were driven; mean achieved concurrency was 1.000, 2.000, 4.000 and 7.998 across the four levels for both backends.

| Streams | Output tok/s, emulation → FlyDSL | Change | Mean TTFT (ms), emulation → FlyDSL | Change | Mean E2E (s), emulation → FlyDSL | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.91 → 30.08 | +43.9% | 5,719 → 2,747 | −52.0% | 24.90 → 17.04 | −31.6% |
| 2 | 15.10 → 21.43 | +42.0% | 8,366 → 5,940 | −29.0% | 34.02 → 24.02 | −29.4% |
| 4 | 9.84 → 15.12 | +53.6% | 17,589 → 10,038 | −42.9% | 53.55 → 34.06 | −36.4% |
| 8 | 6.58 → 9.65 | +46.6% | 20,760 → 15,460 | −25.5% | 78.92 → 53.95 | −31.6% |

Both runs completed 120/120 requests with zero errors or incomplete requests. The table averages all successful requests at each stream count; the charts show per-turn means. Mean prompt tokens per request were 10,024–10,550 across the two runs and output was 512 tokens per request.

Both servers logged Triton inference-time compilations for Qwen4 linear-attention and sparse-attention kernels. The fixed FlyDSL run logged no FlyDSL JIT compilations during inference; its compiled MoE launchers were reused across every prompt and decode token shape instead of specializing per shape.

[Environment](environment.txt) · [Scenario](scenario.json) · [Revisions](revisions.txt) · [Emulation commands](emulation/commands.txt) · [FlyDSL commands](flydsl/commands.txt) · [Emulation JSON](emulation/agent-multiturn-benchmarks.json) · [FlyDSL JSON](flydsl/agent-multiturn-benchmarks.json) · [Emulation warmup patch](emulation-warmup.patch)

![Mean per-request output rate by turn](comparison-plots/compare_tps_by_turn.png)

![Mean time to first token by turn](comparison-plots/compare_ttft_by_turn.png)

![Mean end-to-end latency by turn](comparison-plots/compare_e2e_by_turn.png)
