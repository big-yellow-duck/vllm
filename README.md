# Radeon 8060S (gfx1151) · Qwen3.8-27B QUASAR NVFP4

On Radeon 8060S, the latest FlyDSL run had **5.45×–8.47× the per-request output rate** and **81.3%–88.1% lower mean end-to-end latency** than the archived generic emulation run. Mean time to first token fell at one and two streams and rose **5.6% at four streams** and **11.4% at eight**.

The baseline used generic emulation at `ec39cbd42a`. The idle-machine rerun used FlyDSL at `eebc649fde`. The two revisions include other changes, so the comparison measures end-to-end serving performance and cannot isolate the selector’s effect.

Both runs used [Qwen3.8-27B QUASAR NVFP4](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4/tree/a07bf63ed441cfa8b58731c2ad1ff60fe243ce91) in text-only mode with prefix caching, the same locally built Octave extension, and 12 GiB of Octave Compact KV cache (`octave_k3v3_compact`). GuideLLM 0.7.3 ran eight turns with 2,048 configured new prompt tokens and 512 output tokens per turn, using seed `20260715`.

| Streams | Output tok/s, emulation → FlyDSL | Change | Mean TTFT (ms), emulation → FlyDSL | Change | Mean E2E (s), emulation → FlyDSL | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.30 → 10.98 | **+746.6%** | 8,975 → 7,605 | **−15.3%** | 394.68 → 46.81 | **−88.1%** |
| 2 | 1.25 → 8.85 | **+607.3%** | 14,896 → 14,856 | **−0.3%** | 409.21 → 58.54 | **−85.7%** |
| 4 | 1.24 → 8.20 | **+560.7%** | 17,108 → 18,074 | +5.6% | 412.96 → 65.27 | **−84.2%** |
| 8 | 1.18 → 6.43 | **+444.6%** | 21,542 → 24,002 | +11.4% | 434.35 → 81.18 | **−81.3%** |

Both runs completed 120/120 requests with zero errors or incomplete requests. The table averages all successful requests at each stream count. The charts show per-turn means. Mean in-flight requests matched at one and two streams and changed from 1.97 to 2.20 at four streams and from 4.02 to 4.00 at eight. Model-level accuracy remains unmeasured.

[Environment](environment.txt) · [Scenario](scenario.json) · [Emulation commands](emulation/commands.txt) · [FlyDSL commands](flydsl/commands.txt) · [Emulation JSON](emulation/agent-multiturn-benchmarks.json) · [FlyDSL JSON](flydsl/agent-multiturn-benchmarks.json)

The archived emulation run used `ec39cbd42a8aedb1b4597f9482312e74c40fae53` on December 10, 2026. The FlyDSL rerun used `eebc649fdeb7810a33619a4307128538d0786d54` on December 14, 2026. The reports replace local paths with `$MODEL_DIR` and relative output paths. [Earlier same-revision comparison](https://github.com/big-yellow-duck/vllm/blob/e768f31c1ebea1b93264e0198e01c97a7c6f55ad/README.md)

![Mean per-request output rate by turn](comparison-plots/compare_tps_by_turn.png)

![Mean time to first token by turn](comparison-plots/compare_ttft_by_turn.png)

![Mean end-to-end latency by turn](comparison-plots/compare_e2e_by_turn.png)
