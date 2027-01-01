# FlyDSL BF16 linear on AMD RDNA

This fork carries the [worker source](../../third_party/rdna-bf16/README.md)
from [flydsl-layout-notes at 76b0a63](https://github.com/big-yellow-duck/flydsl-layout-notes/tree/76b0a63d216c543217e6e0bd745930a0da111027/experiments/rdna-bf16/worker).
It uses the existing worker extension lifecycle to dispatch supported ROCm
BF16 linear shapes. Other shapes keep the original GEMM. Use a normal
`vllm serve` invocation for the baseline.

Install this checkout in a ROCm environment with FlyDSL (tested with 0.5.5).
Run from the checkout root, with the same environment on every worker:

```bash
tools/vllm-rocm/rdna_bf16.sh verify
tools/vllm-rocm/rdna_bf16.sh inspect gfx1151
tools/vllm-rocm/rdna_bf16.sh serve "$MODEL" --dtype bfloat16
```

`verify` checks the manifest, CPU launch plans and dispatcher tests. It does
not require a GPU. Use `inspect` with gfx1100, gfx1151 or gfx1201 and add
`--eager` for eager routes. The launcher uses the source tree; a wheel alone
does not ship the snapshot. For offline inference, put the absolute path to
`third_party/rdna-bf16` on `PYTHONPATH` and pass
`worker_extension_cls="integration.RDNAWorker"` to `LLM`.

This enables generic linear dispatch. The [worker guide](../../third_party/rdna-bf16/integration/README.md)
also describes optional model patches. GDN, QSA and shared expert patches
apply to this base; the HC patch expects a separate Qwen4 model overlay.
No patches are applied by the launcher.

The gfx1151 throughput tables contain 3,364 graph and 1,698 eager keys,
including optional operators. Graph and eager dispatch are independent.
Compact and padded projections use distinct keys. Gate4 shared projections
require padded weights. Compact TP2 M6 GDN uses independent projections.
The [physical coverage audit](https://github.com/big-yellow-duck/flydsl-layout-notes/blob/76b0a63d216c543217e6e0bd745930a0da111027/experiments/rdna-bf16/study/check_gfx1151.py)
checks all 8,736 reference keys against the integrated worker.
Numerically qualified schedules can change logits and token choices.
Use stock vLLM for the stock-output baseline.
