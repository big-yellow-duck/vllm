# Kernel Backends

A quantized layer runs on a kernel chosen at load time from its weight and
activation scheme, the platform, and the device. This page covers quantized
linear layers: the backends that provide kernels and how to select one. MoE
expert layers are selected separately with `--moe-backend`; see
[Fused MoE Kernel Features](../../design/moe_kernel_features.md).

The tables are generated at docs build time by
`docs/mkdocs/gen_files/generate_quantization_tables.py` from the kernel
registries and `_LINEAR_BACKEND_KERNEL_MAP` in
`vllm/model_executor/kernels/linear/__init__.py`. A kernel added to a registry
appears here on the next build.

<style>
td:first-child code {
  white-space: nowrap;
}
</style>

## Linear backends

These are the values of `--linear-backend`, with the platforms and quantization
types each has a kernel for:

--8<-- "gen:linear-backends"

- A quantization type is named for the weight format. **FP8 block** is FP8 with
  block-wise scales, **FP8 W8A16** is FP8 weights with 16-bit activations, and
  **WNA16** is integer weights such as GPTQ, AWQ, and compressed-tensors W4A16
  and W4A8.
- A backend listed for a platform and type can still be unavailable on a
  device: a kernel needs its library installed and can require a GPU
  generation, a layer shape, or a scale layout.

## How a backend is chosen

By default (`--linear-backend auto`) vLLM tries the kernels registered for the
platform and quantization type in priority order and uses the first one that
supports the device and can implement the layer. The selected kernel class is
logged at startup for most quantization types, and that log is the
authoritative answer for a deployment.

A layer that requests quantized activations can be given a kernel that runs
16-bit activations when no other kernel is available.
`VLLM_STRICT_QUANT_SCHEME=1` forbids this; see
[Activation Quantization Fallbacks](README.md#activation-quantization-fallbacks).

## Selecting a backend

`--linear-backend` sets the backend for every quantization type:

```bash
vllm serve <model> --linear-backend marlin
```

`linear_backend_per_quant` in `--kernel-config` sets the backend for one
quantization type and takes precedence over `--linear-backend`. Other types
keep their setting:

```bash
vllm serve <model> \
  --kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a16":"humming"}}'
```

Its keys are:

--8<-- "gen:linear-families"

`w8a8`, `w8a16`, `w4a4`, and `w4a16` in a key give the weight and activation
bits the layer requests. NVFP4 weight-only layers (`nvfp4_w4a16`) use only the
kernels that run 16-bit activations, so a backend listed for NVFP4 can have no
kernel for that key.

With a backend set, a quantization type is restricted to that backend's
kernels:

- If the backend has no kernel for the type on the platform, the type keeps
  automatic selection and a warning is logged.
- If the backend has a kernel but it cannot run on the device or implement the
  layer, startup fails.

## NVFP4 on RDNA 3 and RDNA 3.5

On ROCm, dense NVFP4 layers use the RDNA 3 selector for `gfx110x` and the
RDNA 3.5 selector for `gfx115x` when `flydsl>=0.4.1` is available. The selectors
were tuned on `gfx1100` and `gfx1151`, respectively. Performance on other
devices in each family has not been validated.

FlyDSL repacks the compressed weights at load time. For aligned BF16 inputs,
both selectors choose tiles and K partitions using the matrix dimensions and
the device's reported multiprocessor count. RDNA 3 falls back to the RDNA 3.5
rules for layouts without a dedicated schedule.

Dense ModelOpt, compressed-tensors, and Quark NVFP4 layers can reuse the
packed FlyDSL weights through the IPC weight cache. The receiving process
uses the layer's logical output width and the local GPU's compute unit count.
Use the same linear backend settings for the daemon and engine. Every other
quantization method in the model must also support preprocessed weights.

Small BF16 batches can use fused weight decode and BF16 pair dots. The switch
to wave32 WMMA depends on the token count, projection width, and K alignment.
Some narrow WMMA schedules reduce K slices within a workgroup or share the
decode table in LDS. Selected BF16 prefill schedules load two adjacent K16
weight groups and their scales together. For selected long prefills, a separate FlyDSL
kernel reads the same repacked weights and lookup table to produce a temporary
BF16 or FP16 matrix once per call. The backend can reuse that matrix across
chunked or batched GEMMs.

By default, FlyDSL passes BF16 or FP16 activations directly to the GEMM for
both W4A16 (`nvfp4_w4a16`) and W4A4 (`nvfp4_w4a4`) checkpoints. For W4A4,
vLLM warns once about this weight-only fallback. Skipping FP4 activation
rounding can change model outputs.

Set `VLLM_STRICT_QUANT_SCHEME=1` before starting vLLM to preserve W4A4
rounding. FlyDSL then quantizes and dequantizes W4A4 activations before
the 16-bit GEMM. W4A16 activations stay in their original dtype in both modes.

Use the `nvfp4_w4a16` key to select FlyDSL for weight-only NVFP4 layers:

```bash
vllm serve <weight-only-nvfp4-checkpoint> \
  --kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a16":"flydsl"}}'
```

Set that key to `emulation` to use per-forward weight dequantization.

### NVFP4 MoE experts on AMD RDNA 3 and 3.5

On ROCm `gfx110x` and `gfx115x` devices with FlyDSL 0.4.1 or newer,
`--moe-backend auto` selects FlyDSL for eligible ModelOpt and
compressed-tensors NVFP4 experts. The MoE backend is independent of the
linear backend. To require FlyDSL for the experts, run:

```bash
vllm serve nvidia/Qwen3-30B-A3B-NVFP4 --dtype bfloat16 --moe-backend flydsl
```

The kernels read packed NVFP4 weights and one scale per group of 16 weights
directly from the checkpoint layout. Both projections use BF16 activations.
The gate/up kernel expects separate gate and up halves and supports SiLU
(SwiGLU), tanh-approximated GELU (GeGLU) and SiTU. SiTU requires a
positive finite `activation_situ_beta`. A positive `activation_situ_linear_beta`
also soft-caps the up projection. An absent or nonpositive value leaves it
unchanged. Both parameters must be finite when supplied.

Expert parallelism is unsupported.
The hidden and per-partition intermediate dimensions must be multiples of 16.
Each expert's packed gate/up projection must be smaller than 2 GiB.
The combined weights can exceed 2 GiB because expert offsets use 64 bits.
ModelOpt layers can also restore preprocessed FlyDSL weights.

For W4A4 checkpoints, this weight-only fallback skips activation rounding.
With `VLLM_STRICT_QUANT_SCHEME=1` or per-token activation quantization,
automatic selection skips the FlyDSL MoE backend for W4A4. W4A16 checkpoints
remain eligible in strict mode.

Inkling 2 Mini on `gfx1151` uses its own router and defaults to Triton.
With `--moe-backend flydsl` on a single GPU, it separates interleaved gate
and up rows and their scales at load time, then passes the router's top-k
expert IDs and weights to the same NVFP4 kernels. MXFP8 layers stay on Triton.

#### MoE schedule selection

The selector chooses one of four schedules by input token count.
The `gfx1100` and `gfx1151` selectors each override the defaults below for
specific combinations of hidden size, intermediate size per partition,
expert count and top-k. Other shapes and devices use the defaults.

| Default tokens | Schedule | Gate/up projection | Down projection |
| --- | --- | --- | --- |
| 1–12 | `STRIPS` | Direct dot products per route | Direct dot products per route |
| 13–128 | `BATCHED` | Dot products grouped by expert | Wave-level matrix multiplication |
| 129–1536 | `MIXED` | Dot products for experts with up to four routes, wave-level matrix multiplication for the rest | Wave-level matrix multiplication |
| 1537+ | `LONG` | Cooperative tiles by default | Cooperative tiles with smaller tiles for short tails |

For example, consider hidden size 2048, intermediate size 768 per partition,
128 experts and top-k 8. Both GPUs use 48-row tiles for `MIXED`. In `LONG`,
the down projection switches to cooperative tiles first.

| GPU | `STRIPS` | `BATCHED` | `MIXED` | Early `LONG` | Shared `LONG` |
| --- | --- | --- | --- | --- | --- |
| `gfx1100` | 1–2 | 3–64 | 65–1536 | 1537–2815 | 2816+ |
| `gfx1151` | 1–12 | 13–104 | 105–319 | 320–1280 | 1281+ |

In early `LONG`, gate/up uses waves on `gfx1151`. On `gfx1100` it can
share cooperative down tiles for busy experts. The last column covers
batches where both projections use cooperative tiles for the main work.

For this shape on `gfx1100`, `STRIPS` decodes scales in the projection kernels
and sums the top-k contributions in the down kernel. Both projections in
`BATCHED` share an expert worklist. One workgroup builds the list while
others prepare the scale tables for both projections. At 3–10 tokens each
projection uses three-row tiles and a shorter loop for single rows.
At 11–64 tokens the tiles cover five rows and the shorter loop handles
up to three rows. For hidden size 2048, intermediate size 512, 256 experts
and top-k 8, the same tile choices apply at 5–20 and 21–96 tokens.
In both five-row schedules, each single-wave gate/up workgroup handles
up to four tiles from the list for its output columns. The first route
of each expert starts a tile, and each additional tile for that expert
requires five more routes. This bounds the worklist and grid sizes
without reading route counts back to the host.

At 1–4 tokens for this 512-wide intermediate, the direct kernels specialize
on the route count and use static tensor shapes. Each down lane decodes eight
scale codes. It rounds the magnitudes 1 and 1.5 after scaling and derives
the other nonzero levels by adjusting their BF16 exponents. It uses the
full conversion for scales near underflow or overflow and for nonfinite
values.

In `MIXED`, both 2048-wide shapes use one list of 48-row matrix tiles
for gate/up and down. Each expert's last tile runs only the required
16-row bands. The two halves of each wave share decoded weights. Through
16 routes per expert on average, a single gate/up wave reads the scale
table directly. Above that threshold, four waves share a copy in local
memory. With a single matrix list, one workgroup can index up to 8192
routes while other workgroups prepare the scale tables. Larger batches
use a global histogram and scan.

At 40–72 route slots per expert on average, all five measured
`gfx1100` shapes balance pairs of wave tiles. When a list assigns
49–64 rows to one expert, the first wave takes 32 rows and the
second takes 17–32. This keeps the same number of tiles and matrix
operations while giving each wave two active 16-row bands. The same
rule applies to a shared wave tail in `LONG`.

Gate workgroups spread their reads over the input dimension throughout
`MIXED`, up to 96 routes per expert on average. This covers up to 1536
tokens with 128 experts and 3072 tokens with 256 experts. The starting
position advances every 64 output columns, so reordering routes within
an expert preserves the accumulation order. Wave-level down
kernels compute transposed tiles so each lane can write eight consecutive
channels for one route. Above 96 routes per expert on average, down
switches to cooperative tiles of 128 rows and 128 output columns.

During early `LONG` on these two shapes, the worklist builder puts
128-row tiles for experts with at least 224 routes at the front of the
down list if those tiles can hold at least a third of all route slots.
Gate/up consumes this prefix and uses 48-row waves for the remaining
rows. Below that threshold, waves handle all of gate/up. The GPU checks
both thresholds on each graph replay without a host synchronization.

Down runs its short waves before the cooperative tiles. When the prefix
is active, an expert can use one or two waves for a remainder of 1–96
rows. Without a prefix, only experts with at most 128 routes can use two
waves.

The 2048 × 768 shape starts sharing both lists between projections at
2816 tokens. The 2048 × 512 shape starts at 5632 tokens. One list holds
cooperative tiles. The other covers remainders of 1–96 rows with one or
two 48-row wave tiles. Larger remainders use one more cooperative tile.

When both lists are shared, the two shapes use a 256-row cooperative tile. This
covers an expert with about 176 routes in one tile. As the average
approaches 256 routes per expert, the selector returns to 128 rows.
The 2048 × 768 shape switches back at 3713 tokens and the 2048 × 512
shape at 7169 tokens. Aligned 128-row tiles transpose the matrix product
so each lane writes eight consecutive channels. The input and decoded
weights use 32 KiB of shared memory per workgroup. An XOR of the row
and K position replaces padding in shared memory.

For hidden size 2560, intermediate size 640, 512 experts and top-k 10 on
`gfx1100`, the two projections share dot tiles through 40 tokens after
`STRIPS`. At 41–96 tokens they continue sharing three-row dot tiles for
experts with up to five routes. An expert with four or five routes needs
two tiles. Both projections use matrix operations for busier experts.
At 97–1536 tokens both projections share a single matrix list. The down
projection uses four waves per workgroup and transposed tiles. Above
1536 tokens both projections share a cooperative list and a 48-row wave
list. The main tile height depends on how many route slots each expert
would receive under even routing.

| First token count | 1537 | 9012 | 11879 | 15156 | 18023 | 22938 | 29492 | 34407 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main rows | 128 | 192 | 256 | 320 | 192 | 256 | 320 | 256 |

The 192-row tile can cover an expert with roughly 192 routes in one
workgroup. Near 384 routes it takes two workgroups. The same pattern
applies to 320 rows near 320 and 640 routes. Each wave covers 32 rows.
The 192- and 320-row workgroups use 384 and 640 threads respectively.
The final group of weight loaders can have surplus lanes. They read
a valid weight row and skip the corresponding shared-memory write.

The 2816 × 704 shape with 128 experts and top-k 8 on `gfx1100` uses its own
cutoff. At 41–80 tokens both projections use four-row dot tiles for
experts with up to eight routes. At 81–1536 tokens both projections
share a single matrix list. Through 256 tokens the matrix-only down path
processes two 64-element K windows per loop on both 16-row and 48-row
tiles. The last of the eleven windows runs separately. This shape starts
sharing the two long-batch lists at 1601 tokens. For the 2304 × 1152
shape with 128 experts and top-k 8, sharing starts at 1537 tokens.

On `gfx1100`, both of these shapes use transposed down tiles at 384–1536
tokens. Each lane writes eight consecutive channels for one route. The
2816 × 704 shape keeps packed weights cached through 895 tokens and
streams them from 896 tokens. The 2304 × 1152 shape streams packed
weights throughout this range. The wave tails in `LONG` keep their own
layout.

On `gfx1100`, gate/up uses an activation lookup table starting at
the token counts below. Each call fills one FP32 entry per BF16 gate
value. SiTU with a positive linear cap also fills a second table for
the up projection. The tables preserve the same projection
rounding as the inline calculation. They use 256 or 512 KiB at the start
of the existing contribution buffer. Down overwrites this space after
gate/up finishes, so graph replay needs no additional workspace.

At high route density, both projections use 256 rows per cooperative
tile on `gfx1100`, with the 320-row interval above for 2560 × 640.
Density is the average number of route slots per expert,
`tokens × top_k / experts`. The selector uses token counts available
at graph capture. The GPU assigns tiles from the actual expert counts
on each replay.

| Hidden × intermediate | Experts | Top-k | First lookup batch (tokens) | High density (slots per expert) | First high-density batch (tokens) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048 × 512 | 256 | 8 | 3073 | 960 | 30720 |
| 2048 × 768 | 128 | 8 | 1537 | 960 | 15360 |
| 2304 × 1152 | 128 | 8 | 512 | 448 | 7168 |
| 2560 × 640 | 512 | 10 | 7168 | 448 | 22938 |
| 2816 × 704 | 128 | 8 | 1601 | 960 | 15360 |

A 256-row tile uses 512 threads and loads the gate and up planes in
one pass. The activation tile uses 128 bytes of shared memory per
row and the decoded weights use 16 KiB. This gives totals of 32, 40,
48 and 56 KiB for 128, 192, 256 and 320 rows. The same 48-row wave
tiles handle remainders of up to 96 routes per expert. A larger
remainder uses one more cooperative tile.

Before graph capture, the shared lists reserve space using the total
number of route slots. A main tile needs at least 97 routes. Only
one main tile per expert can be partial. For the wave list, an expert
needs one route for its first tile and 49 for its second. These bounds
limit both workspace size and the number of empty workgroups launched
when the routes change during replay.

A route is one token paired with one selected expert. By default, `STRIPS`
uses route-major block order for up to three tokens and striped order for
the rest. It reads routing IDs directly.

On `gfx1100`, a stripe processes a group of column panels before moving
to the next route. This lets nearby routes reuse weights when they select
the same expert. Each striped workgroup stays within one route. The
2048 × 512 gate switches to 64-panel stripes at two tokens while its down
kernel sums all eight routes for each output channel. The 2048 × 768
gate uses route-major order until it switches to grouped tiles at three
tokens. The 2560 × 640 and 2816 × 704 shapes switch to eight-panel
stripes at two and three tokens, respectively.

The other schedules rebuild per-expert worklists on the GPU from the
current IDs. Graph replay can
therefore change expert assignments at a fixed input shape. The final
reduction skips invalid routes and sums contributions in FP32 before
writing BF16 output.
