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

## FP8 weight-only linear layers on gfx1151

The ROCm W8A16 selector can use FlyDSL for dense E4M3FN projections with
BF16 inputs and outputs. Install the optional kernel package from a local
FlyDSL layout notes checkout into the vLLM environment. For sibling checkouts
run this from the vLLM root with the ROCm build of PyTorch already installed.

```bash
uv pip install --no-deps ../flydsl-layout-notes/experiments/fp8-w8a16-rdna3/adaptive
```

This path requires FlyDSL 0.4.1 or newer. With automatic backend selection,
`Rdna3FlydslW8A16Fp8LinearKernel` handles the shapes in
`flydsl_w8a16.SUPPORTED_SHAPES`. Other tensor- or channel-scaled shapes keep
the Torch fallback. Use
`VLLM_DISABLED_KERNELS=Rdna3FlydslW8A16Fp8LinearKernel` to compare the
same W8A16 model with Torch. Forcing `flydsl` for `w8a16_fp8` requires every
such layer to be supported.

The loader packs one byte per weight and keeps a single multiplier when
all channels share it. Fused projections with distinct shard scales keep
one multiplier per output channel. Each call selects a tile using the
flattened token count, accumulates in FP32 and applies the scale before
writing BF16. Prefills longer than 8,192 rows use multiple launches into
one output tensor to keep offsets within the signed 32-bit buffer limit.
Block scales along K and routed experts use separate kernels.

Use a weight-only checkpoint, for example a compressed-tensors FP8
configuration with `input_activations` set to `null`, or a ModelOpt
`W8A16_FP8` layer. Installing the package leaves W8A8 recipes unchanged.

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

With ROCm on `gfx110x` or `gfx115x` and FlyDSL 0.4.1 or newer,
`--moe-backend auto` selects FlyDSL for eligible NVFP4 experts.
To require this backend, run:

```bash
vllm serve nvidia/Qwen3-30B-A3B-NVFP4 --dtype bfloat16 --moe-backend flydsl
```

The kernels read packed checkpoint weights directly. Both projections use
BF16 activations. The gate/up kernel supports SiLU (SwiGLU), tanh-approximated
GELU (GeGLU) and SiTU with separate gate and up halves. SiTU requires a
positive finite `activation_situ_beta`. A positive `activation_situ_linear_beta`
also soft-caps the up projection. An absent or nonpositive value leaves it
unchanged. The kernel requires separate gate/up halves and a single expert rank.
On gfx1151, Inkling 2 Mini converts its interleaved rows and scales at load
time when explicitly launched with `--moe-backend flydsl`. Its MXFP8 layers
stay on Triton. Inkling's `auto` setting keeps both formats on Triton.

The hidden and per-partition intermediate dimensions must be multiples of 16.
Each expert's packed gate/up projection must be smaller than 2 GiB.
The combined weights can exceed 2 GiB because expert offsets use 64 bits.
ModelOpt layers can also restore preprocessed FlyDSL weights.

For W4A4 checkpoints, this weight-only fallback skips activation rounding.
With `VLLM_STRICT_QUANT_SCHEME=1` or per-token activation quantization,
automatic selection skips the FlyDSL MoE backend for W4A4. W4A16 checkpoints
remain eligible in strict mode.

The selector uses six schedules. On `gfx1151`, it matches the hidden and
intermediate dimensions, expert count and top-k to a tuned configuration.
The token count determines the schedule. Small batches can use different
dot product layouts for gate/up and down. Large batches can choose the
tile height of each projection independently. Other shapes and devices
keep the default policy. The GPU rebuilds expert worklists from the current
routing IDs, so graph replay can change expert assignments at a fixed shape.
