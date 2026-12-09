# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""RDNA4 W4A4 MoE prefill launch and workspace management."""

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.experts import (
    rdna4_mxfp4_w4a4_moe_flydsl_kernels as kernels,
)
from vllm.model_executor.layers.fused_moe.experts.rdna4_mxfp4_w4a4_moe_config import (
    DEFAULT_PREFILL_CONFIG,
    K_CHUNK,
    MAX_WEIGHT_EXPONENT_SPAN,
    MX_BLOCK_K,
    PrefillConfig,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled


def chunk_major_weight_scales(scales: torch.Tensor) -> torch.Tensor:
    """Group neighboring columns' block scales within each K chunk."""
    experts, columns, blocks = scales.shape
    blocks_per_chunk = K_CHUNK // MX_BLOCK_K
    if blocks % blocks_per_chunk:
        blocks_per_chunk //= 2
    return (
        scales.view(experts, columns, blocks // blocks_per_chunk, blocks_per_chunk)
        .transpose(1, 2)
        .contiguous()
    )


def w_fold_ref(w_scale: torch.Tensor) -> torch.Tensor | None:
    """Choose the weight exponent reference per expert/output column.

    With a shared exponent R, each block fits in E4M3 as code * 2**(scale - R)
    when the relative exponent is in [-5, 6]. Return None to scale by K32
    if any column is outside that range. Call once at weight load.
    """
    s = w_scale.to(torch.int32)
    ref = (s.amax(-1) - 6).clamp_(min=1)
    if not bool(((s.amin(-1) - ref) >= MAX_WEIGHT_EXPONENT_SPAN - 16).all()):
        return None
    return ref.to(torch.uint8).contiguous()


def _workspace_layout(
    M: int, top_k: int, H: int, inter: int, config: PrefillConfig
) -> list[tuple[int, int, torch.dtype]]:
    """(byte offset, elements, dtype) of the flat scratch tensors of
    `mxfp4_moe` in its workspace: the bf16 slot rows, the MXFP4 codes (int32
    words of eight) and scales of the input and of the SiLU-and-mul output,
    and the arrival counters."""
    rows = M * top_k
    expanded = config.preexpand_gate_activations
    parts = [
        (rows * H, torch.bfloat16),
        (M * H // (4 if expanded else 8), torch.int32),
        (M * H // MX_BLOCK_K, torch.int32 if expanded else torch.uint8),
        (rows * inter // 8, torch.int32),
        (rows * inter // MX_BLOCK_K, torch.uint8),
        (config.down_groups(H) * M if config.fuse_down_reduce else 0, torch.int32),
    ]
    layout, off = [], 0
    for n, dtype in parts:
        layout.append((off, n, dtype))
        off = round_up(off + n * dtype.itemsize, 256)
    return layout


def workspace_bytes(
    M: int,
    top_k: int,
    H: int,
    inter: int,
    *,
    config: PrefillConfig = DEFAULT_PREFILL_CONFIG,
) -> int:
    """Bytes of workspace `mxfp4_moe` needs for M tokens."""
    off, n, dtype = _workspace_layout(M, top_k, H, inter, config)[-1]
    return off + n * dtype.itemsize


def mxfp4_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    w13_ref: torch.Tensor | None,
    w2_ref: torch.Tensor | None,
    *,
    config: PrefillConfig = DEFAULT_PREFILL_CONFIG,
) -> None:
    """The routed experts of a W4A4 MXFP4 MoE with SiLU-and-mul into
    output [M, H], as the OCP MX emulation computes them: MXFP4-quantized x,
    gate_up, silu_and_mul, MXFP4 quantization, down weighted by the router,
    moe_sum.

    Every top-k id must name one of the w13.size(0) experts. workspace: at
    least workspace_bytes(M, top_k, H, I) bytes, not overlapping output.
    w13_ref / w2_ref: w_fold_ref of the weight scales.
    Each projection expects chunk-major scales when its pipeline requests them.
    """
    M, top_k = topk_ids.shape
    H, inter = x.size(1), w13.size(1) // 2
    if not config.supports_shape(H, inter):
        raise ValueError(f"unsupported prefill shape: hidden={H}, intermediate={inter}")

    ws = workspace.view(-1).view(torch.uint8)
    slots, aq, a_scale, hq, h_scale, counters = [
        ws[off : off + n * dtype.itemsize].view(dtype)
        for off, n, dtype in _workspace_layout(M, top_k, H, inter, config)
    ]
    sorted_ids, expert_ids, num_post = moe_align_block_size(
        topk_ids, config.tile_m, w13.size(0)
    )
    blocks = expert_ids.numel()
    stream = torch.cuda.current_stream(x.device)
    w13, w2 = [t.view(torch.int32).view(-1) for t in (w13, w2)]
    gate_scale_dtype = torch.int16 if H % K_CHUNK else torch.int32
    down_scale_dtype = torch.int16 if inter % K_CHUNK else torch.int32
    w13_scale = w13_scale.view(gate_scale_dtype).view(-1)
    w2_scale = w2_scale.view(down_scale_dtype).view(-1)
    # Stand-in for the kernel arguments a variant does not read.
    unused = num_post

    quant_groups = M * (H // MX_BLOCK_K)
    routed_rows = M * top_k
    down_groups = config.down_groups(H)
    gate_up_groups = (2 * inter // config.tile_n) // config.gate_up_tiles(2 * inter)
    quant = kernels.compile_quant(
        config.quant_threads,
        expand=config.preexpand_gate_activations,
        chain=config.preexpand_gate_activations
        and H % K_CHUNK == 0
        and config.chain_gate_up
        and w13_ref is not None,
    )
    _run_compiled(
        quant,
        x.view(-1), aq, a_scale, quant_groups,
        cdiv(quant_groups, config.quant_threads), stream,
    )  # fmt: skip
    gate_up = kernels.compile_gemm(
        N=2 * inter,
        K=H,
        top_k=top_k,
        gate_up=True,
        fold_weights=w13_ref is not None,
        config=config,
    )
    down = kernels.compile_gemm(
        N=H,
        K=inter,
        top_k=top_k,
        gate_up=False,
        fold_weights=w2_ref is not None,
        config=config,
    )
    _run_compiled(
        gate_up,
        aq, a_scale, w13, w13_scale, sorted_ids, expert_ids, num_post, hq, h_scale,
        unused.view(torch.float32), unused,
        unused.view(torch.uint8) if w13_ref is None else w13_ref.view(-1),
        routed_rows, blocks, blocks * gate_up_groups, stream,
    )  # fmt: skip
    if config.fuse_down_reduce:
        counters.zero_()
    _run_compiled(
        down,
        hq, h_scale, w2, w2_scale, sorted_ids, expert_ids, num_post, slots,
        counters if config.fuse_down_reduce else unused,
        topk_weights.view(-1), output.view(-1),
        unused.view(torch.uint8) if w2_ref is None else w2_ref.view(-1),
        routed_rows, blocks, blocks * down_groups, stream,
    )  # fmt: skip
    if not config.fuse_down_reduce:
        ops.moe_sum(slots.view(M, top_k, H), output)
