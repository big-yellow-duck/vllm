# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time one dense D128 Glimmer attention layer on gfx1100, gfx1151 or RDNA4.

    python benchmarks/kernels/benchmark_rocm_octave_d128.py --check --glimmer
    python benchmarks/kernels/benchmark_rocm_octave_d128.py --window 2048
    python benchmarks/kernels/benchmark_rocm_octave_d128.py --draft --query 16

A query of 1..128 tokens uses packed decode/verification. Longer chunks
use live BF16 K/V and a tiled packed prefix. The HIP graph includes all
attention launches (rotation, staging, merge and repair where applicable).
The cache store is outside timing. Replays reuse the same shuffled pages.
"""

import argparse
import math

import torch

from vllm.triton_utils import triton
from vllm.v1.attention.ops import rocm_octave as sq
from vllm.v1.attention.ops.rocm_octave_rdna4 import TunedHipOctave

DIM, HEADS = 128, 32
SCALE = DIM**-0.5
CACHE = "octave_k3v4"


def check_output(out, q, cache, slots, fmt, key, value, window, draft):
    """Check sampled rows without constructing a full prefill score matrix."""
    n, t = slots.numel(), q.size(0)
    page = cache.size(2)
    start = max(0, n - t + 1 - window) if window else 0
    active = slots[start:]
    k, v = sq.reference_dequantize(cache[active // page, :, active % page], fmt)
    if t > 128:
        k[-t:], v[-t:] = key[-t:], value[-t:]
    heads = k.size(1)
    rows = torch.tensor(sorted({0, t // 2, t - 1}), device=q.device)
    pos = torch.arange(start, n, device=q.device)
    distance = n - t + rows[:, None] - pos
    mask = torch.ones_like(distance, dtype=torch.bool) if draft else distance >= 0
    if window:
        mask &= distance.abs() < window
    query = q[rows].float().view(len(rows), heads, -1, DIM)
    scores = torch.einsum("thgd,shd->thgs", query, k) * SCALE
    probs = scores.masked_fill(~mask[:, None, None], -torch.inf).softmax(-1)
    ref = torch.einsum("thgs,shd->thgd", probs, v).reshape(-1, HEADS, DIM)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[rows], ref, rtol=0.004, atol=0.004)
    return (out[rows] - ref).abs().max().item()


def benchmark(engine, n, t, page, window, draft, check, glimmer):
    device = torch.device("cuda")
    kv = 8 if draft else 2
    pages = math.ceil(n / page)
    fmt = engine.layout(CACHE)
    signs = sq.sign_bits(DIM).to(device)
    table = torch.randperm(pages, device=device, dtype=torch.int32)[None]
    pos = torch.arange(n, device=device)
    slots = table[0, pos // page].long() * page + pos % page
    cache = torch.empty(
        pages, kv, page, fmt.slot_bytes, device=device, dtype=torch.uint8
    )
    key, value = torch.randn(2, n, kv, DIM, device=device, dtype=torch.bfloat16)
    query = torch.randn(t, HEADS, DIM, device=device, dtype=torch.bfloat16)
    if glimmer:
        key = torch.nn.functional.rms_norm(key.float(), (DIM,)).bfloat16()
        query = (torch.nn.functional.rms_norm(query.float(), (DIM,)) * 3.87).bfloat16()
    engine.store(key, value, cache, slots, signs, CACHE)
    out = torch.empty_like(query, dtype=torch.float32)
    seq = torch.tensor([n], device=device, dtype=torch.int32)
    if t <= 128:
        path = "draft" if draft else "decode"
        mapping = torch.zeros(t, device=device, dtype=torch.int32)
        ends = torch.arange(n - t + 1, n + 1, device=device, dtype=torch.int32)
        splits = engine.suggest_splits(
            query, cache, table, CACHE, context_capacity=window or n, causal=not draft
        )
        scratch = (
            torch.empty(t, HEADS, splits, DIM + 2, device=device, dtype=torch.float32)
            if splits > 1
            else None
        )

        def run():
            engine.decode(
                query,
                cache,
                table,
                mapping,
                ends,
                signs,
                CACHE,
                non_causal_lens=seq if draft else None,
                window=window,
                splits=splits,
                out=out,
                scratch=scratch,
            )
    else:
        starts = torch.tensor([0, t], device=device, dtype=torch.int32)
        path, buffers = engine.prefill_workspace(
            query, cache, table, n, SCALE, 2 << 30, window=window
        )
        assert path == "tiled"
        ((shape, dtype),) = buffers
        tiles = torch.empty(shape, dtype=dtype, device=device)

        def run():
            engine.prefill(
                query,
                key[-t:],
                value[-t:],
                cache,
                table,
                starts,
                seq,
                signs,
                CACHE,
                window=window,
                out=out,
                tiles=tiles,
            )

    run()
    ms = triton.testing.do_bench_cudagraph(run, rep=50, return_mode="median")
    error = "-"
    if check:
        max_error = check_output(
            out, query, cache, slots, fmt, key, value, window, draft
        )
        error = f"{max_error:.3g}"
    print(f"{path},{n},{t},{window},{page},{ms * 1000:.2f},{error}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, nargs="+", default=[2048, 32768, 262144])
    parser.add_argument("--query", type=int, nargs="+", default=[1, 16, 1024])
    parser.add_argument("--page", type=int, default=16)
    parser.add_argument("--window", type=int, default=0)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--glimmer",
        action="store_true",
        help="Normalize Q and K and multiply Q by 3.87 as in Glimmer.",
    )
    args = parser.parse_args()
    if args.page < 16 or args.page & (args.page - 1):
        parser.error("page must be a power of two of at least 16")
    if min(args.query) < 1 or max(args.query) > min(args.context) or args.window < 0:
        parser.error("require 1 <= query <= context and window >= 0")
    if args.draft and args.glimmer:
        parser.error("--glimmer applies only to the target model")
    if args.draft and max(args.query) > 128:
        parser.error("draft verification supports up to 128 query tokens")
    torch.manual_seed(2026)
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    engine = TunedHipOctave(DIM, DIM, arch)
    print("path,context,query,window,page,median_us,max_abs_error")
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in args.context:
            for t in args.query:
                benchmark(
                    engine,
                    n,
                    t,
                    args.page,
                    args.window,
                    args.draft,
                    args.check,
                    args.glimmer,
                )


if __name__ == "__main__":
    main()
