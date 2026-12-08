#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
work_dir=/work/benchmarks/kernels/rdna4_mxfp4_w4a4_moe
cache_dir=/var/tmp/rdna4-w4a4-moe
host_cache="${XDG_CACHE_HOME:-$HOME/.cache}/vllm-rdna4-w4a4-moe"
image='vllm/vllm-openai-rocm@sha256:ae33d5e7466ab2ca373570f3b81bf6555272dddf74b650e965611e435ea897a3'
model_store="${QWEN4_MODEL_STORE:-$HOME/.cache/huggingface/hub}"
entrypoint=python

if [[ "${1:-}" == --profile ]]; then
    entrypoint=rocprofv3
    shift
fi

if [[ "${1:-}" == --quark-jit ]]; then
    # Quark's ROCm JIT writes hipified files into its installed package.
    access=(
        --user 0:0 -v "$repo_root:/work:ro" --tmpfs "$cache_dir:exec,mode=1777"
        -e PYTORCH_ROCM_ARCH=gfx1201 -e MAX_JOBS=4 -e PYTHONDONTWRITEBYTECODE=1
        -e "TORCH_EXTENSIONS_DIR=$cache_dir/torch-ext"
    )
    shift
else
    mkdir -p -- "$host_cache"
    access=(
        --user "$(id -u):$(id -g)" -v "$repo_root:/work"
        -v "$host_cache:$cache_dir"
    )
fi

exec docker run --rm --device=/dev/kfd --device=/dev/dri --ipc=host \
    "${access[@]}" -e ROCR_VISIBLE_DEVICES -e "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}" \
    -e "XDG_CACHE_HOME=$cache_dir" -e "FLYDSL_RUNTIME_CACHE_DIR=$cache_dir/flydsl" \
    -e FLYDSL_DEBUG_DUMP_ASM -e FLYDSL_DUMP_DIR -e FLYDSL_RUNTIME_ENABLE_CACHE \
    -e "AITER_JIT_DIR=$cache_dir/aiter" -e "AITER_ROOT_DIR=$cache_dir/aiter-cpp" \
    -e "TRITON_CACHE_DIR=$cache_dir/triton" \
    -v "$model_store:/models:ro" -w "$work_dir" --entrypoint "$entrypoint" "$image" "$@"
