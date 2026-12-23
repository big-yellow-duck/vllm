#!/usr/bin/env bash
# Usage: MAX_LEN=24576 bash serve.sh bf16  (or octave)
# Use the benchmark build and pinned model snapshots in the local HF cache.
set -euo pipefail
export HF_HUB_OFFLINE=1 VLLM_PLUGINS='' ROCR_VISIBLE_DEVICES="${GPU:-0}"
model=meta-models/Muse-Glimmer-1.5-30B-NVFP4
case ${1:?expected octave or bf16} in
  octave) backend=ROCM_OCTAVE; dtype=octave_k3v4; port=8000;;
  bf16) backend=TRITON_ATTN; dtype=auto; port=8000;;
  *) exit 2;;
esac
spec=$(printf '{"method":"dflash","model":"%s-assistant","num_speculative_tokens":15,"attention_backend":"%s"}' "$model" "$backend")
exec python -m vllm.entrypoints.cli.main serve "$model" \
  --host 127.0.0.1 --port "$port" --dtype bfloat16 \
  --max-model-len "${MAX_LEN:-266240}" --max-num-seqs 8 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.9 --kv-cache-memory-bytes 8589934592 \
  --kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a4":"flydsl","nvfp4_w4a16":"flydsl"}}' --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
  --kv-cache-dtype "$dtype" --attention-backend "$backend" --speculative-config "$spec" \
  -cc '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8]}'
