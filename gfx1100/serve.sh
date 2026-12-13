#!/bin/bash
set -eu
case "$1" in
 upstream-default) src=upstream; extra=();;
 flydsl) src=candidate; extra=(--kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a4":"flydsl"}}');;
 *) exit 2;;
esac
export HF_HUB_OFFLINE=1 PYTHONPATH=/tmp/$src VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
export VLLM_LOGGING_CONFIG_PATH=/bench/log.json
export VLLM_CACHE_ROOT=/tmp/cache-$src
echo $$ >/tmp/server.pid
exec vllm serve /bench/model --served-model-name QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 --host 127.0.0.1 --port 8001 --quantization compressed-tensors --dtype bfloat16 --language-model-only --max-model-len 24576 --max-num-seqs 8 --max-num-batched-tokens 8192 --enable-prefix-caching --attention-backend ROCM_OCTAVE --kv-cache-dtype octave_k3v3_compact --kv-cache-memory-bytes 6442450944 --reasoning-parser qwen3 -tp 2 "${extra[@]}"
