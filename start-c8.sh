#!/usr/bin/env bash
set -eu
arm=$1
cd /tmp/mx-current
export VLLM_LOGGING_CONFIG_PATH=/experiment/logging.json PYTHONPATH=$PWD:/repo:$PWD/fly FLYDSL_RUNTIME_CACHE_DIR=/tmp/mx-cache
export VLLM_ROCM_USE_AITER=0
case $arm in
 baseline) backend=emulation;;
 candidate) backend=aiter;;
esac
exec uv run --no-project .venv/bin/python /experiment/octave-k3v4/serve.py serve /model --served-model-name qwen38-mxfp4 --dtype bfloat16 --language-model-only --enable-prefix-caching --max-model-len 32768 --max-num-batched-tokens 8192 --max-num-seqs 16 --kv-cache-memory-bytes 25769803776 --kv-cache-dtype octave_k3v4 --kernel-config "{\"linear_backend_per_quant\":{\"mxfp4\":\"$backend\"}}" --host 0.0.0.0 --port 8000 >/experiment/octave-k3v4/$arm-c8.log 2>&1
