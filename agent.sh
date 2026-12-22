#!/usr/bin/env bash
set -euo pipefail
arm=${1:?baseline or candidate}
exec /tmp/bench-cli/bin/guidellm run \
  --config /experiment/vllm-bench-collection/benchmarks-configs/simple-agent-multiturn-prefix-cache.json \
  --tokenizer kind=huggingface_auto,model=/model \
  --output "kind=json,path=/experiment/octave-k3v4/$arm-agent.json" \
  --disable-console-interactive > "/experiment/octave-k3v4/$arm-agent.log" 2>&1
