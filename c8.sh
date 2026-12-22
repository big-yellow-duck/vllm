#!/usr/bin/env bash
set -euo pipefail
arm=${1:?baseline or candidate}
exec /tmp/bench-cli/bin/guidellm run \
  --config /experiment/octave-k3v4/identical-c8.json \
  --tokenizer kind=huggingface_auto,model=/model \
  --output "kind=json,path=/experiment/octave-k3v4/$arm-agent.json" \
  --disable-console-interactive > "/experiment/octave-k3v4/$arm-agent.log" 2>&1
