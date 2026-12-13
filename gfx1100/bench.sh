#!/bin/bash
set -eu
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
../vllm-bench-collection/.venv/bin/guidellm run --config scenario.json --tokenizer "kind=huggingface_auto,model=$PWD/model" --output "kind=json,path=$1/agent-multiturn-benchmarks.json"
