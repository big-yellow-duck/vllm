#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tool=../vllm-bench-collection/guidellm-benchmark-compare/scripts
py=.venv/bin/python
PYTHONPYCACHEPREFIX="$PWD/bytecode" "$py" -m py_compile "$tool"/*.py
"$py" select-runs.py
"$py" audit-pair.py
"$py" "$tool/summarize_guidellm.py" baseline-selected.json candidate-selected.json >table.md
"$py" "$tool/plot_compare_multiturn.py" --report 'vLLM emulation=baseline-selected.json' --report 'AITER FlyDSL=candidate-selected.json' --title 'Qwen3.8-27B MXFP4 · Radeon 8060S · Octave K3V4' --output-dir evidence
"$py" write_report.py
cat table.md evidence/throughput.csv
