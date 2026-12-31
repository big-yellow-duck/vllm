#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
worker="$root/third_party/rdna-bf16"
(
    cd "$worker"
    sha256sum --quiet -c SHA256SUMS
)
export PYTHONPATH="$worker${PYTHONPATH:+:$PYTHONPATH}"

case "${1:-}" in
    verify)
        exec python -I -B "$worker/verify_routes.py"
        ;;
    inspect)
        shift
        exec python -B -m integration.backend "$@"
        ;;
    serve)
        shift
        exec python -m vllm.entrypoints.cli.main serve "$@" \
            --worker-extension-cls integration.RDNAWorker
        ;;
    *)
        echo "Usage: $0 verify | inspect ARCH [options] | serve MODEL [options]" >&2
        exit 2
        ;;
esac
