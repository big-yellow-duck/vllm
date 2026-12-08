# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run the pinned vLLM tests against checkout Python and nightly ROCm ops."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
tests = ROOT / "tests/kernels/moe/test_rdna4_mxfp4_w4a4_moe.py"

# The source checkout supplies Python, and the matching nightly wheel supplies
# the compiled extension modules used by the prefill tests.
installed = importlib.util.find_spec("vllm")
if installed is None or installed.submodule_search_locations is None:
    raise ModuleNotFoundError("the pinned nightly vLLM wheel is required")
installed_package = list(installed.submodule_search_locations)
sys.path.insert(0, str(ROOT))
import vllm  # noqa: E402

vllm.__path__.extend(installed_package)

if "--decode-op" in sys.argv:
    from benchmark_sparse import ensure_decode_op

    ensure_decode_op()
    sys.argv.remove("--decode-op")

raise SystemExit(pytest.main([str(tests), *sys.argv[1:]]))
