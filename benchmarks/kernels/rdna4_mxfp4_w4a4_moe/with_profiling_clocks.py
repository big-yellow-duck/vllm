# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run a counter collection with a scoped AMDGPU profiling state."""

import argparse
import ctypes
import os
import subprocess
from contextlib import ExitStack

GET_STABLE_PSTATE = 5
SET_STABLE_PSTATE = 6
STANDARD = 1
PEAK = 4
NONE = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", choices=("standard", "peak"), default="standard")
    parser.add_argument(
        "render_node", help="DRM render node for the GPU being measured"
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error("a profiler command is required")

    drm = ctypes.CDLL("libdrm_amdgpu.so.1")
    uint = ctypes.c_uint32
    handle = ctypes.c_void_p
    signatures = {
        "amdgpu_device_initialize": [
            ctypes.c_int,
            ctypes.POINTER(uint),
            ctypes.POINTER(uint),
            ctypes.POINTER(handle),
        ],
        "amdgpu_device_deinitialize": [handle],
        "amdgpu_cs_ctx_create": [handle, ctypes.POINTER(handle)],
        "amdgpu_cs_ctx_free": [handle],
        "amdgpu_cs_ctx_stable_pstate": [handle, uint, uint, ctypes.POINTER(uint)],
    }

    def check(result, function, _args):
        if result:
            raise OSError(
                -result, f"{function.__name__} failed ({os.strerror(-result)})"
            )
        return result

    for name, signature in signatures.items():
        function = getattr(drm, name)
        function.argtypes = signature
        function.restype = ctypes.c_int
        function.errcheck = check

    with ExitStack() as cleanup:
        fd = os.open(args.render_node, os.O_RDWR)
        cleanup.callback(os.close, fd)
        device = handle()
        drm.amdgpu_device_initialize(
            fd, ctypes.byref(uint()), ctypes.byref(uint()), ctypes.byref(device)
        )
        cleanup.callback(drm.amdgpu_device_deinitialize, device)
        context = handle()
        drm.amdgpu_cs_ctx_create(device, ctypes.byref(context))
        cleanup.callback(drm.amdgpu_cs_ctx_free, context)
        state = uint()
        drm.amdgpu_cs_ctx_stable_pstate(
            context, GET_STABLE_PSTATE, NONE, ctypes.byref(state)
        )
        if state.value != NONE:
            raise RuntimeError(
                f"{args.render_node} already has profiling state {state.value}"
            )
        profile_state = STANDARD if args.state == "standard" else PEAK
        drm.amdgpu_cs_ctx_stable_pstate(context, SET_STABLE_PSTATE, profile_state, None)
        cleanup.callback(
            drm.amdgpu_cs_ctx_stable_pstate, context, SET_STABLE_PSTATE, NONE, None
        )
        return subprocess.run(args.command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
