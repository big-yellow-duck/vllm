"""Opt-in Qwen4 HC up and gated mean. Other models keep their own module calls."""

import json
import logging
import torch

from . import _ARCHES, _ROOT, _direct_ops, _capture_routes

NAME = "hc_up_mix"


def specs(arch, eager=False):
    if arch not in _ARCHES:
        return {}
    path = (
        _ROOT
        / ("lab" + arch[3:])
        / "rdna_linear"
        / ("hc_eager_routes.json" if eager else "hc_routes.json")
    )
    if not path.is_file():
        return {}
    from hc_gated.plans import parse, GRAPHS

    entries = {}
    for key, spec in json.loads(path.read_bytes()).items():
        target, m, pitch = parse(key)
        if (
            target != arch
            or (not eager and m not in GRAPHS)
            or spec.get("kernel") not in ("wmma", "dot", "split", "subwave")
        ):
            raise ValueError(f"Invalid HC entry {key}")
        # The last field refers to the low-rank activation. The weight
        # itself must have a compact 256-element pitch in both cases.
        entries[m, 8192, 256, pitch] = spec
    return entries


def plans(table):
    if not table:
        return {}
    from hc_gated.plans import resolve

    return {shape: resolve(spec) for shape, spec in table.items()}


def independent(a, b, x, native):
    if native:
        from vllm.models.qwen4_exp.amd.ops.rdna import hc_silu_up_mix

        return hc_silu_up_mix(x, a, b)
    from vllm.models.qwen4_exp.amd.ops.hc import hc_gate_mix, hc_silu

    gate = torch.ops.vllm.rocm_unquantized_gemm(hc_silu(a, 4), b, None)
    return hc_gate_mix(x, gate, 4)


def apply(plan, a, b, x):
    op, cfg = plan
    if not cfg.silu:
        from vllm.models.qwen4_exp.amd.ops.hc import hc_silu

        a = hc_silu(a, 4)
    return op(a, b, x, cfg)


class HCDispatcher:
    def __init__(
        self, device, arch, graph, eager, *, capturing, in_forward, fallback=independent
    ):
        self.device = device
        self.arch = arch
        self.graph = graph
        self.eager = eager
        self.capturing = capturing
        self.in_forward = in_forward
        self.fallback = fallback
        self.ready = set()
        self.captured = set()
        self.cold_misses = set()

    def __call__(self, a, b, x, native=False):
        if (
            any(
                t.device != self.device
                or t.ndim != 2
                or t.layout != torch.strided
                or t.dtype != torch.bfloat16
                or t.stride(1) != 1
                or t.is_neg()
                or t.data_ptr() % 16
                for t in (a, b, x)
            )
            or a.size(1) != 256
            or b.shape != (8192, 256)
            or b.stride(0) != 256
            or x.shape != (a.size(0), 8192)
            or x.stride(0) != 8192
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cuda")
            or torch.are_deterministic_algorithms_enabled()
            or (x.is_cuda and torch.cuda.current_device() != self.device.index)
            or native != (self.arch == "gfx1151" and a.size(0) in (1, 2, 4))
        ):
            return self.fallback(a, b, x, native)
        shape = (a.size(0), 8192, 256, a.stride(0))
        plan = self.graph.get(shape)
        if self.capturing():
            if plan is not None:
                if shape in self.ready:
                    self.captured.add(shape)
                    return apply(plan, a, b, x)
                self.cold_misses.add(shape)
            return self.fallback(a, b, x, native)
        eager = self.eager.get(shape)
        if plan is not None and shape not in self.ready and self.in_forward():
            y = apply(plan, a, b, x)
            self.ready.add(shape)
            if plan == eager:
                return y
        if eager is not None:
            return apply(eager, a, b, x)
        return self.fallback(a, b, x, native)


def register(dispatch, key="CUDA", name=NAME):
    if hasattr(torch.ops.rdna_flydsl_bf16, name):
        return None
    lib = torch.library.Library("rdna_flydsl_bf16", "FRAGMENT")
    lib.define(f"{name}(Tensor a, Tensor b, Tensor x, bool native) -> Tensor")
    lib.impl(name, dispatch, key, allow_override=False)

    @torch.library.register_fake(f"rdna_flydsl_bf16::{name}", lib=lib)
    def fake(a, b, x, native):
        return x.new_empty((a.shape[0], 2048))

    return lib


def install(worker, arch, in_forward):
    graph = plans(_capture_routes(worker.vllm_config, specs(arch)))
    eager = plans(specs(arch, True))
    if not graph and not eager:
        return
    if eager and arch in ("gfx1100", "gfx1151", "gfx1201"):
        # Only eager launches benefit from caching the validated parameters.
        # Reuse the same callable for a matching graph warmup so the dry run
        # still launches that operator exactly once.
        from hc_gated.validated import bind

        shared = {k: v for k, v in graph.items() if eager.get(k) == v}
        warmed, eager = bind(worker.device, shared, eager)
        graph.update(warmed)
    dispatch = HCDispatcher(
        worker.device,
        arch,
        graph,
        eager,
        capturing=torch.cuda.is_current_stream_capturing,
        in_forward=in_forward,
    )
    lib = register(dispatch)
    if lib is None:
        return
    worker._rdna_libs[NAME] = lib
    worker._rdna_dispatch[NAME] = dispatch
    _direct_ops[NAME] = getattr(torch.ops.rdna_flydsl_bf16, NAME)
    logging.getLogger("vllm.rdna_bf16").info(
        "RDNA BF16 %s HC mix, %d graph and %d eager routes",
        arch,
        len(graph),
        len(eager),
    )


def eligible(up):
    from vllm.model_executor.layers.linear import (
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm

    return (
        type(up) is ReplicatedLinear
        and type(up.quant_method) is UnquantizedLinearMethod
        and up.quant_method._gemm_impl is rocm_unquantized_gemm
        and up.bias is None
        and not up.return_bias
        and not up.skip_bias_add
        and up.weight.dtype == torch.bfloat16
        and up.weight.shape == (8192, 256)
        and up.weight.is_contiguous()
        and not up._forward_hooks
        and not up._forward_pre_hooks
        and not up._backward_hooks
        and not up._backward_pre_hooks
        and "forward" not in up.__dict__
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
    )


def project(x, a, up, streams, native=False):
    """Return None for the existing vLLM path if the layer is ineligible."""
    op = _direct_ops.get(NAME)
    if (
        op is None
        or streams != 4
        or not x.is_cuda
        or x.ndim != 2
        or a.ndim != 2
        or a.dtype != torch.bfloat16
        or x.dtype != torch.bfloat16
        or a.size(1) != 256
        or x.size(1) != 8192
        or a.size(0) != x.size(0)
        or x.device != a.device
        or not eligible(up)
        or up.weight.device != x.device
    ):
        return None
    return op(a, up.weight, x, native)
