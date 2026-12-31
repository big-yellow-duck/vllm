"""Optional Qwen GDN and QSA pairs for serial, unquantized projections."""

from importlib import import_module
import json
import logging

import torch
from . import _ARCHES, _ROOT, _capture_routes, _direct_ops


_WIDTHS = {"gdn": ((12288, 64), (6144, 32)), "qsa": ((9216, 640), (4608, 640))}


def specs(arch, family="gdn"):
    if arch not in _ARCHES:
        return {}
    path = _ROOT / ("lab" + arch[3:]) / f"rdna_linear/{family}_pair_routes.json"
    if not path.is_file():
        return {}
    # The two proportional interleaves use the gfx1100 QSA 36:5 or 72:5
    # tile ratio. GDN has an integral ratio and its own interleave.
    orders = (
        (0, 1, 2)
        if family == "gdn"
        else ((0, 1, 3, 4) if arch == "gfx1100" else (0, 1))
    )
    rows = {}
    for key, value in json.loads(path.read_text()).items():
        isa, *numbers = key.split("/")
        m, n, aux, k, pitch, other = map(int, numbers)
        if (
            isa != arch
            or m not in (*range(1, 9), 16, 24, 32, 40, 48, 56, 64, 128, 256, 512)
            or (n, aux) not in _WIDTHS[family]
            or k != 2048
            or pitch != other
            or pitch not in (2048, 2112)
            or set(value) != {"order", "config"}
            or type(value["order"]) is not int
            or value["order"] not in orders
            or not isinstance(value["config"], dict)
            or not isinstance(value["config"].get("kernel"), str)
            or (
                value["order"] in (3, 4)
                and value["config"]["kernel"] in ("pair_prefetch", "local_k", "stage_a")
            )
        ):
            raise ValueError(f"Invalid {family} entry {key}")
        rows[m, n, aux, k, pitch, other] = value
    return rows


def plans(arch, config, family="gdn"):
    active = _capture_routes(config, specs(arch, family))
    if not active:
        return {}
    module = "lab1201" if arch == "gfx1201" else "lab1100"
    prepare = import_module(module + ".rdna_linear.paired").prepare
    return {shape: prepare(shape, spec) for shape, spec in active.items()}


def independent(x, q, b):
    # Go through the registered vLLM operator so separately validated routes
    # and the stock fallback keep their warmup and capture behavior.
    op = torch.ops.vllm.rocm_unquantized_gemm
    return op(x, q, None), op(x, b, None)


class PairDispatcher:
    def __init__(self, device, graph, *, capturing, in_forward, fallback=independent):
        self.device = device
        self.graph = graph
        self.eager = {}
        self.in_forward = in_forward
        self.capturing = capturing
        self.fallback = fallback
        self.ready = set()
        self.captured = set()
        self.cold_misses = set()

    def __call__(self, x, q, b):
        if any(
            t.device != self.device
            or t.layout != torch.strided
            or t.ndim != 2
            or t.dtype != torch.bfloat16
            for t in (x, q, b)
        ) or not x.size(1) == q.size(1) == b.size(1):
            return self.fallback(x, q, b)
        shape = (x.size(0), q.size(0), b.size(0), x.size(1), q.stride(0), b.stride(0))
        plan = self.graph.get(shape)
        if (
            plan is None
            or x.stride() != (x.size(1), 1)
            or any(
                t.is_neg() or t.stride(1) != 1 or t.data_ptr() % 16 for t in (x, q, b)
            )
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cuda")
            or torch.are_deterministic_algorithms_enabled()
            or (x.is_cuda and torch.cuda.current_device() != self.device.index)
        ):
            return self.fallback(x, q, b)
        if self.capturing():
            if shape in self.ready and plan.ready(self.device):
                result = plan.checked(x, q, b)
                self.captured.add(shape)
                return result
            self.cold_misses.add(shape)
        elif shape not in self.ready and self.in_forward():
            plan.checked(x, q, b)
            self.ready.add(shape)
        return self.fallback(x, q, b)


def register(dispatch, key="CUDA", name="gdn_pair"):
    if hasattr(torch.ops.rdna_flydsl_bf16, name):
        return None
    lib = torch.library.Library("rdna_flydsl_bf16", "FRAGMENT")
    lib.define(f"{name}(Tensor x, Tensor q, Tensor b) -> (Tensor, Tensor)")
    lib.impl(name, dispatch, key, allow_override=False)

    @torch.library.register_fake(f"rdna_flydsl_bf16::{name}", lib=lib)
    def fake(x, q, b):
        return x.new_empty((x.size(0), q.size(0))), x.new_empty((x.size(0), b.size(0)))

    return lib


def install(worker, arch, in_forward, family="gdn"):
    name = family + "_pair"
    graph = plans(arch, worker.vllm_config, family)
    if not graph:
        return
    dispatch = PairDispatcher(
        worker.device,
        graph,
        capturing=torch.cuda.is_current_stream_capturing,
        in_forward=in_forward,
    )
    lib = register(dispatch, name=name)
    if lib is None:
        return
    worker._rdna_libs[name] = lib
    worker._rdna_dispatch[name] = dispatch
    _direct_ops[name] = getattr(torch.ops.rdna_flydsl_bf16, name)
    logging.getLogger("vllm.rdna_bf16").info(
        "RDNA BF16 %s %s, %d graph routes", arch, name, len(graph)
    )


def _plain(layer, kind=None):
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm

    return (
        type(layer) is (kind or MergedColumnParallelLinear)
        and layer.bias is None
        and layer.return_bias
        and not getattr(layer, "gather_output", False)
        and not layer.skip_bias_add
        and not layer._forward_hooks
        and not layer._forward_pre_hooks
        and not layer._backward_hooks
        and not layer._backward_pre_hooks
        and "forward" not in layer.__dict__
        and type(layer.quant_method) is UnquantizedLinearMethod
        and layer.quant_method._gemm_impl is rocm_unquantized_gemm
        and layer.weight.dtype == torch.bfloat16
        and layer.weight.ndim == 2
    )


def project(x, qkvz, ba, *, family="gdn"):
    """Preserve original module calls for unsupported layouts, hooks, biases and LoRA."""
    op = _direct_ops.get(family + "_pair")
    if (
        op is None
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.size(1) != 2048
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
    ):
        return None
    if family == "qsa":
        from vllm.model_executor.layers.linear import (
            QKVParallelLinear,
            ReplicatedLinear,
        )

        if not _plain(qkvz, QKVParallelLinear) or not _plain(ba, ReplicatedLinear):
            return None
    elif not _plain(qkvz) or not _plain(ba) or qkvz.tp_size != ba.tp_size:
        return None
    if (
        qkvz.tp_size not in (1, 2)
        or (qkvz.weight.size(0), ba.weight.size(0)) != _WIDTHS[family][qkvz.tp_size - 1]
        or qkvz.weight.size(1) != 2048
        or ba.weight.size(1) != 2048
        or qkvz.weight.device != x.device
        or ba.weight.device != x.device
    ):
        return None
    return op(x, qkvz.weight, ba.weight)
