"""Opt-in Qwen4 Swiglu shared expert for captured unquantized projections."""

import json
import logging
from dataclasses import dataclass, fields
from functools import partial
from weakref import WeakValueDictionary

import torch
from . import _ARCHES, _ROOT, _capture_routes, _direct_ops
from .gdn import _plain

NAME = "shared_mlp"
_installed = WeakValueDictionary()
WIDE_MS = frozenset(
    (16, 24, 32, 40, 48, 56, 64, 128, 256, 512, 1024, 1856, 2048, 4096, 6336, 8192)
)
TABLES = (
    "shared_routes.json",
    "shared_wmma_routes.json",
    "shared_ordered_routes.json",
    "shared_gate4_routes.json",
)


def specs(arch, *, policy="auto"):
    if policy not in ("auto", "throughput", "off"):
        raise ValueError("Unknown shared-expert policy")
    if policy == "off":
        return {}
    if arch not in _ARCHES:
        return {}
    folder = _ROOT / f"lab{arch[3:]}/rdna_linear"
    rows = {}
    for name in TABLES:
        # Both fixed-order families must qualify under both activations.
        ordered = name == "shared_ordered_routes.json"
        gate4 = name == "shared_gate4_routes.json"
        if (ordered or gate4) and policy == "throughput":
            continue
        path = folder / name
        if not path.is_file():
            continue
        table = parse(arch, json.loads(path.read_bytes()))
        wide = name == "shared_wmma_routes.json"
        if not gate4 and any((k[0] in WIDE_MS) != wide for k in table):
            raise ValueError(f"Unexpected width in {name}")
        if any(_ordered(s) != ordered or _gate4(s) != gate4 for s in table.values()):
            raise ValueError(f"Unexpected shared-expert kernel in {name}")
        rows.update(table)
    return rows


def _ordered(s):
    return any(isinstance(v, dict) and "sigmoid" in v for v in s.values())


def _gate4(s):
    return isinstance(s.get("up"), dict) and "scalar_unroll" in s["up"]


def parse(arch, table):
    rows = {}
    for key, value in table.items():
        isa, *numbers = key.split("/")
        m, n, k, pitch = map(int, numbers)
        if (
            arch not in _ARCHES
            or isa != arch
            or not (1 <= m <= 8 or m in WIDE_MS)
            or n not in (512, 1024)
            or k != 2048
            or (
                pitch != (2048 if arch == "gfx1201" else 2112)
                and not (
                    arch == "gfx1151"
                    and pitch == 2048
                    and type(value) is dict
                    and not _gate4(value)
                    and not _ordered(value)
                )
            )
            or type(value) is not dict
            or set(value) != {"up", "down"}
            or not (value["up"] or value["down"])
            or (m, n, k, pitch) in rows
        ):
            raise ValueError(f"Invalid shared expert entry {key}")
        if _ordered(value) and (
            m > (4 if arch == "gfx1201" else 5)
            or not all(isinstance(v, dict) and "sigmoid" in v for v in value.values())
        ):
            raise ValueError(f"Invalid ordered shared expert {key}")
        if _ordered(value) and value["up"].get("k_chunk", 8) != (
            16 if arch == "gfx1151" else 8
        ):
            raise ValueError(f"Invalid wvSplitK input chunk for {key}")
        if _gate4(value) and (
            arch != "gfx1151"
            or m not in (6, 7, 8, 16)
            or not isinstance(value["down"], dict)
            or value["down"].get("waves_k") != 1
            or value["down"].get("rotate") != 0
        ):
            raise ValueError(f"Invalid four-slice shared gate for {key}")
        rows[m, n, k, pitch] = value
    return rows


@dataclass(frozen=True)
class PackedDown:
    params: tuple


@dataclass(frozen=True)
class MatrixPlan:
    params: tuple


@dataclass(frozen=True)
class OrderedPlan:
    params: tuple


@dataclass(frozen=True)
class Gate4Plan:
    params: tuple


def _gate4_plan(shape, spec):
    from shared_mlp import gate4, wide

    m, n, k, pitch = shape
    if n not in (512, 1024) or (k, pitch) != (2048, 2112):
        raise ValueError("Unexpected four-slice shared gate layout")
    for stage, cls in (("up", gate4.Schedule), ("down", wide.Matrix)):
        settings = spec[stage]
        if (
            type(settings) is not dict
            or set(settings) != {field.name for field in fields(cls)}
            or any(type(v) is not int for v in settings.values())
        ):
            raise ValueError(f"Invalid four-slice shared {stage} configuration")
    return (
        Gate4Plan(gate4.parameters(m, n // 2, gate4.Schedule(**spec["up"]))),
        MatrixPlan(gate4.down_parameters(m, n // 2, wide.Matrix(**spec["down"]))),
    )


def plans(table):
    if not table:
        return {}
    from shared_mlp.kernels import Tile, parameters

    from shared_mlp import packed

    keys = {f.name for f in fields(Tile)}
    packed_keys = {f.name for f in fields(packed.Packed)}

    def build(m, n, stage, spec):
        if spec is None:
            return None
        if m <= 5 and type(spec) is dict and "sigmoid" in spec:
            from shared_mlp import ordered

            if (
                set(spec) | {"k_chunk"} != {f.name for f in fields(ordered.Ordered)}
                or any(type(x) is not int for x in spec.values())
                or spec["sigmoid"] != (3 if stage else 0)
            ):
                raise ValueError("Invalid ordered shared-expert configuration")
            return OrderedPlan(
                ordered.parameters(m, stage, ordered.Ordered(**spec), n // 2)
            )
        if m in WIDE_MS:
            from shared_mlp import wide

            if (
                type(spec) is not dict
                or set(spec) != {f.name for f in fields(wide.Matrix)}
                or any(type(x) is not int for x in spec.values())
            ):
                raise ValueError("Invalid shared WMMA configuration")
            return MatrixPlan(wide.parameters(m, stage, wide.Matrix(**spec), n // 2))
        if (
            not stage
            and type(spec) is dict
            and set(spec) == packed_keys
            and all(type(x) is int for x in spec.values())
        ):
            return PackedDown(packed.parameters(m, n // 2, packed.Packed(**spec)))
        if (
            type(spec) is not dict
            or set(spec) != keys
            or any(type(x) is not int for x in spec.values())
        ):
            raise ValueError("Invalid shared expert configuration")
        return parameters(m, stage, Tile(**spec), n // 2)

    return {
        shape: _gate4_plan(shape, s)
        if _gate4(s)
        else (build(*shape[:2], True, s["up"]), build(*shape[:2], False, s["down"]))
        for shape, s in table.items()
    }


def _hidden(x, w, activation=None):
    raw = torch.ops.vllm.rocm_unquantized_gemm(x, w, None)
    if activation is not None:
        return activation(raw)
    h = x.new_empty((x.size(0), w.size(0) // 2))
    torch.ops._C.silu_and_mul(h, raw)
    return h


def _scale(x, g):
    return torch.sigmoid(torch.ops.vllm.rocm_unquantized_gemm(x, g, None))


def independent(x, w, g, d, activation=None):
    h = _hidden(x, w, activation)
    y = torch.ops.vllm.rocm_unquantized_gemm(h, d, None)
    return _scale(x, g) * y


def _compiled(device, shape, plan):
    from shared_mlp.kernels import _COMPILED

    m, n, _, pitch = shape
    up, down = plan
    if isinstance(up, Gate4Plan):
        from shared_mlp import gate4, wide

        return (device, up.params) in gate4._COMPILED and (
            device,
            m,
            n // 2,
            False,
            down.params,
        ) in wide._COMPILED
    if m in WIDE_MS or isinstance(up, OrderedPlan):
        if isinstance(up, OrderedPlan):
            from shared_mlp import ordered as backend
        else:
            from shared_mlp import wide as backend

        return all(
            entry is None
            or (device, m, stride, stage, entry.params) in backend._COMPILED
            for entry, stride, stage in ((up, pitch, True), (down, n // 2, False))
        )
    if up is not None and (device, m, pitch, True, up) not in _COMPILED:
        return False
    if isinstance(down, PackedDown):
        from shared_mlp import packed

        return (device, down.params) in packed._COMPILED
    return down is None or (device, m, n // 2, False, down) in _COMPILED


def _run(plan, x, w, g, d, activation=None):
    from shared_mlp.kernels import checked

    up, down = plan
    if isinstance(up, Gate4Plan):
        from shared_mlp import gate4, wide

        h, scale = gate4.checked((x, w, g), up.params)
        return wide.checked(False, (h, d, scale), down.params)
    if isinstance(up, OrderedPlan):
        from shared_mlp import ordered

        h, scale = ordered.checked(True, (x, w, g), up.params)
        return ordered.checked(False, (h, d, scale), down.params)
    if up is None:
        h, scale = _hidden(x, w, activation), _scale(x, g)
    elif isinstance(up, MatrixPlan):
        from shared_mlp import wide

        h, scale = wide.checked(True, (x, w, g), up.params)
    else:
        h, scale = checked(True, (x, w, g), up)
    if down is None:
        return scale * torch.ops.vllm.rocm_unquantized_gemm(h, d, None)
    if isinstance(down, MatrixPlan):
        from shared_mlp import wide

        return wide.checked(False, (h, d, scale), down.params)
    if isinstance(down, PackedDown):
        from shared_mlp import packed

        return packed.checked((h, d, scale), down.params)
    return checked(False, (h, d, scale), down)


class SharedDispatcher:
    def __init__(self, device, graph, *, capturing, in_forward, fallback=independent):
        self.device = device
        self.graph = graph
        self.eager = {}
        self.capturing = capturing
        self.in_forward = in_forward
        self.fallback = fallback
        self.activation = None
        self.activation_mode = None
        self.ready = set()
        self.captured = set()
        self.cold_misses = set()

    def __call__(self, x, w, g, d):
        if any(
            t.device != self.device
            or t.layout != torch.strided
            or t.ndim != 2
            or t.dtype != torch.bfloat16
            for t in (x, w, g, d)
        ):
            return self.fallback(x, w, g, d)
        _, n, k, pitch = shape = (x.size(0), w.size(0), x.size(1), w.stride(0))
        plan = self.graph.get(shape)
        if (
            plan is None
            or (w.size(1), g.shape, d.shape) != (k, (1, k), (k, n // 2))
            or x.stride() != (k, 1)
            or g.stride(0) != pitch
            or d.stride(0) != n // 2
            or any(
                t.stride(1) != 1 or t.is_neg() or t.data_ptr() % 16
                for t in (x, w, g, d)
            )
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cuda")
            or torch.are_deterministic_algorithms_enabled()
            or (x.is_cuda and torch.cuda.current_device() != self.device.index)
        ):
            return self.fallback(x, w, g, d)
        if self.capturing():
            if shape in self.ready and _compiled(self.device, shape, plan):
                result = _run(plan, x, w, g, d, self.activation)
                self.captured.add(shape)
                return result
            self.cold_misses.add(shape)
        elif shape not in self.ready and self.in_forward():
            _run(plan, x, w, g, d, self.activation)
            self.ready.add(shape)
        return self.fallback(x, w, g, d)


def register(dispatch, key="CUDA"):
    if hasattr(torch.ops.rdna_flydsl_bf16, NAME):
        return None
    lib = torch.library.Library("rdna_flydsl_bf16", "FRAGMENT")
    lib.define(f"{NAME}(Tensor x, Tensor w, Tensor g, Tensor d) -> Tensor")
    lib.impl(NAME, dispatch, key, allow_override=False)

    @torch.library.register_fake(f"rdna_flydsl_bf16::{NAME}", lib=lib)
    def fake(x, w, g, d):
        return x.new_empty((x.size(0), d.size(0)))

    return lib


def install(worker, arch, in_forward):
    options = getattr(worker.vllm_config, "additional_config", None)
    policy = (
        options.get("rdna_bf16_shared", "auto") if isinstance(options, dict) else "auto"
    )
    graph = plans(_capture_routes(worker.vllm_config, specs(arch, policy=policy)))
    if not graph:
        return
    dispatch = SharedDispatcher(
        worker.device,
        graph,
        capturing=torch.cuda.is_current_stream_capturing,
        in_forward=in_forward,
    )
    lib = register(dispatch)
    if lib is None:
        return
    worker._rdna_libs[NAME] = lib
    worker._rdna_dispatch[NAME] = dispatch
    _installed[NAME] = dispatch
    _direct_ops[NAME] = getattr(torch.ops.rdna_flydsl_bf16, NAME)
    logging.getLogger("vllm.rdna_bf16").info(
        "RDNA BF16 %s %s, %d graph routes", arch, NAME, len(graph)
    )


def _activation_mode(act):
    # vLLM can dispatch to HIP, to the PyTorch implementation, or to its
    # torch.compile wrapper. A user-supplied callable is ineligible.
    fn = act._forward_method
    if fn == act.forward_hip:
        return "hip"
    if fn == act.forward_native:
        return "native"
    if (
        getattr(fn, "__wrapped__", None) == act.forward_native
        and getattr(fn, "_torchdynamo_orig_callable", None) == act.forward_native
    ):
        return "compiled"
    return None


def activation_enabled(act):
    """Bind the original, stateless SwiGLU implementation before tracing."""
    from vllm.model_executor.layers.activation import SiluAndMul

    dispatch = _installed.get(NAME)
    if (
        dispatch is None
        or NAME not in _direct_ops
        or type(act) is not SiluAndMul
        or getattr(act, "op", None) is not torch.ops._C.silu_and_mul
        or any(
            k in act.__dict__
            for k in ("forward", "forward_hip", "forward_cuda", "forward_native")
        )
    ):
        return False
    mode = _activation_mode(act)
    if mode is None or dispatch.activation_mode not in (None, mode):
        return False
    if dispatch.activation_mode is None:
        dispatch.activation_mode = mode
        if mode == "compiled":
            # The native torch.compile call keeps SiLU in FP32 through
            # its multiply. The HIP and eager versions round it to BF16.
            for key, (up, down) in dispatch.graph.items():
                if up is not None:
                    wrapper = (
                        type(up)
                        if isinstance(up, (OrderedPlan, MatrixPlan, Gate4Plan))
                        else None
                    )
                    args, *tail = up.params if wrapper else up
                    length = {OrderedPlan: 9, MatrixPlan: 14, Gate4Plan: 10, None: 9}[
                        wrapper
                    ]
                    if len(args) != length or args[-1]:
                        raise ValueError("Invalid shared up activation mode")
                    selected = ((*args[:-1], 1), *tail)
                    dispatch.graph[key] = (
                        wrapper(selected) if wrapper else selected,
                        down,
                    )
        # The same function must run in uncaptured forwards, unsupported
        # shapes, and if only the down projection qualified for fusion.
        dispatch.activation = act._forward_method
        dispatch.fallback = partial(independent, activation=dispatch.activation)
    return True


def eligible(mlp, x):
    from vllm.model_executor.layers.linear import RowParallelLinear, ReplicatedLinear

    a = mlp.act_fn
    w, g, d = mlp.gate_up_proj, mlp.expert_gate, mlp.down_proj
    return (
        _plain(w)
        and _plain(g, ReplicatedLinear)
        and _plain(d, RowParallelLinear)
        and w.tp_size == d.tp_size
        and (w.tp_size, w.weight.size(0)) in ((1, 1024), (2, 512))
        and w.weight.size(1) == 2048
        and g.weight.shape == (1, 2048)
        and d.weight.shape == (2048, w.weight.size(0) // 2)
        and d.input_is_parallel
        and not d.reduce_results
        and w.weight.device == d.weight.device == g.weight.device == x.device
        and getattr(a, "_rdna_shared_candidate", False)
        and "forward_native" not in a.__dict__
        and "forward_cuda" not in a.__dict__
        and "forward_hip" not in a.__dict__
        and "forward" not in a.__dict__
        and not a._forward_hooks
        and not a._forward_pre_hooks
        and not a._backward_hooks
        and not a._backward_pre_hooks
    )


def project(mlp, x):
    op = _direct_ops.get(NAME)
    if (
        op is None
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.size(1) != 2048
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or torch.nn.modules.module._global_backward_hooks
        or torch.nn.modules.module._global_backward_pre_hooks
        or not eligible(mlp, x)
    ):
        return None
    return op(x, mlp.gate_up_proj.weight, mlp.expert_gate.weight, mlp.down_proj.weight)
