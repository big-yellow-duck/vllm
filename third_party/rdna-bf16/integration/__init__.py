"""Opt-in worker extension for the measured RDNA BF16 projection tables."""

import hashlib
import json
import logging
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import torch

log = logging.getLogger(__name__)
_ARCHES = frozenset(("gfx1100", "gfx1151", "gfx1201"))
_ROOT = Path(__file__).resolve().parents[1]
_PREFIX = {
    "vllm": "",
    "functional": "functional_",
    "mm": "mm_",
    "logits": "logits_",
    "capped": "capped_",
}


@lru_cache(maxsize=2 * len(_ARCHES) * len(_PREFIX))
def _specs(arch, eager, source):
    if arch not in _ARCHES:
        return {}
    filename = "eager_routes.json" if eager else "routes.json"
    filename = _PREFIX[source] + filename
    path = _ROOT / f"lab{arch[3:]}" / "rdna_linear" / filename
    if not path.is_file():
        return {}
    entries = json.loads(path.read_text())
    if not isinstance(entries, dict):
        raise TypeError(f"Invalid route table {path}")
    cases = {}
    for key, spec in entries.items():
        if key.startswith(arch + "/"):
            m, n, k, stride = map(int, key.split("/")[1:])
            if min(m, n, k) <= 0 or k > stride or stride % 8 or k % 8:
                raise ValueError(f"Invalid shape {key}")
            if not isinstance(spec, dict) or not isinstance(spec.get("kernel"), str):
                raise ValueError(f"Invalid configuration for {key}")
            cases[m, n, k, stride] = spec
    return cases


def select_config(arch, m, n, k, weight_stride, *, eager=False, source="vllm"):
    """Return a configuration copy for a measured route, or None."""
    spec = _specs(arch.split(":")[0], eager, source).get((m, n, k, weight_stride))
    return None if spec is None else spec.copy()


def _plans(arch, *, source="vllm"):
    graph, eager = _specs(arch, False, source), _specs(arch, True, source)
    if not graph and not eager:
        return {}, {}
    module = {"logits": "fp32_head.ops", "capped": "fp32_head.softcap"}.get(
        source, f"lab{arch[3:]}.rdna_linear.ops"
    )
    resolve = import_module(module).resolve
    return tuple(
        {shape: resolve(spec) for shape, spec in table.items()}
        for table in (graph, eager)
    )


def _capture_routes(config, plans):
    """Avoid a speculative extra matmul on long uncaptured prefills.

    vLLM's resolved capture grid includes decode and mixed batches. An
    individual projection can have fewer rows, e.g. a TP-local slice.
    Synthetic worker tests do not have a resolved model configuration.
    """
    model = getattr(config, "model_config", None)
    if getattr(model, "enforce_eager", False):
        return {}
    compilation = getattr(config, "compilation_config", None)
    if model is None or compilation is None:
        return plans
    mode = getattr(compilation, "cudagraph_mode", None)
    if getattr(mode, "name", mode) == "NONE":
        return {}
    sizes = getattr(compilation, "cudagraph_capture_sizes", None)
    if not sizes:
        return plans
    maximum = max(sizes)
    return {shape: op for shape, op in plans.items() if shape[0] <= maximum}


class Dispatcher:
    """One worker device, one choice for each measured (M, N, K, stride)."""

    def __init__(self, device, fallback, graph, eager, *, capturing, in_forward):
        self.device = device
        self.fallback = fallback
        self.graph = graph
        self.eager = eager
        self.capturing = capturing
        self.in_forward = in_forward
        self.ready = set()
        self.captured = set()
        self.cold_misses = set()

    def __call__(self, x, weight, bias=None):
        if (
            bias is not None
            or x.device != self.device
            or weight.device != self.device
            or x.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or x.ndim != 2
            or weight.ndim != 2
            or x.layout != torch.strided
            or weight.layout != torch.strided
            or x.size(1) != weight.size(1)
        ):
            return self.fallback(x, weight, bias)
        shape = x.size(0), weight.size(0), x.size(1), weight.stride(0)
        graph = self.graph.get(shape)
        eager = self.eager.get(shape)
        if (
            (graph is None and eager is None)
            or x.stride() != (x.size(1), 1)
            or weight.stride(1) != 1
            or x.is_neg()
            or weight.is_neg()
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cuda")
            or torch.are_deterministic_algorithms_enabled()
            or x.data_ptr() % 16
            or weight.data_ptr() % 16
            or (x.is_cuda and torch.cuda.current_device() != self.device.index)
        ):
            return self.fallback(x, weight, bias)

        if self.capturing():
            if graph is not None and shape in self.ready:
                op, cfg = graph
                y = op(x, weight, cfg)
                self.captured.add(shape)
                return y
            if graph is not None:
                self.cold_misses.add(shape)
            return self.fallback(x, weight, bias)

        # vLLM runs a regular forward before capture. JIT only outside capture.
        if graph is not None and shape not in self.ready and self.in_forward():
            op, cfg = graph
            y = op(x, weight, cfg)
            self.ready.add(shape)
            if graph == eager:
                return y
            del y
        if eager is not None:
            op, cfg = eager
            # This path has already checked the full signature, the worker's
            # current device and inference state. Reuse only the matching
            # single-slab binary. Each invocation supplies its own pointers
            # and stream. Unseen keys still go through the public checks.
            if x.is_cuda:
                checked = getattr(op, "_rdna_checked", None)
                if checked is not None:
                    return checked(x, weight, cfg, shape)
            return op(x, weight, cfg)
        return self.fallback(x, weight, bias)


def _override(dispatch, namespace="vllm", key="CUDA"):
    # The native definition and implementation share vLLM's Library. Keep
    # existing replacements intact, including on unknown PyTorch formats.
    name = "rocm_unquantized_gemm"
    try:
        entries = torch._C._dispatch_dump(f"{namespace}::{name}").splitlines()
    except (AttributeError, RuntimeError):
        return None
    sources = [e.removeprefix("debug: ") for e in entries if e.startswith("debug: ")]
    kernels = [e for e in entries if e.startswith((key + ":", key + " ("))]
    if len(sources) != 1 or len(kernels) != 1:
        return None
    if not kernels[0].startswith(f"{key}: {sources[0]} ::"):
        return None
    lib = torch.library.Library(namespace, "IMPL", key)
    lib.impl(name, dispatch, allow_override=True)
    return lib


_direct_ops = {}
_capped_shapes = set()
# Keep graph choices separate from the eager TP all-gather agreement.
_head_graphs = {}
_logits_shapes = set()


def _direct(x, weight, source, fallback):
    op = _direct_ops.get(source)
    if (
        op is None
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.ndim != 2
        or weight.ndim != 2
    ):
        return fallback(x, weight)
    return op(x, weight)


def functional_linear(x, weight):
    """Use at bias-free F.linear sites, e.g. Inkling 2 attention."""
    return _direct(x, weight, "functional", torch.nn.functional.linear)


def _mm(x, weight, bias=None):
    return x @ weight.T


def sink_mm(x, weight):
    """Use at the original Inkling sink's x @ weight.T sites."""
    return _direct(x, weight, "mm", _mm)


def _fp32_mm(x, weight, bias=None):
    out = torch.mm(x, weight.t(), out_dtype=torch.float32)
    return out if bias is None else out + bias.to(torch.float32)


def logits_fp32(x, weight):
    """Compute a BF16 by BF16 head directly into FP32 without a BF16 cast."""
    return _direct(x, weight, "logits", _fp32_mm)


def _plain_capped(x, weight, bias=None):
    out = logits_fp32(x, weight) if bias is None else _fp32_mm(x, weight, bias)
    return out.div_(30.0).tanh_().mul_(30.0)


def logits_capped(x, weight):
    """Inkling 2 rank-local FP32 projection with a soft cap of 30."""
    return _direct(x, weight, "capped", _plain_capped)


def _direct_override(dispatch, source, key="CUDA"):
    name = source + "_linear"
    namespace = "rdna_flydsl_bf16"
    if hasattr(torch.ops.rdna_flydsl_bf16, name):
        return None
    lib = torch.library.Library(namespace, "FRAGMENT")
    lib.define(f"{name}(Tensor x, Tensor weight) -> Tensor")
    lib.impl(name, dispatch, key, allow_override=False)

    @torch.library.register_fake(f"{namespace}::{name}", lib=lib)
    def fake(x, weight):
        dtype = torch.float32 if source in ("logits", "capped") else x.dtype
        return x.new_empty((x.shape[0], weight.shape[0]), dtype=dtype)

    return lib


# vLLM excludes worker_extension_cls from its compile factors. A cached AOT
# graph can otherwise retain custom ops that a subsequent process omits.
_CALL_SITES = (
    "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
    "models/qwen4_exp/amd/hyperconnection.py",
    "models/qwen4_exp/amd/qsa.py",
    "models/qwen4_exp/amd/qsa_indexer.py",
    "models/inkling/amd/moe.py",
    "models/inkling2/amd/attention.py",
    "models/inkling2/amd/dspark.py",
    "models/inkling2/amd/model.py",
)


def _compile_scope(worker, arch, vllm_path):
    """Include the traced calls in this worker's vLLM compilation cache key."""
    if not worker._rdna_libs:
        return
    config = worker.vllm_config
    options = getattr(config, "additional_config", None)
    if type(options) is not dict:
        if hasattr(config, "additional_config"):
            log.warning(
                "Opaque vLLM additional_config. Isolate VLLM_CACHE_ROOT per RDNA operator set."
            )
        return
    # Shape and launch parameters of the opaque ops are read at runtime.
    # Reuse compiled graphs when the choices inside those ops change.
    signature = hashlib.sha256()
    sites = _CALL_SITES
    if "shared_mlp" in worker._rdna_libs:
        signature.update(Path(__file__).with_name("shared.py").read_bytes())
        sites += ("model_executor/models/qwen3_moe.py", "models/qwen4_exp/amd/model.py")
    for path in sites:
        source = Path(vllm_path).parent / path
        signature.update(path.encode())
        try:
            signature.update(source.read_bytes())
        except FileNotFoundError:
            signature.update(b"absent")
    value = [1, arch, sorted(worker._rdna_libs), signature.hexdigest()]
    name = "_rdna_bf16_ops"
    while name in options:
        name += "_"
    config.additional_config = {**options, name: value}
    worker._rdna_compile_scope = (config.additional_config, name, value)


class RDNAWorker:
    """Use via --worker-extension-cls integration.RDNAWorker."""

    def init_worker_extension(self):
        if getattr(self, "_rdna_libs", None) or torch.version.hip is None:
            return
        import vllm
        from vllm import envs
        from vllm.platforms import current_platform

        if (
            not current_platform.is_rocm()
            or self.vllm_config.lora_config is not None
            or envs.VLLM_BATCH_INVARIANT
        ):
            return
        from vllm.forward_context import is_forward_context_available
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

        device = self.device
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        self._rdna_libs = {}
        self._rdna_dispatch = {}
        for name, fallback in (
            ("vllm", rocm_unquantized_gemm_impl),
            ("functional", torch.nn.functional.linear),
            ("mm", _mm),
            ("logits", _fp32_mm),
            ("capped", _plain_capped),
        ):
            try:
                graph, eager = _plans(arch, source=name)
                graph = _capture_routes(self.vllm_config, graph)
                if not graph and not eager:
                    continue
                dispatch = Dispatcher(
                    device,
                    fallback,
                    graph,
                    eager,
                    capturing=torch.cuda.is_current_stream_capturing,
                    # DSpark prepares context KV before entering its model
                    # context and computes base logits after leaving it.
                    # These explicit, patched call sites can still be part
                    # of the captured draft step. Warm them on the dry run.
                    in_forward=is_forward_context_available
                    if name == "vllm"
                    else lambda: True,
                )
                lib = (
                    _override(dispatch)
                    if name == "vllm"
                    else _direct_override(dispatch, name)
                )
            except (
                ImportError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
            ) as exc:
                log.warning("RDNA BF16 %s routes disabled for %s (%s)", name, arch, exc)
                continue
            if lib is None:
                log.warning(
                    "Leaving foreign or unknown %s GEMM registration intact", name
                )
                continue
            self._rdna_libs[name] = lib
            self._rdna_dispatch[name] = dispatch
            if name in ("logits", "capped") and graph:
                _head_graphs[name] = dispatch
            if name == "capped":
                _capped_shapes.update(eager)
            if name == "logits":
                _logits_shapes.update(eager)
                _logits_shapes.update(graph)
            if name != "vllm":
                _direct_ops[name] = getattr(
                    torch.ops.rdna_flydsl_bf16, name + "_linear"
                )
            logging.getLogger("vllm.rdna_bf16").info(
                "RDNA BF16 %s %s, %d graph and %d eager routes",
                arch,
                name,
                len(graph),
                len(eager),
            )

        if "vllm" in self._rdna_libs:
            for family in ("gdn", "qsa"):
                try:
                    from .gdn import install

                    install(self, arch, is_forward_context_available, family)
                except (
                    ImportError,
                    OSError,
                    ValueError,
                    KeyError,
                    TypeError,
                    RuntimeError,
                ) as exc:
                    log.warning(
                        "RDNA BF16 %s pairs disabled for %s (%s)", family, arch, exc
                    )

            try:
                from .hc import install as install_hc

                install_hc(self, arch, is_forward_context_available)
            except (
                ImportError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
            ) as exc:
                log.warning("RDNA BF16 %s HC routes disabled (%s)", arch, exc)

            try:
                from .shared import install as install_shared

                install_shared(self, arch, is_forward_context_available)
            except (
                ImportError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
            ) as exc:
                log.warning("RDNA BF16 %s shared expert disabled (%s)", arch, exc)

        if getattr(vllm, "__file__", None):
            _compile_scope(self, arch, vllm.__file__)

    def rdna_dispatch_state(self):
        """Capture decisions for inspection via collective_rpc. Excludes replays."""
        return {
            name: {
                "graph_routes": len(dispatch.graph),
                "eager_routes": len(dispatch.eager),
                "prewarmed": sorted(dispatch.ready),
                "captured": sorted(dispatch.captured),
                "missed": sorted(dispatch.cold_misses),
                **(
                    {
                        "stages": [
                            (shape, up is not None, down is not None)
                            for shape, (up, down) in sorted(dispatch.graph.items())
                        ]
                    }
                    if name == "shared_mlp"
                    else {}
                ),
            }
            for name, dispatch in getattr(self, "_rdna_dispatch", {}).items()
        }

    def destroy_worker_extension(self):
        scope = getattr(self, "_rdna_compile_scope", None)
        if scope is not None:
            fields, name, value = scope
            if fields.get(name) == value:
                fields.pop(name)
            self._rdna_compile_scope = None
        # Releasing the Libraries restores the previous registered kernels.
        for name in getattr(self, "_rdna_libs", {}):
            _direct_ops.pop(name, None)
            _head_graphs.pop(name, None)
            if name == "capped":
                _capped_shapes.clear()
            if name == "logits":
                _logits_shapes.clear()
        self._rdna_libs = {}
        self._rdna_dispatch = {}
