"""CPU-only checks for the RDNA worker, dispatcher, and torch.compile boundary."""

import functools
import gc
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import integration as plugin
from integration import bench_heads

SHAPE = (4, 16, 8, 16)
DTYPE = torch.bfloat16
BASE = torch.nn.functional.linear


def candidate(x, weight, cfg):
    return BASE(x, weight) + cfg


def stock_library(name):
    lib = torch.library.Library(name, "DEF")
    lib.define(
        "rocm_unquantized_gemm(Tensor x, Tensor weight, Tensor? bias=None) -> Tensor"
    )
    lib.impl("rocm_unquantized_gemm", BASE, "CPU")

    @torch.library.register_fake(f"{name}::rocm_unquantized_gemm", lib=lib)
    def fake(x, weight, bias=None):
        return x.new_empty((*x.shape[:-1], weight.shape[0]))

    return lib


class CompileScope(unittest.TestCase):
    def test_operator_and_patch_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "__init__.py"
            worker = plugin.RDNAWorker()
            options = {"_rdna_bf16_ops": 17, "other": "value"}

            def scope(ops):
                worker.vllm_config = SimpleNamespace(additional_config=options)
                worker._rdna_libs = dict.fromkeys(ops)
                plugin._compile_scope(worker, "gfx1100", path)
                actual = worker.vllm_config.additional_config
                self.assertEqual(actual["_rdna_bf16_ops"], 17)
                self.assertEqual(actual["other"], "value")
                tag = actual.get("_rdna_bf16_ops_")
                self.assertNotIn("_rdna_bf16_ops_", options)
                worker.destroy_worker_extension()
                self.assertEqual(worker.vllm_config.additional_config, options)
                return tag

            self.assertIsNone(scope([]))
            a = scope(["vllm"])
            b = scope(["vllm", "hc_up_mix"])
            self.assertNotEqual(a, b)
            self.assertEqual(b, scope(["hc_up_mix", "vllm"]))
            source = path.parent / plugin._CALL_SITES[1]
            source.parent.mkdir(parents=True)
            source.write_text("# edited model call site")
            self.assertNotEqual(b, scope(["vllm", "hc_up_mix"]))


class Routes(unittest.TestCase):
    def test_sources_are_independent(self):
        self.addCleanup(plugin._specs.cache_clear)
        plugin._specs.cache_clear()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(plugin, "_ROOT", Path(tmp)),
        ):
            for arch in ("gfx1100", "gfx1151", "gfx1201"):
                table = Path(tmp) / f"lab{arch[3:]}" / "rdna_linear"
                table.mkdir(parents=True)
                key = arch + "/4/16/8/16"
                for name in (
                    "routes",
                    "eager_routes",
                    "functional_routes",
                    "mm_routes",
                ):
                    (table / f"{name}.json").write_text(
                        json.dumps({key: {"kernel": name}})
                    )
                self.assertEqual(
                    plugin.select_config(arch + ":xnack-", *SHAPE), {"kernel": "routes"}
                )
                self.assertEqual(
                    plugin.select_config(arch, *SHAPE, eager=True),
                    {"kernel": "eager_routes"},
                )
                self.assertEqual(
                    plugin.select_config(arch, *SHAPE, source="functional"),
                    {"kernel": "functional_routes"},
                )
                self.assertIsNone(
                    plugin.select_config(arch, *SHAPE, source="functional", eager=True)
                )
                self.assertEqual(
                    plugin.select_config(arch, *SHAPE, source="mm"),
                    {"kernel": "mm_routes"},
                )
                self.assertIsNone(plugin.select_config(arch, 4, 16, 8, 8))
                self.assertIsNone(plugin.select_config(arch, 8, 16, 8, 16))
                plugin.select_config(arch, *SHAPE)["kernel"] = "changed"
                self.assertEqual(
                    plugin.select_config(arch, *SHAPE), {"kernel": "routes"}
                )
            self.assertIsNone(plugin.select_config("gfx1200", *SHAPE))
            self.assertIsNone(plugin.select_config("../../", *SHAPE))

    def test_malformed_table(self):
        self.addCleanup(plugin._specs.cache_clear)
        plugin._specs.cache_clear()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(plugin, "_ROOT", Path(tmp)),
        ):
            table = Path(tmp) / "lab1151" / "rdna_linear"
            table.mkdir(parents=True)
            for key in ("gfx1151/4/16/8/7", "gfx1151/4/16/8", "gfx1151/4/16/8/0"):
                (table / "routes.json").write_text(json.dumps({key: {"kernel": "bad"}}))
                with self.assertRaises(ValueError):
                    plugin.select_config("gfx1151", *SHAPE)


class Dispatch(unittest.TestCase):
    def setUp(self):
        self.x = torch.ones((4, 8), dtype=DTYPE)
        self.w = torch.ones((16, 16), dtype=DTYPE)[:, :8]
        self.capturing = False
        self.in_forward = True
        self.kernel = Mock(side_effect=candidate)
        self.d = plugin.Dispatcher(
            self.x.device,
            BASE,
            {SHAPE: (self.kernel, 4)},
            {},
            capturing=lambda: self.capturing,
            in_forward=lambda: self.in_forward,
        )

    @torch.inference_mode()
    def test_unseen_capture_and_eager(self):
        x, w = self.x, self.w
        self.capturing = True
        torch.testing.assert_close(self.d(x, w), BASE(x, w))
        self.assertEqual(self.d.cold_misses, {SHAPE})
        self.assertEqual(self.kernel.call_count, 0)
        self.capturing = False
        self.in_forward = False
        torch.testing.assert_close(self.d(x, w), BASE(x, w))
        self.assertEqual(self.kernel.call_count, 0)
        self.in_forward = True
        for _ in range(2):
            torch.testing.assert_close(self.d(x, w), BASE(x, w))
        self.assertEqual(self.kernel.call_count, 1)
        self.assertEqual(self.d.ready, {SHAPE})
        self.capturing = True
        x.add_(2)
        torch.testing.assert_close(self.d(x, w), BASE(x, w) + 4)
        self.assertEqual(self.d.captured, {SHAPE})
        self.capturing = False
        self.d.eager[SHAPE] = self.kernel, 8
        torch.testing.assert_close(self.d(x, w), BASE(x, w) + 8)
        self.capturing = True
        torch.testing.assert_close(self.d(x, w), BASE(x, w) + 4)

    def test_rejects(self):
        x, w = self.x, self.w
        self.d.eager = self.d.graph.copy()
        self.d.fallback = Mock(return_value="fallback")
        self.assertEqual(self.d(x, w), "fallback")  # gradients enabled
        with torch.inference_mode():
            unaligned = torch.ones(4 * 8 + 1, dtype=DTYPE)[1:].view(4, 8)
            unaligned_w = torch.ones(16 * 16 + 1, dtype=DTYPE)[1:].view(16, 16)[:, :8]
            bad_strides = torch.ones((4, 16), dtype=DTYPE)[:, ::2]
            for a, b, bias in [
                (x, w, x),
                (x, w.float(), None),
                (x.float(), w, None),
                (x.unsqueeze(0), w, None),
                (x, w.unsqueeze(0), None),
                (x[:3], w, None),
                (x, w[:, :7], None),
                (x, w.contiguous(), None),
                (x, w[:, ::2], None),
                (x, w.to_sparse(), None),
                (x, w.to("meta"), None),
                (x.to("meta"), w, None),
                (x, unaligned_w, None),
                (unaligned, w, None),
                (bad_strides, w, None),
                (torch._neg_view(x), w, None),
                (x, torch._neg_view(w), None),
            ]:
                self.assertEqual(self.d(a, b, bias), "fallback")
            with patch.object(
                torch, "are_deterministic_algorithms_enabled", return_value=True
            ):
                self.assertEqual(self.d(x, w), "fallback")
            with patch.object(torch, "is_autocast_enabled", return_value=True):
                self.assertEqual(self.d(x, w), "fallback")
        self.kernel.assert_not_called()

    @torch.inference_mode()
    def test_visible_kernel_error(self):
        self.kernel.side_effect = RuntimeError("bad launch")
        with self.assertRaisesRegex(RuntimeError, "bad launch"):
            self.d(self.x, self.w)
        self.assertFalse(self.d.ready)

    @torch.inference_mode()
    def test_foreign_override(self):
        lib = stock_library("foreign")
        outside = torch.library.Library("foreign", "IMPL", "CPU")
        outside.impl("rocm_unquantized_gemm", lambda x, w, b=None: BASE(x, w) + 16)
        self.assertIsNone(plugin._override(self.d, "foreign", "CPU"))
        f = torch.ops.foreign.rocm_unquantized_gemm
        torch.testing.assert_close(f(self.x, self.w), BASE(self.x, self.w) + 16)
        with patch.object(torch._C, "_dispatch_dump", return_value="unrecognized"):
            self.assertIsNone(plugin._override(self.d, "foreign", "CPU"))
        del outside, lib

    @torch.inference_mode()
    def test_override_compile_and_restore(self):
        lib = stock_library("mock_server")
        op = torch.ops.mock_server.rocm_unquantized_gemm
        x, w = self.x, self.w

        def run(a, b):
            return op(a, b, None)

        compiled = torch.compile(run, fullgraph=True, backend="aot_eager", dynamic=True)
        torch.testing.assert_close(compiled(x, w), BASE(x, w))
        self.d.eager[SHAPE] = (self.kernel, 8)
        overlay = plugin._override(self.d, "mock_server", "CPU")
        self.assertIsNotNone(overlay)
        with FakeTensorMode() as fake:
            meta = op(fake.from_tensor(x), fake.from_tensor(w))
            self.assertEqual(tuple(meta.shape), (4, 16))
            self.assertEqual(meta.dtype, DTYPE)
        self.kernel.assert_not_called()
        torch.testing.assert_close(compiled(x, w), BASE(x, w) + 8)
        self.capturing = True
        torch.testing.assert_close(compiled(x, w), BASE(x, w) + 4)
        torch.testing.assert_close(compiled(x[:3], w), BASE(x[:3], w))
        torch.testing.assert_close(op(x, w, x.new_ones(16)), BASE(x, w) + 1)
        del overlay
        gc.collect()
        torch.testing.assert_close(compiled(x, w), BASE(x, w))
        del lib

    @torch.inference_mode()
    def test_functional_compile(self):
        x, w = self.x, self.w
        self.assertEqual(plugin.functional_linear(x, w).shape, (4, 16))
        self.d.eager[SHAPE] = (self.kernel, 8)
        lib = plugin._direct_override(self.d, "functional", "CPU")
        self.assertIsNotNone(lib)
        self.assertIsNone(plugin._direct_override(self.d, "functional", "CPU"))
        op = torch.ops.rdna_flydsl_bf16.functional_linear
        compiled = torch.compile(
            lambda a, b: op(a, b), backend="aot_eager", fullgraph=True, dynamic=True
        )
        torch.testing.assert_close(compiled(x, w), BASE(x, w) + 8)
        torch.testing.assert_close(compiled(x[:2], w), BASE(x[:2], w))
        self.capturing = True
        torch.testing.assert_close(compiled(x, w), BASE(x, w) + 4)
        del lib
        gc.collect()
        self.assertFalse(hasattr(torch.ops.rdna_flydsl_bf16, "functional_linear"))

    @torch.inference_mode()
    def test_logits_fp32_metadata(self):
        def head(x, w):
            return x.float() @ w.float().T

        for source in ("logits", "capped"):
            lib = plugin._direct_override(head, source, "CPU")
            self.assertIsNotNone(lib)
            op = getattr(torch.ops.rdna_flydsl_bf16, source + "_linear")
            compiled = torch.compile(
                op, fullgraph=True, dynamic=True, backend="aot_eager"
            )
            for x in (self.x, self.x[:2]):
                torch.testing.assert_close(compiled(x, self.w), head(x, self.w))
            with FakeTensorMode() as mode:
                y = op(mode.from_tensor(self.x), mode.from_tensor(self.w))
                self.assertEqual(y.dtype, torch.float32)
            del lib

    def test_worker_capture_grid(self):
        plans = {SHAPE: 1, (8192, 16, 8, 16): 2}
        cfg = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=False),
            compilation_config=SimpleNamespace(
                cudagraph_mode=SimpleNamespace(name="FULL_AND_PIECEWISE"),
                cudagraph_capture_sizes=[1, 8, 16],
            ),
        )
        self.assertEqual(plugin._capture_routes(cfg, plans), {SHAPE: 1})
        cfg.compilation_config.cudagraph_mode.name = "NONE"
        self.assertEqual(plugin._capture_routes(cfg, plans), {})
        cfg.model_config = None
        self.assertIs(plugin._capture_routes(cfg, plans), plans)

    @torch.inference_mode()
    def test_worker_guards_install_and_shutdown(self):
        options = SimpleNamespace(VLLM_BATCH_INVARIANT=False)
        modules = {
            "vllm": SimpleNamespace(envs=options),
            "vllm.platforms": SimpleNamespace(
                current_platform=SimpleNamespace(is_rocm=lambda: True)
            ),
            "vllm.model_executor.layers.utils": SimpleNamespace(
                rocm_unquantized_gemm_impl=BASE
            ),
            "vllm.forward_context": SimpleNamespace(
                is_forward_context_available=lambda: True
            ),
        }
        lib = stock_library("mock_worker")
        worker = plugin.RDNAWorker()
        worker.vllm_config = SimpleNamespace(
            lora_config=object(), model_config=SimpleNamespace(enforce_eager=True)
        )
        worker.device = self.x.device
        op = torch.ops.mock_worker.rocm_unquantized_gemm

        def plans(arch, *, source):
            self.assertEqual(arch, "gfx1151")
            return (
                ({}, {})
                if source != "vllm"
                else ({SHAPE: (candidate, 4)}, {SHAPE: (candidate, 8)})
            )

        with (
            patch.dict(sys.modules, modules),
            patch.object(torch.version, "hip", "test"),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx1151:sramecc-"),
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(plugin, "_plans", side_effect=plans) as mocked,
            patch.object(
                plugin,
                "_override",
                functools.partial(plugin._override, namespace="mock_worker", key="CPU"),
            ),
        ):
            worker.init_worker_extension()
            worker.vllm_config.lora_config = None
            options.VLLM_BATCH_INVARIANT = True
            worker.init_worker_extension()
            mocked.assert_not_called()
            options.VLLM_BATCH_INVARIANT = False
            with (
                patch.object(plugin, "_plans", side_effect=ImportError("no flydsl")),
                self.assertLogs("integration", level="WARNING"),
            ):
                worker.init_worker_extension()
                self.assertFalse(worker.rdna_dispatch_state())
            worker.init_worker_extension()
            worker.init_worker_extension()
            self.assertEqual(mocked.call_count, len(plugin._PREFIX))
            self.assertEqual(worker.rdna_dispatch_state()["vllm"]["eager_routes"], 1)
            self.assertEqual(worker.rdna_dispatch_state()["vllm"]["graph_routes"], 0)
            torch.testing.assert_close(op(self.x, self.w), BASE(self.x, self.w) + 8)
            worker.destroy_worker_extension()
            torch.testing.assert_close(op(self.x, self.w), BASE(self.x, self.w))
            self.assertFalse(worker.rdna_dispatch_state())
            # DSpark context preparation and base logits run outside the
            # forward context even when the whole step is being captured.
            worker.vllm_config.model_config.enforce_eager = False
            modules["vllm.forward_context"].is_forward_context_available = lambda: False
            with (
                patch.object(
                    plugin, "_plans", return_value=({SHAPE: (candidate, 4)}, {})
                ),
                patch.object(
                    plugin,
                    "_direct_override",
                    functools.partial(plugin._direct_override, key="CPU"),
                ),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=False
                ) as capturing,
            ):
                worker.init_worker_extension()
                try:
                    baseline = BASE(self.x, self.w)
                    for capture in (False, True):
                        capturing.return_value = capture
                        torch.testing.assert_close(op(self.x, self.w), baseline)
                        for source in ("mm", "functional"):
                            got = plugin._direct_ops[source](self.x, self.w)
                            torch.testing.assert_close(
                                got, baseline + (4 if capture else 0)
                            )
                            self.assertEqual(
                                worker._rdna_dispatch[source].ready, {SHAPE}
                            )
                    self.assertEqual(worker._rdna_dispatch["vllm"].cold_misses, {SHAPE})
                finally:
                    worker.destroy_worker_extension()
        del lib

    @torch.inference_mode()
    def test_sink_compile(self):
        x, w = self.x, self.w
        torch.testing.assert_close(plugin.sink_mm(x, w), x @ w.T)
        self.d.fallback = plugin._mm
        self.d.eager[SHAPE] = self.kernel, 8
        lib = plugin._direct_override(self.d, "mm", "CPU")
        self.assertIsNotNone(lib)
        op = torch.ops.rdna_flydsl_bf16.mm_linear
        compiled = torch.compile(
            lambda a, b: op(a, b), backend="aot_eager", fullgraph=True, dynamic=True
        )
        torch.testing.assert_close(compiled(x, w), x @ w.T + 8)
        torch.testing.assert_close(compiled(x[:2], w), x[:2] @ w.T)
        self.capturing = True
        torch.testing.assert_close(compiled(x, w), x @ w.T + 4)
        del lib
        gc.collect()
        self.assertFalse(hasattr(torch.ops.rdna_flydsl_bf16, "mm_linear"))

    @torch.inference_mode()
    def test_eager_bench_eviction(self):
        lib = stock_library("mock_logits")
        head = SimpleNamespace(weight=self.w)
        op = torch.ops.mock_logits.rocm_unquantized_gemm
        with (
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(
                bench_heads,
                "_override",
                functools.partial(plugin._override, namespace="mock_logits", key="CPU"),
            ),
        ):
            for method in ("read", "write"):
                evict = Mock()
                result = bench_heads.bench(
                    head,
                    lambda h, x: op(x, h.weight),
                    self.x,
                    {},
                    lambda spec: (candidate, 0),
                    BASE,
                    evict,
                    SimpleNamespace(rounds=6, eviction=method),
                )
                self.assertEqual(evict.sum.call_count, 27 if method == "read" else 0)
                self.assertEqual(evict.add_.call_count, 27 if method == "write" else 0)
                self.assertEqual(len(result["cold"][0]), 6)
                self.assertEqual(result["relative_l2"], 0)
        del lib

    def test_eager_controls_and_order(self):
        good = [[100] * 12, [101] * 12, [90] * 12]
        drift = [[100] * 12, [108] * 12, [90] * 12]
        failed_order = [[100] * 12, [100] * 12, [96, 99, 96, 99, 99, 99] * 2]
        self.assertTrue(bench_heads.result(good, good)["repeated"]["pass"])
        self.assertFalse(bench_heads.result(good, drift)["repeated"]["pass"])
        self.assertFalse(bench_heads.result(failed_order, good)["evicted"]["pass"])
