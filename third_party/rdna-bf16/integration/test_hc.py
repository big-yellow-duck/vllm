"""Validate dispatch, graph prewarm and opt-out paths without a GPU."""

import json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import torch

from . import hc


class HCPolicy(unittest.TestCase):
    def setUp(self):
        self.trace = []
        self.a = torch.empty((8, 272), dtype=torch.bfloat16)[:, :256]
        self.b = torch.empty((8192, 256), dtype=self.a.dtype)
        self.x = torch.empty((8, 8192), dtype=self.a.dtype)
        self.shape = (8, 8192, 256, 272)
        self.capture = False
        self.forward = True

        def recorded(name):
            def call(a, b, x, config):
                self.trace.append(name)
                return x.new_empty((len(a), 2048))

            return call

        self.eager = (recorded("eager"), NS(silu=True))
        self.graph = (recorded("graph"), NS(silu=True))
        self.worker = hc.HCDispatcher(
            self.a.device,
            "gfx1151",
            {self.shape: self.graph},
            {self.shape: self.eager},
            capturing=lambda: self.capture,
            in_forward=lambda: self.forward,
            fallback=recorded("fallback"),
        )

    @torch.inference_mode()
    def test_warm_before_capture(self):
        self.capture = True
        self.worker(self.a, self.b, self.x)
        self.assertEqual(self.trace, ["fallback"])
        self.assertEqual(self.worker.cold_misses, {self.shape})
        self.capture = False
        self.forward = False
        self.worker(self.a, self.b, self.x)
        self.assertFalse(self.worker.ready)
        self.assertEqual(self.trace[-1], "eager")
        self.forward = True
        self.worker(self.a, self.b, self.x)
        self.assertEqual(self.trace[-2:], ["graph", "eager"])
        self.assertEqual(self.worker.ready, {self.shape})
        self.worker(self.a, self.b, self.x)
        self.assertEqual(self.trace.count("graph"), 1)
        self.capture = True
        self.worker(self.a, self.b, self.x)
        self.assertEqual(self.worker.captured, {self.shape})
        self.assertEqual(self.trace[-1], "graph")

    @torch.inference_mode()
    def test_reuse_first_result(self):
        self.worker.eager[self.shape] = self.graph
        self.worker(self.a, self.b, self.x)
        self.assertEqual(self.trace, ["graph"])
        self.assertEqual(self.worker.ready, {self.shape})

    @torch.inference_mode()
    def test_validation(self):
        for a, b, x, n in [
            (self.a.contiguous(), self.b, self.x, False),
            (self.a, self.b, self.x, True),
            (self.a.float(), self.b, self.x, False),
            (self.a, self.b, self.x[:4], False),
            (self.a, self.b.t(), self.x, False),
            (self.a, self.b, torch.empty((8, 8193), dtype=self.a.dtype)[:, 1:], False),
            (
                torch.empty((8, 272), dtype=self.a.dtype)[:, 1:257],
                self.b,
                self.x,
                False,
            ),
        ]:
            self.worker(a, b, x, n)
            self.assertEqual(self.trace[-1], "fallback")
        with patch.object(
            torch, "are_deterministic_algorithms_enabled", return_value=True
        ):
            self.worker(self.a, self.b, self.x)
        self.assertEqual(set(self.trace), {"fallback"})
        self.assertFalse(self.worker.ready)
        self.assertFalse(self.worker.cold_misses)

    def test_gradients_and_unpatched_layer(self):
        with torch.enable_grad():
            self.worker(self.a, self.b, self.x)
        self.assertEqual(self.trace, ["fallback"])
        self.assertIsNone(hc.project(self.x, self.a, object(), 4))

    def test_table_boundary(self):
        with tempfile.TemporaryDirectory() as t, patch.object(hc, "_ROOT", Path(t)):
            folder = Path(t) / "lab1151/rdna_linear"
            folder.mkdir(parents=True)
            file = folder / "hc_routes.json"
            spec = dict(kernel="wmma", silu=True)
            file.write_text(json.dumps({"gfx1151/8/8192/256/272": spec}))
            self.assertEqual(hc.specs("gfx1151"), {self.shape: spec})
            self.assertFalse(hc.specs("gfx1151", True))
            self.assertFalse(hc.specs("gfx1201"))
            self.assertFalse(hc.specs("gfx900"))
            for key in [
                "gfx1100/8/8192/256/272",
                "gfx1151/8/8192/256/512",
                "gfx1151/8/8182/256/272",
                "gfx1151/1024/8192/256/272",
            ]:
                file.write_text(json.dumps({key: spec}))
                with self.assertRaises(ValueError):
                    hc.specs("gfx1151")
            file.rename(folder / "hc_eager_routes.json")
            self.assertEqual(hc.specs("gfx1151", True), {(1024, 8192, 256, 272): spec})

    @torch.inference_mode()
    def test_pytorch_fake_and_duplicate_ownership(self):
        lib = hc.register(self.worker, "CPU", "test_hc_cpu")
        self.assertIsNotNone(lib)
        self.assertIsNone(hc.register(self.worker, "CPU", "test_hc_cpu"))
        op = torch.ops.rdna_flydsl_bf16.test_hc_cpu
        out = op(self.a, self.b, self.x, False)
        self.assertEqual(tuple(out.shape), (8, 2048))
        self.assertEqual(self.trace, ["graph", "eager"])
        with torch.device("meta"):
            fake = op(
                torch.empty_like(self.a, device="meta"),
                torch.empty_like(self.b, device="meta"),
                torch.empty_like(self.x, device="meta"),
                False,
            )
            self.assertEqual(fake.shape, out.shape)
            self.assertEqual(fake.dtype, self.x.dtype)
        self.assertEqual(self.trace, ["graph", "eager"])
        del lib


if __name__ == "__main__":
    unittest.main()


class BoundHC(unittest.TestCase):
    def test_bind_shape_and_warmup_identity(self):
        from hc_gated import dot, wmma, split, subwave
        from hc_gated.validated import bind

        plans = {
            (2, 8192, 256, 272): (dot.matmul, dot.DotConfig()),
            (32, 8192, 256, 256): (wmma.matmul, wmma.WmmaConfig()),
            (16, 8192, 256, 272): (split.matmul, split.SplitConfig()),
            (5, 8192, 256, 272): (subwave.matmul, subwave.SubwaveConfig()),
        }
        graph, eager = bind(torch.device("cuda", 1), plans, plans.copy())
        self.assertEqual(len(graph), 4)
        for shape, plan in graph.items():
            self.assertIs(eager[shape], plan)
            self.assertIs(plan[1], plans[shape][1])
            self.assertIsNot(plan[0], plans[shape][0])
        for dev in (torch.device("cuda"), torch.device("cpu")):
            with self.assertRaises(ValueError):
                bind(dev, plans, {})
        for key in [(2, 8192, 256, 264), (2, 8192, 128, 272), (2, 4096, 256, 272)]:
            with self.assertRaises(ValueError):
                bind(torch.device("cuda", 0), {key: next(iter(plans.values()))}, {})

    def test_bound_dot_reuses_code_and_follows_current_stream(self):
        from hc_gated import dot, validated

        dev = torch.device("cuda", 1)
        spec = dot.DotConfig()
        key = (dev, 2, 272, spec)
        shape = (2, 8192, 256, 272)
        a = torch.empty((2, 272), dtype=torch.bfloat16)[:, :256]
        b, x = object(), object()
        code = Mock()
        slow = Mock(return_value=object())
        with (
            patch.object(dot, "matmul", slow),
            patch.dict(dot._COMPILED, {key: code}),
            patch.object(
                torch.cuda, "current_stream", side_effect=["a", "b"]
            ) as stream,
            patch.object(validated.fx, "Stream", side_effect=lambda x: x),
        ):
            _, eager = validated.bind(dev, {}, {shape: (slow, spec)})
            run, cfg = eager[shape]
            with self.assertRaises(RuntimeError):
                run(a, b, x, dot.DotConfig())
            self.assertIs(run(a, b, x, cfg), slow.return_value)
            code.assert_not_called()
            first, second = run(a, b, x, cfg), run(a, b, x, cfg)
            self.assertEqual(first.shape, (2, 2048))
            self.assertEqual(first.dtype, torch.bfloat16)
            self.assertNotEqual(first.data_ptr(), second.data_ptr())
            self.assertEqual([v.args[-1] for v in code.call_args_list], ["a", "b"])
            self.assertIs(code.call_args_list[1].args[3], second)
            self.assertEqual([v.args[0] for v in stream.call_args_list], [1, 1])
            slow.assert_called_once()
