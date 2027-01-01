"""Negative and capture-path tests independent of a GPU and any vLLM install."""

import sys
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import torch

from . import RDNAWorker, shared


class ExpertTests(TestCase):
    def setUp(self):
        self.m = 4
        self.shape = (self.m, 512, 2048, 2112)
        self.key = "gfx1100/4/512/2048/2112"
        self.spec = dict(
            up=dict(
                rows=4,
                waves=2,
                chains=2,
                cache=6,
                reduction=1,
                fold=0,
                contiguous=0,
                pack=1,
                first=1,
            ),
            down=None,
        )
        self.x = torch.empty((4, 2048), dtype=torch.bfloat16)
        self.w = self.x.new_empty((512, 2112))[:, :2048]
        self.g = self.x.new_empty((1, 2112))[:, :2048]
        self.d = self.x.new_empty((2048, 256))
        self.args = (self.x, self.w, self.g, self.d)
        self.capturing = True
        self.forward = False
        self.dispatch = shared.SharedDispatcher(
            self.x.device,
            {self.shape: (True, None)},
            capturing=lambda: self.capturing,
            in_forward=lambda: self.forward,
            fallback=lambda *args: None,
        )

    def test_plan_integrity(self):
        table = shared.parse("gfx1100", {self.key: self.spec})
        self.assertEqual(table, {self.shape: self.spec})
        for key in (
            "gfx1100/4/512/2048/2048",
            "gfx1100/9/512/2048/2112",
            "gfx1100/8/1025/2048/2112",
            "gfx1201/4/512/2048/2112",
        ):
            with self.assertRaises(ValueError):
                shared.parse("gfx1100", {key: self.spec})
        for spec in (
            dict(up=None, down=None),
            dict(up=self.spec),
            dict(self.spec, extra=0),
        ):
            with self.assertRaises(ValueError):
                shared.parse("gfx1100", {self.key: spec})
        plan = shared.plans(table)[self.shape]
        self.assertIsNone(plan[1])
        self.assertEqual(plan[0][0][7], 256)
        for bad in (
            dict(foo=123),
            dict(self.spec["up"], waves=3),
            dict(self.spec["up"], waves=True),
        ):
            with self.assertRaises(ValueError):
                shared.plans({self.shape: dict(up=bad, down=None)})

    def bind_activation(self):
        op = object()

        class SiluAndMul:
            def __init__(self, mode):
                self.op = op
                self._forward_method = getattr(self, "forward_" + mode)

            def forward_hip(self, x):
                return x

            def forward_native(self, x):
                return x

            def compile(self):
                def compiled(x):
                    return x

                compiled.__wrapped__ = compiled._torchdynamo_orig_callable = (
                    self.forward_native
                )
                self._forward_method = compiled

        # Restore just this entry. Removing native modules imported while
        # building a plan can reinitialize FlyDSL's nanobind registrations.
        key = "vllm.model_executor.layers.activation"
        if key in sys.modules:
            self.addCleanup(sys.modules.__setitem__, key, sys.modules[key])
        else:
            self.addCleanup(sys.modules.pop, key, None)
        sys.modules[key] = SimpleNamespace(SiluAndMul=SiluAndMul)
        self.enterContext(
            patch.object(shared.torch.ops._C, "silu_and_mul", op, create=True)
        )
        self.enterContext(patch.dict(shared._direct_ops, {shared.NAME: object()}))
        self.enterContext(patch.dict(shared._installed, {shared.NAME: self.dispatch}))
        self.dispatch.graph = shared.plans(
            {self.shape: self.spec, (8, 512, 2048, 2112): self.spec}
        )
        return SiluAndMul

    def test_wmma_selection(self):
        from dataclasses import asdict
        from shared_mlp import wide

        cls = self.bind_activation()
        a = cls("native")
        a.compile()
        spec = dict(
            up=asdict(wide.Matrix(gate_rows=4)),
            down=asdict(wide.Matrix(bm=32, waves_k=2)),
        )
        key = "gfx1100/24/512/2048/2112"
        shape = (24, 512, 2048, 2112)
        table = shared.parse("gfx1100", {key: spec})
        before = shared.plans(table)
        self.dispatch.graph.update(before)
        self.assertTrue(shared.activation_enabled(a))
        up, down = self.dispatch.graph[shape]
        self.assertIsInstance(up, shared.MatrixPlan)
        self.assertIsInstance(down, shared.MatrixPlan)
        self.assertEqual(up.params[0][-1], 1)
        self.assertEqual(before[shape][0].params[0][-1], 0)
        self.assertEqual(before[shape][1], down)
        self.assertEqual(up.params[-2:], (2 * 16 + 6, 128))
        self.assertEqual(down.params[-2:], (128, 64))
        device = self.x.device
        warm = {(device, 24, 2112, True, up.params): object()}
        plan = (up, down)
        with patch.dict(wide._COMPILED, warm, clear=True):
            self.assertFalse(shared._compiled(device, shape, plan))
            self.assertTrue(shared._compiled(device, shape, (up, None)))
            wide._COMPILED[device, 24, 256, False, down.params] = object()
            self.assertTrue(shared._compiled(device, shape, plan))
            self.assertFalse(shared._compiled(device, shape, before[shape]))
        with patch.object(wide, "checked", side_effect=[("h", "s"), "y"]) as launch:
            self.assertEqual(shared._run(plan, *self.args), "y")
            self.assertEqual(
                launch.call_args_list[0].args, (True, self.args[:3], up.params)
            )
            self.assertEqual(
                launch.call_args_list[1].args, (False, ("h", self.d, "s"), down.params)
            )
        for invalid in (
            self.spec["up"],
            dict(spec["up"], bm=128),
            dict(spec["up"], unroll=True),
        ):
            with self.assertRaises(ValueError):
                shared.plans({shape: dict(up=invalid, down=None)})
        with self.assertRaises(ValueError):
            shared.plans({self.shape: spec})

    def test_ordered_qualification(self):
        from dataclasses import asdict
        from shared_mlp.ordered import Ordered
        from shared_mlp import ordered
        import json, tempfile
        from pathlib import Path

        cls = self.bind_activation()
        c = cls("native")
        c.compile()
        current = dict(
            up=asdict(Ordered(rows=2, sigmoid=3)), down=asdict(Ordered(rows=4))
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(shared, "_ROOT", Path(tmp)),
        ):
            folder = Path(tmp) / "lab1100/rdna_linear"
            folder.mkdir(parents=True)
            (folder / "shared_routes.json").write_text(
                json.dumps({self.key: self.spec})
            )
            (folder / "shared_ordered_routes.json").write_text(
                json.dumps({self.key: current})
            )
            self.assertEqual(shared.specs("gfx1100", policy="off"), {})
            self.assertEqual(
                shared.specs("gfx1100", policy="throughput"), {self.shape: self.spec}
            )
            self.assertEqual(shared.specs("gfx1100"), {self.shape: current})
            self.dispatch.graph = shared.plans(shared.specs("gfx1100"))
        self.assertTrue(shared.activation_enabled(c))
        up, down = plan = self.dispatch.graph[self.shape]
        self.assertIsInstance(up, shared.OrderedPlan)
        self.assertEqual(up.params[0][-2:], (3, 1))
        self.assertIsInstance(down, shared.OrderedPlan)
        device = self.x.device
        with patch.dict(ordered._COMPILED, {}, clear=True):
            ordered._COMPILED[device, 4, 2112, True, up.params] = object()
            self.assertFalse(shared._compiled(device, self.shape, plan))
            ordered._COMPILED[device, 4, 256, False, down.params] = object()
            self.assertTrue(shared._compiled(device, self.shape, plan))
            with patch.object(
                ordered, "checked", side_effect=[("h", "scale"), "y"]
            ) as fn:
                self.assertEqual(shared._run(plan, *self.args), "y")
                self.assertEqual(
                    fn.call_args_list[1].args,
                    (False, ("h", self.d, "scale"), down.params),
                )
        with self.assertRaises(ValueError):
            shared.parse("gfx1201", {"gfx1201/5/512/2048/2048": current})
        with self.assertRaises(ValueError):
            shared.parse("gfx1100", {self.key: dict(current, down=None)})
        with self.assertRaises(ValueError):
            shared.plans({self.shape: dict(current, up=asdict(Ordered(sigmoid=2)))})
        with self.assertRaises(ValueError):
            shared.specs("gfx1100", policy="unknown")

    def test_four_slice_shared_gate(self):
        import json
        import tempfile
        from dataclasses import asdict
        from pathlib import Path

        from shared_mlp import gate4, wide

        cls = self.bind_activation()
        shape = (8, 512, 2048, 2112)
        key = "gfx1151/8/512/2048/2112"
        spec = {
            "up": asdict(gate4.Schedule()),
            "down": asdict(wide.Matrix(waves_k=1, unroll=2)),
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(shared, "_ROOT", Path(tmp)),
        ):
            folder = Path(tmp) / "lab1151/rdna_linear"
            folder.mkdir(parents=True)
            (folder / "shared_gate4_routes.json").write_text(json.dumps({key: spec}))
            self.assertEqual(shared.specs("gfx1151"), {shape: spec})
            self.assertEqual(shared.specs("gfx1151", policy="off"), {})
            self.assertEqual(shared.specs("gfx1151", policy="throughput"), {})
            self.dispatch.graph = shared.plans(shared.specs("gfx1151"))
            (folder / "shared_routes.json").write_text(json.dumps({key: spec}))
            with self.assertRaises(ValueError):
                shared.specs("gfx1151")
        for arch, m, pitch in (
            ("gfx1100", 8, 2112),
            ("gfx1201", 8, 2048),
            ("gfx1151", 5, 2112),
            ("gfx1151", 24, 2112),
        ):
            with self.assertRaises(ValueError):
                shared.parse(arch, {f"{arch}/{m}/512/2048/{pitch}": spec})
        for stage, update in (
            ("up", {"pair": False}),
            ("up", {"tree": 1}),
            ("up", {"scalar_unroll": 3}),
            ("down", {"rotate": 1}),
            ("down", {"bm": 32}),
            ("down", {"waves_k": 2}),
        ):
            bad = {**spec, stage: {**spec[stage], **update}}
            with self.assertRaises(ValueError):
                shared.plans({shape: bad})
        with self.assertRaises(ValueError):
            shared.parse("gfx1151", {key: {**spec, "down": None}})
        c = cls("native")
        c.compile()
        self.assertTrue(shared.activation_enabled(c))
        up, down = plan = self.dispatch.graph[shape]
        self.assertIsInstance(up, shared.Gate4Plan)
        self.assertIsInstance(down, shared.MatrixPlan)
        self.assertEqual(up.params[0][-1], 1)
        device = self.x.device
        with (
            patch.dict(gate4._COMPILED, {}, clear=True),
            patch.dict(wide._COMPILED, {}, clear=True),
        ):
            self.assertFalse(shared._compiled(device, shape, plan))
            gate4._COMPILED[device, up.params] = object()
            self.assertFalse(shared._compiled(device, shape, plan))
            wide._COMPILED[device, 8, 256, False, down.params] = object()
            self.assertTrue(shared._compiled(device, shape, plan))
            x = self.x.new_empty((8, 2048))
            with (
                patch.object(gate4, "checked", return_value=("h", "s")) as first,
                patch.object(wide, "checked", return_value="output") as last,
            ):
                self.assertEqual(shared._run(plan, x, self.w, self.g, self.d), "output")
                first.assert_called_once_with((x, self.w, self.g), up.params)
                last.assert_called_once_with(False, ("h", self.d, "s"), down.params)

    def test_activation_modes(self):
        cls = self.bind_activation()
        for mode in ("hip", "native", "compiled"):
            with self.subTest(mode=mode):
                self.dispatch.activation_mode = self.dispatch.activation = None
                a = cls("native" if mode == "compiled" else mode)
                if mode == "compiled":
                    a.compile()
                self.assertTrue(shared.activation_enabled(a))
                self.assertEqual(self.dispatch.activation_mode, mode)
                graph = self.dispatch.graph.copy()
                for up, down in graph.values():
                    self.assertIsNone(down)
                    self.assertEqual(up[0][-1], int(mode == "compiled"))
                self.assertIs(
                    self.dispatch.fallback.keywords["activation"], a._forward_method
                )
                # The stateless implementation is bound once across layers.
                b = cls("native" if mode == "compiled" else mode)
                if mode == "compiled":
                    b.compile()
                self.assertTrue(shared.activation_enabled(b))
                self.assertFalse(
                    shared.activation_enabled(cls("native" if mode == "hip" else "hip"))
                )
                self.assertIs(self.dispatch.activation, a._forward_method)
                self.assertEqual(self.dispatch.graph, graph)

    def test_activation_rejects_custom_implementations(self):
        cls = self.bind_activation()

        class Derived(cls):
            pass

        bad = [Derived("hip")]
        for key in (
            "forward",
            "forward_hip",
            "forward_cuda",
            "forward_native",
            "op",
            "_forward_method",
        ):
            a = cls("native")
            setattr(a, key, lambda x: x)
            bad.append(a)
        for key in ("__wrapped__", "_torchdynamo_orig_callable"):
            a = cls("native")
            a.compile()
            setattr(a._forward_method, key, cls("native").forward_native)
            bad.append(a)
        for a in bad:
            self.assertFalse(shared.activation_enabled(a))
        self.assertIsNone(self.dispatch.activation_mode)
        self.assertIsNone(self.dispatch.activation)
        self.assertTrue(all(up[0][-1] == 0 for up, _ in self.dispatch.graph.values()))

    @torch.inference_mode()
    def test_partial(self):
        with (
            patch.object(shared, "_run", return_value=self.x) as run,
            patch.object(shared, "_compiled", return_value=True) as ready,
        ):
            dispatch = self.dispatch
            self.assertIsNone(dispatch(*self.args))
            self.assertEqual(dispatch.cold_misses, {self.shape})
            self.capturing = False
            self.assertIsNone(dispatch(*self.args))
            run.assert_not_called()
            self.forward = True
            self.assertIsNone(dispatch(*self.args))
            self.assertIsNone(dispatch(*self.args))
            self.assertEqual(dispatch.ready, {self.shape})
            run.assert_called_once()
            self.capturing = True
            self.assertIs(dispatch(*self.args), self.x)
            self.assertEqual(dispatch.captured, {self.shape})
            ready.return_value = False
            self.assertIsNone(dispatch(*self.args))
            self.assertEqual(run.call_count, 2)
            state = RDNAWorker.rdna_dispatch_state(
                SimpleNamespace(_rdna_dispatch={shared.NAME: dispatch})
            )
            self.assertEqual(state[shared.NAME]["stages"], [(self.shape, True, False)])

    def test_guard(self):
        self.assertIsNone(self.dispatch(*self.args))
        with torch.inference_mode():
            variants = []
            for i, t in enumerate(self.args):
                for alt in (
                    t.float(),
                    t.unsqueeze(1),
                    t[:, :-1],
                    t.as_strided(t.shape, (0, 1)),
                    t.new_empty(t.numel() + 1)[1:].view_as(t),
                    t.as_strided(t.shape, (t.stride(0), 1), storage_offset=1)
                    if i in (1, 2)
                    else t[:1],
                ):
                    variants.append((*self.args[:i], alt, *self.args[i + 1 :]))
            for tensors in variants:
                self.assertIsNone(self.dispatch(*tensors))
        self.assertFalse(
            self.dispatch.ready or self.dispatch.captured or self.dispatch.cold_misses
        )

    @torch.inference_mode()
    def test_fake(self):
        lib = shared.register(lambda x, w, g, d: x.clone(), "CPU")
        self.assertIsNotNone(lib)
        try:
            self.assertIsNone(shared.register(self.dispatch, "CPU"))
            op = getattr(torch.ops.rdna_flydsl_bf16, shared.NAME)
            self.assertEqual(op(*self.args).shape, self.x.shape)
            output = op(*(t.to("meta") for t in self.args))
            self.assertEqual(output.shape, self.x.shape)
            self.assertEqual(output.dtype, self.x.dtype)
        finally:
            lib._destroy()


if __name__ == "__main__":
    main()
