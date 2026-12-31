"""CPU coverage of the graph-only, dual-output worker entry point."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch

from . import gdn


class Plan:
    hot = False
    calls = 0

    def ready(self, device):
        return self.hot

    def checked(self, x, q, b):
        self.hot = True
        self.calls += 1
        return x @ q.T, x @ b.T


class PairTests(unittest.TestCase):
    def setUp(self):
        self.x, self.q, self.b = [
            torch.randn(i, 16, dtype=torch.bfloat16) for i in (3, 16, 8)
        ]
        self.shape = (3, 16, 8, 16, 16, 16)
        self.plan = Plan()
        self.active = False
        self.forward = True
        self.d = gdn.PairDispatcher(
            self.x.device,
            {self.shape: self.plan},
            capturing=lambda: self.active,
            in_forward=lambda: self.forward,
            fallback=lambda x, q, b: (None, None),
        )

    @torch.inference_mode()
    def test_warm_only(self):
        self.active = True
        self.assertEqual(self.d(self.x, self.q, self.b), (None, None))
        self.assertEqual(self.d.cold_misses, {self.shape})
        self.assertFalse(self.plan.ready(None))
        self.active = False
        self.forward = False
        self.d(self.x, self.q, self.b)
        self.assertFalse(self.d.ready)
        self.forward = True
        for _ in range(2):
            self.assertEqual(self.d(self.x, self.q, self.b), (None, None))
        self.assertEqual(self.d.ready, {self.shape})
        self.assertEqual(self.plan.calls, 1)
        self.active = True
        out = self.d(self.x, self.q, self.b)
        self.assertTrue(torch.equal(out[0], self.x @ self.q.T))
        self.assertTrue(torch.equal(out[1], self.x @ self.b.T))
        self.assertEqual(self.d.captured, {self.shape})
        self.plan.hot = False
        self.assertEqual(self.d(self.x, self.q, self.b), (None, None))
        self.assertEqual(self.plan.calls, 2)

    def test_invalid(self):
        self.d(self.x, self.q, self.b)
        self.assertFalse(self.d.ready)
        with torch.inference_mode():
            for idx, t in enumerate((self.x, self.q, self.b)):
                for invalid in (
                    t.float(),
                    t[:, 1:],
                    t.as_strided(t.shape, (0, 1)),
                    torch.empty(t.numel() + 1, dtype=t.dtype)[1:].view_as(t),
                    t.unsqueeze(0),
                    t._neg_view(),
                ):
                    ts = [self.x, self.q, self.b]
                    ts[idx] = invalid
                    self.assertEqual(self.d(*ts), (None, None))
            with patch("torch.are_deterministic_algorithms_enabled", return_value=True):
                self.assertEqual(self.d(self.x, self.q, self.b), (None, None))
            with patch("torch.is_autocast_enabled", return_value=True):
                self.assertEqual(self.d(self.x, self.q, self.b), (None, None))
            self.assertEqual(self.plan.calls, 0)
            self.assertIsNone(gdn.project(self.x, object(), object()))

    def test_table(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(gdn, "_ROOT", Path(tmp)),
        ):
            p = Path(tmp) / "lab1100/rdna_linear/gdn_pair_routes.json"
            p.parent.mkdir(parents=True)
            self.assertFalse(gdn.specs("gfx1151"))
            dims = (4, 12288, 64, 2048, 2112, 2112)
            entry = {"order": 1, "config": {"kernel": "stripe"}}
            for key in (
                "gfx1100/4/12288/64/2048/2112/2048",
                "gfx1201/4/12288/64/2048/2112/2112",
                "gfx1100/4/6144/64/2048/2112/2112",
            ):
                p.write_text(json.dumps({key: entry}))
                with self.assertRaises(ValueError):
                    gdn.specs("gfx1100")
            p.write_text(json.dumps({"gfx1100/4/12288/64/2048/2112/2112": entry}))
            self.assertEqual(gdn.specs("gfx1100"), {dims: entry})
            config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True))
            self.assertEqual(gdn.plans("gfx1100", config), {})

    def test_qsa_interleave(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(gdn, "_ROOT", Path(tmp)),
        ):
            for arch in ("gfx1100", "gfx1151", "gfx1201"):
                for family, main, aux in (
                    ("qsa", 9216, 640),
                    ("qsa", 4608, 640),
                    ("gdn", 12288, 64),
                ):
                    path = (
                        Path(tmp)
                        / ("lab" + arch[3:])
                        / "rdna_linear"
                        / (family + "_pair_routes.json")
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    dims = (7, main, aux, 2048, 2112, 2112)
                    key = arch + "/" + "/".join(map(str, dims))
                    for order in (2, 3, 4, 5, True):
                        entry = {"order": order, "config": {"kernel": "iterate"}}
                        path.write_text(json.dumps({key: entry}))
                        accepted = (order == 2 and family == "gdn") or (
                            order in (3, 4) and arch == "gfx1100" and family == "qsa"
                        )
                        if accepted:
                            self.assertEqual(gdn.specs(arch, family), {dims: entry})
                        else:
                            with self.assertRaises(ValueError):
                                gdn.specs(arch, family)

    @torch.inference_mode()
    def test_custom_registration(self):
        lib = gdn.register(lambda x, q, b: (x @ q.T, x @ b.T), "CPU")
        self.assertIsNotNone(lib)
        try:
            self.assertIsNone(gdn.register(self.d, "CPU"))

            def f(x, q, b):
                return torch.ops.rdna_flydsl_bf16.gdn_pair(x, q, b)

            compiled = torch.compile(
                f, backend="aot_eager", dynamic=True, fullgraph=True
            )
            for rows in (3, 6):
                x = torch.randn(rows, self.x.size(1), dtype=self.x.dtype)
                y, z = compiled(x, self.q, self.b)
                self.assertTrue(torch.equal(y, x @ self.q.T))
                self.assertTrue(torch.equal(z, x @ self.b.T))
        finally:
            lib._destroy()


if __name__ == "__main__":
    unittest.main()
