"""The public catalog describes packaged routes, including partial fusions."""

from unittest import TestCase
from unittest.mock import patch

import torch

from . import backend as api


class BackendTests(TestCase):
    def test_linear_contracts(self):
        x = torch.tensor([[1, 2], [-1, 1]], dtype=torch.bfloat16)
        w = torch.tensor([[2, 3], [-8, 29], [1, 0]], dtype=x.dtype)
        y = x.float() @ w.float().T
        torch.testing.assert_close(api.gemm(x, w), y.bfloat16())
        with torch.autocast("cpu"):
            torch.testing.assert_close(api.gemm(x, w, epilogue="fp32"), y)
            torch.testing.assert_close(
                api.gemm(x, w, epilogue="fp32_softcap_30"), 30 * (y / 30).tanh()
            )
        for name in ("relu", "swiglu_sigmoid", "row_scale", "fp32_softcap_50", None):
            with self.assertRaisesRegex(ValueError, "Unsupported linear epilogue"):
                api.gemm(x, w, epilogue=name)
        for bad in (x.float(), x[:, :1], x.unsqueeze(0)):
            with self.assertRaises(ValueError):
                api.gemm(bad, w)

    def test_invalid_queries(self):
        for shape in (
            None,
            (),
            (True, 1024, 2048, 2048),
            (1, 1024, 2048, 2112),
            (1, 1024, 2048, 2048, 1),
        ):
            self.assertFalse(
                api.supports_epilogue("gfx1201", "shared_mlp", "row_scale", shape)
            )
        for arch, op in (
            ("gfx900", "linear"),
            ("gfx1201", "routed_moe"),
        ):
            self.assertEqual(api.supported_epilogues(arch, op), ())
        with patch.object(api.shared, "specs", return_value={}):
            self.assertEqual(api.supported_epilogues("gfx1151", "shared_mlp"), ())
        self.assertIsNone(api.try_pair(None, None, None, family="moe"))
        self.assertIsNone(api.try_pair(None, None, None, family="gdn", epilogue="relu"))

    def test_partial_and_disabled(self):
        shape = (1, 1024, 2048, 2048)

        def query(**kwargs):
            return api.supported_epilogues(
                "gfx1201:xnack-", "shared_mlp", shape, **kwargs
            )

        self.assertEqual(query(), ("swiglu_sigmoid", "row_scale"))
        self.assertEqual(query(policy="throughput"), query())
        self.assertEqual(query(policy="off"), ())
        self.assertEqual(query(eager=True), ())
        with patch.object(
            api.shared,
            "specs",
            return_value={shape: {"up": None, "down": {"kernel": "x"}}},
        ):
            self.assertEqual(query(), ("row_scale",))
            self.assertFalse(
                api.supports_epilogue("gfx1201", "shared_mlp", "swiglu_sigmoid", shape)
            )

    def test_callers(self):
        for arch in sorted(api._ARCHES):
            for op, fields in api._DENSE.items():
                for eager in (False, True):
                    for name, source in fields.items():
                        table = api._specs(arch, eager, source)
                        self.assertEqual(
                            name in api.supported_epilogues(arch, op, eager=eager),
                            bool(table),
                        )
                        if table:
                            self.assertTrue(
                                api.supports_epilogue(
                                    arch, op, name, next(iter(table)), eager=eager
                                )
                            )
            for op, family in api._PAIRS.items():
                for key in api.gdn.specs(arch, family):
                    self.assertEqual(api.supported_epilogues(arch, op, key), ("none",))
                    self.assertFalse(api.supported_epilogues(arch, op, key, eager=True))
            for eager in (False, True):
                for key in api.hc.specs(arch, eager):
                    self.assertTrue(
                        api.supports_epilogue(
                            arch, "hc_up_mix", "gated_mean", key, eager=eager
                        )
                    )
            for key, entry in api.shared.specs(arch).items():
                for stage, ep in (("up", "swiglu_sigmoid"), ("down", "row_scale")):
                    self.assertEqual(
                        api.supports_epilogue(arch, "shared_mlp", ep, key),
                        entry[stage] is not None,
                    )
