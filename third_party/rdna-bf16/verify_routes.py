"""Verify every live route in an extracted bundle and exercise the CPU tests."""

import csv
import inspect
import json
import os
import sys
import unittest
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent


def verify():
    os.environ.update(
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
    )
    sys.path.insert(0, str(ROOT))
    import preflight

    paths = sorted(ROOT.glob("lab*/rdna_linear/*routes.json"))
    if not paths:
        raise ValueError("Missing route tables")
    host = preflight.run(paths)
    if host["failed"]:
        raise ValueError(f"{host['failed']} invalid host launch plans")
    import torch

    import integration

    if integration._ROOT != ROOT:
        raise ImportError("Wrong worker package")
    catalog = ROOT / "tuning_shapes.csv"
    if not catalog.is_file():
        catalog = ROOT / "sweep_shapes.csv"
    with catalog.open() as stream:
        shapes = {(int(row["n"]), int(row["k"])): row for row in csv.DictReader(stream)}
    total = 0
    with patch.object(
        torch.cuda, "_lazy_init", side_effect=AssertionError("Unexpected GPU access")
    ) as init:
        for arch in ("gfx1100", "gfx1151", "gfx1201"):
            pkg = f"lab{arch[3:]}.rdna_linear"
            ops = import_module(pkg + ".ops")
            path = ROOT / pkg.replace(".", "/")
            if Path(ops.__file__).resolve() != path / "ops.py":
                raise ImportError(f"Wrong {arch} resolver")
            counts = {}
            for source, prefix in integration._PREFIX.items():
                plans = integration._plans(arch, source=source)
                head = {"logits": "ops", "capped": "softcap"}.get(source)
                registry = import_module("fp32_head." + head) if head else ops
                for eager, table in enumerate(plans):
                    name = prefix + ("eager_routes.json" if eager else "routes.json")
                    f = path / name
                    raw = json.loads(f.read_bytes()) if f.exists() else {}
                    active = {k: v for k, v in raw.items() if k.startswith(arch + "/")}
                    if len(active) != len(table):
                        raise ValueError(f"Missing routes in {arch}/{name}")
                    for key, spec in active.items():
                        dims = tuple(map(int, key.split("/")[1:]))
                        shape = shapes.get(dims[1:3])
                        if shape is None:
                            raise ValueError(
                                f"Weight missing from sweep_shapes.csv for {key}"
                            )
                        if head and (
                            shape["kind"] != "head"
                            or "Inkling-2-" not in shape["source"]
                        ):
                            raise ValueError(f"Unexpected FP32 head at {name}/{key}")
                        selected = integration.select_config(
                            arch, *dims, source=source, eager=bool(eager)
                        )
                        op, cfg = table[dims]
                        typ, fn = registry.KERNELS[spec["kernel"]]
                        if bool(getattr(cfg, "output_fp32", False)) != bool(head):
                            raise ValueError(f"Unexpected output dtype at {name}/{key}")
                        if bool(getattr(cfg, "softcap_30", False)) != (
                            source == "capped"
                        ):
                            raise ValueError(f"Unexpected soft cap at {name}/{key}")
                        if (
                            selected != spec
                            or not callable(op)
                            or inspect.unwrap(op) is not inspect.unwrap(fn)
                            or not isinstance(cfg, typ)
                        ):
                            raise ValueError(f"Resolver mismatch at {name}/{key}")
                        fields = asdict(cfg)
                        if any(
                            fields[k] != v for k, v in spec.items() if k != "kernel"
                        ):
                            raise ValueError(f"Config mismatch at {name}/{key}")
                    if table:
                        counts[name] = len(table)
                        total += len(table)
            from integration import gdn

            for family in ("gdn", "qsa"):
                pairs = gdn.plans(arch, None, family)
                if pairs:
                    for shape, plan in pairs.items():
                        _, n, aux, k, _, _ = shape
                        if (
                            (n, k) not in shapes
                            or (aux, k) not in shapes
                            or shape != plan.shape
                        ):
                            raise ValueError(f"Unexpected {family} pair {arch}/{shape}")
                    counts[family + "_pair_routes.json"] = len(pairs)
                    total += len(pairs)
            from integration import hc

            for eager in (False, True):
                items = hc.specs(arch, eager)
                plans = hc.plans(items)
                for dims, (op, cfg) in plans.items():
                    expected = dict(items[dims])
                    expected.pop("kernel")
                    if asdict(cfg) != expected or not callable(op):
                        raise ValueError(f"HC resolver mismatch at {arch}/{dims}")
                if items:
                    counts["hc_eager_routes.json" if eager else "hc_routes.json"] = len(
                        items
                    )
                    total += len(items)
            from integration import shared

            fast = shared.plans(shared.specs(arch, policy="throughput"))
            shared_plans = shared.plans(shared.specs(arch))
            if not set(fast) <= set(shared_plans):
                raise ValueError(f"Missing shared routes for {arch}")
            if shared_plans:
                for shape, params in shared_plans.items():
                    _, n, k, _ = shape
                    # TP2 splits both gate/up halves. Match the unsharded catalog.
                    tp = 1024 // n
                    if (
                        (n * tp, k) not in shapes
                        or (k, n // 2 * tp) not in shapes
                        or not any(params)
                    ):
                        raise ValueError(f"Unexpected shared expert {arch}/{shape}")
                large = sum(k[0] in shared.WIDE_MS for k in fast)
                ordered = sum(
                    isinstance(up, shared.OrderedPlan)
                    for up, _ in shared_plans.values()
                )
                gate4 = sum(
                    isinstance(up, shared.Gate4Plan) for up, _ in shared_plans.values()
                )
                if large:
                    counts["shared_wmma_routes.json"] = large
                if len(fast) > large:
                    counts["shared_routes.json"] = len(fast) - large
                if ordered:
                    counts["shared_ordered_routes.json"] = ordered
                if gate4:
                    counts["shared_gate4_routes.json"] = gate4
                total += len(fast) + ordered + gate4
            if not counts:
                raise ValueError(f"No active routes for {arch}")
            print(arch, counts, flush=True)
        if host["bf16"] + host["fp32"] != total:
            raise ValueError("Host and worker route counts differ")
        if (ROOT / "integration/test_selector.py").is_file():
            suite = unittest.defaultTestLoader.loadTestsFromNames(
                [
                    "integration.test_selector",
                    "integration.test_backend",
                    "integration.test_gdn",
                    "integration.test_hc",
                    "integration.test_shared",
                ]
            )
            if not unittest.TextTestRunner().run(suite).wasSuccessful():
                raise SystemExit(1)
        init.assert_not_called()
        if torch.cuda.is_initialized():
            raise RuntimeError("Expected CPU-only verification")
    print(f"Verified {total} real configurations without GPU initialization")


if __name__ == "__main__":
    verify()
