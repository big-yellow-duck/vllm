"""CPU-only launch preflight. Run `python preflight.py` for live routes, frozen
*_grid.json files and the FP32 head search, or pass specific JSON plan paths.

Executes the real Python wrappers with metadata-only tensors and fake compiled
calls. This checks host geometry and cache reuse, not GPU code or numerics.
"""

import argparse
import json
import sys
from collections import Counter, namedtuple
from contextlib import nullcontext
from importlib import import_module
from inspect import unwrap
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
ARCHES = ("gfx1100", "gfx1151", "gfx1201")
Device = namedtuple("Device", "arch index", defaults=(0,))


class Tensor:
    """A 2-D view with an origin in the underlying allocation."""

    layout = "strided"
    ndim = 2
    is_cuda = True
    requires_grad = False

    def __init__(self, shape, dtype, device, base=None, start=(0, 0), pitch=None):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.base = self if base is None else base
        self.start = start
        self.pitch = shape[1] if pitch is None else pitch

    def __len__(self):
        return self.shape[0]

    def size(self, i):
        return self.shape[i]

    def stride(self, i=None):
        strides = (self.pitch, 1)
        return strides if i is None else strides[i]

    def element_size(self):
        return self.dtype

    def data_ptr(self):
        row, col = self.start
        return 512 + (row * self.stride(0) + col) * self.element_size()

    def is_contiguous(self):
        return self.stride(0) == self.size(1)

    def is_neg(self):
        return False

    def new_empty(self, shape, *, dtype=None):
        return Tensor(shape, dtype or self.dtype, self.device)

    def view(self, rows, width):
        # Split-K views a dense matrix as contiguous reduction vectors.
        assert rows == -1 and width > 0
        assert self.start == (0, 0) and self.is_contiguous()
        count = self.size(0) * self.size(1)
        assert count % width == 0
        return Tensor((count // width, width), self.dtype, self.device, self.base)

    def __getitem__(self, key):
        rows, cols = key if isinstance(key, tuple) else (key, slice(None))
        r, end_r, dr = rows.indices(self.size(0))
        c, end_c, dc = cols.indices(self.size(1))
        assert dr == dc == 1
        start = (self.start[0] + r, self.start[1] + c)
        return Tensor(
            (end_r - r, end_c - c),
            self.dtype,
            self.device,
            self.base,
            start,
            self.pitch,
        )


class Layout:
    """Check each call against the sizes and strides promised to FlyDSL."""

    def __init__(self, tensor, **kwargs):
        self.tensor = tensor
        self.dynamic = {}

    def mark_shape_dynamic(self, dims, align):
        if isinstance(dims, int):
            dims, align = [dims], [align]
        for dim, value in zip(dims, align, strict=True):
            self.dynamic["size", dim] = value

    def mark_stride_dynamic(self, dim, align):
        self.dynamic["stride", dim] = align

    def check(self, t):
        original = self.tensor
        assert original.dtype == t.dtype and original.device == t.device
        span = (len(t) - 1) * t.stride(0) + t.size(1)
        assert 0 < span * t.element_size() < 2**31, "slab exceeds buffer range"
        for field in ("size", "stride"):
            for dim in (0, 1):
                value = getattr(t, field)(dim)
                align = self.dynamic.get((field, dim))
                if align is None:
                    expected = getattr(original, field)(dim)
                    assert value == expected, (field, dim, value, "expected", expected)
                else:
                    assert value % align == 0, (field, dim, value, "alignment", align)


class Runtime:
    stream = 0

    def modules(self):
        cuda = NS(
            current_stream=lambda device=None: self.stream,
            current_device=lambda: 0,
            is_current_stream_capturing=lambda: False,
            device=nullcontext,
            get_device_properties=lambda d: NS(gcnArchName=d.arch),
        )
        torch = NS(
            cuda=cuda,
            empty=Tensor,
            bfloat16=2,
            strided="strided",
            float32=4,
            version=NS(hip=True),
            is_grad_enabled=lambda: False,
        )
        compiler = NS(
            kernel=lambda f: f,
            jit=lambda f: f,
            compile=self.compile,
            from_torch_tensor=Layout,
        )
        expr = NS(Stream=int, Tensor=Tensor, Constexpr=int)
        return {
            "torch": torch,
            "flydsl": NS(compiler=compiler, expr=expr),
            "flydsl.compiler": compiler,
            "flydsl.expr": expr,
            "flydsl._mlir": NS(ir=None),
            "flydsl._mlir.dialects": NS(gpu=None, llvm=None),
        }

    def compile_reduction(self, work_layout, output_layout, *args):
        def call(work, output, *current):
            assert current[-1] == self.stream, "stale reduction stream"
            assert current[:-1] == args[:-1], "stale reduction constants"
            work_layout.check(work)
            output_layout.check(output)
            cfg = self.split
            assert cfg and current[:3] == (
                cfg.parts,
                cfg.reduction_width,
                cfg.reduction_threads,
            )
            assert self.outputs == [work.base], "wrong split-K workspace"
            assert work.dtype == 4 and output.dtype == 2
            assert work.device == output.device == self.a.device
            assert work.is_contiguous() and output.is_contiguous()
            assert work.size(1) == output.size(1) == cfg.reduction_width
            # The pitch between partitions must include all padded M rows.
            assert len(work) * cfg.reduction_width == len(work.base) * len(self.b)
            assert len(work) % cfg.parts == 0 and len(work) // cfg.parts >= len(output)
            assert len(output) * cfg.reduction_width == len(self.a) * len(self.b)
            self.outputs[0] = output.base
            self.reduction = current[:-1]

        return call

    def compile(self, launch, *inputs, compile_only=False):
        assert compile_only, "Live compilation would execute an extra dispatch"
        if launch.__name__ == "_launch_reduce":
            return self.compile_reduction(*inputs)
        if launch.__module__ in {
            "shared_mlp.kernels",
            "shared_mlp.packed",
            "shared_mlp.wide",
            "shared_mlp.ordered",
            "shared_mlp.gate4",
        } and launch.__name__ in (
            "_launch_packed",
            "_gate_up",
            "_down",
            "_first",
            "_last",
            "_launch",
        ):
            up = launch.__name__ in ("_first", "_gate_up", "_launch")
            count = 5 if up else 4

            def shared(*args):
                tensors = args[:count]
                assert args[-1] == self.stream and args[count:-1] == inputs[count:-1]
                assert tensors[:3] == (self.a, self.b, self.other)
                for layout, t in zip(inputs[:count], tensors, strict=True):
                    layout.check(t)
                shapes = (
                    [(len(self.a), len(self.b) // 2), (len(self.a), 1)]
                    if up
                    else [(len(self.a), len(self.b))]
                )
                for t, shape in zip(tensors[3:], shapes, strict=True):
                    assert t.shape == shape and t.is_contiguous() and t.dtype == 2
                    self.outputs.append(t)

            return shared
        if len(inputs) > 5 and isinstance(inputs[4], Layout):
            layouts = inputs[:5]

            def pair(x, q, out, b, aux, *current):
                assert current[-1] == self.stream and current[:-1] == inputs[5:-1]
                for layout, tensor in zip(layouts, (x, q, out, b, aux), strict=True):
                    layout.check(tensor)
                assert x is self.a and q is self.b and b is self.other
                assert out.is_contiguous() and aux.is_contiguous()
                assert out.shape == (len(x), len(q)) and aux.shape == (len(x), len(b))
                assert out.dtype == aux.dtype == 2 and out is not aux
                self.outputs.extend((out, aux))

            return pair
        if len(inputs) > 4 and isinstance(inputs[3], Layout):
            layouts = inputs[:4]

            def hc(a, b, x, y, *current):
                assert current[-1] == self.stream and current[:-1] == inputs[4:-1]
                for layout, tensor in zip(layouts, (a, b, x, y), strict=True):
                    layout.check(tensor)
                assert a is self.a and b is self.b and x is self.other
                assert y.shape == (len(a), 2048) and y.dtype == 2 and y.is_contiguous()
                self.outputs.append(y)

            return hc
        a, b, c = inputs[:3]
        args = inputs[3:]
        # The gfx1201 static WMMA wrapper supplies raw tensors and explicit
        # output offsets. Other kernels pass annotated layouts and C views.
        static = not isinstance(a, Layout)
        layouts = (Layout(a), Layout(b), Layout(c)) if static else (a, b, c)

        def call(x, w, y, *current):
            assert current[-1] == self.stream, "stale stream"
            assert current[:-1] == args[:-1], "stale launch constants"
            for layout, tensor in zip(layouts, (x, w, y)):
                layout.check(tensor)
            assert x.base is self.a and w.base is self.b.base, "stale input"
            assert x.size(1) == w.size(1) == self.a.size(1)
            assert x.start[1] == w.start[1] == 0
            if self.split:
                cfg = self.split
                assert x is self.a and w is self.b and not self.outputs
                assert args[0] == cfg.group_tile_m and current[-2] == cfg.parts
                padded = (len(x) + args[0] - 1) // args[0] * args[0]
                assert y.shape == (cfg.parts * padded, len(w))
                assert y.base is y and y.dtype == 4 and y.is_contiguous()
            elif static:
                assert (y.size(1), w.start[0], len(x), len(w), x.size(1)) == args[:5]
                assert y.start == (x.start[0], 0) and len(y) == len(x)
            else:
                assert y.shape == (len(x), len(w))
                assert y.start == (x.start[0], w.start[0])
            self.outputs.append(y.base)
            self.calls.append(
                (x.start[0], w.start[0], len(x), len(w), launch, current[:-1])
            )

        return call

    def check(self, key, spec, source):
        arch, *dims = key.split("/")
        if source == "shared":
            from shared_mlp.kernels import Tile, project

            m, n, k, pitch = map(int, dims)
            assert n in (1024, 512) and k == 2048
            if spec.get("up") and "scalar_unroll" in spec["up"]:
                from shared_mlp import gate4, wide

                assert arch == "gfx1151" and spec["down"]

                def execute(up, inputs, spec):
                    if up:
                        args = gate4.parameters(m, n // 2, gate4.Schedule(**spec))
                        return gate4.checked(inputs, args)
                    args = gate4.down_parameters(m, n // 2, wide.Matrix(**spec))
                    return wide.checked(up, inputs, args)
            elif spec.get("up") and "sigmoid" in spec["up"]:
                from shared_mlp import ordered

                assert 1 <= m <= (4 if arch == "gfx1201" else 5)
                assert spec["up"]["sigmoid"] == 3 and spec["down"]["sigmoid"] == 0

                def execute(up, inputs, spec):
                    args = ordered.parameters(m, up, ordered.Ordered(**spec), n // 2)
                    return ordered.checked(up, inputs, args)
            elif m >= 16:
                from shared_mlp import wide

                def execute(up, inputs, spec):
                    args = wide.parameters(m, up, wide.Matrix(**spec), n // 2)
                    return wide.checked(up, inputs, args)
            else:
                assert 1 <= m <= 8

                def execute(up, inputs, spec):
                    return project(up, inputs, Tile(**spec))

            assert pitch == (2048 if arch == "gfx1201" else 2112) or (
                arch == "gfx1151" and pitch == 2048
                and not {"scalar_unroll", "sigmoid"}.intersection(spec.get("up") or {})
            )
            assert set(spec) == {"up", "down"} and any(spec.values())
            device = Device(arch)
            for _ in range(2):
                self.stream += 1
                self.outputs = []
                if spec["up"]:
                    self.a = Tensor((m, k), 2, device)
                    self.b = Tensor((n, k), 2, device, pitch=pitch)
                    self.other = Tensor((1, k), 2, device, pitch=pitch)
                    h, scale = execute(True, (self.a, self.b, self.other), spec["up"])
                    assert self.outputs == [h, scale] and h is not scale
                else:
                    h = Tensor((m, n // 2), 2, device)
                    scale = Tensor((m, 1), 2, device)
                if spec["down"]:
                    self.outputs = []
                    self.a = h
                    self.b = Tensor((k, n // 2), 2, device)
                    self.other = scale
                    operands = (self.a, self.b, self.other)
                    if "lanes" in spec["down"]:
                        from shared_mlp import packed

                        y = packed.project(operands, packed.Packed(**spec["down"]))
                    else:
                        y = execute(False, operands, spec["down"])
                    assert self.outputs == [y]
            return 1
        if source == "hc":
            from hc_gated.plans import parse, resolve

            arch, m, pitch = parse(key)
            device = Device(arch)
            op, cfg = resolve(spec)
            for _ in range(2):
                self.stream += 1
                self.outputs = []
                self.a = Tensor((m, 256), 2, device, pitch=pitch if cfg.silu else 256)
                self.b = Tensor((8192, 256), 2, device)
                self.other = Tensor((m, 8192), 2, device)
                y = op(self.a, self.b, self.other, cfg)
                assert self.outputs == [y]
            return 1
        if source in ("gdn_pair", "qsa_pair"):
            shape = tuple(map(int, dims))
            m, n, aux, k, pitch, other = shape
            assert (n, aux) in (
                {(12288, 64), (6144, 32)}
                if source == "gdn_pair"
                else {(9216, 640), (4608, 640)}
            )
            assert arch in ARCHES
            module = "lab" + arch[3:]
            plan = import_module(module + ".rdna_linear.paired").prepare(shape, spec)
            device = Device(arch)
            for checked in (False, True):
                self.stream += 1
                self.outputs = []
                self.a = Tensor((m, k), 2, device)
                self.b = Tensor((n, pitch), 2, device)[:, :k]
                self.other = Tensor((aux, other), 2, device)[:, :k]
                op = plan.checked if checked else plan
                out = op(self.a, self.b, self.other)
                assert plan.ready(device) and tuple(self.outputs) == out
            return 1
        m, n, k, pitch = map(int, dims)
        assert arch in ARCHES and 0 < k <= pitch and min(m, n) > 0
        module = {
            "logits": "fp32_head.ops",
            "capped": "fp32_head.softcap",
            "bf16": f"lab{arch[3:]}.rdna_linear.ops",
        }[source]
        fp32 = source in ("logits", "capped")
        op, cfg = import_module(module).resolve(spec)
        assert bool(getattr(cfg, "output_fp32", False)) == fp32
        assert bool(getattr(cfg, "softcap_30", False)) == (source == "capped")
        self.split = cfg if spec["kernel"] == "split_k" else None
        if self.split:
            # Both RDNA3 selectors use the projection module's launch cache.
            package = unwrap(op).__module__.rsplit(".", 1)[0]
            plans = import_module(package + ".execute")._PLANS
            before = len(plans)
        previous = None
        # A previous configuration may already have warmed this cache key.
        # Compare the cached path before and after rebuilding the host plan.
        paths = [op, unwrap(op), op]
        checked = getattr(op, "_rdna_checked", None)
        if checked is not None:
            paths.append(checked)
        for project in paths:
            self.stream += 1
            self.calls, self.outputs = [], []
            self.reduction = None
            self.a = Tensor((m, k), 2, Device(arch))
            self.b = Tensor((n, pitch), 2, Device(arch))[:, :k]
            extra = ((m, n, k, pitch),) if project is checked else ()
            out = project(self.a, self.b, cfg, *extra)
            assert out.shape == (m, n) and out.dtype == (4 if fp32 else 2)
            if self.split:
                assert self.reduction and len(self.calls) == 1, (
                    "missing split-K reduction"
                )
                assert len(plans) == before, "split-K cached a partial launch"
            assert out.is_contiguous() and all(y is out for y in self.outputs)
            # A row of slabs must cover the whole width before advancing M.
            row = col = 0
            for r, c, h, w, _, constants in sorted(self.calls, key=lambda x: x[:2]):
                if spec["kernel"] in ("head_wmma", "capped_wmma"):
                    # One projection emits plain FP32 or either fused epilogue.
                    # A stale plain FP32 cache entry has the correct dtype too.
                    expected = (
                        2 + int(spec.get("fast_cap", False))
                        if source == "capped"
                        else 1
                    )
                    assert constants[-1] == expected
                assert (r, c) == (row, col), "gap or overlap between slabs"
                if col == 0:
                    height = h
                assert height == h and h > 0 and w > 0
                col += w
                if col == n:
                    row, col = row + h, 0
            assert (row, col) == (m, 0), "incomplete output"
            if previous is not None:
                assert (self.calls, self.reduction) == previous, "cached launch changed"
            previous = self.calls, self.reduction
        return len(self.calls)


def cases(paths):
    if not paths and (ROOT / "fp32_head/search.py").is_file():
        from fp32_head.search import ROWS, SIZES, search

        for arch in ARCHES:
            for m in ROWS:
                for n, k in SIZES.values():
                    for spec in search(arch, m, n, k):
                        key = f"{arch}/{m}/{n}/{k}/{k}"
                        yield "fp32 search", key, spec, "logits"
                        if spec["kernel"] == "head_wmma":
                            yield (
                                "softcap search",
                                key,
                                dict(spec, kernel="capped_wmma"),
                                "capped",
                            )
    if not paths:
        paths = sorted(ROOT.glob("lab*/rdna_linear/*routes.json"))
        paths += sorted(ROOT.glob("lab*/runs/*_grid.json"))
    for path in paths:
        table = path.name.endswith("routes.json")
        if (
            table
            and path.name.startswith("capped_")
            and path.name not in ("capped_routes.json", "capped_eager_routes.json")
        ):
            raise ValueError(f"Unknown capped route table {path.name}")
        for key, entries in json.loads(path.read_text()).items():
            # A lab can contain an imported multi-architecture prior table.
            lab = path.parent.parent.name
            lab_arch = "gfx" + lab.removeprefix("lab")
            if table and lab_arch in ARCHES and not key.startswith(lab_arch + "/"):
                continue
            for spec in entries if isinstance(entries, list) else [entries]:
                if path.name in (
                    "shared_routes.json",
                    "shared_wmma_routes.json",
                    "shared_ordered_routes.json",
                    "shared_gate4_routes.json",
                ):
                    yield path, key, spec, "shared"
                    continue
                if path.name in ("hc_routes.json", "hc_eager_routes.json"):
                    yield path, key, spec, "hc"
                    continue
                if path.name in ("gdn_pair_routes.json", "qsa_pair_routes.json"):
                    yield path, key, spec, path.name.removesuffix("_routes.json")
                    continue
                kind = (path.name if table else spec["kernel"]).partition("_")[0]
                source = {"logits": "logits", "head": "logits", "capped": "capped"}.get(
                    kind, "bf16"
                )
                yield path, key, spec, source


def run(paths):
    if not __debug__:
        raise RuntimeError("Run without -O to enable preflight assertions")
    counts = Counter()
    runtime = Runtime()
    with patch.dict(sys.modules, runtime.modules()):
        # A caller may already have imported real PyTorch-backed wrappers.
        # Import fresh wrappers against the stubs, then restore the modules.
        packages = {
            "fp32_head",
            "hc_gated",
            "shared_mlp",
            *("lab" + arch[3:] for arch in ARCHES),
        }
        for name in list(sys.modules):
            if name.partition(".")[0] in packages:
                del sys.modules[name]
        for plan, key, spec, source in cases(paths):
            try:
                slabs = runtime.check(key, spec, source)
            except (AssertionError, KeyError, TypeError, ValueError) as exc:
                if counts["failed"] < 10:
                    print(f"{plan} {key} {spec} {exc!r}", file=sys.stderr)
                counts["failed"] += 1
            else:
                counts["fp32" if source in ("logits", "capped") else "bf16"] += 1
                counts["capped"] += source == "capped"
                counts["split_k"] += spec.get("kernel") == "split_k"
                counts["shared"] += source == "shared"
                counts["hc"] += source == "hc"
                counts["gdn_pair"] += source == "gdn_pair"
                counts["qsa_pair"] += source == "qsa_pair"
                counts["multi-slab"] += slabs > 1
    print("Host launch preflight", dict(counts))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", nargs="*", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    counts = run(args.plans)
    return int(counts["failed"] > 0 or not (counts["fp32"] + counts["bf16"]))


if __name__ == "__main__":
    sys.exit(main())
