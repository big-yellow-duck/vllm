"""Screen eager LM heads through LogitsProcessor, with an optional FP32 cast."""

import argparse
import csv
import itertools
import json
import time
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch

from integration import Dispatcher, _override

ROOT = Path(__file__).resolve().parents[1]
ORDERS = tuple(itertools.permutations(range(3)))


def cases(arch, args):
    path = args.plan or ROOT / f"lab{arch[3:]}" / "rdna_linear" / "routes.json"
    with (ROOT / "sweep_shapes.csv").open() as f:
        heads = {
            (int(r["n"]), int(r["k"])): int(r["id"])
            for r in csv.DictReader(f)
            if r["kind"] == "head"
        }
    out = []
    for key, spec in json.loads(path.read_text()).items():
        if not key.startswith(arch + "/"):
            continue
        m, n, k, stride = map(int, key.split("/")[1:])
        sid = heads.get((n, k))
        if sid is None or (args.ids and sid not in args.ids) or m not in args.ms:
            continue
        if sid % args.parts != args.part:
            continue
        out.append((sid, stride, m, n, k, key, spec))
    return sorted(out, reverse=args.reverse)


def result(cold, warm):
    """Admit only when both controls lose consistently in both orders."""

    def summary(times):
        a, b, c = times
        savings = []
        wins = []
        for idx, ctrl in enumerate((a, b)):
            gains = [1 - y / x for x, y in zip(ctrl, c)]
            savings.extend((1 - median(c) / median(ctrl), median(gains)))
            wins.append(sum(d > 0 for d in gains))
            for before in (True, False):
                group = [
                    d
                    for d, order in zip(gains, itertools.cycle(ORDERS))
                    if (order.index(idx) < order.index(2)) == before
                ]
                savings.append(median(group))
        drift = abs(1 - median(b) / median(a))
        ok = min(savings) >= max(0.03, 2 * drift) and min(wins) >= 0.75 * len(a)
        return {
            "base_us": median(a),
            "stock_repeat_us": median(b),
            "fly_us": median(c),
            "min_saved_pct": 100 * min(savings),
            "drift_pct": 100 * drift,
            "wins": wins,
            "pass": ok,
        }

    return {"evicted": summary(cold), "repeated": summary(warm)}


def bench(head, processor, x, spec, resolve, stock, evict, args):
    weight = head.weight
    n, k = weight.shape
    m = len(x)
    shape = (m, n, k, weight.stride(0))
    op, cfg = resolve(spec)
    # Verify the logits path actually uses the custom op before timing.
    invoked = False

    def checked(a, w, c):
        nonlocal invoked
        invoked = True
        return op(a, w, c)

    trial = Dispatcher(
        x.device,
        stock,
        {},
        {shape: (checked, cfg)},
        capturing=torch.cuda.is_current_stream_capturing,
        in_forward=lambda: False,
    )

    impl = stock

    def mux(a, w, b=None):
        return impl(a, w, b)

    cast = not getattr(args, "no_cast", False)

    def run():
        raw = processor(head, x)
        return raw.float() if cast else raw

    def sample():
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        y = run()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1000
        del y
        return elapsed

    lib = _override(mux)
    if lib is None:
        raise RuntimeError("Expected stock vllm::rocm_unquantized_gemm registration")
    try:
        a = run()
        impl = trial
        b = run()
        if not invoked:
            raise RuntimeError("Head did not reach the expected eager dispatcher")
        trial.eager[shape] = (op, cfg)
        i = torch.linspace(0, n - 1, 64, device=x.device).long()
        ref = x.float() @ weight.index_select(0, i).float().T
        assert a.dtype == b.dtype == (torch.float32 if cast else x.dtype)
        err = float((b.float() - a.float()).norm() / a.float().norm())
        err32 = float((b.index_select(1, i).float() - ref).norm() / ref.norm())
        if not (err < 0.006 and err32 < 0.003):
            raise ArithmeticError((shape, err, err32))
        mismatch = int((b != a).sum())
        changed = int((a.argmax(1) != b.argmax(1)).sum())
        del a, b
        cold = [[], [], []]
        warm = [[], [], []]
        for r in range(-3, args.rounds):
            x.normal_()
            for idx in ORDERS[r % len(ORDERS)]:
                impl = trial if idx == 2 else stock
                if args.eviction == "read":
                    evict.sum()
                else:
                    evict.add_(0.125)
                c = sample()
                h = sample()
                if r >= 0:
                    cold[idx].append(c)
                    warm[idx].append(h)
        summary = result(cold, warm)
        return {
            "cold": cold,
            "warm": warm,
            "summary": summary,
            "candidate": all(s["pass"] for s in summary.values()),
            "relative_l2": err,
            "sample_l2_fp32": err32,
            "mismatches": mismatch,
            "changed_argmax_rows": changed,
            "cast_fp32": cast,
        }
    finally:
        del lib


@torch.inference_mode()
def run(args):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    arch = props.gcnArchName.split(":")[0]
    if arch not in ("gfx1100", "gfx1151", "gfx1201"):
        raise RuntimeError(arch)
    resolve = import_module(f"lab{arch[3:]}.rdna_linear.ops").resolve
    jobs = cases(arch, args)
    if not jobs:
        raise ValueError("No head shapes matched the supplied routes and filters.")
    evict = torch.zeros(64 * 1024 * 1024, device=device)
    info = {
        "device": str(props),
        "torch": torch.__version__,
        "flydsl": version("flydsl"),
        "vllm": version("vllm"),
        "seed": args.seed,
        "rounds": args.rounds,
        "eviction": args.eviction,
        "eviction_bytes": evict.numel() * evict.element_size(),
    }
    with args.out.open("x") as out:
        for (sid, stride), rows in itertools.groupby(jobs, key=lambda j: j[:2]):
            head = None
            for _, _, m, n, k, key, spec in rows:
                if head is None:
                    torch.manual_seed(args.seed + sid)
                    head = torch.nn.Module()
                    head.tp_size = 1
                    head.weight = torch.nn.Parameter(
                        torch.randn(n, k, device=device, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    head.quant_method = (
                        UnquantizedEmbeddingMethod()
                        if stride == k
                        else UnquantizedLinearMethod()
                    )
                    head.quant_method.process_weights_after_loading(head)
                    if head.weight.stride() != (stride, 1):
                        raise ValueError((key, head.weight.stride()))
                    processor = LogitsProcessor(n)
                torch.manual_seed(args.seed + sid * 10000 + m)
                x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
                data = bench(
                    head,
                    processor,
                    x,
                    spec,
                    resolve,
                    rocm_unquantized_gemm_impl,
                    evict,
                    args,
                )
                print(
                    json.dumps(
                        {**info, "id": sid, "key": key, "spec": spec, **data},
                        allow_nan=False,
                    ),
                    file=out,
                    flush=True,
                )
                print(
                    key,
                    round(data["summary"]["evicted"]["min_saved_pct"], 2),
                    data["candidate"],
                    flush=True,
                )
            del head


def numbers(values):
    return list(map(int, values.split(",")))


if __name__ == "__main__":
    from vllm.config import VllmConfig, set_current_vllm_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--ids", type=numbers)
    parser.add_argument("--ms", type=numbers, default="1,2,3,4,5,6,7,8,16,32,64")
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--eviction", choices=("write", "read"), default="write")
    parser.add_argument("--seed", type=int, default=89312)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument(
        "--no-cast",
        action="store_true",
        help="Return BF16 like a sampler that skips logits processing.",
    )
    args = parser.parse_args()
    if not 0 <= args.part < args.parts or args.rounds < 6 or args.rounds % 6:
        parser.error("Use a valid zero-based part and rounds divisible by six.")
    with set_current_vllm_config(VllmConfig()):
        run(args)
