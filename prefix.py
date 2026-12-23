"""One cached-prefix pass with the official NVFP4 model and assistant."""

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from tokenizers import Tokenizer

MODEL = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
COUNTERS = {
    "prompt": "prompt_tokens_total",
    "generated": "generation_tokens_total",
    "hits": "prefix_cache_hits_total",
    "drafts": "spec_decode_num_drafts_total",
    "accepted": "spec_decode_num_accepted_tokens_total",
    "preempt": "num_preemptions_total",
    "ttft": "time_to_first_token_seconds_sum",
    "prefill": "request_prefill_time_seconds_sum",
    "decode": "request_decode_time_seconds_sum",
    "total": "e2e_request_latency_seconds_sum",
}


def call(url, endpoint, obj):
    req = Request(
        url + endpoint,
        json.dumps(obj, separators=(",", ":")).encode(),
        headers={"content-type": "application/json"},
    )
    try:
        with urlopen(req, timeout=3600) as res:
            return json.load(res)
    except HTTPError as e:
        print(e.read()[:200])
        raise


def metrics(url):
    raw = urlopen(url + "/metrics", timeout=45).read().decode()
    out = {}
    for key, name in COUNTERS.items():
        rows = re.findall(rf"^vllm:{name}\{{[^}}]+\}} ([^ ]+)$", raw, re.MULTILINE)
        out[key] = sum(float(row) for row in rows)
    return out


def build(url):
    repo = (
        Path.home()
        / ".cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4/snapshots"
    )
    tok = Tokenizer.from_file(str(next(repo.glob("*/tokenizer.json"))))
    tok.no_truncation()
    tok.no_padding()

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    template = call(
        url,
        "/tokenize",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "CHECKPOINT"}],
            "add_generation_prompt": True,
            "chat_template_kwargs": {"reasoning_effort": "low"},
        },
    )["tokens"]
    m = enc("CHECKPOINT")
    i = next(i for i in range(len(template)) if template[i : i + len(m)] == m)
    front = template[:i] + enc(
        "The reference word on the first page is ORCHID. Remember this word for later.\n"
    )
    end = template[i + len(m) :] + enc(" to=user<|message|>")
    rng = random.Random(1757)
    entries = [
        f"Manifest {i} records shipment {rng.randrange(10000, 99999)} at dock {rng.randrange(1, 37)} on day {rng.randrange(1, 29)}. Inspection completed.\n"
        for i in range(19000)
    ]
    body = front + enc("".join(entries))
    assert len(body) > 262144

    def extension(p, b, j):
        text = f"\nReview file {p}, request {b}-{j}.\n"
        left = enc(text)
        right = (
            enc(
                "\nWrite a detailed operations review of the shipping records in twelve numbered paragraphs. Describe recurring patterns and risks.\n"
            )
            + end
        )
        k = rng.randrange(2048, 32000)
        return left + body[k : k + 2048 - len(left) - len(right)] + right

    question = (
        enc(
            "\nWhat was the reference word on the first page? Answer with that word only.\n"
        )
        + end
    )
    return body, extension, question


def run(args):
    body, extension, question = build(args.url)
    dest = args.dest
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / "prefix.jsonl"
    if path.exists():
        raise FileExistsError(path)

    def one(label, p, prompts, count):
        b = len(prompts)
        obj = {
            "model": MODEL,
            "prompt": prompts,
            "max_tokens": count,
            "temperature": 0.0,
            "ignore_eos": label == "work",
            "add_special_tokens": False,
            "stream": False,
        }
        digest = hashlib.sha256(
            json.dumps(prompts, separators=(",", ":")).encode()
        ).hexdigest()
        before = metrics(args.url)
        print("start", label, p, b, flush=True)
        start = time.perf_counter()
        resp = call(args.url, "/v1/completions", obj)
        elapsed = time.perf_counter() - start
        after = metrics(args.url)
        delta = {k: after[k] - before[k] for k in after}
        stats = resp["usage"]
        assert len(resp["choices"]) == b
        assert stats["prompt_tokens"] == sum(map(len, prompts))
        if label == "work":
            assert stats["completion_tokens"] == count * b
        row = {
            "case": label,
            "prefix": p,
            "batch": b,
            "tokens": len(prompts[0]),
            "outputs": stats["completion_tokens"],
            "elapsed": elapsed,
            "tok_s": stats["completion_tokens"] / elapsed,
            "input_sha256": digest,
            **delta,
        }
        if label == "check":
            answer = resp["choices"][0]["text"].strip().strip(" .*\n")
            row["correct"] = answer.casefold() == "orchid"
        if delta["drafts"]:
            row["tokens_per_block"] = 1 + delta["accepted"] / delta["drafts"]
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            "result",
            label,
            p,
            b,
            round(elapsed, 2),
            round(row["tok_s"], 2),
            int(delta["hits"]),
            int(delta["drafts"]),
            row.get("correct", ""),
            flush=True,
        )

    for kib in args.lengths:
        p = kib * 1024
        history = body[:p]
        one("prime", p, [history + [0]], 1)
        for b in args.batches:
            one(
                "work", p, [history + extension(p, b, j) for j in range(b)], args.output
            )
        one("check", p, [history + question], 16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--lengths", nargs="+", type=int, default=[8, 16, 32, 64, 128, 192, 256]
    )
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--output", type=int, default=96)
    run(parser.parse_args())
