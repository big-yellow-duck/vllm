"""Launch resolver for the four-way HC mix. Does not register a PyTorch operator."""

from dataclasses import asdict
from functools import cache
from importlib import import_module

GRAPHS = (*range(1, 9), 16, 24, 32, 40, 48, 56, 64, 128, 256, 512)
PREFILLS = (1024, 1856, 2048, 4096, 6336, 8192)
ARCHES = ("gfx1151", "gfx1100", "gfx1201")


def route_key(arch, m, pitch):
    if arch not in ARCHES or m not in (*GRAPHS, *PREFILLS) or pitch not in (256, 272):
        raise ValueError("Invalid Qwen4 HC key")
    return f"{arch}/{m}/8192/256/{pitch}"


def parse(key):
    arch, r, n, k, p = key.split("/")
    m, pitch = int(r), int(p)
    if key != route_key(arch, m, pitch):
        raise ValueError(f"Invalid Qwen4 HC shape {key}")
    return arch, m, pitch


@cache
def library(kernel):
    if kernel not in ("wmma", "dot", "split", "subwave"):
        raise ValueError(f"Unknown HC up implementation: {kernel}")
    module = import_module(f"hc_gated.{kernel}")
    return module.matmul, getattr(module, kernel.title() + "Config")


def resolve(spec):
    v = spec.copy()
    fn, cls = library(v.pop("kernel"))
    cfg = cls(**v)
    if not isinstance(cfg.silu, bool):
        raise ValueError("silu selects whether the input contains preactivation values")
    return fn, cfg


def pack(kernel, cfg):
    return dict(kernel=kernel, **asdict(cfg))
