"""Choose a wave-uniform cache policy by workgroup in a shared-input grid."""

from dataclasses import replace

from .paired import prepare


def prepare_policy(shape, spec):
    cfg = spec["config"].copy()
    phase = cfg.pop("phase", 0)
    period = cfg.pop("period")
    hot = cfg.pop("resident")
    alternative = cfg.pop("streaming")
    cfg["kernel"] = cfg.pop("base")
    if (
        cfg["kernel"] not in ("pipeline", "fixed_wmma", "wmma_schedule", "stream")
        or phase not in (0, 1, 2)
        or hot not in range(1, period)
        or period not in (2, 4, 8, 16)
        or alternative not in range(7)
        or alternative == cfg["right_cache_modifier"]
        or cfg.get("direct", 0) & 2
    ):
        raise ValueError("Invalid grouped weight cache policy")
    active = prepare(shape, dict(spec, config=cfg))
    other = prepare(
        shape, dict(spec, config=dict(cfg, right_cache_modifier=alternative))
    )
    kind, params, *dims = active.args
    if kind != 4 or active.args[2:] != other.args[2:]:
        raise ValueError("Mismatched paired WMMA configurations")
    encoded = (
        params[4] | (alternative << 3) | (period << 6) | (hot << 11) | (phase << 15)
    )
    params = (*params[:4], encoded, *params[5:])
    return replace(active, args=(4, params, *dims))
