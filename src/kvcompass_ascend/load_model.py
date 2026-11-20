"""Measured, context-bounded decode interference; never infer GPU time from E2E."""

import math
import re


def validate_model(cfg):
    if cfg.load_model not in ("legacy", "calibrated_phase"):
        raise ValueError("load_model must be legacy or calibrated_phase")
    model = cfg.phase_load_model
    if cfg.load_model == "legacy" and model is None:
        return
    if not isinstance(model, dict) or model.get("schema") != "phase-load-v1":
        raise ValueError("calibrated_phase requires a phase-load-v1 model")
    if any(
        model.get(k) != getattr(cfg, k) for k in ("namespace", "served_model", "workers", "beta_ms_per_token")
    ):
        raise ValueError("phase model namespace, model, ranks or beta differ from configuration")
    if not re.fullmatch(r"[0-9a-f]{64}", str(model.get("source_sha256", ""))):
        raise ValueError("phase model needs the SHA256 of its measurement report")
    lo, hi = model.get("min_prompt_tokens"), model.get("max_prompt_tokens")
    if type(lo) is not int or type(hi) is not int or not 0 < lo <= hi:
        raise ValueError("phase model needs a measured positive context range")
    counts = model.get("decode_counts")
    if (
        not isinstance(counts, list)
        or len(counts) < 3
        or any(type(n) is not int or n < 0 for n in counts)
        or counts != sorted(set(counts))
        or counts[0] != 0
    ):
        raise ValueError("decode_counts must start at zero and include at least two positive levels")
    tables, service = model.get("decode_queue_ms"), model.get("service_ms")
    if (
        not isinstance(tables, list)
        or not isinstance(service, list)
        or len(tables) != cfg.workers
        or len(service) != cfg.workers
    ):
        raise ValueError("phase model needs a service value and decode table for every rank")
    for value in service:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("service times must be finite and nonnegative")
    for row in tables:
        if (
            not isinstance(row, list)
            or len(row) != len(counts)
            or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in row)
            or row[0] != 0
            or row != sorted(row)
        ):
            raise ValueError("decode penalties must be finite, nonnegative and monotone, starting at zero")


def in_scope(cfg, tokens):
    model = cfg.phase_load_model
    return cfg.load_model == "legacy" or model["min_prompt_tokens"] <= tokens <= model["max_prompt_tokens"]


def service_ms(cfg, rank):
    return cfg.phase_load_model["service_ms"][rank] if cfg.load_model == "calibrated_phase" else 0.0


def decode_penalty(model, rank, count):
    """Linear interpolation within measured counts; refuse extrapolation."""
    counts, values = model["decode_counts"], model["decode_queue_ms"][rank]
    if not 0 <= count <= counts[-1]:
        raise ValueError("decode occupancy exceeds measured range")
    for i in range(1, len(counts)):
        if count <= counts[i]:
            fraction = (count - counts[i - 1]) / (counts[i] - counts[i - 1])
            return values[i - 1] + fraction * (values[i] - values[i - 1])
    return values[-1]
