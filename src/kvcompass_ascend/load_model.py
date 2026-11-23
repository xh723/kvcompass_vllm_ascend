"""Measured, context-bounded decode interference; never infer GPU time from E2E."""

import math
import re


def validate_model(cfg):
    if cfg.load_model not in ("legacy", "calibrated_phase"):
        raise ValueError("load_model must be legacy or calibrated_phase")
    model = cfg.phase_load_model
    if cfg.load_model == "legacy" and model is None:
        return
    if not isinstance(model, dict) or model.get("schema") not in ("phase-load-v1", "phase-load-v2"):
        raise ValueError("calibrated_phase requires a phase-load-v1/v2 model")
    if any(
        model.get(k) != getattr(cfg, k) for k in ("namespace", "served_model", "workers", "beta_ms_per_token")
    ):
        raise ValueError("phase model namespace, model, ranks or beta differ from configuration")
    if not re.fullmatch(r"[0-9a-f]{64}", str(model.get("source_sha256", ""))):
        raise ValueError("phase model needs the SHA256 of its measurement report")
    lo, hi = model.get("min_prompt_tokens"), model.get("max_prompt_tokens")
    if type(lo) is not int or type(hi) is not int or not 0 < lo <= hi:
        raise ValueError("phase model needs a measured positive context range")
    if model["schema"] == "phase-load-v2":
        validate_v2(cfg, model)
        return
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


def validate_v2(cfg, model):
    for name in ("service_ms", "prefill_scale", "decode_ms_per_request", "max_prefill_work_ms"):
        values = model.get(name)
        if (
            not isinstance(values, list)
            or len(values) != cfg.workers
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values)
        ):
            raise ValueError(f"phase-load-v2 needs one finite nonnegative {name} per rank")
    counts = model.get("max_decode_count")
    if (
        not isinstance(counts, list)
        or len(counts) != cfg.workers
        or any(type(v) is not int or v < 0 for v in counts)
    ):
        raise ValueError("phase-load-v2 needs per-rank decode bounds")
    for name in ("output_tokens", "max_total_inflight"):
        if type(model.get(name)) is not int or model[name] <= 0:
            raise ValueError(f"phase-load-v2 needs a positive measured {name}")


def v2_scope_reason(cfg, phase, occupancy, total_inflight, output_tokens):
    model = cfg.phase_load_model
    if model.get("schema") != "phase-load-v2":
        return None
    if output_tokens != model["output_tokens"]:
        return "load_model_output"
    if total_inflight > model["max_total_inflight"]:
        return "load_model_total_capacity"
    for r in range(cfg.workers):
        if occupancy[r] > model["max_decode_count"][r]:
            return "load_model_capacity"
        if phase["prefill_work_ms"][r] > model["max_prefill_work_ms"][r] + 1e-6:
            return "load_model_prefill_capacity"
    return None


def phase_v2_queue(model, rank, prefill_work_ms, decode_count):
    """Empirical API queue delay, not GPU time; terms and prefill savings are in ms."""
    return (
        model["prefill_scale"][rank] * prefill_work_ms + model["decode_ms_per_request"][rank] * decode_count
    )
