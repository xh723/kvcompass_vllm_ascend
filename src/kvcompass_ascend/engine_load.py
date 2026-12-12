"""An interpretable, range-checked cost model from completed engine progress; beta stays fixed."""

import math
import time

from .engine_state import contract_digest
from .index import DRAM, SSD, reload_cost_ms

# Older fits charged the local prefix again while waiting for remote KV.
RELOAD_ACCOUNTING = "external-delta-v1"


def external_reload_ms(cfg, external):
    """Price only the external increment. PrefillStats does not identify the source medium."""
    # A dispatch prediction is not evidence of where a transfer came from.
    # For mixed deployments take the larger of the two configured estimates.
    return max(
        reload_cost_ms(cfg, DRAM, external) if cfg.cpu_enabled else 0.0,
        reload_cost_ms(cfg, SSD, external) if cfg.ssd_enabled else 0.0,
    )


def validate_engine_model(cfg):
    model = cfg.hbm_load_model
    if not isinstance(model, dict) or model.get("schema") != "engine-load-v1":
        raise ValueError("HBM active costs require engine-load-v1")
    for key in ("namespace", "served_model", "workers", "beta_ms_per_token"):
        if model.get(key) != getattr(cfg, key):
            raise ValueError("engine cost model identity/beta differs")
    if cfg.cpu_enabled and model.get("gamma_ms_per_token") != cfg.gamma_ms_per_token:
        raise ValueError("DRAM engine cost model gamma_ms_per_token differs")
    if cfg.ssd_enabled and (
        model.get("gamma_ssd_ms_per_token") != cfg.gamma_ssd_ms_per_token
        or model.get("ssd_fixed_overhead_ms") != cfg.ssd_fixed_overhead_ms
    ):
        raise ValueError("SSD engine cost model reload parameters differ")
    if (cfg.cpu_enabled or cfg.ssd_enabled) and model.get("reload_accounting") != RELOAD_ACCOUNTING:
        raise ValueError("engine reload accounting differs; refit from new observe epochs")
    if cfg.engine_contract is None or model.get("engine_contract_sha256") != contract_digest(
        cfg.engine_contract
    ):
        raise ValueError("engine cost model needs its actual layout contract")
    for key in ("service_ms", "prefill_scale", "decode_ms_per_request", "max_prefill_work_ms"):
        values = model.get(key)
        if (
            not isinstance(values, list)
            or len(values) != cfg.workers
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values)
        ):
            raise ValueError("invalid engine model " + key)
    counts = model.get("max_decode_count")
    if (
        not isinstance(counts, list)
        or len(counts) != cfg.workers
        or any(type(v) is not int or v < 0 for v in counts)
    ):
        raise ValueError("invalid engine decode bounds")
    for key in ("min_prompt_tokens", "max_prompt_tokens", "output_tokens", "max_total_inflight"):
        if type(model.get(key)) is not int or model[key] <= 0:
            raise ValueError("invalid engine model scope " + key)
    if model["min_prompt_tokens"] > model["max_prompt_tokens"]:
        raise ValueError("engine prompt bounds reversed")
    if cfg.hbm_load_mode == "active" and model.get("accepted") is not True:
        raise ValueError("engine cost model has not passed independent validation")


def build_features(cfg, snapshots, entries, native_inflight, *, epochs=None, now=None):
    now = time.monotonic() if now is None else now
    rows, all_ids = [], {}
    try:
        if (
            len(snapshots) != cfg.workers
            or len(native_inflight) != cfg.workers
            or any(type(n) is not int or n < 0 for n in native_inflight)
        ):
            raise ValueError("progress_shape")
        for rank, snapshot in enumerate(snapshots):
            if not snapshot or not snapshot.get("available"):
                raise ValueError("progress_unavailable")
            if not 0 <= now - snapshot["received_monotonic"] <= cfg.metrics_ttl_s:
                raise ValueError("progress_stale")
            if epochs is not None and snapshot["engine_epoch"] != epochs[rank]:
                raise ValueError("progress_epoch")
            requests = snapshot["requests"]
            if requests and not 0 <= now - snapshot["observed_monotonic"] <= cfg.metrics_ttl_s:
                raise ValueError("progress_stale")
            ids, work, decodes, lengths = set(), 0.0, 0, []
            waiting_prefill_tokens = running_prefill_tokens = waiting_remote_kv_requests = 0
            waiting_remote_kv_tokens, waiting_reload_ms = 0, 0.0
            for request in requests:
                rid, prompt, computed = (
                    request["request_id"],
                    request["prompt_tokens"],
                    request["computed_tokens"],
                )
                waiting_remote = request.get("waiting_remote_kv", False)
                remote_tokens = request.get("remote_kv_tokens", 0)
                if waiting_remote and (
                    type(remote_tokens) is not int
                    or remote_tokens <= 0
                    or type(request.get("local_kv_tokens")) is not int
                    or request["local_kv_tokens"] < 0
                    or request["local_kv_tokens"] + remote_tokens != computed
                    or request.get("preemptions", 0) != 0
                    or request["running"]
                ):
                    raise ValueError("remote_split_unavailable")
                if (
                    not request.get("supported_text", True)
                    or not isinstance(rid, str)
                    or rid in all_ids
                    or type(prompt) is not int
                    or prompt <= 0
                    or type(computed) is not int
                    or not 0 <= computed <= prompt
                    or request["remaining_prefill_tokens"] != prompt - computed
                    or type(request["running"]) is not bool
                    or type(waiting_remote) is not bool
                    or type(remote_tokens) is not int
                    or (not waiting_remote and remote_tokens != 0)
                ):
                    raise ValueError("progress_invalid")
                ids.add(rid)
                all_ids[rid] = rank
                work += cfg.beta_ms_per_token[rank] * (prompt - computed)
                if waiting_remote:
                    waiting_remote_kv_requests += 1
                    waiting_remote_kv_tokens += remote_tokens
                    # Apply the fixed SSD cost per transfer, not once per rank.
                    waiting_reload_ms += external_reload_ms(cfg, remote_tokens)
                if request["running"]:
                    running_prefill_tokens += prompt - computed
                else:
                    waiting_prefill_tokens += prompt - computed
                decodes += computed == prompt and request["running"]
                lengths.append(prompt)
            rows.append(
                dict(
                    prefill_work_ms=work + waiting_reload_ms,
                    waiting_prefill_tokens=waiting_prefill_tokens,
                    running_prefill_tokens=running_prefill_tokens,
                    waiting_remote_kv_requests=waiting_remote_kv_requests,
                    waiting_remote_kv_tokens=waiting_remote_kv_tokens,
                    waiting_reload_ms=waiting_reload_ms,
                    decode_count=decodes,
                    engine_requests=len(ids),
                    request_ids=ids,
                    retired=set(snapshot.get("retired_request_ids", ())),
                    prompt_lengths=lengths,
                    unacknowledged_prefill_ms=0.0,
                    unacknowledged_requests=0,
                    revision=snapshot["revision"],
                    layout_sha256=snapshot["layout_sha256"],
                )
            )
        for rid, entry in entries.items():
            rank = entry["rank"]
            if type(rank) is not int or not 0 <= rank < cfg.workers:
                raise ValueError("progress_rank")
            if rid in all_ids:
                if all_ids[rid] != rank:
                    raise ValueError("progress_rank")
                continue
            if rid in rows[rank]["retired"]:
                continue
            row = rows[rank]
            row["unacknowledged_requests"] += 1
            if entry["phase"] == "prefill":
                work = entry["prefill_work_ms"]
                row["prefill_work_ms"] += work
                row["unacknowledged_prefill_ms"] += work
            else:
                row["decode_count"] += 1
            row["prompt_lengths"].append(entry["prompt_tokens"])
        for rank, row in enumerate(rows):
            row["unknown_inflight"] = max(
                0, native_inflight[rank] - row["engine_requests"] - row["unacknowledged_requests"]
            )
            row.pop("request_ids")
            row.pop("retired")
        if len({row["layout_sha256"] for row in rows}) != 1:
            raise ValueError("progress_layout")
        if any(not math.isfinite(row["prefill_work_ms"]) or row["prefill_work_ms"] < 0 for row in rows):
            raise ValueError("progress_invalid_work")
        medium = None
        if cfg.engine_state_offload or cfg.ssd_enabled:
            medium = "unknown"
        elif cfg.cpu_enabled:
            medium = "dram"
        return dict(
            available=True,
            reload_accounting=RELOAD_ACCOUNTING,
            external_medium=medium,
            per_rank=rows,
            total_inflight=sum(r["engine_requests"] + r["unacknowledged_requests"] for r in rows),
            scope="Engine remaining prefill plus unacknowledged API work, counted once; not NPU time",
        )
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return dict(available=False, reason="engine_load_" + str(exc))


def scope_reason(cfg, features, prompt_tokens, output_tokens):
    if not features or not features.get("available"):
        return (features or {}).get("reason", "engine_load_progress_unavailable")
    model = cfg.hbm_load_model
    if model is None:
        return "engine_load_uncalibrated"
    if output_tokens != model["output_tokens"]:
        return "engine_load_output"
    if not model["min_prompt_tokens"] <= prompt_tokens <= model["max_prompt_tokens"]:
        return "engine_load_context"
    if features["total_inflight"] > model["max_total_inflight"]:
        return "engine_load_total_capacity"
    for rank, row in enumerate(features["per_rank"]):
        if row["layout_sha256"] != model["engine_contract_sha256"]:
            return "engine_load_layout"
        if row["unknown_inflight"]:
            return "engine_load_unknown_inflight"
        if any(
            not model["min_prompt_tokens"] <= n <= model["max_prompt_tokens"] for n in row["prompt_lengths"]
        ):
            return "engine_load_pending_context"
        if (
            row["prefill_work_ms"] > model["max_prefill_work_ms"][rank] + 1e-6
            or row["decode_count"] > model["max_decode_count"][rank]
        ):
            return "engine_load_capacity"
    return None


def queues(model, features):
    return [
        model["prefill_scale"][rank] * row["prefill_work_ms"]
        + model["decode_ms_per_request"][rank] * row["decode_count"]
        for rank, row in enumerate(features["per_rank"])
    ]
