"""Fit three nonnegative, interpretable host-cost coefficients; independent epochs only."""

import hashlib
import math
from collections import Counter, defaultdict

from .config import strict_json
from .engine_load import RELOAD_ACCOUNTING, external_reload_ms, scope_reason
from .engine_state import contract_digest
from .journal_fit import error_summary, fit_rank, vector


def _validate_accounting(cfg, features):
    if (cfg.cpu_enabled or cfg.ssd_enabled) and features.get("reload_accounting") != RELOAD_ACCOUNTING:
        raise ValueError("cost source reload accounting differs; collect new observe epochs")


def read_trial(entry, cfg, base):
    raw = (base / entry["journal"]).read_bytes()
    status_raw = (base / entry["status"]).read_bytes()
    rows = [strict_json(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    status = strict_json(status_raw.decode("utf-8"))
    starts = [row for row in rows if row.get("type") == "start"]
    if len(starts) != 1 or any(row.get("pid") != starts[0]["pid"] for row in rows):
        raise ValueError("cost input mixes API epochs")
    start = starts[0]
    if (
        status.get("pid") != start["pid"]
        or abs(status["started_at"] - start["time"]) > 1
        or start.get("config_sha256") != cfg.fingerprint()
        or status.get("config_sha256") != cfg.fingerprint()
        or status.get("hbm_load_mode") != "observe"
        or status.get("last_error") is not None
    ):
        raise ValueError("cost input identity, observation mode or health differs")
    if any(status.get(key) != 0 for key in ("pending_tracking", "reservation_count", "journal_queued")):
        raise ValueError("cost input not settled")
    if any(
        status["counters"].get(key, 0)
        for key in (
            "journal_dropped",
            "observer_errors",
            "actual_rank_mismatch",
            "send_failed",
            "tracking_expired",
            "abort_requests",
        )
    ):
        raise ValueError("cost input has incomplete/failed requests")
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.get("type") in ("dispatch", "first_token", "finish"):
            grouped[row["request_id"]][row["type"]].append(row)
    if (
        not grouped
        or status["counters"].get("dispatches") != len(grouped)
        or status["counters"].get("finished") != len(grouped)
    ):
        raise ValueError("cost lifecycle counts differ")
    samples, excluded = [], Counter()
    preempted = {row["request_id"] for row in rows if row.get("type") == "engine_preemption"}
    for events in grouped.values():
        if any(len(events[k]) != 1 for k in ("dispatch", "first_token", "finish")):
            raise ValueError("duplicate or missing cost lifecycle")
        dispatch, first, finish = (events[k][0] for k in ("dispatch", "first_token", "finish"))
        rank, length, cached = (
            dispatch["dispatch_rank"],
            dispatch["prompt_tokens"],
            finish.get("actual_cached_tokens"),
        )
        requested_output = dispatch.get("requested_output_tokens")
        generated_output = finish.get("generated_tokens")
        if (
            type(rank) is not int
            or not 0 <= rank < cfg.workers
            or first.get("engine_index") != rank
            or finish.get("engine_index") != rank
            or finish.get("abort_requested")
            or finish.get("engine_error")
            or type(requested_output) is not int
            or requested_output <= 0
            or generated_output != requested_output
        ):
            raise ValueError("cost source rank/output/feedback differs")
        if type(cached) is not int or type(length) is not int or not 0 <= cached <= length:
            raise ValueError("cost source lacks real cache feedback")
        reload_ms = 0.0
        if cfg.cpu_enabled or cfg.ssd_enabled:
            external = finish.get("actual_external_cached_tokens")
            local = finish.get("actual_local_cached_tokens")
            if (
                type(external) is not int
                or type(local) is not int
                or external < 0
                or local < 0
                or local + external != cached
            ):
                raise ValueError("external-tier cost source lacks real external cache feedback")
            reload_ms = external_reload_ms(cfg, external)
        if not dispatch["monotonic_ns"] <= first["monotonic_ns"] <= finish["monotonic_ns"]:
            raise ValueError("invalid cost source clock")
        if dispatch["request_id"] in preempted:
            excluded["engine_preempted"] += 1
            continue
        features = dispatch.get("engine_load_features")
        if dispatch.get("bypass") or not features or not features.get("available"):
            excluded["unavailable_or_bypass"] += 1
            continue
        _validate_accounting(cfg, features)
        if any(row["unknown_inflight"] for row in features["per_rank"]):
            excluded["unknown_inflight"] += 1
            continue
        if any(row["layout_sha256"] != contract_digest(cfg.engine_contract) for row in features["per_rank"]):
            raise ValueError("source actual layout differs")
        if len(features["per_rank"]) != cfg.workers or any(
            type(row["prefill_work_ms"]) not in (int, float)
            or row["prefill_work_ms"] < 0
            or not math.isfinite(row["prefill_work_ms"])
            or type(row["decode_count"]) is not int
            or row["decode_count"] < 0
            for row in features["per_rank"]
        ):
            raise ValueError("invalid source cost features")
        residual = cfg.beta_ms_per_token[rank] * (length - cached) + reload_ms
        observation = {}
        if cfg.affinity_ttft_priority:
            # Compare the two queues using identical *dispatch* evidence. A
            # realized external hit cannot identify its medium, and using it
            # as the residual leaks post-dispatch information into validation.
            forecast = dispatch.get("engine_load_forecast")
            if not forecast or forecast.get("available") is not True:
                excluded["shadow_unavailable"] += 1
                continue
            if forecast.get("mode") != "observe" or forecast.get("calibrated") is not False:
                raise ValueError("need uncalibrated admission observations")
            residual = vector(forecast, "request_ms", cfg.workers)[rank]
            old = vector(forecast, "legacy_first_token_estimates_ms", cfg.workers)[rank]
            queue = vector(dispatch["decision"], "queue_ms", cfg.workers)[rank]
            if not math.isclose(old, queue + residual, abs_tol=1e-6):
                raise ValueError("shadow legacy estimate differs from dispatch")
            observation = dict(
                legacy_ms=old,
                decode_elapsed_ms=(finish["monotonic_ns"] - first["monotonic_ns"]) / 1e6,
            )
        samples.append(
            dict(
                rank=rank,
                prompt_tokens=length,
                output_tokens=requested_output,
                features=features,
                work=[r["prefill_work_ms"] for r in features["per_rank"]],
                decode=[r["decode_count"] for r in features["per_rank"]],
                y=(first["monotonic_ns"] - dispatch["monotonic_ns"]) / 1e6,
                residual_ms=residual,
                **observation,
            )
        )
    return dict(
        epoch=[start["pid"], start["time"]],
        samples=samples,
        total=len(grouped),
        excluded=dict(excluded),
        journal_sha256=hashlib.sha256(raw).hexdigest(),
        status_sha256=hashlib.sha256(status_raw).hexdigest(),
    )


def fit(train, validation, cfg, *, min_train=24, min_validation=12):
    if not train or not validation:
        raise ValueError("need fit and independent validation epochs")
    epochs = [tuple(item["epoch"]) for item in (*train, *validation)]
    if len(set(epochs)) != len(epochs):
        raise ValueError("fit/validation epochs overlap or repeat")
    # Also guard callers supplying pre-parsed samples directly.
    for trial in (*train, *validation):
        for row in trial["samples"]:
            _validate_accounting(cfg, row["features"])
    samples = [row for trial in train for row in trial["samples"]]
    if not samples:
        raise ValueError("no usable completed-progress observations")
    output_lengths = {row.get("output_tokens", 512) for row in samples}
    if len(output_lengths) != 1:
        raise ValueError("fit observations must share one consistent output_tokens length")
    output_tokens = next(iter(output_lengths))
    model = dict(
        schema="engine-load-v1",
        **({"shadow_only": True} if cfg.affinity_ttft_priority else {}),
        reload_accounting=RELOAD_ACCOUNTING,
        namespace=cfg.namespace,
        served_model=cfg.served_model,
        workers=cfg.workers,
        beta_ms_per_token=cfg.beta_ms_per_token[:],
        **({"gamma_ms_per_token": cfg.gamma_ms_per_token} if cfg.cpu_enabled else {}),
        **(
            {
                "gamma_ssd_ms_per_token": cfg.gamma_ssd_ms_per_token,
                "ssd_fixed_overhead_ms": cfg.ssd_fixed_overhead_ms,
            }
            if cfg.ssd_enabled
            else {}
        ),
        engine_contract_sha256=contract_digest(cfg.engine_contract),
        output_tokens=output_tokens,
        min_prompt_tokens=min(r["prompt_tokens"] for r in samples),
        max_prompt_tokens=max(r["prompt_tokens"] for r in samples),
        max_total_inflight=max(1, max(r["features"]["total_inflight"] for r in samples)),
        max_prefill_work_ms=[max(r["work"][rank] for r in samples) for rank in range(cfg.workers)],
        max_decode_count=[max(r["decode"][rank] for r in samples) for rank in range(cfg.workers)],
        service_ms=[],
        prefill_scale=[],
        decode_ms_per_request=[],
        accepted=False,
    )
    baseline = []
    for rank in range(cfg.workers):
        subset = [row for row in samples if row["rank"] == rank]
        if len(subset) < min_train:
            raise ValueError("insufficient per-rank fit observations")
        coefficients = fit_rank(subset)
        model["service_ms"].append(coefficients[0])
        model["prefill_scale"].append(coefficients[1] / 1000)
        model["decode_ms_per_request"].append(coefficients[2])
        baseline.append(max(0, math.fsum(r["y"] - r["residual_ms"] for r in subset) / len(subset)))
    import copy

    candidate = copy.deepcopy(cfg)
    candidate.hbm_load_model = model
    errors, reference, per_rank, excluded = [], [], [], Counter()
    legacy_errors = []
    val_samples = [row for trial in validation for row in trial["samples"]]
    for rank in range(cfg.workers):
        current, constant = [], []
        observed = []
        for row in val_samples:
            if row["rank"] != rank:
                continue
            reason = scope_reason(
                candidate, row["features"], row["prompt_tokens"], row.get("output_tokens", output_tokens)
            )
            if reason:
                excluded[reason] += 1
                continue
            estimate = (
                model["service_ms"][rank]
                + model["prefill_scale"][rank] * row["work"][rank]
                + model["decode_ms_per_request"][rank] * row["decode"][rank]
                + row["residual_ms"]
            )
            current.append(abs(estimate - row["y"]))
            constant.append(abs(baseline[rank] + row["residual_ms"] - row["y"]))
            if cfg.affinity_ttft_priority:
                observed.append(row)
        if len(current) < min_validation:
            raise ValueError("insufficient in-scope independent validation observations")
        a, b = error_summary(current), error_summary(constant)
        per_rank.append(
            dict(
                rank=rank,
                samples=len(current),
                candidate=a,
                constant=b,
                accepted=a["mae_ms"] <= b["mae_ms"] * 1.1 + 5,
            )
        )
        if observed:
            legacy = [abs(row["legacy_ms"] - row["y"]) for row in observed]
            legacy_errors.extend(legacy)
            rank_report = per_rank[-1]
            rank_report["legacy"] = error_summary(legacy)
            rank_report["accepted"] &= a["mae_ms"] <= rank_report["legacy"]["mae_ms"] * 1.1 + 5
            rank_report["mean_decode_occupancy"] = math.fsum(r["decode"][rank] for r in observed) / len(
                observed
            )
            rank_report["mean_first_to_finish_ms"] = math.fsum(
                r["decode_elapsed_ms"] for r in observed
            ) / len(observed)
            rank_report["waiting_remote_at_arrival"] = sum(
                r["features"]["per_rank"][rank]["waiting_remote_kv_requests"] > 0 for r in observed
            )
        errors.extend(current)
        reference.extend(constant)
    total = sum(t["total"] for t in validation)
    coverage = len(errors) / total
    a, b = error_summary(errors), error_summary(reference)
    accepted = (
        coverage >= 0.8
        and b["mae_ms"] > 1e-9
        and all(r["accepted"] for r in per_rank)
        and a["mae_ms"] <= b["mae_ms"] * 0.9
    )
    comparison = {}
    if legacy_errors:
        legacy = error_summary(legacy_errors)
        accepted &= legacy["mae_ms"] > 1e-9 and a["mae_ms"] <= legacy["mae_ms"] * 0.9
        comparison = dict(legacy=legacy, shadow_only=True, residual_source="dispatch_quote")
    model["accepted"] = accepted
    return model, dict(
        accepted=accepted,
        coverage=coverage,
        candidate=a,
        constant=b,
        **comparison,
        per_rank=per_rank,
        excluded=dict(excluded),
        scope="Independent prediction validation on executed ranks only; "
        "does not establish counterfactual rank latency or AISBench net benefit",
    )


def fit_manifest(manifest, cfg, base):
    if (
        manifest.get("schema") != "hbm-cost-inputs-v1"
        or cfg.hbm_load_mode != "observe"
        or cfg.hbm_load_model is not None
        or cfg.engine_contract is None
    ):
        raise ValueError("fit needs an unfitted observation configuration and actual engine layout")
    train = [read_trial(entry, cfg, base) for entry in manifest["fit"]]
    validation = [read_trial(entry, cfg, base) for entry in manifest["validation"]]
    model, result = fit(train, validation, cfg)
    return model, dict(
        validation=result,
        inputs=[{k: v for k, v in item.items() if k != "samples"} for item in (*train, *validation)],
    )
