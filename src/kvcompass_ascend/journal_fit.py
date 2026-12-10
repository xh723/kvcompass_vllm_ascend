"""Optional offline performance-coefficient fit; no model weights or inference requests."""

import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def vector(snapshot, name, workers, *, integral=False):
    values = snapshot.get(name)
    require(isinstance(values, list) and len(values) == workers, f"missing per-rank {name}")
    require(all(finite(v) and (not integral or type(v) is int) for v in values), f"invalid {name}")
    return values


def read_trial(entry, cfg, base):
    raw = (base / entry["journal"]).read_bytes()
    status_raw = (base / entry["status"]).read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    status = json.loads(status_raw)
    starts = [r for r in rows if r.get("type") == "start"]
    require(len(starts) == 1, "journal must contain exactly one runtime start")
    start = starts[0]
    require(type(start.get("pid")) is int and start["pid"] > 0, "invalid API process ID")
    require(all(r.get("pid") == start["pid"] for r in rows), "journal mixes API processes")
    require(
        status.get("pid") == start["pid"] and abs(status["started_at"] - start["time"]) < 1,
        "status and lazy runtime epoch differ",
    )
    require(
        start.get("config_sha256") == status.get("config_sha256") == cfg.fingerprint(),
        "journal/status/control config fingerprints differ",
    )
    require(
        status.get("mode") == "active"
        and status.get("load_model") == "legacy"
        and status.get("index_backend") == "exact-reference"
        and status.get("affinity_admission", {}).get("enabled") is False,
        "fit uses legacy exact V1 control journals with admission off",
    )
    require(status.get("last_error") is None, "observer error in source trial")
    for key in (
        "pending_tracking",
        "reservation_count",
        "shadow_reservations",
        "journal_queued",
        "native_pending_last_observed",
    ):
        require(status.get(key) == 0, f"source trial not settled: {key}")
    require(status.get("phase_reservations", {}).get("count") == 0, "source phases not settled")
    require(
        all(
            v == 0 for v in vector(status, "native_engine_inflight_last_observed", cfg.workers, integral=True)
        ),
        "native inflight not settled",
    )
    counters = status["counters"]
    for key in (
        "observer_errors",
        "journal_dropped",
        "actual_rank_mismatch",
        "tracking_expired",
        "tracking_overflow_or_duplicate",
        "send_failed",
        "abort_requests",
    ):
        require(counters.get(key, 0) == 0, f"source trial has {key}")
    joined = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.get("type") in ("dispatch", "first_token", "finish"):
            require(isinstance(row.get("request_id"), str) and row["request_id"], "missing request ID")
            joined[row["request_id"]][row["type"]].append(row)
    require(
        joined
        and counters.get("dispatches")
        == counters.get("finished")
        == counters.get("first_tokens")
        == len(joined),
        "source lifecycle counts disagree",
    )
    samples, excluded = [], Counter()
    for events in joined.values():
        require(
            all(len(events[k]) == 1 for k in ("dispatch", "first_token", "finish")),
            "missing or duplicate source lifecycle",
        )
        dispatch, first, finish = (events[k][0] for k in ("dispatch", "first_token", "finish"))
        rank = dispatch["dispatch_rank"]
        require(
            type(rank) is int
            and 0 <= rank < cfg.workers
            and first.get("engine_index") == finish.get("engine_index") == rank,
            "source rank mismatch",
        )
        require(not finish.get("abort_requested") and not finish.get("engine_error"), "failed source request")
        require(
            dispatch.get("requested_output_tokens") == finish.get("generated_tokens") == 512,
            "fit needs measured 512-token output (0.8+ telemetry)",
        )
        times = [r.get("monotonic_ns") for r in (dispatch, first, finish)]
        require(
            all(type(t) is int and t >= 0 for t in times) and times == sorted(times), "invalid source clock"
        )
        decision = dispatch.get("decision")
        if (
            dispatch.get("routing_mode") != "active"
            or dispatch.get("fallback_reason")
            or dispatch.get("bypass")
        ):
            excluded[dispatch.get("fallback_reason") or dispatch.get("bypass") or "native"] += 1
            continue
        require(decision and decision.get("rank") == rank, "active candidate differs from dispatch")
        snap = dispatch["load_snapshot"]
        require(
            snap.get("metrics_fresh") is True and snap.get("load_model") == "legacy",
            "invalid source telemetry",
        )
        pre = vector(snap, "prefill_counts", cfg.workers, integral=True)
        dec = vector(snap, "decode_counts", cfg.workers, integral=True)
        native = vector(snap, "native_inflight", cfg.workers, integral=True)
        running = vector(snap, "metrics_running", cfg.workers)
        waiting = vector(snap, "metrics_waiting", cfg.workers)
        if "prefill_work_ms" in snap:
            work = vector(snap, "prefill_work_ms", cfg.workers)
        else:
            # In 0.8 legacy: cost = raw residual prefill work + one decode occupancy unit.
            cost = vector(snap, "cost_ms", cfg.workers)
            work = [cost[r] - dec[r] * max(1.0, cfg.running_ms_per_request) for r in range(cfg.workers)]
            require(all(w >= -1e-6 for w in work), "cannot reconstruct legacy prefill work")
            work = [max(0, w) for w in work]
        occupancy = [
            dec[r] + max(0, max(native[r], math.ceil(running[r] + waiting[r])) - pre[r] - dec[r])
            for r in range(cfg.workers)
        ]
        matches = vector(decision, "matches", cfg.workers, integral=True)
        beliefs = vector(decision, "effective_belief", cfg.workers)
        queue = vector(decision, "queue_ms", cfg.workers)
        length = dispatch.get("prompt_tokens")
        require(
            type(length) is int
            and length > 0
            and all(m < length for m in matches)
            and all(b <= 1 for b in beliefs),
            "invalid source prompt/reuse",
        )
        own = cfg.beta_ms_per_token[rank] * (length - beliefs[rank] * matches[rank])
        samples.append(
            dict(
                rank=rank,
                context=length,
                work=work,
                decode=occupancy,
                total=sum(native),
                residual_ms=own,
                y=(times[1] - times[0]) / 1e6,
                baseline_ms=own + queue[rank],
            )
        )
    require(len(samples) >= 0.8 * len(joined), "too few active control samples; retain all excluded counts")
    info = dict(
        label=entry.get("label", Path(entry["journal"]).stem),
        pid=start["pid"],
        runtime_started_at=start["time"],
        journal_sha256=hashlib.sha256(raw).hexdigest(),
        status_sha256=hashlib.sha256(status_raw).hexdigest(),
        requests=len(joined),
        samples=len(samples),
        excluded=dict(excluded),
    )
    if entry.get("dataset"):
        path = base / entry["dataset"]
        info["dataset_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return samples, info


def solve(matrix, target):
    size = len(target)
    rows = [list(row) + [y] for row, y in zip(matrix, target)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) < 1e-10:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        rows[col] = [v / scale for v in rows[col]]
        for r in range(size):
            if r != col:
                factor = rows[r][col]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[col])]
    return [row[-1] for row in rows]


def features(row):
    return [1.0, row["work"][row["rank"]] / 1000, row["decode"][row["rank"]]]


def fit_rank(samples):
    """Enumerate the eight active sets of a three-variable nonnegative least-squares fit."""
    x = [features(r) for r in samples]
    y = [r["y"] - r["residual_ms"] for r in samples]
    best, best_loss = [0.0] * 3, sum(v * v for v in y)
    for size in range(1, 4):
        for active in itertools.combinations(range(3), size):
            matrix = [[sum(row[a] * row[b] for row in x) for b in active] for a in active]
            target = [sum(row[a] * v for row, v in zip(x, y)) for a in active]
            values = solve(matrix, target)
            if values is None or any(not math.isfinite(v) or v < -1e-8 for v in values):
                continue
            coef = [0.0] * 3
            for index, value in zip(active, values):
                coef[index] = max(0.0, value)
            loss = sum((sum(a * b for a, b in zip(coef, row)) - v) ** 2 for row, v in zip(x, y))
            if loss < best_loss:
                best, best_loss = coef, loss
    return best


def error_summary(errors):
    errors = sorted(errors)
    index = (len(errors) - 1) * 0.95
    lo, hi = math.floor(index), math.ceil(index)
    return dict(
        mae_ms=sum(errors) / len(errors),
        p95_abs_error_ms=errors[lo] + (errors[hi] - errors[lo]) * (index - lo),
    )


def fit_model(train, validation, cfg, *, min_train=24, min_validation=12):
    model = dict(
        schema="phase-load-v2",
        namespace=cfg.namespace,
        served_model=cfg.served_model,
        workers=cfg.workers,
        beta_ms_per_token=cfg.beta_ms_per_token[:],
        source_sha256="0" * 64,
        min_prompt_tokens=min(r["context"] for r in train),
        max_prompt_tokens=max(r["context"] for r in train),
        output_tokens=512,
        max_total_inflight=max(r["total"] for r in train),
        max_prefill_work_ms=[max(r["work"][k] for r in train) for k in range(cfg.workers)],
        max_decode_count=[max(r["decode"][k] for r in train) for k in range(cfg.workers)],
        service_ms=[],
        prefill_scale=[],
        decode_ms_per_request=[],
    )
    baseline_errors, fitted_errors, per_rank, outside = [], [], [], Counter()
    for r in validation:
        if not model["min_prompt_tokens"] <= r["context"] <= model["max_prompt_tokens"]:
            outside["context"] += 1
        if r["total"] > model["max_total_inflight"]:
            outside["total_inflight"] += 1
        if any(r["work"][k] > model["max_prefill_work_ms"][k] + 1e-6 for k in range(cfg.workers)):
            outside["prefill_work"] += 1
        if any(r["decode"][k] > model["max_decode_count"][k] for k in range(cfg.workers)):
            outside["decode_count"] += 1
    for rank in range(cfg.workers):
        training = [r for r in train if r["rank"] == rank]
        held = [r for r in validation if r["rank"] == rank]
        require(
            len(training) >= min_train and len(held) >= min_validation,
            "insufficient per-rank train/independent-validation samples",
        )
        coef = fit_rank(training)
        model["service_ms"].append(coef[0])
        model["prefill_scale"].append(coef[1] / 1000)
        model["decode_ms_per_request"].append(coef[2])
        before = [abs(r["baseline_ms"] - r["y"]) for r in held]
        after = [abs(r["residual_ms"] + sum(a * b for a, b in zip(coef, features(r))) - r["y"]) for r in held]
        a, b = error_summary(before), error_summary(after)
        passed = all(b[name] <= a[name] * 1.1 + 5 for name in a)
        per_rank.append(
            dict(rank=rank, train=len(training), validation=len(held), baseline=a, fitted=b, passed=passed)
        )
        baseline_errors += before
        fitted_errors += after
    before, after = error_summary(baseline_errors), error_summary(fitted_errors)
    improvement = 1 - after["mae_ms"] / before["mae_ms"] if before["mae_ms"] > 1e-9 else 0
    accepted = not outside and improvement >= 0.1 and all(r["passed"] for r in per_rank)
    return model, dict(
        accepted=accepted,
        relative_mae_improvement=improvement,
        baseline=before,
        fitted=after,
        per_rank=per_rank,
        out_of_scope=dict(outside),
        scope=(
            "Independent-epoch API dispatch-to-first-token prediction; "
            "not GPU time or proof of routing/TPOT benefit"
        ),
    )


def fit_manifest(manifest, cfg, base, *, progress=None):
    require(
        cfg.load_model == "legacy"
        and cfg.index_backend == "exact"
        and cfg.policy == "kvcompass"
        and cfg.affinity_enabled
        and not cfg.affinity_admission_enabled
        and not cfg.cpu_enabled
        and not cfg.ssd_enabled
        and not cfg.migration_enabled,
        "need the matching V1 legacy exact control config",
    )
    require(manifest.get("schema") == "aisbench-journal-fit-v1", "unsupported fit manifest")
    data, info = {}, {}
    seen_pids, seen_hashes = set(), set()
    for role in ("train", "validation"):
        require(manifest.get(role), f"missing {role} trials")
        data[role], info[role] = [], []
        for entry in manifest[role]:
            try:
                samples, source = read_trial(entry, cfg, base)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                raise ValueError(f"{role} {entry.get('label', entry.get('journal'))}: {exc}") from exc
            require(
                source["pid"] not in seen_pids and source["journal_sha256"] not in seen_hashes,
                "training and validation need distinct API processes and journals; "
                "copied trials are not independent",
            )
            seen_pids.add(source["pid"])
            seen_hashes.add(source["journal_sha256"])
            data[role] += samples
            info[role].append(source)
    if progress is not None:
        progress["inputs"] = info
    model, validation = fit_model(data["train"], data["validation"], cfg)
    return model, dict(inputs=info, validation=validation)
