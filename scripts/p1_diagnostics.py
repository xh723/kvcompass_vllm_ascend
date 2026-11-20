"""Evidence checks for a historical A3 diagnostic; no A0 net-benefit inference."""

import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from analyze_router_log import analyze_inprocess, benchmark_discovery_delta, distribution
from benchmark import percentile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def warm_layout(warm):
    return [(f["family_order"], f["rank"], f["tokens"]) for f in warm["families"]]


def backend_identity(pid, proc_root="/proc"):
    root = Path(proc_root)
    fields = (root / str(pid) / "stat").read_text().rpartition(")")[2].split()
    start_ticks = int(fields[19])  # /proc field 22; fields begins at state (field 3).
    boot_s = next(
        int(line.split()[1]) for line in (root / "stat").read_text().splitlines() if line.startswith("btime ")
    )
    ticks_per_s = os.sysconf("SC_CLK_TCK")
    return {
        "pid": pid,
        "process_start_ticks": start_ticks,
        "boot_epoch_s": boot_s,
        "clock_ticks_per_s": ticks_per_s,
        "epoch": f"{pid}:{boot_s + start_ticks / ticks_per_s:.3f}",
        "scope": "Observed API process identity, not independent proof of a full EngineCore restart",
    }


def cold_warmup(warm, digest):
    return (
        warm.get("passed") is True
        and warm.get("require_cold") is True
        and warm.get("workload_sha256") == digest
        and bool(warm.get("families"))
        and all(f.get("cached_tokens") == 0 for f in warm["families"])
    )


def reference_trial(path, digest, seed, rate):
    manifest_path = Path(path)
    manifest = load_json(path)
    expected = hashlib.sha256(json.dumps(manifest["conditions"], sort_keys=True).encode()).hexdigest()
    candidates = []
    for entry in manifest["trials"]:
        if entry["arm"] != "A3":
            continue
        summary = load_json(manifest_path.parent / entry["summary"])
        if (summary.get("workload_sha256"), summary.get("seed"), summary.get("requested_rate")) == (
            digest,
            seed,
            rate,
        ):
            warmup = load_json(manifest_path.parent / entry["warmup"])
            candidates.append((entry, summary, warmup))
    require(
        len(candidates) == 1, "need exactly one A3 reference with identical trace/seed/rate in the manifest"
    )
    entry, summary, warmup = candidates[0]
    require(entry.get("conditions_sha256") == expected, "reference conditions digest mismatch")
    require(
        entry.get("reset_method") == "backend_restart" and entry.get("backend_epoch"),
        "reference restart epoch missing",
    )
    require(
        summary.get("schema_version", 0) >= 3 and summary["label"].startswith("A3:"),
        "need schema>=3 A3 reference",
    )
    require(
        summary.get("failures") == 0 and summary["successful"] == summary["requests"],
        "reference is not a clean complete trial",
    )
    require(cold_warmup(warmup, digest), "reference needs successful cold warmup for the same trace")
    require(
        summary["router_status_before"].get("pid") == summary["router_status_after"].get("pid")
        and entry["backend_epoch"].split(":", 1)[0] == str(summary["router_status_after"].get("pid")),
        "reference restart epoch does not match its API PID",
    )
    correlation = summary.get("journal_correlation") or {}
    require(
        all(correlation.get(k) == 1 for k in ("dispatch_coverage", "finish_coverage"))
        and not any(correlation.get(k, 0) for k in ("duplicates", "rank_mismatches")),
        "reference needs complete dispatch/finish evidence",
    )
    for status in (summary["router_status_before"], summary["router_status_after"]):
        require(
            (status.get("mode"), status.get("index_backend"), status.get("policy"))
            == ("active", "exact-reference", "kvcompass"),
            "reference must be exact active kvcompass",
        )
    require(
        bool(summary["router_status_before"].get("config_sha256"))
        and summary["router_status_before"].get("config_sha256")
        == summary["router_status_after"].get("config_sha256"),
        "reference config changed during trial",
    )
    slo = summary.get("slo") or {}
    require(
        all(
            isinstance(slo.get(k), (int, float)) and math.isfinite(slo[k]) and slo[k] > 0
            for k in ("ttft_ms", "e2e_ms")
        ),
        "reference must contain the predeclared SLO thresholds",
    )
    return manifest["conditions"], entry, summary, warmup


def request_rows(rows, records, pid):
    ids = {r["client_request_id"] for r in records}
    pattern = re.compile(r"[0-9a-f]{32}")
    return [
        r
        for r in rows
        if r.get("pid") == pid
        and ids.intersection(
            pattern.findall(str(r.get("request_id"))) + pattern.findall(str(r.get("external_request_id")))
        )
    ]


def forecast_profile(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.get("request_id"):
            grouped[(row.get("pid"), row["request_id"])][row["type"]].append(row)
    observations, unusable = [], 0
    for kinds in grouped.values():
        dispatches = kinds.get("dispatch", [])
        if len(dispatches) != 1 or dispatches[0].get("routing_mode") != "active":
            continue
        if any(len(kinds.get(k, [])) != 1 for k in ("reserve", "first_token", "finish")):
            unusable += 1
            continue
        dispatch, reserve, first, finish = (
            kinds[k][0] for k in ("dispatch", "reserve", "first_token", "finish")
        )
        if finish.get("abort_requested") or finish.get("engine_error"):
            unusable += 1
            continue
        rank = dispatch["dispatch_rank"]
        observed = (first["time"] - dispatch["time"]) * 1000
        predicted = dispatch["decision"]["queue_ms"][rank] + reserve["prefill_ms"]
        if not all(math.isfinite(v) and v >= 0 for v in (observed, predicted)):
            unusable += 1
            continue
        observations.append(
            {
                "rank": rank,
                "observed_ms": observed,
                "predicted_ms": predicted,
                "error_ms": observed - predicted,
            }
        )
    return {
        "samples": len(observations),
        "unusable_active_samples": unusable,
        "observed_dispatch_to_first_ms": distribution([o["observed_ms"] for o in observations]),
        "predicted_queue_plus_prefill_ms": distribution([o["predicted_ms"] for o in observations]),
        "observed_minus_predicted_ms": distribution([o["error_ms"] for o in observations]),
        "per_rank_error_ms": {
            str(r): distribution([o["error_ms"] for o in observations if o["rank"] == r])
            for r in sorted({o["rank"] for o in observations})
        },
        "scope": (
            "API journal wall-clock dispatch to first EngineCore token, including transport, scheduling "
            "and prefill; not pure queue or kernel time. Prediction excludes lambda (a price, not latency). "
            "Negative/nonfinite wall-clock spans are excluded and counted; no automatic coefficient update."
        ),
    }


def windows(records, width=120):
    groups = defaultdict(list)
    for record in records:
        offset = record.get("planned_offset_s")
        if offset is not None:
            groups[int(offset // width)].append(record)
    output = []
    for index, subset in sorted(groups.items()):
        good = [r for r in subset if not r["failed"]]
        active = [r for r in good if r.get("routing_mode") == "active"]
        zero = [r for r in active if r.get("cache_matches_per_rank") and not any(r["cache_matches_per_rank"])]
        output.append(
            {
                "arrival_start_s": index * width,
                "requests": len(subset),
                "failures": len(subset) - len(good),
                "ttft_p50_ms": percentile([r["ttft_ms"] for r in good], 0.5),
                "ttft_p99_ms": percentile([r["ttft_ms"] for r in good], 0.99),
                "no_visible_reuse": len(zero),
                "no_visible_reuse_with_actual_hit": sum(
                    (r.get("engine_cached_tokens") or 0) > 0 for r in zero
                ),
                "rank_counts": dict(Counter(str(r.get("dp_rank")) for r in good)),
            }
        )
    return output


def diagnose(reference, old_warm, current, new_warm, records, journal, epoch):
    pid = current["router_status_before"]["pid"]
    rows = request_rows(journal, records, pid)
    rows += [
        r
        for r in journal
        if r.get("pid") == pid
        and r.get("type") == "discovery_invalidation"
        and current["started_at_unix"] <= r.get("time", 0) <= current["finished_at_unix"]
    ]
    profile = analyze_inprocess(rows)
    delta = benchmark_discovery_delta(current)
    before, after = current["router_status_before"], current["router_status_after"]
    bad_clear_reasons = (
        "metadata_ttl_clear",
        "metadata_capacity_clear",
        "subscriber_error",
        "unrecoverable_gap",
        "publisher_restart",
        "publisher_connection_change",
        "clear",
    )
    checks = {
        "same_trace_seed_rate_count": all(
            current.get(k) == reference.get(k)
            for k in ("workload_sha256", "seed", "requested_rate", "requests")
        ),
        "same_config": bool(before.get("config_sha256"))
        and all(
            s.get("config_sha256") == before["config_sha256"]
            for s in (after, reference["router_status_before"], reference["router_status_after"])
        ),
        "same_cold_warmup_layout": cold_warmup(new_warm, current["workload_sha256"])
        and warm_layout(new_warm) == warm_layout(old_warm)
        and all(f.get("complete_stream") is True for f in new_warm["families"]),
        "pristine_api_warmup_only": before["counters"].get("dispatches")
        == before["counters"].get("finished")
        == len(new_warm["families"]),
        "complete_success_and_feedback": current.get("failures") == 0
        and current.get("successful") == current["requests"] == len(records)
        and current.get("usage_coverage") == current.get("cache_feedback_coverage") == 1
        and all(not r["failed"] for r in records)
        and all(
            current.get("journal_correlation", {}).get(k) == 1
            for k in ("dispatch_coverage", "finish_coverage")
        )
        and not any(
            current.get("journal_correlation", {}).get(k, 0) for k in ("duplicates", "rank_mismatches")
        ),
        "unique_complete_record_ids": len({r["client_request_id"] for r in records}) == current["requests"]
        and {r["request"] for r in records} == set(range(current["requests"])),
        "active_requests_observed": current.get("inprocess_routing_modes", {}).get("active", 0) > 0,
        "only_trial_dispatch_finish": after["counters"].get("dispatches", 0)
        - before["counters"].get("dispatches", 0)
        == current["requests"]
        and after["counters"].get("finished", 0) - before["counters"].get("finished", 0)
        == current["requests"],
        "actual_client_engine_cache_matches": all(
            type(r.get("cached_tokens")) is int and r["cached_tokens"] == r.get("engine_cached_tokens")
            for r in records
        ),
        "lease_exact_active_fresh": all(
            (s.get("mode"), s.get("index_backend"), s.get("policy"))
            == ("active", "exact-reference", "kvcompass")
            and s.get("metrics_fresh")
            and not s.get("active_disabled_by_file")
            and s["discovery"].get("metadata_expiration") == "verified_stream_inactivity"
            and len(s["discovery"].get("ranks", [])) == len(before["discovery"]["ranks"]) > 0
            and all(r.get("fresh") for r in s["discovery"]["ranks"])
            for s in (before, after)
        ),
        "no_view_clear_during_trial": all(delta["counter_delta"].get(k, 0) == 0 for k in bad_clear_reasons),
        "drained_without_loss": after.get("pending_tracking") == after.get("reservation_count") == 0
        and after.get("native_pending_last_observed") == 0
        and not any(after.get("native_engine_inflight_last_observed", [1]))
        and after.get("last_error") is None
        and not any(
            after["counters"].get(k, 0)
            for k in ("observer_errors", "journal_dropped", "tracking_expired", "actual_rank_mismatch")
        ),
        "same_slo": all(
            current.get("slo", {}).get(k) == reference.get("slo", {}).get(k) for k in ("ttft_ms", "e2e_ms")
        ),
        "epoch_matches_api_pid": epoch.split(":", 1)[0] == str(pid),
    }
    metrics = {}
    for key in (
        "ttft_p50_ms",
        "ttft_p95_ms",
        "ttft_p99_ms",
        "e2e_p99_ms",
        "cached_tokens",
        "completed_req_s",
    ):
        a, b = reference.get(key), current.get(key)
        metrics[key] = {
            "reference": a,
            "current": b,
            "change_pct": 100 * (b / a - 1)
            if isinstance(a, (int, float)) and a > 0 and isinstance(b, (int, float))
            else None,
        }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "historical_A3_changes": metrics,
        "reference_backend_version": reference["router_status_after"].get("version"),
        "current_backend_version": after.get("version"),
        "operator_backend_epoch": epoch,
        "profile": profile,
        "reference_discovery_counter_delta": benchmark_discovery_delta(reference)["counter_delta"],
        "discovery_counter_delta": delta["counter_delta"],
        "forecast": forecast_profile(rows),
        "arrival_windows_120s": windows(records),
        "max_rank_request_share": max(Counter(r.get("dp_rank") for r in records).values(), default=0)
        / len(records)
        if records
        else None,
        "per_rank_client": current.get("per_rank_client"),
        "scope": (
            "Historical one-seed A3 diagnostic with combined software changes; passing checks means evidence "
            "is complete, not latency improved. No A0 comparison, causal attribution, CI or capacity claim. "
            "Full backend restart and common deployment remain operator-recorded conditions."
        ),
    }
