"""Pair independent restarted trials; bootstrap across seeds, never pooled requests."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from benchmark import percentile


def phase_launch_check(entry, summary, root, study):
    """Read historical captures without requiring today's checkout to match the old core."""
    captures = [json.loads((root / entry[key]).read_text()) for key in ("launch", "launch_after")]
    before, after = captures
    for capture in captures:
        if not capture.get("passed") or capture["identity"]["epoch"] != entry["backend_epoch"]:
            raise ValueError("phase launch identity differs from trial")
        if (
            capture.get("core_freeze_sha256") != study["core_freeze_sha256"]
            or capture.get("installed_versions") != study["installed_versions"]
        ):
            raise ValueError("phase launch core/software differs from common conditions")
    if before["options"] != after["options"] or not (
        before["captured_at_unix"]
        <= summary["started_at_unix"]
        <= summary["finished_at_unix"]
        <= after["captured_at_unix"]
    ):
        raise ValueError("phase launch does not enclose the measured trial")
    if entry["arm"] in ("L0", "L1"):
        expected = study["legacy_config_sha256" if entry["arm"] == "L0" else "candidate_config_sha256"]
        for key in ("router_status_before", "router_status_after"):
            if (
                summary[key].get("config_sha256") != expected
                or summary[key].get("pid") != before["identity"]["pid"]
            ):
                raise ValueError("phase runtime uses another config or API PID")
    return before


def value(data, key):
    for part in key.split("."):
        if not isinstance(data, dict):
            return None
        data = data.get(part)
    return data


def compare(manifest, root, baseline="A0", candidate="A3"):
    conditions = manifest["conditions"]
    expected = hashlib.sha256(json.dumps(conditions, sort_keys=True).encode()).hexdigest()
    pairs, epochs = defaultdict(dict), set()
    for entry in manifest["trials"]:
        if entry["arm"] not in (baseline, candidate):
            continue
        if entry.get("reset_method") != "backend_restart" or not entry.get("backend_epoch"):
            raise ValueError("each trial needs an operator-recorded backend_restart epoch")
        if entry["backend_epoch"] in epochs:
            raise ValueError("backend epoch reused across trials; cache initial state is not controlled")
        epochs.add(entry["backend_epoch"])
        if entry.get("conditions_sha256") != expected:
            raise ValueError("trial conditions digest differs from the declared common conditions")
        summary = json.loads((root / entry["summary"]).read_text(encoding="utf-8"))
        if conditions.get("phase_study"):
            summary["_phase_launch"] = phase_launch_check(entry, summary, root, conditions["phase_study"])
        warmup = json.loads((root / entry["warmup"]).read_text(encoding="utf-8"))
        if not summary["label"].startswith(entry["arm"] + ":"):
            raise ValueError("summary label does not identify the trial arm")
        if summary.get("schema_version", 0) < 3:
            raise ValueError("R4 comparisons require benchmark schema >=3")
        families = warmup.get("families", [])
        if not (
            warmup.get("passed")
            and warmup.get("require_cold")
            and families
            and all(f.get("cached_tokens") == 0 for f in families)
            and warmup.get("workload_sha256") == summary["workload_sha256"]
        ):
            raise ValueError("need successful --require-cold warmup with the same workload hash")
        correlation = summary.get("journal_correlation")
        expected_status = {
            "A2": ("shadow", "exact-reference"),
            "A3": ("active", "exact-reference"),
            "A4": ("active", "native-ludo"),
            "L0": ("active", "exact-reference"),
            "L1": ("active", "exact-reference"),
        }.get(entry["arm"])
        if expected_status:
            for field in ("router_status_before", "router_status_after"):
                status = summary.get(field) or {}
                if (status.get("mode"), status.get("index_backend")) != expected_status:
                    raise ValueError("trial runtime mode/index does not match its arm")
                ranks = status.get("discovery", {}).get("ranks", [])
                if (
                    status.get("index", {}).get("healthy") is False
                    or not status.get("metrics_fresh")
                    or len(ranks) != conditions["dp"]
                    or not all(r.get("fresh") for r in ranks)
                ):
                    raise ValueError("trial evidence is stale or its index is unhealthy")
            if not correlation:
                raise ValueError("A2/A3/A4 trials require journal dispatch/finish evidence")
            if entry["arm"] in ("A3", "A4", "L0", "L1") and not summary.get(
                "inprocess_routing_modes", {}
            ).get("active"):
                raise ValueError("active arm contains no actual active selections")
            if entry["arm"] in ("L0", "L1"):
                expected_model = "legacy" if entry["arm"] == "L0" else "calibrated_phase"
                if any(
                    summary.get(key, {}).get("load_model") != expected_model
                    for key in ("router_status_before", "router_status_after")
                ):
                    raise ValueError("phase-study arm uses the wrong load model")
        if correlation and (
            correlation["dispatch_coverage"] != 1
            or correlation["finish_coverage"] != 1
            or correlation["duplicates"]
            or correlation["rank_mismatches"]
        ):
            raise ValueError("incomplete or inconsistent dispatch/finish evidence")
        status = summary.get("router_status_after") or {}
        if (
            status.get("last_error")
            or status.get("pending_tracking", 0)
            or status.get("reservation_count", 0)
        ):
            raise ValueError("observer error or requests not drained")
        if status.get("active_disabled_by_file"):
            raise ValueError("active trial ran with the manual disable marker")
        key = (summary["seed"], summary["requested_rate"])
        if entry["arm"] in pairs[key]:
            raise ValueError("duplicate arm for the same seed/rate")
        summary["_warm_layout"] = [(f["family_order"], f["rank"], f["tokens"]) for f in families]
        pairs[key][entry["arm"]] = summary
    if not pairs or any(set(pair) != {baseline, candidate} for pair in pairs.values()):
        raise ValueError("missing paired baseline/candidate trials")
    groups = defaultdict(list)
    for (seed, rate), pair in pairs.items():
        a, b = pair[baseline], pair[candidate]
        if conditions.get("phase_study"):
            from benefit_protocol import common_options

            left, right = a["_phase_launch"], b["_phase_launch"]
            if common_options(left) != common_options(right):
                raise ValueError("phase pair serving options differ")
            if abs(left["captured_at_unix"] - right["captured_at_unix"]) > 6 * 3600:
                raise ValueError("phase pair exceeds the six-hour window")
        if a["workload_sha256"] != b["workload_sha256"] or a["requests"] != b["requests"]:
            raise ValueError("paired trials must replay the identical workload")
        if a["_warm_layout"] != b["_warm_layout"]:
            raise ValueError("paired warmup placement differs")
        if (a.get("slo") or {}).get("ttft_ms") != (b.get("slo") or {}).get("ttft_ms") or (
            a.get("slo") or {}
        ).get("e2e_ms") != (b.get("slo") or {}).get("e2e_ms"):
            raise ValueError("SLO thresholds differ across arms")
        groups[rate].append((seed, a, b))
    output = {}
    for rate, trials in sorted(groups.items()):
        metrics = {}
        for metric in (
            "ttft_p50_ms",
            "ttft_p95_ms",
            "ttft_p99_ms",
            "arrival_ttft_p99_ms",
            "e2e_p99_ms",
            "arrival_e2e_p99_ms",
            "slo.arrival_goodput_req_s",
        ):
            deltas = [
                100 * (value(b, metric) / value(a, metric) - 1)
                for _, a, b in trials
                if isinstance(value(a, metric), (int, float))
                and value(a, metric) > 0
                and isinstance(value(b, metric), (int, float))
            ]
            ci = None
            if len(deltas) >= 5:
                rng = random.Random(20261120)
                boots = [sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(10000)]
                ci = [percentile(boots, 0.025), percentile(boots, 0.975)]
            metrics[metric] = {
                "pairs": len(deltas),
                "mean_change_pct": sum(deltas) / len(deltas) if deltas else None,
                "seed_bootstrap_95pct_ci": ci,
            }
        output[str(rate)] = {
            "seeds": [s for s, _, _ in trials],
            "metrics": metrics,
            "baseline_failures": sum(a["failures"] for _, a, _ in trials),
            "candidate_failures": sum(b["failures"] for _, _, b in trials),
            "baseline_client_queue_p99_ms": [a["client_queue_p99_ms"] for _, a, _ in trials],
            "candidate_client_queue_p99_ms": [b["client_queue_p99_ms"] for _, _, b in trials],
        }
    return {
        "baseline": baseline,
        "candidate": candidate,
        "conditions_sha256": expected,
        "rates": output,
        "scope": (
            "Conditional on operator-recorded restart epochs and common conditions; "
            "not independent proof of restart"
        ),
        "interpretation": (
            "Negative latency change and positive goodput change are improvements. "
            "CI needs >=5 seed pairs; no performance claim from smoke tests."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--baseline", default="A0")
    parser.add_argument("--candidate", default="A3")
    parser.add_argument("--output", default="results/r4_comparison.json")
    args = parser.parse_args()
    path = Path(args.manifest)
    result = compare(json.loads(path.read_text(encoding="utf-8")), path.parent, args.baseline, args.candidate)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
