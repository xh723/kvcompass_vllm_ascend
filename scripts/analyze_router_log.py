"""Summarize router stage timings and whether capacity price/belief actually varied."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def distribution(values):
    values = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not values:
        return {"samples": 0}

    def quantile(p):
        i = (len(values) - 1) * p
        return values[math.floor(i)] + (values[math.ceil(i)] - values[math.floor(i)]) * (i % 1)

    return {
        "samples": len(values),
        "p50": quantile(0.5),
        "p95": quantile(0.95),
        "p99": quantile(0.99),
        "min": values[0],
        "max": values[-1],
    }


def analyze(rows):
    if any(r.get("type") == "dispatch" for r in rows):
        return analyze_inprocess(rows)
    rows = [r for r in rows if r.get("type") == "request"]
    prices = [r["decision"]["capacity_price"] for r in rows]
    beliefs = [b for r in rows for b in r["decision"].get("effective_belief", [])]
    stages = sorted({k for r in rows for k in r.get("timing_ms", {})})
    return {
        "requests": len(rows),
        "failed": sum(bool(r.get("failed")) for r in rows),
        "versions": dict(Counter(r.get("version", "legacy") for r in rows)),
        "config_sha256": sorted({r["config_sha256"] for r in rows if r.get("config_sha256")}),
        "tokenize_paths": dict(Counter(r.get("tokenize_path", "legacy_unknown") for r in rows)),
        "routed_requests_per_rank": dict(Counter(str(r["decision"]["rank"]) for r in rows)),
        "capacity_price": distribution(prices),
        "capacity_price_nonzero_requests": sum(p > 0 for p in prices),
        "effective_belief": distribution(beliefs),
        "effective_belief_below_one_slots": sum(b < 1 for b in beliefs),
        "timing_ms": {s: distribution([r.get("timing_ms", {}).get(s) for r in rows]) for s in stages},
        "note": "Activation is not causal benefit; use independent ablations for attribution.",
    }


def analyze_inprocess(rows):
    dispatches = [r for r in rows if r.get("type") == "dispatch"]
    groups = {}
    for row in dispatches:
        route = (
            "shadow"
            if row.get("mode") == "shadow" and row.get("decision")
            else row.get("routing_mode", "legacy")
        )
        group = (
            route
            + ":"
            + (
                row.get("fallback_reason")
                or row.get("bypass")
                or ("recommended" if row.get("decision") else "unknown")
            )
        )
        groups.setdefault(group, []).append(row)

    def profile(subset):
        stages = {k for r in subset for k in r.get("timing_us", {}) if k != "query_cuts"}
        return {
            "samples": len(subset),
            "selection_us": distribution([r["shadow_us"] for r in subset]),
            "stage_us": {
                s: distribution([r.get("timing_us", {}).get(s) for r in subset]) for s in sorted(stages)
            },
            "query_cuts": distribution([r.get("timing_us", {}).get("query_cuts") for r in subset]),
        }

    decisions = [r["decision"] for r in dispatches if r.get("decision")]
    prices = [d["capacity_price"] for d in decisions]
    beliefs = [b for d in decisions for b in d.get("effective_belief", [])]
    finished = [r for r in rows if r.get("type") == "finish"]
    by_id = {r["request_id"]: r for r in finished}
    claims = []
    for row in dispatches:
        decision, actual = row.get("decision"), by_id.get(row["request_id"], {})
        if (
            decision
            and type(actual.get("actual_cached_tokens")) is int
            and not (actual.get("abort_requested") or actual.get("engine_error"))
        ):
            claimed = decision["matches"][row["dispatch_rank"]]
            if claimed > 0:
                claims.append((claimed, actual["actual_cached_tokens"]))
    return {
        "scope": "in-process dispatch; mixed and grouped distributions are distinct",
        "dispatches": len(dispatches),
        "pids": sorted({r.get("pid") for r in dispatches if r.get("pid")}),
        "mixed": profile(dispatches),
        "groups": {g: profile(v) for g, v in sorted(groups.items())},
        "capacity_price": distribution(prices),
        "capacity_price_nonzero_requests": sum(p > 0 for p in prices),
        "effective_belief": distribution(beliefs),
        "effective_belief_below_one_slots": sum(b < 1 for b in beliefs),
        "routed_requests_per_rank": dict(Counter(str(r["dispatch_rank"]) for r in dispatches)),
        "actual_cached_feedback": distribution([r.get("actual_cached_tokens") for r in finished]),
        "selected_reuse_claims_with_feedback": len(claims),
        "selected_reuse_shortfalls": sum(actual < claim for claim, actual in claims),
        "cache_locality": locality_profile(dispatches),
        "shortfall_note": (
            "Includes event staleness and backend reuse constraints; "
            "not a structural nonmember false-hit rate"
        ),
        "note": (
            "Stage timings measure request identity/lookup/scoring, not asynchronous directory construction. "
            "Activation does not prove causal benefit."
        ),
    }


def locality_profile(dispatches):
    """Describe visible cache asymmetry; unchosen ranks have no actual usage oracle."""
    valid = [
        r
        for r in dispatches
        if r.get("decision")
        and not r.get("fallback_reason")
        and not r.get("bypass")
        and len(r["decision"].get("matches", [])) >= 2
    ]

    def count(subset):
        counts = Counter()
        gaps = []
        for row in subset:
            matches = row["decision"]["matches"]
            lo, hi = min(matches), max(matches)
            category = (
                "all_cold"
                if hi == 0
                else "partial_hot_some_cold"
                if lo == 0
                else "all_positive_equal"
                if lo == hi
                else "all_positive_unequal"
            )
            counts[category] += 1
            gaps.append(hi - lo)
        n = len(subset)
        return {
            "requests": n,
            "categories": dict(counts),
            "partial_hot_some_cold_fraction": counts["partial_hot_some_cold"] / n if n else None,
            "unequal_visible_reuse_fraction": sum(v > 0 for v in gaps) / n if n else None,
            "max_minus_min_cached_tokens": distribution(gaps),
        }

    workers = max((len(r["decision"]["matches"]) for r in valid), default=0)
    n = len(valid)
    return {
        **count(valid),
        "selected_with_decision": len(valid),
        "queue_estimate_ms_per_rank": {
            str(rank): distribution(
                [r["decision"]["queue_ms"][rank] for r in valid if len(r["decision"]["queue_ms"]) > rank]
            )
            for rank in range(workers)
        },
        "chronological_quarters": [count(valid[i * n // 4 : (i + 1) * n // 4]) for i in range(4)],
        "scope": (
            "Request-weighted visible index claims, excluding explicit/bypass/fallback requests; "
            "not verified cached tokens on unchosen ranks. Native claims may include false hits. "
            "Use fresh exact shadow on real traffic to estimate opportunity without changing native dispatch."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--output", default="results/router_profile.json")
    parser.add_argument("--pid", type=int, help="Limit analysis to one API process")
    args = parser.parse_args()
    rows = []
    malformed = 0
    with Path(args.log).open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
            except ValueError:
                malformed += 1
    if args.pid is not None:
        rows = [r for r in rows if r.get("pid") == args.pid]
    result = {**analyze(rows), "non_json_lines": malformed}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
