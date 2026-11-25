"""Read-only V8 screening on a frozen V5 journal; does not replay inference or predict trial speedup."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from analyze_router_log import distribution

from kvcompass_ascend.config import Config, with_native_gain_guard
from kvcompass_ascend.native_gain import native_gain_evidence


def assess(cfg, rows):
    with_native_gain_guard(cfg)  # Require a genuine shared-beta V5 source.
    starts = [r for r in rows if r.get("type") == "start"]
    if len({r.get("pid") for r in rows}) != 1 or len(starts) != 1:
        raise ValueError("select one complete API epoch with exactly one start")
    if starts[0].get("config_sha256") != cfg.fingerprint():
        raise ValueError("source config fingerprint does not match the journal")
    dispatches, finishes = defaultdict(list), defaultdict(list)
    for row in rows:
        if row.get("type") == "dispatch":
            dispatches[row["request_id"]].append(row)
        if row.get("type") == "finish":
            finishes[row["request_id"]].append(row)
    samples, unavailable, buckets = [], Counter(), defaultdict(list)
    for identity, events in dispatches.items():
        if len(events) != 1:
            unavailable["duplicate_dispatch"] += 1
            continue
        row = events[0]
        if row.get("bypass") or not row.get("decision"):
            unavailable["bypass_or_no_decision"] += 1
            continue
        view = row.get("load_snapshot", {}).get("native_lb")
        try:
            evidence = native_gain_evidence(cfg, row["decision"], view, row.get("prompt_tokens"))
        except (ValueError, TypeError, KeyError):
            unavailable["missing_or_invalid_gain_evidence"] += 1
            continue
        candidate, native, chosen = evidence["candidate_rank"], evidence["native_rank"], row["dispatch_rank"]
        if type(chosen) is not int or not 0 <= chosen < cfg.workers:
            unavailable["invalid_dispatch_rank"] += 1
            continue
        actual, shortfall = None, None
        fs = finishes.get(identity, [])
        if (
            len(fs) == 1
            and fs[0].get("engine_index") == chosen
            and not fs[0].get("abort_requested")
            and not fs[0].get("engine_error")
            and type(fs[0].get("actual_cached_tokens")) is int
            and fs[0]["actual_cached_tokens"] >= 0
            and row["monotonic_ns"] <= fs[0].get("monotonic_ns", -1)
        ):
            actual = fs[0]["actual_cached_tokens"]
            claim = row["decision"]["matches"][chosen]
            shortfall = actual < claim if claim > 0 else None
        pressure = None
        try:
            pressure = (
                view["waiting"][candidate] > 0
                and view["kv_usage"][candidate] > 0.5
                and view["scores"][candidate] > view["scores"][native]
            )
        except (KeyError, IndexError, TypeError):
            pass
        sample = dict(
            request_id=identity,
            **evidence,
            current_dispatch_rank=chosen,
            current_overrode_native=chosen != native,
            current_selected_actual_cached_tokens=actual,
            current_selected_positive_claim_shortfall=shortfall,
            candidate_higher_native_pressure=pressure,
        )
        buckets[evidence["gate"] or "would_admit"].append(sample)
        samples.append(sample)
    summary = {}
    for name, group in buckets.items():
        summary[name] = dict(
            requests=len(group),
            current_overrode_native=sum(r["current_overrode_native"] for r in group),
            valid_actual_feedback=sum(r["current_selected_actual_cached_tokens"] is not None for r in group),
            selected_positive_claim_shortfalls=sum(
                r["current_selected_positive_claim_shortfall"] is True for r in group
            ),
            actual_cached_tokens=distribution([r["current_selected_actual_cached_tokens"] for r in group]),
            estimated_net_saving_ms=distribution([r["estimated_net_saving_ms"] for r in group]),
            candidate_higher_native_pressure=sum(
                r["candidate_higher_native_pressure"] is True for r in group
            ),
            pressure_observed_requests=sum(r["candidate_higher_native_pressure"] is not None for r in group),
        )
    return dict(
        config_sha256=cfg.fingerprint(),
        dispatches=sum(map(len, dispatches.values())),
        screened_requests=len(samples),
        unavailable=dict(unavailable),
        by_gate=summary,
        samples=samples,
        scope="Frozen V5 dispatch snapshots only. Unchosen native hit and changed future queue/cache state "
        "are unobserved; rejection counts are not estimated speedup or causal benefits.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "journal", "output"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    target = Path(args.output)
    if target.exists():
        raise ValueError("use a new output path")
    rows = [
        json.loads(line)
        for line in Path(args.journal).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = assess(Config.load(args.config), rows)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
