"""Audit native fallback/V8 arithmetic and sampled preemption timing; no inference or replay."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from kvcompass_ascend.config import Config
from kvcompass_ascend.native_gain import native_gain_evidence


def assess(cfg, rows, status, require_passthrough=False):
    starts = [r for r in rows if r.get("type") == "start"]
    if len(starts) != 1 or len({r.get("pid") for r in rows}) != 1:
        raise ValueError("select exactly one API epoch")
    start = starts[0]
    if start.get("pid") != status.get("pid") or any(
        r.get("config_sha256") != cfg.fingerprint() for r in (start, status)
    ):
        raise ValueError("config/status/journal identity differs")
    dispatches, finishes = defaultdict(list), defaultdict(list)
    for row in rows:
        if row.get("type") == "dispatch":
            dispatches[row["request_id"]].append(row)
        if row.get("type") == "finish":
            finishes[row["request_id"]].append(row)
    overrides, mismatches, gains, missing_preview = [], [], [], 0
    coalesced = []
    for events in dispatches.values():
        row = events[0]
        if row.get("override_rank") is not None:
            overrides.append(row)
        native = row.get("load_snapshot", {}).get("native_lb")
        if row.get("override_rank") is None:
            if native is None:
                missing_preview += 1
            elif native["rank"] != row["dispatch_rank"]:
                mismatches.append(row["request_id"])
        hint = row.get("inflight_coalesce") or {}
        if row.get("override_rank") is not None and hint.get("reason") == "eligible":
            coalesced.append(
                dict(
                    request_id=row["request_id"],
                    valid=bool(
                        native
                        and row.get("routing_mode") == "active"
                        and row["dispatch_rank"] == row["override_rank"] == hint.get("candidate_rank")
                        and row["dispatch_rank"] != native["rank"]
                        and row.get("coalesce_applied", True) is True
                    ),
                )
            )
        elif row.get("override_rank") is not None and (
            cfg.affinity_native_gain_guard or cfg.affinity_min_net_saving_ms is not None
        ):
            evidence = None
            try:
                evidence = native_gain_evidence(cfg, row["decision"], native, row["prompt_tokens"])
                reported = row["admission"]["estimated_net_saving_ms"]
                valid = evidence["gate"] is None and math.isclose(
                    reported, evidence["estimated_net_saving_ms"], rel_tol=1e-9, abs_tol=1e-6
                )
                valid &= row["dispatch_rank"] == row["override_rank"] == evidence["candidate_rank"]
            except (ValueError, TypeError, KeyError):
                valid = False
            fs = finishes.get(row["request_id"], [])
            actual = None
            if (
                len(fs) == 1
                and fs[0].get("engine_index") == row["dispatch_rank"]
                and not (fs[0].get("engine_error") or fs[0].get("abort_requested"))
            ):
                actual = fs[0].get("actual_cached_tokens")
            gains.append(
                dict(
                    request_id=row["request_id"],
                    valid=valid,
                    recomputed=evidence,
                    selected_actual_cached_tokens=actual,
                )
            )
    timeline, previous = [], None
    for row in rows:
        if row.get("type") != "preemption_sample":
            continue
        if previous is not None:
            for rank, (before, after) in enumerate(zip(previous["counts"], row["counts"])):
                if after == before:
                    continue
                lo = row.get("previous_scrape_start_ns") or previous["monotonic_ns"]
                hi = row["monotonic_ns"]
                timeline.append(
                    dict(
                        rank=rank,
                        interval_start_ns=lo,
                        interval_end_ns=hi,
                        delta=after - before if after >= before else None,
                        counter_reset=after < before,
                        lower_bound_source="previous_scrape_start"
                        if row.get("previous_scrape_start_ns")
                        else "legacy_last_counter_change_record",
                        overrides_before_interval=sum(r["monotonic_ns"] <= lo for r in overrides),
                        overrides_inside_interval=sum(lo < r["monotonic_ns"] <= hi for r in overrides),
                    )
                )
        previous = row
    checks = dict(
        nonempty_unique_pairs=bool(dispatches)
        and dispatches.keys() == finishes.keys()
        and all(len(v) == 1 for v in (*dispatches.values(), *finishes.values())),
        actual_engines_match=all(
            len(finishes.get(rid, [])) == 1
            and finishes[rid][0].get("engine_index") == events[0]["dispatch_rank"]
            for rid, events in dispatches.items()
        ),
        counters_match=status.get("counters", {}).get("dispatches")
        == len(dispatches)
        == status.get("counters", {}).get("finished"),
        drained=status.get("pending_tracking") == status.get("reservation_count") == 0,
        observer_healthy=status.get("last_error") is None
        and all(status.get("counters", {}).get(k, 0) == 0 for k in ("journal_dropped", "observer_errors")),
        native_fallback_matches_preview=not mismatches,
        active_gain_contract=all(r["valid"] for r in gains),
        coalescing_contract=all(r["valid"] for r in coalesced),
    )
    if require_passthrough:
        checks["verified_passthrough"] = bool(
            start.get("passthrough") is True
            and status.get("active_options", {}).get("passthrough") is True
            and status.get("mode") == "active"
            and status.get("active_disabled_by_file") is False
            and status.get("counters", {}).get("recommendations", 0) > 0
            and not overrides
        )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        dispatches=len(dispatches),
        overrides=len(overrides),
        fallback_preview_missing=missing_preview,
        fallback_preview_mismatches=mismatches,
        gain_contract=gains,
        coalescing=coalesced,
        observer_timings=status.get("observer_timings", {"available": False}),
        preemption_timeline_available=previous is not None,
        preemption_intervals=timeline,
        scope="Scrape intervals bound counter changes, not individual preemption times or causes. "
        "No samples in older logs means unavailable. Passthrough measures the current active pipeline "
        "with zero overrides; it is not a new pure A0 or a counterfactual replay of the old trial.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "journal", "status", "output"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--require-passthrough", action="store_true")
    args = parser.parse_args()
    rows = [json.loads(r) for r in Path(args.journal).read_text(encoding="utf-8").splitlines() if r.strip()]
    report = assess(
        Config.load(args.config),
        rows,
        json.loads(Path(args.status).read_text(encoding="utf-8")),
        args.require_passthrough,
    )
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(args.output)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
