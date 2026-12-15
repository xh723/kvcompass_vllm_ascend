"""Audit native fallback/V8 arithmetic and sampled preemption timing; no inference or replay."""

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from kvcompass_ascend.config import Config
from kvcompass_ascend.events import coalesce_local_target
from kvcompass_ascend.index import DRAM, SSD
from kvcompass_ascend.native_gain import check_coalesced_rank, native_gain_evidence, throughput_projection
from kvcompass_ascend.prefix_home import verify_soft_prefix_home_guards


def assess(cfg, rows, status, require_passthrough=False):
    starts = [r for r in rows if r.get("type") == "start"]
    if len(starts) != 1 or len({r.get("pid") for r in rows}) != 1:
        raise ValueError("select exactly one API epoch")
    start = starts[0]
    guard_revision = start.get("coalesce_guard_revision", 0)
    target_revision = start.get("coalesce_target_revision", 0)
    if type(target_revision) is not int or target_revision not in (0, 1):
        raise ValueError("unknown coalescing target revision")
    if type(guard_revision) is not int or guard_revision not in (0, 1):
        raise ValueError("unknown coalescing guard revision")
    if cfg.affinity_ttft_priority and guard_revision != 1:
        raise ValueError("native_ttft requires a final coalescing guard")
    if start.get("pid") != status.get("pid") or any(
        r.get("config_sha256") != cfg.fingerprint() for r in (start, status)
    ):
        raise ValueError("config/status/journal identity differs")
    revision = start.get("pairwise_balance_revision", 0)
    if type(revision) is not int or revision not in (0, 1):
        raise ValueError("unknown pairwise balance revision")
    if not revision and cfg.pairwise_balance:
        if cfg.affinity_throughput_mode != "off" or cfg.affinity_conditional_reload:
            raise ValueError("unversioned journal cannot use throughput or conditional reload")
        cfg = replace(cfg, affinity_legacy_equal_cache=True)
    dispatches, finishes = defaultdict(list), defaultdict(list)
    for row in rows:
        if row.get("type") == "dispatch":
            dispatches[row["request_id"]].append(row)
        if row.get("type") == "finish":
            finishes[row["request_id"]].append(row)
    overrides, mismatches, gains, missing_preview = [], [], [], 0
    coalesced = []
    homed = []
    projections, projection_errors = Counter(), []
    local_targets = defaultdict(int)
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
        strict = (
            cfg.affinity_ttft_priority
            or cfg.affinity_native_gain_guard
            or (cfg.affinity_min_net_saving_ms is not None)
        )
        unavailable = (row.get("admission") or {}).get("unavailable_ranks", ())
        load = row.get("load_snapshot") or {}
        work = load.get("prefill_work_ms")
        decode = load.get("decode_counts")
        prefill_counts = load.get("prefill_counts")
        prefill_prompt_tokens = load.get("prefill_prompt_tokens")
        decode_context = load.get("decode_context_tokens")
        decode_remaining = load.get("decode_remaining_tokens")
        total_remaining = load.get("total_remaining_output_tokens")
        remaining_complete = load.get("remaining_output_complete")
        auto_adapt_snap = load.get("auto_adapt")
        active_shared = load.get("active_shared_tokens")
        prefill_shared = load.get("prefill_shared_tokens")
        output_tokens = row.get("requested_output_tokens")
        logged = row.get("admission") or {}
        evidence_kwargs = dict(
            unavailable=unavailable,
            prefill_work_ms=work,
            decode_counts=decode,
            output_tokens=output_tokens,
            prefill_counts=prefill_counts,
            prefill_prompt_tokens=prefill_prompt_tokens,
            decode_context_tokens=decode_context,
            decode_remaining_tokens=decode_remaining,
            total_remaining_output_tokens=total_remaining,
            remaining_output_complete=remaining_complete,
            auto_adapt=auto_adapt_snap,
            active_shared_tokens=active_shared,
            prefill_shared_tokens=prefill_shared,
        )
        if cfg.affinity_throughput_mode != "off" and (logged.get("rank_gates") or logged.get("throughput")):
            try:
                evidence = native_gain_evidence(
                    cfg,
                    row["decision"],
                    native,
                    row["prompt_tokens"],
                    **evidence_kwargs,
                )
                projection = evidence.get("throughput") or throughput_projection(
                    cfg,
                    row["decision"],
                    native,
                    row["prompt_tokens"],
                    decode,
                    evidence,
                    prefill_work_ms=work,
                    prefill_counts=prefill_counts,
                    output_tokens=output_tokens,
                    decode_context_tokens=decode_context,
                    decode_remaining_tokens=decode_remaining,
                    total_remaining_output_tokens=total_remaining,
                    remaining_output_complete=remaining_complete,
                    capacity_plan=evidence.get("hbm_capacity"),
                    auto_adapt=auto_adapt_snap,
                )
                if (
                    projection != logged.get("throughput")
                    or evidence["rank_gates"] != logged["rank_gates"]
                    or evidence["candidate_rank"] != logged["candidate_rank"]
                    or evidence["gate"] != logged["gate"]
                ):
                    raise ValueError("throughput evidence drift")
                if not projection["available"]:
                    projections["missing_load"] += 1
                else:
                    projections["evaluated"] += 1
                    projections["changed_ordinary_override"] += (
                        projection["q_override"] != projection["proposed_override"]
                    )
                    projections["requests_with_veto"] += bool(projection["vetoed"])
            except (ValueError, TypeError, KeyError, IndexError):
                projection_errors.append(row["request_id"])
        home = row.get("soft_prefix_home") or {}
        if row.get("override_rank") is not None and hint.get("reason") == "eligible":
            try:
                valid = row["dispatch_rank"] not in unavailable
                if cfg.engine_contract is not None:
                    depth = hint["matched_depth"]
                    target = coalesce_local_target(depth, cfg.engine_contract)
                    if target_revision:
                        valid &= target > 0 and hint["local_target_depth"] == target
                    fs = finishes.get(row["request_id"], [])
                    if len(fs) == 1:
                        finish = fs[0]
                        local = finish.get("actual_local_cached_tokens")
                        if (
                            type(local) is int
                            and 0 <= local <= row["prompt_tokens"]
                            and finish.get("engine_index") == row["dispatch_rank"]
                            and not finish.get("abort_requested")
                            and not finish.get("engine_error")
                        ):
                            local_targets["paired"] += 1
                            local_targets["text_shortfall"] += local < depth
                            local_targets["local_target_shortfall"] += local < target
                            local_targets["text_short_but_target_met"] += target <= local < depth
                if guard_revision:
                    estimates = None
                    throughput = None
                    capacity_plan = None
                    if strict:
                        evidence = native_gain_evidence(
                            cfg,
                            row["decision"],
                            native,
                            row["prompt_tokens"],
                            **evidence_kwargs,
                        )
                        estimates = evidence.get("effective_estimates_ms") or evidence["unpriced_estimates_ms"]
                        throughput = evidence.get("throughput")
                        capacity_plan = evidence.get("hbm_capacity")
                        if cfg.pairwise_balance:
                            valid &= row["dispatch_rank"] in evidence["queue_peers"]
                        if evidence["gate"] is None and evidence.get("candidate_basis") in (
                            "queue_only",
                            "pd_balance",
                        ):
                            costs = throughput["cost_ms"] if throughput else estimates
                            valid &= costs[row["dispatch_rank"]] <= costs[evidence["candidate_rank"]]
                    gate, saving = check_coalesced_rank(
                        cfg,
                        native,
                        row["dispatch_rank"],
                        estimates,
                        throughput,
                        capacity_plan=capacity_plan,
                    )
                    valid &= gate is None and hint["final_gate"] is None
                    if strict:
                        valid &= math.isclose(hint["unpriced_net_saving_ms"], saving, abs_tol=1e-6)
            except (ValueError, TypeError, KeyError, IndexError):
                valid = False
            coalesced.append(
                dict(
                    request_id=row["request_id"],
                    valid=bool(
                        valid
                        and native
                        and row.get("routing_mode") == "active"
                        and row["dispatch_rank"] == row["override_rank"] == hint.get("candidate_rank")
                        and row["dispatch_rank"] != native["rank"]
                        and row.get("coalesce_applied", True) is True
                    ),
                )
            )
        elif row.get("override_rank") is not None and home.get("reason") == "eligible":
            try:
                evidence = (
                    native_gain_evidence(
                        cfg,
                        row["decision"],
                        native,
                        row["prompt_tokens"],
                        **evidence_kwargs,
                    )
                    if strict
                    else None
                )
                allowed_peers = (
                    {native["rank"], *evidence["queue_peers"]}
                    if (cfg.pairwise_balance and evidence is not None and native)
                    else None
                )
                estimates = (
                    (evidence.get("effective_estimates_ms") or evidence["unpriced_estimates_ms"])
                    if evidence is not None
                    else None
                )
                throughput = evidence.get("throughput") if evidence is not None else None
                capacity_plan = evidence.get("hbm_capacity") if evidence is not None else None
                ext_tok = 0.0
                if native and row.get("decision"):
                    dec = row["decision"]
                    nrank = native["rank"]
                    quotes = dec.get("tier_quotes")
                    if quotes:
                        ext_tok = float(quotes[nrank]["expected_dram"]) + float(quotes[nrank]["expected_ssd"])
                    elif dec["tiers"][nrank] in (DRAM, SSD):
                        ext_tok = float(dec["matches"][nrank] * dec["effective_belief"][nrank])
                home_gate, _ = verify_soft_prefix_home_guards(
                    cfg,
                    native,
                    row["dispatch_rank"],
                    max_skew=cfg.affinity_soft_prefix_home_max_skew,
                    unhealthy_ranks=unavailable,
                    allowed_peers=allowed_peers,
                    prefill_work_ms=work,
                    estimates=estimates,
                    throughput=throughput,
                    capacity_plan=capacity_plan,
                    external_tokens=ext_tok,
                    stickiness_ratio_override=(
                        auto_adapt_snap["hbm_stickiness_ratios"][row["dispatch_rank"]]
                        if isinstance(auto_adapt_snap, dict)
                        and isinstance(auto_adapt_snap.get("hbm_stickiness_ratios"), (list, tuple))
                        and len(auto_adapt_snap["hbm_stickiness_ratios"]) == cfg.workers
                        else None
                    ),
                )
                valid = home_gate is None and (evidence is None or evidence["gate"] is not None)
                if cfg.affinity_auto_adapt:
                    valid &= (
                        isinstance(auto_adapt_snap, dict)
                        and auto_adapt_snap.get("home_depth") == home.get("anchor_depth")
                    )
            except (ValueError, TypeError, KeyError, IndexError):
                valid = False
            homed.append(
                dict(
                    request_id=row["request_id"],
                    valid=bool(
                        valid
                        and native
                        and row.get("routing_mode") == "active"
                        and row["dispatch_rank"] == row["override_rank"] == home.get("candidate_rank")
                        and row["dispatch_rank"] != native["rank"]
                        and row.get("soft_prefix_home_applied", True) is True
                    ),
                )
            )
        elif row.get("override_rank") is not None and strict:
            evidence = None
            try:
                evidence = native_gain_evidence(
                    cfg,
                    row["decision"],
                    native,
                    row["prompt_tokens"],
                    **evidence_kwargs,
                )
                reported = row["admission"]["estimated_net_saving_ms"]
                valid = evidence["gate"] is None and math.isclose(
                    reported, evidence["estimated_net_saving_ms"], rel_tol=1e-9, abs_tol=1e-6
                )
                valid &= row["dispatch_rank"] == row["override_rank"] == evidence["candidate_rank"]
                if cfg.affinity_balance_equal_cache:
                    valid &= row["admission"]["candidate_basis"] == evidence["candidate_basis"]
            except (ValueError, TypeError, KeyError, IndexError):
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
        throughput_contract=not projection_errors,
        coalescing_contract=all(r["valid"] for r in coalesced),
        soft_prefix_home_contract=all(r["valid"] for r in homed),
    )
    if cfg.affinity_throughput_mode != "off":
        counters = status.get("counters", {})
        checks["throughput_observed"] = (
            projections["evaluated"] > 0
            and counters.get("throughput_shadow_errors", 0) == 0
            and all(
                counters.get("throughput_" + counter, 0) == projections[metric]
                for counter, metric in (
                    ("evaluated", "evaluated"),
                    ("ordinary_changes", "changed_ordinary_override"),
                    ("requests_with_veto", "requests_with_veto"),
                    ("missing_load", "missing_load"),
                )
            )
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
        throughput=dict(projections),
        throughput_errors=projection_errors,
        pairwise_balance_revision=revision,
        coalesce_guard_revision=guard_revision,
        coalesce_target_revision=target_revision,
        coalesced_local_targets=dict(local_targets),
        coalescing=coalesced,
        soft_prefix_home=homed,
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
