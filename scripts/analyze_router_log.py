"""Summarize router stage timings and whether capacity price/belief actually varied."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from kvcompass_ascend.index import HBM
from kvcompass_ascend.phase_trace import analyze_phase_trace

ADMISSION_REASONS = (
    "no_cache_advantage",
    "inflight_skew",
    "native_already_best",
    "no_native_cache_advantage",
    "no_queue_advantage",
    "kv_pressure",
    "native_pressure_unavailable",
    "no_native_latency_advantage",
    "native_gain_unavailable",
    "rank_unavailable",
    "coalesce_kv_pressure",
    "coalesce_no_latency_advantage",
    "coalesce_missing_estimate",
    "coalesce_already_colocated",
    "prefix_learning_no_ready_shared_peer",
    "prefix_learning_native_pressure_preferred",
    "prefix_learning_native_already_colocated",
    "prefix_learning_eligible",
    "prefix_learning_prefix_unavailable",
    "prefix_learning_native_preview_unavailable",
)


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
        "candidate_cache_locality": locality_profile(dispatches, include_admission_fallbacks=True),
        "phase_pressure": analyze_phase_trace(rows, distribution),
        "reservation_lifecycle": reservation_lifecycle(rows),
        "native_choice": native_choice_profile(dispatches),
        "tier_routing": tier_routing_profile(rows),
        "admission_outcomes": admission_outcomes(dispatches, finished),
        "prefix_learning": {
            "evaluated": sum(r.get("prefix_learning") is not None for r in dispatches),
            "reasons": dict(
                Counter(r["prefix_learning"]["reason"] for r in dispatches if r.get("prefix_learning"))
            ),
            "hint_overrides": sum(
                r.get("override_rank") is not None
                and (r.get("prefix_learning") or {}).get("reason") == "eligible"
                for r in dispatches
            ),
        },
        "admission": {
            "evaluated": sum(r.get("admission") is not None for r in dispatches),
            "fallback_reasons": dict(
                Counter(
                    r["fallback_reason"] for r in dispatches if r.get("fallback_reason") in ADMISSION_REASONS
                )
            ),
        },
        "backend_visibility": reconcile_visibility(dispatches, finished),
        "candidate_backend_visibility": reconcile_visibility(
            dispatches, finished, include_admission_fallbacks=True
        ),
        "cache_claim_fulfillment": claim_fulfillment(rows),
        "discovery_invalidations": {
            "events": sum(r.get("type") == "discovery_invalidation" for r in rows),
            "by_reason": dict(
                Counter(r["reason"] for r in rows if r.get("type") == "discovery_invalidation")
            ),
            "forgotten_prefixes": sum(
                r.get("forgotten_prefixes", 0) for r in rows if r.get("type") == "discovery_invalidation"
            ),
            "scope": (
                "Pre-0.6.2 journals do not emit invalidation events; zero events is not proof of no clears"
            ),
        },
        "shortfall_note": (
            "Includes event staleness and backend reuse constraints; "
            "not a structural nonmember false-hit rate"
        ),
        "note": (
            "Stage timings measure request identity/lookup/scoring, not asynchronous directory construction. "
            "Activation does not prove causal benefit."
        ),
    }


def reservation_lifecycle(rows):
    """Keep reservation work proxies separate from the real first-token phase timeline."""
    phases = [r for r in rows if r.get("type") == "phase" and r.get("release_policy")]
    releases = [r for r in rows if r.get("type") == "release" and r.get("release_policy")]
    return {
        "available": bool(phases or releases),
        "transition_policies": dict(Counter(r["release_policy"] for r in phases)),
        "retained_prefill_ms_at_first_token": distribution([r.get("retained_prefill_ms") for r in phases]),
        "released_prefill_ms_at_first_token": distribution([r.get("released_prefill_ms") for r in phases]),
        "retained_prefill_ms_at_release": distribution([r.get("retained_prefill_ms") for r in releases]),
        "release_reasons": dict(Counter(r.get("reason", "unknown") for r in releases)),
        "scope": "Work proxies in ms, not physical pending prefill or measured decode time; "
        "older journals without release_policy have no lifecycle-policy evidence",
    }


def native_choice_profile(dispatches):
    pairs = []
    for row in dispatches:
        view = row.get("load_snapshot", {}).get("native_lb")
        if view and not row.get("bypass"):
            pairs.append((row, view))
    return {
        "available": bool(pairs),
        "comparisons": len(pairs),
        "active_changed_native_rank": sum(
            row.get("routing_mode") == "active" and row["dispatch_rank"] != view["rank"]
            for row, view in pairs
        ),
        "active_overrode_higher_kv_pressure": sum(
            row.get("routing_mode") == "active"
            and row["dispatch_rank"] != view["rank"]
            and view["waiting"][row["dispatch_rank"]] > 0
            and view["kv_usage"][row["dispatch_rank"]] > 0.5
            and view["scores"][row["dispatch_rank"]] > view["scores"][view["rank"]]
            for row, view in pairs
        ),
        "fallback_native_rank_mismatches": sum(
            row.get("routing_mode") == "native" and row["dispatch_rank"] != view["rank"]
            for row, view in pairs
        ),
        "scope": "Read-only preview of the audited native selector, not a second dispatch; "
        "older journals without native_lb cannot establish whether pressure was overridden.",
    }


class Redirect(NamedTuple):
    relation: str
    all_cold: bool
    all_equal: bool
    local: int | None
    external: int | None
    queue_saving_ms: float | None
    delay_ms: float | None


def _cache_relation(decision, rank, native):
    """Compare actual destination and preview, independent of the original recommendation."""
    matches = decision.get("matches") or []
    if not (0 <= rank < len(matches) and 0 <= native < len(matches)) or any(
        type(m) is not int or m < 0 for m in matches
    ):
        return "unknown", False, False
    if not any(matches):
        return "both_cold", True, True
    if matches[rank] != matches[native]:
        return ("longer_match" if matches[rank] > matches[native] else "shorter_match"), False, False
    if not matches[rank]:
        return "both_cold", False, False
    quotes = decision.get("tier_quotes")
    tiers, beliefs = decision.get("tiers") or [], decision.get("effective_belief") or []

    def signature(i):
        if quotes is None:
            # HBM-only journals omit the per-medium vectors.
            if (
                i < min(len(tiers), len(beliefs))
                and tiers[i] == HBM
                and type(beliefs[i]) in (float, int)
                and 0 <= beliefs[i] <= 1
            ):
                return (matches[i], 0, 0, matches[i] * beliefs[i], 0, 0, 0, 0)
            return None
        if i >= len(quotes) or not isinstance(quotes[i], dict):
            return None
        fields = ("hbm", "dram", "ssd", "expected_tokens", "expected_dram", "expected_ssd", "reload_ms")
        values = tuple(quotes[i].get(k) for k in fields)
        if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values):
            return None
        floor_hbm = quotes[i].get("shared_floor_hbm", 0)
        if type(floor_hbm) is not int or not 0 <= floor_hbm <= matches[i]:
            return None
        return (*values, floor_hbm) if sum(values[:3]) == matches[i] else None

    a, b = signature(rank), signature(native)
    if a is None or b is None:
        return "unknown", False, False
    if a[:3] != b[:3]:
        return "same_depth_different_media", False, False
    if a[3:6] != b[3:6]:
        return "same_depth_different_confidence", False, False
    if a[6] != b[6]:
        return "same_depth_different_reload", False, False
    if a[-1] != b[-1]:
        return "same_price_different_local_evidence", False, False
    return "same_quote", False, all(signature(i) == a for i in range(len(matches)))


def _redirect_summary(items):
    delays = [x.delay_ms for x in items if x.delay_ms is not None]
    return {
        "requests": len(items),
        "all_ranks_cold": sum(x.all_cold for x in items),
        "all_ranks_same_quote": sum(x.all_equal for x in items),
        "local_feedback": sum(x.local is not None for x in items),
        "external_feedback": sum(x.external is not None for x in items),
        "local_positive": sum(bool(x.local) for x in items),
        "external_positive": sum(bool(x.external) for x in items),
        "queue_saving_positive": sum(x.queue_saving_ms is not None and x.queue_saving_ms > 0 for x in items),
        "queue_saving_ms": distribution([x.queue_saving_ms for x in items]),
        "dispatch_to_first_ms": {
            **distribution(delays),
            "avg": sum(delays) / len(delays) if delays else None,
        },
    }


def tier_routing_profile(rows):
    """Reconstruct placement for historical journals too. Reject ambiguous feedback."""
    grouped = {}
    for row in rows:
        if row.get("type") in ("dispatch", "first_token", "finish"):
            grouped.setdefault((row.get("pid"), row.get("request_id")), {}).setdefault(
                row["type"], []
            ).append(row)
    placements, gates, coal, fulfillment = Counter(), Counter(), Counter(), Counter()
    no_preview, mixed = Counter(), Counter(tp=0, fp=0, fn=0, tn=0)
    local_gaps, total_gaps = [], []
    peer_delays = {"local_zero": [], "local_partial": [], "local_met": []}
    candidates = Counter(dram_quotes=0, ssd_quotes=0, priced_ssd_quotes=0, requests_with_ssd=0)
    totals, samples = Counter(), {}
    redirects = {"ordinary": [], "coalesced": []}
    for (pid, rid), events in grouped.items():
        if len(events.get("dispatch", [])) != 1 or not rid:
            placements["ambiguous_or_missing_dispatch"] += 1
            continue
        row = events["dispatch"][0]
        rank = row.get("dispatch_rank")
        view = (row.get("load_snapshot") or {}).get("native_lb") or {}
        native = view.get("rank")
        changed = type(native) is int and native >= 0 and native != rank
        active = row.get("routing_mode") == "active"
        if row.get("explicit_rank") is not None:
            placements["explicit"] += 1
        elif type(native) is not int or native < 0:
            placements["no_preview"] += 1
            no_preview[row.get("fallback_reason") or row.get("bypass") or "unknown"] += 1
        elif active:
            placements["redirect" if changed else "same_rank_override"] += 1
        else:
            placements["preview_mismatch" if changed else "native"] += 1
        admission = row.get("admission")
        if admission is not None:
            gates[admission.get("gate", "legacy_unknown") or "accepted"] += 1
        hint = row.get("inflight_coalesce") or {}
        eligible = hint.get("reason") == "eligible"
        applied = (
            eligible and active and changed and rank == row.get("override_rank") == hint.get("candidate_rank")
        )
        if hint:
            coal[hint["reason"]] += 1
            if hint.get("final_gate"):
                coal[hint["final_gate"]] += 1
        if eligible:
            coal["applied" if applied else "not_applied"] += 1
        if applied:
            source = grouped.get((pid, hint.get("source_request_id")), {})
            firsts = source.get("first_token", [])
            if len(source.get("dispatch", [])) == len(firsts) == 1 and firsts[0].get("engine_index") == rank:
                a, b = firsts[0].get("monotonic_ns"), row.get("monotonic_ns")
                if type(a) is int and type(b) is int:
                    coal["leader_first_token_before_dispatch" if a <= b else "leader_first_token_later"] += 1
        quotes = (row.get("decision") or {}).get("tier_quotes")
        if quotes:
            # A cheaper HBM choice may win even though another rank priced an SSD suffix.
            ssd_quotes = [q for q in quotes if q and q.get("ssd", 0) > 0]
            candidates["dram_quotes"] += sum(1 for q in quotes if q and q.get("dram", 0) > 0)
            candidates["ssd_quotes"] += len(ssd_quotes)
            candidates["requests_with_ssd"] += bool(ssd_quotes)
            candidates["priced_ssd_quotes"] += sum(
                1 for q in ssd_quotes if q.get("expected_ssd", 0) > 0 and q.get("reload_ms", 0) > 0
            )
        quote = quotes[rank] if quotes and type(rank) is int and 0 <= rank < len(quotes) else None
        if quote:
            totals["quoted_requests"] += 1
            totals["shared_floor_selected"] += bool(quote.get("shared_floor_hbm"))
            totals["shared_floor_candidates"] += sum(bool(q.get("shared_floor_hbm")) for q in quotes if q)
            conditional = [
                i
                for i, q in enumerate(quotes)
                if q
                and q.get("shared_floor_hbm")
                and q["expected_tokens"] - q["expected_dram"] - q["expected_ssd"] > 1e-6
            ]
            totals["conditional_candidates"] += len(conditional)
            totals["conditional_selected"] += rank in conditional
            if rank in conditional:
                totals["conditional_expected_local_tokens"] += (
                    quote["expected_tokens"] - quote["expected_dram"] - quote["expected_ssd"]
                )
                totals["conditional_expected_external_tokens"] += (
                    quote["expected_dram"] + quote["expected_ssd"]
                )
            for name in ("hbm", "dram", "ssd"):
                totals["predicted_" + name + "_tokens"] += quote[name]
            totals["mixed_predictions"] += bool(quote["hbm"] and (quote["dram"] or quote["ssd"]))
        finals = events.get("finish", [])
        finish = finals[0] if len(finals) == 1 else {}
        local, external, total = (
            finish.get(k)
            for k in ("actual_local_cached_tokens", "actual_external_cached_tokens", "actual_cached_tokens")
        )
        complete = (
            finish.get("engine_index") == rank
            and not finish.get("engine_error")
            and not finish.get("abort_requested")
        )
        firsts = events.get("first_token", [])
        delay = None
        if complete and len(firsts) == 1 and firsts[0].get("engine_index") == rank:
            start, end = row.get("monotonic_ns"), firsts[0].get("monotonic_ns")
            if type(start) is int and type(end) is int and end >= start:
                delay = (end - start) / 1e6
        # Count partial feedback only when each reported field agrees with the total.
        valid = (
            complete
            and type(total) is int
            and 0 <= total <= row.get("prompt_tokens", 0)
            and all(v is None or type(v) is int and 0 <= v <= total for v in (local, external))
            and (local is None or external is None or local + external == total)
        )
        if active and changed and row.get("explicit_rank") is None and type(rank) is int:
            if not applied:
                basis = (admission or {}).get("candidate_basis")
                if row.get("soft_prefix_home_applied"):
                    totals["soft_prefix_home_redirects"] += 1
                elif basis == "queue_only":
                    totals["queue_only_redirects"] += 1
                    totals["pairwise_queue_redirects"] += admission.get("all_ranks_equal") is False
                elif basis == "pd_balance":
                    totals["pd_balance_redirects"] += 1
            decision = row.get("decision") or {}
            relation = _cache_relation(decision, rank, native)
            queues = decision.get("queue_ms") or []
            saving = None
            if 0 <= rank and max(rank, native) < len(queues):
                a, b = queues[native], queues[rank]
                if all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in (a, b)):
                    saving = a - b
            redirects["coalesced" if applied else "ordinary"].append(
                Redirect(*relation, local if valid else None, external if valid else None, saving, delay)
            )
        if not valid or local is None or external is None:
            totals["unusable_feedback"] += 1
            if applied:
                coal["unknown_feedback"] += 1
            continue
        totals["paired"] += 1
        totals["actual_local_tokens"] += local
        totals["actual_external_tokens"] += external
        totals["mixed_actual"] += bool(local and external)
        if applied:
            depth = hint["matched_depth"]
            target = hint.get("local_target_depth")
            if type(target) is int and 0 < target <= depth:
                coal["local_target_met" if local >= target else "local_target_shortfall"] += 1
                coal["local_target_tokens"] += target
                coal["target_covered_tokens"] += min(local, target)
                coal["text_short_but_target_met"] += target <= local < depth
            else:
                coal["local_target_unavailable"] += 1
            coal["local_met" if local >= depth else "local_shortfall"] += 1
            coal["matched_tokens"] += depth
            coal["covered_tokens"] += min(local, depth)
            coal["total_covered_tokens"] += min(total, depth)
            peer_outcome = "local_met"
            if local < depth:
                peer_outcome = "local_partial" if local else "local_zero"
                coal[peer_outcome] += 1
                local_gaps.append(depth - local)
            if total < depth:
                coal["total_shortfall"] += 1
                total_gaps.append(depth - total)
            coal["external_positive"] += external > 0
        if quote:
            h, d, s = quote["hbm"], quote["dram"], quote["ssd"]
            predicted_mix, actual_mix = (
                bool((h or rank in conditional) and (d or s)),
                bool(local and external),
            )
            if predicted_mix:
                mixed["tp" if actual_mix else "fp"] += 1
            else:
                mixed["fn" if actual_mix else "tn"] += 1
            if h:
                fulfillment["local_met" if local >= h else "local_shortfall"] += 1
            if d or s:
                fulfillment["joint_met" if total >= h + d + s else "joint_shortfall"] += 1
            if external and not (d or s):
                fulfillment["unpredicted_external"] += 1
            if s:
                fulfillment["ssd_predicted"] += 1
                fulfillment["ssd_predicted_external_positive"] += external > 0
        label = "coalesced" if applied else "redirect" if active and changed else row.get("fallback_reason")
        if not label:
            label = "active_other" if active else "native_other"
        item = samples.setdefault(label, dict(local=[], external=[], dispatch_to_first_ms=[]))
        item["local"].append(local)
        item["external"].append(external)
        if delay is not None:
            item["dispatch_to_first_ms"].append(delay)
            if applied:
                peer_delays[peer_outcome].append(delay)
    return dict(
        placement=dict(placements),
        redirect_attribution={
            kind: {
                **_redirect_summary(items),
                "by_relation": {
                    label: _redirect_summary([item for item in items if item.relation == label])
                    for label in sorted({item.relation for item in items})
                },
            }
            for kind, items in redirects.items()
        },
        no_preview_reasons=dict(no_preview),
        original_admission=dict(gates),
        candidate_quotes=dict(candidates),
        coalescing=dict(coal),
        coalescing_local_shortfall_tokens=distribution(local_gaps),
        coalescing_total_shortfall_tokens=distribution(total_gaps),
        coalescing_dispatch_to_first_ms={k: distribution(v) for k, v in peer_delays.items()},
        paired_mixed_confusion=dict(mixed),
        cache=dict(totals),
        fulfillment=dict(fulfillment),
        by_outcome={k: {name: distribution(v) for name, v in item.items()} for k, item in samples.items()},
        scope="Compare dispatch destination with the native preview. same_quote excludes both_cold. "
        "all_ranks_same_quote includes all_ranks_cold. Queue saving is native minus destination estimate. "
        "Feedback and first-token times are observed only for the actual destination. "
        "Physical SSD reads require store traces.",
    )


def claim_fulfillment(rows):
    grouped = {}
    for row in rows:
        if row.get("type") in ("dispatch", "first_token", "finish"):
            grouped.setdefault((row.get("pid"), row.get("request_id")), {}).setdefault(
                row["type"], []
            ).append(row)
    samples = {"met": [], "shortfall": []}
    for events in grouped.values():
        if any(len(events.get(kind, [])) != 1 for kind in ("dispatch", "first_token", "finish")):
            continue
        dispatch, first, finish = (events[kind][0] for kind in ("dispatch", "first_token", "finish"))
        decision, rank, actual = (
            dispatch.get("decision"),
            dispatch.get("dispatch_rank"),
            finish.get("actual_cached_tokens"),
        )
        if (
            not decision
            or type(rank) is not int
            or not 0 <= rank < len(decision.get("matches", []))
            or finish.get("engine_index") != rank
            or first.get("engine_index") != rank
            or finish.get("abort_requested")
            or finish.get("engine_error")
            or type(actual) is not int
            or actual < 0
        ):
            continue
        claim = decision["matches"][rank]
        start, end = dispatch.get("monotonic_ns"), first.get("monotonic_ns")
        if claim <= 0 or type(start) is not int or type(end) is not int or end < start:
            continue
        samples["met" if actual >= claim else "shortfall"].append((claim, actual, (end - start) / 1e6))
    return {
        name: dict(
            requests=len(values),
            claimed_tokens=distribution([v[0] for v in values]),
            actual_cached_tokens=distribution([v[1] for v in values]),
            dispatch_to_first_token_ms=distribution([v[2] for v in values]),
        )
        for name, values in samples.items()
    }


def admission_outcomes(dispatches, finished):
    """Compare dispatch-time claims; the unchosen candidate has no actual-hit oracle."""
    by_id = {}
    for row in finished:
        by_id.setdefault(row["request_id"], []).append(row)
    result = {}
    for row in dispatches:
        reason = row.get("fallback_reason") or row.get("routing_mode", "unknown")
        group = result.setdefault(
            reason,
            {
                "requests": 0,
                "claim_comparisons": 0,
                "all_cold": 0,
                "all_equal_positive": 0,
                "candidate_raw_claim_no_better_than_minimum": 0,
                "candidate_same_as_dispatch": 0,
                "candidate_claim_exceeds_dispatched_claim": 0,
                "estimated_metadata_reuse_tokens_forgone": 0,
                "actual_feedback": [],
                "unusable_feedback": 0,
            },
        )
        group["requests"] += 1
        decision = row.get("decision")
        if decision:
            matches = decision.get("matches", [])
            candidate = (row.get("admission") or {}).get("candidate_rank", decision.get("rank"))
            chosen = row.get("dispatch_rank")
            if (
                type(candidate) is int
                and type(chosen) is int
                and 0 <= candidate < len(matches)
                and 0 <= chosen < len(matches)
            ):
                group["claim_comparisons"] += 1
                group["all_cold"] += max(matches) == 0
                group["all_equal_positive"] += min(matches) == max(matches) > 0
                group["candidate_raw_claim_no_better_than_minimum"] += matches[candidate] <= min(matches)
                group["candidate_same_as_dispatch"] += candidate == chosen
                lost = max(0, matches[candidate] - matches[chosen])
                group["candidate_claim_exceeds_dispatched_claim"] += lost > 0
                group["estimated_metadata_reuse_tokens_forgone"] += lost
        actual = by_id.get(row["request_id"], [])
        if (
            len(actual) == 1
            and not actual[0].get("abort_requested")
            and not actual[0].get("engine_error")
            and actual[0].get("engine_index") == row.get("dispatch_rank")
            and type(actual[0].get("actual_cached_tokens")) is int
            and actual[0]["actual_cached_tokens"] >= 0
        ):
            group["actual_feedback"].append(actual[0]["actual_cached_tokens"])
        else:
            group["unusable_feedback"] += 1
    for group in result.values():
        group["actual_cached_dispatched_tokens"] = distribution(group.pop("actual_feedback"))
    return {
        "by_reason": result,
        "scope": "Forgone reuse is a dispatch-time metadata estimate; only "
        "the dispatched rank has real cached-token feedback. No per-request causal or unchosen-hit claim.",
    }


def locality_profile(dispatches, *, include_admission_fallbacks=False):
    """Describe visible cache asymmetry; unchosen ranks have no actual usage oracle."""
    valid = [
        r
        for r in dispatches
        if r.get("decision")
        and (
            not r.get("fallback_reason")
            or include_admission_fallbacks
            and r.get("fallback_reason") in ADMISSION_REASONS
        )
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
            "visibility_categories": {
                name: counts[legacy]
                for legacy, name in (
                    ("all_cold", "no_visible_reuse"),
                    ("partial_hot_some_cold", "partial_visible_reuse_some_zero"),
                    ("all_positive_equal", "all_visible_equal_positive"),
                    ("all_positive_unequal", "all_visible_unequal_positive"),
                )
            },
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
            "Legacy all_cold means zero index claims, not physical cache absence. Falling partial_hot "
            "with rising all_cold is not evidence of replication to all ranks. "
            "Use fresh exact shadow on real traffic to estimate opportunity without changing native dispatch."
        ),
    }


def reconcile_visibility(dispatches, finished, *, include_admission_fallbacks=False):
    by_id = {}
    for row in finished:
        by_id.setdefault((row.get("pid"), row["request_id"]), []).append(row)
    samples = []
    eligible = 0
    for row in dispatches:
        decision = row.get("decision")
        if (
            not decision
            or row.get("bypass")
            or row.get("fallback_reason")
            and not (include_admission_fallbacks and row["fallback_reason"] in ADMISSION_REASONS)
        ):
            continue
        eligible += 1
        endings = by_id.get((row.get("pid"), row["request_id"]), [])
        if len(endings) != 1:
            continue
        finish = endings[0]
        rank = row["dispatch_rank"]
        matches = decision.get("matches", [])
        if (
            finish.get("abort_requested")
            or finish.get("engine_error")
            or finish.get("engine_index") != rank
            or not 0 <= rank < len(matches)
            or type(finish.get("actual_cached_tokens")) is not int
        ):
            continue
        samples.append((matches[rank], finish["actual_cached_tokens"], max(matches) == 0))
    zero = [(claim, actual, empty) for claim, actual, empty in samples if claim == 0]
    no_visible = [actual for _, actual, empty in samples if empty]
    return {
        "eligible_decisions": eligible,
        "paired_backend_feedback": len(samples),
        "unusable_or_missing_feedback": eligible - len(samples),
        "selected_zero_claim_requests": len(zero),
        "selected_zero_claim_with_actual_hit": sum(actual > 0 for _, actual, _ in zero),
        "selected_zero_claim_actual_hit_tokens": sum(actual for _, actual, _ in zero),
        "no_visible_reuse_requests": len(no_visible),
        "no_visible_reuse_with_actual_hit": sum(actual > 0 for actual in no_visible),
        "no_visible_reuse_actual_hit_fraction": (
            sum(actual > 0 for actual in no_visible) / len(no_visible) if no_visible else None
        ),
        "actual_minus_selected_claim_tokens": distribution([actual - claim for claim, actual, _ in samples]),
        "scope": (
            "Actual cached tokens verify only the dispatched rank. Zero claims with positive actual cache "
            "show discovery under-visibility; causes can include forgotten metadata, unobserved endpoints "
            "or legitimate discovery coverage limits. This alone does not identify the cause."
        ),
    }


def benchmark_discovery_delta(summary):
    before, after = (summary.get(k) or {} for k in ("router_status_before", "router_status_after"))
    if not before or not after or before.get("pid") != after.get("pid"):
        raise ValueError("benchmark summary needs before/after status from the same API process")
    a, b = (status.get("discovery", {}).get("counters", {}) for status in (before, after))
    delta = {name: b.get(name, 0) - a.get(name, 0) for name in sorted(set(a) | set(b))}
    if any(count < 0 for count in delta.values()):
        raise ValueError("discovery counters reset within benchmark interval")
    return {
        "pid": before.get("pid"),
        "elapsed_s": summary.get("elapsed_s"),
        "counter_delta": delta,
        "scope": (
            "Before/after cumulative counters, including pre-0.6.2 invalidations; no per-clear timestamps"
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--output", default="results/router_profile.json")
    parser.add_argument("--pid", type=int, help="Limit analysis to one API process")
    parser.add_argument("--benchmark-summary", help="Read discovery counter deltas from this trial's summary")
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
    if args.benchmark_summary:
        result["benchmark_discovery"] = benchmark_discovery_delta(
            json.loads(Path(args.benchmark_summary).read_text(encoding="utf-8"))
        )
        if result.get("pids") and result["pids"] != [result["benchmark_discovery"]["pid"]]:
            raise ValueError("select the benchmark's API --pid; journal and summary process differ")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
