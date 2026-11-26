"""Offline temporal overlap: dispatch, observed first token, finish and actual lookup are distinct."""

import json
from collections import Counter, defaultdict

from .layout import parse_layouts
from .trace_correlation import correlate_engine_records


def replay_relation(shared, prompt_tokens, alignment):
    """Coarse, ordinary non-speculative replay geometry, not proof of a saved state."""
    endpoint = (prompt_tokens - 1) // alignment * alignment
    return dict(
        prompt_tokens=prompt_tokens,
        replay_endpoint_tokens=endpoint,
        shared_minus_replay_tokens=shared - endpoint,
        shared_over_prompt=shared / prompt_tokens,
        relation="at_replay_endpoint"
        if shared == endpoint
        else ("before_replay_endpoint" if shared < endpoint else "after_replay_endpoint"),
    )


def augment(report, cfg, rows, backend_text=None):
    dispatches = {r["request_id"]: r for r in rows if r.get("type") == "dispatch"}
    phases = {kind: defaultdict(list) for kind in ("first_token", "finish")}
    for row in rows:
        if row.get("type") in phases:
            phases[row["type"]][row["request_id"]].append(row)
    lookups, lookup_scope = {}, {"available": False, "reason": "backend log not provided"}
    if backend_text is not None:
        layouts, records = parse_layouts(backend_text, cfg.workers), []
        for line in backend_text.splitlines():
            if "KVCOMPASS_CACHE_LOOKUP " in line:
                value, _ = json.JSONDecoder().raw_decode(line.split("KVCOMPASS_CACHE_LOOKUP ", 1)[1])
                records.append(value)
        pairs, _, exclusions = correlate_engine_records(records, rows, layouts)
        lookups = {rid: values[0] for rid, values in pairs.items()}
        lookup_scope = dict(available=bool(pairs), associated_requests=len(pairs), exclusions=exclusions)
    history, invalid_first = [], 0
    for sample in report["samples"]:
        rid = sample["request_id"]
        dispatch = dispatches[rid]
        ns, rank = dispatch["monotonic_ns"], dispatch["dispatch_rank"]
        prefixes = {tuple(p) for p in dispatch["prefix_sketch"]["prefixes"]}
        peers = []
        for old in history:
            depth = max((p[0] for p in prefixes & old["prefixes"]), default=0)
            if depth:
                peers.append({**old, "shared_tokens": depth})

        def ready_at(point, phase):
            if point is None:
                return None
            result = [0] * cfg.workers
            for peer in peers:
                observed = peer[phase]
                if observed is not None and observed <= point:
                    r = peer["rank"]
                    result[r] = max(result[r], peer["shared_tokens"])
            return result

        prior = sample["shared_with_prior_arrivals_aligned_tokens"]
        alignment = dispatch["prefix_sketch"]["alignment"]
        best = [p for p in peers if p["shared_tokens"] == prior]
        known_first = [p["first_token_ns"] for p in best if p["first_token_ns"] is not None]
        lookup = lookups.get(rid, {})
        lookup_ns = lookup.get("start_monotonic_ns")
        sample.update(
            prior_first_token_at_dispatch_per_rank=ready_at(ns, "first_token_ns"),
            prior_first_token_at_lookup_per_rank=ready_at(lookup_ns, "first_token_ns"),
            prior_finish_at_lookup_per_rank=ready_at(lookup_ns, "finish_ns"),
            first_lookup_start_ns=lookup_ns,
            first_actual_cached_tokens=lookup.get("cached_tokens"),
            first_single_group_boundary_hint=lookup.get("shared_prefix_boundary"),
            selected_rank=rank,
            best_shared_predecessors=[
                dict(
                    request_id=p["request_id"],
                    rank=p["rank"],
                    first_token_ns=p["first_token_ns"],
                    finish_ns=p["finish_ns"],
                    **replay_relation(prior, p["prompt_tokens"], alignment),
                )
                for p in best
            ],
            observed_wait_for_best_first_token_ms=(
                max(0, min(known_first) - ns) / 1e6 if known_first else None
            ),
        )
        first_ns, finish_ns = None, None
        fs, ts = phases["finish"][rid], phases["first_token"][rid]
        if len(fs) == 1 and not fs[0].get("abort_requested") and not fs[0].get("engine_error"):
            if fs[0].get("engine_index") == rank and fs[0]["monotonic_ns"] >= ns:
                finish_ns = fs[0]["monotonic_ns"]
        if ts:
            if (
                len(ts) == 1
                and finish_ns is not None
                and ts[0].get("engine_index") == rank
                and ns <= ts[0]["monotonic_ns"] <= finish_ns
            ):
                first_ns = ts[0]["monotonic_ns"]
            else:
                invalid_first += 1
        history.append(
            dict(
                request_id=rid,
                rank=rank,
                prompt_tokens=dispatch["prompt_tokens"],
                prefixes=prefixes,
                first_token_ns=first_ns,
                finish_ns=finish_ns,
            )
        )

    def ready_count(key):
        return sum(max(r[key] or [0]) > 0 for r in report["samples"])

    def best_ready_count(key):
        return sum(
            r["shared_with_prior_arrivals_aligned_tokens"] > 0
            and max(r[key] or [0]) >= r["shared_with_prior_arrivals_aligned_tokens"]
            for r in report["samples"]
        )

    report.update(
        revision=3,
        lookup_association=lookup_scope,
        invalid_or_nonunique_first_token_requests=invalid_first,
        prior_first_token_before_dispatch_shared_requests=ready_count(
            "prior_first_token_at_dispatch_per_rank"
        ),
        prior_first_token_before_lookup_shared_requests=(
            ready_count("prior_first_token_at_lookup_per_rank") if lookups else None
        ),
        prior_finish_before_lookup_shared_requests=(
            ready_count("prior_finish_at_lookup_per_rank") if lookups else None
        ),
        best_shared_first_token_before_dispatch_requests=best_ready_count(
            "prior_first_token_at_dispatch_per_rank"
        ),
        best_shared_first_token_before_lookup_requests=(
            best_ready_count("prior_first_token_at_lookup_per_rank") if lookups else None
        ),
    )
    # Request counts are disjoint; peer counts can exceed requests when several peers tie.
    relations, colocated_zero = Counter(), Counter()
    for sample in report["samples"]:
        peers = sample["best_shared_predecessors"]
        if not peers:
            continue
        relations["requests"] += 1
        relations[
            "any_exact_replay_endpoint"
            if any(p["relation"] == "at_replay_endpoint" for p in peers)
            else "no_exact_replay_endpoint"
        ] += 1
        local_ready = [
            p
            for p in peers
            if p["rank"] == sample["selected_rank"]
            and p["first_token_ns"] is not None
            and sample["first_lookup_start_ns"] is not None
            and p["first_token_ns"] <= sample["first_lookup_start_ns"]
        ]
        if local_ready and sample["first_actual_cached_tokens"] == 0:
            colocated_zero["requests"] += 1
            colocated_zero[
                "any_exact_replay_endpoint"
                if any(p["relation"] == "at_replay_endpoint" for p in local_ready)
                else "no_exact_replay_endpoint"
            ] += 1
    report["coarse_replay_geometry"] = dict(
        shared_requests=dict(relations),
        ready_colocated_zero_hit_requests=dict(colocated_zero),
        scope="Ordinary non-speculative L-1 replay floor only. Near-end percentages do not establish "
        "boundary equality. Exact equality plus a miss still needs group/retirement/publication evidence; "
        "first token does not pin an endpoint. Missing text signatures exclude a request.",
    )
    report["scope"] += (
        " Legacy completions means whole-request finish BEFORE API dispatch. Observed first token is a "
        "conservative prefill-completion signal, not proof of a matching Mamba checkpoint or residency. "
        "Future first-token times describe old execution only, not a waiting-policy prediction. "
        "Missing/invalid phases or lookup evidence do not prove unfinished physical prefill."
        " A still-running predecessor pins neither every intermediate Mamba checkpoint nor all reusable "
        "prefix endpoints. A single-group boundary is not a jointly valid hybrid cache hit."
    )
    return report
