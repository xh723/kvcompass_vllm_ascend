"""Audit existing AISBench metrics/layout/journal artifacts; no inference or benchmark execution."""

import argparse
import json
from pathlib import Path

from analyze_router_log import analyze, distribution

from kvcompass_ascend.cache_pressure import metrics_pair
from kvcompass_ascend.layout import parse_layouts


def capacity_assessment(layouts, context_tokens, concurrency):
    result = {}
    for rank, layout in layouts.items():
        capacity = layout.get("capacity", {})
        points = sorted(capacity.get("contexts", []), key=lambda p: p["context_tokens"])
        lower = [p for p in points if p["context_tokens"] <= context_tokens]
        upper = [p for p in points if p["context_tokens"] >= context_tokens]
        result[str(rank)] = {
            "available": capacity.get("available", False) and bool(upper),
            "requested_context_tokens": context_tokens,
            "equal_split_client_inflight": concurrency / len(layouts),
            "lower_context_point": lower[-1] if lower else None,
            "upper_context_point": upper[0] if upper else None,
        }
    return {
        "per_rank": result,
        "scope": "Context points bracket a scenario, not measured residency. Client inflight includes "
        "queued requests; sharing and partial prefill change physical demand. "
        "Full-trial input sum is not a working set.",
    }


def lookup_assessment(text, rows):
    lookups = []
    for line in text.splitlines():
        if "KVCOMPASS_CACHE_LOOKUP " in line:
            row, _ = json.JSONDecoder().raw_decode(line.split("KVCOMPASS_CACHE_LOOKUP ", 1)[1])
            lookups.append(row)
    dispatches = {r["request_id"]: r for r in rows if r.get("type") == "dispatch"}
    pairs, mismatches, invalid_order = {}, 0, 0
    for lookup in lookups:
        dispatch = dispatches.get(lookup.get("request_id"))
        if not dispatch:
            continue
        if lookup.get("rank") != dispatch.get("dispatch_rank"):
            mismatches += 1
            continue
        if type(lookup.get("monotonic_ns")) is not int or lookup["monotonic_ns"] < dispatch.get(
            "monotonic_ns", 0
        ):
            invalid_order += 1
            continue
        pairs.setdefault(lookup["request_id"], []).append(lookup)
    samples = []
    for identity, events in pairs.items():
        events.sort(key=lambda row: row["monotonic_ns"])
        dispatch, first, last = dispatches[identity], events[0], events[-1]
        matches = (dispatch.get("decision") or {}).get("matches", [])
        rank = dispatch["dispatch_rank"]
        samples.append(
            dict(
                request_id=identity,
                rank=rank,
                claimed_tokens=matches[rank] if len(matches) > rank else None,
                api_to_first_lookup_ms=(first["monotonic_ns"] - dispatch["monotonic_ns"]) / 1e6,
                first_cached_tokens=first["cached_tokens"],
                last_cached_tokens=last["cached_tokens"],
                maximum_shared_prefix_boundary=max(event["shared_prefix_boundary"] for event in events),
            )
        )
    return {
        "available": bool(lookups),
        "observations": len(lookups),
        "paired_requests": len(samples),
        "rank_mismatches": mismatches,
        "invalid_clock_or_order": invalid_order,
        "api_to_first_lookup_ms": distribution([r["api_to_first_lookup_ms"] for r in samples]),
        "claimed_but_first_lookup_zero": sum(
            (r["claimed_tokens"] or 0) > 0 and r["first_cached_tokens"] == 0 for r in samples
        ),
        "positive_first_lookup_became_zero": sum(
            r["first_cached_tokens"] > 0 and r["last_cached_tokens"] == 0 for r in samples
        ),
        "group_divergence_observations": sum(
            row["shared_prefix_boundary"] > row["cached_tokens"] for row in lookups
        ),
        "samples": samples,
        "scope": "Same-host API dispatch vs actual engine lookup, possibly retried before allocation. "
        "Unchanged retries are suppressed; this is not another lookup or independent per-group hit oracle.",
    }


def run(args):
    if bool(args.metrics_before) != bool(args.metrics_after):
        raise ValueError("provide both saved metrics endpoints or neither")
    result = {"input_valid": True, "inference_executed": False}
    backend_text = ""
    rows = []
    if args.layout_log:
        backend_text = Path(args.layout_log).read_text(encoding="utf-8")
        if "KVCOMPASS_LAYOUT " in backend_text:
            layouts = parse_layouts(backend_text, args.workers)
            result["layouts"] = layouts
            result["capacity"] = capacity_assessment(
                layouts, args.prompt_tokens + args.output_tokens, args.concurrency
            )
        else:
            result["capacity"] = {
                "available": False,
                "reason": "no KVCOMPASS_LAYOUT; native A0 may be uninstrumented",
            }
    if args.metrics_before:
        result["metrics_interval"] = metrics_pair(
            Path(args.metrics_before).read_text(encoding="utf-8"),
            Path(args.metrics_after).read_text(encoding="utf-8"),
            args.workers,
        )
    if args.status:
        status = json.loads(Path(args.status).read_text(encoding="utf-8"))
        result["runtime_pressure"] = status.get(
            "cache_pressure", {"available": False, "reason": "older status"}
        )
        result["runtime_discovery"] = status.get("discovery")
    if args.journal:
        rows = [
            json.loads(line)
            for line in Path(args.journal).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len({r.get("pid") for r in rows}) != 1:
            raise ValueError("select a journal with exactly one API process")
        if args.status and next(iter({r.get("pid") for r in rows})) != status.get("pid"):
            raise ValueError("journal/status API epochs differ")
        profile = analyze(rows)
        result["journal"] = {
            key: profile.get(key)
            for key in (
                "dispatches",
                "native_choice",
                "candidate_cache_locality",
                "candidate_backend_visibility",
                "selected_reuse_claims_with_feedback",
                "selected_reuse_shortfalls",
                "phase_pressure",
                "admission",
                "cache_claim_fulfillment",
            )
        }
    if backend_text:
        result["engine_lookup"] = lookup_assessment(backend_text, rows)
    result["interpretation"] = (
        "Low actual reuse alone does not distinguish capacity eviction, checkpoint geometry, discovery loss "
        "or a workload without surviving asymmetric prefixes. No automatic root-cause or performance verdict."
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("layout-log", "metrics-before", "metrics-after", "journal", "status"):
        parser.add_argument("--" + flag)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prompt-tokens", type=int, default=32768)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not (
        1 <= args.workers <= 16 and args.prompt_tokens > 0 and args.output_tokens > 0 and args.concurrency > 0
    ):
        parser.error("invalid workers/length/concurrency")
    if not any((args.layout_log, args.metrics_before, args.journal, args.status)):
        parser.error("provide existing artifacts to audit")
    result = run(args)
    target = Path(args.output)
    if target.exists():
        raise ValueError("output already exists; use a new path")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
