"""Read-only vLLM 0.30 before/after token audit for one isolated benchmark.

Use API /metrics (Prometheus text), never the MemCache key/get counters.
Queries describe scheduler lookups. Prompt sources and journal finishes describe
realized prefill. Two snapshots alone cannot exclude resets between scrapes.
"""

import argparse
import json
import math
from pathlib import Path

from prometheus_client.parser import text_string_to_metric_families

COUNTERS = {
    "vllm:prefix_cache_queries": "local_queries",
    "vllm:prefix_cache_hits": "local_hits",
    "vllm:external_prefix_cache_queries": "external_queries",
    "vllm:external_prefix_cache_hits": "external_hits",
    "vllm:prompt_tokens": "prompt_tokens",
    "vllm:prompt_tokens_cached": "cached_tokens",
}
SOURCES = {"local_compute", "local_cache_hit", "external_kv_transfer"}
EXTERNAL = {"external_queries", "external_hits"}


def parse(text, workers, external):
    values = [{} for _ in range(workers)]
    required = {"local_queries", "local_hits", "prompt_tokens"}
    identity = set()
    started = None
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            name, value, labels = sample.name.removesuffix("_total"), sample.value, sample.labels
            if name == "process_start_time_seconds":
                if started is not None or not math.isfinite(value) or value <= 0:
                    raise ValueError("ambiguous process start")
                started = value
                continue
            if name == "vllm:prompt_tokens_by_source":
                field = labels.get("source")
                if field not in SOURCES:
                    raise ValueError("unknown prompt token source")
                required.update(SOURCES)
            elif name in COUNTERS:
                field = COUNTERS[name]
                required.add(field)
            else:
                continue
            rank = labels.get("engine", "")
            if not rank.isdecimal() or int(rank) >= workers or str(int(rank)) != rank:
                raise ValueError(f"{name} missing or invalid engine label")
            identity.add(labels.get("model_name"))
            if field in values[int(rank)]:
                raise ValueError(f"duplicate {field} for rank {rank}")
            if not 0 <= value < 2**53 or value != int(value) or family.type not in ("counter", "unknown"):
                raise ValueError(f"invalid token counter {name} rank {rank}")
            values[int(rank)][field] = int(value)
    if external or required & EXTERNAL:
        required.update(EXTERNAL)
    for rank, row in enumerate(values):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"rank {rank} missing {sorted(missing)}")
    if len(identity) != 1:
        raise ValueError("inconsistent model labels")
    return values, (identity.pop(), started)


def summarize(row):
    result = row.copy()
    for key in ("local", "external"):
        queries = row.get(key + "_queries")
        hits = row.get(key + "_hits")
        if queries is not None and hits > queries:
            raise ValueError(f"{key} hits exceed queries")
        result[key + "_hit_fraction"] = hits / queries if queries else None
    if "local_compute" in row and sum(row[k] for k in SOURCES) != row["prompt_tokens"]:
        raise ValueError("prompt token source sum differs")
    if "cached_tokens" in row:
        if row["cached_tokens"] > row["prompt_tokens"] or (
            "local_compute" in row and row["cached_tokens"] + row["local_compute"] != row["prompt_tokens"]
        ):
            raise ValueError("inconsistent cached prompt tokens")
        result["cached_prompt_fraction"] = (
            row["cached_tokens"] / row["prompt_tokens"] if row["prompt_tokens"] else None
        )
    return result


def journal_totals(rows, status, workers, requests, length, external):
    """Require one settled API epoch with complete per-request feedback."""
    counts = status["counters"]
    progress = status.get("engine_progress") or []
    if progress and len(progress) != workers:
        raise ValueError("worker count differs from API engine views")
    for rank, view in enumerate(progress):
        registry = view.get("registry") or {}
        recovery = registry.get("receive_recovery") or {}
        guard = registry.get("offload_lookup_guard") or {}
        if recovery.get("failures") or recovery.get("pending") or guard.get("rejected_plans"):
            raise ValueError(f"rank {rank} had a failed receive or rejected load plan in this epoch")
    sampled = status.get("cache_pressure", {}).get("metrics", {})
    for field in ("prefix_hits", "prefix_queries"):
        if any(sampled.get(field, {}).get("counter_resets", [])):
            raise ValueError(f"sampled {field} reset during API epoch")
    if (
        requests <= 0
        or not rows
        or rows[0]["type"] != "start"
        or sum(row["type"] == "start" for row in rows) != 1
        or any(row["pid"] != status["pid"] for row in rows)
        or rows[0]["config_sha256"] != status["config_sha256"]
        or not abs(rows[0]["time"] - status["started_at"]) <= 1
        or any(status[k] != 0 for k in ("pending_tracking", "reservation_count", "journal_queued"))
        or status.get("last_error") is not None
        or any(
            counts.get(k, 0)
            for k in ("journal_dropped", "send_failed", "tracking_expired", "actual_rank_mismatch")
        )
        or counts["dispatches"] != requests
        or counts["finished"] != requests
    ):
        raise ValueError("journal/status epoch, counts or settlement differ")
    result = [dict(prompt_tokens=0, local_cache_hit=0, external_kv_transfer=0) for _ in range(workers)]
    seen, pending = set(), {}
    for row in rows:
        if row["type"] not in ("dispatch", "finish"):
            continue
        rid = row["request_id"]
        if row["type"] == "dispatch":
            if rid in seen:
                raise ValueError("duplicate request")
            seen.add(rid)
            pending[rid] = row
            continue
        entry = pending.pop(rid, None)
        rank, local, remote, total = (
            row["engine_index"],
            row["actual_local_cached_tokens"],
            row["actual_external_cached_tokens"],
            row["actual_cached_tokens"],
        )
        if (
            entry is None
            or type(rank) is not int
            or rank not in range(workers)
            or type(entry["dispatch_rank"]) is not int
            or rank != entry["dispatch_rank"]
            or row.get("dispatch_rank", rank) != rank
            or row.get("first_token_seen", True) is not True
            or row["abort_requested"] is not False
            or row["engine_error"] is not False
            or type(row["generated_tokens"]) is not int
            or row["generated_tokens"] != length
            or any(type(t) is not int or t < 0 for t in (local, remote, total, entry["prompt_tokens"]))
            or local + remote != total
            or total > entry["prompt_tokens"]
            or (not external and remote)
        ):
            raise ValueError(f"invalid lifecycle, output length or cached token split for {rid}")
        result[rank]["prompt_tokens"] += entry["prompt_tokens"]
        result[rank]["local_cache_hit"] += local
        result[rank]["external_kv_transfer"] += remote
    if pending or len(seen) != requests:
        raise ValueError("missing requests or incomplete journal")
    return result


def audit(
    before,
    after,
    *,
    workers,
    external,
    journal=None,
    status=None,
    requests=None,
    output_tokens_per_request=512,
    strict_reconciliation=False,
):
    if workers <= 0 or output_tokens_per_request <= 0:
        raise ValueError("workers and output length must be positive")
    if (journal is None) != (status is None) or (journal is None) != (requests is None):
        raise ValueError("provide journal, status and requests together")
    start, identity = parse(before, workers, external)
    end, final_identity = parse(after, workers, external)
    if identity != final_identity or start[0].keys() != end[0].keys():
        raise ValueError("metric set, model or process changed between scrapes")
    feedback = None
    if journal is not None:
        feedback = journal_totals(journal, status, workers, requests, output_tokens_per_request, external)
    warnings, deltas = [], []
    if feedback is None and "local_cache_hit" not in start[0]:
        warnings.append("no prompt sources or paired journal to reconcile lookup counts")
    for rank, (old, new) in enumerate(zip(start, end)):
        row = {k: new[k] - old[k] for k in old}
        if any(n < 0 for n in row.values()):
            raise ValueError(f"counter reset on rank {rank}")
        if not external and any(row.get(k) for k in (*EXTERNAL, "external_kv_transfer")):
            raise ValueError(f"external activity on disabled rank {rank}")
        if feedback:
            for field, observed in feedback[rank].items():
                if field in row and observed != row[field]:
                    raise ValueError(f"journal and prefill counters differ on rank {rank}: {field}")
            cached = feedback[rank]["local_cache_hit"] + feedback[rank]["external_kv_transfer"]
            if "cached_tokens" in row and row["cached_tokens"] != cached:
                raise ValueError(f"cached prompt and journal totals differ on rank {rank}")
        for source, counter in (("local_cache_hit", "local_hits"), ("external_kv_transfer", "external_hits")):
            actual = feedback[rank][source] if feedback else row.get(source)
            if actual is not None and actual != row.get(counter, 0):
                warnings.append(f"rank {rank} {counter} lookup {row[counter]} differs from prefill {actual}")
        deltas.append(row)
    total = {k: sum(row[k] for row in deltas) for k in start[0]}
    if not total["prompt_tokens"]:
        raise ValueError("empty prompt interval")
    return dict(
        passed=not (strict_reconciliation and warnings),
        warnings=warnings,
        external_enabled=external,
        unit="tokens",
        model=identity[0],
        process_start_time_seconds=identity[1],
        per_rank=[dict(engine=rank, **summarize(row)) for rank, row in enumerate(deltas)],
        totals=summarize(total),
        journal_per_rank=feedback,
        scope=__doc__,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output", "journal", "status"):
        parser.add_argument("--" + name, type=Path, required=name in ("before", "after", "output"))
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--external", choices=("enabled", "disabled"), required=True)
    parser.add_argument("--requests", type=int)
    parser.add_argument("--output-tokens-per-request", type=int, default=512)
    parser.add_argument("--strict-reconciliation", action="store_true")
    args = parser.parse_args()
    try:
        report = audit(
            args.before.read_text(encoding="utf-8"),
            args.after.read_text(encoding="utf-8"),
            workers=args.workers,
            external=args.external == "enabled",
            journal=[
                json.loads(line)
                for line in args.journal.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if args.journal
            else None,
            status=json.loads(args.status.read_text(encoding="utf-8")) if args.status else None,
            requests=args.requests,
            output_tokens_per_request=args.output_tokens_per_request,
            strict_reconciliation=args.strict_reconciliation,
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        report = dict(passed=False, error=str(exc))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
