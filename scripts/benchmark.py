"""Poisson arrivals; report client waiting separately and never label it engine queue time."""

import argparse
import asyncio
import hashlib
import json
import math
import random
import time
import uuid
from collections import Counter
from pathlib import Path

import httpx

from kvcompass_ascend.service import ResponseObserver


class TimedObserver(ResponseObserver):
    """SSE text-event intervals are transport observations, not per-token ITL."""

    def __init__(self):
        super().__init__()
        self.text_times = []
        self.saw_done, self.tail = False, b""

    def feed(self, data):
        self.saw_done |= b"data: [DONE]" in self.tail + data
        self.tail = (self.tail + data)[-32:]
        super().feed(data)

    def object(self, obj):
        super().object(obj)
        if not isinstance(obj, dict):
            return
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or choice.get("message") or {}
            if choice.get("text") or any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
                self.text_times.append(time.perf_counter())
                break


def local_status(path):
    try:
        status = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("cannot read in-process --status-file") from exc
    if time.time() - status.get("updated_at", 0) > 5 or status.get("closed"):
        raise RuntimeError("in-process status is stale or closed")
    return status


def correlate(records, journal, pid):
    import re

    ids = {r["client_request_id"]: r for r in records}
    seen, finished = Counter(), Counter()
    for line in Path(journal).read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("pid") != pid:
            continue
        matches = set(re.findall(r"[0-9a-f]{32}", str(event.get("external_request_id")))) | set(
            re.findall(r"[0-9a-f]{32}", str(event.get("request_id")))
        )
        for rid in matches & ids.keys():
            row = ids[rid]
            if event["type"] == "dispatch":
                seen[rid] += 1
                decision = event.get("decision") or {}
                row.update(
                    engine_request_id=event["request_id"],
                    prefix_learning=event.get("prefix_learning"),
                    native_lb=event.get("load_snapshot", {}).get("native_lb"),
                    dp_rank=event["dispatch_rank"],
                    routing_mode=event.get("routing_mode"),
                    fallback_reason=event.get("fallback_reason"),
                    selection_us=event.get("shadow_us"),
                    selection_stages=event.get("timing_us"),
                    capacity_price=decision.get("capacity_price"),
                    effective_belief=decision.get("effective_belief"),
                    cache_matches_per_rank=decision.get("matches"),
                    estimated_queue_ms_per_rank=decision.get("queue_ms"),
                    claimed_cached_tokens=(decision.get("matches") or [0] * 16)[event["dispatch_rank"]],
                )
            elif event["type"] == "finish":
                finished[rid] += 1
                row.update(
                    engine_index=event["engine_index"], engine_cached_tokens=event.get("actual_cached_tokens")
                )
    return {
        "dispatch_coverage": sum(seen[rid] == 1 for rid in ids) / len(ids),
        "finish_coverage": sum(finished[rid] == 1 for rid in ids) / len(ids),
        "duplicates": sum(n > 1 for n in seen.values()) + sum(n > 1 for n in finished.values()),
        "rank_mismatches": sum(
            r.get("engine_index") != r.get("dp_rank") for r in records if "engine_index" in r
        ),
    }


async def router_status(client):
    try:
        response = await client.get("/status", timeout=5)
        if response.status_code == 200 and isinstance(response.json().get("discovery"), dict):
            return response.json()
    except (httpx.HTTPError, ValueError, AttributeError):
        pass
    return None


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * p
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def request_balance(ranks):
    known = [str(r) for r in ranks if r is not None]
    counts = Counter(known)
    shares = sorted((n / len(known) for n in counts.values()), reverse=True) if known else []
    return {
        "known_requests": len(known),
        "total_requests": len(ranks),
        "max_share": shares[0] if shares else None,
        "top_two_share": sum(shares[:2]) if shares else None,
        "hhi": sum(s * s for s in shares) if shares else None,
        "scope": (
            "Observed request distribution only; not execution work or GPU load. Unknown ranks stay unknown."
        ),
    }


async def run(args):
    if args.rate <= 0 or args.concurrency <= 0:
        raise ValueError("rate/concurrency must be positive")
    ttft_slo, e2e_slo = getattr(args, "slo_ttft_ms", None), getattr(args, "slo_e2e_ms", None)
    if (ttft_slo is None) != (e2e_slo is None) or any(
        not math.isfinite(v) or v <= 0 for v in (ttft_slo, e2e_slo) if v is not None
    ):
        raise ValueError("provide both positive finite --slo-ttft-ms and --slo-e2e-ms")
    workload = [json.loads(line) for line in Path(args.workload).read_text(encoding="utf-8").splitlines()]
    if not workload:
        raise ValueError("empty workload")
    status_file, journal = getattr(args, "status_file", None), getattr(args, "journal", None)
    if journal and not status_file:
        raise ValueError("--journal requires --status-file for PID correlation")
    rng = random.Random(args.seed)
    semaphore = asyncio.Semaphore(args.concurrency)
    records = []
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(
        base_url=args.url,
        timeout=args.timeout,
        trust_env=False,
        limits=httpx.Limits(max_connections=args.concurrency),
    ) as client:
        before = local_status(status_file) if status_file else await router_status(client)
        if getattr(args, "expect_mode", None) and (not before or before.get("mode") != args.expect_mode):
            raise RuntimeError("in-process mode does not match --expect-mode")
        if args.expect_policy and (not before or before.get("policy") != args.expect_policy):
            raise RuntimeError("router policy does not match --expect-policy")
        if args.expect_index and (not before or before.get("index_backend") != args.expect_index):
            raise RuntimeError("router index does not match --expect-index")
        start = time.perf_counter()
        started_at_unix = time.time()
        with output.open("w", encoding="utf-8") as stream:

            async def one(index, body, planned):
                await asyncio.sleep(max(0, planned - time.perf_counter()))
                observer = TimedObserver()
                row = {
                    "request": index,
                    "failed": True,
                    "dp_rank": None,
                    "ttft_ms": None,
                    "client_request_id": uuid.uuid4().hex,
                    "planned_offset_s": max(0, planned - start),
                }
                try:
                    async with semaphore:
                        sent = time.perf_counter()
                        row["sent_offset_s"] = sent - start
                        row["client_queue_ms"] = max(0, (sent - planned) * 1000)
                        body = {
                            **body,
                            "stream": True,
                            "stream_options": {"include_usage": True},
                            "request_id": row["client_request_id"],
                        }
                        endpoint = "/v1/chat/completions" if "messages" in body else "/v1/completions"
                        async with client.stream("POST", endpoint, json=body) as response:
                            row["status"] = response.status_code
                            row["dp_rank"] = response.headers.get("X-KVCompass-DP-Rank")
                            row["request_id"] = response.headers.get("X-Request-Id")
                            row["router_version"] = response.headers.get("X-KVCompass-Version")
                            row["proxy_timing_ms"] = {
                                name: float(response.headers[header])
                                for name, header in (
                                    ("pre_dispatch", "X-KVCompass-Pre-Dispatch-Ms"),
                                    ("tokenize", "X-KVCompass-Tokenize-Ms"),
                                    ("decision", "X-KVCompass-Decision-Ms"),
                                )
                                if header in response.headers
                            }
                            response.raise_for_status()
                            async for chunk in response.aiter_bytes():
                                observer.feed(chunk)
                            if observer.first_token_at is not None:
                                row["ttft_ms"] = (observer.first_token_at - sent) * 1000
                                row["arrival_ttft_ms"] = (observer.first_token_at - planned) * 1000
                            row["failed"] = (
                                observer.first_token_at is None or observer.error or not observer.saw_done
                            )
                            if observer.error:
                                row["error"] = "upstream_stream_error"
                            row["cached_tokens"] = observer.cached
                            row["usage"] = observer.usage
                            row["text_event_gaps_ms"] = [
                                (b - a) * 1000 for a, b in zip(observer.text_times, observer.text_times[1:])
                            ]
                except (httpx.HTTPError, ValueError) as exc:
                    row["error"] = type(exc).__name__
                row["arrival_e2e_ms"] = (time.perf_counter() - planned) * 1000
                row["e2e_ms"] = (time.perf_counter() - sent) * 1000 if "client_queue_ms" in row else None
                row["completion_offset_s"] = time.perf_counter() - start
                records.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()

            planned = start
            jobs = []
            for index, body in enumerate(workload):
                if index:
                    planned += rng.expovariate(args.rate)
                jobs.append(asyncio.create_task(one(index, body, planned)))
            await asyncio.gather(*jobs)
        elapsed = time.perf_counter() - start
        finished_at_unix = time.time()
        if status_file:
            ended = time.time()
            deadline = time.monotonic() + 5
            after = local_status(status_file)
            while after["updated_at"] < ended and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
                after = local_status(status_file)
            if after.get("pid") != before.get("pid") or after["updated_at"] < ended:
                raise RuntimeError("in-process status did not flush or backend restarted during trial")
        else:
            after = await router_status(client)
    correlation = correlate(records, journal, before["pid"]) if journal else None
    if journal:
        output.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    good = [r for r in records if not r["failed"]]
    ttft = [r["ttft_ms"] for r in good if r["ttft_ms"] is not None]
    usage = [r["usage"] for r in good if r.get("usage")]
    cached = [r["cached_tokens"] for r in good if r.get("cached_tokens") is not None]
    summary = {
        "schema_version": 3,
        "label": args.label,
        "workload_sha256": hashlib.sha256(Path(args.workload).read_bytes()).hexdigest(),
        "workload_prompt_types": dict(
            Counter(
                "chat" if "messages" in b else "token_ids" if isinstance(b.get("prompt"), list) else "text"
                for b in workload
            )
        ),
        "router_status_before": before,
        "router_status_after": after,
        "url": args.url,
        "requested_rate": args.rate,
        "seed": args.seed,
        "requests": len(records),
        "successful": len(good),
        "failures": len(records) - len(good),
        "elapsed_s": elapsed,
        "started_at_unix": started_at_unix,
        "finished_at_unix": finished_at_unix,
        "concurrency": args.concurrency,
        "timeout_s": args.timeout,
        "completed_req_s": len(good) / elapsed,
        "ttft_p50_ms": percentile(ttft, 0.5),
        "ttft_p95_ms": percentile(ttft, 0.95),
        "ttft_p99_ms": percentile(ttft, 0.99),
        "arrival_ttft_p99_ms": percentile([r["arrival_ttft_ms"] for r in good], 0.99),
        "e2e_p99_ms": percentile([r["e2e_ms"] for r in good], 0.99),
        "arrival_e2e_p99_ms": percentile([r["arrival_e2e_ms"] for r in good], 0.99),
        "proxy_timing_p50_ms": {
            name: percentile(
                [r["proxy_timing_ms"][name] for r in good if name in r.get("proxy_timing_ms", {})], 0.5
            )
            for name in ("pre_dispatch", "tokenize", "decision")
        },
        "client_queue_p99_ms": percentile([r.get("client_queue_ms", 0) for r in records], 0.99),
        "completion_tokens_s": sum(u.get("completion_tokens", 0) for u in usage) / elapsed,
        "usage_coverage": len(usage) / len(good) if good else 0,
        "cache_feedback_coverage": len(cached) / len(good) if good else 0,
        "cached_tokens": sum(cached),
        "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
        "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage),
        "completion_tokens_p50": percentile([u.get("completion_tokens", 0) for u in usage], 0.5),
        "completion_tokens_p99": percentile([u.get("completion_tokens", 0) for u in usage], 0.99),
        "after_first_token_p99_ms": percentile([r["e2e_ms"] - r["ttft_ms"] for r in good], 0.99),
        "per_rank_client": {
            str(rank): {
                "requests": len(subset),
                "ttft_p50_ms": percentile([r["ttft_ms"] for r in subset], 0.5),
                "ttft_p99_ms": percentile([r["ttft_ms"] for r in subset], 0.99),
                "e2e_p99_ms": percentile([r["e2e_ms"] for r in subset], 0.99),
                "cached_tokens": sum(r.get("cached_tokens") or 0 for r in subset),
                "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens", 0) for r in subset),
                "uncached_prompt_tokens": sum(
                    max(0, (r.get("usage") or {}).get("prompt_tokens", 0) - (r.get("cached_tokens") or 0))
                    for r in subset
                ),
            }
            for rank in {r.get("dp_rank") for r in good}
            for subset in [[r for r in good if r.get("dp_rank") == rank]]
        },
        "routed_requests_per_rank": dict(Counter(r["dp_rank"] for r in good)),
        "journal_correlation": correlation,
        "inprocess_routing_modes": dict(
            Counter(r.get("routing_mode") for r in records if "routing_mode" in r)
        ),
        "inprocess_fallback_counts": dict(
            Counter(r["fallback_reason"] for r in records if r.get("fallback_reason"))
        ),
        "rank_coverage": sum(r["dp_rank"] is not None for r in good) / len(good) if good else 0,
        "request_balance": request_balance([r.get("dp_rank") for r in good]),
        "text_event_gap_p99_ms": percentile(
            [gap for r in good for gap in r.get("text_event_gaps_ms", [])], 0.99
        ),
        "text_event_gap_scope": "SSE text-event cadence; may contain several tokens, not token ITL",
    }
    if ttft_slo:
        arrival_passed = sum(
            r["arrival_ttft_ms"] <= ttft_slo and r["arrival_e2e_ms"] <= e2e_slo for r in good
        )
        service_passed = sum(r["ttft_ms"] <= ttft_slo and r["e2e_ms"] <= e2e_slo for r in good)
        summary["slo"] = {
            "ttft_ms": ttft_slo,
            "e2e_ms": e2e_slo,
            "arrival_passed": arrival_passed,
            "service_passed": service_passed,
            "arrival_goodput_req_s": arrival_passed / elapsed,
            "service_goodput_req_s": service_passed / elapsed,
            "arrival_slo_fraction_of_offered": arrival_passed / len(records),
        }
    if before and after and before.get("process") and after.get("process"):
        summary["api_process"] = {
            "cpu_s_delta": after["process"]["cpu_s"] - before["process"]["cpu_s"],
            "rss_after_bytes": after["process"]["rss_bytes"],
            "scope": after["process"]["scope"],
        }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:2410")
    parser.add_argument("--workload", required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--label", default="unspecified")
    parser.add_argument("--expect-policy")
    parser.add_argument("--status-file", help="Read API-local status instead of the 2410 /status endpoint")
    parser.add_argument(
        "--journal", help="Correlate actual DP ranks and cached feedback from the same API PID"
    )
    parser.add_argument("--expect-mode", choices=("shadow", "active"))
    parser.add_argument("--slo-ttft-ms", type=float)
    parser.add_argument("--slo-e2e-ms", type=float)
    parser.add_argument(
        "--expect-index", choices=("exact-reference", "native-ludo", "native-ludo+membership")
    )
    parser.add_argument("--output", default="results/benchmark.jsonl")
    asyncio.run(run(parser.parse_args()))
