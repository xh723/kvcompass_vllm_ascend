"""Poisson arrivals; report client waiting separately and never label it engine queue time."""

import argparse
import asyncio
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import httpx

from kvcompass_ascend.service import ResponseObserver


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


async def run(args):
    if args.rate <= 0 or args.concurrency <= 0:
        raise ValueError("rate/concurrency must be positive")
    workload = [json.loads(line) for line in Path(args.workload).read_text(encoding="utf-8").splitlines()]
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
        before = await router_status(client)
        if args.expect_policy and (not before or before.get("policy") != args.expect_policy):
            raise RuntimeError("router policy does not match --expect-policy")
        if args.expect_index and (not before or before.get("index_backend") != args.expect_index):
            raise RuntimeError("router index does not match --expect-index")
        start = time.perf_counter()
        with output.open("w", encoding="utf-8") as stream:

            async def one(index, body, planned):
                await asyncio.sleep(max(0, planned - time.perf_counter()))
                observer = ResponseObserver()
                row = {"request": index, "failed": True, "dp_rank": None, "ttft_ms": None}
                try:
                    async with semaphore:
                        sent = time.perf_counter()
                        row["client_queue_ms"] = max(0, (sent - planned) * 1000)
                        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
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
                            row["failed"] = observer.first_token_at is None or observer.error
                            if observer.error:
                                row["error"] = "upstream_stream_error"
                            row["cached_tokens"] = observer.cached
                            row["usage"] = observer.usage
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
        after = await router_status(client)
    good = [r for r in records if not r["failed"]]
    ttft = [r["ttft_ms"] for r in good if r["ttft_ms"] is not None]
    usage = [r["usage"] for r in good if r.get("usage")]
    cached = [r["cached_tokens"] for r in good if r.get("cached_tokens") is not None]
    summary = {
        "schema_version": 2,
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
        "routed_requests_per_rank": dict(Counter(r["dp_rank"] for r in good)),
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
    parser.add_argument("--expect-index", choices=("exact-reference", "native-ludo"))
    parser.add_argument("--output", default="results/benchmark.jsonl")
    asyncio.run(run(parser.parse_args()))
