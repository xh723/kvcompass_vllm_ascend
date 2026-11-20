"""Warm each unique token prefix on a deterministic rank; require a fresh cohort if requested."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import httpx
from benchmark import TimedObserver

from kvcompass_ascend.config import Config
from kvcompass_ascend.index import token_bytes


def unique_prefixes(rows, length):
    prefixes = {}
    for row in rows:
        tokens = row.get("prompt")
        if (
            "messages" in row
            or not isinstance(tokens, list)
            or len(tokens) <= length
            or any(type(t) is not int or not 0 <= t < 2**32 for t in tokens)
        ):
            raise ValueError("warmup requires token-ID completions longer than --prefix-tokens")
        prefix = tokens[:length]
        prefixes.setdefault(hashlib.sha256(token_bytes(prefix)).hexdigest(), prefix)
    return list(prefixes.values())


def warm(cfg, prefixes, client, result, require_cold=False):
    for family, prefix in enumerate(prefixes):
        rank = family % cfg.workers
        observer = TimedObserver()
        started = time.perf_counter()
        with client.stream(
            "POST",
            "/v1/completions",
            headers={"X-data-parallel-rank": str(rank)},
            json={
                "model": cfg.served_model,
                "prompt": prefix,
                "max_tokens": 1,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                observer.feed(chunk)
        result["families"].append(
            {
                "family_order": family,
                "rank": rank,
                "tokens": len(prefix),
                "cached_tokens": observer.cached,
                "prefix_sha256": hashlib.sha256(token_bytes(prefix)).hexdigest(),
                "complete_stream": observer.saw_done,
                "e2e_ms": (time.perf_counter() - started) * 1000,
            }
        )
        if (
            observer.error
            or observer.first_token_at is None
            or observer.cached is None
            or not observer.saw_done
        ):
            raise RuntimeError(
                "warmup requires a generated token, actual cached_tokens usage and complete DONE"
            )
        if require_cold and observer.cached != 0:
            raise RuntimeError("cohort is not cold; use a new cohort tag and do not reuse a prior trace")
    result["passed"] = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--prefix-tokens", type=int, default=4096)
    parser.add_argument("--require-cold", action="store_true")
    parser.add_argument("--output", default="results/warmup.json")
    args = parser.parse_args()
    if args.prefix_tokens <= 0:
        parser.error("prefix-tokens must be positive")
    cfg = Config.load(args.config)
    result = {
        "passed": False,
        "families": [],
        "require_cold": args.require_cold,
        "workload_sha256": hashlib.sha256(Path(args.workload).read_bytes()).hexdigest(),
    }
    try:
        rows = [json.loads(line) for line in Path(args.workload).read_text(encoding="utf-8").splitlines()]
        prefixes = unique_prefixes(rows, args.prefix_tokens)
        if not prefixes:
            raise ValueError("empty workload")
        with httpx.Client(base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False) as client:
            warm(cfg, prefixes, client, result, args.require_cold)
    except (httpx.HTTPError, ValueError, RuntimeError) as exc:
        result["error"] = type(exc).__name__ + ": " + str(exc)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(str(output))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
