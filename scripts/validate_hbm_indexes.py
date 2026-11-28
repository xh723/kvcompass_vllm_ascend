"""Replay one real event trace in isolated exact/raw/filtered workers; no NPU or AISBench replacement."""

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

from kvcompass_ascend.config import Config
from kvcompass_ascend.events import Discovery, decode_batch
from kvcompass_ascend.index import make_index
from kvcompass_ascend.inprocess import directory_memory, process_sample
from kvcompass_ascend.native_build import save_progress


def percentiles(values):
    ordered = sorted(values)
    if not ordered:
        return dict(samples=0)

    def at(p):
        index = (len(ordered) - 1) * p
        lo, hi = math.floor(index), math.ceil(index)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)

    return dict(samples=len(values), p50=at(0.5), p95=at(0.95), p99=at(0.99), maximum=ordered[-1])


def worker(args):
    cfg = Config.load(args.config)
    cfg.index_backend = "exact" if args.worker == "exact" else "native"
    cfg.native_filter_bits = 16 if args.worker == "filtered" else 0
    cfg.validate()
    before = process_sample()
    index = make_index(cfg)
    discovery = Discovery(cfg, index)  # Offline capture cannot certify current live residency.
    last, ingest_us = {}, []
    records = 0
    event_digest = hashlib.sha256()
    with Path(args.events).open("rb") as stream:
        for line in stream:
            event_digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            rank, sequence = row["rank"], row["seq"]
            if type(rank) is not int or not 0 <= rank < cfg.workers or type(sequence) is not int:
                raise ValueError("invalid captured event identity")
            if sequence <= last.get(rank, -1):
                raise ValueError("use an ordered, single-epoch capture per rank")
            started = time.perf_counter_ns()
            if sequence != last.get(rank, -1) + 1:
                discovery.clear_rank(rank, "offline_gap")
            for event in decode_batch(bytes.fromhex(row["payload_hex"]), rank):
                discovery.apply(rank, event)
            ingest_us.append((time.perf_counter_ns() - started) / 1000)
            last[rank] = sequence
            records += 1
    live = index.values if cfg.index_backend == "exact" else index.cp._live_state
    for key, value in live.items():
        if index.lookup(key) != value:
            raise ValueError("native live-key mismatch after real event replay")
    oracle_digest = hashlib.sha256(json.dumps(sorted(live.items())).encode()).hexdigest()
    rebuild_ms = None
    if cfg.index_backend == "native":
        started = time.perf_counter()
        index.rebuild()
        rebuild_ms = (time.perf_counter() - started) * 1000
        if any(index.lookup(key) != value for key, value in live.items()):
            raise ValueError("live-key mismatch after forced rebuild")
    keys = list(live)[:1024]
    if not keys:
        raise ValueError("capture left no live prefixes; cannot accept an empty replay")
    rng = random.Random(20261128)
    misses = []
    while len(misses) < 10000:
        key = rng.getrandbits(63)
        if key not in live:  # Validation-only; the native lookup remains approximate.
            misses.append(key)
    false_hits = sum(bool(index.lookup(key)) for key in misses)
    lookup_us = []
    for step in range(10000):
        key = keys[step % len(keys)]
        started = time.perf_counter_ns()
        index.lookup(key)
        lookup_us.append((time.perf_counter_ns() - started) / 1000)
    return dict(
        passed=True,
        stage="complete",
        variant=args.worker,
        config_sha256=cfg.fingerprint(),
        event_sha256=event_digest.hexdigest(),
        records=records,
        live_entries=len(live),
        live_oracle_sha256=oracle_digest,
        nonmember_probes=len(misses),
        nonmember_false_hits=false_hits,
        nonmember_false_hit_rate=false_hits / len(misses),
        ingest_batch_us=percentiles(ingest_us),
        lookup_us=percentiles(lookup_us),
        forced_rebuild_ms=rebuild_ms,
        index=index.stats(),
        process_before=before,
        process_after=process_sample(),
        discovery_memory=directory_memory(discovery),
        scope="Separate CPU process per variant; total worker RSS includes CP/DP, Discovery and validation "
        "buffers. No exact mirror in native workers. Not bare-C++ latency or inference throughput.",
        live_heartbeat_verified=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--events", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--worker", choices=("exact", "raw", "filtered"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    target = Path(args.output_dir)
    if args.worker:
        result = dict(passed=False, stage="starting", variant=args.worker)
        output = target / (args.worker + ".json")
        save_progress(output, result)
        try:
            result = worker(args)
        except Exception as exc:
            result["error"] = type(exc).__name__ + ": " + str(exc)
        save_progress(output, result)
        raise SystemExit(0 if result["passed"] else 1)
    if target.exists():
        parser.error("use a new output directory")
    target.mkdir(parents=True)
    results = []
    for variant in ("exact", "raw", "filtered"):
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--config",
            args.config,
            "--events",
            args.events,
            "--output-dir",
            str(target),
            "--worker",
            variant,
        ]
        try:
            child = subprocess.run(command, timeout=600, check=False)
            result = json.loads((target / (variant + ".json")).read_text(encoding="utf-8"))
            result["worker_exit_code"] = child.returncode
        except subprocess.TimeoutExpired:
            result = dict(passed=False, error="worker timed out", variant=variant)
        results.append(result)
    valid = all(r.get("passed") and r.get("worker_exit_code") == 0 for r in results)
    consistent = valid and len({r["live_oracle_sha256"] for r in results}) == 1
    filtered_subset = valid and results[2]["nonmember_false_hits"] <= results[1]["nonmember_false_hits"]
    report = dict(
        passed=bool(consistent and filtered_subset),
        live_state_matches=consistent,
        filtered_false_hits_not_increased=filtered_subset,
        variants=results,
    )
    save_progress(target / "comparison.json", report)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
