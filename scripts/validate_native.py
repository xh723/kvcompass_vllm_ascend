"""Isolate native validation; persist failures, rebuild pauses and keyless false hits."""

import argparse
import json
import platform
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

from kvcompass_ascend.config import Config
from kvcompass_ascend.index import ExactIndex, NativeIndex
from kvcompass_ascend.native_build import save_progress


def percentiles(values):
    values = sorted(values)
    return (
        {
            name: values[min(len(values) - 1, int((len(values) - 1) * q))]
            for name, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("max", 1.0))
        }
        if values
        else {}
    )


def validate(args, result, checkpoint=lambda result: None):
    cfg = Config.load(args.config)
    cfg.index_capacity = args.capacity
    result.update(stage="constructing", machine=platform.machine(), capacity=args.capacity, seed=args.seed)
    checkpoint(result)
    native, exact = NativeIndex(cfg), ExactIndex(cfg.workers)
    result["native_constructed"] = True
    rng = random.Random(args.seed)
    keys = rng.sample(range(1 << 62), args.keys)
    result["stage"] = "first_insert"
    checkpoint(result)
    native.set(keys[0], 0, 1)  # A deterministic nonzero write before the randomized workload.
    exact.set(keys[0], 0, 1)
    if native.lookup(keys[0]) != 1:
        raise RuntimeError("CP/DP mismatch on the first insert")
    update_us = []
    for step in range(args.operations):
        result["stage"] = f"update_{step}"
        if step % 50 == 0:
            checkpoint(result)
        key, rank, tier = rng.choice(keys), rng.randrange(cfg.workers), rng.randrange(3)
        started = time.perf_counter_ns()
        native.set(key, rank, tier)
        update_us.append((time.perf_counter_ns() - started) / 1000)
        exact.set(key, rank, tier)
        # Validation-only oracle; NativeIndex.lookup remains keyless.
        for live_key, value in exact.values.items():
            if native.lookup(live_key) != value:
                raise RuntimeError(f"CP/DP live-key mismatch after step {step}")
        if step and step % 500 == 0:
            result["stage"] = f"forced_rebuild_{step}"
            checkpoint(result)
            native.rebuild()
            for live_key, value in exact.values.items():
                if native.lookup(live_key) != value:
                    raise RuntimeError(f"CP/DP mismatch after forced rebuild {step}")
    if not exact.values:
        raise RuntimeError("validation did not retain any live keys")
    live = list(exact.values)
    result["stage"] = "lookup_profile"
    checkpoint(result)
    lookup_us = []
    for step in range(args.lookup_repeats):
        key = live[step % len(live)]
        started = time.perf_counter_ns()
        value = native.lookup(key)
        lookup_us.append((time.perf_counter_ns() - started) / 1000)
        if value != exact.values[key]:
            raise RuntimeError("live-key mismatch during lookup profile")
    # Disjoint high half of the 63-bit namespace, without an exact guard on the DP.
    probes = [(1 << 62) | rng.getrandbits(62) for _ in range(args.nonmembers)]
    false_hits = sum(bool(native.lookup(key)) for key in probes)
    result.update(
        operations=args.operations,
        live_entries=len(exact.values),
        index_stats=native.stats(),
        update_us=percentiles(update_us),
        lookup_us=percentiles(lookup_us),
        nonmember_probes=len(probes),
        nonmember_false_hits=false_hits,
        nonmember_false_hit_rate=false_hits / len(probes),
        measurement_scope="Python adapter calls including timer overhead; not bare C++ lookup",
    )
    result["stage"] = "remove_all_and_rebuild"
    checkpoint(result)
    for key in list(exact.values):
        for rank in range(cfg.workers):
            native.set(key, rank, 0)
    native.rebuild()
    if any(native.lookup(key) for key in keys + probes):
        raise RuntimeError("empty table still advertises a holder after clear/rebuild")
    result["empty_after_rebuild"] = True
    if platform.system() == "Linux":
        import resource

        result["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    result.update(passed=True, stage="complete")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="results/native_validation.json")
    parser.add_argument("--capacity", type=int, default=64)
    parser.add_argument("--operations", type=int, default=2000)
    parser.add_argument("--keys", type=int, default=512)
    parser.add_argument("--nonmembers", type=int, default=10000)
    parser.add_argument("--lookup-repeats", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        min(args.capacity, args.operations, args.keys, args.nonmembers, args.lookup_repeats, args.timeout)
        <= 0
    ):
        parser.error("sizes and timeout must be positive")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {"passed": False, "stage": "starting", "native_constructed": None}
    if args.worker:
        import faulthandler

        faulthandler.enable()
        result["native_constructed"] = False
        try:
            validate(args, result, lambda data: save_progress(output, data))
        except Exception as exc:
            result["error"] = type(exc).__name__ + ": " + str(exc)
        save_progress(output, result)
        raise SystemExit(0 if result["passed"] else 1)
    save_progress(output, result)
    log = output.with_suffix(".console.log")
    try:
        with log.open("w", encoding="utf-8") as stream:
            child = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"],
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
        result = json.loads(output.read_text(encoding="utf-8"))
        result["worker_exit_code"] = child.returncode
        if child.returncode < 0:
            result["worker_signal"] = signal.Signals(-child.returncode).name
        if child.returncode != 0 or not result.get("passed"):
            result.update(passed=False, error=result.get("error", "native worker exited without success"))
    except subprocess.TimeoutExpired:
        result = json.loads(output.read_text(encoding="utf-8"))
        result.update(passed=False, error="native worker timeout")
    result["console_log"] = str(log)
    save_progress(output, result)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
