"""CPU identity microbenchmark; identical keys, no cross-request prompt memoization."""

import argparse
import json
import platform
import random
import statistics
import time

from kvcompass_ascend.index import prefix_keys
from kvcompass_ascend.native_build import save_progress


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192, 32768, 131072])
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--output", default="results/identity_v061.json")
    args = parser.parse_args()
    if not args.lengths or not 1 <= args.repeats <= 10000 or any(n < 4 or n > 262144 for n in args.lengths):
        parser.error("expected lengths 4..262144 and repeats 1..10000")
    rng = random.Random(101)
    results = []
    for n in args.lengths:
        tokens = [rng.randrange(200000) for _ in range(n)]
        cuts = sorted({n // 8, n // 4, n // 2, n - 1})
        expected = prefix_keys(tokens, cuts, "identity-benchmark")
        samples = {"validated_reference": [], "rendered_uint32": []}
        for i in range(args.repeats + 10):
            for fast in [False, True] if i % 2 else [True, False]:
                started = time.perf_counter_ns()
                actual = prefix_keys(tokens, cuts, "identity-benchmark", trusted_token_ids=fast)
                elapsed = (time.perf_counter_ns() - started) / 1000
                assert actual == expected
                if i >= 10:
                    samples["rendered_uint32" if fast else "validated_reference"].append(elapsed)
        times = {mode + "_p50_us": statistics.median(v) for mode, v in samples.items()}
        results.append({"tokens": n, "cuts": cuts, "identical_keys": True, **times})
    report = {
        "passed": True,
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "results": results,
        "scope": "CPU serialization/hash only, not end-to-end TTFT or target ARM performance",
    }
    save_progress(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
