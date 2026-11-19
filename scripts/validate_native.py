"""Validate live-key CP/DP equivalence, including rebuilds; report nonmember false hits."""

import argparse
import json
import random
from pathlib import Path

from kvcompass_ascend.config import Config
from kvcompass_ascend.index import ExactIndex, NativeIndex


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="results/native_validation.json")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    cfg.index_capacity = 32
    native, exact = NativeIndex(cfg), ExactIndex(cfg.workers)
    rng = random.Random(20261119)
    for step in range(2000):
        key, rank, tier = rng.randrange(512), rng.randrange(cfg.workers), rng.randrange(3)
        native.set(key, rank, tier)
        exact.set(key, rank, tier)
        for live_key, value in exact.values.items():
            if native.lookup(live_key) != value:
                raise RuntimeError(f"CP/DP live-key mismatch after step {step}")
    probes = range(1000000, 1010000)
    false_hits = sum(bool(native.lookup(key)) for key in probes)
    result = {
        "passed": True,
        "operations": 2000,
        "live_entries": len(exact.values),
        "authority": native.cp.stats(),
        "nonmember_probes": 10000,
        "nonmember_false_hits": false_hits,
        "note": "keyless nonmember false hits are measured, not hidden by an exact lookup",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(str(output))


if __name__ == "__main__":
    main()
