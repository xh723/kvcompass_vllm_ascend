"""Summarize router stage timings and whether capacity price/belief actually varied."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def distribution(values):
    values = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not values:
        return {"samples": 0}

    def quantile(p):
        i = (len(values) - 1) * p
        return values[math.floor(i)] + (values[math.ceil(i)] - values[math.floor(i)]) * (i % 1)

    return {
        "samples": len(values),
        "p50": quantile(0.5),
        "p95": quantile(0.95),
        "p99": quantile(0.99),
        "min": values[0],
        "max": values[-1],
    }


def analyze(rows):
    rows = [r for r in rows if r.get("type") == "request"]
    prices = [r["decision"]["capacity_price"] for r in rows]
    beliefs = [b for r in rows for b in r["decision"].get("effective_belief", [])]
    stages = sorted({k for r in rows for k in r.get("timing_ms", {})})
    return {
        "requests": len(rows),
        "failed": sum(bool(r.get("failed")) for r in rows),
        "versions": dict(Counter(r.get("version", "legacy") for r in rows)),
        "config_sha256": sorted({r["config_sha256"] for r in rows if r.get("config_sha256")}),
        "tokenize_paths": dict(Counter(r.get("tokenize_path", "legacy_unknown") for r in rows)),
        "routed_requests_per_rank": dict(Counter(str(r["decision"]["rank"]) for r in rows)),
        "capacity_price": distribution(prices),
        "capacity_price_nonzero_requests": sum(p > 0 for p in prices),
        "effective_belief": distribution(beliefs),
        "effective_belief_below_one_slots": sum(b < 1 for b in beliefs),
        "timing_ms": {s: distribution([r.get("timing_ms", {}).get(s) for r in rows]) for s in stages},
        "note": "Activation is not causal benefit; use independent ablations for attribution.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--output", default="results/router_profile.json")
    args = parser.parse_args()
    rows = []
    malformed = 0
    with Path(args.log).open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
            except ValueError:
                malformed += 1
    result = {**analyze(rows), "non_json_lines": malformed}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
