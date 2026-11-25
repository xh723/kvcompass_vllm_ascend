"""Verify a pool-shrink experiment against actual startup layouts; no allocation or inference."""

import argparse
import json
from pathlib import Path

from kvcompass_ascend.layout import parse_layouts


def signature(layout):
    for key in ("groups", "cache_geometry", "mamba_cache_mode", "enable_prefix_caching"):
        if key not in layout:
            raise ValueError("incomplete cache geometry")
    return {
        key: layout[key] for key in ("groups", "cache_geometry", "mamba_cache_mode", "enable_prefix_caching")
    } | {
        "retention": layout["checkpoint_retention"]["effective_after"],
        "replacement": layout["cache_replacement"]["policy"],
        "traces": [layout[k] for k in ("cache_lookup_trace", "cache_group_trace", "checkpoint_trace")],
    }


def assess(reference, candidate, expected_blocks):
    if set(reference) != set(candidate) or not reference:
        raise ValueError("rank sets differ or are empty")
    if type(expected_blocks) is not int or expected_blocks <= 1:
        raise ValueError("expected blocks must exceed the reserved null block")
    reference_counts = [r["capacity"]["num_blocks"] for r in reference.values()]
    candidate_counts = [r["capacity"]["num_blocks"] for r in candidate.values()]
    checks = dict(
        cache_geometry_equal=all(
            signature(r) == signature(reference[0]) for r in (*reference.values(), *candidate.values())
        ),
        reference_capacity_uniform=len(set(reference_counts)) == 1,
        candidate_capacity_exact=all(v == expected_blocks for v in candidate_counts),
        strict_pool_shrink=all(expected_blocks < v for v in reference_counts),
        disjoint_engine_epochs=not (
            {r["engine_epoch"] for r in reference.values()} & {r["engine_epoch"] for r in candidate.values()}
        ),
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        reference_blocks=reference_counts,
        candidate_blocks=candidate_counts,
        scope="Matching cache layout and trace flags only. Keep weights, beta, launch settings, "
        "request order and concurrency identical outside this audit. Shrinking W8A8 isolates its "
        "capacity sensitivity; it does not emulate BF16 compute or prove its only cause. "
        "A capped V5 arm versus uncapped native is not a routing-benefit comparison.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-log", required=True)
    parser.add_argument("--candidate-log", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--expected-blocks", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = assess(
        parse_layouts(Path(args.reference_log).read_text(encoding="utf-8"), args.workers),
        parse_layouts(Path(args.candidate_log).read_text(encoding="utf-8"), args.workers),
        args.expected_blocks,
    )
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(args.output)
    if not report["passed"]:
        raise SystemExit(1)
