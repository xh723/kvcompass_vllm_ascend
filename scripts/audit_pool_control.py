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


def budget(reference, candidate, target_blocks):
    if (
        set(reference) != set(candidate)
        or not reference
        or type(target_blocks) is not int
        or target_blocks <= 1
    ):
        raise ValueError("invalid rank sets or pool target")
    checks = dict(
        cache_geometry_equal=all(
            signature(r) == signature(reference[0]) for r in (*reference.values(), *candidate.values())
        ),
        disjoint_engine_epochs=not (
            {r["engine_epoch"] for r in reference.values()} & {r["engine_epoch"] for r in candidate.values()}
        ),
    )
    ranks = {}
    for rank, value in candidate.items():
        groups = value["groups"]
        uniform = (
            groups
            and len({g["page_size_bytes"] for g in groups}) == 1
            and all(
                g["kind"] in ("full_attention", "mamba") and type(g.get("layers")) is int and g["layers"] > 0
                for g in groups
            )
        )
        block_bytes = max(g["page_size_bytes"] * g["layers"] for g in groups) if uniform else None
        old, new = reference[rank]["capacity"]["num_blocks"], value["capacity"]["num_blocks"]
        ranks[str(rank)] = dict(
            reference_blocks=old,
            actual_blocks=new,
            growth_blocks=new - old,
            target_blocks=target_blocks,
            target_reached=new >= target_blocks,
            uniform_pool_bytes_per_block=block_bytes,
            additional_bytes_to_target=max(0, target_blocks - new) * block_bytes
            if block_bytes is not None
            else None,
        )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        per_rank=ranks,
        scope="Geometry validation only, not performance acceptance. Uniform standalone full/Mamba "
        "Pool cost uses the largest group's layer pages per block; other layouts stay unknown. "
        "Bytes are per NPU worker, not an eight-card sum. No allocation or target override occurs.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-log", required=True)
    parser.add_argument("--candidate-log", required=True)
    parser.add_argument("--workers", type=int, required=True)
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--expected-blocks", type=int)
    targets.add_argument("--target-blocks", type=int, help="report measured capacity growth/memory gap only")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    evaluator = assess if args.expected_blocks is not None else budget
    report = evaluator(
        parse_layouts(Path(args.reference_log).read_text(encoding="utf-8"), args.workers),
        parse_layouts(Path(args.candidate_log).read_text(encoding="utf-8"), args.workers),
        args.expected_blocks if args.expected_blocks is not None else args.target_blocks,
    )
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(args.output)
    if not report["passed"]:
        raise SystemExit(1)
