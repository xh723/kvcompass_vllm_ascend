"""No-eviction aligned-prefix opportunities from actual rendered token signatures, not dataset labels."""

import argparse
import json
from collections import Counter
from pathlib import Path

from kvcompass_ascend.prefix_timing import augment


def assess(cfg, rows, backend_text=None):
    starts = [r for r in rows if r.get("type") == "start"]
    if len(starts) != 1 or len({r.get("pid") for r in rows}) != 1:
        raise ValueError("select one API epoch")
    if starts[0].get("config_sha256") != cfg.fingerprint():
        raise ValueError("config fingerprint differs")
    dispatches = sorted((r for r in rows if r["type"] == "dispatch"), key=lambda r: r["monotonic_ns"])
    counts = Counter(r["request_id"] for r in dispatches)
    finishes = {}
    for row in rows:
        if row["type"] == "finish":
            finishes.setdefault(row["request_id"], []).append(row)
    seen, completed, pending, samples, missing = {}, [set() for _ in range(cfg.workers)], [], [], 0
    for index, row in enumerate(dispatches):
        ns = row["monotonic_ns"]
        for item in list(pending):
            done_ns, rank, prefixes = item
            if done_ns <= ns:
                completed[rank].update(prefixes)
                pending.remove(item)
        value = row.get("prefix_sketch") or {}
        if not value.get("available") or counts[row["request_id"]] != 1:
            missing += 1
            continue
        if value.get("scheme") != "namespace-sha256-u32le-cumulative-v1":
            raise ValueError("unsupported prefix signature")
        alignment = starts[0].get("prefix_audit_alignment") or starts[0].get("prefix_learning_alignment")
        if type(alignment) is not int or alignment <= 0 or value.get("alignment") != alignment:
            raise ValueError("prefix alignment differs within epoch")
        prefixes = [tuple(p) for p in value["prefixes"]]
        if any(
            depth != (i + 1) * alignment
            or depth >= row["prompt_tokens"]
            or not isinstance(key, str)
            or len(key) != 64
            for i, (depth, key) in enumerate(prefixes)
        ):
            raise ValueError("invalid or unordered prefix signature")
        prior = max((depth for depth, key in prefixes if (depth, key) in seen), default=0)
        per_rank = [
            max((depth for depth, key in prefixes if (depth, key) in keys), default=0) for keys in completed
        ]
        reuse_distance = index - seen[(prior, dict(prefixes)[prior])] if prior else None
        samples.append(
            dict(
                request_id=row["request_id"],
                prompt_tokens=row["prompt_tokens"],
                shared_with_prior_arrivals_aligned_tokens=prior,
                shared_with_prior_completions_per_rank=per_rank,
                reuse_distance_requests=reuse_distance,
                directory_matches=(row.get("decision") or {}).get("matches"),
            )
        )
        seen.update({p: index for p in prefixes})
        fs = finishes.get(row["request_id"], [])
        if len(fs) == 1 and not fs[0].get("abort_requested") and not fs[0].get("engine_error"):
            finish, rank = fs[0], row["dispatch_rank"]
            if finish.get("engine_index") == rank and finish["monotonic_ns"] >= ns:
                pending.append((finish["monotonic_ns"], rank, prefixes))
    report = dict(
        dispatches=len(dispatches),
        observed=len(samples),
        unavailable=missing,
        prior_arrival_shared_requests=sum(
            r["shared_with_prior_arrivals_aligned_tokens"] > 0 for r in samples
        ),
        prior_completion_shared_requests=sum(
            max(r["shared_with_prior_completions_per_rank"]) > 0 for r in samples
        ),
        no_eviction_aligned_shared_token_fraction=(
            sum(r["shared_with_prior_arrivals_aligned_tokens"] for r in samples)
            / sum(r["prompt_tokens"] for r in samples)
            if samples
            else None
        ),
        samples=samples,
        scope="Actual API-rendered tokens, aligned lengths below L. "
        "SHA256 collision risk is assumed negligible. "
        "Sharing with prior arrivals includes unfinished work; completed histories are reported separately. "
        "Neither history evicts: this measures potential text overlap, not live cache or materialized Mamba "
        "checkpoints, and cannot predict a routing speedup. Unavailable samples are not cold requests.",
    )
    return augment(report, cfg, rows, backend_text)


if __name__ == "__main__":
    from kvcompass_ascend.config import Config

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "journal", "output"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--backend-log", help="same epoch layout and actual cache lookup traces")
    args = parser.parse_args()
    rows = [json.loads(r) for r in Path(args.journal).read_text(encoding="utf-8").splitlines() if r.strip()]
    report = assess(
        Config.load(args.config),
        rows,
        Path(args.backend_log).read_text(encoding="utf-8") if args.backend_log else None,
    )
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(args.output)
