"""Screen bounded prefix-learning locality on old native dispatches; no inference or speedup prediction."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_prefix_opportunity import assess as validate_prefixes

from kvcompass_ascend.config import Config
from kvcompass_ascend.prefix_learning import PrefixLearning


def assess(cfg, rows):
    validated = validate_prefixes(cfg, rows)
    start = next(r for r in rows if r["type"] == "start")
    alignment = start.get("prefix_audit_alignment") or start.get("prefix_learning_alignment")
    if type(alignment) is not int or alignment <= 0 or validated["unavailable"]:
        raise ValueError("screening requires complete real prefix signatures and explicit alignment")
    if validated["invalid_or_nonunique_first_token_requests"]:
        raise ValueError("first-token associations must be unique and valid")
    tracker, samples, reasons = (
        PrefixLearning(cfg.workers, alignment, ttl_s=cfg.metadata_ttl_s),
        [],
        Counter(),
    )
    counts = Counter(r["request_id"] for r in rows if r["type"] == "dispatch")
    if any(n != 1 for n in counts.values()):
        raise ValueError("duplicate dispatches cannot be screened")
    for row in sorted(rows, key=lambda r: r["monotonic_ns"]):
        now, kind = row["monotonic_ns"] / 1e9, row["type"]
        rid = row.get("request_id")
        if kind == "first_token":
            tracker.first_token(rid, now)
        elif kind in ("finish", "abort", "send_failed", "tracking_expired"):
            tracker.remove(rid)
        elif kind == "dispatch":
            decision = row.get("decision")
            if row.get("bypass") or not decision:
                detail = dict(reason="bypass_or_no_decision")
            elif any(decision["matches"]):
                detail = dict(reason="real_cache_path_unchanged")
            else:
                detail = tracker.recommend(
                    row.get("prefix_sketch"), row.get("load_snapshot", {}).get("native_lb"), now
                )
            reasons[detail["reason"]] += 1
            samples.append(dict(request_id=rid, actual_rank=row["dispatch_rank"], **detail))
            if not row.get("bypass") or row.get("bypass") == "explicit_rank":
                tracker.note(rid, row["dispatch_rank"], row.get("prefix_sketch"), now)
    return dict(
        dispatches=len(samples),
        by_reason=dict(reasons),
        eligible_cross_rank_changes=sum(
            r["reason"] == "eligible" and r["candidate_rank"] != r["actual_rank"] for r in samples
        ),
        samples=samples,
        remaining_hint_entries=len(tracker.entries),
        scope="Old execution order/pressure only. Every cache claim remains zero. Eligibility means no worse "
        "native score, waiting, inflight and KV usage at the old dispatch. It neither proves a Mamba "
        "checkpoint exists nor predicts changed future state, useful cache hits or trial performance.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "journal", "output"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    rows = [json.loads(r) for r in Path(args.journal).read_text(encoding="utf-8").splitlines() if r.strip()]
    result = assess(Config.load(args.config), rows)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(args.output)
