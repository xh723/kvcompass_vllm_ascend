"""Verify legacy three-tier quotes and isolate the SSD slope on frozen dispatch snapshots."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from kvcompass_ascend.config import Config, finite_number, strict_json
from kvcompass_ascend.index import DRAM, HBM, NONE, SSD

MEDIA_REQUIREMENTS = ("ssd", "external")


def _close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6)


def _winner(costs):
    first, second = sorted(range(len(costs)), key=costs.__getitem__)[:2]
    return None if _close(costs[first], costs[second]) else first


def _prices(cfg, row):
    dec, length = row["decision"], row["prompt_tokens"]
    if type(length) is not int or length <= 0:
        raise ValueError("invalid prompt length")
    for field in ("tier_quotes", "matches", "tiers", "effective_belief", "queue_ms", "scores_ms"):
        if not isinstance(dec.get(field), list) or len(dec[field]) != cfg.workers:
            raise ValueError(f"missing or invalid {field}")
    lam = dec["capacity_price"]
    finite_number(lam, "capacity_price")
    if lam > cfg.lambda_max:
        raise ValueError("invalid capacity price")
    prices = []
    for r, quote in enumerate(dec["tier_quotes"]):
        h, d, s = (quote[k] for k in ("hbm", "dram", "ssd"))
        floor_hbm = quote.get("shared_floor_hbm", 0)
        match, tier = dec["matches"][r], dec["tiers"][r]
        if (
            any(type(x) is not int or x < 0 for x in (h, d, s, match, tier))
            or h + d + s != match
            or type(floor_hbm) is not int
            or not 0 <= floor_hbm <= match
            or (floor_hbm and (h or (d and cfg.cpu_scope != "shared") or (s and cfg.ssd_scope != "shared")))
            or match >= length
            or (s > 0 and not cfg.ssd_enabled)
            or tier != (SSD if s else DRAM if d else HBM if h else NONE)
        ):
            raise ValueError("inconsistent tier coverage")
        for field in ("expected_tokens", "expected_dram", "expected_ssd", "reload_ms"):
            finite_number(quote[field], field)
        for field in ("effective_belief", "queue_ms", "scores_ms"):
            finite_number(dec[field][r], field)
        belief = dec["effective_belief"][r]
        used, ed, es = (quote[k] for k in ("expected_tokens", "expected_dram", "expected_ssd"))
        if (
            belief > 1
            or not _close(used, match * belief)
            or ed > d
            or es > s
            or not -1e-6
            <= used - ed - es
            <= (h or (floor_hbm if cfg.affinity_conditional_reload else 0)) + 1e-6
        ):
            raise ValueError("inconsistent expected tokens")
        dram = cfg.gamma_ms_per_token * ed
        slope = cfg.gamma_ssd_ms_per_token * es
        fixed = cfg.ssd_fixed_overhead_ms if es > 0 else 0.0
        if not _close(quote["reload_ms"], dram + slope + fixed):
            raise ValueError("reload_ms mismatch")
        prefill = cfg.beta_ms_per_token[r] * (length - match * belief)
        base = cfg.network_ms[r] + dec["queue_ms"][r] + dram + fixed
        no_slope = base + (1 + lam) * prefill
        if not _close(dec["scores_ms"][r], no_slope + slope):
            raise ValueError("scores_ms mismatch")
        prices.append(
            dict(
                dram_ms=dram,
                ssd_linear_ms=slope,
                ssd_fixed_ms=fixed,
                score_ms=no_slope + slope,
                without_slope_ms=no_slope,
                unpriced_ms=base + prefill + slope,
            )
        )
    return prices


def _placement(cfg, row):
    selected, choice = row["dispatch_rank"], row["decision"]["rank"]
    native = (row["load_snapshot"]["native_lb"] or {}).get("rank")
    ranks = [selected, choice] + ([native] if native is not None else [])
    if any(type(r) is not int or not 0 <= r < cfg.workers for r in ranks):
        raise ValueError("invalid rank")
    if row["routing_mode"] == "native":
        if (
            row["override_rank"] is not None
            or row["coalesce_applied"] is not False
            or row.get("soft_prefix_home_applied", False) is not False
        ):
            raise ValueError("unexpected native override")
        if native is not None and selected != native:
            raise ValueError("native dispatch mismatch")
        return None, native
    if (
        row["routing_mode"] != "active"
        or type(row["override_rank"]) is not int
        or row["override_rank"] != selected
    ):
        raise ValueError("override mismatch")
    if native is None:
        raise ValueError("active without native preview")
    hint = row.get("inflight_coalesce") or {}
    applied = hint.get("reason") == "eligible"
    home = row.get("soft_prefix_home") or {}
    home_applied = home.get("reason") == "eligible"
    if applied and home_applied:
        raise ValueError("conflicting coalesce and soft prefix home")
    admitted = row.get("admission") or {}
    if (admitted.get("mode") == "native_ttft") != cfg.affinity_ttft_priority:
        raise ValueError("inconsistent TTFT admission mode")
    if cfg.affinity_ttft_priority:
        choice = admitted["candidate_rank"]
    target = hint["candidate_rank"] if applied else (home["candidate_rank"] if home_applied else choice)
    if (
        row["coalesce_applied"] is not applied
        or row.get("soft_prefix_home_applied", False) is not home_applied
        or type(target) is not int
        or selected != target
    ):
        raise ValueError("recommendation mismatch")
    if applied and selected == native:
        raise ValueError("coalesced to native")
    if home_applied and selected == native:
        raise ValueError("soft prefix homed to native")
    if selected == native:
        return None, native
    return ("coalesced" if applied else "soft_prefix_home" if home_applied else "redirect"), native


def assess(cfg, rows, *, require_media="ssd"):
    cfg.validate()
    if require_media not in MEDIA_REQUIREMENTS:
        raise ValueError("require_media must be ssd or external")
    if (
        cfg.workers < 2
        or cfg.policy != "kvcompass"
        or cfg.load_model != "legacy"
        or cfg.hbm_load_mode == "active"
        or not cfg.engine_state_offload_tiers
        or (require_media == "ssd" and not cfg.ssd_enabled)
    ):
        raise ValueError("requires legacy KVCompass with the requested external tiers")
    if not rows or any(not isinstance(r, dict) for r in rows):
        raise ValueError("missing or malformed journal")
    start = rows[0]
    if (
        start.get("type") != "start"
        or sum(r.get("type") == "start" for r in rows) != 1
        or any(type(r.get("pid")) is not int or r["pid"] != start["pid"] for r in rows)
        or start.get("mode") != "active"
        or start.get("config_sha256") != cfg.fingerprint()
    ):
        raise ValueError("select one active API epoch with matching config fingerprint")
    dispatches = [row for row in rows if row.get("type") == "dispatch"]
    counts = Counter(row["request_id"] for row in dispatches if isinstance(row.get("request_id"), str))
    errors, excluded = Counter(), Counter()
    quotes = Counter(
        dram_linear_positive=0,
        ssd_linear_positive=0,
        external_linear_positive=0,
        ssd_fixed_positive=0,
        requests_with_dram_linear=0,
        requests_with_ssd_linear=0,
        selected_with_dram_linear=0,
        selected_with_ssd_linear=0,
    )
    groups = {
        name: Counter(count=0, nonpositive_unpriced_gain=0, strict_flips_vs_native=0, gain_sign_flips=0)
        for name in ("redirect", "coalesced", "soft_prefix_home")
    }
    verified = flips = ties = missing_preview = 0
    redirects = []
    for row in dispatches:
        rid = row.get("request_id")
        if not isinstance(rid, str) or not rid or counts[rid] != 1:
            errors["missing_or_duplicate_id"] += 1
            continue
        if row.get("mode") != "active":
            errors["unexpected dispatch mode"] += 1
            continue
        if (
            row.get("decision") is None
            and row.get("routing_mode") == "native"
            and isinstance(row.get("fallback_reason"), str)
            and row["fallback_reason"]
            and row.get("override_rank") is None
        ):
            excluded[row["fallback_reason"]] += 1
            continue
        try:
            if row["decision"]["reason"] != cfg.policy:
                raise ValueError("unexpected scoring policy")
            kind, native = _placement(cfg, row)
            prices = _prices(cfg, row)
        except (KeyError, ValueError, TypeError, AttributeError, OverflowError) as exc:
            errors[str(exc)] += 1
            continue
        verified += 1
        missing_preview += native is None
        for tier, field in (("dram", "dram_ms"), ("ssd", "ssd_linear_ms")):
            positive = [p[field] > 0 for p in prices]
            quotes[f"{tier}_linear_positive"] += sum(positive)
            quotes[f"requests_with_{tier}_linear"] += any(positive)
            quotes[f"selected_with_{tier}_linear"] += positive[row["dispatch_rank"]]
        # Count each rank once, including mixed suffixes. A fixed fee alone is insufficient.
        quotes["external_linear_positive"] += sum(p["dram_ms"] > 0 or p["ssd_linear_ms"] > 0 for p in prices)
        quotes["ssd_fixed_positive"] += sum(p["ssd_fixed_ms"] > 0 for p in prices)
        with_cost = [p["score_ms"] for p in prices]
        without = [p["without_slope_ms"] for p in prices]
        a, b = _winner(with_cost), _winner(without)
        if a is None or b is None:
            ties += 1
        elif a != b:
            flips += 1
        if kind:
            rank = row["dispatch_rank"]
            gain = prices[native]["unpriced_ms"] - prices[rank]["unpriced_ms"]
            slope_delta = prices[native]["ssd_linear_ms"] - prices[rank]["ssd_linear_ms"]
            gain_no_slope = gain - slope_delta
            before = _winner([with_cost[rank], with_cost[native]])
            after = _winner([without[rank], without[native]])
            flipped = before is not None and after is not None and before != after
            groups[kind]["count"] += 1
            groups[kind]["nonpositive_unpriced_gain"] += gain <= 0
            groups[kind]["strict_flips_vs_native"] += flipped
            groups[kind]["gain_sign_flips"] += (
                gain * gain_no_slope < 0 and min(abs(gain), abs(gain_no_slope)) > 1e-6
            )
            redirects.append(
                dict(
                    request_id=rid,
                    kind=kind,
                    native=native,
                    rank=rank,
                    recommended_rank=row["decision"]["rank"],
                    prices=prices,
                    unpriced_gain_ms=gain,
                    unpriced_gain_without_ssd_slope_ms=gain_no_slope,
                    ssd_slope_gain_ms=slope_delta,
                    strict_flip_vs_native=flipped,
                )
            )
    return dict(
        passed=not errors and quotes[f"{require_media}_linear_positive"] > 0,
        require_media=require_media,
        ssd_slope_testable=quotes["ssd_linear_positive"] > 0,
        pid=start["pid"],
        config_sha256=start["config_sha256"],
        dispatches=len(dispatches),
        verified_requests=verified,
        verified_without_native_preview=missing_preview,
        excluded=excluded,
        errors=errors,
        quotes=quotes,
        strict_best_rank_flips=flips,
        tied_best_rank_comparisons=ties,
        **groups,
        redirects=redirects,
        scope="Dispatch-only sensitivity across all recorded ranks. With no SSD slope evidence, "
        "flip counts cannot establish SSD sensitivity. Remove only gamma_ssd * expected_ssd. "
        "Cuts, beliefs, queue, lambda and SSD setup cost stay fixed. Health masks are unknown. "
        "No reselection of cuts, admission or workload replay. Gains are estimates without lambda, "
        "not observed latency savings or physical SSD reads.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "journal", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument(
        "--require-media",
        choices=MEDIA_REQUIREMENTS,
        default="ssd",
        help="require positive SSD slope pricing (default) or any positive DRAM/SSD slope (external)",
    )
    args = parser.parse_args()
    with Path(args.journal).open(encoding="utf-8") as stream:
        rows = [strict_json(line) for line in stream if line.strip()]
    report = assess(Config.load(args.config), rows, require_media=args.require_media)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(path)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
