"""Single-request estimates relative to the pinned native candidate; no counterfactual actual hit claim."""

import math

from .index import DRAM, SSD, reload_cost_ms
from .load_model import service_ms


def _lower_cost(a, b):
    # Summing the same reservations in a different order is not queue relief.
    return a < b and not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-6)


def _quoted_reload(cfg, decision, rank, reused):
    quotes = decision.get("tier_quotes")
    if quotes is None:  # Historical journal or single-tier policy.
        return reload_cost_ms(cfg, decision["tiers"][rank], reused)
    if len(quotes) != cfg.workers:
        raise ValueError("tier quote shape differs from workers")
    quote = quotes[rank]
    counts = [quote[k] for k in ("hbm", "dram", "ssd")]
    floor = quote.get("shared_floor_hbm", 0)
    if (
        type(floor) is not int
        or not 0 <= floor <= decision["matches"][rank]
        or (
            floor
            and (
                counts[0]
                or (counts[1] and cfg.cpu_scope != "shared")
                or (counts[2] and cfg.ssd_scope != "shared")
            )
        )
    ):
        raise ValueError("invalid shared coverage")
    local_limit = counts[0] or (floor if cfg.affinity_conditional_reload else 0)
    d, s = quote["expected_dram"], quote["expected_ssd"]
    cost = reload_cost_ms(cfg, DRAM, d) + reload_cost_ms(cfg, SSD, s)
    if (
        any(type(n) is not int or n < 0 for n in counts)
        or sum(counts) != decision["matches"][rank]
        or not math.isclose(quote["expected_tokens"], reused, abs_tol=1e-8)
        or not (0 <= d <= counts[1] and 0 <= s <= counts[2])
        or not -1e-8 <= reused - d - s <= local_limit + 1e-8
        or not math.isclose(quote["reload_ms"], cost, abs_tol=1e-8)
        or not math.isfinite(cost)
        or cost < 0
    ):
        raise ValueError("invalid tier quote")
    return cost


def pressure_veto(cfg, native_view, rank):
    return (
        native_view["waiting"][rank] > 0
        and native_view["kv_usage"][rank] > cfg.affinity_kv_pressure_threshold
        and native_view["scores"][rank] > native_view["scores"][native_view["rank"]]
    )


def check_coalesced_rank(cfg, native_view, rank, estimates, throughput=None):
    """Recheck the final rank. A matching request digest proves no future local hit."""
    if cfg.affinity_native_pressure_guard and pressure_veto(cfg, native_view, rank):
        return "coalesce_kv_pressure", None
    if not (
        cfg.affinity_ttft_priority
        or cfg.affinity_native_gain_guard
        or cfg.affinity_min_net_saving_ms is not None
    ):
        return None, None
    if estimates is None or len(estimates) != cfg.workers:
        return "coalesce_missing_estimate", None
    saving = estimates[native_view["rank"]] - estimates[rank]
    if not math.isfinite(saving):
        return "coalesce_missing_estimate", None
    floor = cfg.affinity_min_net_saving_ms or 0
    if saving <= floor or (cfg.affinity_balance_equal_cache and not _lower_cost(floor, saving)):
        return "coalesce_no_latency_advantage", saving
    if cfg.affinity_throughput_mode == "active":
        if not throughput or not throughput.get("available"):
            return "coalesce_missing_load", saving
        costs = throughput["cost_ms"]
        if not _lower_cost(costs[rank], costs[native_view["rank"]]):
            return "coalesce_decode_pressure", saving
    return None, saving


def _equal_cache(decision):
    """All ranks must agree on raw and expected coverage, not just prefix length."""
    if len(set(decision["matches"])) != 1 or len(set(decision["tiers"])) != 1:
        return False
    if decision["matches"][0] and len(set(decision["effective_belief"])) != 1:
        return False
    quotes = decision.get("tier_quotes")
    return quotes is None or all(q == quotes[0] for q in quotes)


def _same_price(decision, rank, native):
    """Directional equality. Never trade away unpriced local evidence to balance a queue."""
    if any(decision[k][rank] != decision[k][native] for k in ("matches", "tiers")):
        return False
    if not decision["matches"][rank]:
        return True
    if decision["effective_belief"][rank] != decision["effective_belief"][native]:
        return False
    quotes = decision.get("tier_quotes")
    if not quotes:
        return False
    a, b = quotes[rank], quotes[native]
    return a.get("shared_floor_hbm", 0) >= b.get("shared_floor_hbm", 0) and all(
        a[k] == b[k]
        for k in ("hbm", "dram", "ssd", "expected_tokens", "expected_dram", "expected_ssd", "reload_ms")
    )


def throughput_projection(cfg, decision, view, prompt_tokens, decode_counts, admission):
    """Ordinary Q overrides only. Score lost decode opportunity, not measured TTFT.

    A full rank of decoding streams exposes one extra prefill-equivalent
    of concurrent work. Normalize by the mean number of in-flight requests
    per replica at dispatch. Async external reads aren't compute interruptions.
    """
    native = view["rank"]
    inflight = view.get("inflight")
    if any(
        not isinstance(v, (tuple, list))
        or len(v) != cfg.workers
        or any(type(n) is not int or n < 0 for n in v)
        for v in (inflight, decode_counts)
    ):
        return dict(available=False, reason="missing_load")
    if any(d > n for d, n in zip(decode_counts, inflight)):
        return dict(available=False, reason="inconsistent_load")
    scale = max(1.0, sum(inflight) / cfg.workers)
    penalties = [
        cfg.beta_ms_per_token[r]
        * max(0, prompt_tokens - decision["matches"][r] * decision["effective_belief"][r])
        * n
        / scale
        for r, n in enumerate(decode_counts)
    ]
    estimates = admission["unpriced_estimates_ms"]
    costs = [t + p for t, p in zip(estimates, penalties)]
    if not all(math.isfinite(t) for t in costs):
        return dict(available=False, reason="invalid_cost")
    eligible = [r for r, g in enumerate(admission["rank_gates"]) if g is None]
    safe = [r for r in eligible if _lower_cost(costs[r], costs[native])]
    proposed = min(
        safe,
        key=lambda r: (costs[r], estimates[r], decision["scores_ms"][r], r != decision["rank"], r),
        default=None,
    )
    return dict(
        available=True,
        decode_counts=list(decode_counts),
        normalizer=scale,
        penalty_ms=penalties,
        cost_ms=costs,
        q_override=admission["candidate_rank"] if eligible else None,
        proposed_override=proposed,
        vetoed=[r for r in eligible if r not in safe],
    )


def native_gain_evidence(
    cfg, decision, native_view, prompt_tokens, *, unavailable=(), prefill_work_ms=None, decode_counts=None
):
    if native_view is None or type(prompt_tokens) is not int or prompt_tokens <= 0:
        raise ValueError("native gain needs a native preview and actual prompt length")
    candidate, native = decision["rank"], native_view["rank"]
    if any(type(r) is not int or not 0 <= r < cfg.workers for r in (candidate, native)):
        raise ValueError("candidate/native rank outside configured workers")
    for key in ("matches", "effective_belief", "queue_ms", "tiers"):
        if len(decision[key]) != cfg.workers:
            raise ValueError("decision shape differs from workers")
    ref_beta = cfg.beta_ms_per_token[native]
    effective, residual, estimates, cache_savings = [], [], [], []
    for rank in range(cfg.workers):
        match, belief, queue = (decision[k][rank] for k in ("matches", "effective_belief", "queue_ms"))
        if (
            type(match) is not int
            or not 0 <= match <= prompt_tokens
            or not math.isfinite(belief)
            or not 0 <= belief <= 1
            or not math.isfinite(queue)
            or queue < 0
        ):
            raise ValueError("invalid reuse or queue estimate")
        reused = match * belief
        prefill = cfg.beta_ms_per_token[rank] * (prompt_tokens - reused)
        reload_ms = _quoted_reload(cfg, decision, rank, reused)
        effective.append(reused)
        residual.append(prefill)
        estimates.append(cfg.network_ms[rank] + queue + service_ms(cfg, rank) + prefill + reload_ms)
        cache_savings.append(ref_beta * reused - reload_ms)
    if any(not math.isfinite(value) for value in (*estimates, *cache_savings)):
        raise ValueError("unpriced latency estimate is not finite")

    can_balance = (
        cfg.affinity_balance_equal_cache
        and isinstance(prefill_work_ms, (list, tuple))
        and len(prefill_work_ms) == cfg.workers
        and all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in prefill_work_ms)
    )
    equal = _equal_cache(decision) if cfg.affinity_balance_equal_cache else False
    queue_peers = (
        [
            r
            for r in range(cfg.workers)
            if r != native and (equal or (cfg.pairwise_balance and _same_price(decision, r, native)))
        ]
        if cfg.affinity_balance_equal_cache
        else []
    )

    def gate_for(rank):
        if rank == native:
            return "native_already_best"
        if rank in unavailable:
            return "rank_unavailable"
        balance = can_balance and rank in queue_peers
        if balance:
            # An inflight-count difference, rotation or stale metrics alone
            # must not cause an override. Require lower outstanding work too.
            if not _lower_cost(prefill_work_ms[rank], prefill_work_ms[native]) or not _lower_cost(
                decision["queue_ms"][rank], decision["queue_ms"][native]
            ):
                return "no_queue_advantage"
        elif effective[rank] <= 0 or cache_savings[rank] <= cache_savings[native]:
            return "no_native_cache_advantage"
        gain = estimates[native] - estimates[rank]
        floor = cfg.affinity_min_net_saving_ms or 0
        if gain <= floor or (balance and not _lower_cost(floor, gain)):
            return "no_native_latency_advantage"
        if cfg.affinity_native_pressure_guard and pressure_veto(cfg, native_view, rank):
            return "kv_pressure"
        return None

    selection = {}
    if cfg.affinity_ttft_priority:
        # Keep the original capacity-priced recommendation intact for attribution.
        # A vetoed winner need not discard a cheaper, safe second holder.
        gates = [gate_for(r) for r in range(cfg.workers)]
        selection = dict(price_rank=candidate, rank_gates=gates, unavailable_ranks=list(unavailable))
        eligible = [r for r, gate in enumerate(gates) if gate is None]
        if eligible:
            candidate = min(
                eligible, key=lambda r: (estimates[r], decision["scores_ms"][r], r != candidate, r)
            )
        if cfg.pairwise_balance:
            selection.update(queue_peers=queue_peers, all_ranks_equal=equal)
        if cfg.affinity_throughput_mode == "active":
            projection = throughput_projection(
                cfg,
                decision,
                native_view,
                prompt_tokens,
                decode_counts,
                dict(rank_gates=gates, candidate_rank=candidate, unpriced_estimates_ms=estimates),
            )
            selection["throughput"] = projection
            if projection["available"]:
                for r in projection["vetoed"]:
                    gates[r] = "decode_pressure"
                if projection["proposed_override"] is not None:
                    candidate = projection["proposed_override"]
            else:
                for r in eligible:
                    gates[r] = "throughput_missing_load"
        gate = gates[candidate]
        if cfg.affinity_balance_equal_cache:
            balance = can_balance and (candidate in queue_peers or (equal and candidate == native))
            selection["candidate_basis"] = "queue_only" if balance else "cache"
            if balance:
                selection["prefill_work_advantage_ms"] = prefill_work_ms[native] - prefill_work_ms[candidate]
    else:
        gate = gate_for(candidate)
    return dict(
        gate=gate,
        candidate_rank=candidate,
        native_rank=native,
        effective_gain_over_native_tokens=effective[candidate] - effective[native],
        estimated_cache_saving_gain_ms=cache_savings[candidate] - cache_savings[native],
        estimated_prefill_saving_ms=residual[native] - residual[candidate],
        estimated_extra_queue_ms=decision["queue_ms"][candidate] - decision["queue_ms"][native],
        estimated_net_saving_ms=estimates[native] - estimates[candidate],
        min_net_saving_ms=cfg.affinity_min_net_saving_ms or 0.0,
        unpriced_estimates_ms=estimates,
        capacity_price_used_for_admission=False,
        **selection,
    )
