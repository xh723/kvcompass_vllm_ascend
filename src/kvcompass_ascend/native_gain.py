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
    d, s = quote["expected_dram"], quote["expected_ssd"]
    cost = reload_cost_ms(cfg, DRAM, d) + reload_cost_ms(cfg, SSD, s)
    if (
        any(type(n) is not int or n < 0 for n in counts)
        or sum(counts) != decision["matches"][rank]
        or not math.isclose(quote["expected_tokens"], reused, abs_tol=1e-8)
        or not (0 <= d <= counts[1] and 0 <= s <= counts[2])
        or not -1e-8 <= reused - d - s <= counts[0] + 1e-8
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


def check_coalesced_rank(cfg, native_view, rank, estimates):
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
    return None, saving


def _equal_cache(decision):
    """All ranks must agree on raw and expected coverage, not just prefix length."""
    if len(set(decision["matches"])) != 1 or len(set(decision["tiers"])) != 1:
        return False
    if decision["matches"][0] and len(set(decision["effective_belief"])) != 1:
        return False
    quotes = decision.get("tier_quotes")
    return quotes is None or all(q == quotes[0] for q in quotes)


def native_gain_evidence(cfg, decision, native_view, prompt_tokens, *, unavailable=(), prefill_work_ms=None):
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

    balance = (
        cfg.affinity_balance_equal_cache
        and _equal_cache(decision)
        and isinstance(prefill_work_ms, (list, tuple))
        and len(prefill_work_ms) == cfg.workers
        and all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in prefill_work_ms)
    )

    def gate_for(rank):
        if rank == native:
            return "native_already_best"
        if rank in unavailable:
            return "rank_unavailable"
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
        gate = gates[candidate]
        if cfg.affinity_balance_equal_cache:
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
