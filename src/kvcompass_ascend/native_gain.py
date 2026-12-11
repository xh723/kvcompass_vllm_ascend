"""Single-request estimates relative to the pinned native candidate; no counterfactual actual hit claim."""

import math

from .index import reload_cost_ms
from .load_model import service_ms


def cache_saving_ms(cfg, tier: int, reused: float, ref_beta: float) -> float:
    """Net prefill-vs-reload cache saving evaluated at a symmetric reference beta."""
    if reused <= 0:
        return 0.0
    return ref_beta * reused - reload_cost_ms(cfg, tier, reused)


def native_gain_evidence(cfg, decision, native_view, prompt_tokens):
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
        reload_ms = reload_cost_ms(cfg, decision["tiers"][rank], reused)
        effective.append(reused)
        residual.append(prefill)
        estimates.append(cfg.network_ms[rank] + queue + service_ms(cfg, rank) + prefill + reload_ms)
        cache_savings.append(cache_saving_ms(cfg, decision["tiers"][rank], reused, ref_beta))
    if any(not math.isfinite(value) for value in (*estimates, *cache_savings)):
        raise ValueError("unpriced latency estimate is not finite")
    gain_tokens = effective[candidate] - effective[native]
    cache_saving_gain_ms = cache_savings[candidate] - cache_savings[native]
    net_ms = estimates[native] - estimates[candidate]
    if candidate == native:
        gate = "native_already_best"
    elif effective[candidate] <= 0 or cache_saving_gain_ms <= 0:
        gate = "no_native_cache_advantage"
    elif net_ms <= 0:
        gate = "no_native_latency_advantage"
    else:
        gate = None
    return dict(
        gate=gate,
        candidate_rank=candidate,
        native_rank=native,
        effective_gain_over_native_tokens=gain_tokens,
        estimated_cache_saving_gain_ms=cache_saving_gain_ms,
        estimated_prefill_saving_ms=residual[native] - residual[candidate],
        estimated_extra_queue_ms=decision["queue_ms"][candidate] - decision["queue_ms"][native],
        estimated_net_saving_ms=net_ms,
        unpriced_estimates_ms=estimates,
        capacity_price_used_for_admission=False,
    )
