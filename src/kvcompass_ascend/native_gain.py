"""Single-request estimates relative to the pinned native candidate; no counterfactual actual hit claim."""

import math

from .auto_adapt import validate_auto_adapt_snapshot
from .hbm_capacity import estimate_hbm_capacity, hbm_capacity_veto
from .index import DRAM, SSD, reload_cost_ms
from .load_model import service_ms


def _external_tokens(decision, rank, reused):
    quotes = decision.get("tier_quotes")
    if quotes is not None:
        quote = quotes[rank]
        return float(quote["expected_dram"]) + float(quote["expected_ssd"])
    return float(reused) if decision["tiers"][rank] in (DRAM, SSD) else 0.0


def _pressure_or_capacity_gate(cfg, native_view, rank, capacity_plan=None):
    if cfg.affinity_hbm_capacity_guard and capacity_plan is not None:
        return "hbm_capacity" if hbm_capacity_veto(capacity_plan, rank, native_view["rank"]) else None
    if cfg.affinity_native_pressure_guard and pressure_veto(cfg, native_view, rank):
        return "kv_pressure"
    return None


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


def check_coalesced_rank(cfg, native_view, rank, estimates, throughput=None, *, capacity_plan=None):
    """Recheck the final rank. A matching request digest proves no future local hit."""
    if cfg.affinity_hbm_capacity_guard and capacity_plan is not None:
        if hbm_capacity_veto(capacity_plan, rank, native_view["rank"]):
            return "coalesce_hbm_capacity", None
    elif cfg.affinity_native_pressure_guard and pressure_veto(cfg, native_view, rank):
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
    if cfg.affinity_throughput_mode in ("active", "pd_balanced"):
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


def _same_price(decision, rank, native, *, allow_unquoted=False):
    """Directional equality. Never trade away unpriced local evidence to balance a queue."""
    if any(decision[k][rank] != decision[k][native] for k in ("matches", "tiers")):
        return False
    if not decision["matches"][rank]:
        return True
    if decision["effective_belief"][rank] != decision["effective_belief"][native]:
        return False
    quotes = decision.get("tier_quotes")
    if not quotes:
        return allow_unquoted
    a, b = quotes[rank], quotes[native]
    return a.get("shared_floor_hbm", 0) >= b.get("shared_floor_hbm", 0) and all(
        a[k] == b[k]
        for k in ("hbm", "dram", "ssd", "expected_tokens", "expected_dram", "expected_ssd", "reload_ms")
    )


def throughput_projection(
    cfg,
    decision,
    view,
    prompt_tokens,
    decode_counts,
    admission,
    *,
    prefill_work_ms=None,
    prefill_counts=None,
    output_tokens=None,
    decode_context_tokens=None,
    decode_remaining_tokens=None,
    total_remaining_output_tokens=None,
    remaining_output_complete=None,
    capacity_plan=None,
    auto_adapt=None,
):
    """Ordinary Q overrides and soft PD / makespan balancing.

    In legacy observe/active modes, score lost decode opportunity as
    residual_ms * decode_counts / mean_inflight.
    In pd_observe/pd_balanced modes:
      - weight active decode load by sequence count, active KV context footprint,
        and remaining decode output tokens (when complete),
      - scale prefill disruption by cold_fraction so low-residual hot HBM hits
        stay pinned while large-residual cold prefills steer away from heavy
        decode ranks (soft PD separation),
      - include external reload bandwidth contention on decode streams, and
      - admit safe equal-cache peers that improve combined PD/makespan cost.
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
    estimates = admission["unpriced_estimates_ms"]

    if cfg.affinity_throughput_mode not in ("pd_observe", "pd_balanced"):
        penalties = [
            cfg.beta_ms_per_token[r]
            * max(0, prompt_tokens - decision["matches"][r] * decision["effective_belief"][r])
            * n
            / scale
            for r, n in enumerate(decode_counts)
        ]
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

    auto_snap = validate_auto_adapt_snapshot(auto_adapt, cfg.workers) if auto_adapt is not None else None
    cluster_tpot = auto_snap["cluster_tpot_ms"] if auto_snap is not None else None

    total_decodes = sum(decode_counts)
    components = [[n / scale for n in decode_counts]]
    if (
        total_decodes > 0
        and isinstance(decode_context_tokens, (list, tuple))
        and len(decode_context_tokens) == cfg.workers
        and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in decode_context_tokens)
        and sum(decode_context_tokens) > 0
    ):
        mean_ctx = sum(decode_context_tokens) / total_decodes
        components.append([(float(c) / mean_ctx) / scale for c in decode_context_tokens])
    tracked_matches_inflight = True
    if prefill_counts is not None:
        tracked_matches_inflight = (
            isinstance(prefill_counts, (list, tuple))
            and len(prefill_counts) == cfg.workers
            and all(type(c) is int and c >= 0 for c in prefill_counts)
            and all(p + d == n for p, d, n in zip(prefill_counts, decode_counts, inflight))
        )
    rem_complete_ok = tracked_matches_inflight and (
        remaining_output_complete is None
        or (
            isinstance(remaining_output_complete, (list, tuple))
            and len(remaining_output_complete) == cfg.workers
            and all(v is True for v in remaining_output_complete)
        )
    )
    has_total_rem = (
        rem_complete_ok
        and isinstance(total_remaining_output_tokens, (list, tuple))
        and len(total_remaining_output_tokens) == cfg.workers
        and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in total_remaining_output_tokens)
    )
    use_tpot_makespan = cluster_tpot is not None and has_total_rem
    if (
        not use_tpot_makespan
        and total_decodes > 0
        and rem_complete_ok
        and isinstance(decode_remaining_tokens, (list, tuple))
        and len(decode_remaining_tokens) == cfg.workers
        and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in decode_remaining_tokens)
        and sum(decode_remaining_tokens) > 0
    ):
        mean_rem = sum(decode_remaining_tokens) / total_decodes
        components.append([(float(v) / mean_rem) / scale for v in decode_remaining_tokens])
    decode_weight = [
        sum(comp[r] for comp in components) / len(components) for r in range(cfg.workers)
    ]
    makespan_rem = [float(v) for v in total_remaining_output_tokens] if has_total_rem else [0.0] * cfg.workers

    chunk_tokens = None
    if auto_snap is not None and isinstance(cfg.engine_contract, dict):
        limit = (cfg.engine_contract.get("runtime_limits") or {}).get("max_num_batched_tokens")
        if type(limit) is int and limit > 0:
            chunk_tokens = float(limit)

    penalties = []
    for r in range(cfg.workers):
        reused = decision["matches"][r] * decision["effective_belief"][r]
        residual_tokens = max(0.0, prompt_tokens - reused)
        residual_ms = cfg.beta_ms_per_token[r] * residual_tokens
        cold_fraction = residual_tokens / prompt_tokens
        disruption_scale = cold_fraction
        if chunk_tokens is not None and residual_tokens > chunk_tokens:
            disruption_scale = max(
                cold_fraction, min(1.0, (residual_tokens - chunk_tokens) / (4.0 * chunk_tokens))
            )
        reload_ms = _quoted_reload(cfg, decision, r, reused)
        penalties.append((residual_ms * disruption_scale + reload_ms) * decode_weight[r])

    makespan_ms = None
    if use_tpot_makespan:
        marginal_tpot = cluster_tpot * min(0.15, 1.0 / max(2.0, scale))
        makespan_ms = []
        for r in range(cfg.workers):
            if inflight[r] <= 0 or makespan_rem[r] <= 0.0:
                makespan_ms.append(0.0)
            else:
                avg_rem = makespan_rem[r] / inflight[r]
                overlap = (
                    min(float(output_tokens), avg_rem)
                    if type(output_tokens) is int and output_tokens > 0
                    else avg_rem
                )
                raw_mk = marginal_tpot * overlap * (inflight[r] / scale)
                # Smooth strictly-monotonic Michaelis-Menten bound M*x/(x+M):
                # preserves exact ms scale for small x, preserves strict ordering across
                # all remaining lengths, and bounds unbounded max_tokens (< 0.75 * beta * prompt).
                max_mk = 0.75 * cfg.beta_ms_per_token[r] * prompt_tokens
                makespan_ms.append(max_mk * raw_mk / (raw_mk + max_mk) if max_mk > 0.0 else 0.0)

    base = admission.get("effective_estimates_ms") or estimates
    costs = [
        b + p + (makespan_ms[r] if makespan_ms is not None else 0.0)
        for r, (b, p) in enumerate(zip(base, penalties))
    ]
    if not all(math.isfinite(t) for t in costs):
        return dict(available=False, reason="invalid_cost")

    ordinary_eligible = [r for r, g in enumerate(admission["rank_gates"]) if g is None]
    floor = cfg.affinity_min_net_saving_ms or 0.0
    pd_peers = []
    can_balance = admission.get("can_balance")
    if can_balance is None:
        can_balance = (
            cfg.affinity_balance_equal_cache
            and isinstance(prefill_work_ms, (list, tuple))
            and len(prefill_work_ms) == cfg.workers
            and all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in prefill_work_ms)
        )
    if can_balance:
        queue_peers = admission.get("queue_peers") or ()
        gates = admission["rank_gates"]
        for r in queue_peers:
            if gates[r] not in ("no_queue_advantage", "no_native_latency_advantage"):
                continue
            if _pressure_or_capacity_gate(cfg, view, r, capacity_plan) is not None:
                continue
            if _lower_cost(costs[r], costs[native]) and _lower_cost(floor, costs[native] - costs[r]):
                pd_peers.append(r)

    all_candidates = list(dict.fromkeys([*ordinary_eligible, *pd_peers]))
    safe = [r for r in all_candidates if _lower_cost(costs[r], costs[native])]
    pd_admitted = [r for r in pd_peers if r in safe]
    proposed = min(
        safe,
        key=lambda r: (
            costs[r],
            makespan_rem[r],
            base[r],
            estimates[r],
            decision["scores_ms"][r],
            r != decision["rank"],
            r,
        ),
        default=None,
    )
    return dict(
        available=True,
        mode=cfg.affinity_throughput_mode,
        decode_counts=list(decode_counts),
        decode_weight=decode_weight,
        normalizer=scale,
        penalty_ms=penalties,
        cost_ms=costs,
        q_override=admission["candidate_rank"] if ordinary_eligible else None,
        proposed_override=proposed,
        vetoed=[r for r in ordinary_eligible if r not in safe],
        pd_admitted=pd_admitted,
        **(
            {"cluster_tpot_ms": cluster_tpot, "makespan_ms": makespan_ms}
            if makespan_ms is not None
            else {}
        ),
    )


def native_gain_evidence(
    cfg,
    decision,
    native_view,
    prompt_tokens,
    *,
    unavailable=(),
    prefill_work_ms=None,
    decode_counts=None,
    output_tokens=None,
    prefill_counts=None,
    prefill_prompt_tokens=None,
    decode_context_tokens=None,
    decode_remaining_tokens=None,
    total_remaining_output_tokens=None,
    remaining_output_complete=None,
    auto_adapt=None,
    active_shared_tokens=None,
    prefill_shared_tokens=None,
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
    effective, residual, estimates, cache_savings, external_tokens = [], [], [], [], []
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
        external_tokens.append(_external_tokens(decision, rank, reused))
    if any(not math.isfinite(value) for value in (*estimates, *cache_savings)):
        raise ValueError("unpriced latency estimate is not finite")

    auto_snap = validate_auto_adapt_snapshot(auto_adapt, cfg.workers) if auto_adapt is not None else None
    if cfg.affinity_auto_adapt and auto_snap is None:
        raise ValueError("affinity_auto_adapt requires a frozen auto_adapt snapshot")

    stickiness_penalties = None
    effective_estimates = estimates
    use_capacity_price = False
    if auto_snap is not None:
        ratios = auto_snap["hbm_stickiness_ratios"]
        stickiness_penalties = [
            float(ratios[r]) * cfg.beta_ms_per_token[r] * external_tokens[r] for r in range(cfg.workers)
        ]
        effective_estimates = [e + p for e, p in zip(estimates, stickiness_penalties)]
        # On non-shared deployments (pure HBM or per-rank DRAM), missing a local hit forces
        # full cold NPU recomputation on native. Preserve KVCompass's primal-dual capacity price
        # lambda on residual prefill work so high-reuse throughput matches classic B2 while still
        # enforcing Loop 2 (Soft PD / makespan) and Loop 3 (exact HBM capacity guard).
        if not cfg.shared_offload:
            lam = decision.get("capacity_price", 0.0)
            if type(lam) not in (int, float) or not math.isfinite(lam) or lam < 0.0:
                raise ValueError("invalid capacity_price")
            if lam > 0.0:
                effective_estimates = [e + lam * res for e, res in zip(effective_estimates, residual)]
                use_capacity_price = True
    elif cfg.affinity_hbm_stickiness_ratio > 0:
        kv_usage = native_view.get("kv_usage")
        if (
            not isinstance(kv_usage, (list, tuple))
            or len(kv_usage) != cfg.workers
            or any(
                type(u) not in (int, float) or not math.isfinite(u) or not 0.0 <= u <= 1.0 for u in kv_usage
            )
        ):
            raise ValueError("HBM stickiness requires valid native kv_usage")
        stickiness_penalties = [
            cfg.affinity_hbm_stickiness_ratio
            * cfg.beta_ms_per_token[r]
            * external_tokens[r]
            * (1.0 + float(kv_usage[r]))
            for r in range(cfg.workers)
        ]
        effective_estimates = [e + p for e, p in zip(estimates, stickiness_penalties)]

    capacity_plan = (
        estimate_hbm_capacity(
            cfg,
            native_view,
            prompt_tokens,
            output_tokens=output_tokens,
            prefill_counts=prefill_counts,
            prefill_prompt_tokens=prefill_prompt_tokens,
            headroom_override=auto_snap["capacity_headroom"] if auto_snap is not None else None,
            active_shared_tokens=active_shared_tokens,
            prefill_shared_tokens=prefill_shared_tokens,
        )
        if cfg.affinity_hbm_capacity_guard
        else None
    )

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
            if r != native
            and (equal or (cfg.pairwise_balance and _same_price(decision, r, native, allow_unquoted=not cfg.shared_offload)))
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
        gain = effective_estimates[native] - effective_estimates[rank]
        floor = cfg.affinity_min_net_saving_ms or 0
        if gain <= floor or (balance and not _lower_cost(floor, gain)):
            return "no_native_latency_advantage"
        cap_gate = _pressure_or_capacity_gate(cfg, native_view, rank, capacity_plan)
        if cap_gate is not None:
            return cap_gate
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
                eligible,
                key=lambda r: (effective_estimates[r], estimates[r], decision["scores_ms"][r], r != candidate, r),
            )
        if cfg.pairwise_balance:
            selection.update(queue_peers=queue_peers, all_ranks_equal=equal)
        pd_admitted = []
        if cfg.affinity_throughput_mode in ("active", "pd_balanced"):
            proj_admission = dict(
                rank_gates=gates,
                candidate_rank=candidate,
                unpriced_estimates_ms=estimates,
                effective_estimates_ms=effective_estimates,
                queue_peers=queue_peers,
                can_balance=can_balance,
            )
            projection = throughput_projection(
                cfg,
                decision,
                native_view,
                prompt_tokens,
                decode_counts,
                proj_admission,
                prefill_counts=prefill_counts,
                output_tokens=output_tokens,
                decode_context_tokens=decode_context_tokens,
                decode_remaining_tokens=decode_remaining_tokens,
                total_remaining_output_tokens=total_remaining_output_tokens,
                remaining_output_complete=remaining_output_complete,
                capacity_plan=capacity_plan,
                auto_adapt=auto_snap,
            )
            selection["throughput"] = projection
            if projection["available"]:
                for r in projection["vetoed"]:
                    gates[r] = "decode_pressure"
                pd_admitted = list(projection.get("pd_admitted", ()))
                for r in pd_admitted:
                    gates[r] = None
                if projection["proposed_override"] is not None:
                    candidate = projection["proposed_override"]
            else:
                for r in eligible:
                    gates[r] = "throughput_missing_load"
        gate = gates[candidate]
        if cfg.affinity_balance_equal_cache:
            if candidate in pd_admitted:
                selection["candidate_basis"] = "pd_balance"
                selection["prefill_work_advantage_ms"] = prefill_work_ms[native] - prefill_work_ms[candidate]
            else:
                balance = can_balance and (candidate in queue_peers or (equal and candidate == native))
                selection["candidate_basis"] = "queue_only" if balance else "cache"
                if balance:
                    selection["prefill_work_advantage_ms"] = prefill_work_ms[native] - prefill_work_ms[candidate]
    else:
        gate = gate_for(candidate)
    extra = {}
    if stickiness_penalties is not None:
        extra["hbm_stickiness_penalty_ms"] = stickiness_penalties
        extra["effective_estimates_ms"] = effective_estimates
        extra["effective_net_saving_ms"] = effective_estimates[native] - effective_estimates[candidate]
    if capacity_plan is not None:
        extra["hbm_capacity"] = capacity_plan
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
        capacity_price_used_for_admission=use_capacity_price,
        **extra,
        **selection,
    )
