"""Active admission guards and phase-aware work estimates; no engine bookkeeping."""

import math
import time

from .hbm_capacity import estimate_hbm_capacity, hbm_capacity_veto
from .load_model import in_scope, service_ms, v2_scope_reason
from .native_gain import native_gain_evidence, pressure_veto

DEFAULT_MAX_QUERY_CUTS = 512


def admission_mode(cfg):
    if not cfg.affinity_admission_enabled:
        return "off"
    if cfg.affinity_ttft_priority:
        return "native_ttft"
    if cfg.affinity_native_gain_guard:
        return "native_gain"
    if cfg.affinity_native_pressure_guard:
        return "native_pressure"
    return "reuse_only" if cfg.affinity_max_inflight_skew is None else "reuse_and_skew"


def native_lb_view(client):
    """Read-only prediction of the pinned selector, before it mutates counts or rotation."""
    n = len(client.core_engines)
    if len(client.lb_engines) != n or n == 0:
        raise ValueError("native load snapshot shape differs from engines")
    waiting, running, usage, inflight, scores = [], [], [], [], []
    for engine, row in zip(client.core_engines, client.lb_engines):
        if len(row) != 3 or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in row):
            raise ValueError("invalid native load snapshot")
        w, r, kv = row
        count = client.engine_inflight[engine]
        if kv > 1 or type(count) is not int or count < 0:
            raise ValueError("invalid native pressure or inflight")
        waiting.append(w)
        running.append(r)
        usage.append(kv)
        inflight.append(count)
        score = max(client.client_count * count, w + r)
        if w:
            score += w * 6.0 * max(0.0, kv - 0.5)
        scores.append(score)
    start = client.eng_start_index % n
    rank = min(range(n), key=lambda r: (scores[r], (r - start) % n))
    return dict(rank=rank, scores=scores, waiting=waiting, running=running, kv_usage=usage, inflight=inflight)


def affinity_admission(
    policy,
    decision,
    native_view=None,
    prompt_tokens=None,
    *,
    output_tokens=None,
    auto_adapt=None,
    active_shared_tokens=None,
    prefill_shared_tokens=None,
):
    """Require relative cache gain; optionally bound the override's request occupancy."""
    cfg = policy.cfg
    if not cfg.affinity_admission_enabled:
        return None, None
    rank = decision.rank
    effective = [b * m for b, m in zip(decision.effective_belief, decision.matches)]
    counts = list(policy.native_inflight)
    detail = {
        "mode": admission_mode(cfg),
        "candidate_rank": rank,
        "effective_reuse_tokens": effective,
        "native_inflight": counts,
        "candidate_inflight_skew": counts[rank] - min(counts),
        "max_inflight_skew": cfg.affinity_max_inflight_skew,
    }
    if cfg.affinity_native_gain_guard:
        try:
            evidence = native_gain_evidence(cfg, decision.to_dict(), native_view, prompt_tokens)
        except (ValueError, TypeError, KeyError):
            return "native_gain_unavailable", detail
        detail.update(evidence, native_lb=native_view)
        return evidence["gate"], detail
    if cfg.affinity_native_pressure_guard:
        detail["native_lb"] = native_view
        if native_view is None:
            return "native_pressure_unavailable", detail
        native_rank = native_view["rank"]
        detail["kv_pressure_threshold"] = cfg.affinity_kv_pressure_threshold
        if cfg.affinity_ttft_priority or cfg.affinity_min_net_saving_ms is not None:
            now = time.monotonic()
            unavailable = [r for r, until in enumerate(policy.unhealthy_until) if now < until]
            try:
                evidence = native_gain_evidence(
                    cfg,
                    decision.to_dict(),
                    native_view,
                    prompt_tokens,
                    unavailable=unavailable,
                    prefill_work_ms=policy.phase_load.get("prefill_work_ms"),
                    decode_counts=policy.phase_load.get("decode_counts"),
                    output_tokens=output_tokens,
                    prefill_counts=policy.phase_load.get("prefill_counts"),
                    prefill_prompt_tokens=policy.phase_load.get("prefill_prompt_tokens"),
                    decode_context_tokens=policy.phase_load.get("decode_context_tokens"),
                    decode_remaining_tokens=policy.phase_load.get("decode_remaining_tokens"),
                    total_remaining_output_tokens=policy.phase_load.get("total_remaining_output_tokens"),
                    remaining_output_complete=policy.phase_load.get("remaining_output_complete"),
                    auto_adapt=auto_adapt,
                    active_shared_tokens=active_shared_tokens,
                    prefill_shared_tokens=prefill_shared_tokens,
                )
            except (ValueError, TypeError, KeyError):
                return "native_gain_unavailable", detail
            detail.update(evidence)
            rank = evidence["candidate_rank"]
            detail["candidate_inflight_skew"] = counts[rank] - min(counts)
            detail["gain_over_native_tokens"] = evidence["effective_gain_over_native_tokens"]
            detail["cache_saving_gain_over_native_ms"] = evidence["estimated_cache_saving_gain_ms"]
            return evidence["gate"], detail
        ref_beta = cfg.beta_ms_per_token[native_rank]
        candidate_saving = ref_beta * effective[rank] - decision.reload_ms(cfg, rank)
        native_saving = ref_beta * effective[native_rank] - decision.reload_ms(cfg, native_rank)
        detail["gain_over_native_tokens"] = effective[rank] - effective[native_rank]
        detail["cache_saving_gain_over_native_ms"] = candidate_saving - native_saving
        if rank == native_rank:
            return "native_already_best", detail
        if effective[rank] <= 0 or candidate_saving <= native_saving:
            return "no_native_cache_advantage", detail
        if cfg.affinity_hbm_capacity_guard:
            try:
                plan = estimate_hbm_capacity(
                    cfg,
                    native_view,
                    prompt_tokens,
                    output_tokens=output_tokens,
                    prefill_counts=policy.phase_load.get("prefill_counts"),
                    prefill_prompt_tokens=policy.phase_load.get("prefill_prompt_tokens"),
                    active_shared_tokens=active_shared_tokens,
                    prefill_shared_tokens=prefill_shared_tokens,
                )
            except (ValueError, TypeError):
                plan = None
            if plan is not None:
                detail["hbm_capacity"] = plan
                if hbm_capacity_veto(plan, rank, native_rank):
                    return "hbm_capacity", detail
                return None, detail
        if pressure_veto(cfg, native_view, rank):
            return "kv_pressure", detail
        return None, detail
    ref_beta = min(cfg.beta_ms_per_token)
    savings = [ref_beta * eff - decision.reload_ms(cfg, r) for r, eff in enumerate(effective)]
    detail["cache_saving_ms"] = savings
    if effective[rank] <= 0 or savings[rank] <= min(savings):
        return "no_cache_advantage", detail
    if (
        cfg.affinity_max_inflight_skew is not None
        and detail["candidate_inflight_skew"] > cfg.affinity_max_inflight_skew
    ):
        return "inflight_skew", detail
    return None, detail


class PhaseReservations:
    def __init__(self, policy):
        self.policy = policy
        self.entries = {}
        policy.phase_entries = self.entries

    def reserve(self, request_id, rank, prompt_tokens, decision=None, *, output_tokens=None):
        if request_id in self.entries:
            raise RuntimeError("duplicate phase reservation")
        reused = 0 if decision is None else decision.matches[rank] * decision.effective_belief[rank]
        cfg = self.policy.cfg
        work = cfg.beta_ms_per_token[rank] * max(0, prompt_tokens - reused)
        if decision is not None:
            work += decision.reload_ms(cfg, rank)
        prefill = work + service_ms(cfg, rank)
        # One decode occupancy unit, not max_tokens times an uncalibrated coefficient.
        decode = 0.0 if cfg.load_model == "calibrated_phase" else max(1.0, cfg.running_ms_per_request)
        entry = {
            "rank": rank,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens if type(output_tokens) is int and output_tokens > 0 else None,
            "generated_tokens": 0,
            "phase": "prefill",
            "prefill_ms": prefill,
            "prefill_work_ms": work,
            "decode_ms": decode,
            "retained_prefill_ms": 0.0,
            "in_scope": in_scope(cfg, prompt_tokens)
            and (
                cfg.load_model != "calibrated_phase"
                or cfg.phase_load_model["schema"] != "phase-load-v2"
                or output_tokens == cfg.phase_load_model["output_tokens"]
            ),
        }
        self.entries[request_id] = entry
        self.policy.reservations[request_id] = (rank, prefill + decode)
        return dict(entry)

    def progress(self, request_id, generated_tokens):
        entry = self.entries.get(request_id)
        if entry is not None and type(generated_tokens) is int and generated_tokens >= 0:
            entry["generated_tokens"] = generated_tokens

    def first_token(self, request_id):
        entry = self.entries.get(request_id)
        if entry is None or entry["phase"] != "prefill":
            return None
        before = self.policy.reservations[request_id][1]
        retained = entry["prefill_ms"] if self.policy.cfg.prefill_reservation_release == "completion" else 0.0
        entry.update(phase="decode", prefill_ms=0.0, prefill_work_ms=0.0)
        # Retained work is a routing proxy, not unfinished physical prefill work.
        entry["retained_prefill_ms"] = retained
        after = retained + entry["decode_ms"]
        self.policy.reservations[request_id] = (entry["rank"], after)
        return {
            "before_ms": before,
            "after_ms": after,
            "released_prefill_ms": max(0.0, before - after),
            "release_policy": self.policy.cfg.prefill_reservation_release,
            **entry,
        }

    def release(self, request_id):
        self.policy.reservations.pop(request_id, None)
        return self.entries.pop(request_id, None)

    def snapshot(self):
        workers = self.policy.cfg.workers
        costs, prefills, decodes = [0.0] * workers, [0] * workers, [0] * workers
        work = [0.0] * workers
        retained = [0.0] * workers
        prefill_prompts = [0] * workers
        decode_context = [0] * workers
        decode_remaining = [0] * workers
        total_remaining = [0] * workers
        remaining_complete = [True] * workers
        contract = getattr(self.policy.cfg, "engine_contract", None)
        max_model_len = (
            (contract.get("runtime_limits") or {}).get("max_model_len")
            if isinstance(contract, dict)
            else None
        )
        for rid, entry in self.entries.items():
            rank = entry["rank"]
            costs[rank] += self.policy.reservations[rid][1]
            work[rank] += entry["prefill_work_ms"]
            retained[rank] += entry["retained_prefill_ms"]
            prompt = entry["prompt_tokens"]
            done = entry.get("generated_tokens", 0)
            limit = entry.get("output_tokens")
            if type(limit) is int and limit > 0:
                if type(max_model_len) is int and max_model_len > prompt:
                    limit = min(limit, max_model_len - prompt)
                rem = max(1, limit - done)
            else:
                rem = None
                remaining_complete[rank] = False
            if entry["phase"] == "prefill":
                prefills[rank] += 1
                prefill_prompts[rank] += prompt
                if rem is not None:
                    total_remaining[rank] += rem
            else:
                decodes[rank] += 1
                decode_context[rank] += prompt + done
                if rem is not None:
                    decode_remaining[rank] += rem
                    total_remaining[rank] += rem
        return {
            "count": len(self.entries),
            "cost_ms": costs,
            "prefill_work_ms": work,
            "retained_prefill_ms": retained,
            "prefill_counts": prefills,
            "decode_counts": decodes,
            "prefill_prompt_tokens": prefill_prompts,
            "decode_context_tokens": decode_context,
            "decode_remaining_tokens": decode_remaining,
            "total_remaining_output_tokens": total_remaining,
            "remaining_output_complete": remaining_complete,
            "out_of_scope": sum(not e["in_scope"] for e in self.entries.values()),
        }


def validate_options(budget_ms, max_prompt_tokens, max_query_cuts):
    if not math.isfinite(budget_ms) or budget_ms <= 0:
        raise ValueError("selection budget must be positive and finite")
    if max_prompt_tokens <= 0 or max_query_cuts <= 0:
        raise ValueError("prompt and query-cut bounds must be positive")


def active_guard(runtime, client, request, bypass):
    if bypass:
        return bypass
    if runtime.active_disabled_by_file:
        return "manual_disable"
    if runtime.last_error is not None or runtime.closed:
        return "observer_disabled"
    if len(runtime.pending) >= runtime.max_pending or request.request_id in runtime.pending:
        return "tracking_capacity"
    if getattr(client.resources, "engine_dead", False):
        return "engine_dead"
    statuses = getattr(client, "_engine_status", {})
    if statuses and any(s.get("status") != "healthy" for s in statuses.values()):
        return "engine_status"
    if not runtime.cfg.affinity_enabled:
        return "affinity_disabled"
    if not getattr(runtime.discovery.index, "healthy", True):
        return "index_unhealthy"
    if not runtime.policy.metrics_fresh():
        return "stale_metrics"
    if not all(runtime.discovery.fresh(r) for r in range(runtime.cfg.workers)):
        return "stale_events"
    if runtime.cfg.hbm_load_mode == "active":
        from .engine_load import scope_reason

        reason = scope_reason(
            runtime.cfg,
            runtime.policy.engine_feature_snapshot,
            len(request.prompt_token_ids),
            getattr(request.sampling_params, "max_tokens", None),
        )
        if reason:
            return reason
    if len(request.prompt_token_ids) > runtime.max_prompt_tokens:
        return "prompt_budget"
    if runtime.cfg.load_model == "calibrated_phase":
        if not in_scope(runtime.cfg, len(request.prompt_token_ids)):
            return "load_model_context"
        if runtime.policy.phase_load["out_of_scope"]:
            return "load_model_pending_context"
        if runtime.cfg.phase_load_model["schema"] == "phase-load-v2":
            reason = v2_scope_reason(
                runtime.cfg,
                runtime.policy.phase_load,
                runtime.policy.decode_occupancy(),
                sum(runtime.policy.native_inflight),
                getattr(request.sampling_params, "max_tokens", None),
            )
            if reason:
                return reason
        elif max(runtime.policy.decode_occupancy()) > runtime.cfg.phase_load_model["decode_counts"][-1]:
            return "load_model_capacity"
    if len(runtime.discovery.query_cuts(len(request.prompt_token_ids))) > runtime.max_query_cuts:
        return "cut_budget"
    return None


def measured_us(started_ns):
    return (time.perf_counter_ns() - started_ns) / 1000
