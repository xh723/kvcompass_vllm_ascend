"""Active admission guards and phase-aware work estimates; no engine bookkeeping."""

import math
import time


class PhaseReservations:
    def __init__(self, policy):
        self.policy = policy
        self.entries = {}

    def reserve(self, request_id, rank, prompt_tokens, decision=None):
        if request_id in self.entries:
            raise RuntimeError("duplicate phase reservation")
        reused = 0 if decision is None else decision.matches[rank] * decision.effective_belief[rank]
        prefill = self.policy.cfg.beta_ms_per_token[rank] * max(0, prompt_tokens - reused)
        # One decode occupancy unit, not max_tokens times an uncalibrated coefficient.
        decode = max(1.0, self.policy.cfg.running_ms_per_request)
        entry = {"rank": rank, "phase": "prefill", "prefill_ms": prefill, "decode_ms": decode}
        self.entries[request_id] = entry
        self.policy.reservations[request_id] = (rank, prefill + decode)
        return dict(entry)

    def first_token(self, request_id):
        entry = self.entries.get(request_id)
        if entry is None or entry["phase"] != "prefill":
            return None
        before = self.policy.reservations[request_id][1]
        entry.update(phase="decode", prefill_ms=0.0)
        self.policy.reservations[request_id] = (entry["rank"], entry["decode_ms"])
        return {"before_ms": before, "after_ms": entry["decode_ms"], **entry}

    def release(self, request_id):
        self.policy.reservations.pop(request_id, None)
        return self.entries.pop(request_id, None)

    def snapshot(self):
        workers = self.policy.cfg.workers
        costs, prefills, decodes = [0.0] * workers, [0] * workers, [0] * workers
        for rid, entry in self.entries.items():
            rank = entry["rank"]
            costs[rank] += self.policy.reservations[rid][1]
            (prefills if entry["phase"] == "prefill" else decodes)[rank] += 1
        return {
            "count": len(self.entries),
            "cost_ms": costs,
            "prefill_counts": prefills,
            "decode_counts": decodes,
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
    if len(request.prompt_token_ids) > runtime.max_prompt_tokens:
        return "prompt_budget"
    if len(runtime.discovery.query_cuts(len(request.prompt_token_ids))) > runtime.max_query_cuts:
        return "cut_budget"
    return None


def measured_us(started_ns):
    return (time.perf_counter_ns() - started_ns) / 1000
