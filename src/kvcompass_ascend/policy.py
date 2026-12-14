"""Paper Section 3.4 score, cache-belief feedback, and conservative load estimates."""

import math
import time
from dataclasses import asdict, dataclass

from prometheus_client.parser import text_string_to_metric_families

from .cache_pressure import PRESSURE_METRICS, CachePressure
from .index import DRAM, HBM, NONE, SSD, prefix_keys, reload_cost_ms
from .load_model import decode_penalty, phase_v2_queue, service_ms


@dataclass(frozen=True, slots=True)
class TierQuote:
    """Non-overlapping coverage of one legal cut. The two external counts are estimates."""

    hbm: int
    dram: int
    ssd: int
    expected_tokens: float
    expected_dram: float
    expected_ssd: float
    reload_ms: float
    # An independent full shared path is quoted, with this much local evidence.
    # Under conditional pricing expected_tokens - expected_dram - expected_ssd
    # is the expected local contribution. Never add the raw evidence to coverage.
    shared_floor_hbm: int = 0


def _conditional_quote(cfg, local_path, shared_path, beliefs):
    """Price uncovered tokens only when a complete shared chain backs the same cut."""
    h, d, s = local_path
    _, fd, fs = shared_path
    bh, bd, bs = beliefs
    # The suffix after a joint HBM hit is still needed. Only shared tokens
    # *under* the local prefix are available to repair a local shortfall.
    overlap_d, overlap_s = fd - d, fs - s
    if overlap_d < 0 or overlap_s < 0 or overlap_d + overlap_s != h:
        return None
    local = h * bh
    missing = h - local
    if overlap_d and overlap_s:
        # Media order inside the prefix isn't available in the histogram.
        # Assume the more expensive medium survives into the uncovered tail,
        # and don't count on better than the lower of the two coverage ratios.
        if cfg.gamma_ms_per_token > cfg.gamma_ssd_ms_per_token:
            # A cheaper SSD slope plus a setup fee gives no clear worst ordering.
            return None
        missing_s = min(missing, overlap_s)
        confidence = min(bd, bs)
        ed = d * bd + (missing - missing_s) * confidence
        es = s * bs + missing_s * confidence
    else:
        ed = (d + (missing if overlap_d else 0)) * bd
        es = (s + (missing if overlap_s else 0)) * bs
    # One setup for the entire estimated SSD read, even if its tokens span
    # both the original suffix and the local shortfall.
    reload = reload_cost_ms(cfg, DRAM, ed) + reload_cost_ms(cfg, SSD, es)
    expected = min(fd + fs, local + ed + es)
    return TierQuote(0, fd, fs, expected, ed, es, reload, h)


@dataclass
class Decision:
    rank: int | None
    matches: list[int]
    tiers: list[int]
    queue_ms: list[float]
    scores_ms: list[float]
    capacity_price: float
    reason: str
    effective_belief: list[float]
    timing_us: dict | None = None
    first_token_estimates_ms: list[float] | None = None
    tier_quotes: list[TierQuote] | None = None

    def reload_ms(self, cfg, rank: int) -> float:
        if self.tier_quotes is not None:
            return self.tier_quotes[rank].reload_ms
        return reload_cost_ms(cfg, self.tiers[rank], self.effective_belief[rank] * self.matches[rank])

    def avoided_prefix_ms(self, cfg, rank: int, depth: int) -> float:
        """Conservative co-location bound, never charge a local block or a partial SSD setup."""
        match = self.matches[rank]
        cost = cfg.beta_ms_per_token[rank] * max(0, depth - match)
        if not self.tier_quotes:
            return cost + reload_cost_ms(cfg, self.tiers[rank], min(depth, match))
        quote = self.tier_quotes[rank]
        if depth >= match:
            return cost + quote.reload_ms
        # The histogram does not encode external block order. Price a partial overlap
        # at the cheaper rate first. A remaining SSD suffix can still incur its setup.
        local = quote.hbm
        if quote.shared_floor_hbm and cfg.affinity_conditional_reload:
            # A shorter coalesced prefix overlapping local evidence may avoid
            # no external traffic. Don't credit the potential fallback copy.
            local = quote.shared_floor_hbm
        overlap = max(0, depth - local)
        prices = sorted(((cfg.gamma_ms_per_token, quote.dram), (cfg.gamma_ssd_ms_per_token, quote.ssd)))
        (cheap, count), (expensive, _) = prices
        return min(quote.reload_ms, cheap * min(count, overlap) + expensive * max(0, overlap - count))

    def to_dict(self):
        return asdict(self)


def parse_load_metrics(text: str, workers: int, *, pressure=None) -> tuple[list[float], list[float]]:
    names = ("vllm:num_requests_running", "vllm:num_requests_waiting")
    values: dict[str, dict[int, float]] = {name: {} for name in names}
    optional = []
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if pressure is not None and sample.name in PRESSURE_METRICS:
                optional.append(sample)
            if sample.name not in values:
                continue
            # An aggregated metric without engine labels is not per-rank telemetry.
            rank = int(sample.labels["engine"])
            if rank in values[sample.name]:
                raise ValueError("duplicate engine sample; check served model/metrics source")
            if sample.value < 0 or not sample.value < float("inf"):
                raise ValueError("invalid load metric")
            values[sample.name][rank] = sample.value
    if any(set(v) != set(range(workers)) for v in values.values()):
        raise ValueError("metrics must expose running and waiting for every DP engine")
    if pressure is not None:
        pressure.observe(optional)
    return tuple([values[name][i] for i in range(workers)] for name in names)


class RouterPolicy:
    def __init__(self, cfg, discovery):
        self.cfg, self.discovery = cfg, discovery
        self.running = [0.0] * cfg.workers
        self.waiting = [0.0] * cfg.workers
        self.metrics_at = 0.0
        self.metrics_error: str | None = "not yet scraped"
        self.cache_pressure = CachePressure(cfg.workers)
        self.belief = [1.0] * cfg.workers
        self.shared_belief: dict[int, float] = {DRAM: 1.0, SSD: 1.0}
        self.reservations: dict[str, tuple[int, float]] = {}
        self.inflight_floor_ms = [0.0] * cfg.workers
        self.native_inflight = [0] * cfg.workers
        self.phase_load = {
            "prefill_counts": [0] * cfg.workers,
            "decode_counts": [0] * cfg.workers,
            "prefill_work_ms": [0.0] * cfg.workers,
            "out_of_scope": 0,
        }
        self.unhealthy_until = [0.0] * cfg.workers
        self.idle_since = [time.monotonic()] * cfg.workers
        self.rotation = 0
        self.profile_enabled = False
        self.trusted_token_ids = False
        self.lookup_timing_us = {}
        self.lookup_quotes = None
        self.engine_progress = [None] * cfg.workers
        self.phase_entries = {}
        self.engine_feature_snapshot = None
        self.engine_forecast = None

    def update_metrics(self, text: str) -> None:
        self.running, self.waiting = parse_load_metrics(text, self.cfg.workers, pressure=self.cache_pressure)
        self.metrics_at = time.monotonic()
        self.metrics_error = None
        for r in range(self.cfg.workers):
            if self.running[r] or self.waiting[r] or any(x[0] == r for x in self.reservations.values()):
                self.idle_since[r] = self.metrics_at

    def metrics_fresh(self) -> bool:
        return self.metrics_error is None and time.monotonic() - self.metrics_at < self.cfg.metrics_ttl_s

    def queues(self) -> list[float]:
        reserved = [0.0] * self.cfg.workers
        for rank, cost in self.reservations.values():
            reserved[rank] += cost
        if self.cfg.load_model == "calibrated_phase":
            occupancy = self.decode_occupancy()
            if self.cfg.phase_load_model["schema"] == "phase-load-v2":
                return [
                    phase_v2_queue(
                        self.cfg.phase_load_model, r, self.phase_load["prefill_work_ms"][r], occupancy[r]
                    )
                    for r in range(self.cfg.workers)
                ]
            return [
                reserved[r] + decode_penalty(self.cfg.phase_load_model, r, occupancy[r])
                for r in range(self.cfg.workers)
            ]
        reserved = [max(cost, self.inflight_floor_ms[r]) for r, cost in enumerate(reserved)]
        if not self.metrics_fresh():
            return reserved
        return [
            max(
                reserved[r],
                self.waiting[r] * self.cfg.queue_ms_per_request
                + self.running[r] * self.cfg.running_ms_per_request,
            )
            for r in range(self.cfg.workers)
        ]

    def decode_occupancy(self):
        """Charge untracked/native or lagged metric requests once, as unknown competitors."""
        result = []
        for r in range(self.cfg.workers):
            prefills, decodes = self.phase_load["prefill_counts"][r], self.phase_load["decode_counts"][r]
            total = self.native_inflight[r]
            if self.metrics_fresh():
                total = max(total, math.ceil(self.running[r] + self.waiting[r]))
            result.append(decodes + max(0, total - prefills - decodes))
        return result

    def lookup(self, tokens: list[int]) -> tuple[list[int], list[int]]:
        started = time.perf_counter_ns() if self.profile_enabled else 0
        self.lookup_quotes = None
        matches, tiers = [0] * self.cfg.workers, [NONE] * self.cfg.workers
        if not self.cfg.affinity_enabled:
            return matches, tiers
        # A generation request needs the final prompt position to produce logits.
        cuts = self.discovery.query_cuts(len(tokens))
        keys = prefix_keys(tokens, cuts, self.cfg.namespace, trusted_token_ids=self.trusted_token_ids)
        hashed = time.perf_counter_ns() if started else 0
        cfg = self.cfg
        if self.discovery.segmented:
            # A local prefix can eliminate most of a shared read. Evaluate legal
            # paths before reducing the result to a single compatibility tier.
            best = [0.0] * cfg.workers
            quotes = [TierQuote(0, 0, 0, 0.0, 0.0, 0.0, 0.0)] * cfg.workers
            weights = [
                tuple(self._effective_belief(r, t, cfg.policy) for t in (HBM, DRAM, SSD))
                for r in range(cfg.workers)
            ]
            # A failed local prediction need not imply cold prefill. At the same
            # cut a complete shared chain is also available on a dual holder.
            # At full HBM confidence a second chain cannot improve a local hit.
            use_floor = (
                cfg.engine_state_offload_tiers
                and (cfg.cpu_scope == "shared" or (cfg.ssd_enabled and cfg.ssd_scope == "shared"))
                and any(bh < 1.0 for bh, _, _ in weights)
            )
            shared_cuts = {} if use_floor else None
            paths = self.discovery.tier_segments(keys, shared_cuts=shared_cuts)
            for cut, segments in paths.items():
                whole = shared_cuts.get(cut) if shared_cuts else None
                for r, (h, d, s) in enumerate(segments):
                    if not (h or d or s):
                        continue
                    bh, bd, bs = weights[r]
                    expected = h * bh + d * bd + s * bs
                    reload = reload_cost_ms(cfg, DRAM, d * bd) + reload_cost_ms(cfg, SSD, s * bs)
                    saving = cfg.beta_ms_per_token[r] * expected - reload
                    quote = None
                    if h and bh < 1.0 and whole:
                        _, fd, fs = whole
                        fallback_expected = fd * bd + fs * bs
                        fallback_cost = reload_cost_ms(cfg, DRAM, fd * bd) + reload_cost_ms(cfg, SSD, fs * bs)
                        fallback_saving = cfg.beta_ms_per_token[r] * fallback_expected - fallback_cost
                        if fallback_saving > saving:
                            saving = fallback_saving
                            quote = TierQuote(
                                0, fd, fs, fallback_expected, fd * bd, fs * bs, fallback_cost, h
                            )
                        if cfg.affinity_conditional_reload and bh > 0:
                            conditional = _conditional_quote(cfg, (h, d, s), whole, weights[r])
                            if conditional is not None:
                                value = (
                                    cfg.beta_ms_per_token[r] * conditional.expected_tokens
                                    - conditional.reload_ms
                                )
                                if value > saving:
                                    quote, saving = conditional, value
                    if saving > best[r]:
                        best[r] = saving
                        quote = quote or TierQuote(h, d, s, expected, d * bd, s * bs, reload)
                        matches[r], tiers[r] = cut, SSD if quote.ssd else DRAM if quote.dram else HBM
                        quotes[r] = quote
            self.lookup_quotes = quotes
        else:
            for cut, key in keys.items():
                packed = self.discovery.index.lookup(key)
                for r in range(cfg.workers):
                    raw_tier = (packed >> (2 * r)) & 3
                    if raw_tier in (HBM, DRAM) and self.discovery.fresh(r):
                        # Each published cut already validates its complete attention chain
                        # and checkpoint endpoint. Sparse Mamba checkpoints need not exist
                        # at all shallower cuts.
                        matches[r], tiers[r] = cut, raw_tier
        if started:
            self.lookup_timing_us = {
                "identity": (hashed - started) / 1000,
                "index_and_holder_scan": (time.perf_counter_ns() - hashed) / 1000,
                "query_cuts": len(keys),
            }
        return matches, tiers

    def decide(self, tokens: list[int], allow_affinity: bool = True) -> Decision:
        started = time.perf_counter_ns() if self.profile_enabled else 0
        self.lookup_timing_us = {}
        if self.cfg.policy == "internal":
            zero = [0] * self.cfg.workers
            return Decision(
                None, zero[:], zero[:], zero[:], zero[:], 0.0, "internal", [1.0] * self.cfg.workers
            )
        q = self.queues()
        self.lookup_quotes = None
        matches, tiers = (
            self.lookup(tokens) if allow_affinity else ([0] * self.cfg.workers, [NONE] * self.cfg.workers)
        )
        available = [r for r in range(self.cfg.workers) if time.monotonic() >= self.unhealthy_until[r]]
        if not available:
            available = list(range(self.cfg.workers))
        lam = min(self.cfg.lambda_max, min(q[r] for r in available) / self.cfg.tau_ms)
        mode = self.cfg.policy
        reason = mode
        if mode == "kvcompass_no_price":
            lam = 0.0
        beliefs = [self._effective_belief(r, tiers[r], mode) for r in range(self.cfg.workers)]
        quotes = self.lookup_quotes
        if quotes is not None:
            beliefs = [quote.expected_tokens / m if m else 1.0 for quote, m in zip(quotes, matches)]
        if not self.metrics_fresh() and mode.startswith("kvcompass"):
            # Stale load estimates are not evidence of an idle holder.
            mode, reason = "least_load", "stale_metrics_fallback"
        if not mode.startswith("kvcompass"):
            lam = 0.0  # These policies do not apply a capacity multiplier.
        scores = []
        forecasts = []
        for r in range(self.cfg.workers):
            effective = beliefs[r] * matches[r]
            residual = self.cfg.beta_ms_per_token[r] * max(0, len(tokens) - effective)
            reload_ms = quotes[r].reload_ms if quotes else reload_cost_ms(self.cfg, tiers[r], effective)
            forecast = self.cfg.network_ms[r] + q[r] + service_ms(self.cfg, r) + residual + reload_ms
            forecasts.append(forecast)
            score = self.cfg.network_ms[r] + q[r] + service_ms(self.cfg, r) + (1 + lam) * residual + reload_ms
            if mode == "least_load":
                score = q[r]
            elif mode == "prefix_only":
                score = self.cfg.network_ms[r] + residual + reload_ms
            elif mode == "round_robin":
                score = 0.0
            scores.append(score)
        if any(not math.isfinite(v) for v in (*q, *scores, *forecasts, lam)):
            raise ValueError("non-finite routing score; do not dispatch from an invalid estimate")
        start = self.rotation % self.cfg.workers
        self.rotation += 1
        rank = min(available, key=lambda r: (scores[r], (r - start) % self.cfg.workers))
        timing = None
        if started:
            total = (time.perf_counter_ns() - started) / 1000
            timing = {
                **self.lookup_timing_us,
                "total": total,
                "queue_and_score": max(
                    0,
                    total
                    - self.lookup_timing_us.get("identity", 0)
                    - self.lookup_timing_us.get("index_and_holder_scan", 0),
                ),
            }
        decision = Decision(
            rank,
            matches,
            tiers,
            q,
            scores,
            lam,
            reason,
            beliefs,
            timing,
            forecasts if self.cfg.load_model == "calibrated_phase" else None,
            quotes,
        )
        self.engine_forecast = None
        # Q observes progress only after admission, coalescing and the selection
        # time limit. No speculative queue estimate can alter its dispatch.
        if self.cfg.hbm_load_mode != "off" and not self.cfg.affinity_admission_enabled:
            from .engine_load import queues, scope_reason

            reason = scope_reason(
                self.cfg,
                self.engine_feature_snapshot,
                len(tokens),
                getattr(self, "current_output_tokens", None),
            )
            if reason:
                self.engine_forecast = dict(available=False, reason=reason)
            else:
                model = self.cfg.hbm_load_model
                proposed_q = queues(model, self.engine_feature_snapshot)
                proposed_lam = min(
                    self.cfg.lambda_max, min(proposed_q[r] for r in available) / self.cfg.tau_ms
                )
                proposed_scores, proposed_forecast = [], []
                for r in range(self.cfg.workers):
                    reused = beliefs[r] * matches[r]
                    residual = self.cfg.beta_ms_per_token[r] * (len(tokens) - reused)
                    reload = decision.reload_ms(self.cfg, r)
                    common = self.cfg.network_ms[r] + proposed_q[r] + model["service_ms"][r] + reload
                    proposed_forecast.append(common + residual)
                    proposed_scores.append(common + (1 + proposed_lam) * residual)
                if any(not math.isfinite(v) for v in (*proposed_q, *proposed_scores, *proposed_forecast)):
                    raise ValueError("non-finite engine-progress estimate")
                proposed_rank = min(
                    available, key=lambda r: (proposed_scores[r], (r - start) % self.cfg.workers)
                )
                self.engine_forecast = dict(
                    available=True,
                    rank=proposed_rank,
                    legacy_rank=rank,
                    queue_ms=proposed_q,
                    scores_ms=proposed_scores,
                    first_token_estimates_ms=proposed_forecast,
                    capacity_price=proposed_lam,
                    mode=self.cfg.hbm_load_mode,
                )
                if self.cfg.hbm_load_mode == "active":
                    decision.rank, decision.queue_ms = proposed_rank, proposed_q
                    decision.scores_ms, decision.capacity_price = proposed_scores, proposed_lam
                    decision.first_token_estimates_ms = proposed_forecast
        if started:
            total = (time.perf_counter_ns() - started) / 1000
            decision.timing_us["total"] = total
            decision.timing_us["queue_and_score"] = max(
                0,
                total
                - self.lookup_timing_us.get("identity", 0)
                - self.lookup_timing_us.get("index_and_holder_scan", 0),
            )
        return decision

    def collect_engine_features(self):
        from .engine_load import build_features

        self.engine_feature_snapshot = build_features(
            self.cfg,
            self.engine_progress,
            self.phase_entries,
            self.native_inflight,
            epochs=[r.engine_epoch for r in self.discovery.ranks],
        )
        return self.engine_feature_snapshot

    def reserve(self, request_id: str, decision: Decision, prompt_len: int, output_len: int) -> None:
        r = decision.rank
        if r is None:
            return
        residual = max(0, prompt_len - decision.effective_belief[r] * decision.matches[r])
        cost = self.cfg.beta_ms_per_token[r] * residual + max(1, output_len) * self.cfg.running_ms_per_request
        cost += decision.reload_ms(self.cfg, r)
        self.reservations[request_id] = (r, max(1.0, cost))
        self.idle_since[r] = time.monotonic()

    def _is_shared_tier(self, tier: int) -> bool:
        return (tier == DRAM and self.cfg.cpu_scope == "shared") or (
            tier == SSD and self.cfg.ssd_scope == "shared"
        )

    def _effective_belief(self, rank: int, tier: int, mode: str) -> float:
        if mode == "kvcompass_no_belief":
            return 1.0
        if self._is_shared_tier(tier):
            return self.shared_belief[tier]
        return self.belief[rank]

    def finish(
        self,
        request_id: str,
        decision: Decision,
        actual_cached: int | None,
        failed: bool = False,
        *,
        actual_local: int | None = None,
    ) -> None:
        self.reservations.pop(request_id, None)
        rank = decision.rank
        if rank is None:
            return
        self.idle_since[rank] = time.monotonic()
        if failed:
            self.unhealthy_until[rank] = time.monotonic() + self.cfg.metrics_ttl_s
        claimed = decision.matches[rank]
        tier = decision.tiers[rank]
        if decision.tier_quotes and not failed and claimed:
            quote = decision.tier_quotes[rank]
            external = quote.dram + quote.ssd
            if external:
                # Feedback reveals local vs external coverage, not DRAM vs SSD bytes.
                # Score the external claim only beyond H. A promotion into HBM still
                # satisfies it. Never credit a demoted local prefix as an HBM hit.
                alpha = self.cfg.belief_alpha
                local_evidence = quote.hbm or quote.shared_floor_hbm
                if local_evidence and actual_local is not None:
                    ratio = min(1.0, max(0, actual_local) / local_evidence)
                    self.belief[rank] += alpha * (ratio - self.belief[rank])
                if quote.shared_floor_hbm:
                    # A local hit can restore HBM confidence, but does not
                    # confirm the independent shared copy hidden underneath.
                    if actual_local is None or actual_local >= claimed:
                        return
                    # Counts do not identify which tier owns a remaining
                    # suffix after a partial local recovery of a mixed path.
                    if actual_local > 0 and quote.dram and quote.ssd:
                        return
                    external = claimed - actual_local
                if actual_cached is not None:
                    start = actual_local if quote.shared_floor_hbm else quote.hbm
                    ratio = min(1.0, max(0, actual_cached - start) / external)
                    for kind, count in ((DRAM, quote.dram), (SSD, quote.ssd)):
                        if count and self._is_shared_tier(kind):
                            self.shared_belief[kind] += alpha * (ratio - self.shared_belief[kind])
                    if not local_evidence and not self._is_shared_tier(tier):
                        self.belief[rank] += alpha * (ratio - self.belief[rank])
                return
        if actual_cached is not None and claimed > 0 and not failed:
            ratio = min(1.0, max(0.0, actual_cached / claimed))
            alpha = self.cfg.belief_alpha
            if self._is_shared_tier(tier):
                self.shared_belief[tier] = (1 - alpha) * self.shared_belief[tier] + alpha * ratio
            else:
                self.belief[rank] = (1 - alpha) * self.belief[rank] + alpha * ratio

    def update_engine_progress(self, rank, snapshot):
        if type(rank) is not int or not 0 <= rank < self.cfg.workers:
            raise ValueError("engine progress rank differs")
        self.engine_progress[rank] = snapshot

    def engine_progress_status(self):
        now = time.monotonic()
        return [
            dict(
                available=bool(value and value.get("available")),
                engine_epoch=value.get("engine_epoch") if value else None,
                revision=value.get("revision") if value else None,
                received_age_s=max(0, now - value["received_monotonic"]) if value else None,
                observed_age_s=max(0, now - value["observed_monotonic"])
                if value and value.get("available")
                else None,
                request_count=len(value.get("requests", [])) if value else None,
                registry=value.get("registry") if value else None,
                reason=value.get("reason") if value else "not received",
            )
            for value in self.engine_progress
        ]


class HotReplicaPlanner:
    """Optional idle-only prompt shipping; not a tensor-transfer implementation."""

    def __init__(self, cfg, policy):
        self.cfg, self.policy = cfg, policy
        self.misses: dict[int, list[float]] = {}
        self.cooldown: dict[int, float] = {}
        self.inflight: set[int] = set()

    def consider(self, tokens: list[int], decision: Decision) -> int | None:
        cfg, now = self.cfg, time.monotonic()
        if (
            decision.rank is None
            or not cfg.migration_enabled
            or not self.policy.metrics_fresh()
            or len(tokens) <= cfg.cuts[0]
        ):
            return None
        if max(decision.matches) <= decision.matches[decision.rank]:
            return None
        family = prefix_keys(tokens, cfg.cuts[:1], cfg.namespace)[cfg.cuts[0]]
        # Bound family tracking without retaining prompt contents.
        self.misses = {
            k: [t for t in v if now - t < cfg.migration_window_s]
            for k, v in self.misses.items()
            if v and now - v[-1] < cfg.migration_window_s
        }
        self.cooldown = {k: t for k, t in self.cooldown.items() if now - t < cfg.migration_cooldown_s}
        self.misses.setdefault(family, []).append(now)
        if len(self.misses[family]) < cfg.migration_hot_k or family in self.cooldown:
            return None
        candidates = [
            r
            for r in range(cfg.workers)
            if r not in self.inflight
            and decision.matches[r] == 0
            and decision.queue_ms[r] == 0
            and self.policy.running[r] == self.policy.waiting[r] == 0
            and now - self.policy.idle_since[r] >= cfg.migration_idle_s
            and now >= self.policy.unhealthy_until[r]
        ]
        if not candidates:
            return None
        rank = candidates[0]
        self.cooldown[family] = now
        self.inflight.add(rank)
        return rank
