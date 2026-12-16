"""API-local shadow/active selection, with native dispatch and lifecycle ownership."""

import asyncio
import json
import logging
import os
import time
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path

import httpx

from . import __version__
from .active import (
    DEFAULT_MAX_QUERY_CUTS,
    PhaseReservations,
    active_guard,
    admission_mode,
    affinity_admission,
    measured_us,
    native_lb_view,
    validate_options,
)
from .auto_adapt import AutoAdaptController, extract_ladder_digests
from .events import Discovery, EventSubscriber, coalesce_local_target
from .hbm_capacity import ActivePrefixTracker
from .index import DRAM, HBM, NONE, SSD, make_index
from .inflight_coalesce import (
    DEFAULT_COMPLETED_GRACE_S,
    DEFAULT_MAX_SKEW,
    DEFAULT_MIN_BLOCKS,
    DEFAULT_PREFILL_TOLERANCE,
    DEFAULT_TTL_S,
    InFlightPrefixCoalescer,
    prefix_checkpoints,
    resolve_coalesce_block_size,
)
from .native_build import save_progress
from .native_gain import check_coalesced_rank, throughput_projection
from .policy import RouterPolicy
from .prefix_home import DEFAULT_ANCHOR_BLOCKS, SoftPrefixHomer, prefix_home_anchor
from .prefix_learning import PrefixLearning
from .prefix_opportunity import sketch
from .runtime_probe import RuntimeTimings

LOG = logging.getLogger(__name__)


def supported_request(request, *, ignore_explicit=False):
    if not ignore_explicit and getattr(request, "data_parallel_rank", None) is not None:
        return "explicit_rank"
    for field in ("pooling_params", "lora_request", "cache_salt", "prompt_embeds", "prompt_is_token_ids"):
        if getattr(request, field, None) is not None:
            return field
    if getattr(request, "mm_features", None):
        return "mm_features"
    for field in ("resumable", "session_id", "abort_immediately"):
        if getattr(request, field, None):
            return field
    params = getattr(request, "sampling_params", None)
    if params is None or getattr(params, "extra_args", None):
        return "sampling_params"
    tokens = getattr(request, "prompt_token_ids", None)
    return None if isinstance(tokens, list) and tokens else "prompt_token_ids"


class InProcessRuntime:
    """All state is API-local. Pending records contain lengths, never token arrays."""

    def __init__(
        self,
        cfg,
        journal,
        status_path,
        audit,
        *,
        mode="shadow",
        max_pending=8192,
        journal_capacity=16384,
        budget_ms=10.0,
        max_prompt_tokens=262144,
        max_query_cuts=DEFAULT_MAX_QUERY_CUTS,
        disable_file=None,
        passthrough=False,
        prefix_audit_alignment=0,
        prefix_learning_mode="off",
        prefix_learning_alignment=0,
        inflight_coalesce=False,
        inflight_coalesce_block=0,
        inflight_coalesce_min_blocks=DEFAULT_MIN_BLOCKS,
        inflight_coalesce_max_skew=DEFAULT_MAX_SKEW,
        inflight_coalesce_ttl_s=DEFAULT_TTL_S,
        inflight_coalesce_grace_s=DEFAULT_COMPLETED_GRACE_S,
        inflight_coalesce_prefill_tolerance=DEFAULT_PREFILL_TOLERANCE,
    ):
        cfg.validate()
        if (
            cfg.migration_enabled
            or (cfg.cpu_enabled and not (cfg.engine_state_dram or cfg.engine_state_offload_tiers))
            or (cfg.ssd_enabled and not cfg.engine_state_ssd)
        ):
            raise ValueError("in-process SSD or DRAM requires EngineState and migration_enabled=false")
        if cfg.policy == "internal":
            raise ValueError("use off/shadow for the native baseline; active requires a selection policy")
        if mode not in ("shadow", "active"):
            raise ValueError("runtime mode must be shadow or active")
        if type(passthrough) is not bool or (passthrough and mode != "active"):
            raise ValueError("passthrough must be boolean and requires active lifecycle")
        if (
            type(prefix_audit_alignment) is not int
            or prefix_audit_alignment < 0
            or (prefix_audit_alignment and not passthrough)
        ):
            raise ValueError("prefix audit requires nonnegative integer alignment and passthrough")
        if cfg.load_model == "calibrated_phase" and mode != "active":
            raise ValueError("calibrated phase model requires in-process active lifecycle tracking")
        if cfg.affinity_admission_enabled and mode != "active":
            raise ValueError("affinity admission requires in-process active mode")
        if cfg.prefill_reservation_release == "completion" and mode != "active":
            raise ValueError("completion reservation requires in-process active mode")
        if cfg.hbm_load_mode != "off" and mode != "active":
            raise ValueError("engine-progress cost observation requires active lifecycle tracking")
        if cfg.hbm_load_mode != "off" and (passthrough or prefix_learning_mode != "off"):
            raise ValueError("keep progress costs separate from passthrough and prefix-learning experiments")
        if prefix_learning_mode not in ("off", "observe", "active"):
            raise ValueError("prefix learning accepts off/observe/active")
        if prefix_learning_mode != "off" and not (
            mode == "active"
            and cfg.workers >= 2
            and not passthrough
            and prefix_audit_alignment == 0
            and cfg.policy == "kvcompass"
            and cfg.load_model == "legacy"
            and cfg.phase_load_model is None
            and len(set(cfg.beta_ms_per_token)) == 1
            and cfg.index_backend == "exact"
            and cfg.affinity_enabled
            and not cfg.affinity_admission_enabled
            and cfg.prefill_reservation_release == "first_token"
            and "checkpoint" in cfg.group_modes.values()
            and type(prefix_learning_alignment) is int
            and prefix_learning_alignment > 0
        ):
            raise ValueError("prefix learning requires active legacy exact hybrid V5 and explicit alignment")
        if prefix_learning_mode == "off" and prefix_learning_alignment != 0:
            raise ValueError("prefix learning alignment requires observe/active mode")
        validate_options(budget_ms, max_prompt_tokens, max_query_cuts)
        self.mode = mode
        self.passthrough = passthrough
        self.prefix_audit_alignment = prefix_audit_alignment
        self.timings = RuntimeTimings()
        self.preemption_counts = None
        self.preemption_scrape_start_ns = None
        self.prefix_learning_mode = prefix_learning_mode
        self.prefix_learning = (
            PrefixLearning(cfg.workers, prefix_learning_alignment, ttl_s=cfg.metadata_ttl_s)
            if prefix_learning_mode != "off"
            else None
        )
        if inflight_coalesce and mode == "active" and cfg.workers >= 2 and not passthrough:
            block_size = resolve_coalesce_block_size(cfg, inflight_coalesce_block)
            self.inflight_coalescer = InFlightPrefixCoalescer(
                cfg.workers,
                block_size,
                min_blocks=inflight_coalesce_min_blocks,
                max_skew=inflight_coalesce_max_skew,
                ttl_s=inflight_coalesce_ttl_s,
                completed_grace_s=inflight_coalesce_grace_s,
                prefill_tolerance=inflight_coalesce_prefill_tolerance,
            )
        else:
            self.inflight_coalescer = None
        if cfg.affinity_soft_prefix_home and mode == "active" and cfg.workers >= 2 and not passthrough:
            home_block = resolve_coalesce_block_size(cfg, inflight_coalesce_block)
            self.prefix_homer = SoftPrefixHomer(
                cfg.workers,
                home_block,
                min_blocks=inflight_coalesce_min_blocks,
                anchor_blocks=max(DEFAULT_ANCHOR_BLOCKS, inflight_coalesce_min_blocks),
                max_skew=cfg.affinity_soft_prefix_home_max_skew,
            )
        else:
            self.prefix_homer = None
        self.auto_adapt = (
            AutoAdaptController(cfg) if cfg.affinity_auto_adapt and mode == "active" and not passthrough else None
        )
        if cfg.affinity_hbm_capacity_guard and mode == "active" and cfg.workers >= 2 and not passthrough:
            self.active_prefix_block_size = resolve_coalesce_block_size(cfg, inflight_coalesce_block)
            self.active_prefix_min_blocks = inflight_coalesce_min_blocks
            self.active_prefixes = ActivePrefixTracker(cfg.workers, max_entries=max_pending)
        else:
            self.active_prefix_block_size = 0
            self.active_prefix_min_blocks = inflight_coalesce_min_blocks
            self.active_prefixes = None
        self._last_engine_preemption_at = 0.0
        self.budget_ms, self.max_prompt_tokens, self.max_query_cuts = (
            budget_ms,
            max_prompt_tokens,
            max_query_cuts,
        )
        self.disable_file = Path(disable_file).resolve() if disable_file else None
        self.active_disabled_by_file = bool(self.disable_file and self.disable_file.is_file())
        self.cfg = cfg
        self.discovery = Discovery(
            cfg,
            make_index(cfg),
            on_invalidate=lambda detail: self.emit("discovery_invalidation", **detail),
            require_layout=cfg.engine_state_enabled,
        )
        self.policy = RouterPolicy(cfg, self.discovery)
        self.policy.profile_enabled = True
        self.policy.trusted_token_ids = True
        self.phases = PhaseReservations(self.policy)
        self.journal, self.status_path = Path(journal), Path(status_path)
        self.audit = audit
        self.max_pending, self.journal_capacity = max_pending, journal_capacity
        self.pending = {}
        self.rows = deque()
        self.counters = Counter()
        self.tasks = []
        self.started_at = time.time()
        self.last_error = None
        self.native_pending = 0
        self.native_engine_inflight = []
        self.closed = False
        self.client_verified = False
        recovery = os.environ.get("KVCOMPASS_RECOVERY_REQUEST_FILE")
        self.recovery_file = Path(recovery) if recovery else None
        self.last_recovery_nonce = None
        self.preemptions_seen = {}
        self.emit(
            "start",
            config_sha256=cfg.fingerprint(),
            audit=audit,
            passthrough=passthrough,
            prefix_audit_alignment=prefix_audit_alignment,
            prefix_learning_mode=prefix_learning_mode,
            prefix_learning_alignment=prefix_learning_alignment,
            coalesce_guard_revision=1,
            coalesce_target_revision=1,
            pairwise_balance_revision=1,
        )

    def emit(self, kind, **fields):
        if len(self.rows) >= self.journal_capacity:
            self.counters["journal_dropped"] += 1
            return
        self.rows.append(
            {
                "type": kind,
                "mode": self.mode,
                "pid": os.getpid(),
                "time": time.time(),
                "monotonic_ns": time.monotonic_ns(),
                **fields,
            }
        )

    def start(self):
        loop = asyncio.get_running_loop()
        self.tasks = [loop.create_task(self._metrics()), loop.create_task(self._maintenance())]
        self.tasks += [loop.create_task(self._subscribe(rank)) for rank in range(self.cfg.workers)]
        for task in self.tasks:
            task.add_done_callback(self._task_done)

    def _task_done(self, task):
        if not task.cancelled() and task.exception() is not None:
            self.error("background_task", task.exception())

    async def _subscribe(self, rank):
        if self.cfg.engine_state_enabled:
            from .engine_subscriber import EngineStateSubscriber

            await EngineStateSubscriber(
                self.cfg, self.discovery, rank, on_progress=self.engine_progress
            ).run()
        else:
            await EventSubscriber(self.cfg, self.discovery, rank).run()

    def engine_progress(self, rank, snapshot):
        self.policy.update_engine_progress(rank, snapshot)
        epoch = snapshot["engine_epoch"]
        new_preemptions = 0
        for rid in snapshot.get("preempted_request_ids", []):
            key = (epoch, rid)
            if key not in self.preemptions_seen:
                self.preemptions_seen[key] = None
                new_preemptions += 1
                self.emit("engine_preemption", request_id=rid, engine_index=rank, engine_epoch=epoch)
                if len(self.preemptions_seen) > 8192:
                    self.preemptions_seen.pop(next(iter(self.preemptions_seen)))
        if new_preemptions and self.auto_adapt is not None:
            self._last_engine_preemption_at = time.monotonic()
            self.auto_adapt.observe_preemption(new_preemptions)

    async def _metrics(self):
        # Periodic telemetry only. Dispatch does no HTTP, rendering or tokenization.
        async with httpx.AsyncClient(base_url=self.cfg.upstream, trust_env=False, timeout=2) as client:
            while True:
                try:
                    scrape_start_ns = time.monotonic_ns()
                    response = await client.get("/metrics")
                    response.raise_for_status()
                    self.policy.update_metrics(response.text)
                    self.observe_preemptions(scrape_start_ns)
                except (httpx.HTTPError, ValueError, KeyError) as exc:
                    self.policy.metrics_error = type(exc).__name__ + ": " + str(exc)
                wake = time.monotonic() + self.cfg.metrics_period_s
                await asyncio.sleep(self.cfg.metrics_period_s)
                self.timings.record("metrics_loop_wakeup_lag", max(0, time.monotonic() - wake) * 1e6)

    def observe_preemptions(self, scrape_start_ns=None):
        tracker = self.policy.cache_pressure
        if "preemptions" in tracker.errors or "preemptions" not in tracker.states:
            return
        latest = list(tracker.states["preemptions"]["latest"])
        if latest != self.preemption_counts:
            if self.preemption_counts is not None and self.auto_adapt is not None:
                delta = sum(max(0, int(after - before)) for before, after in zip(self.preemption_counts, latest))
                if delta > 0 and time.monotonic() - self._last_engine_preemption_at > 1.0:
                    self.auto_adapt.observe_preemption(delta)
            self.emit(
                "preemption_sample",
                previous=self.preemption_counts,
                counts=latest,
                previous_scrape_start_ns=self.preemption_scrape_start_ns,
            )
            self.preemption_counts = latest
        self.preemption_scrape_start_ns = (
            scrape_start_ns if scrape_start_ns is not None else time.monotonic_ns()
        )

    async def _maintenance(self):
        while True:
            try:
                self.poll_control()
                self.discovery.expire()
                now = time.monotonic()
                if self.inflight_coalescer is not None:
                    self.inflight_coalescer.expire(now)
                for rid, record in list(self.pending.items()):
                    if now - record["started"] > self.cfg.request_timeout_s + 30:
                        self.pending.pop(rid)
                        self.release(rid, "tracking_expired")
                        self.counters["tracking_expired"] += 1
                        self.emit("tracking_expired", request_id=rid)
                        if self.mode == "active":
                            self.error("tracking", RuntimeError("request tracking expired; active disabled"))
                self.flush()
            except Exception as exc:
                self.error("maintenance", exc)
            await asyncio.sleep(1)

    def error(self, where, exc):
        self.last_error = where + ": " + type(exc).__name__ + ": " + str(exc)
        self.counters["observer_errors"] += 1
        LOG.warning("KVCOMPASS_SHADOW %s", self.last_error)

    def attach_client(self, client):
        if (
            client.client_count != 1
            or client.client_index != 0
            or client.engine_ranks_managed != list(range(self.cfg.workers))
            or len(client.core_engines) != self.cfg.workers
        ):
            raise ValueError("R2/R3 supports one API client and fixed internal DP ranks 0..workers-1")
        self.client_verified = True

    def before_select(self, client, request):
        self.attach_client(client)
        start = time.perf_counter_ns()
        bypass = supported_request(request)
        text_eligible = supported_request(request, ignore_explicit=True) is None
        prefix_sketch = None
        alignment = self.prefix_audit_alignment or (
            self.prefix_learning.alignment if self.prefix_learning else 0
        )
        if text_eligible and alignment:
            sketch_started = time.perf_counter_ns()
            prefix_sketch = sketch(request.prompt_token_ids, self.cfg.namespace, alignment)
            self.timings.record("prefix_sketch", (time.perf_counter_ns() - sketch_started) / 1000)
        coalesce_checkpoints = None
        if text_eligible and self.inflight_coalescer is not None:
            coalesce_started = time.perf_counter_ns()
            coalesce_checkpoints = prefix_checkpoints(
                request.prompt_token_ids,
                self.cfg.namespace,
                self.inflight_coalescer.block_size,
                min_blocks=self.inflight_coalescer.min_blocks,
            )
            self.timings.record("inflight_coalesce_hash", (time.perf_counter_ns() - coalesce_started) / 1000)
        active_checkpoints = coalesce_checkpoints
        if text_eligible and active_checkpoints is None and self.active_prefixes is not None:
            active_started = time.perf_counter_ns()
            active_checkpoints = prefix_checkpoints(
                request.prompt_token_ids,
                self.cfg.namespace,
                self.active_prefix_block_size,
                min_blocks=self.active_prefix_min_blocks,
            )
            self.timings.record("active_prefix_hash", (time.perf_counter_ns() - active_started) / 1000)
        prefix_home_key = None
        ladder_digests = None
        if text_eligible and self.prefix_homer is not None and self.auto_adapt is None:
            home_started = time.perf_counter_ns()
            reusable_cps = None
            if (
                coalesce_checkpoints
                and self.inflight_coalescer is not None
                and self.inflight_coalescer.block_size == self.prefix_homer.block_size
            ):
                reusable_cps = coalesce_checkpoints
            elif (
                active_checkpoints
                and self.active_prefixes is not None
                and self.active_prefix_block_size == self.prefix_homer.block_size
            ):
                reusable_cps = active_checkpoints
            prefix_home_key = prefix_home_anchor(
                request.prompt_token_ids,
                self.cfg.namespace,
                self.prefix_homer.block_size,
                min_blocks=self.prefix_homer.min_blocks,
                anchor_blocks=self.prefix_homer.anchor_blocks,
                checkpoints=reusable_cps,
            )
            self.timings.record("soft_prefix_home_hash", (time.perf_counter_ns() - home_started) / 1000)
        if self.mode == "active":
            self.policy.native_inflight = [max(0, client.engine_inflight[e]) for e in client.core_engines]
            self.policy.phase_load = self.phases.snapshot()
            self.policy.inflight_floor_ms = [
                max(0, client.engine_inflight[e]) * max(1.0, self.cfg.running_ms_per_request)
                for e in client.core_engines
            ]
        decision = None
        self.policy.current_output_tokens = getattr(request.sampling_params, "max_tokens", None)
        observe_q = self.cfg.hbm_load_mode == "observe" and self.cfg.affinity_ttft_priority
        engine_features = (
            self.policy.collect_engine_features()
            if self.cfg.hbm_load_mode != "off" and not observe_q
            else None
        )
        self.policy.engine_forecast = None
        admission = None
        native_view = None
        learning = None
        learning_override = None
        coalesce = None
        coalesce_override = None
        prefix_home = None
        home_override = None
        auto_adapt_snap = None
        active_shared_tokens = None
        prefill_shared_tokens = None
        gate = active_guard(self, client, request, bypass) if self.mode == "active" else bypass
        if gate is None:
            if self.mode == "active":
                try:
                    native_view = native_lb_view(client)
                except (ValueError, TypeError, AttributeError):
                    # Native-relative guards fall back without this context; never run a selector twice.
                    pass
                if self.auto_adapt is not None:
                    if text_eligible and self.prefix_homer is not None:
                        home_started = time.perf_counter_ns()
                        reusable_cps = None
                        if (
                            coalesce_checkpoints
                            and self.inflight_coalescer is not None
                            and self.inflight_coalescer.block_size == self.prefix_homer.block_size
                        ):
                            reusable_cps = coalesce_checkpoints
                        elif (
                            active_checkpoints
                            and self.active_prefixes is not None
                            and self.active_prefix_block_size == self.prefix_homer.block_size
                        ):
                            reusable_cps = active_checkpoints
                        ladder_digests = extract_ladder_digests(
                            request.prompt_token_ids,
                            self.cfg.namespace,
                            self.prefix_homer.block_size,
                            min_blocks=self.prefix_homer.min_blocks,
                            checkpoints=reusable_cps,
                        )
                        self.auto_adapt.observe_prefix_ladder(ladder_digests)
                        self.timings.record(
                            "soft_prefix_home_hash", (time.perf_counter_ns() - home_started) / 1000
                        )
                    auto_adapt_snap = self.auto_adapt.snapshot_for_dispatch(
                        self.discovery, self.policy, native_view
                    )
                    home_depth = auto_adapt_snap["home_depth"]
                    if home_depth is not None and ladder_digests:
                        prefix_home_key = next(
                            ((d, dig) for d, dig in ladder_digests if d == home_depth), None
                        )
                if self.active_prefixes is not None:
                    active_shared_tokens = (
                        self.active_prefixes.active_shared_tokens(active_checkpoints)
                        if active_checkpoints
                        else [0] * self.cfg.workers
                    )
                    prefill_rids = [[] for _ in range(self.cfg.workers)]
                    for rid, entry in self.phases.entries.items():
                        if entry["phase"] == "prefill":
                            prefill_rids[entry["rank"]].append(rid)
                    prefill_shared_tokens = self.active_prefixes.prefill_shared_tokens(prefill_rids)
            decision = self.policy.decide(request.prompt_token_ids)
            if self.auto_adapt is not None:
                self.auto_adapt.observe_quote_media(decision)
            if self.mode == "active":
                if decision.reason != self.cfg.policy:
                    gate = decision.reason
                elif type(decision.rank) is not int or not 0 <= decision.rank < self.cfg.workers:
                    raise ValueError("invalid active rank")
                else:
                    gate, admission = affinity_admission(
                        self.policy,
                        decision,
                        native_view,
                        len(request.prompt_token_ids),
                        output_tokens=self.policy.current_output_tokens,
                        auto_adapt=auto_adapt_snap,
                        active_shared_tokens=active_shared_tokens,
                        prefill_shared_tokens=prefill_shared_tokens,
                    )
                    if admission is not None:
                        # Preserve the original guard result even when a later stage supersedes it.
                        admission["gate"] = gate
                    if self.prefix_learning and not any(decision.matches):
                        learning = self.prefix_learning.recommend(
                            prefix_sketch, native_view, time.monotonic()
                        )
                        gate = "prefix_learning_" + learning["reason"]
                        if learning["reason"] == "eligible" and self.prefix_learning_mode == "active":
                            learning_override, gate = learning["candidate_rank"], None
                    else:
                        allowed_peers = None
                        no_rank_cache_diff = False
                        if self.inflight_coalescer is not None or self.prefix_homer is not None:
                            if self.cfg.pairwise_balance:
                                peers = (admission or {}).get("queue_peers", [])
                                no_rank_cache_diff = bool(
                                    peers
                                    and native_view
                                    and decision.tiers[native_view["rank"]] in (NONE, DRAM, SSD)
                                    and (
                                        gate is not None
                                        or admission.get("candidate_basis") in ("queue_only", "pd_balance")
                                    )
                                )
                                if no_rank_cache_diff:
                                    allowed_peers = {native_view["rank"], *peers}
                            else:
                                no_rank_cache_diff = (
                                    len(set(decision.matches)) == 1
                                    and len(set(decision.tiers)) == 1
                                    and decision.tiers[0] in (NONE, DRAM, SSD)
                                    and (not decision.tier_quotes or len(set(decision.tier_quotes)) == 1)
                                )
                        now = time.monotonic()
                        unhealthy = {
                            r for r in range(self.cfg.workers) if now < self.policy.unhealthy_until[r]
                        }
                        throughput = (admission or {}).get("throughput")
                        estimates_for_check = (admission or {}).get("effective_estimates_ms") or (
                            admission or {}
                        ).get("unpriced_estimates_ms")
                        capacity_plan = (admission or {}).get("hbm_capacity")
                        if (
                            self.inflight_coalescer is not None
                            and coalesce_checkpoints
                            and no_rank_cache_diff
                            and gate
                            in (
                                None,
                                "no_native_cache_advantage",
                                "no_queue_advantage",
                                "no_cache_advantage",
                                "native_already_best",
                            )
                        ):
                            native_rank = native_view.get("rank") if isinstance(native_view, dict) else None
                            avoided_cost_fn = None
                            if type(native_rank) is int and 0 <= native_rank < self.cfg.workers:

                                def avoided_cost_fn(depth):
                                    return decision.avoided_prefix_ms(self.cfg, native_rank, depth)

                            priority_costs = (throughput or {}).get("cost_ms")
                            coalesce = self.inflight_coalescer.recommend(
                                coalesce_checkpoints,
                                native_view,
                                unhealthy_ranks=unhealthy,
                                allowed_peers=allowed_peers,
                                priority_costs=priority_costs,
                                prefill_work_ms=self.policy.phase_load.get("prefill_work_ms"),
                                avoided_cost_fn=avoided_cost_fn,
                                local_target_fn=lambda depth: coalesce_local_target(
                                    depth, self.discovery.layout_contract()
                                ),
                                final_check=lambda rank: check_coalesced_rank(
                                    self.cfg,
                                    native_view,
                                    rank,
                                    estimates_for_check,
                                    throughput,
                                    capacity_plan=capacity_plan,
                                ),
                                now=now,
                            )
                            if coalesce["reason"] == "eligible":
                                # Queue-only or PD-balance admission can already have found a
                                # faster safe destination. A peer must beat or
                                # tie it without speculative credit for text.
                                peer_gate = coalesce["final_gate"]
                                adm_saving = (admission or {}).get(
                                    "effective_net_saving_ms",
                                    (admission or {}).get("estimated_net_saving_ms"),
                                )
                                if (
                                    gate is None
                                    and (admission or {}).get("candidate_basis") in ("queue_only", "pd_balance")
                                    and (
                                        peer_gate
                                        or (
                                            priority_costs[coalesce["candidate_rank"]]
                                            > priority_costs[admission["candidate_rank"]]
                                            if priority_costs is not None
                                            else coalesce["unpriced_net_saving_ms"] < adm_saving
                                        )
                                    )
                                ):
                                    coalesce.update(peer_reason="eligible", reason="queue_preferred")
                                else:
                                    gate = peer_gate
                                    if gate is None:
                                        coalesce_override = coalesce["candidate_rank"]
                            elif coalesce["reason"] == "already_colocated" and gate is None:
                                if (admission or {}).get("candidate_basis") in ("queue_only", "pd_balance"):
                                    coalesce.update(peer_reason="already_colocated", reason="queue_preferred")
                                else:
                                    # With admission off, a score tie could otherwise split this family.
                                    gate = "coalesce_already_colocated"
                        if (
                            self.prefix_homer is not None
                            and coalesce_override is None
                            and not (coalesce and coalesce.get("reason") == "already_colocated")
                            and no_rank_cache_diff
                            and gate
                            in (
                                "no_native_cache_advantage",
                                "no_queue_advantage",
                                "no_cache_advantage",
                                "native_already_best",
                                "no_native_latency_advantage",
                                "decode_pressure",
                                "kv_pressure",
                                "hbm_capacity",
                            )
                        ):
                            if self.auto_adapt is not None and (
                                auto_adapt_snap is None or auto_adapt_snap["home_depth"] is None
                            ):
                                prefix_home = {
                                    "reason": "auto_depth_inactive",
                                    "candidate_rank": None,
                                    "anchor_depth": 0,
                                }
                            elif prefix_home_key is not None:
                                native_rank = (
                                    native_view.get("rank") if isinstance(native_view, dict) else None
                                )
                                ext_tok = 0.0
                                if type(native_rank) is int and 0 <= native_rank < self.cfg.workers:
                                    if decision.tier_quotes:
                                        q_nat = decision.tier_quotes[native_rank]
                                        ext_tok = float(q_nat.expected_dram) + float(q_nat.expected_ssd)
                                    elif decision.tiers[native_rank] in (DRAM, SSD):
                                        ext_tok = float(
                                            decision.matches[native_rank]
                                            * decision.effective_belief[native_rank]
                                        )
                                prefix_home = self.prefix_homer.recommend(
                                    prefix_home_key,
                                    native_view,
                                    cfg=self.cfg,
                                    unhealthy_ranks=unhealthy,
                                    allowed_peers=allowed_peers,
                                    prefill_work_ms=self.policy.phase_load.get("prefill_work_ms"),
                                    estimates=estimates_for_check,
                                    throughput=throughput,
                                    capacity_plan=capacity_plan,
                                    external_tokens=ext_tok,
                                    stickiness_ratios=(
                                        auto_adapt_snap["hbm_stickiness_ratios"]
                                        if auto_adapt_snap is not None
                                        else None
                                    ),
                                )
                                if prefix_home["reason"] == "eligible":
                                    home_override = prefix_home["candidate_rank"]
                                    gate = None
        elapsed = measured_us(start)
        override = None
        if self.mode == "active" and gate is None:
            if elapsed > self.budget_ms * 1000:
                gate = "time_budget"
            else:
                if learning_override is not None:
                    override = learning_override
                elif coalesce_override is not None:
                    override = coalesce_override
                elif home_override is not None:
                    override = home_override
                elif self.cfg.affinity_ttft_priority:
                    override = admission["candidate_rank"]
                else:
                    override = decision.rank
        candidate_override = override
        if self.passthrough and override is not None:
            override, gate = None, "passthrough"
        # Both observers run after the dispatch decision and its time budget.
        # The incoming request is not in the phase ledger until dispatched().
        if (
            decision is not None
            and self.cfg.affinity_throughput_mode in ("observe", "pd_observe")
            and (admission or {}).get("rank_gates")
        ):
            try:
                admission["throughput"] = throughput_projection(
                    self.cfg,
                    decision.to_dict(),
                    native_view,
                    len(request.prompt_token_ids),
                    self.policy.phase_load.get("decode_counts"),
                    admission,
                    prefill_work_ms=self.policy.phase_load.get("prefill_work_ms"),
                    prefill_counts=self.policy.phase_load.get("prefill_counts"),
                    output_tokens=self.policy.current_output_tokens,
                    decode_context_tokens=self.policy.phase_load.get("decode_context_tokens"),
                    decode_remaining_tokens=self.policy.phase_load.get("decode_remaining_tokens"),
                    total_remaining_output_tokens=self.policy.phase_load.get("total_remaining_output_tokens"),
                    remaining_output_complete=self.policy.phase_load.get("remaining_output_complete"),
                    capacity_plan=(admission or {}).get("hbm_capacity"),
                    auto_adapt=auto_adapt_snap,
                )
            except Exception as exc:
                admission["throughput"] = dict(available=False, reason=type(exc).__name__)
                self.counters["throughput_shadow_errors"] += 1
        if observe_q and decision is not None:
            from .engine_load import shadow_forecast

            try:
                engine_features = self.policy.collect_engine_features()
                self.policy.engine_forecast = shadow_forecast(
                    self.cfg,
                    engine_features,
                    decision,
                    len(request.prompt_token_ids),
                    self.policy.current_output_tokens,
                )
            except Exception as exc:
                engine_features = None
                self.policy.engine_forecast = dict(available=False, reason=type(exc).__name__)
                self.counters["progress_shadow_errors"] += 1
        return {
            "request_id": request.request_id,
            "external_request_id": getattr(request, "external_req_id", None),
            "prompt_tokens": len(request.prompt_token_ids or []),
            "explicit_rank": request.data_parallel_rank,
            "bypass": bypass,
            "text_eligible": text_eligible,
            "fallback_reason": gate if self.mode == "active" else None,
            "override_rank": override,
            "candidate_override_rank": candidate_override,
            "prefix_sketch": prefix_sketch,
            "prefix_learning": learning,
            "coalesce_checkpoints": coalesce_checkpoints,
            "active_checkpoints": active_checkpoints,
            "inflight_coalesce": coalesce,
            "soft_prefix_home": prefix_home,
            "decision": decision,
            "engine_load_features": engine_features,
            "engine_load_forecast": self.policy.engine_forecast,
            "admission": admission,
            "shadow_us": elapsed,
            "timing_us": {
                "eligibility_and_guards": max(0, elapsed - (decision.timing_us or {}).get("total", 0))
                if decision
                else elapsed,
                **(decision.timing_us or {} if decision else {}),
            },
            "started": time.monotonic(),
            "actual_cached_tokens": None,
            "actual_local_cached_tokens": None,
            "actual_external_cached_tokens": None,
            "first_token_seen": False,
            "generated_tokens": 0,
            "requested_output_tokens": getattr(request.sampling_params, "max_tokens", None),
            "abort_requested": False,
            "engine_error": False,
            "load_snapshot": {
                **self.phases.snapshot(),
                "native_inflight": list(self.policy.native_inflight),
                "metrics_running": list(self.policy.running),
                "metrics_waiting": list(self.policy.waiting),
                "metrics_fresh": self.policy.metrics_fresh(),
                "load_model": self.cfg.load_model,
                "native_lb": native_view,
                **({"auto_adapt": auto_adapt_snap} if auto_adapt_snap is not None else {}),
                **(
                    {
                        "active_shared_tokens": active_shared_tokens,
                        "prefill_shared_tokens": prefill_shared_tokens,
                    }
                    if active_shared_tokens is not None
                    else {}
                ),
            },
        }

    def _native_counts(self, client):
        self.native_pending = len(client.reqs_in_flight)
        self.native_engine_inflight = [client.engine_inflight[e] for e in client.core_engines]
        self.policy.native_inflight = list(self.native_engine_inflight)
        if self.mode == "active":
            self.policy.inflight_floor_ms = [
                max(0, n) * max(1.0, self.cfg.running_ms_per_request) for n in self.native_engine_inflight
            ]

    def dispatched(self, client, request, chosen, record, native_us):
        self._native_counts(client)
        self.counters["dispatches"] += 1
        if record is None:
            return
        rank = client.engine_ranks_managed[client.core_engines.index(chosen)]
        record.update(dispatch_rank=rank, native_selector_us=native_us)
        decision = record["decision"]
        routing_mode = "active" if record["override_rank"] is not None else "native"
        preview = record["load_snapshot"]["native_lb"]
        changed = rank != preview["rank"] if preview else None
        coalesce = record["inflight_coalesce"]
        prefix_home = record.get("soft_prefix_home")
        applied = False
        home_applied = False
        if self.mode == "active":
            self.counters["active_selected" if routing_mode == "active" else "native_fallback"] += 1
            if preview:
                self.counters["native_preview_available"] += 1
                if routing_mode == "active":
                    self.counters["active_changed_native_rank" if changed else "active_same_native_rank"] += 1
                elif changed:
                    self.counters["native_preview_mismatch"] += 1
            elif routing_mode == "active":
                self.counters["active_without_native_preview"] += 1
            if record["admission"] is not None:
                self.counters["admission_" + (record["admission"]["gate"] or "accepted")] += 1
                projection = record["admission"].get("throughput")
                if projection:
                    if projection["available"]:
                        self.counters["throughput_evaluated"] += 1
                        if projection["q_override"] != projection["proposed_override"]:
                            self.counters["throughput_ordinary_changes"] += 1
                        if projection["vetoed"]:
                            self.counters["throughput_requests_with_veto"] += 1
                    else:
                        self.counters["throughput_missing_load"] += 1
                if (
                    self.cfg.affinity_ttft_priority
                    and routing_mode == "active"
                    and (not coalesce or coalesce["reason"] != "eligible")
                    and (not prefix_home or prefix_home["reason"] != "eligible")
                ):
                    self.counters["ttft_reranked" if rank != decision.rank else "ttft_kept_price_rank"] += 1
                    basis = record["admission"].get("candidate_basis")
                    if basis == "queue_only":
                        self.counters["ttft_queue_only_redirects"] += 1
                        if record["admission"].get("all_ranks_equal") is False:
                            self.counters["pairwise_queue_redirects"] += 1
                    elif basis == "pd_balance":
                        self.counters["pd_balance_redirects"] += 1
            if coalesce and coalesce["reason"] == "eligible":
                self.counters["inflight_coalesce_eligible"] += 1
                applied = changed is True and record["override_rank"] == rank == coalesce["candidate_rank"]
                self.counters["inflight_coalesced" if applied else "inflight_coalesce_not_applied"] += 1
            if prefix_home:
                if prefix_home["reason"] == "eligible":
                    self.counters["soft_prefix_home_eligible"] += 1
                    home_applied = (
                        changed is True and record["override_rank"] == rank == prefix_home["candidate_rank"]
                    )
                    self.counters[
                        "soft_prefix_home_applied" if home_applied else "soft_prefix_home_not_applied"
                    ] += 1
                elif prefix_home["reason"] == "already_home":
                    self.counters["soft_prefix_home_already_home"] += 1
            if record["fallback_reason"]:
                self.counters["fallback_" + record["fallback_reason"]] += 1
            if record["override_rank"] is not None and rank != record["override_rank"]:
                self.error("dispatch", RuntimeError("active rank differs from native registered engine"))
        record["coalesce_applied"] = applied
        record["soft_prefix_home_applied"] = home_applied
        if decision is not None:
            self.counters["recommendations"] += 1
        elif record["bypass"]:
            self.counters["bypass_" + record["bypass"]] += 1
        else:
            self.counters["no_recommendation"] += 1
        self.emit(
            "dispatch",
            request_id=record["request_id"],
            external_request_id=record["external_request_id"],
            prompt_tokens=record["prompt_tokens"],
            explicit_rank=record["explicit_rank"],
            bypass=record["bypass"],
            routing_mode=routing_mode,
            fallback_reason=record["fallback_reason"],
            override_rank=record["override_rank"],
            candidate_override_rank=record["candidate_override_rank"],
            prefix_sketch=record["prefix_sketch"],
            prefix_learning=record["prefix_learning"],
            inflight_coalesce=record["inflight_coalesce"],
            coalesce_applied=applied,
            soft_prefix_home=record.get("soft_prefix_home"),
            soft_prefix_home_applied=home_applied,
            changed_native_rank=changed,
            request_rank_restored=request.data_parallel_rank == record["explicit_rank"],
            dispatch_rank=rank,
            recommended_rank=decision.rank if decision else None,
            decision=decision.to_dict() if decision else None,
            engine_load_features=record["engine_load_features"],
            engine_load_forecast=record["engine_load_forecast"],
            admission=record["admission"],
            requested_output_tokens=record["requested_output_tokens"],
            shadow_us=record["shadow_us"],
            timing_us=record["timing_us"],
            native_selector_us=native_us,
            load_snapshot=record["load_snapshot"],
        )
        if len(self.pending) >= self.max_pending or request.request_id in self.pending:
            self.counters["tracking_overflow_or_duplicate"] += 1
            return
        self.pending[request.request_id] = record
        if self.prefix_learning and record["text_eligible"]:
            self.prefix_learning.note(request.request_id, rank, record["prefix_sketch"], time.monotonic())
        if self.inflight_coalescer is not None and record["text_eligible"] and record["coalesce_checkpoints"]:
            self.inflight_coalescer.on_dispatch(
                request.request_id, rank, record["coalesce_checkpoints"], time.monotonic()
            )
        if self.active_prefixes is not None and record["text_eligible"] and record["active_checkpoints"]:
            self.active_prefixes.on_dispatch(request.request_id, rank, record["active_checkpoints"])
        if self.mode == "active" and record["text_eligible"]:
            # Fallbacks use cold work when no safe decision exists; explicit text also counts.
            estimate = self.phases.reserve(
                request.request_id,
                rank,
                record["prompt_tokens"],
                decision,
                output_tokens=record["requested_output_tokens"],
            )
            self.counters["reservation_created"] += 1
            self.emit("reserve", request_id=request.request_id, **estimate)

    def outputs(self, client, outputs):
        # The pinned native handler changes inflight counts only for finished_requests.
        if outputs.finished_requests:
            self._native_counts(client)
        rank = outputs.engine_index
        finished = set(outputs.finished_requests or ())
        decode_token_counts = None
        prefill_active = False
        if self.auto_adapt is not None:
            decode_token_counts = [
                len(o.new_token_ids)
                for o in outputs.outputs
                if o.request_id in self.pending
                and self.pending[o.request_id]["first_token_seen"]
                and o.new_token_ids
            ]
            prefill_active = any(
                e["rank"] == rank and e["phase"] == "prefill" for e in self.phases.entries.values()
            )
        for output in outputs.outputs:
            record = self.pending.get(output.request_id)
            if record is None:
                continue
            self._verify_rank(record, rank)
            record["generated_tokens"] += len(output.new_token_ids or ())
            self.phases.progress(output.request_id, record["generated_tokens"])
            stats = getattr(output, "prefill_stats", None)
            if stats is not None:
                for target, field in (
                    ("actual_cached_tokens", "num_cached_tokens"),
                    ("actual_local_cached_tokens", "num_local_cached_tokens"),
                    ("actual_external_cached_tokens", "num_external_cached_tokens"),
                ):
                    value = getattr(stats, field, None)
                    if type(value) is int and value >= 0:
                        record[target] = value
            if output.new_token_ids and not record["first_token_seen"]:
                record["first_token_seen"] = True
                if self.prefix_learning:
                    self.prefix_learning.first_token(output.request_id, time.monotonic())
                phase = self.phases.first_token(output.request_id)
                if phase:
                    counter = (
                        "prefill_retained_on_first_token"
                        if self.cfg.prefill_reservation_release == "completion"
                        else "prefill_released_on_first_token"
                    )
                    self.counters[counter] += 1
                    self.emit("phase", request_id=output.request_id, **phase)
                self.counters["first_tokens"] += 1
                self.emit(
                    "first_token",
                    request_id=output.request_id,
                    engine_index=rank,
                    first_frame_tokens=len(output.new_token_ids),
                )
            if output.finish_reason is not None:
                # Support both enum FinishReason.ERROR and pinned integer code 3 across vLLM releases.
                record["engine_error"] = (
                    getattr(output.finish_reason, "name", None) == "ERROR" or output.finish_reason == 3
                )
                finished.add(output.request_id)
        for rid in finished:
            record = self.pending.pop(rid, None)
            if record is None:
                continue
            self._verify_rank(record, rank)
            self.counters["finished"] += 1
            self.release(rid, "finish")
            if self.inflight_coalescer is not None and (record["abort_requested"] or record["engine_error"]):
                self.inflight_coalescer.on_remove(rid)
            decision = record["decision"]
            if (
                decision is not None
                and rank == record["dispatch_rank"]
                and not record["abort_requested"]
                and record["engine_error"]
            ):
                # Only the engine that actually failed should enter the existing cooldown.
                self.policy.finish(rid, replace(decision, rank=rank), None, failed=True)
            if (
                decision is not None
                and rank == record["dispatch_rank"]
                and not record["abort_requested"]
                and not record["engine_error"]
            ):
                actual_decision = replace(decision, rank=record["dispatch_rank"])
                actual_cached = record["actual_local_cached_tokens"]
                if self.cfg.engine_state_dram:
                    # Standalone DRAM connector serves only rank-local CPU memory in addition to HBM.
                    # Count local HBM+DRAM hits as realized local reuse even if an HBM entry demoted
                    # to local DRAM in flight, while recording tier drift separately for diagnostics.
                    actual_cached = record["actual_cached_tokens"]
                    if (
                        actual_decision.tiers[rank] == HBM
                        and (record["actual_external_cached_tokens"] or 0) > 0
                    ):
                        self.counters["dram_tier_drift"] += 1
                elif (
                    self.cfg.engine_state_offload_tiers or self.cfg.engine_state_ssd
                ) and actual_decision.tiers[rank] in (DRAM, SSD):
                    # External claims use total coverage, with a separate local-prefix check below.
                    actual_cached = record["actual_cached_tokens"]
                elif (
                    actual_cached is None
                    and self.cfg.engine_state_enabled
                    and not self.cfg.engine_state_offload
                    and not self.cfg.engine_state_dram
                    and not self.cfg.engine_state_ssd
                ):
                    actual_cached = record["actual_cached_tokens"]
                local = record["actual_local_cached_tokens"]
                total, external = record["actual_cached_tokens"], record["actual_external_cached_tokens"]
                if (
                    total is not None
                    and total > record["prompt_tokens"]
                    or local is not None
                    and local > record["prompt_tokens"]
                    or None not in (local, external, total)
                    and local + external != total
                ):
                    # Keep the original counters in the journal for diagnosis.
                    self.counters["inconsistent_cached_feedback"] += 1
                    local = actual_cached = None
                if record["coalesce_applied"]:
                    depth = record["inflight_coalesce"]["matched_depth"]
                    target = record["inflight_coalesce"]["local_target_depth"]
                    outcome = "unknown" if local is None else "met" if local >= target else "shortfall"
                    self.counters["inflight_coalesced_local_target_" + outcome] += 1
                    result = "unknown" if local is None else "met" if local >= depth else "shortfall"
                    self.counters["inflight_coalesced_local_" + result] += 1
                    if result == "shortfall":
                        self.counters["inflight_coalesced_local_" + ("partial" if local else "zero")] += 1
                self.policy.finish(rid, actual_decision, actual_cached, actual_local=local)
            if self.auto_adapt is not None and not record["abort_requested"] and not record["engine_error"]:
                self.auto_adapt.observe_completion(preempted=False)
            self.emit(
                "finish",
                request_id=rid,
                external_request_id=record["external_request_id"],
                dispatch_rank=record["dispatch_rank"],
                engine_index=rank,
                recommended_rank=decision.rank if decision else None,
                actual_cached_tokens=record["actual_cached_tokens"],
                actual_local_cached_tokens=record["actual_local_cached_tokens"],
                actual_external_cached_tokens=record["actual_external_cached_tokens"],
                first_token_seen=record["first_token_seen"],
                abort_requested=record["abort_requested"],
                engine_error=record["engine_error"],
                generated_tokens=record["generated_tokens"],
            )
        if self.auto_adapt is not None:
            remaining_decodes = sum(
                1 for e in self.phases.entries.values() if e["rank"] == rank and e["phase"] == "decode"
            )
            self.auto_adapt.observe_engine_step(
                rank,
                time.monotonic_ns(),
                decode_token_counts=decode_token_counts or [],
                prefill_active=prefill_active,
                remaining_decodes=remaining_decodes,
            )

    def _verify_rank(self, record, rank):
        if rank != record["dispatch_rank"]:
            self.counters["actual_rank_mismatch"] += 1
            if self.mode == "active":
                self.error("output", RuntimeError("actual engine differs from dispatched rank"))

    def abort(self, request_ids):
        for rid in request_ids:
            if rid in self.pending:
                self.pending[rid]["abort_requested"] = True
                self.release(rid, "abort")
                self.counters["abort_requests"] += 1
                self.emit("abort", request_id=rid)
        # Only native finished_requests may decrement native inflight counters.

    def send_failed(self, request_id, exc):
        if self.pending.pop(request_id, None) is not None:
            self.release(request_id, "send_failed")
            self.counters["send_failed"] += 1
            self.emit("send_failed", request_id=request_id, error=type(exc).__name__)

    def snapshot(self):
        checks = dict(
            client_verified=self.client_verified,
            observer_healthy=self.last_error is None and not self.closed,
            index_healthy=getattr(self.discovery.index, "healthy", True),
            metrics_fresh=self.policy.metrics_fresh(),
            engine_views_verified=all(self.discovery.fresh(r) for r in range(self.cfg.workers)),
            manual_enabled=not self.active_disabled_by_file,
        )
        ready = all(checks.values())
        if self.cfg.hbm_load_mode == "active":
            from .engine_load import scope_reason

            features = self.policy.collect_engine_features()
            model = self.cfg.hbm_load_model
            checks["engine_progress_verified"] = (
                scope_reason(self.cfg, features, model["min_prompt_tokens"], model["output_tokens"]) is None
            )
            ready = all(checks.values())
        return {
            "version": __version__,
            "mode": self.mode,
            "readiness": dict(
                ready=ready,
                checks=checks,
                disabled_reasons=[name for name, value in checks.items() if not value],
            ),
            "effective_active": ready
            and self.mode == "active"
            and not self.passthrough
            and self.cfg.affinity_enabled,
            "engine_state_enabled": self.cfg.engine_state_enabled,
            "engine_state_dram": self.cfg.engine_state_dram,
            "engine_state_offload_tiers": self.cfg.engine_state_offload_tiers,
            "engine_state_ssd": self.cfg.engine_state_ssd,
            "cpu_scope": self.cfg.cpu_scope,
            "ssd_scope": self.cfg.ssd_scope,
            "engine_state_offload": self.cfg.engine_state_offload,
            "engine_contract_sha256": __import__("hashlib")
            .sha256(json.dumps(self.cfg.engine_contract, sort_keys=True).encode())
            .hexdigest()
            if self.cfg.engine_contract
            else None,
            "pid": os.getpid(),
            "started_at": self.started_at,
            "updated_at": time.time(),
            "config_sha256": self.cfg.fingerprint(),
            "audit": self.audit,
            "index_backend": self.discovery.index.name,
            "index": self.discovery.index.stats(),
            "process": process_sample(),
            "discovery_memory": directory_memory(self.discovery),
            "last_recovery_nonce": self.last_recovery_nonce,
            "counters": dict(self.counters),
            "pending_tracking": len(self.pending),
            "native_pending_last_observed": self.native_pending,
            "native_engine_inflight_last_observed": self.native_engine_inflight,
            "shadow_reservations": len(self.policy.reservations),
            "reservation_count": len(self.policy.reservations),
            "phase_reservations": self.phases.snapshot(),
            "native_inflight_floor_ms": self.policy.inflight_floor_ms,
            "active_disabled_by_file": self.active_disabled_by_file,
            "active_options": {
                "passthrough": self.passthrough,
                "prefix_audit_alignment": self.prefix_audit_alignment,
                "prefix_learning_mode": self.prefix_learning_mode,
                "prefix_learning_alignment": self.prefix_learning.alignment if self.prefix_learning else 0,
                "prefix_learning_entries": len(self.prefix_learning.entries) if self.prefix_learning else 0,
                "inflight_coalesce": (
                    self.inflight_coalescer.snapshot()
                    if self.inflight_coalescer is not None
                    else {"enabled": False}
                ),
                "soft_prefix_home": (
                    self.prefix_homer.snapshot() if self.prefix_homer is not None else {"enabled": False}
                ),
                "auto_adapt": (
                    self.auto_adapt.status_snapshot(self.discovery, self.policy)
                    if self.auto_adapt is not None
                    else {"enabled": False}
                ),
                "budget_ms": self.budget_ms,
                "max_prompt_tokens": self.max_prompt_tokens,
                "max_query_cuts": self.max_query_cuts,
                "disable_file": str(self.disable_file) if self.disable_file else None,
            },
            "policy": self.cfg.policy,
            "load_model": self.cfg.load_model,
            "hbm_load_mode": self.cfg.hbm_load_mode,
            "hbm_load_model": self.cfg.hbm_load_model,
            "phase_load_model": self.cfg.phase_load_model,
            "beta_ms_per_token": list(self.cfg.beta_ms_per_token),
            "cache_pressure": self.policy.cache_pressure.snapshot(),
            "prefill_reservation_release": self.cfg.prefill_reservation_release,
            "affinity_admission": {
                "mode": admission_mode(self.cfg),
                **(
                    dict(
                        pairwise_balance=self.cfg.pairwise_balance,
                        conditional_reload=self.cfg.affinity_conditional_reload,
                        throughput_mode=self.cfg.affinity_throughput_mode,
                        **(
                            {"hbm_stickiness_ratio": self.cfg.affinity_hbm_stickiness_ratio}
                            if self.cfg.affinity_hbm_stickiness_ratio > 0
                            else {}
                        ),
                    )
                    if (self.cfg.shared_offload or self.cfg.affinity_auto_adapt)
                    else {}
                ),
                **(
                    {
                        "hbm_capacity_guard": True,
                        "hbm_capacity_headroom": self.cfg.affinity_hbm_capacity_headroom,
                    }
                    if self.cfg.affinity_hbm_capacity_guard
                    else {}
                ),
                **(
                    {
                        "soft_prefix_home": True,
                        "soft_prefix_home_max_skew": self.cfg.affinity_soft_prefix_home_max_skew,
                    }
                    if self.cfg.affinity_soft_prefix_home
                    else {}
                ),
                **(
                    {"balance_equal_cache": self.cfg.affinity_balance_equal_cache}
                    if self.cfg.affinity_ttft_priority
                    else {}
                ),
                **(
                    {"auto_adapt": True}
                    if self.cfg.affinity_auto_adapt
                    else {}
                ),
                "enabled": self.cfg.affinity_admission_enabled,
                "max_inflight_skew": self.cfg.affinity_max_inflight_skew,
                **(
                    {"kv_pressure_threshold": self.cfg.affinity_kv_pressure_threshold}
                    if self.cfg.affinity_native_pressure_guard
                    else {}
                ),
                **(
                    {"min_net_saving_ms": self.cfg.affinity_min_net_saving_ms or 0.0}
                    if self.cfg.affinity_min_net_saving_ms is not None or self.cfg.affinity_ttft_priority
                    else {}
                ),
            },
            "metrics_upstream": self.cfg.upstream,
            "engine_progress": self.policy.engine_progress_status(),
            "event_endpoints": {
                "host": self.cfg.event_host,
                "event_base_port": self.cfg.event_base_port,
                "replay_base_port": self.cfg.replay_base_port,
            },
            "metrics_fresh": self.policy.metrics_fresh(),
            "metrics_error": self.policy.metrics_error,
            "belief": self.policy.belief,
            "shared_belief": {
                "dram": self.policy.shared_belief[DRAM],
                "ssd": self.policy.shared_belief[SSD],
            },
            "discovery": self.discovery.snapshot(),
            "journal_queued": len(self.rows),
            "last_error": self.last_error,
            "observer_timings": self.timings.snapshot(),
            "closed": self.closed,
        }

    def flush(self):
        started = time.perf_counter_ns()
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with self.journal.open("a", encoding="utf-8") as stream:
            while self.rows:
                stream.write(json.dumps(self.rows[0]) + "\n")
                self.rows.popleft()
        save_progress(self.status_path, self.snapshot())
        self.timings.record("flush", (time.perf_counter_ns() - started) / 1000)

    def close(self):
        if self.closed:
            return
        self.closed = True
        for rid in list(self.phases.entries):
            self.release(rid, "close")
        if self.active_prefixes is not None:
            self.active_prefixes.clear()
        for task in self.tasks:
            task.cancel()
        self.emit("close", pending_tracking=len(self.pending))
        self.flush()

    def release(self, request_id, reason):
        if self.prefix_learning:
            self.prefix_learning.remove(request_id)
        if self.inflight_coalescer is not None:
            if reason == "finish":
                self.inflight_coalescer.on_finish(request_id, time.monotonic())
            else:
                self.inflight_coalescer.on_remove(request_id)
        if self.active_prefixes is not None:
            self.active_prefixes.on_remove(request_id)
        entry = self.phases.release(request_id)
        if entry is not None:
            self.counters["reservation_released"] += 1
            self.emit(
                "release",
                request_id=request_id,
                reason=reason,
                retained_prefill_ms=entry["retained_prefill_ms"],
                release_policy=self.cfg.prefill_reservation_release,
            )

    def poll_control(self):
        if self.recovery_file and self.recovery_file.is_file():
            if self.recovery_file.stat().st_size > 1024:
                raise ValueError("recovery nonce file exceeds 1 KiB")
            nonce = self.recovery_file.read_text(encoding="utf-8").strip()
            if nonce and nonce != self.last_recovery_nonce:
                if not self.cfg.engine_state_enabled:
                    raise ValueError("metadata recovery requires authoritative engine state")
                self.last_recovery_nonce = nonce
                for rank in range(self.cfg.workers):
                    self.discovery.clear_rank(rank, "operator_recovery_probe")
                self.counters["metadata_recovery_requests"] += 1
                self.emit("metadata_recovery_request", nonce=nonce)
        disabled = bool(self.disable_file and self.disable_file.is_file())
        if disabled != self.active_disabled_by_file:
            self.active_disabled_by_file = disabled
            self.emit("control", active_disabled_by_file=disabled)


# Preserve the R2 library import while using the same observer for both modes.
ShadowRuntime = InProcessRuntime


def directory_memory(discovery):
    """Bounded-time sampling; total API RSS is authoritative, not the sum of these estimates."""
    import itertools
    import sys

    now = time.monotonic()
    previous = getattr(discovery, "_memory_sample", None)
    if previous and now - previous[0] < 30:
        return previous[1]
    rows = []
    for state in discovery.ranks:
        sample = list(itertools.islice(state.nodes.values(), 128))
        per_node = sum(
            sys.getsizeof(n) + sys.getsizeof(n.tokens) + sys.getsizeof(n.media) + len(n.tokens) * 28
            for n in sample
        ) / max(1, len(sample))
        rows.append(
            dict(
                nodes=len(state.nodes),
                content_entries=len(state.content),
                published=len(state.published),
                sampled_nodes=len(sample),
                descriptors_estimated_bytes=int(sys.getsizeof(state.nodes) + len(state.nodes) * per_node),
                mappings_shallow_bytes=sum(
                    sys.getsizeof(v)
                    for v in (state.children, state.content, state.published, state.key_depths)
                ),
            )
        )
    result = dict(
        per_rank=rows,
        estimated_at=time.time(),
        scope="128-node sample per rank every 30 s; "
        "tokens use 28 B/int estimate, shared objects may be double counted. Not total RSS; "
        "C++ allocations and EngineCore registry belong to separate processes.",
    )
    discovery._memory_sample = (now, result)
    return result


def process_sample():
    """Background status only; API RSS includes vLLM and excludes its child processes."""
    rss = peak = None
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Target Linux, KiB.
        rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (ImportError, OSError, ValueError, IndexError, AttributeError):
        pass
    return {
        "cpu_s": time.process_time(),
        "rss_bytes": rss,
        "peak_rss_bytes": peak,
        "scope": "API process, including vLLM; excludes EngineCore/NPU workers",
    }
