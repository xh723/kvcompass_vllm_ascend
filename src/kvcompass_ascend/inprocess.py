"""R2: observe rendered requests beside the native DP selector; never redirect them."""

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
from .events import Discovery, EventSubscriber
from .index import ExactIndex
from .native_build import save_progress
from .policy import RouterPolicy

LOG = logging.getLogger(__name__)


def supported_request(request):
    if getattr(request, "data_parallel_rank", None) is not None:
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


class ShadowRuntime:
    """All state is API-local. Pending records contain lengths, never token arrays."""

    def __init__(self, cfg, journal, status_path, audit, *, max_pending=8192, journal_capacity=16384):
        cfg.validate()
        if cfg.index_backend != "exact" or cfg.cpu_enabled or cfg.migration_enabled:
            raise ValueError("R2 requires exact index, cpu_enabled=false and migration_enabled=false")
        if cfg.policy != "kvcompass":
            raise ValueError("R2 uses policy=kvcompass; ablations follow lifecycle acceptance")
        self.cfg = cfg
        self.discovery = Discovery(cfg, ExactIndex(cfg.workers))
        self.policy = RouterPolicy(cfg, self.discovery)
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
        self.emit("start", config_sha256=cfg.fingerprint(), audit=audit)

    def emit(self, kind, **fields):
        if len(self.rows) >= self.journal_capacity:
            self.counters["journal_dropped"] += 1
            return
        self.rows.append({"type": kind, "mode": "shadow", "pid": os.getpid(), "time": time.time(), **fields})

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
        await EventSubscriber(self.cfg, self.discovery, rank).run()

    async def _metrics(self):
        # Periodic telemetry only. Dispatch does no HTTP, rendering or tokenization.
        async with httpx.AsyncClient(base_url=self.cfg.upstream, trust_env=False, timeout=2) as client:
            while True:
                try:
                    response = await client.get("/metrics")
                    response.raise_for_status()
                    self.policy.update_metrics(response.text)
                except (httpx.HTTPError, ValueError, KeyError) as exc:
                    self.policy.metrics_error = type(exc).__name__ + ": " + str(exc)
                await asyncio.sleep(self.cfg.metrics_period_s)

    async def _maintenance(self):
        while True:
            try:
                self.discovery.expire()
                now = time.monotonic()
                for rid, record in list(self.pending.items()):
                    if now - record["started"] > self.cfg.request_timeout_s + 30:
                        self.pending.pop(rid)
                        self.counters["tracking_expired"] += 1
                        self.emit("tracking_expired", request_id=rid)
                self.flush()
            except Exception as exc:
                self.error("maintenance", exc)
            await asyncio.sleep(1)

    def error(self, where, exc):
        self.last_error = where + ": " + type(exc).__name__ + ": " + str(exc)
        self.counters["observer_errors"] += 1
        LOG.warning("KVCOMPASS_SHADOW %s", self.last_error)

    def before_select(self, client, request):
        if (
            client.client_count != 1
            or client.client_index != 0
            or client.engine_ranks_managed != list(range(self.cfg.workers))
            or len(client.core_engines) != self.cfg.workers
        ):
            raise ValueError("R2 supports one API client and fixed internal DP ranks 0..workers-1")
        start = time.perf_counter_ns()
        bypass = supported_request(request)
        decision = None
        if bypass is None:
            decision = self.policy.decide(request.prompt_token_ids)
        return {
            "request_id": request.request_id,
            "external_request_id": getattr(request, "external_req_id", None),
            "prompt_tokens": len(request.prompt_token_ids or []),
            "explicit_rank": request.data_parallel_rank,
            "bypass": bypass,
            "decision": decision,
            "shadow_us": (time.perf_counter_ns() - start) / 1000,
            "started": time.monotonic(),
            "actual_cached_tokens": None,
            "actual_local_cached_tokens": None,
            "first_token_seen": False,
            "abort_requested": False,
        }

    def _native_counts(self, client):
        self.native_pending = len(client.reqs_in_flight)
        self.native_engine_inflight = [client.engine_inflight[e] for e in client.core_engines]

    def dispatched(self, client, request, chosen, record, native_us):
        self._native_counts(client)
        self.counters["dispatches"] += 1
        if record is None:
            return
        rank = client.engine_ranks_managed[client.core_engines.index(chosen)]
        record.update(dispatch_rank=rank, native_selector_us=native_us)
        decision = record["decision"]
        self.counters["bypass_" + record["bypass"] if record["bypass"] else "recommendations"] += 1
        self.emit(
            "dispatch",
            request_id=record["request_id"],
            external_request_id=record["external_request_id"],
            prompt_tokens=record["prompt_tokens"],
            explicit_rank=record["explicit_rank"],
            bypass=record["bypass"],
            dispatch_rank=rank,
            recommended_rank=decision.rank if decision else None,
            decision=decision.to_dict() if decision else None,
            shadow_us=record["shadow_us"],
            native_selector_us=native_us,
        )
        if len(self.pending) >= self.max_pending or request.request_id in self.pending:
            self.counters["tracking_overflow_or_duplicate"] += 1
            return
        self.pending[request.request_id] = record
        # Shadow never reserves work on the recommended or the actual rank.

    def outputs(self, client, outputs):
        self._native_counts(client)  # Native completion handler has already run.
        rank = outputs.engine_index
        finished = set(outputs.finished_requests or ())
        for output in outputs.outputs:
            record = self.pending.get(output.request_id)
            if record is None:
                continue
            self._verify_rank(record, rank)
            stats = getattr(output, "prefill_stats", None)
            if stats is not None:
                for target, field in (
                    ("actual_cached_tokens", "num_cached_tokens"),
                    ("actual_local_cached_tokens", "num_local_cached_tokens"),
                ):
                    value = getattr(stats, field, None)
                    if type(value) is int and value >= 0:
                        record[target] = value
            if output.new_token_ids and not record["first_token_seen"]:
                record["first_token_seen"] = True
                self.counters["first_tokens"] += 1
                self.emit("first_token", request_id=output.request_id, engine_index=rank)
            if output.finish_reason is not None:
                finished.add(output.request_id)
        for rid in finished:
            record = self.pending.pop(rid, None)
            if record is None:
                continue
            self._verify_rank(record, rank)
            self.counters["finished"] += 1
            decision = record["decision"]
            if decision is not None and rank == record["dispatch_rank"]:
                actual_decision = replace(decision, rank=record["dispatch_rank"])
                self.policy.finish(rid, actual_decision, record["actual_cached_tokens"])
            self.emit(
                "finish",
                request_id=rid,
                external_request_id=record["external_request_id"],
                dispatch_rank=record["dispatch_rank"],
                engine_index=rank,
                recommended_rank=decision.rank if decision else None,
                actual_cached_tokens=record["actual_cached_tokens"],
                actual_local_cached_tokens=record["actual_local_cached_tokens"],
                first_token_seen=record["first_token_seen"],
                abort_requested=record["abort_requested"],
            )

    def _verify_rank(self, record, rank):
        if rank != record["dispatch_rank"]:
            self.counters["actual_rank_mismatch"] += 1

    def abort(self, request_ids):
        for rid in request_ids:
            if rid in self.pending:
                self.pending[rid]["abort_requested"] = True
                self.counters["abort_requests"] += 1
                self.emit("abort", request_id=rid)
        # Only native finished_requests may decrement native inflight counters.

    def send_failed(self, request_id, exc):
        if self.pending.pop(request_id, None) is not None:
            self.counters["send_failed"] += 1
            self.emit("send_failed", request_id=request_id, error=type(exc).__name__)

    def snapshot(self):
        return {
            "version": __version__,
            "mode": "shadow",
            "pid": os.getpid(),
            "started_at": self.started_at,
            "updated_at": time.time(),
            "config_sha256": self.cfg.fingerprint(),
            "audit": self.audit,
            "index_backend": self.discovery.index.name,
            "counters": dict(self.counters),
            "pending_tracking": len(self.pending),
            "native_pending_last_observed": self.native_pending,
            "native_engine_inflight_last_observed": self.native_engine_inflight,
            "shadow_reservations": len(self.policy.reservations),
            "metrics_fresh": self.policy.metrics_fresh(),
            "metrics_error": self.policy.metrics_error,
            "belief": self.policy.belief,
            "discovery": self.discovery.snapshot(),
            "journal_queued": len(self.rows),
            "last_error": self.last_error,
            "closed": self.closed,
        }

    def flush(self):
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with self.journal.open("a", encoding="utf-8") as stream:
            while self.rows:
                stream.write(json.dumps(self.rows[0]) + "\n")
                self.rows.popleft()
        save_progress(self.status_path, self.snapshot())

    def close(self):
        self.closed = True
        for task in self.tasks:
            task.cancel()
        self.emit("close", pending_tracking=len(self.pending))
        self.flush()
