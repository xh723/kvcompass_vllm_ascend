"""OSCAR scheduler bridge. Capture native identities, verify whole manifests off the hot path."""

import atexit
import hashlib
import json
import logging
import math
import os
import sys
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import wraps
from pathlib import Path

from .config import Config, strict_json
from .index import prefix_keys
from .offload_tier_observer import _resolve_ssd_media_type
from .oscar_reader import OscarReader

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Candidate:
    full: bytes
    depth: int
    route_key: int


class OscarObserver:
    """One bounded directory per scheduler. No native KV events or allocation are changed."""

    def __init__(self, connector, registry, namespace, *, ttl=10.0, limit=1024, clock=time.monotonic):
        if not math.isfinite(ttl) or ttl <= 0 or not 1 <= limit <= 4096 or not namespace:
            raise ValueError("invalid OSCAR TTL, capacity or routing namespace")
        self.connector, self.registry = connector, registry
        self.lock, self.clock, self.namespace = registry.lock, clock, namespace
        self.ttl, self.limit = ttl, limit
        self.alignment = math.lcm(*(g["block_size"] for g in registry.contract["groups"]))
        self.ssd_enabled = registry.contract.get("engine_state_ssd", False)
        self.reader = OscarReader(
            connector, ssd_enabled=self.ssd_enabled, ssd_media_type=_resolve_ssd_media_type()
        )
        self.stats, self.results = Counter(), Counter()
        self._stop = threading.Event()
        self.revision = 0
        self._running = None
        self._reset()

    @staticmethod
    def _hash_root():
        # A random vLLM NONE_HASH makes otherwise identical replicas generate
        # different native prefix identities. Only export a scope fingerprint.
        module = sys.modules.get("vllm.v1.core.kv_cache_utils")
        return getattr(module, "NONE_HASH", None)

    def _reset(self):
        self.identity = (self.connector.namespace, self.connector._prefix_view)
        self.root = self._hash_root()
        root_tag = self.root.hex() if isinstance(self.root, bytes) else str(self.root)
        self.scope = hashlib.sha256(json.dumps([*self.identity, root_tag]).encode()).hexdigest()
        self.generation = object()
        self.revision += 1
        self.pending = OrderedDict()
        self.candidates = OrderedDict()
        self.due = OrderedDict()
        self.urgent = OrderedDict()
        self.verified = OrderedDict()
        self.results.clear()
        self.last_success = self.error = None

    def _sync(self):
        if self.identity != (self.connector.namespace, self.connector._prefix_view) or (
            self.root != self._hash_root()
        ):
            self.stats["scope_changes"] += 1
            self._reset()

    def expire_due(self):
        with self.lock:
            self._sync()
            now = self.clock()
            while self.verified and next(iter(self.verified.values()))[-1] <= now:
                self.verified.popitem(last=False)
                self.stats["expired"] += 1
                self.revision += 1

    def reset_after_receive(self, nodes):
        self._reset()

    def reset_for_capacity(self):
        self.stats["capacity_resets"] += 1
        self._reset()

    def discard_unpublished(self, key, media):
        # No external BlockStored records depend on the BlockPool parent chain.
        pass

    def snapshot(self, after):
        with self.lock:
            self.expire_due()
            if after == self.revision:
                return dict(revision=self.revision)
            ns, view = self.identity
            return dict(
                revision=self.revision,
                scope=self.scope,
                shared=bool(ns and view == "shared"),
                namespace=self.namespace,
                rows=list(self.verified.values()),
            )

    def _capture(self, request, plan, *, published, index_key=None):
        # OSCAR derives prefix/state from request.block_hashes BEFORE replacing
        # the base key with prefix/data. Never reconstruct it from a receipt.
        if any(
            getattr(request, name, None)
            for name in (
                "cache_salt",
                "lora_request",
                "mm_features",
                "prompt_embeds",
                "skip_reading_prefix_cache",
            )
        ):
            self.stats["unsupported_request"] += 1
            return
        depth = plan.committed_tokens
        c = self.connector
        policy = c._prefix_policy()
        unit = c._hash_block_size()
        if (
            not policy
            or policy.alignment_tokens != self.alignment
            or type(depth) is not int
            or depth <= 0
            or depth % self.alignment
            or depth % unit
            or depth > policy.terminal_position(request.num_prompt_tokens)
        ):
            self.stats["invalid_depth"] += 1
            return
        full = request.block_hashes[depth // unit - 1]
        if not isinstance(full, bytes) or len(full) != 32:
            self.stats["unsupported_hash"] += 1
            return
        base = "prefix/state/" + full.hex()
        if not published and plan.base_key != base:
            self.stats["identity_mismatch"] += 1
            return
        key = c._prefix_index_key(base)
        if index_key is not None and index_key != key:
            self.stats["identity_mismatch"] += 1
            return
        with self.lock:
            self._sync()
            if key in self.candidates and published:
                if key not in self.verified:
                    self.urgent[key] = None
                return
        tokens = getattr(request, "prompt_token_ids", None)
        if tokens is None:
            tokens = request.all_token_ids
        route = prefix_keys(tokens, [depth], self.namespace, trusted_token_ids=True)
        entry = Candidate(full, depth, route[depth])
        with self.lock:
            self._sync()
            if published:
                self._enqueue(key, entry)
            else:
                self.pending[key] = entry
                self.pending.move_to_end(key)
                if len(self.pending) > self.limit:
                    self.pending.popitem(last=False)
                    self.stats["pending_drops"] += 1
                self.stats["planned"] += 1

    def _enqueue(self, key, entry):
        self.pending.pop(key, None)
        self.candidates[key] = entry
        self.candidates.move_to_end(key)
        self.urgent[key] = None
        # A replacement notification invalidates the previous physical plan.
        if self.verified.pop(key, None) is not None:
            self.revision += 1
        if len(self.candidates) > self.limit:
            oldest, _ = self.candidates.popitem(last=False)
            self._remove(oldest)
            self.stats["capacity_evictions"] += 1

    def _remove(self, key):
        self.candidates.pop(key, None)
        self.due.pop(key, None)
        self.urgent.pop(key, None)
        if self.verified.pop(key, None) is not None:
            self.revision += 1

    def planned(self, scheduler, metadata):
        if metadata.prefix_view != self.connector._prefix_view:
            return
        for plan in metadata.prefixes:
            request = scheduler.requests.get(plan.request_id)
            if request is not None:
                self._capture(request, plan, published=False)

    def loaded(self, request):
        plan = self.connector._prefix_matches.get(request.request_id)
        if plan is not None:
            self.stats["business_hits"] += 1
            self._capture(request, plan, published=True)

    def deduplicated(self, scheduler, result, index_key, plan, *, return_status=False):
        # de82d07 suppresses a pending save when it validates a manifest
        # already in the pool. No PrefixReceipt is emitted for that endpoint.
        if return_status or result is None:
            return
        request = scheduler.requests.get(plan.request_id)
        if request is not None:
            self.stats["deduplicated"] += 1
            self._capture(request, plan, published=True, index_key=index_key)

    def committed(self, output):
        # Only after OSCAR's update_connector_output succeeded for every TP.
        meta = getattr(output, "kv_connector_worker_meta", None)
        with self.lock:
            self._sync()
            for receipt in getattr(meta, "prefixes", ()):
                key = receipt.index_key
                if receipt.prefix_view != self.identity[1]:
                    continue
                if (key, receipt.plan.base_key) in self.connector._prefix_publications:
                    continue
                entry = self.pending.get(key)
                if entry is not None and entry.depth == receipt.plan.committed_tokens:
                    self._enqueue(key, entry)
                    self.stats["committed"] += 1

    def poll_once(self):
        with self.lock:
            self.expire_due()
            now = self.clock()
            # Recheck leases even under a sustained stream of new checkpoints.
            due = self.due and next(iter(self.due.values())) <= now
            if due and (not self.urgent or self.stats["polls"] % 2):
                key, _ = self.due.popitem(last=False)
                self.urgent.pop(key, None)
            elif self.urgent:
                key, _ = self.urgent.popitem(last=False)
            else:
                return False
            entry = self.candidates[key]
            generation, (ns, view) = self.generation, self.identity
            self.stats["polls"] += 1
            self._running = now
        try:
            reason, runs = self.reader.lookup(entry.full, entry.depth, namespace=ns, view=view)
            if len(runs) > 128:
                reason = "too_many_intervals"
        except Exception as exc:
            reason, runs = "error", ()
            error = type(exc).__name__
        with self.lock:
            self._running = None
            self.expire_due()
            if generation is not self.generation or self.candidates.get(key) is not entry:
                self.stats["stale_results"] += 1
                return True
            self.due[key] = now + self.ttl / 2
            self.due.move_to_end(key)
            if self.clock() >= now + self.ttl:
                self.stats["timeouts"] += 1
                return True
            self.stats[reason] += 1
            if reason == "hit":
                self.verified[key] = (entry.route_key, entry.depth, runs, now + self.ttl)
                self.verified.move_to_end(key)
                self.last_success, self.error = now, None
                self.results["SSD" if runs else "CPU"] += 1
                self.revision += 1
            elif reason in ("missing", "incomplete", "ssd_disabled"):
                self._remove(key)
                self.results["unconfirmed"] += 1
            elif reason == "error":
                self.error = error
            # Unknown results never extend a lease. A view change or reset
            # has already discarded all outstanding results for the old scope.
            return True

    def status(self):
        with self.lock:
            self.expire_due()
            now = self.clock()
            age = None if self.last_success is None else now - self.last_success
            c = self.stats
            return dict(
                backend="oscar_checkpoint_v1",
                healthy=bool(self.verified) and age is not None and age < self.ttl and not self.error,
                last_success_age_s=age,
                ttl_s=self.ttl,
                last_error=self.error,
                query_age_s=None if self._running is None else now - self._running,
                shared_view=self.identity[1] == "shared",
                scope=self.scope,
                namespace_ready=bool(self.identity[0]),
                metadata_ready=self.connector.metadata_client is not None,
                alignment=self.alignment,
                revision=self.revision,
                tracked=len(self.candidates),
                pending=len(self.pending),
                confirmed=len(self.verified),
                expired=c["expired"],
                capacity_evictions=c["capacity_evictions"],
                capacity_resets=c["capacity_resets"],
                polls_completed=sum(self.results.values()),
                poll_errors=c["error"],
                timeouts=c["timeouts"],
                key_info_flag=0 if self.reader.counters["media_records"] else None,
                ssd_enabled=self.ssd_enabled,
                ssd_filtered_blocks=c["ssd_disabled"],
                counters=dict(c),
                reader=dict(self.reader.counters),
                checkpoint_results=dict(self.results),
            )

    def run(self, interval, batch):
        try:
            while not self._stop.wait(interval):
                for _ in range(batch):
                    if self._stop.is_set() or not self.poll_once():
                        break
        finally:
            self.reader.close()

    def close(self):
        self._stop.set()
        with self.lock:
            self._reset()
        if hasattr(self, "thread"):
            self.thread.join(timeout=1.0)
        else:
            self.reader.close()


def _hook(connector, name, callback, observer):
    original = getattr(connector, name)

    @wraps(original)
    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        try:
            callback(result, *args, **kwargs)
        except Exception as exc:
            # Observability cannot invalidate a successful native save/load.
            observer.stats["capture_errors"] += 1
            if observer.stats["capture_errors"] <= 3:
                LOG.warning("OSCAR observation failed in %s (%s)", name, type(exc).__name__)
        return result

    setattr(connector, name, wrapped)


def install_oscar_observer(scheduler, registry, *, start_thread):
    connector = scheduler.connector
    for name in (
        "get_num_new_matched_tokens",
        "build_connector_meta",
        "update_connector_output",
        "_read_complete_prefix",
        "_prefix_policy",
        "_prefix_index_key",
        "_hash_block_size",
        "reset_cache",
    ):
        if not callable(getattr(connector, name, None)):
            raise ValueError(f"OSCAR connector lacks {name}")
    # de82d07 hashes the entire identity. Do not accept the main branch's v2
    # keys, or infer support from a version string on a vendored connector.
    base = "prefix/state/" + "00" * 32
    probe = f"{connector.namespace}:shared:{base}".encode()
    if (
        connector._prefix_index_key(base, "shared")
        != "oscar-kv-index-v3:" + hashlib.sha256(probe).hexdigest()
    ):
        raise ValueError("OSCAR requires the oscar-release-vllm-0.30.0 de82d07 v3 index protocol")
    if connector.world_size != registry.contract.get("tensor_parallel_size"):
        raise ValueError("OSCAR TP size differs from EngineState")
    # The API and scheduler use the same deployment namespace for prefix_keys.
    # A layout-only bootstrap may not have a bound configuration yet.
    path = os.environ.get("KVCOMPASS_INPROCESS_CONFIG")
    config = strict_json(Path(path).read_text(encoding="utf-8")) if path else {}
    limit = int(os.environ.get("KVCOMPASS_OSCAR_MAX_CHECKPOINTS", "1024"))
    observer = OscarObserver(
        connector,
        registry,
        config.get("namespace", Config.namespace),
        ttl=float(os.environ.get("KVCOMPASS_OFFLOAD_TIER_TTL_S", "10")),
        limit=min(limit, config.get("max_nodes_per_rank", Config.max_nodes_per_rank)),
    )
    interval = float(os.environ.get("KVCOMPASS_OFFLOAD_TIER_POLL_S", "0.1"))
    batch = int(os.environ.get("KVCOMPASS_OSCAR_BATCH", "8"))
    if not math.isfinite(interval) or not 0 < interval < observer.ttl or not 1 <= batch <= 128:
        raise ValueError("invalid OSCAR verification interval or batch")
    registry.offload_tier_observer = scheduler._kvcompass_offload_tier_observer = observer

    def on_lookup(result, request, *args, **kwargs):
        if result[0]:
            observer.loaded(request)

    _hook(connector, "get_num_new_matched_tokens", on_lookup, observer)
    _hook(
        connector,
        "_read_complete_prefix",
        lambda result, *args, **kwargs: observer.deduplicated(scheduler, result, *args, **kwargs),
        observer,
    )
    _hook(
        connector,
        "build_connector_meta",
        lambda result, *a, **kw: observer.planned(scheduler, result),
        observer,
    )
    _hook(
        connector,
        "update_connector_output",
        lambda result, connector_output: observer.committed(connector_output),
        observer,
    )
    _hook(connector, "reset_cache", lambda result, *a, **kw: observer.expire_due(), observer)
    if start_thread:
        observer.thread = threading.Thread(
            target=observer.run, args=(interval, batch), name="kvcompass-oscar", daemon=True
        )
        observer.thread.start()
        atexit.register(observer.close)
    return observer
