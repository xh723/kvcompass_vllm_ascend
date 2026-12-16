"""Observe MemCache DRAM and DirStore SSD residency behind AscendStoreConnector."""

import atexit
import logging
import math
import os
import threading
import time
from collections import Counter, OrderedDict, defaultdict
from functools import wraps

from .events import hash_id, plain_text_store
from .offload_keys import OffloadKeys

logger = logging.getLogger("vllm.kvcompass_ascend.offload_tier_observer")
DEFAULT_MEMCACHE_SSD_MEDIA_TYPE = 2
# MemCache 1.3 defaults to GET_KEY_INFO_FOR_LAYER_WISE (1), which hides SSD blobs.
MEMCACHE_ALL_MEDIA_FLAG = 0
_INT_HASH_MASK = (1 << 64) - 1


def _int_hash_from_bytes(full_bytes: bytes) -> int:
    return int.from_bytes(full_bytes, byteorder="big") & _INT_HASH_MASK


def _unpack_block_hash_with_group(key) -> tuple[int, bytes] | None:
    if isinstance(key, (bytes, bytearray)) and len(key) > 4:
        return int.from_bytes(key[-4:], "big", signed=False), bytes(key[:-4])
    return None


def _resolve_ssd_media_type() -> int:
    try:
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (
            MEMCACHE_SSD_MEDIA_TYPE,
        )

        return int(MEMCACHE_SSD_MEDIA_TYPE)
    except Exception:
        return DEFAULT_MEMCACHE_SSD_MEDIA_TYPE


def validate_offload_tier_backend(scheduler):
    """Verify AscendStoreConnector exposes read-only MemCache key-info queries."""
    connector = getattr(scheduler, "connector", None)
    pool_scheduler = getattr(connector, "connector_scheduler", None)
    store_scheduler = getattr(pool_scheduler, "store_scheduler", None)
    if pool_scheduler is None or store_scheduler is None:
        raise ValueError("offload tier observation requires AscendStoreConnector scheduler client")
    if not callable(getattr(pool_scheduler, "_generate_store_query_keys", None)):
        raise ValueError("AscendStoreConnector scheduler lacks _generate_store_query_keys")
    if not hasattr(store_scheduler, "store"):
        raise ValueError("MemCache scheduler client lacks the raw metadata store")
    return pool_scheduler, store_scheduler


def _query_all_media(backend, keys):
    """Read metadata on AscendStore's existing scheduler client, without a Get or rewarm."""
    # Mirror MemcacheBackend's lazy-init guard. Do not create a second SDK client
    # or retain one across backend close/reinitialization.
    if getattr(backend, "_lazy_init", False) and not backend._store_initialized:
        return []
    store = backend.store
    if store is None:
        return []
    # for_load=False only suppresses rewarm. The 0.30 wrapper does not forward
    # the SDK flag. Falling back to its default would silently lose SSD-only keys.
    try:
        return store.batch_get_key_info(keys, flag=MEMCACHE_ALL_MEDIA_FLAG)
    except TypeError as exc:
        # A pybind signature error can contain the entire key batch.
        raise RuntimeError("MemCache batch_get_key_info(keys, flag=0) failed or is unsupported") from exc


def classify_memcache_infos(infos, *, ssd_media_type: int = DEFAULT_MEMCACHE_SSD_MEDIA_TYPE) -> str | None:
    """Classify one block's per-shard MemCache key infos into 'CPU' (DRAM), 'SSD', or None."""
    return _inspect_memcache_infos(infos, ssd_media_type)[0]


def _inspect_memcache_infos(infos, ssd_media_type):
    """Return block residency plus per-shard SSD sightings, including incomplete blocks."""
    complete = bool(infos)
    ssd_only = ssd_with_gva = 0
    for info in infos or ():
        if info is None:
            complete = False
            continue
        size_attr = getattr(info, "size", 0)
        size = size_attr() if callable(size_attr) else size_attr
        if type(size) is not int or size <= 0:
            complete = False
            continue
        types_attr = getattr(info, "type_list", ())
        types = tuple(types_attr() if callable(types_attr) else types_attr)
        gvas_attr = getattr(info, "gva_list", ())
        gvas = tuple(gvas_attr() if callable(gvas_attr) else gvas_attr)
        has_gva = any(type(gva) is int and gva > 0 for gva in gvas)
        has_ssd = ssd_media_type in types
        # (SSD, DRAM) can yield (0, positive). Charge SSD only if at least
        # one required shard cannot be read from a resident memory copy.
        if has_gva:
            if has_ssd:
                ssd_with_gva += 1
        elif has_ssd:
            ssd_only += 1
        else:
            complete = False
    medium = ("SSD" if ssd_only else "CPU") if complete else None
    return medium, ssd_only, ssd_with_gva


class OffloadTierObserver:
    """Non-blocking background reconciler for external MemCache DRAM and DirStore SSD tiers."""

    def __init__(
        self,
        pool_scheduler,
        store_scheduler,
        registry,
        *,
        poll_interval_s: float = 0.1,
        batch_size: int = 1024,
        max_tracked: int = 65536,
        max_miss_polls: int = 4,
        ttl_s: float = 10.0,
        max_failures: int = 3,
        clock=time.monotonic,
        ssd_media_type: int | None = None,
    ):
        self.pool_scheduler = pool_scheduler
        self.store_scheduler = store_scheduler
        self.registry = registry
        self.ssd_enabled = "SSD" in registry.media
        self.ssd_filtered_blocks = 0
        self.keys = OffloadKeys(pool_scheduler, registry.layout)
        self.clock = clock
        self.ttl_s = float(ttl_s)
        self.max_failures = int(max_failures)
        if not (math.isfinite(self.ttl_s) and self.ttl_s > 0 and self.max_failures > 0):
            raise ValueError("offload tier TTL and failure threshold must be positive and finite")
        if not math.isfinite(poll_interval_s):
            raise ValueError("invalid offload tier poll interval")
        self.poll_interval_s = max(0.02, float(poll_interval_s))
        self.batch_size = max(1, int(batch_size))
        # Reserve room for HBM even when none of its blocks are in this tracker.
        max_block = max(g["block_size"] for g in registry.layout["groups"])
        reserved = (registry.layout.get("capacity") or {}).get("num_blocks") or 0
        limit = min(registry.max_nodes, registry.max_token_ids // max_block) - reserved
        self.max_tracked = max(1, min(int(max_tracked), limit))
        self.max_miss_polls = max(1, int(max_miss_polls))
        self.ssd_media_type = _resolve_ssd_media_type() if ssd_media_type is None else int(ssd_media_type)
        # Serialize event publication and lease changes with HBM changes. Never
        # call the connector or evaluate key-info objects while holding this lock.
        self.lock = registry.lock
        self._poll_lock = threading.Lock()
        self.tracked: OrderedDict[tuple[int, str], dict] = OrderedDict()
        self.priority_queue: OrderedDict[tuple[int, str], None] = OrderedDict()
        self._non_gpu = OrderedDict()
        self._confirmed = OrderedDict()
        self._group_sizes = Counter()
        self._group_confirmed = Counter()
        self._group_checked = Counter()
        self._group_results = defaultdict(Counter)
        self._ssd_only_shards = Counter()
        self._ssd_with_gva_shards = Counter()
        self._recent = OrderedDict()
        self._group_recent = Counter()
        self._generation = 0
        self._query_started = None
        self._query_timed_out = False
        self._last_success = None
        self._pools: list = []
        self._full_hashes: OrderedDict[tuple[int, str], bytes] = OrderedDict()
        self._max_full_hashes = max(4096, self.max_tracked * 2)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._watchdog: threading.Thread | None = None
        self.poll_errors = 0
        self.empty_responses = self.timeouts = self.consecutive_failures = 0
        self.expired = self.capacity_evictions = self.capacity_resets = 0
        self.unresolved_hash_skips = 0
        self.priority_polls = 0
        self.background_polls = 0
        self.polls_completed = 0
        self.last_error: str | None = None
        registry.offload_tier_observer = self

    def status(self):
        with self.lock:
            now = self.clock()
            age = None if self._last_success is None else now - self._last_success
            oldest = next(iter(self._confirmed.values()), None)
            return dict(
                healthy=age is not None
                and age < self.ttl_s
                and self.consecutive_failures < self.max_failures,
                last_success_age_s=age,
                oldest_evidence_age_s=None if oldest is None else now - oldest,
                query_age_s=None if self._query_started is None else now - self._query_started,
                ttl_s=self.ttl_s,
                max_failures=self.max_failures,
                max_tracked=self.max_tracked,
                tracked=len(self.tracked),
                confirmed=len(self._confirmed),
                urgent=len(self.priority_queue),
                expired=self.expired,
                capacity_evictions=self.capacity_evictions,
                capacity_resets=self.capacity_resets,
                polls_completed=self.polls_completed,
                priority_polls=self.priority_polls,
                background_polls=self.background_polls,
                unresolved_hash_skips=self.unresolved_hash_skips,
                empty_responses=self.empty_responses,
                poll_errors=self.poll_errors,
                timeouts=self.timeouts,
                consecutive_failures=self.consecutive_failures,
                last_error=self.last_error,
                normalized_model_name=self.keys.normalized_name,
                ssd_enabled=self.ssd_enabled,
                ssd_filtered_blocks=self.ssd_filtered_blocks,
                key_info_flag=MEMCACHE_ALL_MEDIA_FLAG,
                per_group={
                    str(g): dict(
                        tracked=n,
                        confirmed=self._group_confirmed[g],
                        checks=self._group_checked[g],
                        query_results=dict(self._group_results[g]),
                        ssd_only_shards=self._ssd_only_shards[g],
                        ssd_with_gva_shards=self._ssd_with_gva_shards[g],
                        shards=self.keys.shards.get(g),
                        coverage=self._group_recent[g] / n if n else None,
                    )
                    for g, n in self._group_sizes.items()
                },
            )

    def _mark_priority_locked(self, key: tuple[int, str]) -> None:
        self.priority_queue[key] = None

    def _removed(self, key, events):
        entry = self.tracked[key]
        if entry["external_medium"] is not None:
            events.append(
                dict(
                    type="BlockRemoved",
                    medium=entry["external_medium"],
                    group_idx=key[0],
                    block_hashes=[entry["raw_hash"]],
                )
            )
            entry["external_medium"] = None
            self._confirmed.pop(key)
            self._group_confirmed[key[0]] -= 1

    def _forget(self, key, events):
        self._removed(key, events)
        if self._recent.pop(key, None) is not None:
            self._group_recent[key[0]] -= 1
        self._group_sizes[key[0]] -= 1
        self.tracked.pop(key)
        self.priority_queue.pop(key, None)
        self._non_gpu.pop(key, None)

    def discard_unpublished(self, key, retained_media):
        """Registry pressure dropped a deferred claim. Require a fresh poll before reusing it."""
        # The registry lock is shared. Nothing was published, so no removal is due on the wire.
        if key in self._confirmed and self.tracked[key]["external_medium"] not in retained_media:
            self._removed(key, [])

    def _invalidate_external(self):
        """Fence replies in flight. Caller owns registry.lock and clears tier claims."""
        self._generation += 1
        self._last_success = None
        for key in self._confirmed:
            self.tracked[key]["external_medium"] = None
        self._confirmed.clear()
        self._group_confirmed.clear()
        self._recent.clear()
        self._group_recent.clear()

    def reset_after_receive(self, nodes):
        """Only re-query descriptors backed by the post-cleanup HBM map."""
        self._invalidate_external()
        self._group_results.clear()
        for key in list(self.tracked):
            if key not in nodes or "GPU" not in nodes[key]["media"]:
                self._forget(key, [])
            else:
                self.tracked[key]["in_gpu"] = True
                self.tracked[key]["miss_polls"] = 0
                self._non_gpu.pop(key, None)
                self._mark_priority_locked(key)

    def reset_for_capacity(self):
        """Called under registry.lock. The registry clears the contracted external tiers."""
        self._invalidate_external()
        self.capacity_resets += 1
        # Avoid growing straight back to the same footprint, including ancestors.
        self.max_tracked = max(1, min(self.max_tracked, len(self.tracked)) // 2)
        while len(self.tracked) > self.max_tracked:
            self._forget(next(iter(self.tracked)), [])

    def register_full_hash(self, group: int, full_bytes: bytes) -> None:
        """Index a full BlockHash (bytes) by both its raw bytes ID and 64-bit int event ID."""
        if not isinstance(full_bytes, (bytes, bytearray)) or not full_bytes:
            return
        raw = bytes(full_bytes)
        bytes_hid = hash_id(raw)
        int_hid = hash_id(_int_hash_from_bytes(raw))
        with self.lock:
            for hid in (bytes_hid, int_hid):
                if hid is None:
                    continue
                key = (group, hid)
                self._full_hashes[key] = raw
                self._full_hashes.move_to_end(key)
                entry = self.tracked.get(key)
                if entry is not None and entry.get("store_hash") is None:
                    entry["store_hash"] = raw
            while len(self._full_hashes) > self._max_full_hashes:
                self._full_hashes.popitem(last=False)

    def _scan_pool_hashes(self, pool) -> None:
        hash_map = getattr(pool, "cached_block_hash_to_block", None)
        cache = getattr(hash_map, "_cache", None)
        if not isinstance(cache, dict):
            return
        for key in list(cache.keys()):
            unpacked = _unpack_block_hash_with_group(key)
            if unpacked is not None:
                self.register_full_hash(*unpacked)

    def attach_pool(self, pool) -> None:
        """Capture full 32-byte BlockHash keys from vLLM's BlockPool before int truncation."""
        if pool is None:
            return
        if pool not in self._pools:
            self._pools.append(pool)
        hash_map = getattr(pool, "cached_block_hash_to_block", None)
        insert = getattr(hash_map, "insert", None)
        if hash_map is None or getattr(hash_map, "_kvcompass_hash_hooked", False):
            return
        self._scan_pool_hashes(pool)
        if not callable(insert):
            return

        @wraps(insert)
        def observed_insert(key, block, *args, **kwargs):
            unpacked = _unpack_block_hash_with_group(key)
            if unpacked is not None:
                self.register_full_hash(*unpacked)
            return insert(key, block, *args, **kwargs)

        hash_map.insert = observed_insert
        hash_map._kvcompass_hash_hooked = True

    def _resolve_store_hash_locked(self, group: int, hid: str, raw_hash) -> bytes | str | None:
        if isinstance(raw_hash, (bytes, bytearray)):
            return bytes(raw_hash)
        if isinstance(raw_hash, str):
            return raw_hash
        if type(raw_hash) is int:
            return self._full_hashes.get((group, hid))
        return None

    def observe_gpu_events(self, events) -> None:
        """Record bounded GPU block descriptors without network or store I/O."""
        if not events:
            return
        with self.lock:
            removals = []
            for event in events:
                kind = event.get("type")
                if kind == "AllBlocksCleared":
                    # BlockPool.reset_prefix_cache replaces the hash map but
                    # preserves its owning pool. Capture the first new insert.
                    for pool in self._pools:
                        self.attach_pool(pool)
                    medium = event.get("medium")
                    if medium is None:
                        self._generation += 1
                        while self.tracked:
                            self._forget(next(iter(self.tracked)), removals)
                    elif medium == "GPU":
                        for key, entry in self.tracked.items():
                            entry["in_gpu"] = False
                            self._non_gpu[key] = None
                            self._mark_priority_locked(key)
                    continue
                if event.get("medium") not in (None, "GPU"):
                    continue
                group = event.get("group_idx")
                if type(group) is not int:
                    continue
                if kind == "BlockRemoved":
                    for raw in event.get("block_hashes") or ():
                        key = (group, hash_id(raw))
                        entry = self.tracked.get(key)
                        if entry is not None:
                            entry["in_gpu"] = False
                            self._non_gpu[key] = None
                            self._mark_priority_locked(key)
                    continue
                if kind != "BlockStored":
                    continue
                if not plain_text_store(event) or event.get("locality") == "REMOTE" or event.get("ownership"):
                    continue
                hashes = event.get("block_hashes") or ()
                tokens = event.get("token_ids") or ()
                size = event.get("block_size")
                if type(size) is not int or size <= 0 or len(tokens) != len(hashes) * size:
                    continue
                parent = event.get("parent_block_hash")
                for index, raw in enumerate(hashes):
                    hid = hash_id(raw)
                    if hid is None or hid == hash_id(parent):
                        continue
                    key = (group, hid)
                    store_hash = self._resolve_store_hash_locked(group, hid, raw)
                    entry = self.tracked.get(key)
                    if entry is not None:
                        entry["in_gpu"] = True
                        entry["miss_polls"] = 0
                        if entry.get("store_hash") is None and store_hash is not None:
                            entry["store_hash"] = store_hash
                        self._non_gpu.pop(key, None)
                        if entry.get("external_medium") is None:
                            self._mark_priority_locked(key)
                    else:
                        self._group_sizes[group] += 1
                        self.tracked[key] = {
                            "identity": object(),
                            "group": group,
                            "raw_hash": raw,
                            "store_hash": store_hash,
                            "parent": parent,
                            "tokens": tuple(tokens[index * size : (index + 1) * size]),
                            "in_gpu": True,
                            "external_medium": None,
                            "miss_polls": 0,
                        }
                        self._mark_priority_locked(key)
                    parent = raw
            while len(self.tracked) > self.max_tracked:
                self._forget(next(iter(self.tracked)), removals)
                self.capacity_evictions += 1
            self.registry.ingest(removals)

    def _next_batch(self) -> list[tuple[tuple[int, str], dict]]:
        # Reserve every fourth slot globally, even for batch_size=1. Every
        # selection rotates the same FIFO. GPU churn cannot reset its cursor.
        batch = []
        selected = set()
        for _ in range(min(self.batch_size, len(self.tracked))):
            oldest = next(iter(self.tracked))
            evicted = next(iter(self._non_gpu), None)
            if (self.priority_polls + self.background_polls) % 4 == 3:
                key = oldest
            elif self.priority_queue:
                key = next(iter(self.priority_queue))
            else:
                key = evicted if evicted is not None and evicted not in selected else oldest
            if key in self.priority_queue:
                del self.priority_queue[key]
                self.priority_polls += 1
            else:
                self.background_polls += 1
            if key in self._non_gpu:
                self._non_gpu.move_to_end(key)
            self.tracked.move_to_end(key)
            selected.add(key)
            batch.append((key, dict(self.tracked[key])))
        return batch

    def _expire_locked(self, now, *, all_external=False):
        events = []
        while self._recent:
            key = next(iter(self._recent))
            if not all_external and now - self._recent[key] < self.ttl_s:
                break
            del self._recent[key]
            self._group_recent[key[0]] -= 1
        while self._confirmed:
            key = next(iter(self._confirmed))
            if not all_external and now - self._confirmed[key] < self.ttl_s:
                break
            self._removed(key, events)
            self.expired += 1
        if events and not self._confirmed:
            # A whole-pool expiry should not replay a long hash chain as
            # thousands of separate propagation passes on the API server.
            events = [
                dict(type="AllBlocksCleared", medium=medium)
                for medium in sorted({event["medium"] for event in events})
            ]
        self.registry.ingest(events)
        return events

    def _failure_locked(self, reason):
        self.last_error = reason
        self.consecutive_failures += 1
        return self._expire_locked(self.clock(), all_external=self.consecutive_failures >= self.max_failures)

    def expire_due(self):
        with self.lock:
            now = self.clock()
            if (
                self._query_started is not None
                and not self._query_timed_out
                and now - self._query_started >= self.ttl_s
            ):
                self._query_timed_out = True
                self.timeouts += 1
                return self._failure_locked("metadata query exceeded external evidence TTL")
            return self._expire_locked(now)

    def _watch(self):
        # One watchdog per engine, never a new thread per timeout. A stuck native
        # query cannot renew its claims, start overlapping queries or touch HBM.
        period = min(0.25, max(0.01, self.ttl_s / 4))
        while not self._stop.wait(period):
            self.expire_due()

    def poll_once(self) -> list[dict]:
        """Query one batch without rewarming. No connector call occurs under the registry lock."""
        if not self._poll_lock.acquire(blocking=False):
            return self.expire_due()
        try:
            events = self.expire_due()
            with self.lock:
                if self._stop.is_set() or self.registry.error is not None or not self.tracked:
                    return events
                batch = self._next_batch()
                generation = self._generation
                self._query_started = self.clock()
                self._query_timed_out = False
            try:
                result = self._query(batch)
            except Exception as exc:
                with self.lock:
                    if generation != self._generation:
                        return events
                    self.poll_errors += 1
                    if not self._query_timed_out:
                        events += self._failure_locked(type(exc).__name__ + ": " + str(exc)[:256])
                if self.poll_errors <= 3 or self.poll_errors % 50 == 0:
                    logger.warning(
                        "KVCompass offload tier observer poll failed (%d): %s", self.poll_errors, exc
                    )
                return events
            with self.lock:
                events += self.expire_due()
                if self._query_timed_out or generation != self._generation or self._stop.is_set():
                    return events
                if result is None:
                    # Before lazy initialization [] means unavailable, not a miss for every key.
                    self.empty_responses += 1
                    return events + self._failure_locked("empty MemCache key-info response")
                if result:
                    events += self._publish(result, self._query_started)
                return events
        finally:
            with self.lock:
                self._query_started = None
            self._poll_lock.release()

    def _query(self, batch):
        by_group = defaultdict(list)
        if any(entry["store_hash"] is None for _, entry in batch):
            for pool in self._pools:
                self._scan_pool_hashes(pool)
        with self.lock:
            for key, entry in batch:
                live = self.tracked.get(key)
                if live is None or live["identity"] is not entry["identity"]:
                    continue
                if live["store_hash"] is None:
                    self.unresolved_hash_skips += 1
                    if not live["in_gpu"] and live["external_medium"] is None:
                        self._forget(key, [])
                    continue
                entry["store_hash"] = live["store_hash"]
                by_group[key[0]].append((key, entry))

        flat_keys = []
        spans = []
        for group, items in by_group.items():
            keys_by_block = self.keys.for_group(group, [entry["store_hash"] for _, entry in items])
            for (key, entry), block_keys in zip(items, keys_by_block):
                start = len(flat_keys)
                flat_keys.extend(block_keys)
                spans.append((key, entry["identity"], start, len(flat_keys)))
        if not flat_keys:
            return []
        infos = _query_all_media(self.store_scheduler, flat_keys)
        if not infos:
            return None
        if len(infos) != len(flat_keys):
            raise RuntimeError(
                f"MemCache batch_get_key_info length mismatch: expected={len(flat_keys)}, actual={len(infos)}"
            )
        # Validate all native response objects before publishing any part of this batch.
        return [
            (key, identity, *_inspect_memcache_infos(infos[start:end], self.ssd_media_type))
            for key, identity, start, end in spans
        ]

    def _retire_misses_locked(self, candidates):
        # A pending child may need several missing links, possibly in different
        # batches or groups. Walk only those chains and never renew a media lease.
        needed = set(self.registry.awaited_descriptors())
        pending = list(needed)
        while pending:
            endpoint = pending.pop()
            for group in self._group_sizes:
                link = self.tracked.get((group, endpoint))
                if link is None:
                    continue
                parent = hash_id(link["parent"])
                if parent is not None and parent not in needed:
                    needed.add(parent)
                    pending.append(parent)
        for key, entry in candidates.items():
            # Ingest can reset the observer under capacity pressure.
            if (
                key[1] not in needed
                and self.tracked.get(key) is entry
                and not entry["in_gpu"]
                and entry["external_medium"] is None
            ):
                self._forget(key, [])

    def _publish(self, result, started):
        events = []
        candidates = {}
        self.polls_completed += 1
        self.consecutive_failures = 0
        self.last_error = None
        self._last_success = started
        for key, identity, observed, ssd_only, ssd_with_gva in result:
            live = self.tracked.get(key)
            if live is None or live["identity"] is not identity:
                continue
            # A stale or misconfigured backing store can still report an SSD
            # shard. Revoke a previous CPU claim rather than retaining it or
            # publishing a tier outside the engine contract.
            if observed == "SSD" and not self.ssd_enabled:
                observed = None
                self.ssd_filtered_blocks += 1
            self._group_checked[key[0]] += 1
            self._group_results[key[0]][observed or "unconfirmed"] += 1
            if ssd_only:
                self._ssd_only_shards[key[0]] += ssd_only
            if ssd_with_gva:
                self._ssd_with_gva_shards[key[0]] += ssd_with_gva
            if key not in self._recent:
                self._group_recent[key[0]] += 1
            self._recent[key] = started
            self._recent.move_to_end(key)
            previous = live["external_medium"]
            if observed is None:
                self._removed(key, events)
                if not live["in_gpu"]:
                    live["miss_polls"] += 1
                    if previous is not None or live["miss_polls"] >= self.max_miss_polls:
                        candidates[key] = live
                continue
            live["miss_polls"] = 0
            if observed != previous:
                # Store first so propagation never loses the parent on a tier transition.
                events.append(
                    dict(
                        type="BlockStored",
                        medium=observed,
                        group_idx=key[0],
                        block_hashes=[live["raw_hash"]],
                        parent_block_hash=live["parent"],
                        token_ids=live["tokens"],
                        block_size=len(live["tokens"]),
                    )
                )
                self._removed(key, events)
                live["external_medium"] = observed
                self._group_confirmed[key[0]] += 1
            self._confirmed[key] = started
            self._confirmed.move_to_end(key)
        self.registry.ingest(events)
        # A child confirmed anywhere in this poll can start waiting for a
        # parent that just hit its miss limit. Revoke stale claims above, but
        # retire descriptors only after applying the full batch under one lock.
        if candidates:
            self._retire_misses_locked(candidates)
        return events

    def _run(self) -> None:
        while not self._stop.wait(self.poll_interval_s):
            self.poll_once()

    def start(self) -> None:
        if self._thread is not None or self._stop.is_set():
            return
        self._watchdog = threading.Thread(target=self._watch, name="kvcompass-offload-watch", daemon=True)
        self._watchdog.start()
        self._thread = threading.Thread(target=self._run, name="kvcompass-offload-tiers", daemon=True)
        self._thread.start()
        logger.info(
            "KVCompass offload tiers: MemCache observer (ssd_enabled=%s, "
            "poll=%.2fs, batch=%d, ssd_media_type=%d, ttl=%.2fs, max_tracked=%d, "
            "shards=%s, key_info_flag=%d)",
            self.ssd_enabled,
            self.poll_interval_s,
            self.batch_size,
            self.ssd_media_type,
            self.ttl_s,
            self.max_tracked,
            self.keys.shards,
            MEMCACHE_ALL_MEDIA_FLAG,
        )

    def close(self) -> None:
        self._stop.set()
        with self.lock:
            self._last_success = None
            self._expire_locked(self.clock(), all_external=True)
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._watchdog is not None:
            self._watchdog.join(timeout=1.0)
            self._watchdog = None


def install_offload_tier_observer(
    scheduler, registry, *, pools=None, start_thread: bool = True
) -> OffloadTierObserver:
    pool_scheduler, store_scheduler = validate_offload_tier_backend(scheduler)
    poll_s = float(os.environ.get("KVCOMPASS_OFFLOAD_TIER_POLL_S", "0.1"))
    batch = int(os.environ.get("KVCOMPASS_OFFLOAD_TIER_BATCH", "1024"))
    observer = OffloadTierObserver(
        pool_scheduler,
        store_scheduler,
        registry,
        poll_interval_s=poll_s,
        batch_size=batch,
        ttl_s=float(os.environ.get("KVCOMPASS_OFFLOAD_TIER_TTL_S", "10")),
        max_failures=int(os.environ.get("KVCOMPASS_OFFLOAD_TIER_MAX_FAILURES", "3")),
    )
    for pool in pools or ():
        observer.attach_pool(pool)
    if start_thread:
        observer.start()
        atexit.register(observer.close)
    scheduler._kvcompass_offload_tier_observer = observer
    return observer
