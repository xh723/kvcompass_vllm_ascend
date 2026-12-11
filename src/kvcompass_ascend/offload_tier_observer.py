"""Observe MemCache DRAM and DirStore SSD residency behind AscendStoreConnector."""

import atexit
import logging
import os
import threading
from collections import OrderedDict, defaultdict
from functools import wraps

from .events import hash_id

logger = logging.getLogger("vllm.kvcompass_ascend.offload_tier_observer")
DEFAULT_MEMCACHE_SSD_MEDIA_TYPE = 2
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
    if not callable(getattr(store_scheduler, "batch_get_key_info", None)):
        raise ValueError("MemCache scheduler client lacks batch_get_key_info")
    return pool_scheduler, store_scheduler


def classify_memcache_infos(infos, *, ssd_media_type: int = DEFAULT_MEMCACHE_SSD_MEDIA_TYPE) -> str | None:
    """Classify one block's per-shard MemCache key infos into 'CPU' (DRAM), 'SSD', or None."""
    if not infos:
        return None
    saw_ssd_only = False
    for info in infos:
        if info is None:
            return None
        size_attr = getattr(info, "size", 0)
        size = size_attr() if callable(size_attr) else size_attr
        if type(size) is not int or size <= 0:
            return None
        types_attr = getattr(info, "type_list", ())
        types = tuple(types_attr() if callable(types_attr) else types_attr)
        gvas_attr = getattr(info, "gva_list", ())
        gvas = tuple(gvas_attr() if callable(gvas_attr) else gvas_attr)
        has_gva = any(type(gva) is int and gva > 0 for gva in gvas)
        has_ssd = ssd_media_type in types
        has_non_ssd_type = any(t != ssd_media_type for t in types)
        if has_gva or has_non_ssd_type:
            continue
        if has_ssd:
            saw_ssd_only = True
            continue
        return None
    return "SSD" if saw_ssd_only else "CPU"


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
        ssd_media_type: int | None = None,
    ):
        self.pool_scheduler = pool_scheduler
        self.store_scheduler = store_scheduler
        self.registry = registry
        self.poll_interval_s = max(0.02, float(poll_interval_s))
        self.batch_size = max(1, int(batch_size))
        self.max_tracked = max(1, int(max_tracked))
        self.max_miss_polls = max(1, int(max_miss_polls))
        self.ssd_media_type = _resolve_ssd_media_type() if ssd_media_type is None else int(ssd_media_type)
        self.lock = threading.Lock()
        self.tracked: OrderedDict[tuple[int, str], dict] = OrderedDict()
        self.priority_queue: OrderedDict[tuple[int, str], None] = OrderedDict()
        self._pools: list = []
        self._full_hashes: OrderedDict[tuple[int, str], bytes] = OrderedDict()
        self._max_full_hashes = max(4096, self.max_tracked * 2)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.poll_errors = 0
        self.unresolved_hash_skips = 0
        self.priority_polls = 0
        self.background_polls = 0
        self.polls_completed = 0
        self.last_error: str | None = None

    def _mark_priority_locked(self, key: tuple[int, str]) -> None:
        self.priority_queue[key] = None
        self.priority_queue.move_to_end(key)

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
        if pool is None or pool in self._pools:
            return
        self._pools.append(pool)
        self._scan_pool_hashes(pool)
        hash_map = getattr(pool, "cached_block_hash_to_block", None)
        insert = getattr(hash_map, "insert", None)
        if hash_map is None or not callable(insert) or getattr(hash_map, "_kvcompass_hash_hooked", False):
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
        """Record GPU block descriptors in O(1) memory; never performs network/store I/O."""
        if not events:
            return
        with self.lock:
            for event in events:
                kind = event.get("type")
                if kind == "AllBlocksCleared":
                    medium = event.get("medium")
                    if medium in (None, "GPU"):
                        for key, entry in self.tracked.items():
                            entry["in_gpu"] = False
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
                            self._mark_priority_locked(key)
                    continue
                if kind != "BlockStored":
                    continue
                if (
                    event.get("lora_id") not in (None, 0)
                    or event.get("lora_name")
                    or any(event.get("extra_keys") or [])
                ):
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
                        self.tracked.move_to_end(key)
                        if entry.get("external_medium") is None:
                            self._mark_priority_locked(key)
                    else:
                        self.tracked[key] = {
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
                # Evict oldest non-external entry first; otherwise drop oldest tracked item.
                victim = next(
                    (k for k, v in self.tracked.items() if v["external_medium"] is None and not v["in_gpu"]),
                    next(iter(self.tracked)),
                )
                self.tracked.pop(victim, None)
                self.priority_queue.pop(victim, None)

    def _next_batch(self) -> list[tuple[tuple[int, str], dict]]:
        with self.lock:
            if not self.tracked:
                self.priority_queue.clear()
                return []
            batch: list[tuple[tuple[int, str], dict]] = []
            selected: set[tuple[int, str]] = set()

            # 1. Drain urgent queue first (newly HBM-evicted blocks & newly stored unconfirmed blocks).
            while self.priority_queue and len(batch) < self.batch_size:
                key, _ = self.priority_queue.popitem(last=False)
                entry = self.tracked.get(key)
                if entry is None:
                    continue
                self.tracked.move_to_end(key)
                selected.add(key)
                batch.append((key, dict(entry)))
                self.priority_polls += 1

            # 2. Prioritize non-GPU (HBM-evicted) blocks for fast DRAM<->SSD/eviction reconciliation.
            if len(batch) < self.batch_size:
                need = self.batch_size - len(batch)
                chosen: list[tuple[int, str]] = []
                for key, entry in self.tracked.items():
                    if key not in selected and not entry["in_gpu"]:
                        chosen.append(key)
                        if len(chosen) >= need:
                            break
                for key in chosen:
                    entry = self.tracked[key]
                    self.tracked.move_to_end(key)
                    selected.add(key)
                    batch.append((key, dict(entry)))
                    self.background_polls += 1

            # 3. Use remaining budget for GPU-resident blocks (lowest urgency while still in local HBM).
            if len(batch) < self.batch_size:
                need = self.batch_size - len(batch)
                chosen = []
                for key, entry in self.tracked.items():
                    if key not in selected and entry["in_gpu"]:
                        chosen.append(key)
                        if len(chosen) >= need:
                            break
                for key in chosen:
                    entry = self.tracked[key]
                    self.tracked.move_to_end(key)
                    selected.add(key)
                    batch.append((key, dict(entry)))
                    self.background_polls += 1

            return batch

    def poll_once(self) -> list[dict]:
        """Query MemCache metadata (for_load=False, no Rewarm) for one batch and ingest deltas."""
        if self.registry.error is not None:
            return []
        batch = self._next_batch()
        if not batch:
            return []
        by_group: dict[int, list[tuple[tuple[int, str], dict]]] = defaultdict(list)
        needs_rescan = any(entry.get("store_hash") is None for _, entry in batch)
        if needs_rescan and self._pools:
            for pool in self._pools:
                self._scan_pool_hashes(pool)
        with self.lock:
            for key, entry in batch:
                store_hash = entry.get("store_hash")
                if store_hash is None:
                    store_hash = self._resolve_store_hash_locked(entry["group"], key[1], entry["raw_hash"])
                    if store_hash is not None:
                        entry["store_hash"] = store_hash
                        live = self.tracked.get(key)
                        if live is not None:
                            live["store_hash"] = store_hash
                if store_hash is None:
                    self.unresolved_hash_skips += 1
                    live = self.tracked.get(key)
                    if live is not None and not live["in_gpu"] and live["external_medium"] is None:
                        self.tracked.pop(key, None)
                        self.priority_queue.pop(key, None)
                    continue
                by_group[entry["group"]].append((key, entry))

        flat_keys: list[str] = []
        spans: list[tuple[tuple[int, str], dict, int, int]] = []
        for group, items in by_group.items():
            store_hashes = [entry["store_hash"] for _, entry in items]
            keys_by_block = self.pool_scheduler._generate_store_query_keys(
                store_hashes, include_layers=False, kv_cache_group_id=group
            )
            if len(keys_by_block) != len(items):
                raise RuntimeError("MemCache query key count mismatch")
            for (key, entry), block_keys in zip(items, keys_by_block):
                start = len(flat_keys)
                flat_keys.extend(block_keys)
                spans.append((key, entry, start, len(flat_keys)))

        if not flat_keys:
            return []

        infos = self.store_scheduler.batch_get_key_info(flat_keys, for_load=False)
        if not infos:
            # Lazy store initialization may return [] before first worker init completes.
            return []
        if len(infos) != len(flat_keys):
            raise RuntimeError(
                f"MemCache batch_get_key_info length mismatch: expected={len(flat_keys)}, actual={len(infos)}"
            )

        events: list[dict] = []
        with self.lock:
            for key, snapshot_entry, start, end in spans:
                live = self.tracked.get(key)
                if live is None:
                    continue
                observed = classify_memcache_infos(infos[start:end], ssd_media_type=self.ssd_media_type)
                previous = live["external_medium"]
                if observed == previous:
                    if observed is None and not live["in_gpu"]:
                        live["miss_polls"] += 1
                        if live["miss_polls"] >= self.max_miss_polls:
                            self.tracked.pop(key, None)
                            self.priority_queue.pop(key, None)
                    else:
                        live["miss_polls"] = 0
                    continue

                if observed is not None:
                    events.append(
                        {
                            "type": "BlockStored",
                            "medium": observed,
                            "group_idx": snapshot_entry["group"],
                            "block_hashes": [snapshot_entry["raw_hash"]],
                            "parent_block_hash": snapshot_entry["parent"],
                            "token_ids": snapshot_entry["tokens"],
                            "block_size": len(snapshot_entry["tokens"]),
                        }
                    )
                if previous is not None:
                    events.append(
                        {
                            "type": "BlockRemoved",
                            "medium": previous,
                            "group_idx": snapshot_entry["group"],
                            "block_hashes": [snapshot_entry["raw_hash"]],
                        }
                    )
                live["external_medium"] = observed
                live["miss_polls"] = 0
                if observed is None and not live["in_gpu"]:
                    self.tracked.pop(key, None)
                    self.priority_queue.pop(key, None)

        self.polls_completed += 1
        if events:
            self.registry.ingest(events)
        return events

    def _run(self) -> None:
        while not self._stop.wait(self.poll_interval_s):
            try:
                self.poll_once()
            except Exception as exc:
                self.poll_errors += 1
                self.last_error = type(exc).__name__ + ": " + str(exc)
                if self.poll_errors <= 3 or self.poll_errors % 50 == 0:
                    logger.warning("KVCompass offload tier observer poll failed (%d): %s", self.poll_errors, exc)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="kvcompass-offload-tiers", daemon=True
        )
        self._thread.start()
        logger.info(
            "KVCompass offload tiers: started MemCache DRAM/SSD observer (poll=%.2fs, batch=%d, ssd_media_type=%d)",
            self.poll_interval_s,
            self.batch_size,
            self.ssd_media_type,
        )

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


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
    )
    for pool in pools or ():
        observer.attach_pool(pool)
    if start_thread:
        observer.start()
        atexit.register(observer.close)
    scheduler._kvcompass_offload_tier_observer = observer
    return observer
