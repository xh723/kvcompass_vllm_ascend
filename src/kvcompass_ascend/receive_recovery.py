"""Reconcile the host-side directory after AscendStore reports invalid receive blocks.

Only used on the scheduler thread, after vLLM itself disposes of the failed
request. No device access, cache eviction, fabricated admissions or retries.
"""

import logging

from .events import hash_id
from .offload_tier_observer import _int_hash_from_bytes, _unpack_block_hash_with_group

LOG = logging.getLogger(__name__)


def _short_key(group, raw):
    return group, hash_id(_int_hash_from_bytes(raw) if isinstance(raw, bytes) else raw)


def _live_keys(pools, invalid, previous):
    """Read the v0.30 BlockHashToBlockMap, including duplicates and partial aliases."""
    live, suspect, truncated = {}, {}, {}
    for pool in pools:
        cache = getattr(getattr(pool, "cached_block_hash_to_block", None), "_cache", None)
        if not isinstance(cache, dict):
            raise ValueError("native BlockHashToBlockMap unavailable")
        for packed, value in cache.items():
            pair = _unpack_block_hash_with_group(packed)
            if pair is None:
                raise ValueError("unsupported native block hash encoding")
            group, raw = pair
            blocks = value.values() if isinstance(value, dict) else (value,)
            if not blocks:
                raise ValueError("empty native block mapping")
            full = (group, hash_id(raw))
            short = _short_key(group, raw)
            live[full] = live[short] = short
            if truncated.setdefault(short, raw) != raw:
                raise ValueError("ambiguous native block hash after truncation")
            for block in blocks:
                bid = getattr(block, "block_id", None)
                if type(bid) is not int or bid < 0 or getattr(block, "is_null", False):
                    raise ValueError("invalid native cache mapping")
                if bid in invalid or bid in previous.get(short, (None, ()))[1]:
                    # A failed batch may name every block of a hybrid request,
                    # including still-cached local blocks and duplicate hashes.
                    suspect.setdefault(short, (packed, set()))[1].add(bid)
    return live, suspect


class ReceiveRecovery:
    """Fence one failed receive, then force a fresh, same-engine snapshot."""

    def __init__(self, registry, pools):
        self.registry, self.pools = registry, pools
        self.pending = False
        self.failures = self.rebuilds = self.revision = 0
        self.invalid_count = self.kept_gpu = 0
        self.quarantine = {}
        self.last_waiting = []

    def status(self):
        return dict(
            pending=self.pending,
            failures=self.failures,
            rebuilds=self.rebuilds,
            revision=self.revision,
            last_invalid_blocks=self.invalid_count,
            last_kept_gpu=self.kept_gpu,
            quarantined_keys=len(self.quarantine),
            last_waiting=self.last_waiting,
        )

    def begin(self):
        with self.registry.lock:
            self.pending = True
            self.failures += 1

    def note_waiting(self, scheduler, invalid_ids):
        """Diagnostic samples only. An affected span is not a prompt length."""
        rows = []
        try:
            invalid = set(invalid_ids)
            for rid, request in scheduler.requests.items():
                if getattr(getattr(request, "status", None), "name", None) != "WAITING_FOR_REMOTE_KVS":
                    continue
                groups = scheduler.kv_cache_manager.get_block_ids(rid)
                counts = [len(invalid.intersection(ids)) for ids in groups]
                if not any(counts):
                    continue
                rows.append(
                    dict(
                        prompt_tokens=int(request.num_prompt_tokens),
                        scheduled_tokens=int(request.num_computed_tokens),
                        reported_blocks_by_group=counts,
                    )
                )
                if len(rows) >= 8:
                    break
        except Exception:
            LOG.debug("Could not sample waiting receives", exc_info=True)
        with self.registry.lock:
            self.last_waiting = rows

    def abort(self, exc):
        with self.registry.lock:
            if self.registry.error is None:
                self.registry.fail(ValueError(f"invalid blocks during KV receive, rebuild refused: {exc}"))
            self.pending = False
        LOG.error("KVCOMPASS_RECEIVE_RECOVERY refused rank=%s error=%s", self.registry.rank, exc)

    def complete(self, invalid_ids):
        registry = self.registry
        try:
            invalid = set(invalid_ids)
            if not invalid or any(type(bid) is not int or bid < 0 for bid in invalid):
                raise ValueError("invalid physical block IDs")
            live, suspect = _live_keys(self.pools, invalid, self.quarantine)
            with registry.lock:
                # A second failure cannot clear evidence of a previous suspect
                # hash still visible in the native pool.
                self.quarantine = suspect
                registry.rebuild_after_receive(
                    {key for key, short in live.items() if short not in self.quarantine}
                )
                self.kept_gpu = sum("GPU" in node["media"] for node in registry.nodes.values())
                self.invalid_count = len(invalid)
                self.revision = registry.revision
                self.rebuilds += 1
                self.pending = False
        except Exception as exc:
            # Telemetry must never mask the scheduler's original result.
            self.abort(exc)
            return
        LOG.warning(
            "KVCOMPASS_RECEIVE_RECOVERY rebuilt rank=%d revision=%d invalid=%d "
            "retained=%d quarantined=%d waiting=%s",
            registry.rank,
            self.revision,
            self.invalid_count,
            self.kept_gpu,
            len(self.quarantine),
            self.last_waiting,
        )

    def _removed(self, key):
        # BlockRemoved is per *physical copy*. Another copy with the same
        # hash may have been removed while the suspect ID remains cached.
        if key not in self.quarantine:
            return
        packed, invalid = self.quarantine[key]
        for pool in self.pools:
            current = pool.cached_block_hash_to_block._cache.get(packed)
            if current is not None:
                blocks = current.values() if isinstance(current, dict) else (current,)
                if any(block.block_id in invalid for block in blocks):
                    return
        del self.quarantine[key]

    def descriptor_hashes(self):
        # A later child can name a still-cached, quarantined parent. Preserve
        # its token chain in snapshots, without any residency claim.
        for (_, short), (packed, _) in self.quarantine.items():
            yield short
            yield hash_id(bytes(packed[:-4]))

    def filter_events(self, events):
        """A cache reuse notification alone cannot restore a suspect hash."""
        clean = []
        for event in events:
            kind = event.get("type")
            group = event.get("group_idx")
            if kind == "BlockStored":
                if any(_short_key(group, raw) in self.quarantine for raw in event["block_hashes"]):
                    clean.extend(
                        fragment
                        for fragment in self.registry.fragments([event])
                        if _short_key(group, fragment["block_hashes"][0]) not in self.quarantine
                    )
                    continue
            elif event.get("medium") in (None, "GPU"):
                if kind == "AllBlocksCleared":
                    self.quarantine.clear()
                elif kind == "BlockRemoved":
                    for raw in event["block_hashes"]:
                        self._removed(_short_key(group, raw))
            clean.append(event)
        return clean
