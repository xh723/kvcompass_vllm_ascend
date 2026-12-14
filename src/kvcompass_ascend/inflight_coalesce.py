"""Bounded in-flight prefix coalescing for cold and shared-tier (DRAM/SSD) bursts.

Coalesces concurrent identical-prefix requests onto the DP rank that is already
prefilling or loading that prefix from shared DRAM/SSD before EngineState publishes
its HBM blocks. This placement hint cannot guarantee single-flight reads or
prefills. Never claims cache residency or mutates authoritative HBM belief.
"""

import hashlib
import math
from array import array
from collections import Counter, OrderedDict

from .index import token_bytes

DEFAULT_MIN_BLOCKS = 4
DEFAULT_MAX_SKEW = 2
DEFAULT_TTL_S = 30.0
DEFAULT_COMPLETED_GRACE_S = 2.0
DEFAULT_MAX_ENTRIES = 2048
DEFAULT_MAX_KV_PRESSURE = 0.7
DEFAULT_PREFILL_TOLERANCE = 1.5


def resolve_coalesce_block_size(cfg, explicit_block: int = 0) -> int:
    """Derive prefix alignment block size without hardcoding any model geometry."""
    if type(explicit_block) is int and explicit_block > 0:
        return explicit_block
    contract = getattr(cfg, "engine_contract", None)
    if isinstance(contract, dict):
        geometry = contract.get("geometry") or {}
        for field in ("hit_alignment_tokens", "hash_block_size", "scheduler_block_size"):
            val = geometry.get(field)
            if type(val) is int and val > 0:
                return val
        groups = contract.get("groups") or []
        sizes = [
            g["block_size"]
            for g in groups
            if isinstance(g, dict) and type(g.get("block_size")) is int and g["block_size"] > 0
        ]
        if sizes:
            return math.lcm(*sizes)
    cuts = getattr(cfg, "cuts", None) or []
    if cuts:
        return int(min(cuts))
    return 256


def _checkpoint_depths(
    usable_tokens: int, block_size: int, min_blocks: int, max_checkpoints: int
) -> list[int]:
    min_depth = block_size * min_blocks
    if usable_tokens < min_depth:
        return []
    end_depth = (usable_tokens // block_size) * block_size
    depths = {min_depth, end_depth}
    step = min_depth
    while step < end_depth:
        depths.add(step)
        mid = ((step * 3) // 2 // block_size) * block_size
        if min_depth < mid < end_depth:
            depths.add(mid)
        step *= 2
    ordered = sorted(depths)
    if len(ordered) > max_checkpoints:
        # Always retain end_depth and a logarithmic spread up to max_checkpoints.
        keep = ordered[-(max_checkpoints - 1) :]
        ordered = sorted({min_depth, *keep, end_depth})
    return ordered


def _slice_bytes(tokens: list[int], start: int, end: int) -> bytes:
    sub = tokens[start:end]
    try:
        return array("I", sub).tobytes()
    except (OverflowError, TypeError, ValueError):
        return token_bytes(sub)


def prefix_checkpoints(
    tokens: list[int],
    namespace: str,
    block_size: int,
    *,
    min_blocks: int = DEFAULT_MIN_BLOCKS,
    max_checkpoints: int = 16,
) -> list[tuple[int, bytes]]:
    """Compute bounded block-aligned prefix digests in one pass, ordered deepest-first."""
    if not tokens or block_size <= 0 or min_blocks <= 0:
        return []
    depths = _checkpoint_depths(len(tokens) - 1, block_size, min_blocks, max_checkpoints)
    if not depths:
        return []
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(namespace.encode("utf-8"))
    hasher.update(b"\x00")
    out: list[tuple[int, bytes]] = []
    prev = 0
    for depth in depths:
        hasher.update(_slice_bytes(tokens, prev, depth))
        out.append((depth, hasher.copy().digest()))
        prev = depth
    out.reverse()
    return out


class InFlightPrefixCoalescer:
    """Track in-flight and recently-finished prefixes to coalesce concurrent bursts."""

    def __init__(
        self,
        workers: int,
        block_size: int,
        *,
        min_blocks: int = DEFAULT_MIN_BLOCKS,
        max_skew: int = DEFAULT_MAX_SKEW,
        ttl_s: float = DEFAULT_TTL_S,
        completed_grace_s: float = DEFAULT_COMPLETED_GRACE_S,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_kv_pressure: float = DEFAULT_MAX_KV_PRESSURE,
        prefill_tolerance: float = DEFAULT_PREFILL_TOLERANCE,
    ):
        if workers < 2 or block_size <= 0 or min_blocks <= 0:
            raise ValueError("invalid in-flight coalescer geometry")
        if type(max_skew) is not int or max_skew < 0:
            raise ValueError("max_skew must be a nonnegative integer")
        if ttl_s <= 0 or completed_grace_s < 0 or max_entries <= 0:
            raise ValueError("invalid in-flight coalescer bounds")
        if not math.isfinite(prefill_tolerance) or prefill_tolerance <= 0:
            raise ValueError("prefill_tolerance must be positive and finite")
        self.workers = workers
        self.block_size = block_size
        self.min_blocks = min_blocks
        self.max_skew = max_skew
        self.ttl_s = float(ttl_s)
        self.completed_grace_s = float(completed_grace_s)
        self.max_entries = int(max_entries)
        self.max_kv_pressure = float(max_kv_pressure)
        self.prefill_tolerance = float(prefill_tolerance)
        self.requests: OrderedDict[str, dict] = OrderedDict()
        self.prefix_index: dict[bytes, OrderedDict[str, tuple[int, int]]] = {}
        self.counters: Counter[str] = Counter()

    def _remove_request(self, rid: str) -> None:
        entry = self.requests.pop(rid, None)
        if entry is None:
            return
        for _, digest in entry["checkpoints"]:
            bucket = self.prefix_index.get(digest)
            if bucket is not None:
                bucket.pop(rid, None)
                if not bucket:
                    del self.prefix_index[digest]

    def expire(self, now: float) -> None:
        expired = []
        for rid, entry in self.requests.items():
            limit = self.ttl_s if entry["inflight"] else self.completed_grace_s
            if now - entry["updated"] >= limit:
                expired.append(rid)
        for rid in expired:
            self._remove_request(rid)

    def on_dispatch(self, rid: str, rank: int, checkpoints: list[tuple[int, bytes]], now: float) -> None:
        if not checkpoints or not 0 <= rank < self.workers:
            return
        self.expire(now)
        self._remove_request(rid)
        self.requests[rid] = {
            "rank": rank,
            "checkpoints": checkpoints,
            "inflight": True,
            "updated": now,
        }
        for depth, digest in checkpoints:
            bucket = self.prefix_index.setdefault(digest, OrderedDict())
            bucket[rid] = (rank, depth)
            bucket.move_to_end(rid)
        while len(self.requests) > self.max_entries:
            oldest = next(iter(self.requests))
            self._remove_request(oldest)

    def on_finish(self, rid: str, now: float) -> None:
        entry = self.requests.get(rid)
        if entry is None:
            return
        if self.completed_grace_s <= 0:
            self._remove_request(rid)
            return
        entry["inflight"] = False
        entry["updated"] = now

    def on_remove(self, rid: str) -> None:
        self._remove_request(rid)

    def recommend(
        self,
        checkpoints: list[tuple[int, bytes]],
        native_view: dict | None,
        *,
        unhealthy_ranks: set[int] | tuple[int, ...] = (),
        prefill_work_ms: list[float] | None = None,
        avoided_cost_fn=None,
        local_target_fn=None,
        final_check=None,
        priority_costs=None,
        allowed_peers=None,
        now: float,
    ) -> dict:
        self.expire(now)
        result = {
            "reason": "no_inflight_peer",
            "candidate_rank": None,
            "source_request_id": None,
            "matched_depth": 0,
            "inflight_peer": False,
        }
        if not checkpoints:
            result["reason"] = "prompt_too_short"
            self.counters["prompt_too_short"] += 1
            return result
        if native_view is None:
            result["reason"] = "native_preview_unavailable"
            self.counters["native_preview_unavailable"] += 1
            return result
        required = ("scores", "waiting", "inflight", "kv_usage")
        if any(len(native_view.get(k, [])) != self.workers for k in required):
            result["reason"] = "native_preview_invalid"
            self.counters["native_preview_invalid"] += 1
            return result
        native_rank = native_view.get("rank")
        if type(native_rank) is not int or not 0 <= native_rank < self.workers:
            result["reason"] = "native_preview_invalid"
            self.counters["native_preview_invalid"] += 1
            return result

        unhealthy = set(unhealthy_ranks)
        # Checkpoints are ordered deepest-first; collect all peers at the deepest matched depth.
        matched_peers: list[tuple[int, int, str, bool]] = []
        best_depth = 0
        for depth, digest in checkpoints:
            if depth < best_depth:
                break
            bucket = self.prefix_index.get(digest)
            if not bucket:
                continue
            for rid, (rank, entry_depth) in bucket.items():
                entry = self.requests.get(rid)
                if (
                    entry is None
                    or rank in unhealthy
                    or (allowed_peers is not None and rank not in allowed_peers)
                ):
                    continue
                if entry_depth > best_depth:
                    best_depth = entry_depth
                    matched_peers = [(entry_depth, rank, rid, entry["inflight"])]
                elif entry_depth == best_depth:
                    matched_peers.append((entry_depth, rank, rid, entry["inflight"]))

        if not matched_peers:
            self.counters["no_inflight_peer"] += 1
            return result

        # A shared text digest is not a local KV claim. Some hybrid
        # coordinators additionally require a matching successor block.
        target = local_target_fn(best_depth) if local_target_fn is not None else best_depth
        if target <= 0:
            self.counters["no_local_target"] += 1
            return dict(result, reason="no_local_target", matched_depth=best_depth, local_target_depth=0)

        # If native_rank itself already holds a peer at best_depth, keep native (zero override needed).
        for depth, rank, rid, is_inflight in matched_peers:
            if rank == native_rank:
                self.counters["already_colocated"] += 1
                return {
                    "reason": "already_colocated",
                    "candidate_rank": rank,
                    "source_request_id": rid,
                    "matched_depth": depth,
                    "local_target_depth": target,
                    "inflight_peer": is_inflight,
                }

        # Filter peers by KV pressure, inflight skew and extra prefill work relative to native.
        native_inflight = native_view["inflight"][native_rank]
        use_prefill_guard = (
            prefill_work_ms is not None and len(prefill_work_ms) == self.workers and callable(avoided_cost_fn)
        )
        native_prefill = float(prefill_work_ms[native_rank]) if use_prefill_guard else 0.0
        safe: list[tuple[int, int, str, bool, float | None, float | None]] = []
        pressure_rejected = False
        skew_rejected = False
        prefill_rejected = False
        for depth, rank, rid, is_inflight in matched_peers:
            if native_view["waiting"][rank] > 0 and native_view["kv_usage"][rank] > self.max_kv_pressure:
                pressure_rejected = True
                continue
            if native_view["inflight"][rank] - native_inflight > self.max_skew:
                skew_rejected = True
                continue
            extra_prefill: float | None = None
            avoided_cost: float | None = None
            if use_prefill_guard:
                extra_prefill = max(0.0, float(prefill_work_ms[rank]) - native_prefill)
                avoided_cost = float(avoided_cost_fn(target))
                if extra_prefill > 0.0 and extra_prefill > avoided_cost * self.prefill_tolerance:
                    prefill_rejected = True
                    continue
            safe.append((depth, rank, rid, is_inflight, extra_prefill, avoided_cost))

        if not safe:
            if prefill_rejected and not pressure_rejected and not skew_rejected:
                reason = "prefill_queue_rejected"
            elif pressure_rejected and not skew_rejected and not prefill_rejected:
                reason = "kv_pressure_rejected"
            else:
                reason = "skew_or_pressure_rejected"
            self.counters[reason] += 1
            return {
                **result,
                "reason": reason,
                "matched_depth": best_depth,
                "local_target_depth": target,
            }

        # Compare each distinct peer before choosing. A veto on one holder
        # need not discard a second holder at the same prefix depth.
        checks = {
            r: final_check(r) if final_check is not None else (None, None) for r in {p[1] for p in safe}
        }
        depth, rank, rid, is_inflight, extra_prefill, avoided_cost = min(
            safe,
            key=lambda p: (
                checks[p[1]][0] is not None,
                priority_costs[p[1]] if priority_costs is not None else 0.0,
                -(checks[p[1]][1] or 0.0),
                p[4] if p[4] is not None else 0.0,
                native_view["inflight"][p[1]],
                native_view["scores"][p[1]],
                not p[3],
                p[1],
            ),
        )
        self.counters["eligible"] += 1
        out = {
            "reason": "eligible",
            "candidate_rank": rank,
            "source_request_id": rid,
            "matched_depth": depth,
            "local_target_depth": target,
            "inflight_peer": is_inflight,
        }
        if use_prefill_guard:
            out["extra_prefill_ms"] = extra_prefill
            out["estimated_avoided_cost_ms"] = avoided_cost
        if final_check is not None:
            out["final_gate"], out["unpriced_net_saving_ms"] = checks[rank]
        return out

    def snapshot(self) -> dict:
        inflight_count = sum(1 for e in self.requests.values() if e["inflight"])
        return {
            "enabled": True,
            "block_size": self.block_size,
            "min_blocks": self.min_blocks,
            "max_skew": self.max_skew,
            "prefill_tolerance": self.prefill_tolerance,
            "ttl_s": self.ttl_s,
            "completed_grace_s": self.completed_grace_s,
            "tracked_requests": len(self.requests),
            "inflight_requests": inflight_count,
            "grace_requests": len(self.requests) - inflight_count,
            "indexed_prefixes": len(self.prefix_index),
            "counters": dict(self.counters),
        }
