"""Bounded request-locality hints for learning hybrid junctions; never cache advertisements."""

import math
from collections import OrderedDict


class PrefixLearning:
    def __init__(self, workers, alignment, *, capacity=256, ttl_s=120.0, min_blocks=4):
        if workers < 2 or alignment <= 0 or capacity <= 0 or ttl_s <= 0 or min_blocks <= 0:
            raise ValueError("invalid prefix learning bounds")
        self.workers, self.alignment = workers, alignment
        self.capacity, self.ttl_s, self.min_tokens = capacity, ttl_s, alignment * min_blocks
        self.entries = OrderedDict()

    def expire(self, now):
        for rid, entry in list(self.entries.items()):
            if now - entry["updated"] >= self.ttl_s:
                self.entries.pop(rid)

    def note(self, rid, rank, value, now):
        self.expire(now)
        if not value or not value.get("available"):
            return
        if value.get("alignment") != self.alignment or not 0 <= rank < self.workers:
            raise ValueError("prefix hint geometry/rank mismatch")
        self.entries.pop(rid, None)
        self.entries[rid] = dict(
            rank=rank,
            ready=False,
            updated=now,
            prefixes={tuple(p) for p in value["prefixes"] if p[0] >= self.min_tokens},
        )
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)

    def first_token(self, rid, now):
        self.expire(now)
        if rid in self.entries:
            self.entries[rid].update(ready=True, updated=now)

    def remove(self, rid):
        self.entries.pop(rid, None)

    def recommend(self, value, native, now):
        self.expire(now)
        result = dict(
            reason="no_ready_shared_peer",
            candidate_rank=None,
            shared_tokens_hint=0,
            cache_claim_tokens=0,
            actual_cache_evidence=False,
        )
        if not native:
            return {**result, "reason": "native_preview_unavailable"}
        required = ("scores", "waiting", "inflight", "kv_usage")
        if any(len(native.get(k, [])) != self.workers for k in required):
            raise ValueError("native preview shape mismatch")
        if any(not math.isfinite(v) or v < 0 for k in required for v in native[k]):
            raise ValueError("invalid native pressure")
        if not value or not value.get("available"):
            return {**result, "reason": "prefix_unavailable"}
        if value.get("alignment") != self.alignment:
            raise ValueError("prefix hint geometry mismatch")
        current = {tuple(p) for p in value["prefixes"] if p[0] >= self.min_tokens}
        peers = []
        for rid, entry in self.entries.items():
            if entry["ready"]:
                depth = max((p[0] for p in current & entry["prefixes"]), default=0)
                if depth:
                    peers.append((depth, entry["rank"], rid))
        if not peers:
            return result
        n = native["rank"]
        if type(n) is not int or not 0 <= n < self.workers:
            raise ValueError("invalid native rank")
        safe = [
            (depth, rank, rid)
            for depth, rank, rid in peers
            if all(native[key][rank] <= native[key][n] for key in required)
        ]
        if not safe:
            return {**result, "reason": "native_pressure_preferred"}
        depth, rank, rid = max(safe, key=lambda p: (p[0], p[1] == n, -p[1]))
        return dict(
            result,
            reason="native_already_colocated" if rank == n else "eligible",
            candidate_rank=rank,
            source_request_id=rid,
            shared_tokens_hint=depth,
        )
