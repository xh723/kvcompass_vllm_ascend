"""Rank-scoped OSCAR checkpoints. Each row verifies one complete, immutable payload."""

import math
import re
from dataclasses import dataclass

from .index import KEY_MASK


@dataclass(frozen=True)
class Checkpoint:
    expires: float
    ssd_runs: tuple[tuple[int, int], ...]

    def segments(self, depth, local=0):
        # A local prefix skips the corresponding FULL pages on restore. Terminal
        # GDN shards, if on SSD, are included in the final interval by the reader.
        ssd = sum(end - max(start, local) for start, end in self.ssd_runs if end > local)
        return local, depth - local - ssd, ssd


@dataclass(frozen=True)
class OscarSnapshot:
    revision: int
    scope: str
    shared: bool
    entries: dict[tuple[int, int], Checkpoint]
    deadlines: dict[int, float]

    @classmethod
    def parse(cls, payload, cfg, alignment):
        if not isinstance(payload, dict) or not cfg.engine_state_offload_tiers:
            raise ValueError("unexpected OSCAR snapshot")
        revision, scope, shared = (payload.get(k) for k in ("revision", "scope", "shared"))
        rows = payload.get("rows")
        if (
            type(revision) is not int
            or revision < 0
            or not isinstance(scope, str)
            or not re.fullmatch("[a-f0-9]{64}", scope)
            or type(shared) is not bool
            or payload.get("namespace") != cfg.namespace
            or not isinstance(rows, list)
            or len(rows) > min(cfg.max_nodes_per_rank, 4096)
        ):
            raise ValueError("invalid OSCAR checkpoint scope or capacity")
        entries = {}
        deadlines = {}
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) != 4:
                raise ValueError("invalid OSCAR checkpoint row")
            key, depth, runs, expires = row
            if (
                type(key) is not int
                or not 0 <= key <= KEY_MASK
                or type(depth) is not int
                or depth <= 0
                or depth % alignment
                or (key, depth) in entries
                or type(expires) not in (float, int)
                or not math.isfinite(expires)
                or expires < 0
                or not isinstance(runs, (list, tuple))
                or len(runs) > 128
                or (runs and not cfg.ssd_enabled)
            ):
                raise ValueError("invalid OSCAR checkpoint identity, lifetime or media")
            previous = 0
            spans = []
            for span in runs:
                if not isinstance(span, (list, tuple)) or len(span) != 2:
                    raise ValueError("invalid OSCAR SSD interval")
                start, end = span
                if type(start) is not int or type(end) is not int or not previous <= start < end <= depth:
                    raise ValueError("invalid or overlapping OSCAR SSD intervals")
                previous = end
                spans.append((start, end))
            entries[key, depth] = Checkpoint(expires, tuple(spans))
            deadlines[depth] = max(expires, deadlines.get(depth, 0))
        return cls(revision, scope, shared, entries, deadlines)


def visible_checkpoints(snapshots, key, depth, now, allow_shared):
    """Pick one whole observation per shared view; never union shards across manifests."""
    candidates = {}
    shared = {}
    for rank, snapshot in snapshots.items():
        item = snapshot.entries.get((key, depth))
        if item is None or item.expires <= now:
            continue
        if allow_shared and snapshot.shared:
            previous = shared.get(snapshot.scope)
            # Coarse clocks may tie two polls across a spill. At equal
            # deadlines prefer the costlier whole record, never a shard union.
            if previous is None or (item.expires, item.segments(depth)[2]) > (
                previous.expires,
                previous.segments(depth)[2],
            ):
                shared[snapshot.scope] = item
        else:
            candidates[rank] = item
    if shared:
        for rank, snapshot in snapshots.items():
            if snapshot.shared and snapshot.scope in shared:
                candidates[rank] = shared[snapshot.scope]
    return candidates
