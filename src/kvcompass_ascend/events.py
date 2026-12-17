"""Adapt real block events to complete, group-aware prefix evidence.

No request completion is treated as a cache admission. Removed attention ancestors
invalidate descendants; a Mamba checkpoint needs only its endpoint state, plus
the independently validated full-attention groups at that exact prefix length.
"""

import asyncio
import logging
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import msgpack
import zmq
import zmq.asyncio
from zmq.utils.monitor import recv_monitor_message

from .index import DRAM, HBM, NONE, SSD, digest_key, new_digest, token_bytes
from .oscar_evidence import OscarSnapshot, visible_checkpoints

LOG = logging.getLogger(__name__)
END_SEQ = b"\xff" * 8


def verifier_groups(contract):
    geometry = contract.get("geometry", {})
    groups = geometry.get("eagle_full_groups")
    if not groups:
        return ()
    return tuple(
        (g["group_idx"], min(geometry["hit_alignment_tokens"], g["block_size"]))
        for g in contract["groups"]
        if g["group_idx"] in groups
    )


def coalesce_local_target(depth, contract):
    """Largest aligned local target supported by this digest, before residency checks."""
    contract = contract or {}
    alignment = contract.get("geometry", {}).get("hit_alignment_tokens", 1)
    margin = max((m for _, m in verifier_groups(contract)), default=0)
    return max(0, depth - margin) // alignment * alignment


def hash_id(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return "b:" + value.hex()
    if type(value) is int:
        return "i:" + str(value)
    raise ValueError("unsupported external block hash")


def plain_text_store(event):
    """Decide on the original range, before any per-block fragmentation."""
    return (
        event.get("lora_id") in (None, 0)
        and not event.get("lora_name")
        and not any(event.get("extra_keys") or ())
    )


@dataclass
class Node:
    parent: str | None
    tokens: tuple[int, ...]
    media: set[str] = field(default_factory=set)
    effective_tier: int = NONE
    dram_chain: bool = False
    ssd_chain: bool = False


@dataclass
class _TierPath:
    local: int = 0
    through: dict[int, int] = field(default_factory=dict)
    ssd_tokens: int = 0
    ssd_runs: list[tuple[int, int]] = field(default_factory=list)

    def extend(self, cut, blocks, full, group_count):
        """Only full groups require continuity. Sparse states apply at this cut alone."""
        terminal_size = cut - self.local
        ssd_start = cut
        for group in full:
            block = blocks.get(group)
            if not block:
                continue
            tier, size = block
            if cut - size != self.through.get(group, self.local):
                continue
            self.through[group] = cut
            terminal_size = min(terminal_size, size)
            if tier == SSD:
                ssd_start = min(ssd_start, cut - size)
        if ssd_start < cut:
            # Unequal full-group block sizes may overlap. Union SSD ranges
            # once in endpoint order, without allocating a bit per token.
            while self.ssd_runs and self.ssd_runs[-1][1] >= ssd_start:
                start, end = self.ssd_runs.pop()
                self.ssd_tokens -= end - start
                ssd_start = min(start, ssd_start)
            self.ssd_runs.append((ssd_start, cut))
            self.ssd_tokens += cut - ssd_start
        if len(blocks) != group_count or any(self.through.get(g) != cut for g in full):
            return (0, 0, 0)
        ssd = self.ssd_tokens
        if ssd_start == cut and group_count > len(full) and any(tier == SSD for tier, _ in blocks.values()):
            # A sparse checkpoint descriptor can encode a whole prefix.
            # Charge only the terminal block, and only at this endpoint.
            ssd += terminal_size
        return (self.local, cut - self.local - ssd, ssd)


class RankEvidence:
    def __init__(self):
        self.nodes: dict[tuple[int, str], Node] = {}
        # SHA state and depth identify content, even after its tensor was evicted.
        self.content: dict[str, tuple[Any, int]] = {}
        self.children: dict[str, set[tuple[int, str]]] = defaultdict(set)
        self.evidence: dict[tuple[int, int], dict[str, int]] = defaultdict(dict)
        self.dram_evidence: dict[tuple[int, int], set[str]] = defaultdict(set)
        self.ssd_evidence: dict[tuple[int, int], set[str]] = defaultdict(set)
        self.published: dict[int, int] = {}
        self.dram_published: set[int] = set()
        self.ssd_published: set[int] = set()
        # Direct external blocks, including suffixes with no external ancestor.
        # Keep these with the rank so replacing a snapshot drops all old edges.
        self.external_blocks: dict[int, dict[tuple[int, str], tuple[int, int, int]]] = {}
        self.external_depths: Counter[int] = Counter()
        self.oscar: OscarSnapshot | None = None
        self.key_depths: dict[int, int] = {}
        self.last_sync = 0.0
        self.reset_at = time.monotonic()
        self.unknown_groups: set[int] = set()
        self.recovering = False
        self.recovery_generation = 0
        self.layout_verified = False
        self.engine_epoch = None
        self.coverage = "legacy-event-suffix"
        self.error = None
        self.removals_since_compaction = 0
        self.compacted = False
        self.unresolved_after_compaction: set[str] = set()

    @property
    def oscar_revision(self) -> int:
        return -1 if self.oscar is None else self.oscar.revision


class Discovery:
    def __init__(self, cfg, index, *, on_invalidate=None, require_layout=False):
        self.cfg = cfg
        self.index = index
        self.ranks = [RankEvidence() for _ in range(cfg.workers)]
        self.counters = Counter()
        self.observed_groups: dict[int, dict] = {}
        self.depth_holders: Counter[int] = Counter()
        self.shared_dram_holders: dict[int, set[int]] = defaultdict(set)
        self.shared_ssd_holders: dict[int, set[int]] = defaultdict(set)
        self.on_invalidate = on_invalidate
        self.require_layout = require_layout
        self.invalidations = [Counter() for _ in range(cfg.workers)]
        self.last_invalidations = [None] * cfg.workers
        self.event_hash_observations = [defaultdict(Counter) for _ in range(cfg.workers)]
        self.segmented = cfg.ssd_enabled or cfg.cpu_scope == "shared" or cfg.engine_state_offload

    def clear_rank(self, rank: int, reason: str = "clear") -> None:
        state = self.ranks[rank]
        detail = {
            "rank": rank,
            "reason": reason,
            "time": time.time(),
            "forgotten_prefixes": len(state.published),
            "forgotten_nodes": len(state.nodes),
            "last_sync_age_s": max(0, time.monotonic() - state.last_sync) if state.last_sync else None,
        }
        for key in state.published:
            self.index.set(key, rank, NONE)
            self._remove_depth(state.key_depths[key])
        for key in state.dram_published:
            holders = self.shared_dram_holders.get(key)
            if holders is not None:
                holders.discard(rank)
                if not holders:
                    del self.shared_dram_holders[key]
        for key in state.ssd_published:
            holders = self.shared_ssd_holders.get(key)
            if holders is not None:
                holders.discard(rank)
                if not holders:
                    del self.shared_ssd_holders[key]
        self.ranks[rank] = RankEvidence()
        self.ranks[rank].recovery_generation = state.recovery_generation + 1
        self.ranks[rank].recovering = True
        self.counters[reason] += 1
        self.invalidations[rank][reason] += 1
        self.last_invalidations[rank] = detail
        if self.on_invalidate is not None:
            self.on_invalidate(detail)

    def heartbeat(self, rank: int) -> None:
        self.ranks[rank].last_sync = time.monotonic()
        self.ranks[rank].recovering = False

    def set_oscar_snapshot(self, rank: int, payload: dict) -> None:
        """Replace one endpoint directory atomically, independently of HBM descriptors."""
        if type(rank) is not int or not 0 <= rank < self.cfg.workers:
            raise ValueError("OSCAR rank outside configured pool")
        state = self.ranks[rank]
        contract = getattr(state, "contract", None) or self.cfg.engine_contract or {}
        alignment = contract.get("geometry", {}).get("hit_alignment_tokens", 1)
        snapshot = OscarSnapshot.parse(payload, self.cfg, alignment)
        if snapshot.revision <= state.oscar_revision and snapshot != state.oscar:
            raise ValueError("stale or conflicting OSCAR snapshot")
        state.oscar = snapshot

    def _remove_depth(self, depth: int) -> None:
        self.depth_holders[depth] -= 1
        if self.depth_holders[depth] <= 0:
            del self.depth_holders[depth]

    def layout_contract(self):
        return self.cfg.engine_contract or next(
            (state.contract for state in self.ranks if getattr(state, "contract", None)), {}
        )

    def _verifier(self):
        return verifier_groups(self.layout_contract())

    def query_cuts(self, prompt_len: int) -> list[int]:
        cuts = self.cfg.cuts if self.cfg.cut_mode == "fixed" else self.depth_holders
        if self.segmented:
            # The intermediate boundaries are needed for continuity, even
            # where no Mamba checkpoint or configured candidate exists.
            limit = prompt_len
            if self.cfg.cut_mode == "fixed":
                last = max((c for c in self.cfg.cuts if c < prompt_len), default=0)
                if not last:
                    return []
                limit = last + 1
            depths = set(self.depth_holders)
            for r, state in enumerate(self.ranks):
                depths.update(state.external_depths)
                if state.oscar is not None and self.fresh(r):
                    now = time.monotonic()
                    depths.update(d for d, deadline in state.oscar.deadlines.items() if deadline > now)
            candidates = {c for c in depths if c < limit}
            # The verifier needs the next full-attention hash, even when the
            # successor itself has no matching sparse checkpoint.
            for margin in {m for _, m in self._verifier()}:
                candidates.update(c + margin for c in depths if c < limit and c + margin < prompt_len)
            return sorted(candidates)
        return sorted(c for c in cuts if c < prompt_len)

    def _record_external(self, state, ident, node, key, depth):
        blocks = state.external_blocks.get(key)
        cpu = "CPU" in node.media
        ssd = "SSD" in node.media
        if cpu or ssd:
            if blocks is None:
                blocks = state.external_blocks[key] = {}
                state.external_depths[depth] += 1
            shared = NONE
            if cpu and self.cfg.cpu_scope == "shared":
                shared = DRAM
            elif ssd and self.cfg.ssd_scope == "shared":
                shared = SSD
            blocks[ident] = (len(node.tokens), DRAM if cpu else SSD, shared)
        elif blocks is not None:
            blocks.pop(ident, None)
            if not blocks:
                del state.external_blocks[key]
                state.external_depths[depth] -= 1
                if not state.external_depths[depth]:
                    del state.external_depths[depth]

    def tier_segments(
        self, keys: dict[int, int], *, shared_cuts=None
    ) -> dict[int, list[tuple[int, int, int]]]:
        """Resolve each candidate to (HBM, DRAM, SSD) token counts per rank.

        AscendStore receives one complete local prefix length, then queries
        only the store. A local-only block beyond that length cannot fill a
        gap. Scan the ordered prefix_keys once, never walk ancestor chains.
        """
        if not keys or not getattr(self.index, "healthy", True):
            return {}
        fresh = [r for r in range(self.cfg.workers) if self.fresh(r)]
        groups = self.cfg.group_modes
        full = [g for g, mode in groups.items() if mode == "full"]
        fixed = set(self.cfg.cuts) if self.cfg.cut_mode == "fixed" else None
        paths = [_TierPath() for _ in self.ranks]
        external = _TierPath() if shared_cuts is not None else None
        verifier = self._verifier()
        snapshots = {r: self.ranks[r].oscar for r in fresh if self.ranks[r].oscar is not None}
        # The conditional-reload fallback has no rank dimension. A private or
        # mismatched view must never contribute a shared floor to a local hit.
        common_view = (
            snapshots
            and shared_cuts is not None
            and self.cfg.shared_offload
            and len(snapshots) == len(fresh)
            and all(s.shared for s in snapshots.values())
            and len({s.scope for s in snapshots.values()}) == 1
        )
        now = time.monotonic() if snapshots else None
        result = {}
        for cut, key in keys.items():
            packed = self.index.lookup(key)
            shared = {}
            private = {}
            for r in fresh:
                blocks = self.ranks[r].external_blocks.get(key)
                if blocks:
                    for (group, _), (size, tier, common) in blocks.items():
                        if common:
                            shared[group] = min(shared.get(group, (SSD, size)), (common, size))
                        if tier != common:
                            local = private.setdefault(r, {})
                            local[group] = min(local.get(group, (SSD, size)), (tier, size))
            # Never infer a shared fallback from another rank's quote. That
            # quote may itself rely on HBM or a rank-private external block.
            # Keep a separate chain rooted at zero across all intermediate cuts.
            if external is not None and shared:
                whole = external.extend(cut, shared, full, len(groups))
                if (whole[1] or whole[2]) and (fixed is None or cut in fixed):
                    shared_cuts[cut] = whole
            checkpoints = None
            # OSCAR terminal_position also subtracts the EAGLE lookahead from
            # the external search limit. No resident successor page is needed.
            if snapshots and (fixed is None or cut in fixed) and all(cut + m in keys for _, m in verifier):
                checkpoints = visible_checkpoints(snapshots, key, cut, now, self.cfg.shared_offload)
                if checkpoints and common_view:
                    shared_cuts[cut] = next(iter(checkpoints.values())).segments(cut)
            row = [(0, 0, 0)] * self.cfg.workers
            for r in fresh:
                # Never start a shared suffix on a native-index false hit.
                state = self.ranks[r]
                if (
                    ((packed >> (2 * r)) & 3) == HBM
                    and state.published.get(key) == HBM
                    and (
                        not verifier
                        or all(
                            HBM in state.evidence.get((g, keys.get(cut + margin)), {}).values()
                            for g, margin in verifier
                        )
                    )
                ):
                    paths[r] = _TierPath(local=cut)
                    row[r] = (cut, 0, 0)
                elif checkpoints and r in checkpoints:
                    row[r] = checkpoints[r].segments(cut, paths[r].local)
                # A rejected local hit can still have a valid independent external copy.
                elif shared or r in private:
                    blocks = shared
                    if r in private:
                        blocks = shared.copy()
                        for g, block in private[r].items():
                            blocks[g] = min(blocks.get(g, block), block)
                    row[r] = paths[r].extend(cut, blocks, full, len(groups))
            if fixed is None or cut in fixed:
                result[cut] = row
        return result

    def fresh(self, rank: int) -> bool:
        state = self.ranks[rank]
        return (
            not state.recovering
            and not state.unknown_groups
            and (not self.require_layout or (state.layout_verified and state.coverage == "complete"))
            and time.monotonic() - state.last_sync <= self.cfg.event_ttl_s
        )

    def has_shared_dram(self, key: int) -> bool:
        holders = self.shared_dram_holders.get(key)
        return bool(holders) and any(self.fresh(r) for r in holders)

    def has_shared_ssd(self, key: int) -> bool:
        holders = self.shared_ssd_holders.get(key)
        return bool(holders) and any(self.fresh(r) for r in holders)

    def _medium_enabled(self, medium) -> bool:
        return (
            medium == "GPU"
            or (medium == "CPU" and self.cfg.cpu_enabled)
            or (medium == "SSD" and self.cfg.ssd_enabled)
        )

    def expire(self) -> None:
        now = time.monotonic()
        for rank, state in enumerate(self.ranks):
            # Ordered events/replay END verify that the stream has no unobserved
            # removals. Age alone is not evidence of tensor eviction. Reclaim an
            # inactive view, while capacity, disconnect and gap invalidations
            # continue to bound memory and fail closed independently.
            if now - max(state.reset_at, state.last_sync) > self.cfg.metadata_ttl_s:
                self.clear_rank(rank, "metadata_ttl_clear")

    def apply(self, rank: int, event: dict) -> None:
        if not 0 <= rank < self.cfg.workers:
            raise ValueError("DP rank outside configured pool")
        kind = event.get("type")
        self.counters[str(kind)] += 1
        if kind == "AllBlocksCleared":
            medium = event.get("medium")
            if medium is None:
                self.clear_rank(rank)
                return
            if not self._medium_enabled(medium):
                self.counters["unsupported_medium"] += 1
                return
            state = self.ranks[rank]
            changed = []
            for ident, node in state.nodes.items():
                if medium in node.media:
                    node.media.remove(medium)
                    changed.append(ident)
                    if not node.media:
                        state.removals_since_compaction += 1
            if changed:
                self._propagate(rank, changed)
            if self.require_layout and state.removals_since_compaction:
                self._compact(rank)
            return
        if kind not in ("BlockStored", "BlockRemoved"):
            raise ValueError(f"unsupported event {kind!r}")
        # The publisher can merge connector events into this batch. Their group metadata
        # need not follow the local HBM schema.
        medium = event.get("medium")
        if not self._medium_enabled(medium) or event.get("locality") == "REMOTE" or event.get("ownership"):
            self.counters["unsupported_medium"] += 1
            return
        group = event.get("group_idx")
        if type(group) is not int:
            raise ValueError("event lacks group_idx; do not merge hybrid cache groups")
        if kind == "BlockStored":
            self.observed_groups[group] = {
                "kind": event.get("kv_cache_spec_kind"),
                "block_size": event.get("block_size"),
                "medium": medium,
                "locality": event.get("locality"),
            }
        state = self.ranks[rank]
        if group not in self.cfg.group_modes:
            state.unknown_groups.add(group)
            self.counters["unknown_group"] += 1
            return
        if kind == "BlockRemoved":
            self.event_hash_observations[rank][group]["removed_hashes"] += len(event["block_hashes"])
            for raw_hash in event["block_hashes"]:
                ident = (group, hash_id(raw_hash))
                node = state.nodes.get(ident)
                if node is not None and medium in node.media:
                    node.media.remove(medium)
                    self._propagate(rank, [ident])
                    if not node.media:
                        state.removals_since_compaction += 1
            if self.require_layout and state.removals_since_compaction >= max(256, len(state.nodes) // 4):
                self._compact(rank)
            return
        # This implementation intentionally indexes only unsalted, plain text base-model KV.
        if not plain_text_store(event):
            self.counters["non_text_namespace"] += 1
            return
        hashes = event["block_hashes"]
        tokens = event["token_ids"]
        size = event["block_size"]
        if type(size) is not int or size <= 0 or len(tokens) != len(hashes) * size:
            raise ValueError("BlockStored token count does not match its blocks")
        token_bytes(tokens)  # Validate before mutating any evidence.
        self.event_hash_observations[rank][group]["stored_hashes"] += len(hashes)
        parent = hash_id(event.get("parent_block_hash"))
        for i, raw_hash in enumerate(hashes):
            name = hash_id(raw_hash)
            if name is None or name == parent:
                raise ValueError("invalid/cyclic block hash")
            ident = (group, name)
            chunk = tuple(tokens[i * size : (i + 1) * size])
            node = state.nodes.get(ident)
            if node is None:
                node = Node(parent, chunk)
                state.nodes[ident] = node
                if parent is not None:
                    state.children[parent].add(ident)
            elif node.parent != parent or node.tokens != chunk:
                # Cache groups can describe the same endpoint with different intervals.
                # Within one group an ambiguous description cannot be trusted.
                raise ValueError("conflicting block descriptor; recapture runtime event schema")
            node.media.add(medium)
            self._propagate(rank, [ident])
            if self.require_layout and state.compacted and name not in state.content:
                state.unresolved_after_compaction.add(name)
            parent = name
            if len(state.nodes) > self.cfg.max_nodes_per_rank:
                if state.removals_since_compaction:
                    self._compact(rank)
                if len(state.nodes) > self.cfg.max_nodes_per_rank:
                    self.clear_rank(rank, "metadata_capacity_clear")
                    return

    def _compact(self, rank: int) -> None:
        state = self.ranks[rank]
        # Hashes can be shared across groups, with different parent intervals.
        needed = {name for (_, name), node in state.nodes.items() if node.media}
        pending = list(needed)
        while pending:
            name = pending.pop()
            for group in self.cfg.group_modes:
                node = state.nodes.get((group, name))
                if node is not None and node.parent is not None and node.parent not in needed:
                    needed.add(node.parent)
                    pending.append(node.parent)

        obsolete = [ident for ident in state.nodes if ident[1] not in needed]
        for ident in obsolete:
            node = state.nodes.pop(ident)
            state.content.pop(ident[1], None)
            if node.parent is not None:
                children = state.children[node.parent]
                children.remove(ident)
                if not children:
                    del state.children[node.parent]
        state.unresolved_after_compaction.intersection_update(needed)
        state.removals_since_compaction = 0
        if obsolete:
            state.compacted = True
            self.counters["metadata_descriptors_reclaimed"] += len(obsolete)

    def _propagate(self, rank: int, initial) -> None:
        state = self.ranks[rank]
        pending = deque(initial)
        # A tier clear can reach a descendant via a shorter path first.
        # Deduplicate queued work, but allow a later parent change to revisit it.
        queued = set(pending)
        while pending:
            ident = pending.popleft()
            queued.discard(ident)
            group, name = ident
            node = state.nodes[ident]
            content_added = False
            if name not in state.content:
                if node.parent is None:
                    digest, depth = new_digest(self.cfg.namespace), 0
                elif node.parent in state.content:
                    parent_digest, depth = state.content[node.parent]
                    digest = parent_digest.copy()
                else:
                    continue  # Missing root/parent: never invent the preceding tokens.
                digest.update(token_bytes(node.tokens))
                state.content[name] = (digest, depth + len(node.tokens))
                state.unresolved_after_compaction.discard(name)
                content_added = True
            digest, depth = state.content[name]
            key = None
            if self.segmented:
                # A GPU resident may gain/lose its external copy without
                # changing effective_tier. Track this before the change gate.
                key = digest_key(digest)
                self._record_external(state, ident, node, key, depth)
            tier = (
                HBM
                if "GPU" in node.media
                else DRAM
                if "CPU" in node.media
                else SSD
                if "SSD" in node.media
                else NONE
            )
            dram_chain = "CPU" in node.media
            # Shared MemCache DRAM blocks can precede SSD blocks along a shared external prefix chain,
            # while rank-local DRAM (cpu_scope="per_rank") must never leak into shared SSD visibility.
            shared_cpu = "CPU" in node.media and self.cfg.cpu_scope == "shared"
            ssd_chain = "SSD" in node.media or shared_cpu
            if self.cfg.group_modes[group] == "full" and node.parent is not None:
                ancestor = state.nodes.get((group, node.parent))
                if tier:
                    if ancestor is None or not ancestor.effective_tier:
                        tier = NONE
                    elif self.segmented and ancestor.effective_tier != HBM and tier == HBM:
                        if "CPU" in node.media:
                            tier = max(DRAM, ancestor.effective_tier)
                        elif "SSD" in node.media:
                            tier = SSD
                        else:
                            tier = NONE
                    else:
                        tier = max(tier, ancestor.effective_tier)
                if dram_chain:
                    dram_chain = bool(ancestor is not None and ancestor.dram_chain)
                if ssd_chain:
                    ssd_chain = bool(ancestor is not None and ancestor.ssd_chain)
            changed = (
                node.effective_tier != tier or node.dram_chain != dram_chain or node.ssd_chain != ssd_chain
            )
            if changed:
                node.effective_tier = tier
                node.dram_chain = dram_chain
                node.ssd_chain = ssd_chain
                if self.segmented or self.cfg.cut_mode == "observed" or depth in self.cfg.cuts:
                    if key is None:
                        key = digest_key(digest)
                    if tier:
                        state.key_depths[key] = depth
                        state.evidence[(group, key)][name] = tier
                    else:
                        evidence = state.evidence[(group, key)]
                        evidence.pop(name, None)
                        if not evidence:
                            del state.evidence[(group, key)]
                    if dram_chain:
                        state.dram_evidence[(group, key)].add(name)
                    else:
                        dram_names = state.dram_evidence.get((group, key))
                        if dram_names is not None:
                            dram_names.discard(name)
                            if not dram_names:
                                del state.dram_evidence[(group, key)]
                    if ssd_chain:
                        state.ssd_evidence[(group, key)].add(name)
                    else:
                        ssd_names = state.ssd_evidence.get((group, key))
                        if ssd_names is not None:
                            ssd_names.discard(name)
                            if not ssd_names:
                                del state.ssd_evidence[(group, key)]
                    self._publish(rank, key)
            if changed or content_added:
                # Digest reachability is shared. A residency chain belongs to one group.
                for child in state.children.get(name, ()):
                    if (content_added or child[0] == group) and child not in queued:
                        queued.add(child)
                        pending.append(child)
            if content_added:
                for g in self.cfg.group_modes:
                    peer = (g, name)
                    if g != group and peer in state.nodes and peer not in queued:
                        queued.add(peer)
                        pending.append(peer)

    def _publish(self, rank: int, key: int) -> None:
        state = self.ranks[rank]
        previous = state.published.get(key, NONE)
        tiers = []
        for group in self.cfg.group_modes:
            values = state.evidence.get((group, key), {})
            if not values:
                tier = NONE
                break
            tiers.append(min(values.values()))
        else:
            tier = max(tiers) if tiers else NONE
        if self.require_layout and not state.layout_verified:
            tier = NONE
        dram_backed = (
            bool(self.cfg.group_modes)
            and (not self.require_layout or state.layout_verified)
            and all(bool(state.dram_evidence.get((group, key))) for group in self.cfg.group_modes)
        )
        if dram_backed:
            state.dram_published.add(key)
            self.shared_dram_holders[key].add(rank)
        elif key in state.dram_published:
            state.dram_published.discard(key)
            holders = self.shared_dram_holders.get(key)
            if holders is not None:
                holders.discard(rank)
                if not holders:
                    del self.shared_dram_holders[key]
        ssd_backed = (
            bool(self.cfg.group_modes)
            and (not self.require_layout or state.layout_verified)
            and all(bool(state.ssd_evidence.get((group, key))) for group in self.cfg.group_modes)
        )
        if ssd_backed:
            state.ssd_published.add(key)
            self.shared_ssd_holders[key].add(rank)
        elif key in state.ssd_published:
            state.ssd_published.discard(key)
            holders = self.shared_ssd_holders.get(key)
            if holders is not None:
                holders.discard(rank)
                if not holders:
                    del self.shared_ssd_holders[key]
        if self.segmented and tier == HBM:
            # A tail-pool boundary may impose stricter local hit alignment
            # than the individual group block sizes.
            contract = getattr(state, "contract", None) or self.cfg.engine_contract or {}
            alignment = contract.get("geometry", {}).get("hit_alignment_tokens", 1)
            if state.key_depths[key] % alignment:
                tier = NONE
        if self.segmented and tier != HBM:
            # The 2-bit slot can represent a fully local or fully external
            # prefix. Mixed continuations need tier_segments' joint local
            # boundary, not independent per-group maxima.
            tier = DRAM if dram_backed else SSD if ssd_backed else NONE
        if tier:
            state.published[key] = tier
            if not previous:
                self.depth_holders[state.key_depths[key]] += 1
        else:
            state.published.pop(key, None)
            if previous:
                self._remove_depth(state.key_depths[key])
            if not any((group, key) in state.evidence for group in self.cfg.group_modes):
                state.key_depths.pop(key, None)
        if tier != previous:
            self.index.set(key, rank, tier)

    def explain_rank(self, rank: int) -> dict:
        """Evidence diagnostics without exposing hashes or token IDs."""
        state = self.ranks[rank]
        groups = {
            g: {
                "resident_nodes": 0,
                "effective_nodes": 0,
                "unresolved_nodes": 0,
                "invalid_chain_nodes": 0,
                "depths": set(),
            }
            for g in self.cfg.group_modes
        }
        keys = {g: {} for g in groups}
        for (group, name), node in state.nodes.items():
            detail = groups[group]
            detail["resident_nodes"] += bool(node.media)
            if name not in state.content:
                detail["unresolved_nodes"] += 1
                continue
            digest, depth = state.content[name]
            if node.effective_tier:
                detail["effective_nodes"] += 1
                detail["depths"].add(depth)
                keys[group][digest_key(digest)] = depth
            elif node.media:
                detail["invalid_chain_nodes"] += 1
        common = set.intersection(*(set(k) for k in keys.values())) if keys else set()
        common_depths = sorted({next(iter(keys.values()))[key] for key in common})
        return {
            "groups": {g: {**value, "depths": sorted(value["depths"])} for g, value in groups.items()},
            "common_prefixes": len(common),
            "common_endpoint_depths": common_depths,
            "common_depths_outside_configured_cuts": [d for d in common_depths if d not in self.cfg.cuts],
            "published_depths": sorted({state.key_depths[k] for k in state.published}),
        }

    def snapshot(self) -> dict:
        now = time.monotonic()
        return {
            "metadata_expiration": "verified_stream_inactivity",
            "metadata_ttl_s": self.cfg.metadata_ttl_s,
            "cut_mode": self.cfg.cut_mode,
            "configured_cuts": self.cfg.cuts,
            "indexed_depths": sorted(self.depth_holders),
            "counters": dict(self.counters),
            "event_hash_observations": [
                {str(group): dict(counts) for group, counts in groups.items()}
                for groups in self.event_hash_observations
            ],
            "event_count_scope": "Observed hashes are not unique physical allocations or an eviction rate. "
            "stored events may batch hashes or re-advertise an existing prefix.",
            "observed_groups": self.observed_groups,
            "ranks": [
                {
                    "rank": r,
                    "fresh": self.fresh(r),
                    "nodes": len(s.nodes),
                    "prefixes": len(s.published),
                    **(
                        {
                            "oscar_revision": s.oscar_revision,
                            "oscar_shared": s.oscar.shared,
                            "oscar_live_checkpoints": sum(e.expires > now for e in s.oscar.entries.values()),
                        }
                        if s.oscar is not None
                        else {}
                    ),
                    "unknown_groups": sorted(s.unknown_groups),
                    "last_sync_age_s": max(0, now - s.last_sync) if s.last_sync else None,
                    "metadata_lease_age_s": max(0, now - max(s.reset_at, s.last_sync)),
                    "time_since_reset_s": max(0, now - s.reset_at),
                    "invalidations": dict(self.invalidations[r]),
                    "last_invalidation": self.last_invalidations[r],
                    "recovering": s.recovering,
                    "recovery_generation": s.recovery_generation,
                    "layout_verified": s.layout_verified,
                    "engine_epoch": s.engine_epoch,
                    "coverage": s.coverage,
                    "state_error": s.error,
                    **self.explain_rank(r),
                }
                for r, s in enumerate(self.ranks)
            ],
        }


def decode_batch(payload: bytes, expected_rank: int) -> list[dict]:
    # v0.30.0 EventBatch is array_like, events are tagged maps.
    batch = msgpack.unpackb(payload, raw=False, strict_map_key=False)
    if not isinstance(batch, list) or len(batch) < 2:
        raise ValueError("expected msgspec array-like KVEventBatch")
    rank = batch[2] if len(batch) > 2 else None
    if rank != expected_rank:
        raise ValueError(f"event rank {rank!r} differs from endpoint rank {expected_rank}")
    if not isinstance(batch[1], list) or any(not isinstance(e, dict) for e in batch[1]):
        raise ValueError("events must be tagged maps")
    return batch[1]


class EventSubscriber:
    """One ordered stream per DP rank. Replay also supplies an idle heartbeat."""

    def __init__(self, cfg, discovery: Discovery, rank: int):
        self.cfg, self.discovery, self.rank = cfg, discovery, rank
        self.sequence = -1
        self.last_timestamp = 0.0
        self.context = zmq.asyncio.Context()
        self.sub = self.context.socket(zmq.SUB)
        self.sub.setsockopt(zmq.LINGER, 0)
        self.sub.setsockopt(zmq.SUBSCRIBE, cfg.topic.encode())
        self.monitor = self.sub.get_monitor_socket(events=zmq.EVENT_CONNECTED | zmq.EVENT_DISCONNECTED)
        self.sub.connect(f"tcp://{cfg.event_host}:{cfg.event_base_port + rank}")

    def _accept(self, sequence: int, payload: bytes, *, verified=True) -> None:
        if sequence <= self.sequence:
            return
        events = decode_batch(payload, self.rank)
        for event in events:
            self.discovery.apply(self.rank, event)
        self.sequence = sequence
        self.last_timestamp = float(msgpack.unpackb(payload, raw=False)[0])
        if verified:
            self.discovery.heartbeat(self.rank)

    async def replay(self) -> None:
        if self.sequence < 0 or not self.discovery.ranks[self.rank].last_sync:
            self.discovery.ranks[self.rank].recovering = True
        socket = self.context.socket(zmq.DEALER)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(f"tcp://{self.cfg.event_host}:{self.cfg.replay_base_port + self.rank}")
        try:
            await socket.send_multipart([b"", (self.sequence + 1).to_bytes(8, "big")])
            while True:
                frames = await asyncio.wait_for(socket.recv_multipart(), timeout=1.5)
                if len(frames) != 4 or frames[0] != b"":
                    raise ValueError("invalid replay envelope")
                _, topic, seq_bytes, payload = frames
                if seq_bytes == END_SEQ:
                    if topic != b"" or payload != b"":
                        raise ValueError("invalid replay END marker")
                    self.discovery.heartbeat(self.rank)
                    return
                if topic != self.cfg.topic.encode() or len(seq_bytes) != 8:
                    raise ValueError("invalid replay topic/sequence")
                sequence = int.from_bytes(seq_bytes, "big")
                self.discovery.ranks[self.rank].recovering = True
                if sequence > self.sequence + 1:
                    # Replay buffer no longer contains the gap. Forget old claims,
                    # then learn only complete chains available in the retained suffix.
                    self.discovery.clear_rank(self.rank, "unrecoverable_gap")
                self._accept(sequence, payload, verified=False)
        finally:
            socket.close()

    async def run(self) -> None:
        next_replay = 0.0
        try:
            while True:
                try:
                    while await self.monitor.poll(timeout=0):
                        transition = await recv_monitor_message(self.monitor)
                        if transition["event"] in (zmq.EVENT_CONNECTED, zmq.EVENT_DISCONNECTED):
                            # A replay END marker has no publisher epoch. Invalidate on
                            # transport reconnect as well, including an idle engine restart.
                            self.discovery.clear_rank(self.rank, "publisher_connection_change")
                            self.sequence, self.last_timestamp = -1, 0.0
                            next_replay = 0.0
                    if time.monotonic() >= next_replay:
                        await self.replay()
                        next_replay = time.monotonic() + 1.0
                    if not await self.sub.poll(timeout=100):
                        continue
                    frames = await self.sub.recv_multipart()
                    if len(frames) != 3 or len(frames[1]) != 8:
                        raise ValueError("invalid PUB envelope")
                    topic, seq_bytes, payload = frames
                    if topic != self.cfg.topic.encode():
                        continue
                    sequence = int.from_bytes(seq_bytes, "big")
                    timestamp = float(msgpack.unpackb(payload, raw=False)[0])
                    if sequence <= self.sequence and timestamp > self.last_timestamp:
                        self.discovery.clear_rank(self.rank, "publisher_restart")
                        self.sequence = -1
                        self.last_timestamp = 0.0
                    if sequence > self.sequence + 1:
                        self.discovery.ranks[self.rank].recovering = True
                        await self.replay()
                    if sequence > self.sequence + 1:
                        self.discovery.clear_rank(self.rank, "unrecoverable_gap")
                    self._accept(sequence, payload)
                except (ValueError, KeyError, TypeError, RuntimeError, TimeoutError, zmq.ZMQError) as exc:
                    self.discovery.clear_rank(self.rank, "subscriber_error")
                    LOG.warning("KV event rank %s: %s", self.rank, exc)
                    next_replay = time.monotonic() + 1.0
                    await asyncio.sleep(0.2)
        finally:
            self.sub.close()
            self.monitor.close()
            # The context is private to this subscriber. Close any async shadow
            # sockets as well; term() can otherwise wait forever during shutdown.
            self.context.destroy(linger=0)
