"""Exact HBM page-capacity admission estimates derived from verified engine_contract geometry.

Replaces blunt static kv_usage thresholds with pool-block accounting for:
  - currently free blocks reported by vLLM BlockPool usage,
  - unallocated queued/unacknowledged prefill demand (deduplicating active shared full-attention prefixes),
  - near-term decode growth on active running sequences, and
  - incoming sequence incremental HBM block allocation (deducting full-attention blocks already
    pinned/accounted for by active in-flight peers on the target rank; unpinned completed HBM
    blocks and external DRAM/SSD loads still draw full blocks from the free queue).
"""

import math
from collections import OrderedDict


class ActivePrefixTracker:
    """Bounded per-rank index of strictly in-flight (not yet finished/aborted) prompt prefixes.

    Synchronized strictly with InProcessRuntime pending/release lifecycle:
      - An entry present on rank r represents an active request whose full-attention blocks are
        either already pinned in kv_usage[r] (running) or already counted in pending[r] (waiting).
      - As soon as a request finishes, aborts, or fails, it is removed immediately so unpinned
        blocks returned to vLLM's free_block_queue are never falsely treated as zero-cost.
    """

    def __init__(self, workers: int, *, max_entries: int = 8192):
        if type(workers) is not int or workers < 1:
            raise ValueError("workers must be a positive integer")
        if type(max_entries) is not int or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        self.workers = workers
        self.max_entries = max_entries
        self.requests: OrderedDict[str, tuple[int, list[tuple[int, bytes]]]] = OrderedDict()
        self.rank_index: list[dict[bytes, set[str]]] = [{} for _ in range(workers)]

    def on_dispatch(self, rid: str, rank: int, checkpoints: list[tuple[int, bytes]]) -> None:
        if not checkpoints or type(rank) is not int or not 0 <= rank < self.workers:
            return
        self.on_remove(rid)
        self.requests[rid] = (rank, checkpoints)
        index = self.rank_index[rank]
        for _, digest in checkpoints:
            bucket = index.get(digest)
            if bucket is None:
                index[digest] = {rid}
            else:
                bucket.add(rid)
        while len(self.requests) > self.max_entries:
            oldest = next(iter(self.requests))
            self.on_remove(oldest)

    def on_remove(self, rid: str) -> None:
        entry = self.requests.pop(rid, None)
        if entry is None:
            return
        rank, checkpoints = entry
        index = self.rank_index[rank]
        for _, digest in checkpoints:
            bucket = index.get(digest)
            if bucket is not None:
                bucket.discard(rid)
                if not bucket:
                    del index[digest]

    def clear(self) -> None:
        self.requests.clear()
        for index in self.rank_index:
            index.clear()

    def active_shared_tokens(self, checkpoints: list[tuple[int, bytes]] | None) -> list[int]:
        """Return per-rank deepest prefix depth shared with any strictly in-flight peer."""
        if not checkpoints:
            return [0] * self.workers
        out = [0] * self.workers
        for r, index in enumerate(self.rank_index):
            if not index:
                continue
            best = 0
            for depth, digest in checkpoints:
                if depth > best and digest in index:
                    best = depth
            out[r] = best
        return out

    def prefill_shared_tokens(self, prefill_rids_by_rank: list[list[str]]) -> list[int]:
        """Return per-rank total deduplicated shared prefix tokens across in-flight prefill requests.

        For each prefill request on rank r (in dispatch order), counts the deepest prefix already
        covered by either an active decode request on rank r (not in prefill_rids) or an earlier
        in-flight prefill request on rank r. Immune to request aborts because removed requests are
        absent from self.requests and self.rank_index.
        """
        out = [0] * self.workers
        for r in range(min(self.workers, len(prefill_rids_by_rank))):
            prefill_rids = prefill_rids_by_rank[r]
            if not prefill_rids:
                continue
            index = self.rank_index[r]
            if not index:
                continue
            prefill_set = set(prefill_rids)
            seen_prefill_digests: set[bytes] = set()
            shared_sum = 0
            for rid in prefill_rids:
                entry = self.requests.get(rid)
                if entry is None or entry[0] != r:
                    continue
                _, cps = entry
                best = 0
                for depth, digest in cps:
                    if depth <= best:
                        continue
                    if digest in seen_prefill_digests:
                        best = depth
                        continue
                    holders = index.get(digest)
                    if holders and any(h not in prefill_set for h in holders):
                        best = depth
                shared_sum += best
                for _, digest in cps:
                    seen_prefill_digests.add(digest)
            out[r] = shared_sum
        return out


def blocks_for_sequence(
    groups: list[dict],
    prompt_tokens: int | float,
    output_headroom: int | float,
    *,
    shared_full_tokens: int | float = 0,
) -> int:
    """Compute conservative worst-case unified-pool blocks required for one sequence.

    When shared_full_tokens > 0 reflects a prefix already accounted for on the target rank
    (pinned by an active running peer or already counted in pending), only full_attention
    prefix blocks strictly covered by shared_full_tokens are shared via ref_cnt; Mamba
    rolling/checkpoint state pages remain private per sequence.
    """
    prompt = max(0.0, float(prompt_tokens))
    span = max(1.0, prompt + max(0.0, float(output_headroom)))
    shared = min(max(0.0, float(shared_full_tokens)), max(0.0, prompt - 1.0))
    total = 0
    for group in groups:
        block_size = group["block_size"]
        kind = group["kind"]
        if kind == "full_attention":
            req_blocks = math.ceil(span / block_size)
            reused_blocks = int(shared // block_size) if shared > 0.0 else 0
            total += max(1, req_blocks - reused_blocks)
        elif kind == "mamba":
            # In align mode, a sequence holds one active rolling state page plus at most one checkpoint page.
            total += 1 + (1 if prompt >= block_size else 0)
    return total


def _validate_nonneg_vector(values, workers: int, name: str) -> list[float]:
    if (
        not isinstance(values, (list, tuple))
        or len(values) != workers
        or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0.0 for v in values)
    ):
        raise ValueError(f"invalid {name}")
    return [float(v) for v in values]


def estimate_hbm_capacity(
    cfg,
    native_view: dict | None,
    prompt_tokens: int,
    *,
    output_tokens: int | None = None,
    prefill_counts: list[int] | tuple[int, ...] | None = None,
    prefill_prompt_tokens: list[int | float] | tuple[int | float, ...] | None = None,
    headroom_override: float | None = None,
    active_shared_tokens: list[int | float] | tuple[int | float, ...] | None = None,
    prefill_shared_tokens: list[int | float] | tuple[int | float, ...] | None = None,
) -> dict | None:
    """Estimate per-rank spare HBM pool blocks after admitting this request, or None if unavailable."""
    contract = getattr(cfg, "engine_contract", None)
    if not isinstance(contract, dict) or not isinstance(native_view, dict):
        return None
    if type(prompt_tokens) is not int or prompt_tokens <= 0:
        return None
    pool_blocks = contract.get("pool_blocks")
    if type(pool_blocks) is not int or pool_blocks <= 1:
        return None
    groups = contract.get("groups")
    if not isinstance(groups, list) or not groups:
        return None
    full_sizes = []
    for group in groups:
        if (
            not isinstance(group, dict)
            or group.get("kind") not in ("full_attention", "mamba")
            or type(group.get("block_size")) is not int
            or group["block_size"] <= 0
        ):
            return None
        if group["kind"] == "full_attention":
            full_sizes.append(group["block_size"])
    if not full_sizes:
        return None

    workers = cfg.workers
    kv_usage = native_view.get("kv_usage")
    waiting = native_view.get("waiting")
    running = native_view.get("running")
    inflight = native_view.get("inflight")
    if any(not isinstance(v, (list, tuple)) or len(v) != workers for v in (kv_usage, waiting, running, inflight)):
        return None
    if any(
        type(u) not in (int, float) or not math.isfinite(u) or not 0.0 <= u <= 1.0 for u in kv_usage
    ) or any(
        type(v) not in (int, float) or not math.isfinite(v) or v < 0.0
        for seq in (waiting, running)
        for v in seq
    ) or any(type(n) is not int or n < 0 for n in inflight):
        return None

    active_shared = (
        _validate_nonneg_vector(active_shared_tokens, workers, "active_shared_tokens")
        if active_shared_tokens is not None
        else None
    )
    prefill_shared = (
        _validate_nonneg_vector(prefill_shared_tokens, workers, "prefill_shared_tokens")
        if prefill_shared_tokens is not None
        else None
    )

    max_model_len = (contract.get("runtime_limits") or {}).get("max_model_len")
    max_remaining = (
        max(0, max_model_len - prompt_tokens)
        if type(max_model_len) is int and max_model_len > 0
        else None
    )
    if type(output_tokens) is int and output_tokens > 0:
        headroom = min(output_tokens, max_remaining) if max_remaining is not None else output_tokens
    else:
        default_headroom = min(full_sizes)
        headroom = min(default_headroom, max_remaining) if max_remaining is not None else default_headroom

    usable_blocks = pool_blocks - 1  # vLLM BlockPool.get_usage() excludes the null block.
    new_blocks = blocks_for_sequence(groups, prompt_tokens, headroom)
    new_blocks_by_rank = [
        blocks_for_sequence(
            groups,
            prompt_tokens,
            headroom,
            shared_full_tokens=active_shared[rank] if active_shared is not None else 0.0,
        )
        for rank in range(workers)
    ]
    has_prefill_lengths = (
        isinstance(prefill_counts, (list, tuple))
        and len(prefill_counts) == workers
        and isinstance(prefill_prompt_tokens, (list, tuple))
        and len(prefill_prompt_tokens) == workers
        and all(type(c) is int and c >= 0 for c in prefill_counts)
        and all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in prefill_prompt_tokens)
    )

    free_blocks = []
    pending_blocks = []
    growth_blocks = []
    spare_blocks = []
    num_full_groups = len(full_sizes)
    for rank in range(workers):
        free = max(0, int(round((1.0 - float(kv_usage[rank])) * usable_blocks)))
        # Requests either waiting in the engine or freshly dispatched by the API
        # have not yet allocated their HBM blocks in kv_usage.
        unallocated = max(float(waiting[rank]), float(inflight[rank]) - float(running[rank]))
        if unallocated > 0.0:
            if has_prefill_lengths and prefill_counts[rank] > 0:
                avg_prompt = float(prefill_prompt_tokens[rank]) / prefill_counts[rank]
                avg_shared = (
                    min(avg_prompt, prefill_shared[rank] / prefill_counts[rank])
                    if prefill_shared is not None
                    else 0.0
                )
            else:
                avg_prompt = float(prompt_tokens)
                avg_shared = 0.0
            pending = int(
                math.ceil(
                    unallocated
                    * blocks_for_sequence(groups, avg_prompt, headroom, shared_full_tokens=avg_shared)
                )
            )
        else:
            pending = 0
        growth = int(math.ceil(float(running[rank]))) * num_full_groups
        spare = free - pending - growth - new_blocks_by_rank[rank]
        free_blocks.append(free)
        pending_blocks.append(pending)
        growth_blocks.append(growth)
        spare_blocks.append(spare)

    headroom_fraction = (
        float(headroom_override)
        if headroom_override is not None
        else float(getattr(cfg, "affinity_hbm_capacity_headroom", 0.05))
    )
    safety_margin = max(1, int(math.ceil(headroom_fraction * usable_blocks))) if headroom_fraction > 0 else 0
    return dict(
        pool_blocks=pool_blocks,
        usable_blocks=usable_blocks,
        safety_margin=safety_margin,
        output_headroom_tokens=headroom,
        new_blocks=new_blocks,
        new_blocks_by_rank=new_blocks_by_rank,
        free_blocks=free_blocks,
        pending_blocks=pending_blocks,
        growth_blocks=growth_blocks,
        spare_blocks=spare_blocks,
        **({"active_shared_tokens": [int(v) for v in active_shared]} if active_shared is not None else {}),
        **({"prefill_shared_tokens": [int(v) for v in prefill_shared]} if prefill_shared is not None else {}),
    )


def hbm_capacity_veto(plan: dict | None, rank: int, native_rank: int) -> bool:
    """Veto rank only when spare blocks fall below headroom AND worse than native."""
    if plan is None:
        return False
    spare = plan["spare_blocks"]
    return spare[rank] < plan["safety_margin"] and spare[rank] < spare[native_rank]
