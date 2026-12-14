"""Exact HBM page-capacity admission estimates derived from verified engine_contract geometry.

Replaces blunt static kv_usage thresholds with pool-block accounting for:
  - currently free blocks reported by vLLM BlockPool usage,
  - unallocated queued/unacknowledged prefill demand,
  - near-term decode growth on active running sequences, and
  - incoming sequence HBM block allocation (noting external DRAM/SSD loads still allocate HBM).
"""

import math


def blocks_for_sequence(groups: list[dict], prompt_tokens: int | float, output_headroom: int | float) -> int:
    """Compute conservative worst-case unified-pool blocks required for one sequence."""
    span = max(1.0, float(prompt_tokens) + max(0.0, float(output_headroom)))
    total = 0
    for group in groups:
        block_size = group["block_size"]
        kind = group["kind"]
        if kind == "full_attention":
            total += math.ceil(span / block_size)
        elif kind == "mamba":
            # In align mode, a sequence holds one active rolling state page plus at most one checkpoint page.
            total += 1 + (1 if prompt_tokens >= block_size else 0)
    return total


def estimate_hbm_capacity(
    cfg,
    native_view: dict | None,
    prompt_tokens: int,
    *,
    output_tokens: int | None = None,
    prefill_counts: list[int] | tuple[int, ...] | None = None,
    prefill_prompt_tokens: list[int | float] | tuple[int | float, ...] | None = None,
    headroom_override: float | None = None,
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
            else:
                avg_prompt = float(prompt_tokens)
            pending = int(math.ceil(unallocated * blocks_for_sequence(groups, avg_prompt, headroom)))
        else:
            pending = 0
        growth = int(math.ceil(float(running[rank]))) * num_full_groups
        spare = free - pending - growth - new_blocks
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
        free_blocks=free_blocks,
        pending_blocks=pending_blocks,
        growth_blocks=growth_blocks,
        spare_blocks=spare_blocks,
    )


def hbm_capacity_veto(plan: dict | None, rank: int, native_rank: int) -> bool:
    """Veto rank only when spare blocks fall below headroom AND worse than native."""
    if plan is None:
        return False
    spare = plan["spare_blocks"]
    return spare[rank] < plan["safety_margin"] and spare[rank] < spare[native_rank]
