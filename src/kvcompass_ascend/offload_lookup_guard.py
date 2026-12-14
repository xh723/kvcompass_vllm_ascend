"""Bound AscendStore's hybrid MTP lookup before it chooses an external checkpoint.

In v0.30 the normal scheduler trims the final block *after* lookup. The
preceding block may have no Mamba checkpoint at all. The worker already knows
how to find the deepest valid intersection across all groups and TP shards.
Give that same lookup a shorter search space, without a second RPC.
"""

import os
from collections.abc import Sequence
from functools import wraps
from inspect import signature
from types import SimpleNamespace


class _PromptPrefix(Sequence):
    """Read-only, zero-copy prompt view. The pinned lookup reads only len()."""

    __slots__ = ("tokens", "indices")

    def __init__(self, tokens, end):
        self.tokens, self.indices = tokens, range(end)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        selected = self.indices[index]
        if isinstance(selected, range):
            return [self.tokens[i] for i in selected]
        return self.tokens[selected]


def install_offload_lookup_guard(scheduler, layout):
    """Install on one KVPoolScheduler, equally for native and active routing."""
    if not layout.get("engine_state_offload"):
        return dict(applied=False, reason="no_offload")
    enabled = os.environ.get("KVCOMPASS_OFFLOAD_LOOKUP_GUARD", "1")
    if enabled not in ("0", "1"):
        raise ValueError("KVCOMPASS_OFFLOAD_LOOKUP_GUARD must be 0/1")
    if enabled == "0":
        return dict(applied=False, reason="disabled")
    if str(layout.get("vllm_version", "")).split("+")[0] != "0.30.0":
        return dict(applied=False, reason="other_version")
    connector = getattr(scheduler, "connector", None)
    pool = getattr(connector, "connector_scheduler", None)
    if (
        type(connector).__name__ != "AscendStoreConnector"
        or getattr(pool, "backend_name", None) != "memcache"
        or getattr(pool, "kv_role", None) != "kv_both"
        or getattr(pool, "use_layerwise", None) is not False
        or getattr(pool, "load_async", None) is not True
    ):
        return dict(applied=False, reason="other_connector")
    mamba = {g["group_idx"] for g in layout["groups"] if g["kind"] == "mamba"}
    if not (
        mamba
        and layout.get("mamba_cache_mode") == "align"
        and getattr(pool, "use_hybrid", False) is True
        and getattr(pool, "use_eagle", False) is True
    ):
        return dict(applied=False, reason="no_aligned_hybrid_mtp")
    if set(pool.cacheable_group_ids) != set(pool.kv_cache_group_ids):
        return dict(applied=False, reason="private_cache_groups")
    block, unit = pool.lcm_block_size, pool.hash_block_size
    original = pool.get_num_new_matched_tokens
    if getattr(original, "_kvcompass_mtp_guard", None) is not None:
        return original._kvcompass_mtp_guard
    if (
        type(block) is not int
        or type(unit) is not int
        or min(block, unit) <= 0
        or block % unit
        or pool.cache_transfer_granularity != block
        or not mamba.issubset(pool.kv_cache_group_ids)
        or tuple(signature(original).parameters) != ("request", "num_computed_tokens")
    ):
        raise ValueError("unsupported AscendStore hybrid MTP lookup contract")
    stats = dict(
        applied=True,
        reason="pre_lookup_mtp_boundary",
        lcm_block_size=block,
        hash_block_size=unit,
        capped_requests=0,
        local_only=0,
        guarded_loads=0,
        rejected_plans=0,
    )

    @wraps(original)
    def guarded(request, num_computed_tokens):
        # Mirror the v0.30 lookup length and MTP last-token boundary. The
        # latter can exceed the prompt on a preempted request with outputs.
        prompt = request.prompt_token_ids
        length = len(prompt)
        total = request.num_tokens
        cap = max(0, total - 1) // block * block
        search = length // block * block if pool._discard_partial_chunks else length
        if search <= cap:
            return original(request, num_computed_tokens)

        stats["capped_requests"] += 1
        rid = request.request_id
        if cap <= num_computed_tokens:
            # As in native early returns, a retry must not reuse an old plan.
            pool.load_specs.pop(rid, None)
            stats["local_only"] += 1
            return 0, False

        # Native reads these four request fields. Keep the actual total so
        # that a legal hit at the cap is NOT trimmed a second time. Retain
        # the real Request and all of its tokens for allocation and execution.
        view = SimpleNamespace(
            request_id=rid,
            num_tokens=total,
            prompt_token_ids=_PromptPrefix(prompt, cap),
            block_hashes=request.block_hashes[: cap // unit],
        )
        result = original(view, num_computed_tokens)
        loaded = result[0]
        if loaded:
            spec = pool.load_specs.get(rid)
            endpoint = num_computed_tokens + loaded
            # store_skip_tokens is the untrimmed worker answer. Never use an
            # arithmetic predecessor if a mismatched worker ignored the cap.
            if (
                loaded < 0
                or endpoint > cap
                or endpoint % block
                or getattr(spec, "kvpool_store_skip_tokens", None) != endpoint
                or spec.kvpool_cached_tokens != endpoint
                or spec.vllm_cached_tokens != num_computed_tokens
            ):
                pool.load_specs.pop(rid, None)
                stats["rejected_plans"] += 1
                return 0, False
            stats["guarded_loads"] += 1
        return result

    guarded._kvcompass_mtp_guard = stats
    pool.get_num_new_matched_tokens = guarded
    return stats
