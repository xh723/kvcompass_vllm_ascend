"""Bounded CPU metadata tracing of original chunk/publication/removal calls; no extra queries."""

import hashlib
import os
import time
from functools import wraps


def install_checkpoint_observer(scheduler, rank, engine_epoch, groups, emit, *, limit=20000):
    if getattr(scheduler, "_kvcompass_checkpoint_trace", None) is not None:
        return
    pool = scheduler.kv_cache_manager.block_pool
    allocate = scheduler.kv_cache_manager.allocate_slots
    original_free = pool.free_blocks
    split, cache, evict = (
        scheduler._mamba_block_aligned_split,
        pool.cache_full_blocks,
        pool._maybe_evict_cached_block,
    )
    state = {"emitted": 0, "suppressed": 0, "errors": 0}
    checkpoint_groups = {g["group_idx"] for g in groups if g["kind"] == "mamba"}

    def send(kind, **fields):
        try:
            if state["emitted"] >= limit:
                state["suppressed"] += 1
                if state["suppressed"] != 1:
                    return
                kind, fields = "trace_limit", {"limit": limit}
            else:
                state["emitted"] += 1
            emit(
                dict(
                    kind=kind,
                    rank=rank,
                    pid=os.getpid(),
                    engine_epoch=engine_epoch,
                    monotonic_ns=time.monotonic_ns(),
                    **fields,
                )
            )
        except Exception:
            state["errors"] += 1

    def failure():
        state["errors"] += 1
        if state["errors"] == 1:
            send("trace_error", errors=state["errors"])

    def signature(block):
        value = block.block_hash
        return hashlib.sha256(repr(value).encode()).hexdigest() if value is not None else None

    @wraps(split)
    def observed_split(
        request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0
    ):
        result = split(request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)
        try:
            start = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
            send(
                "chunk",
                request_id=request.request_id,
                prompt_tokens=request.num_prompt_tokens,
                computed_start=start,
                proposed_tokens=num_new_tokens,
                scheduled_end=start + result,
                shared_prefix_boundary=request.shared_prefix_boundary,
            )
        except Exception:
            failure()
        return result

    @wraps(cache)
    def observed_cache(
        request, blocks, num_cached_blocks, num_full_blocks, block_size, kv_cache_group_id, block_mask=None
    ):
        result = cache(
            request,
            blocks,
            num_cached_blocks,
            num_full_blocks,
            block_size,
            kv_cache_group_id,
            block_mask=block_mask,
        )
        if kv_cache_group_id in checkpoint_groups:
            try:
                slots = [
                    dict(
                        end_tokens=(i + 1) * block_size,
                        block_id=blocks[i].block_id,
                        is_null=blocks[i].is_null,
                        allowed=block_mask is None or block_mask[i - num_cached_blocks],
                        hash_signature=signature(blocks[i]),
                    )
                    for i in range(num_cached_blocks, num_full_blocks)
                ]
                send(
                    "publication",
                    request_id=request.request_id,
                    prompt_tokens=request.num_prompt_tokens,
                    group=kv_cache_group_id,
                    shared_prefix_boundary=request.shared_prefix_boundary,
                    slots=slots,
                )
            except Exception:
                failure()
        return result

    @wraps(evict)
    def observed_evict(block):
        try:
            previous, block_id = signature(block), block.block_id
        except Exception:
            failure()
            previous = None
        result = evict(block)
        if previous is not None:
            try:
                if signature(block) != previous:
                    send("hash_removed_or_replaced", block_id=block_id, hash_signature=previous)
            except Exception:
                failure()
        return result

    @wraps(allocate)
    def observed_allocate(request, *args, **kwargs):
        started = time.monotonic_ns()
        result = allocate(request, *args, **kwargs)
        try:
            send(
                "allocation",
                request_id=request.request_id,
                prompt_tokens=request.num_prompt_tokens,
                start_monotonic_ns=started,
                allocated=result is not None,
                cache_replacement=pool._kvcompass_replacement.snapshot()
                if getattr(pool, "_kvcompass_replacement", None) is not None
                else None,
            )
        except Exception:
            failure()
        return result

    scheduler._mamba_block_aligned_split = observed_split

    @wraps(original_free)
    def observed_free(blocks):
        result = original_free(blocks)
        if getattr(pool, "_kvcompass_replacement", None) is not None:
            try:
                send("release", cache_replacement=pool._kvcompass_replacement.snapshot())
            except Exception:
                failure()
        return result

    pool.free_blocks = observed_free
    scheduler.kv_cache_manager.allocate_slots = observed_allocate
    pool.cache_full_blocks, pool._maybe_evict_cached_block = observed_cache, observed_evict
    scheduler._kvcompass_checkpoint_trace = state
