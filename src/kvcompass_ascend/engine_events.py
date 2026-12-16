"""Engine-local observation adapter for sparse Mamba cache events in v0.30.0.

No cache allocation, hash-map mutation, copy, or scheduling method is changed.
The adapter wraps event-producing BlockPool calls on one pool instance.
"""

import logging
from functools import wraps

LOG = logging.getLogger("vllm.kvcompass_ascend.engine_events")


def _effective_checkpoint_unit(hash_unit: int, checkpoint_alignment: int) -> int:
    if (
        type(checkpoint_alignment) is int
        and checkpoint_alignment > hash_unit
        and hash_unit > 0
        and checkpoint_alignment % hash_unit == 0
    ):
        return checkpoint_alignment
    return hash_unit


def split_stored_event(
    event, block_ends, chain_hashes, tokens, hash_unit, checkpoint, *, checkpoint_alignment=0
):
    """Turn filtered hashes into truthful ranges using engine-known positions.

    Checkpoints use the effective joint alignment unit (full_attention block
    granularity when larger than hash_block_size, otherwise hash_block_size) so
    checkpoint parents always point to real full-attention chain endpoints rather
    than unindexed intermediate sub-block hashes, and non-aligned sub-block
    checkpoints that can never form a joint prefix hit are omitted.
    Full-attention groups preserve contiguous ranges and their parent chains.
    """
    from msgspec.structs import replace

    hashes = event.block_hashes or []
    if not hashes:
        return []
    positions = [block_ends[h] for h in hashes]
    if positions != sorted(set(positions)):
        raise ValueError("stored hashes are not an ordered subsequence of the request")
    if event.extra_keys is not None and len(event.extra_keys) != len(hashes):
        raise ValueError("extra_keys do not correspond to stored hashes")
    if not checkpoint and len(event.token_ids) == len(hashes) * event.block_size:
        return [event]
    cp_unit = _effective_checkpoint_unit(hash_unit, checkpoint_alignment) if checkpoint else hash_unit
    runs = []
    first = 0
    for index in range(1, len(hashes) + 1):
        if (
            index < len(hashes)
            and not checkpoint
            and positions[index] - positions[index - 1] == event.block_size
        ):
            continue
        unit = cp_unit if checkpoint else event.block_size
        end = positions[index - 1]
        if checkpoint and end % unit != 0:
            first = index
            continue
        start = positions[first] - unit
        if start < 0:
            first = index
            continue
        parent = chain_hashes[start // hash_unit - 1] if start else None
        runs.append(
            replace(
                event,
                block_hashes=hashes[first:index],
                parent_block_hash=parent,
                token_ids=tokens[start:end],
                block_size=unit,
                extra_keys=event.extra_keys[first:index] if event.extra_keys is not None else None,
            )
        )
        first = index
    return runs


def install_pool_event_adapter(pool, checkpoint_groups, *, checkpoint_alignment=0, api=None):
    """Install once after scheduler construction, before any requests execute.

    ``api`` is injectable only for protocol regression tests without torch/NPU.
    """
    if getattr(pool, "_kvcompass_event_adapter_installed", False):
        return
    if api is None:
        from vllm.v1.core import block_pool as api

    original = pool.cache_full_blocks
    original_reuse = pool.emit_cached_block_events
    original_partial = getattr(pool, "cache_partial_block", None)
    checkpoint_groups = set(checkpoint_groups)
    cp_unit = _effective_checkpoint_unit(pool.hash_block_size, checkpoint_alignment)
    pool._kvcompass_event_adapter_errors = 0

    def failure():
        # A telemetry mismatch must not change serving/cache state. Invalidate
        # the discovery view and log evidence; the next valid events relearn it.
        pool._kvcompass_event_adapter_errors += 1
        pool.kv_event_queue.append(api.AllBlocksCleared())
        LOG.exception("KVCOMPASS_EVENT_ADAPTER_ERROR: discarded ambiguous observation")

    def normalize(events, request, first, last, size, group):
        block_hashes = api.resolve_block_hashes(request.block_hashes, pool.hash_block_size, size)
        block_ends = {
            api.maybe_convert_block_hash(block_hashes[index]): (index + 1) * size
            for index in range(first, last)
        }

        # A lazy sequence avoids converting the whole prompt for every chunk.
        class ChainHashes:
            def __getitem__(self, index):
                return api.maybe_convert_block_hash(request.block_hashes[index])

        result = []
        for event in events:
            if isinstance(event, api.BlockStored) and event.group_idx == group:
                result.extend(
                    split_stored_event(
                        event,
                        block_ends,
                        ChainHashes(),
                        request.all_token_ids,
                        pool.hash_block_size,
                        group in checkpoint_groups,
                        checkpoint_alignment=cp_unit,
                    )
                )
            else:
                result.append(event)
        return result

    @wraps(original)
    def cache_full_blocks(
        request, blocks, num_cached_blocks, num_full_blocks, block_size, kv_cache_group_id, block_mask=None
    ):
        before = len(pool.kv_event_queue)
        original(
            request,
            blocks,
            num_cached_blocks,
            num_full_blocks,
            block_size,
            kv_cache_group_id,
            block_mask=block_mask,
        )
        if not pool.enable_kv_cache_events or len(pool.kv_event_queue) == before:
            return
        events = pool.kv_event_queue[before:]
        if kv_cache_group_id not in checkpoint_groups and all(
            not isinstance(event, api.BlockStored)
            or len(event.token_ids) == len(event.block_hashes or []) * event.block_size
            for event in events
        ):
            return
        del pool.kv_event_queue[before:]
        try:
            pool.kv_event_queue.extend(
                normalize(events, request, num_cached_blocks, num_full_blocks, block_size, kv_cache_group_id)
            )
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            failure()

    @wraps(original_reuse)
    def emit_cached_block_events(request, num_cached_blocks, block_size, kv_cache_group_id):
        if kv_cache_group_id not in checkpoint_groups:
            return original_reuse(request, num_cached_blocks, block_size, kv_cache_group_id)
        if not pool.enable_kv_cache_events or not num_cached_blocks:
            return
        # Upstream reports a logical range for reuse, including null Mamba
        # blocks. Advertise only hashes still present in the real group map
        # at full-attention-aligned checkpoint boundaries.
        try:
            end = min(num_cached_blocks * block_size, len(request.all_token_ids))
            events = []
            for index in range(min(end // pool.hash_block_size, len(request.block_hashes))):
                stop = (index + 1) * pool.hash_block_size
                if stop % cp_unit != 0:
                    continue
                raw_hash = request.block_hashes[index]
                if not pool.get_cached_block(raw_hash, [kv_cache_group_id]):
                    continue
                start = stop - cp_unit
                extra_keys, _ = api.generate_block_hash_extra_keys(request, start, stop, -1 if start else 0)
                parent_index = start // pool.hash_block_size - 1
                events.append(
                    pool._build_block_stored_event(
                        request,
                        block_hashes=[api.maybe_convert_block_hash(raw_hash)],
                        parent_block_hash=(
                            api.maybe_convert_block_hash(request.block_hashes[parent_index])
                            if start
                            else None
                        ),
                        start_token_idx=start,
                        end_token_idx=stop,
                        block_size=cp_unit,
                        kv_cache_group_id=kv_cache_group_id,
                        extra_keys_list=[extra_keys],
                    )
                )
            pool.kv_event_queue.extend(events)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            failure()

    if callable(original_partial) and cp_unit > pool.hash_block_size:
        from msgspec.structs import replace as struct_replace

        @wraps(original_partial)
        def cache_partial_block(
            request, block, num_tokens, kv_cache_group_id, block_size, replace_existing_hashes=False
        ):
            before = len(pool.kv_event_queue)
            result = original_partial(
                request,
                block,
                num_tokens,
                kv_cache_group_id,
                block_size,
                replace_existing_hashes=replace_existing_hashes,
            )
            if (
                not pool.enable_kv_cache_events
                or kv_cache_group_id not in checkpoint_groups
                or len(pool.kv_event_queue) == before
            ):
                return result
            events = pool.kv_event_queue[before:]
            del pool.kv_event_queue[before:]
            try:
                rewritten = []
                for event in events:
                    if not (isinstance(event, api.BlockStored) and event.group_idx == kv_cache_group_id):
                        # Always preserve BlockRemoved and events for other groups.
                        rewritten.append(event)
                        continue
                    if num_tokens % cp_unit != 0 or num_tokens < cp_unit:
                        # Sub-block checkpoint not aligned to any full_attention boundary.
                        continue
                    start = num_tokens - cp_unit
                    parent = (
                        api.maybe_convert_block_hash(request.block_hashes[start // pool.hash_block_size - 1])
                        if start
                        else None
                    )
                    rewritten.append(
                        struct_replace(
                            event,
                            parent_block_hash=parent,
                            token_ids=request.all_token_ids[start:num_tokens],
                            block_size=cp_unit,
                        )
                    )
                pool.kv_event_queue.extend(rewritten)
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                failure()
            return result

        pool.cache_partial_block = cache_partial_block

    pool.cache_full_blocks = cache_full_blocks
    pool.emit_cached_block_events = emit_cached_block_events
    pool._kvcompass_event_adapter_installed = True
    LOG.info(
        "KVCOMPASS_EVENT_ADAPTER installed checkpoint_groups=%s checkpoint_alignment=%s",
        sorted(checkpoint_groups),
        cp_unit,
    )
