"""Sample scheduler-owned CPU metadata at native call boundaries; do not query a device or cache again."""

import atexit
import os
import time
from collections import OrderedDict
from functools import wraps
from inspect import signature

from .engine_state import EngineRegistry, EngineStateServer


def _is_vllm_030_plus(layout):
    version = layout.get("vllm_version")
    if version is None:
        return True
    if not isinstance(version, str):
        return False
    parts = []
    for token in version.split("+", 1)[0].split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
        if len(parts) == 2:
            break
    return len(parts) == 2 and tuple(parts) >= (0, 30)


def validate_offload_connector(scheduler, layout):
    config = scheduler.vllm_config.kv_transfer_config
    connector = getattr(scheduler, "connector", None)
    if getattr(connector, "_oscar_offload", False) is True:
        if (
            os.environ.get("KVCOMPASS_ALLOW_EXTERNAL_CONNECTOR") != "1"
            or not _is_vllm_030_plus(layout)
            or getattr(config, "kv_connector", None) != "OscarAscendStoreConnector"
            or getattr(config, "kv_role", None) != "kv_both"
            or getattr(connector, "load_async", None) is not True
        ):
            raise ValueError(
                "OSCAR requires KVCOMPASS_ALLOW_EXTERNAL_CONNECTOR=1, "
                "vLLM 0.30+, OscarAscendStoreConnector kv_both and load_async=true"
            )
        if layout.get("engine_state_offload_tiers"):
            layout["oscar_checkpoint_protocol"] = 1
        return
    pool_scheduler = getattr(connector, "connector_scheduler", None)
    if (
        not _is_vllm_030_plus(layout)
        or config is None
        or config.kv_connector != "AscendStoreConnector"
        or config.kv_role != "kv_both"
        or type(connector).__module__
        != "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector"
        or type(connector).__name__ != "AscendStoreConnector"
        or getattr(connector, "backend_name", None) != "memcache"
        or getattr(connector, "use_layerwise", None) is not False
        or pool_scheduler is None
    ):
        raise ValueError("offload EngineState requires vLLM 0.30+ AscendStoreConnector kv_both with MemCache")
    if getattr(pool_scheduler, "load_async", None) is not True:
        raise ValueError("offload EngineState requires non-layerwise asynchronous KV loads (load_async=true)")


def observe_offload_admission(scheduler, registry):
    """Check actual scheduler calls before trusting local admission events."""
    manager = scheduler.kv_cache_manager
    allocate, cache = manager.allocate_slots, manager.cache_blocks
    allocation_signature = signature(allocate)
    if not {"num_external_computed_tokens", "delay_cache_blocks"} <= allocation_signature.parameters.keys():
        raise ValueError("unsupported vLLM 0.30 external KV allocation signature")

    @wraps(allocate)
    def allocate_slots(request, num_new_tokens, *args, **kwargs):
        fields = (
            allocation_signature.bind_partial(request, num_new_tokens, *args, **kwargs).arguments
            if args
            else kwargs
        )
        if (
            registry.error is None
            and fields.get("num_external_computed_tokens", 0)
            and fields.get("delay_cache_blocks") is not True
        ):
            registry.fail(ValueError("external KV allocation bypassed deferred cache admission"))
        return allocate(request, num_new_tokens, *args, **kwargs)

    @wraps(cache)
    def cache_blocks(request, *args, **kwargs):
        if (
            registry.error is None
            and getattr(request.status, "name", None) == "WAITING_FOR_REMOTE_KVS"
            and request.request_id not in scheduler.finished_recving_kv_req_ids
        ):
            registry.fail(ValueError("external KV cache admission preceded receive completion"))
        return cache(request, *args, **kwargs)

    manager.allocate_slots, manager.cache_blocks = allocate_slots, cache_blocks


def _remote_split(request, prompt, computed):
    # 0.30 writes local + external into num_computed_tokens *before* the
    # receive completes. PrefillStats describes the first admission only.
    stats = getattr(request, "prefill_stats", None)
    local = getattr(stats, "num_local_cached_tokens", None)
    external = getattr(stats, "num_external_cached_tokens", None)
    if (
        getattr(request, "num_preemptions", 0) != 0
        or type(local) is not int
        or type(external) is not int
        or local < 0
        or external <= 0
        or local + external != computed
        or computed > prompt
        or getattr(stats, "num_prompt_tokens", prompt) != prompt
        or getattr(stats, "num_cached_tokens", computed) != computed
    ):
        # The optional load estimate must fail closed, not the cache directory.
        return None, None
    return local, external


def request_progress(scheduler, retired):
    now = time.monotonic()
    requests = scheduler.requests
    running = {r.request_id for r in scheduler.running}
    previous = set(retired.get("previous", ()))
    previous_counts = retired.get("preemptions", {})
    tombstones = retired.setdefault("ids", OrderedDict())
    for rid in previous - requests.keys():
        tombstones[rid] = (now, previous_counts.get(rid, 0))
    retired["previous"] = set(requests)
    while tombstones and (len(tombstones) > 8192 or now - next(iter(tombstones.values()))[0] > 30):
        tombstones.popitem(last=False)
    rows = []
    for rid, request in requests.items():
        # v0.30 counts scheduled asynchronous work optimistically. Subtract in-flight tokens.
        prompt = request.num_prompt_tokens
        scheduled = request.num_computed_tokens
        inflight = request.num_in_flight_tokens
        if any(type(v) is not int or v < 0 for v in (prompt, scheduled, inflight)):
            raise ValueError("invalid native host progress")
        completed = max(0, scheduled - inflight)
        # update_from_output can acknowledge a transfer one sample before
        # schedule() changes WAITING_FOR_REMOTE_KVS to WAITING.
        waiting_remote_kv = getattr(
            getattr(request, "status", None), "name", None
        ) == "WAITING_FOR_REMOTE_KVS" and rid not in getattr(scheduler, "finished_recving_kv_req_ids", ())
        rows.append(
            dict(
                request_id=rid,
                prompt_tokens=prompt,
                computed_tokens=min(prompt, completed),
                scheduled_tokens=scheduled,
                in_flight_tokens=inflight,
                remaining_prefill_tokens=max(0, prompt - completed),
                running=rid in running,
                waiting_remote_kv=waiting_remote_kv,
                remote_kv_tokens=0,
                preemptions=getattr(request, "num_preemptions", 0),
                supported_text=not any(
                    getattr(request, name, None)
                    for name in ("lora_request", "mm_features", "cache_salt", "prompt_embeds")
                ),
            )
        )
        if waiting_remote_kv:
            local, external = _remote_split(request, prompt, completed)
            rows[-1].update(local_kv_tokens=local, remote_kv_tokens=external)
    retired["preemptions"] = {row["request_id"]: row["preemptions"] for row in rows}
    return dict(
        available=True,
        observed_monotonic=now,
        requests=rows,
        retired_request_ids=list(tombstones),
        preempted_request_ids=[rid for rid, (_, count) in tombstones.items() if count]
        + [row["request_id"] for row in rows if row["preemptions"]],
        scope="Scheduled minus in-flight includes pending external tokens while waiting for KV",
    )


def eagle_full_groups(coordinator, groups):
    """Use actual Ascend hybrid spec groups, not the requested speculative method."""
    if getattr(coordinator, "skips_eagle_block_drop", None) is not False:
        return []
    full = {g["group_idx"] for g in groups if g["kind"] == "full_attention"}
    return sorted(
        {
            group
            for spec in getattr(coordinator, "attention_groups", ())
            if getattr(spec, "use_eagle", False)
            for group in spec.group_ids
            if group in full
        }
    )


def _track_surviving_copies(pool):
    """Remember physical removals that leave the same prefix in this BlockPool.

    The native emitter sees the full (hash, group) key immediately after pop,
    before truncation to a wire hash or a subsequent insertion. Never suppress
    vLLM's own events, or infer reference counts from repeated reuse notices.
    """
    retained = {}
    emit = getattr(pool, "_emit_block_removed_events", None)
    if not callable(emit):
        return retained

    @wraps(emit)
    def observed_emit(block_hashes):
        queue = pool.kv_event_queue
        start = len(queue)
        result = emit(block_hashes)
        try:
            if not start:
                retained.clear()
            # v0.30 emits one object per packed key. An unknown mapping or
            # event shape must never prevent a conservative invalidation.
            if len(queue) - start != len(block_hashes):
                return result
            # reset_prefix_cache replaces the map, so never cache its method.
            lookup = pool.cached_block_hash_to_block.get_one_block
            for pos, packed in enumerate(block_hashes, start):
                block = lookup(packed)
                if block is not None and not getattr(block, "is_null", False):
                    event = queue[pos]
                    # Event normalization can reorder the queue before drain.
                    retained[id(event)] = (event, packed)
        except Exception:
            # Host telemetry must not interrupt native cache eviction.
            retained.clear()
        return result

    pool._emit_block_removed_events = observed_emit
    return retained


def _same_gpu_removal(event, packed):
    if event.get("type") != "BlockRemoved" or event.get("medium") != "GPU":
        return False
    hashes = event.get("block_hashes")
    if not hashes or len(hashes) != 1:
        return False
    if isinstance(packed, bytes) and len(packed) > 4:
        raw, group = packed[:-4], int.from_bytes(packed[-4:], "big")
        if type(hashes[0]) is int:
            raw = int.from_bytes(raw[-8:], "big")
    elif isinstance(packed, tuple) and len(packed) == 2:
        raw, group = packed
    else:
        return False
    return event.get("group_idx") == group and hashes[0] == raw


def install_engine_state(
    scheduler, layout, *, start_server=True, port=None, converter=None, max_nodes=262144
):
    if getattr(scheduler, "_kvcompass_engine_registry", None) is not None:
        return scheduler._kvcompass_engine_registry
    offload = layout.get("engine_state_offload", False)
    offload_tiers = layout.get("engine_state_offload_tiers", False)
    dram = layout.get("engine_state_dram", False)
    if offload:
        validate_offload_connector(scheduler, layout)
        verifier = eagle_full_groups(scheduler.kv_cache_manager.coordinator, layout["groups"])
        if verifier:
            layout["cache_geometry"]["eagle_full_groups"] = verifier
    elif dram:
        from .dram_observer import describe_dram_connector, install_dram_observer

        layout["dram_connector"] = describe_dram_connector(scheduler, layout)
    elif scheduler.vllm_config.kv_transfer_config is not None:
        raise ValueError("engine state supports standalone local HBM only")
    if offload_tiers and not offload:
        raise ValueError("engine_state_offload_tiers requires engine_state_offload")
    if converter is None:
        from msgspec.structs import asdict

        def converter(event):
            # Named fields are stable across map/array wire formats. Keep binary hashes as bytes.
            return {"type": type(event).__struct_config__.tag, **asdict(event)}

    registry = EngineRegistry(layout, max_nodes=max_nodes)
    pools = {scheduler.kv_cache_manager.block_pool}
    pools.update(m.block_pool for m in scheduler.kv_cache_manager.coordinator.single_type_managers)
    if any(not pool.enable_kv_cache_events for pool in pools):
        raise ValueError("authoritative engine state requires native KV cache events on every pool")
    offload_tier_observer = None
    recovery = None
    if offload:
        from .receive_recovery import ReceiveRecovery

        recovery = registry.receive_recovery = ReceiveRecovery(registry, pools)
        observe_offload_admission(scheduler, registry)
        if layout.get("oscar_checkpoint_protocol"):
            from .oscar_observer import install_oscar_observer

            install_oscar_observer(scheduler, registry, start_thread=start_server)
        elif offload_tiers:
            from .offload_tier_observer import install_offload_tier_observer

            offload_tier_observer = install_offload_tier_observer(
                scheduler, registry, pools=pools, start_thread=start_server
            )
    cursors, retired = {}, {}
    surviving = {id(pool): _track_surviving_copies(pool) for pool in pools}

    def observe_pending():
        try:
            for pool in pools:
                if getattr(pool, "_kvcompass_event_adapter_errors", 0):
                    raise ValueError("sparse event adapter failed; registry cannot certify coverage")
                queue = pool.kv_event_queue
                previous, count = cursors.get(id(pool), (None, 0))
                first = count if previous is queue else 0
                if first > len(queue):
                    raise ValueError("native cache queue truncated outside the observed drain")
                if first < len(queue):
                    queued = queue[first:]
                    events = [converter(event) for event in queued]
                    retained = surviving[id(pool)]
                    skip = None
                    if retained:
                        skip = {
                            id(event)
                            for raw, event in zip(queued, events)
                            if (entry := retained.get(id(raw)))
                            and entry[0] is raw
                            and _same_gpu_removal(event, entry[1])
                        }
                        retained.clear()
                    if dram or offload_tiers:
                        for event in events:
                            if event["type"] == "AllBlocksCleared":
                                event["medium"] = "GPU"
                    if (recovery is not None and recovery.quarantine) or skip:
                        with registry.lock:
                            # Release quarantined IDs on physical removals before
                            # filtering the logical stream for both observers.
                            if recovery is not None and recovery.quarantine:
                                events = recovery.filter_events(events)
                            if skip:
                                registry.duplicate_gpu_removals += len(skip)
                                events = [event for event in events if id(event) not in skip]
                            registry.ingest(events)
                    else:
                        registry.ingest(events)
                    if offload_tier_observer is not None:
                        offload_tier_observer.observe_gpu_events(events)
                cursors[id(pool)] = (queue, len(queue))
        except Exception as exc:
            registry.fail(exc)

    if dram:
        sample_dram = install_dram_observer(scheduler.connector.scheduler_manager, registry, observe_pending)

    def sample():
        observe_pending()
        if dram:
            sample_dram()
        try:
            progress = request_progress(scheduler, retired)
        except Exception as exc:
            progress = dict(available=False, reason=type(exc).__name__ + ": " + str(exc))
        with registry.lock:
            registry.progress = progress

    take = scheduler.kv_cache_manager.take_events

    @wraps(take)
    def take_events(*args, **kwargs):
        observe_pending()
        return take(*args, **kwargs)

    schedule, update = scheduler.schedule, scheduler.update_from_output

    @wraps(schedule)
    def scheduled(*args, **kwargs):
        result = schedule(*args, **kwargs)
        sample()
        return result

    @wraps(update)
    def updated(*args, **kwargs):
        if (offload or dram) and registry.error is None:
            model_output = args[1] if len(args) > 1 else kwargs.get("model_runner_output")
            connector_output = getattr(model_output, "kv_connector_output", None)
            invalid = getattr(connector_output, "invalid_block_ids", None)
            if invalid:
                if recovery is None:
                    registry.fail(ValueError("connector reported invalid blocks during KV receive"))
                else:
                    recovery.begin()
                    try:
                        invalid_ids = tuple(invalid)
                    except Exception as exc:
                        recovery.abort(exc)
                    else:
                        recovery.note_waiting(scheduler, invalid_ids)
                        # Native failure handling owns requests, physical blocks
                        # and the client-visible error. Never retry in this hook.
                        try:
                            result = update(*args, **kwargs)
                            sample()
                        except BaseException as exc:
                            recovery.abort(exc)
                            raise
                        recovery.complete(invalid_ids)
                        return result
        result = update(*args, **kwargs)
        sample()
        return result

    scheduler.kv_cache_manager.take_events = take_events
    scheduler.schedule, scheduler.update_from_output = scheduled, updated
    for pool in pools:
        reset = pool.reset_prefix_cache

        def observed_reset(*args, _original=reset, **kwargs):
            result = _original(*args, **kwargs)
            observe_pending()
            return result

        pool.reset_prefix_cache = wraps(reset)(observed_reset)
    scheduler._kvcompass_engine_registry = registry
    sample()
    if start_server:
        if port is None:
            base = int(os.environ.get("KVCOMPASS_ENGINE_STATE_BASE_PORT", "7557"))
            port = base + layout["rank"]
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid engine state port")
        server = EngineStateServer(registry, port)
        server.start()
        scheduler._kvcompass_engine_state_server = server
        atexit.register(server.close)
        shutdown = scheduler.shutdown

        @wraps(shutdown)
        def closed(*args, **kwargs):
            try:
                if layout.get("oscar_checkpoint_protocol"):
                    registry.offload_tier_observer.close()
                return shutdown(*args, **kwargs)
            finally:
                if offload_tier_observer is not None:
                    offload_tier_observer.close()
                server.close()

        scheduler.shutdown = closed
    return registry
