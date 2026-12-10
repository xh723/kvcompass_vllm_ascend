"""Read local DRAM admission and eviction from vLLM Ascend 0.30's native CPU offload."""

from functools import wraps
from inspect import signature

from msgspec.structs import asdict

from .engine_state import DRAM_CONNECTOR_NAME, DRAM_CONNECTOR_REVISION
from .events import hash_id

CONNECTOR_MODULE = "kvcompass_ascend.dram_connector"
MANAGER_MODULE = "vllm.v1.simple_kv_offload.manager"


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


def describe_dram_connector(scheduler, layout):
    config = scheduler.vllm_config.kv_transfer_config
    connector = getattr(scheduler, "connector", None)
    manager = getattr(connector, "scheduler_manager", None)
    if (
        not _is_vllm_030_plus(layout)
        or config is None
        or config.kv_connector != DRAM_CONNECTOR_NAME
        or getattr(config, "kv_connector_module_path", None) != CONNECTOR_MODULE
        or config.kv_role != "kv_both"
        or type(connector).__module__ != CONNECTOR_MODULE
        or type(connector).__name__ != DRAM_CONNECTOR_NAME
        or type(manager).__module__ != MANAGER_MODULE
        or type(manager).__name__ != "SimpleCPUOffloadScheduler"
    ):
        raise ValueError("DRAM EngineState requires vLLM 0.30 KVCompassCPUOffloadConnector kv_both")

    if getattr(manager, "kv_event_medium", "CPU") != "CPU":
        raise ValueError("DRAM EngineState requires CPU offload medium, not disk storage")

    gpu_manager = scheduler.kv_cache_manager
    cpu_pool, cpu_config = manager.cpu_block_pool, manager.cpu_kv_cache_config
    if (
        manager._gpu_block_pool is not gpu_manager.block_pool
        or cpu_pool is gpu_manager.block_pool
        or not cpu_pool.enable_kv_cache_events
        or cpu_config.kv_cache_groups != manager.kv_cache_config.kv_cache_groups
        or type(cpu_config.num_blocks) is not int
        or cpu_config.num_blocks <= 0
        or cpu_config.num_blocks != manager.num_cpu_blocks
        or cpu_config.num_blocks != len(cpu_pool.blocks)
        or type(manager._expected_worker_count) is not int
        or manager._expected_worker_count != scheduler.vllm_config.parallel_config.world_size
        or manager._expected_worker_count <= 0
    ):
        raise ValueError("native DRAM layout or completion tracking differs from the GPU cache")
    params = tuple(signature(manager._process_store_completion).parameters)
    if params != ("gpu_block_ids", "cpu_block_ids", "block_meta"):
        raise ValueError("unsupported vLLM 0.30 native DRAM completion signature")
    return {
        "name": DRAM_CONNECTOR_NAME,
        "revision": DRAM_CONNECTOR_REVISION,
        "cpu_blocks": cpu_config.num_blocks,
    }


def install_dram_observer(manager, registry, observe_hbm):
    """Publish native CPU evictions and stores committed by every TP worker."""
    from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id, maybe_convert_block_hash

    pool = manager.cpu_block_pool
    complete = manager._process_store_completion
    take_events = pool.take_events
    previous, count = None, 0

    def sample():
        nonlocal previous, count
        if registry.error is not None:
            return
        try:
            queue = pool.kv_event_queue
            first = count if previous is queue else 0
            if first > len(queue):
                raise ValueError("native DRAM event queue truncated outside the observed drain")
            newly_buffered = []
            for event in queue[first:]:
                kind = type(event).__struct_config__.tag
                if kind == "BlockStored":
                    # vLLM 0.30 emits raw CPU BlockStored events directly from
                    # _process_store_completion, which can carry empty token_ids or
                    # unnormalized hybrid block_size. observed_complete publishes the
                    # authoritative normalized descriptors from registry.nodes instead.
                    continue
                if kind not in ("BlockRemoved", "AllBlocksCleared"):
                    raise ValueError(f"unsupported native DRAM pool event {kind!r}")
                newly_buffered.append({"type": kind, **asdict(event), "medium": "CPU"})
            registry.ingest(newly_buffered)
            previous, count = queue, len(queue)
        except Exception as exc:
            registry.fail(exc)

    @wraps(take_events)
    def observed_take_events():
        sample()
        return take_events()

    @wraps(complete)
    def observed_complete(gpu_block_ids, cpu_block_ids, block_meta=None):
        # Native completion releases its protective references to the GPU source blocks.
        # Read pending GPU descriptors and CPU evictions before losing those references.
        observe_hbm()
        sample()
        result = complete(gpu_block_ids, cpu_block_ids, block_meta)
        # Advance past raw BlockStored events appended by upstream completion.
        sample()
        if registry.error is not None:
            return result
        try:
            events = []
            secondary_map = getattr(pool, "cached_block_hashes_by_block", {})
            with registry.lock:
                for block_id in cpu_block_ids:
                    block = pool.blocks[block_id]
                    primary_hash = block.block_hash
                    if (
                        primary_hash is None
                        or pool.cached_block_hash_to_block.get_one_block(primary_hash) is None
                    ):
                        raise ValueError("completed native DRAM block is absent from the CPU lookup map")
                    local_hashes = [primary_hash, *secondary_map.get(block_id, ())]
                    for local_hash in local_hashes:
                        if pool.cached_block_hash_to_block.get_one_block(local_hash) is None:
                            raise ValueError("completed native DRAM hash is absent from the CPU lookup map")
                        group = get_group_id(local_hash)
                        block_hash = maybe_convert_block_hash(get_block_hash(local_hash))
                        found = registry.nodes.get((group, hash_id(block_hash)))
                        # The native connector can store sources outside our supported text namespace.
                        if found is None:
                            continue
                        events.append(
                            {
                                "type": "BlockStored",
                                "medium": "CPU",
                                "group_idx": group,
                                "block_hashes": [block_hash],
                                "parent_block_hash": found["parent"],
                                "token_ids": found["tokens"],
                                "block_size": len(found["tokens"]),
                            }
                        )
                registry.ingest(events)
        except Exception as exc:
            registry.fail(exc)
        return result

    pool.take_events = observed_take_events
    manager._process_store_completion = observed_complete
    return sample
