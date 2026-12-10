"""Native DRAM observation on vLLM 0.30 uses completed writes and independent eviction events."""

import sys
from threading import RLock
from types import SimpleNamespace as NS

import msgspec
import pytest

from kvcompass_ascend.dram_observer import (
    CONNECTOR_MODULE,
    MANAGER_MODULE,
    describe_dram_connector,
    install_dram_observer,
)
from kvcompass_ascend.engine_state import DRAM_CONNECTOR_NAME, DRAM_CONNECTOR_REVISION


class BlockStored(msgspec.Struct, tag=True):
    block_hashes: list[bytes]
    group_idx: int
    token_ids: list[int] = []
    block_size: int = 0
    medium: str = "CPU"


class BlockRemoved(msgspec.Struct, tag=True):
    block_hashes: list[bytes]
    group_idx: int
    medium: str = "GPU"


class AllBlocksCleared(msgspec.Struct, tag=True):
    pass


class NativePool:
    enable_kv_cache_events = True

    def __init__(self):
        self.kv_event_queue = []
        self.blocks = {8: NS(block_hash=(b"a", 1)), 9: NS(block_hash=(b"b", 0))}
        self.cache = {}
        self.cached_block_hashes_by_block = {8: {(b"s", 1)}}
        self.cached_block_hash_to_block = NS(get_one_block=self.cache.get)

    def take_events(self):
        events, self.kv_event_queue = self.kv_event_queue, []
        return events


class SimpleCPUOffloadScheduler:
    __module__ = MANAGER_MODULE
    _expected_worker_count = 2
    kv_event_medium = "CPU"

    def __init__(self, gpu_pool):
        self._gpu_block_pool = gpu_pool
        self.cpu_block_pool = NativePool()
        self.kv_cache_config = self.cpu_kv_cache_config = NS(kv_cache_groups=[object()])
        self.num_cpu_blocks = self.cpu_kv_cache_config.num_blocks = len(self.cpu_block_pool.blocks)

    def _process_store_completion(self, gpu_block_ids, cpu_block_ids, block_meta=None):
        for block_id in cpu_block_ids:
            block = self.cpu_block_pool.blocks[block_id]
            self.cpu_block_pool.cache[block.block_hash] = block
            for secondary in self.cpu_block_pool.cached_block_hashes_by_block.get(block_id, ()):
                self.cpu_block_pool.cache[secondary] = block
            # Mirror vLLM 0.30 emitting raw CPU BlockStored (possibly empty token_ids) into cpu_block_pool.
            self.cpu_block_pool.kv_event_queue.append(
                BlockStored([block.block_hash[0]], block.block_hash[1])
            )
        return gpu_block_ids


class KVCompassCPUOffloadConnector:
    __module__ = CONNECTOR_MODULE

    def __init__(self, scheduler_manager):
        self.scheduler_manager = scheduler_manager


@pytest.fixture
def native(monkeypatch):
    def raw_hash(block):
        return block[0]

    def group_id(block):
        return block[1]

    api = NS(get_block_hash=raw_hash, get_group_id=group_id, maybe_convert_block_hash=lambda raw: raw)
    monkeypatch.setitem(sys.modules, "vllm.v1.core.kv_cache_utils", api)
    gpu_pool = object()
    manager = SimpleCPUOffloadScheduler(gpu_pool)
    scheduler = NS(
        vllm_config=NS(
            kv_transfer_config=NS(
                kv_connector=DRAM_CONNECTOR_NAME,
                kv_connector_module_path=CONNECTOR_MODULE,
                kv_role="kv_both",
            ),
            parallel_config=NS(world_size=2),
        ),
        connector=KVCompassCPUOffloadConnector(manager),
        kv_cache_manager=NS(block_pool=gpu_pool),
    )
    events, hbm_observations = [], []
    registry = NS(
        layout={"vllm_version": "0.30.0+empty"},
        lock=RLock(),
        error=None,
        nodes={
            (1, "b:61"): {"parent": b"parent", "tokens": (1, 2)},
            (1, "b:73"): {"parent": b"parent", "tokens": (1,)},
        },
        ingest=events.extend,
    )
    registry.fail = lambda exc: setattr(registry, "error", str(exc))
    registry.layout["dram_connector"] = describe_dram_connector(scheduler, registry.layout)
    sample = install_dram_observer(manager, registry, lambda: hbm_observations.append(True))
    return NS(
        scheduler=scheduler,
        manager=manager,
        pool=manager.cpu_block_pool,
        events=events,
        hbm_observations=hbm_observations,
        registry=registry,
        sample=sample,
    )


def test_dram_store_publishes_primary_and_secondary_and_skips_raw_block_stored(native):
    native.sample()
    assert native.events == []
    assert native.manager._process_store_completion([2, 3], [8, 9], None) == [2, 3]
    assert native.hbm_observations == [True]
    assert native.registry.error is None
    assert native.events == [
        {
            "type": "BlockStored",
            "medium": "CPU",
            "group_idx": 1,
            "block_hashes": [b"a"],
            "parent_block_hash": b"parent",
            "token_ids": (1, 2),
            "block_size": 2,
        },
        {
            "type": "BlockStored",
            "medium": "CPU",
            "group_idx": 1,
            "block_hashes": [b"s"],
            "parent_block_hash": b"parent",
            "token_ids": (1,),
            "block_size": 1,
        },
    ]
    # Upstream raw BlockStored stays untouched in cpu_block_pool for native take_events().
    assert len(native.pool.take_events()) == 2
    native.sample()
    assert native.registry.error is None


def test_dram_eviction_uses_own_medium_and_does_not_drain_or_mutate_native_events(native):
    removed = BlockRemoved([b"a"], 1)
    cleared = AllBlocksCleared()
    native.pool.kv_event_queue.extend((removed, cleared))
    native.sample()
    assert native.pool.take_events() == [removed, cleared]
    assert removed.medium == "GPU"
    native.sample()
    assert native.events == [
        {"type": "BlockRemoved", "medium": "CPU", "group_idx": 1, "block_hashes": [b"a"]},
        {"type": "AllBlocksCleared", "medium": "CPU"},
    ]


def test_dram_validation_requires_cpu_medium_and_030_signature(native):
    native.manager.kv_event_medium = "STORAGE"
    with pytest.raises(ValueError, match="CPU offload medium"):
        describe_dram_connector(native.scheduler, native.registry.layout)
    native.manager.kv_event_medium = "CPU"

    native.manager._process_store_completion = lambda gpu_block_ids, cpu_block_ids: None
    with pytest.raises(ValueError, match="0.30 native DRAM completion signature"):
        describe_dram_connector(native.scheduler, native.registry.layout)


def test_dram_validation_requires_completion_from_every_parallel_worker(native):
    native.manager._expected_worker_count = 1
    with pytest.raises(ValueError, match="completion tracking"):
        describe_dram_connector(native.scheduler, native.registry.layout)


def test_dram_validation_contract_binds_actual_pool_size(native):
    assert native.registry.layout["dram_connector"] == {
        "name": DRAM_CONNECTOR_NAME,
        "revision": DRAM_CONNECTOR_REVISION,
        "cpu_blocks": 2,
    }
    native.manager.cpu_kv_cache_config.num_blocks += 1
    with pytest.raises(ValueError, match="native DRAM layout"):
        describe_dram_connector(native.scheduler, native.registry.layout)


@pytest.mark.parametrize(
    "name,module",
    [("SimpleCPUOffloadConnector", None), (DRAM_CONNECTOR_NAME, "other.module")],
)
def test_dram_validation_refuses_unverified_connector(native, name, module):
    config = native.scheduler.vllm_config.kv_transfer_config
    config.kv_connector = name
    config.kv_connector_module_path = module
    with pytest.raises(ValueError, match="requires vLLM 0.30 KVCompassCPUOffloadConnector"):
        describe_dram_connector(native.scheduler, native.registry.layout)
