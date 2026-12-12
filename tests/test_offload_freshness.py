"""External hints expire independently of HBM EngineState and can be relearned."""

import threading
import time
from types import SimpleNamespace as NS

import pytest
from test_offload_tier_observer import FakeKeyInfo, _layout, _make_offload_scheduler

from kvcompass_ascend.engine_observer import install_engine_state
from kvcompass_ascend.engine_state import EngineRegistry
from kvcompass_ascend.offload_keys import OffloadKeys
from kvcompass_ascend.offload_tier_observer import OffloadTierObserver

DRAM = FakeKeyInfo(1024, (1,), (100,))
SSD = FakeKeyInfo(1024, (2,), (0,))


def test_reset_reinstalls_full_hash_capture_on_replacement_map():
    scheduler, pool = _make_offload_scheduler({})

    def reset():
        pool.cached_block_hash_to_block = NS(insert=lambda key, block: None)
        pool.kv_event_queue.append(dict(type="AllBlocksCleared"))
        return True

    pool.reset_prefix_cache = reset
    pool.cached_block_hash_to_block = NS(insert=lambda key, block: None)
    install_engine_state(scheduler, _layout(), start_server=False, converter=dict)
    obs = scheduler._kvcompass_offload_tier_observer
    obs.store_scheduler.store.batch_get_key_info = lambda keys, flag: [DRAM] * len(keys)
    assert pool.reset_prefix_cache()
    assert len(obs._pools) == 1
    block_hash = bytes(range(32))
    pool.cached_block_hash_to_block.insert(block_hash + bytes(4), object())
    gpu(obs, int.from_bytes(block_hash[-8:], "big"))
    assert obs.poll_once()[0]["medium"] == "CPU"
    assert obs.unresolved_hash_skips == 0


def observer(**kwargs):
    scheduler, _ = _make_offload_scheduler({})
    pool = scheduler.connector.connector_scheduler
    pool.store_scheduler.store.batch_get_key_info = lambda keys, flag: [DRAM] * len(keys)
    return OffloadTierObserver(pool, pool.store_scheduler, EngineRegistry(_layout()), **kwargs)


def gpu(obs, block, *, remove=False):
    event = dict(
        type="BlockRemoved" if remove else "BlockStored",
        group_idx=0,
        medium="GPU",
        block_hashes=[block],
        token_ids=[1, 2, 3, 4],
        block_size=4,
    )
    obs.registry.ingest([event])
    obs.observe_gpu_events([event])


def media(obs, block=b"a"):
    return obs.registry.nodes[(0, "b:" + block.hex())]["media"]


@pytest.mark.parametrize("response", ["empty", "truncated", "exception"])
def test_failure_threshold_revokes_only_external_then_recovers(response):
    obs = observer(max_failures=3)
    gpu(obs, b"a")
    obs.poll_once()
    assert media(obs) == ["CPU", "GPU"]

    def broken(keys, flag):
        assert flag == 0
        if response == "exception":
            raise TimeoutError("metadata unavailable")
        return [] if response == "empty" else [DRAM]

    obs.store_scheduler.store.batch_get_key_info = broken
    for _ in range(2):
        assert not obs.poll_once()
        assert media(obs) == ["CPU", "GPU"]
    assert obs.poll_once()[0]["medium"] == "CPU"
    snapshot = obs.registry.request({"op": "hello"})
    status = snapshot["registry"]["offload_tier_observer"]
    assert snapshot["coverage"] == "complete" and media(obs) == ["GPU"]
    assert not status["healthy"] and status["consecutive_failures"] == 3
    assert status["empty_responses" if response == "empty" else "poll_errors"] == 3
    assert status["per_group"]["0"]["coverage"] == 0
    obs.store_scheduler.store.batch_get_key_info = lambda keys, flag: [SSD] * len(keys)
    obs.poll_once()
    assert media(obs) == ["GPU", "SSD"] and obs.status()["healthy"]
    assert obs.status()["per_group"]["0"]["coverage"] == 1


def test_metadata_query_never_falls_back_to_layerwise_sdk_default():
    obs = observer(max_failures=1)
    gpu(obs, b"a")
    obs.poll_once()
    assert media(obs) == ["CPU", "GPU"]
    backend = obs.store_scheduler
    backend.batch_get_key_info = lambda *a, **kw: pytest.fail("backend hides SSD-only keys")
    backend.store = NS(batch_get_key_info=lambda keys: pytest.fail("never use the SDK default"))
    obs.poll_once()
    status = obs.status()
    assert status["poll_errors"] == 1 and "flag=0" in status["last_error"]
    assert not status["healthy"] and media(obs) == ["GPU"]


def test_lazy_store_and_replacement_are_read_only_and_do_not_reuse_old_client():
    obs = observer()
    gpu(obs, b"a")
    backend = obs.store_scheduler
    backend._lazy_init = True
    backend._store_initialized = False
    assert not obs.poll_once()
    backend._store_initialized = True
    backend.store = None
    assert not obs.poll_once() and obs.status()["empty_responses"] == 2
    assert not obs.status()["healthy"]
    backend.store = NS(batch_get_key_info=lambda keys, flag: [SSD, DRAM])
    assert obs.poll_once()[0]["medium"] == "SSD"
    assert obs.status()["healthy"]


def test_ssd_shard_observation_alone_does_not_confirm_a_block():
    obs = observer()
    gpu(obs, b"a")
    obs.store_scheduler.store.batch_get_key_info = lambda keys, flag: [None, SSD]
    assert not obs.poll_once() and media(obs) == ["GPU"]
    group = obs.status()["per_group"]["0"]
    assert group["ssd_only_shards"] == 1 and group["ssd_with_gva_shards"] == 0
    assert group["query_results"] == {"unconfirmed": 1}


def test_ttl_per_block_despite_other_successful_queries():
    now = [0.0]
    obs = observer(batch_size=1, ttl_s=10, clock=lambda: now[0])
    gpu(obs, b"a")
    gpu(obs, b"b")
    obs.poll_once()
    now[0] = 6
    obs.poll_once()
    now[0] = 10
    obs.registry.request({"op": "hello"})
    assert media(obs) == ["GPU"] and media(obs, b"b") == ["CPU", "GPU"]
    assert obs.status()["per_group"]["0"]["coverage"] == 0.5
    assert obs.status()["oldest_evidence_age_s"] == 4


def test_unreadable_dram_address_never_overrides_ssd_rewarm():
    obs = observer()
    gpu(obs, b"a")
    unreadable = FakeKeyInfo(1024, (1, 2), (0, 0))
    obs.store_scheduler.store.batch_get_key_info = lambda keys, flag: [unreadable, DRAM]
    assert obs.poll_once()[0]["medium"] == "SSD"
    obs.store_scheduler.store.batch_get_key_info = lambda keys, flag: [FakeKeyInfo(1024, (1,), (0,)), DRAM]
    obs.poll_once()
    assert media(obs) == ["GPU"]


def test_watchdog_expires_a_stuck_query_and_ignores_late_reply():
    entered, release = threading.Event(), threading.Event()
    now = [0.0]
    obs = observer(poll_interval_s=0.02, ttl_s=0.1, clock=lambda: now[0])
    gpu(obs, b"a")
    obs.poll_once()

    def stalled(keys, flag):
        entered.set()
        assert release.wait(5)
        return [SSD] * len(keys)

    obs.store_scheduler.store.batch_get_key_info = stalled
    obs.start()
    try:
        assert entered.wait(2)
        now[0] = 1
        deadline = time.monotonic() + 2
        while obs.status()["timeouts"] == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert obs.status()["timeouts"] == 1 and media(obs) == ["GPU"]
        assert obs.registry.request({"op": "hello"})["coverage"] == "complete"
        assert not obs.poll_once()  # No concurrent query, no new timeout.
        obs.store_scheduler.store.batch_get_key_info = lambda keys, flag: []
        release.set()
        deadline = time.monotonic() + 2
        while obs.status()["empty_responses"] == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert obs.status()["empty_responses"] > 0
        assert obs.status()["polls_completed"] == 1 and media(obs) == ["GPU"]
    finally:
        release.set()
        obs.close()


def test_capacity_eviction_invalidates_inflight_reply_even_for_reinserted_key():
    obs = observer(max_tracked=1)
    gpu(obs, b"a")
    obs.poll_once()

    def replace(keys, flag):
        gpu(obs, b"b")
        gpu(obs, b"a")
        return [SSD] * len(keys)

    obs.store_scheduler.store.batch_get_key_info = replace
    assert not obs.poll_once()
    assert media(obs) == ["GPU"] and media(obs, b"b") == ["GPU"]
    assert obs.status()["capacity_evictions"] == 2
    assert obs.status()["confirmed"] == 0


def test_registry_pressure_clears_only_external_hints_and_rejects_cross_reset_reply():
    obs = observer()
    gpu(obs, b"a")
    obs.poll_once()
    gpu(obs, b"a", remove=True)
    obs.registry.max_token_ids = 7

    def overflow(keys, flag):
        gpu(obs, b"b")
        return [SSD] * len(keys)

    obs.store_scheduler.store.batch_get_key_info = overflow
    assert not obs.poll_once()
    assert obs.registry.error is None and obs.registry.token_ids == 4
    assert list(obs.registry.nodes) == [(0, "b:62")] and media(obs, b"b") == ["GPU"]
    assert obs.status()["capacity_resets"] == 1
    assert obs.status()["confirmed"] == 0
    result = obs.registry.request({"op": "poll", "after": 0})
    assert [
        e["medium"] for _, events in result["updates"] for e in events if e["type"] == "AllBlocksCleared"
    ] == ["CPU", "SSD"]


@pytest.mark.parametrize("batch", [1, 2, 8])
def test_resident_blocks_get_rechecked_amid_sustained_eviction_pressure(batch):
    obs = observer(batch_size=batch)
    gpu(obs, b"a")
    obs.poll_once()
    for i in range(batch * 2):
        block = bytes([i])
        gpu(obs, block)
        gpu(obs, block, remove=True)

    def no_longer_stored(keys, flag):
        return [None if "@61@" in k else DRAM for k in keys]

    obs.store_scheduler.store.batch_get_key_info = no_longer_stored
    for _ in range(12):
        for i in range(batch):
            gpu(obs, bytes([i]), remove=True)
        obs.poll_once()
    assert media(obs) == ["GPU"]


class HybridPool:
    tp_size, pp_size, put_step = 4, 1, 2
    model_name = ""
    vllm_config = NS(model_config=NS(model="/models/Qwen/"))
    kv_cache_group_families = ["default", "default"]
    kv_cache_config = NS(
        kv_cache_groups=[
            NS(kv_cache_spec=NS()),
            NS(kv_cache_spec=NS(kv_cache_specs={"a": NS(mamba_cache_mode="align")}), layer_names=["a"]),
        ]
    )

    def _generate_store_query_keys(self, hashes, include_layers=False, kv_cache_group_id=0):
        assert not include_layers
        return [
            [
                f"{self.model_name}@{kv_cache_group_id}@{tp}@{h.hex()}"
                for tp in range(self.tp_size // self.put_step)
            ]
            for h in hashes
        ]


def test_worker_key_geometry_normalizes_path_and_requires_every_mamba_tp_shard():
    layout = _layout()
    layout["tp_size"] = 4
    layout["groups"].append(dict(layout["groups"][0], group_idx=1, kind="mamba"))
    pool = HybridPool()
    keys = OffloadKeys(pool, layout)
    assert keys.for_group(0, [b"a"]) == [["Qwen@0@0@61", "Qwen@0@1@61"]]
    assert keys.for_group(1, [b"a"]) == [[f"Qwen@1@{i}@61" for i in range(4)]]
    assert pool.put_step == 2 and pool.model_name == ""
    client = NS(store=NS(batch_get_key_info=lambda keys, flag: [DRAM, DRAM, DRAM, None]))
    obs = OffloadTierObserver(pool, client, EngineRegistry(layout))
    obs.observe_gpu_events(
        [
            dict(
                type="BlockStored",
                group_idx=1,
                medium="GPU",
                block_hashes=[b"a"],
                token_ids=[1, 2, 3, 4],
                block_size=4,
            )
        ]
    )
    assert not obs.poll_once() and obs.status()["polls_completed"] == 1
    assert obs.status()["per_group"]["1"]["shards"] == 4
    client.store.batch_get_key_info = lambda keys, flag: [DRAM, DRAM, DRAM, SSD]
    assert obs.poll_once()[0]["medium"] == "SSD"
    pool.tp_mismatch = True
    with pytest.raises(ValueError, match="unsupported AscendStore"):
        OffloadKeys(pool, layout)
