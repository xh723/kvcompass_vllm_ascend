"""A failed receive must never bless an invalid block or poison later healthy views."""

import os
import time
from threading import Event, Thread
from types import SimpleNamespace as NS

import pytest
from test_engine_state import DirectClient
from test_offload_freshness import DRAM, SSD, gpu, media
from test_offload_tier_observer import _layout, _make_offload_scheduler
from test_shared_dram_only import bind

from kvcompass_ascend.engine_observer import install_engine_state
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery, hash_id
from kvcompass_ascend.index import ExactIndex
from kvcompass_ascend.readiness import assess


def test_readiness_distinguishes_guard_installation_load_plan_and_receive_recovery():
    guard = dict(applied=True, guarded_loads=0, rejected_plans=0)
    rec = dict(failures=0, rebuilds=0, revision=0, pending=False)
    row = dict(
        received_age_s=0.1, revision=10, registry=dict(offload_lookup_guard=guard, receive_recovery=rec)
    )
    status = dict(
        mode="active",
        pid=os.getpid(),
        started_at=time.time(),
        updated_at=time.time(),
        readiness={"ready": True},
        effective_active=True,
        engine_state_offload=True,
        engine_progress=[row],
    )
    assert assess(status)["passed"]
    assert not assess(status, require_guarded_load=True)["passed"]
    guard["guarded_loads"] = 1
    assert assess(status, require_guarded_load=True)["passed"]
    assert not assess(status, require_receive_recovery=True)["passed"]
    rec.update(failures=1, rebuilds=1, revision=11)
    assert not assess(status, require_receive_recovery=True)["passed"]
    row["revision"] = 11
    assert assess(status, require_receive_recovery=True)["passed"]
    row["received_age_s"] = 300
    assert not assess(status, require_receive_recovery=True)["passed"]


def key(raw, group=0):
    return raw + group.to_bytes(4, "big")


def event(raw, remove=False):
    return dict(
        type="BlockRemoved" if remove else "BlockStored",
        group_idx=0,
        medium="GPU",
        block_hashes=[raw],
        token_ids=[1, 2, 3, 4],
        block_size=4,
    )


def output(ids):
    return NS(kv_connector_output=NS(invalid_block_ids=ids))


def setup(cache, native=None, *, tiers=True):
    scheduler, pool = _make_offload_scheduler({})
    pool.cached_block_hash_to_block = NS(_cache=cache)
    if native is not None:
        scheduler.update_from_output = native
    layout = _layout(vllm_version="0.30.0", offload_tiers=tiers, ssd=tiers)
    registry = install_engine_state(scheduler, layout, start_server=False, converter=dict)
    obs = registry.offload_tier_observer
    if obs is not None:
        obs.store_scheduler.store.batch_get_key_info = lambda keys, flag: [SSD] * len(keys)
    return scheduler, pool, registry, obs


@pytest.mark.asyncio
async def test_dispose_first_fence_leases_then_resync_without_requests():
    cache = {key(b"a"): NS(block_id=1), key(b"b"): NS(block_id=7)}
    sentinel = object()

    def native(_, model):
        assert reg.request(dict(op="hello"))["coverage"] == "unavailable"
        # Native drops a valid-looking cache entry and mutates its output.
        cache.pop(key(b"a"))
        model.kv_connector_output.invalid_block_ids.clear()
        return sentinel

    scheduler, pool, reg, obs = setup(cache, native)
    gpu(obs, b"a")
    obs.poll_once()
    assert media(obs) == ["GPU", "SSD"]
    cfg = bind({i: _layout(i, vllm_version="0.30.0") for i in range(2)}, gamma_ssd_ms_per_token=0.01)
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    client = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(reg))
    await client.restore()
    before = client.revision
    assert discovery.ranks[0].nodes[(0, hash_id(b"a"))].media == {"GPU", "SSD"}
    gpu(obs, b"b")
    cache[key(b"c")] = NS(block_id=9)
    gpu(obs, b"c")
    obs.poll_once()
    old = reg.request(dict(op="snapshot"))
    assert scheduler.update_from_output(None, output({7})) is sentinel
    assert reg.error is None and reg.revision > old["revision"] > before
    assert reg.request(dict(op="page", snapshot_id=old["snapshot_id"]))["error"]
    assert set(reg.nodes) == {(0, hash_id(b"b")), (0, hash_id(b"c"))}
    assert media(obs, b"b") == [] and set(obs.tracked) == {(0, hash_id(b"c"))}
    assert media(obs, b"c") == ["GPU"]
    assert not obs.status()["healthy"]
    assert not obs.status()["per_group"]["0"]["query_results"]
    await client.poll()
    assert client.epoch == reg.epoch and client.revision == reg.revision
    assert discovery.fresh(0)
    assert discovery.counters["receive_recovery_resync"] == 1
    assert set(discovery.ranks[0].nodes) == set(reg.nodes)
    assert not discovery.ranks[0].nodes[(0, hash_id(b"b"))].media
    assert not discovery.shared_ssd_holders
    obs.store_scheduler.store.batch_get_key_info = lambda keys, flag: [DRAM] * len(keys)
    obs.poll_once()
    await client.poll()
    assert discovery.ranks[0].nodes[(0, hash_id(b"c"))].media == {"GPU", "CPU"}
    assert reg.request(dict(op="hello"))["registry"]["receive_recovery"]["rebuilds"] == 1


@pytest.mark.parametrize("raw", [b"a", 97])
def test_repeated_failures_duplicate_hash_and_reinsertion(raw):
    cache = {key(b"a"): {7: NS(block_id=7), 8: NS(block_id=8)}}
    scheduler, pool, reg, obs = setup(cache)
    gpu(obs, raw)
    for bid in [7, 9]:
        scheduler.update_from_output(None, output({bid}))
        pool.kv_event_queue.append(event(raw))
        scheduler.schedule()
        assert not reg.nodes[(0, hash_id(raw))]["media"] and not obs.tracked
    assert reg.receive_recovery.failures == reg.receive_recovery.rebuilds == 2
    assert reg.receive_recovery.status()["quarantined_keys"] == 1
    cache[key(b"a")] = NS(block_id=13)
    pool.kv_event_queue.extend([event(raw, remove=True), event(raw)])
    for _ in range(20):
        scheduler.update_from_output(None, output(set()))
    assert not reg.receive_recovery.quarantine
    assert reg.nodes[(0, hash_id(raw))]["media"] == ["GPU"]
    assert not reg.error


def test_removing_another_copy_does_not_reinstate_the_failed_block():
    copies = {7: NS(block_id=7), 8: NS(block_id=8)}
    scheduler, pool, reg, obs = setup({key(b"a"): copies})
    gpu(obs, b"a")
    scheduler.requests["failed"] = NS(
        status=NS(name="WAITING_FOR_REMOTE_KVS"), num_prompt_tokens=32768, num_computed_tokens=32256
    )
    scheduler.kv_cache_manager.get_block_ids = lambda rid: ((7,), (2, 8))
    scheduler.update_from_output(None, output({7}))
    assert reg.receive_recovery.last_waiting == [
        dict(prompt_tokens=32768, scheduled_tokens=32256, reported_blocks_by_group=[1, 0])
    ]
    copies.pop(8)
    copies[9] = NS(block_id=9)
    pool.kv_event_queue.extend([event(b"a", remove=True), event(b"a")])
    scheduler.schedule()
    assert reg.receive_recovery.quarantine and not media(obs) and not obs.tracked
    copies.pop(7)
    pool.kv_event_queue.extend([event(b"a", remove=True), event(b"a")])
    scheduler.schedule()
    assert not reg.receive_recovery.quarantine and media(obs) == ["GPU"]


@pytest.mark.asyncio
async def test_new_child_of_quarantined_parent_can_restore_without_false_parent_hit():
    cache = {key(b"a"): NS(block_id=7)}
    scheduler, pool, reg, obs = setup(cache)
    gpu(obs, b"a")
    scheduler.update_from_output(None, output({7}))
    reg.request(dict(op="snapshot"))
    cache[key(b"b")] = NS(block_id=9)
    pool.kv_event_queue.append(dict(event(b"b"), parent_block_hash=b"a"))
    scheduler.schedule()
    cfg = bind({i: _layout(i, vllm_version="0.30.0") for i in range(2)}, gamma_ssd_ms_per_token=0.01)
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    await EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(reg)).restore()
    assert discovery.fresh(0)
    assert not discovery.ranks[0].nodes[(0, hash_id(b"a"))].media
    assert discovery.ranks[0].nodes[(0, hash_id(b"b"))].media == {"GPU"}


def test_nonresident_ancestor_preserved_for_verified_child():
    cache = {key(b"a"): NS(block_id=7), key(b"b"): NS(block_id=4)}
    scheduler, pool, reg, _ = setup(cache, tiers=False)
    pool.kv_event_queue.extend([event(b"a"), dict(event(b"b"), parent_block_hash=b"a")])
    scheduler.schedule()
    scheduler.update_from_output(None, output({7}))
    assert reg.nodes[(0, hash_id(b"a"))]["media"] == []
    assert reg.nodes[(0, hash_id(b"b"))]["media"] == ["GPU"]
    assert reg.receive_recovery.kept_gpu == 1
    pool.kv_event_queue.append(dict(type="AllBlocksCleared"))
    scheduler.schedule()
    assert not reg.receive_recovery.quarantine


@pytest.mark.parametrize("raise_error", [False, True])
def test_late_query_cannot_repopulate_or_invalidate_new_view(raise_error):
    scheduler, pool, reg, obs = setup({key(b"a"): NS(block_id=3)})
    gpu(obs, b"a")
    entered, release = Event(), Event()

    def delayed(keys, flag):
        entered.set()
        assert release.wait(5)
        if raise_error:
            raise ValueError("late")
        return [SSD] * len(keys)

    obs.store_scheduler.store.batch_get_key_info = delayed
    worker = Thread(target=obs.poll_once)
    worker.start()
    try:
        assert entered.wait(5)
        scheduler.update_from_output(None, output({7}))
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and not obs.poll_errors
    assert media(obs) == ["GPU"] and not obs.status()["healthy"]


@pytest.mark.parametrize(
    "ids,cache", [({-1}, {}), ({True}, {}), ({1}, {b"bad": NS(block_id=1)}), ({4}, {key(b"a"): None})]
)
def test_invalid_authority_remains_closed(ids, cache):
    scheduler, pool, reg, _ = setup(cache)
    scheduler.update_from_output(None, output(ids))
    assert reg.request(dict(op="hello"))["coverage"] == "unavailable"
    assert "invalid blocks" in reg.error
    scheduler.update_from_output(None, output({1}))
    assert not reg.receive_recovery.rebuilds


def test_preserves_native_exceptions_and_unrelated_guard_errors():
    def native(*args):
        raise RuntimeError("native failed")

    scheduler, pool, reg, _ = setup({}, native)
    with pytest.raises(RuntimeError, match="native failed"):
        scheduler.update_from_output(None, output({1}))
    assert reg.error and not reg.receive_recovery.pending
    scheduler, pool, reg, _ = setup({})
    scheduler.kv_cache_manager.allocate_slots(NS(), 1, num_external_computed_tokens=1)
    scheduler.update_from_output(None, output({7}))
    assert "deferred cache admission" in reg.error and not reg.receive_recovery.failures
