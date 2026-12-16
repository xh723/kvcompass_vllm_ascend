"""Real loopback metadata protocol, atomic restore, epoch/layout checks and host progress."""

import asyncio
import copy
from types import SimpleNamespace as NS

import pytest
from conftest import remove, store

from kvcompass_ascend.engine_observer import install_engine_state, request_progress
from kvcompass_ascend.engine_state import (
    EngineRegistry,
    EngineStateServer,
    contract_digest,
    layout_contract,
    validate_contract,
)
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber, StateClient
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import ExactIndex
from kvcompass_ascend.policy import RouterPolicy


def layout(rank=0, epoch="engine-0"):
    return dict(
        rank=rank,
        engine_epoch=epoch,
        dp_size=2,
        tp_size=4,
        groups=[
            dict(group_idx=0, kind="full_attention", block_size=2),
            dict(group_idx=1, kind="mamba", block_size=2),
        ],
        cache_geometry=dict(hash_block_size=2, scheduler_block_size=2, hit_alignment_tokens=2),
        enable_prefix_caching=True,
        mamba_cache_mode="align",
        model_identity=dict(model="test-native", dtype="bf16", quantization=None),
        cache_replacement=dict(policy="native", enabled=False, protected_fraction=0.2),
    )


def replacement_layout(policy, fraction, *, rank=0):
    record = layout(rank=rank)
    record["cache_replacement"] = dict(
        policy=policy, enabled=policy == "reuse_priority", protected_fraction=fraction
    )
    return record


class DirectClient:
    def __init__(self, registry):
        self.registry = registry

    async def call(self, body):
        response = self.registry.request(body)
        if response.get("error"):
            raise ValueError(response["error"])
        return response

    def close(self):
        pass


def cached(discovery):
    return RouterPolicy(discovery.cfg, discovery).lookup([1, 2, 3, 4, 5])[0]


def test_replacement_contract_distinguishes_effective_settings(cfg):
    native = layout_contract(replacement_layout("native", 0.2))
    priority = layout_contract(replacement_layout("reuse_priority", 0.2))
    larger_budget = layout_contract(replacement_layout("reuse_priority", 0.4))
    assert native == layout_contract(replacement_layout("native", 0.4))
    assert native["replacement"] == {"policy": "native", "protected_fraction": None}
    assert priority["replacement"] == {"policy": "reuse_priority", "protected_fraction": 0.2}
    assert len({contract_digest(c) for c in (native, priority, larger_budget)}) == 3
    for contract in (native, priority, larger_budget):
        validate_contract(contract, cfg)
    with pytest.raises(ValueError, match="regenerate"):
        validate_contract(dict(native, schema="engine-layout-v1", replacement="native"), cfg)
    with pytest.raises(ValueError, match="protected fraction"):
        invalid = dict(policy="reuse_priority", protected_fraction=True)
        validate_contract(dict(priority, replacement=invalid), cfg)


@pytest.mark.parametrize(
    "replacement",
    [
        None,
        dict(mode="native"),
        dict(policy="native", enabled=True),
        dict(policy="reuse_priority", enabled=True),
        dict(policy="reuse_priority", enabled=True, protected_fraction=0.6),
    ],
)
def test_layout_requires_actual_replacement_observation(replacement):
    with pytest.raises(ValueError, match="replacement"):
        layout_contract(dict(layout(), cache_replacement=replacement))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pin,first_policy,second_fraction,error",
    [
        (True, "native", 0.2, "configured contract"),
        (False, "native", 0.2, "different actual layouts"),
        (False, "reuse_priority", 0.4, "different actual layouts"),
    ],
)
async def test_subscriber_refuses_mismatched_replacement(cfg, pin, first_policy, second_fraction, error):
    first = EngineRegistry(replacement_layout(first_policy, 0.2))
    second = EngineRegistry(replacement_layout("reuse_priority", second_fraction, rank=1))
    if pin:
        cfg.engine_contract = first.contract
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    await EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(first)).restore()
    with pytest.raises(ValueError, match=error):
        await EngineStateSubscriber(cfg, discovery, 1, client=DirectClient(second)).restore()
    assert discovery.fresh(0) and not discovery.fresh(1)


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [4, 1024])
async def test_incremental_churn_stays_bounded_without_clearing_rank(cfg, capacity):
    cfg.group_modes = {0: "full"}
    cfg.max_nodes_per_rank = capacity
    record = layout()
    record["groups"] = record["groups"][:1]
    registry = EngineRegistry(record, max_nodes=1)
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    await subscriber.restore()

    for block in range(100, 400):
        events = [remove([block - 1]), store((block,), (block, block))]
        registry.ingest(events)
        await subscriber.poll()
        rank = discovery.ranks[0]
        assert discovery.fresh(0) and len(registry.nodes) == 1
        assert len(rank.nodes) <= cfg.max_nodes_per_rank
        assert len(rank.content) <= cfg.max_nodes_per_rank
        assert len(rank.evidence) == len(rank.key_depths) == 1
        policy = RouterPolicy(cfg, discovery)
        assert policy.lookup([block, block, 0])[0] == [2, 0]
        assert policy.lookup([block - 1, block - 1, 0])[0] == [0, 0]

    assert discovery.counters["metadata_descriptors_reclaimed"] > 0
    assert discovery.counters["metadata_capacity_clear"] == 0
    assert discovery.counters["snapshot_restored"] == 1
    await subscriber.restore()
    assert RouterPolicy(cfg, discovery).lookup([399, 399, 0])[0] == [2, 0]


@pytest.mark.asyncio
async def test_late_child_recovers_ancestor_pruned_at_api_limit(cfg):
    cfg.group_modes = {0: "full"}
    cfg.max_nodes_per_rank = 2
    record = layout()
    record["groups"] = record["groups"][:1]
    registry = EngineRegistry(record)
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    await subscriber.restore()
    registry.ingest([store((10,), (1, 2))])
    await subscriber.poll()
    registry.ingest([remove([10]), store((11,), (6, 7)), store((12,), (8, 9))])
    await subscriber.poll()
    assert (0, "i:10") not in discovery.ranks[0].nodes
    assert (0, "i:10") in registry.nodes

    registry.ingest([remove([11, 12]), store((20,), (3, 4), parent=10)])
    await subscriber.poll()
    state = discovery.ranks[0]
    assert discovery.fresh(0) and discovery.counters["snapshot_restored"] == 2
    assert not state.nodes[0, "i:10"].media and "i:20" in state.content
    assert cached(discovery) == [0, 0]
    registry.ingest([store((10,), (1, 2))])
    await subscriber.poll()
    assert cached(discovery) == [4, 0]
    assert discovery.counters["metadata_capacity_clear"] == 0


@pytest.mark.asyncio
async def test_compaction_keeps_ancestors_referenced_by_resident_hybrid_groups(cfg):
    cfg.max_nodes_per_rank = 4
    registry = EngineRegistry(layout())
    registry.ingest([store(), store((20,), (3, 4), group=1, parent=10)])
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    await subscriber.restore()
    assert cached(discovery) == [4, 0]

    registry.ingest([remove([10]), store((30,), (5, 6))])
    await subscriber.poll()
    registry.ingest([remove([30]), store((40,), (7, 8))])
    await subscriber.poll()
    state = discovery.ranks[0]
    assert not state.nodes[0, "i:10"].media and state.nodes[1, "i:20"].media == {"GPU"}
    assert "i:10" in state.content and "i:30" not in state.content
    assert cached(discovery) == [0, 0]
    assert discovery.counters["metadata_descriptors_reclaimed"] == 1
    assert discovery.counters["snapshot_restored"] == 1

    registry.ingest([store((10,), (1, 2))])
    await subscriber.poll()
    assert cached(discovery) == [4, 0]
    await subscriber.restore()
    assert cached(discovery) == [4, 0]


@pytest.mark.asyncio
async def test_snapshot_recovers_live_prefix_after_all_pub_history_is_lost(cfg):
    cfg.engine_state_enabled = True
    registry = EngineRegistry(layout(), log_entries=1)
    registry.ingest([store(), store(group=1)])
    for value in range(20):
        registry.ingest([remove([999 + value])])
    assert registry.request(dict(op="poll", after=0))["error"] == "revision_gap"
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    await subscriber.restore()
    assert discovery.fresh(0) and cached(discovery) == [4, 0]
    assert discovery.ranks[0].coverage == "complete"
    discovery.clear_rank(0, "metadata_capacity_clear")
    assert not discovery.fresh(0)
    await subscriber.restore()
    assert cached(discovery) == [4, 0]  # No inference or new BlockStored is required to learn it back.


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["omitted", "pinned_model", "peer_layout"])
async def test_unverified_or_mismatched_layout_never_enables_hybrid_affinity(cfg, fault):
    cfg.engine_state_enabled = True
    registry = EngineRegistry(layout())
    registry.ingest([store(), store(group=1)])
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    if fault == "omitted":
        cfg.group_modes = {0: "full"}
    elif fault == "pinned_model":
        cfg.engine_contract = layout_contract(layout())
        cfg.engine_contract["model_identity"]["model"] = "different-weights"
    else:
        discovery.ranks[1].layout_verified = True
        discovery.ranks[1].contract = {"different": True}
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    with pytest.raises(ValueError):
        await subscriber.restore()
    assert not discovery.fresh(0) and cached(discovery) == [0, 0]


@pytest.mark.asyncio
async def test_snapshot_is_private_until_last_delta_has_been_applied(cfg):
    cfg.engine_state_enabled = True
    registry = EngineRegistry(layout())
    registry.ingest([store(), store(group=1)])
    entered, resume = asyncio.Event(), asyncio.Event()

    class Delayed(DirectClient):
        async def call(self, body):
            response = await super().call(body)
            if body["op"] == "page":
                entered.set()
                await resume.wait()
            return response

    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=Delayed(registry))
    task = asyncio.create_task(subscriber.restore())
    await entered.wait()
    assert not discovery.fresh(0) and cached(discovery) == [0, 0]
    registry.ingest([remove([20], group=1)])
    resume.set()
    await task
    assert discovery.fresh(0) and cached(discovery) == [2, 0]
    assert subscriber.revision == registry.revision


@pytest.mark.asyncio
async def test_epoch_change_discards_old_holders_and_reads_new_empty_state(cfg):
    cfg.engine_state_enabled = True
    client = DirectClient(EngineRegistry(layout()))
    client.registry.ingest([store(), store(group=1)])
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=client)
    await subscriber.restore()
    assert cached(discovery) == [4, 0]
    client.registry = EngineRegistry(layout(epoch="new-engine"))
    await subscriber.restore()
    assert discovery.fresh(0) and cached(discovery) == [0, 0]
    assert discovery.ranks[0].engine_epoch == "new-engine"


def test_real_loopback_server_and_client_validate_rank_and_protocol(cfg, unused_tcp_port):
    loop = asyncio.SelectorEventLoop()
    try:
        loop.run_until_complete(loopback_scenario(cfg, unused_tcp_port))
    finally:
        loop.close()


async def loopback_scenario(cfg, unused_tcp_port):
    cfg.engine_state_base_port = unused_tcp_port
    registry = EngineRegistry(layout())
    server = EngineStateServer(registry, unused_tcp_port)
    server.start()
    client = StateClient(cfg, 0)
    try:
        hello = await client.call(dict(op="hello"))
        assert hello["contract_sha256"] == contract_digest(layout_contract(layout()))
        with pytest.raises(ValueError, match="epoch_changed"):
            await client.call(dict(op="poll", epoch="obsolete", after=0))
        assert (await client.call(dict(op="poll", after=0)))["caught_up"]
    finally:
        client.close()
        server.close()
    assert not server.thread.is_alive()


def test_registry_retains_removed_ancestors_without_advertising_them():
    registry = EngineRegistry(layout())
    registry.ingest([store(), store(group=1), remove([10])])
    registry.compact()
    assert registry.nodes[(0, "i:10")]["media"] == []
    assert registry.nodes[(0, "i:20")]["media"] == ["GPU"]
    registry.ingest([remove([20]), remove([10, 20], group=1)])
    registry.compact()
    assert not registry.nodes


def test_registry_fails_closed_on_capacity_or_ambiguous_state():
    registry = EngineRegistry(layout(), max_nodes=1)
    registry.ingest([store()])
    assert registry.request(dict(op="hello"))["coverage"] == "unavailable"
    other = EngineRegistry(layout())
    other.ingest([store()])
    other.ingest([store(hashes=(20,), tokens=(8, 9), parent=10)])
    assert "ambiguous" in other.error


def test_host_observer_preserves_native_drain_calls_and_subtracts_inflight(monkeypatch):
    calls = []

    class Pool:
        enable_kv_cache_events = True

        def __init__(self):
            self.kv_event_queue = []

        def reset_prefix_cache(self):
            self.kv_event_queue.append(dict(type="AllBlocksCleared"))
            return True

    pool = Pool()

    class Manager:
        block_pool = pool
        coordinator = NS(single_type_managers=[NS(block_pool=pool)])

        def take_events(self):
            calls.append("take")
            result, pool.kv_event_queue = pool.kv_event_queue, []
            return result

    class Scheduler:
        vllm_config = NS(kv_transfer_config=None)
        kv_cache_manager = Manager()

        def __init__(self):
            request = NS(request_id="r", num_prompt_tokens=5, num_computed_tokens=4, num_in_flight_tokens=2)
            self.requests, self.running = {"r": request}, [request]

        def schedule(self):
            calls.append("schedule")
            pool.kv_event_queue.extend([store(), store(group=1)])
            return "scheduled"

        def update_from_output(self):
            self.requests["r"].num_in_flight_tokens = 0
            return self.kv_cache_manager.take_events()

    scheduler = Scheduler()
    registry = install_engine_state(scheduler, layout(), start_server=False, converter=copy.deepcopy)
    assert registry.progress["requests"][0]["remaining_prefill_tokens"] == 3
    assert scheduler.schedule() == "scheduled"
    assert len(scheduler.update_from_output()) == 2
    assert calls == ["schedule", "take"]
    assert registry.progress["requests"][0]["remaining_prefill_tokens"] == 1
    assert registry.revision == 1  # No double consumption at drain and post-update.
    scheduler.requests.clear()
    scheduler.running.clear()
    assert request_progress(scheduler, {"previous": {"r"}})["retired_request_ids"] == ["r"]
    assert pool.reset_prefix_cache() is True
    assert not registry.nodes
    assert len(scheduler.kv_cache_manager.take_events()) == 1
    scheduler.requests["r"] = NS(num_in_flight_tokens=0)

    def bad_progress(*args):
        raise RuntimeError("optional observer unavailable")

    monkeypatch.setattr("kvcompass_ascend.engine_observer.request_progress", bad_progress)
    assert scheduler.schedule() == "scheduled"
    assert registry.progress["available"] is False
    assert len(scheduler.update_from_output()) == 2
    assert calls == ["schedule", "take", "take", "schedule", "take"]
    scheduler.requests.clear()
    with pytest.raises(KeyError):
        scheduler.update_from_output()


def test_progress_tombstone_keeps_preemption_evidence_after_request_removal():
    retired = {}
    request = NS(
        request_id="r",
        num_prompt_tokens=100,
        num_computed_tokens=90,
        num_in_flight_tokens=10,
        num_preemptions=2,
    )
    scheduler = NS(requests={"r": request}, running=[request])
    current = request_progress(scheduler, retired)
    assert current["requests"][0]["computed_tokens"] == 80
    assert current["preempted_request_ids"] == ["r"]
    scheduler.requests, scheduler.running = {}, []
    finished = request_progress(scheduler, retired)
    assert finished["retired_request_ids"] == finished["preempted_request_ids"] == ["r"]


def test_registry_descriptor_token_budget_is_bounded_and_fails_closed():
    registry = EngineRegistry(layout(), max_token_ids=3)
    registry.ingest([store()])
    assert registry.request(dict(op="hello"))["coverage"] == "unavailable"
    assert "token budget" in registry.error


@pytest.mark.asyncio
async def test_live_transport_error_invalidates_then_restores_without_backend_traffic(cfg):
    cfg.engine_state_enabled, cfg.engine_state_period_s = True, 0.001
    registry = EngineRegistry(layout())
    registry.ingest([store(), store(group=1)])
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    failed, unblock = asyncio.Event(), asyncio.Event()

    class Interrupted(DirectClient):
        requests = 0
        broken = False

        async def call(self, body):
            self.requests += 1
            if self.requests == 5:
                self.broken = True
                failed.set()
                raise TimeoutError("test transport disconnected")
            if self.broken:
                await unblock.wait()
            return await super().call(body)

    client = Interrupted(registry)
    task = asyncio.create_task(EngineStateSubscriber(cfg, discovery, 0, client=client).run())
    try:
        await asyncio.wait_for(failed.wait(), 2)
        assert not discovery.fresh(0) and cached(discovery) == [0, 0]
        assert discovery.ranks[0].error is not None
        unblock.set()
        for _ in range(1000):
            if discovery.fresh(0):
                break
            await asyncio.sleep(0.001)
        assert discovery.fresh(0) and cached(discovery) == [4, 0]
        assert registry.revision == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_snapshot_prunes_unreachable_orphans_instead_of_poisoning_restore(cfg):
    """Unreachable GPU or external orphans must never cause snapshot restore loops."""
    rec = layout()
    rec["engine_state_offload"] = True
    rec["engine_state_offload_tiers"] = True
    cfg.engine_state_enabled = True
    cfg.engine_state_offload = True
    cfg.cpu_enabled = True
    cfg.cpu_scope = "shared"
    cfg.gamma_ms_per_token = 0.002
    cfg.engine_contract = layout_contract(rec)

    registry = EngineRegistry(rec)
    # Valid root-connected hybrid chain (10 -> 20) + unreachable GPU orphan (999 with missing parent 888).
    registry.ingest(
        [
            store((10, 20), (1, 2, 3, 4), group=0),
            store((20,), (3, 4), group=1, parent=10),
            store((999,), (9, 9), group=1, parent=888),
        ]
    )
    # Direct external CPU orphan with missing parent 499 must be skipped before entering nodes/log.
    rev_before = registry.revision
    registry.ingest([dict(store((500,), (5, 5), group=0, parent=499), medium="CPU")])
    assert registry.orphans_skipped == 1
    assert (0, "i:500") not in registry.nodes
    assert registry.revision == rev_before

    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    # Snapshot compaction prunes unreachable GPU orphan (1, 999) cleanly instead of crashing commit_snapshot!
    await subscriber.restore()
    assert discovery.fresh(0)
    assert discovery.ranks[0].error is None
    assert registry.orphans_pruned == 1
    assert (1, "i:999") not in registry.nodes
    assert cached(discovery) == [4, 0]

