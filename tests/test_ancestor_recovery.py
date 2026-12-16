"""Late tier confirmation must not poison healthy engine state or invent a hit."""

import asyncio
import time

import pytest
from conftest import remove, store
from test_engine_state import DirectClient
from test_offload_tier_observer import FakeKeyInfo, _layout, _make_offload_scheduler

from kvcompass_ascend.engine_observer import install_engine_state
from kvcompass_ascend.engine_state import EngineRegistry, EngineStateServer
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery, hash_id
from kvcompass_ascend.index import DRAM, NONE, SSD, ExactIndex
from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.policy import RouterPolicy

PARENT, CHILD = b"parent", b"child"
PROMPT = list(range(9))


def offload(cfg, *, ssd, layout=None):
    record = layout or _layout(ssd=ssd, vllm_version="0.30.0")
    cfg.group_modes = {
        g["group_idx"]: "full" if g["kind"] == "full_attention" else "checkpoint" for g in record["groups"]
    }
    block = record["groups"][0]["block_size"]
    cfg.cuts = [block, 2 * block]
    cfg.engine_state_enabled = cfg.engine_state_offload = cfg.cpu_enabled = True
    cfg.cpu_scope = "shared"
    cfg.gamma_ms_per_token = 0.002
    if ssd:
        cfg.ssd_enabled = True
        cfg.ssd_scope = "shared"
        cfg.gamma_ssd_ms_per_token = 0.02
    backing = {}
    scheduler, pool = _make_offload_scheduler(backing)
    registry = install_engine_state(scheduler, record, start_server=False, converter=dict)

    def push(*events):
        pool.kv_event_queue.extend(events)
        scheduler.schedule()
        assert registry.error is None

    def confirm(raw, tier, *, poll=True):
        info = FakeKeyInfo(1024, (1,), (4096,)) if tier == DRAM else FakeKeyInfo(1024, (2,), (0,))
        for tp in (0, 1):
            backing[f"m@g0@{raw.hex()}@tp{tp}"] = info
        if poll:
            scheduler._kvcompass_offload_tier_observer.poll_once()

    return registry, push, confirm


def check_snapshot(registry):
    """Check the wire data independently so an API-side workaround cannot hide a broken engine."""
    lease = registry.request(dict(op="snapshot"))
    assert lease["coverage"] == "complete"
    nodes = []
    while True:
        page = registry.request(dict(op="page", snapshot_id=lease["snapshot_id"], offset=len(nodes)))
        nodes.extend(page["nodes"])
        if page["done"]:
            break
        assert page["nodes"]
    assert len(nodes) == lease["nodes"]
    resolved = {None}
    while True:
        more = {node["hash"] for node in nodes if node["parent"] in resolved} - resolved
        if not more:
            break
        resolved.update(more)
    assert all(node["hash"] in resolved for node in nodes if node["media"])


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["threshold", "snapshot"])
async def test_delayed_dram_child_survives_compaction_until_parent_is_confirmed(cfg, trigger):
    registry, push, confirm = offload(cfg, ssd=False)
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    sub = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    policy = RouterPolicy(cfg, discovery)
    await sub.restore()
    chain = [PARENT, CHILD]
    if trigger == "threshold":
        chain.extend(f"block{i}".encode() for i in range(254))
    push(store(chain, range(4 * len(chain)), size=4))
    await sub.poll()
    push(remove(chain))
    await sub.poll()
    if trigger == "snapshot":
        # Only the engine compacts. The API may still have a usable parent until it restarts.
        check_snapshot(registry)
    confirm(CHILD, DRAM)
    check_snapshot(registry)
    await sub.poll()
    for _ in range(2):
        await sub.restore()
        assert discovery.fresh(0)
        assert policy.lookup(PROMPT)[0] == [0, 0]
    confirm(PARENT, DRAM)
    await sub.poll()
    assert policy.lookup(PROMPT) == ([8, 0], [DRAM, NONE])
    await sub.restore()
    assert policy.lookup(PROMPT) == ([8, 0], [DRAM, NONE])


def test_late_ssd_child_does_not_disable_active_on_loopback(cfg, tmp_path, unused_tcp_port):
    loop = asyncio.SelectorEventLoop()
    try:
        loop.run_until_complete(ssd_loopback(cfg, tmp_path, unused_tcp_port))
    finally:
        loop.close()


async def ssd_loopback(cfg, tmp_path, port):
    registry, push, confirm = offload(cfg, ssd=True)
    cfg.engine_state_base_port = port
    cfg.engine_state_period_s = 0.01
    runtime = InProcessRuntime(cfg, tmp_path / "journal", tmp_path / "status", {}, mode="active")
    runtime.client_verified = True
    runtime.policy.metrics_error = None
    discovery = runtime.discovery
    peer = EngineRegistry(_layout(rank=1, vllm_version="0.30.0"))
    await EngineStateSubscriber(cfg, discovery, 1, client=DirectClient(peer)).restore()
    progress = asyncio.Queue()
    sub = EngineStateSubscriber(
        cfg, discovery, 0, on_progress=lambda r, p: progress.put_nowait(p["revision"])
    )
    server = EngineStateServer(registry, port)
    server.start()
    task = asyncio.create_task(sub.run())

    async def check_active():
        # Even if there was no new revision, require a fresh successful poll after the mutation.
        while not progress.empty():
            progress.get_nowait()
        while await progress.get() < registry.revision:
            pass
        assert discovery.counters["engine_state_error"] == 0
        runtime.policy.metrics_at = time.monotonic()
        assert runtime.snapshot()["effective_active"]

    try:
        await asyncio.wait_for(check_active(), 2)
        push(store([PARENT, CHILD], PROMPT[:8], size=4))
        await asyncio.wait_for(check_active(), 2)
        assert runtime.policy.lookup(PROMPT)[0] == [8, 0]
        push(dict(type="AllBlocksCleared"))
        await asyncio.wait_for(check_active(), 2)
        confirm(CHILD, SSD)
        await asyncio.wait_for(check_active(), 2)
        check_snapshot(registry)
        assert runtime.policy.lookup(PROMPT)[0] == [0, 0]
        confirm(PARENT, DRAM)
        await asyncio.wait_for(check_active(), 2)
        assert runtime.policy.lookup(PROMPT) == ([8, 8], [SSD, SSD])
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        server.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_keys", [[["salt"], None], [None, ["image"]]])
async def test_filtered_range_does_not_leak_into_replay_or_break_restore(cfg, extra_keys):
    cfg.group_modes = {0: "full"}
    cfg.engine_state_enabled = True
    registry = EngineRegistry(_layout(offload=False, offload_tiers=False, ssd=False))
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    sub = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    await sub.restore()
    registry.ingest([store([PARENT, CHILD], PROMPT[:8], size=4, extra_keys=extra_keys)])
    await sub.poll()
    assert not discovery.ranks[0].nodes
    registry.ingest([store([b"suffix"], [8, 9, 10, 11], size=4, parent=CHILD)])
    check_snapshot(registry)
    await sub.restore()
    assert discovery.fresh(0) and not discovery.ranks[0].published
    registry.ingest([store([b"unrelated"], PROMPT[:4], size=4)])
    await sub.poll()
    assert RouterPolicy(cfg, discovery).lookup(PROMPT)[0] == [4, 0]


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke", [remove([CHILD]), dict(type="AllBlocksCleared", medium="GPU")])
async def test_delayed_parent_cannot_resurrect_revoked_child(cfg, revoke):
    cfg.group_modes = {0: "full"}
    cfg.engine_state_enabled = True
    registry = EngineRegistry(_layout(offload=False, offload_tiers=False, ssd=False))
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    sub = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    policy = RouterPolicy(cfg, discovery)
    await sub.restore()
    registry.ingest([store([CHILD], PROMPT[4:8], size=4, parent=PARENT)])
    check_snapshot(registry)
    registry.ingest([revoke, store([PARENT], PROMPT[:4], size=4)])
    await sub.poll()
    assert policy.lookup(PROMPT)[0] == [4, 0]
    await sub.restore()
    assert policy.lookup(PROMPT)[0] == [4, 0]


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_gpu", [True, False])
async def test_hybrid_cpu_child_can_use_another_groups_parent_descriptor(cfg, prior_gpu):
    layout = _layout(vllm_version="0.30.0")
    layout["mamba_cache_mode"] = "align"
    layout["cache_geometry"] = dict(hash_block_size=768, scheduler_block_size=2304, hit_alignment_tokens=2304)
    layout["groups"][0]["block_size"] = 2304
    layout["groups"].extend(dict(group_idx=g, kind="mamba", block_size=768) for g in (1, 2, 3))
    registry, push, confirm = offload(cfg, ssd=True, layout=layout)
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    sub = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    await sub.restore()
    if prior_gpu:
        push(store([PARENT, CHILD], range(4608), size=2304), dict(type="AllBlocksCleared"))
        await sub.poll()
        confirm(CHILD, DRAM)
    else:
        # No prior same-group descriptor exists in this case, even in an observer's private cache.
        registry.ingest([store([CHILD], range(2304, 4608), size=2304, parent=PARENT, medium="CPU")])
    check_snapshot(registry)
    await sub.poll()
    await sub.restore()
    push(store([b"m1", b"m2", PARENT], range(2304), group=1, size=768))
    await sub.poll()
    assert discovery.ranks[0].content[hash_id(CHILD)][1] == 4608
    await sub.restore()
    rank = discovery.ranks[0]
    assert rank.content[hash_id(CHILD)][1] == 4608
    assert "CPU" in rank.nodes[0, hash_id(CHILD)].media
    # The digest is recoverable. Groups 2 and 3 are still missing, so this cannot yield a hit.
    assert not rank.published
    assert RouterPolicy(cfg, discovery).lookup(list(range(4609)))[0] == [0, 0]


def recovery_counts(registry):
    return registry.request({"op": "hello"})["registry"]["ancestor_recovery"]


def test_repeated_polls_do_not_forget_a_needed_parent(cfg):
    registry, push, confirm = offload(cfg, ssd=True)
    push(store([PARENT, CHILD], PROMPT[:8], size=4), dict(type="AllBlocksCleared"))
    obs = registry.offload_tier_observer
    confirm(CHILD, SSD)
    for _ in range(obs.max_miss_polls + 3):
        obs.poll_once()
    assert recovery_counts(registry)["pending"] == 1
    assert not registry.nodes
    confirm(PARENT, DRAM)
    assert registry.nodes[0, hash_id(CHILD)]["media"] == ["SSD"]
    assert recovery_counts(registry)["promoted"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("ssd,child_tier", [(False, DRAM), (True, DRAM), (True, SSD)])
@pytest.mark.parametrize("child_first", [False, True])
async def test_parent_miss_and_child_confirmation_in_one_poll(cfg, ssd, child_tier, child_first):
    registry, push, confirm = offload(cfg, ssd=ssd)
    obs = registry.offload_tier_observer
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    sub = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    policy = RouterPolicy(cfg, discovery)
    chain = [PARENT, CHILD]
    push(store(chain, PROMPT[:8], size=4), remove(chain))
    await sub.restore()  # Compact the removed GPU descriptors.
    for _ in range(obs.max_miss_polls - 1):
        obs.poll_once()
    first = CHILD if child_first else PARENT
    obs.priority_queue[0, hash_id(first)] = None
    confirm(CHILD, child_tier)
    assert recovery_counts(registry)["pending"] == 1
    assert (0, hash_id(PARENT)) in obs.tracked
    await sub.poll()
    assert policy.lookup(PROMPT)[0][0] == 0
    confirm(PARENT, DRAM)
    assert recovery_counts(registry)["promoted"] == 1
    for sync in (sub.poll, sub.restore):
        await sync()
        assert discovery.fresh(0)
        depths, tiers = policy.lookup(PROMPT)
        assert (depths[0], tiers[0]) == (8, child_tier)


def test_threshold_keeps_missing_ancestor_chain_until_revoke(cfg):
    registry, push, confirm = offload(cfg, ssd=True)
    obs = registry.offload_tier_observer
    chain = [PARENT, b"middle", CHILD]
    push(store(chain, range(12), size=4), remove(chain))
    check_snapshot(registry)
    for _ in range(obs.max_miss_polls - 1):
        obs.poll_once()
    confirm(CHILD, SSD)
    # The grandparent may next be polled independently of the parent.
    obs.batch_size = 1
    obs.priority_queue[0, hash_id(PARENT)] = None
    obs.poll_once()
    assert len(obs.tracked) == 3
    assert not registry.nodes
    obs.batch_size = 3
    obs.store_scheduler.store.state.clear()
    obs.poll_once()
    assert recovery_counts(registry)["pending"] == 0
    assert not obs.tracked and not obs.status()["confirmed"]


def test_capacity_reset_during_ingest_can_already_have_removed_misses(cfg):
    registry, push, confirm = offload(cfg, ssd=True)
    obs = registry.offload_tier_observer
    for raw in (PARENT, b"x", b"y"):
        push(store([raw], PROMPT[:4], size=4), remove([raw]))
    check_snapshot(registry)
    for _ in range(obs.max_miss_polls - 1):
        obs.poll_once()
    registry.max_nodes = 1
    # Confirm two roots in the same batch that retires PARENT. Re-entering
    # reset_for_capacity under the registry lock forgets PARENT first.
    confirm(b"x", DRAM, poll=False)
    confirm(b"y", SSD)
    assert registry.error is None and not registry.nodes
    assert obs.status()["capacity_resets"] == 1
    assert not obs.status()["confirmed"]
    assert len(obs.tracked) == obs.max_tracked == 1
    assert (0, hash_id(PARENT)) not in obs.tracked


@pytest.mark.parametrize("reset", ["ttl", "receive", "all"])
def test_pending_external_claim_is_not_revived_across_fences(cfg, reset):
    registry, push, confirm = offload(cfg, ssd=True)
    obs = registry.offload_tier_observer
    now = [0.0]
    obs.clock = lambda: now[0]
    push(store([PARENT, CHILD], PROMPT[:8], size=4), dict(type="AllBlocksCleared"))
    confirm(CHILD, SSD)
    assert recovery_counts(registry)["pending"] == 1
    if reset == "ttl":
        now[0] += obs.ttl_s
        obs.expire_due()
    elif reset == "receive":
        with registry.lock:
            registry.rebuild_after_receive(set())
    else:
        clear = [dict(type="AllBlocksCleared")]
        registry.ingest(clear)
        obs.observe_gpu_events(clear)
    assert recovery_counts(registry)["pending"] == 0
    push(store([PARENT], PROMPT[:4], size=4))
    assert set(registry.nodes) == {(0, hash_id(PARENT))}
    assert recovery_counts(registry)["promoted"] == 0


@pytest.mark.parametrize("limit", ["max_nodes", "max_token_ids"])
def test_coordinated_capacity_drop_allows_reconfirmation_without_losing_hbm(cfg, limit):
    registry, push, confirm = offload(cfg, ssd=True)
    push(store([PARENT, CHILD], PROMPT[:8], size=4), dict(type="AllBlocksCleared"))
    push(store([b"live"], range(10, 14), size=4))
    original = getattr(registry, limit)
    setattr(registry, limit, 1 if limit == "max_nodes" else 4)
    confirm(CHILD, SSD)
    counts = recovery_counts(registry)
    assert not counts["pending"] and not counts["pending_token_ids"] and counts["capacity_drops"] == 1
    assert set(registry.nodes) == {(0, hash_id(b"live"))}
    assert registry.offload_tier_observer.status()["confirmed"] == 0
    assert registry.offload_tier_observer.status()["capacity_resets"] == 0
    setattr(registry, limit, original)
    push(store([PARENT], PROMPT[:4], size=4))
    assert (0, hash_id(CHILD)) not in registry.nodes
    registry.offload_tier_observer.poll_once()
    assert registry.nodes[0, hash_id(CHILD)]["media"] == ["SSD"]


def test_pending_stores_replay_once_in_order_and_only_for_live_media():
    registry = EngineRegistry(_layout())
    registry.ingest(
        [
            store([CHILD], PROMPT[4:8], size=4, parent=PARENT, medium=tier)
            for tier in ("SSD", "GPU", "CPU", "GPU")
        ]
    )
    assert registry.revision == 0
    assert recovery_counts(registry)["pending_token_ids"] == 4
    registry.ingest([remove([CHILD], medium="SSD"), dict(type="AllBlocksCleared", medium="CPU")])
    before = registry.revision
    registry.ingest([store([PARENT], PROMPT[:4], size=4), remove([CHILD])])
    changes = registry.request(dict(op="poll", after=before))["updates"]
    assert [(e["type"], e["block_hashes"], e["medium"]) for _, batch in changes for e in batch] == [
        ("BlockStored", [PARENT], "GPU"),
        ("BlockStored", [CHILD], "GPU"),
        ("BlockRemoved", [CHILD], "GPU"),
    ]
    assert not registry.nodes[0, hash_id(CHILD)]["media"]
    check_snapshot(registry)


def test_reverse_chain_resolves_iteratively_without_ghost_ancestors():
    registry = EngineRegistry(_layout())
    count = 1200
    registry.ingest([store([i], [i] * 4, size=4, parent=i - 1) for i in reversed(range(1, count))])
    assert recovery_counts(registry)["pending"] == count - 1 and not registry.nodes
    registry.ingest([store([0], [0] * 4, size=4)])
    assert registry.error is None and len(registry.nodes) == count
    assert registry.token_ids == count * 4
    assert recovery_counts(registry)["promoted"] == count - 1
    assert not registry.awaits_descriptor(hash_id(0))
    changes = registry.request(dict(op="poll", after=0))["updates"]
    assert [e["block_hashes"][0] for _, batch in changes for e in batch] == list(range(count))


@pytest.mark.asyncio
async def test_cross_group_clear_revisits_full_chain_after_parent_tier_changes(cfg):
    layout = _layout(vllm_version="0.30.0")
    layout["mamba_cache_mode"] = "align"
    layout["cache_geometry"] = dict(hash_block_size=2, scheduler_block_size=2, hit_alignment_tokens=2)
    layout["groups"][0]["block_size"] = 2
    layout["groups"].append(dict(group_idx=1, kind="mamba", block_size=2))
    registry, _, _ = offload(cfg, ssd=True, layout=layout)
    cfg.cuts = [2, 4, 6, 8]
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    sub = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient(registry))
    await sub.restore()
    # Group 1 skips endpoint 2. Its early descriptor for 3 makes 4 resolvable
    # before the full chain has a valid 2, so insertion order differs from depth.
    for event in (
        store([1], [0, 1], medium="CPU"),
        store([3, 4], [4, 5, 6, 7], parent=2, medium="SSD"),
        store([3], [2, 3, 4, 5], parent=1, size=4, group=1, medium="CPU"),
        store([4], [6, 7], parent=3, group=1, medium="SSD"),
        store([2], [2, 3], parent=1, medium="SSD"),
    ):
        registry.ingest([event])
        await sub.poll()
    assert discovery.ranks[0].ssd_published
    # Clearing both CPU entries can visit endpoint 4 via the sparse group
    # before the invalidation through the full chain reaches endpoint 3.
    registry.ingest([dict(type="AllBlocksCleared", medium="CPU")])
    await sub.poll()
    for refresh in (False, True):
        if refresh:
            await sub.restore()
        state = discovery.ranks[0]
        assert not state.published and not state.ssd_published
        assert not discovery.shared_ssd_holders
        assert state.nodes[0, hash_id(4)].effective_tier == NONE


def test_capacity_drop_cannot_cancel_same_poll_replacement_lease(cfg):
    registry, push, confirm = offload(cfg, ssd=True)
    obs = registry.offload_tier_observer
    now = [0.0]
    obs.clock = lambda: now[0]
    push(store([PARENT, CHILD], PROMPT[:8], size=4), dict(type="AllBlocksCleared"))
    confirm(CHILD, DRAM)
    assert recovery_counts(registry)["pending"] == 1
    registry.max_nodes = 2
    push(store([b"filler"], [9] * 4, size=4), remove([b"filler"]))
    # One poll confirms the missing parent and moves the child from CPU to SSD.
    # Capacity pressure during parent insertion must not discard the new SSD lease.
    backing = obs.store_scheduler.store.state
    for tp in (0, 1):
        backing[f"m@g0@{PARENT.hex()}@tp{tp}"] = FakeKeyInfo(1024, (1,), (4096,))
    confirm(CHILD, SSD)
    assert registry.nodes[0, hash_id(CHILD)]["media"] == ["SSD"]
    now[0] += obs.ttl_s
    obs.expire_due()
    assert registry.error is None
    assert not any(node["media"] for node in registry.nodes.values())
    assert not recovery_counts(registry)["pending"]
