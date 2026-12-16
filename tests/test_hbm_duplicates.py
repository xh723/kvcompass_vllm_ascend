"""Physical evictions, including partial aliases, are not necessarily logical removals."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from conftest import store
from test_engine_state import DirectClient
from test_offload_tier_observer import _layout, _make_offload_scheduler
from test_receive_recovery import key, output

from kvcompass_ascend.engine_observer import install_engine_state
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery, hash_id
from kvcompass_ascend.index import ExactIndex
from kvcompass_ascend.policy import RouterPolicy


def setup_pool(*, offload=False, truncated=False):
    """Use the audited map and emitter. Keep actual packed keys even for int wire hashes."""
    scheduler, pool = _make_offload_scheduler({})
    if not offload:
        scheduler.vllm_config.kv_transfer_config = None
    path = Path(__file__).parents[1] / "evidence/upstream_vllm_v0_30_0/vllm/v1/core/block_pool.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    classes = {c.name: c for c in tree.body if isinstance(c, ast.ClassDef)}
    emit = next(
        f for f in classes["BlockPool"].body if getattr(f, "name", None) == "_emit_block_removed_events"
    )
    mod = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            classes["BlockHashToBlockMap"],
            emit,
        ],
        type_ignores=[],
    )

    def wire(raw):
        return int.from_bytes(raw[-8:], "big") if truncated else raw

    api = dict(
        KVCacheBlock=NS,
        get_block_hash=lambda k: k[:-4],
        get_group_id=lambda k: int.from_bytes(k[-4:], "big"),
        maybe_convert_block_hash=wire,
        BlockRemoved=lambda **kw: dict(type="BlockRemoved", **kw),
    )
    exec(compile(ast.fix_missing_locations(mod), str(path), "exec"), api)
    pool.cached_block_hash_to_block = api["BlockHashToBlockMap"]()
    pool.medium = "GPU"
    pool._emit_block_removed_events = api[emit.name].__get__(pool)

    def take():
        events, pool.kv_event_queue = pool.kv_event_queue, []
        return events

    scheduler.kv_cache_manager.take_events = take
    layout = _layout(offload=offload, offload_tiers=offload, ssd=offload, vllm_version="0.30.0")
    reg = install_engine_state(scheduler, layout, start_server=False, converter=dict)
    return scheduler, pool, reg, wire


@pytest.mark.asyncio
@pytest.mark.parametrize("truncated", [False, True])
async def test_first_eviction_preserves_engine_and_api_last_eviction_retracts(cfg, truncated):
    scheduler, pool, reg, wire = setup_pool(truncated=truncated)
    cfg.group_modes, cfg.cuts = {0: "full"}, [4]
    cfg.engine_state_enabled, cfg.engine_contract = True, reg.contract
    disc = Discovery(cfg, ExactIndex(2), require_layout=True)
    sub = EngineStateSubscriber(cfg, disc, 0, client=DirectClient(reg))
    policy = RouterPolicy(cfg, disc)
    await sub.restore()
    raw = bytes(range(32))
    mapping = pool.cached_block_hash_to_block
    for bid in (1, 2):
        mapping.insert(key(raw), NS(block_id=bid))
    # A third notification is reuse, not an additional physical copy.
    for _ in range(3):
        pool.kv_event_queue.append(store([wire(raw)], range(4), size=4))
    take = scheduler.kv_cache_manager.take_events
    assert len(take()) == 3
    await sub.poll()
    assert policy.lookup(list(range(5)))[0] == [4, 0]

    for bid, depth in [(1, 4), (2, 0)]:
        mapping.pop(key(raw), bid)
        pool._emit_block_removed_events([key(raw)])
        scheduler.schedule()  # preview must not strip events from vLLM
        assert take() == [dict(type="BlockRemoved", block_hashes=[wire(raw)], group_idx=0, medium="GPU")]
        await sub.poll()
        assert policy.lookup(list(range(5)))[0] == [depth, 0]
        await sub.restore()
        assert disc.fresh(0) and policy.lookup(list(range(5)))[0] == [depth, 0]
    assert reg.request(dict(op="hello"))["registry"]["duplicate_gpu_removals"] == 1


def test_aliases_and_group_keys_use_full_post_pop_map_even_after_reset():
    scheduler, pool, reg, wire = setup_pool(offload=True, truncated=True)
    # A native reset replaces the map. An unrelated key has the same wire suffix.
    pool.cached_block_hash_to_block = type(pool.cached_block_hash_to_block)()
    mapping = pool.cached_block_hash_to_block
    a, b = b"a" * 32, b"b" * 32
    mapping.insert(key(a), NS(block_id=1))
    mapping.insert(key(b, 1), NS(block_id=2))
    mapping.insert(key(b"x" + b[1:]), NS(block_id=3))
    pool.kv_event_queue.append(store([wire(a), wire(b)], range(8), size=4))
    scheduler.schedule()
    pool._emit_block_removed_events([key(a), key(b)])
    scheduler.schedule()
    live, gone = (0, hash_id(wire(a))), (0, hash_id(wire(b)))
    assert reg.nodes[live]["media"] == ["GPU"] and not reg.nodes[gone]["media"]
    assert reg.offload_tier_observer.tracked[live]["in_gpu"]
    assert not reg.offload_tier_observer.tracked[gone]["in_gpu"]
    # Both a new insertion after the last removal and a stale map are insufficient proof.
    mapping.pop(key(a), 1)
    pool._emit_block_removed_events([key(a)])
    mapping.insert(key(a), NS(block_id=5))
    scheduler.schedule()
    assert not reg.nodes[live]["media"]


def test_physical_removals_still_release_receive_quarantine_in_order():
    scheduler, pool, reg, wire = setup_pool(offload=True)
    raw = b"a" * 32
    mapping = pool.cached_block_hash_to_block
    for bid in (1, 2, 3):
        mapping.insert(key(raw), NS(block_id=bid))
    admitted = store([wire(raw)], range(4), size=4)
    pool.kv_event_queue.append(admitted)
    scheduler.schedule()
    scheduler.update_from_output(None, output({2}))
    ident = (0, hash_id(raw))
    for bid in (1, 2):
        mapping.pop(key(raw), bid)
        pool._emit_block_removed_events([key(raw)])
        pool.kv_event_queue.append(admitted)
        scheduler.schedule()
        assert bool(reg.receive_recovery.quarantine) == (bid == 1)
        assert bool(reg.nodes[ident]["media"]) == (bid == 2)
        assert (ident in reg.offload_tier_observer.tracked) == (bid == 2)
    assert reg.error is None
