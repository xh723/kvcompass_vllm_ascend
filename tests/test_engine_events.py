"""Run unchanged upstream BlockPool event producers with lightweight cache objects."""

import ast
from pathlib import Path
from types import SimpleNamespace

import msgspec
import pytest
from conftest import store
from test_wire import upstream_classes

from kvcompass_ascend.engine_events import install_pool_event_adapter, split_stored_event
from kvcompass_ascend.events import decode_batch
from kvcompass_ascend.index import prefix_keys


def source_pool():
    original = upstream_classes()
    source = Path(__file__).parents[1] / "evidence/upstream_vllm_v0_30_0/vllm/v1/core/block_pool.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BlockPool")
    functions = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("cache_full_blocks", "_build_block_stored_event", "emit_cached_block_events")
    ]
    namespace = dict(
        BlockStored=original.BlockStored,
        logger=SimpleNamespace(debug=lambda *args: None),
        resolve_block_hashes=lambda hashes, unit, size: hashes[size // unit - 1 :: size // unit],
        maybe_convert_block_hash=lambda value: value,
        generate_block_hash_extra_keys=lambda request, start, end, mm: (None, mm),
        make_block_hash_with_group_id=lambda value, group: (value, group),
    )
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
        + functions,
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    exec(compile(module, str(source), "exec"), namespace)
    pool_type = type("SourcePool", (), {node.name: namespace[node.name] for node in functions})
    pool = pool_type()
    pool.enable_kv_cache_events = True
    pool.hash_block_size = 2
    pool.medium = "GPU"
    pool.kv_event_queue = []
    pool.actual_hashes = set()

    def insert(value, block, *, num_tokens):
        pool.actual_hashes.add(value)
        block.block_hash = value
        block.block_hash_num_tokens = num_tokens

    pool._insert_block_hash = insert
    pool.get_cached_block = lambda value, groups: (
        [object()] if (value, groups[0]) in pool.actual_hashes else None
    )
    api = SimpleNamespace(
        **{
            key: namespace[key]
            for key in ("resolve_block_hashes", "maybe_convert_block_hash", "generate_block_hash_extra_keys")
        },
        BlockStored=original.BlockStored,
        AllBlocksCleared=original.AllBlocksCleared,
    )
    return pool, api, original


def request_and_blocks(nulls=(True, False)):
    request = SimpleNamespace(
        all_token_ids=list(range(1, 9)), block_hashes=[10, 20, 30, 40], lora_request=None, session_id=None
    )
    blocks = [SimpleNamespace(is_null=is_null, block_hash=None) for is_null in nulls]
    return request, blocks


def wire_event(original, event):
    return decode_batch(
        msgspec.msgpack.encode(original.KVEventBatch(ts=1, events=[event], data_parallel_rank=0)), 0
    )[0]


def test_upstream_sparse_admission_is_split_and_discovers_only_real_checkpoint(discovery, cfg):
    request, blocks = request_and_blocks()
    pool, api, original = source_pool()
    # First demonstrate the actual upstream producer's null-block mismatch.
    pool.cache_full_blocks(request, blocks, 0, 2, 4, 1)
    raw = wire_event(original, pool.kv_event_queue[0])
    assert raw["block_hashes"] == [40] and len(raw["token_ids"]) == 8
    with pytest.raises(ValueError, match="token count"):
        discovery.apply(0, raw)

    pool, api, original = source_pool()
    request, blocks = request_and_blocks()
    install_pool_event_adapter(pool, {1}, api=api)
    pool.cache_full_blocks(request, blocks, 0, 2, 4, 1)
    event = pool.kv_event_queue[0]
    assert event.block_hashes == [40]
    assert event.parent_block_hash == 30 and event.token_ids == [7, 8] and event.block_size == 2
    assert pool.actual_hashes == {(40, 1)}  # Cache admission itself is unchanged.
    discovery.apply(0, wire_event(original, event))  # Works even before the attention evidence arrives.
    discovery.apply(0, store(hashes=(10, 20, 30, 40), tokens=tuple(range(1, 9))))
    keys = prefix_keys(request.all_token_ids, cfg.cuts, cfg.namespace)
    assert discovery.index.lookup(keys[8]) == 1
    assert discovery.index.lookup(keys[4]) == 0


@pytest.mark.parametrize("nulls,mask", [((True, True), None), ((False, False), [False, False])])
def test_empty_filtered_admission_has_no_false_event(nulls, mask):
    pool, api, _ = source_pool()
    request, blocks = request_and_blocks(nulls)
    install_pool_event_adapter(pool, {1}, api=api)
    pool.cache_full_blocks(request, blocks, 0, 2, 4, 1, block_mask=mask)
    assert pool.kv_event_queue == [] and pool.actual_hashes == set()


def test_reused_mamba_range_advertises_only_cached_group_hashes():
    pool, api, _ = source_pool()
    request, _ = request_and_blocks()
    pool.actual_hashes = {(40, 1), (20, 0)}
    install_pool_event_adapter(pool, {1}, api=api)
    pool.emit_cached_block_events(request, 2, 4, 1)
    assert [event.block_hashes for event in pool.kv_event_queue] == [[40]]
    assert pool.kv_event_queue[0].token_ids == [7, 8]
    assert pool.kv_event_queue[0].parent_block_hash == 30


def test_full_attention_producer_is_unchanged_and_install_is_idempotent():
    pool, api, _ = source_pool()
    request, blocks = request_and_blocks((False, False))
    install_pool_event_adapter(pool, {1}, api=api)
    wrapped = pool.cache_full_blocks
    install_pool_event_adapter(pool, {1}, api=api)
    assert pool.cache_full_blocks is wrapped
    pool.cache_full_blocks(request, blocks, 0, 2, 4, 0)
    event = pool.kv_event_queue[0]
    assert event.block_hashes == [20, 40] and event.token_ids == request.all_token_ids
    assert event.parent_block_hash is None and event.block_size == 4
    assert pool.actual_hashes == {(20, 0), (40, 0)}


def test_normalization_failure_clears_observation_without_changing_cache(caplog):
    pool, api, original = source_pool()
    request, blocks = request_and_blocks()

    def inconsistent(hashes, unit, size):
        return [111, 222]

    api.resolve_block_hashes = inconsistent  # Simulate an incompatible installed source/descriptor.
    install_pool_event_adapter(pool, {1}, api=api)
    pool.cache_full_blocks(request, blocks, 0, 2, 4, 1)
    assert pool.actual_hashes == {(40, 1)}
    assert isinstance(pool.kv_event_queue[0], original.AllBlocksCleared)
    assert pool._kvcompass_event_adapter_errors == 1
    assert "KVCOMPASS_EVENT_ADAPTER_ERROR" in caplog.text


def test_sparse_full_chain_runs_and_checkpoint_canonical_descriptor():
    _, _, original = source_pool()
    event = original.BlockStored(
        block_hashes=[10, 30, 40],
        parent_block_hash=None,
        token_ids=list(range(1, 9)),
        block_size=2,
        lora_id=None,
        medium="GPU",
        lora_name=None,
        group_idx=0,
        extra_keys=[None, None, None],
    )
    events = split_stored_event(event, {10: 2, 30: 6, 40: 8}, [10, 20, 30, 40], list(range(1, 9)), 2, False)
    assert [(e.block_hashes, e.parent_block_hash, e.token_ids) for e in events] == [
        ([10], None, [1, 2]),
        ([30, 40], 20, [5, 6, 7, 8]),
    ]
    checkpoint = msgspec.structs.replace(event, block_hashes=[40], block_size=8, extra_keys=[None])
    canonical = split_stored_event(checkpoint, {40: 8}, [10, 20, 30, 40], list(range(1, 9)), 2, True)[0]
    assert canonical.block_size == 2 and canonical.parent_block_hash == 30 and canonical.token_ids == [7, 8]


def test_hybrid_multi_block_size_checkpoint_alignment_omits_subblock_orphans_and_anchors_parents():
    """When full_attention.block_size = 3 * hash_block_size (e.g. 2304 vs 768), Mamba checkpoints
    must align to full_attention boundaries and link to real full_attention parents, never creating
    unresolvable sub-block orphans in EngineRegistry snapshots."""
    import asyncio

    from test_engine_state import DirectClient, layout

    from kvcompass_ascend.config import Config
    from kvcompass_ascend.engine_state import EngineRegistry, layout_contract
    from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
    from kvcompass_ascend.events import Discovery
    from kvcompass_ascend.index import ExactIndex
    from kvcompass_ascend.policy import RouterPolicy

    pool, api, original = source_pool()
    pool.hash_block_size = 2  # Scaled 3:1 ratio mirroring 2304 vs 768 (full=6, hash=2)

    # Add cache_partial_block mirroring upstream BlockPool behavior on sub-block Mamba checkpoints.
    def cache_partial_block(
        request, block, num_tokens, kv_cache_group_id, block_size, replace_existing_hashes=False
    ):
        idx = num_tokens // pool.hash_block_size - 1
        h = request.block_hashes[idx]
        if replace_existing_hashes and block.block_hash is not None:
            pool.kv_event_queue.append(
                original.BlockRemoved(block_hashes=[block.block_hash], medium="GPU", group_idx=kv_cache_group_id)
            )
        block.block_hash = h
        pool.actual_hashes.add((h, kv_cache_group_id))
        start = num_tokens - pool.hash_block_size
        parent = request.block_hashes[start // pool.hash_block_size - 1] if start else None
        pool.kv_event_queue.append(
            original.BlockStored(
                block_hashes=[h],
                parent_block_hash=parent,
                token_ids=request.all_token_ids[start:num_tokens],
                block_size=pool.hash_block_size,
                lora_id=None,
                medium="GPU",
                lora_name=None,
                extra_keys=[None],
                group_idx=kv_cache_group_id,
            )
        )
        return (h, kv_cache_group_id)

    pool.cache_partial_block = cache_partial_block
    install_pool_event_adapter(pool, {1}, checkpoint_alignment=6, api=api)

    # 12 tokens = 6 hash blocks (H0..H5), 2 full_attention blocks of size 6 (H2 @ 6, H5 @ 12).
    req = SimpleNamespace(
        all_token_ids=list(range(1, 13)),
        block_hashes=[10, 20, 30, 40, 50, 60],
        lora_request=None,
        session_id=None,
    )
    # 1. Full attention caches H2 (30, tokens 1..6) and H5 (60, tokens 7..12).
    full_blocks = [SimpleNamespace(is_null=False, block_hash=None) for _ in range(2)]
    pool.cache_full_blocks(req, full_blocks, 0, 2, 6, 0)

    # 2. Mamba partial checkpoints at non-aligned 8 (40) and 10 (50) must be dropped,
    #    while preserving BlockRemoved when replace_existing_hashes=True!
    mamba_blk = SimpleNamespace(is_null=False, block_hash=None)
    pool.cache_partial_block(req, mamba_blk, 8, 1, 6, replace_existing_hashes=False)
    pool.cache_partial_block(req, mamba_blk, 10, 1, 6, replace_existing_hashes=True)
    # Aligned partial checkpoint at 12 (60) must be rewritten to block_size=6, parent=30 (H2)!
    pool.cache_partial_block(req, mamba_blk, 12, 1, 6, replace_existing_hashes=True)

    # 3. Also verify emit_cached_block_events skips non-aligned 8/10 and anchors 12 to parent 30!
    q_before_reuse = len(pool.kv_event_queue)
    pool.emit_cached_block_events(req, 2, 6, 1)
    reuse_events = pool.kv_event_queue[q_before_reuse:]
    assert len(reuse_events) == 1
    assert reuse_events[0].block_hashes == [60]
    assert reuse_events[0].parent_block_hash == 30
    assert reuse_events[0].block_size == 6
    assert reuse_events[0].token_ids == list(range(7, 13))

    # 4. Feed all emitted events into EngineRegistry + EngineStateSubscriber.restore() -> zero orphan errors!
    rec = layout(0, "epoch-0")
    rec["groups"][0]["block_size"] = 6
    rec["groups"][1]["block_size"] = 2
    rec["cache_geometry"] = {"hash_block_size": 2, "scheduler_block_size": 6, "hit_alignment_tokens": 6}
    registry = EngineRegistry(rec)
    normalized = [wire_event(original, ev) for ev in pool.kv_event_queue]
    registry.ingest(normalized)
    # Neither 40 nor 50 should pollute registry.nodes as unreachable sub-block orphans.
    assert (1, "i:40") not in registry.nodes
    assert (1, "i:50") not in registry.nodes
    assert registry.nodes[(1, "i:60")]["parent"] == 30

    cfg = Config(
        workers=2,
        group_modes={0: "full", 1: "checkpoint"},
        cuts=[6, 12],
        cut_mode="observed",
        affinity_enabled=True,
        engine_state_enabled=True,
        engine_contract=layout_contract(rec),
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    disc = Discovery(cfg, ExactIndex(2), require_layout=True)
    sub = EngineStateSubscriber(cfg, disc, 0, client=DirectClient(registry))
    asyncio.run(sub.restore())
    assert disc.fresh(0)
    assert RouterPolicy(cfg, disc).lookup(list(range(1, 13)) + [999])[0] == [12, 0]

