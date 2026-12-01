"""Execute the pinned native intrusive queue and BlockPool lifecycle, without tensors or an NPU."""

import random
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_hybrid_retention import source_class

from kvcompass_ascend.cache_replacement import (
    REPLACEMENT_CONTRACT,
    configure_cache_replacement,
    replacement_source_audit,
)


class Block:
    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_cnt = 0
        self.is_null = False
        self.pool = None
        self.block_hash = None
        self.prev_free_block = self.next_free_block = None

    def reset_hash(self):
        self.block_hash = None


def runtime(size=330):
    queue_cls = source_class(
        "kv_cache_utils.py",
        "FreeKVCacheBlockQueue",
        {key.split(".")[1] for key in REPLACEMENT_CONTRACT if key.startswith("FreeKVCacheBlockQueue.")},
        scope={"KVCacheBlock": Block},
    )
    pool_cls = source_class(
        "block_pool.py",
        "BlockPool",
        {key.split(".")[1] for key in REPLACEMENT_CONTRACT if key.startswith("BlockPool.")}
        | {"get_num_free_blocks", "get_usage", "_notify_reuse", "unpin_blocks", "evict_blocks"},
        scope={
            "BlockHashToBlockMap": dict,
            "AllBlocksCleared": lambda: "cleared",
            "logger": SimpleNamespace(info=lambda *a: None, warning=lambda *a: None),
        },
    )
    pool = pool_cls()
    pool.blocks = [Block(i) for i in range(size)]
    for block in pool.blocks:
        block.pool = pool
    pool.free_block_queue = queue_cls(pool.blocks)
    pool.null_block = pool.free_block_queue.popleft()
    pool.null_block.is_null, pool.null_block.ref_cnt = True, 1
    pool.num_gpu_blocks = size
    pool.enable_caching, pool.enable_kv_cache_events = True, True
    pool._reuse_watchers = {}
    pool.metrics_collector = None
    pool.kv_event_queue = []
    pool.cached_block_hash_to_block = {}
    pool.cached_block_hashes_by_block = {}

    def remove_hash(block):
        old = block.block_hash
        block.reset_hash()
        return [old] if old is not None else []

    pool._remove_cached_block_hashes = remove_hash
    pool._emit_block_removed_events = pool.kv_event_queue.extend
    groups = [{"kind": "full_attention"}, {"kind": "mamba"}]
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True, mamba_cache_mode="align"),
        vllm_config=SimpleNamespace(kv_transfer_config=None, speculative_config=None),
        kv_cache_manager=SimpleNamespace(
            block_pool=pool,
            coordinator=SimpleNamespace(
                single_type_managers=[SimpleNamespace(block_pool=pool), SimpleNamespace(block_pool=pool)]
            ),
        ),
    )
    return pool, scheduler, groups


def assert_invariants(pool):
    queue = pool.free_block_queue
    free = queue.get_all_free_blocks()
    expected = {b.block_id for b in pool.blocks if b.ref_cnt == 0 and not b.is_null}
    assert {b.block_id for b in free} == expected
    assert len(free) == len(expected) == queue.num_free_blocks == pool.get_num_free_blocks()
    assert all(b.ref_cnt >= 0 for b in pool.blocks)
    if hasattr(queue, "protected"):
        assert len(queue.protected) <= queue.capacity
        assert len(queue.priority_free_ids) == queue.priority.num_free_blocks
        assert queue.priority_free_ids <= queue.protected.keys()
        assert list(queue.iter_blocks_after(None)) == free


def test_native_default_preserves_the_original_queue_and_methods():
    pool, scheduler, groups = runtime()
    before = pool.free_block_queue, pool.touch, pool.reset_prefix_cache, pool._maybe_evict_cached_block
    assert configure_cache_replacement(scheduler, groups)["enabled"] is False
    assert before == (
        pool.free_block_queue,
        pool.touch,
        pool.reset_prefix_cache,
        pool._maybe_evict_cached_block,
    )


def test_replacement_observation_cannot_relabel_an_installed_queue():
    pool, scheduler, groups = runtime()
    configure_cache_replacement(scheduler, groups, "reuse_priority", 0.2)
    queue = pool.free_block_queue
    report = configure_cache_replacement(scheduler, groups, "reuse_priority", 0.2)
    assert report["enabled"] and report["protected_fraction"] == 0.2
    for mode, fraction in (("native", 0.2), ("reuse_priority", 0.4)):
        with pytest.raises(ValueError, match="initialized pool"):
            configure_cache_replacement(scheduler, groups, mode, fraction)
    assert pool.free_block_queue is queue


@pytest.mark.parametrize("mode", ["native", "reuse_priority"])
def test_reused_full_and_checkpoint_bundle_survives_cold_scan_only_with_candidate(mode):
    pool, scheduler, groups = runtime()
    configure_cache_replacement(scheduler, groups, mode)
    # 45 full pages + three recurrent endpoints; metadata only, not device state.
    document = pool.get_new_blocks(48)
    for index, block in enumerate(document):
        block.block_hash = ("document", index)
    pool.free_blocks(reversed(document))
    pool.touch(document)  # Native hit path, not a directory announcement.
    pool.free_blocks(reversed(document))
    for filler in range(8):
        blocks = pool.get_new_blocks(48)
        for index, block in enumerate(blocks):
            block.block_hash = (filler, index)
        pool.free_blocks(reversed(blocks))
        assert_invariants(pool)
    surviving = sum(b.block_hash == ("document", i) for i, b in enumerate(document))
    assert surviving == (48 if mode == "reuse_priority" else 0)
    assert pool.get_num_free_blocks() == 329 and all(b.ref_cnt == 0 for b in document)
    if mode == "reuse_priority":
        assert pool._kvcompass_replacement.snapshot()["protected_capacity"] == 65


def test_priority_blocks_are_all_allocatable_under_active_pressure_without_extra_references():
    pool, scheduler, groups = runtime(33)
    configure_cache_replacement(scheduler, groups, "reuse_priority")
    blocks = pool.get_new_blocks(4)
    for block in blocks:
        block.block_hash = block.block_id
    pool.free_blocks(blocks)
    pool.touch(blocks)
    pool.free_blocks(blocks)
    assert pool.get_num_free_blocks() == 32
    allocated = pool.get_new_blocks(32)
    assert len({b.block_id for b in allocated}) == 32
    assert all(b.ref_cnt == 1 for b in allocated) and pool.get_num_free_blocks() == 0
    assert pool._kvcompass_replacement.counters["priority_fallback_allocations"] == 4
    pool.free_blocks(allocated)
    assert_invariants(pool)


def test_shared_references_demotion_invalidation_and_reset_keep_native_lifecycle():
    pool, scheduler, groups = runtime(21)
    configure_cache_replacement(scheduler, groups, "reuse_priority")
    blocks = pool.get_new_blocks(6)
    for block in blocks:
        block.block_hash = block.block_id
    pool.free_blocks(blocks)
    pool.touch(blocks)
    pool.touch(blocks[:1])
    pool.free_blocks(blocks)
    assert blocks[0].ref_cnt == 1 and blocks[0] not in pool.free_block_queue.get_all_free_blocks()
    assert pool.reset_prefix_cache() is False
    pool.free_blocks(blocks[:1])
    queue = pool._kvcompass_replacement
    assert len(queue.protected) == 4 and queue.counters["capacity_demotions"] >= 2
    victim = next(iter(queue.protected.values()))
    pool.evict_blocks({victim.block_id})
    assert victim.block_id not in queue.protected and victim.block_hash is None
    assert_invariants(pool)
    assert pool.reset_prefix_cache() is True
    assert not queue.protected and queue.priority.num_free_blocks == 0
    assert all(b.block_hash is None for b in pool.blocks)
    assert_invariants(pool)


def test_reuse_watchers_still_fire_once_when_a_priority_block_is_actually_reallocated():
    pool, scheduler, groups = runtime(17)
    configure_cache_replacement(scheduler, groups, "reuse_priority")
    block = pool.get_new_blocks(1)[0]
    block.block_hash = "shared"
    pool.touch([block])
    pool.free_blocks([block])
    observed = []
    pool.unpin_blocks([block], lambda b: observed.append(b.block_id))
    assert observed == [] and block.ref_cnt == 0
    pool.get_new_blocks(16)
    assert observed == [block.block_id] and not pool._reuse_watchers


def test_randomized_native_allocate_hit_share_free_and_priority_queue_invariants():
    pool, scheduler, groups = runtime(65)
    configure_cache_replacement(scheduler, groups, "reuse_priority")
    rng = random.Random(707)
    references = []
    for step in range(2000):
        action = rng.randrange(3)
        if action == 0 and pool.get_num_free_blocks():
            blocks = pool.get_new_blocks(rng.randint(1, min(5, pool.get_num_free_blocks())))
            for block in blocks:
                block.block_hash = (step, block.block_id)
            references.extend(blocks)
        elif action == 1 and references:
            pool.free_blocks([references.pop(rng.randrange(len(references)))])
        else:
            candidates = [b for b in pool.blocks if b.block_hash is not None and not b.is_null]
            if candidates:
                block = rng.choice(candidates)
                pool.touch([block])
                references.append(block)
        assert_invariants(pool)
    pool.free_blocks(references)
    assert pool.get_num_free_blocks() == 64
    assert_invariants(pool)


@pytest.mark.parametrize("fault", ["method", "queue_method", "connector", "active_pool", "mixed_pool"])
def test_guard_refuses_before_mutating_native_queue_or_methods(fault):
    pool, scheduler, groups = runtime(33)
    before = pool.free_block_queue, pool.touch
    if fault == "method":
        pool.free_blocks = lambda blocks: None
    elif fault == "queue_method":
        type(pool.free_block_queue).append_n = lambda self, blocks: None
    elif fault == "connector":
        scheduler.vllm_config.kv_transfer_config = object()
    elif fault == "active_pool":
        pool.get_new_blocks(1)
    else:
        scheduler.kv_cache_manager.coordinator.single_type_managers[0].block_pool = object()
    with pytest.raises(ValueError):
        configure_cache_replacement(scheduler, groups, "reuse_priority")
    assert before == (pool.free_block_queue, pool.touch) and not hasattr(pool, "_kvcompass_replacement")


@pytest.mark.parametrize("fraction", [0, -0.1, 0.6, float("nan"), float("inf")])
def test_invalid_priority_budget_is_refused_without_changing_serving(fraction):
    pool, scheduler, groups = runtime()
    queue = pool.free_block_queue
    with pytest.raises(ValueError):
        configure_cache_replacement(scheduler, groups, "reuse_priority", fraction)
    assert pool.free_block_queue is queue


def test_preflight_replacement_contract_matches_actual_methods_before_model_load():
    report = replacement_source_audit(
        Path(__file__).resolve().parents[1] / "evidence/upstream_vllm_v0_30_0/vllm"
    )
    assert report["matches_pinned_contract"] and len(report["methods"]) == 14


def test_queue_cursors_and_failed_overallocation_preserve_both_intrusive_lists():
    pool, scheduler, groups = runtime(33)
    configure_cache_replacement(scheduler, groups, "reuse_priority")
    blocks = pool.get_new_blocks(5)
    for block in blocks:
        block.block_hash = block.block_id
    pool.free_blocks(blocks)
    pool.touch(blocks)
    pool.free_blocks(blocks)
    queue = pool.free_block_queue
    order = queue.get_all_free_blocks()
    for index in (0, len(order) - 1, len(order) - 3):
        assert list(queue.iter_blocks_after(order[index])) == order[index + 1 :]
    with pytest.raises(ValueError):
        queue.popleft_n(33)
    assert queue.get_all_free_blocks() == order
    assert_invariants(pool)


def test_null_padding_never_enters_priority_tracking_or_changes_null_reference_accounting():
    pool, scheduler, groups = runtime(17)
    configure_cache_replacement(scheduler, groups, "reuse_priority")
    pool.touch([pool.null_block] * 8)
    assert pool.null_block.ref_cnt == 9
    pool.free_blocks([pool.null_block] * 8)
    assert pool.null_block.ref_cnt == 1 and pool.get_num_free_blocks() == 16
    assert not pool._kvcompass_replacement.protected
