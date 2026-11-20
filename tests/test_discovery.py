import random
import time

import pytest
from conftest import remove, store

from kvcompass_ascend.config import Config, latency_cuts
from kvcompass_ascend.index import DRAM, ExactIndex, prefix_keys
from kvcompass_ascend.policy import RouterPolicy, parse_load_metrics


def cached(discovery, cfg, tokens=(1, 2, 3, 4)):
    key = prefix_keys(list(tokens), [len(tokens)], cfg.namespace)[len(tokens)]
    return discovery.index.lookup(key)


def test_all_groups_required_and_sparse_checkpoint(discovery, cfg):
    discovery.apply(0, store())
    assert cached(discovery, cfg) == 0
    # Only the state at token 4 exists. No state at token 2 is required.
    discovery.apply(0, store(hashes=(20,), tokens=(3, 4), parent=10, group=1))
    assert cached(discovery, cfg) == 1
    discovery.heartbeat(0)
    assert RouterPolicy(cfg, discovery).lookup([1, 2, 3, 4, 9])[0] == [4, 0]


def test_missing_parent_never_invents_prefix(discovery, cfg):
    discovery.apply(0, store(hashes=(20,), tokens=(3, 4), parent=10))
    discovery.apply(0, store(hashes=(20,), tokens=(3, 4), parent=10, group=1))
    assert cached(discovery, cfg) == 0
    discovery.apply(0, store(hashes=(10,), tokens=(1, 2)))
    assert cached(discovery, cfg) == 1


def test_ancestor_eviction_invalidates_descendants_and_can_recover(discovery, cfg):
    discovery.apply(0, store())
    discovery.apply(0, store(group=1))
    assert cached(discovery, cfg) == 1
    discovery.apply(0, remove([10]))
    assert cached(discovery, cfg) == 0
    discovery.apply(0, store(hashes=(10,), tokens=(1, 2)))
    assert cached(discovery, cfg) == 1


def test_checkpoint_ancestor_eviction_preserves_later_state(discovery, cfg):
    discovery.apply(0, store())
    discovery.apply(0, store(group=1))
    discovery.apply(0, remove([10], group=1))
    assert cached(discovery, cfg) == 1
    discovery.apply(0, remove([20], group=1))
    assert cached(discovery, cfg) == 0


def test_multiple_holders_clear_independently(discovery, cfg):
    for rank in (0, 1):
        discovery.apply(rank, store())
        discovery.apply(rank, store(group=1))
    assert cached(discovery, cfg) == 5
    discovery.clear_rank(0)
    assert cached(discovery, cfg) == 4
    discovery.clear_rank(1)
    assert cached(discovery, cfg) == 0


def test_cpu_copy_is_not_exclusive_demotion(discovery, cfg):
    cfg.cpu_enabled = True
    for group in (0, 1):
        discovery.apply(0, store(group=group))
        discovery.apply(0, store(group=group, medium="CPU"))
    assert cached(discovery, cfg) == 1
    discovery.apply(0, remove([10], medium="GPU"))
    assert cached(discovery, cfg) == DRAM
    discovery.apply(0, remove([10], medium="CPU"))
    assert cached(discovery, cfg) == 0


@pytest.mark.parametrize(
    "extra",
    [{"extra_keys": [["salt"]]}, {"lora_name": "adapter"}, {"locality": "REMOTE"}, {"medium": "STORAGE"}],
)
def test_incompatible_cache_not_indexed(discovery, cfg, extra):
    event = store()
    event.update(extra)
    discovery.apply(0, event)
    discovery.apply(0, store(group=1))
    assert cached(discovery, cfg) == 0


def test_unknown_group_disables_affinity_for_rank(discovery, cfg):
    discovery.apply(0, store())
    discovery.apply(0, store(group=1))
    discovery.heartbeat(0)
    discovery.apply(0, store(group=7))
    assert not discovery.fresh(0)
    assert RouterPolicy(cfg, discovery).lookup([1, 2, 3, 4, 9])[0] == [0, 0]


def test_stale_event_stream_and_ttl(discovery, cfg):
    discovery.apply(0, store())
    discovery.apply(0, store(group=1))
    discovery.ranks[0].last_sync = time.monotonic() - cfg.event_ttl_s - 1
    assert RouterPolicy(cfg, discovery).lookup([1, 2, 3, 4, 9])[0] == [0, 0]
    discovery.ranks[0].reset_at -= cfg.metadata_ttl_s + 1
    discovery.ranks[0].last_sync = time.monotonic() - cfg.metadata_ttl_s - 1
    discovery.expire()
    assert cached(discovery, cfg) == 0


def test_bad_event_shape_rejected(discovery):
    with pytest.raises(ValueError):
        discovery.apply(0, store(tokens=(1,)))
    with pytest.raises(ValueError):
        discovery.apply(0, store(tokens=(-1, 2, 3, 4)))
    with pytest.raises(ValueError):
        discovery.apply(0, {"type": "BlockRemoved", "block_hashes": [10], "medium": "GPU"})


def test_random_eviction_matches_independent_residency_oracle(discovery, cfg):
    rng = random.Random(20261119)
    present = {g: set() for g in (0, 1)}
    # Descriptors are learned and retained, but tensor residency changes independently.
    for g in (0, 1):
        discovery.apply(0, store(group=g))
        present[g].update([10, 20])
    for _ in range(500):
        group, hash_value = rng.randrange(2), rng.choice([10, 20])
        if rng.randrange(2):
            present[group].add(hash_value)
            discovery.apply(
                0,
                store(
                    hashes=(hash_value,),
                    tokens=(1, 2) if hash_value == 10 else (3, 4),
                    parent=None if hash_value == 10 else 10,
                    group=group,
                ),
            )
        else:
            present[group].discard(hash_value)
            discovery.apply(0, remove([hash_value], group=group))
        expected = int({10, 20} <= present[0] and 20 in present[1])
        assert cached(discovery, cfg) == expected


def test_keys_are_incremental_and_namespaced():
    one = prefix_keys([1, 2, 3, 4], [4], "a")[4]
    two = prefix_keys([1, 2, 3, 4], [2, 4], "a")[4]
    assert one == two
    assert one != prefix_keys([1, 2, 3, 4], [4], "b")[4]
    assert one != prefix_keys([1, 2, 3, 5], [4], "a")[4]


def test_distance_levels_are_aligned():
    assert latency_cuts(100, 0.1, 64, 3) == [1024, 1536, 2048]
    assert latency_cuts(0, 0.1, 64, 3) == [256, 512, 1024]


def test_config_requires_runtime_groups():
    cfg = Config(affinity_enabled=True)
    with pytest.raises(ValueError):
        cfg.validate()


def test_exact_index_slots():
    index = ExactIndex(4)
    index.set(100, 0, 1)
    index.set(100, 3, 2)
    assert index.lookup(100) == 129
    index.set(100, 0, 0)
    assert index.lookup(100) == 128


def metrics(workers=2):
    return "\n".join(
        f'{name}{{model_name="qwen3.8",engine="{r}"}} 0'
        for name in ("vllm:num_requests_running", "vllm:num_requests_waiting")
        for r in range(workers)
    )


def test_loaded_holder_can_lose_to_idle_nonholder(discovery, cfg):
    discovery.apply(0, store())
    discovery.apply(0, store(group=1))
    discovery.heartbeat(0)
    policy = RouterPolicy(cfg, discovery)
    policy.update_metrics(metrics())
    assert policy.decide([1, 2, 3, 4, 9]).rank == 0
    policy.waiting[0] = 10
    assert policy.decide([1, 2, 3, 4, 9]).rank == 1


def test_capacity_price_belief_and_reservation_cleanup(discovery, cfg):
    policy = RouterPolicy(cfg, discovery)
    policy.update_metrics(metrics())
    policy.waiting = [100, 100]
    decision = policy.decide([1, 2, 3, 4, 9])
    assert decision.capacity_price == cfg.lambda_max
    decision.matches[decision.rank] = 4
    policy.reserve("req", decision, 5, 10)
    policy.finish("req", decision, 0)
    assert policy.belief[decision.rank] == 0.8
    assert not policy.reservations


def test_stale_metrics_fallback_and_fair_ties(discovery, cfg):
    policy = RouterPolicy(cfg, discovery)
    choices = [policy.decide([1, 2]) for _ in range(4)]
    assert [c.rank for c in choices] == [0, 1, 0, 1]
    assert all(c.reason == "stale_metrics_fallback" for c in choices)
    with pytest.raises((ValueError, KeyError)):
        parse_load_metrics("vllm:num_requests_running 0", 2)
