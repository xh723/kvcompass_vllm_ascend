"""Trace the actual hybrid lookup algorithm without extra cache queries or changed results."""

import json
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_completion_reservation import script
from test_hybrid_retention import functions

from kvcompass_ascend.cache_lookup_observer import install_cache_lookup_observer


def manager_with_source_lookup():
    calls = []

    class FullSpec:
        pass

    class MambaSpec:
        pass

    class FullFinder:
        @classmethod
        def find_longest_cache_hit(cls, *, block_hashes, max_length, kv_cache_group_ids, **kwargs):
            calls.append(("full", max_length))
            length = min(max_length // 896 * 896, 40320)
            return tuple([object()] * (length // 896) for _ in kv_cache_group_ids), length

    class MambaFinder:
        @classmethod
        def find_longest_cache_hit(cls, *, block_hashes, max_length, kv_cache_group_ids, **kwargs):
            calls.append(("mamba", max_length))
            return tuple([] for _ in kv_cache_group_ids), 0

    group = namedtuple("SpecGroup", "spec group_ids manager_cls use_eagle")
    coordinator_type = type(
        "SourceHybrid",
        (),
        functions(
            "kv_cache_coordinator.py",
            "HybridKVCacheCoordinator",
            {"find_longest_cache_hit"},
            {"FullAttentionSpec": FullSpec, "MambaSpec": MambaSpec, "cdiv": lambda a, b: (a + b - 1) // b},
        ),
    )
    coordinator = coordinator_type()
    coordinator.attention_groups = [
        group(FullSpec(), [0], FullFinder, False),
        group(MambaSpec(), [1, 2, 3], MambaFinder, False),
    ]
    coordinator.kv_cache_config = SimpleNamespace(kv_cache_groups=[object()] * 4)
    coordinator.single_type_managers = [
        SimpleNamespace(
            block_size=896,
            block_pool=object(),
            dcp_world_size=1,
            pcp_world_size=1,
            retains_longer_hit=False,
        )
        for _ in range(4)
    ]
    coordinator._cache_hit_alignment_tokens = coordinator.hash_block_size = 896
    coordinator.enable_partial_hash_hits = False
    manager_type = type(
        "SourceManager", (), functions("kv_cache_manager.py", "KVCacheManager", {"get_computed_blocks"})
    )
    manager = manager_type()
    manager.coordinator = coordinator
    manager.prefix_cache_lookup_enabled = lambda _: True
    manager.enable_kv_cache_events = False
    manager.create_kv_cache_blocks = lambda blocks: blocks
    return manager, calls


def test_group_trace_preserves_native_reconciliation_and_calls_each_original_finder_once(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    manager, calls = manager_with_source_lookup()
    request = SimpleNamespace(
        request_id="r", num_tokens=42300, num_prompt_tokens=42300, num_computed_tokens=0, block_hashes=[]
    )
    baseline = manager.get_computed_blocks(request)
    assert baseline[1:] == (0, 40320) and len(calls) == 2
    rows = []
    install_cache_lookup_observer(manager, 2, rows.append, group_trace=True)
    observed = manager.get_computed_blocks(request)
    assert observed == baseline and len(calls) == 4
    frames = rows[0]["group_lookups"]
    assert [(frame["group_ids"], frame["hit_tokens"]) for frame in frames] == [([0], 40320), ([1, 2, 3], 0)]
    assert manager._kvcompass_lookup_observer_calls == 1
    assert manager.get_computed_blocks(request) == baseline and len(calls) == 6
    assert len(rows) == 1  # Identical retries stay suppressed.
    audit = script("audit_cache_pressure")
    dispatch = dict(
        type="dispatch",
        pid=7,
        prompt_tokens=request.num_prompt_tokens,
        request_id="r",
        dispatch_rank=2,
        monotonic_ns=rows[0]["start_monotonic_ns"] - 1000,
        decision={"matches": [0, 0, 40320, 0]},
    )
    text = "KVCOMPASS_CACHE_LOOKUP " + json.dumps(rows[0])
    finish = dict(
        type="finish", request_id="r", pid=7, engine_index=2, monotonic_ns=rows[0]["monotonic_ns"] + 1000
    )
    result = audit.lookup_assessment(
        text,
        [dispatch, finish],
        {0: "full_attention", 1: "mamba", 2: "mamba", 3: "mamba"},
        {2: {"pid": rows[0]["pid"]}},
    )
    assert result["group_divergence_requests"] == result["full_positive_checkpoint_zero_requests"] == 1
    assert result["group_finder_calls"]["rank2:groups1,2,3"]["hit_tokens"]["max"] == 0
    assert result["group_finder_calls"]["rank2:groups0"]["hit_tokens"]["max"] == 40320


def test_group_trace_rejects_unsupported_interface_before_installing_a_lookup_wrapper():
    def native(request):
        return object(), 0, 0

    manager = SimpleNamespace(get_computed_blocks=native, coordinator=SimpleNamespace())
    with pytest.raises(ValueError, match="SpecGroup"):
        install_cache_lookup_observer(manager, 0, lambda _: None, group_trace=True)
    assert manager.get_computed_blocks is native and not getattr(manager, "_kvcompass_lookup_observer", False)
