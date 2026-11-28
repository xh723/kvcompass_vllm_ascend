"""Sparse membership and independent native variants; never turn raw false hits into a zero claim."""

import copy
import importlib.util
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from test_engine_state import layout

from kvcompass_ascend.index import NativeIndex
from kvcompass_ascend.membership import MembershipFilter


def native(bits=16):
    index = NativeIndex.__new__(NativeIndex)
    index.workers, index.healthy, index.error = 2, True, None
    index.membership = MembershipFilter(1024, bits) if bits else None
    index.membership_dirty, index.counters = 0, Counter()
    index.set_total_ms = index.set_max_ms = index.rebuild_total_ms = index.rebuild_max_ms = 0
    live = {}

    def apply_slot_change(key, rank, tier):
        packed = (live.get(key, 0) & ~(3 << (2 * rank))) | (tier << (2 * rank))
        if packed:
            live[key] = packed
        else:
            live.pop(key, None)
        return NS(delta=NS(kind="update"), triggered_rebuild=False)

    index.cp = NS(
        _live_state=live,
        apply_slot_change=apply_slot_change,
        begin_rebuild=lambda: None,
        merge_fallback_and_snapshot=lambda capacity: NS(kind="snapshot", snapshot=b"dp"),
    )
    # Emulate an approximate nonmember match from the real keyless DP interface.
    index.dp = NS(apply_delta=lambda delta: True, lookup_packed=lambda key: live.get(key, 5))
    return index


def test_sparse_deep_key_discoverable_without_any_shallower_key():
    raw, filtered = native(0), native()
    for index in (raw, filtered):
        index.set(999999, 1, 1)
        assert index.lookup(999999) == 4
    nonmembers = range(10000, 20000)
    raw_hits = sum(bool(raw.lookup(key)) for key in nonmembers)
    filtered_hits = sum(bool(filtered.lookup(key)) for key in nonmembers)
    assert raw_hits == 10000 and filtered_hits < 50
    assert filtered.membership.rejected > 9900


def test_live_key_oracle_across_slot_deletion_filter_and_dp_rebuilds():
    index, expected = native(), {}
    for step in range(2500):
        key, rank, tier = step % 401, step % 2, int(step % 7 != 0)
        index.set(key, rank, tier)
        value = (expected.get(key, 0) & ~(3 << (2 * rank))) | (tier << (2 * rank))
        if value:
            expected[key] = value
        else:
            expected.pop(key, None)
        if step % 300 == 0:
            index.rebuild()
        assert all(index.lookup(key) == value for key, value in expected.items())
    for key, value in list(expected.items()):
        for rank in range(2):
            index.set(key, rank, 0)
    index.rebuild()
    assert not index.cp._live_state
    assert all(index.lookup(key) == 0 for key in expected)


def test_filter_deletions_never_remove_shared_live_bits():
    membership = MembershipFilter(100, 16)
    for key in range(200):
        membership.add(key)
    membership.rebuild(range(50, 200))
    assert all(membership.contains(key) for key in range(50, 200))
    assert membership.stats()["bytes"] <= 400


def test_hbm_variants_keep_beta_and_old_config_unchanged(cfg):
    spec = importlib.util.spec_from_file_location(
        "configure_hbm", Path(__file__).parents[1] / "scripts/configure_hbm.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    before = copy.deepcopy(cfg.to_dict())
    layouts = {rank: dict(layout(rank=rank), engine_state_enabled=True) for rank in range(2)}
    variants = module.variants(cfg, layouts, native_build_dir=".build/server")
    assert cfg.to_dict() == before
    assert variants["exact"].index_backend == "exact" and variants["exact"].native_filter_bits == 0
    assert variants["native_raw"].index_backend == "native" and variants["native_raw"].native_filter_bits == 0
    assert variants["native_filtered"].native_filter_bits == 16
    assert variants["observe"].hbm_load_mode == "observe"
    assert all(
        c.beta_ms_per_token == cfg.beta_ms_per_token and c.engine_state_enabled for c in variants.values()
    )
    layouts[1]["groups"].append(dict(group_idx=2, kind="mamba", block_size=2))
    with pytest.raises(ValueError, match="contracts differ"):
        module.variants(cfg, layouts)
