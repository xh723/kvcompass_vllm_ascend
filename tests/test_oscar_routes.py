"""Whole OSCAR checkpoints are distinct from HBM and incremental block evidence."""

import time

import pytest
from test_tier_chain import ZERO, directory, put, segments

from kvcompass_ascend.index import DRAM, HBM, SSD, prefix_keys
from kvcompass_ascend.policy import RouterPolicy


def snapshot(d, depth=None, *, runs=(), expiry=None, rev=0, scope="a", shared=True):
    rows = []
    if depth:
        key = prefix_keys(list(range(depth)), [depth], d.cfg.namespace)[depth]
        rows.append([key, depth, runs, time.monotonic() + 60 if expiry is None else expiry])
    return dict(revision=rev, scope=scope * 64, shared=shared, namespace=d.cfg.namespace, rows=rows)


def quote(d, length=13):
    keys = prefix_keys(list(range(length)), d.query_cuts(length), d.cfg.namespace)
    floor = {}
    return d.tier_segments(keys, shared_cuts=floor), floor


def test_sparse_whole_checkpoint_prices_all_full_groups_and_gdn_without_synthetic_blocks():
    d = directory({0: "full", 1: "checkpoint", 2: "checkpoint", 3: "checkpoint"})
    d.cfg.engine_contract = {"geometry": {"hit_alignment_tokens": 2304}}
    depth = 27648
    d.set_oscar_snapshot(0, snapshot(d, depth))
    # The second engine must affirm its active view before sharing.
    assert segments(d, depth + 1) == {depth: [(0, depth, 0), ZERO]}
    d.set_oscar_snapshot(1, snapshot(d))
    policy = RouterPolicy(d.cfg, d)
    assert policy.lookup(list(range(depth + 1))) == ([depth, depth], [DRAM, DRAM])
    assert policy.lookup_quotes[0].reload_ms == pytest.approx(depth * d.cfg.gamma_ms_per_token)
    assert d.query_cuts(depth) == []
    assert not d.ranks[0].nodes and not d.ranks[0].published and not d.index.values
    assert segments(d, depth + 1) == {depth: [(0, depth, 0)] * 2}
    tokens = list(range(depth + 1))
    tokens[0] = 42
    assert policy.lookup(tokens)[0] == [0, 0]


def test_verified_whole_quote_trims_local_ssd_pages_and_retains_shared_floor():
    d = directory(fixed=[12])
    put(d, 0, "GPU", 0, 4)
    d.set_oscar_snapshot(0, snapshot(d))
    d.set_oscar_snapshot(1, snapshot(d, 12, runs=[[0, 4], [8, 12]]))
    assert quote(d) == ({12: [(4, 4, 4), (0, 4, 8)]}, {12: (0, 4, 8)})
    policy = RouterPolicy(d.cfg, d)
    assert policy.lookup(list(range(13))) == ([12, 12], [SSD, SSD])
    assert policy.lookup_quotes[0].reload_ms == pytest.approx(4 * 0.002 + 4 * 0.02)
    put(d, 0, "GPU", 4, 12)
    assert quote(d) == ({12: [(12, 0, 0), (0, 4, 8)]}, {12: (0, 4, 8)})
    assert policy.lookup(list(range(13)))[1] == [HBM, SSD]
    # Full snapshot replaces previous entries without clearing any HBM nodes.
    d.set_oscar_snapshot(1, snapshot(d, rev=1))
    assert quote(d) == ({12: [(12, 0, 0), ZERO]}, {})


def test_eagle_terminal_requires_prompt_lookahead_but_not_a_resident_successor():
    d = directory(fixed=[12])
    d.cfg.engine_contract = dict(
        groups=[dict(group_idx=0, block_size=4)],
        geometry={"hit_alignment_tokens": 4, "eagle_full_groups": [0]},
    )
    d.set_oscar_snapshot(0, snapshot(d, 12))
    d.set_oscar_snapshot(1, snapshot(d))
    assert quote(d, 16) == ({12: [ZERO, ZERO]}, {})
    assert quote(d, 17) == ({12: [(0, 12, 0)] * 2}, {12: (0, 12, 0)})
    d.cfg.cuts = [8]
    assert segments(d, 17) == {}


def test_scope_mismatch_private_rotation_and_rank_reset_revoke_cross_rank_and_floor():
    d = directory()
    d.set_oscar_snapshot(0, snapshot(d, 12))
    d.set_oscar_snapshot(1, snapshot(d, scope="b"))
    assert quote(d) == ({12: [(0, 12, 0), ZERO]}, {})
    d.set_oscar_snapshot(1, snapshot(d, 12, runs=[[0, 12]], shared=False, rev=1))
    assert quote(d) == ({12: [(0, 12, 0), (0, 0, 12)]}, {})
    d.set_oscar_snapshot(0, snapshot(d, shared=False, rev=1))
    assert quote(d) == ({12: [ZERO, (0, 0, 12)]}, {})
    d.clear_rank(1)
    assert d.ranks[1].oscar_revision == -1
    assert quote(d) == ({}, {})


@pytest.mark.parametrize("private", ["cpu_scope", "ssd_scope"])
def test_config_can_disable_cross_rank_oscar_evidence(private):
    d = directory(**{private: "per_rank"})
    d.set_oscar_snapshot(0, snapshot(d, 12, runs=[[8, 12]]))
    d.set_oscar_snapshot(1, snapshot(d))
    assert quote(d) == ({12: [(0, 8, 4), ZERO]}, {})


def test_whole_snapshots_do_not_union_ssd_intervals_across_observations():
    d = directory()
    now = time.monotonic()
    d.set_oscar_snapshot(0, snapshot(d, 12, runs=[[0, 4]], expiry=now + 5))
    d.set_oscar_snapshot(1, snapshot(d, 12, runs=[[4, 12]], expiry=now + 10))
    assert quote(d) == ({12: [(0, 4, 8)] * 2}, {12: (0, 4, 8)})
    d.ranks[1].recovering = True
    assert quote(d) == ({12: [(0, 8, 4), ZERO]}, {12: (0, 8, 4)})
    d.ranks[0].last_sync = now - d.cfg.event_ttl_s - 5
    assert quote(d) == ({}, {})


def test_expired_observation_does_not_renew_on_unrelated_heartbeat(monkeypatch):
    d = directory()
    start = time.monotonic()
    d.set_oscar_snapshot(0, snapshot(d, 12, expiry=start + 0.5))
    d.set_oscar_snapshot(1, snapshot(d))
    keys = prefix_keys(list(range(13)), d.query_cuts(13), d.cfg.namespace)
    monkeypatch.setattr(time, "monotonic", lambda: start + 0.5)
    d.heartbeat(0)
    d.heartbeat(1)
    assert d.query_cuts(13) == []
    assert d.tier_segments(keys) == {12: [ZERO, ZERO]}


@pytest.mark.parametrize(
    "change",
    [
        {"namespace": "other"},
        {"shared": 1},
        {"scope": "unknown"},
        {"revision": -1},
        {"revision": True},
        {"rows": [[1, 12, [[0, 8], [4, 12]], 10.0]]},
        {"rows": [[1, 12, [[0, 13]], 10.0]]},
        {"rows": [[1, 11, [], 10.0]]},
        {"rows": [[1, 12, [], float("nan")]]},
        {"rows": [[1, 12, [], 10.0]] * 2},
        {"rows": [[1, 12, [], 10.0]] * 4097},
        {"rows": [[1, 12, [0], 10.0]]},
    ],
)
def test_bad_snapshot_rejected_before_replacing_live_evidence(change):
    d = directory()
    d.cfg.engine_contract = {"geometry": {"hit_alignment_tokens": 4}}
    d.set_oscar_snapshot(0, snapshot(d, 8))
    with pytest.raises(ValueError, match="OSCAR"):
        d.set_oscar_snapshot(0, snapshot(d, 12, rev=1) | change)
    assert d.ranks[0].oscar_revision == 0 and d.query_cuts(13) == [8]


def test_replay_and_contract_rejections():
    d = directory()
    payload = snapshot(d, 8, rev=2)
    d.set_oscar_snapshot(0, payload)
    d.set_oscar_snapshot(0, payload)
    for rev in (1, 2):
        with pytest.raises(ValueError, match="stale"):
            d.set_oscar_snapshot(0, snapshot(d, 12, rev=rev))
    d.cfg.ssd_enabled = False
    with pytest.raises(ValueError, match="media"):
        d.set_oscar_snapshot(1, snapshot(d, 12, runs=[[0, 8]]))
    d.cfg.cpu_enabled = False
    with pytest.raises(ValueError, match="unexpected"):
        d.set_oscar_snapshot(1, snapshot(d, 12))
