import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import msgpack
import pytest
from conftest import remove, store

from kvcompass_ascend.config import Config
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import ExactIndex
from kvcompass_ascend.layout import parse_layouts, resolve_dp_rank
from kvcompass_ascend.policy import RouterPolicy


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reported_config(mode="observed"):
    return Config(
        group_modes={0: "full", 1: "checkpoint", 2: "checkpoint", 3: "checkpoint"},
        cuts=[640, 1280, 2560, 4480, 8320, 16640, 33280],
        cut_mode=mode,
        affinity_enabled=True,
    )


def reported_events():
    # Reproduce a possible real layout: a 7680-token frontier, absent from fixed cuts.
    # These are synthetic protocol data, not the missing server trace.
    full = store(hashes=tuple(range(1, 13)), tokens=tuple(range(7680)), size=640)
    checkpoints = [
        store(hashes=(12,), tokens=tuple(range(7040, 7680)), parent=11, group=g, size=640) for g in (1, 2, 3)
    ]
    return [full, *checkpoints]


def ingest(discovery, rank):
    for event in reported_events():
        discovery.apply(rank, event)
    discovery.heartbeat(rank)


def test_reported_640_block_frontier_exposes_fixed_cut_blind_spot():
    fixed = Discovery(reported_config("fixed"), ExactIndex(4))
    ingest(fixed, 0)
    state = fixed.snapshot()["ranks"][0]
    assert state["prefixes"] == 0
    assert state["common_endpoint_depths"] == [7680]
    assert state["common_depths_outside_configured_cuts"] == [7680]

    cfg = reported_config()
    observed = Discovery(cfg, ExactIndex(4))
    ingest(observed, 0)
    assert observed.snapshot()["ranks"][0]["published_depths"] == [7680]
    assert RouterPolicy(cfg, observed).lookup(list(range(8193)))[0] == [7680, 0, 0, 0]


def test_observed_depth_catalog_removes_only_last_holder_and_repeated_events_do_not_leak():
    cfg = reported_config()
    discovery = Discovery(cfg, ExactIndex(4))
    ingest(discovery, 0)
    ingest(discovery, 0)
    ingest(discovery, 1)
    assert discovery.depth_holders[7680] == 2
    discovery.clear_rank(0)
    assert discovery.query_cuts(8193) == [7680]
    discovery.apply(1, remove([5]))
    assert discovery.query_cuts(8193) == []
    assert discovery.snapshot()["ranks"][1]["prefixes"] == 0
    discovery.apply(1, store(hashes=(5,), tokens=tuple(range(2560, 3200)), parent=4, size=640))
    assert discovery.query_cuts(8193) == [7680]
    discovery.clear_rank(1)
    assert not discovery.depth_holders


def test_observed_intersection_requires_same_content_not_only_same_length():
    cfg = reported_config()
    discovery = Discovery(cfg, ExactIndex(4))
    full, *checkpoints = reported_events()
    discovery.apply(0, full)
    for event in checkpoints[:2]:
        discovery.apply(0, event)
    discovery.apply(0, store(hashes=(999,), tokens=tuple([99] * 7680), group=3, size=7680))
    assert discovery.snapshot()["ranks"][0]["common_prefixes"] == 0
    assert not discovery.ranks[0].published


def test_diagnostics_distinguish_unresolved_parents_from_missing_groups():
    discovery = Discovery(reported_config(), ExactIndex(4))
    discovery.apply(0, reported_events()[1])
    detail = discovery.snapshot()["ranks"][0]
    assert detail["groups"][1]["unresolved_nodes"] == 1
    assert detail["groups"][0]["resident_nodes"] == 0
    assert detail["common_endpoint_depths"] == []


def test_engine_identity_uses_publisher_index_and_can_read_old_process_prefix():
    config = SimpleNamespace(data_parallel_index=3, data_parallel_rank=0)
    assert resolve_dp_rank(config, "EngineCore_DP3") == (3, "parallel_config.data_parallel_index")
    assert resolve_dp_rank(SimpleNamespace(), "EngineCore_DP2") == (2, "process_name")
    with pytest.raises(ValueError):
        resolve_dp_rank(SimpleNamespace(data_parallel_rank=0), "SpawnProcess-5")
    text = "\n".join(
        f"(EngineCore_DP{rank} pid=123) KVCOMPASS_LAYOUT " + json.dumps({"rank": 0}) for rank in range(4)
    )
    layouts = parse_layouts(text, 4)
    assert set(layouts) == {0, 1, 2, 3}
    assert layouts[3]["reported_rank"] == 0


def test_canonical_rank_conflict_is_rejected():
    text = "(EngineCore_DP1 pid=123) KVCOMPASS_LAYOUT " + json.dumps(
        {"rank": 0, "rank_source": "parallel_config.data_parallel_index"}
    )
    with pytest.raises(ValueError, match="conflicts"):
        parse_layouts(text, 1)


def test_configurator_reads_unmodified_real_style_logs_and_selects_observed_mode():
    group_modes = reported_config().group_modes
    groups = [
        {"group_idx": g, "kind": "full_attention" if mode == "full" else "mamba", "block_size": 640}
        for g, mode in group_modes.items()
    ]
    text = "\n".join(
        f"(EngineCore_DP{rank} pid=123) KVCOMPASS_LAYOUT "
        + json.dumps(
            {
                "rank": 0,
                "groups": groups,
                "mamba_cache_mode": "align",
                "enable_prefix_caching": True,
                "sparse_event_adapter": True,
            }
        )
        for rank in range(4)
    )
    cfg = script("configure_from_log").generate_config(Config(), text)
    assert cfg.cut_mode == "observed" and cfg.group_modes == group_modes
    assert cfg.cuts == [640, 1280, 2560, 4480, 8320, 16640, 33280]


def wire_row(seq, events, timestamp=100, rank=0):
    return {"rank": rank, "seq": seq, "payload_hex": msgpack.packb([timestamp, events, rank]).hex()}


def test_replay_explains_fixed_cut_difference_and_has_no_live_freshness():
    module = script("replay_events")
    cfg = reported_config()
    rows = [wire_row(0, reported_events())]
    observed = module.replay_trace(cfg, rows)
    fixed = module.replay_trace(replace(cfg, cut_mode="fixed"), rows)
    assert observed["ranks"][0]["prefixes"] == 1 and fixed["ranks"][0]["prefixes"] == 0
    assert observed["live_heartbeat_verified"] is False
    assert not any(rank["fresh"] for rank in observed["ranks"])


def test_replay_duplicate_does_not_clear_view_but_restart_does():
    module = script("replay_events")
    row = wire_row(0, reported_events())
    result = module.replay_trace(reported_config(), [row, row])
    assert result["ranks"][0]["prefixes"] == 1
    assert result["counters"]["offline_duplicate"] == 1
    result = module.replay_trace(reported_config(), [row, wire_row(0, [], timestamp=101)])
    assert result["ranks"][0]["prefixes"] == 0
    assert result["counters"]["offline_restart"] == 1


def test_router_smoke_requires_real_usage_not_just_proxy_claim():
    module = script("smoke_router")
    args = SimpleNamespace(
        rank=2,
        minimum_hit=640,
        tokens=8193,
        wait=1,
        model="qwen3.8",
        backend="http://backend",
        router="http://router",
    )
    actual = 7680

    def handler(request):
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": list(range(8193))})
        if request.url.path == "/debug/lookup":
            return httpx.Response(
                200,
                json={
                    "matched_tokens": [0, 0, 7680, 0],
                    "queue_ms": [0] * 4,
                    "affinity_enabled": True,
                    "metrics_fresh": True,
                },
            )
        cached = 0 if request.url.host == "backend" else actual
        return httpx.Response(
            200,
            json={"usage": {"prompt_tokens_details": {"cached_tokens": cached}}},
            headers={"X-KVCompass-DP-Rank": "2"},
        )

    def client_factory(**kwargs):
        return httpx.Client(transport=httpx.MockTransport(handler), **kwargs)

    result = {"passed": False}
    module.run(args, result, client_factory)
    assert result["passed"] is True and result["actual_cached_tokens"] == 7680
    actual = None
    result = {"passed": False}
    with pytest.raises(RuntimeError, match="real APC"):
        module.run(args, result, client_factory)
    assert result["passed"] is False and result["lookup"]["matched_tokens"][2] == 7680
