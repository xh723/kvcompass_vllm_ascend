"""Compare real DP selection, reservations and finish feedback with the final TTFT candidate."""

import json
import math
import time

import pytest
from conftest import store
from test_active import active, dispatch_rows
from test_completion_reservation import script
from test_discovery import metrics
from test_inprocess import batch, request, source_type

from kvcompass_ascend.active import admission_mode
from kvcompass_ascend.config import Config
from kvcompass_ascend.inflight_coalesce import InFlightPrefixCoalescer
from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.native_gain import check_coalesced_rank
from kvcompass_ascend.vllm_plugin import install

configure = script("configure_from_log")
audit = script("audit_execution_path").assess


def test_mode_is_opt_in_and_round_trips(cfg, tmp_path):
    previous = configure.apply_admission(cfg, "native_pressure").fingerprint()
    configure.apply_admission(cfg, "native_ttft")
    assert cfg.fingerprint() != previous
    path = tmp_path / "ttft.json"
    path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    assert admission_mode(Config.load(path)) == "native_ttft"
    assert configure.apply_admission(cfg, "native_pressure").fingerprint() == previous
    configure.apply_admission(cfg, "off")
    cfg.affinity_ttft_priority = True
    with pytest.raises(ValueError, match="affinity_ttft_priority"):
        cfg.validate()


@pytest.mark.parametrize("unsafe", ["none", "busy", "unhealthy", "floor"])
async def test_ttft_selects_safe_second_holder_and_keeps_raw_scores(tmp_path, unsafe):
    cfg = Config(
        workers=4,
        engine_state_enabled=False,
        group_modes={0: "full"},
        cuts=[2, 4],
        affinity_enabled=True,
        beta_ms_per_token=[1.0] * 4,
        network_ms=[0.0] * 4,
    )
    configure.apply_admission(cfg, "native_ttft")
    if unsafe == "floor":
        cfg.affinity_min_net_saving_ms = 2.0
    rt = InProcessRuntime(cfg, tmp_path / "j", tmp_path / "s", {}, mode="active", budget_ms=1000)
    rt.policy.update_metrics(metrics(4))
    for r in range(4):
        rt.discovery.heartbeat(r)
    rt.discovery.apply(1, store())
    rt.discovery.apply(2, store(hashes=(10,), tokens=(1, 2)))
    # The priced choice is rank 1. Its extra queue loses against native without lambda.
    # Rank 2 has half the reuse yet saves 2 ms. No other rank beats native.
    rt.policy.queues = lambda: [1000, 1005, 1000, 1000]
    cls = source_type()
    install(cls, lambda *args: rt)
    client = cls()
    client.core_engines = [bytes([r, 0]) for r in range(4)]
    client.engine_ranks_managed = list(range(4))
    client.lb_engines = [[0, 0, 0] for _ in range(4)]
    if unsafe == "busy":
        client.lb_engines[2] = [1, 2, 0.8]
    if unsafe == "unhealthy":
        rt.policy.unhealthy_until[2] = math.inf
    winner = 2 if unsafe == "none" else 0
    req = request()
    assert client.get_core_engine_for_request(req) == client.core_engines[winner]
    row = dispatch_rows(rt)[0]
    assert row["decision"]["rank"] == 1
    assert row["admission"]["rank_gates"][1] == "no_native_latency_advantage"
    assert (
        row["admission"]["rank_gates"][2]
        == {
            "none": None,
            "busy": "kv_pressure",
            "unhealthy": "rank_unavailable",
            "floor": "no_native_latency_advantage",
        }[unsafe]
    )
    assert req.data_parallel_rank is None
    assert sum(client.engine_inflight.values()) == 1
    assert rt.phases.entries["r"]["prefill_work_ms"] == (3 if winner == 2 else 5)
    assert rt.counters["ttft_reranked"] == int(winner == 2)
    await client.process_engine_outputs(client, batch("r", winner, cached=2 if winner == 2 else 0))
    assert not rt.pending and not rt.policy.reservations
    assert audit(cfg, list(rt.rows), rt.snapshot())["passed"]
    if winner:
        profile = script("analyze_router_log").admission_outcomes([row], [])
        assert profile["by_reason"]["active"]["candidate_same_as_dispatch"] == 1
        assert row["admission"]["estimated_net_saving_ms"] == 2
        row["admission"]["estimated_net_saving_ms"] = 8
        assert not audit(cfg, list(rt.rows), rt.snapshot())["passed"]


@pytest.mark.parametrize("mode", ["native_ttft", "native_gain", "native_pressure"])
async def test_first_cold_burst_cannot_bypass_the_latency_floor(cfg, tmp_path, mode):
    cfg.beta_ms_per_token = [0.09711711] * 2
    configure.apply_admission(cfg, mode)
    if mode == "native_pressure":
        cfg.affinity_min_net_saving_ms = 0
    client, rt = active(cfg, tmp_path, inflight_coalesce=True, inflight_coalesce_block=384)
    prompt = list(range(40865))
    for i, rid in enumerate(("leader", "follower")):
        assert (
            client.get_core_engine_for_request(request(rid, prompt_token_ids=prompt))
            == client.core_engines[i]
        )
    row = dispatch_rows(rt)[1]
    hint = row["inflight_coalesce"]
    assert hint["reason"] == "eligible"
    assert hint["extra_prefill_ms"] > hint["estimated_avoided_cost_ms"]
    assert hint["unpriced_net_saving_ms"] < 0
    assert row["fallback_reason"] == hint["final_gate"] == "coalesce_no_latency_advantage"
    assert not row["coalesce_applied"]
    for i, rid in enumerate(("leader", "follower")):
        await client.process_engine_outputs(client, batch(rid, i, cached=0))
    assert not rt.pending and not rt.policy.reservations
    assert rt.counters["inflight_coalesced"] == 0
    assert audit(cfg, list(rt.rows), rt.snapshot())["passed"]


@pytest.mark.parametrize("first", [32, 25])
def test_best_safe_peer_not_first_peer_wins(first):
    peers = InFlightPrefixCoalescer(4, 4)
    checkpoints = [(16, b"prefix")]
    native = dict(rank=0, scores=[0, 1, 2, 3], waiting=[0] * 4, inflight=[1] * 4, kv_usage=[0.1] * 4)
    for r in (1, 2):
        peers.on_dispatch(str(r), r, checkpoints, now=1.0)
    cfg = configure.apply_admission(Config(workers=4), "native_ttft")
    hint = peers.recommend(
        checkpoints,
        native,
        now=1.1,
        final_check=lambda r: check_coalesced_rank(cfg, native, r, [27, first, 18, 37]),
    )
    assert hint["candidate_rank"] == 2 and hint["source_request_id"] == "2"
    assert hint["final_gate"] is None and hint["unpriced_net_saving_ms"] == 9


@pytest.mark.parametrize("aborted", [False, True])
async def test_engine_error_quarantines_only_confirmed_failing_holder(cfg, tmp_path, aborted):
    configure.apply_admission(cfg, "native_ttft")
    client, state = active(cfg, tmp_path)
    client.get_core_engine_for_request(request("failed"))
    rank = dispatch_rows(state)[0]["dispatch_rank"]
    before = list(state.policy.belief)
    state.pending["failed"]["abort_requested"] = aborted
    result = batch("failed", rank, tokens=(), cached=0)
    result.outputs[0].finish_reason = 3
    await client.process_engine_outputs(client, result)
    assert (state.policy.unhealthy_until[rank] > time.monotonic()) is not aborted
    assert state.policy.unhealthy_until[1 - rank] <= time.monotonic()
    assert state.policy.belief == before and not state.pending and not state.policy.reservations


def test_pressure_is_rechecked_on_the_coalesced_rank(cfg):
    configure.apply_admission(cfg, "native_pressure")
    view = dict(rank=0, waiting=[0, 1], kv_usage=[0.4, 0.6], scores=[2, 3])
    assert check_coalesced_rank(cfg, view, 1, None)[0] == "coalesce_kv_pressure"
    configure.apply_admission(cfg, "native_ttft")
    view["waiting"][1] = 0
    assert check_coalesced_rank(cfg, view, 1, None)[0] == "coalesce_missing_estimate"
    assert check_coalesced_rank(cfg, view, 1, [1, 1])[0] == "coalesce_no_latency_advantage"


def test_coalescing_shortfall_and_mixed_predictions_use_actual_pairs():
    rows = []
    for i, (h, d, local, external) in enumerate([(2, 2, 0, 2), (2, 2, 3, 1), (4, 0, 2, 2)]):
        rows.extend(
            [
                dict(
                    type="dispatch",
                    request_id=str(i),
                    prompt_tokens=5,
                    monotonic_ns=1_000_000,
                    routing_mode="active",
                    load_snapshot={"native_lb": {"rank": 1}},
                    override_rank=0,
                    dispatch_rank=0,
                    inflight_coalesce=dict(reason="eligible", candidate_rank=0, matched_depth=4),
                    decision={"tier_quotes": [dict(hbm=h, dram=d, ssd=0)]},
                ),
                dict(type="first_token", request_id=str(i), engine_index=0, monotonic_ns=2_000_000),
                dict(
                    type="finish",
                    request_id=str(i),
                    engine_index=0,
                    actual_cached_tokens=local + external,
                    actual_local_cached_tokens=local,
                    actual_external_cached_tokens=external,
                ),
            ]
        )
    profile = script("analyze_router_log").tier_routing_profile(rows)
    assert profile["paired_mixed_confusion"] == dict(tp=1, fp=1, fn=1, tn=0)
    coal = profile["coalescing"]
    assert (coal["local_zero"], coal["local_partial"], coal["local_shortfall"]) == (1, 2, 3)
    assert (coal["covered_tokens"], coal["matched_tokens"]) == (5, 12)
    assert coal["total_covered_tokens"] == 10 and coal["total_shortfall"] == 1
    assert profile["coalescing_total_shortfall_tokens"]["max"] == 2
    assert profile["coalescing_local_shortfall_tokens"]["max"] == 4
    assert profile["coalescing_dispatch_to_first_ms"]["local_partial"]["samples"] == 2
    assert profile["coalescing_dispatch_to_first_ms"]["local_zero"]["p50"] == 1
