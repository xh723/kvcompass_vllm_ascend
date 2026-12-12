"""End-to-end CPU checks of mixed lookup, selection, reservation and settlement."""

import json
import time
from types import SimpleNamespace as NS

import pytest
from conftest import remove, store
from test_active import active, dispatch_rows
from test_completion_reservation import script
from test_engine_state import layout
from test_inprocess import batch, request
from test_tier_chain import directory, put, segments

from kvcompass_ascend import inprocess
from kvcompass_ascend.active import PhaseReservations, affinity_admission
from kvcompass_ascend.config import Config, with_native_pressure_guard
from kvcompass_ascend.engine_observer import eagle_full_groups
from kvcompass_ascend.engine_state import layout_contract, validate_contract
from kvcompass_ascend.index import DRAM, SSD
from kvcompass_ascend.native_gain import native_gain_evidence
from kvcompass_ascend.policy import RouterPolicy
from kvcompass_ascend.readiness import assess


def arm(d):
    policy = RouterPolicy(d.cfg, d)
    policy.metrics_error = None
    policy.metrics_at = time.monotonic()
    return policy


@pytest.mark.parametrize("belief", [1.0, 0.8])
@pytest.mark.parametrize("ttft", [False, True])
def test_observed_r1_mixed_prefix_prefers_two_blocks_to_full_dram_reload(tmp_path, belief, ttft):
    block, beta, gamma = 384, 0.09711711135838888, 0.00167901
    cfg = Config(
        workers=2,
        group_modes={0: "full", 1: "checkpoint", 2: "checkpoint", 3: "checkpoint"},
        cuts=[384, 768, 1152, 2304, 4224, 8448, 16512, 33024],
        cut_mode="observed",
        affinity_enabled=True,
        beta_ms_per_token=[beta] * 2,
        network_ms=[0.0] * 2,
        affinity_admission_enabled=True,
        affinity_native_pressure_guard=True,
        affinity_ttft_priority=ttft,
        affinity_max_inflight_skew=None,
        engine_state_offload=True,
        cpu_enabled=True,
        cpu_scope="shared",
        gamma_ms_per_token=gamma,
        ssd_enabled=True,
        ssd_scope="shared",
        gamma_ssd_ms_per_token=0.01176231,
        ssd_fixed_overhead_ms=6.34995,
    )
    client, rt = active(cfg, tmp_path, inflight_coalesce=True, inflight_coalesce_block=block)
    for rank in rt.discovery.ranks:
        rank.layout_verified = True
        rank.coverage = "complete"
    rt.policy.shared_belief[DRAM] = belief
    for group in cfg.group_modes:
        for rank, blocks, medium in [(0, 83, "GPU"), (1, 85, "CPU")]:
            rt.discovery.apply(
                rank,
                store(
                    hashes=range(100, 100 + blocks),
                    tokens=[99] * (blocks * block),
                    size=block,
                    medium=medium,
                    group=group,
                ),
            )
    client.eng_start_index = 1
    assert (
        client.get_core_engine_for_request(request("mixed", prompt_token_ids=[99] * 32768))
        == client.core_engines[0]
    )
    row = dispatch_rows(rt)[-1]
    assert row["changed_native_rank"] and row["admission"]["gate"] is None
    assert not row["inflight_coalesce"]
    decision = row["decision"]
    assert decision["matches"] == [32640, 32640]
    quotes = decision["tier_quotes"]
    assert [q["hbm"] for q in quotes] == [31872, 0]
    assert [q["dram"] for q in quotes] == [768, 32640]
    assert [q["reload_ms"] for q in quotes] == pytest.approx([gamma * belief * n for n in (768, 32640)])
    cost = beta * (128 + (1 - belief) * 768) + gamma * belief * 768
    assert decision["scores_ms"][0] == pytest.approx(cost)
    assert rt.phases.entries["mixed"]["prefill_work_ms"] == pytest.approx(cost)
    gain = native_gain_evidence(cfg, decision, row["load_snapshot"]["native_lb"], 32768)
    assert gain["gate"] is None
    assert gain["estimated_net_saving_ms"] == pytest.approx(decision["scores_ms"][1] - cost)
    decision["tier_quotes"][0]["reload_ms"] += 1
    with pytest.raises(ValueError, match="invalid tier quote"):
        native_gain_evidence(cfg, decision, {"rank": 1}, 32768)


def test_one_ssd_fee_and_independent_local_external_feedback():
    d = directory()
    d.cfg.ssd_fixed_overhead_ms = 0.05
    d.cfg.belief_alpha = 0.5
    put(d, 0, "GPU", 0, 4)
    put(d, 0, "CPU", 4, 8)
    put(d, 0, "SSD", 8, 12)
    policy = arm(d)
    dec = policy.decide(list(range(13)))
    assert dec.rank == 0
    assert dec.tiers[0] == SSD
    price = 4 * 0.002 + 4 * 0.02 + 0.05
    assert dec.reload_ms(d.cfg, 0) == pytest.approx(price)
    assert dec.avoided_prefix_ms(d.cfg, 0, 4) == 0
    assert dec.avoided_prefix_ms(d.cfg, 0, 8) == pytest.approx(0.008)
    assert dec.avoided_prefix_ms(d.cfg, 0, 12) == pytest.approx(price)
    assert PhaseReservations(policy).reserve("one", 0, 13, dec)["prefill_work_ms"] == pytest.approx(
        price + 0.1
    )
    policy.reserve("two", dec, 13, 1)
    assert policy.reservations["two"][1] == pytest.approx(price + 0.1 + d.cfg.running_ms_per_request)
    policy.finish("two", dec, 4, actual_local=4)
    assert policy.belief[0] == 1
    assert policy.shared_belief == {DRAM: 0.5, SSD: 0.5}
    policy.finish("one", dec, 12, actual_local=0)
    assert policy.belief[0] == 0.5
    assert policy.shared_belief == {DRAM: 0.75, SSD: 0.75}
    assert policy.decide(list(range(13)), allow_affinity=False).tier_quotes is None


def test_verifier_requires_full_successor_but_no_successor_mamba_and_no_external_drop():
    record = layout()
    record.update(engine_state_offload=True, engine_state_offload_tiers=True, engine_state_ssd=True)
    coord = NS(skips_eagle_block_drop=False, attention_groups=[NS(group_ids=[0, 1], use_eagle=True)])
    assert eagle_full_groups(coord, record["groups"]) == [0]
    coord.skips_eagle_block_drop = True
    assert eagle_full_groups(coord, record["groups"]) == []
    coord.skips_eagle_block_drop = False
    coord.attention_groups[0].use_eagle = False
    assert eagle_full_groups(coord, record["groups"]) == []
    record["cache_geometry"]["eagle_full_groups"] = [0]
    d = directory({0: "full", 1: "checkpoint"}, fixed=[4])
    d.cfg.engine_contract = layout_contract(record)
    validate_contract(d.cfg.engine_contract, d.cfg)
    for group in (0, 1):
        put(d, 0, "GPU", 0, 4, group=group, size=2)
        put(d, 1, "CPU", 0, 4, group=group, size=2)
    # The shorter joint checkpoint survives the verifier drop.
    assert segments(d, 5)[4] == [(2, 2, 0), (0, 4, 0)]
    d.apply(0, remove([2], group=1))
    assert segments(d, 5)[4] == [(0, 4, 0)] * 2
    put(d, 0, "GPU", 4, 6, size=2)
    assert segments(d, 7)[4] == [(4, 0, 0), (0, 4, 0)]
    # Verifier must fit within prompt length minus one, and content must agree.
    assert segments(d, 6)[4][0] == (0, 4, 0)
    assert arm(d).decide([0, 1, 2, 3, 4, 8, 9]).tier_quotes[0].hbm == 0
    d.apply(0, remove([6]))
    assert segments(d, 7)[4][0] == (0, 4, 0)
    record["cache_geometry"]["eagle_full_groups"] = [1]
    with pytest.raises(ValueError, match="EAGLE"):
        layout_contract(record)


def test_pressure_veto_and_unpriced_floor_are_independent_controls(cfg, tmp_path):
    cfg = with_native_pressure_guard(cfg)
    client, state = active(cfg, tmp_path)
    decision = state.policy.decide([1, 2, 3, 4, 5])
    view = dict(rank=0, kv_usage=[0, 0.75], scores=[0, 3], waiting=[0, 1])
    baseline = cfg.fingerprint()
    assert affinity_admission(state.policy, decision, view, 5)[0] == "kv_pressure"
    cfg.affinity_kv_pressure_threshold = 0.8
    assert cfg.fingerprint() != baseline
    assert affinity_admission(state.policy, decision, view, 5)[0] is None
    cfg.affinity_min_net_saving_ms = 4.0
    assert affinity_admission(state.policy, decision, view, 5)[0] == "no_native_latency_advantage"
    cfg.affinity_min_net_saving_ms = 3.9
    assert affinity_admission(state.policy, decision, view, 5)[0] is None
    assert not client.reqs_in_flight
    path = tmp_path / "bounds.json"
    path.write_text(json.dumps(cfg.to_dict()), encoding="utf8")
    assert Config.load(path).fingerprint() == cfg.fingerprint()
    script("configure_from_log").apply_admission(cfg, "off")
    assert cfg.affinity_kv_pressure_threshold == 0.5 and cfg.affinity_min_net_saving_ms is None


@pytest.mark.parametrize(
    "key,value",
    [
        ("affinity_kv_pressure_threshold", True),
        ("affinity_kv_pressure_threshold", 1.1),
        ("affinity_min_net_saving_ms", -1),
        ("affinity_min_net_saving_ms", float("nan")),
    ],
)
def test_invalid_admission_bounds(cfg, key, value):
    cfg = with_native_pressure_guard(cfg)
    setattr(cfg, key, value)
    with pytest.raises(ValueError, match=key):
        cfg.validate()


@pytest.mark.parametrize("timeout", [False, True])
async def test_coalescing_counters_follow_dispatch_and_real_local_feedback(
    cfg, tmp_path, monkeypatch, timeout
):
    client, state = active(
        with_native_pressure_guard(cfg),
        tmp_path,
        inflight_coalesce=True,
        inflight_coalesce_block=2,
        inflight_coalesce_min_blocks=2,
        budget_ms=10,
    )
    prompt = list(range(100, 113))
    monkeypatch.setattr(inprocess, "measured_us", lambda _: 1000)
    client.get_core_engine_for_request(request("leader", prompt_token_ids=prompt))
    monkeypatch.setattr(inprocess, "measured_us", lambda _: 11000 if timeout else 1000)
    client.get_core_engine_for_request(request("follower", prompt_token_ids=prompt))
    row = dispatch_rows(state)[1]
    assert row["inflight_coalesce"]["reason"] == "eligible"
    assert row["coalesce_applied"] is (not timeout)
    assert row["admission"]["gate"] in ("native_already_best", "no_native_cache_advantage")
    assert row["fallback_reason"] == ("time_budget" if timeout else None)
    assert state.counters["inflight_coalesced"] == (0 if timeout else 1)
    assert state.counters["active_changed_native_rank"] == (0 if timeout else 1)
    for rid, rank, n in (("leader", 0, 0), ("follower", int(timeout), 12)):
        output = batch(rid, rank, cached=n)
        output.outputs[0].prefill_stats.num_external_cached_tokens = 0
        await client.process_engine_outputs(client, output)
    assert state.counters["inflight_coalesced_local_met"] == int(not timeout)
    assert not state.phases.entries
    audit = script("analyze_router_log").tier_routing_profile
    rows = list(state.rows)
    profile = audit(rows)
    assert profile["coalescing"]["not_applied" if timeout else "applied"] == 1
    assert profile["cache"]["paired"] == 2
    row.pop("coalesce_applied")
    assert audit(rows) == profile
    # Ambiguous finish and unrelated pid must not produce a spurious paired hit.
    finish = next(r for r in rows if r.get("type") == "finish" and r["request_id"] == "follower")
    assert audit(rows + [finish])["cache"]["paired"] == 1
    assert audit(rows + [dict(finish, pid=-1)])["cache"]["paired"] == 2


def test_offload_readiness_is_separate_from_local_bootstrap():
    obs = dict(healthy=True, ttl_s=10, last_success_age_s=8.5)
    row = dict(registry={"offload_tier_observer": obs}, received_age_s=0.2)
    status = dict(
        updated_at=10,
        mode="active",
        readiness={"ready": True},
        effective_active=True,
        engine_state_offload_tiers=True,
        engine_progress=[row],
    )

    # Process checks depend on the test host. Inspect the optional store check only.
    def check(now):
        return assess(status, now=now, require_offload_tiers=True)["checks"]["offload_observers_fresh"]

    assert check(10)
    assert not check(12)
    obs["healthy"] = False
    assert not check(10)
    assert "offload_observers_fresh" not in assess(status, now=10)["checks"]


def test_external_quotes_do_not_require_selection_or_imply_a_physical_read():
    local = dict(hbm=12, dram=0, ssd=0)
    mixed = dict(hbm=0, dram=4, ssd=8, expected_ssd=8, reload_ms=7)
    row = dict(
        type="dispatch",
        request_id="hot",
        dispatch_rank=0,
        decision=dict(tier_quotes=[local, mixed, mixed]),
    )
    report = script("analyze_router_log").tier_routing_profile([row])
    assert report["candidate_quotes"] == dict(
        dram_quotes=2, ssd_quotes=2, priced_ssd_quotes=2, requests_with_ssd=1
    )
    assert report["cache"]["predicted_ssd_tokens"] == 0
    assert report["fulfillment"] == {}


def test_optional_ssd_proof_requires_all_media_mode_and_a_complete_block_in_shared_pool():
    group = dict(ssd_with_gva_shards=8, ssd_only_shards=1, query_results={"CPU": 4, "unconfirmed": 1})
    obs = dict(healthy=True, ttl_s=10, last_success_age_s=1, key_info_flag=0, per_group={"0": group})
    peer = dict(obs, per_group={})
    status = dict(
        updated_at=10,
        engine_state_offload_tiers=True,
        engine_state_ssd=True,
        engine_progress=[
            dict(received_age_s=0.2, registry={"offload_tier_observer": o}) for o in (obs, peer)
        ],
    )

    def checks():
        return assess(status, now=10, require_ssd_evidence=True)["checks"]

    assert checks()["offload_observers_fresh"] and not checks()["ssd_block_observed"]
    assert "ssd_block_observed" not in assess(status, now=10, require_offload_tiers=True)["checks"]
    group["query_results"]["SSD"] = 1
    assert checks()["all_media_queries"] and checks()["ssd_block_observed"]
    for bad in (1, False, None):
        peer["key_info_flag"] = bad
        assert not checks()["all_media_queries"]
    peer.update(key_info_flag=0, healthy=False)
    assert not checks()["offload_observers_fresh"]


async def test_no_admission_keeps_colocated_peer_and_records_real_redirects(cfg, tmp_path):
    client, state = active(
        cfg, tmp_path, inflight_coalesce=True, inflight_coalesce_block=2, inflight_coalesce_min_blocks=2
    )
    prompt = list(range(100, 113))
    client.get_core_engine_for_request(request("first", prompt_token_ids=prompt))
    client.engine_inflight[client.core_engines[1]] = 1
    # Native tie -> 0, while rotating KVCompass would split the prefix.
    client.eng_start_index = 0
    assert (
        client.get_core_engine_for_request(request("next", prompt_token_ids=prompt)) == client.core_engines[0]
    )
    assert dispatch_rows(state)[1]["fallback_reason"] == "coalesce_already_colocated"
    assert state.counters["active_same_native_rank"] == 1
    assert state.counters["active_changed_native_rank"] == 0
    assert state.counters["inflight_coalesced"] == 0
    await client.process_engine_outputs(client, batch("first", 0, cached=0))
    await client.process_engine_outputs(client, batch("next", 0, cached=0))


async def test_inconsistent_feedback_does_not_inflate_confidence(cfg, tmp_path):
    client, state = active(cfg, tmp_path)
    client.get_core_engine_for_request(request("bad"))
    out = batch("bad", 1, cached=1)
    out.outputs[0].prefill_stats.num_external_cached_tokens = 3
    await client.process_engine_outputs(client, out)
    assert state.counters["inconsistent_cached_feedback"] == 1
    assert state.policy.belief[1] == 1
    assert not state.pending and not state.phases.entries
    audit = script("analyze_router_log").tier_routing_profile(list(state.rows))
    assert audit["cache"]["unusable_feedback"] == 1


async def test_audit_distinguishes_coalescing_from_native_gain(cfg, tmp_path):
    cfg = with_native_pressure_guard(cfg)
    cfg.affinity_min_net_saving_ms = 0
    client, state = active(
        cfg, tmp_path, inflight_coalesce=True, inflight_coalesce_block=2, inflight_coalesce_min_blocks=2
    )
    # The peer has less estimated work despite more requests. A digest alone gets no TTFT credit.
    state.policy.queues = lambda: [0.0, 10.0]
    for rid in ("one", "two"):
        client.get_core_engine_for_request(request(rid, prompt_token_ids=list(range(100, 113))))
    for rid in ("one", "two"):
        await client.process_engine_outputs(client, batch(rid, 0, cached=0))
    audit = script("audit_execution_path").assess
    report = audit(cfg, list(state.rows), state.snapshot())
    assert report["passed"] and report["coalescing"] == [{"request_id": "two", "valid": True}]
    assert not report["gain_contract"]
    hint = dispatch_rows(state)[1]["inflight_coalesce"]
    assert hint["unpriced_net_saving_ms"] == 10
    hint["unpriced_net_saving_ms"] = 5
    assert not audit(cfg, list(state.rows), state.snapshot())["passed"]
    hint["unpriced_net_saving_ms"] = 10
    old = list(state.rows)
    old[0] = dict(old[0])
    old[0].pop("coalesce_guard_revision")
    hint.pop("unpriced_net_saving_ms")
    hint.pop("final_gate")
    assert audit(cfg, old, state.snapshot())["passed"]
    assert not audit(cfg, list(state.rows), state.snapshot())["passed"]
    hint.update(final_gate=None, unpriced_net_saving_ms=10)
    dispatch_rows(state)[1]["coalesce_applied"] = False
    assert not audit(cfg, list(state.rows), state.snapshot())["passed"]
