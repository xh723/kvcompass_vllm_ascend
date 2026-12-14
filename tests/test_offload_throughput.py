"""Shared Q controls and decode interference on real dispatch and replay paths."""

import copy
import json
from dataclasses import replace

import pytest
from test_active import active, dispatch_rows
from test_completion_reservation import script
from test_engine_shadow import observed
from test_engine_state import DirectClient, layout
from test_inprocess import batch, request
from test_tier_chain import directory, put
from test_tier_pricing import arm

from kvcompass_ascend import inprocess
from kvcompass_ascend.engine_state import EngineRegistry
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.native_gain import check_coalesced_rank, native_gain_evidence

configure = script("configure_from_log")
audit = script("audit_execution_path").assess


def view(native, n=2):
    return dict(rank=native, scores=[1] * n, waiting=[0] * n, kv_usage=[0.0] * n, inflight=[16] * n)


@pytest.mark.parametrize("medium", ["CPU", "SSD"])
def test_local_backup_metadata_is_directional_not_a_price(medium):
    cut = 40320
    d = directory({0: "full", 1: "checkpoint", 2: "checkpoint", 3: "checkpoint"}, fixed=[cut])
    cfg = d.cfg
    cfg.beta_ms_per_token = [0.09711711] * 2
    cfg.gamma_ms_per_token, cfg.gamma_ssd_ms_per_token = 0.00167901, 0.01176231
    cfg.ssd_fixed_overhead_ms = 6.34995
    configure.apply_admission(cfg, "native_ttft", balance_equal_cache=True)
    for g in cfg.group_modes:
        put(d, 0, "GPU", 0, cut, group=g, size=384)
        put(d, 1, medium, 0, cut, group=g, size=384)
    p = arm(d)
    p.belief[0] = 0.8
    dec = p.decide(list(range(cut + 1))).to_dict()
    assert dec["tier_quotes"][0]["shared_floor_hbm"] == cut

    def run(native, old=False, pressure=False):
        c = replace(cfg, affinity_legacy_equal_cache=old)
        native_view = view(native)
        if pressure:
            native_view.update(waiting=[1, 0], kv_usage=[0.9, 0], scores=[2, 1])
        dec["queue_ms"] = [1000, 1500] if native else [1500, 1000]
        dec["rank"] = 1 - native
        return native_gain_evidence(c, dec, native_view, cut + 1, prefill_work_ms=dec["queue_ms"])

    assert run(1, old=True)["gate"] == "no_native_cache_advantage"
    fixed = run(1)
    assert fixed["gate"] is None and fixed["candidate_basis"] == "queue_only"
    assert fixed["estimated_net_saving_ms"] == pytest.approx(500)
    assert fixed["queue_peers"] == [0] and not fixed["all_ranks_equal"]
    assert run(0)["gate"] == "no_native_cache_advantage"
    assert run(1, pressure=True)["gate"] == "kv_pressure"


def test_pairwise_ignores_irrelevant_third_rank_and_never_steals_a_faster_cache_win():
    cfg = observed().cfg
    cfg.hbm_load_mode, cfg.engine_contract = "off", None
    cfg.workers, cfg.beta_ms_per_token, cfg.network_ms = 3, [1.0] * 3, [0.0] * 3
    cfg.validate()
    dec = dict(
        rank=2,
        matches=[0, 0, 4],
        tiers=[0, 0, 1],
        effective_belief=[1] * 3,
        queue_ms=[30, 10, 11],
        scores_ms=[50, 30, 27],
    )
    evidence = native_gain_evidence(cfg, dec, view(0, 3), 20, prefill_work_ms=[30, 10, 11])
    assert evidence["candidate_rank"] == 2 and evidence["candidate_basis"] == "cache"
    assert evidence["queue_peers"] == [1]
    # Exclude the better holder. The cold pair still admits its faster destination.
    evidence = native_gain_evidence(cfg, dec, view(0, 3), 20, prefill_work_ms=[30, 10, 11], unavailable=[2])
    assert evidence["candidate_rank"] == 1 and evidence["candidate_basis"] == "queue_only"


def test_throughput_prefers_lower_decode_interference_and_vetoes_unsafe_peer():
    cfg = observed().cfg
    cfg.hbm_load_mode, cfg.engine_contract = "off", None
    cfg.workers, cfg.beta_ms_per_token, cfg.network_ms = 3, [1.0] * 3, [0.0] * 3
    dec = dict(
        rank=1,
        matches=[0] * 3,
        tiers=[0] * 3,
        effective_belief=[1] * 3,
        queue_ms=[50, 10, 20],
        scores_ms=[150, 110, 120],
    )
    native = view(0, 3)

    def run(mode, decode):
        cfg.affinity_throughput_mode = mode
        cfg.validate()
        return native_gain_evidence(
            cfg, dec, native, 100, prefill_work_ms=dec["queue_ms"], decode_counts=decode
        )

    assert run("off", [1, 16, 1])["candidate_rank"] == 1
    result = run("active", [1, 16, 1])
    assert result["gate"] is None and result["candidate_rank"] == 2
    assert result["rank_gates"][1] == "decode_pressure"
    assert result["throughput"]["cost_ms"] == [156.25, 210, 126.25]
    assert check_coalesced_rank(cfg, native, 1, result["unpriced_estimates_ms"], result["throughput"]) == (
        "coalesce_decode_pressure",
        40,
    )
    assert run("active", [1, 16, 16])["gate"] == "decode_pressure"
    assert run("active", [0, 0, 0])["candidate_rank"] == 1
    for invalid in (None, [1, 1], [1, 17, 2], [0, True, 1]):
        assert run("active", invalid)["gate"] == "throughput_missing_load"


@pytest.mark.parametrize(
    "option",
    [
        {"affinity_throughput_mode": "active"},
        {"affinity_throughput_mode": "observe"},
        {"affinity_throughput_mode": "sometimes"},
        {"affinity_conditional_reload": True},
        {"affinity_legacy_equal_cache": True},
    ],
)
def test_reject_new_switches_on_hbm(cfg, option):
    with pytest.raises(ValueError):
        replace(cfg, **option).validate()


async def run_offload(tmp_path, mode, *, coalesce=False):
    cfg = observed().cfg
    cfg.hbm_load_mode = "off"
    cfg.affinity_throughput_mode = mode
    cfg.beta_ms_per_token = [1.0, 1.0]
    cfg.validate()
    client, state = active(
        cfg, tmp_path, inflight_coalesce=coalesce, inflight_coalesce_block=2, inflight_coalesce_min_blocks=2
    )
    for i in range(2):
        record = layout(i, f"epoch-{i}")
        record.update(engine_state_offload=True, engine_state_offload_tiers=True, engine_state_ssd=True)
        registry = EngineRegistry(record)
        await EngineStateSubscriber(cfg, state.discovery, i, client=DirectClient(registry)).restore()
    client.get_core_engine_for_request(request("p", prompt_token_ids=[1] * 18, data_parallel_rank=0))
    client.get_core_engine_for_request(request("d", prompt_token_ids=[5] * 40, data_parallel_rank=1))
    await client.process_engine_outputs(client, batch("d", 1, cached=0, done=False))
    client.eng_start_index = 0
    client.get_core_engine_for_request(request("n", prompt_token_ids=[5] * 40))
    row = dispatch_rows(state)[-1]
    for rid, r in [("p", 0), ("d", 1), ("n", row["dispatch_rank"])]:
        await client.process_engine_outputs(client, batch(rid, r, cached=0))
    assert not state.pending and not state.policy.reservations
    return state, row


@pytest.mark.parametrize("coalesce", [False, True])
async def test_shadow_is_passive_and_active_vetoes_even_after_coalescing(tmp_path, coalesce):
    control, baseline = await run_offload(tmp_path / "old", "off", coalesce=coalesce)
    shadow, sr = await run_offload(tmp_path / "observe", "observe", coalesce=coalesce)
    system, ar = await run_offload(tmp_path / "active", "active", coalesce=coalesce)
    for state, row in ((control, baseline), (shadow, sr), (system, ar)):
        report = audit(state.cfg, list(state.rows), state.snapshot())
        assert report["passed"], report
        assert row["load_snapshot"]["native_lb"]["rank"] == 0
    assert baseline["dispatch_rank"] == sr["dispatch_rank"] == 1
    assert sr["coalesce_applied"] is coalesce
    assert ar["dispatch_rank"] == 0 and ar["fallback_reason"] == "decode_pressure"
    assert not ar["coalesce_applied"]
    assert sr["admission"]["throughput"] == ar["admission"]["throughput"]
    assert system.counters["throughput_ordinary_changes"] == 1
    ar["load_snapshot"]["decode_counts"] = [0, 0]
    assert not audit(system.cfg, list(system.rows), system.snapshot())["passed"]


async def test_audit_requires_observed_throughput_and_matching_counters(tmp_path):
    rt, row = await run_offload(tmp_path, "active")
    status = copy.deepcopy(rt.snapshot())
    status["counters"]["throughput_evaluated"] += 1
    assert not audit(rt.cfg, list(rt.rows), status)["checks"]["throughput_observed"]
    row["admission"] = None
    assert not audit(rt.cfg, list(rt.rows), rt.snapshot())["passed"]


async def test_shadow_error_does_not_hide_dispatch(monkeypatch, tmp_path):
    def broken(*args):
        raise RuntimeError("diagnostic only")

    monkeypatch.setattr(inprocess, "throughput_projection", broken)
    rt, row = await run_offload(tmp_path, "observe")
    assert row["dispatch_rank"] == 1 and not rt.last_error
    assert rt.counters["throughput_shadow_errors"] == 1
    assert row["admission"]["throughput"]["available"] is False


async def test_old_epoch_replay_preserves_config_identity(tmp_path):
    rt, row = await run_offload(tmp_path, "off")
    history = copy.deepcopy(list(rt.rows))
    history[0].pop("pairwise_balance_revision")
    original = json.dumps(rt.cfg.to_dict())
    assert audit(rt.cfg, history, rt.snapshot())["passed"]
    assert json.dumps(rt.cfg.to_dict()) == original
