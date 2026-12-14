"""Offload observation must never take a dispatch away from Q."""

import copy
import json
from types import SimpleNamespace as NS

import pytest
from conftest import store
from test_active import active, dispatch_rows
from test_completion_reservation import script
from test_engine_load import progress, req, trial
from test_engine_state import DirectClient, layout
from test_inprocess import request
from test_tier_chain import directory
from test_tier_pricing import arm

from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_load import RELOAD_ACCOUNTING, build_features, shadow_forecast
from kvcompass_ascend.engine_state import EngineRegistry, contract_digest, layout_contract
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber

configure = script("configure_from_log")


def observed(*, ssd=True):
    d = directory({0: "full", 1: "checkpoint"})
    cfg = d.cfg
    cfg.ssd_enabled = ssd
    cfg.ssd_scope = "shared" if ssd else "per_rank"
    record = layout()
    record.update(engine_state_offload=True, engine_state_offload_tiers=True, engine_state_ssd=ssd)
    cfg.engine_contract = layout_contract(record)
    configure.apply_admission(cfg, "native_ttft", balance_equal_cache=True)
    cfg.hbm_load_mode = "observe"
    cfg.validate()
    return d


def snapshots(cfg):
    snapshots = [
        progress(requests=[req("d", computed=100)]),
        progress(1, [req("p", computed=60, running=False)]),
    ]
    snapshots[1]["requests"][0].update(waiting_remote_kv=True, local_kv_tokens=40, remote_kv_tokens=20)
    for row in snapshots:
        row["layout_sha256"] = contract_digest(cfg.engine_contract)
    return snapshots


@pytest.mark.parametrize("ssd", [False, True])
def test_shadow_counts_each_request_once_and_bounds_unknown_tier(ssd):
    d = observed(ssd=ssd)
    cfg = d.cfg
    cfg.ssd_fixed_overhead_ms = 2
    entries = {
        "p": dict(rank=1, prompt_tokens=100, phase="prefill", prefill_work_ms=10),
        "q": dict(rank=1, prompt_tokens=100, phase="prefill", prefill_work_ms=3),
    }
    features = build_features(cfg, snapshots(cfg), entries, [1, 2])
    assert features["external_medium"] == ("unknown" if ssd else "dram")
    remote = features["per_rank"][1]
    assert remote["waiting_remote_kv_tokens"] == 20
    assert remote["waiting_reload_low_ms"] == pytest.approx(0.04)
    assert remote["waiting_reload_ms"] == pytest.approx(2.4 if ssd else 0.04)
    assert remote["unacknowledged_requests"] == 1
    dec = arm(d).decide(list(range(100)))
    snapshot = dec.to_dict()
    forecast = shadow_forecast(cfg, features, dec, 100, 512)
    assert forecast["available"] and not forecast["calibrated"]
    assert forecast["decode_counts"] == [1, 0]
    assert forecast["remaining_work_ms"] == pytest.approx([0, 9.4 if ssd else 7.04])
    assert forecast["request_ms"] == pytest.approx([10, 10])
    assert dec.to_dict() == snapshot
    remote["unknown_inflight"] = 1
    assert not shadow_forecast(cfg, features, dec, 100, 512)["available"]
    cfg.hbm_load_mode = "active"
    with pytest.raises(ValueError, match="engine progress"):
        cfg.validate()


@pytest.mark.parametrize("stale", [False, True])
async def test_shadow_after_budget_does_not_change_runtime_placement(tmp_path, stale):
    cfg = observed().cfg

    async def run(mode):
        control = copy.deepcopy(cfg)
        control.hbm_load_mode = mode
        client, state = active(control, tmp_path / mode)
        for i, snapshot in enumerate(snapshots(control)):
            record = layout(i, snapshot["engine_epoch"])
            record.update(engine_state_offload=True, engine_state_offload_tiers=True, engine_state_ssd=True)
            registry = EngineRegistry(record)
            registry.progress = snapshot
            if i == 1:
                registry.ingest([store(), store(group=1)])
            subscriber = EngineStateSubscriber(
                control, state.discovery, i, client=DirectClient(registry), on_progress=state.engine_progress
            )
            await subscriber.restore()
            if stale:
                state.policy.engine_progress[i]["received_monotonic"] = 0
        client.get_core_engine_for_request(request(sampling_params=NS(max_tokens=512, extra_args=None)))
        return dispatch_rows(state)[0]

    original, shadow = await run("off"), await run("observe")
    for field in ("dispatch_rank", "routing_mode", "fallback_reason", "admission", "override_rank"):
        assert shadow[field] == original[field]
    assert shadow["dispatch_rank"] == 1
    assert original["engine_load_forecast"] is None
    forecast = shadow["engine_load_forecast"]
    if stale:
        assert not forecast["available"] and "stale" in forecast["reason"]
    else:
        assert forecast["available"] and forecast["rank"] == 0
        assert forecast["legacy_rank"] == 1


def write_trial(cfg, tmp_path, pid, perfect_legacy):
    info = dict(journal=f"{pid}.jsonl", status=f"{pid}.json")
    identity = dict(pid=pid, config_sha256=cfg.fingerprint())
    events = [dict(type="start", time=pid, **identity)]
    samples = trial([pid, pid], cfg)["samples"]
    for n, sample in enumerate(samples):
        features = sample["features"]
        features.update(reload_accounting=RELOAD_ACCOUNTING)
        for row in features["per_rank"]:
            row["waiting_remote_kv_requests"] = 0
        end = int(sample["y"] * 1e6)
        old = sample["y"] if perfect_legacy else 150.0
        forecast = dict(
            available=True,
            mode="observe",
            calibrated=False,
            request_ms=[3.0, 3.0],
            legacy_first_token_estimates_ms=[old, old],
        )
        rank = sample["rank"]
        common = dict(pid=pid, request_id=str(n), engine_index=rank)
        events.extend(
            [
                dict(
                    type="dispatch",
                    monotonic_ns=0,
                    dispatch_rank=rank,
                    prompt_tokens=50,
                    requested_output_tokens=512,
                    engine_load_features=features,
                    engine_load_forecast=forecast,
                    decision=dict(queue_ms=[old - 3, old - 3]),
                    **common,
                ),
                dict(type="first_token", monotonic_ns=end, **common),
                # Vary realized cache feedback to catch accidental leakage into held-out estimates.
                dict(
                    type="finish",
                    monotonic_ns=end + 100_000_000,
                    generated_tokens=512,
                    actual_cached_tokens=n % 20,
                    actual_local_cached_tokens=0,
                    actual_external_cached_tokens=n % 20,
                    **common,
                ),
            ]
        )
    (tmp_path / info["journal"]).write_text("\n".join(map(json.dumps, events)))
    status = dict(
        started_at=pid,
        hbm_load_mode="observe",
        pending_tracking=0,
        reservation_count=0,
        journal_queued=0,
        counters=dict(dispatches=len(samples), finished=len(samples)),
        **identity,
    )
    (tmp_path / info["status"]).write_text(json.dumps(status))
    return info


@pytest.mark.parametrize("perfect_legacy", [False, True])
def test_shadow_fit_compares_dispatch_only_estimates_and_never_exports_active(tmp_path, perfect_legacy):
    cfg = observed().cfg
    config = tmp_path / "obs.json"
    config.write_text(json.dumps(cfg.to_dict()))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                schema="hbm-cost-inputs-v1",
                fit=[write_trial(cfg, tmp_path, 1, perfect_legacy)],
                validation=[write_trial(cfg, tmp_path, 2, perfect_legacy)],
            )
        )
    )
    path = tmp_path / "candidate.json"
    result = script("fit_hbm_cost").run(config, manifest, tmp_path / "report.json", path)
    validation = result["validation"]
    assert validation["candidate"]["mae_ms"] == pytest.approx(0)
    assert validation["per_rank"][0]["mean_first_to_finish_ms"] == 100
    assert validation["per_rank"][1]["mean_decode_occupancy"] == pytest.approx(1)
    if perfect_legacy:
        assert validation["legacy"]["mae_ms"] == pytest.approx(0)
        assert not result["passed"] and not path.exists()
    else:
        assert result["passed"] and result["output_mode"] == "observe"
        candidate = Config.load(path)
        assert candidate.hbm_load_model["shadow_only"]
        candidate.hbm_load_mode = "active"
        with pytest.raises(ValueError, match="engine progress"):
            candidate.validate()
        with pytest.raises(ValueError, match="observations"):
            configure.apply_admission(candidate, "off")
