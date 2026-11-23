"""Separate cache-advantage admission from the fixed request-count cutoff."""

import copy
import json

import pytest
from conftest import store
from test_active import active, dispatch_rows
from test_inprocess import batch, request, source_type

from kvcompass_ascend.config import Config


def reuse_only(cfg):
    cfg.affinity_admission_enabled = True
    cfg.affinity_max_inflight_skew = None
    cfg.validate()


@pytest.mark.parametrize("equal_warm", [False, True])
def test_reuse_only_delegates_cold_and_uniform_cache_to_native_exactly_once(cfg, tmp_path, equal_warm):
    reuse_only(cfg)
    client, runtime = active(cfg, tmp_path)
    if equal_warm:
        for group in (0, 1):
            runtime.discovery.apply(0, store(group=group))
    probe = request(prompt_token_ids=[1, 2, 3, 4, 5] if equal_warm else [9] * 5)
    before = copy.deepcopy(vars(probe))
    original = source_type()()
    expected = original.get_core_engine_for_request(copy.deepcopy(probe))
    assert client.get_core_engine_for_request(probe) == expected
    assert vars(probe) == before
    assert client.reqs_in_flight == original.reqs_in_flight
    assert client.engine_inflight == original.engine_inflight
    assert client.lb_engines == original.lb_engines and client.eng_start_index == original.eng_start_index
    row = dispatch_rows(runtime)[0]
    assert row["fallback_reason"] == "no_cache_advantage" and row["override_rank"] is None
    assert row["admission"]["mode"] == "reuse_only" and row["admission"]["max_inflight_skew"] is None
    assert runtime.snapshot()["affinity_admission"] == dict(
        enabled=True, mode="reuse_only", max_inflight_skew=None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cap,chosen", [(None, 1), (2, 0)])
async def test_relative_gain_above_two_decodes_retains_paper_score_when_cutoff_is_disabled(
    cfg, tmp_path, cap, chosen
):
    cfg.affinity_admission_enabled = True
    cfg.affinity_max_inflight_skew = cap
    cfg.beta_ms_per_token = [100, 100]
    client, runtime = active(cfg, tmp_path)
    for i in range(3):
        rid = f"busy{i}"
        client.get_core_engine_for_request(request(rid, data_parallel_rank=1))
        await client.process_engine_outputs(client, batch(rid, 1, done=False))
    probe = request("probe")
    original = copy.deepcopy(vars(probe))
    assert client.get_core_engine_for_request(probe) == client.core_engines[chosen]
    row = dispatch_rows(runtime)[-1]
    assert row["decision"]["rank"] == 1 and row["admission"]["candidate_inflight_skew"] == 3
    assert row["fallback_reason"] == (None if cap is None else "inflight_skew")
    assert row["routing_mode"] == ("active" if cap is None else "native")
    assert vars(probe) == original and sum(client.engine_inflight.values()) == 4
    await client.process_engine_outputs(client, batch("probe", chosen, cached=4 if chosen == 1 else 0))
    for i in range(3):
        await client.process_engine_outputs(client, batch(f"busy{i}", 1))
    assert runtime.counters["dispatches"] == runtime.counters["finished"] == 4
    assert not runtime.pending and not runtime.phases.entries and not runtime.policy.reservations
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())
    assert runtime.counters["observer_errors"] == runtime.counters["actual_rank_mismatch"] == 0


def test_reuse_only_preserves_the_joint_score_busy_holder_can_still_lose(cfg, tmp_path):
    reuse_only(cfg)
    client, runtime = active(cfg, tmp_path)
    client.get_core_engine_for_request(request("busy", data_parallel_rank=1, prompt_token_ids=[9] * 40))
    assert client.get_core_engine_for_request(request("probe")) == client.core_engines[0]
    row = dispatch_rows(runtime)[-1]
    assert row["decision"]["matches"] == [0, 4] and row["decision"]["rank"] == 0
    assert row["fallback_reason"] == "no_cache_advantage"


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled,chosen", [(False, 1), (True, 0)])
async def test_cold_prompt_does_not_override_native_for_a_beta_advantage_while_decode_is_underpriced(
    cfg, tmp_path, enabled, chosen
):
    cfg.beta_ms_per_token = [2, 1]
    cfg.affinity_admission_enabled = enabled
    cfg.affinity_max_inflight_skew = None
    client, runtime = active(cfg, tmp_path)
    client.get_core_engine_for_request(request("decode", data_parallel_rank=1))
    await client.process_engine_outputs(client, batch("decode", 1, done=False))
    assert (
        client.get_core_engine_for_request(request("cold", prompt_token_ids=[9] * 5))
        == client.core_engines[chosen]
    )
    row = dispatch_rows(runtime)[-1]
    assert row["decision"]["matches"] == [0, 0]
    assert row["decision"]["scores_ms"] == [10, 6]  # Legacy prefers the faster beta despite a live decode.
    assert row["fallback_reason"] == ("no_cache_advantage" if enabled else None)
    await client.process_engine_outputs(client, batch("cold", chosen, cached=0))
    await client.process_engine_outputs(client, batch("decode", 1))
    assert runtime.counters["dispatches"] == runtime.counters["finished"] == 2
    assert not runtime.pending and not runtime.policy.reservations and not runtime.phases.entries
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())


@pytest.mark.parametrize(
    "gate", ["explicit_rank", "cache_salt", "stale_metrics", "manual_disable", "time_budget"]
)
def test_reuse_only_keeps_existing_bypass_and_freshness_guards(cfg, tmp_path, monkeypatch, gate):
    reuse_only(cfg)
    client, runtime = active(cfg, tmp_path)
    fields = {}
    if gate == "explicit_rank":
        fields["data_parallel_rank"] = 0
    elif gate == "cache_salt":
        fields["cache_salt"] = "private"
    elif gate == "stale_metrics":
        runtime.policy.metrics_at = 0
    elif gate == "manual_disable":
        runtime.active_disabled_by_file = True
    else:
        monkeypatch.setattr("kvcompass_ascend.inprocess.measured_us", lambda started: 1_000_001)
    req = request(**fields)
    before = copy.deepcopy(vars(req))
    client.get_core_engine_for_request(req)
    row = dispatch_rows(runtime)[0]
    assert row["fallback_reason"] == gate and row["override_rank"] is None
    assert vars(req) == before and runtime.counters["native_fallback"] == 1
    assert sum(client.engine_inflight.values()) == 1


def test_null_cutoff_roundtrips_without_changing_legacy_control_defaults(cfg, tmp_path):
    original = cfg.fingerprint()
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg.to_dict()))
    assert Config.load(path).fingerprint() == original
    assert cfg.affinity_max_inflight_skew == 2 and not cfg.affinity_admission_enabled
    reuse_only(cfg)
    path.write_text(json.dumps(cfg.to_dict()))
    loaded = Config.load(path)
    assert loaded.affinity_max_inflight_skew is None and loaded.affinity_admission_enabled
    assert loaded.fingerprint() == cfg.fingerprint()


@pytest.mark.parametrize("value", ["none", "null", False, -1, 2.5])
def test_null_does_not_relax_validation_of_other_invalid_cutoffs(cfg, value):
    cfg.affinity_max_inflight_skew = value
    with pytest.raises(ValueError):
        cfg.validate()
