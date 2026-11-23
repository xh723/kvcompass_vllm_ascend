"""Homogeneous-beta experiment preserves joint scoring and native lifecycle ownership."""

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
from test_active import active, dispatch_rows
from test_inprocess import batch, request

from kvcompass_ascend.config import Config, with_shared_beta


def test_shared_beta_changes_only_the_measured_prior_vector_without_mutating_source(cfg):
    cfg.beta_ms_per_token = [0.07066427457097214, 0.06907618665057377]
    before = copy.deepcopy(cfg.to_dict())
    candidate = with_shared_beta(cfg)
    expected = copy.deepcopy(before)
    expected["beta_ms_per_token"] = [math.fsum(before["beta_ms_per_token"]) / 2] * 2
    assert candidate.to_dict() == expected and cfg.to_dict() == before
    assert candidate.namespace == cfg.namespace
    assert not candidate.affinity_admission_enabled and candidate.load_model == "legacy"


@pytest.mark.asyncio
@pytest.mark.parametrize("shared,chosen", [(False, 1), (True, 0)])
async def test_cold_40k_prompt_uses_queue_when_beta_is_shared_and_still_dispatches_active(
    cfg, tmp_path, shared, chosen
):
    cfg.beta_ms_per_token = [0.07066427457097214, 0.06907618665057377]
    if shared:
        cfg = with_shared_beta(cfg)
    client, runtime = active(cfg, tmp_path)
    client.get_core_engine_for_request(request("decode", data_parallel_rank=1))
    await client.process_engine_outputs(client, batch("decode", 1, done=False))
    cold = request("cold", prompt_token_ids=[9] * 40001)
    original = copy.deepcopy(vars(cold))
    assert client.get_core_engine_for_request(cold) == client.core_engines[chosen]
    row = dispatch_rows(runtime)[-1]
    assert runtime.snapshot()["beta_ms_per_token"] == cfg.beta_ms_per_token
    assert row["decision"]["matches"] == [0, 0] and row["decision"]["queue_ms"] == [0, 1]
    assert row["routing_mode"] == "active" and row["fallback_reason"] is None
    assert runtime.counters["fallback_no_cache_advantage"] == 0 and vars(cold) == original
    if shared:
        assert row["decision"]["scores_ms"][1] - row["decision"]["scores_ms"][0] == pytest.approx(1)
    else:
        assert row["decision"]["scores_ms"][0] - row["decision"]["scores_ms"][1] > 60
    assert sum(client.engine_inflight.values()) == 2
    await client.process_engine_outputs(client, batch("cold", chosen, cached=0))
    await client.process_engine_outputs(client, batch("decode", 1))
    assert runtime.counters["dispatches"] == runtime.counters["finished"] == 2
    assert not runtime.pending and not runtime.phases.entries and not runtime.policy.reservations
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())


@pytest.mark.asyncio
async def test_shared_prior_keeps_a_profitable_warm_holder_despite_multiple_decodes(cfg, tmp_path):
    cfg.beta_ms_per_token = [2.0, 1.0]
    cfg = with_shared_beta(cfg)
    client, runtime = active(cfg, tmp_path)
    for i in range(3):
        client.get_core_engine_for_request(request(f"busy{i}", data_parallel_rank=1))
        await client.process_engine_outputs(client, batch(f"busy{i}", 1, done=False))
    assert client.get_core_engine_for_request(request("warm")) == client.core_engines[1]
    row = dispatch_rows(runtime)[-1]
    assert row["decision"]["matches"] == [0, 4] and row["decision"]["scores_ms"] == [7.5, 4.5]
    assert row["routing_mode"] == "active" and row["admission"] is None
    for rid in ["warm", "busy0", "busy1", "busy2"]:
        await client.process_engine_outputs(client, batch(rid, 1))
    assert runtime.counters["dispatches"] == runtime.counters["finished"] == 4
    assert not runtime.pending and not runtime.policy.reservations and not runtime.phases.entries
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())


@pytest.mark.parametrize("fault", ["admission", "policy", "native", "phase", "cpu", "migration", "disabled"])
def test_shared_beta_refuses_to_mix_other_experiments(cfg, fault):
    if fault == "admission":
        cfg.affinity_admission_enabled = True
    elif fault == "policy":
        cfg.policy = "least_load"
    elif fault == "native":
        cfg.index_backend = "native"
    elif fault == "phase":
        from test_phase_load import enable

        enable(cfg)
    elif fault == "cpu":
        cfg.cpu_enabled, cfg.gamma_ms_per_token = True, 0.01
    elif fault == "migration":
        cfg.migration_enabled = True
    else:
        cfg.affinity_enabled = False
    with pytest.raises(ValueError, match="legacy exact V1"):
        with_shared_beta(cfg)


def test_cli_saves_valid_config_preserves_source_and_refuses_overwrite(cfg, tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts/configure_shared_beta.py"
    spec = importlib.util.spec_from_file_location("configure_shared_beta_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg.beta_ms_per_token = [2.0, 1.0]
    source, target = tmp_path / "control.json", tmp_path / "nested/shared.json"
    source.write_text(json.dumps(cfg.to_dict()))
    original = source.read_bytes()
    result = module.run(source, target)
    assert result["changed_fields"] == ["beta_ms_per_token"]
    assert result["shared_beta_ms_per_token"] == 1.5
    assert Config.load(target).beta_ms_per_token == [1.5, 1.5]
    assert source.read_bytes() == original
    saved = target.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        module.run(source, target)
    assert target.read_bytes() == saved
