"""V7 protects the audited native pressure choice, preserving one dispatch and native state."""

import copy
import json
import random

import pytest
from conftest import store
from test_active import active, dispatch_rows
from test_completion_reservation import script
from test_inprocess import batch, request, source_type

from kvcompass_ascend.active import native_lb_view
from kvcompass_ascend.config import Config, with_native_pressure_guard


@pytest.mark.parametrize("workers", [2, 4])
def test_read_only_native_preview_matches_pinned_selector_across_pressure_counts_and_ties(workers):
    rng = random.Random(71 + workers)
    for _ in range(200):
        client = source_type()()
        client.core_engines = [bytes([rank, 0]) for rank in range(workers)]
        client.engine_ranks_managed = list(range(workers))
        client.client_count = rng.choice([1, 2])
        client.lb_engines = [
            [rng.randrange(8), rng.randrange(12), rng.choice([0, 0.5, 0.8, 1])] for _ in range(workers)
        ]
        client.engine_inflight.update({engine: rng.randrange(20) for engine in client.core_engines})
        client.eng_start_index = rng.randrange(workers)
        before = copy.deepcopy(vars(client))
        preview = native_lb_view(client)
        assert vars(client) == before
        expected = client.get_core_engine_for_request(request())
        assert expected == client.core_engines[preview["rank"]]
        assert len(client.reqs_in_flight) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting,usage,reason", [(1, 0.99, "kv_pressure"), (1, 0.5, None), (0, 0.99, None)])
async def test_warm_gain_cannot_override_higher_waiting_kv_pressure_but_survives_safe_cases(
    cfg, tmp_path, waiting, usage, reason
):
    cfg = with_native_pressure_guard(cfg)
    client, state = active(cfg, tmp_path)
    client.lb_engines = [[1, 0, 0], [waiting, 1 - waiting, usage]]
    chosen = 0 if reason else 1
    before_req = request("r")
    saved = copy.deepcopy(vars(before_req))
    assert client.get_core_engine_for_request(before_req) == client.core_engines[chosen]
    assert vars(before_req) == saved
    row = dispatch_rows(state)[0]
    assert row["decision"]["rank"] == 1 and row["fallback_reason"] == reason
    assert row["admission"]["mode"] == "native_pressure"
    assert row["admission"]["gain_over_native_tokens"] == 4
    assert state.snapshot()["affinity_admission"]["mode"] == "native_pressure"
    assert client.reqs_in_flight == {"r": client.core_engines[chosen]}
    assert sum(client.engine_inflight.values()) == 1
    await client.process_engine_outputs(client, batch("r", chosen, cached=4 if chosen == 1 else 0))
    assert state.counters["dispatches"] == state.counters["finished"] == 1
    assert not state.pending and not state.phases.entries and not state.policy.reservations
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())
    profile = script("analyze_router_log").analyze(list(state.rows))
    assert profile["native_choice"]["fallback_native_rank_mismatches"] == 0
    assert profile["native_choice"]["active_overrode_higher_kv_pressure"] == 0
    assert profile["candidate_backend_visibility"]["paired_backend_feedback"] == 1


@pytest.mark.parametrize("equal_cached", [False, True])
def test_equal_reuse_keeps_actual_native_choice_instead_of_overriding_for_a_tie(cfg, tmp_path, equal_cached):
    cfg = with_native_pressure_guard(cfg)
    client, state = active(cfg, tmp_path)
    if equal_cached:
        for group in (0, 1):
            state.discovery.apply(0, store(group=group))
    req = request(prompt_token_ids=[1, 2, 3, 4, 5] if equal_cached else [9] * 5)
    client.eng_start_index = 1
    assert client.get_core_engine_for_request(req) == client.core_engines[1]
    row = dispatch_rows(state)[0]
    assert row["decision"]["rank"] == 0
    assert row["fallback_reason"] == "no_native_cache_advantage"
    assert row["decision"]["matches"] == ([4, 4] if equal_cached else [0, 0])
    assert sum(client.engine_inflight.values()) == 1 and len(client.reqs_in_flight) == 1


def test_native_already_best_avoids_an_unnecessary_override(cfg, tmp_path):
    client, state = active(with_native_pressure_guard(cfg), tmp_path)
    client.eng_start_index = 1
    assert client.get_core_engine_for_request(request()) == client.core_engines[1]
    assert dispatch_rows(state)[0]["fallback_reason"] == "native_already_best"


def test_unavailable_preview_falls_back_without_breaking_native_dispatch(cfg, tmp_path, monkeypatch):
    client, state = active(with_native_pressure_guard(cfg), tmp_path)

    def unavailable(_):
        raise ValueError("unavailable optional context")

    monkeypatch.setattr("kvcompass_ascend.inprocess.native_lb_view", unavailable)
    assert client.get_core_engine_for_request(request()) == client.core_engines[0]
    assert dispatch_rows(state)[0]["fallback_reason"] == "native_pressure_unavailable"
    assert state.last_error is None and sum(client.engine_inflight.values()) == 1


def test_generator_and_validation_preserve_v5_beta_namespace_and_do_not_enable_completion(cfg, tmp_path):
    original = copy.deepcopy(cfg.to_dict())
    source, output = tmp_path / "v5.json", tmp_path / "v7.json"
    source.write_text(json.dumps(original))
    result = script("configure_native_pressure").run(source, output)
    candidate = Config.load(output)
    assert candidate.beta_ms_per_token == cfg.beta_ms_per_token
    assert candidate.prefill_reservation_release == "first_token"
    assert candidate.namespace == cfg.namespace and cfg.to_dict() == original
    changed = {
        key
        for key in original.keys() | candidate.to_dict().keys()
        if original.get(key) != candidate.to_dict().get(key)
    }
    assert changed == set(result["changed_fields"])
    with pytest.raises(ValueError, match="already exists"):
        script("configure_native_pressure").run(source, output)
    cfg.affinity_max_inflight_skew = None
    source.write_text(json.dumps(cfg.to_dict()))
    already_null = script("configure_native_pressure").run(source, tmp_path / "v7_null.json")
    assert "affinity_max_inflight_skew" not in already_null["changed_fields"]
    for field, value in (
        ("prefill_reservation_release", "completion"),
        ("affinity_max_inflight_skew", 2),
        ("affinity_admission_enabled", False),
    ):
        bad = copy.deepcopy(candidate)
        setattr(bad, field, value)
        with pytest.raises(ValueError):
            bad.validate()
