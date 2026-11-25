"""V8 rejects cache-neutral or unpriced latency-negative overrides; native owns the only dispatch."""

import copy
import json
from pathlib import Path

import pytest
from test_active import active, dispatch_rows
from test_completion_reservation import script
from test_inprocess import batch, request

from kvcompass_ascend.config import Config, with_native_gain_guard
from kvcompass_ascend.native_gain import native_gain_evidence


def decision(queue=(10, 60), belief=(1, 1), matches=(0, 40)):
    return dict(
        rank=1,
        matches=list(matches),
        tiers=[1, 1],
        effective_belief=list(belief),
        queue_ms=list(queue),
        capacity_price=8,
        scores_ms=[910, 600],
    )


def test_single_request_gate_does_not_multiply_prefill_savings_by_global_capacity_price(cfg):
    result = native_gain_evidence(cfg, decision(), {"rank": 0}, 100)
    assert result["gate"] == "no_native_latency_advantage"
    assert result["effective_gain_over_native_tokens"] == result["estimated_prefill_saving_ms"] == 40
    assert result["estimated_net_saving_ms"] == -10
    assert result["capacity_price_used_for_admission"] is False


@pytest.mark.parametrize(
    "queue,belief,matches,gate",
    [
        ((10, 30), (1, 1), (0, 40), None),
        ((10, 30), (1, 0.1), (0, 40), "no_native_latency_advantage"),
        ((10, 10), (1, 1), (40, 40), "no_native_cache_advantage"),
        ((10, 10), (1, 1), (0, 0), "no_native_cache_advantage"),
    ],
)
def test_only_relative_and_latency_positive_claims_are_admitted(cfg, queue, belief, matches, gate):
    assert native_gain_evidence(cfg, decision(queue, belief, matches), {"rank": 0}, 100)["gate"] == gate


@pytest.mark.asyncio
@pytest.mark.parametrize("warm", [False, True])
async def test_v8_executes_pinned_native_lifecycle_once_restores_rank_and_cleans_reservations(
    cfg, tmp_path, warm
):
    candidate = with_native_gain_guard(cfg)
    client, state = active(candidate, tmp_path)
    state.policy.queues = lambda: [0.0, 0.0]
    req = request(prompt_token_ids=[1, 2, 3, 4, 5] if warm else [9] * 5)
    if not warm:
        client.eng_start_index = 1
    original = copy.deepcopy(vars(req))
    chosen = client.get_core_engine_for_request(req)
    row = dispatch_rows(state)[0]
    assert chosen == client.core_engines[1] and vars(req) == original
    assert row["routing_mode"] == ("active" if warm else "native")
    assert row["fallback_reason"] == (None if warm else "no_native_cache_advantage")
    assert row["admission"]["mode"] == "native_gain"
    assert len(client.reqs_in_flight) == sum(client.engine_inflight.values()) == 1
    await client.process_engine_outputs(client, batch(req.request_id, 1, cached=4 if warm else 0))
    assert state.counters["dispatches"] == state.counters["finished"] == 1
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())
    assert not state.pending and not state.policy.reservations and not state.phases.entries


def test_missing_native_context_falls_back_without_observer_failure_or_duplicate_dispatch(
    cfg, tmp_path, monkeypatch
):
    client, state = active(with_native_gain_guard(cfg), tmp_path)
    monkeypatch.setattr("kvcompass_ascend.inprocess.native_lb_view", lambda client: None)
    client.get_core_engine_for_request(request())
    assert dispatch_rows(state)[0]["fallback_reason"] == "native_gain_unavailable"
    assert state.last_error is None and sum(client.engine_inflight.values()) == 1


@pytest.mark.asyncio
async def test_priced_hot_choice_with_negative_unpriced_gain_executes_native_once(cfg, tmp_path):
    client, state = active(with_native_gain_guard(cfg), tmp_path)
    state.policy.queues = lambda: [1000.0, 1005.0]
    req = request(prompt_token_ids=[1, 2, 3, 4, 5])
    original_rank = req.data_parallel_rank
    assert client.get_core_engine_for_request(req) == client.core_engines[0]
    row = dispatch_rows(state)[0]
    assert row["decision"]["rank"] == 1 and row["decision"]["capacity_price"] == 8
    assert row["fallback_reason"] == "no_native_latency_advantage"
    assert row["admission"]["estimated_net_saving_ms"] == -1
    assert req.data_parallel_rank == original_rank and sum(client.engine_inflight.values()) == 1
    await client.process_engine_outputs(client, batch(req.request_id, 0, cached=0))
    assert state.counters["dispatches"] == state.counters["finished"] == 1
    assert not state.pending and not state.policy.reservations and not state.phases.entries
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())


def test_generator_preserves_control_beta_prices_namespace_and_reservation_lifetime(cfg, tmp_path):
    original = cfg.to_dict()
    assert "affinity_native_gain_guard" not in original
    source = tmp_path / "v5.json"
    source.write_text(json.dumps(original), encoding="utf-8")
    generated = script("configure_native_gain").run(source, tmp_path / "v8.json")
    candidate = Config.load(tmp_path / "v8.json")
    changed = {
        k
        for k in original.keys() | candidate.to_dict().keys()
        if original.get(k) != candidate.to_dict().get(k)
    }
    assert (
        changed
        == set(generated["changed_fields"])
        == {"affinity_admission_enabled", "affinity_max_inflight_skew", "affinity_native_gain_guard"}
    )
    assert cfg.to_dict() == original and cfg.fingerprint() == Config.load(source).fingerprint()
    with pytest.raises(ValueError, match="already exists"):
        script("configure_native_gain").run(source, tmp_path / "v8.json")


@pytest.mark.parametrize(
    "field,value",
    [
        ("affinity_admission_enabled", False),
        ("affinity_native_pressure_guard", True),
        ("affinity_max_inflight_skew", 2),
        ("prefill_reservation_release", "completion"),
        ("affinity_native_gain_guard", "true"),
    ],
)
def test_invalid_gate_combinations_are_rejected_before_runtime(cfg, field, value):
    candidate = with_native_gain_guard(cfg)
    setattr(candidate, field, value)
    with pytest.raises(ValueError):
        candidate.validate()


def test_read_only_audit_checks_epoch_config_and_does_not_claim_unchosen_actual_hits(cfg, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    start = dict(type="start", pid=1, config_sha256=cfg.fingerprint())
    dispatch = dict(
        type="dispatch",
        pid=1,
        request_id="r",
        dispatch_rank=1,
        monotonic_ns=1,
        prompt_tokens=100,
        decision=decision(),
        load_snapshot={"native_lb": {"rank": 0}},
    )
    finish = dict(
        type="finish", pid=1, request_id="r", engine_index=1, monotonic_ns=2, actual_cached_tokens=0
    )
    rows = [start, dispatch, finish]
    original = copy.deepcopy(rows)
    report = script("audit_native_gain").assess(cfg, rows)
    assert report["by_gate"]["no_native_latency_advantage"]["current_overrode_native"] == 1
    assert report["by_gate"]["no_native_latency_advantage"]["selected_positive_claim_shortfalls"] == 1
    assert report["by_gate"]["no_native_latency_advantage"]["pressure_observed_requests"] == 0
    assert rows == original and "counterfactual" not in report["samples"][0]
    with pytest.raises(ValueError, match="fingerprint"):
        script("audit_native_gain").assess(cfg, [{**start, "config_sha256": "wrong"}, dispatch])
    with pytest.raises(ValueError, match="one complete API epoch"):
        script("audit_native_gain").assess(cfg, rows + [start])
