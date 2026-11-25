"""Locality hints remain cold work; only genuine group events can create a reusable holder."""

import copy
import json
from pathlib import Path

import pytest
from test_active import active, dispatch_rows
from test_completion_reservation import script
from test_discovery import metrics
from test_execution_controls import pool_layout
from test_inprocess import batch, request

from kvcompass_ascend.config import with_native_gain_guard
from kvcompass_ascend.prefix_learning import PrefixLearning
from kvcompass_ascend.prefix_opportunity import sketch


def native():
    return dict(rank=0, scores=[1, 1], waiting=[0, 0], inflight=[1, 1], kv_usage=[0.4, 0.4])


def test_unobserved_prefill_is_not_a_ready_hint_and_finish_removes_locality():
    tracker = PrefixLearning(2, 1)
    prefix = sketch([7, 7, 7, 7, 1], "ns", 1)
    tracker.note("a", 1, prefix, 0)
    assert tracker.recommend(prefix, native(), 1)["reason"] == "no_ready_shared_peer"
    tracker.first_token("a", 2)
    result = tracker.recommend(prefix, native(), 3)
    assert result["reason"] == "eligible" and result["shared_tokens_hint"] == 4
    assert result["cache_claim_tokens"] == 0 and result["actual_cache_evidence"] is False
    tracker.remove("a")
    assert tracker.recommend(prefix, native(), 4)["reason"] == "no_ready_shared_peer"


@pytest.mark.parametrize("field", ["scores", "waiting", "inflight", "kv_usage"])
def test_each_native_pressure_advantage_is_preserved(field):
    tracker = PrefixLearning(2, 1)
    prefix = sketch([7] * 5, "ns", 1)
    tracker.note("a", 1, prefix, 0)
    tracker.first_token("a", 1)
    view = native()
    view[field][1] += 0.1
    assert tracker.recommend(prefix, view, 2)["reason"] == "native_pressure_preferred"


def test_metadata_is_bounded_expires_and_does_not_store_tokens():
    tracker = PrefixLearning(2, 1, capacity=2, ttl_s=5)
    prefix = sketch([7] * 5, "ns", 1)
    for i in range(3):
        tracker.note(str(i), 1, prefix, i)
        tracker.first_token(str(i), i)
    assert list(tracker.entries) == ["1", "2"] and "tokens" not in tracker.entries["2"]
    tracker.expire(8)
    assert not tracker.entries


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,expected", [("observe", 0), ("active", 1)])
async def test_learning_cohort_keeps_cold_reservations_and_native_registration(cfg, tmp_path, mode, expected):
    client, state = active(cfg, tmp_path, prefix_learning_mode=mode, prefix_learning_alignment=1)
    for rid, rank, token in (("a", 1, 7), ("d", 0, 9)):
        client.get_core_engine_for_request(
            request(rid, data_parallel_rank=rank, prompt_token_ids=[token] * 5)
        )
        await client.process_engine_outputs(client, batch(rid, rank, done=False, cached=0))
    req = request("b", prompt_token_ids=[7, 7, 7, 7, 8])
    original = copy.deepcopy(vars(req))
    assert client.get_core_engine_for_request(req) == client.core_engines[expected]
    row = dispatch_rows(state)[-1]
    assert vars(req) == original and row["decision"]["matches"] == [0, 0]
    assert row["prefix_learning"]["source_request_id"] == "a"
    assert row["prefix_learning"]["cache_claim_tokens"] == 0
    assert state.phases.entries["b"]["prefill_work_ms"] == 5
    assert len(client.reqs_in_flight) == sum(client.engine_inflight.values()) == 3
    await client.process_engine_outputs(client, batch("b", expected, cached=0))
    await client.abort_requests_async(["a"])
    assert "a" not in state.prefix_learning.entries and "a" in client.reqs_in_flight
    await client.process_engine_outputs(client, batch("a", 1))
    await client.process_engine_outputs(client, batch("d", 0))
    assert not state.pending and not state.policy.reservations and not state.prefix_learning.entries
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())
    profile = script("analyze_router_log").analyze(list(state.rows))
    assert profile["candidate_cache_locality"]["requests"] == 1
    assert profile["prefix_learning"]["hint_overrides"] == int(mode == "active")


@pytest.mark.asyncio
async def test_real_cache_path_is_unchanged_and_send_failure_does_not_leave_hint(cfg, tmp_path):
    client, state = active(cfg, tmp_path, prefix_learning_mode="active", prefix_learning_alignment=1)
    assert client.get_core_engine_for_request(request()) == client.core_engines[1]
    assert dispatch_rows(state)[0]["prefix_learning"] is None
    await client.process_engine_outputs(client, batch("r", 1))
    client.fail_send = True
    with pytest.raises(RuntimeError, match="native send failure"):
        await client.add_request_async(request("failed", data_parallel_rank=0))
    assert not state.prefix_learning.entries and not state.policy.reservations
    await client.process_engine_outputs(client, batch("failed", 0))
    assert not client.reqs_in_flight


@pytest.mark.parametrize("variant", ["v8", "passthrough", "off_alignment", "zero_alignment"])
def test_incompatible_learning_experiments_fail_before_dispatch(cfg, tmp_path, variant):
    kwargs = dict(prefix_learning_mode="active", prefix_learning_alignment=1)
    if variant == "v8":
        cfg = with_native_gain_guard(cfg)
    if variant == "passthrough":
        kwargs["passthrough"] = True
    if variant == "off_alignment":
        kwargs["prefix_learning_mode"] = "off"
    if variant == "zero_alignment":
        kwargs["prefix_learning_alignment"] = 0
    with pytest.raises(ValueError, match="prefix learning"):
        active(cfg, tmp_path, **kwargs)


def temporal_rows(cfg):
    rows = [
        dict(type="start", pid=5, monotonic_ns=500, config_sha256=cfg.fingerprint(), prefix_audit_alignment=2)
    ]
    for rid, ns, first, end, rank, tokens in (
        ("a", 1000, 2000, 10000, 0, [1, 2, 3, 4, 5]),
        ("b", 1500, 9000, 12000, 1, [1, 2, 3, 9, 5]),
        ("c", 3000, 11000, 13000, 1, [1, 2, 3, 9, 7]),
    ):
        rows += [
            dict(
                type="dispatch",
                pid=5,
                request_id=rid,
                monotonic_ns=ns,
                prompt_tokens=5,
                dispatch_rank=rank,
                prefix_sketch=sketch(tokens, cfg.namespace, 2),
            ),
            dict(type="first_token", pid=5, request_id=rid, monotonic_ns=first, engine_index=rank),
            dict(type="finish", pid=5, request_id=rid, monotonic_ns=end, engine_index=rank),
        ]
    layouts = [
        dict(
            rank=r,
            rank_source="parallel_config.data_parallel_index",
            pid=20 + r,
            engine_epoch=str(r),
            engine_started_monotonic_ns=0,
        )
        for r in range(2)
    ]
    events = [
        dict(
            request_id=rid,
            rank=rank,
            pid=20 + rank,
            engine_epoch=str(rank),
            prompt_tokens=5,
            start_monotonic_ns=ns,
            monotonic_ns=ns + 100,
            cached_tokens=cached,
            shared_prefix_boundary=hint,
        )
        for rid, rank, ns, cached, hint in (("a", 0, 1200, 0, 0), ("b", 1, 6500, 0, 2), ("c", 1, 9500, 4, 4))
    ]
    text = "\n".join(
        ["KVCOMPASS_LAYOUT " + json.dumps(r) for r in layouts]
        + ["KVCOMPASS_CACHE_LOOKUP " + json.dumps(r) for r in events]
    )
    return rows, text


@pytest.mark.parametrize("invalid_first", [False, True])
def test_dispatch_first_token_finish_and_real_lookup_are_separate_timepoints(cfg, invalid_first):
    rows, text = temporal_rows(cfg)
    if invalid_first:
        next(r for r in rows if r["type"] == "first_token" and r["request_id"] == "a")["monotonic_ns"] = 12001
    report = script("audit_prefix_opportunity").assess(cfg, rows, text)
    assert (
        report["prior_completion_shared_requests"]
        == report["prior_finish_before_lookup_shared_requests"]
        == 0
    )
    assert report["prior_first_token_before_lookup_shared_requests"] == (1 if invalid_first else 2)
    assert report["invalid_or_nonunique_first_token_requests"] == int(invalid_first)
    assert report["best_shared_first_token_before_dispatch_requests"] == 0
    c = report["samples"][-1]
    assert c["prior_first_token_at_lookup_per_rank"] == ([0, 4] if invalid_first else [2, 4])
    assert c["first_actual_cached_tokens"] == c["first_single_group_boundary_hint"] == 4


@pytest.mark.parametrize("actual", [846, 950, 1238])
def test_budget_reports_real_growth_and_worker_memory_gap_without_forcing_target(actual):
    reference = {r: pool_layout(846, "old" + str(r)) for r in range(2)}
    candidate = {r: pool_layout(actual, "new" + str(r)) for r in range(2)}
    for layout in (*reference.values(), *candidate.values()):
        layout["groups"][0]["layers"] = 16
    result = script("audit_pool_control").budget(reference, candidate, 1238)
    assert result["passed"]
    assert result["per_rank"]["0"]["additional_bytes_to_target"] == (1238 - actual) * 917504 * 16
    assert result["per_rank"]["0"]["target_reached"] == (actual >= 1238)


def test_preemption_change_records_the_last_unchanged_scrape_start(cfg, tmp_path):
    _, state = active(cfg, tmp_path)
    for stamp, value in ((100, 0), (200, 0), (300, 2)):
        state.policy.update_metrics(
            metrics()
            + '\nvllm:num_preemptions_total{engine="0"} 0\n'
            + f'vllm:num_preemptions_total{{engine="1"}} {value}\n'
        )
        state.observe_preemptions(stamp)
    samples = [r for r in state.rows if r["type"] == "preemption_sample"]
    assert len(samples) == 2 and samples[-1]["previous_scrape_start_ns"] == 200


@pytest.mark.asyncio
async def test_old_passthrough_can_be_screened_without_changing_its_execution(cfg, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    client, state = active(cfg, tmp_path, passthrough=True, prefix_audit_alignment=1)
    for rid, rank, token in (("a", 1, 7), ("d", 0, 9)):
        client.get_core_engine_for_request(
            request(rid, data_parallel_rank=rank, prompt_token_ids=[token] * 5)
        )
        await client.process_engine_outputs(client, batch(rid, rank, done=False, cached=0))
    client.get_core_engine_for_request(request("b", prompt_token_ids=[7, 7, 7, 7, 8]))
    await client.process_engine_outputs(client, batch("b", 0, cached=0))
    for rid, rank in (("a", 1), ("d", 0)):
        await client.process_engine_outputs(client, batch(rid, rank))
    original = copy.deepcopy(list(state.rows))
    result = script("audit_prefix_learning").assess(cfg, list(state.rows))
    assert result["eligible_cross_rank_changes"] == 1 and result["remaining_hint_entries"] == 0
    assert list(state.rows) == original


@pytest.mark.parametrize("fault", [None, "fake_claim", "missing_engine_hit", "hints_leak"])
def test_functional_probe_requires_hint_activation_and_real_joint_reuse(monkeypatch, fault):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    records = [
        dict(case=case, failed=False, cached_tokens=0, usage={"completion_tokens": n})
        for case, n in (
            ("leader_A", 512),
            ("background_D", 512),
            ("learn_B", 1),
            ("reuse_C", 1),
            ("cold_C", 1),
        )
    ]
    records[0]["engine_request_id"] = "leader"
    records[2].update(
        prefix_learning=dict(reason="eligible", source_request_id="leader", cache_claim_tokens=0),
        routing_mode="active",
        cache_matches_per_rank=[0, 0],
        engine_index=1,
    )
    records[3].update(cached_tokens=4, engine_cached_tokens=4, engine_index=1, output_sha256="digest")
    records[4].update(cached_tokens=0, engine_cached_tokens=0, engine_index=0, output_sha256="digest")
    status = dict(
        pending_tracking=0,
        reservation_count=0,
        native_engine_inflight_last_observed=[0, 0],
        active_options={"prefix_learning_entries": 0},
        counters={"dispatches": 5, "finished": 5},
        last_error=None,
    )
    linkage = dict(dispatch_coverage=1, finish_coverage=1, duplicates=0, rank_mismatches=0)
    if fault == "fake_claim":
        records[2]["prefix_learning"]["cache_claim_tokens"] = 4
    if fault == "missing_engine_hit":
        records[3]["engine_cached_tokens"] = None
    if fault == "hints_leak":
        status["active_options"]["prefix_learning_entries"] = 1
    assert script("smoke_prefix_learning").assess(records, status, linkage, 1, 4)["passed"] == (fault is None)
