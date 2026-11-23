"""Business-load admission, large observed endpoint sets and phase-trace evidence."""

import copy
import importlib.util
from pathlib import Path

import pytest
from conftest import store
from test_active import active, dispatch_rows
from test_inprocess import batch, request, source_type

from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.phase_trace import analyze_phase_trace
from kvcompass_ascend.service import create_app


def analyzer():
    path = Path(__file__).resolve().parents[1] / "scripts/analyze_router_log.py"
    spec = importlib.util.spec_from_file_location("profile_v080", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("equal_warm", [False, True])
def test_no_relative_reuse_delegates_to_actual_native_selector_once(cfg, tmp_path, equal_warm):
    cfg.affinity_admission_enabled = True
    client, state = active(cfg, tmp_path)
    if equal_warm:
        state.discovery.apply(0, store())
        state.discovery.apply(0, store(group=1))
    req = request(prompt_token_ids=[1, 2, 3, 4, 5] if equal_warm else [9] * 5)
    original = copy.deepcopy(vars(req))
    baseline = source_type()()
    expected = baseline.get_core_engine_for_request(copy.deepcopy(req))
    assert client.get_core_engine_for_request(req) == expected
    assert vars(req) == original
    assert client.reqs_in_flight == baseline.reqs_in_flight
    assert client.engine_inflight == baseline.engine_inflight
    assert client.lb_engines == baseline.lb_engines
    assert client.eng_start_index == baseline.eng_start_index
    row = dispatch_rows(state)[0]
    assert row["fallback_reason"] == "no_cache_advantage" and row["override_rank"] is None
    assert state.counters["dispatches"] == state.counters["native_fallback"] == 1


@pytest.mark.parametrize("inflight, expected", [(0, 1), (2, 1), (3, 0)])
def test_warm_override_obeys_exact_client_inflight_bound(cfg, tmp_path, inflight, expected):
    cfg.affinity_admission_enabled = True
    cfg.beta_ms_per_token = [100, 100]
    client, state = active(cfg, tmp_path)
    client.engine_inflight[client.core_engines[1]] = inflight
    client.reqs_in_flight.update({f"native_{i}": client.core_engines[1] for i in range(inflight)})
    req = request()
    assert client.get_core_engine_for_request(req) == client.core_engines[expected]
    row = dispatch_rows(state)[0]
    assert row["admission"]["candidate_rank"] == 1
    assert row["admission"]["candidate_inflight_skew"] == inflight
    assert row["fallback_reason"] == ("inflight_skew" if expected == 0 else None)
    assert row["request_rank_restored"] and req.data_parallel_rank is None
    assert sum(client.engine_inflight.values()) == inflight + 1
    assert state.counters["dispatches"] == 1


@pytest.mark.parametrize("fields", [{"data_parallel_rank": 0}, {"cache_salt": "private"}])
def test_admission_does_not_intercept_native_bypass(cfg, tmp_path, fields):
    cfg.affinity_admission_enabled = True
    client, state = active(cfg, tmp_path)
    assert client.get_core_engine_for_request(request(**fields)) == client.core_engines[0]
    row = dispatch_rows(state)[0]
    assert row["admission"] is None and row["decision"] is None


def test_admission_off_keeps_previous_cold_active_behavior(cfg, tmp_path):
    client, state = active(cfg, tmp_path)
    client.get_core_engine_for_request(request(prompt_token_ids=[9] * 5))
    assert dispatch_rows(state)[0]["routing_mode"] == "active"
    assert dispatch_rows(state)[0]["admission"] is None


def test_all_67_observed_640_token_endpoints_remain_queryable(cfg, tmp_path):
    cfg.cut_mode = "observed"
    client, state = active(cfg, tmp_path)
    state.discovery.clear_rank(1)
    tokens = list(range(67 * 640))
    for group in (0, 1):
        state.discovery.apply(1, store(hashes=tuple(range(1000, 1067)), tokens=tokens, group=group, size=640))
    state.discovery.heartbeat(1)
    req = request(prompt_token_ids=tokens + [999])
    assert len(state.discovery.query_cuts(len(req.prompt_token_ids))) == 67
    assert state.max_query_cuts == 512
    assert client.get_core_engine_for_request(req) == client.core_engines[1]
    row = dispatch_rows(state)[0]
    assert row["decision"]["matches"] == [0, 67 * 640]
    assert row["timing_us"]["query_cuts"] == 67
    state.max_query_cuts = 64
    client.get_core_engine_for_request(request("bounded", prompt_token_ids=req.prompt_token_ids))
    assert dispatch_rows(state)[-1]["fallback_reason"] == "cut_budget"


@pytest.mark.asyncio
async def test_generated_token_evidence_counts_new_frames_and_not_repeated_finish(cfg, tmp_path):
    cfg.affinity_admission_enabled = True
    client, state = active(cfg, tmp_path)
    req = request()
    req.sampling_params.max_tokens = 512
    client.get_core_engine_for_request(req)
    await client.process_engine_outputs(client, batch("r", 1, done=False, tokens=()))
    await client.process_engine_outputs(client, batch("r", 1, done=False, tokens=(10,)))
    await client.process_engine_outputs(client, batch("r", 1, tokens=(11, 12)))
    await client.process_engine_outputs(client, batch("r", 1, tokens=(11, 12)))
    finish = [r for r in state.rows if r["type"] == "finish"]
    first = [r for r in state.rows if r["type"] == "first_token"]
    assert len(finish) == len(first) == 1
    assert finish[0]["generated_tokens"] == 3
    assert first[0]["first_frame_tokens"] == 1
    assert dispatch_rows(state)[0]["requested_output_tokens"] == 512
    assert state.counters["finished"] == state.counters["dispatches"] == 1
    assert not state.pending and not state.phases.entries and not state.policy.reservations
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())


@pytest.mark.parametrize(
    "field,value",
    [
        ("affinity_admission_enabled", 1),
        ("affinity_max_inflight_skew", -1),
        ("affinity_max_inflight_skew", True),
        ("affinity_max_inflight_skew", 1.5),
    ],
)
def test_invalid_admission_configuration_fails_early(cfg, field, value):
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        cfg.validate()


@pytest.mark.asyncio
async def test_decode_skew_fallback_preserves_actual_engine_and_all_native_lifecycles(cfg, tmp_path):
    cfg.affinity_admission_enabled = True
    cfg.beta_ms_per_token = [100, 100]
    client, state = active(cfg, tmp_path)
    for i in range(3):
        rid = f"decode_{i}"
        client.get_core_engine_for_request(request(rid, data_parallel_rank=1))
        await client.process_engine_outputs(client, batch(rid, 1, done=False))
    assert state.phases.snapshot()["decode_counts"] == [0, 3]
    assert client.get_core_engine_for_request(request("probe")) == client.core_engines[0]
    row = dispatch_rows(state)[-1]
    assert row["fallback_reason"] == "inflight_skew"
    assert row["decision"]["rank"] == 1 and row["dispatch_rank"] == 0
    await client.process_engine_outputs(client, batch("probe", 0))
    for i in range(3):
        await client.process_engine_outputs(client, batch(f"decode_{i}", 1))
    assert state.counters["dispatches"] == state.counters["finished"] == 4
    assert not state.pending and not state.policy.reservations and not state.phases.entries
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())
    assert state.counters["observer_errors"] == state.counters["actual_rank_mismatch"] == 0


def test_admission_rejects_shadow_proxy_and_other_policy(cfg, tmp_path):
    cfg.affinity_admission_enabled = True
    with pytest.raises(ValueError, match="active"):
        InProcessRuntime(cfg, tmp_path / "j", tmp_path / "s", {})
    with pytest.raises(ValueError, match="active"):
        create_app(cfg, start_background=False)
    cfg.policy = "least_load"
    with pytest.raises(ValueError, match="legacy kvcompass"):
        cfg.validate()


def lifecycle(rid, begin, first, end, *, rank=0, cached=0, tokens=3):
    common = dict(pid=9, request_id=rid)
    return [
        dict(
            common,
            type="dispatch",
            monotonic_ns=int(begin * 1e9),
            dispatch_rank=rank,
            load_snapshot={"native_inflight": [0, 0]},
        ),
        dict(
            common, type="first_token", monotonic_ns=int(first * 1e9), engine_index=rank, first_frame_tokens=1
        ),
        dict(
            common,
            type="finish",
            monotonic_ns=int(end * 1e9),
            engine_index=rank,
            first_token_seen=True,
            actual_cached_tokens=cached,
            generated_tokens=tokens,
        ),
    ]


def test_phase_trace_integrates_overlap_in_time_rather_than_request_share():
    module = analyzer()
    rows = lifecycle("a", 0, 2, 6, cached=10) + lifecycle("b", 3, 5, 7)
    report = analyze_phase_trace(rows, module.distribution)
    rank = report["per_rank"]["0"]
    assert report["integrity_passed"] and report["coverage"] == 1
    assert rank["time_mean_await_first"] == pytest.approx(4 / 7)
    assert rank["time_mean_decode"] == pytest.approx(6 / 7)
    assert rank["mixed_phase_time_fraction"] == pytest.approx(2 / 7)
    assert rank["max_decode"] == rank["time_p95_decode"] == 2
    assert rank["mean_await_first_requests_during_decode"]["p50"] == pytest.approx(0.25)
    assert rank["mean_other_decodes_during_decode"]["p50"] == pytest.approx(0.375)
    assert rank["decode_span_cold_ms"]["p50"] == 2000
    assert rank["decode_span_reused_ms"]["p50"] == 4000
    assert rank["api_observed_decode_ms_per_output_gap"]["p50"] == 1500


@pytest.mark.parametrize("fault", ["missing_finish", "duplicate_finish", "rank", "clock", "order"])
def test_phase_trace_marks_incomplete_or_invalid_evidence(cfg, fault):
    module = analyzer()
    rows = lifecycle("valid", 0, 1, 5) + lifecycle("bad", 2, 3, 4)
    if fault == "missing_finish":
        rows.pop()
    elif fault == "duplicate_finish":
        rows.append(rows[-1].copy())
    elif fault == "rank":
        rows[-1]["engine_index"] = 1
    elif fault == "clock":
        rows[-1].pop("monotonic_ns")
    else:
        rows[-2]["monotonic_ns"] = 6_000_000_000
    report = analyze_phase_trace(rows, module.distribution)
    assert not report["integrity_passed"] and report["coverage"] == 0.5
    assert report["complete_lifecycles"] == 1 and sum(report["issues"].values()) == 1


def test_old_journal_missing_token_counts_does_not_fabricate_tpot_or_mix_pids():
    module = analyzer()
    rows = lifecycle("a", 0, 1, 5)
    rows[-1].pop("generated_tokens")
    report = analyze_phase_trace(rows, module.distribution)
    assert report["per_rank"]["0"]["api_observed_decode_ms_per_output_gap"] == {"samples": 0}
    rows[0]["pid"] = 10
    assert not analyze_phase_trace(rows, module.distribution)["available"]


def test_phase_trace_never_pairs_rows_without_request_ids():
    module = analyzer()
    rows = lifecycle("valid", 0, 1, 5) + lifecycle("bad", 2, 3, 4)
    for row in rows[3:]:
        row.pop("request_id")
    report = analyze_phase_trace(rows, module.distribution)
    assert not report["integrity_passed"] and report["coverage"] == 0.5
    assert report["issues"] == {"missing_request_id": 3}


def test_candidate_locality_retains_cold_requests_rejected_by_admission():
    module = analyzer()
    row = dict(decision={"matches": [0, 0], "queue_ms": [0, 0]}, fallback_reason="no_cache_advantage")
    assert module.locality_profile([row])["requests"] == 0
    report = module.locality_profile([row], include_admission_fallbacks=True)
    assert report["categories"] == {"all_cold": 1}
    assert (
        module.locality_profile(
            [dict(row, fallback_reason="stale_events")], include_admission_fallbacks=True
        )["requests"]
        == 0
    )
