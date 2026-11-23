"""Offline independent-epoch fitting and bounded phase-load-v2 native lifecycles."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from conftest import store
from test_active import active, dispatch_rows
from test_inprocess import batch, request

from kvcompass_ascend.journal_fit import fit_manifest


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name + "_v090", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def v2(cfg, length=5):
    cfg.load_model = "calibrated_phase"
    cfg.phase_load_model = dict(
        schema="phase-load-v2",
        namespace=cfg.namespace,
        served_model=cfg.served_model,
        workers=cfg.workers,
        beta_ms_per_token=cfg.beta_ms_per_token[:],
        source_sha256="a" * 64,
        min_prompt_tokens=length,
        max_prompt_tokens=length,
        output_tokens=512,
        max_total_inflight=64,
        max_prefill_work_ms=[1e6] * cfg.workers,
        max_decode_count=[32] * cfg.workers,
        service_ms=[3.0] * cfg.workers,
        prefill_scale=[0.5] * cfg.workers,
        decode_ms_per_request=[10.0] * cfg.workers,
    )
    cfg.validate()


def req(rid="r", **kwargs):
    value = request(rid, **kwargs)
    value.sampling_params.max_tokens = 512
    return value


@pytest.mark.asyncio
async def test_joint_score_pays_measured_decode_pressure_and_releases_only_raw_prefill(cfg, tmp_path):
    v2(cfg)
    client, runtime = active(cfg, tmp_path)
    client.get_core_engine_for_request(req("busy", data_parallel_rank=1))
    assert runtime.phases.snapshot()["prefill_work_ms"] == [0, 5]
    # The fitted intercept does not enter another request's raw prefill work feature.
    assert runtime.phases.snapshot()["cost_ms"] == [0, 8]
    runtime.policy.phase_load = runtime.phases.snapshot()
    assert runtime.policy.queues() == [0, 2.5]
    await client.process_engine_outputs(client, batch("busy", 1, done=False))
    assert runtime.phases.snapshot()["prefill_work_ms"] == [0, 0]
    assert runtime.policy.reservations["busy"] == (1, 0)
    assert client.get_core_engine_for_request(req("probe")) == client.core_engines[0]
    row = dispatch_rows(runtime)[-1]
    assert row["decision"]["queue_ms"] == [0, 10]
    assert row["decision"]["scores_ms"] == [8, 14]
    assert row["decision"]["first_token_estimates_ms"] == [8, 14]
    for rid, rank in (("busy", 1), ("probe", 0)):
        await client.process_engine_outputs(client, batch(rid, rank))
    assert not runtime.pending and not runtime.phases.entries and not runtime.policy.reservations
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())


@pytest.mark.asyncio
async def test_large_reuse_can_outweigh_three_inflight_decodes_without_a_fixed_skew_gate(cfg, tmp_path):
    cfg.cuts = [100]
    v2(cfg, 101)
    client, runtime = active(cfg, tmp_path)
    tokens = list(range(100))
    for group in (0, 1):
        runtime.discovery.apply(1, store(hashes=(1000,), tokens=tokens, group=group, size=100))
    for i in range(3):
        rid = f"busy_{i}"
        client.get_core_engine_for_request(req(rid, data_parallel_rank=1, prompt_token_ids=tokens + [999]))
        await client.process_engine_outputs(client, batch(rid, 1, done=False))
    assert (
        client.get_core_engine_for_request(req("probe", prompt_token_ids=tokens + [1000]))
        == client.core_engines[1]
    )
    row = dispatch_rows(runtime)[-1]
    assert row["decision"]["scores_ms"] == [104, 34]
    assert row["routing_mode"] == "active" and row["fallback_reason"] is None
    assert sum(client.engine_inflight.values()) == 4


def test_latency_forecast_does_not_mistake_capacity_price_for_elapsed_time(cfg, tmp_path):
    v2(cfg)
    client, runtime = active(cfg, tmp_path)
    for rank in (0, 1):
        client.get_core_engine_for_request(req(f"busy{rank}", data_parallel_rank=rank))
    client.get_core_engine_for_request(req("probe"))
    decision = dispatch_rows(runtime)[-1]["decision"]
    assert decision["capacity_price"] == pytest.approx(0.025)
    assert decision["first_token_estimates_ms"] == pytest.approx([10.5, 6.5])
    assert decision["scores_ms"] == pytest.approx([10.625, 6.525])


@pytest.mark.parametrize(
    "case,reason",
    [
        ("output", "load_model_output"),
        ("prefill", "load_model_prefill_capacity"),
        ("decode", "load_model_capacity"),
        ("total", "load_model_total_capacity"),
    ],
)
def test_v2_scope_violations_keep_native_single_dispatch(cfg, tmp_path, case, reason):
    v2(cfg)
    client, runtime = active(cfg, tmp_path)
    probe = req()
    if case == "output":
        probe.sampling_params.max_tokens = 256
    elif case == "prefill":
        runtime.phases.reserve("busy", 1, 5, output_tokens=512)
        cfg.phase_load_model["max_prefill_work_ms"][1] = 4
    elif case == "decode":
        client.engine_inflight[client.core_engines[1]] = 33
    else:
        cfg.phase_load_model["max_total_inflight"] = 1
        client.engine_inflight[client.core_engines[1]] = 2
    before = copy.deepcopy(vars(probe))
    client.get_core_engine_for_request(probe)
    row = dispatch_rows(runtime)[-1]
    assert row["fallback_reason"] == reason and row["override_rank"] is None
    assert vars(probe) == before and client.reqs_in_flight["r"] == client.core_engines[0]


@pytest.mark.asyncio
async def test_native_request_with_other_output_budget_blocks_model_until_settled(cfg, tmp_path):
    v2(cfg)
    client, runtime = active(cfg, tmp_path)
    foreign = req("foreign", data_parallel_rank=1)
    foreign.sampling_params.max_tokens = 1
    client.get_core_engine_for_request(foreign)
    client.get_core_engine_for_request(req("probe"))
    assert dispatch_rows(runtime)[-1]["fallback_reason"] == "load_model_pending_context"
    await client.process_engine_outputs(client, batch("foreign", 1))
    await client.process_engine_outputs(client, batch("probe", 0))
    assert client.get_core_engine_for_request(req("resumed")) == client.core_engines[1]
    assert dispatch_rows(runtime)[-1]["routing_mode"] == "active"


@pytest.mark.parametrize(
    "key,value",
    [
        ("prefill_scale", [-1, 1]),
        ("decode_ms_per_request", [float("inf"), 1]),
        ("max_prefill_work_ms", [1]),
        ("max_decode_count", [1.5, 2]),
        ("max_total_inflight", True),
        ("output_tokens", 0),
    ],
)
def test_invalid_v2_parameters_are_refused(cfg, key, value):
    v2(cfg)
    cfg.phase_load_model[key] = value
    with pytest.raises(ValueError):
        cfg.validate()


def trial(tmp_path, cfg, pid, count, *, offset=0):
    fingerprint = cfg.fingerprint()
    rows = [dict(type="start", pid=pid, time=1000 + pid, config_sha256=fingerprint)]
    for rank in range(cfg.workers):
        for i in range(count):
            n = (rank * count + i) + 1
            work, dec = 100 * ((i // 4) % 4), i % 4
            works, decodes, prefills, native = ([0] * cfg.workers for _ in range(4))
            works[rank], decodes[rank], prefills[rank] = work, dec, int(work > 0)
            native[rank] = dec + prefills[rank]
            costs = [w + d for w, d in zip(works, decodes)]
            matches = [0] * cfg.workers
            matches[rank] = 4
            own = cfg.beta_ms_per_token[rank]
            duration = own + (100 + rank * 20) + (0.5 + rank * 0.1) * work + (20 + rank * 5) * dec + offset
            shared = dict(pid=pid, request_id=f"r{n}")
            rows.extend(
                [
                    dict(
                        shared,
                        type="dispatch",
                        monotonic_ns=n * 1_000_000_000,
                        dispatch_rank=rank,
                        prompt_tokens=5,
                        requested_output_tokens=512,
                        routing_mode="active",
                        decision=dict(
                            rank=rank, matches=matches, effective_belief=[1] * cfg.workers, queue_ms=costs
                        ),
                        load_snapshot=dict(
                            prefill_counts=prefills,
                            decode_counts=decodes,
                            native_inflight=native,
                            cost_ms=costs,
                            metrics_running=native,
                            metrics_waiting=[0] * cfg.workers,
                            metrics_fresh=True,
                            load_model="legacy",
                        ),
                    ),
                    dict(
                        shared,
                        type="first_token",
                        monotonic_ns=n * 1_000_000_000 + round(duration * 1e6),
                        engine_index=rank,
                    ),
                    dict(
                        shared,
                        type="finish",
                        monotonic_ns=n * 1_000_000_000 + round(duration * 1e6) + 1_000_000,
                        engine_index=rank,
                        generated_tokens=512,
                        first_token_seen=True,
                    ),
                ]
            )
    stem = f"trial{pid}_{count}"
    journal, status_path = tmp_path / (stem + ".jsonl"), tmp_path / (stem + ".json")
    journal.write_text("".join(json.dumps(r) + "\n" for r in rows))
    status = dict(
        pid=pid,
        started_at=1000 + pid,
        config_sha256=fingerprint,
        mode="active",
        load_model="legacy",
        index_backend="exact-reference",
        affinity_admission={"enabled": False},
        last_error=None,
        pending_tracking=0,
        reservation_count=0,
        shadow_reservations=0,
        journal_queued=0,
        native_pending_last_observed=0,
        native_engine_inflight_last_observed=[0] * cfg.workers,
        phase_reservations={"count": 0},
        counters=dict(
            dispatches=count * cfg.workers, finished=count * cfg.workers, first_tokens=count * cfg.workers
        ),
    )
    status_path.write_text(json.dumps(status))
    return dict(journal=journal.name, status=status_path.name)


def manifest(tmp_path, cfg, *, offset=0):
    return dict(
        schema="aisbench-journal-fit-v1",
        train=[trial(tmp_path, cfg, 10, 32)],
        validation=[trial(tmp_path, cfg, 20, 16, offset=offset)],
    )


def test_fit_recovers_known_nonnegative_units_from_independent_validation_epoch(cfg, tmp_path):
    data = manifest(tmp_path, cfg)
    model, report = fit_manifest(data, cfg, tmp_path)
    assert report["validation"]["accepted"]
    assert model["service_ms"] == pytest.approx([100, 120])
    assert model["prefill_scale"] == pytest.approx([0.5, 0.6])
    assert model["decode_ms_per_request"] == pytest.approx([20, 25])
    assert report["validation"]["fitted"]["mae_ms"] < 1e-6
    assert report["inputs"]["train"][0]["pid"] != report["inputs"]["validation"][0]["pid"]


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate_epoch",
        "output",
        "missing_finish",
        "config",
        "guarded",
        "unsettled",
        "decode_range",
        "missing_native_vector",
        "first_count",
    ],
)
def test_fit_refuses_contaminated_or_out_of_range_evidence(cfg, tmp_path, fault):
    data = manifest(tmp_path, cfg)
    held = data["validation"][0]
    path = tmp_path / held["journal"]
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    status_path = tmp_path / held["status"]
    status = json.loads(status_path.read_text())
    if fault == "duplicate_epoch":
        data["validation"] = data["train"]
    elif fault == "output":
        next(r for r in rows if r["type"] == "finish")["generated_tokens"] = 511
    elif fault == "missing_finish":
        rows.pop()
    elif fault == "config":
        status["config_sha256"] = "different"
    elif fault == "guarded":
        status["affinity_admission"]["enabled"] = True
    elif fault == "unsettled":
        status["pending_tracking"] = 1
    elif fault == "missing_native_vector":
        status["native_engine_inflight_last_observed"] = []
    elif fault == "first_count":
        status["counters"]["first_tokens"] -= 1
    else:
        row = next(r for r in rows if r["type"] == "dispatch")
        row["load_snapshot"]["decode_counts"][0] = 100
        row["load_snapshot"]["native_inflight"][0] = 100
        row["load_snapshot"]["cost_ms"][0] = 100
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    status_path.write_text(json.dumps(status))
    if fault == "decode_range":
        _, report = fit_manifest(data, cfg, tmp_path)
        assert not report["validation"]["accepted"] and report["validation"]["out_of_scope"]
    else:
        with pytest.raises(ValueError):
            fit_manifest(data, cfg, tmp_path)


@pytest.mark.parametrize("offset,accepted", [(0, True), (10000, False)])
def test_cli_writes_candidate_only_after_validation_and_binds_the_actual_report(
    cfg, tmp_path, offset, accepted
):
    runner = script("fit_phase_from_journals")
    config, inputs = tmp_path / "config.json", tmp_path / "inputs.json"
    config.write_text(json.dumps(cfg.to_dict()))
    inputs.write_text(json.dumps(manifest(tmp_path, cfg, offset=offset)))
    report_path, candidate = tmp_path / "report.json", tmp_path / "candidate.json"
    report = runner.run(config, inputs, report_path, candidate)
    assert report["passed"] == accepted and candidate.exists() == accepted
    assert report["fitted_parameters"]["service_ms"] == pytest.approx([100, 120])
    if accepted:
        from kvcompass_ascend.config import Config

        c = Config.load(candidate)
        assert c.phase_load_model["source_sha256"] == hashlib.sha256(report_path.read_bytes()).hexdigest()
        assert c.load_model == "calibrated_phase" and not c.affinity_admission_enabled
    with pytest.raises(ValueError, match="new output"):
        runner.run(config, inputs, report_path, candidate)


def test_admission_audit_separates_cold_fallback_from_real_metadata_opportunity(cfg):
    module = script("analyze_router_log")
    rows = [
        dict(
            request_id="cold",
            fallback_reason="no_cache_advantage",
            dispatch_rank=0,
            decision=dict(rank=1, matches=[0, 0]),
        ),
        dict(
            request_id="lost",
            fallback_reason="inflight_skew",
            dispatch_rank=0,
            decision=dict(rank=1, matches=[0, 39680]),
        ),
        dict(request_id="stale", fallback_reason="stale_events", dispatch_rank=0),
    ]
    finished = [dict(request_id=r["request_id"], engine_index=0, actual_cached_tokens=0) for r in rows]
    report = module.admission_outcomes(rows, finished)["by_reason"]
    assert report["no_cache_advantage"]["all_cold"] == 1
    assert report["no_cache_advantage"]["estimated_metadata_reuse_tokens_forgone"] == 0
    assert report["inflight_skew"]["candidate_claim_exceeds_dispatched_claim"] == 1
    assert report["inflight_skew"]["estimated_metadata_reuse_tokens_forgone"] == 39680
    assert report["stale_events"]["claim_comparisons"] == 0
