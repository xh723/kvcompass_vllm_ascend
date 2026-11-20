"""Measured decode interference, eligibility bounds and actual lifecycle contracts."""

import copy
import json
from pathlib import Path

import httpx
import pytest
from test_active import active, dispatch_rows
from test_inprocess import batch, request

from kvcompass_ascend.load_model import decode_penalty
from kvcompass_ascend.service import create_app


def model(cfg, length=5):
    return dict(
        schema="phase-load-v1",
        namespace=cfg.namespace,
        served_model=cfg.served_model,
        workers=cfg.workers,
        beta_ms_per_token=cfg.beta_ms_per_token[:],
        source_sha256="a" * 64,
        min_prompt_tokens=length,
        max_prompt_tokens=length,
        service_ms=[3.0] * cfg.workers,
        decode_counts=[0, 1, 4],
        decode_queue_ms=[[0.0, 10.0, 40.0] for _ in range(cfg.workers)],
    )


def enable(cfg, length=5):
    cfg.load_model, cfg.phase_load_model = "calibrated_phase", model(cfg, length)
    cfg.validate()


def test_context_model_interpolates_and_never_extrapolates(cfg):
    enable(cfg)
    assert decode_penalty(cfg.phase_load_model, 1, 2) == 20
    assert decode_penalty(cfg.phase_load_model, 1, 0) == 0
    with pytest.raises(ValueError, match="measured range"):
        decode_penalty(cfg.phase_load_model, 1, 5)


@pytest.mark.parametrize(
    "key,value",
    [
        ("namespace", "other"),
        ("workers", 9),
        ("beta_ms_per_token", [2, 2]),
        ("source_sha256", "unverified"),
        ("service_ms", [-1, 2]),
        ("service_ms", [float("nan"), 2]),
        ("decode_counts", [0, 1]),
        ("decode_queue_ms", [[0, 20, 10], [0, 1, 2]]),
        ("min_prompt_tokens", 0),
    ],
)
def test_model_validation_rejects_unbound_or_invalid_parameters(cfg, key, value):
    enable(cfg)
    cfg.phase_load_model[key] = value
    with pytest.raises(ValueError):
        cfg.validate()


@pytest.mark.asyncio
async def test_decode_contention_can_outweigh_a_warm_holder_and_finish_cleans_up(cfg, tmp_path):
    enable(cfg)
    client, state = active(cfg, tmp_path)
    assert client.get_core_engine_for_request(request("busy", data_parallel_rank=1)) == client.core_engines[1]
    await client.process_engine_outputs(client, batch("busy", 1, done=False))
    # No fixed service term is inserted into an idle rank's queue or lambda.
    assert state.policy.reservations["busy"] == (1, 0.0)
    assert client.get_core_engine_for_request(request("probe")) == client.core_engines[0]
    row = dispatch_rows(state)[-1]
    assert row["load_snapshot"]["decode_counts"] == [0, 1]
    assert row["decision"]["queue_ms"] == [0, 10]
    assert row["decision"]["capacity_price"] == 0
    # Cold rank pays 5 residual ms + 3 service ms, warm rank 1 + 3 + 10.
    assert row["decision"]["scores_ms"] == [8, 14]
    await client.process_engine_outputs(client, batch("busy", 1))
    await client.process_engine_outputs(client, batch("probe", 0))
    assert not state.phases.entries and not state.policy.reservations
    assert not any(client.engine_inflight.values())


def test_unknown_inflight_and_metric_counts_are_charged_once(cfg, tmp_path):
    enable(cfg)
    client, state = active(cfg, tmp_path)
    client.engine_inflight[client.core_engines[1]] = 2
    state.policy.running = [0, 3]
    client.get_core_engine_for_request(request("probe"))
    assert dispatch_rows(state)[-1]["decision"]["queue_ms"] == [0, 30]


@pytest.mark.parametrize(
    "case,reason",
    [
        ("context", "load_model_context"),
        ("capacity", "load_model_capacity"),
        ("pending", "load_model_pending_context"),
    ],
)
def test_model_outside_measured_domain_falls_back_to_unchanged_native(cfg, tmp_path, case, reason):
    enable(cfg)
    client, state = active(cfg, tmp_path)
    req = request("probe")
    if case == "context":
        req.prompt_token_ids *= 2
    elif case == "capacity":
        client.engine_inflight[client.core_engines[1]] = 5
    else:
        state.phases.reserve("foreign", 0, 10)
    original = copy.deepcopy(vars(req))
    client.get_core_engine_for_request(req)
    row = dispatch_rows(state)[-1]
    assert row["routing_mode"] == "native" and row["fallback_reason"] == reason
    assert vars(req) == original
    assert req.request_id in client.reqs_in_flight


def test_proxy_refuses_phase_model_without_native_lifecycle(cfg):
    enable(cfg)
    with pytest.raises(ValueError, match="in-process"):
        create_app(cfg)


@pytest.fixture
def calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import calibrate_phase_load

    return calibrate_phase_load


def samples(cfg):
    rows = []
    for rank in range(cfg.workers):
        for count in (0, 1, 4):
            for repeat in range(5):
                group = f"{rank}-{count}-{repeat}"
                expected = [count if r == rank else 0 for r in range(cfg.workers)]
                rows.append(
                    dict(
                        kind="probe",
                        rank=rank,
                        count=count,
                        repeat=repeat,
                        group=group,
                        cached_tokens=4,
                        prompt_tokens=5,
                        failed=False,
                        engine_ms=4 + count * 10,
                        engine_dispatch_ns=100,
                        engine_first_ns=200,
                        load_snapshot=dict(
                            prefill_counts=[0] * cfg.workers, decode_counts=expected, native_inflight=expected
                        ),
                    )
                )
                rows.extend(
                    dict(
                        kind="background",
                        group=group,
                        failed=False,
                        cached_tokens=4,
                        engine_first_ns=50,
                        engine_finish_ns=300,
                    )
                    for _ in range(count)
                )
    return rows


def test_calibration_recovers_service_and_decode_cost_on_heldout_samples(calibration, cfg):
    fitted, report = calibration.fit(samples(cfg), cfg, [0, 1, 4], 5)
    assert report["accepted"] and report["heldout_mae_ms"] == 0
    assert fitted["service_ms"] == [3, 3]
    assert fitted["decode_queue_ms"] == [[0, 10, 40], [0, 10, 40]]


@pytest.mark.parametrize("defect", ["cold", "cache_drift", "overlap", "duplicate", "prefill", "rank_count"])
def test_calibration_rejects_cache_or_concurrency_confounders(calibration, cfg, defect):
    rows = samples(cfg)
    if defect == "cold":
        for row in rows:
            if row["kind"] == "probe":
                row["cached_tokens"] = 0
    elif defect == "cache_drift":
        rows[0]["cached_tokens"] = 3
    elif defect == "overlap":
        next(row for row in rows if row["kind"] == "background")["engine_finish_ns"] = 150
    elif defect == "duplicate":
        rows[1]["repeat"] = 0
    elif defect == "prefill":
        rows[0]["load_snapshot"]["prefill_counts"][0] = 1
    else:
        rows[0]["load_snapshot"]["native_inflight"][0] = 1
    with pytest.raises(ValueError):
        calibration.fit(rows, cfg, [0, 1, 4], 5)


def test_bad_heldout_prediction_does_not_export_an_accepted_model(calibration, cfg):
    rows = samples(cfg)
    for row in rows:
        if row["kind"] == "probe" and row["repeat"] == 4:
            row["engine_ms"] = 4
    _, report = calibration.fit(rows, cfg, [0, 1, 4], 5)
    assert not report["accepted"]


def test_monotonic_fit_preserves_nonnegative_interference(calibration):
    assert calibration.monotone([10, 4, 12]) == [7, 7, 12]
    assert calibration.monotone([-3, 4, 8]) == [0, 4, 8]


@pytest.mark.asyncio
async def test_stream_requires_actual_cache_done_and_requested_output_count(calibration, cfg):
    def handler(req):
        assert req.headers["X-data-parallel-rank"] == "1"
        usage = {"prompt_tokens": 5, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 4}}
        event = dict(choices=[{"text": "x"}], usage=usage)
        return httpx.Response(200, content="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n")

    records = []
    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        row = await calibration.stream(client, cfg, [1] * 5, 1, "probe", 0, 0, "g", 1, records)
        assert not row["failed"] and row["cached_tokens"] == 4
        row = await calibration.stream(client, cfg, [1] * 5, 1, "background", 1, 0, "g", 64, records)
        assert row["failed"]  # Early EOS/short background is not valid overlap evidence.


def test_join_requires_engine_and_client_cache_agreement_and_monotonic_clock(calibration):
    rid = "a" * 32
    records = [dict(client_request_id=rid, rank=1, cached_tokens=4)]
    journal = [
        dict(type=kind, pid=9, request_id=rid, monotonic_ns=stamp, **extra)
        for kind, stamp, extra in (
            ("dispatch", 100, {"dispatch_rank": 1}),
            ("first_token", 200, {}),
            ("finish", 300, {"engine_index": 1, "actual_cached_tokens": 4}),
        )
    ]
    calibration.join_engine(records, journal, 9)
    assert records[0]["engine_ms"] == 0.0001
    journal[-1]["actual_cached_tokens"] = 3
    with pytest.raises(ValueError, match="cache usage"):
        calibration.join_engine(records, journal, 9)


def test_historical_freeze_rejects_new_core_but_remains_readable(calibration):
    import benefit_protocol

    historical = benefit_protocol.core_freeze(verify_current=False)
    assert len(historical) == 64
    with pytest.raises(ValueError, match="frozen implementation"):
        benefit_protocol.core_freeze()


def test_trial_arm_changes_only_phase_model(calibration, cfg):
    import run_phase_trial

    enable(cfg)
    candidate = run_phase_trial.effective_config(cfg, "L1")
    legacy = run_phase_trial.effective_config(cfg, "L0")
    before, after = candidate.to_dict(), legacy.to_dict()
    assert {key for key in before if before[key] != after[key]} == {"load_model", "phase_load_model"}
    assert cfg.load_model == "calibrated_phase"  # No mutation of the common candidate.


def test_phase_trial_native_arm_runs_real_warmup_and_benchmark(calibration, cfg, tmp_path, monkeypatch):
    from types import SimpleNamespace

    import run_phase_trial as runner

    enable(cfg)
    cfg_path, conditions, trace = (
        tmp_path / name for name in ("config.json", "conditions.json", "trace.jsonl")
    )
    cfg_path.write_text(json.dumps(cfg.to_dict()))
    conditions.write_text(json.dumps({"dp": 2, "tp": 2}))
    trace.write_text(
        json.dumps({"model": cfg.served_model, "prompt": [1, 2, 3, 4, 5], "max_tokens": 1}) + "\n"
    )
    calls = []

    def handler(req):
        if req.url.path == "/status":
            return httpx.Response(404)
        body = json.loads(req.content)
        calls.append(body)
        usage = {
            "prompt_tokens": len(body["prompt"]),
            "completion_tokens": 1,
            "prompt_tokens_details": {"cached_tokens": 0 if len(calls) == 1 else 4},
        }
        return httpx.Response(
            200,
            content="data: "
            + json.dumps(dict(choices=[{"text": "x"}], usage=usage))
            + "\n\ndata: [DONE]\n\n",
        )

    sync, async_client = httpx.Client, httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(runner.httpx, "Client", lambda **kw: sync(transport=transport, **kw))
    monkeypatch.setattr(runner.httpx, "AsyncClient", lambda **kw: async_client(transport=transport, **kw))
    monkeypatch.setattr(
        runner,
        "capture",
        lambda *a, **kw: {
            "identity": {"epoch": "9:1000"},
            "options": {},
            "installed_versions": {"vllm": "fixture"},
        },
    )
    monkeypatch.setattr(runner, "core_freeze", lambda **kw: "b" * 64)
    target = tmp_path / "trial"
    target.mkdir()
    report = {}
    args = SimpleNamespace(
        config=str(cfg_path),
        conditions=str(conditions),
        workload=str(trace),
        arm="A0",
        api_pid=9,
        prefix_tokens=4,
        rate=2,
        seed=101,
        concurrency=4,
        slo_ttft_ms=1000,
        slo_e2e_ms=5000,
        manifest=str(tmp_path / "trials.json"),
        status=None,
        journal=None,
    )
    runner.execute(args, target, report)
    assert report["passed"] and report["requests"] == 1 and report["failures"] == 0
    assert [len(body["prompt"]) for body in calls] == [4, 5]
    manifest = json.loads((tmp_path / "trials.json").read_text())
    assert manifest["conditions"]["phase_study"]["core_freeze_sha256"] == "b" * 64
    assert manifest["trials"][0]["arm"] == "A0"


@pytest.mark.parametrize("fault", [None, "core", "software", "pid", "config", "time"])
def test_phase_capture_validation_rejects_mixed_trial_evidence(calibration, tmp_path, fault):
    from compare_trials import phase_launch_check

    capture = dict(
        passed=True,
        identity=dict(epoch="9:1000", pid=9),
        core_freeze_sha256="a" * 64,
        installed_versions={"vllm": "fixture"},
        options={},
        captured_at_unix=10,
    )
    study = dict(
        core_freeze_sha256="a" * 64, installed_versions={"vllm": "fixture"}, legacy_config_sha256="b" * 64
    )
    summary = dict(
        started_at_unix=11,
        finished_at_unix=12,
        router_status_before=dict(pid=9, config_sha256="b" * 64),
        router_status_after=dict(pid=9, config_sha256="b" * 64),
    )
    after = copy.deepcopy(capture)
    after["captured_at_unix"] = 13
    if fault == "core":
        after["core_freeze_sha256"] = "c" * 64
    elif fault == "software":
        after["installed_versions"] = {"vllm": "other"}
    elif fault == "pid":
        summary["router_status_after"]["pid"] = 8
    elif fault == "config":
        summary["router_status_after"]["config_sha256"] = "d" * 64
    elif fault == "time":
        after["captured_at_unix"] = 11
    (tmp_path / "before.json").write_text(json.dumps(capture))
    (tmp_path / "after.json").write_text(json.dumps(after))
    entry = dict(arm="L0", backend_epoch="9:1000", launch="before.json", launch_after="after.json")
    if fault:
        with pytest.raises(ValueError):
            phase_launch_check(entry, summary, tmp_path, study)
    else:
        assert phase_launch_check(entry, summary, tmp_path, study) == capture
