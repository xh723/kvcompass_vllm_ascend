"""P1 executes existing clients via MockTransport and preserves reference artifacts."""

import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from kvcompass_ascend import __version__
from kvcompass_ascend.config import Config
from kvcompass_ascend.native_build import save_progress


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def fixture(tmp_path):
    cfg = Config.load(Path(__file__).resolve().parents[1] / "evidence/server_config_v2_reported.json")
    cfg.upstream = "http://test"
    rows = [
        {"model": cfg.served_model, "prompt": [i, i, 99], "max_tokens": 1}
        for i in (1, 2, 3, 4)
        for _ in range(2)
    ]
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    config = tmp_path / "config.json"
    save_progress(config, cfg.to_dict())

    def status(count, version="0.6.0"):
        return {
            "pid": 7,
            "version": version,
            "updated_at": time.time() + 1,
            "mode": "active",
            "index_backend": "exact-reference",
            "policy": "kvcompass",
            "config_sha256": cfg.fingerprint(),
            "metrics_fresh": True,
            "pending_tracking": 0,
            "reservation_count": 0,
            "native_pending_last_observed": 0,
            "native_engine_inflight_last_observed": [0] * 4,
            "counters": {"dispatches": count, "finished": count},
            "discovery": {
                "metadata_expiration": "verified_stream_inactivity",
                "counters": {},
                "ranks": [{"fresh": True}] * 4,
            },
        }

    warmup = {
        "passed": True,
        "require_cold": True,
        "workload_sha256": digest,
        "families": [{"family_order": i, "rank": i, "tokens": 2, "cached_tokens": 0} for i in range(4)],
    }
    summary = {
        "schema_version": 3,
        "label": "A3:reference",
        "workload_sha256": digest,
        "requests": 8,
        "successful": 8,
        "failures": 0,
        "seed": 101,
        "requested_rate": 1e8,
        "url": cfg.upstream,
        "router_status_before": status(4),
        "router_status_after": status(12),
        "slo": {"ttft_ms": 1000, "e2e_ms": 5000},
        "ttft_p99_ms": 100,
        "cached_tokens": 8,
        "inprocess_routing_modes": {"active": 8},
        "journal_correlation": {
            "dispatch_coverage": 1,
            "finish_coverage": 1,
            "duplicates": 0,
            "rank_mismatches": 0,
        },
    }
    summary["router_status_before"]["pid"] = summary["router_status_after"]["pid"] = 6
    conditions = {"dp": 4, "tp": 2}
    manifest = {
        "conditions": conditions,
        "trials": [
            {
                "arm": "A3",
                "summary": "reference.json",
                "warmup": "reference.warm.json",
                "conditions_sha256": hashlib.sha256(
                    json.dumps(conditions, sort_keys=True).encode()
                ).hexdigest(),
                "backend_epoch": "6:1000",
                "reset_method": "backend_restart",
            }
        ],
    }
    for path, value in (
        ("reference.json", summary),
        ("reference.warm.json", warmup),
        ("r4_trials.json", manifest),
        (
            "reference.audit.json",
            {
                "pids": [6],
                "backend_visibility": {"eligible_decisions": 8, "no_visible_reuse_with_actual_hit": 4},
            },
        ),
    ):
        save_progress(tmp_path / path, value)
    args = SimpleNamespace(
        config=str(config),
        workload=str(trace),
        reference_manifest=str(tmp_path / "r4_trials.json"),
        reference_audit=str(tmp_path / "reference.audit.json"),
        backend_epoch=None,
        status=str(tmp_path / "status.json"),
        journal=str(tmp_path / "journal.jsonl"),
        prefix_tokens=2,
        seed=101,
        rate=1e8,
        concurrency=1,
    )
    return cfg, args, status, digest


@pytest.mark.parametrize(
    "fault",
    [None, "used_backend", "missing_done", "cache_mismatch", "extra_request", "wrong_config", "view_clear"],
)
def test_p1_pipeline_runs_warm_benchmark_and_diagnosis_or_retains_failure(
    tmp_path, monkeypatch, scripts, fault
):
    import run_p1_trial as runner

    cfg, args, status, digest = fixture(tmp_path)
    original_manifest = Path(args.reference_manifest).read_bytes()
    calls = []
    if fault == "used_backend":
        save_progress(args.status, {"counters": {"dispatches": 1}})

    def current_status(_):
        if fault == "used_backend":
            return json.loads(Path(args.status).read_text())
        current = status(len(calls) + (1 if fault == "extra_request" else 0), __version__)
        if fault == "wrong_config":
            current["config_sha256"] = "different"
        if fault == "view_clear" and len(calls) > 4:
            current["discovery"]["counters"]["metadata_ttl_clear"] = 1
        return current

    def handle(req):
        body = json.loads(req.content)
        rank = body["prompt"][0] - 1
        warm = "request_id" not in body
        assert req.headers.get("X-data-parallel-rank") == (str(rank) if warm else None)
        rid = "warm-" + str(len(calls)) if warm else "cmpl-" + body["request_id"] + "-0"
        calls.append(rid)
        now = time.time()
        matches = [0] * 4
        matches[rank] = 2
        events = [
            {
                "type": "dispatch",
                "dispatch_rank": rank,
                "routing_mode": "native" if warm else "active",
                "shadow_us": 400,
                "decision": None if warm else {"matches": matches, "queue_ms": [1] * 4, "capacity_price": 0},
            },
            {"type": "reserve", "prefill_ms": 1},
            {"type": "first_token", "engine_index": rank, "time": now + 0.005},
            {
                "type": "finish",
                "engine_index": rank,
                "actual_cached_tokens": 0 if warm else 3 if fault == "cache_mismatch" else 2,
            },
        ]
        with Path(args.journal).open("a") as stream:
            if fault == "view_clear" and len(calls) == 5:
                stream.write(
                    json.dumps(
                        {
                            "pid": 7,
                            "type": "discovery_invalidation",
                            "time": now,
                            "rank": rank,
                            "reason": "metadata_ttl_clear",
                            "forgotten_prefixes": 2,
                        }
                    )
                    + "\n"
                )
            for event in events:
                stream.write(
                    json.dumps({"pid": 7, "mode": "active", "request_id": rid, "time": now, **event}) + "\n"
                )
        usage = {
            "prompt_tokens": len(body["prompt"]),
            "completion_tokens": 1,
            "prompt_tokens_details": {"cached_tokens": 0 if warm else 2},
        }
        content = "data: " + json.dumps({"choices": [{"text": "x"}], "usage": usage}) + "\n\n"
        if fault != "missing_done":
            content += "data: [DONE]\n\n"
        return httpx.Response(200, content=content.encode())

    real_client, real_async = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(
        runner.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handle), **kw)
    )
    monkeypatch.setattr(
        runner.httpx, "AsyncClient", lambda **kw: real_async(transport=httpx.MockTransport(handle), **kw)
    )
    monkeypatch.setattr(runner, "read_status", current_status)
    monkeypatch.setattr(runner.benchmark, "local_status", current_status)
    monkeypatch.setattr(runner, "backend_identity", lambda pid: {"epoch": "7:2000"})
    output = tmp_path / "trial"
    output.mkdir()
    result = {"passed": False}
    if fault in ("used_backend", "missing_done", "extra_request", "wrong_config"):
        with pytest.raises((ValueError, RuntimeError)):
            runner.execute(args, output, result)
        assert not result["passed"] and not (output / "benchmark.jsonl").exists()
        assert len(calls) == (0 if fault == "used_backend" else 1 if fault == "missing_done" else 4)
        if fault == "missing_done":
            assert not json.loads((output / "warmup.json").read_text())["passed"]
    else:
        runner.execute(args, output, result)
        diagnosis = json.loads((output / "diagnosis.json").read_text())
        assert result["passed"] == diagnosis["passed"] == (fault is None)
        assert diagnosis["forecast"]["samples"] == 8
        assert diagnosis["forecast"]["observed_minus_predicted_ms"]["p50"] == pytest.approx(3, abs=0.001)
        assert diagnosis["profile"]["dispatches"] == 8  # Warmup excluded by request IDs.
        assert diagnosis["reference_backend_visibility"]["no_visible_reuse_with_actual_hit"] == 4
        assert diagnosis["arrival_windows_120s"][0]["requests"] == 8
        assert len(calls) == 12 and (output / "warmup.status.json").exists()
        assert json.loads((output / "manifest.json").read_text())["workload_sha256"] == digest
        if fault == "cache_mismatch":
            assert not diagnosis["checks"]["actual_client_engine_cache_matches"]
        if fault == "view_clear":
            assert not diagnosis["checks"]["no_view_clear_during_trial"]
            assert diagnosis["profile"]["discovery_invalidations"]["events"] == 1
    assert Path(args.reference_manifest).read_bytes() == original_manifest


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "hash",
        "conditions",
        "warm",
        "slo",
        "failed_reference",
        "mode",
        "epoch_pid",
        "partial_journal",
    ],
)
def test_p1_reference_rejects_ambiguous_or_changed_evidence(tmp_path, scripts, fault):
    import p1_diagnostics as diagnostics

    _, args, _, digest = fixture(tmp_path)
    manifest = diagnostics.load_json(args.reference_manifest)
    summary = diagnostics.load_json(tmp_path / "reference.json")
    if fault == "duplicate":
        manifest["trials"].append(manifest["trials"][0])
    elif fault == "hash":
        summary["workload_sha256"] = "different"
    elif fault == "conditions":
        manifest["trials"][0]["conditions_sha256"] = "different"
    elif fault == "warm":
        warm = diagnostics.load_json(tmp_path / "reference.warm.json")
        warm["families"][0]["cached_tokens"] = 2
        save_progress(tmp_path / "reference.warm.json", warm)
    elif fault == "slo":
        summary["slo"] = {}
    elif fault == "failed_reference":
        summary["failures"] = 1
    elif fault == "mode":
        summary["router_status_before"]["mode"] = "shadow"
    elif fault == "epoch_pid":
        manifest["trials"][0]["backend_epoch"] = "99:1000"
    else:
        summary["journal_correlation"]["finish_coverage"] = 0.9
    save_progress(args.reference_manifest, manifest)
    save_progress(tmp_path / "reference.json", summary)
    with pytest.raises(ValueError):
        diagnostics.reference_trial(args.reference_manifest, digest, 101, 1e8)


def test_process_epoch_parses_proc_comm_with_parentheses(tmp_path, monkeypatch, scripts):
    import p1_diagnostics as diagnostics

    (tmp_path / "7").mkdir()
    (tmp_path / "7" / "stat").write_text("7 (API (worker)) " + " ".join(["R"] + ["0"] * 18 + ["12345"]))
    (tmp_path / "stat").write_text("cpu 1 2 3\nbtime 1000\n")
    monkeypatch.setattr(diagnostics.os, "sysconf", lambda _: 100, raising=False)
    result = diagnostics.backend_identity(7, tmp_path)
    assert result["epoch"] == "7:1123.450" and result["process_start_ticks"] == 12345


def test_forecast_rejects_nonunique_and_negative_wall_clock_spans(scripts):
    import p1_diagnostics as diagnostics

    rows = [
        {
            "type": "dispatch",
            "request_id": "r",
            "pid": 7,
            "routing_mode": "active",
            "dispatch_rank": 0,
            "time": 10,
            "decision": {"queue_ms": [1]},
        },
        {"type": "reserve", "request_id": "r", "pid": 7, "prefill_ms": 2},
        {"type": "first_token", "request_id": "r", "pid": 7, "time": 9},
        {"type": "finish", "request_id": "r", "pid": 7},
    ]
    assert diagnostics.forecast_profile(rows)["unusable_active_samples"] == 1
    rows[2]["time"] = 10.01
    rows.append(dict(rows[2]))
    assert diagnostics.forecast_profile(rows)["samples"] == 0


def test_trial_directory_is_never_overwritten(tmp_path, monkeypatch, scripts):
    import run_p1_trial as runner

    existing = tmp_path / "trial"
    existing.mkdir()
    artifact = existing / "keep.json"
    artifact.write_text("original")
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_p1_trial",
            "--config",
            "unused",
            "--status",
            "unused",
            "--journal",
            "unused",
            "--trial-dir",
            str(existing),
        ],
    )
    with pytest.raises(FileExistsError):
        runner.main()
    assert artifact.read_text() == "original"
