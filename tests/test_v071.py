"""Run active trials through the real lazy plugin and pinned native lifecycle."""

import asyncio
import copy
import json
import os
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from conftest import store
from test_discovery import metrics
from test_inprocess import batch, request, source_type
from test_phase_load import enable

from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.native_build import save_progress
from kvcompass_ascend.vllm_plugin import install


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_phase_trial

    return run_phase_trial


def arguments(tmp_path):
    return SimpleNamespace(
        status=str(tmp_path / "active.status.json"),
        journal=str(tmp_path / "active.jsonl"),
        api_pid=os.getpid(),
        warmup_wait_s=1,
    )


def snapshot(cfg, count=0):
    return dict(
        pid=os.getpid(),
        config_sha256=cfg.fingerprint(),
        mode="active",
        policy="kvcompass",
        load_model=cfg.load_model,
        index_backend="exact-reference",
        updated_at=time.time(),
        counters=dict(dispatches=count, finished=count),
        pending_tracking=0,
        reservation_count=0,
        native_pending_last_observed=0,
        native_engine_inflight_last_observed=[0] * cfg.workers,
        metrics_fresh=True,
        discovery=dict(ranks=[dict(fresh=True) for _ in range(cfg.workers)]),
        index=dict(healthy=True),
        journal_queued=0,
        last_error=None,
        closed=False,
        active_disabled_by_file=False,
    )


def warm_rows(args):
    return [
        dict(type=kind, pid=args.api_pid, request_id="warm", **extra)
        for kind, extra in (
            ("dispatch", dict(dispatch_rank=0, explicit_rank=0)),
            ("finish", dict(engine_index=0, actual_cached_tokens=0, first_token_seen=True)),
        )
    ]


def write_journal(args, rows):
    Path(args.journal).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_missing_status_and_journal_are_pristine_without_a_bootstrap_probe(runner, cfg, tmp_path):
    args = arguments(tmp_path)
    evidence = runner.pristine_start(args, cfg)
    assert not evidence["status_present_before_warmup"] and not evidence["journal_present_before_warmup"]
    assert evidence["bootstrap_requests"] == 0
    assert not Path(args.status).exists() and not Path(args.journal).exists()


@pytest.mark.parametrize("fault", [None, "probe", "stale", "pid", "config", "closed", "disabled", "journal"])
def test_existing_startup_evidence_still_rejects_contaminated_epochs(runner, cfg, tmp_path, fault):
    args = arguments(tmp_path)
    state = snapshot(cfg)
    if fault == "probe":
        state["counters"] = dict(dispatches=1, finished=1)
    elif fault == "stale":
        state["updated_at"] -= 20
    elif fault == "pid":
        state["pid"] += 1
    elif fault == "config":
        state["config_sha256"] = "other"
    elif fault == "closed":
        state["closed"] = True
    elif fault == "disabled":
        state["active_disabled_by_file"] = True
    elif fault == "journal":
        write_journal(args, warm_rows(args))
    save_progress(args.status, state)
    if fault:
        with pytest.raises((ValueError, RuntimeError)):
            runner.pristine_start(args, cfg)
    else:
        assert runner.pristine_start(args, cfg)["status_present_before_warmup"]


def test_missing_status_does_not_hide_a_previous_dispatch_in_journal(runner, cfg, tmp_path):
    args = arguments(tmp_path)
    write_journal(args, warm_rows(args))
    with pytest.raises(ValueError, match="journal is not pristine"):
        runner.pristine_start(args, cfg)


@pytest.mark.parametrize("arm", ["L0", "L1"])
def test_full_active_trial_initializes_runtime_on_first_directed_warmup(
    runner, cfg, tmp_path, monkeypatch, arm
):
    import benchmark

    enable(cfg)
    actual_cfg = runner.effective_config(cfg, arm)
    args = arguments(tmp_path)
    args.__dict__.update(
        config=str(tmp_path / "candidate.json"),
        conditions=str(tmp_path / "conditions.json"),
        workload=str(tmp_path / "trace.jsonl"),
        manifest=str(tmp_path / "trials.json"),
        arm=arm,
        prefix_tokens=4,
        rate=100000,
        seed=101,
        concurrency=4,
        slo_ttft_ms=1000,
        slo_e2e_ms=5000,
    )
    save_progress(args.config, cfg.to_dict())
    save_progress(args.conditions, {"dp": 2, "tp": 2})
    trace = [
        dict(model=cfg.served_model, prompt=list(range(1, 6)), max_tokens=1),
        dict(model=cfg.served_model, prompt=list(range(6, 11)), max_tokens=1),
    ]
    Path(args.workload).write_text("".join(json.dumps(row) + "\n" for row in trace), encoding="utf-8")
    calls, created = [], []

    def factory(client, audit):
        assert len(calls) == 1  # This is the first real warmup, not an auxiliary request.
        assert not Path(args.status).exists() and not Path(args.journal).exists()
        state = InProcessRuntime(actual_cfg, args.journal, args.status, audit, mode="active", budget_ms=1000)
        state.policy.update_metrics(metrics())
        for rank in range(cfg.workers):
            state.discovery.heartbeat(rank)
        created.append(state)
        return state

    cls = source_type()
    install(cls, factory)
    native = cls()
    assert not hasattr(native, "_kvcompass_shadow_runtime")

    def select(req):
        assert req.url.path == "/v1/completions"  # No tokenize or readiness/bootstrap traffic.
        body = json.loads(req.content)
        explicit = req.headers.get("X-data-parallel-rank")
        calls.append((body, explicit))
        rid = body.get("request_id") or uuid.uuid4().hex
        core = native.get_core_engine_for_request(
            request(
                rid,
                prompt_token_ids=body["prompt"],
                data_parallel_rank=int(explicit) if explicit is not None else None,
            )
        )
        return body, rid, native.core_engines.index(core)

    def publish(body, rank):
        state = created[0]
        if len(body["prompt"]) == 4:
            for group in (0, 1):
                state.discovery.apply(rank, store(tokens=body["prompt"], group=group))
        state.flush()
        cached = 0 if len(body["prompt"]) == 4 else 4
        usage = dict(
            prompt_tokens=len(body["prompt"]),
            completion_tokens=1,
            prompt_tokens_details=dict(cached_tokens=cached),
        )
        return httpx.Response(
            200,
            content="data: "
            + json.dumps(dict(choices=[dict(text="x")], usage=usage))
            + "\n\ndata: [DONE]\n\n",
        )

    def sync_handler(req):
        body, rid, rank = select(req)
        asyncio.run(native.process_engine_outputs(native, batch(rid, rank, cached=0)))
        return publish(body, rank)

    async def async_handler(req):
        body, rid, rank = select(req)
        await native.process_engine_outputs(native, batch(rid, rank, cached=4))
        return publish(body, rank)

    sync_client, async_client = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(
        runner.httpx, "Client", lambda **kw: sync_client(transport=httpx.MockTransport(sync_handler), **kw)
    )
    monkeypatch.setattr(
        runner.httpx,
        "AsyncClient",
        lambda **kw: async_client(transport=httpx.MockTransport(async_handler), **kw),
    )
    read_status = runner.local_status

    def periodic_status(path):
        # Substitute periodic maintenance only. Runtime creation still goes through
        # install() -> first selector -> factory, and all counters are the real ones.
        if created:
            created[0].flush()
        return read_status(path)

    monkeypatch.setattr(runner, "local_status", periodic_status)
    monkeypatch.setattr(benchmark, "local_status", periodic_status)
    monkeypatch.setattr(
        runner,
        "capture",
        lambda *a, **kw: dict(
            passed=True,
            identity=dict(pid=args.api_pid, epoch=f"{args.api_pid}:1000"),
            options={},
            installed_versions={"vllm": "fixture"},
            captured_at_unix=time.time(),
        ),
    )
    monkeypatch.setattr(runner, "core_freeze", lambda **kw: "b" * 64)
    target = tmp_path / "trial"
    target.mkdir()
    report = dict(passed=False)
    runner.execute(args, target, report)
    assert report["passed"] and len(created) == 1
    assert report["startup"]["status_present_before_warmup"] is False
    assert report["warmup_audit"]["unique_requests"] == 2
    assert [len(body["prompt"]) for body, _ in calls] == [4, 4, 5, 5]
    assert [rank for _, rank in calls[:2]] == ["0", "1"]
    assert all(rank is None for _, rank in calls[2:])
    assert created[0].counters["dispatches"] == created[0].counters["finished"] == 4
    assert created[0].counters["active_selected"] == 2
    assert not created[0].pending and not created[0].phases.entries
    assert not native.reqs_in_flight and not any(native.engine_inflight.values())
    saved = json.loads((target / "warmup.status.json").read_text())
    assert saved["counters"]["dispatches"] == saved["counters"]["finished"] == 2
    assert saved["load_model"] == actual_cfg.load_model
    assert not json.loads((target / "benchmark.summary.json").read_text())["failures"]


@pytest.mark.parametrize("waiting", ["status_creation", "flush", "finish", "metrics", "events", "native"])
def test_postwarmup_waits_for_real_evidence_before_benchmark(runner, cfg, tmp_path, monkeypatch, waiting):
    args = arguments(tmp_path)
    rows = warm_rows(args)
    write_journal(args, rows)
    ready = snapshot(cfg, 1)
    ready["updated_at"] = 1001
    before = copy.deepcopy(ready)
    if waiting == "flush":
        before["updated_at"] = 999
    elif waiting == "finish":
        before["counters"]["finished"] = 0
    elif waiting == "metrics":
        before["metrics_fresh"] = False
    elif waiting == "events":
        before["discovery"]["ranks"][0]["fresh"] = False
    elif waiting == "native":
        before["native_pending_last_observed"] = 1
    if waiting != "status_creation":
        save_progress(args.status, before)
    pauses = []
    monkeypatch.setattr(runner, "local_status", lambda path: json.loads(Path(path).read_text()))

    def refresh(delay):
        pauses.append(delay)
        save_progress(args.status, ready)

    monkeypatch.setattr(runner.time, "sleep", refresh)
    state, audit = runner.warmup_ready(args, cfg, [dict(rank=0, cached_tokens=0)], 1000)
    assert pauses and state == ready and audit["passed"]


@pytest.mark.parametrize(
    "fault", ["extra_request", "cached", "engine", "duplicate", "observer", "pid", "config"]
)
def test_postwarmup_rejects_evidence_mismatch(runner, cfg, tmp_path, monkeypatch, fault):
    args = arguments(tmp_path)
    state, rows = snapshot(cfg, 1), warm_rows(args)
    if fault == "extra_request":
        state["counters"]["dispatches"] = 2
    elif fault == "cached":
        rows[-1]["actual_cached_tokens"] = 4
    elif fault == "engine":
        rows[-1]["engine_index"] = 1
    elif fault == "duplicate":
        rows.append(copy.deepcopy(rows[-1]))
    elif fault == "observer":
        state["counters"]["journal_dropped"] = 1
    elif fault == "pid":
        state["pid"] += 1
    else:
        state["config_sha256"] = "other"
    write_journal(args, rows)
    save_progress(args.status, state)
    monkeypatch.setattr(runner, "local_status", lambda path: state)
    with pytest.raises(ValueError):
        runner.warmup_ready(args, cfg, [dict(rank=0, cached_tokens=0)], 0)


def test_absent_postwarmup_status_has_a_bounded_actionable_timeout(runner, cfg, tmp_path, monkeypatch):
    args = arguments(tmp_path)
    clock = [0.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(runner.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    with pytest.raises(ValueError, match="status has not been created"):
        runner.warmup_ready(args, cfg, [dict(rank=0, cached_tokens=0)], 0)
    assert clock[0] <= args.warmup_wait_s + 0.2
