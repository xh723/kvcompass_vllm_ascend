"""Completed work, single charging, scope rejection and independent calibration validation."""

import copy
import json
import time
from types import SimpleNamespace as NS

import pytest
from test_engine_state import layout

from kvcompass_ascend.engine_fit import fit, read_trial
from kvcompass_ascend.engine_load import build_features, scope_reason
from kvcompass_ascend.engine_observer import request_progress
from kvcompass_ascend.engine_state import contract_digest, layout_contract
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import ExactIndex
from kvcompass_ascend.policy import RouterPolicy


def progress(rank=0, requests=None):
    return dict(
        available=True,
        received_monotonic=time.monotonic(),
        observed_monotonic=time.monotonic(),
        engine_epoch=f"e{rank}",
        revision=1,
        layout_sha256=contract_digest(layout_contract(layout())),
        requests=requests or [],
        retired_request_ids=[],
    )


def req(rid="a", length=100, computed=40, running=True):
    return dict(
        request_id=rid,
        prompt_tokens=length,
        computed_tokens=computed,
        remaining_prefill_tokens=length - computed,
        running=running,
        supported_text=True,
    )


def model(cfg):
    cfg.engine_contract = layout_contract(layout())
    return dict(
        schema="engine-load-v1",
        namespace=cfg.namespace,
        served_model=cfg.served_model,
        workers=2,
        engine_contract_sha256=contract_digest(cfg.engine_contract),
        beta_ms_per_token=cfg.beta_ms_per_token[:],
        service_ms=[10, 10],
        prefill_scale=[1, 1],
        decode_ms_per_request=[20, 20],
        accepted=True,
        min_prompt_tokens=5,
        max_prompt_tokens=100,
        output_tokens=512,
        max_total_inflight=64,
        max_prefill_work_ms=[10000, 10000],
        max_decode_count=[64, 64],
    )


def test_completed_work_is_counted_once_and_prefill_becomes_decode(cfg):
    snapshots = [progress(requests=[req()]), progress(1)]
    entries = {
        "a": dict(rank=0, prompt_tokens=100, phase="prefill", prefill_work_ms=100),
        "b": dict(rank=1, prompt_tokens=100, phase="prefill", prefill_work_ms=80),
    }
    features = build_features(cfg, snapshots, entries, [1, 1], epochs=["e0", "e1"])
    assert features["available"] and [r["prefill_work_ms"] for r in features["per_rank"]] == [60, 80]
    assert features["total_inflight"] == 2
    snapshots[0]["requests"][0] = req(computed=100)
    features = build_features(cfg, snapshots, entries, [1, 1])
    assert features["per_rank"][0]["prefill_work_ms"] == 0
    assert features["per_rank"][0]["decode_count"] == 1
    snapshots[0]["requests"] = []
    snapshots[0]["retired_request_ids"] = ["a"]
    features = build_features(cfg, snapshots, entries, [0, 1])
    assert features["per_rank"][0]["prefill_work_ms"] == 0
    assert features["per_rank"][0]["decode_count"] == 0


def waiting_request(rid="a"):
    return NS(
        request_id=rid,
        num_prompt_tokens=100,
        num_computed_tokens=60,
        num_in_flight_tokens=0,
        num_preemptions=0,
        status=NS(name="WAITING_FOR_REMOTE_KVS"),
        prefill_stats=NS(
            num_prompt_tokens=100,
            num_cached_tokens=60,
            num_local_cached_tokens=40,
            num_external_cached_tokens=20,
        ),
    )


def test_load_prices_external_delta_per_transfer_until_acknowledged(cfg):
    cfg.cpu_enabled = cfg.ssd_enabled = cfg.engine_state_offload = True
    cfg.gamma_ms_per_token, cfg.gamma_ssd_ms_per_token, cfg.ssd_fixed_overhead_ms = 0.01, 0.1, 4
    scheduler = NS(
        requests={r: waiting_request(r) for r in "ab"}, running=[], finished_recving_kv_req_ids=set()
    )

    def sample():
        requests = request_progress(scheduler, {})["requests"]
        features = build_features(cfg, [progress(requests=requests), progress(1)], {}, [2, 0])
        assert features["available"] and features["external_medium"] == "unknown"
        assert features["reload_accounting"] == "external-delta-v1"
        return features["per_rank"][0]

    row = sample()
    assert row["waiting_remote_kv_tokens"] == 40
    assert row["waiting_reload_ms"] == 12  # 2 * (4 + 20 * 0.1), excludes both local prefixes
    assert row["prefill_work_ms"] == 92
    scheduler.finished_recving_kv_req_ids.add("a")
    assert sample()["prefill_work_ms"] == 86
    cfg.gamma_ms_per_token = 0.4  # Higher DRAM estimate wins too.
    assert sample()["prefill_work_ms"] == 88
    scheduler.finished_recving_kv_req_ids.add("b")
    assert sample()["prefill_work_ms"] == 80


@pytest.mark.parametrize(
    "change",
    [
        lambda r: setattr(r, "prefill_stats", None),
        lambda r: setattr(r, "num_preemptions", 1),
        lambda r: setattr(r.prefill_stats, "num_local_cached_tokens", 41),
        lambda r: setattr(r.prefill_stats, "num_external_cached_tokens", True),
        lambda r: setattr(r.prefill_stats, "num_cached_tokens", 20),
        lambda r: setattr(r.prefill_stats, "num_prompt_tokens", 99),
    ],
)
def test_invalid_waiting_split_disables_estimate_only(cfg, change):
    request = waiting_request()
    change(request)
    state = request_progress(NS(requests={"a": request}, running=[]), {})
    assert state["available"] and state["requests"][0]["remote_kv_tokens"] is None
    features = build_features(cfg, [progress(requests=state["requests"]), progress(1)], {}, [1, 0])
    assert not features["available"] and features["reason"] == "engine_load_remote_split_unavailable"
    # A legacy EngineCore that sent the whole cached prefix cannot be used either.
    state["requests"][0].pop("local_kv_tokens")
    state["requests"][0]["remote_kv_tokens"] = 60
    legacy = build_features(cfg, [progress(requests=state["requests"]), progress(1)], {}, [1, 0])
    assert not legacy["available"]


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda s: s[0].update(received_monotonic=0), "progress_stale"),
        (lambda s: s[0].update(engine_epoch="old"), "progress_epoch"),
        (lambda s: s[0]["requests"][0].update(supported_text=False), "progress_invalid"),
        (lambda s: s[1].update(requests=[req()]), "progress_invalid"),
        (lambda s: s[0]["requests"][0].update(computed_tokens=101), "progress_invalid"),
        (lambda s: s[0]["requests"][0].update(remaining_prefill_tokens=99), "progress_invalid"),
    ],
)
def test_bad_or_stale_progress_rejects_estimation(cfg, change, reason):
    snapshots = [progress(requests=[req()]), progress(1)]
    change(snapshots)
    result = build_features(cfg, snapshots, {}, [1, 0], epochs=["e0", "e1"])
    assert not result["available"] and reason in result["reason"]


def test_unknown_native_counts_and_changed_shape_fall_back(cfg):
    cfg.hbm_load_model = model(cfg)
    features = build_features(cfg, [progress(), progress(1)], {}, [1, 0])
    assert scope_reason(cfg, features, 50, 512) == "engine_load_unknown_inflight"
    features = build_features(cfg, [progress(), progress(1)], {}, [0, 0])
    assert scope_reason(cfg, features, 50, 128) == "engine_load_output"
    assert scope_reason(cfg, features, 101, 512) == "engine_load_context"
    assert scope_reason(cfg, features, 50, 512) is None


def test_observe_preserves_v5_but_active_can_avoid_busy_holder(cfg):
    cfg.engine_state_enabled, cfg.hbm_load_model = True, model(cfg)
    discovery = Discovery(cfg, ExactIndex(2))
    policy = RouterPolicy(cfg, discovery)
    for rank in range(2):
        discovery.heartbeat(rank)
    policy.metrics_at = time.monotonic()
    policy.metrics_error = None
    policy.current_output_tokens = 512
    features = build_features(cfg, [progress(requests=[req(computed=0)]), progress(1)], {}, [1, 0])
    policy.engine_feature_snapshot = features
    policy.lookup = lambda tokens: ([4, 0], [1, 0])
    original = policy.decide([1, 2, 3, 4, 5])
    assert original.rank == 0
    cfg.hbm_load_mode = "observe"
    observed = policy.decide([1, 2, 3, 4, 5])
    assert observed.scores_ms == original.scores_ms and observed.rank == original.rank
    assert policy.engine_forecast["rank"] == 1 and policy.engine_forecast["legacy_rank"] == 0
    cfg.hbm_load_mode = "active"
    activated = policy.decide([1, 2, 3, 4, 5])
    assert activated.rank == 1 and activated.queue_ms == [100, 0]
    assert cfg.beta_ms_per_token == [1, 1]  # No feedback fitting or beta EMA.


def trial(epoch, cfg, *, drift=0):
    samples = []
    digest = contract_digest(cfg.engine_contract)
    for rank in range(2):
        for index in range(30):
            work = [10 * (index % 5), 10 * ((index + 2) % 5)]
            decode = [index % 3, (index + 1) % 3]
            rows = [
                dict(
                    prefill_work_ms=work[r],
                    decode_count=decode[r],
                    unknown_inflight=0,
                    prompt_lengths=[50],
                    layout_sha256=digest,
                )
                for r in range(2)
            ]
            features = dict(available=True, total_inflight=8, per_rank=rows)
            samples.append(
                dict(
                    rank=rank,
                    prompt_tokens=50,
                    work=work,
                    decode=decode,
                    features=features,
                    residual_ms=3,
                    y=10 + 2 * work[rank] + 5 * decode[rank] + 3 + drift,
                )
            )
    return dict(epoch=epoch, samples=samples, total=len(samples))


def test_fit_uses_distinct_epochs_and_rejects_validation_regression(cfg):
    cfg.hbm_load_model = model(cfg)
    trained = trial([1, 1], cfg)
    heldout = trial([2, 2], cfg)
    result, report = fit([trained], [heldout], cfg)
    assert result["accepted"] and report["coverage"] == 1
    assert result["service_ms"] == pytest.approx([10, 10])
    assert result["prefill_scale"] == pytest.approx([2, 2])
    assert result["decode_ms_per_request"] == pytest.approx([5, 5])
    with pytest.raises(ValueError, match="overlap"):
        fit([trained], [trained], cfg)
    rejected, _ = fit([trained], [trial([3, 3], cfg, drift=1000)], cfg)
    assert not rejected["accepted"]
    cfg.hbm_load_mode, cfg.hbm_load_model, cfg.engine_state_enabled = "active", rejected, True
    with pytest.raises(ValueError, match="independent validation"):
        cfg.validate()


def test_cost_source_requires_complete_real_feedback(cfg, tmp_path):
    cfg.hbm_load_model = model(cfg)
    cfg.hbm_load_model, cfg.hbm_load_mode, cfg.engine_state_enabled = None, "observe", True
    features = trial([1, 1], cfg)["samples"][0]["features"]
    rows = [
        dict(type="start", pid=1, time=1, config_sha256=cfg.fingerprint()),
        dict(
            type="dispatch",
            pid=1,
            request_id="r",
            dispatch_rank=0,
            prompt_tokens=50,
            requested_output_tokens=512,
            engine_load_features=features,
            monotonic_ns=10,
        ),
        dict(type="first_token", pid=1, request_id="r", engine_index=0, monotonic_ns=1000010),
        dict(
            type="finish",
            pid=1,
            request_id="r",
            engine_index=0,
            actual_cached_tokens=40,
            generated_tokens=512,
            monotonic_ns=2000010,
        ),
    ]
    status = dict(
        pid=1,
        started_at=1,
        config_sha256=cfg.fingerprint(),
        hbm_load_mode="observe",
        last_error=None,
        pending_tracking=0,
        reservation_count=0,
        journal_queued=0,
        counters=dict(dispatches=1, finished=1),
    )
    path = tmp_path / "journal"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "status").write_text(json.dumps(status))
    assert read_trial(dict(journal="journal", status="status"), cfg, tmp_path)["total"] == 1
    rows[-1]["actual_cached_tokens"] = None
    path.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="feedback"):
        read_trial(dict(journal="journal", status="status"), cfg, tmp_path)


def test_model_layout_beta_and_numeric_scope_validation(cfg):
    cfg.hbm_load_model, cfg.engine_state_enabled, cfg.hbm_load_mode = model(cfg), True, "active"
    cfg.validate()
    for field, value in (
        ("service_ms", [float("nan"), 0]),
        ("beta_ms_per_token", [2, 2]),
        ("output_tokens", True),
        ("engine_contract_sha256", "another-model"),
    ):
        candidate = copy.deepcopy(cfg)
        candidate.hbm_load_model[field] = value
        with pytest.raises(ValueError):
            candidate.validate()


@pytest.mark.asyncio
async def test_progress_policy_runs_through_pinned_native_lifecycle_and_stale_fallback(cfg, tmp_path):
    from conftest import store
    from test_active import active, dispatch_rows
    from test_engine_state import DirectClient
    from test_inprocess import batch, request

    from kvcompass_ascend.engine_state import EngineRegistry
    from kvcompass_ascend.engine_subscriber import EngineStateSubscriber

    cfg.hbm_load_model, cfg.hbm_load_mode, cfg.engine_state_enabled = model(cfg), "active", True
    client, state = active(cfg, tmp_path)
    for rank in range(2):
        registry = EngineRegistry(layout(rank=rank, epoch=f"e{rank}"))
        registry.progress = progress(rank)
        if rank == 1:
            registry.ingest([store(), store(group=1)])
        subscriber = EngineStateSubscriber(
            cfg, state.discovery, rank, client=DirectClient(registry), on_progress=state.engine_progress
        )
        await subscriber.restore()
    request_ = request("live", sampling_params=NS(max_tokens=512, extra_args=None))
    chosen = client.get_core_engine_for_request(request_)
    assert chosen == client.core_engines[1] and request_.data_parallel_rank is None
    row = dispatch_rows(state)[0]
    assert row["routing_mode"] == "active" and row["engine_load_forecast"]["available"]
    assert row["engine_load_features"]["available"]
    await client.process_engine_outputs(client, batch("live", 1, done=False))
    assert state.phases.entries["live"]["phase"] == "decode"
    assert state.phases.entries["live"]["prefill_work_ms"] == 0
    await client.process_engine_outputs(client, batch("live", 1, tokens=(42,) * 511))
    assert not state.phases.entries and not state.pending and sum(client.engine_inflight.values()) == 0
    state.policy.engine_progress[0]["received_monotonic"] = 0
    second = request("stale", sampling_params=NS(max_tokens=512, extra_args=None))
    chosen = client.get_core_engine_for_request(second)
    row = dispatch_rows(state)[-1]
    assert row["fallback_reason"] == "engine_load_progress_stale" and row["routing_mode"] == "native"
    assert len(client.reqs_in_flight) == 1 and state.last_error is None
    rank = client.core_engines.index(chosen)
    await client.process_engine_outputs(client, batch("stale", rank, cached=0, tokens=(42,) * 512))
    assert state.counters["dispatches"] == state.counters["finished"] == 2
    assert not state.phases.entries and not state.pending
