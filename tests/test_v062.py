"""Long-running visibility leases and reconciliation with real backend cache feedback."""

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from conftest import remove, store
from test_active import active
from test_discovery import cached
from test_wire import upstream_classes

from kvcompass_ascend import __version__
from kvcompass_ascend.events import Discovery, EventSubscriber
from kvcompass_ascend.index import ExactIndex


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    return now


def learn(discovery, rank=0):
    discovery.apply(rank, store())
    discovery.apply(rank, store(group=1))
    discovery.heartbeat(rank)


def test_continuous_verified_stream_survives_many_ttl_boundaries_and_obeys_real_eviction(cfg, clock):
    discovery = Discovery(cfg, ExactIndex(cfg.workers))
    learn(discovery)
    for elapsed in range(1, 1201):
        clock[0] = 1000 + elapsed
        discovery.heartbeat(0)
        discovery.expire()
        assert cached(discovery, cfg) == 1
    assert not discovery.invalidations[0]
    assert discovery.snapshot()["ranks"][0]["time_since_reset_s"] == 1200
    assert discovery.snapshot()["ranks"][0]["metadata_lease_age_s"] == 0
    discovery.apply(0, remove([10]))
    assert cached(discovery, cfg) == 0  # Lease renewal never overrides a real removal.


def test_lost_stream_first_fails_freshness_then_reclaims_metadata_and_never_invents_cache(cfg, clock):
    invalidations = []
    discovery = Discovery(cfg, ExactIndex(cfg.workers), on_invalidate=invalidations.append)
    learn(discovery)
    clock[0] += cfg.event_ttl_s + 1
    discovery.expire()
    assert not discovery.fresh(0)
    assert cached(discovery, cfg) == 1  # Stored claims exist, but policy cannot use them.
    clock[0] = 1000 + cfg.metadata_ttl_s + 1
    discovery.expire()
    assert cached(discovery, cfg) == 0
    assert not discovery.depth_holders
    assert invalidations[0]["reason"] == "metadata_ttl_clear"
    assert invalidations[0]["forgotten_prefixes"] == 2
    assert invalidations[0]["forgotten_nodes"] == 4
    discovery.heartbeat(0)
    assert discovery.fresh(0) and cached(discovery, cfg) == 0
    assert discovery.snapshot()["ranks"][0]["invalidations"] == {"metadata_ttl_clear": 1}


def test_capacity_limit_still_invalidates_a_fresh_stream(cfg, clock):
    cfg.max_nodes_per_rank = 1
    discovery = Discovery(cfg, ExactIndex(cfg.workers))
    discovery.heartbeat(0)
    discovery.apply(0, store())
    assert discovery.counters["metadata_capacity_clear"] == 1
    assert not discovery.ranks[0].nodes and not discovery.fresh(0)


def test_verified_lease_cannot_clear_unsupported_group_to_reenable_affinity(cfg, clock):
    discovery = Discovery(cfg, ExactIndex(cfg.workers))
    learn(discovery)
    discovery.apply(0, store(group=99))
    clock[0] += 2 * cfg.metadata_ttl_s
    discovery.heartbeat(0)
    discovery.expire()
    assert not discovery.fresh(0)
    assert discovery.ranks[0].unknown_groups == {99}


def test_real_publisher_idle_replay_renews_lease_without_republishing(cfg, unused_tcp_port_factory):
    async def scenario():
        original = upstream_classes()
        discovery = Discovery(cfg, ExactIndex(cfg.workers))
        cfg.event_base_port, cfg.replay_base_port = unused_tcp_port_factory(), unused_tcp_port_factory()
        publisher = original.ZmqEventPublisher(
            0,
            endpoint=f"tcp://*:{cfg.event_base_port}",
            replay_endpoint=f"tcp://127.0.0.1:{cfg.replay_base_port}",
            topic=cfg.topic,
        )
        subscriber = EventSubscriber(cfg, discovery, 0)
        try:
            events = [
                original.BlockStored(**{k: v for k, v in store(group=g).items() if k != "type"})
                for g in (0, 1)
            ]
            publisher.publish(original.KVEventBatch(ts=time.time(), events=events))
            await asyncio.to_thread(publisher._event_queue.join)
            await subscriber.replay()
            assert cached(discovery, cfg) == 1
            accepted = discovery.counters["BlockStored"]
            discovery.ranks[0].reset_at -= 2 * cfg.metadata_ttl_s
            discovery.ranks[0].last_sync -= cfg.metadata_ttl_s + 1
            await subscriber.replay()  # END only, with no new BlockStored event.
            discovery.expire()
            assert cached(discovery, cfg) == 1 and discovery.fresh(0)
            assert discovery.counters["BlockStored"] == accepted
            assert not discovery.invalidations[0]
        finally:
            subscriber.sub.close()
            subscriber.monitor.close()
            subscriber.context.destroy(linger=0)
            publisher.shutdown()

    loop = asyncio.SelectorEventLoop()
    try:
        loop.run_until_complete(scenario())
    finally:
        loop.close()


def test_api_journal_and_status_keep_invalidation_evidence(cfg, tmp_path):
    _, runtime = active(cfg, tmp_path)
    runtime.discovery.clear_rank(1, "unrecoverable_gap")
    runtime.flush()
    rows = [json.loads(line) for line in runtime.journal.read_text().splitlines()]
    invalidation = next(r for r in rows if r["type"] == "discovery_invalidation")
    assert invalidation["reason"] == "unrecoverable_gap" and invalidation["rank"] == 1
    assert invalidation["forgotten_prefixes"] == 2
    assert runtime.snapshot()["discovery"]["ranks"][1]["last_invalidation"]["forgotten_nodes"] == 4


def test_zero_visible_claims_are_reconciled_with_backend_hits_not_called_replication(scripts):
    import analyze_router_log as analyzer

    dispatches = [
        {"pid": 1, "request_id": "same-id", "dispatch_rank": 1, "decision": {"matches": [0, 0]}},
        {"pid": 2, "request_id": "same-id", "dispatch_rank": 1, "decision": {"matches": [0, 4]}},
        {
            "pid": 1,
            "request_id": "fallback",
            "dispatch_rank": 1,
            "decision": {"matches": [0, 0]},
            "fallback_reason": "time_budget",
        },
    ]
    finished = [
        {"pid": p, "request_id": "same-id", "engine_index": 1, "actual_cached_tokens": 4} for p in (1, 2)
    ]
    result = analyzer.reconcile_visibility(dispatches, finished)
    assert result["paired_backend_feedback"] == result["eligible_decisions"] == 2
    assert result["no_visible_reuse_requests"] == result["no_visible_reuse_with_actual_hit"] == 1
    assert result["selected_zero_claim_actual_hit_tokens"] == 4
    finished.append(finished[0])
    assert analyzer.reconcile_visibility(dispatches, finished)["unusable_or_missing_feedback"] == 1


@pytest.mark.parametrize("defect", [None, "pid_changed", "counter_decreased"])
def test_old_benchmark_counter_deltas_detect_ttl_clears_and_reject_mixed_epochs(scripts, defect):
    import analyze_router_log as analyzer

    summary = {
        "router_status_before": {"pid": 1, "discovery": {"counters": {"metadata_ttl_clear": 4}}},
        "router_status_after": {"pid": 1, "discovery": {"counters": {"metadata_ttl_clear": 20}}},
    }
    if defect == "pid_changed":
        summary["router_status_after"]["pid"] = 2
    if defect == "counter_decreased":
        summary["router_status_after"]["discovery"]["counters"]["metadata_ttl_clear"] = 0
    if defect:
        with pytest.raises(ValueError):
            analyzer.benchmark_discovery_delta(summary)
    else:
        assert analyzer.benchmark_discovery_delta(summary)["counter_delta"]["metadata_ttl_clear"] == 16


def test_unpinned_probe_helper_omits_explicit_rank_instead_of_sending_none(scripts):
    from probe_cache_locality import complete

    def handle(req):
        assert "X-data-parallel-rank" not in req.headers
        return httpx.Response(
            200,
            content=(
                b'data: {"choices":[{"text":"x"}],"usage":{"prompt_tokens":1,'
                b'"prompt_tokens_details":{"cached_tokens":0}}}\n\ndata: [DONE]\n\n'
            ),
        )

    args = SimpleNamespace(model="test", output_tokens=1)
    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handle)) as client:
        row = complete(client, args, [1], None, "active", [])
    assert not row["failed"]


def test_lease_smoke_full_http_and_journal_protocol_with_virtual_idle_clock(
    cfg, tmp_path, monkeypatch, scripts
):
    import smoke_metadata_lease as smoke

    cfg.metadata_ttl_s = 0.1
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg.to_dict()))
    journal = tmp_path / "journal.jsonl"
    args = SimpleNamespace(
        config=str(config_path),
        url="http://test",
        status="unused",
        journal=str(journal),
        warm_rank=1,
        tokens=5,
        minimum_hit=4,
        output=str(tmp_path / "result.json"),
    )
    clock = [1000.0]
    monkeypatch.setattr(smoke.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(smoke.time, "sleep", lambda duration: clock.__setitem__(0, clock[0] + duration))
    monkeypatch.setattr(
        smoke,
        "read_status",
        lambda _: {
            "updated_at": time.time() + 1,
            "pid": 7,
            "version": __version__,
            "mode": "active",
            "config_sha256": cfg.fingerprint(),
            "metrics_fresh": True,
            "pending_tracking": 0,
            "reservation_count": 0,
            "native_pending_last_observed": 0,
            "native_engine_inflight_last_observed": [0, 0],
            "discovery": {
                "metadata_expiration": "verified_stream_inactivity",
                "counters": {},
                "ranks": [{"fresh": True, "prefixes": 1, "metadata_lease_age_s": 0} for _ in range(2)],
            },
        },
    )
    calls = []

    def handle(req):
        body = json.loads(req.content)
        if req.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": list(range(5))})
        warm = not calls
        assert req.headers.get("X-data-parallel-rank") == ("1" if warm else None)
        calls.append(body["request_id"])
        rid = "cmpl-" + body["request_id"] + "-0"
        with journal.open("a") as stream:
            for event in (
                {
                    "type": "dispatch",
                    "dispatch_rank": 1,
                    "routing_mode": "native" if warm else "active",
                    "decision": None if warm else {"matches": [0, 4]},
                },
                {"type": "finish", "engine_index": 1, "actual_cached_tokens": 0 if warm else 4},
            ):
                stream.write(json.dumps({**event, "pid": 7, "time": time.time(), "request_id": rid}) + "\n")
        response = {
            "choices": [{"text": "x"}],
            "usage": {"prompt_tokens": 5, "prompt_tokens_details": {"cached_tokens": 0 if warm else 4}},
        }
        return httpx.Response(
            200, content=("data: " + json.dumps(response) + "\n\ndata: [DONE]\n\n").encode()
        )

    client_type = httpx.Client
    monkeypatch.setattr(
        smoke.httpx, "Client", lambda **kw: client_type(transport=httpx.MockTransport(handle), **kw)
    )
    result = {"passed": False}
    smoke.run(args, result)
    assert result["passed"] and len(result["checks"]) == 9
    assert result["idle_elapsed_s"] > cfg.metadata_ttl_s and len(calls) == 3


@pytest.mark.parametrize(
    "defect", [None, "post_claim_zero", "ttl_clear", "too_short", "warm_already_hot", "wrong_engine"]
)
def test_lease_acceptance_needs_idle_boundary_and_pre_dispatch_holder_evidence(scripts, defect):
    import smoke_metadata_lease as smoke

    records = [
        {
            "case": name,
            "client_request_id": str(i),
            "cached_tokens": 0 if i == 0 else 4,
            "engine_cached_tokens": 4,
            "failed": False,
        }
        for i, name in enumerate(("warm", "before_idle", "after_idle"))
    ]
    rows = [
        {
            "type": "dispatch",
            "request_id": str(i),
            "routing_mode": "active",
            "dispatch_rank": 1,
            "decision": {"matches": [0, 4]},
        }
        for i in range(3)
    ]
    result = {
        "records": records,
        "idle_samples": [{"all_fresh": True, "metadata_ttl_clear": 0}],
        "journal_correlation": {
            "dispatch_coverage": 1,
            "finish_coverage": 1,
            "duplicates": 0,
            "rank_mismatches": 0,
        },
        "idle_elapsed_s": 125,
        "baseline_ttl_clears": 0,
        "pid": 1,
    }
    final = {
        "pid": 1,
        "version": __version__,
        "pending_tracking": 0,
        "reservation_count": 0,
        "native_pending_last_observed": 0,
        "native_engine_inflight_last_observed": [0, 0],
        "discovery": {"metadata_expiration": "verified_stream_inactivity", "counters": {}},
    }
    if defect == "post_claim_zero":
        rows[-1]["decision"] = {"matches": [0, 0]}
    if defect == "ttl_clear":
        result["idle_samples"][0]["metadata_ttl_clear"] = 1
    if defect == "too_short":
        result["idle_elapsed_s"] = 119
    if defect == "warm_already_hot":
        records[0]["cached_tokens"] = 1
    if defect == "wrong_engine":
        result["journal_correlation"]["rank_mismatches"] = 1
    checks = smoke.assess(
        result, SimpleNamespace(warm_rank=1, minimum_hit=4), SimpleNamespace(metadata_ttl_s=120), rows, final
    )
    assert all(checks.values()) == (defect is None)
