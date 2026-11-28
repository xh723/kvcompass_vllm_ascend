"""Native lifecycle, real relay disconnects, and measurement provenance regressions."""

import asyncio
import copy
import hashlib
import importlib
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from test_active import active, dispatch_rows
from test_inprocess import batch, request
from test_wire import upstream_classes

from kvcompass_ascend import index
from kvcompass_ascend.events import EventSubscriber
from kvcompass_ascend.faults import FaultRelay
from kvcompass_ascend.native_build import save_progress


@pytest.fixture(autouse=True)
def scripts_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.mark.asyncio
async def test_real_native_adapter_in_api_uses_keyless_result_and_actual_cache_feedback(
    cfg, tmp_path, monkeypatch
):
    # Execute NativeIndex and pinned lifecycle methods; only compiled CP/DP are doubles.
    native = index.NativeIndex.__new__(index.NativeIndex)
    native.membership = None
    native.workers, native.healthy, native.error, native.portability = (
        cfg.workers,
        True,
        None,
        {"test_double": True},
    )
    native.counters, native.snapshot_bytes = Counter(), 0
    native.rebuild_total_ms = native.rebuild_max_ms = native.set_total_ms = native.set_max_ms = 0
    live, plane = {}, {}

    def update(key, rank, tier):
        packed = (live.get(key, 0) & ~(3 << (2 * rank))) | (tier << (2 * rank))
        live[key] = packed
        return SimpleNamespace(
            delta=SimpleNamespace(kind="update", key=key, value=packed), triggered_rebuild=False
        )

    def apply(delta):
        plane[delta.key] = delta.value
        return True

    native.cp = SimpleNamespace(apply_slot_change=update, _live_state=live, stats=lambda: {})
    native.dp = SimpleNamespace(
        apply_delta=apply, lookup_packed=lambda key: plane.get(key, 1), stats=lambda: {}
    )
    monkeypatch.setattr(index, "NativeIndex", lambda config: native)
    cfg.index_backend = "native"
    client, state = active(cfg, tmp_path)
    assert state.discovery.index is native
    assert client.get_core_engine_for_request(request("warm")) == client.core_engines[1]
    await client.process_engine_outputs(client, batch("warm", 1))
    # Deliberate nonmember false hit: it must reach the policy, never an exact-key filter.
    assert (
        client.get_core_engine_for_request(request("nonmember", prompt_token_ids=[99] * 5))
        == client.core_engines[0]
    )
    assert dispatch_rows(state)[-1]["decision"]["matches"] == [4, 0]
    await client.process_engine_outputs(client, batch("nonmember", 0, cached=0))
    assert state.policy.belief == [0.8, 1.0]
    assert not state.pending and not state.phases.entries
    assert state.snapshot()["index_backend"] == "native-ludo" and state.snapshot()["index"]["healthy"]


def test_native_init_failure_does_not_substitute_an_exact_index(cfg, tmp_path, monkeypatch):
    def fail(config):
        raise RuntimeError("native binary unavailable")

    monkeypatch.setattr(index, "NativeIndex", fail)
    cfg.index_backend = "native"
    with pytest.raises(RuntimeError, match="binary unavailable"):
        active(cfg, tmp_path)


@pytest.mark.parametrize(
    "policy", ["least_load", "prefix_only", "round_robin", "kvcompass_no_price", "kvcompass_no_belief"]
)
def test_ablations_share_the_same_active_lifecycle_and_profile(cfg, tmp_path, policy):
    cfg.policy = policy
    client, state = active(cfg, tmp_path)
    chosen = client.get_core_engine_for_request(request())
    row = dispatch_rows(state)[0]
    assert row["routing_mode"] == "active" and row["dispatch_rank"] == client.core_engines.index(chosen)
    assert row["decision"]["reason"] == policy
    assert row["timing_us"]["identity"] >= 0 and row["timing_us"]["query_cuts"] == 2
    profile = importlib.import_module("analyze_router_log")
    fallback = {**row, "routing_mode": "native", "fallback_reason": "time_budget"}
    result = profile.analyze([row, fallback])
    assert result["groups"]["active:recommended"]["samples"] == 1
    assert result["groups"]["native:time_budget"]["samples"] == 1


@pytest.mark.asyncio
async def test_tcp_relay_cuts_existing_connection_isolates_groups_and_recovers(
    tmp_path, unused_tcp_port_factory
):
    async def echo(reader, writer):
        try:
            while data := await reader.read(4096):
                writer.write(data)
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    target = await asyncio.start_server(echo, "127.0.0.1", 0)
    port = target.sockets[0].getsockname()[1]
    event_port, metric_port = unused_tcp_port_factory(), unused_tcp_port_factory()
    relay = FaultRelay(
        [("events", event_port, "127.0.0.1", port), ("metrics", metric_port, "127.0.0.1", port)],
        tmp_path / "control",
        tmp_path / "status",
    )
    clients = []
    try:
        await relay.start()
        for p in (event_port, metric_port):
            reader, writer = await asyncio.open_connection("127.0.0.1", p)
            clients.append((reader, writer))
            writer.write(b"x")
            await writer.drain()
            assert await asyncio.wait_for(reader.readexactly(1), 2) == b"x"
        save_progress(relay.control, {"events": True, "metrics": False, "expires_at": time.time() + 20})
        relay.poll()
        assert await asyncio.wait_for(clients[0][0].read(1), 2) == b""
        clients[1][1].write(b"y")
        await clients[1][1].drain()
        assert await asyncio.wait_for(clients[1][0].readexactly(1), 2) == b"y"
        save_progress(relay.control, {"events": True, "metrics": True, "expires_at": time.time() - 1})
        relay.poll()
        assert relay.blocked == {"events": False, "metrics": False}  # Expired injection fails open.
        reader, writer = await asyncio.open_connection("127.0.0.1", event_port)
        clients.append((reader, writer))
        writer.write(b"z")
        await writer.drain()
        assert await asyncio.wait_for(reader.readexactly(1), 2) == b"z"
    finally:
        for _, writer in clients:
            writer.close()
            await writer.wait_closed()
        await relay.close()
        target.close()
        await target.wait_closed()


def test_relay_disconnect_reaches_real_zmq_subscriber_and_recovers(
    cfg, discovery, tmp_path, unused_tcp_port_factory
):
    async def scenario():
        original = upstream_classes()
        pub, replay = unused_tcp_port_factory(), unused_tcp_port_factory()
        publisher = original.ZmqEventPublisher(
            0, endpoint=f"tcp://*:{pub}", replay_endpoint=f"tcp://127.0.0.1:{replay}", topic=cfg.topic
        )
        cfg.event_base_port, cfg.replay_base_port = unused_tcp_port_factory(), unused_tcp_port_factory()
        relay = FaultRelay(
            [
                ("events", cfg.event_base_port, "127.0.0.1", pub),
                ("events", cfg.replay_base_port, "127.0.0.1", replay),
            ],
            tmp_path / "control",
            tmp_path / "relay",
        )
        await relay.start()
        subscriber = EventSubscriber(cfg, discovery, 0)
        task = asyncio.create_task(subscriber.run())

        async def wait(predicate):
            for _ in range(400):
                if predicate():
                    return
                await asyncio.sleep(0.01)
            pytest.fail("real ZMQ relay transition timed out")

        try:
            publisher.publish(original.KVEventBatch(ts=time.time(), events=[original.AllBlocksCleared()]))
            await wait(lambda: subscriber.sequence == 0 and discovery.fresh(0))
            save_progress(relay.control, {"events": True, "metrics": False, "expires_at": time.time() + 20})
            relay.poll()
            await wait(lambda: not discovery.fresh(0))
            assert subscriber.sequence == -1
            relay.control.unlink()
            relay.poll()
            await wait(lambda: discovery.fresh(0) and subscriber.sequence == 0)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await relay.close()
            publisher.shutdown()

    loop = asyncio.SelectorEventLoop()
    try:
        loop.run_until_complete(scenario())
    finally:
        loop.close()


@pytest.mark.asyncio
async def test_inprocess_benchmark_correlates_actual_rank_checks_done_and_reports_slo(tmp_path, monkeypatch):
    module = importlib.import_module("benchmark")
    real_client = httpx.AsyncClient
    journal = tmp_path / "journal"

    def handle(req):
        data = json.loads(req.content)
        rid = "cmpl-" + data["request_id"] + "-0"
        with journal.open("a") as stream:
            for event in (
                {
                    "type": "dispatch",
                    "dispatch_rank": 1,
                    "routing_mode": "active",
                    "shadow_us": 10,
                    "decision": {"matches": [0, 2], "capacity_price": 0},
                },
                {"type": "finish", "engine_index": 1, "actual_cached_tokens": 2},
            ):
                stream.write(json.dumps({**event, "pid": 7, "request_id": rid}) + "\n")
        return httpx.Response(
            200,
            content=(
                b'data: {"choices":[{"text":"a"}]}\n\n'
                b'data: {"choices":[{"text":"b"}],"usage":{"completion_tokens":2,"prompt_tokens":3,'
                b'"prompt_tokens_details":{"cached_tokens":2}}}\n\ndata: [DONE]\n\n'
            ),
        )

    monkeypatch.setattr(
        module.httpx, "AsyncClient", lambda **kw: real_client(**kw, transport=httpx.MockTransport(handle))
    )
    monkeypatch.setattr(
        module,
        "local_status",
        lambda path: {
            "pid": 7,
            "updated_at": time.time() + 1,
            "mode": "active",
            "policy": "kvcompass",
            "index_backend": "native-ludo",
        },
    )
    workload, output = tmp_path / "trace", tmp_path / "output.jsonl"
    workload.write_text(json.dumps({"model": "qwen3.8", "prompt": [1, 2, 3]}) + "\n")
    args = SimpleNamespace(
        rate=100,
        concurrency=1,
        workload=str(workload),
        seed=1,
        output=str(output),
        url="http://test",
        timeout=5,
        label="A4:fixture",
        expect_policy="kvcompass",
        expect_index="native-ludo",
        expect_mode="active",
        status_file="fixture",
        journal=str(journal),
        slo_ttft_ms=1000,
        slo_e2e_ms=2000,
    )
    await module.run(args)
    summary = json.loads(output.with_suffix(".summary.json").read_text())
    row = json.loads(output.read_text())
    assert summary["journal_correlation"]["dispatch_coverage"] == summary["rank_coverage"] == 1
    assert (
        summary["journal_correlation"]["finish_coverage"] == 1 and row["dp_rank"] == row["engine_index"] == 1
    )
    assert row["engine_cached_tokens"] == 2 and len(row["text_event_gaps_ms"]) == 1
    assert summary["slo"]["arrival_passed"] == summary["successful"] == 1
    assert summary["prompt_tokens"] == 3 and summary["completion_tokens"] == 2
    assert summary["per_rank_client"]["1"]["cached_tokens"] == 2
    assert summary["per_rank_client"]["1"]["completion_tokens"] == 2
    assert summary["after_first_token_p99_ms"] >= 0
    observer = module.TimedObserver()
    observer.feed(b'data: {"choices":[{"text":"x"}]}\n\n')
    assert not observer.saw_done
    observer.feed(b"data: [DO")
    observer.feed(b"NE]\n\n")
    assert observer.saw_done


def trial_fixture(tmp_path):
    conditions = {"dp": 4, "tp": 2, "max_num_batched_tokens": 4096}
    fingerprint = hashlib.sha256(json.dumps(conditions, sort_keys=True).encode()).hexdigest()
    manifest = {"conditions": conditions, "trials": []}
    for seed in range(5):
        for arm in ("A0", "A3"):
            stem = f"{arm}_{seed}"
            summary = {
                "schema_version": 3,
                "label": arm + ":fixture",
                "seed": seed,
                "requested_rate": 2,
                "requests": 1000,
                "workload_sha256": str(seed),
                "failures": 0,
                "client_queue_p99_ms": 0,
                "ttft_p99_ms": 100 if arm == "A0" else 80,
                "arrival_ttft_p99_ms": 100,
                "e2e_p99_ms": 1000,
                "slo": {"ttft_ms": 200, "e2e_ms": 1500, "arrival_goodput_req_s": 1 if arm == "A0" else 1.25},
            }
            if arm == "A3":
                summary["inprocess_routing_modes"] = {"active": 1000}
                summary["router_status_before"] = summary["router_status_after"] = {
                    "mode": "active",
                    "index_backend": "exact-reference",
                    "metrics_fresh": True,
                    "discovery": {"ranks": [{"fresh": True}] * 4},
                }
                summary["journal_correlation"] = {
                    "dispatch_coverage": 1,
                    "finish_coverage": 1,
                    "duplicates": 0,
                    "rank_mismatches": 0,
                }
            save_progress(tmp_path / (stem + ".json"), summary)
            save_progress(
                tmp_path / (stem + ".warm.json"),
                {
                    "passed": True,
                    "require_cold": True,
                    "workload_sha256": str(seed),
                    "families": [{"family_order": 0, "rank": 0, "tokens": 4, "cached_tokens": 0}],
                },
            )
            manifest["trials"].append(
                {
                    "arm": arm,
                    "summary": stem + ".json",
                    "warmup": stem + ".warm.json",
                    "backend_epoch": stem,
                    "reset_method": "backend_restart",
                    "conditions_sha256": fingerprint,
                }
            )
    return manifest


def test_pair_comparison_bootstraps_seeds_and_does_not_pool_requests(tmp_path):
    module = importlib.import_module("compare_trials")
    manifest = trial_fixture(tmp_path)
    result = module.compare(manifest, tmp_path)
    metric = result["rates"]["2"]["metrics"]["ttft_p99_ms"]
    assert metric["pairs"] == 5 and metric["mean_change_pct"] == pytest.approx(-20)
    assert metric["seed_bootstrap_95pct_ci"] == pytest.approx([-20, -20])
    short = copy.deepcopy(manifest)
    short["trials"] = short["trials"][:4]
    assert (
        module.compare(short, tmp_path)["rates"]["2"]["metrics"]["ttft_p99_ms"]["seed_bootstrap_95pct_ci"]
        is None
    )


@pytest.mark.parametrize("fault", ["epoch", "conditions", "warmup", "workload", "slo", "missing_arm"])
def test_pair_comparison_rejects_confounded_trials(tmp_path, fault):
    module = importlib.import_module("compare_trials")
    manifest = trial_fixture(tmp_path)
    if fault == "epoch":
        manifest["trials"][1]["backend_epoch"] = manifest["trials"][0]["backend_epoch"]
    elif fault == "conditions":
        manifest["trials"][1]["conditions_sha256"] = "different"
    elif fault == "missing_arm":
        manifest["trials"].pop()
    else:
        path = tmp_path / ("A3_0.warm.json" if fault == "warmup" else "A3_0.json")
        data = json.loads(path.read_text())
        if fault == "warmup":
            data["families"][0]["cached_tokens"] = 1
        elif fault == "workload":
            data["workload_sha256"] = "different"
        else:
            data["slo"]["ttft_ms"] = 999
        save_progress(path, data)
    with pytest.raises(ValueError):
        module.compare(manifest, tmp_path)
