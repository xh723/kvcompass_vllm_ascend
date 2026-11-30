"""Real DP2/DP4 EngineCore-local singleton view must not be confused with API/global topology."""

import asyncio
import copy
import time
from collections import Counter
from types import SimpleNamespace as NS

import pytest
from conftest import store
from test_engine_state import DirectClient, layout
from test_inprocess import batch, request, source_type

from kvcompass_ascend.engine_state import (
    EngineRegistry,
    EngineStateServer,
    contract_digest,
    layout_contract,
    validate_contract,
)
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber, StateClient
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import ExactIndex
from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.layout import resolve_dp_rank, resolve_global_dp_size
from kvcompass_ascend.vllm_plugin import install


@pytest.mark.asyncio
@pytest.mark.parametrize("workers,tp", [(2, 4), (4, 2)])
@pytest.mark.parametrize("launcher_hint", [True, False])
async def test_singleton_engine_views_restore_all_global_ranks_and_route_once(
    cfg, tmp_path, workers, tp, launcher_hint
):
    cfg.workers, cfg.beta_ms_per_token, cfg.network_ms = workers, [1.0] * workers, [0.0] * workers
    cfg.engine_state_enabled = True
    cfg.validate()
    state = InProcessRuntime(
        cfg, tmp_path / "journal", tmp_path / "status", {}, mode="active", budget_ms=1000
    )
    state.policy.running, state.policy.waiting = [0.0] * workers, [0.0] * workers
    state.policy.metrics_error, state.policy.metrics_at = None, time.monotonic()
    cls = source_type()
    install(cls, lambda *args: state)
    client = cls()
    client.engine_ranks_managed = list(range(workers))
    client.core_engines = [bytes([rank, 0]) for rank in range(workers)]
    client.lb_engines, client.engine_inflight = [[0, 0, 0] for _ in range(workers)], Counter()
    state.attach_client(client)
    for rank in range(workers):
        local_config = NS(data_parallel_size=1, data_parallel_rank=0, tensor_parallel_size=tp)
        actual_rank, source = resolve_dp_rank(local_config, f"EngineCore_DP{rank}")
        assert actual_rank == rank and source == "process_name"
        record = dict(
            layout(rank, f"epoch-{rank}"),
            dp_size=1,
            tp_size=tp,
            global_dp_size=resolve_global_dp_size(str(workers) if launcher_hint else None)[0],
        )
        registry = EngineRegistry(record)
        assert registry.contract["workers"] == (workers if launcher_hint else None)
        if rank == workers - 1:
            registry.ingest([store(), store(group=1)])
        await EngineStateSubscriber(
            cfg, state.discovery, rank, client=DirectClient(registry), on_progress=state.engine_progress
        ).restore()
    snapshot = state.snapshot()
    assert snapshot["effective_active"] and snapshot["readiness"]["ready"]
    assert all(
        r["layout_verified"] and r["coverage"] == "complete" and r["fresh"]
        for r in snapshot["discovery"]["ranks"]
    )
    assert snapshot["counters"].get("dispatches", 0) == 0
    req = request("dp-views")
    chosen = client.get_core_engine_for_request(req)
    assert chosen == client.core_engines[-1] and req.data_parallel_rank is None
    await client.process_engine_outputs(client, batch(req.request_id, workers - 1))
    assert state.counters["dispatches"] == state.counters["finished"] == 1
    assert not state.pending and not state.phases.entries and sum(client.engine_inflight.values()) == 0


def test_legacy_local_size_is_never_promoted_to_global_and_explicit_conflicts_still_rejected(cfg):
    record = dict(layout(), dp_size=1)
    contract = layout_contract(record)
    assert contract["workers"] is None
    validate_contract(contract, cfg)
    for workers in (1, 3, 4, True, "2", 2.0):
        altered = copy.deepcopy(contract)
        altered["workers"] = workers
        with pytest.raises(ValueError, match="topology"):
            validate_contract(altered, cfg)
    record["global_dp_size"] = 2
    correct = layout_contract(record)
    validate_contract(correct, cfg)
    record["dp_size"] = 7  # Process-scoped metadata is deliberately absent from the shared contract digest.
    assert contract_digest(layout_contract(record)) == contract_digest(correct)


def test_api_native_rank_set_stays_authoritative_when_global_engine_count_is_unknown(cfg, tmp_path):
    state = InProcessRuntime(cfg, tmp_path / "journal", tmp_path / "status", {}, mode="active")
    for ranks, engines in (([0], [b"0"]), ([0, 2], [b"0", b"2"]), ([0, 1, 2], [b"0", b"1", b"2"])):
        with pytest.raises(ValueError, match="fixed internal DP ranks"):
            state.attach_client(
                NS(client_count=1, client_index=0, engine_ranks_managed=ranks, core_engines=engines)
            )


@pytest.mark.parametrize("value", ["0", "17", "2.0", "-2", "", " 2", True])
def test_global_launcher_count_is_strict(value):
    with pytest.raises(ValueError):
        resolve_global_dp_size(value)


@pytest.mark.parametrize("workers,tp", [(2, 4), (4, 2)])
def test_real_stateclient_restores_every_singleton_process_over_tcp(
    cfg, unused_tcp_port_factory, workers, tp
):
    loop = asyncio.SelectorEventLoop()
    try:
        loop.run_until_complete(wire_restore(cfg, unused_tcp_port_factory, workers, tp))
    finally:
        loop.close()


async def wire_restore(cfg, port_factory, workers, tp):
    cfg.workers, cfg.beta_ms_per_token, cfg.network_ms = workers, [1.0] * workers, [0.0] * workers
    cfg.engine_state_enabled = True
    discovery = Discovery(cfg, ExactIndex(workers), require_layout=True)
    servers, clients = [], []
    try:
        for rank in range(workers):
            record = dict(layout(rank, f"wire-{rank}"), dp_size=1, global_dp_size=workers, tp_size=tp)
            registry = EngineRegistry(record)
            registry.ingest([store(), store(group=1)])
            port = port_factory()
            server = EngineStateServer(registry, port)
            server.start()
            servers.append(server)
            dial = copy.deepcopy(cfg)
            dial.engine_state_base_port = port - rank
            client = StateClient(dial, rank)
            clients.append(client)
            hello = await client.call(dict(op="hello"))
            assert hello["contract"]["workers"] == workers and hello["contract"]["tensor_parallel_size"] == tp
            await EngineStateSubscriber(cfg, discovery, rank, client=client).restore()
        assert all(discovery.fresh(rank) for rank in range(workers))
        assert all(r["coverage"] == "complete" and r["prefixes"] == 2 for r in discovery.snapshot()["ranks"])
    finally:
        for client in clients:
            client.close()
        for server in servers:
            server.close()
