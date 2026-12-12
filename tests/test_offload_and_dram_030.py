"""Verify vLLM Ascend 0.30 external offload and standalone DRAM routing contracts."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import msgspec
import pytest

from kvcompass_ascend.active import PhaseReservations
from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_observer import install_engine_state, validate_offload_connector
from kvcompass_ascend.engine_state import (
    DRAM_CONNECTOR_NAME,
    DRAM_CONNECTOR_REVISION,
    EngineRegistry,
    layout_contract,
)
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import DRAM, HBM, ExactIndex
from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.policy import Decision, RouterPolicy
from kvcompass_ascend.readiness import assess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import configure_from_log  # noqa: E402


class BlockStored(msgspec.Struct, tag=True):
    block_hashes: list[bytes]
    parent_block_hash: bytes | None
    token_ids: list[int]
    block_size: int
    lora_id: int | None = None
    medium: str = "GPU"
    lora_name: str | None = None
    extra_keys: list | None = None
    group_idx: int = 0


class AllBlocksCleared(msgspec.Struct, tag=True):
    pass


def _sample_layout(rank=0, *, offload=False, dram=False):
    layout = {
        "vllm_version": "0.30.0+empty",
        "engine_epoch": f"epoch-{rank}",
        "rank": rank,
        "rank_source": "parallel_config.data_parallel_index",
        "process_name": f"EngineCore_DP{rank}",
        "pid": 1000 + rank,
        "dp_size": 1,
        "global_dp_size": 2,
        "tp_size": 4,
        "model_identity": {"model": "/m", "dtype": "bfloat16", "quantization": None, "config_sha256": "abc"},
        "runtime_limits": {"max_num_seqs": 128, "max_num_batched_tokens": 4096, "max_model_len": 32768},
        "groups": [
            {
                "group_idx": 0,
                "kind": "full_attention",
                "block_size": 4,
                "layers": 8,
                "page_size_bytes": 1024,
                "dtype": "bfloat16",
                "state_dtypes": [],
                "state_content_size_bytes": None,
                "prefill_checkpoint_alignment": None,
                "num_prefill_checkpoint_blocks": None,
            }
        ],
        "mamba_cache_mode": "none",
        "enable_prefix_caching": True,
        "sparse_event_adapter": True,
        "cache_geometry": {"hash_block_size": 4, "scheduler_block_size": 4, "hit_alignment_tokens": 4},
        "checkpoint_retention": {
            "mode": "observe",
            "contract_revision": 1,
            "configured_interval": None,
            "resolved_interval": None,
            "effective_after": None,
        },
        "cache_replacement": {"policy": "native", "enabled": False, "protected_fraction": None},
        "capacity": {"num_blocks": 100},
        "engine_state_enabled": True,
    }
    if offload:
        layout["engine_state_offload"] = True
    if dram:
        layout["engine_state_dram"] = True
        layout["dram_connector"] = {
            "name": DRAM_CONNECTOR_NAME,
            "revision": DRAM_CONNECTOR_REVISION,
            "cpu_blocks": 50,
        }
    return layout


def _make_ascend_store_scheduler(*, load_async=True, use_layerwise=False, backend="memcache"):
    class AscendStoreConnector:
        __module__ = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector"

        def __init__(self):
            self.backend_name = backend
            self.use_layerwise = use_layerwise
            self.connector_scheduler = NS(load_async=load_async)

    class FakePool:
        enable_kv_cache_events = True

        def __init__(self):
            self.kv_event_queue = []

        def reset_prefix_cache(self):
            return True

    pool = FakePool()

    def allocate_slots(request, num_new_tokens, num_external_computed_tokens=0, delay_cache_blocks=False):
        return True

    def cache_blocks(request, num_computed_tokens):
        return None

    manager = NS(
        block_pool=pool,
        coordinator=NS(single_type_managers=[]),
        allocate_slots=allocate_slots,
        cache_blocks=cache_blocks,
        take_events=lambda: [],
    )
    return NS(
        vllm_config=NS(
            kv_transfer_config=NS(kv_connector="AscendStoreConnector", kv_role="kv_both"),
        ),
        connector=AscendStoreConnector(),
        kv_cache_manager=manager,
        finished_recving_kv_req_ids=set(),
        schedule=lambda: None,
        update_from_output=lambda sched_out, model_out: None,
        shutdown=lambda: None,
    )


def test_offload_connector_validation_and_deferred_admission_guards():
    layout = _sample_layout(offload=True)
    scheduler = _make_ascend_store_scheduler(load_async=True)
    validate_offload_connector(scheduler, layout)

    for kwargs in ({"load_async": False}, {"load_async": "false"}, {"use_layerwise": True}, {"backend": "mooncake"}):
        with pytest.raises(ValueError, match="offload EngineState requires"):
            validate_offload_connector(_make_ascend_store_scheduler(**kwargs), layout)

    registry = install_engine_state(scheduler, layout, start_server=False)
    assert registry.error is None
    assert registry.progress["available"] is False

    # Deferred admission passes when delay_cache_blocks=True and receive finished before cache_blocks.
    req = NS(request_id="r1", status=NS(name="WAITING_FOR_REMOTE_KVS"))
    scheduler.kv_cache_manager.allocate_slots(req, 0, num_external_computed_tokens=4, delay_cache_blocks=True)
    scheduler.finished_recving_kv_req_ids.add("r1")
    scheduler.kv_cache_manager.cache_blocks(req, 4)
    assert registry.error is None

    # Bypassing delay_cache_blocks fails closed.
    scheduler.kv_cache_manager.allocate_slots(req, 0, num_external_computed_tokens=4, delay_cache_blocks=False)
    assert "deferred cache admission" in registry.error


def test_offload_invalid_blocks_fails_engine_registry():
    layout = _sample_layout(offload=True)
    scheduler = _make_ascend_store_scheduler(load_async=True)
    registry = install_engine_state(scheduler, layout, start_server=False)
    scheduler.update_from_output(None, NS(kv_connector_output=NS(invalid_block_ids={7})))
    assert "invalid blocks" in registry.error


def test_events_filter_external_connector_without_group_idx():
    cfg = Config(workers=2, group_modes={0: "full"}, cuts=[4], affinity_enabled=True, beta_ms_per_token=[0.1, 0.1], network_ms=[0.0, 0.0])
    discovery = Discovery(cfg, ExactIndex(2))
    discovery.apply(0, {"type": "BlockStored", "medium": "REMOTE_POOL", "block_hashes": [b"x"]})
    discovery.apply(0, {"type": "BlockStored", "medium": "GPU", "locality": "REMOTE", "block_hashes": [b"y"]})
    assert discovery.counters["unsupported_medium"] == 2
    assert not discovery.ranks[0].unknown_groups


def test_dram_registry_per_medium_clear_and_snapshot_restore():
    layout = _sample_layout(dram=True)
    registry = EngineRegistry(layout)
    registry.ingest(
        [
            {
                "type": "BlockStored",
                "medium": "GPU",
                "group_idx": 0,
                "block_hashes": [b"h1"],
                "parent_block_hash": None,
                "token_ids": [1, 2, 3, 4],
                "block_size": 4,
            },
            {
                "type": "BlockStored",
                "medium": "CPU",
                "group_idx": 0,
                "block_hashes": [b"h1"],
                "parent_block_hash": None,
                "token_ids": [1, 2, 3, 4],
                "block_size": 4,
            },
        ]
    )
    assert registry.nodes[(0, "b:6831")]["media"] == ["CPU", "GPU"]
    registry.ingest([{"type": "AllBlocksCleared", "medium": "GPU"}])
    assert registry.nodes[(0, "b:6831")]["media"] == ["CPU"]

    # Verify full snapshot restore into Discovery publishes DRAM tier.
    cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4],
        affinity_enabled=True,
        cpu_enabled=True,
        gamma_ms_per_token=0.002,
        engine_state_enabled=True,
        engine_contract=layout_contract(layout),
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)

    class FakeClient:
        async def call(self, body):
            return registry.request(body)

    sub = EngineStateSubscriber(cfg, discovery, 0, client=FakeClient())
    import asyncio

    asyncio.run(sub.restore())
    assert discovery.fresh(0)
    policy = RouterPolicy(cfg, discovery)
    matches, tiers = policy.lookup([1, 2, 3, 4, 5])
    assert matches == [4, 0]
    assert tiers == [DRAM, 0]


def test_dram_reservation_and_belief_and_readiness(tmp_path):
    layout = _sample_layout(dram=True)
    cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4],
        affinity_enabled=True,
        cpu_enabled=True,
        gamma_ms_per_token=0.01,
        engine_state_enabled=True,
        engine_contract=layout_contract(layout),
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    policy = RouterPolicy(cfg, Discovery(cfg, ExactIndex(2), require_layout=True))
    decision = Decision(0, [100, 0], [DRAM, 0], [0.0, 0.0], [1.0, 10.0], 0.0, "kvcompass", [1.0, 1.0])
    policy.reserve("req-1", decision, prompt_len=200, output_len=1)
    # residual = 100 * 0.1 = 10.0, running = 1.0, DRAM reload = 100 * 0.01 = 1.0 -> total 12.0
    assert policy.reservations["req-1"] == (0, pytest.approx(12.0))

    phases = PhaseReservations(policy)
    entry = phases.reserve("req-2", 0, 200, decision, output_tokens=1)
    assert entry["prefill_work_ms"] == pytest.approx(11.0)

    runtime = InProcessRuntime(
        cfg,
        tmp_path / "journal.jsonl",
        tmp_path / "status.json",
        {"class": "DPLBAsyncMPClient"},
        mode="active",
    )
    snap = runtime.snapshot()
    assert snap["engine_state_dram"] is True
    assert snap["engine_state_offload"] is False
    snap["readiness"]["ready"] = True
    snap["effective_active"] = True
    snap["updated_at"] = time.time()
    result = assess(snap, expected_mode="active", expected_config=cfg)
    assert result["checks"]["dram_scope"] is True
    assert result["checks"]["offload_scope"] is True


def test_configure_from_log_binds_dram_and_offload():
    base = Config(workers=2, beta_ms_per_token=[0.1, 0.1], network_ms=[0.0, 0.0])
    dram_log = "\n".join(
        f"EngineCore_DP{r} KVCOMPASS_LAYOUT {json.dumps(_sample_layout(r, dram=True))}" for r in range(2)
    )
    dram_base = Config(workers=2, beta_ms_per_token=[0.1, 0.1], network_ms=[0.0, 0.0], gamma_ms_per_token=0.002)
    dram_cfg = configure_from_log.generate_config(dram_base, dram_log)
    assert dram_cfg.engine_state_dram is True
    assert dram_cfg.engine_contract["dram_connector"]["revision"] == DRAM_CONNECTOR_REVISION

    offload_log = "\n".join(
        f"EngineCore_DP{r} KVCOMPASS_LAYOUT {json.dumps(_sample_layout(r, offload=True))}" for r in range(2)
    )
    offload_cfg = configure_from_log.generate_config(base, offload_log)
    assert offload_cfg.engine_state_offload is True
    assert offload_cfg.cpu_enabled is False


def test_dram_belief_counts_local_dram_drift_without_relaxing_offload(tmp_path):
    from kvcompass_ascend.inprocess import InProcessRuntime

    def make_batch(req_id, rank, *, cached, local, external):
        stats = NS(
            num_cached_tokens=cached,
            num_local_cached_tokens=local,
            num_external_cached_tokens=external,
        )
        return NS(
            engine_index=rank,
            outputs=[NS(request_id=req_id, new_token_ids=[1], finish_reason=1, prefill_stats=stats)],
            finished_requests={req_id},
        )

    class Eng:
        def __init__(self, index):
            self.index = index

    def make_client(rank=0):
        eng0, eng1 = Eng(rank), Eng(1)
        return NS(
            client_count=1,
            client_index=0,
            engine_ranks_managed=[0, 1],
            core_engines=[eng0, eng1],
            engine_inflight={eng0: 0, eng1: 0},
            reqs_in_flight={},
        )

    # 1. Standalone DRAM: predicted HBM, demoted to local DRAM before execution -> local reuse preserved.
    dram_layout = _sample_layout(dram=True)
    dram_cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4],
        affinity_enabled=True,
        cpu_enabled=True,
        gamma_ms_per_token=0.002,
        engine_state_enabled=True,
        engine_contract=layout_contract(dram_layout),
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    dram_rt = InProcessRuntime(dram_cfg, tmp_path / "d.jsonl", tmp_path / "d.json", {}, mode="shadow")
    dram_rt.policy.lookup = lambda tokens: ([4, 0], [HBM, 0])
    dram_rt.policy.metrics_at = time.monotonic()
    dram_rt.policy.metrics_error = None
    dram_rt.discovery.heartbeat(0)
    dram_rt.discovery.heartbeat(1)
    client = make_client()
    req = NS(request_id="r-drift", prompt_token_ids=[1, 2, 3, 4, 5], data_parallel_rank=None, sampling_params=NS(max_tokens=1))
    rec = dram_rt.before_select(client, req)
    dram_rt.dispatched(client, req, client.core_engines[0], rec, 0.0)
    dram_rt.outputs(client, make_batch("r-drift", 0, cached=4, local=0, external=4))
    assert dram_rt.policy.belief[0] == pytest.approx(1.0)
    assert dram_rt.counters["dram_tier_drift"] == 1

    # True miss in standalone DRAM still reduces belief normally.
    req2 = NS(request_id="r-miss", prompt_token_ids=[1, 2, 3, 4, 5], data_parallel_rank=None, sampling_params=NS(max_tokens=1))
    rec2 = dram_rt.before_select(client, req2)
    dram_rt.dispatched(client, req2, client.core_engines[0], rec2, 0.0)
    dram_rt.outputs(client, make_batch("r-miss", 0, cached=0, local=0, external=0))
    assert dram_rt.policy.belief[0] == pytest.approx(0.8)
    assert dram_rt.counters["dram_tier_drift"] == 1

    # 2. 3-tier external offload: external hit does NOT count as rank-local HBM residency.
    offload_layout = _sample_layout(offload=True)
    offload_cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4],
        affinity_enabled=True,
        engine_state_enabled=True,
        engine_state_offload=True,
        engine_contract=layout_contract(offload_layout),
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    off_rt = InProcessRuntime(offload_cfg, tmp_path / "o.jsonl", tmp_path / "o.json", {}, mode="shadow")
    off_rt.policy.lookup = lambda tokens: ([4, 0], [HBM, 0])
    off_rt.policy.metrics_at = time.monotonic()
    off_rt.policy.metrics_error = None
    off_rt.discovery.heartbeat(0)
    off_rt.discovery.heartbeat(1)
    req3 = NS(request_id="r-off", prompt_token_ids=[1, 2, 3, 4, 5], data_parallel_rank=None, sampling_params=NS(max_tokens=1))
    rec3 = off_rt.before_select(client, req3)
    off_rt.dispatched(client, req3, client.core_engines[0], rec3, 0.0)
    off_rt.outputs(client, make_batch("r-off", 0, cached=4, local=0, external=4))
    assert off_rt.policy.belief[0] == pytest.approx(0.8)
    assert off_rt.counters["dram_tier_drift"] == 0


def test_discovery_tier_scoped_all_blocks_cleared_preserves_other_tier():
    layout = _sample_layout(dram=True)
    cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4],
        affinity_enabled=True,
        cpu_enabled=True,
        gamma_ms_per_token=0.002,
        engine_state_enabled=True,
        engine_contract=layout_contract(layout),
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    discovery.ranks[0].layout_verified = True
    discovery.ranks[0].coverage = "complete"
    discovery.heartbeat(0)
    for medium in ("GPU", "CPU"):
        discovery.apply(
            0,
            {
                "type": "BlockStored",
                "medium": medium,
                "group_idx": 0,
                "block_hashes": [b"h1"],
                "parent_block_hash": None,
                "token_ids": [1, 2, 3, 4],
                "block_size": 4,
            },
        )
    policy = RouterPolicy(cfg, discovery)
    assert policy.lookup([1, 2, 3, 4, 5]) == ([4, 0], [HBM, 0])

    # Clearing GPU only demotes to DRAM without losing layout verification.
    discovery.apply(0, {"type": "AllBlocksCleared", "medium": "GPU"})
    assert discovery.ranks[0].layout_verified is True
    assert discovery.fresh(0)
    assert policy.lookup([1, 2, 3, 4, 5]) == ([4, 0], [DRAM, 0])

    # Clearing CPU then empties the prefix cleanly.
    discovery.apply(0, {"type": "AllBlocksCleared", "medium": "CPU"})
    assert discovery.ranks[0].layout_verified is True
    assert policy.lookup([1, 2, 3, 4, 5]) == ([0, 0], [0, 0])


def test_engine_progress_and_load_model_work_for_both_dram_and_offload():
    from kvcompass_ascend.engine_load import build_features, validate_engine_model
    from kvcompass_ascend.engine_state import contract_digest

    # 1. Offload scheduler with real requests/running publishes WAITING_FOR_REMOTE_KVS progress.
    offload_layout = _sample_layout(offload=True)
    scheduler = _make_ascend_store_scheduler(load_async=True)
    waiting_req = NS(
        request_id="r-wait",
        num_prompt_tokens=100,
        num_computed_tokens=60,
        num_in_flight_tokens=0,
        num_preemptions=0,
        status=NS(name="WAITING_FOR_REMOTE_KVS"),
        prefill_stats=NS(num_local_cached_tokens=40, num_external_cached_tokens=20),
    )
    scheduler.requests = {"r-wait": waiting_req}
    scheduler.running = []
    registry = install_engine_state(scheduler, offload_layout, start_server=False)
    assert registry.error is None
    assert registry.progress["available"] is True
    assert registry.progress["requests"][0]["waiting_remote_kv"] is True
    assert registry.progress["requests"][0]["local_kv_tokens"] == 40
    assert registry.progress["requests"][0]["remote_kv_tokens"] == 20
    assert registry.progress["requests"][0]["remaining_prefill_tokens"] == 40

    # 2. Config + build_features + RouterPolicy active engine load for standalone DRAM.
    dram_layout = _sample_layout(dram=True)
    dram_contract = layout_contract(dram_layout)
    dram_digest = contract_digest(dram_contract)
    dram_model = dict(
        schema="engine-load-v1",
        reload_accounting="external-delta-v1",
        namespace="qwen3.5-9b:weights-v1:tp2:default-kv:text",
        served_model="qwen3.8",
        workers=2,
        beta_ms_per_token=[0.1, 0.1],
        gamma_ms_per_token=0.01,
        engine_contract_sha256=dram_digest,
        service_ms=[1.0, 1.0],
        prefill_scale=[1.0, 1.0],
        decode_ms_per_request=[2.0, 2.0],
        max_prefill_work_ms=[500.0, 500.0],
        max_decode_count=[16, 16],
        min_prompt_tokens=4,
        max_prompt_tokens=1024,
        output_tokens=512,
        max_total_inflight=32,
        accepted=True,
    )
    dram_cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4],
        affinity_enabled=True,
        cpu_enabled=True,
        gamma_ms_per_token=0.01,
        engine_state_enabled=True,
        engine_contract=dram_contract,
        hbm_load_mode="active",
        hbm_load_model=dram_model,
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    dram_cfg.validate()
    validate_engine_model(dram_cfg)
    dram_cfg.hbm_load_model = {k: v for k, v in dram_model.items() if k != "reload_accounting"}
    with pytest.raises(ValueError, match="reload accounting"):
        validate_engine_model(dram_cfg)
    dram_cfg.hbm_load_model = dram_model

    now = time.monotonic()
    snaps = [
        dict(
            available=True,
            engine_epoch="epoch-0",
            layout_sha256=dram_digest,
            revision=1,
            observed_monotonic=now,
            received_monotonic=now,
            requests=[
                dict(
                    request_id="r-wait",
                    prompt_tokens=100,
                    computed_tokens=60,
                    remaining_prefill_tokens=40,
                    running=False,
                    waiting_remote_kv=True,
                    local_kv_tokens=0,
                    remote_kv_tokens=60,
                )
            ],
            retired_request_ids=[],
        ),
        dict(
            available=True,
            engine_epoch="epoch-1",
            layout_sha256=dram_digest,
            revision=1,
            observed_monotonic=now,
            received_monotonic=now,
            requests=[],
            retired_request_ids=[],
        ),
    ]
    features = build_features(dram_cfg, snaps, {}, [1, 0], epochs=["epoch-0", "epoch-1"], now=now)
    assert features["available"] is True
    # 40 remaining prefill * 0.1 + 60 DRAM reload * 0.01 = 4.6 ms
    assert features["per_rank"][0]["prefill_work_ms"] == pytest.approx(4.6)
    assert features["per_rank"][0]["waiting_remote_kv_requests"] == 1

    # Mismatched gamma_ms_per_token is rejected by validate_engine_model.
    dram_cfg.gamma_ms_per_token = 0.02
    with pytest.raises(ValueError, match="gamma_ms_per_token"):
        validate_engine_model(dram_cfg)

    # 3. 3-tier offload also supports hbm_load_mode="active" and does NOT add DRAM gamma work.
    offload_contract = layout_contract(offload_layout)
    offload_digest = contract_digest(offload_contract)
    offload_model = {k: v for k, v in dram_model.items() if k != "gamma_ms_per_token"}
    offload_model["engine_contract_sha256"] = offload_digest
    offload_cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4],
        affinity_enabled=True,
        engine_state_enabled=True,
        engine_state_offload=True,
        engine_contract=offload_contract,
        hbm_load_mode="active",
        hbm_load_model=offload_model,
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    offload_cfg.validate()
    off_snaps = [dict(s, layout_sha256=offload_digest) for s in snaps]
    off_features = build_features(offload_cfg, off_snaps, {}, [1, 0], epochs=["epoch-0", "epoch-1"], now=now)
    assert off_features["available"] is True
    assert off_features["per_rank"][0]["prefill_work_ms"] == pytest.approx(4.0)
    assert off_features["per_rank"][0]["waiting_remote_kv_requests"] == 1


def test_configure_hbm_variants_supports_dram_and_offload_and_tuning():
    import configure_hbm

    dram_layouts = {r: _sample_layout(r, dram=True) for r in range(2)}
    dram_base = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4],
        affinity_enabled=True,
        cpu_enabled=True,
        gamma_ms_per_token=0.002,
        engine_state_enabled=True,
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    dram_variants = configure_hbm.variants(
        dram_base,
        dram_layouts,
        native_build_dir=".build/server",
        engine_state_period_s=0.025,
        index_capacity=262144,
        max_nodes_per_rank=524288,
    )
    assert dram_variants["exact"].engine_state_dram is True
    assert dram_variants["observe"].hbm_load_mode == "observe"
    assert dram_variants["observe"].engine_state_dram is True
    assert dram_variants["native_filtered"].index_backend == "native"
    assert dram_variants["native_filtered"].native_filter_bits == 16
    assert all(
        v.engine_state_period_s == 0.025
        and v.index_capacity == 262144
        and v.max_nodes_per_rank == 524288
        for v in dram_variants.values()
    )

    offload_layouts = {r: _sample_layout(r, offload=True) for r in range(2)}
    offload_base = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4],
        affinity_enabled=True,
        engine_state_enabled=True,
        engine_state_offload=True,
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    offload_variants = configure_hbm.variants(offload_base, offload_layouts, engine_state_period_s=0.025)
    assert offload_variants["observe"].engine_state_offload is True
    assert offload_variants["observe"].hbm_load_mode == "observe"
    assert offload_variants["native_raw"].index_backend == "native"


def test_native_index_tracks_hbm_and_dram_tier_transitions_across_rebuild():
    from collections import Counter

    from kvcompass_ascend.index import NONE, NativeIndex
    from kvcompass_ascend.membership import MembershipFilter

    index = NativeIndex.__new__(NativeIndex)
    index.workers, index.healthy, index.error = 2, True, None
    index.membership = MembershipFilter(1024, 16)
    index.membership_dirty, index.counters = 0, Counter()
    index.set_total_ms = index.set_max_ms = index.rebuild_total_ms = index.rebuild_max_ms = 0
    live = {}

    def apply_slot_change(key, rank, tier):
        packed = (live.get(key, 0) & ~(3 << (2 * rank))) | (tier << (2 * rank))
        if packed:
            live[key] = packed
        else:
            live.pop(key, None)
        return NS(delta=NS(kind="update"), triggered_rebuild=False)

    index.cp = NS(
        _live_state=live,
        apply_slot_change=apply_slot_change,
        begin_rebuild=lambda: None,
        merge_fallback_and_snapshot=lambda capacity: NS(kind="snapshot", snapshot=b"dp"),
    )
    index.dp = NS(apply_delta=lambda delta: True, lookup_packed=lambda key: live.get(key, 0))

    # Rank 0: HBM -> DRAM -> NONE; Rank 1: DRAM -> HBM across rebuilds.
    index.set(101, 0, HBM)
    index.set(101, 1, DRAM)
    assert index.lookup(101) == (HBM | (DRAM << 2))
    index.set(101, 0, DRAM)
    index.rebuild()
    assert index.lookup(101) == (DRAM | (DRAM << 2))
    index.set(101, 0, NONE)
    index.set(101, 1, HBM)
    assert index.lookup(101) == (HBM << 2)
    index.set(101, 1, NONE)
    index.rebuild()
    assert index.lookup(101) == 0


def test_engine_fit_accounts_for_dram_reload_latency_and_persists_gamma(tmp_path):
    from kvcompass_ascend.engine_fit import fit, read_trial
    from kvcompass_ascend.engine_state import contract_digest

    dram_layout = _sample_layout(dram=True)
    dram_contract = layout_contract(dram_layout)
    digest = contract_digest(dram_contract)
    cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4],
        affinity_enabled=True,
        cpu_enabled=True,
        gamma_ms_per_token=0.01,
        engine_state_enabled=True,
        engine_contract=dram_contract,
        hbm_load_mode="observe",
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    cfg.validate()

    def write_trial(name, started_at, pid):
        jpath = tmp_path / f"{name}.jsonl"
        spath = tmp_path / f"{name}.status.json"
        rows = [
            {"type": "start", "pid": pid, "time": started_at, "config_sha256": cfg.fingerprint()}
        ]
        count = 0
        for rank in range(2):
            for idx in range(24):
                rid = f"{name}-{rank}-{idx}"
                work = [float(10 * (idx % 6)), float(10 * ((idx + 2) % 6))]
                decode = [idx % 3, (idx + 1) % 3]
                external = 100 if idx % 2 == 0 else 0
                cached = 100 if idx % 2 == 0 else 50
                prompt = 200
                # Exact synthetic latency: service=5 + 0.5*work + 2*decode + beta*(200-cached) + gamma*external
                y_ms = 5.0 + 0.5 * work[rank] + 2.0 * decode[rank] + 0.1 * (prompt - cached) + 0.01 * external
                t0 = 1_000_000_000 + count * 1_000_000_000
                t1 = t0 + int(y_ms * 1_000_000)
                t2 = t1 + 10_000_000
                features = {
                    "available": True,
                    "reload_accounting": "external-delta-v1",
                    "total_inflight": 4,
                    "per_rank": [
                        {
                            "prefill_work_ms": work[r],
                            "decode_count": decode[r],
                            "unknown_inflight": 0,
                            "prompt_lengths": [prompt],
                            "layout_sha256": digest,
                        }
                        for r in range(2)
                    ],
                }
                rows.extend(
                    [
                        {
                            "type": "dispatch",
                            "pid": pid,
                            "request_id": rid,
                            "dispatch_rank": rank,
                            "prompt_tokens": prompt,
                            "requested_output_tokens": 512,
                            "monotonic_ns": t0,
                            "engine_load_features": features,
                        },
                        {"type": "first_token", "pid": pid, "request_id": rid, "engine_index": rank, "monotonic_ns": t1},
                        {
                            "type": "finish",
                            "pid": pid,
                            "request_id": rid,
                            "engine_index": rank,
                            "monotonic_ns": t2,
                            "generated_tokens": 512,
                            "actual_cached_tokens": cached,
                            "actual_local_cached_tokens": cached - external,
                            "actual_external_cached_tokens": external,
                            "abort_requested": False,
                            "engine_error": False,
                        },
                    ]
                )
                count += 1
        jpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        spath.write_text(
            json.dumps(
                {
                    "pid": pid,
                    "started_at": started_at,
                    "config_sha256": cfg.fingerprint(),
                    "hbm_load_mode": "observe",
                    "last_error": None,
                    "pending_tracking": 0,
                    "reservation_count": 0,
                    "journal_queued": 0,
                    "counters": {"dispatches": count, "finished": count},
                }
            ),
            encoding="utf-8",
        )
        return read_trial({"journal": jpath.name, "status": spath.name}, cfg, tmp_path)

    train = write_trial("train", 100.0, 1001)
    val = write_trial("val", 200.0, 1002)
    # Verify reload_ms = 0.01 * 100 = 1.0 ms was added into residual_ms (0.1*(200-100) + 1.0 = 11.0).
    assert train["samples"][0]["residual_ms"] == pytest.approx(11.0)
    model, summary = fit([train], [val], cfg, min_train=12, min_validation=12)
    assert summary["accepted"] is True
    assert model["gamma_ms_per_token"] == pytest.approx(0.01)
    assert model["service_ms"] == pytest.approx([5.0, 5.0], abs=1e-2)
    assert model["prefill_scale"] == pytest.approx([0.5, 0.5], abs=1e-2)
    assert model["decode_ms_per_request"] == pytest.approx([2.0, 2.0], abs=1e-2)
    val["samples"][0]["features"].pop("reload_accounting")
    with pytest.raises(ValueError, match="reload accounting"):
        fit([train], [val], cfg)
