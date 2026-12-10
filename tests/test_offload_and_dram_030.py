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
