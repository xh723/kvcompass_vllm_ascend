"""Unit tests for Step 1 (--admission) and Step 2 (priority observer + in-flight prefix coalescing)."""

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from test_active import active, dispatch_rows
from test_inprocess import batch, request

from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_state import EngineRegistry, layout_contract
from kvcompass_ascend.index import DRAM, HBM, NONE, SSD
from kvcompass_ascend.inflight_coalesce import (
    InFlightPrefixCoalescer,
    prefix_checkpoints,
    resolve_coalesce_block_size,
)
from kvcompass_ascend.offload_tier_observer import (
    DEFAULT_MEMCACHE_SSD_MEDIA_TYPE,
    OffloadTierObserver,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import configure_from_log  # noqa: E402


class _KeyInfo:
    def __init__(self, size, types, gvas):
        self._size, self._types, self._gvas = size, tuple(types), tuple(gvas)

    def size(self):
        return self._size

    def type_list(self):
        return self._types

    def gva_list(self):
        return self._gvas


def _layout(rank=0):
    return {
        "vllm_version": "0.30.0+empty",
        "engine_epoch": f"epoch-{rank}",
        "rank": rank,
        "rank_source": "parallel_config.data_parallel_index",
        "process_name": f"EngineCore_DP{rank}",
        "pid": 4000 + rank,
        "dp_size": 1,
        "global_dp_size": 2,
        "tp_size": 2,
        "model_identity": {"model": "/m", "dtype": "bfloat16", "quantization": None, "config_sha256": "abc"},
        "runtime_limits": {"max_num_seqs": 128, "max_num_batched_tokens": 4096, "max_model_len": 131072},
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
        "engine_state_offload": True,
        "engine_state_offload_tiers": True,
        "engine_state_ssd": True,
    }


def test_configure_from_log_admission_modes_on_3tier_offload(tmp_path):
    base_path = tmp_path / "base.json"
    log_path = tmp_path / "layout.log"
    base_raw = Config(workers=2, beta_ms_per_token=[0.088, 0.082], network_ms=[0.0, 0.0])
    base_path.write_text(json.dumps(base_raw.to_dict()), encoding="utf-8")
    log_path.write_text(
        "\n".join(f"EngineCore_DP{r} KVCOMPASS_LAYOUT {json.dumps(_layout(r))}" for r in range(2)),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )

    for mode, attr in (
        ("native_pressure", "affinity_native_pressure_guard"),
        ("native_gain", "affinity_native_gain_guard"),
        ("off", None),
    ):
        out_path = tmp_path / f"bound_{mode}.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "configure_from_log.py"),
                "--config",
                str(base_path),
                "--log",
                str(log_path),
                "--output",
                str(out_path),
                "--gamma",
                "0.000855",
                "--gamma-ssd",
                "0.011463",
                "--ssd-fixed-overhead-ms",
                "7.6",
                "--pool-beta",
                "--admission",
                mode,
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        assert proc.returncode == 0, proc.stderr
        cfg = Config.load(out_path)
        assert cfg.engine_state_offload_tiers is True
        assert cfg.cpu_scope == "shared" and cfg.ssd_scope == "shared"
        assert cfg.beta_ms_per_token == [pytest.approx(0.085), pytest.approx(0.085)]
        if mode == "off":
            assert cfg.affinity_admission_enabled is False
            assert cfg.affinity_native_pressure_guard is False
            assert cfg.affinity_native_gain_guard is False
        else:
            assert cfg.affinity_admission_enabled is True
            assert cfg.affinity_max_inflight_skew is None
            assert getattr(cfg, attr) is True


def test_offload_tier_observer_priority_queue_preempts_gpu_resident_blocks():
    queried_batches: list[list[str]] = []
    dram_info = _KeyInfo(1024, (1,), (0x1000,))
    ssd_info = _KeyInfo(1024, (DEFAULT_MEMCACHE_SSD_MEDIA_TYPE,), (0,))
    store_state: dict[str, _KeyInfo] = {}

    pool_scheduler = NS(
        _generate_store_query_keys=lambda hashes, include_layers=False, kv_cache_group_id=0: [
            [f"k@{h.hex()}"] for h in hashes
        ]
    )

    def batch_get(keys, for_load=False):
        assert for_load is False
        queried_batches.append(list(keys))
        return [store_state.get(k) for k in keys]

    store_scheduler = NS(batch_get_key_info=batch_get)
    registry = EngineRegistry(_layout(0))
    observer = OffloadTierObserver(
        pool_scheduler, store_scheduler, registry, poll_interval_s=0.1, batch_size=2
    )

    # Insert 6 GPU blocks, confirm all of them in MemCache DRAM (3 polls of batch_size=2).
    hashes = [f"blk{i:02d}".encode() for i in range(6)]
    for h in hashes:
        store_state[f"k@{h.hex()}"] = dram_info
    observer.observe_gpu_events(
        [
            {
                "type": "BlockStored",
                "medium": "GPU",
                "group_idx": 0,
                "block_hashes": hashes,
                "parent_block_hash": None,
                "token_ids": list(range(24)),
                "block_size": 4,
            }
        ]
    )
    for _ in range(3):
        observer.poll_once()
    assert len(observer.priority_queue) == 0
    assert observer.priority_polls == 6

    # Evict blk05 from HBM and simultaneously demote blk05 to SSD in MemCache.
    # Even though blk05 is at the very back of tracked, priority queue MUST poll it immediately!
    queried_batches.clear()
    store_state[f"k@{hashes[5].hex()}"] = ssd_info
    observer.observe_gpu_events(
        [{"type": "BlockRemoved", "medium": "GPU", "group_idx": 0, "block_hashes": [hashes[5]]}]
    )
    events = observer.poll_once()
    assert f"k@{hashes[5].hex()}" in queried_batches[0]
    assert any(e["type"] == "BlockStored" and e["medium"] == "SSD" and e["block_hashes"] == [hashes[5]] for e in events)

    # Background polling prioritizes non-GPU (evicted) blk05 over GPU-resident blocks blk00..blk04.
    queried_batches.clear()
    store_state.pop(f"k@{hashes[5].hex()}")
    events2 = observer.poll_once()
    assert queried_batches[0][0] == f"k@{hashes[5].hex()}"
    assert any(e["type"] == "BlockRemoved" and e["medium"] == "SSD" and e["block_hashes"] == [hashes[5]] for e in events2)
    # After external eviction of an HBM-evicted block, it is cleaned from both tracked and priority_queue.
    assert (0, "b:" + hashes[5].hex()) not in observer.tracked
    assert (0, "b:" + hashes[5].hex()) not in observer.priority_queue


def test_inflight_prefix_coalescer_unit_bounds_and_grace_window():
    cfg = Config(
        workers=4,
        engine_contract=layout_contract(_layout(0)),
        beta_ms_per_token=[0.084] * 4,
        network_ms=[0.0] * 4,
    )
    assert resolve_coalesce_block_size(cfg) == 4
    assert resolve_coalesce_block_size(cfg, explicit_block=16) == 16

    tokens_a = list(range(1, 34))  # 33 tokens -> usable 32, min_depth 8 (block=4, min_blocks=2)
    tokens_b = list(range(1, 25)) + [999] * 9  # shares first 24 tokens
    tokens_c = [888] * 33
    cp_a = prefix_checkpoints(tokens_a, "ns", 4, min_blocks=2)
    cp_b = prefix_checkpoints(tokens_b, "ns", 4, min_blocks=2)
    cp_c = prefix_checkpoints(tokens_c, "ns", 4, min_blocks=2)
    assert cp_a[0][0] == 32 and cp_a[-1][0] == 8

    coalescer = InFlightPrefixCoalescer(4, 4, min_blocks=2, max_skew=1, ttl_s=30.0, completed_grace_s=2.0)
    coalescer.on_dispatch("req-1", 2, cp_a, now=100.0)

    # Native prefers rank 0 (inflight=[0,0,1,0]); skew=1 <= max_skew=1 -> coalesces onto rank 2!
    native = {"rank": 0, "scores": [0, 0, 1, 0], "waiting": [0, 0, 0, 0], "inflight": [0, 0, 1, 0], "kv_usage": [0.1] * 4}
    rec = coalescer.recommend(cp_b, native, now=100.1)
    assert rec["reason"] == "eligible" and rec["candidate_rank"] == 2 and rec["matched_depth"] == 24

    # Unrelated prompt does not coalesce.
    assert coalescer.recommend(cp_c, native, now=100.1)["reason"] == "no_inflight_peer"

    # Skew exceeded (rank 2 inflight=2 vs native 0 -> diff=2 > max_skew=1) -> rejects safely.
    busy = {**native, "inflight": [0, 0, 2, 0]}
    assert coalescer.recommend(cp_b, busy, now=100.1)["reason"] == "skew_or_pressure_rejected"

    # KV pressure on target rank (waiting>0 & kv_usage>0.7) -> rejects safely.
    pressured = {**native, "waiting": [0, 0, 1, 0], "kv_usage": [0.1, 0.1, 0.85, 0.1]}
    assert coalescer.recommend(cp_b, pressured, now=100.1)["reason"] == "kv_pressure_rejected"

    # Completion grace window keeps affinity alive briefly (1.0s < 2.0s), then expires (3.0s >= 2.0s).
    coalescer.on_finish("req-1", now=101.0)
    assert coalescer.recommend(cp_b, native, now=102.0)["reason"] == "eligible"
    assert coalescer.recommend(cp_b, native, now=103.5)["reason"] == "no_inflight_peer"

    # Abort/error removes immediately.
    coalescer.on_dispatch("req-2", 3, cp_a, now=104.0)
    coalescer.on_remove("req-2")
    assert coalescer.recommend(cp_b, native, now=104.1)["reason"] == "no_inflight_peer"


@pytest.mark.asyncio
async def test_inprocess_runtime_step1_admission_plus_step2_inflight_coalesce(cfg, tmp_path):
    # Configure 2-rank shared DRAM/SSD + tier-aware native_pressure admission + in-flight coalescing.
    cfg = copy.deepcopy(cfg)
    cfg.cpu_enabled = True
    cfg.cpu_scope = "shared"
    cfg.gamma_ms_per_token = 0.001
    cfg.ssd_enabled = True
    cfg.ssd_scope = "shared"
    cfg.gamma_ssd_ms_per_token = 0.012
    cfg.ssd_fixed_overhead_ms = 0.1
    cfg.engine_state_enabled = True
    cfg.engine_state_offload = True
    cfg.beta_ms_per_token = [0.084, 0.084]
    cfg.affinity_admission_enabled = True
    cfg.affinity_max_inflight_skew = None
    cfg.affinity_native_pressure_guard = True
    cfg.validate()

    client, state = active(
        cfg,
        tmp_path,
        inflight_coalesce=True,
        inflight_coalesce_block=4,
        inflight_coalesce_min_blocks=2,
        inflight_coalesce_max_skew=1,
        inflight_coalesce_grace_s=0.0,
    )
    for r in range(cfg.workers):
        state.discovery.ranks[r].layout_verified = True
        state.discovery.ranks[r].coverage = "complete"
    # 1. Cold burst: req1 goes to native rank 0; req2 (same cold 12-token prefix) arrives while req1
    #    is still in-flight -> native would round-robin to rank 1, coalescer steers req2 to rank 0!
    prompt_shared = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
    prompt_other = [90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102]
    client.eng_start_index = 0
    r1 = request("r1", prompt_token_ids=prompt_shared)
    assert client.get_core_engine_for_request(r1) == client.core_engines[0]

    r2 = request("r2", prompt_token_ids=prompt_shared)
    assert client.get_core_engine_for_request(r2) == client.core_engines[0]
    rows = dispatch_rows(state)
    assert rows[0]["routing_mode"] == "native"
    assert rows[1]["routing_mode"] == "active"
    assert rows[1]["inflight_coalesce"]["reason"] == "eligible"
    assert rows[1]["inflight_coalesce"]["source_request_id"] == "r1"
    assert state.counters["inflight_coalesced"] == 1

    # 2. Third identical request hits max_skew=1 (rank 0 has 2 inflight vs rank 1 has 0 -> diff=2>1)
    #    and spills cleanly to native rank 1 without starving rank 1!
    r3 = request("r3", prompt_token_ids=prompt_shared)
    assert client.get_core_engine_for_request(r3) == client.core_engines[1]

    # 3. Unrelated cold request falls back cleanly to native LB (no cache advantage, no coalescing peer).
    r4 = request("r4", prompt_token_ids=prompt_other)
    chosen_other = client.get_core_engine_for_request(r4)
    assert chosen_other in client.core_engines
    assert dispatch_rows(state)[-1]["routing_mode"] == "native"
    assert dispatch_rows(state)[-1]["fallback_reason"] in (
        "no_native_cache_advantage",
        "native_already_best",
    )

    # 4. Cleanup on finish/abort leaves zero leaked coalescer entries and zero belief distortion.
    for rid, rank in (("r1", 0), ("r2", 0), ("r3", 1), ("r4", client.core_engines.index(chosen_other))):
        await client.process_engine_outputs(client, batch(rid, rank, cached=0))
    assert state.policy.belief == [1.0, 1.0]
    assert state.policy.shared_belief == {DRAM: 1.0, SSD: 1.0}

    # 5. Shared-SSD tie burst: both ranks see shared SSD for [50..57] -> r5 hits native rank 0,
    #    r6 arrives while r5 is loading from SSD and coalesces onto rank 0 instead of duplicate SSD read!
    ssd_prompt = [50, 51, 52, 53, 54, 55, 56, 57, 58]
    for group in cfg.group_modes:
        state.discovery.apply(
            0,
            {
                "type": "BlockStored",
                "medium": "SSD",
                "group_idx": group,
                "block_hashes": [b"ssd1", b"ssd2"],
                "parent_block_hash": None,
                "token_ids": ssd_prompt[:8],
                "block_size": 4,
            },
        )
    client.eng_start_index = 0
    r5 = request("r5", prompt_token_ids=ssd_prompt)
    assert client.get_core_engine_for_request(r5) == client.core_engines[0]
    r6 = request("r6", prompt_token_ids=ssd_prompt)
    assert client.get_core_engine_for_request(r6) == client.core_engines[0]
    last_two = dispatch_rows(state)[-2:]
    assert last_two[0]["decision"]["tiers"] == [SSD, SSD]
    assert last_two[0]["routing_mode"] == "native"
    assert last_two[1]["routing_mode"] == "active"
    assert last_two[1]["inflight_coalesce"]["reason"] == "eligible"
    assert last_two[1]["inflight_coalesce"]["source_request_id"] == "r5"
    await client.process_engine_outputs(client, batch("r5", 0, cached=8))
    await client.process_engine_outputs(client, batch("r6", 0, cached=8))

    snap = state.snapshot()
    assert snap["active_options"]["inflight_coalesce"]["enabled"] is True
    assert snap["active_options"]["inflight_coalesce"]["tracked_requests"] == 0
    assert not state.pending and not state.policy.reservations


def test_inflight_coalescer_prefill_queue_net_gain_guard():
    # Default min_blocks is 4 (avoids coalescing tiny 2-block prefixes).
    default_c = InFlightPrefixCoalescer(2, 384)
    assert default_c.min_blocks == 4

    coalescer = InFlightPrefixCoalescer(2, 384, min_blocks=4, max_skew=2, prefill_tolerance=1.25)
    # Leader has a 32768-token prompt on rank 0; follower shares either 1536 tokens (short) or 20480 (deep).
    leader_tokens = list(range(1, 32769))
    short_shared = list(range(1, 1600)) + [999999] * 20000
    deep_shared = list(range(1, 20500)) + [888888] * 500
    cp_leader = prefix_checkpoints(leader_tokens, "ns", 384, min_blocks=4)
    cp_short = prefix_checkpoints(short_shared, "ns", 384, min_blocks=4)
    cp_deep = prefix_checkpoints(deep_shared, "ns", 384, min_blocks=4)
    coalescer.on_dispatch("leader", 0, cp_leader, now=10.0)

    native = {"rank": 1, "scores": [1, 0], "waiting": [0, 0], "inflight": [1, 0], "kv_usage": [0.2, 0.1]}
    beta = 0.084

    # 1. Cold short prefix (1536 tok -> ~129ms saving) behind a 2750ms cold prefill on rank 0 -> REJECTED!
    res_short = coalescer.recommend(
        cp_short,
        native,
        prefill_work_ms=[2750.0, 0.0],
        avoided_cost_fn=lambda d: beta * d,
        now=10.1,
    )
    assert res_short["reason"] == "prefill_queue_rejected"

    # 2. Cold deep prefix (~18432 tok -> ~1548ms saving) behind a 1680ms single leader (<= 1548*1.25) -> ADMITTED!
    res_deep = coalescer.recommend(
        cp_deep,
        native,
        prefill_work_ms=[1680.0, 0.0],
        avoided_cost_fn=lambda d: beta * d,
        now=10.1,
    )
    assert res_deep["reason"] == "eligible" and res_deep["candidate_rank"] == 0
    assert res_deep["extra_prefill_ms"] == pytest.approx(1680.0)
    assert res_deep["estimated_avoided_cost_ms"] > 1400.0

    # 3. Shared DRAM (~17ms saving) behind 500ms prefill queue -> REJECTED; with 0ms extra prefill -> ADMITTED!
    res_dram_busy = coalescer.recommend(
        cp_deep,
        native,
        prefill_work_ms=[500.0, 0.0],
        avoided_cost_fn=lambda d: 0.000855 * d,
        now=10.1,
    )
    assert res_dram_busy["reason"] == "prefill_queue_rejected"
    res_dram_idle = coalescer.recommend(
        cp_deep,
        native,
        prefill_work_ms=[0.0, 0.0],
        avoided_cost_fn=lambda d: 0.000855 * d,
        now=10.1,
    )
    assert res_dram_idle["reason"] == "eligible" and res_dram_idle["candidate_rank"] == 0

    # 4. Shared SSD (~220ms saving) behind 260ms SSD loader -> ADMITTED; behind 2000ms cold prefill -> REJECTED!
    res_ssd_ok = coalescer.recommend(
        cp_deep,
        native,
        prefill_work_ms=[260.0, 0.0],
        avoided_cost_fn=lambda d: 7.6 + 0.011463 * d,
        now=10.1,
    )
    assert res_ssd_ok["reason"] == "eligible" and res_ssd_ok["candidate_rank"] == 0
    res_ssd_congested = coalescer.recommend(
        cp_deep,
        native,
        prefill_work_ms=[2000.0, 0.0],
        avoided_cost_fn=lambda d: 7.6 + 0.011463 * d,
        now=10.1,
    )
    assert res_ssd_congested["reason"] == "prefill_queue_rejected"
    assert coalescer.snapshot()["counters"]["prefill_queue_rejected"] == 3
