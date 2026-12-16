"""Verify MemCache DRAM+SSD offload tier observer, shared DRAM/SSD routing, and version/length generality."""

import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_fit import fit, read_trial
from kvcompass_ascend.engine_observer import install_engine_state
from kvcompass_ascend.engine_state import contract_digest, layout_contract
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import DRAM, HBM, NONE, SSD, ExactIndex
from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.offload_tier_observer import (
    DEFAULT_MEMCACHE_SSD_MEDIA_TYPE,
    classify_memcache_infos,
)
from kvcompass_ascend.policy import RouterPolicy
from kvcompass_ascend.readiness import assess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import configure_from_log  # noqa: E402
import configure_hbm  # noqa: E402


class FakeKeyInfo:
    def __init__(self, size, types, gvas):
        self._size = size
        self._types = tuple(types)
        self._gvas = tuple(gvas)

    def size(self):
        return self._size

    def type_list(self):
        return self._types

    def gva_list(self):
        return self._gvas


class FakeMemcacheStore:
    """Mirror the 1.3 SDK default that hides SSD blobs from layerwise queries."""

    def __init__(self, state):
        self.state = state
        self.flags = []

    def batch_get_key_info(self, keys, flag=1):
        self.flags.append(flag)
        result = []
        for key in keys:
            info = self.state.get(key)
            if flag == 1 and info is not None:
                blobs = [(t, g) for t, g in zip(info.type_list(), info.gva_list()) if t != 2]
                info = FakeKeyInfo(info.size() if blobs else 0, [t for t, _ in blobs], [g for _, g in blobs])
            result.append(info)
        return result


class FakeMemcacheBackend:
    def __init__(self, state):
        self.store = FakeMemcacheStore(state)

    def batch_get_key_info(self, keys, *, for_load=False):
        if for_load:
            pytest.fail("observer must not trigger a rewarm")
        return self.store.batch_get_key_info(keys)


def _layout(rank=0, *, offload=True, offload_tiers=True, dram=False, ssd=True, vllm_version="0.31.2+ascend"):
    layout = {
        "vllm_version": vllm_version,
        "engine_epoch": f"epoch-{rank}",
        "rank": rank,
        "rank_source": "parallel_config.data_parallel_index",
        "process_name": f"EngineCore_DP{rank}",
        "pid": 3000 + rank,
        "dp_size": 1,
        "global_dp_size": 2,
        "tp_size": 2,
        "model_identity": {"model": "/any/model", "dtype": "bfloat16", "quantization": None, "config_sha256": "xyz"},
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
    }
    if offload:
        layout["engine_state_offload"] = True
    if offload_tiers:
        layout["engine_state_offload_tiers"] = True
    if dram:
        layout["engine_state_dram"] = True
        layout["dram_connector"] = {"name": "KVCompassCPUOffloadConnector", "revision": 2, "cpu_blocks": 50}
    if ssd:
        layout["engine_state_ssd"] = True
    return layout


def _make_offload_scheduler(store_state):
    class AscendStoreConnector:
        __module__ = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector"

        def __init__(self):
            self.backend_name = "memcache"
            self.use_layerwise = False
            self.connector_scheduler = NS(
                load_async=True,
                _generate_store_query_keys=lambda hashes, include_layers=False, kv_cache_group_id=0: [
                    [
                        f"m@g{kv_cache_group_id}@{h.hex() if isinstance(h, bytes) else h}@tp0",
                        f"m@g{kv_cache_group_id}@{h.hex() if isinstance(h, bytes) else h}@tp1",
                    ]
                    for h in hashes
                ],
                store_scheduler=FakeMemcacheBackend(store_state),
            )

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
    return (
        NS(
            vllm_config=NS(
                kv_transfer_config=NS(kv_connector="AscendStoreConnector", kv_role="kv_both"),
            ),
            connector=AscendStoreConnector(),
            kv_cache_manager=manager,
            finished_recving_kv_req_ids=set(),
            requests={},
            running=[],
            schedule=lambda: None,
            update_from_output=lambda sched_out, model_out: None,
            shutdown=lambda: None,
        ),
        pool,
    )


def test_classify_memcache_infos_handles_dram_ssd_mixed_and_evicted():
    dram = FakeKeyInfo(1024, (1,), (0x1000,))
    ssd = FakeKeyInfo(1024, (DEFAULT_MEMCACHE_SSD_MEDIA_TYPE,), (0,))
    dram_and_ssd = FakeKeyInfo(1024, (1, DEFAULT_MEMCACHE_SSD_MEDIA_TYPE), (0x2000, 0))
    empty = FakeKeyInfo(0, (1,), (0,))

    assert classify_memcache_infos([dram, dram]) == "CPU"
    assert classify_memcache_infos([dram, dram_and_ssd]) == "CPU"
    assert classify_memcache_infos([dram, ssd]) == "SSD"
    assert classify_memcache_infos([ssd, ssd]) == "SSD"
    assert classify_memcache_infos([dram, None]) is None
    assert classify_memcache_infos([empty]) is None
    assert classify_memcache_infos([]) is None


def test_offload_tier_observer_end_to_end_hbm_dram_ssd_rewarm_and_shared_routing():
    store_state = {}
    scheduler, pool = _make_offload_scheduler(store_state)
    layout = _layout(rank=0, offload=True, offload_tiers=True, ssd=True)
    registry = install_engine_state(scheduler, layout, start_server=False, converter=lambda e: dict(e))
    observer = scheduler._kvcompass_offload_tier_observer

    cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4, 8],
        affinity_enabled=True,
        cpu_enabled=True,
        cpu_scope="shared",
        gamma_ms_per_token=0.002,
        ssd_enabled=True,
        ssd_scope="shared",
        gamma_ssd_ms_per_token=0.02,
        ssd_fixed_overhead_ms=0.0,
        engine_state_enabled=True,
        engine_state_offload=True,
        engine_contract=layout_contract(layout),
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    cfg.validate()
    assert cfg.engine_state_offload_tiers is True
    assert cfg.engine_state_dram is False

    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)

    class DirectClient:
        async def call(self, body):
            return registry.request(body)

    sub = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient())
    asyncio.run(sub.restore())
    discovery.ranks[1].layout_verified = True
    discovery.ranks[1].coverage = "complete"
    discovery.heartbeat(1)
    policy = RouterPolicy(cfg, discovery)
    policy.metrics_at = time.monotonic()
    policy.metrics_error = None

    # 1. Rank 0 stores [b1, b2] in HBM; MemCache stores b1 in DRAM and b2 in DirStore SSD.
    pool.kv_event_queue.append(
        {
            "type": "BlockStored",
            "medium": "GPU",
            "group_idx": 0,
            "block_hashes": [b"b1", b"b2"],
            "parent_block_hash": None,
            "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "block_size": 4,
        }
    )
    scheduler.schedule()
    dram_info = FakeKeyInfo(1024, (2, 1), (0, 0x1000))
    ssd_info = FakeKeyInfo(1024, (DEFAULT_MEMCACHE_SSD_MEDIA_TYPE,), (0,))
    for tp in ("tp0", "tp1"):
        store_state[f"m@g0@{b'b1'.hex()}@{tp}"] = dram_info
        store_state[f"m@g0@{b'b2'.hex()}@{tp}"] = ssd_info
    backend = observer.store_scheduler
    legacy = backend.batch_get_key_info(list(store_state), for_load=False)
    assert legacy[0].type_list() == (1,) and legacy[1].size() == 0
    observer.poll_once()
    assert backend.store.flags == [1, 0]
    status = observer.status()
    assert status["key_info_flag"] == 0
    group = status["per_group"]["0"]
    assert group["ssd_with_gva_shards"] == group["ssd_only_shards"] == 2
    assert group["query_results"] == {"CPU": 1, "SSD": 1}
    asyncio.run(sub.poll())

    tokens_4 = [1, 2, 3, 4, 99]
    tokens_8 = [1, 2, 3, 4, 5, 6, 7, 8, 99]
    # Rank 0 holds local HBM; Rank 1 sees shared MemCache DRAM at depth 4 and mixed DRAM+SSD -> SSD at depth 8!
    assert policy.lookup(tokens_4) == ([4, 4], [HBM, DRAM])
    assert policy.lookup(tokens_8) == ([8, 8], [HBM, SSD])

    # When Rank 0 is idle, Rank 0 wins (HBM < SSD); when Rank 0 has 0.5ms queue (> 0.16ms SSD reload), Rank 1 wins!
    assert policy.decide(tokens_8).rank == 0
    policy.reservations["hot-q"] = (0, 0.5)
    d = policy.decide(tokens_8)
    assert d.rank == 1 and d.tiers == [HBM, SSD]
    assert d.tier_quotes[1].ssd == 4 and d.tier_quotes[1].expected_ssd > 0
    assert d.tier_quotes[1].reload_ms == pytest.approx(4 * 0.002 + 4 * 0.02)
    policy.reservations.clear()

    # 2. HBM evicts b2 on Rank 0; MemCache Rewarm promotes b2 from DirStore SSD -> MemCache DRAM!
    pool.kv_event_queue.append(
        {"type": "BlockRemoved", "medium": "GPU", "group_idx": 0, "block_hashes": [b"b2"]}
    )
    scheduler.schedule()
    for tp in ("tp0", "tp1"):
        store_state[f"m@g0@{b'b2'.hex()}@{tp}"] = dram_info
    observer.poll_once()
    asyncio.run(sub.poll())
    # Now both Rank 0 and Rank 1 see depth 8 in shared DRAM!
    assert policy.lookup(tokens_8) == ([8, 8], [DRAM, DRAM])

    # 3. DirStore/MemCache evicts b2 completely -> both ranks drop back to depth 4 (Rank 0 HBM, Rank 1 DRAM).
    for tp in ("tp0", "tp1"):
        store_state.pop(f"m@g0@{b'b2'.hex()}@{tp}")
    observer.poll_once()
    asyncio.run(sub.poll())
    assert policy.lookup(tokens_8) == ([4, 4], [HBM, DRAM])


def test_offload_tiers_belief_readiness_and_standalone_dram_coexistence(tmp_path):
    # Standalone DRAM rejects cpu_scope="shared" (remains rank-local).
    standalone_layout = _layout(offload=False, offload_tiers=False, dram=True, ssd=False)
    with pytest.raises(ValueError, match="cpu_scope=per_rank"):
        Config(
            workers=2,
            group_modes={0: "full"},
            cuts=[4],
            affinity_enabled=True,
            cpu_enabled=True,
            cpu_scope="shared",
            gamma_ms_per_token=0.002,
            engine_state_enabled=True,
            engine_contract=layout_contract(standalone_layout),
            beta_ms_per_token=[0.1, 0.1],
            network_ms=[0.0, 0.0],
        ).validate()

    # Offload 3-tier readiness + belief: DRAM/SSD claims credit external hits; HBM claims require local HBM.
    layout = _layout(offload=True, offload_tiers=True, ssd=True)
    cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4],
        affinity_enabled=True,
        cpu_enabled=True,
        cpu_scope="shared",
        gamma_ms_per_token=0.002,
        ssd_enabled=True,
        ssd_scope="shared",
        gamma_ssd_ms_per_token=0.02,
        engine_state_enabled=True,
        engine_state_offload=True,
        engine_contract=layout_contract(layout),
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    rt = InProcessRuntime(cfg, tmp_path / "j.jsonl", tmp_path / "s.json", {}, mode="active")
    snap = rt.snapshot()
    assert snap["engine_state_offload_tiers"] is True
    assert snap["engine_state_dram"] is False
    assert snap["cpu_scope"] == "shared"
    snap["readiness"]["ready"] = True
    snap["effective_active"] = True
    snap["updated_at"] = time.time()
    result = assess(snap, expected_mode="active", expected_config=cfg)
    assert result["passed"] is True
    assert result["checks"]["offload_tiers_scope"] is True

    class Eng:
        def __init__(self, index):
            self.index = index

    eng0, eng1 = Eng(0), Eng(1)
    client = NS(
        client_count=1,
        client_index=0,
        engine_ranks_managed=[0, 1],
        core_engines=[eng0, eng1],
        engine_inflight={eng0: 0, eng1: 0},
        reqs_in_flight={},
        resources=NS(engine_dead=False),
        lb_engines=None,
    )
    rt.policy.metrics_at = time.monotonic()
    rt.policy.metrics_error = None
    for r in range(2):
        rt.discovery.ranks[r].layout_verified = True
        rt.discovery.ranks[r].coverage = "complete"
        rt.discovery.heartbeat(r)

    # Routed on shared MemCache DRAM -> external hit keeps belief == 1.0.
    rt.policy.lookup = lambda tokens: ([0, 40], [NONE, DRAM])
    req = NS(request_id="r-dram", prompt_token_ids=list(range(60)), data_parallel_rank=None, sampling_params=NS(max_tokens=1))
    rec = rt.before_select(client, req)
    assert rec["override_rank"] == 1
    rt.dispatched(client, req, eng1, rec, 0.0)
    rt.outputs(
        client,
        NS(
            engine_index=1,
            outputs=[
                NS(
                    request_id="r-dram",
                    new_token_ids=[1],
                    finish_reason=1,
                    prefill_stats=NS(num_cached_tokens=40, num_local_cached_tokens=0, num_external_cached_tokens=40),
                )
            ],
            finished_requests={"r-dram"},
        ),
    )
    assert rt.policy.belief[1] == pytest.approx(1.0)


def test_configure_from_log_and_hbm_bind_offload_tiers_and_fit_supports_non_512_outputs(tmp_path):
    log_text = "\n".join(
        f"EngineCore_DP{r} KVCOMPASS_LAYOUT {json.dumps(_layout(r, offload=True, offload_tiers=True, ssd=True))}"
        for r in range(2)
    )
    base = Config(
        workers=2,
        gamma_ms_per_token=0.002,
        gamma_ssd_ms_per_token=0.02,
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    bound = configure_from_log.generate_config(base, log_text)
    assert bound.engine_state_offload_tiers is True
    assert bound.cpu_enabled is True and bound.cpu_scope == "shared"
    assert bound.ssd_enabled is True and bound.ssd_scope == "shared"
    assert bound.engine_state_dram is False

    variants = configure_hbm.variants(
        bound,
        {r: _layout(r, offload=True, offload_tiers=True, ssd=True) for r in range(2)},
    )
    assert variants["observe"].engine_state_offload_tiers is True
    assert variants["native_filtered"].cpu_scope == "shared"

    # Non-512 output length (e.g. 256) fits cleanly without hardcoded 512 restriction.
    obs_cfg = variants["observe"]
    digest = contract_digest(obs_cfg.engine_contract)

    def make_trial(name, started_at, pid):
        jpath = tmp_path / f"{name}.jsonl"
        spath = tmp_path / f"{name}.status.json"
        rows = [{"type": "start", "pid": pid, "time": started_at, "config_sha256": obs_cfg.fingerprint()}]
        count = 0
        for rank in range(2):
            for idx in range(16):
                rid = f"{name}-{rank}-{idx}"
                work = [float(10 * (idx % 5)), float(10 * ((idx + 1) % 5))]
                decode = [idx % 3, (idx + 1) % 3]
                # A predicted DRAM hit cannot identify the actual transfer medium.
                external = 40 if idx % 2 == 0 else 0
                residual_ms = 0.1 * (100 - 20 - external) + 0.02 * external
                y_ms = 5.0 + 0.4 * work[rank] + 1.5 * decode[rank] + residual_ms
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
                            "prompt_lengths": [100],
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
                            "prompt_tokens": 100,
                            "requested_output_tokens": 256,
                            "decision": {"tiers": [DRAM, DRAM]},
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
                            "generated_tokens": 256,
                            "actual_cached_tokens": 20 + external,
                            "actual_local_cached_tokens": 20,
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
                    "config_sha256": obs_cfg.fingerprint(),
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
        return read_trial({"journal": jpath.name, "status": spath.name}, obs_cfg, tmp_path)

    train = make_trial("t", 10.0, 501)
    assert train["samples"][0]["residual_ms"] == pytest.approx(4.8)
    assert train["samples"][1]["residual_ms"] == pytest.approx(8.0)
    model, summary = fit([train], [make_trial("v", 20.0, 502)], obs_cfg, min_train=12, min_validation=12)
    assert summary["accepted"] is True
    assert model["output_tokens"] == 256
    assert model["reload_accounting"] == "external-delta-v1"
    entries = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    inputs = {"journal": "t.jsonl", "status": "t.status.json"}
    entries[3]["actual_local_cached_tokens"] = 21
    (tmp_path / "t.jsonl").write_text("\n".join(json.dumps(r) for r in entries))
    with pytest.raises(ValueError, match="external cache feedback"):
        read_trial(inputs, obs_cfg, tmp_path)
    entries[3]["actual_local_cached_tokens"] = 20
    entries[1]["engine_load_features"].pop("reload_accounting")
    (tmp_path / "t.jsonl").write_text("\n".join(json.dumps(r) for r in entries))
    with pytest.raises(ValueError, match="reload accounting"):
        read_trial(inputs, obs_cfg, tmp_path)


def test_offload_tier_observer_resolves_64bit_int_event_hashes_to_full_32byte_memcache_keys():
    """Mirror vLLM 0.30's default VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=1 path."""
    store_state = {}

    class StrictHashMap:
        def __init__(self):
            self._cache = {}

        def insert(self, key, block):
            self._cache[key] = block

    class AscendStoreConnector:
        __module__ = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector"

        def __init__(self):
            self.backend_name = "memcache"
            self.use_layerwise = False
            self.connector_scheduler = NS(
                load_async=True,
                # Exact vllm-ascend 0.30.0 behavior: calls .hex() on non-str hashes (crashes on int!).
                _generate_store_query_keys=lambda hashes, include_layers=False, kv_cache_group_id=0: [
                    [
                        f"m@g{kv_cache_group_id}@{h if isinstance(h, str) else h.hex()}@tp0",
                        f"m@g{kv_cache_group_id}@{h if isinstance(h, str) else h.hex()}@tp1",
                    ]
                    for h in hashes
                ],
                store_scheduler=FakeMemcacheBackend(store_state),
            )

    class FakePool:
        enable_kv_cache_events = True

        def __init__(self):
            self.kv_event_queue = []
            self.cached_block_hash_to_block = StrictHashMap()

        def reset_prefix_cache(self):
            return True

    pool = FakePool()
    manager = NS(
        block_pool=pool,
        coordinator=NS(single_type_managers=[]),
        allocate_slots=lambda request, num_new_tokens, num_external_computed_tokens=0, delay_cache_blocks=False: True,
        cache_blocks=lambda request, num_computed_tokens: None,
        take_events=lambda: [],
    )
    scheduler = NS(
        vllm_config=NS(kv_transfer_config=NS(kv_connector="AscendStoreConnector", kv_role="kv_both")),
        connector=AscendStoreConnector(),
        kv_cache_manager=manager,
        finished_recving_kv_req_ids=set(),
        requests={},
        running=[],
        schedule=lambda: None,
        update_from_output=lambda sched_out, model_out: None,
        shutdown=lambda: None,
    )
    layout = _layout(rank=0, offload=True, offload_tiers=True, ssd=True)
    registry = install_engine_state(scheduler, layout, start_server=False, converter=lambda e: dict(e))
    observer = scheduler._kvcompass_offload_tier_observer

    # Full 32-byte SHA-256 BlockHashes stored in BlockPool (with 4-byte big-endian group_id suffix).
    full_b1 = bytes(range(1, 33))
    full_b2 = bytes(range(33, 65))
    int_b1 = int.from_bytes(full_b1, "big") & ((1 << 64) - 1)
    int_b2 = int.from_bytes(full_b2, "big") & ((1 << 64) - 1)
    pool.cached_block_hash_to_block.insert(full_b1 + (0).to_bytes(4, "big"), object())
    pool.cached_block_hash_to_block.insert(full_b2 + (0).to_bytes(4, "big"), object())

    # vLLM emits 64-bit int block_hashes in BlockStored (plus one unresolvable int hash).
    pool.kv_event_queue.append(
        {
            "type": "BlockStored",
            "medium": "GPU",
            "group_idx": 0,
            "block_hashes": [int_b1, int_b2],
            "parent_block_hash": None,
            "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "block_size": 4,
        }
    )
    pool.kv_event_queue.append(
        {
            "type": "BlockStored",
            "medium": "GPU",
            "group_idx": 0,
            "block_hashes": [999999999999],
            "parent_block_hash": None,
            "token_ids": [9, 10, 11, 12],
            "block_size": 4,
        }
    )
    scheduler.schedule()

    dram_info = FakeKeyInfo(1024, (1,), (0x1000,))
    ssd_info = FakeKeyInfo(1024, (DEFAULT_MEMCACHE_SSD_MEDIA_TYPE,), (0,))
    for tp in ("tp0", "tp1"):
        store_state[f"m@g0@{full_b1.hex()}@{tp}"] = dram_info
        store_state[f"m@g0@{full_b2.hex()}@{tp}"] = ssd_info

    events = observer.poll_once()
    assert observer.poll_errors == 0
    assert observer.unresolved_hash_skips == 1
    assert len(events) == 2
    # Events ingested into EngineRegistry preserve the original int hashes so media attaches to GPU nodes!
    assert registry.nodes[(0, f"i:{int_b1}")]["media"] == ["CPU", "GPU"]
    assert registry.nodes[(0, f"i:{int_b2}")]["media"] == ["GPU", "SSD"]

    # End-to-end subscriber + RouterPolicy sees shared DRAM at depth 4 and shared SSD at depth 8!
    cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4, 8],
        affinity_enabled=True,
        cpu_enabled=True,
        cpu_scope="shared",
        gamma_ms_per_token=0.002,
        ssd_enabled=True,
        ssd_scope="shared",
        gamma_ssd_ms_per_token=0.02,
        engine_state_enabled=True,
        engine_state_offload=True,
        engine_contract=layout_contract(layout),
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)

    class DirectClient:
        async def call(self, body):
            return registry.request(body)

    sub = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient())
    asyncio.run(sub.restore())
    discovery.ranks[1].layout_verified = True
    discovery.ranks[1].coverage = "complete"
    discovery.heartbeat(1)
    policy = RouterPolicy(cfg, discovery)
    assert policy.lookup([1, 2, 3, 4, 99]) == ([4, 4], [HBM, DRAM])
    assert policy.lookup([1, 2, 3, 4, 5, 6, 7, 8, 99]) == ([8, 8], [HBM, SSD])


def test_offload_tier_observer_survives_gpu_eviction_compaction_and_out_of_order_confirm():
    """Reproduce GPU eviction + EngineRegistry.compact() followed by out-of-order MemCache confirmation:
    observer must defer/toposort or drop dead tails so EngineStateSubscriber.restore() never loops."""
    store_state = {}
    scheduler, pool = _make_offload_scheduler(store_state)
    layout = _layout(rank=0, offload=True, offload_tiers=True, ssd=True)
    registry = install_engine_state(scheduler, layout, start_server=False, converter=lambda e: dict(e))
    observer = scheduler._kvcompass_offload_tier_observer

    cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4, 8, 12],
        affinity_enabled=True,
        cpu_enabled=True,
        cpu_scope="shared",
        gamma_ms_per_token=0.002,
        ssd_enabled=True,
        ssd_scope="shared",
        gamma_ssd_ms_per_token=0.02,
        engine_state_enabled=True,
        engine_state_offload=True,
        engine_contract=layout_contract(layout),
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)

    class DirectClient:
        async def call(self, body):
            return registry.request(body)

    sub = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient())
    asyncio.run(sub.restore())
    discovery.ranks[1].layout_verified = True
    discovery.ranks[1].coverage = "complete"
    discovery.heartbeat(1)
    policy = RouterPolicy(cfg, discovery)

    # 1. Store 3-block chain b1 -> b2 -> b3 in GPU, then evict all 3 from GPU and compact registry.
    pool.kv_event_queue.append(
        {
            "type": "BlockStored",
            "medium": "GPU",
            "group_idx": 0,
            "block_hashes": [b"b1", b"b2", b"b3"],
            "parent_block_hash": None,
            "token_ids": list(range(1, 13)),
            "block_size": 4,
        }
    )
    scheduler.schedule()
    pool.kv_event_queue.append(
        {"type": "BlockRemoved", "medium": "GPU", "group_idx": 0, "block_hashes": [b"b1", b"b2", b"b3"]}
    )
    scheduler.schedule()
    with registry.lock:
        registry.compact()
    assert len(registry.nodes) == 0

    dram_info = FakeKeyInfo(1024, (1,), (0x1000,))
    for h in (b"b1", b"b2", b"b3"):
        for tp in ("tp0", "tp1"):
            store_state[f"m@g0@{h.hex()}@{tp}"] = dram_info

    # Sub-case A: Out-of-order single-block poll hits child b3 BEFORE b1/b2 are confirmed!
    observer.batch_size = 1
    observer.priority_queue.clear()
    observer._non_gpu.clear()
    observer.tracked.move_to_end((0, "b:6233"), last=False)  # b"b3" at front
    observer.priority_queue[(0, "b:6233")] = None
    observer.poll_once()
    assert observer.deferred_orphans >= 1
    assert (0, "b:6233") not in registry.nodes
    # Snapshot restore must succeed cleanly without ValueError!
    asyncio.run(sub.restore())
    assert discovery.fresh(0)

    # Subsequent polls confirm prioritized ancestors b1 -> b2 -> b3 in order and recover full depth-12 DRAM!
    observer.batch_size = 4
    observer.poll_once()
    asyncio.run(sub.poll())
    asyncio.run(sub.restore())
    assert discovery.fresh(0)
    assert policy.lookup(list(range(1, 13)) + [99]) == ([12, 12], [DRAM, DRAM])

    # Sub-case B: Reverse-ordered single batch [b3, b2, b1] after AllBlocksCleared(CPU) + compact.
    registry.ingest([{"type": "AllBlocksCleared", "medium": "CPU"}])
    with observer.lock:
        for entry in observer.tracked.values():
            entry["external_medium"] = None
        observer._confirmed.clear()
        observer._group_confirmed.clear()
        # Feed _publish directly in reverse order [b3, b2, b1]
        rev_result = [
            ((0, f"b:{h.hex()}"), observer.tracked[(0, f"b:{h.hex()}")]["identity"], "CPU", 0, 0)
            for h in (b"b3", b"b2", b"b1")
        ]
        observer._publish(rev_result, observer.clock())
    asyncio.run(sub.restore())
    assert discovery.fresh(0)
    assert policy.lookup(list(range(1, 13)) + [99]) == ([12, 12], [DRAM, DRAM])

    # Sub-case C: Dead tail whose root b1 is evicted from MemCache & forgotten -> dropped without poisoning snapshot.
    registry.ingest([{"type": "AllBlocksCleared", "medium": "CPU"}])
    with observer.lock:
        observer._forget((0, f"b:{b'b1'.hex()}"), [])
        for entry in observer.tracked.values():
            entry["external_medium"] = None
        observer._confirmed.clear()
        observer._group_confirmed.clear()
        dead_result = [
            ((0, f"b:{b'b3'.hex()}"), observer.tracked[(0, f"b:{b'b3'.hex()}")]["identity"], "CPU", 0, 0)
        ]
        observer._publish(dead_result, observer.clock())
    assert observer.dropped_orphans >= 1
    assert (0, f"b:{b'b3'.hex()}") not in registry.nodes
    asyncio.run(sub.restore())
    assert discovery.fresh(0)

