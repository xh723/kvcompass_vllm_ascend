"""Verify 2-bit SSD=3 three-tier discovery, shared/per-rank routing, reservations, and offload integration."""

import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from kvcompass_ascend.active import PhaseReservations, affinity_admission
from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_fit import fit, read_trial
from kvcompass_ascend.engine_load import build_features, validate_engine_model
from kvcompass_ascend.engine_state import EngineRegistry, contract_digest, layout_contract
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import DRAM, HBM, NONE, SSD, ExactIndex, NativeIndex, reload_cost_ms
from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.membership import MembershipFilter
from kvcompass_ascend.native_gain import native_gain_evidence
from kvcompass_ascend.policy import Decision, RouterPolicy
from kvcompass_ascend.readiness import assess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import configure_from_log  # noqa: E402
import configure_hbm  # noqa: E402


def _layout(rank=0, *, offload=False, dram=False, ssd=True):
    layout = {
        "vllm_version": "0.30.0+empty",
        "engine_epoch": f"epoch-{rank}",
        "rank": rank,
        "rank_source": "parallel_config.data_parallel_index",
        "process_name": f"EngineCore_DP{rank}",
        "pid": 2000 + rank,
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
        layout["dram_connector"] = {"name": "KVCompassCPUOffloadConnector", "revision": 2, "cpu_blocks": 50}
    if ssd:
        layout["engine_state_ssd"] = True
    return layout


def _cfg(*, offload=True, dram=False, ssd_scope="per_rank", gamma_ssd=0.015, ssd_fixed=0.0, contract=None):
    return Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4, 8],
        affinity_enabled=True,
        cpu_enabled=dram,
        gamma_ms_per_token=0.002 if dram else 0.0,
        ssd_enabled=True,
        ssd_scope=ssd_scope,
        gamma_ssd_ms_per_token=gamma_ssd,
        ssd_fixed_overhead_ms=ssd_fixed,
        engine_state_enabled=True,
        engine_state_offload=offload,
        engine_contract=contract,
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )


def test_ssd_config_validation_and_reload_cost_helper():
    with pytest.raises(ValueError, match="gamma_ssd_ms_per_token"):
        Config(workers=2, ssd_enabled=True, beta_ms_per_token=[0.1, 0.1], network_ms=[0.0, 0.0]).validate()
    with pytest.raises(ValueError, match="ssd_scope requires ssd_enabled"):
        Config(workers=2, ssd_scope="shared", beta_ms_per_token=[0.1, 0.1], network_ms=[0.0, 0.0]).validate()
    with pytest.raises(ValueError, match="per_rank or shared"):
        Config(
            workers=2,
            ssd_enabled=True,
            ssd_scope="global",
            gamma_ssd_ms_per_token=0.01,
            beta_ms_per_token=[0.1, 0.1],
            network_ms=[0.0, 0.0],
        ).validate()

    cfg = _cfg(offload=False, dram=True, gamma_ssd=0.02, ssd_fixed=5.0)
    cfg.validate()
    assert reload_cost_ms(cfg, NONE, 100) == 0.0
    assert reload_cost_ms(cfg, HBM, 100) == 0.0
    assert reload_cost_ms(cfg, DRAM, 100) == pytest.approx(0.2)
    assert reload_cost_ms(cfg, SSD, 100) == pytest.approx(7.0)
    assert reload_cost_ms(cfg, SSD, 0) == 0.0


def test_exact_and_native_index_encode_ssd_in_existing_2bit_slots():
    exact = ExactIndex(2)
    exact.set(77, 0, SSD)
    exact.set(77, 1, HBM)
    assert exact.lookup(77) == (SSD | (HBM << 2))
    exact.set(77, 0, DRAM)
    assert exact.lookup(77) == (DRAM | (HBM << 2))
    exact.set(77, 0, NONE)
    exact.set(77, 1, NONE)
    assert exact.lookup(77) == 0

    # Emulate unmodified upstream AuthorityLudoTable that rejects tier=3 in apply_slot_change
    # while supporting full 2-bit packed values in _fresh_insert / _value_change / _slot_clear_remove.
    index = NativeIndex.__new__(NativeIndex)
    index.workers, index.healthy, index.error = 2, True, None
    index.membership = MembershipFilter(1024, 16)
    index.membership_dirty, index.counters = 0, Counter()
    index.set_total_ms = index.set_max_ms = index.rebuild_total_ms = index.rebuild_max_ms = 0
    live = {}

    class UpstreamLikeCP:
        building = False
        _live_state = live

        def _effective_packed(self, key):
            return live.get(key, 0)

        def _fresh_insert(self, key, new):
            return NS(new_packed=new, delta=NS(kind="insert"), triggered_rebuild=False)

        def _value_change(self, key, new, old):
            return NS(new_packed=new, delta=NS(kind="update"), triggered_rebuild=False)

        def _slot_clear_remove(self, key, old):
            return NS(new_packed=0, delta=NS(kind="remove"), triggered_rebuild=False)

        def apply_slot_change(self, key, rank, tier):
            if tier not in (NONE, HBM, DRAM):
                raise ValueError(f"invalid tier: {tier}")
            old = self._effective_packed(key)
            new = (old & ~(3 << (2 * rank))) | (tier << (2 * rank))
            if new:
                live[key] = new
            else:
                live.pop(key, None)
            return NS(new_packed=new, delta=NS(kind="update"), triggered_rebuild=False)

        def begin_rebuild(self):
            pass

        def merge_fallback_and_snapshot(self, capacity):
            return NS(kind="snapshot", snapshot=b"dp")

    index.cp = UpstreamLikeCP()
    index.dp = NS(apply_delta=lambda delta: True, lookup_packed=lambda key: live.get(key, 0))

    index.set(555, 0, SSD)
    assert index.lookup(555) == SSD
    index.set(555, 1, DRAM)
    assert index.lookup(555) == (SSD | (DRAM << 2))
    index.set(555, 0, HBM)
    index.rebuild()
    assert index.lookup(555) == (HBM | (DRAM << 2))
    index.set(555, 0, SSD)
    index.set(555, 1, NONE)
    assert index.lookup(555) == SSD
    index.set(555, 0, NONE)
    assert index.lookup(555) == 0


def test_ssd_engine_registry_snapshot_restore_and_tier_scoped_clear():
    layout = _layout(offload=False, dram=True, ssd=True)
    registry = EngineRegistry(layout)
    assert registry.media == {"GPU", "CPU", "SSD"}
    registry.ingest(
        [
            {
                "type": "BlockStored",
                "medium": "GPU",
                "group_idx": 0,
                "block_hashes": [b"b1"],
                "parent_block_hash": None,
                "token_ids": [1, 2, 3, 4],
                "block_size": 4,
            },
            {
                "type": "BlockStored",
                "medium": "SSD",
                "group_idx": 0,
                "block_hashes": [b"b1", b"b2"],
                "parent_block_hash": None,
                "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
                "block_size": 4,
            },
        ]
    )
    cfg = _cfg(offload=False, dram=True, ssd_scope="per_rank", contract=layout_contract(layout))
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)

    class DirectClient:
        async def call(self, body):
            return registry.request(body)

    sub = EngineStateSubscriber(cfg, discovery, 0, client=DirectClient())
    asyncio.run(sub.restore())
    policy = RouterPolicy(cfg, discovery)
    # Block 1 is HBM (4 tokens, saving=0.4ms); block 2 is SSD (8 tokens, saving=0.8 - 0.12 = 0.68ms) -> 8 SSD.
    assert policy.lookup([1, 2, 3, 4, 5, 6, 7, 8, 9]) == ([8, 0], [SSD, NONE])

    # Clear SSD only -> falls back cleanly to 4 HBM without invalidating layout_verified.
    discovery.apply(0, {"type": "AllBlocksCleared", "medium": "SSD"})
    assert discovery.ranks[0].layout_verified is True
    assert policy.lookup([1, 2, 3, 4, 5, 6, 7, 8, 9]) == ([4, 0], [HBM, NONE])


def test_shared_ssd_scope_routes_around_busy_hbm_holder_and_fails_closed_on_eviction():
    layout0 = _layout(rank=0, offload=True, ssd=True)
    cfg = _cfg(
        offload=True,
        ssd_scope="shared",
        gamma_ssd=0.015,
        ssd_fixed=0.0,
        contract=layout_contract(layout0),
    )
    discovery = Discovery(cfg, ExactIndex(2))
    discovery.heartbeat(0)
    discovery.heartbeat(1)
    # Rank 0 holds prefix in BOTH local HBM and shared MemCache SSD.
    for medium in ("GPU", "SSD"):
        discovery.apply(
            0,
            {
                "type": "BlockStored",
                "medium": medium,
                "group_idx": 0,
                "block_hashes": [b"b1", b"b2"],
                "parent_block_hash": None,
                "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
                "block_size": 4,
            },
        )
    policy = RouterPolicy(cfg, discovery)
    policy.metrics_at = time.monotonic()
    policy.metrics_error = None
    tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    # Lookup sees rank 0 = HBM, rank 1 = shared SSD!
    assert policy.lookup(tokens) == ([8, 8], [HBM, SSD])

    # When both idle: rank 0 (HBM, reload=0) beats rank 1 (SSD, reload=0.12ms).
    d_idle = policy.decide(tokens)
    assert d_idle.rank == 0
    assert d_idle.scores_ms[0] < d_idle.scores_ms[1]

    # When rank 0 has a 0.5ms queue (> 0.12ms SSD reload, < 0.8ms full recompute):
    # shared SSD lets KVCompass spill to idle rank 1 instead of stacking behind rank 0!
    policy.reservations["busy"] = (0, 0.5)
    d_busy = policy.decide(tokens)
    assert d_busy.rank == 1
    assert d_busy.tiers == [HBM, SSD]

    # Compare: if SSD is evicted from MemCache, rank 1 drops to NONE and rank 0 wins despite 0.5ms queue.
    discovery.apply(0, {"type": "BlockRemoved", "medium": "SSD", "group_idx": 0, "block_hashes": [b"b1", b"b2"]})
    assert policy.lookup(tokens) == ([8, 0], [HBM, NONE])
    assert policy.decide(tokens).rank == 0


def test_ssd_net_saving_rejects_unprofitable_short_ssd_and_prefers_better_shallow_hbm():
    cfg = _cfg(offload=True, ssd_scope="per_rank", gamma_ssd=0.05, ssd_fixed=1.0)
    discovery = Discovery(cfg, ExactIndex(2))
    discovery.heartbeat(0)
    discovery.heartbeat(1)
    # Rank 0: 4 tokens in HBM (saving = 0.4ms) + 8 tokens in SSD (saving = 0.8 - (1.0 + 0.4) = -0.6ms).
    discovery.apply(
        0,
        {
            "type": "BlockStored",
            "medium": "GPU",
            "group_idx": 0,
            "block_hashes": [b"b1"],
            "parent_block_hash": None,
            "token_ids": [1, 2, 3, 4],
            "block_size": 4,
        },
    )
    discovery.apply(
        0,
        {
            "type": "BlockStored",
            "medium": "SSD",
            "group_idx": 0,
            "block_hashes": [b"b1", b"b2"],
            "parent_block_hash": None,
            "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "block_size": 4,
        },
    )
    # Rank 1: only 8 tokens in SSD (saving = -0.6ms <= 0 -> ignored).
    discovery.apply(
        1,
        {
            "type": "BlockStored",
            "medium": "SSD",
            "group_idx": 0,
            "block_hashes": [b"b1", b"b2"],
            "parent_block_hash": None,
            "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "block_size": 4,
        },
    )
    policy = RouterPolicy(cfg, discovery)
    assert policy.lookup([1, 2, 3, 4, 5, 6, 7, 8, 9]) == ([4, 0], [HBM, NONE])


def test_ssd_reservations_native_gain_belief_and_readiness(tmp_path):
    layout = _layout(offload=True, ssd=True)
    cfg = _cfg(offload=True, ssd_scope="shared", gamma_ssd=0.02, ssd_fixed=3.0, contract=layout_contract(layout))
    policy = RouterPolicy(cfg, Discovery(cfg, ExactIndex(2), require_layout=True))
    decision = Decision(1, [0, 100], [NONE, SSD], [0.0, 0.0], [20.0, 15.0], 0.0, "kvcompass", [1.0, 1.0])

    # Reserve: residual 100*0.1=10 + running 1 + SSD reload (3 + 100*0.02=5) = 16.0
    policy.reserve("req-ssd", decision, prompt_len=200, output_len=1)
    assert policy.reservations["req-ssd"] == (1, pytest.approx(16.0))

    phases = PhaseReservations(policy)
    entry = phases.reserve("req-ssd-phase", 1, 200, decision, output_tokens=1)
    assert entry["prefill_work_ms"] == pytest.approx(15.0)

    gain = native_gain_evidence(
        cfg,
        decision.to_dict(),
        {"rank": 0, "scores": [20.0, 15.0], "waiting": [0, 0], "kv_usage": [0.0, 0.0]},
        prompt_tokens=200,
    )
    assert gain["gate"] is None
    assert gain["estimated_net_saving_ms"] == pytest.approx(5.0)

    # InProcessRuntime: SSD-routed request credits total actual_cached_tokens; HBM-routed still checks local only.
    rt = InProcessRuntime(cfg, tmp_path / "j.jsonl", tmp_path / "s.json", {}, mode="active")
    snap = rt.snapshot()
    assert snap["engine_state_ssd"] is True
    assert snap["ssd_scope"] == "shared"
    snap["readiness"]["ready"] = True
    snap["effective_active"] = True
    snap["updated_at"] = time.time()
    assert assess(snap, expected_mode="active", expected_config=cfg)["checks"]["ssd_scope"] is True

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

    # SSD-routed on rank 1 (80 tokens cached -> 8ms prefill saved > 4.6ms SSD reload) -> active picks rank 1,
    # and local=0, external=80 keeps belief[1] == 1.0.
    rt.policy.lookup = lambda tokens: ([0, 80], [NONE, SSD])
    req_ssd = NS(
        request_id="r-ssd",
        prompt_token_ids=list(range(100)),
        data_parallel_rank=None,
        sampling_params=NS(max_tokens=1),
    )
    rec_ssd = rt.before_select(client, req_ssd)
    assert rec_ssd["override_rank"] == 1
    rt.dispatched(client, req_ssd, eng1, rec_ssd, 0.0)
    rt.outputs(
        client,
        NS(
            engine_index=1,
            outputs=[
                NS(
                    request_id="r-ssd",
                    new_token_ids=[1],
                    finish_reason=1,
                    prefill_stats=NS(num_cached_tokens=80, num_local_cached_tokens=0, num_external_cached_tokens=80),
                )
            ],
            finished_requests={"r-ssd"},
        ),
    )
    assert rt.policy.belief[1] == pytest.approx(1.0)

    # HBM-routed on rank 0 in offload mode with local=0, external=80 -> belief[0] penalized to 0.8.
    rt.policy.lookup = lambda tokens: ([80, 0], [HBM, NONE])
    req_hbm = NS(
        request_id="r-hbm",
        prompt_token_ids=list(range(100)),
        data_parallel_rank=None,
        sampling_params=NS(max_tokens=1),
    )
    rec_hbm = rt.before_select(client, req_hbm)
    assert rec_hbm["override_rank"] == 0
    rt.dispatched(client, req_hbm, eng0, rec_hbm, 0.0)
    rt.outputs(
        client,
        NS(
            engine_index=0,
            outputs=[
                NS(
                    request_id="r-hbm",
                    new_token_ids=[1],
                    finish_reason=1,
                    prefill_stats=NS(num_cached_tokens=80, num_local_cached_tokens=0, num_external_cached_tokens=80),
                )
            ],
            finished_requests={"r-hbm"},
        ),
    )
    assert rt.policy.belief[0] == pytest.approx(0.8)


def test_ssd_engine_load_fit_and_config_generators(tmp_path):
    layout = _layout(offload=True, ssd=True)
    contract = layout_contract(layout)
    digest = contract_digest(contract)
    cfg = _cfg(offload=True, ssd_scope="shared", gamma_ssd=0.02, ssd_fixed=4.0, contract=contract)
    cfg.hbm_load_mode = "observe"
    cfg.validate()

    # build_features prices WAITING_FOR_REMOTE_KVS with SSD reload cost when ssd_enabled=True.
    now = time.monotonic()
    snaps = [
        dict(
            available=True,
            engine_epoch="epoch-0",
            layout_sha256=digest,
            revision=1,
            observed_monotonic=now,
            received_monotonic=now,
            requests=[
                dict(
                    request_id="r1",
                    prompt_tokens=100,
                    computed_tokens=50,
                    remaining_prefill_tokens=50,
                    running=False,
                    waiting_remote_kv=True,
                    local_kv_tokens=0,
                    remote_kv_tokens=50,
                )
            ],
            retired_request_ids=[],
        ),
        dict(
            available=True,
            engine_epoch="epoch-1",
            layout_sha256=digest,
            revision=1,
            observed_monotonic=now,
            received_monotonic=now,
            requests=[],
            retired_request_ids=[],
        ),
    ]
    feats = build_features(cfg, snaps, {}, [1, 0], epochs=["epoch-0", "epoch-1"], now=now)
    # 50*0.1 prefill + (4.0 + 50*0.02) SSD reload = 10.0 ms
    assert feats["per_rank"][0]["prefill_work_ms"] == pytest.approx(10.0)

    # engine_fit deducts SSD reload latency and persists gamma_ssd + ssd_fixed.
    def write_trial(name, started_at, pid):
        jpath = tmp_path / f"{name}.jsonl"
        spath = tmp_path / f"{name}.status.json"
        rows = [{"type": "start", "pid": pid, "time": started_at, "config_sha256": cfg.fingerprint()}]
        count = 0
        for rank in range(2):
            for idx in range(16):
                rid = f"{name}-{rank}-{idx}"
                work = [float(10 * (idx % 5)), float(10 * ((idx + 1) % 5))]
                decode = [idx % 3, (idx + 1) % 3]
                external = 100 if idx % 2 == 0 else 0
                cached = 100 if idx % 2 == 0 else 50
                prompt = 200
                reload_ms = (4.0 + 0.02 * external) if external else 0.0
                y_ms = 6.0 + 0.4 * work[rank] + 1.5 * decode[rank] + 0.1 * (prompt - cached) + reload_ms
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

    train = write_trial("train", 100.0, 2001)
    val = write_trial("val", 200.0, 2002)
    model, summary = fit([train], [val], cfg, min_train=12, min_validation=12)
    assert summary["accepted"] is True
    assert model["gamma_ssd_ms_per_token"] == pytest.approx(0.02)
    assert model["ssd_fixed_overhead_ms"] == pytest.approx(4.0)
    assert model["service_ms"] == pytest.approx([6.0, 6.0], abs=1e-2)

    cfg.hbm_load_mode = "active"
    cfg.hbm_load_model = model
    validate_engine_model(cfg)
    cfg.ssd_fixed_overhead_ms = 5.0
    with pytest.raises(ValueError, match="SSD engine cost model"):
        validate_engine_model(cfg)

    # configure_from_log and configure_hbm bind engine_state_ssd cleanly.
    log_text = "\n".join(
        f"EngineCore_DP{r} KVCOMPASS_LAYOUT {json.dumps(_layout(r, offload=True, ssd=True))}" for r in range(2)
    )
    base = Config(
        workers=2,
        gamma_ssd_ms_per_token=0.02,
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
    )
    bound = configure_from_log.generate_config(base, log_text)
    assert bound.engine_state_ssd is True and bound.engine_state_offload is True
    variants = configure_hbm.variants(bound, {r: _layout(r, offload=True, ssd=True) for r in range(2)})
    assert variants["observe"].engine_state_ssd is True
    assert variants["native_filtered"].engine_state_ssd is True


def test_shared_dram_and_ssd_belief_isolated_from_per_rank_hbm_belief(tmp_path):
    cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4, 8],
        affinity_enabled=True,
        cpu_enabled=True,
        cpu_scope="shared",
        gamma_ms_per_token=0.001,
        ssd_enabled=True,
        ssd_scope="shared",
        gamma_ssd_ms_per_token=0.012,
        ssd_fixed_overhead_ms=5.0,
        engine_state_enabled=True,
        engine_state_offload=True,
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
        belief_alpha=0.5,
    )
    discovery = Discovery(cfg, ExactIndex(2), require_layout=False)
    for r in range(2):
        discovery.heartbeat(r)
    # Prefix is in shared DRAM (and evicted from rank 0's HBM).
    discovery.apply(
        0,
        {
            "type": "BlockStored",
            "medium": "CPU",
            "group_idx": 0,
            "block_hashes": [b"d1", b"d2"],
            "parent_block_hash": None,
            "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "block_size": 4,
        },
    )
    policy = RouterPolicy(cfg, discovery)
    policy.metrics_at = time.monotonic()
    policy.metrics_error = None
    # Simulate rank 0 having degraded HBM belief while rank 1 is at 1.0.
    policy.belief = [0.5, 1.0]
    decision = policy.decide([1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert decision.matches == [8, 8]
    assert decision.tiers == [DRAM, DRAM]
    # Shared DRAM must NOT inherit per-rank HBM belief skew: both ranks score identically.
    assert decision.effective_belief == [1.0, 1.0]
    assert decision.scores_ms[0] == pytest.approx(decision.scores_ms[1])

    # Finishing a shared DRAM miss updates shared_belief[DRAM] without mutating per-rank HBM belief.
    policy.finish("req-dram", Decision(0, [8, 8], [DRAM, DRAM], [0.0, 0.0], [0.0, 0.0], 0.0, "kvcompass", [1.0, 1.0]), 0)
    assert policy.shared_belief[DRAM] == pytest.approx(0.5)
    assert policy.shared_belief[SSD] == pytest.approx(1.0)
    assert policy.belief == [0.5, 1.0]

    # Now add rank 1 local HBM hit; rank 0 stays shared DRAM, rank 1 uses its own per-rank HBM belief.
    discovery.apply(
        1,
        {
            "type": "BlockStored",
            "medium": "GPU",
            "group_idx": 0,
            "block_hashes": [b"d1", b"d2"],
            "parent_block_hash": None,
            "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "block_size": 4,
        },
    )
    mixed = policy.decide([1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert mixed.tiers == [DRAM, HBM]
    assert mixed.effective_belief == [pytest.approx(0.5), pytest.approx(1.0)]

    # Finishing an HBM request updates per-rank belief[1] without mutating shared DRAM/SSD belief.
    policy.finish("req-hbm", Decision(1, [8, 8], [DRAM, HBM], [0.0, 0.0], [0.0, 0.0], 0.0, "kvcompass", [0.5, 1.0]), 0)
    assert policy.belief == [0.5, pytest.approx(0.5)]
    assert policy.shared_belief[DRAM] == pytest.approx(0.5)

    # Verify InProcessRuntime snapshot exposes shared_belief cleanly.
    runtime = InProcessRuntime(cfg, tmp_path / "j.jsonl", tmp_path / "s.json", {}, mode="shadow")
    runtime.policy.shared_belief[DRAM] = 0.75
    runtime.policy.shared_belief[SSD] = 0.85
    snap = runtime.snapshot()
    assert snap["shared_belief"] == {"dram": 0.75, "ssd": 0.85}


def test_per_rank_dram_keeps_per_rank_belief_semantics():
    cfg = _cfg(offload=False, dram=True, ssd_scope="per_rank")
    cfg.belief_alpha = 0.5
    discovery = Discovery(cfg, ExactIndex(2), require_layout=False)
    for r in range(2):
        discovery.heartbeat(r)
    policy = RouterPolicy(cfg, discovery)
    policy.belief = [0.6, 1.0]
    policy.finish("req-local-dram", Decision(0, [8, 0], [DRAM, NONE], [0.0, 0.0], [0.0, 0.0], 0.0, "kvcompass", [0.6, 1.0]), 8)
    assert policy.belief[0] == pytest.approx(0.8)
    assert policy.shared_belief == {DRAM: 1.0, SSD: 1.0}


def test_tier_aware_admission_guards_admit_hbm_over_shared_dram_or_ssd():
    cfg = Config(
        workers=2,
        group_modes={0: "full"},
        cuts=[4, 8],
        affinity_enabled=True,
        cpu_enabled=True,
        cpu_scope="shared",
        gamma_ms_per_token=0.001,
        ssd_enabled=True,
        ssd_scope="shared",
        gamma_ssd_ms_per_token=0.012,
        ssd_fixed_overhead_ms=8.0,
        engine_state_enabled=True,
        engine_state_offload=True,
        beta_ms_per_token=[0.084, 0.084],
        network_ms=[0.0, 0.0],
        affinity_admission_enabled=True,
        affinity_max_inflight_skew=None,
        affinity_native_gain_guard=True,
    )
    # 1. Native gain guard: equal match length (20000), candidate=HBM vs native=SSD (saving +248ms).
    d_hbm_vs_ssd = dict(
        rank=1,
        matches=[20000, 20000],
        tiers=[SSD, HBM],
        effective_belief=[1.0, 1.0],
        queue_ms=[0.0, 50.0],
        capacity_price=0.0,
        scores_ms=[248.0, 50.0],
    )
    ev = native_gain_evidence(cfg, d_hbm_vs_ssd, {"rank": 0}, 20480)
    assert ev["gate"] is None
    assert ev["effective_gain_over_native_tokens"] == 0
    assert ev["estimated_cache_saving_gain_ms"] == pytest.approx(248.0)
    assert ev["estimated_net_saving_ms"] == pytest.approx(198.0)

    # Extra queue exceeding tier advantage is still rejected as no_native_latency_advantage.
    d_hbm_vs_dram_busy = dict(d_hbm_vs_ssd, tiers=[DRAM, HBM], queue_ms=[0.0, 50.0])
    ev_busy = native_gain_evidence(cfg, d_hbm_vs_dram_busy, {"rank": 0}, 20480)
    assert ev_busy["gate"] == "no_native_latency_advantage"
    assert ev_busy["estimated_cache_saving_gain_ms"] == pytest.approx(20.0)
    assert ev_busy["estimated_net_saving_ms"] == pytest.approx(-30.0)

    # Shallower HBM (10000 -> 840ms) beats deeper SSD (11000 -> 924 - 140 = 784ms).
    d_shallow_hbm = dict(
        rank=1,
        matches=[11000, 10000],
        tiers=[SSD, HBM],
        effective_belief=[1.0, 1.0],
        queue_ms=[0.0, 0.0],
        capacity_price=0.0,
        scores_ms=[100.0, 44.0],
    )
    assert native_gain_evidence(cfg, d_shallow_hbm, {"rank": 0}, 20480)["gate"] is None

    # Equal shared DRAM on both ranks -> no cache advantage, falls back to native for load balance.
    d_equal_dram = dict(d_hbm_vs_ssd, tiers=[DRAM, DRAM], queue_ms=[0.0, 0.0])
    assert native_gain_evidence(cfg, d_equal_dram, {"rank": 0}, 20480)["gate"] == "no_native_cache_advantage"

    # Asymmetric beta alone with equal HBM match must NOT pass cache advantage guard.
    cfg_asym = Config(**{**cfg.to_dict(), "beta_ms_per_token": [0.090, 0.080]})
    d_equal_hbm = dict(d_hbm_vs_ssd, tiers=[HBM, HBM], queue_ms=[0.0, 0.0])
    assert native_gain_evidence(cfg_asym, d_equal_hbm, {"rank": 0}, 20480)["gate"] == "no_native_cache_advantage"

    # 2. Native pressure guard: equal length HBM vs shared SSD passes cache check; equal DRAM fails.
    cfg_pressure = Config(
        **{
            **cfg.to_dict(),
            "affinity_native_gain_guard": False,
            "affinity_native_pressure_guard": True,
        }
    )
    policy = RouterPolicy(cfg_pressure, Discovery(cfg_pressure, ExactIndex(2)))
    native_view = {"rank": 0, "waiting": [0, 0], "kv_usage": [0.1, 0.1], "scores": [0.0, 0.0]}
    gate, detail = affinity_admission(
        policy,
        Decision(1, [20000, 20000], [SSD, HBM], [0.0, 0.0], [248.0, 0.0], 0.0, "kvcompass", [1.0, 1.0]),
        native_view,
        20480,
    )
    assert gate is None and detail["cache_saving_gain_over_native_ms"] == pytest.approx(248.0)
    gate_tie, _ = affinity_admission(
        policy,
        Decision(1, [20000, 20000], [DRAM, DRAM], [0.0, 0.0], [20.0, 20.0], 0.0, "kvcompass", [1.0, 1.0]),
        native_view,
        20480,
    )
    assert gate_tie == "no_native_cache_advantage"

    # 3. Reuse-only admission: HBM vs shared SSD passes; equal shared DRAM falls back.
    cfg_reuse = Config(
        **{
            **cfg.to_dict(),
            "affinity_native_gain_guard": False,
            "affinity_native_pressure_guard": False,
        }
    )
    policy_reuse = RouterPolicy(cfg_reuse, Discovery(cfg_reuse, ExactIndex(2)))
    gate_r, _ = affinity_admission(
        policy_reuse,
        Decision(1, [20000, 20000], [SSD, HBM], [0.0, 0.0], [248.0, 0.0], 0.0, "kvcompass", [1.0, 1.0]),
    )
    assert gate_r is None
    gate_r_tie, _ = affinity_admission(
        policy_reuse,
        Decision(1, [20000, 20000], [DRAM, DRAM], [0.0, 0.0], [20.0, 20.0], 0.0, "kvcompass", [1.0, 1.0]),
    )
    assert gate_r_tie == "no_cache_advantage"


def test_configure_from_log_pool_beta_averages_homogeneous_ranks(tmp_path):
    base = Config(
        workers=4,
        beta_ms_per_token=[0.08825, 0.08445, 0.08173, 0.08319],
        network_ms=[0.0] * 4,
        gamma_ms_per_token=0.000855,
        gamma_ssd_ms_per_token=0.011463,
        ssd_fixed_overhead_ms=7.6,
    )
    pooled = configure_from_log.pool_beta(base)
    expected = (0.08825 + 0.08445 + 0.08173 + 0.08319) / 4
    assert pooled.beta_ms_per_token == [pytest.approx(expected)] * 4
    assert len(set(pooled.beta_ms_per_token)) == 1

    # CLI --pool-beta works end-to-end on a 3-tier offload layout log.
    base_path = tmp_path / "base.json"
    log_path = tmp_path / "layout.log"
    out_path = tmp_path / "bound.json"
    base_raw = Config(
        workers=2,
        beta_ms_per_token=[0.088, 0.082],
        network_ms=[0.0, 0.0],
    )
    base_path.write_text(json.dumps(base_raw.to_dict()), encoding="utf-8")
    layouts = []
    for r in range(2):
        lay = _layout(r, offload=True, ssd=True)
        lay["engine_state_offload_tiers"] = True
        layouts.append(f"EngineCore_DP{r} KVCOMPASS_LAYOUT {json.dumps(lay)}")
    log_path.write_text("\n".join(layouts), encoding="utf-8")

    import os
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "configure_from_log.py"),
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
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert str(out_path) in proc.stdout
    loaded = Config.load(out_path)
    assert loaded.beta_ms_per_token == [pytest.approx(0.085), pytest.approx(0.085)]
    assert loaded.engine_state_offload_tiers is True
    assert loaded.cpu_scope == "shared" and loaded.ssd_scope == "shared"
