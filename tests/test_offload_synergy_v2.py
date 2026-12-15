"""Unit and end-to-end tests for offload synergy v2 upgrades:
1. HBM Residency Stickiness / Cross-Tier Demotion Protection
2. Hot/Cold Soft PD Separation + Decode Context & Remaining-Work Makespan Balancing
3. Exact HBM Page-Capacity Admission + Soft Prefix Home Partitioning
"""

import copy
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_active import dispatch_rows
from test_completion_reservation import script
from test_discovery import metrics
from test_engine_state import DirectClient, layout
from test_inprocess import batch, request, source_type
from test_tier_chain import put

from kvcompass_ascend.active import affinity_admission
from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_state import EngineRegistry, layout_contract
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.hbm_capacity import (
    ActivePrefixTracker,
    blocks_for_sequence,
    estimate_hbm_capacity,
    hbm_capacity_veto,
)
from kvcompass_ascend.index import DRAM, HBM, NONE
from kvcompass_ascend.inflight_coalesce import prefix_checkpoints
from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.native_gain import check_coalesced_rank, native_gain_evidence
from kvcompass_ascend.prefix_home import SoftPrefixHomer, prefix_home_anchor
from kvcompass_ascend.vllm_plugin import install

configure = script("configure_from_log")
audit = script("audit_execution_path").assess


def _hybrid_layout(rank, epoch, *, workers=4, pool_blocks=2040, block_size=384, ssd=True):
    rec = layout(rank, epoch)
    rec["global_dp_size"] = workers
    rec["capacity"] = {"num_blocks": pool_blocks}
    rec["runtime_limits"] = {"max_model_len": 262144, "max_num_batched_tokens": 4096}
    rec["groups"] = [
        {"group_idx": 0, "kind": "full_attention", "block_size": block_size, "layers": ["a0"]},
        {"group_idx": 1, "kind": "mamba", "block_size": block_size, "layers": ["m1"]},
        {"group_idx": 2, "kind": "mamba", "block_size": block_size, "layers": ["m2"]},
        {"group_idx": 3, "kind": "mamba", "block_size": block_size, "layers": ["m3"]},
    ]
    rec["cache_geometry"] = {
        "hash_block_size": block_size,
        "scheduler_block_size": block_size,
        "hit_alignment_tokens": block_size,
    }
    rec.update(
        sparse_event_adapter=True,
        engine_state_enabled=True,
        engine_state_offload=True,
        engine_state_offload_tiers=True,
        engine_state_ssd=ssd,
    )
    return rec


def _shared_offload_cfg(
    *,
    workers=4,
    pool_blocks=2040,
    block_size=384,
    beta=0.085,
    gamma=0.000855,
    gamma_ssd=0.011463,
    ssd_overhead=7.6,
    ssd=True,
    stickiness=0.0,
    throughput_mode="off",
    capacity_guard=False,
    capacity_headroom=0.05,
    soft_prefix_home=False,
    soft_prefix_home_max_skew=1,
    conditional_reload=False,
):
    rec = _hybrid_layout(0, "e0", workers=workers, pool_blocks=pool_blocks, block_size=block_size, ssd=ssd)
    cfg = Config(
        workers=workers,
        group_modes={0: "full", 1: "checkpoint", 2: "checkpoint", 3: "checkpoint"},
        cuts=[block_size, block_size * 4, block_size * 16, block_size * 64],
        cut_mode="observed",
        affinity_enabled=True,
        engine_state_enabled=True,
        engine_state_offload=True,
        cpu_enabled=True,
        cpu_scope="shared",
        ssd_enabled=ssd,
        ssd_scope="shared" if ssd else "per_rank",
        engine_contract=layout_contract(rec),
        beta_ms_per_token=[beta] * workers,
        gamma_ms_per_token=gamma,
        gamma_ssd_ms_per_token=gamma_ssd if ssd else 0.0,
        ssd_fixed_overhead_ms=ssd_overhead if ssd else 0.0,
        network_ms=[0.0] * workers,
        affinity_conditional_reload=conditional_reload,
    )
    configure.apply_admission(cfg, "native_ttft", balance_equal_cache=True)
    cfg.affinity_hbm_stickiness_ratio = stickiness
    cfg.affinity_throughput_mode = throughput_mode
    cfg.affinity_hbm_capacity_guard = capacity_guard
    cfg.affinity_hbm_capacity_headroom = capacity_headroom
    cfg.affinity_soft_prefix_home = soft_prefix_home
    cfg.affinity_soft_prefix_home_max_skew = soft_prefix_home_max_skew
    cfg.validate()
    return cfg


def _view(native, *, workers=4, waiting=None, running=None, kv_usage=None, inflight=None, scores=None):
    return dict(
        rank=native,
        waiting=list(waiting) if waiting is not None else [0] * workers,
        running=list(running) if running is not None else [8] * workers,
        kv_usage=list(kv_usage) if kv_usage is not None else [0.4] * workers,
        inflight=list(inflight) if inflight is not None else [8] * workers,
        scores=list(scores) if scores is not None else [8] * workers,
    )


def _quote(cfg, *, hbm=0, dram=0, ssd=0, bh=1.0, bd=1.0, bs=1.0, shared_floor_hbm=0):
    ed = dram * bd
    es = ssd * bs
    eh = hbm * bh if hbm else (shared_floor_hbm * bh if shared_floor_hbm and cfg.affinity_conditional_reload else 0.0)
    reload_ms = (cfg.gamma_ms_per_token * ed if ed else 0.0) + (
        cfg.ssd_fixed_overhead_ms + cfg.gamma_ssd_ms_per_token * es if es else 0.0
    )
    return dict(
        hbm=hbm,
        dram=dram,
        ssd=ssd,
        expected_tokens=eh + ed + es,
        expected_dram=ed,
        expected_ssd=es,
        reload_ms=reload_ms,
        shared_floor_hbm=shared_floor_hbm,
    )


# ---------------------------------------------------------------------------
# 1. Configuration validation & canonical fingerprint preservation
# ---------------------------------------------------------------------------


def test_config_validation_and_canonical_fingerprint(tmp_path):
    base = _shared_offload_cfg()
    base_fp = base.fingerprint()
    raw = base.to_dict()
    for field in (
        "affinity_hbm_stickiness_ratio",
        "affinity_hbm_capacity_guard",
        "affinity_hbm_capacity_headroom",
        "affinity_soft_prefix_home",
        "affinity_soft_prefix_home_max_skew",
    ):
        assert field not in raw

    upgraded = _shared_offload_cfg(
        stickiness=0.15,
        throughput_mode="pd_balanced",
        capacity_guard=True,
        capacity_headroom=0.08,
        soft_prefix_home=True,
        soft_prefix_home_max_skew=2,
        conditional_reload=True,
    )
    assert upgraded.fingerprint() != base_fp
    path = tmp_path / "synergy.json"
    path.write_text(json.dumps(upgraded.to_dict(), indent=2), encoding="utf-8")
    loaded = Config.load(path)
    assert loaded.fingerprint() == upgraded.fingerprint()
    assert loaded.affinity_hbm_stickiness_ratio == pytest.approx(0.15)
    assert loaded.affinity_throughput_mode == "pd_balanced"
    assert loaded.affinity_hbm_capacity_guard is True
    assert loaded.affinity_hbm_capacity_headroom == pytest.approx(0.08)
    assert loaded.affinity_soft_prefix_home is True
    assert loaded.affinity_soft_prefix_home_max_skew == 2

    # Resetting restores exact original fingerprint.
    restored = replace(
        loaded,
        affinity_hbm_stickiness_ratio=0.0,
        affinity_throughput_mode="off",
        affinity_hbm_capacity_guard=False,
        affinity_hbm_capacity_headroom=0.05,
        affinity_soft_prefix_home=False,
        affinity_soft_prefix_home_max_skew=1,
        affinity_conditional_reload=False,
    )
    assert restored.fingerprint() == base_fp


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(affinity_hbm_stickiness_ratio=-0.01),
        dict(affinity_hbm_stickiness_ratio=0.5),
        dict(affinity_hbm_stickiness_ratio=0.8),
        dict(affinity_hbm_capacity_headroom=0.08, affinity_hbm_capacity_guard=False),
        dict(affinity_hbm_capacity_headroom=0.6, affinity_hbm_capacity_guard=True),
        dict(affinity_soft_prefix_home_max_skew=2, affinity_soft_prefix_home=False),
        dict(affinity_soft_prefix_home_max_skew=-1, affinity_soft_prefix_home=True),
        dict(affinity_throughput_mode="pd_invalid"),
    ],
)
def test_invalid_synergy_config_values_rejected(kwargs):
    cfg = _shared_offload_cfg()
    with pytest.raises(ValueError):
        replace(cfg, **kwargs).validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(affinity_hbm_stickiness_ratio=0.15),
        dict(affinity_throughput_mode="pd_balanced"),
        dict(affinity_throughput_mode="pd_observe"),
        dict(affinity_hbm_capacity_guard=True),
        dict(affinity_soft_prefix_home=True, workers=1, beta_ms_per_token=[0.1], network_ms=[0.0]),
    ],
)
def test_reject_shared_or_admission_switches_out_of_scope(cfg, kwargs):
    with pytest.raises(ValueError):
        replace(cfg, **kwargs).validate()


# ---------------------------------------------------------------------------
# 2. Upgrade 1: HBM Residency Stickiness / Cross-Tier Demotion Protection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ssd", [True, False])
def test_hbm_stickiness_protects_local_hbm_and_yields_to_real_queue(ssd):
    prompt = 32768
    hit = 20000
    cfg_old = _shared_offload_cfg(ssd=ssd, stickiness=0.0)
    cfg_sticky = _shared_offload_cfg(ssd=ssd, stickiness=0.15)

    # Rank 0 holds 20K local HBM; ranks 1/2/3 hold 20K shared DRAM.
    quotes = [_quote(cfg_sticky, hbm=hit)] + [_quote(cfg_sticky, dram=hit) for _ in range(3)]
    dec = dict(
        rank=0,
        matches=[hit] * 4,
        tiers=[HBM, DRAM, DRAM, DRAM],
        effective_belief=[1.0] * 4,
        queue_ms=[150.0, 20.0, 10.0, 80.0],
        scores_ms=[1170.0, 1057.1, 1047.1, 1117.1],
        tier_quotes=quotes,
    )
    nv = _view(1, kv_usage=[0.4, 0.5, 0.4, 0.4])

    # Baseline (no stickiness): 17.1ms DRAM reload < 130ms queue noise -> abandons HBM to Rank 2!
    ev_old = native_gain_evidence(cfg_old, dec, nv, prompt, prefill_work_ms=dec["queue_ms"])
    assert ev_old["gate"] is None
    assert ev_old["rank_gates"][0] == "no_native_latency_advantage"
    assert ev_old["candidate_rank"] == 2

    # With HBM stickiness=0.15: Rank 0 protected against 130ms noise (~382ms protection at kv=0.5).
    ev_new = native_gain_evidence(cfg_sticky, dec, nv, prompt, prefill_work_ms=dec["queue_ms"])
    assert ev_new["gate"] is None
    assert ev_new["candidate_rank"] == 0
    assert ev_new["hbm_stickiness_penalty_ms"][0] == 0.0
    assert ev_new["hbm_stickiness_penalty_ms"][1] == pytest.approx(0.15 * 0.085 * hit * 1.5)
    assert ev_new["effective_net_saving_ms"] > 0

    # Under a genuine heavy queue (600ms > stickiness + reload), Rank 0 yields to shared DRAM on Rank 2.
    dec_busy = dict(dec, queue_ms=[600.0, 20.0, 10.0, 80.0])
    ev_busy = native_gain_evidence(cfg_sticky, dec_busy, nv, prompt, prefill_work_ms=dec_busy["queue_ms"])
    assert ev_busy["rank_gates"][0] == "no_native_latency_advantage"
    assert ev_busy["gate"] is None and ev_busy["candidate_rank"] == 2


def test_hbm_stickiness_composes_with_conditional_reload_and_never_prefers_cold():
    prompt = 32768
    hit = 20000
    cfg = _shared_offload_cfg(stickiness=0.15, conditional_reload=True)
    # Rank 0 has 20K local HBM at belief=0.8 backed by shared DRAM (4K expected DRAM fallback);
    # Rank 1 (native) has pure 20K shared DRAM; Rank 2 is cold.
    q0 = dict(
        hbm=0,
        dram=hit,
        ssd=0,
        expected_tokens=float(hit),
        expected_dram=4000.0,
        expected_ssd=0.0,
        reload_ms=cfg.gamma_ms_per_token * 4000.0,
        shared_floor_hbm=hit,
    )
    q1 = _quote(cfg, dram=hit)
    q2 = _quote(cfg)
    dec = dict(
        rank=0,
        matches=[hit, hit, 0, 0],
        tiers=[DRAM, DRAM, NONE, NONE],
        effective_belief=[1.0, 1.0, 1.0, 1.0],
        queue_ms=[150.0, 20.0, 0.0, 0.0],
        scores_ms=[1200.0, 1100.0, 2785.0, 2785.0],
        tier_quotes=[q0, q1, q2, q2],
    )
    nv = _view(1, kv_usage=[0.5, 0.5, 0.0, 0.0])
    ev = native_gain_evidence(cfg, dec, nv, prompt, prefill_work_ms=dec["queue_ms"])
    assert ev["gate"] is None and ev["candidate_rank"] == 0
    # Penalty on Rank 0 is only on the 4K expected fallback DRAM tokens, not all 20K.
    assert ev["hbm_stickiness_penalty_ms"][0] == pytest.approx(0.15 * 0.085 * 4000.0 * 1.5)

    # Verify shared DRAM STILL decisively beats cold prefill (native=2 is cold).
    nv_cold = _view(2, kv_usage=[0.5, 0.9, 0.0, 0.0])
    dec_dram_only = dict(
        dec,
        matches=[0, hit, 0, 0],
        tiers=[NONE, DRAM, NONE, NONE],
        queue_ms=[0.0, 20.0, 0.0, 0.0],
        tier_quotes=[q2, q1, q2, q2],
    )
    ev_dram = native_gain_evidence(cfg, dec_dram_only, nv_cold, prompt, prefill_work_ms=dec_dram_only["queue_ms"])
    assert ev_dram["gate"] is None and ev_dram["candidate_rank"] == 1


# ---------------------------------------------------------------------------
# 3. Upgrade 2: Hot/Cold Soft PD Separation + Decode Context & 512-Output Makespan
# ---------------------------------------------------------------------------


def test_pd_balanced_protects_hot_hbm_hit_unlike_legacy_active_ct():
    prompt = 32768
    hit = 24576  # 75% hit, 8K residual (25% cold_fraction)
    cfg_ct = _shared_offload_cfg(throughput_mode="active", stickiness=0.0)
    cfg_pd = _shared_offload_cfg(throughput_mode="pd_balanced", stickiness=0.15)

    quotes = [_quote(cfg_pd, hbm=hit)] + [_quote(cfg_pd, dram=hit) for _ in range(3)]
    dec = dict(
        rank=0,
        matches=[hit] * 4,
        tiers=[HBM, DRAM, DRAM, DRAM],
        effective_belief=[1.0] * 4,
        queue_ms=[0.0, 0.0, 0.0, 0.0],
        scores_ms=[696.0, 717.0, 717.0, 717.0],
        tier_quotes=quotes,
    )
    # Rank 0 (HBM holder) has slightly more decodes (10) than native Rank 1 (6).
    nv = _view(1, inflight=[10, 6, 8, 8], running=[10, 6, 8, 8], kv_usage=[0.5, 0.5, 0.5, 0.5])
    decodes = [10, 6, 8, 8]

    ev_ct = native_gain_evidence(cfg_ct, dec, nv, prompt, prefill_work_ms=[0.0] * 4, decode_counts=decodes)
    assert ev_ct["rank_gates"][0] == "decode_pressure"
    assert ev_ct["gate"] == "decode_pressure"

    ev_pd = native_gain_evidence(
        cfg_pd,
        dec,
        nv,
        prompt,
        prefill_work_ms=[0.0] * 4,
        decode_counts=decodes,
        decode_context_tokens=[d * 32768 for d in decodes],
        decode_remaining_tokens=[d * 256 for d in decodes],
        total_remaining_output_tokens=[d * 256 for d in decodes],
        remaining_output_complete=[True] * 4,
    )
    assert ev_pd["gate"] is None
    assert ev_pd["candidate_rank"] == 0
    assert ev_pd["candidate_basis"] == "cache"


def test_pd_balanced_steers_32k_cold_prefill_away_from_heavy_decode_rank():
    prompt = 32768
    cfg = _shared_offload_cfg(throughput_mode="pd_balanced", stickiness=0.15)
    q_cold = _quote(cfg)
    dec = dict(
        rank=0,
        matches=[0] * 4,
        tiers=[NONE] * 4,
        effective_belief=[1.0] * 4,
        queue_ms=[0.0, 200.0, 0.0, 0.0],
        scores_ms=[2785.0, 2985.0, 2785.0, 2785.0],
        tier_quotes=[q_cold] * 4,
    )
    # Native Rank 0 has 10 active decodes and 0 prefill queue;
    # Rank 1 has only 4 active decodes and a small 200ms prefill queue.
    nv = _view(0, inflight=[10, 6, 8, 8], running=[10, 6, 8, 8])
    decodes = [10, 4, 8, 8]
    ev = native_gain_evidence(
        cfg,
        dec,
        nv,
        prompt,
        prefill_work_ms=dec["queue_ms"],
        decode_counts=decodes,
    )
    assert ev["gate"] is None
    assert ev["candidate_rank"] == 1
    assert ev["candidate_basis"] == "pd_balance"
    assert 1 in ev["throughput"]["pd_admitted"]


def test_pd_balanced_balances_32k_context_and_512_output_remaining_makespan():
    prompt = 32768
    cfg = _shared_offload_cfg(throughput_mode="pd_balanced", stickiness=0.15)
    q_cold = _quote(cfg)
    dec = dict(
        rank=0,
        matches=[0] * 4,
        tiers=[NONE] * 4,
        effective_belief=[1.0] * 4,
        queue_ms=[0.0] * 4,
        scores_ms=[2785.0] * 4,
        tier_quotes=[q_cold] * 4,
    )
    # C32 steady state: all 4 DP ranks have identical inflight=8 and decode_counts=8 and prefill_work_ms=0.
    nv = _view(0, inflight=[8, 8, 8, 8], running=[8, 8, 8, 8])
    decodes = [8, 8, 8, 8]

    # Case A: Context length asymmetry -> steers to Rank 2 (8x8K vs 8x32K).
    ev_ctx = native_gain_evidence(
        cfg,
        dec,
        nv,
        prompt,
        prefill_work_ms=[0.0] * 4,
        decode_counts=decodes,
        decode_context_tokens=[8 * 32768, 8 * 24576, 8 * 8192, 8 * 24576],
    )
    assert ev_ctx["gate"] is None
    assert ev_ctx["candidate_rank"] == 2
    assert ev_ctx["candidate_basis"] == "pd_balance"

    # Case B: Fixed 512 output remaining-work tail makespan asymmetry -> steers to nearly-done Rank 3.
    ev_rem = native_gain_evidence(
        cfg,
        dec,
        nv,
        prompt,
        prefill_work_ms=[0.0] * 4,
        decode_counts=decodes,
        decode_context_tokens=[8 * 32768] * 4,
        decode_remaining_tokens=[3840, 2800, 2400, 480],
        total_remaining_output_tokens=[3840, 2800, 2400, 480],
        remaining_output_complete=[True] * 4,
    )
    assert ev_rem["gate"] is None
    assert ev_rem["candidate_rank"] == 3
    assert ev_rem["candidate_basis"] == "pd_balance"
    assert ev_rem["throughput"]["decode_weight"][3] < ev_rem["throughput"]["decode_weight"][0]

    # Case C: Incomplete max_tokens safely falls back without error (all weights tied -> stays native).
    ev_incomp = native_gain_evidence(
        cfg,
        dec,
        nv,
        prompt,
        prefill_work_ms=[0.0] * 4,
        decode_counts=decodes,
        decode_context_tokens=[8 * 32768] * 4,
        decode_remaining_tokens=[3840, 2800, 2400, 480],
        total_remaining_output_tokens=[3840, 2800, 2400, 480],
        remaining_output_complete=[True, True, False, True],
    )
    assert ev_incomp["gate"] == "native_already_best"

    # Case D: All idle -> no spurious override.
    nv_idle = _view(0, inflight=[0] * 4, running=[0] * 4)
    ev_idle = native_gain_evidence(
        cfg, dec, nv_idle, prompt, prefill_work_ms=[0.0] * 4, decode_counts=[0] * 4
    )
    assert ev_idle["gate"] == "native_already_best"


def test_pd_balanced_never_admits_capacity_full_peer():
    prompt = 32768
    cfg = _shared_offload_cfg(
        pool_blocks=700,
        throughput_mode="pd_balanced",
        capacity_guard=True,
        capacity_headroom=0.05,
    )
    q_cold = _quote(cfg)
    dec = dict(
        rank=0,
        matches=[0] * 4,
        tiers=[NONE] * 4,
        effective_belief=[1.0] * 4,
        queue_ms=[0.0] * 4,
        scores_ms=[2785.0] * 4,
        tier_quotes=[q_cold] * 4,
    )
    # Rank 1 has fewer decodes (2 vs 10) but is nearly full in HBM (kv_usage=0.92).
    nv = _view(0, inflight=[10, 2, 10, 10], running=[10, 2, 10, 10], kv_usage=[0.45, 0.92, 0.45, 0.45])
    ev = native_gain_evidence(
        cfg,
        dec,
        nv,
        prompt,
        prefill_work_ms=[0.0] * 4,
        decode_counts=[10, 2, 10, 10],
        output_tokens=512,
    )
    assert 1 not in ev["throughput"]["pd_admitted"]
    assert ev["gate"] == "native_already_best"


# ---------------------------------------------------------------------------
# 4. Upgrade 3A: Exact HBM Page-Capacity Admission
# ---------------------------------------------------------------------------


def test_hbm_capacity_guard_9b_admit_and_27b_preemption_protection():
    prompt = 32768
    output = 512

    # 9B pool (2040 blocks, block_size=384, 1 full + 3 mamba): 32K+512 requires 87 + 6 = 93 blocks.
    cfg_9b_legacy = _shared_offload_cfg(pool_blocks=2040, capacity_guard=False)
    cfg_9b_cap = _shared_offload_cfg(pool_blocks=2040, capacity_guard=True, capacity_headroom=0.05)
    assert blocks_for_sequence(cfg_9b_cap.engine_contract["groups"], prompt, output) == 93

    q_hit = _quote(cfg_9b_cap, hbm=24576)
    q_dram = _quote(cfg_9b_cap, dram=24576)
    dec = dict(
        rank=0,
        matches=[24576] * 4,
        tiers=[HBM, DRAM, DRAM, DRAM],
        effective_belief=[1.0] * 4,
        queue_ms=[0.0] * 4,
        scores_ms=[696.0, 717.0, 717.0, 717.0],
        tier_quotes=[q_hit, q_dram, q_dram, q_dram],
    )

    # At kv_usage=0.65, waiting=1 on Rank 0: ~520 spare blocks remain (>= 102 margin).
    # Legacy kv_usage > 0.5 vetoes it; exact capacity guard ADMITS it!
    nv_mid = _view(1, waiting=[1, 0, 0, 0], running=[8, 8, 8, 8], kv_usage=[0.65, 0.30, 0.30, 0.30], scores=[10, 8, 8, 8])
    ev_leg = native_gain_evidence(cfg_9b_legacy, dec, nv_mid, prompt, output_tokens=output)
    assert ev_leg["rank_gates"][0] == "kv_pressure"

    ev_cap = native_gain_evidence(
        cfg_9b_cap,
        dec,
        nv_mid,
        prompt,
        output_tokens=output,
        prefill_counts=[1, 0, 0, 0],
        prefill_prompt_tokens=[32768, 0, 0, 0],
    )
    assert ev_cap["gate"] is None and ev_cap["candidate_rank"] == 0
    assert ev_cap["hbm_capacity"]["spare_blocks"][0] > ev_cap["hbm_capacity"]["safety_margin"]

    # At kv_usage=0.90, waiting=2 on Rank 0: negative spare blocks -> VETOED!
    nv_full = _view(1, waiting=[2, 0, 0, 0], running=[8, 8, 8, 8], kv_usage=[0.90, 0.30, 0.30, 0.30], scores=[15, 8, 8, 8])
    ev_full = native_gain_evidence(
        cfg_9b_cap,
        dec,
        nv_full,
        prompt,
        output_tokens=output,
        prefill_counts=[2, 0, 0, 0],
        prefill_prompt_tokens=[65536, 0, 0, 0],
    )
    assert ev_full["rank_gates"][0] == "hbm_capacity"
    assert ev_full["hbm_capacity"]["spare_blocks"][0] < 0

    # Tight 27B pool (700 blocks): kv_usage=0.88, waiting=0, running=12 -> legacy MISSES it, capacity guard VETOES!
    cfg_27b_legacy = _shared_offload_cfg(pool_blocks=700, capacity_guard=False)
    cfg_27b_cap = _shared_offload_cfg(pool_blocks=700, capacity_guard=True, capacity_headroom=0.05)
    nv_27b = _view(
        1,
        waiting=[0, 0, 0, 0],
        running=[12, 8, 8, 8],
        inflight=[12, 8, 8, 8],
        kv_usage=[0.88, 0.45, 0.45, 0.45],
        scores=[12, 8, 8, 8],
    )
    assert native_gain_evidence(cfg_27b_legacy, dec, nv_27b, prompt, output_tokens=output)["gate"] is None
    ev_27b = native_gain_evidence(cfg_27b_cap, dec, nv_27b, prompt, output_tokens=output)
    assert ev_27b["rank_gates"][0] == "hbm_capacity"

    # When ALL ranks are tight and Rank 0 actually has MORE spare blocks than native, allow move to safer Rank 0.
    nv_safer = _view(
        1,
        waiting=[0, 0, 0, 0],
        running=[12, 12, 12, 12],
        inflight=[12, 12, 12, 12],
        kv_usage=[0.86, 0.92, 0.92, 0.92],
        scores=[12, 12, 12, 12],
    )
    ev_safer = native_gain_evidence(cfg_27b_cap, dec, nv_safer, prompt, output_tokens=output)
    assert ev_safer["gate"] is None and ev_safer["candidate_rank"] == 0

    # Plain native_pressure (without native_ttft) also honors hbm_capacity_guard.
    cfg_np = _shared_offload_cfg(pool_blocks=700, capacity_guard=True)
    configure.apply_admission(cfg_np, "native_pressure")
    cfg_np.affinity_hbm_capacity_guard = True
    cfg_np.validate()
    fake_policy = SimpleNamespace(
        cfg=cfg_np,
        native_inflight=[12, 8, 8, 8],
        phase_load={"prefill_counts": [0] * 4, "prefill_prompt_tokens": [0] * 4},
        unhealthy_until=[0.0] * 4,
    )
    fake_dec = SimpleNamespace(
        rank=0,
        matches=[24576, 24576, 24576, 24576],
        effective_belief=[1.0] * 4,
        reload_ms=lambda c, r: 0.0 if r == 0 else 21.0,
    )
    gate, detail = affinity_admission(fake_policy, fake_dec, nv_27b, prompt, output_tokens=output)
    assert gate == "hbm_capacity" and "hbm_capacity" in detail

    # Graceful None fallback when contract omits pool_blocks.
    cfg_no_pool = replace(cfg_9b_cap, engine_contract=None)
    assert estimate_hbm_capacity(cfg_no_pool, nv_mid, prompt, output_tokens=output) is None
    assert hbm_capacity_veto(None, 0, 1) is False

    # check_coalesced_rank honors both hbm_capacity_guard and pd_balanced decode cost.
    cap_plan = estimate_hbm_capacity(cfg_27b_cap, nv_27b, prompt, output_tokens=output)
    assert check_coalesced_rank(cfg_27b_cap, nv_27b, 0, [100.0, 200.0, 200.0, 200.0], capacity_plan=cap_plan) == (
        "coalesce_hbm_capacity",
        None,
    )
    cfg_pd = _shared_offload_cfg(throughput_mode="pd_balanced", capacity_guard=True)
    ok_plan = estimate_hbm_capacity(cfg_pd, nv_mid, prompt, output_tokens=output)
    assert check_coalesced_rank(
        cfg_pd,
        nv_mid,
        0,
        [100.0, 200.0, 200.0, 200.0],
        throughput=dict(available=True, cost_ms=[350.0, 300.0, 300.0, 300.0]),
        capacity_plan=ok_plan,
    ) == ("coalesce_decode_pressure", 100.0)
    assert check_coalesced_rank(
        cfg_pd,
        nv_mid,
        0,
        [100.0, 200.0, 200.0, 200.0],
        throughput=dict(available=True, cost_ms=[250.0, 300.0, 300.0, 300.0]),
        capacity_plan=ok_plan,
    ) == (None, 100.0)


# ---------------------------------------------------------------------------
# 5. Upgrade 3B: Soft Prefix Home Partitioning
# ---------------------------------------------------------------------------


def test_soft_prefix_home_anchor_length_invariance_and_guards():
    ns = "test:ns"
    block = 384
    shared_prefix = list(range(1, 16000))
    prompt_a = shared_prefix + list(range(50000, 58000))  # 24K
    prompt_b = shared_prefix + list(range(90000, 110000))  # 36K
    anchor_a = prefix_home_anchor(prompt_a, ns, block, min_blocks=4, anchor_blocks=8)
    anchor_b = prefix_home_anchor(prompt_b, ns, block, min_blocks=4, anchor_blocks=8)
    assert anchor_a == anchor_b and anchor_a[0] == 8 * block

    # Reusing coalesce checkpoints returns identical digest.
    cps = prefix_checkpoints(prompt_a, ns, block, min_blocks=4)
    assert prefix_home_anchor(prompt_a, ns, block, min_blocks=4, anchor_blocks=8, checkpoints=cps) == anchor_a

    # Short prompt below min_blocks returns None.
    assert prefix_home_anchor(list(range(100)), ns, block, min_blocks=4, anchor_blocks=8) is None

    cfg = _shared_offload_cfg(
        stickiness=0.15,
        throughput_mode="pd_balanced",
        capacity_guard=True,
        soft_prefix_home=True,
        soft_prefix_home_max_skew=1,
    )
    homer = SoftPrefixHomer(4, block, min_blocks=4, anchor_blocks=8, max_skew=1)
    home = homer.home_rank(anchor_a[1])
    native = (home + 1) % 4
    nv = _view(native, inflight=[8] * 4, running=[8] * 4, kv_usage=[0.4] * 4)
    tp_equal = dict(available=True, cost_ms=[3000.0] * 4)

    # Equal cold tie -> routes to home rank.
    res = homer.recommend(
        anchor_a,
        nv,
        cfg=cfg,
        prefill_work_ms=[0.0] * 4,
        throughput=tp_equal,
        external_tokens=0.0,
    )
    assert res["reason"] == "eligible" and res["candidate_rank"] == home

    # Already on home -> no override.
    nv_home = _view(home, inflight=[8] * 4, running=[8] * 4)
    assert homer.recommend(anchor_a, nv_home, cfg=cfg, prefill_work_ms=[0.0] * 4, throughput=tp_equal)["reason"] == "already_home"

    # Unhealthy home -> rejected.
    assert homer.recommend(anchor_a, nv, cfg=cfg, unhealthy_ranks={home}, prefill_work_ms=[0.0] * 4, throughput=tp_equal)["reason"] == "home_unhealthy"

    # Inflight skew > max_skew (2 > 1) -> rejected.
    nv_skew = _view(native, inflight=[8] * 4, running=[8] * 4)
    nv_skew["inflight"][home] = 10
    assert homer.recommend(anchor_a, nv_skew, cfg=cfg, prefill_work_ms=[0.0] * 4, throughput=tp_equal)["reason"] == "home_inflight_skew"

    # Extra prefill queue on home -> rejected.
    work = [0.0] * 4
    work[home] = 100.0
    assert homer.recommend(anchor_a, nv, cfg=cfg, prefill_work_ms=work, throughput=tp_equal)["reason"] == "home_prefill_queue"

    # Cold prompt with slightly higher decode cost on home (50ms) -> rejected (zero tolerance for cold!).
    costs = [3000.0] * 4
    costs[home] = 3050.0
    tp_hot = dict(available=True, cost_ms=costs)
    assert homer.recommend(anchor_a, nv, cfg=cfg, prefill_work_ms=[0.0] * 4, throughput=tp_hot, external_tokens=0.0)["reason"] == "home_decode_pressure"

    # Shared-DRAM reload (20K external tokens) with same 50ms decode cost delta -> ACCEPTED (50 <= 0.5*0.15*0.085*20000=127.5ms)!
    res_dram = homer.recommend(
        anchor_a,
        nv,
        cfg=cfg,
        prefill_work_ms=[0.0] * 4,
        throughput=tp_hot,
        external_tokens=20000.0,
    )
    assert res_dram["reason"] == "eligible" and res_dram["candidate_rank"] == home

    # Tight HBM capacity on home -> rejected.
    cap_plan = dict(safety_margin=100, spare_blocks=[500] * 4)
    cap_plan["spare_blocks"][home] = 20
    assert homer.recommend(anchor_a, nv, cfg=cfg, prefill_work_ms=[0.0] * 4, throughput=tp_equal, capacity_plan=cap_plan)["reason"] == "home_hbm_capacity"


# ---------------------------------------------------------------------------
# 6. End-to-End InProcessRuntime + audit_execution_path + pd_observe + CLI
# ---------------------------------------------------------------------------


async def _bootstrap_4dp_runtime(tmp_path, cfg, *, coalesce=True):
    state = InProcessRuntime(
        cfg,
        tmp_path / "j.jsonl",
        tmp_path / "s.json",
        {},
        mode="active",
        budget_ms=1000,
        inflight_coalesce=coalesce,
        inflight_coalesce_block=384,
        inflight_coalesce_min_blocks=4,
    )
    state.policy.update_metrics(metrics(cfg.workers))
    cls = source_type()
    install(cls, lambda *args: state)
    client = cls()
    client.core_engines = [bytes([r, 0]) for r in range(cfg.workers)]
    client.engine_ranks_managed = list(range(cfg.workers))
    client.lb_engines = [[0, 0, 0.2] for _ in range(cfg.workers)]
    for e in client.core_engines:
        client.engine_inflight.setdefault(e, 0)
    for r in range(cfg.workers):
        rec = _hybrid_layout(
            r,
            f"epoch-{r}",
            workers=cfg.workers,
            pool_blocks=cfg.engine_contract["pool_blocks"],
            block_size=384,
            ssd=cfg.ssd_enabled,
        )
        registry = EngineRegistry(rec)
        await EngineStateSubscriber(cfg, state.discovery, r, client=DirectClient(registry)).restore()
    return client, state


async def test_end_to_end_32k_512_runtime_synergy_and_audit(tmp_path):
    cfg = _shared_offload_cfg(
        workers=4,
        pool_blocks=2040,
        stickiness=0.15,
        throughput_mode="pd_balanced",
        capacity_guard=True,
        soft_prefix_home=True,
        soft_prefix_home_max_skew=1,
        conditional_reload=True,
    )
    client, state = await _bootstrap_4dp_runtime(tmp_path, cfg, coalesce=True)
    # 1. Cold arrival: find a prompt whose home_rank != 0 so soft prefix home overrides native=0.
    prompt_a = None
    for seed in range(1, 32):
        cand = [seed * 100000 + i for i in range(4096)]
        anchor = prefix_home_anchor(cand, cfg.namespace, 384, min_blocks=4, anchor_blocks=8)
        if state.prefix_homer.home_rank(anchor[1]) != 0:
            prompt_a = cand
            home_a = state.prefix_homer.home_rank(anchor[1])
            break
    assert prompt_a is not None

    client.eng_start_index = 0
    r1 = request("r1", prompt_token_ids=prompt_a)
    r1.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    chosen1 = client.get_core_engine_for_request(r1)
    assert client.core_engines.index(chosen1) == home_a
    row1 = dispatch_rows(state)[-1]
    assert row1["soft_prefix_home_applied"] is True
    assert state.counters["soft_prefix_home_applied"] == 1

    # Finish r1 cleanly to reset inflight.
    await client.process_engine_outputs(client, batch("r1", home_a, tokens=(1,), cached=0, done=True))

    # 2. Simulate C32-style decode remaining-work asymmetry (512 output tokens):
    # Place 1 decoding request on each of the 4 ranks; advance Rank 3 to 480/512 tokens generated,
    # while Ranks 0/1/2 have only 10/512 generated!
    for r in range(4):
        req = request(f"bg-{r}", prompt_token_ids=[900000 + r * 50000 + i for i in range(4096)], data_parallel_rank=r)
        req.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
        client.get_core_engine_for_request(req)
        gen_count = 480 if r == 3 else 10
        await client.process_engine_outputs(
            client, batch(f"bg-{r}", r, tokens=tuple(range(gen_count)), cached=0, done=False)
        )
        client.lb_engines[r] = [0, 1, 0.35]

    snap = state.phases.snapshot()
    assert snap["decode_counts"] == [1, 1, 1, 1]
    assert snap["decode_remaining_tokens"] == [502, 502, 502, 32]
    assert snap["remaining_output_complete"] == [True, True, True, True]

    # New cold request with native=0 -> pd_balanced MUST steer to nearly-finished Rank 3!
    client.eng_start_index = 0
    r2 = request("r2", prompt_token_ids=[777000 + i for i in range(4096)])
    r2.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    chosen2 = client.get_core_engine_for_request(r2)
    assert client.core_engines.index(chosen2) == 3
    row2 = dispatch_rows(state)[-1]
    assert row2["admission"]["candidate_basis"] == "pd_balance"
    assert state.counters["pd_balance_redirects"] == 1

    # Drain all active requests.
    await client.process_engine_outputs(client, batch("r2", 3, tokens=(1,), cached=0, done=True))
    for r in range(4):
        await client.process_engine_outputs(client, batch(f"bg-{r}", r, tokens=(1,), cached=0, done=True))
    assert not state.pending and not state.policy.reservations

    # Full offline execution audit MUST pass!
    report = audit(cfg, list(state.rows), state.snapshot())
    assert report["passed"], report
    assert report["checks"]["soft_prefix_home_contract"] is True
    assert report["checks"]["throughput_contract"] is True
    assert len(report["soft_prefix_home"]) == 1 and report["soft_prefix_home"][0]["valid"]

    # Tampering decode_remaining_tokens in the journal MUST be caught by audit!
    tampered = copy.deepcopy(list(state.rows))
    for row in tampered:
        if row.get("type") == "dispatch" and row.get("request_id") == "r2":
            row["load_snapshot"]["decode_remaining_tokens"] = [10, 10, 10, 500]
    assert not audit(cfg, tampered, state.snapshot())["passed"]

    # Tampering soft_prefix_home skew beyond max_skew MUST be caught by audit!
    tampered_home = copy.deepcopy(list(state.rows))
    for row in tampered_home:
        if row.get("type") == "dispatch" and row.get("request_id") == "r1":
            row["load_snapshot"]["native_lb"]["inflight"][home_a] = 5
    assert not audit(cfg, tampered_home, state.snapshot())["passed"]


async def test_pd_observe_matches_pd_balanced_projection_passively(tmp_path):
    cfg_obs = _shared_offload_cfg(workers=4, stickiness=0.15, throughput_mode="pd_observe", capacity_guard=True)
    cfg_act = _shared_offload_cfg(workers=4, stickiness=0.15, throughput_mode="pd_balanced", capacity_guard=True)

    async def run_one(sub, cfg):
        client, state = await _bootstrap_4dp_runtime(tmp_path / sub, cfg, coalesce=False)
        for r in range(4):
            req = request(f"d-{r}", prompt_token_ids=[500000 + r * 5000 + i for i in range(4096)], data_parallel_rank=r)
            req.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
            client.get_core_engine_for_request(req)
            await client.process_engine_outputs(
                client, batch(f"d-{r}", r, tokens=tuple(range(450 if r == 2 else 20)), cached=0, done=False)
            )
            client.lb_engines[r] = [0, 1, 0.3]
        client.eng_start_index = 0
        probe = request("probe", prompt_token_ids=[880000 + i for i in range(4096)])
        probe.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
        client.get_core_engine_for_request(probe)
        row = dispatch_rows(state)[-1]
        await client.process_engine_outputs(client, batch("probe", row["dispatch_rank"], tokens=(1,), cached=0, done=True))
        for r in range(4):
            await client.process_engine_outputs(client, batch(f"d-{r}", r, tokens=(1,), cached=0, done=True))
        assert audit(cfg, list(state.rows), state.snapshot())["passed"]
        return row

    obs_row = await run_one("obs", cfg_obs)
    act_row = await run_one("act", cfg_act)
    # Observe keeps native=0; active pd_balanced redirects to nearly-done Rank 2.
    assert obs_row["dispatch_rank"] == 0
    assert act_row["dispatch_rank"] == 2
    # Both compute the exact same costs, weights, and proposed override (differing only in mode label).
    obs_tp = {k: v for k, v in obs_row["admission"]["throughput"].items() if k != "mode"}
    act_tp = {k: v for k, v in act_row["admission"]["throughput"].items() if k != "mode"}
    assert obs_tp == act_tp
    assert act_tp["proposed_override"] == 2


def test_configure_from_log_cli_wires_and_resets_synergy_v2_flags(tmp_path):
    base = Config(
        workers=4,
        served_model="qwen3.8",
        namespace="test:synergy-cli",
        beta_ms_per_token=[0.088, 0.084, 0.082, 0.083],
        network_ms=[0.0] * 4,
    )
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(base.to_dict()), encoding="utf-8")
    log_path = tmp_path / "layout.log"
    lines = [
        "KVCOMPASS_LAYOUT " + json.dumps(_hybrid_layout(r, f"e{r}", workers=4, pool_blocks=2040, ssd=True))
        for r in range(4)
    ]
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_v2 = tmp_path / "synergy_v2.json"
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "configure_from_log.py"

    cmd = [
        sys.executable,
        str(script_path),
        "--config",
        str(base_path),
        "--log",
        str(log_path),
        "--output",
        str(out_v2),
        "--gamma",
        "0.000855",
        "--gamma-ssd",
        "0.011463",
        "--ssd-fixed-overhead-ms",
        "7.6",
        "--pool-beta",
        "--admission",
        "native_ttft",
        "--balance-equal-cache",
        "--conditional-reload",
        "--throughput-mode",
        "pd_balanced",
        "--hbm-stickiness-ratio",
        "0.15",
        "--hbm-capacity-guard",
        "--hbm-capacity-headroom",
        "0.06",
        "--soft-prefix-home",
        "--soft-prefix-home-max-skew",
        "1",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    cfg_v2 = Config.load(out_v2)
    assert cfg_v2.affinity_hbm_stickiness_ratio == pytest.approx(0.15)
    assert cfg_v2.affinity_throughput_mode == "pd_balanced"
    assert cfg_v2.affinity_hbm_capacity_guard is True
    assert cfg_v2.affinity_hbm_capacity_headroom == pytest.approx(0.06)
    assert cfg_v2.affinity_soft_prefix_home is True
    assert cfg_v2.affinity_soft_prefix_home_max_skew == 1
    assert cfg_v2.affinity_conditional_reload is True
    assert len(set(cfg_v2.beta_ms_per_token)) == 1

    # Re-running with --admission native_ttft (without v2 flags) resets all v2 flags cleanly!
    out_q0 = tmp_path / "q0.json"
    cmd_reset = [
        sys.executable,
        str(script_path),
        "--config",
        str(out_v2),
        "--log",
        str(log_path),
        "--output",
        str(out_q0),
        "--admission",
        "native_ttft",
    ]
    proc2 = subprocess.run(cmd_reset, capture_output=True, text=True, check=False)
    assert proc2.returncode == 0, proc2.stderr
    cfg_q0 = Config.load(out_q0)
    assert cfg_q0.affinity_hbm_stickiness_ratio == 0.0
    assert cfg_q0.affinity_throughput_mode == "off"
    assert cfg_q0.affinity_hbm_capacity_guard is False
    assert cfg_q0.affinity_soft_prefix_home is False
    assert cfg_q0.affinity_conditional_reload is False


async def test_end_to_end_engine_state_hbm_stickiness_beats_shared_dram_noise(tmp_path):
    """Live EngineState discovery + TierQuote + HBM stickiness retains local HBM over shared DRAM."""
    cut = 1536  # 4 * 384 aligned cut
    cfg = _shared_offload_cfg(
        workers=4,
        pool_blocks=2040,
        block_size=384,
        stickiness=0.15,
        throughput_mode="pd_balanced",
        capacity_guard=True,
        conditional_reload=True,
    )
    client, state = await _bootstrap_4dp_runtime(tmp_path, cfg, coalesce=False)
    # Seed Rank 2 with local HBM and Rank 0/1/3 with shared DRAM via Discovery.
    for g in cfg.group_modes:
        put(state.discovery, 2, "GPU", 0, cut, group=g, size=384)
        put(state.discovery, 0, "CPU", 0, cut, group=g, size=384)
    # Put a mild prefill reservation on Rank 2 (~60ms > 1.3ms DRAM reload, < ~29ms? Use longer hit!)
    # Use a 64*384 = 24,576 token hit so stickiness is ~438ms while DRAM reload is ~21ms.
    hit = 64 * 384
    for g in cfg.group_modes:
        put(state.discovery, 2, "GPU", 0, hit, group=g, size=384)
        put(state.discovery, 0, "CPU", 0, hit, group=g, size=384)
    # Place one small active prefill (~120ms) on Rank 2 so Rank 2 has higher queue than native Rank 0.
    r_bg = request("bg-2", prompt_token_ids=[999000 + i for i in range(1400)], data_parallel_rank=2)
    r_bg.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    client.get_core_engine_for_request(r_bg)
    client.lb_engines = [[0, 1, 0.5], [0, 1, 0.5], [0, 1, 0.5], [0, 1, 0.5]]
    client.eng_start_index = 0

    prompt = list(range(hit + 4096))
    r_hit = request("hit-req", prompt_token_ids=prompt)
    r_hit.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    chosen = client.get_core_engine_for_request(r_hit)
    assert client.core_engines.index(chosen) == 2
    row = dispatch_rows(state)[-1]
    assert row["admission"]["hbm_stickiness_penalty_ms"][2] == 0.0
    assert row["admission"]["hbm_stickiness_penalty_ms"][0] > 300.0
    assert row["admission"]["estimated_net_saving_ms"] < 0  # Raw TTFT slightly worse due to 120ms queue
    assert row["admission"]["effective_net_saving_ms"] > 0  # Stickiness-adjusted value strongly favors HBM!

    await client.process_engine_outputs(
        client, batch("hit-req", 2, tokens=(1,), cached=hit, done=True)
    )
    await client.process_engine_outputs(client, batch("bg-2", 2, tokens=(1,), cached=0, done=True))
    report = audit(cfg, list(state.rows), state.snapshot())
    assert report["passed"], report


# ---------------------------------------------------------------------------
# 8. General vLLM BlockPool Active Shared-Prefix Accounting
# ---------------------------------------------------------------------------


def test_blocks_for_sequence_deducts_only_full_attention_shared_blocks():
    groups_hybrid = [
        {"group_idx": 0, "kind": "full_attention", "block_size": 896},
        {"group_idx": 1, "kind": "mamba", "block_size": 896},
        {"group_idx": 2, "kind": "mamba", "block_size": 896},
        {"group_idx": 3, "kind": "mamba", "block_size": 896},
    ]
    # Cold: ceil((65536 + 512) / 896) = 74 full + 3*2 mamba = 80 blocks.
    assert blocks_for_sequence(groups_hybrid, 65536, 512) == 80
    # Active-pinned 43,008 tokens (= 48 * 896): 74 - 48 = 26 full + 6 private mamba = 32 blocks.
    assert blocks_for_sequence(groups_hybrid, 65536, 512, shared_full_tokens=43008) == 32
    # Mamba state pages are never deducted even when shared_full_tokens exceeds prompt_tokens.
    assert blocks_for_sequence(groups_hybrid, 1000, 0, shared_full_tokens=99999) == 1 + 6
    # Model-agnostic multi-full-attention groups with distinct block sizes deduct independently.
    groups_multi_full = [
        {"group_idx": 0, "kind": "full_attention", "block_size": 128},
        {"group_idx": 1, "kind": "full_attention", "block_size": 256},
    ]
    # Prompt 1024 + 0: full0=8, full1=4 -> cold=12. Shared 512 -> full0 saves 4, full1 saves 2 -> 6.
    assert blocks_for_sequence(groups_multi_full, 1024, 0) == 12
    assert blocks_for_sequence(groups_multi_full, 1024, 0, shared_full_tokens=512) == 6


def test_active_prefix_tracker_lifecycle_dedup_and_abort_safety():
    tracker = ActivePrefixTracker(workers=2, max_entries=64)
    fam_a_1 = list(range(1, 20000)) + [900001 + i for i in range(4000)]
    fam_a_2 = list(range(1, 20000)) + [910001 + i for i in range(4000)]
    fam_a_3 = list(range(1, 20000)) + [920001 + i for i in range(4000)]
    fam_b = [700000 + i for i in range(24000)]

    cp1 = prefix_checkpoints(fam_a_1, "ns", 512, min_blocks=4)
    cp2 = prefix_checkpoints(fam_a_2, "ns", 512, min_blocks=4)
    cp3 = prefix_checkpoints(fam_a_3, "ns", 512, min_blocks=4)
    cpb = prefix_checkpoints(fam_b, "ns", 512, min_blocks=4)

    # Dispatch 3 co-located requests of family A on rank 0, 1 unrelated request on rank 1.
    tracker.on_dispatch("r1", 0, cp1)
    shared_for_r2 = tracker.active_shared_tokens(cp2)
    assert shared_for_r2[0] >= 16384 and shared_for_r2[1] == 0
    depth = shared_for_r2[0]

    tracker.on_dispatch("r2", 0, cp2)
    tracker.on_dispatch("r3", 0, cp3)
    tracker.on_dispatch("rb", 1, cpb)

    # All 3 still in prefill: r1 pays full, r2 & r3 share depth with r1 -> 2 * depth deduplicated.
    assert tracker.prefill_shared_tokens([["r1", "r2", "r3"], ["rb"]]) == [2 * depth, 0]

    # Once r1 moves to decode (no longer in prefill list), r2 & r3 still deduplicate against r1.
    assert tracker.prefill_shared_tokens([["r2", "r3"], []]) == [2 * depth, 0]

    # If r1 aborts while r2 & r3 are still in prefill, r2 immediately becomes full-cost leader!
    tracker.on_remove("r1")
    assert tracker.prefill_shared_tokens([["r2", "r3"], []]) == [depth, 0]

    # Once all family-A requests finish/remove, unpinned blocks are never treated as zero-cost.
    tracker.on_remove("r2")
    tracker.on_remove("r3")
    assert tracker.active_shared_tokens(cp1) == [0, 0]
    assert tracker.prefill_shared_tokens([[], ["rb"]]) == [0, 0]


def test_hbm_capacity_active_shared_blocks_fixes_false_veto_and_keeps_cold_guard():
    # Tight 2-DP pool (846 blocks, block_size=896): cold 64K+512 requires 80 blocks/request.
    cfg = _shared_offload_cfg(
        workers=2,
        pool_blocks=846,
        block_size=896,
        beta=0.15,
        stickiness=0.15,
        throughput_mode="pd_balanced",
        capacity_guard=True,
        capacity_headroom=0.05,
        conditional_reload=True,
    )
    prompt = 65536
    output = 512
    shared = 43008  # 48 * 896 active-pinned prefix -> incremental cost 32 blocks instead of 80.

    # Case 1: waiting=0, 2 freshly dispatched co-located requests on rank 0 (inflight - running = 2).
    nv_burst = dict(
        rank=1,
        scores=[14.0, 12.0],
        waiting=[0, 0],
        running=[12, 12],
        kv_usage=[0.70, 0.68],
        inflight=[14, 12],
    )
    # Without active shared accounting: pending=160 + growth=12 + new=80 = 252 vs free=254 -> spare=2 < 43 -> VETO.
    plan_cold = estimate_hbm_capacity(
        cfg,
        nv_burst,
        prompt,
        output_tokens=output,
        prefill_counts=[2, 0],
        prefill_prompt_tokens=[2 * prompt, 0],
    )
    assert hbm_capacity_veto(plan_cold, 0, 1) is True

    # With active shared accounting (both pending peers share 43,008 with running decode on rank 0):
    # pending = 2 * 32 = 64, growth = 12, new_by_rank[0] = 32 -> spare[0] = 254 - 64 - 12 - 32 = 146 >> 43 -> ADMIT!
    plan_shared = estimate_hbm_capacity(
        cfg,
        nv_burst,
        prompt,
        output_tokens=output,
        prefill_counts=[2, 0],
        prefill_prompt_tokens=[2 * prompt, 0],
        active_shared_tokens=[shared, 0],
        prefill_shared_tokens=[2 * shared, 0],
    )
    assert plan_shared["new_blocks"] == 80
    assert plan_shared["new_blocks_by_rank"] == [32, 80]
    assert plan_shared["pending_blocks"][0] == 64
    assert plan_shared["spare_blocks"][0] == 146
    assert hbm_capacity_veto(plan_shared, 0, 1) is False

    # Case 2: Both ranks have waiting > 0 (steady-state oversubscription). Rank 0 has 1 more waiting
    # request than rank 1, yet rank 0's active-pinned prefix leaves strictly MORE spare blocks than cold rank 1.
    nv_both_wait = dict(
        rank=1,
        scores=[22.0, 18.0],
        waiting=[3, 2],
        running=[11, 11],
        kv_usage=[0.82, 0.82],
        inflight=[14, 13],
    )
    plan_steady = estimate_hbm_capacity(
        cfg,
        nv_both_wait,
        prompt,
        output_tokens=output,
        prefill_counts=[3, 2],
        prefill_prompt_tokens=[3 * prompt, 2 * prompt],
        active_shared_tokens=[shared, 0],
        prefill_shared_tokens=[2 * shared, 0],
    )
    assert plan_steady["spare_blocks"][0] > plan_steady["spare_blocks"][1]
    assert hbm_capacity_veto(plan_steady, 0, 1) is False

    # Case 3: Truly cold/unpinned request on cramped rank 0 (active_shared_tokens=[0, 0]) is STILL vetoed.
    nv_cramped = dict(
        rank=1,
        scores=[18.0, 10.0],
        waiting=[2, 0],
        running=[10, 8],
        kv_usage=[0.85, 0.45],
        inflight=[12, 8],
    )
    plan_still_vetoed = estimate_hbm_capacity(
        cfg,
        nv_cramped,
        prompt,
        output_tokens=output,
        prefill_counts=[2, 0],
        prefill_prompt_tokens=[2 * prompt, 0],
        active_shared_tokens=[0, 0],
        prefill_shared_tokens=[0, 0],
    )
    assert hbm_capacity_veto(plan_still_vetoed, 0, 1) is True

    # Malformed active_shared_tokens / prefill_shared_tokens rejected explicitly.
    with pytest.raises(ValueError, match="active_shared_tokens"):
        estimate_hbm_capacity(cfg, nv_burst, prompt, active_shared_tokens=[-1, 0])
    with pytest.raises(ValueError, match="prefill_shared_tokens"):
        estimate_hbm_capacity(cfg, nv_burst, prompt, prefill_shared_tokens=[0])


@pytest.mark.parametrize("coalesce", [False, True])
async def test_inprocess_active_prefix_capacity_end_to_end_and_audit_replay(tmp_path, coalesce):
    """Runtime tracks active in-flight prefixes with or without coalescer and audits deterministically."""
    block_size = 896
    pool_blocks = 846
    cfg = _shared_offload_cfg(
        workers=2,
        pool_blocks=pool_blocks,
        block_size=block_size,
        beta=0.15,
        stickiness=0.0,
        throughput_mode="pd_balanced",
        capacity_guard=True,
        capacity_headroom=0.05,
        soft_prefix_home=True,
        conditional_reload=True,
    )
    cfg = replace(cfg, affinity_auto_adapt=True)
    cfg.validate()

    state = InProcessRuntime(
        cfg,
        tmp_path / f"j_{coalesce}.jsonl",
        tmp_path / f"s_{coalesce}.json",
        {},
        mode="active",
        budget_ms=1000,
        inflight_coalesce=coalesce,
        inflight_coalesce_block=block_size,
        inflight_coalesce_min_blocks=4,
    )
    state.policy.update_metrics(metrics(2))
    cls = source_type()
    install(cls, lambda *args: state)
    client = cls()
    client.core_engines = [bytes([r, 0]) for r in range(2)]
    client.engine_ranks_managed = [0, 1]
    client.lb_engines = [[0, 0, 0.2], [0, 0, 0.2]]
    for e in client.core_engines:
        client.engine_inflight.setdefault(e, 0)
    for r in range(2):
        rec = _hybrid_layout(
            r, f"epoch-{r}", workers=2, pool_blocks=pool_blocks, block_size=block_size, ssd=True
        )
        registry = EngineRegistry(rec)
        await EngineStateSubscriber(cfg, state.discovery, r, client=DirectClient(registry)).restore()

    assert state.active_prefixes is not None
    # 1. Dispatch Req 1 (24K prompt) onto rank 0 and an unrelated bg decode onto rank 1.
    hit = 20 * block_size  # 17,920 tokens aligned to block_size=896
    shared_prefix = list(range(hit))
    p1 = shared_prefix + [800000 + i for i in range(6080)]  # 24,000 tokens -> 34 cold blocks
    r1 = request("r1", prompt_token_ids=p1, data_parallel_rank=0)
    r1.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    assert client.core_engines.index(client.get_core_engine_for_request(r1)) == 0
    r_bg = request("r_bg", prompt_token_ids=[700000 + i for i in range(len(p1))], data_parallel_rank=1)
    r_bg.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    assert client.core_engines.index(client.get_core_engine_for_request(r_bg)) == 1
    assert len(state.active_prefixes.requests) == 2

    # Publish rank 0's local HBM prefix and shared DRAM.
    for g in cfg.group_modes:
        put(state.discovery, 0, "GPU", 0, hit, group=g, size=block_size)
        put(state.discovery, 1, "CPU", 0, hit, group=g, size=block_size)

    # Move both active requests into decode so r1's prefix blocks are pinned in kv_usage[0].
    await client.process_engine_outputs(client, batch("r1", 0, tokens=(1,), cached=0, done=False))
    await client.process_engine_outputs(client, batch("r_bg", 1, tokens=(1,), cached=0, done=False))

    # 2. Rank 0 has kv_usage=0.96 -> free=34 blocks (safety_margin=9).
    # Cold allocation would take 34 blocks -> spare=-1 < 9 (veto),
    # whereas active-pinned shared prefix (14,336 = 16 blocks) needs only 18 blocks -> spare=15 >= 9 -> ADMIT!
    client.lb_engines = [[0, 1, 0.96], [0, 1, 0.50]]
    client.eng_start_index = 1
    p2 = shared_prefix + [810000 + i for i in range(6080)]
    r2 = request("r2", prompt_token_ids=p2)
    r2.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    chosen2 = client.core_engines.index(client.get_core_engine_for_request(r2))
    assert chosen2 == 0
    row2 = dispatch_rows(state)[-1]
    assert row2["load_snapshot"]["active_shared_tokens"][0] >= 14336
    assert row2["load_snapshot"]["active_shared_tokens"][1] == 0
    cap2 = row2["admission"]["hbm_capacity"]
    assert cap2["new_blocks"] == 34
    assert cap2["new_blocks_by_rank"][0] < cap2["new_blocks_by_rank"][1]
    assert cap2["spare_blocks"][0] >= cap2["safety_margin"]
    assert len(state.active_prefixes.requests) == 3

    # 3. Finish r1 & r2 -> r1's prefix is now unpinned in free_block_queue (not active-pinned).
    await client.process_engine_outputs(client, batch("r1", 0, tokens=(2,), cached=0, done=True))
    await client.process_engine_outputs(client, batch("r2", 0, tokens=(1,), cached=hit, done=True))
    assert len(state.active_prefixes.requests) == 1  # only r_bg remains

    # At the exact same kv_usage=0.96, r3 now sees active_shared_tokens=[0, 0] and IS properly vetoed!
    client.lb_engines = [[0, 1, 0.96], [0, 1, 0.50]]
    client.eng_start_index = 1
    r3 = request("r3", prompt_token_ids=shared_prefix + [820000 + i for i in range(6080)])
    r3.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    chosen3 = client.core_engines.index(client.get_core_engine_for_request(r3))
    assert chosen3 == 1
    row3 = dispatch_rows(state)[-1]
    assert row3["load_snapshot"]["active_shared_tokens"] == [0, 0]
    assert row3["admission"]["rank_gates"][0] == "hbm_capacity"

    await client.process_engine_outputs(client, batch("r3", chosen3, tokens=(1,), cached=hit, done=True))
    await client.process_engine_outputs(client, batch("r_bg", 1, tokens=(2,), cached=0, done=True))
    assert len(state.active_prefixes.requests) == 0

    # 4. Deterministic audit replay passes, and tampering load_snapshot["active_shared_tokens"] fails audit.
    rows = list(state.rows)
    report = audit(cfg, rows, state.snapshot())
    assert report["passed"], report

    tampered = copy.deepcopy(rows)
    for row in tampered:
        if row.get("type") == "dispatch" and row.get("request_id") == "r2":
            row["load_snapshot"]["active_shared_tokens"] = [-5, 0]
    bad = audit(cfg, tampered, state.snapshot())
    assert not bad["passed"]


