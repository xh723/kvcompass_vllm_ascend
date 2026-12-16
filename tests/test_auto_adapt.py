"""Comprehensive multi-workload unit and end-to-end tests for zero-knob --auto-adapt."""

import copy
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import store
from test_active import dispatch_rows
from test_completion_reservation import script
from test_discovery import metrics
from test_engine_state import DirectClient
from test_inprocess import batch, request, source_type
from test_offload_synergy_v2 import _bootstrap_4dp_runtime, _hybrid_layout, _quote, _shared_offload_cfg, _view
from test_tier_chain import put

from kvcompass_ascend import inprocess
from kvcompass_ascend.auto_adapt import (
    AIMD_CLEAN_WINDOW,
    AIMD_MAX_HEADROOM,
    STICKINESS_FLOOR,
    STICKINESS_MAX,
    AdaptivePrefixDepth,
    AutoAdaptController,
    canonical_ladder_depths,
    compute_headroom_floor,
    extract_ladder_digests,
)
from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_state import DRAM_CONNECTOR_NAME, DRAM_CONNECTOR_REVISION, EngineRegistry, layout_contract
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import DRAM, HBM, NONE, ExactIndex
from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.native_gain import native_gain_evidence
from kvcompass_ascend.policy import RouterPolicy
from kvcompass_ascend.vllm_plugin import install

audit = script("audit_execution_path").assess


def _auto_cfg(*, workers=4, pool_blocks=2040, block_size=384, ssd=True, throughput_mode="pd_balanced"):
    cfg = _shared_offload_cfg(
        workers=workers,
        pool_blocks=pool_blocks,
        block_size=block_size,
        ssd=ssd,
        stickiness=0.0,
        throughput_mode=throughput_mode,
        capacity_guard=True,
        soft_prefix_home=True,
        conditional_reload=True,
    )
    cfg.affinity_auto_adapt = True
    cfg.validate()
    return cfg


# ---------------------------------------------------------------------------
# 1. Discovery O(1) GPU resident block & eviction accounting
# ---------------------------------------------------------------------------


async def test_discovery_gpu_resident_block_tracking_across_lifecycle():
    cfg = _auto_cfg(workers=2, pool_blocks=500, block_size=4)
    cfg.group_modes = {0: "full"}
    cfg.cuts = [4, 8]
    cfg.engine_contract = None
    cfg.affinity_auto_adapt = False
    cfg.affinity_hbm_capacity_guard = False
    cfg.validate()
    disc = Discovery(cfg, ExactIndex(2), require_layout=False)

    # Store 3 GPU blocks on rank 0; duplicate store must not double-count.
    ev_store = dict(
        type="BlockStored",
        group_idx=0,
        medium="GPU",
        block_hashes=[1, 2, 3],
        parent_block_hash=None,
        token_ids=list(range(12)),
        block_size=4,
    )
    disc.apply(0, ev_store)
    assert disc.ranks[0].gpu_resident_blocks == 3
    disc.apply(0, ev_store)
    assert disc.ranks[0].gpu_resident_blocks == 3

    # CPU/SSD-only store must not change GPU resident count.
    disc.apply(0, dict(ev_store, medium="CPU", block_hashes=[10], token_ids=[99, 98, 97, 96]))
    assert disc.ranks[0].gpu_resident_blocks == 3

    # Removing 2 GPU blocks decrements count and records evictions.
    disc.apply(0, dict(type="BlockRemoved", group_idx=0, medium="GPU", block_hashes=[2, 3]))
    assert disc.ranks[0].gpu_resident_blocks == 1
    assert disc.ranks[0].gpu_evictions == 2

    # AllBlocksCleared(GPU) drains remaining GPU block.
    disc.apply(0, dict(type="AllBlocksCleared", medium="GPU"))
    assert disc.ranks[0].gpu_resident_blocks == 0
    assert disc.ranks[0].gpu_evictions == 3

    # Snapshot restore via EngineStateSubscriber initializes gpu_resident_blocks accurately.
    cfg_es = _auto_cfg(workers=2, pool_blocks=500, block_size=384)
    disc_es = Discovery(cfg_es, ExactIndex(2), require_layout=True)
    rec = _hybrid_layout(0, "ep-0", workers=2, pool_blocks=500, block_size=384, ssd=True)
    registry = EngineRegistry(rec)
    registry.ingest(
        [
            dict(
                type="BlockStored",
                group_idx=0,
                medium="GPU",
                block_hashes=[101, 102],
                parent_block_hash=None,
                token_ids=list(range(768)),
                block_size=384,
            )
        ]
    )
    await EngineStateSubscriber(cfg_es, disc_es, 0, client=DirectClient(registry)).restore()
    assert disc_es.ranks[0].gpu_resident_blocks == 2


# ---------------------------------------------------------------------------
# 2. Loop 1: Zero-noise Primal-Dual HBM shadow price
# ---------------------------------------------------------------------------


def test_loop1_hbm_shadow_price_adapts_across_cold_full_ssd_spill_and_dram_loss():
    cfg = _auto_cfg(workers=4, pool_blocks=2040, ssd=True)
    disc = Discovery(cfg, ExactIndex(4), require_layout=False)
    policy = RouterPolicy(cfg, disc)
    ctrl = AutoAdaptController(cfg)

    # A. Cold startup (empty HBM, healthy DRAM): stays at floor (~0.03).
    nv_cold = _view(0, kv_usage=[0.10] * 4)
    snap_cold = ctrl.snapshot_for_dispatch(disc, policy, nv_cold)
    assert all(r == pytest.approx(STICKINESS_FLOOR) for r in snap_cold["hbm_stickiness_ratios"])
    assert snap_cold["spill_pressure"] == 0.0

    # B. Full HBM cache (even when active ref_cnt>0 kv_usage is only 0.33) with ZERO external spill:
    # must stay low (<= 0.03) so phantom HBM stickiness never bulldozes Decode balance on healthy DRAM!
    for state in disc.ranks:
        state.gpu_resident_blocks = 1950
    nv_c32 = _view(0, kv_usage=[0.33] * 4)
    snap_full = ctrl.snapshot_for_dispatch(disc, policy, nv_c32)
    assert snap_full["hbm_fill"][0] > 0.95
    assert snap_full["spill_pressure"] == 0.0
    assert 0.02 < snap_full["hbm_stickiness_ratios"][0] <= 0.03

    # C. Dead unqueried cold SSD directory keys MUST NOT falsely inflate spill_pressure (hit30 fix!).
    for key in range(10):
        disc.shared_dram_holders[key].add(0)
    for key in range(10, 100):
        disc.shared_ssd_holders[key].add(0)
    snap_dead_ssd = ctrl.snapshot_for_dispatch(disc, policy, nv_c32)
    assert snap_dead_ssd["spill_pressure"] == 0.0
    assert snap_dead_ssd["hbm_stickiness_ratios"][0] == pytest.approx(snap_full["hbm_stickiness_ratios"][0])

    # D. Live routing quotes actually hitting SSD (50% SSD token share): automatically ramps strongly!
    ssd_quote_dec = SimpleNamespace(
        tier_quotes=[SimpleNamespace(expected_dram=5000.0, expected_ssd=5000.0) for _ in range(4)]
    )
    for _ in range(25):
        ctrl.observe_quote_media(ssd_quote_dec)
    snap_ssd = ctrl.snapshot_for_dispatch(disc, policy, nv_c32)
    assert snap_ssd["spill_pressure"] == pytest.approx(0.5, abs=0.01)
    assert snap_ssd["hbm_stickiness_ratios"][0] > snap_full["hbm_stickiness_ratios"][0] + 0.14

    # E. DRAM-only eviction loss (shared_belief[DRAM] drops to 0.55): automatically raises shadow price,
    # strictly capped at STICKINESS_MAX (0.35 < 0.50).
    ctrl.ssd_quote_ewma = 0.0
    disc.shared_ssd_holders.clear()
    policy.shared_belief[DRAM] = 0.55
    snap_dram_loss = ctrl.snapshot_for_dispatch(disc, policy, nv_c32)
    assert snap_dram_loss["spill_pressure"] == pytest.approx(0.45)
    assert snap_dram_loss["hbm_stickiness_ratios"][0] > snap_full["hbm_stickiness_ratios"][0] + 0.12

    # Extreme saturation stays strictly below 0.50 (so shared DRAM/SSD always beats cold recompute).
    policy.shared_belief[DRAM] = 0.0
    snap_max = ctrl.snapshot_for_dispatch(disc, policy, _view(0, kv_usage=[1.0] * 4))
    assert all(r == pytest.approx(STICKINESS_MAX) and r < 0.5 for r in snap_max["hbm_stickiness_ratios"])


# ---------------------------------------------------------------------------
# 3. Loop 2: Clean decode-only cluster TPOT + chunk-aware PD & makespan
# ---------------------------------------------------------------------------


def test_loop2_clean_decode_tpot_ignores_prefill_stalls_and_scales_makespan():
    cfg = _auto_cfg(workers=4, pool_blocks=2040)
    ctrl = AutoAdaptController(cfg)

    # Feed 5 clean decode steps on rank 0 & rank 1: 120ms step with MTP=3 accepted tokens -> 40ms/tok.
    t = 1_000_000_000
    ctrl.observe_engine_step(0, t, decode_token_counts=[3, 3], prefill_active=False, remaining_decodes=2)
    for step in range(1, 6):
        t += 120_000_000  # 120ms
        ctrl.observe_engine_step(0, t, decode_token_counts=[3, 3], prefill_active=False, remaining_decodes=2)
    assert ctrl.tpot_samples == 5
    assert ctrl.cluster_tpot_ewma_ms == pytest.approx(40.0, rel=1e-3)

    # Prefill-interrupted step resets timer and MUST NOT contaminate TPOT even if 1500ms passes!
    t += 1_500_000_000
    ctrl.observe_engine_step(0, t, decode_token_counts=[3], prefill_active=True, remaining_decodes=1)
    assert ctrl.tpot_samples == 5
    assert ctrl.cluster_tpot_ewma_ms == pytest.approx(40.0, rel=1e-3)

    # Next step after prefill only re-arms the clock (no biased 1500ms delta).
    t += 800_000_000
    ctrl.observe_engine_step(0, t, decode_token_counts=[3], prefill_active=False, remaining_decodes=1)
    assert ctrl.tpot_samples == 5

    # Idle gap (> 2000ms) is also ignored cleanly.
    t += 5_000_000_000
    ctrl.observe_engine_step(0, t, decode_token_counts=[3], prefill_active=False, remaining_decodes=1)
    assert ctrl.tpot_samples == 5

    # Physically scaled makespan balances remaining 512-output work on equal cold prompts...
    auto_snap = dict(
        hbm_fill=[0.9] * 4,
        spill_pressure=0.0,
        hbm_stickiness_ratios=[0.15] * 4,
        cluster_tpot_ms=55.0,
        capacity_headroom=0.02,
        home_depth=None,
    )
    prompt = 32768
    q_cold = _quote(cfg)
    dec_cold = dict(
        rank=0,
        matches=[0] * 4,
        tiers=[NONE] * 4,
        effective_belief=[1.0] * 4,
        queue_ms=[0.0] * 4,
        scores_ms=[2785.0] * 4,
        tier_quotes=[q_cold] * 4,
    )
    nv = _view(0, inflight=[8] * 4, running=[8] * 4, kv_usage=[0.4] * 4)
    ev_cold = native_gain_evidence(
        cfg,
        dec_cold,
        nv,
        prompt,
        prefill_work_ms=[0.0] * 4,
        decode_counts=[8] * 4,
        output_tokens=512,
        decode_context_tokens=[8 * 32768] * 4,
        decode_remaining_tokens=[3840, 2800, 2400, 480],
        total_remaining_output_tokens=[3840, 2800, 2400, 480],
        remaining_output_complete=[True] * 4,
        auto_adapt=auto_snap,
    )
    assert ev_cold["gate"] is None and ev_cold["candidate_rank"] == 3
    assert ev_cold["throughput"]["cluster_tpot_ms"] == 55.0
    assert ev_cold["throughput"]["makespan_ms"][0] > ev_cold["throughput"]["makespan_ms"][3] + 500.0

    # ...yet NEVER throws away a real 20K HBM cache hit (proving marginal scaling avoids 12x blow-up!).
    hit = 20000
    dec_hit = dict(
        rank=0,
        matches=[hit, 0, 0, 0],
        tiers=[HBM, NONE, NONE, NONE],
        effective_belief=[1.0] * 4,
        queue_ms=[0.0] * 4,
        scores_ms=[1085.0, 2785.0, 2785.0, 2785.0],
        tier_quotes=[_quote(cfg, hbm=hit), q_cold, q_cold, q_cold],
    )
    nv_native_fast = _view(3, inflight=[8] * 4, running=[8] * 4, kv_usage=[0.4] * 4)
    ev_hit = native_gain_evidence(
        cfg,
        dec_hit,
        nv_native_fast,
        prompt,
        prefill_work_ms=[0.0] * 4,
        decode_counts=[8] * 4,
        output_tokens=512,
        decode_context_tokens=[8 * 32768] * 4,
        decode_remaining_tokens=[3840, 2800, 2400, 480],
        total_remaining_output_tokens=[3840, 2800, 2400, 480],
        remaining_output_complete=[True] * 4,
        auto_adapt=auto_snap,
    )
    assert ev_hit["gate"] is None and ev_hit["candidate_rank"] == 0


def test_zero_spill_hbm_hit_respects_decode_balance_while_ssd_spill_protects_hbm():
    """Zero-spill shared DRAM yields to Decode skew; real SSD spill raises shadow price to protect HBM."""
    cfg = _auto_cfg(workers=4, pool_blocks=2040, block_size=384, ssd=True)
    cfg = replace(cfg, beta_ms_per_token=[0.097] * 4, gamma_ms_per_token=0.00168)
    prompt = 33219
    hit = 26496
    q_hbm = _quote(cfg, hbm=hit)
    q_dram = _quote(cfg, dram=hit)
    dec = dict(
        rank=0,
        matches=[hit] * 4,
        tiers=[HBM, DRAM, DRAM, DRAM],
        effective_belief=[1.0] * 4,
        queue_ms=[0.0] * 4,
        scores_ms=[652.0, 696.5, 696.5, 696.5],
        tier_quotes=[q_hbm, q_dram, q_dram, q_dram],
    )
    # 1. Zero spill (healthy DRAM) + skewed Decode load (rank 0 has 10 decodes vs native rank 3 with 6):
    # Low stickiness (~0.023) lets Loop 2 veto piling onto busy rank 0 for a mere 44ms DRAM reload!
    snap_zero_spill = dict(
        hbm_fill=[0.78] * 4,
        spill_pressure=0.0,
        hbm_stickiness_ratios=[0.023] * 4,
        cluster_tpot_ms=34.0,
        capacity_headroom=0.01,
        home_depth=1536,
    )
    nv_skewed = _view(3, inflight=[10, 8, 8, 6], running=[10, 8, 8, 6], kv_usage=[0.42, 0.34, 0.34, 0.25])
    ev_skew = native_gain_evidence(
        cfg,
        dec,
        nv_skewed,
        prompt,
        prefill_work_ms=[0.0] * 4,
        decode_counts=[10, 8, 8, 6],
        output_tokens=512,
        decode_context_tokens=[10 * prompt, 8 * prompt, 8 * prompt, 6 * prompt],
        decode_remaining_tokens=[10 * 256, 8 * 256, 8 * 256, 6 * 256],
        total_remaining_output_tokens=[10 * 256, 8 * 256, 8 * 256, 6 * 256],
        remaining_output_complete=[True] * 4,
        auto_adapt=snap_zero_spill,
    )
    assert ev_skew["rank_gates"][0] == "decode_pressure"
    assert ev_skew["gate"] is not None

    # 2. Zero spill + balanced Decode load ([8, 8, 8, 8]): STILL cleanly chooses local HBM!
    nv_bal = _view(3, inflight=[8] * 4, running=[8] * 4, kv_usage=[0.34] * 4)
    ev_bal = native_gain_evidence(
        cfg,
        dec,
        nv_bal,
        prompt,
        prefill_work_ms=[0.0] * 4,
        decode_counts=[8] * 4,
        output_tokens=512,
        decode_context_tokens=[8 * prompt] * 4,
        decode_remaining_tokens=[8 * 256] * 4,
        total_remaining_output_tokens=[8 * 256] * 4,
        remaining_output_complete=[True] * 4,
        auto_adapt=snap_zero_spill,
    )
    assert ev_bal["gate"] is None and ev_bal["candidate_rank"] == 0

    # 3. Real external spill (spill_pressure=0.66 -> ratio ~0.22): protects HBM even under moderate skew!
    snap_spill = dict(
        hbm_fill=[0.91] * 4,
        spill_pressure=0.66,
        hbm_stickiness_ratios=[0.22] * 4,
        cluster_tpot_ms=27.0,
        capacity_headroom=0.01,
        home_depth=1536,
    )
    ev_spill = native_gain_evidence(
        cfg,
        dec,
        nv_skewed,
        prompt,
        prefill_work_ms=[0.0] * 4,
        decode_counts=[10, 8, 8, 6],
        output_tokens=512,
        decode_context_tokens=[10 * prompt, 8 * prompt, 8 * prompt, 6 * prompt],
        decode_remaining_tokens=[10 * 256, 8 * 256, 8 * 256, 6 * 256],
        total_remaining_output_tokens=[10 * 256, 8 * 256, 8 * 256, 6 * 256],
        remaining_output_complete=[True] * 4,
        auto_adapt=snap_spill,
    )
    assert ev_spill["gate"] is None and ev_spill["candidate_rank"] == 0


# ---------------------------------------------------------------------------
# 4. Loop 3: Preemption-driven AIMD capacity headroom
# ---------------------------------------------------------------------------


def test_loop3_preemption_aimd_tightens_and_relaxes_to_physical_chunk_floor():
    cfg_9b = _auto_cfg(pool_blocks=2040, block_size=384)
    cfg_27b = _auto_cfg(pool_blocks=700, block_size=384)
    floor_9b = compute_headroom_floor(cfg_9b)
    floor_27b = compute_headroom_floor(cfg_27b)
    # 1 chunk of 4096 tokens = 11 blocks -> ~0.5% clamped to 1% on 9B, ~1.57% on 27B.
    assert floor_9b == pytest.approx(0.01)
    assert 0.015 < floor_27b < 0.02

    ctrl = AutoAdaptController(cfg_27b)
    assert ctrl.capacity_headroom == pytest.approx(floor_27b)

    # Real preemption tightens headroom immediately.
    ctrl.observe_preemption(1)
    raised = ctrl.capacity_headroom
    assert raised >= floor_27b + 0.03
    assert ctrl.preemption_adjustments == 1

    # Repeated preemptions cap cleanly at AIMD_MAX_HEADROOM (0.25).
    for _ in range(10):
        ctrl.observe_preemption(1)
    assert ctrl.capacity_headroom == pytest.approx(AIMD_MAX_HEADROOM)

    # Sustained preemption-free completions slowly relax headroom back down.
    for _ in range(AIMD_CLEAN_WINDOW):
        ctrl.observe_completion(preempted=False)
    assert ctrl.capacity_headroom < AIMD_MAX_HEADROOM


# ---------------------------------------------------------------------------
# 5. Loop 4: Online prefix-branching entropy depth with hysteresis
# ---------------------------------------------------------------------------


def test_loop4_adaptive_prefix_depth_handles_diverse_workloads():
    ns = "test:entropy"
    block = 384

    # Workload A: No global system prompt, 4 recurring document families -> picks shallowest ladder depth (1536).
    det_a = AdaptivePrefixDepth(workers=4, window_size=32, min_samples=8)
    for i in range(16):
        fam = i % 4
        toks = [fam * 100000 + j for j in range(10000)] + [9000000 + i * 100 + k for k in range(500)]
        det_a.observe(extract_ladder_digests(toks, ns, block))
    assert det_a.active_depth == 4 * block

    # Workload B: 4,096-token global system prompt shared by 100% of requests, followed by 4 doc families!
    # Ladder is 1536, 2304, 3072, 4608, 6144... -> MUST skip <=3072 (top_share=1.0) and pick 4608!
    det_b = AdaptivePrefixDepth(workers=4, window_size=32, min_samples=8)
    global_sys = [7770000 + j for j in range(4096)]
    for i in range(16):
        fam = i % 4
        doc = [fam * 100000 + j for j in range(8000)]
        suffix = [8000000 + i * 100 + k for k in range(500)]
        det_b.observe(extract_ladder_digests(global_sys + doc + suffix, ns, block))
    assert det_b.active_depth == 4608

    # Workload C: 100% unique random prompts (zero prefix reuse) -> auto-disables (None)!
    det_c = AdaptivePrefixDepth(workers=4, window_size=32, min_samples=8)
    for i in range(16):
        toks = [i * 200000 + j for j in range(10000)]
        det_c.observe(extract_ladder_digests(toks, ns, block))
    assert det_c.active_depth is None

    # Workload D: 4,096-token global system prompt + 100% unique user questions -> auto-disables (None)!
    det_d = AdaptivePrefixDepth(workers=4, window_size=32, min_samples=8)
    for i in range(16):
        user = [5000000 + i * 50000 + j for j in range(6000)]
        det_d.observe(extract_ladder_digests(global_sys + user, ns, block))
    assert det_d.active_depth is None

    # Workload E: Hysteresis prevents mid-flight churn when top_share rises modestly to 0.65 (in [0.60, 0.75]).
    det_e = AdaptivePrefixDepth(workers=4, window_size=20, min_samples=8)
    for i in range(12):
        fam = i % 4
        toks = [fam * 100000 + j for j in range(6000)]
        det_e.observe(extract_ladder_digests(toks, ns, block))
    locked = det_e.active_depth
    assert locked == 4 * block
    # Push 8 more requests of family 0 -> total window=20, family 0 share = (3+8)/20 = 0.55..0.65 (< 0.75 exit).
    for i in range(10):
        toks = [0 * 100000 + j for j in range(6000)]
        det_e.observe(extract_ladder_digests(toks, ns, block))
    assert det_e.active_depth == locked

    # Ladder depths are identical for 24K and 36K prompts at all shared depths.
    assert canonical_ladder_depths(24000, block)[:6] == canonical_ladder_depths(36000, block)[:6]


# ---------------------------------------------------------------------------
# 6. End-to-End Runtime + Audit + Single --auto-adapt CLI flag
# ---------------------------------------------------------------------------


async def test_end_to_end_auto_adapt_runtime_and_audit(tmp_path, monkeypatch):
    cfg = _auto_cfg(workers=4, pool_blocks=2040, block_size=384, ssd=True)
    client, state = await _bootstrap_4dp_runtime(tmp_path, cfg, coalesce=True)
    assert state.auto_adapt is not None

    # Control monotonic clock so decode steps measure clean 50ms/token cluster TPOT deterministically.
    clock_ns = [10_000_000_000]
    monkeypatch.setattr(inprocess.time, "monotonic_ns", lambda: clock_ns[0])

    # Feed 12 warm-up requests with a 4,096-token global system prompt + 4 recurring families.
    # Loop 4 must skip <=3072 and automatically activate home_depth=4608!
    global_sys = [6000000 + j for j in range(4096)]
    families = [global_sys + [fam * 100000 + j for j in range(2000)] for fam in range(4)]

    for i in range(12):
        fam_toks = families[i % 4] + [9000000 + i]
        r = request(f"warm-{i}", prompt_token_ids=fam_toks)
        r.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
        chosen = client.get_core_engine_for_request(r)
        rank = client.core_engines.index(chosen)
        await client.process_engine_outputs(client, batch(f"warm-{i}", rank, tokens=(1,), cached=0, done=True))

    assert state.auto_adapt.prefix_depth.active_depth == 4608

    # Now pick a family whose 4608-depth home_rank != 0 and verify soft prefix home applies at depth 4608!
    target_fam = None
    for fam_toks in families:
        dig = dict(extract_ladder_digests(fam_toks + [1], cfg.namespace, 384))[4608]
        h = state.prefix_homer.home_rank(dig)
        if h != 0:
            target_fam = fam_toks
            expected_home = h
            break
    assert target_fam is not None

    # Expire completed coalescing grace entries (simulating a request arriving >2s later)
    # so Soft Prefix Home handles post-grace consolidation cleanly at adaptive depth 4608!
    state.inflight_coalescer.expire(inprocess.time.monotonic() + 60.0)
    client.eng_start_index = 0
    r_home = request("homed-req", prompt_token_ids=target_fam + [999999])
    r_home.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    chosen_h = client.get_core_engine_for_request(r_home)
    assert client.core_engines.index(chosen_h) == expected_home
    row_h = dispatch_rows(state)[-1]
    assert row_h["soft_prefix_home_applied"] is True
    assert row_h["soft_prefix_home"]["anchor_depth"] == 4608
    assert row_h["load_snapshot"]["auto_adapt"]["home_depth"] == 4608
    await client.process_engine_outputs(client, batch("homed-req", expected_home, tokens=(1,), cached=0, done=True))

    # Exercise Loop 2 (clean decode TPOT) + Loop 3 (preemption AIMD) + Loop 1 (GPU fill).
    for s in state.discovery.ranks:
        s.gpu_resident_blocks = 1960  # ~96% HBM fill
    headroom_before = state.auto_adapt.capacity_headroom
    state.engine_progress(
        0,
        dict(
            available=True,
            engine_epoch="epoch-0",
            revision=1,
            received_monotonic=1.0,
            observed_monotonic=1.0,
            requests=[],
            preempted_request_ids=["ghost-preempted"],
        ),
    )
    assert state.auto_adapt.capacity_headroom > headroom_before

    # Place 1 decoding request per rank; advance 4 clean decode steps on Rank 0 to warm up cluster_tpot_ms.
    for r in range(4):
        req = request(f"dec-{r}", prompt_token_ids=[300000 + r * 20000 + j for j in range(4096)], data_parallel_rank=r)
        req.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
        client.get_core_engine_for_request(req)
        await client.process_engine_outputs(
            client, batch(f"dec-{r}", r, tokens=tuple(range(450 if r == 2 else 10)), cached=0, done=False)
        )
        client.lb_engines[r] = [0, 1, 0.35]

    for _ in range(4):
        clock_ns[0] += 150_000_000  # 150ms / 3 tokens = 50ms/tok
        await client.process_engine_outputs(client, batch("dec-0", 0, tokens=(1, 2, 3), cached=0, done=False))
    assert state.auto_adapt.cluster_tpot_ewma_ms == pytest.approx(50.0, rel=1e-2)

    # Dispatch a cold request with native=0 -> Loop 2 physically-scaled makespan steers to nearly-done Rank 2!
    client.eng_start_index = 0
    r_mk = request("mk-req", prompt_token_ids=[444000 + j for j in range(4096)])
    r_mk.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    chosen_mk = client.get_core_engine_for_request(r_mk)
    assert client.core_engines.index(chosen_mk) == 2
    row_mk = dispatch_rows(state)[-1]
    assert row_mk["admission"]["throughput"]["cluster_tpot_ms"] == pytest.approx(50.0, rel=1e-2)
    # With zero external spill, stickiness stays low (~0.028) instead of inflating to 0.15!
    assert 0.02 < row_mk["load_snapshot"]["auto_adapt"]["hbm_stickiness_ratios"][0] <= 0.03

    # Drain all requests and verify full deterministic offline audit!
    await client.process_engine_outputs(client, batch("mk-req", 2, tokens=(1,), cached=0, done=True))
    for r in range(4):
        await client.process_engine_outputs(client, batch(f"dec-{r}", r, tokens=(1,), cached=0, done=True))
    assert not state.pending and not state.policy.reservations

    status = state.snapshot()
    assert status["active_options"]["auto_adapt"]["enabled"] is True
    assert status["affinity_admission"]["auto_adapt"] is True
    report = audit(cfg, list(state.rows), status)
    assert report["passed"], report

    # Tampering auto_adapt snapshot in the journal MUST be caught by audit!
    tampered = copy.deepcopy(list(state.rows))
    for row in tampered:
        if row.get("type") == "dispatch" and row.get("request_id") == "mk-req":
            row["load_snapshot"]["auto_adapt"]["cluster_tpot_ms"] = 5.0
    assert not audit(cfg, tampered, status)["passed"]

    tampered_depth = copy.deepcopy(list(state.rows))
    for row in tampered_depth:
        if row.get("type") == "dispatch" and row.get("request_id") == "homed-req":
            row["load_snapshot"]["auto_adapt"]["home_depth"] = 1536
    assert not audit(cfg, tampered_depth, status)["passed"]


def test_configure_from_log_single_auto_adapt_flag(tmp_path):
    base = Config(
        workers=4,
        served_model="qwen3.8",
        namespace="test:auto-adapt-cli",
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
    out_auto = tmp_path / "auto.json"
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "configure_from_log.py"

    # ONE single --auto-adapt flag wires everything cleanly without manual knobs.
    cmd = [
        sys.executable,
        str(script_path),
        "--config",
        str(base_path),
        "--log",
        str(log_path),
        "--output",
        str(out_auto),
        "--gamma",
        "0.000855",
        "--gamma-ssd",
        "0.011463",
        "--ssd-fixed-overhead-ms",
        "7.6",
        "--pool-beta",
        "--auto-adapt",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    cfg_auto = Config.load(out_auto)
    assert cfg_auto.affinity_auto_adapt is True
    assert cfg_auto.affinity_throughput_mode == "pd_balanced"
    assert cfg_auto.affinity_hbm_capacity_guard is True
    assert cfg_auto.affinity_soft_prefix_home is True
    assert cfg_auto.affinity_conditional_reload is True
    assert cfg_auto.affinity_hbm_stickiness_ratio == 0.0

    # Validation rejects affinity_auto_adapt without its required shared-offload guards.
    with pytest.raises(ValueError, match="affinity_auto_adapt"):
        replace(cfg_auto, affinity_hbm_capacity_guard=False).validate()
    with pytest.raises(ValueError, match="affinity_auto_adapt"):
        replace(cfg_auto, affinity_soft_prefix_home=False).validate()
    with pytest.raises(ValueError, match="affinity_auto_adapt"):
        replace(cfg_auto, affinity_throughput_mode="off").validate()

    # Re-running with --admission native_ttft cleanly resets affinity_auto_adapt.
    out_reset = tmp_path / "q0.json"
    proc2 = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--config",
            str(out_auto),
            "--log",
            str(log_path),
            "--output",
            str(out_reset),
            "--admission",
            "native_ttft",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert Config.load(out_reset).affinity_auto_adapt is False

    # Static stickiness/headroom overrides must be rejected when affinity_auto_adapt is True.
    with pytest.raises(ValueError, match="affinity_auto_adapt"):
        replace(cfg_auto, affinity_hbm_stickiness_ratio=0.15).validate()
    with pytest.raises(ValueError, match="affinity_auto_adapt"):
        replace(cfg_auto, affinity_hbm_capacity_headroom=0.08).validate()


def test_bugfix_regressions_spill_pressure_makespan_bounds_and_untracked_inflight():
    # Regression A: Neither DRAM keys mirrored in shared_ssd_holders nor dead unqueried cold SSD keys
    # may inflate spill_pressure (only O(1) live traffic SSD quotes and DRAM belief loss count!).
    cfg_t3 = _auto_cfg(workers=4, pool_blocks=2040, block_size=384, ssd=True)
    disc_t3 = Discovery(cfg_t3, ExactIndex(4), require_layout=False)
    for g in cfg_t3.group_modes:
        put(disc_t3, 0, "CPU", 0, 384, group=g, size=384)
    assert len(disc_t3.shared_dram_holders) == 1
    assert len(disc_t3.shared_ssd_holders) == 1  # DRAM key is also in shared_ssd_holders!
    policy_t3 = RouterPolicy(cfg_t3, disc_t3)
    ctrl_t3 = AutoAdaptController(cfg_t3)
    assert ctrl_t3._spill_pressure(disc_t3, policy_t3) == 0.0

    # Adding dead unqueried cold SSD-only keys keeps spill_pressure at 0.0 (no hit30 false inflation).
    for g in cfg_t3.group_modes:
        disc_t3.apply(
            0,
            store(hashes=[999], tokens=range(10000, 10384), parent=None, group=g, size=384, medium="SSD"),
        )
    assert ctrl_t3._spill_pressure(disc_t3, policy_t3) == 0.0

    # Live routing quotes hitting SSD raise spill_pressure immediately via O(1) EWMA.
    live_ssd_dec = SimpleNamespace(
        tier_quotes=[SimpleNamespace(expected_dram=1000.0, expected_ssd=1000.0) for _ in range(4)]
    )
    ctrl_t3.observe_quote_media(live_ssd_dec)
    assert ctrl_t3._spill_pressure(disc_t3, policy_t3) == pytest.approx(0.1)

    # On shared DRAM-only (ssd=False), spill_pressure ignores SSD quotes completely.
    cfg_d = _auto_cfg(workers=4, pool_blocks=2040, block_size=384, ssd=False)
    disc_d = Discovery(cfg_d, ExactIndex(4), require_layout=False)
    for g in cfg_d.group_modes:
        put(disc_d, 0, "CPU", 0, 384, group=g, size=384)
    ctrl_d = AutoAdaptController(cfg_d)
    ctrl_d.observe_quote_media(live_ssd_dec)
    assert ctrl_d._spill_pressure(disc_d, RouterPolicy(cfg_d, disc_d)) == 0.0

    # Regression B1: Unbounded max_tokens (e.g. 229,376 when omitted in OpenAI API) MUST NOT blow up makespan_ms.
    prompt = 32768
    q_cold = _quote(cfg_t3)
    hit = 20000
    dec_hit = dict(
        rank=0,
        matches=[hit, 0, 0, 0],
        tiers=[HBM, NONE, NONE, NONE],
        effective_belief=[1.0] * 4,
        queue_ms=[0.0] * 4,
        scores_ms=[1085.0, 2785.0, 2785.0, 2785.0],
        tier_quotes=[_quote(cfg_t3, hbm=hit), q_cold, q_cold, q_cold],
    )
    nv = _view(3, inflight=[8] * 4, running=[8] * 4, kv_usage=[0.4] * 4)
    snap_obs = dict(
        hbm_fill=[0.9] * 4,
        spill_pressure=0.0,
        hbm_stickiness_ratios=[0.15] * 4,
        cluster_tpot_ms=55.0,
        capacity_headroom=0.02,
        home_depth=None,
    )
    ev_huge = native_gain_evidence(
        cfg_t3,
        dec_hit,
        nv,
        prompt,
        prefill_work_ms=[0.0] * 4,
        prefill_counts=[0] * 4,
        decode_counts=[8] * 4,
        output_tokens=229376,
        decode_context_tokens=[8 * 32768] * 4,
        decode_remaining_tokens=[8 * 229376, 8 * 200, 8 * 200, 8 * 200],
        total_remaining_output_tokens=[8 * 229376, 8 * 200, 8 * 200, 8 * 200],
        remaining_output_complete=[True] * 4,
        auto_adapt=snap_obs,
    )
    # Bounded by observed_output_tokens horizon (2*400) and <= beta*prompt -> 20K HBM hit still wins!
    assert ev_huge["throughput"]["makespan_ms"][0] <= cfg_t3.beta_ms_per_token[0] * prompt
    assert ev_huge["gate"] is None and ev_huge["candidate_rank"] == 0

    # Regression B2: Untracked inflight request (prefill+decode != inflight) safely disables makespan_ms.
    ev_untracked = native_gain_evidence(
        cfg_t3,
        dec_hit,
        nv,
        prompt,
        prefill_work_ms=[0.0] * 4,
        prefill_counts=[0, 0, 0, 0],
        decode_counts=[7, 8, 8, 8],  # Rank 0 has 1 untracked request (7 < inflight=8)!
        output_tokens=512,
        decode_context_tokens=[8 * 32768] * 4,
        decode_remaining_tokens=[3500, 3500, 3500, 400],
        total_remaining_output_tokens=[3500, 3500, 3500, 400],
        remaining_output_complete=[True] * 4,
        auto_adapt=snap_obs,
    )
    assert "makespan_ms" not in ev_untracked["throughput"]


async def test_bugfix_regressions_bypass_window_isolation_and_homer_gate_trigger(tmp_path):
    cfg = _auto_cfg(workers=4, pool_blocks=2040, block_size=384, ssd=True)
    client, state = await _bootstrap_4dp_runtime(tmp_path, cfg, coalesce=False)

    # Regression D: Explicit-rank probes MUST NOT pollute AdaptivePrefixDepth's sliding window.
    probe_toks = [123456 + i for i in range(4096)]
    for i in range(12):
        r = request(f"exp-{i}", prompt_token_ids=probe_toks, data_parallel_rank=0)
        r.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
        client.get_core_engine_for_request(r)
        await client.process_engine_outputs(client, batch(f"exp-{i}", 0, tokens=(1,), cached=0, done=True))
    assert len(state.auto_adapt.prefix_depth.window) == 0
    assert state.auto_adapt.prefix_depth.active_depth is None

    # Regression C: SoftPrefixHomer still activates when decision.rank hits no_native_latency_advantage
    # due to asymmetric hbm_fill on an equal-shared-DRAM request, while home_rank is clean!
    fams = [[fam * 100000 + i for i in range(4096)] for fam in range(4)]
    for i in range(12):
        r = request(f"w-{i}", prompt_token_ids=fams[i % 4] + [900000 + i])
        r.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
        chosen = client.get_core_engine_for_request(r)
        rk = client.core_engines.index(chosen)
        await client.process_engine_outputs(client, batch(f"w-{i}", rk, tokens=(1,), cached=0, done=True))
    depth = state.auto_adapt.prefix_depth.active_depth
    assert depth == 4 * 384

    # Pick a family whose home_rank is NOT 0 and NOT 1 (say 2 or 3).
    chosen_fam = None
    for fam_toks in fams:
        dig = dict(extract_ladder_digests(fam_toks + [1], cfg.namespace, 384))[depth]
        h = state.prefix_homer.home_rank(dig)
        if h in (2, 3):
            chosen_fam = fam_toks
            home_rank = h
            break
    assert chosen_fam is not None

    # Seed shared DRAM on chosen_fam[:1536], make Rank 1 have high hbm_fill (higher stickiness penalty ->
    # no_native_latency_advantage when decision.rank == 1 and prefill_work_ms[1] < prefill_work_ms[0]),
    # while home_rank and native=0 are equal & clean!
    for g in cfg.group_modes:
        state.discovery.apply(
            0,
            store(
                hashes=range(1, 5),
                tokens=chosen_fam[:1536],
                parent=None,
                group=g,
                size=384,
                medium="CPU",
            ),
        )
    state.discovery.ranks[0].gpu_resident_blocks = 100
    state.discovery.ranks[1].gpu_resident_blocks = 2000  # High hbm_fill -> higher stickiness penalty!
    state.discovery.ranks[2].gpu_resident_blocks = 100
    state.discovery.ranks[3].gpu_resident_blocks = 100
    # Ensure native_lb_view selects Rank 0 (not home_rank!) and decision.rank lands on Rank 1.
    for e in client.core_engines:
        client.engine_inflight[e] = 0
    client.lb_engines = [[0, 0, 0.2] for _ in range(4)]
    state.policy.rotation = 1
    client.eng_start_index = 0
    r_test = request("shared-home", prompt_token_ids=chosen_fam + [888888])
    r_test.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    chosen_c = client.get_core_engine_for_request(r_test)
    assert client.core_engines.index(chosen_c) == home_rank
    row = dispatch_rows(state)[-1]
    assert row["soft_prefix_home_applied"] is True
    await client.process_engine_outputs(client, batch("shared-home", home_rank, tokens=(1,), cached=0, done=True))
    assert audit(cfg, list(state.rows), state.snapshot())["passed"]


# ---------------------------------------------------------------------------
# 8. Unified --auto-adapt across Pure HBM, Standalone DRAM, DRAM-only, 3-Tier
# ---------------------------------------------------------------------------


def _nonshared_layout(rank, epoch, *, workers=4, pool_blocks=2040, block_size=384, dram=False):
    rec = _hybrid_layout(rank, epoch, workers=workers, pool_blocks=pool_blocks, block_size=block_size, ssd=False)
    rec.pop("engine_state_offload", None)
    rec.pop("engine_state_offload_tiers", None)
    rec.pop("engine_state_ssd", None)
    if dram:
        rec["engine_state_dram"] = True
        rec["dram_connector"] = {
            "name": DRAM_CONNECTOR_NAME,
            "revision": DRAM_CONNECTOR_REVISION,
            "cpu_blocks": 6068,
        }
    return rec


def _pure_hbm_or_dram_auto_cfg(*, workers=4, pool_blocks=2040, block_size=384, dram=False, beta=0.085):
    rec = _nonshared_layout(0, "epoch-0", workers=workers, pool_blocks=pool_blocks, block_size=block_size, dram=dram)
    cfg = Config(
        upstream="http://127.0.0.1:2411",
        served_model="qwen3.8",
        namespace="qwen:unified-auto",
        workers=workers,
        group_modes={0: "full", 1: "checkpoint", 2: "checkpoint", 3: "checkpoint"},
        affinity_enabled=True,
        cpu_enabled=dram,
        cpu_scope="per_rank",
        ssd_enabled=False,
        ssd_scope="per_rank",
        engine_state_enabled=True,
        engine_state_offload=False,
        engine_contract=layout_contract(rec),
        cut_mode="observed",
        cuts=[block_size * k for k in (1, 2, 4, 8, 16, 32, 64)],
        beta_ms_per_token=[beta] * workers,
        network_ms=[0.0] * workers,
        gamma_ms_per_token=0.0012 if dram else 0.0,
        affinity_admission_enabled=True,
        affinity_max_inflight_skew=None,
        affinity_native_pressure_guard=True,
        affinity_ttft_priority=True,
        affinity_balance_equal_cache=True,
        affinity_conditional_reload=False,
        affinity_throughput_mode="pd_balanced",
        affinity_hbm_capacity_guard=True,
        affinity_soft_prefix_home=True,
        affinity_auto_adapt=True,
    )
    cfg.validate()
    return cfg


def test_configure_from_log_unified_auto_adapt_across_all_four_topologies(tmp_path):
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "configure_from_log.py"
    cases = [
        ("pure_hbm", False, False, False, False, []),
        ("standalone_dram", True, False, False, False, ["--gamma", "0.0012"]),
        ("shared_dram_only", False, True, True, False, ["--gamma", "0.0015"]),
        ("tier3_offload", False, True, True, True, ["--gamma", "0.0015", "--gamma-ssd", "0.0115"]),
    ]
    for name, dram, offload, tiers, ssd, extra_cli in cases:
        base = Config(
            upstream="http://127.0.0.1:2411",
            served_model="qwen3.8",
            namespace=f"qwen:{name}",
            workers=4,
            beta_ms_per_token=[0.088, 0.084, 0.082, 0.083],
            network_ms=[0.0] * 4,
            gamma_ms_per_token=0.0,
            gamma_ssd_ms_per_token=0.0,
        )
        base_path = tmp_path / f"base_{name}.json"
        base_path.write_text(json.dumps(base.to_dict(), indent=2), encoding="utf-8")

        lines = []
        for r in range(4):
            if offload:
                rec = _hybrid_layout(r, f"ep-{r}", workers=4, pool_blocks=2040, block_size=384, ssd=ssd)
            else:
                rec = _nonshared_layout(r, f"ep-{r}", workers=4, pool_blocks=2040, block_size=384, dram=dram)
            lines.append(f"(EngineCore_DP{r} pid={2000 + r}) INFO KVCOMPASS_LAYOUT {json.dumps(rec)}")
        log_path = tmp_path / f"layout_{name}.log"
        log_path.write_text("\n".join(lines), encoding="utf-8")

        out_path = tmp_path / f"auto_{name}.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--config",
                str(base_path),
                "--log",
                str(log_path),
                "--cut-mode",
                "observed",
                "--pool-beta",
                "--auto-adapt",
                *extra_cli,
                "--output",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{name} failed: {proc.stderr}"
        built = Config.load(out_path)
        assert built.affinity_auto_adapt is True
        assert built.affinity_throughput_mode == "pd_balanced"
        assert built.affinity_hbm_capacity_guard is True
        assert built.affinity_soft_prefix_home is True
        assert built.pairwise_balance is True
        assert built.affinity_conditional_reload is built.shared_offload
        assert built.cpu_enabled is (dram or tiers)
        assert built.cpu_scope == ("shared" if tiers else "per_rank")
        assert built.ssd_enabled is ssd
        assert built.ssd_scope == ("shared" if ssd else "per_rank")


def test_pure_hbm_auto_adapt_preserves_b2_hit80_capacity_price_and_guards_tight_pool():
    cfg_hbm = _pure_hbm_or_dram_auto_cfg(workers=4, pool_blocks=2040, block_size=384, dram=False, beta=0.085)
    prompt = 32768
    hit = 24576  # 2,089 ms cold prefill saving
    auto_snap = dict(
        hbm_fill=[0.8] * 4,
        spill_pressure=0.0,
        hbm_stickiness_ratios=[0.023] * 4,
        cluster_tpot_ms=30.0,
        capacity_headroom=0.01,
        home_depth=1536,
    )

    # A. Wide pool + temporary queue on Rank 0 (2,400ms > 2,089ms single-req TTFT saving, so unpriced
    # gain is -311ms), with capacity_price lambda=1.5 reflecting cluster prefill contention:
    # Pure HBM preserves (1+lambda) cold-recompute saving -> ADMITS Rank 0 just like classic B2!
    dec_hit = dict(
        rank=0,
        matches=[hit, 0, 0, 0],
        tiers=[HBM, NONE, NONE, NONE],
        effective_belief=[1.0] * 4,
        queue_ms=[2400.0, 0.0, 0.0, 0.0],
        scores_ms=[4140.0, 6963.0, 6963.0, 6963.0],
        capacity_price=1.5,
    )
    nv_wide = _view(1, inflight=[8] * 4, running=[8] * 4, kv_usage=[0.45] * 4)
    ev_wide = native_gain_evidence(
        cfg_hbm,
        dec_hit,
        nv_wide,
        prompt,
        prefill_work_ms=[2400.0, 0.0, 0.0, 0.0],
        decode_counts=[8] * 4,
        output_tokens=512,
        decode_context_tokens=[8 * prompt] * 4,
        decode_remaining_tokens=[8 * 256] * 4,
        total_remaining_output_tokens=[8 * 256] * 4,
        remaining_output_complete=[True] * 4,
        auto_adapt=auto_snap,
    )
    assert ev_wide["estimated_net_saving_ms"] < 0
    assert ev_wide["capacity_price_used_for_admission"] is True
    assert ev_wide["gate"] is None and ev_wide["candidate_rank"] == 0

    # B. Tight pool preemption protection: same 24K hit & lambda=1.5, but Rank 0 is near full ->
    # Loop 3 exact HBM capacity guard HARD-VETOES Rank 0 before lambda can trigger preemptions!
    cfg_tight = _pure_hbm_or_dram_auto_cfg(workers=2, pool_blocks=846, block_size=896, dram=False, beta=0.15)
    dec_tight = dict(
        rank=0,
        matches=[hit, 0],
        tiers=[HBM, NONE],
        effective_belief=[1.0, 1.0],
        queue_ms=[1000.0, 0.0],
        scores_ms=[4000.0, 12000.0],
        capacity_price=1.5,
    )
    nv_tight = dict(
        rank=1,
        scores=[22.0, 10.0],
        waiting=[2, 0],
        running=[10, 8],
        kv_usage=[0.88, 0.45],
        inflight=[12, 8],
    )
    snap_2 = dict(
        hbm_fill=[0.9, 0.5],
        spill_pressure=0.0,
        hbm_stickiness_ratios=[0.027, 0.013],
        cluster_tpot_ms=40.0,
        capacity_headroom=0.05,
        home_depth=None,
    )
    ev_tight = native_gain_evidence(
        cfg_tight,
        dec_tight,
        nv_tight,
        65536,
        prefill_work_ms=[1000.0, 0.0],
        prefill_counts=[2, 0],
        prefill_prompt_tokens=[2 * 65536, 0],
        decode_counts=[10, 8],
        output_tokens=512,
        decode_context_tokens=[10 * 65536, 8 * 65536],
        decode_remaining_tokens=[10 * 256, 8 * 256],
        total_remaining_output_tokens=[10 * 256, 8 * 256],
        remaining_output_complete=[True, True],
        auto_adapt=snap_2,
    )
    assert ev_tight["rank_gates"][0] == "hbm_capacity"
    assert ev_tight["gate"] is not None

    # C. Equal cold requests: lambda*residual cancels identically across ranks, so Loop 2 makespan
    # cleanly steers cold prefills onto nearly-done Rank 3!
    dec_cold = dict(
        rank=0,
        matches=[0] * 4,
        tiers=[NONE] * 4,
        effective_belief=[1.0] * 4,
        queue_ms=[0.0] * 4,
        scores_ms=[6963.0] * 4,
        capacity_price=1.5,
    )
    ev_cold = native_gain_evidence(
        cfg_hbm,
        dec_cold,
        _view(0, inflight=[8] * 4, running=[8] * 4, kv_usage=[0.4] * 4),
        prompt,
        prefill_work_ms=[0.0] * 4,
        decode_counts=[8] * 4,
        output_tokens=512,
        decode_context_tokens=[8 * prompt] * 4,
        decode_remaining_tokens=[3840, 2800, 2400, 480],
        total_remaining_output_tokens=[3840, 2800, 2400, 480],
        remaining_output_complete=[True] * 4,
        auto_adapt=auto_snap,
    )
    assert ev_cold["gate"] is None and ev_cold["candidate_rank"] == 3
    assert ev_cold["candidate_basis"] == "pd_balance"

    # D. Shared offload NEVER uses lambda for admission even when capacity_price > 0.
    cfg_shared = _auto_cfg(workers=4, pool_blocks=2040, block_size=384, ssd=True)
    q_hbm = _quote(cfg_shared, hbm=hit)
    q_dram = _quote(cfg_shared, dram=hit)
    dec_shared = dict(
        rank=0,
        matches=[hit] * 4,
        tiers=[HBM, DRAM, DRAM, DRAM],
        effective_belief=[1.0] * 4,
        queue_ms=[2400.0, 0.0, 0.0, 0.0],
        scores_ms=[4140.0, 1760.0, 1760.0, 1760.0],
        capacity_price=2.0,
        tier_quotes=[q_hbm, q_dram, q_dram, q_dram],
    )
    ev_shared = native_gain_evidence(
        cfg_shared,
        dec_shared,
        nv_wide,
        prompt,
        prefill_work_ms=[2400.0, 0.0, 0.0, 0.0],
        decode_counts=[8] * 4,
        output_tokens=512,
        decode_context_tokens=[8 * prompt] * 4,
        decode_remaining_tokens=[8 * 256] * 4,
        total_remaining_output_tokens=[8 * 256] * 4,
        remaining_output_complete=[True] * 4,
        auto_adapt=auto_snap,
    )
    assert ev_shared["capacity_price_used_for_admission"] is False
    assert ev_shared["rank_gates"][0] == "no_native_latency_advantage"


@pytest.mark.parametrize("mode_name,dram", [("pure_hbm", False), ("standalone_dram", True)])
async def test_end_to_end_pure_hbm_and_standalone_dram_auto_adapt_runtime_and_audit(
    tmp_path, monkeypatch, mode_name, dram
):
    cfg = _pure_hbm_or_dram_auto_cfg(workers=4, pool_blocks=2040, block_size=384, dram=dram)
    state = InProcessRuntime(
        cfg,
        tmp_path / f"j_{mode_name}.jsonl",
        tmp_path / f"s_{mode_name}.json",
        {},
        mode="active",
        budget_ms=1000,
        inflight_coalesce=True,
        inflight_coalesce_block=384,
        inflight_coalesce_min_blocks=4,
    )
    state.policy.update_metrics(metrics(4))
    cls = source_type()
    install(cls, lambda *args: state)
    client = cls()
    client.core_engines = [bytes([r, 0]) for r in range(4)]
    client.engine_ranks_managed = [0, 1, 2, 3]
    client.lb_engines = [[0, 0, 0.2] for _ in range(4)]
    for e in client.core_engines:
        client.engine_inflight.setdefault(e, 0)
    for r in range(4):
        rec = _nonshared_layout(r, f"ep-{r}", workers=4, pool_blocks=2040, block_size=384, dram=dram)
        registry = EngineRegistry(rec)
        await EngineStateSubscriber(cfg, state.discovery, r, client=DirectClient(registry)).restore()

    clock_ns = [10_000_000_000]
    monkeypatch.setattr(inprocess.time, "monotonic_ns", lambda: clock_ns[0])

    # 1. Warm Loop 4 (adaptive prefix depth) on 4 recurring families -> activates home_depth=1536.
    fams = [[fam * 100000 + j for j in range(3000)] for fam in range(4)]
    for i in range(12):
        r = request(f"w-{i}", prompt_token_ids=fams[i % 4] + [900000 + i])
        r.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
        chosen = client.get_core_engine_for_request(r)
        rk = client.core_engines.index(chosen)
        await client.process_engine_outputs(client, batch(f"w-{i}", rk, tokens=(1,), cached=0, done=True))
    assert state.auto_adapt.prefix_depth.active_depth == 1536

    # 2. Verify Soft Prefix Home activates on cold family post-grace.
    state.inflight_coalescer.expire(inprocess.time.monotonic() + 60.0)
    target_fam = None
    for fam_toks in fams:
        dig = dict(extract_ladder_digests(fam_toks + [1], cfg.namespace, 384))[1536]
        h = state.prefix_homer.home_rank(dig)
        if h != 0:
            target_fam = fam_toks
            expected_home = h
            break
    assert target_fam is not None
    client.eng_start_index = 0
    r_home = request("homed", prompt_token_ids=target_fam + [777777])
    r_home.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    assert client.core_engines.index(client.get_core_engine_for_request(r_home)) == expected_home
    assert dispatch_rows(state)[-1]["soft_prefix_home_applied"] is True
    await client.process_engine_outputs(client, batch("homed", expected_home, tokens=(1,), cached=0, done=True))

    # 3. Verify Loop 2 makespan + local hit admission (GPU on pure_hbm, CPU per-rank DRAM on standalone_dram).
    for r in range(4):
        req = request(f"dec-{r}", prompt_token_ids=[300000 + r * 20000 + j for j in range(3000)], data_parallel_rank=r)
        req.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
        client.get_core_engine_for_request(req)
        await client.process_engine_outputs(
            client, batch(f"dec-{r}", r, tokens=tuple(range(450 if r == 2 else 10)), cached=0, done=False)
        )
        client.lb_engines[r] = [0, 1, 0.35]
    for _ in range(4):
        clock_ns[0] += 120_000_000  # 40ms/tok
        await client.process_engine_outputs(client, batch("dec-0", 0, tokens=(1, 2, 3), cached=0, done=False))

    # Cold request steered by Loop 2 makespan to nearly-done Rank 2.
    client.eng_start_index = 0
    r_cold = request("cold-mk", prompt_token_ids=[555000 + j for j in range(3000)])
    r_cold.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    assert client.core_engines.index(client.get_core_engine_for_request(r_cold)) == 2
    await client.process_engine_outputs(client, batch("cold-mk", 2, tokens=(1,), cached=0, done=True))

    # Seed local hit on Rank 3 (HBM for pure_hbm, per-rank CPU for standalone_dram) -> steered to Rank 3!
    hit_toks = list(range(384 * 10))
    medium = "CPU" if dram else "GPU"
    for g in cfg.group_modes:
        put(state.discovery, 3, medium, 0, len(hit_toks), group=g, size=384)
    client.eng_start_index = 0
    r_hit = request("local-hit", prompt_token_ids=hit_toks + [666000 + j for j in range(1000)])
    r_hit.sampling_params = SimpleNamespace(max_tokens=512, extra_args=None)
    assert client.core_engines.index(client.get_core_engine_for_request(r_hit)) == 3
    await client.process_engine_outputs(client, batch("local-hit", 3, tokens=(1,), cached=len(hit_toks), done=True))

    for r in range(4):
        await client.process_engine_outputs(client, batch(f"dec-{r}", r, tokens=(1,), cached=0, done=True))
    assert not state.pending and not state.policy.reservations

    status = state.snapshot()
    assert status["affinity_admission"]["auto_adapt"] is True
    assert status["affinity_admission"]["pairwise_balance"] is True
    assert status["affinity_admission"]["conditional_reload"] is False
    assert status["affinity_admission"]["throughput_mode"] == "pd_balanced"
    report = audit(cfg, list(state.rows), status)
    assert report["passed"], report


