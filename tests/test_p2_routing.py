"""P2 regressions for dual residency, coalescing and equal-cache balancing."""

import math

import pytest
from conftest import remove
from test_active import active, dispatch_rows
from test_completion_reservation import script
from test_discovery import metrics
from test_engine_state import layout
from test_inprocess import batch, request, source_type
from test_tier_chain import directory, put
from test_tier_pricing import arm

from kvcompass_ascend.engine_state import layout_contract
from kvcompass_ascend.events import coalesce_local_target
from kvcompass_ascend.index import DRAM, HBM, SSD
from kvcompass_ascend.inflight_coalesce import InFlightPrefixCoalescer
from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.native_gain import native_gain_evidence
from kvcompass_ascend.vllm_plugin import install

configure = script("configure_from_log")
audit = script("audit_execution_path").assess


@pytest.mark.parametrize("medium", ["CPU", "SSD"])
def test_dual_holder_has_the_same_independent_shared_floor_after_local_miss(medium):
    cut, block = 32640, 384
    d = directory({0: "full", 1: "checkpoint", 2: "checkpoint", 3: "checkpoint"}, fixed=[cut])
    cfg = d.cfg
    cfg.beta_ms_per_token = [0.09711711] * 2
    cfg.gamma_ms_per_token = 0.00167901
    cfg.gamma_ssd_ms_per_token = 0.01176231
    cfg.ssd_fixed_overhead_ms = 6.34995
    for g in cfg.group_modes:
        put(d, 0, "GPU", 0, cut, group=g, size=block)
        put(d, 1, medium, 0, cut, group=g, size=block)
    p = arm(d)
    tokens = list(range(cut + 1))
    first = p.decide(tokens)
    assert first.rank == 0 and first.tiers[0] == HBM
    p.finish("miss", first, 0, actual_local=0)
    assert p.belief[0] == pytest.approx(0.8)
    decision = p.decide(tokens)
    assert decision.scores_ms[0] == pytest.approx(decision.scores_ms[1])
    assert decision.scores_ms[0] == pytest.approx(54.9 if medium == "CPU" else 390.37, abs=0.02)
    q = decision.tier_quotes[0]
    assert q.shared_floor_hbm == cut and q.hbm == 0
    assert q.dram + q.ssd == cut and q.expected_tokens == cut
    assert not decision.tier_quotes[1].shared_floor_hbm
    assert native_gain_evidence(cfg, decision.to_dict(), {"rank": 0}, cut + 1)["gate"] in {
        "native_already_best",
        "no_native_cache_advantage",
    }
    # Simulate selection of rank 0. Never double-count a local recovery as
    # independent evidence that a shared copy was also read.
    decision.rank = 0
    p.shared_belief[decision.tiers[0]] = 0.9
    p.finish("recovered", decision, cut, actual_local=cut)
    assert p.belief[0] == pytest.approx(0.84)
    assert p.shared_belief[decision.tiers[0]] == 0.9
    p.finish("part", decision, cut // 2, actual_local=cut // 2)
    assert p.shared_belief[decision.tiers[0]] == pytest.approx(0.72)


@pytest.mark.parametrize("gap", ["private", "attention_gap", "checkpoint", "stale", "low_confidence"])
def test_no_shared_floor_on_incomplete_private_or_inferior_copy(gap):
    d = directory(
        {0: "full", 1: "checkpoint"}, cpu_scope="per_rank" if gap == "private" else "shared", fixed=[12]
    )
    for g in (0, 1):
        put(d, 0, "GPU", 0, 12, group=g)
        put(d, 1, "CPU", 0, 12, group=g)
    if gap == "attention_gap":
        d.apply(1, remove([8], medium="CPU"))
    if gap == "checkpoint":
        d.apply(1, remove([12], medium="CPU", group=1))
    if gap == "stale":
        d.ranks[1].last_sync = -math.inf
    p = arm(d)
    p.belief[0] = 0.6
    if gap == "low_confidence":
        p.shared_belief[DRAM] = 0.4
    q = p.decide(list(range(13))).tier_quotes[0]
    assert q.hbm == 12 and q.expected_tokens == pytest.approx(7.2)
    assert not q.shared_floor_hbm


def test_floor_preserves_mixed_media_and_single_setup():
    d = directory(fixed=[12])
    d.cfg.ssd_fixed_overhead_ms = 0.05
    put(d, 0, "GPU", 0, 8)
    put(d, 1, "CPU", 0, 4)
    put(d, 1, "SSD", 4, 12)
    p = arm(d)
    p.belief[0] = 0.3
    dec = p.decide(list(range(13)))
    q = dec.tier_quotes[0]
    assert (q.shared_floor_hbm, q.hbm, q.dram, q.ssd) == (8, 0, 4, 8)
    assert q.reload_ms == pytest.approx(4 * 0.002 + 8 * 0.02 + 0.05)
    assert dec.tiers == [SSD, SSD] and dec.scores_ms[0] == dec.scores_ms[1]
    dec.rank = 0
    p.finish("partial", dec, 8, actual_local=8)
    assert p.belief[0] > 0.3 and p.shared_belief == {DRAM: 1.0, SSD: 1.0}


def test_equal_cache_cannot_redirect_on_floating_point_queue_noise(cfg):
    configure.apply_admission(cfg, "native_ttft", balance_equal_cache=True)
    a = sum(0.09711711135838888 * n for n in (32746, 35255, 39564))
    b = math.nextafter(a, 0)
    dec = dict(rank=1, tiers=[0, 0], matches=[0, 0], effective_belief=[1, 1], queue_ms=[a, b])
    for work in ([a, b], [a, 0]):
        assert (
            native_gain_evidence(cfg, dec, {"rank": 0}, 33000, prefill_work_ms=work)["gate"]
            == "no_queue_advantage"
        )
    with pytest.raises(ValueError, match="requires native_ttft"):
        configure.apply_admission(cfg, "native_pressure", balance_equal_cache=True)


def test_guard_uses_verified_depth_and_does_not_discount_non_verifier_models():
    contract = {
        "groups": [{"group_idx": 0, "block_size": 384}],
        "geometry": {"hit_alignment_tokens": 384, "eagle_full_groups": [0]},
    }
    assert coalesce_local_target(40704, contract) == 40320
    c = InFlightPrefixCoalescer(2, 384, prefill_tolerance=1)
    native = dict(rank=1, inflight=[1, 0], kv_usage=[0, 0], waiting=[0, 0], scores=[1, 0])

    def attempt(depth, work):
        cp = [(depth, b"hash")]
        c.on_dispatch("peer", 0, cp, now=0.1)
        return c.recommend(
            cp,
            native,
            now=0.2,
            prefill_work_ms=[work, 0],
            avoided_cost_fn=lambda n: n * 0.1,
            local_target_fn=lambda n: coalesce_local_target(n, contract),
        )

    assert attempt(40704, 4050)["reason"] == "prefill_queue_rejected"
    assert attempt(384, 0)["reason"] == "no_local_target"
    assert attempt(40704, 0)["estimated_avoided_cost_ms"] == 4032
    contract["geometry"].pop("eagle_full_groups")
    assert attempt(40704, 4050)["reason"] == "eligible"
    assert coalesce_local_target(40704, None) == 40704


async def test_real_coalesce_keeps_raw_and_target_depths_separate(tmp_path):
    cfg = directory({0: "full", 1: "checkpoint"}).cfg
    model = layout()
    model.update(engine_state_offload=True, engine_state_offload_tiers=True, engine_state_ssd=True)
    model["cache_geometry"]["eagle_full_groups"] = [0]
    cfg.engine_contract = layout_contract(model)
    configure.apply_admission(cfg, "native_pressure")
    client, state = active(
        cfg, tmp_path, inflight_coalesce=True, inflight_coalesce_block=2, inflight_coalesce_min_blocks=2
    )
    for r in state.discovery.ranks:
        r.layout_verified = True
        r.coverage = "complete"
    prompt = list(range(100, 113))
    for rid in ("leader", "peer"):
        client.get_core_engine_for_request(request(rid, prompt_token_ids=prompt))
    row = dispatch_rows(state)[1]
    hint = row["inflight_coalesce"]
    assert row["coalesce_applied"] and (hint["matched_depth"], hint["local_target_depth"]) == (12, 10)
    for rid, local in [("leader", 0), ("peer", 10)]:
        out = batch(rid, 0, cached=local)
        out.outputs[0].prefill_stats.num_external_cached_tokens = 0
        await client.process_engine_outputs(client, out)
    rows = list(state.rows)
    profile = script("analyze_router_log").tier_routing_profile(rows)
    assert profile["coalescing"]["local_shortfall"] == profile["coalescing"]["local_target_met"] == 1
    assert state.counters["inflight_coalesced_local_target_met"] == 1
    report = audit(cfg, rows, state.snapshot())
    assert report["passed"] and report["coalesced_local_targets"]["text_short_but_target_met"] == 1
    hint["local_target_depth"] = 12
    assert not audit(cfg, rows, state.snapshot())["passed"]
    rows[0].pop("coalesce_target_revision")
    hint.pop("local_target_depth")
    old = audit(cfg, rows, state.snapshot())
    assert old["passed"] and old["coalesced_local_targets"] == report["coalesced_local_targets"]


@pytest.mark.parametrize(
    "case", ["cold", "same", "control", "pressure", "unhealthy", "tie", "lost_hbm", "floor"]
)
def test_equal_cache_balancing_checks_actual_queue_and_prefill(case):
    d = directory(fixed=[8])
    cfg = configure.apply_admission(d.cfg, "native_ttft", balance_equal_cache=case != "control")
    if case == "same":
        put(d, 0, "CPU", 0, 8)
    if case == "lost_hbm":
        put(d, 0, "GPU", 0, 8)
    if case == "floor":
        cfg.affinity_min_net_saving_ms = 10
    policy = arm(d)
    policy.queues = lambda: [12.0, 2.0]
    native = dict(rank=0, waiting=[0, 1], kv_usage=[0, 0.8 if case == "pressure" else 0.1], scores=[1, 2])
    dec = policy.decide(list(range(9))).to_dict()
    result = native_gain_evidence(
        cfg,
        dec,
        native,
        9,
        unavailable=[1] if case == "unhealthy" else [],
        prefill_work_ms=[10, 10 if case == "tie" else 0],
    )
    if case in ("same", "cold"):
        assert result["gate"] is None and result["candidate_basis"] == "queue_only"
        assert result["estimated_net_saving_ms"] == result["prefill_work_advantage_ms"] == 10
        assert native_gain_evidence(cfg, dec, native, 9)["gate"] is not None
    else:
        assert result["gate"] is not None


async def test_equal_cold_runtime_and_recomputed_work_guard(cfg, tmp_path):
    configure.apply_admission(cfg, "native_ttft", balance_equal_cache=True)
    client, state = active(cfg, tmp_path, inflight_coalesce=True, inflight_coalesce_block=2)
    # One outstanding long prefill vs one short prefill. The native count ties.
    for i, length in enumerate([40, 8]):
        client.get_core_engine_for_request(
            request(str(i), prompt_token_ids=[120 + i] * length, data_parallel_rank=i)
        )
    client.eng_start_index = 0
    client.get_core_engine_for_request(request("new", prompt_token_ids=[44] * 10))
    row = dispatch_rows(state)[-1]
    assert row["load_snapshot"]["native_lb"]["rank"] == 0
    assert row["dispatch_rank"] == 1 and row["admission"]["candidate_basis"] == "queue_only"
    assert state.counters["ttft_queue_only_redirects"] == 1
    for rid, rank in [("0", 0), ("1", 1), ("new", 1)]:
        await client.process_engine_outputs(client, batch(rid, rank, cached=0))
    assert audit(cfg, list(state.rows), state.snapshot())["passed"]
    row["load_snapshot"]["prefill_work_ms"] = [0, 0]
    assert not audit(cfg, list(state.rows), state.snapshot())["passed"]


@pytest.mark.parametrize("peer_length", [44, 34, 8])
async def test_peer_does_not_erase_better_admitted_queue_candidate(cfg, tmp_path, peer_length):
    cfg.workers = 4
    cfg.beta_ms_per_token = [1.0] * 4
    cfg.network_ms = [0.0] * 4
    configure.apply_admission(cfg, "native_ttft", balance_equal_cache=True)
    rt = InProcessRuntime(
        cfg,
        tmp_path / "j",
        tmp_path / "s",
        {},
        mode="active",
        budget_ms=1000,
        inflight_coalesce=True,
        inflight_coalesce_block=2,
        inflight_coalesce_min_blocks=2,
    )
    rt.policy.update_metrics(metrics(4))
    for rank in range(4):
        rt.discovery.heartbeat(rank)
    cls = source_type()
    install(cls, lambda *args: rt)
    client = cls()
    client.core_engines = [bytes([r, 0]) for r in range(4)]
    client.engine_ranks_managed = list(range(4))
    client.lb_engines = [[0, 0, 0] for _ in range(4)]
    for i, length in enumerate([40, 8, peer_length, 42]):
        client.get_core_engine_for_request(
            request(str(i), prompt_token_ids=[44 + i] * length, data_parallel_rank=i)
        )
    client.eng_start_index = 0
    client.get_core_engine_for_request(request("new", prompt_token_ids=[46] * 8))
    row = dispatch_rows(rt)[-1]
    assert row["admission"]["estimated_net_saving_ms"] == 32
    assert row["inflight_coalesce"]["candidate_rank"] == 2
    same = peer_length == 8
    assert row["coalesce_applied"] == same and row["dispatch_rank"] == (2 if same else 1)
    if not same:
        assert row["inflight_coalesce"]["reason"] == "queue_preferred"
    for r in range(4):
        await client.process_engine_outputs(client, batch(str(r), r, cached=0))
    await client.process_engine_outputs(client, batch("new", row["dispatch_rank"], cached=0))
    assert audit(cfg, list(rt.rows), rt.snapshot())["passed"]
