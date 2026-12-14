"""Shared memory can cover a local miss without charging a second copy of the entire prefix."""

import math

import pytest
from conftest import remove
from test_completion_reservation import script
from test_tier_chain import directory, put
from test_tier_pricing import arm

from kvcompass_ascend.active import PhaseReservations
from kvcompass_ascend.index import DRAM, HBM, SSD
from kvcompass_ascend.native_gain import native_gain_evidence

audit = script("audit_tier_pricing")


def shared(cut, *, hybrid=False, enable_ssd=True):
    groups = {0: "full", 1: "checkpoint", 2: "checkpoint", 3: "checkpoint"} if hybrid else None
    d = directory(groups, fixed=[cut], ssd_scope="shared" if enable_ssd else "per_rank")
    d.cfg.ssd_enabled = enable_ssd
    d.cfg.ssd_fixed_overhead_ms = 0.05
    d.cfg.affinity_conditional_reload = True
    d.cfg.validate()
    return d


@pytest.mark.parametrize("medium,tier", [("CPU", DRAM), ("SSD", SSD)])
def test_full_dual_copy_charges_only_the_uncovered_portion(medium, tier):
    cut = 40320
    d = shared(cut, hybrid=True, enable_ssd=tier == SSD)
    cfg = d.cfg
    cfg.beta_ms_per_token = [0.09711711] * 2
    cfg.gamma_ms_per_token = 0.00167901
    cfg.gamma_ssd_ms_per_token = 0.01176231
    cfg.ssd_fixed_overhead_ms = 6.34995
    for g in cfg.group_modes:
        put(d, 0, "GPU", 0, cut, group=g, size=384)
        put(d, 1, medium, 0, cut, group=g, size=384)
    p = arm(d)
    p.belief[0] = 0.8
    dec = p.decide(list(range(cut + 1)))
    assert dec.rank == 0
    q, remote = dec.tier_quotes
    assert q.shared_floor_hbm == cut and remote.shared_floor_hbm == 0
    assert q.hbm == 0 and q.dram + q.ssd == q.expected_tokens == cut
    assert q.expected_dram + q.expected_ssd == pytest.approx(cut * 0.2)
    slope = cfg.gamma_ms_per_token if tier == DRAM else cfg.gamma_ssd_ms_per_token
    setup = 0 if tier == DRAM else cfg.ssd_fixed_overhead_ms
    assert q.reload_ms == pytest.approx(setup + slope * 0.2 * cut)
    assert remote.reload_ms == pytest.approx(setup + slope * cut)
    assert dec.avoided_prefix_ms(cfg, 0, cut - 384) == 0
    assert dec.avoided_prefix_ms(cfg, 0, cut) == q.reload_ms
    entry = PhaseReservations(p).reserve("r", 0, cut + 1, dec)
    assert entry["prefill_work_ms"] == pytest.approx(cfg.beta_ms_per_token[0] + q.reload_ms)
    evidence = native_gain_evidence(cfg, dec.to_dict(), {"rank": 1}, cut + 1)
    assert evidence["estimated_net_saving_ms"] == pytest.approx(0.8 * cut * slope)
    row = {"decision": dec.to_dict(), "prompt_tokens": cut + 1}
    assert audit._prices(cfg, row)[0]["score_ms"] == pytest.approx(dec.scores_ms[0])
    cfg.affinity_conditional_reload = False
    with pytest.raises(ValueError):
        native_gain_evidence(cfg, dec.to_dict(), {"rank": 1}, cut + 1)
    with pytest.raises(ValueError):
        audit._prices(cfg, row)
    old = p.decide(list(range(cut + 1))).tier_quotes[0]
    assert old.reload_ms == remote.reload_ms and old.shared_floor_hbm == cut


def test_partial_dual_copy_preserves_external_suffix_and_discounts_missing_coverage_once():
    d = shared(12)
    put(d, 0, "GPU", 0, 8)
    put(d, 1, "CPU", 0, 12)
    p = arm(d)
    p.belief[0] = p.shared_belief[DRAM] = 0.5
    dec = p.decide(list(range(13)))
    q = dec.tier_quotes[0]
    # Four expected local, four from (four suffix + four local shortage) * 0.5.
    assert q.shared_floor_hbm == 8
    assert (q.expected_tokens, q.expected_dram, q.expected_ssd) == (8, 4, 0)
    assert dec.scores_ms[0] == pytest.approx(5 * 0.1 + 4 * 0.002)
    p.finish("local", dec, 12, actual_local=12)
    assert p.belief[0] == pytest.approx(0.6)
    assert p.shared_belief[DRAM] == 0.5
    p.finish("miss", dec, 4, actual_local=4)
    assert p.belief[0] == pytest.approx(0.58)
    assert p.shared_belief[DRAM] == pytest.approx(0.4)


def test_mixed_overlap_charges_ssd_first_and_setup_once_even_with_ssd_suffix():
    d = shared(16)
    put(d, 0, "GPU", 0, 8)
    for pos, medium in enumerate(("CPU", "SSD", "CPU", "SSD")):
        put(d, 1, medium, pos * 4, pos * 4 + 4)
    p = arm(d)
    p.belief[0] = 0.5
    dec = p.decide(list(range(17)))
    q = dec.tier_quotes[0]
    assert (q.shared_floor_hbm, q.dram, q.ssd) == (8, 8, 8)
    assert (q.expected_tokens, q.expected_dram, q.expected_ssd) == (16, 4, 8)
    assert q.reload_ms == pytest.approx(0.05 + 4 * 0.002 + 8 * 0.02)
    assert dec.avoided_prefix_ms(d.cfg, 0, 8) == 0
    assert dec.avoided_prefix_ms(d.cfg, 0, 12) == pytest.approx(4 * 0.002)
    p.finish("ambiguous", dec, 8, actual_local=4)
    assert p.shared_belief == {DRAM: 1.0, SSD: 1.0}
    # Mixed overlap has no reliable worst order when SSD has lower slope but a setup.
    d.cfg.gamma_ms_per_token = 0.025
    candidate = p.decide(list(range(17))).tier_quotes
    d.cfg.affinity_conditional_reload = False
    assert candidate == p.decide(list(range(17))).tier_quotes


@pytest.mark.parametrize("bh", [math.nextafter(0, 1), 1 / 3, 0.987, math.nextafter(1, 0), 1.0])
def test_belief_edges_do_not_overcount_tokens_or_invent_a_reload(bh):
    d = shared(20)
    put(d, 0, "GPU", 0, 12)
    put(d, 1, "CPU", 0, 8)
    put(d, 1, "SSD", 8, 16)
    put(d, 1, "CPU", 16, 20)
    p = arm(d)
    p.belief[0] = bh
    p.shared_belief[DRAM] = 0.8
    p.shared_belief[SSD] = 0.9
    dec = p.decide(list(range(21)))
    q = dec.tier_quotes[0]
    assert 0 <= q.expected_tokens <= q.hbm + q.dram + q.ssd == 20
    assert 0 <= q.expected_dram <= q.dram
    assert 0 <= q.expected_ssd <= q.ssd
    expected_local = q.expected_tokens - q.expected_dram - q.expected_ssd
    assert -1e-9 <= expected_local <= 12 + 1e-9
    if bh == 1.0:
        assert q.hbm == 12 and not q.shared_floor_hbm
        assert q.expected_ssd == pytest.approx(4 * 0.9)
        assert q.expected_dram == pytest.approx(4 * 0.8)
    if bh == 1 / 3:
        assert q.shared_floor_hbm == 12
        assert expected_local == pytest.approx(4)
        assert q.expected_ssd == pytest.approx(4 * 0.9 + 4 * 0.8)
        assert q.expected_dram == pytest.approx(4 * 0.8 + 4 * 0.8)
    native_gain_evidence(d.cfg, dec.to_dict(), {"rank": 1}, 21)
    audit._prices(d.cfg, {"decision": dec.to_dict(), "prompt_tokens": 21})


@pytest.mark.parametrize("gap", ["checkpoint", "attention", "stale", "no_local", "no_shortfall"])
def test_conditional_pricing_requires_both_legal_paths_and_local_uncertainty(gap):
    d = shared(12, hybrid=True)
    for g in d.cfg.group_modes:
        put(d, 0, "GPU", 0, 12, group=g)
        put(d, 1, "CPU", 0, 12, group=g)
    if gap == "checkpoint":
        d.apply(1, remove([12], medium="CPU", group=2))
    if gap == "attention":
        d.apply(1, remove([8], medium="CPU"))
    if gap == "stale":
        d.ranks[1].last_sync = -math.inf
    p = arm(d)
    p.belief[0] = {"no_shortfall": 1.0, "no_local": 0.0}.get(gap, 0.8)
    dec = p.decide(list(range(13)))
    assert dec.tiers[0] == (DRAM if gap == "no_local" else HBM)
    d.cfg.affinity_conditional_reload = False
    assert dec.tier_quotes == p.decide(list(range(13))).tier_quotes
