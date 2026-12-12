"""Separate dispatch-time cache opportunities from measured outcomes of actual redirects."""

import pytest
from test_completion_reservation import script

profile = script("analyze_router_log").tier_routing_profile


def quote(h=0, d=0, s=0, belief=1):
    return dict(
        hbm=h,
        dram=d,
        ssd=s,
        expected_tokens=(h + d + s) * belief,
        expected_dram=d * belief,
        expected_ssd=s * belief,
        reload_ms=(d + 10 * s) * belief,
    )


def events(rid, quotes, *, coalesced=False, local=2, external=1, pid=1):
    # Rank 0 is native and the original recommendation. Rank 1 is the actual destination.
    decision = dict(
        rank=0,
        queue_ms=[5, 2, 3],
        matches=[q["hbm"] + q["dram"] + q["ssd"] for q in quotes],
        tier_quotes=quotes,
    )
    identity = dict(pid=pid, request_id=rid)
    return [
        dict(
            **identity,
            type="dispatch",
            load_snapshot={"native_lb": {"rank": 0}},
            dispatch_rank=1,
            override_rank=1,
            routing_mode="active",
            monotonic_ns=1_000_000,
            prompt_tokens=12,
            decision=decision,
            inflight_coalesce=(
                dict(reason="eligible", candidate_rank=1, matched_depth=8) if coalesced else None
            ),
        ),
        dict(**identity, type="first_token", engine_index=1, monotonic_ns=2_000_000),
        dict(
            **identity,
            type="finish",
            engine_index=1,
            actual_local_cached_tokens=local,
            actual_external_cached_tokens=external,
            actual_cached_tokens=local + external,
        ),
    ]


def test_pair_vs_all_ranks_and_coalesced_outcomes():
    rows = events("a", [quote()] * 3)
    rows += events("b", [quote(), quote(), quote(4)])
    rows += events("c", [quote(0, 4)] * 3)
    rows += events("d", [quote(0, 4), quote(0, 4), quote(3)])
    rows += events("e", [quote()] * 3, coalesced=True, local=0, external=5)
    result = profile(rows)
    counts = result["redirect_attribution"]
    ordinary, coal = counts["ordinary"], counts["coalesced"]
    assert ordinary["requests"] + coal["requests"] == result["placement"]["redirect"] == 5
    assert ordinary["all_ranks_same_quote"] == 2 and ordinary["all_ranks_cold"] == 1
    assert ordinary["by_relation"]["both_cold"]["requests"] == 2
    assert ordinary["by_relation"]["same_quote"]["requests"] == 2
    assert ordinary["queue_saving_ms"]["p50"] == 3
    assert ordinary["queue_saving_positive"] == 4
    assert ordinary["dispatch_to_first_ms"]["avg"] == 1
    assert coal["local_feedback"] == 1 and coal["local_positive"] == 0
    assert coal["external_feedback"] == coal["external_positive"] == 1


@pytest.mark.parametrize(
    "native,selected,relation",
    [
        (quote(1), quote(2), "longer_match"),
        (quote(2), quote(1), "shorter_match"),
        (quote(2, 1, 1), quote(1, 2, 1), "same_depth_different_media"),
        (quote(1, 2), quote(1, 2, belief=0.5), "same_depth_different_confidence"),
        (dict(quote(0, 4), shared_floor_hbm=4), quote(0, 4), "same_price_different_local_evidence"),
    ],
)
def test_classify_destination_instead_of_recommendation(native, selected, relation):
    summary = profile(events("r", [native, selected]))["redirect_attribution"]["ordinary"]
    assert summary["by_relation"][relation]["requests"] == 1
    assert summary["all_ranks_same_quote"] == 0


def test_hbm_without_quotes_and_missing_external_count():
    rows = events("r", [quote(2), quote(2)], external=0)
    rows[0]["decision"].update(tier_quotes=None, tiers=[1, 1], effective_belief=[1, 0.9])
    rows[-1].pop("actual_external_cached_tokens")
    result = profile(rows)
    rel = result["redirect_attribution"]["ordinary"]["by_relation"]["same_depth_different_confidence"]
    assert rel["local_positive"] == 1 and rel["external_feedback"] == 0
    assert rel["dispatch_to_first_ms"]["samples"] == 1
    assert result["cache"]["unusable_feedback"] == 1
    rows[0]["decision"].pop("effective_belief")
    assert profile(rows)["redirect_attribution"]["ordinary"]["by_relation"]["unknown"]["requests"] == 1


def test_exclude_non_redirects_and_avoid_misattributing_outcomes():
    rows = events("r", [quote(2)] * 2)
    rows[0]["load_snapshot"] = {}
    same = events("same", [quote()] * 2)
    same[0]["load_snapshot"]["native_lb"]["rank"] = 1
    rows.extend(same)
    bad = events("r", [quote()] * 2, pid=2)
    bad[-1]["engine_index"] = 0
    rows.extend(bad)
    partial = events("partial", [quote()] * 2)
    partial[-1]["actual_cached_tokens"] = 1
    rows.extend(partial)
    rows.extend(events("missing", [quote()] * 2)[:-1])
    result = profile(rows)
    assert result["placement"] == {"no_preview": 1, "same_rank_override": 1, "redirect": 3}
    ordinary = result["redirect_attribution"]["ordinary"]
    assert ordinary["requests"] == 3 and ordinary["dispatch_to_first_ms"]["samples"] == 1
    assert ordinary["local_feedback"] == ordinary["external_feedback"] == 0
