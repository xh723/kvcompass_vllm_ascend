"""Exercise the offline audit against actual RouterPolicy snapshots."""

import json
import sys

import pytest
from test_completion_reservation import script
from test_tier_chain import directory, put
from test_tier_pricing import arm

audit = script("audit_tier_pricing")


def sample(network=0.08, *, media=("CPU", "SSD")):
    d = directory()
    d.cfg.ssd_fixed_overhead_ms = 0.05
    d.cfg.network_ms[1] = network
    put(d, 0, media[0], 0, 4)
    put(d, 0, media[1], 4, 8)
    put(d, 1, "GPU", 0, 8)
    decision = arm(d).decide(list(range(9))).to_dict()
    selected = decision["rank"]
    start = dict(type="start", pid=1, mode="active", config_sha256=d.cfg.fingerprint())
    dispatch = dict(
        type="dispatch",
        pid=1,
        mode="active",
        request_id="x",
        load_snapshot={"native_lb": {"rank": 0}},
        decision=decision,
        prompt_tokens=9,
        dispatch_rank=selected,
        override_rank=selected,
        routing_mode="active",
        coalesce_applied=False,
    )
    return d.cfg, [start, dispatch]


def test_remove_only_ssd_slope_not_setup_or_dram(tmp_path, monkeypatch):
    cfg, rows = sample()
    config, journal, output = (tmp_path / name for name in ("cfg.json", "j.jsonl", "audit.json"))
    config.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    journal.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["audit", "--config", str(config), "--journal", str(journal), "--output", str(output)]
    )
    audit.main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["passed"] and report["strict_best_rank_flips"] == 1
    assert report["require_media"] == "ssd" and report["ssd_slope_testable"]
    assert report["quotes"]["external_linear_positive"] == 1
    assert report["quotes"]["dram_linear_positive"] == report["quotes"]["ssd_fixed_positive"] == 1
    assert report["redirect"]["strict_flips_vs_native"] == 1
    assert report["quotes"]["ssd_linear_positive"] == 1
    assert report["quotes"]["selected_with_ssd_linear"] == 0
    r = report["redirects"][0]
    assert r["prices"][0]["without_slope_ms"] == pytest.approx(0.1 + 0.05 + 0.008)
    assert r["prices"][0]["ssd_linear_ms"] == pytest.approx(0.08)
    assert r["unpriced_gain_ms"] == pytest.approx(0.058)
    assert r["ssd_slope_gain_ms"] == pytest.approx(0.08)
    assert r["unpriced_gain_without_ssd_slope_ms"] == pytest.approx(-0.022)
    assert report["redirect"]["gain_sign_flips"] == 1
    with pytest.raises(FileExistsError):
        audit.main()


def test_dram_only_requires_explicit_external_scope(tmp_path, monkeypatch):
    cfg, rows = sample(media=("CPU", "CPU"))
    strict = audit.assess(cfg, rows)
    assert not strict["passed"] and not strict["errors"] and not strict["ssd_slope_testable"]
    config, journal, output = (tmp_path / name for name in ("cfg.json", "j.jsonl", "audit.json"))
    config.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    journal.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    argv = ["audit", "--config", str(config), "--journal", str(journal), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", [*argv, "--require-media", "external"])
    audit.main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["passed"] and report["require_media"] == "external" and not report["ssd_slope_testable"]
    q = report["quotes"]
    assert q["dram_linear_positive"] == q["external_linear_positive"] == q["requests_with_dram_linear"] == 1
    assert q["selected_with_dram_linear"] == 1
    assert q["ssd_linear_positive"] == q["selected_with_ssd_linear"] == q["ssd_fixed_positive"] == 0
    rows[1]["decision"]["tier_quotes"][0]["reload_ms"] += 1
    assert not audit.assess(cfg, rows, require_media="external")["passed"]


def test_external_mode_does_not_accept_hbm_alone_or_hide_missing_ssd():
    cfg, rows = sample(media=("GPU", "GPU"))
    report = audit.assess(cfg, rows, require_media="external")
    assert not report["passed"] and not report["errors"] and not any(report["quotes"].values())
    with pytest.raises(ValueError, match="require_media"):
        audit.assess(cfg, rows, require_media="unknown")
    cfg, rows = sample(media=("SSD", "SSD"))
    report = audit.assess(cfg, rows, require_media="external")
    assert report["passed"] and report["ssd_slope_testable"] and not report["quotes"]["dram_linear_positive"]
    cfg.ssd_enabled, cfg.ssd_scope = False, "per_rank"
    rows[0]["config_sha256"] = cfg.fingerprint()
    assert not audit.assess(cfg, rows, require_media="external")["passed"]
    with pytest.raises(ValueError, match="requested external tiers"):
        audit.assess(cfg, rows)


def test_ties_and_coalescing_are_not_ordinary_redirects():
    cfg, rows = sample(network=0.058)
    report = audit.assess(cfg, rows)
    assert report["tied_best_rank_comparisons"] == 1
    assert not report["redirect"]["strict_flips_vs_native"]
    cfg, rows = sample(network=0.2)
    dispatch = rows[1]
    dispatch.update(
        dispatch_rank=1,
        override_rank=1,
        coalesce_applied=True,
        inflight_coalesce={"reason": "eligible", "candidate_rank": 1},
    )
    report = audit.assess(cfg, rows)
    assert report["passed"] and report["coalesced"]["nonpositive_unpriced_gain"] == 1
    assert report["redirect"]["count"] == 0


def test_soft_prefix_home_placement_is_modeled_and_validated():
    cfg, rows = sample(network=0.2)
    dispatch = rows[1]
    dispatch.update(
        dispatch_rank=1,
        override_rank=1,
        coalesce_applied=False,
        inflight_coalesce={"reason": "no_inflight_peer", "candidate_rank": None},
        soft_prefix_home_applied=True,
        soft_prefix_home={"reason": "eligible", "candidate_rank": 1, "anchor_depth": 1536},
    )
    report = audit.assess(cfg, rows)
    assert report["passed"]
    assert report["verified_requests"] == 1
    assert report["soft_prefix_home"]["count"] == 1
    assert report["redirect"]["count"] == 0
    assert report["coalesced"]["count"] == 0

    # Tampering soft_prefix_home_applied flag or homing to native must fail verification.
    bad_flag = [rows[0], dict(dispatch, soft_prefix_home_applied=False)]
    assert not audit.assess(cfg, bad_flag)["passed"]
    bad_native = [
        rows[0],
        dict(
            dispatch,
            dispatch_rank=0,
            override_rank=0,
            soft_prefix_home={"reason": "eligible", "candidate_rank": 0, "anchor_depth": 1536},
        ),
    ]
    assert not audit.assess(cfg, bad_native)["passed"]


def test_ttft_uses_actual_destination_and_ignores_capacity_multiplier_in_gain():
    _, rows = sample()
    d = directory(ssd_scope="per_rank")
    d.cfg.affinity_admission_enabled = d.cfg.affinity_native_pressure_guard = True
    d.cfg.affinity_max_inflight_skew = None
    d.cfg.affinity_ttft_priority = True
    d.cfg.gamma_ssd_ms_per_token = 0.06
    d.cfg.ssd_fixed_overhead_ms = 0.05
    put(d, 0, "SSD", 0, 8)
    put(d, 1, "GPU", 0, 4)
    policy = arm(d)
    policy.reservations = {"r0": (0, 100.0), "r1": (1, 100.0)}
    decision = policy.decide(list(range(9)))
    assert decision.rank == 0 and decision.capacity_price == 1
    rows[0].update(config_sha256=d.cfg.fingerprint())
    rows[1].update(decision=decision.to_dict(), admission={"mode": "native_ttft", "candidate_rank": 1})
    report = audit.assess(d.cfg, rows)
    assert report["passed"] and report["redirect"]["nonpositive_unpriced_gain"] == 0
    assert report["redirects"][0]["recommended_rank"] == 0
    assert report["redirects"][0]["unpriced_gain_ms"] == pytest.approx(0.13)


@pytest.mark.parametrize(
    "field",
    ["reload_ms", "expected_ssd", "ssd", "queue_ms", "scores_ms", "capacity_price", "shared_floor_hbm"],
)
def test_inconsistent_decision_excluded_before_aggregation(field):
    cfg, rows = sample()
    dec = rows[1]["decision"]
    if field == "capacity_price":
        dec[field] += 1
    elif field == "shared_floor_hbm":
        dec["tier_quotes"][1][field] = 8
    elif field in dec:
        dec[field][0] += 1
    else:
        dec["tier_quotes"][0][field] += 1
    report = audit.assess(cfg, rows)
    assert report["errors"] and not report["passed"] and not report["verified_requests"]
    assert not report["redirect"]["count"] and not report["strict_best_rank_flips"]


def test_epoch_identity_and_missing_evidence():
    cfg, rows = sample()
    with pytest.raises(ValueError, match="epoch"):
        audit.assess(cfg, rows + rows)
    with pytest.raises(ValueError, match="epoch"):
        audit.assess(cfg, rows + [dict(pid=5, type="close")])
    with pytest.raises(ValueError, match="fingerprint"):
        audit.assess(cfg, [dict(rows[0], config_sha256="other"), rows[1]])
    assert not audit.assess(cfg, rows + rows[1:])["passed"]
    rows.append(
        dict(
            rows[1],
            request_id="y",
            decision=None,
            routing_mode="native",
            override_rank=None,
            fallback_reason="stale_events",
        )
    )
    report = audit.assess(cfg, rows)
    assert report["passed"] and report["excluded"] == {"stale_events": 1}
    rows[1]["decision"].pop("tier_quotes")
    assert not audit.assess(cfg, rows)["passed"]
