"""Scientific notation, source independence and complete trial boundaries on vLLM 0.30."""

import json
import sys

import pytest
from test_completion_reservation import script

metrics = script("audit_cache_counters")


def scrape(after=False, *, external=True, sources=True, workers=2):
    lines = ["process_start_time_seconds 1.700000000e+09"]
    # rank 0 and 1 are intentionally different. All counters have a non-zero baseline.
    for rank in range(workers):
        n = 1_000_000 * (rank + 1) if after else 0
        actual = n // 4 if external else 0
        counters = {
            "prefix_cache_queries": 2 * n,
            "prefix_cache_hits": n,
            "prompt_tokens": 2 * n,
            "prompt_tokens_cached": n + actual,
        }
        if external:
            counters.update(external_prefix_cache_queries=n, external_prefix_cache_hits=actual)
        labels = f'engine="{rank}",model_name="qwen"'
        for key, value in counters.items():
            lines.append(f"vllm:{key}_total{{{labels}}} {value + 256:.8e}")
        if sources:
            for source, value in [
                ("local_compute", n - actual),
                ("local_cache_hit", n),
                ("external_kv_transfer", actual),
            ]:
                lines.append(
                    f'vllm:prompt_tokens_by_source_total{{{labels},source="{source}"}} {value + 256:.8e}'
                )
    return "\n".join(lines) + "\n"


def journal():
    rows = [dict(pid=42, type="start", config_sha256="abcd", time=10)]
    for r in range(2):
        n = 1_000_000 * (r + 1)
        rows.extend(
            [
                dict(type="dispatch", pid=42, request_id=str(r), prompt_tokens=2 * n, dispatch_rank=r),
                dict(
                    type="finish",
                    pid=42,
                    request_id=str(r),
                    engine_index=r,
                    generated_tokens=256,
                    actual_local_cached_tokens=n,
                    actual_external_cached_tokens=n // 4,
                    actual_cached_tokens=5 * n // 4,
                    abort_requested=False,
                    engine_error=False,
                ),
            ]
        )
    status = dict(
        pid=42,
        started_at=10,
        config_sha256="abcd",
        pending_tracking=0,
        reservation_count=0,
        journal_queued=0,
        counters=dict(dispatches=2, finished=2),
    )
    return dict(journal=rows, status=status, requests=2, output_tokens_per_request=256)


def test_scientific_notation_per_engine_and_source_reconciliation():
    result = metrics.audit(scrape(), scrape(True), workers=2, external=True, **journal())
    totals = result["totals"]
    assert result["passed"] and not result["warnings"]
    assert totals["local_hits"] == 3_000_000 and totals["external_hits"] == 750_000
    assert totals["local_hit_fraction"] == 0.5 and totals["external_hit_fraction"] == 0.25
    assert totals["cached_prompt_fraction"] == 0.625
    assert result["journal_per_rank"][1]["local_cache_hit"] == 2_000_000
    assert result["per_rank"][0]["external_kv_transfer"] == 250_000


def test_four_ranks_preserve_full_exponents_counter_types_and_timestamps():
    def snapshot(after):
        lines = []
        for field, value in (
            ("prefix_cache_hits", "1.750272e+06"),
            ("external_prefix_cache_hits", "1.250304e+06"),
            ("prefix_cache_queries", "4e+06"),
            ("external_prefix_cache_queries", "2.249728e+06"),
            ("prompt_tokens", "4e+06"),
        ):
            lines.append(f"# TYPE vllm:{field}_total counter")
            for rank in range(4):
                lines.append(f'vllm:{field}_total{{engine="{rank}"}} {value if after else 0} 1700000012000')
        return "\n".join(lines) + "\n"

    result = metrics.audit(snapshot(False), snapshot(True), workers=4, external=True)
    assert result["passed"] and result["warnings"]
    assert result["totals"]["local_hits"] == 7_001_088
    assert result["totals"]["external_hits"] == 5_001_216


def test_sampled_interior_reset_even_if_end_counter_is_higher():
    params = journal()
    params["status"]["cache_pressure"] = {"metrics": {"prefix_hits": {"counter_resets": [0, 1]}}}
    with pytest.raises(ValueError, match="sampled prefix_hits reset"):
        metrics.audit(scrape(), scrape(True), workers=2, external=True, **params)


def test_external_absence_requires_explicit_disabled_mode():
    pair = scrape(external=False), scrape(True, external=False)
    with pytest.raises(ValueError, match="missing"):
        metrics.audit(*pair, workers=2, external=True)
    report = metrics.audit(*pair, workers=2, external=False)
    assert report["passed"] and report["totals"]["external_hit_fraction"] is None
    assert "external_hits" not in report["totals"]
    with pytest.raises(ValueError, match="external activity"):
        metrics.audit(scrape(), scrape(True), workers=2, external=False)
    with pytest.raises(ValueError, match="empty"):
        metrics.audit(scrape(), scrape(), workers=2, external=True)


@pytest.mark.parametrize(
    "broken",
    [
        lambda value: value + value.splitlines()[1],
        lambda value: value.replace('engine="1"', 'engine="2"'),
        lambda value: value.replace('engine="0"', 'engine="00"'),
        lambda value: value.replace("qwen", "other"),
        lambda value: value.replace("1.700000000e+09", "1.700000001e+09"),
        lambda value: value.replace("1.00025600e+06", "1"),
        lambda value: value.replace("1.00025600e+06", "NaN"),
        lambda value: value.replace("1.00025600e+06", "500.5"),
        lambda value: value.replace("1.00025600e+06", "1e6000"),
        lambda value: value.replace("prefix_cache_hits_total", "prefix_cache_hits_broken", 1),
        lambda value: value.replace('source="external_kv_transfer"', 'source="bad"'),
        lambda value: value.replace("2.00025600e+06", "20000", 1),
        lambda value: value.replace("7.50256000e+05", "20000", 1),
    ],
)
def test_bad_counters_are_not_treated_as_zero(broken):
    with pytest.raises(ValueError):
        metrics.audit(scrape(), broken(scrape(True)), workers=2, external=True)


@pytest.mark.parametrize(
    "malform",
    [
        lambda kw: kw.update(requests=3),
        lambda kw: kw.update(output_tokens_per_request=512),
        lambda kw: kw["status"].update(pid=12),
        lambda kw: kw["status"].update(journal_queued=1),
        lambda kw: kw["status"].update(last_error="writer failed"),
        lambda kw: kw["status"].update(
            engine_progress=[{}, dict(registry=dict(receive_recovery=dict(failures=1)))]
        ),
        lambda kw: kw["status"].update(
            engine_progress=[{}, dict(registry=dict(offload_lookup_guard=dict(rejected_plans=1)))]
        ),
        lambda kw: kw["journal"][-1].update(first_token_seen=False),
        lambda kw: kw["journal"][-1].update(dispatch_rank=0),
        lambda kw: kw["status"].update(config_sha256="other"),
        lambda kw: kw["journal"][-1].update(engine_index=0),
        lambda kw: kw["journal"][-1].update(actual_local_cached_tokens=None),
        lambda kw: kw["journal"][-1].update(actual_cached_tokens=0),
        lambda kw: kw["journal"][-1].update(actual_external_cached_tokens=0, actual_cached_tokens=2_000_000),
        lambda kw: kw["journal"][-1].update(engine_error=True),
        lambda kw: kw["journal"].pop(),
    ],
)
def test_feedback_must_be_valid_and_match_trial(malform):
    kwargs = journal()
    malform(kwargs)
    with pytest.raises(ValueError):
        metrics.audit(scrape(), scrape(True), workers=2, external=True, **kwargs)


def test_scheduler_versus_final_feedback_warning_and_strict_gate():
    pair = scrape(), scrape(True).replace("1.00025600e+06", "500000", 1)
    for strict in (False, True):
        result = metrics.audit(*pair, workers=2, external=True, strict_reconciliation=strict, **journal())
        assert result["passed"] is not strict
        assert len(result["warnings"]) == 1 and "local_hits" in result["warnings"][0]


def test_cli_exit_and_invalid_report(tmp_path, monkeypatch):
    before, after = tmp_path / "before.prom", tmp_path / "after.prom"
    before.write_text(scrape(), encoding="utf-8")
    after.write_text(scrape(True), encoding="utf-8")
    for workers in [2, 4]:
        target = tmp_path / f"{workers}.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "audit_cache_counters.py",
                "--workers",
                str(workers),
                "--external",
                "enabled",
                "--before",
                str(before),
                "--after",
                str(after),
                "--output",
                str(target),
            ],
        )
        with pytest.raises(SystemExit) as exc:
            metrics.main()
        result = json.loads(target.read_text(encoding="utf-8"))
        assert result["passed"] is (workers == 2)
        assert exc.value.code == int(workers != 2)
