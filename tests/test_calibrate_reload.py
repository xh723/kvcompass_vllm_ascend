"""Unit tests for calibrate_reload.py and calibrate_prefill.py calibration helpers and workflows."""

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from kvcompass_ascend.config import Config

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import calibrate_prefill  # noqa: E402
import calibrate_reload  # noqa: E402


def test_calibrate_prefill_fit_slope_and_pool_beta():
    slope, intercept, r2 = calibrate_prefill.fit_slope([(1000.0, 95.0), (2000.0, 180.0), (4000.0, 350.0)])
    assert slope == pytest.approx(0.085)
    assert intercept == pytest.approx(10.0)
    assert r2 == pytest.approx(1.0)

    pooled = calibrate_prefill.pool_beta_vector([0.08825, 0.08445, 0.08173, 0.08319])
    assert pooled == [pytest.approx(0.084405)] * 4
    with pytest.raises(ValueError):
        calibrate_prefill.fit_slope([(1000.0, 100.0), (1000.0, 110.0)])


def test_validate_lengths_and_ols_reload_fit():
    assert calibrate_reload.validate_lengths(
        [8192, 20480, 32768, 45056, 57344], require_mod=4096, avoid_mod=384
    ) == [8192, 20480, 32768, 45056, 57344]
    with pytest.raises(ValueError, match="L % 4096 == 0"):
        calibrate_reload.validate_lengths([8192, 15872], require_mod=4096)
    with pytest.raises(ValueError, match="L % 384 != 0"):
        calibrate_reload.validate_lengths([8192, 24576], avoid_mod=384)

    fit = calibrate_reload.fit_reload_ols([(8064, 100.0), (20352, 240.9), (32640, 381.8), (44928, 522.7)])
    assert fit["valid"] is True
    assert fit["slope_ms_per_token"] == pytest.approx(0.01146647, rel=1e-4)
    assert fit["intercept_ms"] == pytest.approx(7.534, rel=1e-2)
    assert fit["r_squared"] > 0.999

    neg = calibrate_reload.fit_reload_ols([(8192, 20.0), (40960, 5.0)])
    assert neg["valid"] is False
    assert "nonpositive" in neg["error"]


def test_parse_vllm_cache_counters_and_external_ssd_metrics():
    prom = """
# HELP vllm:prefix_cache_hits_total Prefix cache hits
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0",model_name="qwen"} 12288.0
vllm:prefix_cache_hits_total{engine="1",model_name="qwen"} 999.0
vllm:external_prefix_cache_hits_total{engine="0",model_name="qwen"} 32640.0
vllm:external_prefix_cache_hits_total{engine="1",model_name="qwen"} 0.0
"""
    counters0 = calibrate_reload.parse_vllm_cache_counters(prom, rank=0)
    assert counters0 == {"local_hits": 12288.0, "external_hits": 32640.0}
    counters1 = calibrate_reload.parse_vllm_cache_counters(prom, rank=1)
    assert counters1 == {"local_hits": 999.0, "external_hits": 0.0}

    assert calibrate_reload.parse_metric_value(
        'mmc_meta_get_hit_ssd_total{backend="1"} 42\nmmc_meta_get_hit_dram_total 100\n',
        calibrate_reload.DEFAULT_SSD_METRIC_REGEX,
    ) == pytest.approx(42.0)
    assert calibrate_reload.parse_metric_value(
        json.dumps({"stats": {"get_hit_ssd": 17, "get_hit_dram": 50}}),
        calibrate_reload.DEFAULT_SSD_METRIC_REGEX,
    ) == pytest.approx(17.0)


@pytest.mark.parametrize("timestamp", [1760000000000, 1760000001000])
def test_ssd_counter_ignores_timestamps_and_preserves_text_formats(timestamp):
    parse = calibrate_reload.parse_metric_value
    regex = calibrate_reload.DEFAULT_SSD_METRIC_REGEX
    body = (
        f'mmc_get_hit_ssd_total{{backend="1",pool="shared ssd"}} 4.2e1 {timestamp}\n'
        f"mmc_get_hit_ssd_total 8 {timestamp}\n"
        f"mmc_get_hit_dram_total 99 {timestamp}\n"
    )
    assert parse(body, regex) == 50
    assert parse("get_hit_ssd=12\nssd_hits: 3.25", regex) == 15.25
    assert parse(f"get_hit_ssd NaN {timestamp}", regex) is None
    assert parse(f"get_hit_ssd broken {timestamp}", regex) is None


def test_evaluate_reload_cycle_enforces_hard_gates():
    good = {
        "failed": False,
        "ttft_ms": 180.0,
        "cached_tokens": 32640,
        "delta_local_hits": 0,
        "delta_external_hits": 32640,
        "delta_ssd_hits": 85.0,
        "output_sha256": "abc123",
    }
    ok, reasons, reused = calibrate_reload.evaluate_reload_cycle(
        good,
        min_hit=28000,
        expected_sha256="abc123",
        check_output=True,
        metrics_gate=True,
        require_ssd_hits=True,
    )
    assert ok is True and reasons == [] and reused == 32640

    bad = {
        **good,
        "delta_local_hits": 384,
        "delta_external_hits": 12000,
        "delta_ssd_hits": 0.0,
        "output_sha256": "corrupt",
    }
    ok2, reasons2, _ = calibrate_reload.evaluate_reload_cycle(
        bad,
        min_hit=28000,
        expected_sha256="abc123",
        check_output=True,
        metrics_gate=True,
        require_ssd_hits=True,
    )
    assert ok2 is False
    assert any("unexpected_local_hbm_hit" in r for r in reasons2)
    assert any("external_hit_below_threshold" in r for r in reasons2)
    assert "output_sha256_mismatch" in reasons2
    assert any("missing_ssd_hit_delta" in r for r in reasons2)


@pytest.mark.parametrize("mismatch,check_output", [(False, True), (True, True), (True, False)])
def test_calibrate_length_end_to_end_with_mock_http_transport(mismatch, check_output):
    state = {"local": 0, "external": 0, "stage": "cold"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            payload = json.loads(request.content.decode("utf-8"))
            # Return deterministic token IDs proportional to prompt length.
            count = max(16, len(payload["prompt"]) // 4)
            prefix_hash = int.from_bytes(payload["prompt"][:8].encode("utf-8"), "little") % 50000
            return httpx.Response(200, json={"tokens": [prefix_hash] + list(range(1, count))})
        if request.url.path == "/metrics":
            body = (
                f'vllm:prefix_cache_hits_total{{engine="0"}} {state["local"]}\n'
                f'vllm:external_prefix_cache_hits_total{{engine="0"}} {state["external"]}\n'
            )
            return httpx.Response(200, text=body)
        if request.url.path == "/v1/completions":
            payload = json.loads(request.content.decode("utf-8"))
            tokens = payload["prompt"]
            prompt_len = len(tokens)
            # Eviction fillers have max_tokens=1 and length 512; main prompts have length 256.
            if prompt_len == 512:
                state["stage"] = "evicted"
                cached = 0
            elif state["stage"] == "cold":
                state["stage"] = "hbm"
                cached = 0
            elif state["stage"] == "hbm":
                state["local"] += prompt_len
                cached = prompt_len
            else:
                state["external"] += prompt_len
                state["stage"] = "hbm"
                cached = prompt_len
            # A single conflicting HBM repeat must not be hidden by the majority.
            text = "different" if mismatch and state["local"] == prompt_len else "hello world"
            usage = {
                "prompt_tokens": prompt_len,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": cached},
            }
            sse = (
                f"data: {json.dumps({'choices': [{'text': text}]})}\n\n"
                f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n"
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(404)

    cfg = Config(workers=2, beta_ms_per_token=[0.084, 0.084], network_ms=[0.0, 0.0])
    with httpx.Client(base_url="http://mock", transport=httpx.MockTransport(handler)) as client:
        rec = calibrate_reload.calibrate_length(
            client,
            cfg,
            length=256,
            rank=0,
            hbm_repeats=3,
            reload_cycles=2,
            evict_count=2,
            evict_length=512,
            evict_all_ranks=False,
            max_tokens=2,
            min_hit_ratio=0.9,
            quiet_seconds=0.0,
            drop_caches=False,
            strict_hbm_local=True,
            check_output=check_output,
            metrics_gate=True,
            meta_metrics_url=None,
            ssd_metric_regex=calibrate_reload.DEFAULT_SSD_METRIC_REGEX,
            require_ssd_hits=False,
        )
    if mismatch and check_output:
        assert rec["valid"] is False
        assert rec["reference_error"] == "hbm_output_sha256_mismatch"
        assert not rec["hbm_samples"][0]["valid"]
        assert all(not s["valid"] for s in rec["reload_samples"])
        assert calibrate_reload.extract_fit_points([rec]) == []
        return
    assert rec["valid"] is True
    assert rec["valid_reload_cycles"] == 2
    assert rec["reused_tokens_median"] == 256
    assert all(s["valid"] for s in rec["hbm_samples"])
    assert all(s["valid"] for s in rec["reload_samples"])


def length_record(length, delta, *, ssd_hits=2):
    return {
        "length": length,
        "valid": True,
        "warm": {"output_sha256": "same"},
        "hbm_samples": [{"valid": True, "output_sha256": "same"}],
        "reload_samples": [
            {"valid": True, "output_sha256": "same", "delta_ssd_hits": ssd_hits},
            {"valid": False, "delta_ssd_hits": 0},
        ],
        "valid_reload_cycles": 1,
        "reused_tokens_median": length,
        "delta_ttft_median_ms": delta,
    }


def test_calibrate_reload_cli_fit_from_writes_ssd_and_dram_configs(tmp_path):
    base_cfg = Config(workers=2, beta_ms_per_token=[0.084, 0.084], network_ms=[0.0, 0.0])
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(base_cfg.to_dict()), encoding="utf-8")

    # Simulate 3 per-length restart JSON files (e.g. from offload_ssd single-length runs).
    files = []
    for length, delta in ((8192, 101.5), (20480, 242.4), (32768, 383.2)):
        p = tmp_path / f"ssd_{length}.json"
        p.write_text(
            json.dumps(
                {
                    "tier": "offload_ssd",
                    "lengths": [dict(length_record(length, delta), reused_tokens_median=length - 128)],
                }
            ),
            encoding="utf-8",
        )
        files.append(str(p))

    out_cfg = tmp_path / "ssd_calibrated.json"
    report_path = tmp_path / "ssd_fit.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "calibrate_reload.py"),
            "--tier",
            "offload_ssd",
            "--require-ssd-hits",
            "--config",
            str(base_path),
            "--fit-from",
            *files,
            "--measurements",
            str(report_path),
            "--output",
            str(out_cfg),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["passed"] is True
    assert summary["r_squared"] > 0.999
    loaded = Config.load(out_cfg)
    assert loaded.gamma_ssd_ms_per_token == pytest.approx(0.0114624, rel=1e-3)
    assert loaded.ssd_fixed_overhead_ms == pytest.approx(9.06, rel=5e-2)

    # Same offline fit-from workflow for offload_dram writes gamma_ms_per_token.
    dram_jsonl = tmp_path / "dram.jsonl"
    dram_jsonl.write_text(
        "\n".join(
            json.dumps(dict(length_record(L, 5.0 + 0.0009 * L, ssd_hits=0), tier="offload_dram"))
            for L in (8192, 20480, 32768)
        )
        + "\n",
        encoding="utf-8",
    )
    out_dram = tmp_path / "dram_calibrated.json"
    proc_dram = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "calibrate_reload.py"),
            "--tier",
            "offload_dram",
            "--config",
            str(base_path),
            "--fit-from",
            str(dram_jsonl),
            "--measurements",
            str(tmp_path / "dram_fit.json"),
            "--output",
            str(out_dram),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc_dram.returncode == 0, proc_dram.stderr
    assert Config.load(out_dram).gamma_ms_per_token == pytest.approx(0.0009, rel=1e-4)


@pytest.mark.parametrize(
    "problem,reason",
    [
        ("wrong_tier", "expected tier"),
        ("mixed_tiers", "conflicting tier"),
        ("untagged", "missing tier"),
        ("no_samples", "reload_samples"),
        ("no_delta", "positive delta_ssd_hits"),
        ("zero_delta", "positive delta_ssd_hits"),
        ("hbm_mismatch", "output_sha256 mismatch"),
        ("reload_mismatch", "output_sha256 mismatch"),
    ],
)
def test_fit_from_rejects_unverified_inputs_before_output(tmp_path, monkeypatch, capsys, problem, reason):
    path = tmp_path / "source.json"
    out = tmp_path / "output.json"
    out.write_text("preserve", encoding="utf-8")
    report = {"tier": "offload_ssd", "lengths": [length_record(8192, 12), length_record(16384, 20)]}
    row = report["lengths"][1]
    if problem == "wrong_tier":
        report["tier"] = "offload_dram"
    elif problem == "mixed_tiers":
        row["tier"] = "dram"
    elif problem == "untagged":
        del report["tier"]
    elif problem == "no_samples":
        del row["reload_samples"]
    elif problem == "no_delta":
        del row["reload_samples"][0]["delta_ssd_hits"]
    elif problem == "zero_delta":
        row["reload_samples"].append(dict(row["reload_samples"][0], delta_ssd_hits=0))
        row["valid_reload_cycles"] += 1
    elif problem == "hbm_mismatch":
        row["hbm_samples"][0]["output_sha256"] = "different"
    elif problem == "reload_mismatch":
        row["reload_samples"][0]["output_sha256"] = "different"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(Config, "load", lambda _: Config())
    args = [
        "calibrate_reload.py",
        "--tier",
        "offload_ssd",
        "--config",
        "base.json",
        "--fit-from",
        str(path),
        "--require-ssd-hits",
        "--output",
        str(out),
        "--measurements",
        str(tmp_path / "report.json"),
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        calibrate_reload.main()
    assert exc.value.code != 0
    assert reason in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == "preserve"


def test_collection_jsonl_roundtrip_and_tier_check(tmp_path, monkeypatch):
    path = tmp_path / "measurements.jsonl"
    monkeypatch.setattr(Config, "load", lambda _: Config())
    monkeypatch.setattr(calibrate_reload, "calibrate_length", lambda *a, **kw: length_record(kw["length"], 4))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "calibrate_reload.py",
            "--tier",
            "offload_ssd",
            "--config",
            "base.json",
            "--lengths",
            "8192",
            "--append-jsonl",
            str(path),
            "--measurements",
            str(tmp_path / "report.json"),
        ],
    )
    calibrate_reload.main()
    assert json.loads(path.read_text(encoding="utf-8"))["tier"] == "offload_ssd"
    rows = calibrate_reload.load_length_records(
        [path], tier="offload_ssd", check_output=True, require_ssd_hits=True
    )
    assert len(rows) == 1 and rows[0]["length"] == 8192
    with pytest.raises(ValueError, match="expected tier"):
        calibrate_reload.load_length_records(
            [path], tier="offload_dram", check_output=False, require_ssd_hits=False
        )
