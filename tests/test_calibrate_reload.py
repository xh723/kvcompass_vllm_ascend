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
    slope, intercept, r2 = calibrate_prefill.fit_slope(
        [(1000.0, 95.0), (2000.0, 180.0), (4000.0, 350.0)]
    )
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

    fit = calibrate_reload.fit_reload_ols(
        [(8064, 100.0), (20352, 240.9), (32640, 381.8), (44928, 522.7)]
    )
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


def test_calibrate_length_end_to_end_with_mock_http_transport():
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
            sse = (
                f'data: {json.dumps({"choices": [{"text": "hello world"}]})}\n\n'
                f'data: {json.dumps({"choices": [], "usage": {"prompt_tokens": prompt_len, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": cached}}})}\n\n'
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
            check_output=True,
            metrics_gate=True,
            meta_metrics_url=None,
            ssd_metric_regex=calibrate_reload.DEFAULT_SSD_METRIC_REGEX,
            require_ssd_hits=False,
        )
    assert rec["valid"] is True
    assert rec["valid_reload_cycles"] == 2
    assert rec["reused_tokens_median"] == 256
    assert all(s["valid"] for s in rec["hbm_samples"])
    assert all(s["valid"] for s in rec["reload_samples"])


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
                    "lengths": [
                        {
                            "length": length,
                            "valid": True,
                            "reused_tokens_median": length - 128,
                            "delta_ttft_median_ms": delta,
                        }
                    ],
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
            json.dumps(
                {"length": L, "valid": True, "reused_tokens_median": L, "delta_ttft_median_ms": 5.0 + 0.0009 * L}
            )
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
