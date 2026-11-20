"""Measure pure-native A0 against a recently completed and live-captured P1 A3."""

import argparse
import asyncio
import contextlib
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import benchmark
import httpx
from benefit_protocol import capture, common_options, core_freeze
from p1_diagnostics import cold_warmup, load_json, require, warm_layout
from report_benefit import report
from warm_workload import unique_prefixes, warm

from kvcompass_ascend.config import Config
from kvcompass_ascend.native_build import save_progress


def execute(args, output, result):
    candidate = Path(args.p1_dir)
    p1 = load_json(candidate / "manifest.json")
    summary = load_json(candidate / "benchmark.summary.json")
    old_warm = load_json(candidate / "warmup.json")
    diagnosis = load_json(candidate / "diagnosis.json")
    require(
        load_json(candidate / "run.json").get("passed") is True and diagnosis.get("passed") is True,
        "candidate must be the accepted P1 trial",
    )
    launch = load_json(args.candidate_launch)
    require(
        launch.get("passed")
        and launch.get("arm") == "A3"
        and launch["identity"]["epoch"] == p1["observed_api_identity"]["epoch"],
        "candidate launch is not bound to P1",
    )
    require(
        time.time() - summary["started_at_unix"] <= args.max_pair_gap_hours * 3600,
        "P1 is too old for this pair window; run a new A3 rather than reuse historical data",
    )
    require(launch["core_freeze_sha256"] == core_freeze(), "candidate core differs")
    cfg = Config.load(candidate / "config.json")
    payload = Path(args.workload).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    require(digest == summary["workload_sha256"] == p1["workload_sha256"], "trace changed from P1")
    rows = [json.loads(line) for line in payload.decode().splitlines() if line.strip()]
    require(len(rows) == summary["requests"], "request count differs")
    sizes = {f["tokens"] for f in old_warm["families"]}
    require(len(sizes) == 1, "mixed warmup prefix sizes")
    prefixes = unique_prefixes(rows, sizes.pop())
    require(
        warm_layout(old_warm) == [(i, i % cfg.workers, len(p)) for i, p in enumerate(prefixes)],
        "warmup mapping differs",
    )
    native = capture(args.api_pid, "A0", p1["reference_conditions"])
    require(native["identity"]["epoch"] != launch["identity"]["epoch"], "backend was not restarted")
    require(
        common_options(native) == common_options(launch)
        and native["installed_versions"] == launch["installed_versions"],
        "common serving environment differs",
    )
    save_progress(output / "launch.json", native)
    protocol = {
        "revision": "benefit-v064",
        "core_freeze_sha256": core_freeze(),
        "max_pair_gap_s": args.max_pair_gap_hours * 3600,
        "created_at_unix": native["captured_at_unix"],
    }
    save_progress(output / "protocol.json", protocol)
    for name, data in (
        ("candidate.summary.json", summary),
        ("candidate.warmup.json", old_warm),
        ("candidate.launch.json", launch),
        ("candidate.diagnosis.json", diagnosis),
    ):
        save_progress(output / name, data)
    (output / "candidate.records.jsonl").write_bytes((candidate / "benchmark.jsonl").read_bytes())
    result.update(stage="warmup", candidate_dir=str(candidate.resolve()))
    save_progress(output / "run.json", result)
    warmed = {"passed": False, "families": [], "require_cold": True, "workload_sha256": digest}
    try:
        with httpx.Client(base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False) as client:
            warm(cfg, prefixes, client, warmed, require_cold=True)
    finally:
        save_progress(output / "warmup.json", warmed)
    require(
        cold_warmup(warmed, digest) and warm_layout(warmed) == warm_layout(old_warm), "cold warmup failed"
    )
    del rows, payload, prefixes
    require(
        time.time() - summary["started_at_unix"] <= protocol["max_pair_gap_s"],
        "pair window elapsed during warmup",
    )
    result["stage"] = "benchmark"
    save_progress(output / "run.json", result)
    print("A0: native/off, no scheduler or KV event instrumentation; replaying the same trace", flush=True)
    slo = summary["slo"]
    options = SimpleNamespace(
        url=cfg.upstream,
        workload=args.workload,
        rate=summary["requested_rate"],
        seed=summary["seed"],
        concurrency=summary["concurrency"],
        timeout=summary["timeout_s"],
        label="A0:benefit:" + output.name,
        expect_mode=None,
        expect_policy=None,
        expect_index=None,
        status_file=None,
        journal=None,
        slo_ttft_ms=slo["ttft_ms"],
        slo_e2e_ms=slo["e2e_ms"],
        output=str(output / "benchmark.jsonl"),
    )
    with (
        (output / "benchmark.stdout.log").open("w", encoding="utf-8") as log,
        contextlib.redirect_stdout(log),
    ):
        asyncio.run(benchmark.run(options))
    after = capture(args.api_pid, "A0", p1["reference_conditions"])
    require(
        native["identity"] == after["identity"] and native["options"] == after["options"],
        "baseline API changed during trial",
    )
    save_progress(output / "launch.after.json", after)
    require(
        hashlib.sha256(Path(args.workload).read_bytes()).hexdigest() == digest,
        "trace changed during measurement",
    )
    current = load_json(output / "benchmark.summary.json")
    records = [
        json.loads(line) for line in (output / "benchmark.jsonl").read_text().splitlines() if line.strip()
    ]
    require(
        len(records) == current["requests"] == summary["requests"]
        and {r["request"] for r in records} == set(range(current["requests"])),
        "incomplete client outcome records",
    )
    conditions = p1["reference_conditions"]
    condition_sha = hashlib.sha256(json.dumps(conditions, sort_keys=True).encode()).hexdigest()
    manifest = {"conditions": conditions, "protocol": protocol, "trials": []}
    for arm, stem, evidence in (("A0", "", native), ("A3", "candidate.", launch)):
        manifest["trials"].append(
            {
                "arm": arm,
                "summary": stem + "summary.json" if stem else "benchmark.summary.json",
                "warmup": stem + "warmup.json",
                "launch": stem + "launch.json",
                "records": "candidate.records.jsonl" if stem else "benchmark.jsonl",
                "backend_epoch": evidence["identity"]["epoch"],
                "reset_method": "backend_restart",
                "conditions_sha256": condition_sha,
            }
        )
    manifest["trials"][0]["launch_after"] = "launch.after.json"
    save_progress(output / "benefit.manifest.json", manifest)
    benefit = report(manifest, output)
    save_progress(output / "benefit.json", benefit)
    result.update(
        passed=True,
        stage="complete",
        baseline_failures=current["failures"],
        benefit_path=str(output / "benefit.json"),
    )
    result["metric_changes_pct"] = {
        rate: {name: data["mean_change_pct"] for name, data in group["metrics"].items()}
        for rate, group in benefit["comparisons"]["rates"].items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p1-dir", required=True)
    parser.add_argument("--candidate-launch", required=True)
    parser.add_argument("--api-pid", type=int, required=True)
    parser.add_argument("--workload", default="results/hot_8k_seed101.jsonl")
    parser.add_argument("--max-pair-gap-hours", type=float, default=6)
    parser.add_argument("--trial-dir", required=True)
    args = parser.parse_args()
    if not math.isfinite(args.max_pair_gap_hours) or args.max_pair_gap_hours <= 0 or args.api_pid <= 0:
        parser.error("positive finite pair window and actual API PID required")
    output = Path(args.trial_dir)
    output.mkdir(parents=True, exist_ok=False)
    result = {"passed": False, "stage": "preflight", "arm": "A0"}
    try:
        execute(args, output, result)
    except Exception as exc:
        result.update(passed=False, error=type(exc).__name__ + ": " + str(exc))
    save_progress(output / "run.json", result)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
