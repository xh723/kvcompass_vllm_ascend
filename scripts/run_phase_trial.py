"""One fresh A0/L0/L1 trial; identical frozen code, trace, warmup and SLO."""

import argparse
import asyncio
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
from benchmark import local_status, run
from benefit_protocol import capture, core_freeze
from p1_diagnostics import require
from warm_workload import unique_prefixes, warm

from kvcompass_ascend.config import Config
from kvcompass_ascend.native_build import save_progress

FREEZE = "evidence/benefit_core_freeze_v070.json"


def effective_config(candidate, arm):
    cfg = copy.deepcopy(candidate)
    require(
        cfg.load_model == "calibrated_phase" and cfg.phase_load_model, "need an accepted candidate config"
    )
    require(
        cfg.index_backend == "exact" and cfg.policy == "kvcompass" and cfg.affinity_enabled,
        "phase study holds exact index and policy fixed",
    )
    require(not cfg.cpu_enabled and not cfg.migration_enabled, "phase study is HBM-only")
    if arm != "L1":
        cfg.load_model, cfg.phase_load_model = "legacy", None
    cfg.validate()
    return cfg


def execute(args, target, report):
    candidate = Config.load(args.config)
    cfg = effective_config(candidate, args.arm)
    conditions = json.loads(Path(args.conditions).read_text())
    frozen = core_freeze(path=FREEZE)
    conditions["phase_study"] = dict(
        core_freeze_sha256=frozen,
        legacy_config_sha256=effective_config(candidate, "L0").fingerprint(),
        candidate_config_sha256=candidate.fingerprint(),
        prefix_tokens=args.prefix_tokens,
    )
    if args.arm != "A0":
        require(args.status and args.journal, "active arms require status and journal")
        status = local_status(args.status)
        require(
            status["pid"] == args.api_pid and status["config_sha256"] == cfg.fingerprint(),
            "active config/API PID differs from study arm",
        )
        require(
            status["counters"].get("dispatches", 0) == 0,
            "restart fully; do not run smoke or calibration first",
        )
        if Path(args.journal).exists():
            require(
                not any(
                    json.loads(line).get("type") == "dispatch"
                    for line in Path(args.journal).read_text().splitlines()
                    if line.strip()
                ),
                "journal is not pristine",
            )
    capture_arm = "A0" if args.arm == "A0" else "A3"
    before = capture(args.api_pid, capture_arm, conditions, freeze_path=FREEZE)
    conditions["phase_study"]["installed_versions"] = before["installed_versions"]
    manifest_path = Path(args.manifest).resolve()
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else dict(conditions=conditions, trials=[])
    )
    require(
        manifest["conditions"] == conditions, "study conditions/software/model changed; use a new manifest"
    )
    save_progress(target / "launch.before.json", before)
    payload = Path(args.workload).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    rows = [json.loads(line) for line in payload.decode().splitlines() if line.strip()]
    require(all(row.get("model") == cfg.served_model for row in rows), "trace model differs")
    require(
        all(
            candidate.phase_load_model["min_prompt_tokens"]
            <= len(row["prompt"])
            <= candidate.phase_load_model["max_prompt_tokens"]
            for row in rows
        ),
        "trace outside calibrated context",
    )
    prefixes = unique_prefixes(rows, args.prefix_tokens)
    warming = dict(passed=False, require_cold=True, families=[], workload_sha256=digest)
    try:
        with httpx.Client(base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False) as client:
            warm(cfg, prefixes, client, warming, require_cold=True)
    finally:
        save_progress(target / "warmup.json", warming)
    if args.arm != "A0":
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            state = local_status(args.status)
            if state["counters"].get("dispatches", 0) == len(prefixes) and not state["pending_tracking"]:
                break
            time.sleep(0.2)
        require(
            state["counters"].get("dispatches", 0) == len(prefixes) and not state["pending_tracking"],
            "warmup-only dispatch counts differ; possible concurrent traffic",
        )
    bench_args = SimpleNamespace(
        url=cfg.upstream,
        workload=args.workload,
        rate=args.rate,
        seed=args.seed,
        concurrency=args.concurrency,
        timeout=cfg.request_timeout_s,
        label=args.arm + ":phase-v070",
        expect_policy="kvcompass" if args.arm != "A0" else None,
        status_file=args.status if args.arm != "A0" else None,
        journal=args.journal if args.arm != "A0" else None,
        expect_mode="active" if args.arm != "A0" else None,
        expect_index="exact-reference" if args.arm != "A0" else None,
        slo_ttft_ms=args.slo_ttft_ms,
        slo_e2e_ms=args.slo_e2e_ms,
        output=str(target / "benchmark.jsonl"),
    )
    asyncio.run(run(bench_args))
    after = capture(args.api_pid, capture_arm, conditions, freeze_path=FREEZE)
    require(
        before["identity"] == after["identity"]
        and before["options"] == after["options"]
        and before["installed_versions"] == after["installed_versions"],
        "API epoch/launch changed during trial",
    )
    save_progress(target / "launch.after.json", after)
    summary = json.loads((target / "benchmark.summary.json").read_text())
    if args.arm != "A0":
        corr = summary["journal_correlation"]
        require(
            corr["dispatch_coverage"] == corr["finish_coverage"] == 1
            and not corr["duplicates"]
            and not corr["rank_mismatches"],
            "incomplete engine feedback; retain failed trial",
        )
        state = summary["router_status_after"]
        require(
            not state["last_error"]
            and not state["pending_tracking"]
            and not state["reservation_count"]
            and not state["counters"].get("journal_dropped", 0),
            "observer error or unsettled trial",
        )
    require(
        manifest["conditions"] == conditions, "study conditions or candidate changed; start a new manifest"
    )
    epoch = before["identity"]["epoch"]
    require(all(entry["backend_epoch"] != epoch for entry in manifest["trials"]), "API epoch reused; restart")

    def relative(p):
        return os.path.relpath(p.resolve(), manifest_path.parent)

    manifest["trials"].append(
        dict(
            arm=args.arm,
            summary=relative(target / "benchmark.summary.json"),
            warmup=relative(target / "warmup.json"),
            records=relative(target / "benchmark.jsonl"),
            launch=relative(target / "launch.before.json"),
            launch_after=relative(target / "launch.after.json"),
            backend_epoch=epoch,
            reset_method="backend_restart",
            conditions_sha256=hashlib.sha256(json.dumps(conditions, sort_keys=True).encode()).hexdigest(),
        )
    )
    save_progress(manifest_path, manifest)
    report.update(
        passed=True,
        stage="complete",
        backend_epoch=epoch,
        failures=summary["failures"],
        requests=summary["requests"],
        core_freeze_sha256=frozen,
        scope="One diagnostic seed/arm; failures retained. Compare per metric, not cached totals alone.",
    )


def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "conditions", "workload", "manifest", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--arm", choices=("A0", "L0", "L1"), required=True)
    parser.add_argument("--api-pid", type=int, required=True)
    parser.add_argument("--status")
    parser.add_argument("--journal")
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--prefix-tokens", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--slo-ttft-ms", type=float, required=True)
    parser.add_argument("--slo-e2e-ms", type=float, required=True)
    args = parser.parse_args()
    if any(not math.isfinite(x) or x <= 0 for x in (args.rate, args.slo_ttft_ms, args.slo_e2e_ms)):
        parser.error("rate and SLOs must be positive finite values")
    if min(args.prefix_tokens, args.concurrency, args.api_pid) <= 0:
        parser.error("prefix length, concurrency and API PID must be positive")
    target = Path(args.output_dir)
    if target.exists():
        parser.error("output directory exists; preserve failed attempts and use a new directory")
    target.mkdir(parents=True)
    report = dict(passed=False, stage="starting", arm=args.arm)
    save_progress(target / "run.json", report)
    try:
        execute(args, target, report)
    except Exception as exc:
        report.update(passed=False, stage="failed", error=type(exc).__name__ + ": " + str(exc))
    save_progress(target / "run.json", report)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
