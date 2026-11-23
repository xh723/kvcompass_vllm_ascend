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
ERROR_COUNTERS = (
    "observer_errors",
    "journal_dropped",
    "tracking_overflow_or_duplicate",
    "tracking_expired",
    "actual_rank_mismatch",
    "send_failed",
)


def runtime_identity(status, cfg, api_pid):
    require(
        status.get("pid") == api_pid and status.get("config_sha256") == cfg.fingerprint(),
        "active config/API PID differs from study arm",
    )
    require(
        (status.get("mode"), status.get("index_backend"), status.get("policy"), status.get("load_model"))
        == ("active", "exact-reference", "kvcompass", cfg.load_model),
        "active runtime differs from study arm",
    )
    require(
        not status.get("closed")
        and not status.get("active_disabled_by_file")
        and status.get("last_error") is None
        and status.get("index", {}).get("healthy") is not False,
        "active runtime is closed, disabled or unhealthy",
    )
    require(
        not any(status.get("counters", {}).get(name, 0) for name in ERROR_COUNTERS),
        "observer error or evidence loss; retain the failed trial",
    )


def journal_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def pristine_start(args, cfg):
    """The first directed warmup creates the lazy runtime; never send a bootstrap probe."""
    status_present = Path(args.status).exists()
    if status_present:
        status = local_status(args.status)
        runtime_identity(status, cfg, args.api_pid)
        require(
            not any(status.get("counters", {}).get(name, 0) for name in ("dispatches", "finished"))
            and status.get("pending_tracking") == status.get("reservation_count") == 0,
            "restart fully; do not run smoke, calibration or a status-creation probe first",
        )
    journal_present = Path(args.journal).exists()
    if journal_present:
        require(
            not any(row.get("type") == "dispatch" for row in journal_rows(args.journal)),
            "journal is not pristine; use a fully restarted backend and new paths",
        )
    return dict(
        status_present_before_warmup=status_present,
        journal_present_before_warmup=journal_present,
        bootstrap_requests=0,
        strategy="first directed cold warmup initializes the lazy runtime",
    )


def warmup_journal(args, families):
    rows = journal_rows(args.journal)
    dispatches = [row for row in rows if row.get("type") == "dispatch"]
    finishes = [row for row in rows if row.get("type") == "finish"]
    require(
        len(dispatches) == len(finishes) == len(families),
        "warmup journal is incomplete or contains other requests",
    )
    require(
        all(row.get("pid") == args.api_pid for row in dispatches + finishes),
        "warmup journal belongs to another API PID",
    )
    ids = [row["request_id"] for row in dispatches]
    completed = {row["request_id"]: row for row in finishes}
    require(
        len(set(ids)) == len(completed) == len(families) and set(ids) == set(completed),
        "warmup dispatch/finish IDs are duplicated or mismatched",
    )
    for row, family in zip(dispatches, families):
        finished = completed[row["request_id"]]
        require(
            row["dispatch_rank"] == row.get("explicit_rank") == finished["engine_index"] == family["rank"],
            "warmup did not run on the directed engine",
        )
        require(
            finished.get("actual_cached_tokens") == family["cached_tokens"] == 0
            and finished.get("first_token_seen") is True
            and not finished.get("abort_requested")
            and not finished.get("engine_error"),
            "warmup client/engine cache feedback differs or failed",
        )
    return dict(
        passed=True,
        dispatches=len(dispatches),
        finished=len(finishes),
        unique_requests=len(set(ids)),
        engines_match=True,
        actual_cached_tokens=0,
    )


def warmup_ready(args, cfg, families, warmed_at):
    """Wait for the first post-warmup snapshot, including journal flush and discovery readiness."""
    deadline = time.monotonic() + getattr(args, "warmup_wait_s", 30.0)
    reason = "status has not been created by the lazy runtime"
    while time.monotonic() < deadline:
        if not Path(args.status).exists():
            time.sleep(0.2)
            continue
        status = local_status(args.status)
        runtime_identity(status, cfg, args.api_pid)
        counters = status.get("counters", {})
        require(
            counters.get("dispatches", 0) <= len(families) and counters.get("finished", 0) <= len(families),
            "warmup-only counts exceeded; prior requests or concurrent traffic were present",
        )
        ranks = status.get("discovery", {}).get("ranks", [])
        checks = {
            "snapshot_after_warmup": status["updated_at"] >= warmed_at,
            "exact_warmup_counts": counters.get("dispatches") == counters.get("finished") == len(families),
            "tracking_drained": status.get("pending_tracking") == status.get("reservation_count") == 0,
            "native_drained": status.get("native_pending_last_observed") == 0
            and not any(status.get("native_engine_inflight_last_observed", [1])),
            "journal_flushed": status.get("journal_queued") == 0 and Path(args.journal).exists(),
            "metrics_fresh": status.get("metrics_fresh") is True,
            "events_fresh": len(ranks) == cfg.workers and all(rank.get("fresh") for rank in ranks),
        }
        if all(checks.values()):
            return status, warmup_journal(args, families)
        reason = ", ".join(name for name, passed in checks.items() if not passed)
        time.sleep(0.2)
    raise ValueError(
        "warmup readiness timed out: " + reason + "; check actual status/journal paths and observer logs"
    )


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
        report["startup"] = pristine_start(args, cfg)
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
    epoch = before["identity"]["epoch"]
    require(all(entry["backend_epoch"] != epoch for entry in manifest["trials"]), "API epoch reused; restart")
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
    report.update(stage="warmup", workload_sha256=digest, expected_warmup_requests=len(prefixes))
    save_progress(target / "run.json", report)
    warming = dict(passed=False, require_cold=True, families=[], workload_sha256=digest)
    try:
        with httpx.Client(base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False) as client:
            warm(cfg, prefixes, client, warming, require_cold=True)
    finally:
        save_progress(target / "warmup.json", warming)
    if args.arm != "A0":
        report.update(stage="awaiting_warmup")
        save_progress(target / "run.json", report)
        state, journal_check = warmup_ready(args, cfg, warming["families"], time.time())
        save_progress(target / "warmup.status.json", state)
        save_progress(target / "warmup.audit.json", journal_check)
        report["warmup_audit"] = journal_check
    report.update(stage="benchmark")
    save_progress(target / "run.json", report)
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
    parser.add_argument(
        "--warmup-wait-s",
        type=float,
        default=30,
        help="Wait for lazy status creation, post-warmup flush and fresh discovery; sends no probe",
    )
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--prefix-tokens", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--slo-ttft-ms", type=float, required=True)
    parser.add_argument("--slo-e2e-ms", type=float, required=True)
    args = parser.parse_args()
    if any(
        not math.isfinite(x) or x <= 0
        for x in (args.rate, args.slo_ttft_ms, args.slo_e2e_ms, args.warmup_wait_s)
    ):
        parser.error("rate, SLOs and warmup wait must be positive finite values")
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
