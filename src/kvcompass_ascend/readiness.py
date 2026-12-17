"""Machine-readable readiness without a bootstrap inference request."""

import argparse
import json
import math
import os
import time
from pathlib import Path

from .config import Config, strict_json


def _external_evidence(status, cfg, now):
    """A cold, idle store cannot prove the query path. Audit it separately after traffic."""
    workers = cfg.workers if cfg else len(status.get("engine_progress") or [])
    result = []
    for rank, row in enumerate(status.get("engine_progress") or []):
        observer = (row.get("registry") or {}).get("offload_tier_observer") or {}
        age = observer.get("last_success_age_s")
        received = row.get("received_age_s")
        ttl = observer.get("ttl_s")
        valid = all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in (age, received, ttl))
        elapsed = now - status.get("updated_at", now)
        fresh = (
            valid
            and observer.get("healthy") is True
            and age + received + max(0, elapsed) < ttl
            and (not cfg or received + max(0, elapsed) < cfg.event_ttl_s)
        )
        result.append(
            dict(
                rank=rank,
                fresh=fresh,
                key_info_flag=observer.get("key_info_flag"),
                ssd_enabled=observer.get("ssd_enabled"),
                ssd_filtered_blocks=observer.get("ssd_filtered_blocks"),
                confirmed=observer.get("confirmed"),
                last_error=observer.get("last_error"),
                last_success_age_s=age,
                oldest_evidence_age_s=observer.get("oldest_evidence_age_s"),
                per_group=observer.get("per_group"),
                **(
                    dict(
                        checkpoint_results=observer.get("checkpoint_results"),
                        shared_view=observer.get("shared_view"),
                        scope=observer.get("scope"),
                    )
                    if observer.get("backend") == "oscar_checkpoint_v1"
                    else {}
                ),
            )
        )
    return dict(
        ready=bool(workers and len(result) == workers and all(row["fresh"] for row in result)),
        ranks=result,
    )


def assess(
    status,
    *,
    expected_mode="active",
    expected_config=None,
    max_age_s=3,
    now=None,
    require_offload_tiers=False,
    require_ssd_evidence=False,
    require_dram_only=False,
    require_guarded_load=False,
    require_receive_recovery=False,
    require_oscar_checkpoints=False,
):
    now = time.time() if now is None else now
    checks = dict(
        fresh=type(status.get("updated_at")) in (int, float) and 0 <= now - status["updated_at"] <= max_age_s,
        mode=status.get("mode") == expected_mode,
        runtime_ready=status.get("readiness", {}).get("ready") is True,
        not_closed=not status.get("closed", False),
        healthy=status.get("last_error") is None,
        config=expected_config is None or status.get("config_sha256") == expected_config.fingerprint(),
    )
    if expected_mode == "active":
        checks["active_enabled"] = status.get("effective_active") is True
    if require_guarded_load or require_receive_recovery:
        progress = status.get("engine_progress") or []
        registries = [row.get("registry") or {} for row in progress]
        ttl = expected_config.event_ttl_s if expected_config else max_age_s
        checks["offload_state_fresh"] = bool(
            status.get("engine_state_offload") is True
            and progress
            and (not expected_config or len(progress) == expected_config.workers)
            and all(
                type(row.get("received_age_s")) in (int, float)
                and 0 <= row["received_age_s"] + max(0, now - status["updated_at"]) < ttl
                for row in progress
            )
        )
        if require_guarded_load:
            guards = [r.get("offload_lookup_guard") or {} for r in registries]
            checks["guard_installed"] = bool(guards) and all(
                g.get("applied") is True and g.get("rejected_plans") == 0 for g in guards
            )
            checks["guarded_load_observed"] = any(
                type(g.get("guarded_loads")) is int and g["guarded_loads"] > 0 for g in guards
            )
        if require_receive_recovery:
            recoveries = [r.get("receive_recovery") or {} for r in registries]
            checks["receive_failure_observed"] = any(
                type(r.get("failures")) is int and r["failures"] > 0 for r in recoveries
            )
            checks["receive_recovery_complete"] = bool(recoveries) and all(
                r.get("pending") is False
                and type(r.get("failures")) is int
                and r["failures"] >= 0
                and r["failures"] == r.get("rebuilds")
                and type(r.get("revision")) is int
                and type(row.get("revision")) is int
                and (1 if r["failures"] else 0) <= r["revision"] <= row["revision"]
                for r, row in zip(recoveries, progress)
            )
    external = None
    if status.get("engine_state_offload_tiers") is True:
        external = _external_evidence(status, expected_config, now)
    if require_offload_tiers or require_ssd_evidence or require_dram_only or require_oscar_checkpoints:
        checks["offload_observers_fresh"] = bool(external and external["ready"])
    if require_oscar_checkpoints:
        ranks = external["ranks"] if external else []
        checks["oscar_verified_checkpoints"] = bool(ranks) and all(
            isinstance(row.get("checkpoint_results"), dict)
            and type(row.get("confirmed")) is int
            and row["confirmed"] > 0
            and row.get("key_info_flag") == 0
            for row in ranks
        )
        if status.get("cpu_scope") == "shared" or status.get("ssd_scope") == "shared":
            checks["oscar_shared_view"] = (
                bool(ranks)
                and all(row.get("shared_view") is True and row.get("scope") for row in ranks)
                and len({row["scope"] for row in ranks}) == 1
            )
    if require_ssd_evidence or require_dram_only:
        # A shared pool need not expose a complete block to every DP rank.
        # Observations are cumulative metadata, not physical read counts.
        ranks = external["ranks"] if external else []
        checks["all_media_queries"] = bool(ranks) and all(
            type(row["key_info_flag"]) is int and row["key_info_flag"] == 0 for row in ranks
        )
        groups = [group for row in ranks for group in (row["per_group"] or {}).values()]
        # One OSCAR observation proves an entire TP-complete checkpoint. Never
        # multiply it into synthetic per-group hits.
        groups.extend(
            {"query_results": row["checkpoint_results"]}
            for row in ranks
            if isinstance(row.get("checkpoint_results"), dict)
        )
    if require_ssd_evidence:
        ssd_counts = (g.get("query_results", {}).get("SSD") for g in groups)
        checks["ssd_block_observed"] = status.get("engine_state_ssd") is True and any(
            type(count) is int and count > 0 for count in ssd_counts
        )
    if require_dram_only:
        checks["shared_dram_only"] = (
            status.get("engine_state_offload") is True
            and status.get("engine_state_ssd") is False
            and status.get("cpu_scope") == "shared"
            and bool(ranks)
            and all(row["ssd_enabled"] is False for row in ranks)
            and all(row.get("shared_view", True) is True for row in ranks)
            and len({row.get("scope") for row in ranks}) <= 1
        )
        checks["no_ssd_observed"] = all(row["ssd_filtered_blocks"] == 0 for row in ranks) and all(
            g.get("ssd_only_shards") == 0
            and g.get("ssd_with_gva_shards") == 0
            and g.get("query_results", {}).get("SSD", 0) == 0
            for g in groups
        )
        cpu_counts = (g.get("query_results", {}).get("CPU") for g in groups)
        checks["dram_block_observed"] = any(type(count) is int and count > 0 for count in cpu_counts)
    if expected_config and expected_config.engine_state_enabled:
        checks["authoritative_state"] = status.get("engine_state_enabled") is True
        checks["offload_scope"] = (
            status.get("engine_state_offload", False) is expected_config.engine_state_offload
        )
        checks["offload_tiers_scope"] = (
            status.get("engine_state_offload_tiers", False) is expected_config.engine_state_offload_tiers
        )
        checks["dram_scope"] = status.get("engine_state_dram", False) is expected_config.engine_state_dram
        checks["ssd_scope"] = status.get("engine_state_ssd", False) is expected_config.engine_state_ssd
    if expected_config and expected_config.index_backend == "native":
        checks["native_loaded"] = status.get("index_backend", "").startswith("native-ludo")
        checks["membership_filter_matches"] = bool(
            status.get("index", {}).get("membership_filter", {}).get("bytes")
        ) == bool(expected_config.native_filter_bits)
    if os.name == "posix":
        pid = status.get("pid")
        checks["api_process_exists"] = type(pid) is int and Path(f"/proc/{pid}/stat").is_file()
        if checks["api_process_exists"]:
            try:
                fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                boot = next(
                    int(line.split()[1])
                    for line in Path("/proc/stat").read_text().splitlines()
                    if line.startswith("btime ")
                )
                process_start = boot + int(fields[19]) / os.sysconf("SC_CLK_TCK")
                checks["same_api_epoch"] = status.get("started_at", 0) >= process_start - 1
            except (OSError, ValueError, IndexError, StopIteration):
                checks["same_api_epoch"] = False
    return dict(
        passed=all(checks.values()),
        checks=checks,
        disabled_reasons=status.get("readiness", {}).get("disabled_reasons", []),
        last_error=status.get("last_error"),
        mode=status.get("mode"),
        offload_observers=external,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", required=True)
    parser.add_argument("--config")
    parser.add_argument("--mode", choices=("active", "shadow"), default="active")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument(
        "--require-offload-tiers",
        action="store_true",
        help="require a fresh MemCache metadata query on every engine after probe traffic",
    )
    medium = parser.add_mutually_exclusive_group()
    parser.add_argument(
        "--require-oscar-checkpoints",
        action="store_true",
        help="after probing each rank, require live complete OSCAR checkpoints and compatible views",
    )
    parser.add_argument(
        "--require-guarded-load",
        action="store_true",
        help="after an aligned MTP probe, require guards on all ranks and a positive capped load plan",
    )
    parser.add_argument(
        "--require-receive-recovery",
        action="store_true",
        help="only after a receive fault, require a completed rebuild and current API views",
    )
    medium.add_argument(
        "--require-ssd-evidence",
        action="store_true",
        help="require fresh all-media queries and an SSD block seen since startup or receive recovery",
    )
    medium.add_argument(
        "--require-dram-only",
        action="store_true",
        help="require shared MemCache DRAM, fresh all-media queries, a CPU block and no SSD sightings",
    )
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or not 0 <= args.timeout <= 600:
        parser.error("timeout must be finite and within 0..600 seconds")
    cfg = Config.load(args.config) if args.config else None
    deadline = time.monotonic() + args.timeout
    while True:
        try:
            status = strict_json(Path(args.status).read_text(encoding="utf-8"))
            result = assess(
                status,
                expected_mode=args.mode,
                expected_config=cfg,
                require_offload_tiers=args.require_offload_tiers,
                require_ssd_evidence=args.require_ssd_evidence,
                require_dram_only=args.require_dram_only,
                require_guarded_load=args.require_guarded_load,
                require_receive_recovery=args.require_receive_recovery,
                require_oscar_checkpoints=args.require_oscar_checkpoints,
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            result = dict(passed=False, error=type(exc).__name__ + ": " + str(exc))
        if result["passed"] or time.monotonic() >= deadline:
            print(json.dumps(result, indent=2))
            raise SystemExit(0 if result["passed"] else 1)
        time.sleep(0.2)


if __name__ == "__main__":
    main()
