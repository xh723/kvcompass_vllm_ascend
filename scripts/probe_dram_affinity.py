"""Verify active DRAM routing and real CPU-cache reload after evicting a prefix from HBM."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import httpx
from probe_cache_locality import complete
from probe_hbm_recovery import settled_after_requests
from smoke_active import correlated, wait_for
from smoke_inprocess import read_rows, read_status

from kvcompass_ascend.config import Config
from kvcompass_ascend.index import DRAM, NONE, token_bytes
from kvcompass_ascend.native_build import save_progress
from kvcompass_ascend.readiness import assess


def read_inputs(args, cfg):
    prompt = json.loads(Path(args.prompt_tokens).read_text(encoding="utf-8"))
    fillers = json.loads(Path(args.filler_tokens).read_text(encoding="utf-8"))
    block_size = cfg.engine_contract["geometry"]["hash_block_size"]
    if not isinstance(prompt, list) or len(prompt) <= args.minimum_hit:
        raise ValueError("provide a rendered prompt longer than --minimum-hit")
    if not isinstance(fillers, list) or not fillers:
        raise ValueError("provide a nonempty JSON array of rendered filler prompts")
    first_blocks = set()
    for tokens in (prompt, *fillers):
        if not isinstance(tokens, list) or len(tokens) <= block_size:
            raise ValueError("each prompt must be a token-ID array longer than one hash block")
        token_bytes(tokens)
        first_blocks.add(tuple(tokens[:block_size]))
    if len(first_blocks) != len(fillers) + 1:
        raise ValueError("prompt and fillers must differ within the first hash block")
    return prompt, fillers


def engine_epochs(status):
    return {
        row["rank"]: row["engine_epoch"]
        for row in status.get("discovery", {}).get("ranks", [])
        if row.get("layout_verified") and row.get("coverage") == "complete" and row.get("engine_epoch")
    }


def real_cache(finish, client):
    local = finish.get("actual_local_cached_tokens")
    external = finish.get("actual_external_cached_tokens")
    total = finish.get("actual_cached_tokens")
    usage = client["cached_tokens"]
    return (
        all(type(count) is int and count >= 0 for count in (local, external, total))
        and total == local + external
        and (usage == total or (usage is None and total == 0))
    )


def assess_records(records, rows, workers, rank, minimum_hit):
    dispatches, finishes = [], []
    for request in records:
        case = {"id": request["client_request_id"]}
        dispatch, finish = correlated(rows, case), correlated(rows, case, "finish")
        if len(dispatch) != 1 or len(finish) != 1:
            raise ValueError("dispatch and finish must each appear once for " + request["case"])
        dispatches.append(dispatch[0])
        finishes.append(finish[0])
    decision = dispatches[-1].get("decision") or {}
    matches, tiers = decision.get("matches") or [], decision.get("tiers") or []
    cold, hot, reloaded = finishes[0], finishes[1], finishes[-1]
    checks = dict(
        exact_journal_counts=len([r for r in rows if r["type"] == "dispatch"]) == len(records)
        and len([r for r in rows if r["type"] == "finish"]) == len(records)
        and len({r["request_id"] for r in dispatches}) == len(records),
        pinned_and_active_requests_finish_on_expected_rank=all(
            dispatch["request_id"] == finish["request_id"]
            and dispatch["explicit_rank"] == request["requested_rank"]
            and dispatch["dispatch_rank"] == finish["engine_index"] == rank
            and not finish.get("engine_error")
            and not finish.get("abort_requested")
            for request, dispatch, finish in zip(records, dispatches, finishes)
        ),
        client_and_engine_cache_counts_agree=all(
            real_cache(finish, request) for finish, request in zip(finishes, records)
        ),
        initial_request_cold=cold.get("actual_cached_tokens") == 0,
        warmed_hbm_oracle=(hot.get("actual_local_cached_tokens") or 0) >= minimum_hit,
        fillers_cold=all(row.get("actual_cached_tokens") == 0 for row in finishes[2:-1]),
        active_chose_dram_holder=dispatches[-1]["routing_mode"] == "active"
        and dispatches[-1]["override_rank"] == dispatches[-1]["recommended_rank"] == rank
        and len(matches) == len(tiers) == workers
        and matches[rank] >= minimum_hit
        and tiers[rank] == DRAM
        and all(
            covered == 0 and tier == NONE
            for r, (covered, tier) in enumerate(zip(matches, tiers))
            if r != rank
        ),
        actual_reload_after_hbm_eviction=reloaded.get("actual_local_cached_tokens") == 0
        and (reloaded.get("actual_external_cached_tokens") or 0) >= minimum_hit,
        deterministic_output=len({records[0]["output_sha256"], records[1]["output_sha256"],
                                  records[-1]["output_sha256"]}) == 1,
    )
    return checks, {"dispatch": dispatches[-1], "finish": reloaded}


def run(args, result):
    cfg = Config.load(args.config)
    if not cfg.engine_state_dram or not cfg.engine_contract or cfg.policy != "kvcompass":
        raise ValueError("use the verified EngineState configuration for native DRAM affinity")
    if not 0 <= args.rank < cfg.workers:
        raise ValueError("rank outside actual DP topology")
    prompt, fillers = read_inputs(args, cfg)

    def ready_status():
        status = read_status(args.status)
        return status if status and assess(status, expected_config=cfg)["passed"] else None

    initial = wait_for(ready_status, args.wait, "DRAM readiness failed")
    epochs = engine_epochs(initial)
    if len(epochs) != cfg.workers or initial["pending_tracking"] or initial["reservation_count"]:
        raise ValueError("functional probe needs a complete directory and an idle exclusive backend epoch")

    args.model, args.output_tokens, args.output_digest = cfg.served_model, 1, True
    started = time.time()
    result.update(
        records=[], initial_status=initial, prompt_sha256=hashlib.sha256(token_bytes(prompt)).hexdigest(),
        rank=args.rank, minimum_hit=args.minimum_hit, filler_prompt_tokens=sum(map(len, fillers)),
    )
    save_progress(args.output, result)

    with httpx.Client(base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False) as client:
        requests = [("cold", prompt, args.rank), ("hbm_oracle", prompt, args.rank)]
        requests.extend((f"filler:{i}", tokens, args.rank) for i, tokens in enumerate(fillers))
        requests.append(("dram_probe", prompt, None))
        for case, tokens, rank in requests:
            row = complete(client, args, tokens, rank, case, result["records"], require_cache_usage=False)
            save_progress(args.output, result)
            if row["failed"] or row["usage"].get("completion_tokens") != 1:
                raise ValueError("functional request did not complete with one output token: " + case)

    def flushed_status():
        current = ready_status()
        if current and settled_after_requests(current, initial, len(result["records"])):
            return current
        return None

    final = wait_for(flushed_status, args.wait, "requests did not settle in the same exclusive API epoch")
    rows = read_rows(args.journal, initial["pid"], started)
    checks, probe = assess_records(result["records"], rows, cfg.workers, args.rank, args.minimum_hit)
    checks["same_engine_epochs"] = engine_epochs(final) == epochs
    checks["clean"] = all(
        final["counters"].get(name, 0) == initial["counters"].get(name, 0)
        for name in ("observer_errors", "actual_rank_mismatch", "tracking_expired", "journal_dropped")
    )
    result.update(passed=all(checks.values()), checks=checks, probe=probe, final_status=final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "status", "journal", "prompt-tokens", "filler-tokens", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--minimum-hit", type=int, default=30000)
    parser.add_argument("--wait", type=float, default=60)
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("use a new output file")
    if args.minimum_hit <= 0 or not math.isfinite(args.wait) or args.wait <= 0:
        parser.error("--minimum-hit and --wait must be positive")
    result = {"passed": False, "scope": "Functional DRAM affinity and reload on an idle backend"}
    try:
        run(args, result)
    except Exception as exc:
        result.update(passed=False, error=type(exc).__name__ + ": " + str(exc))
    save_progress(args.output, result)
    details = {"records", "initial_status", "final_status"}
    print(json.dumps({k: v for k, v in result.items() if k not in details}, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
