"""Pinned warm probes during verified decode overlap; bounded, opt-in model export."""

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import statistics
import time
import uuid
from collections import defaultdict
from pathlib import Path

import httpx
from benchmark import TimedObserver, local_status
from p1_diagnostics import require

from kvcompass_ascend.config import Config
from kvcompass_ascend.native_build import save_progress


def monotone(values):
    """Equal-weight isotonic regression; do not convert a negative effect to a speedup."""
    blocks = []
    for value in values:
        blocks.append([max(0.0, value), 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            b, a = blocks.pop(), blocks.pop()
            blocks.append([a[0] + b[0], a[1] + b[1]])
    return [total / count for total, count in blocks for _ in range(count)]


def join_engine(records, journal, pid):
    ids = {row["client_request_id"]: row for row in records}
    events = defaultdict(lambda: defaultdict(list))
    for event in journal:
        if event.get("pid") != pid:
            continue
        matches = set(re.findall(r"[0-9a-f]{32}", str(event.get("external_request_id"))))
        matches |= set(re.findall(r"[0-9a-f]{32}", str(event.get("request_id"))))
        for rid in matches & ids.keys():
            events[rid][event["type"]].append(event)
    for rid, row in ids.items():
        kinds = events[rid]
        require(
            all(len(kinds[k]) == 1 for k in ("dispatch", "first_token", "finish")),
            "missing/duplicate engine lifecycle evidence",
        )
        dispatch, first, finish = (kinds[k][0] for k in ("dispatch", "first_token", "finish"))
        require(dispatch["dispatch_rank"] == finish["engine_index"] == row["rank"], "pinned engine mismatch")
        require(not finish.get("abort_requested") and not finish.get("engine_error"), "aborted/error sample")
        require(
            finish.get("actual_cached_tokens") == row["cached_tokens"], "client/engine cache usage differs"
        )
        stamps = [event.get("monotonic_ns", 0) for event in (dispatch, first, finish)]
        require(0 < stamps[0] <= stamps[1] <= stamps[2], "need ordered monotonic engine timestamps")
        row.update(
            engine_dispatch_ns=stamps[0],
            engine_first_ns=stamps[1],
            engine_finish_ns=stamps[2],
            engine_ms=(stamps[1] - stamps[0]) / 1e6,
            load_snapshot=dispatch.get("load_snapshot"),
        )


def fit(records, cfg, counts, repeats):
    """Last repeat at each rank/level is held out, never used to fit coefficients."""
    require(repeats >= 5, "at least five repetitions are required")
    probes = [row for row in records if row["kind"] == "probe"]
    require(len(probes) == cfg.workers * len(counts) * repeats, "incomplete probe design")
    services, tables, diagnostics = [], [], []
    for rank in range(cfg.workers):
        rows = [row for row in probes if row["rank"] == rank]
        require(all(not row["failed"] for row in rows), "failed probes are retained, not fitted")
        require(
            len({row["cached_tokens"] for row in rows}) == 1 and rows[0]["cached_tokens"] > 0,
            "cache coverage changed between idle and loaded probes",
        )
        require(len({row["prompt_tokens"] for row in rows}) == 1, "probe context changed")
        for count in counts:
            require(
                sorted(row["repeat"] for row in rows if row["count"] == count) == list(range(repeats)),
                "missing or duplicate repeat",
            )
        for row in rows:
            snap = row.get("load_snapshot") or {}
            require(snap.get("prefill_counts") == [0] * cfg.workers, "a prefill overlapped the probe")
            expected = [row["count"] if r == rank else 0 for r in range(cfg.workers)]
            require(
                snap.get("decode_counts") == expected and snap.get("native_inflight") == expected,
                "probe did not observe exactly the intended decode occupancy",
            )
            backgrounds = [b for b in records if b["kind"] == "background" and b["group"] == row["group"]]
            require(len(backgrounds) == row["count"], "missing background records")
            require(
                all(
                    not b["failed"]
                    and b["cached_tokens"] > 0
                    and b["engine_first_ns"] <= row["engine_dispatch_ns"]
                    and b["engine_finish_ns"] >= row["engine_first_ns"]
                    for b in backgrounds
                ),
                "background decoders did not remain alive through probe first token",
            )
        train = [row for row in rows if row["repeat"] < repeats - 1]
        held = [row for row in rows if row["repeat"] == repeats - 1]
        idle = statistics.median(row["engine_ms"] for row in train if row["count"] == 0)
        residual = rows[0]["prompt_tokens"] - rows[0]["cached_tokens"]
        service = idle - cfg.beta_ms_per_token[rank] * residual
        require(service >= 0, "cold beta overpredicts idle warm service; recalibrate beta/context first")
        table = [0.0] + monotone(
            [
                statistics.median(row["engine_ms"] for row in train if row["count"] == count) - idle
                for count in counts[1:]
            ]
        )
        errors = [abs(row["engine_ms"] - idle - table[counts.index(row["count"])]) for row in held]
        baseline = [abs(row["engine_ms"] - idle) for row in held]
        services.append(service)
        tables.append(table)
        diagnostics.append(
            {
                "rank": rank,
                "idle_engine_ms": idle,
                "heldout_mae_ms": statistics.mean(errors),
                "constant_idle_mae_ms": statistics.mean(baseline),
            }
        )
    old = statistics.mean(d["constant_idle_mae_ms"] for d in diagnostics)
    new = statistics.mean(d["heldout_mae_ms"] for d in diagnostics)
    accepted = (
        old > 1
        and new <= old * 0.9
        and all(d["heldout_mae_ms"] <= d["constant_idle_mae_ms"] * 1.1 + 5 for d in diagnostics)
    )
    lengths = {row["prompt_tokens"] for row in probes}
    require(len(lengths) == 1, "this model covers one measured prompt length")
    return {
        "schema": "phase-load-v1",
        "namespace": cfg.namespace,
        "served_model": cfg.served_model,
        "workers": cfg.workers,
        "beta_ms_per_token": cfg.beta_ms_per_token,
        "min_prompt_tokens": min(lengths),
        "max_prompt_tokens": max(lengths),
        "service_ms": services,
        "decode_counts": counts,
        "decode_queue_ms": tables,
    }, {
        "accepted": accepted,
        "per_rank": diagnostics,
        "heldout_mae_ms": new,
        "constant_idle_mae_ms": old,
        "criterion": "held-out MAE improves >=10%, no rank worse by >10%+5ms; not a routing benefit test",
    }


async def stream(client, cfg, tokens, rank, kind, count, repeat, group, output_tokens, records, ready=None):
    row = dict(
        client_request_id=uuid.uuid4().hex,
        rank=rank,
        kind=kind,
        count=count,
        repeat=repeat,
        group=group,
        prompt_tokens=len(tokens),
        failed=True,
        cached_tokens=None,
    )
    records.append(row)
    observer, started = TimedObserver(), time.perf_counter()
    try:
        async with client.stream(
            "POST",
            "/v1/completions",
            headers={"X-data-parallel-rank": str(rank)},
            json={
                "model": cfg.served_model,
                "prompt": tokens,
                "max_tokens": output_tokens,
                "ignore_eos": True,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "request_id": row["client_request_id"],
            },
        ) as response:
            row["status_code"] = response.status_code
            response.raise_for_status()
            async for chunk in response.aiter_bytes():
                observer.feed(chunk)
                if ready is not None and observer.first_token_at is not None:
                    ready.set()
        usage = observer.usage or {}
        row.update(
            cached_tokens=observer.cached,
            usage=usage,
            complete_stream=observer.saw_done,
            ttft_ms=(observer.first_token_at - started) * 1000 if observer.first_token_at else None,
            e2e_ms=(time.perf_counter() - started) * 1000,
        )
        row["failed"] = bool(
            observer.error
            or observer.first_token_at is None
            or not observer.saw_done
            or type(observer.cached) is not int
            or not 0 <= observer.cached < len(tokens)
            or usage.get("prompt_tokens") != len(tokens)
            or usage.get("completion_tokens") != output_tokens
        )
    except (httpx.HTTPError, ValueError) as exc:
        row["error"] = type(exc).__name__ + ": " + str(exc)
    finally:
        if ready is not None:
            ready.set()
    return row


async def settled(args, pid):
    since = time.time()
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        status = local_status(args.status)
        require(status["pid"] == pid, "API PID changed during calibration")
        require(
            not status.get("last_error") and not status["counters"].get("journal_dropped", 0),
            "observer error or journal loss",
        )
        if (
            status["updated_at"] >= since
            and not any(status.get(k, 1) for k in ("pending_tracking", "reservation_count", "journal_queued"))
            and not any(status.get("native_engine_inflight_last_observed", [1]))
        ):
            return status
        await asyncio.sleep(0.2)
    raise ValueError("backend did not settle; stop concurrent traffic before calibrating")


async def execute(args, cfg, report):
    initial = local_status(args.status)
    require(
        initial.get("mode") == "active"
        and initial.get("load_model") == "legacy"
        and initial["config_sha256"] == cfg.fingerprint(),
        "need the matching 0.7 legacy active observer",
    )
    pid = report["api_pid"] = initial["pid"]
    initial = await settled(args, pid)
    report["initial_status"] = initial
    counts = sorted(set(map(int, args.counts.split(","))))
    require(
        len(counts) >= 3 and counts[0] == 0 and counts[1] > 0 and counts[-1] <= 16,
        "need counts 0 and >=2 positive levels",
    )
    body = json.loads(next(line for line in Path(args.workload).read_text().splitlines() if line.strip()))
    require(
        isinstance(body.get("prompt"), list) and body.get("model") == cfg.served_model, "need token-ID trace"
    )
    length = len(body["prompt"])
    records = report["records"]
    rng = random.Random(args.seed)
    async with httpx.AsyncClient(
        base_url=cfg.upstream, timeout=args.timeout, trust_env=False, limits=httpx.Limits(max_connections=32)
    ) as client:
        for rank in range(cfg.workers):
            response = await client.post(
                "/tokenize",
                json={
                    "model": cfg.served_model,
                    "prompt": uuid.uuid4().hex
                    + "\n"
                    + "A shared calibration document about inference. " * length,
                },
            )
            response.raise_for_status()
            tokens = response.json()["tokens"][:length]
            require(len(tokens) == length, "tokenizer returned too few tokens")
            warm = await stream(client, cfg, tokens, rank, "warm", 0, -1, f"warm-{rank}", 1, records)
            require(not warm["failed"] and warm["cached_tokens"] == 0, "fresh document warmup was not cold")
            design = [(count, repeat) for repeat in range(args.repeats) for count in counts]
            rng.shuffle(design)
            for count, repeat in design:
                await settled(args, pid)
                group = f"{rank}-{count}-{repeat}"
                ready = [asyncio.Event() for _ in range(count)]
                tasks = [
                    asyncio.create_task(
                        stream(
                            client,
                            cfg,
                            tokens,
                            rank,
                            "background",
                            count,
                            repeat,
                            group,
                            args.background_tokens,
                            records,
                            event,
                        )
                    )
                    for event in ready
                ]
                try:
                    await asyncio.wait_for(asyncio.gather(*(event.wait() for event in ready)), args.timeout)
                    require(
                        not any(task.done() for task in tasks),
                        "background finished before probe; increase background-tokens",
                    )
                    probe = await stream(client, cfg, tokens, rank, "probe", count, repeat, group, 1, records)
                    require(not probe["failed"], "failed probe; no automatic retry")
                finally:
                    await asyncio.gather(*tasks)
                print(
                    json.dumps({"rank": rank, "count": count, "repeat": repeat, "records": len(records)}),
                    flush=True,
                )
                save_progress(args.output, report)
    report["final_status"] = await settled(args, pid)
    require(
        report["final_status"]["counters"].get("dispatches", 0) - initial["counters"].get("dispatches", 0)
        == len(records),
        "concurrent traffic contaminated calibration",
    )
    join_engine(
        records,
        [json.loads(line) for line in Path(args.journal).read_text().splitlines() if line.strip()],
        pid,
    )
    require(all(not row["failed"] for row in records), "failed background/warm samples retained")
    model, validation = fit(records, cfg, counts, args.repeats)
    report.update(
        fitted_parameters=model,
        validation=validation,
        measurements_valid=True,
        passed=validation["accepted"],
        stage="complete",
    )
    save_progress(args.output, report)
    if report["passed"]:
        model["source_sha256"] = hashlib.sha256(Path(args.output).read_bytes()).hexdigest()
        cfg.load_model, cfg.phase_load_model = "calibrated_phase", model
        cfg.validate()
        target = Path(args.output_config)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "workload", "status", "journal", "output", "output-config"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--counts", default="0,1,2,4")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--background-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    if (
        args.repeats < 5
        or args.background_tokens < 64
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
    ):
        parser.error("need repeats>=5, background-tokens>=64 and positive finite timeout")
    for name in (args.output, args.output_config):
        if Path(name).exists():
            parser.error("output already exists; use new paths, never overwrite failed attempts")
    cfg = Config.load(args.config)
    if cfg.load_model != "legacy":
        parser.error("measure on legacy load model before enabling fitted coefficients")
    report = dict(
        passed=False,
        stage="starting",
        measurements_valid=False,
        records=[],
        config_sha256=cfg.fingerprint(),
        workload_sha256=hashlib.sha256(Path(args.workload).read_bytes()).hexdigest(),
        scope=(
            "Fixed context, one rank at a time, warm cache and isolated decode interference. "
            "Not GPU queue time or throughput."
        ),
    )
    save_progress(args.output, report)
    try:
        asyncio.run(execute(args, cfg, report))
    except Exception as exc:
        report.update(passed=False, stage="failed", error=type(exc).__name__ + ": " + str(exc))
        save_progress(args.output, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("records", "initial_status", "final_status")},
            indent=2,
        )
    )
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
