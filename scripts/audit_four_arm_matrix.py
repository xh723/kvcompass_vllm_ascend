"""Audit normalized AISBench results for one deployment and one external pool size.

B1 = native, A1 = offload, B2 = KVCompass, A3 = both. Record the actual arm and
commit on each trial. Use a unique engine_epoch (or rank epochs separated by |).
dataset_sha256 identifies the ordered input. deployment_sha256 is the SHA256 of
the common experiment settings, including model, topology, runtime, pool size,
protocol, calibration, routing policy, client and cold-start procedure. Exclude
arm switches, dataset, timestamps, epochs and paths to output files.
Use the actual prompt_tokens and output_tokens summed over measured requests.
Exclude warmups and probes. Use unrounded timings where available. Times are in
ms except duration_s, which is the whole run. Record output_tok_s from AISBench.
Input, total token and request throughputs are derived from counts and duration.
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import fmean

REQUESTS = {"hit80": 228, "hit50": 233, "hit30": 190}
ARMS = ("B1", "A1", "B2", "A3")
ROUTING_PAIR = ("control", "candidate")
PAIRS = (("B1", "A1"), ("B1", "B2"), ("B1", "A3"), ("A1", "A3"), ("B2", "A3"))
LATENCIES = ("ttft", "tpot", "e2el")
MEASURED = ["duration_s", "output_tok_s"] + [
    f"{name}_{stat}_ms" for name in LATENCIES for stat in ("avg", "p50", "p95", "p99")
]
METRICS = MEASURED + ["input_tok_s", "total_tok_s", "requests_per_s"]
COLUMNS = (
    "dataset rep arm commit engine_epoch dataset_sha256 deployment_sha256 "
    "cc requests succeeded failed prompt_tokens output_tokens"
).split() + MEASURED


def schedule(datasets, reps, *, routing_pair=False):
    """Rotate first arm and neighbours across repetitions and workloads."""
    for rep in range(1, reps + 1):
        for offset, dataset in enumerate(datasets):
            if routing_pair:
                order = ROUTING_PAIR if (rep + offset) % 2 else reversed(ROUTING_PAIR)
                for arm in order:
                    yield dataset, rep, arm
                continue
            for step in (0, 1, 3, 2):
                yield dataset, rep, ARMS[(step + rep - 1 + offset) % 4]


def measurements(row, prompt_tokens):
    counts = ("cc", "requests", "succeeded", "failed")
    n = REQUESTS[row["dataset"]]
    for k, expected in zip(counts, (64, n, n, 0)):
        if int(row[k]) != expected:
            raise ValueError(f"{k} must equal {expected}")
    values = {k: float(row[k]) for k in MEASURED}
    for key, value in values.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid {key}")
    for name in LATENCIES:
        quantiles = [values[f"{name}_p{p}_ms"] for p in (50, 95, 99)]
        if quantiles != sorted(quantiles):
            raise ValueError(f"unordered {name} percentiles")
    # Summary tables may round both duration and output rate to one decimal place.
    seconds, rate = values["duration_s"], values["output_tok_s"]
    output = int(row["output_tokens"])
    if not (seconds - 0.05) * (rate - 0.05) <= output <= (seconds + 0.05) * (rate + 0.05):
        raise ValueError("duration_s and output_tok_s inconsistent with output_tokens")
    if output != n * 512:
        raise ValueError(
            f"output_tok_s agrees with actual output_tokens={output}, but the fixed workload "
            f"requires {n} successful requests x 512 = {n * 512} output tokens"
        )
    values.update(
        input_tok_s=prompt_tokens / seconds,
        total_tok_s=(prompt_tokens + output) / seconds,
        requests_per_s=n / seconds,
    )
    return values


def paired(arms, *, routing_pair=False):
    comparisons = (ROUTING_PAIR,) if routing_pair else PAIRS
    changes = {
        f"{b}_vs_{a}": {m: 100 * (arms[b][m] / arms[a][m] - 1) for m in METRICS} for a, b in comparisons
    }
    if routing_pair:
        return dict(change_pct=changes)
    interaction = {m: (arms["A3"][m] - arms["A1"][m]) - (arms["B2"][m] - arms["B1"][m]) for m in METRICS}
    return dict(change_pct=changes, interaction=interaction)


def means(rows):
    return {m: fmean(row[m] for row in rows) for m in METRICS}


def paired_spread(rows):
    """Expose sign reversals and ranges without making a significance claim."""
    result = {}
    for metric in METRICS:
        changes = [r[metric] for r in rows]
        direction = -1 if metric.endswith("_ms") or metric == "duration_s" else 1
        result[metric] = dict(
            min_pct=min(changes),
            max_pct=max(changes),
            improved=sum(change * direction > 0 for change in changes),
            worsened=sum(change * direction < 0 for change in changes),
            tied=changes.count(0),
        )
    return result


def audit(stream, datasets=tuple(REQUESTS), reps=3, *, routing_pair=False):
    reader = csv.DictReader(stream, strict=True)
    header = reader.fieldnames or []
    if len(header) != len(set(header)) or set(COLUMNS) - set(header):
        raise ValueError("duplicate or missing CSV columns, see --template")
    expected = set(schedule(datasets, reps, routing_pair=routing_pair))
    arms = ROUTING_PAIR if routing_pair else ARMS
    epochs, records, fingerprints, inputs = set(), {}, {}, {}
    for raw in reader:
        try:
            if None in raw or any(not (raw[k] or "").strip() for k in COLUMNS):
                raise ValueError("empty field or extra CSV value")
            row = {k: raw[k].strip() for k in COLUMNS}
            key = row["dataset"], int(row["rep"]), row["arm"]
            if key not in expected or key in records:
                raise ValueError(f"unexpected or duplicate trial {key}")
            for name in ("commit", "deployment_sha256", "dataset_sha256"):
                value = row[name].lower()
                pattern = r"[a-f0-9]{7,40}" if name == "commit" else r"[a-f0-9]{64}"
                scope = key[0] if name == "dataset_sha256" else name
                if not re.fullmatch(pattern, value) or fingerprints.setdefault(scope, value) != value:
                    raise ValueError(f"invalid or mismatched {name}")
            for epoch in row["engine_epoch"].split("|"):
                epoch = epoch.strip()
                if not epoch or epoch in epochs:
                    raise ValueError("empty or reused engine epoch")
                epochs.add(epoch)
            prompt_tokens = int(row["prompt_tokens"])
            if prompt_tokens <= 0 or inputs.setdefault(key[0], prompt_tokens) != prompt_tokens:
                raise ValueError(f"invalid or mismatched prompt_tokens for {key[0]}")
            records[key] = measurements(row, prompt_tokens)
        except ValueError as exc:
            raise ValueError(f"line {reader.line_num}: {exc}") from exc
    missing = expected - records.keys()
    if missing:
        raise ValueError(f"missing {len(missing)} trials including {sorted(missing)[0]}")
    if len({fingerprints[d] for d in datasets}) != len(datasets):
        raise ValueError("distinct datasets cannot share dataset_sha256")
    results = {}
    for ds in datasets:
        runs = [{a: records[ds, i, a] for a in arms} for i in range(1, reps + 1)]
        pairs = [paired(run, routing_pair=routing_pair) for run in runs]
        aggregate = {
            a: REQUESTS[ds] * 512 * reps / math.fsum(run[a]["duration_s"] for run in runs) for a in arms
        }
        results[ds] = dict(
            dataset_sha256=fingerprints[ds],
            requests_per_trial=REQUESTS[ds],
            prompt_tokens_per_trial=inputs[ds],
            output_tokens_per_trial=REQUESTS[ds] * 512,
            arm_means={a: means([run[a] for run in runs]) for a in arms},
            aggregate_output_tok_s=aggregate,
            aggregate_output_change_pct={
                f"{b}_vs_{a}": 100 * (aggregate[b] / aggregate[a] - 1)
                for a, b in ((ROUTING_PAIR,) if routing_pair else PAIRS)
            },
            paired_mean_change_pct={
                k: means([p["change_pct"][k] for p in pairs]) for k in pairs[0]["change_pct"]
            },
            paired_spread={
                k: paired_spread([p["change_pct"][k] for p in pairs]) for k in pairs[0]["change_pct"]
            },
            per_rep={i: p for i, p in enumerate(pairs, 1)},
        )
        if not routing_pair:
            results[ds]["mean_interaction"] = means([p["interaction"] for p in pairs])
    return dict(
        passed=True,
        scope="CSV consistency using supplied epochs and hashes. No independent restart or accuracy check.",
        interpretation="Higher output throughput is primary. Aggregate uses total output / total duration. "
        "Report latency and paired direction separately. Passing certifies consistency only.",
        routing_pair=routing_pair,
        screen_only=reps == 1,
        trials=len(records),
        cc=64,
        output_tokens_per_request=512,
        commit=fingerprints["commit"],
        deployment_sha256=fingerprints["deployment_sha256"],
        datasets=results,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--template", type=Path, help="write a blank trial manifest in suggested run order")
    mode.add_argument("--input", type=Path, help="read the filled UTF-8 CSV")
    parser.add_argument("--output", type=Path, help="write JSON results to a new file instead of stdout")
    parser.add_argument("--datasets", nargs="+", choices=REQUESTS, default=list(REQUESTS))
    parser.add_argument(
        "--routing-pair",
        action="store_true",
        help="compare control vs candidate on one stack instead of a four-arm matrix",
    )
    parser.add_argument("--reps", type=int, choices=(1, 3), default=3, help="use 1 for screening only")
    args = parser.parse_args()
    if len(set(args.datasets)) != len(args.datasets) or (args.template and args.output):
        parser.error("use unique datasets and specify --output only with --input")
    try:
        target = args.template or args.output
        if target:
            target.parent.mkdir(parents=True, exist_ok=True)
        if args.template:
            with target.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS)
                writer.writeheader()
                for dataset, rep, arm in schedule(args.datasets, args.reps, routing_pair=args.routing_pair):
                    writer.writerow(dict(dataset=dataset, rep=rep, arm=arm))
            return
        with args.input.open(encoding="utf-8-sig", newline="") as stream:
            report = audit(stream, args.datasets, args.reps, routing_pair=args.routing_pair)
        payload = json.dumps(report, indent=2, allow_nan=False)
        if target:
            with target.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
        else:
            print(payload)
    except (csv.Error, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
