"""Record trial artifacts and an operator-observed restart epoch without restarting anything."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from kvcompass_ascend.native_build import save_progress


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="results/r4_trials.json")
    parser.add_argument("--conditions", required=True)
    parser.add_argument("--arm", choices=("A0", "A1", "A2", "A3", "A4"), required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--warmup", required=True)
    parser.add_argument("--backend-epoch", required=True, help="Actual API PID plus its process start time")
    parser.add_argument("--launch", help="Live launch capture for benefit-v064 experiments")
    parser.add_argument("--launch-after", help="Post-measurement native launch capture")
    parser.add_argument("--records", help="Client JSONL records for benefit-v064 reports")
    args = parser.parse_args()
    conditions = json.loads(Path(args.conditions).read_text(encoding="utf-8"))
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    json.loads(Path(args.warmup).read_text(encoding="utf-8"))
    if not summary["label"].startswith(args.arm + ":"):
        parser.error("summary label must start with ARM:")
    path = Path(args.manifest).resolve()
    manifest = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {"conditions": conditions, "trials": []}
    )
    if manifest["conditions"] != conditions:
        parser.error("common conditions changed; start a different experiment manifest")
    if any(
        t["backend_epoch"] == args.backend_epoch
        or t["summary"] == os.path.relpath(Path(args.summary).resolve(), path.parent)
        for t in manifest["trials"]
    ):
        parser.error("backend epoch or summary already recorded; restart per trial")
    manifest["trials"].append(
        {
            "arm": args.arm,
            "summary": os.path.relpath(Path(args.summary).resolve(), path.parent),
            "warmup": os.path.relpath(Path(args.warmup).resolve(), path.parent),
            "backend_epoch": args.backend_epoch,
            "reset_method": "backend_restart",
            "conditions_sha256": hashlib.sha256(json.dumps(conditions, sort_keys=True).encode()).hexdigest(),
        }
    )
    if manifest.get("protocol", {}).get("revision") == "benefit-v064":
        if not args.launch or not args.records or (args.arm == "A0" and not args.launch_after):
            parser.error("benefit-v064 needs --launch, --records and A0 --launch-after")
    for name, source in (
        ("launch", args.launch),
        ("launch_after", args.launch_after),
        ("records", args.records),
    ):
        if source:
            manifest["trials"][-1][name] = os.path.relpath(Path(source).resolve(), path.parent)
    save_progress(path, manifest)
    print(str(path))


if __name__ == "__main__":
    main()
