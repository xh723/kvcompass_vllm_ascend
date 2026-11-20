"""Bind the accepted P1 candidate to live launch evidence before stopping it."""

import argparse
import math
import time
from pathlib import Path

from benefit_protocol import capture
from p1_diagnostics import load_json, require

from kvcompass_ascend.native_build import save_progress


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p1-dir")
    parser.add_argument("--conditions", help="For new formal trials without a P1 directory")
    parser.add_argument("--arm", choices=("A0", "A3"), default="A3")
    parser.add_argument("--max-pair-gap-hours", type=float, default=6)
    parser.add_argument("--api-pid", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    require(math.isfinite(args.max_pair_gap_hours) and args.max_pair_gap_hours > 0, "invalid pair window")
    require(bool(args.p1_dir) != bool(args.conditions), "provide either --p1-dir or --conditions")
    if args.p1_dir:
        root = Path(args.p1_dir)
        manifest = load_json(root / "manifest.json")
        require(
            time.time() - load_json(root / "benchmark.summary.json")["started_at_unix"]
            <= args.max_pair_gap_hours * 3600,
            "P1 is too old; rerun A3 before stopping it for a native pair",
        )
        require(
            args.arm == "A3"
            and load_json(root / "run.json").get("passed") is True
            and load_json(root / "diagnosis.json").get("passed") is True,
            "candidate P1 did not pass",
        )
        evidence = capture(args.api_pid, "A3", manifest["reference_conditions"])
        require(
            evidence["identity"]["epoch"] == manifest["observed_api_identity"]["epoch"],
            "candidate API has ended or changed; do not substitute another instance",
        )
    else:
        evidence = capture(args.api_pid, args.arm, load_json(args.conditions))
    require(not Path(args.output).exists(), "launch evidence already exists; preserve it")
    save_progress(args.output, evidence)
    print("Captured accepted candidate launch; no process or inference state changed")


if __name__ == "__main__":
    main()
