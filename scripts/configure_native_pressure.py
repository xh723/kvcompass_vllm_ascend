"""Derive V7 from V5 without changing the backend, beta vector or reservation lifetime."""

import argparse
import json
from pathlib import Path

from kvcompass_ascend.config import Config, with_native_pressure_guard


def run(config, output):
    target = Path(output)
    if target.exists():
        raise ValueError("output already exists; use a new path")
    source = Config.load(config)
    candidate = with_native_pressure_guard(source)
    before, after = source.to_dict(), candidate.to_dict()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(candidate.to_dict(), indent=2) + "\n")
    return {
        "config": str(target),
        "config_sha256": candidate.fingerprint(),
        "changed_fields": [
            name
            for name in (
                "affinity_admission_enabled",
                "affinity_max_inflight_skew",
                "affinity_native_pressure_guard",
            )
            if before.get(name) != after.get(name)
        ],
        "scope": "Experimental cache-gain admission relative to the native rank, "
        "with native KV-pressure protection",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.output), indent=2))


if __name__ == "__main__":
    main()
