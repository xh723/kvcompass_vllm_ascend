"""Build V6 from the verified V5 control, changing only reservation lifetime; no inference or fit."""

import argparse
import json
from pathlib import Path

from kvcompass_ascend.config import Config, with_completion_reservation


def run(config, output):
    target = Path(output)
    if target.exists():
        raise ValueError("output already exists; use a new path")
    source = Config.load(config)
    candidate = with_completion_reservation(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(candidate.to_dict(), indent=2) + "\n")
    return {
        "changed_fields": ["prefill_reservation_release"],
        "source_config_sha256": source.fingerprint(),
        "candidate_config_sha256": candidate.fingerprint(),
        "beta_ms_per_token": candidate.beta_ms_per_token,
        "prefill_reservation_release": candidate.prefill_reservation_release,
        "config": str(target),
        "scope": "Experimental API-local workload proxy held until completion; not physical prefill time",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.output), indent=2))


if __name__ == "__main__":
    main()
