"""Build a shared-beta V5 control variant for the homogeneous Ascend DP replicas; no inference or fit."""

import argparse
import json
from pathlib import Path

from kvcompass_ascend.config import Config, with_shared_beta


def run(config, output):
    target = Path(output)
    if target.exists():
        raise ValueError("output already exists; use a new path")
    source = Config.load(config)
    candidate = with_shared_beta(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(candidate.to_dict(), indent=2) + "\n")
    return {
        "source_beta_ms_per_token": source.beta_ms_per_token,
        "shared_beta_ms_per_token": candidate.beta_ms_per_token[0],
        "source_relative_spread": (max(source.beta_ms_per_token) - min(source.beta_ms_per_token))
        / candidate.beta_ms_per_token[0],
        "changed_fields": ["beta_ms_per_token"] if source.to_dict() != candidate.to_dict() else [],
        "config": str(target),
        "scope": "Homogeneous-worker hypothesis only; no LLM training, inference or automatic deployment",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.output), indent=2))


if __name__ == "__main__":
    main()
