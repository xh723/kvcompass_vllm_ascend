"""Build an opt-in V8 admission variant from a frozen V5 config; no inference or fitting."""

import argparse
import json
from pathlib import Path

from kvcompass_ascend.config import Config, with_native_gain_guard


def run(config, output):
    target = Path(output)
    if target.exists():
        raise ValueError("output already exists; use a new path")
    source = Config.load(config)
    candidate = with_native_gain_guard(source)
    before, after = source.to_dict(), candidate.to_dict()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(after, stream, indent=2)
        stream.write("\n")
    return dict(
        config=str(target),
        config_sha256=candidate.fingerprint(),
        changed_fields=sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k)),
        scope="Positive estimated unpriced latency and reuse gain over native; not a benefit guarantee",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.output), indent=2))
