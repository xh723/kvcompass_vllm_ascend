"""Derive one explicit experiment configuration without editing a calibrated source."""

import argparse
import json
from pathlib import Path

from kvcompass_ascend.config import Config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy", default="kvcompass")
    parser.add_argument("--index-backend", choices=("exact", "native"), default="exact")
    parser.add_argument("--native-build-dir", default=".build/native")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    cfg.policy, cfg.index_backend = args.policy, args.index_backend
    if args.index_backend == "native":
        cfg.native_build_dir = str(Path(args.native_build_dir).resolve())
    cfg.validate()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "config": str(output),
                "config_sha256": cfg.fingerprint(),
                "policy": cfg.policy,
                "index_backend": cfg.index_backend,
            }
        )
    )


if __name__ == "__main__":
    main()
