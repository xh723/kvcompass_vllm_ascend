"""Offline completed-progress cost calibration; never launches inference or changes beta."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

from kvcompass_ascend.config import Config, strict_json
from kvcompass_ascend.engine_fit import fit_manifest


def run(config, manifest, output, output_config):
    output, output_config = Path(output), Path(output_config)
    if output.exists() or output_config.exists() or output.resolve() == output_config.resolve():
        raise ValueError("use distinct new report/config paths")
    candidate = None
    try:
        cfg, manifest_path = Config.load(config), Path(manifest).resolve()
        raw = manifest_path.read_bytes()
        model, report = fit_manifest(strict_json(raw.decode("utf-8")), cfg, manifest_path.parent)
        if model["accepted"]:
            candidate = copy.deepcopy(cfg)
            candidate.hbm_load_mode = "observe" if model.get("shadow_only") else "active"
            candidate.hbm_load_model = model
            candidate.validate()
        report.update(
            manifest_sha256=hashlib.sha256(raw).hexdigest(),
            fitted_model=model,
            passed=model["accepted"],
            output_mode=candidate.hbm_load_mode if candidate else None,
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report = dict(
            passed=False, validation=dict(accepted=False), error=type(exc).__name__ + ": " + str(exc)
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    if report["passed"]:
        output_config.parent.mkdir(parents=True, exist_ok=True)
        with output_config.open("x", encoding="utf-8") as stream:
            json.dump(candidate.to_dict(), stream, indent=2, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "manifest", "output", "output-config"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    report = run(args.config, args.manifest, args.output, args.output_config)
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "output_mode": report.get("output_mode"),
                "validation": report["validation"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
