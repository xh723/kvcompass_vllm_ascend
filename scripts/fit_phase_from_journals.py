"""Fit a bounded phase-load-v2 candidate from existing AISBench trials, without inference."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

from kvcompass_ascend.config import Config
from kvcompass_ascend.journal_fit import fit_manifest
from kvcompass_ascend.native_build import save_progress


def run(config, manifest_path, output, output_config):
    output, output_config = Path(output), Path(output_config)
    if output.resolve() == output_config.resolve() or output.exists() or output_config.exists():
        raise ValueError("use two new output paths; never overwrite prior results/configs")
    report = {"passed": False, "stage": "reading", "scope": "Offline AISBench journal fit; sends no requests"}
    try:
        cfg = Config.load(config)
        manifest_path = Path(manifest_path).resolve()
        raw = manifest_path.read_bytes()
        report["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        model, result = fit_manifest(json.loads(raw), cfg, manifest_path.parent, progress=report)
        report.update(
            result,
            fitted_parameters={k: v for k, v in model.items() if k != "source_sha256"},
            passed=result["validation"]["accepted"],
            stage="complete",
        )
        candidate = copy.deepcopy(cfg)
        candidate.load_model, candidate.phase_load_model = "calibrated_phase", model
        candidate.validate()
        save_progress(output, report)
        if report["passed"]:
            model["source_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
            candidate.validate()
            output_config.parent.mkdir(parents=True, exist_ok=True)
            with output_config.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(candidate.to_dict(), indent=2) + "\n")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        report.update(passed=False, stage="rejected", error=f"{type(exc).__name__}: {exc}")
        save_progress(output, report)
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "manifest", "output", "output-config"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    report = run(args.config, args.manifest, args.output, args.output_config)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
