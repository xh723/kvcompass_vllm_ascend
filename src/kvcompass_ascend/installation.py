"""Read-only audit of the plugin metadata vLLM actually discovers; never import plugin targets."""

import argparse
import importlib.metadata
import json
import os
import re
from pathlib import Path

EXPECTED = {
    "kvcompass_inprocess": "kvcompass_ascend.vllm_plugin:register",
    "kvcompass_batch_profile": "kvcompass_ascend.batch_profile:register",
}


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def audit(distributions=None, *, source_root=None):
    records, issues, registered = [], [], set()
    distributions = importlib.metadata.distributions() if distributions is None else distributions
    for dist in distributions:
        owner = dist.metadata.get("Name", "")
        own_distribution = canonical(owner) == "kvcompass-ascend"
        for entry in dist.entry_points:
            if entry.group != "vllm.general_plugins":
                continue
            owned = entry.name.startswith("kvcompass_") or entry.value.startswith("kvcompass_ascend.")
            if not own_distribution and not owned:
                continue
            record = dict(
                distribution=owner,
                version=dist.version,
                metadata_path=str(getattr(dist, "_path", dist.locate_file(""))),
                name=entry.name,
                target=entry.value,
            )
            records.append(record)
            if entry.name not in EXPECTED or EXPECTED[entry.name] != entry.value or not own_distribution:
                issues.append(dict(reason="unexpected_project_plugin_registration", **record))
            else:
                registered.add(entry.name)
    if set(EXPECTED) != registered:
        issues.append(
            dict(reason="missing_project_plugin_metadata", missing=sorted(set(EXPECTED) - registered))
        )
    package_root = Path(__file__).resolve().parent
    if (package_root / "oscar").exists():
        issues.append(dict(reason="retired_package_directory", path=str(package_root / "oscar")))
    if source_root is not None and package_root != Path(source_root).resolve() / "src/kvcompass_ascend":
        issues.append(dict(reason="loaded_from_another_checkout", package_root=str(package_root)))
    if "kvcompass_oscar" in os.environ.get("VLLM_PLUGINS", "").split(","):
        issues.append(dict(reason="retired_plugin_in_launch_environment"))
    return dict(
        passed=not issues,
        package_root=str(package_root),
        registrations=records,
        issues=issues,
        remediation="Stop the backend, then run python scripts/reinstall_clean.py from fix_main. "
        "This checks actual distribution metadata, not just pyproject.toml.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    result = audit(source_root=args.source_root)
    if not args.quiet or not result["passed"]:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
