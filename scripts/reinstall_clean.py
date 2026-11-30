"""Remove retired checkout artifacts, uninstall old project metadata, reinstall this checkout, then audit."""

import argparse
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def project_metadata():
    return sorted(
        str(getattr(dist, "_path", dist.locate_file("")))
        for dist in importlib.metadata.distributions()
        if re.sub(r"[-_.]+", "-", dist.metadata.get("Name", "")).lower() == "kvcompass-ascend"
    )


def retire_checkout(root):
    root = Path(root).resolve()
    if not (root / "pyproject.toml").is_file() or not (root / "src/kvcompass_ascend/__init__.py").is_file():
        raise ValueError("not a project checkout")
    manifest = (root / "pyproject.toml").read_text(encoding="utf-8")
    if "kvcompass_ascend.oscar" in manifest or "kvcompass_oscar" in manifest:
        raise ValueError("checkout declares the retired plugin; switch to the fixed branch first")
    relative_paths = (
        "src/kvcompass_ascend/oscar",
        "src/kvcompass_ascend.egg-info",
        "kvcompass_ascend.egg-info",
        "src/kvcompass-ascend.egg-info",
        "kvcompass-ascend.egg-info",
        "build",
    )
    # Validate every target before moving artifacts; preserve independent projects and native builds.
    targets = []
    for relative in relative_paths:
        path = root / relative
        if path.exists():
            resolved = path.resolve()
            if path.is_symlink() or not resolved.is_relative_to(root) or resolved == root:
                raise ValueError("cleanup target escapes checkout: " + str(path))
            targets.append((relative, path))
    if not targets:
        return dict(moved=[], backup=None)
    (root / "tmp").mkdir(exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix="retired-install-", dir=root / "tmp"))
    for relative, path in targets:
        destination = backup / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(destination))
    return dict(moved=[relative for relative, _ in targets], backup=str(backup))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.audit_only:
        print(json.dumps(dict(project_metadata=project_metadata()), indent=2))
        return
    result = dict(passed=False, python=sys.executable)
    env = dict(os.environ)
    env["KVCOMPASS_INPROCESS_MODE"] = "off"
    env.pop("KVCOMPASS_OSCAR_ENABLED", None)
    if "VLLM_PLUGINS" in env:
        env["VLLM_PLUGINS"] = ",".join(p for p in env["VLLM_PLUGINS"].split(",") if p != "kvcompass_oscar")
    try:
        result["checkout_cleanup"] = retire_checkout(ROOT)
        for _ in range(8):
            previous = project_metadata()
            if not previous:
                break
            subprocess.run(
                [sys.executable, "-m", "pip", "uninstall", "--yes", "kvcompass-ascend"],
                env=env,
                cwd=ROOT,
                check=True,
            )
            remaining = project_metadata()
            if remaining == previous:
                raise RuntimeError("pip could not remove project metadata: " + repr(remaining))
        if project_metadata():
            raise RuntimeError("too many duplicate project installations; inspect --audit-only")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", str(ROOT)],
            cwd=ROOT,
            env=env,
            check=True,
        )
        # A fresh interpreter sees the new editable finder/metadata; do not trust this process's import cache.
        subprocess.run(
            [sys.executable, "-m", "kvcompass_ascend.installation", "--source-root", str(ROOT)],
            cwd=ROOT,
            env=env,
            check=True,
        )
        result["passed"] = True
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        result["error"] = type(exc).__name__ + ": " + str(exc)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
