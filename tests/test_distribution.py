"""The installed distribution carries its native source; no checkout-relative assumptions."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def test_installed_build_has_all_pinned_sources_and_cli_without_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    target = tmp_path / "installed"
    stale = target / "kvcompass_ascend/oscar"
    stale.mkdir(parents=True)
    (stale / "plugin.py").write_text("raise AssertionError('must never be shipped')")
    (target / "kvcompass_ascend/retired_module.py").write_text("raise AssertionError('stale build')")
    child = subprocess.run(
        [sys.executable, "setup.py", "build_py", "--build-lib", str(target)],
        cwd=root,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=60,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert not stale.exists() and not (target / "kvcompass_ascend/retired_module.py").exists()
    source = target / "kvcompass_ascend/_vendor/kvcompass"
    manifest = json.loads((source / "source_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 18
    for relative, expected in manifest["files"].items():
        assert hashlib.sha256((source / relative).read_bytes()).hexdigest() == expected
    env = dict(
        os.environ, PYTHONPATH=str(target) + os.pathsep + str(root / "tmp/python-deps"), PYTHONUTF8="1"
    )
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "from kvcompass_ascend.native_build import bundled_root; "
            "from kvcompass_ascend.build_native_cli import verify_bundle; "
            "assert verify_bundle(bundled_root())['files'] == 18; "
            "import sys, importlib; sys.path.insert(0, str(bundled_root() / 'realmachine')); "
            "authority = importlib.import_module('src.ludo.authority_table'); "
            "dataplane = importlib.import_module('src.ludo.dataplane_table'); print(bundled_root())",
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=30,
    )
    assert probe.returncode == 0, probe.stderr
    assert str(source) in probe.stdout
    help_result = subprocess.run(
        [sys.executable, "-m", "kvcompass_ascend.build_native_cli", "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=30,
    )
    assert help_result.returncode == 0
