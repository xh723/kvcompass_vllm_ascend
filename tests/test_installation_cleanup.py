"""Stale entry points are installation defects; do not hide their import errors with a whitelist."""

import importlib.metadata
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from kvcompass_ascend.installation import EXPECTED, audit


def distribution(name="kvcompass-ascend", extra=None, path="installed.dist-info"):
    points = [
        importlib.metadata.EntryPoint(name=n, value=v, group="vllm.general_plugins")
        for n, v in EXPECTED.items()
    ]
    if extra:
        points.append(
            importlib.metadata.EntryPoint(name=extra[0], value=extra[1], group="vllm.general_plugins")
        )
    return NS(
        metadata={"Name": name},
        version="0.18.1",
        entry_points=points,
        _path=Path(path),
        locate_file=lambda p: Path("."),
    )


def test_audit_detects_stale_registration_and_reports_exact_owner_without_importing_it(monkeypatch):
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    clean = distribution()
    assert audit([clean])["passed"]
    stale = distribution(
        extra=("kvcompass_oscar", "kvcompass_ascend.oscar.plugin:register"), path="old-copy.egg-info"
    )
    result = audit([clean, stale])
    assert not result["passed"]
    bad = result["issues"][0]
    assert bad["name"] == "kvcompass_oscar" and bad["metadata_path"] == "old-copy.egg-info"
    assert bad["distribution"] == "kvcompass-ascend"


def test_legitimate_editable_duplicate_metadata_and_foreign_plugins_are_not_removed(monkeypatch):
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    other = NS(
        metadata={"Name": "vllm-ascend"},
        version="0.30.0",
        entry_points=[
            importlib.metadata.EntryPoint(
                name="ascend", value="vllm_ascend:register", group="vllm.platform_plugins"
            )
        ],
    )
    assert audit([distribution(), distribution(path="source.egg-info"), other])["passed"]
    impostor = distribution(name="other-package")
    assert not audit([distribution(), impostor])["passed"]


def test_missing_metadata_and_stale_environment_do_not_pass_preflight(monkeypatch):
    assert not audit([])["passed"]
    monkeypatch.setenv("VLLM_PLUGINS", "ascend,kvcompass_oscar")
    result = audit([distribution()])
    assert not result["passed"]
    assert any(i["reason"] == "retired_plugin_in_launch_environment" for i in result["issues"])


def cleanup_module():
    path = Path(__file__).parents[1] / "scripts/reinstall_clean.py"
    spec = importlib.util.spec_from_file_location("reinstall_cleanup_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cleanup_moves_only_project_artifacts_and_preserves_native_binary_and_reference_projects(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname="kvcompass-ascend"')
    files = (
        "src/kvcompass_ascend/__init__.py",
        "src/kvcompass_ascend/oscar/__pycache__/plugin.pyc",
        "src/kvcompass_ascend.egg-info/entry_points.txt",
        "kvcompass_ascend.egg-info/entry_points.txt",
        "build/lib/kvcompass_ascend/oscar/plugin.py",
        ".build/native_v031/ludo_binding.so",
        "new_oscar_ascend/keep.txt",
        "results/keep.json",
    )
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("preserve")
    result = cleanup_module().retire_checkout(root)
    assert result["moved"] == [
        "src/kvcompass_ascend/oscar",
        "src/kvcompass_ascend.egg-info",
        "kvcompass_ascend.egg-info",
        "build",
    ]
    for path in files[:5]:
        if path != "src/kvcompass_ascend/__init__.py":
            assert (Path(result["backup"]) / path).read_text() == "preserve"
            assert not (root / path).exists()
    for path in (files[0], *files[5:]):
        assert (root / path).read_text() == "preserve"


def test_cleanup_refuses_checkout_which_still_declares_the_retired_component(tmp_path):
    (tmp_path / "src/kvcompass_ascend").mkdir(parents=True)
    (tmp_path / "src/kvcompass_ascend/__init__.py").write_text("")
    (tmp_path / "pyproject.toml").write_text('kvcompass_oscar="kvcompass_ascend.oscar.plugin:register"')
    with pytest.raises(ValueError, match="declares"):
        cleanup_module().retire_checkout(tmp_path)
