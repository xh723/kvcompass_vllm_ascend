import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvcompass_ascend import index, native_build, native_probe


def script(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_repairs_cover_slot_search_negative_status_and_locator_packing(tmp_path):
    original = native_build.bundled_root()
    manifest = json.loads((original / "source_manifest.json").read_text(encoding="utf-8"))
    before = {p: (original / p).read_bytes() for p in manifest["files"]}
    prepared = tmp_path / "prepared"
    report = native_build.prepare_sources(original, prepared)
    assert report["portability_revision"] == 1
    assert {p for p, record in report["files"].items() if record["modified"]} == set(native_build.REPAIRS)
    for p, data in before.items():
        assert (original / p).read_bytes() == data
        if p not in native_build.REPAIRS:
            assert (prepared / p).read_bytes() == data
    ludo = (prepared / native_build.LUDO_HEADER).read_text(encoding="utf-8")
    othello = (prepared / native_build.OTHELLO_HEADER).read_text(encoding="utf-8")
    assert ludo.count("inline int FindFreeSlot(") == 2
    assert "int target_slot = -1;" in ludo and "int free_slot = FindFreeSlot(entry.bucket);" in ludo
    assert "int slotWithNewKey = -1" in ludo and "int firstUnusedNewSlot = -1;" in ludo
    assert "throw std::out_of_range" in ludo
    assert "signed char status = 0;" in othello and "char left" not in othello
    assert othello.count("int left = int(offset)") == 4
    assert "static_assert" in (prepared / native_build.BINDING).read_text(encoding="utf-8")


def test_repair_fails_on_changed_source_context_and_same_destination(tmp_path):
    with pytest.raises(ValueError, match="context changed"):
        native_build.repair_text(native_build.LUDO_HEADER, "different header revision")
    with pytest.raises(ValueError, match="distinct"):
        native_build.prepare_sources(tmp_path, tmp_path)


@pytest.mark.parametrize(
    "info",
    [
        None,
        {},
        {"revision": 0},
        {
            "revision": 1,
            "slot_index_signed": True,
            "othello_status_signed": False,
        },
    ],
)
def test_old_or_incomplete_binary_is_rejected(info):
    binding = SimpleNamespace() if info is None else SimpleNamespace(portability_info=lambda: info)
    with pytest.raises(RuntimeError, match="rebuild"):
        native_build.binding_portability(binding)


def test_explicit_signed_types_allow_unsigned_plain_char():
    info = {
        "revision": 1,
        "plain_char_signed": False,
        "slot_index_signed": True,
        "othello_status_signed": True,
    }
    assert native_build.binding_portability(SimpleNamespace(portability_info=lambda: info)) == info
    assert "-funsigned-char" in script("build_ludo").compile_flags("aarch64", "unsigned")
    assert "-fsigned-char" in script("build_ludo").compile_flags("x86_64", "signed")


def test_unsafe_binding_is_rejected_before_any_native_constructor(cfg, monkeypatch):
    root = native_build.bundled_root()
    authority = SimpleNamespace(
        __file__=root / "realmachine/src/ludo/authority_table.py",
        _HAS_NATIVE=True,
        _ext=SimpleNamespace(),
        AuthorityLudoTable=lambda *a, **k: pytest.fail("unsafe constructor"),
    )
    dataplane = SimpleNamespace(__file__=root / "realmachine/src/ludo/dataplane_table.py", _HAS_NATIVE=True)
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setattr(
        index.importlib,
        "import_module",
        lambda name: authority if name.endswith("authority_table") else dataplane,
    )
    with pytest.raises(RuntimeError, match="old native binding"):
        index.NativeIndex(cfg)
    authority._ext = SimpleNamespace(
        __file__=str(root / "wrong_directory.so"),
        portability_info=lambda: {"revision": 1, "slot_index_signed": True, "othello_status_signed": True},
    )
    with pytest.raises(RuntimeError, match="outside native_build_dir"):
        index.NativeIndex(cfg)


def test_validation_checkpoints_first_write_before_calling_native(cfg, tmp_path, monkeypatch):
    module = script("validate_native")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg.to_dict()))
    args = SimpleNamespace(config=str(config_path), capacity=64, seed=1, keys=8)

    def first_write(*args):
        raise RuntimeError("first write failed")

    monkeypatch.setattr(module, "NativeIndex", lambda cfg: SimpleNamespace(set=first_write))
    journal = []
    with pytest.raises(RuntimeError, match="first write failed"):
        module.validate(args, {}, lambda data: journal.append(copy.deepcopy(data)))
    assert journal[-1]["stage"] == "first_insert" and journal[-1]["native_constructed"]


def test_signal_report_preserves_saved_worker_stage(tmp_path, monkeypatch):
    module = script("validate_native")
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys, "argv", ["validate_native.py", "--config", "unused.json", "--output", str(output)]
    )

    def native_crash(*args, **kwargs):
        native_build.save_progress(
            output, {"passed": False, "stage": "first_insert", "native_constructed": True}
        )
        return subprocess.CompletedProcess([], -11)

    monkeypatch.setattr(module.subprocess, "run", native_crash)
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 1
    report = json.loads(output.read_text())
    assert report["stage"] == "first_insert" and report["worker_signal"] == "SIGSEGV"
    assert not output.with_suffix(".json.progress.tmp").exists()


def test_build_probe_checkpoints_before_first_native_insert(tmp_path, monkeypatch):
    def crash(*args):
        raise RuntimeError("simulated insert failure")

    binding = SimpleNamespace(
        portability_info=lambda: {"revision": 1, "slot_index_signed": True, "othello_status_signed": True},
        LudoControlPlane=lambda *args: SimpleNamespace(serialize_dp=lambda: b"empty", insert=crash),
        LudoDataPlane=lambda: SimpleNamespace(deserialize=lambda data: None),
    )
    monkeypatch.setattr(
        native_probe.importlib.util,
        "spec_from_file_location",
        lambda *args: SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module: None)),
    )
    monkeypatch.setattr(native_probe.importlib.util, "module_from_spec", lambda spec: binding)
    output = tmp_path / "probe.json"
    (tmp_path / "binding.so").touch()
    with pytest.raises(RuntimeError, match="simulated insert failure"):
        native_probe.probe(
            tmp_path / "binding.so", {"passed": False}, lambda data: native_build.save_progress(output, data)
        )
    assert json.loads(output.read_text())["stage"] == "first_insert"
