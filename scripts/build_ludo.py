"""Build an audited portability copy, then require an isolated first-insert smoke."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

from kvcompass_ascend.native_build import prepare_sources, save_progress


def compile_flags(machine, char_mode="native"):
    flags = ["-std=c++17", "-O3", "-DNDEBUG", "-Wno-unused-result"]
    if machine.lower() in ("x86_64", "amd64"):
        flags += ["-mavx", "-maes"]
    elif machine.lower() not in ("aarch64", "arm64"):
        raise ValueError(f"Unvalidated CPU architecture: {machine}")
    if char_mode not in ("native", "signed", "unsigned"):
        raise ValueError("char mode must be native, signed or unsigned")
    if char_mode != "native":
        flags.append(f"-f{char_mode}-char")
    return flags


def verify_bundle(root):
    manifest = root / "source_manifest.json"
    if not manifest.is_file():
        return {"verified": False, "reason": "external source, no bundled manifest"}
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for relative, expected in data["files"].items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Native source hash mismatch: {relative}")
    return {"verified": True, "upstream_commit": data["upstream_commit"], "files": len(data["files"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--original-root", default=str(Path(__file__).resolve().parents[1] / "third_party/kvcompass")
    )
    parser.add_argument("--output", default=".build/native")
    parser.add_argument("--report", default="results/native_build.json")
    parser.add_argument("--char-mode", choices=("native", "signed", "unsigned"), default="native")
    parser.add_argument("--smoke-timeout", type=float, default=30)
    args = parser.parse_args()
    if args.smoke_timeout <= 0:
        parser.error("smoke-timeout must be positive")
    result = {
        "passed": False,
        "os": platform.system(),
        "machine": platform.machine(),
        "python": sys.version,
        "soabi": sysconfig.get_config_var("SOABI"),
    }
    started = time.perf_counter()
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    try:
        build(args, result)
        result["passed"] = True
    except Exception as exc:
        result["error"] = type(exc).__name__ + ": " + str(exc)
    result["elapsed_s"] = time.perf_counter() - started
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


def build(args, result):
    if platform.system() != "Linux":
        raise RuntimeError("Build native Ludo on Linux; Windows CPU tests do not compile the extension")
    from pybind11.setup_helpers import Pybind11Extension, build_ext
    from setuptools import Distribution

    original = Path(args.original_root).resolve()
    result["sources"] = verify_bundle(original)
    output = Path(args.output).resolve()
    result["repairs"] = prepare_sources(original, output / "prepared_source")
    root = output / "prepared_source/realmachine"
    source = root / "src/ludo"
    smash = root / "deps/smash"
    paths = [
        source / "ludo_binding.cpp",
        source / "smash_runtime_stubs.cpp",
        smash / "utils/farmhash/farmhash.cc",
        smash / "utils/hashutil.cc",
    ]
    if any(not p.exists() for p in paths):
        raise RuntimeError("Author's vendored Smash source is incomplete")
    flags = compile_flags(platform.machine(), args.char_mode)
    result["compile_flags"] = flags
    extension = Pybind11Extension(
        "ludo_binding",
        sources=[str(p) for p in paths],
        include_dirs=[str(smash)],
        libraries=["ssl", "crypto", "pthread"],
        extra_compile_args=flags,
    )
    distribution = Distribution(
        {"name": "kvcompass-native-binding", "ext_modules": [extension], "cmdclass": {"build_ext": build_ext}}
    )
    command = distribution.get_command_obj("build_ext")
    command.build_lib = str(output)
    command.build_temp = str(output / "temp")
    command.ensure_finalized()
    command.force = True  # Header edits and compiler flags alone may not invalidate setuptools objects.
    command.run()
    binary = Path(command.get_ext_fullpath("ludo_binding")).resolve()
    if not binary.is_file():
        raise RuntimeError("compiler returned without producing ludo_binding*.so")
    result["binaries"] = [
        {"path": str(p), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in (binary,)
    ]
    smoke = output / "first_insert_smoke.json"
    save_progress(smoke, {"passed": False, "stage": "launching"})
    try:
        child = subprocess.run(
            [
                sys.executable,
                "-m",
                "kvcompass_ascend.native_probe",
                "--binding-path",
                str(binary),
                "--output",
                str(smoke),
            ],
            timeout=args.smoke_timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        result["first_insert_smoke"] = (
            json.loads(smoke.read_text(encoding="utf-8")) if smoke.is_file() else {"passed": False}
        )
        result["first_insert_smoke"]["timed_out"] = True
        raise RuntimeError("native first-insert smoke timed out") from None
    result["first_insert_smoke"] = (
        json.loads(smoke.read_text(encoding="utf-8")) if smoke.is_file() else {"passed": False}
    )
    result["first_insert_smoke"]["worker_exit_code"] = child.returncode
    if child.returncode or not result["first_insert_smoke"].get("passed"):
        raise RuntimeError("native first-insert smoke failed; inspect saved stage and worker exit code")
    print(f"Built and probed native binding in {output}; upstream sources were not modified")


if __name__ == "__main__":
    main()
