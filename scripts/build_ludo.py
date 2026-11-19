"""Build the unmodified author's binding in this project's build directory on Linux."""

import argparse
import hashlib
import json
import platform
import sys
import sysconfig
import time
from pathlib import Path


def compile_flags(machine):
    flags = ["-std=c++17", "-O3", "-DNDEBUG", "-Wno-unused-result"]
    if machine.lower() in ("x86_64", "amd64"):
        flags += ["-mavx", "-maes"]
    elif machine.lower() not in ("aarch64", "arm64"):
        raise ValueError(f"Unvalidated CPU architecture: {machine}")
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
    args = parser.parse_args()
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
    root = original / "realmachine"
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
    flags = compile_flags(platform.machine())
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
    output = Path(args.output).resolve()
    command.build_lib = str(output)
    command.build_temp = str(output / "temp")
    command.ensure_finalized()
    command.run()
    binaries = list(output.glob("ludo_binding*.so"))
    if not binaries:
        raise RuntimeError("compiler returned without producing ludo_binding*.so")
    result["binaries"] = [
        {"path": str(p), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in binaries
    ]
    print(f"Built native binding in {output}; original sources were not modified")


if __name__ == "__main__":
    main()
