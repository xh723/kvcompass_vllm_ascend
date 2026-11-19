"""Build the unmodified author's binding in this project's build directory on Linux."""

import argparse
import platform
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import Distribution


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-root", default="../KVCompass")
    parser.add_argument("--output", default=".build/native")
    args = parser.parse_args()
    if platform.system() != "Linux":
        raise SystemExit("Build native Ludo on the target Linux host; CPU reference tests work on Windows.")
    root = Path(args.original_root).resolve() / "realmachine"
    source = root / "src/ludo"
    smash = root / "deps/smash"
    paths = [
        source / "ludo_binding.cpp",
        source / "smash_runtime_stubs.cpp",
        smash / "utils/farmhash/farmhash.cc",
        smash / "utils/hashutil.cc",
    ]
    if any(not p.exists() for p in paths):
        raise SystemExit("Author's vendored Smash source is incomplete")
    machine = platform.machine().lower()
    flags = ["-std=c++17", "-O3", "-DNDEBUG", "-Wno-unused-result"]
    if machine in ("x86_64", "amd64"):
        flags += ["-mavx", "-maes"]
    elif machine not in ("aarch64", "arm64"):
        raise SystemExit(f"Unvalidated CPU architecture: {machine}")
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
    print(f"Built native binding in {output}; original sources were not modified")


if __name__ == "__main__":
    main()
