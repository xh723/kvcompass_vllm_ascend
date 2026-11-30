"""Include the pinned native build closure in wheels as well as editable checkouts."""

import hashlib
import json
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self):
        # Recreate only our generated package tree: old build/lib files survive a branch switch otherwise.
        build_root = Path(self.build_lib).resolve()
        package = build_root / "kvcompass_ascend"
        source_package = Path(__file__).resolve().parent / "src/kvcompass_ascend"
        if package.resolve() == source_package.resolve():
            raise ValueError("build_lib must be distinct from the source package")
        if package.exists():
            if package.is_symlink() or not package.resolve().is_relative_to(build_root):
                raise ValueError("unexpected build symlink: " + str(package))
            shutil.rmtree(package)
        super().run()
        source = Path(__file__).resolve().parent / "third_party/kvcompass"
        manifest = json.loads((source / "source_manifest.json").read_text(encoding="utf-8"))
        self.vendor_outputs = []
        for relative in ["source_manifest.json", *manifest["files"]]:
            data = (source / relative).read_bytes()
            if (
                relative in manifest["files"]
                and hashlib.sha256(data).hexdigest() != manifest["files"][relative]
            ):
                raise ValueError("Native source hash mismatch: " + relative)
            target = Path(self.build_lib) / "kvcompass_ascend/_vendor/kvcompass" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            self.vendor_outputs.append(str(target))

    def get_outputs(self, include_bytecode=1):
        return super().get_outputs(include_bytecode) + getattr(self, "vendor_outputs", [])


setup(cmdclass={"build_py": BuildPy})
