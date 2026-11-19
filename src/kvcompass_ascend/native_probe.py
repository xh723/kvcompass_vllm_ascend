"""First-insert CP/DP smoke in a fresh process; save a checkpoint before each native call."""

import argparse
import importlib.util
import json
from pathlib import Path

from .native_build import binding_portability, save_progress


def probe(binding_path, result, checkpoint):
    def phase(name):
        result["stage"] = name
        checkpoint(result)

    phase("import_binding")
    binding_path = Path(binding_path).resolve()
    if not binding_path.is_file():
        raise FileNotFoundError(f"native binding not found: {binding_path}")
    spec = importlib.util.spec_from_file_location("ludo_binding", binding_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"native binding format is unsupported on this Python: {binding_path}")
    binding = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(binding)
    result["portability"] = binding_portability(binding)
    phase("construct_cp_dp")
    cp, dp = binding.LudoControlPlane(128, 20261119), binding.LudoDataPlane()
    phase("bootstrap_empty_snapshot")
    dp.deserialize(cp.serialize_dp())
    expected = {}
    for i, key in enumerate((17, 1 << 40, (1 << 61) + 7, 99991)):
        phase("first_insert" if i == 0 else f"insert_{i}")
        value = (1 << (2 * i)) | 1
        update = cp.insert(key, value)
        if update["status"] < 0:
            raise RuntimeError("tiny smoke table unexpectedly requires a rebuild")
        dp.apply_insert(update["path"], value)
        expected[key] = value
        for live_key, packed in expected.items():
            if cp.lookup(live_key) != packed or dp.lookup(live_key) != packed:
                raise RuntimeError("first-insert CP/DP mismatch")
    phase("update_slot")
    key = next(iter(expected))
    update = cp.change_value(key, 85)
    dp.apply_update(update["bs"], 85)
    expected[key] = 85
    phase("resize_snapshot")
    cp.resize_capacity(512, True)
    dp.deserialize(cp.serialize_dp())
    if any(dp.lookup(k) != v for k, v in expected.items()):
        raise RuntimeError("CP/DP mismatch after resize")
    phase("remove_all")
    for key in expected:
        update = cp.change_value(key, 0)
        dp.apply_update(update["bs"], 0)
        cp.remove(key)
    dp.deserialize(cp.serialize_dp())
    if cp.size() != 0 or any(dp.lookup(k) for k in expected):
        raise RuntimeError("empty CP/DP still advertises removed keys")
    result.update(passed=True, stage="complete", inserted_keys=len(expected))
    checkpoint(result)


def main():
    import faulthandler

    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding-path", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = {"passed": False, "stage": "starting"}
    try:
        probe(args.binding_path, result, lambda data: save_progress(args.output, data))
    except Exception as exc:
        result["error"] = type(exc).__name__ + ": " + str(exc)
        save_progress(args.output, result)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
