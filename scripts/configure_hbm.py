"""Create explicit, independently labeled HBM control/observation/native variants without inference."""

import argparse
import copy
import json
from pathlib import Path

from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_state import layout_contract
from kvcompass_ascend.layout import parse_layouts


def variants(
    cfg,
    layouts,
    *,
    native_build_dir=None,
    engine_state_period_s=None,
    index_capacity=None,
    max_nodes_per_rank=None,
):
    cfg.validate()
    if (
        not cfg.affinity_enabled
        or cfg.policy != "kvcompass"
        or cfg.index_backend != "exact"
        or cfg.load_model != "legacy"
        or cfg.affinity_admission_enabled
        or cfg.migration_enabled
        or cfg.prefill_reservation_release != "first_token"
        or cfg.hbm_load_mode != "off"
    ):
        raise ValueError("EngineState variants require an unchanged exact first-token baseline")
    if len(set(cfg.beta_ms_per_token)) != 1:
        raise ValueError("use the existing measured shared-beta V5; this tool does not fit beta")
    if set(layouts) != set(range(cfg.workers)) or not all(
        r.get("engine_state_enabled") for r in layouts.values()
    ):
        raise ValueError("need new state-enabled layout from every actual DP rank")
    contracts = [layout_contract(row) for row in layouts.values()]
    if any(value != contracts[0] for value in contracts):
        raise ValueError("rank layout contracts differ")
    if cfg.engine_contract is not None and cfg.engine_contract != contracts[0]:
        raise ValueError("source V5 belongs to another backend contract; do not transfer its calibration")
    control = copy.deepcopy(cfg)
    control.engine_state_enabled = True
    control.engine_state_offload = bool(contracts[0].get("engine_state_offload", False))
    offload_tiers = bool(contracts[0].get("engine_state_offload_tiers", False))
    control.cpu_enabled = bool(contracts[0].get("engine_state_dram", False)) or offload_tiers
    control.ssd_enabled = bool(contracts[0].get("engine_state_ssd", False))
    if not control.ssd_enabled:
        control.ssd_scope = "per_rank"
    if not offload_tiers:
        control.cpu_scope = "per_rank"
    elif cfg.engine_contract is None:
        control.cpu_scope = "shared"
        if control.ssd_enabled:
            control.ssd_scope = "shared"
    control.engine_contract = contracts[0]
    if engine_state_period_s is not None:
        control.engine_state_period_s = engine_state_period_s
    if index_capacity is not None:
        control.index_capacity = index_capacity
    if max_nodes_per_rank is not None:
        control.max_nodes_per_rank = max_nodes_per_rank
    control.validate()
    observe = copy.deepcopy(control)
    observe.hbm_load_mode = "observe"
    observe.validate()
    raw = copy.deepcopy(control)
    raw.index_backend, raw.native_filter_bits = "native", 0
    raw.native_build_dir = native_build_dir or cfg.native_build_dir
    raw.validate()
    filtered = copy.deepcopy(raw)
    filtered.native_filter_bits = 16
    filtered.validate()
    return dict(exact=control, observe=observe, native_raw=raw, native_filtered=filtered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "layout-log", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--native-build-dir")
    parser.add_argument("--engine-state-period-s", type=float)
    parser.add_argument("--index-capacity", type=int)
    parser.add_argument("--max-nodes-per-rank", type=int)
    args = parser.parse_args()
    cfg = Config.load(args.config)
    records = parse_layouts(Path(args.layout_log).read_text(encoding="utf-8"), cfg.workers)
    results = variants(
        cfg,
        records,
        native_build_dir=args.native_build_dir,
        engine_state_period_s=args.engine_state_period_s,
        index_capacity=args.index_capacity,
        max_nodes_per_rank=args.max_nodes_per_rank,
    )
    target = Path(args.output_dir)
    if target.exists():
        parser.error("use a new output directory; preserve earlier experiment configurations")
    target.mkdir(parents=True)
    for name, value in results.items():
        with (target / (name + ".json")).open("x", encoding="utf-8") as stream:
            json.dump(value.to_dict(), stream, indent=2, allow_nan=False)
    print(json.dumps({name: value.fingerprint() for name, value in results.items()}, indent=2))


if __name__ == "__main__":
    main()
