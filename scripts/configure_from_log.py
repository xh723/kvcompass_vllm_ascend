"""Create a separate affinity configuration from actual startup cache-group layouts."""

import argparse
import json
import math
from pathlib import Path

from kvcompass_ascend.config import Config
from kvcompass_ascend.layout import parse_layouts


def generate_config(cfg, text):
    layouts = parse_layouts(text, cfg.workers)
    groups = layouts[0]["groups"]
    if any(layout["groups"] != groups for layout in layouts.values()):
        raise ValueError("DP replicas expose different cache layouts")
    if any(not layout["enable_prefix_caching"] for layout in layouts.values()):
        raise ValueError("prefix caching is disabled")
    modes = {}
    for group in groups:
        kind = group["kind"].lower()
        if kind == "full_attention":
            modes[group["group_idx"]] = "full"
        elif kind == "mamba":
            modes[group["group_idx"]] = "checkpoint"
        else:
            raise ValueError(f"unsupported cache group kind: {kind}")
    if not modes:
        raise ValueError("no cache groups")
    if "checkpoint" in modes.values() and any(
        layout["mamba_cache_mode"] != "align" for layout in layouts.values()
    ):
        raise ValueError("hybrid checkpoint discovery requires mamba_cache_mode=align")
    if "checkpoint" in modes.values() and any(
        not layout.get("sparse_event_adapter") for layout in layouts.values()
    ):
        raise ValueError("hybrid discovery requires the sparse checkpoint event adapter on every rank")
    alignment = math.lcm(*(g["block_size"] for g in groups))
    cfg.cuts = sorted({math.ceil(c / alignment) * alignment for c in cfg.cuts})
    cfg.group_modes = modes
    cfg.cut_mode = "observed" if "checkpoint" in modes.values() else "fixed"
    cfg.affinity_enabled = True
    cfg.validate()
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dp4_tp2.json")
    parser.add_argument("--log", default="logs/dp4_tp2_events.log")
    parser.add_argument("--output", default="configs/dp4_tp2_affinity.json")
    parser.add_argument("--cut-mode", choices=("fixed", "observed"), help="override hybrid-aware default")
    args = parser.parse_args()
    config = generate_config(Config.load(args.config), Path(args.log).read_text(encoding="utf-8"))
    if args.cut_mode:
        config.cut_mode = args.cut_mode
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    print(args.output)
