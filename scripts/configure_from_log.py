"""Create a separate affinity configuration from actual startup cache-group layouts."""

import argparse
import copy
import json
import math
from pathlib import Path

from kvcompass_ascend.config import Config
from kvcompass_ascend.layout import parse_layouts


def retarget_base(cfg, *, workers, served_model, namespace):
    """Create an uncalibrated base for another model/topology, never inherit a fitted 9B prior."""
    cfg.validate()
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("retarget workers must be an integer in 1..16")
    if (
        cfg.affinity_enabled
        or cfg.group_modes
        or cfg.load_model != "legacy"
        or cfg.phase_load_model is not None
        or cfg.affinity_admission_enabled
        or cfg.prefill_reservation_release != "first_token"
        or cfg.cpu_enabled
        or cfg.ssd_enabled
        or cfg.migration_enabled
        or cfg.engine_state_offload
        or cfg.engine_contract is not None
        or cfg.hbm_load_mode != "off"
        or cfg.hbm_load_model is not None
        or cfg.native_filter_bits
    ):
        raise ValueError("retarget requires an unbound base with no verified groups or other experiments")
    if not served_model.strip() or not namespace.strip() or namespace == cfg.namespace:
        raise ValueError("retarget requires a served model and a new model/topology/precision namespace")
    candidate = copy.deepcopy(cfg)
    candidate.workers, candidate.served_model, candidate.namespace = workers, served_model, namespace
    candidate.beta_ms_per_token = [0.1] * workers  # Explicit placeholder; measure on the new backend.
    candidate.network_ms = [0.0] * workers
    candidate.validate()
    return candidate


def pool_beta(cfg: Config) -> Config:
    """Pool per-rank beta_ms_per_token to their arithmetic mean for homogeneous replicas."""
    mean = math.fsum(cfg.beta_ms_per_token) / cfg.workers
    cfg.beta_ms_per_token = [mean] * cfg.workers
    cfg.validate()
    return cfg


def apply_admission(cfg: Config, mode: str, *, balance_equal_cache=False) -> Config:
    """Configure tier-aware affinity admission and optional TTFT reranking."""
    cfg.affinity_ttft_priority = mode == "native_ttft"
    cfg.affinity_balance_equal_cache = balance_equal_cache
    if mode not in ("native_pressure", "native_ttft"):
        cfg.affinity_kv_pressure_threshold = 0.5
    if mode == "off":
        cfg.affinity_min_net_saving_ms = None
        cfg.affinity_admission_enabled = False
        cfg.affinity_native_pressure_guard = False
        cfg.affinity_native_gain_guard = False
    elif mode in ("native_pressure", "native_ttft"):
        cfg.affinity_admission_enabled = True
        cfg.affinity_max_inflight_skew = None
        cfg.affinity_native_pressure_guard = True
        cfg.affinity_native_gain_guard = False
    elif mode == "native_gain":
        cfg.affinity_admission_enabled = True
        cfg.affinity_max_inflight_skew = None
        cfg.affinity_native_pressure_guard = False
        cfg.affinity_native_gain_guard = True
    else:
        raise ValueError(f"unsupported admission mode: {mode!r}")
    cfg.validate()
    return cfg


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
    state_flags = [
        layout["engine_state_enabled"] for layout in layouts.values() if "engine_state_enabled" in layout
    ]
    offload_flags = [layout.get("engine_state_offload", False) for layout in layouts.values()]
    if any(type(flag) is not bool or flag != offload_flags[0] for flag in offload_flags):
        raise ValueError("DP layouts must agree on engine_state_offload")
    if not state_flags and (offload_flags[0] or cfg.engine_state_offload):
        raise ValueError("engine_state_offload requires explicit EngineState layouts")
    offload_tiers_flags = [layout.get("engine_state_offload_tiers", False) for layout in layouts.values()]
    if any(type(flag) is not bool or flag != offload_tiers_flags[0] for flag in offload_tiers_flags):
        raise ValueError("DP layouts must agree on engine_state_offload_tiers")
    if not state_flags and (offload_tiers_flags[0] or cfg.engine_state_offload_tiers):
        raise ValueError("engine_state_offload_tiers requires explicit EngineState layouts")
    dram_flags = [layout.get("engine_state_dram", False) for layout in layouts.values()]
    if any(type(flag) is not bool or flag != dram_flags[0] for flag in dram_flags):
        raise ValueError("DP layouts must agree on engine_state_dram")
    if not state_flags and (dram_flags[0] or cfg.engine_state_dram):
        raise ValueError("engine_state_dram requires explicit EngineState layouts")
    ssd_flags = [layout.get("engine_state_ssd", False) for layout in layouts.values()]
    if any(type(flag) is not bool or flag != ssd_flags[0] for flag in ssd_flags):
        raise ValueError("DP layouts must agree on engine_state_ssd")
    if not state_flags and (ssd_flags[0] or cfg.engine_state_ssd):
        raise ValueError("engine_state_ssd requires explicit EngineState layouts")
    if state_flags:
        if len(state_flags) != len(layouts) or any(
            type(flag) is not bool or flag != state_flags[0] for flag in state_flags
        ):
            raise ValueError("DP layouts must agree on engine_state_enabled")
        if offload_flags[0] and not state_flags[0]:
            raise ValueError("engine_state_offload requires enabled EngineState layouts")
        if offload_tiers_flags[0] and (not offload_flags[0] or dram_flags[0]):
            raise ValueError(
                "engine_state_offload_tiers requires engine_state_offload without standalone DRAM"
            )
        if dram_flags[0] and (not state_flags[0] or offload_flags[0]):
            raise ValueError("engine_state_dram requires EngineState layouts with offload HBM scope off")
        if ssd_flags[0] and not state_flags[0]:
            raise ValueError("engine_state_ssd requires enabled EngineState layouts")
        cfg.engine_state_enabled = state_flags[0]
        cfg.engine_state_offload = offload_flags[0]
        cfg.engine_contract = None
        if cfg.engine_state_enabled:
            cfg.cpu_enabled = dram_flags[0] or offload_tiers_flags[0]
            cfg.ssd_enabled = ssd_flags[0]
            if not cfg.ssd_enabled:
                cfg.ssd_scope = "per_rank"
            if offload_tiers_flags[0]:
                cfg.cpu_scope = "shared"
                if cfg.ssd_enabled:
                    cfg.ssd_scope = "shared"
            else:
                cfg.cpu_scope = "per_rank"
            from kvcompass_ascend.engine_state import layout_contract

            contracts = [layout_contract(layout) for layout in layouts.values()]
            if any(contract != contracts[0] for contract in contracts):
                raise ValueError("DP state contracts differ")
            cfg.engine_contract = contracts[0]
    cfg.validate()
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dp4_tp2.json")
    parser.add_argument("--log", default="logs/dp4_tp2_events.log")
    parser.add_argument("--output", default="configs/dp4_tp2_affinity.json")
    parser.add_argument("--cut-mode", choices=("fixed", "observed"), help="override hybrid-aware default")
    parser.add_argument("--workers", type=int, help="new topology; requires --served-model and --namespace")
    parser.add_argument("--served-model", help="new server alias; requires --workers and --namespace")
    parser.add_argument(
        "--namespace", help="new model/topology/precision identity; requires both other overrides"
    )
    parser.add_argument("--engine-state-period-s", type=float, help="override EngineState poll interval")
    parser.add_argument("--index-capacity", type=int, help="override discovery index capacity")
    parser.add_argument("--max-nodes-per-rank", type=int, help="override per-rank metadata node limit")
    parser.add_argument("--cpu-scope", choices=("per_rank", "shared"), help="override DRAM visibility scope")
    parser.add_argument("--ssd-scope", choices=("per_rank", "shared"), help="override SSD visibility scope")
    parser.add_argument("--gamma", type=float, help="override gamma_ms_per_token (DRAM reload ms/token)")
    parser.add_argument(
        "--gamma-ssd", type=float, help="override gamma_ssd_ms_per_token (SSD reload ms/token)"
    )
    parser.add_argument(
        "--ssd-fixed-overhead-ms", type=float, help="override fixed per-request SSD overhead ms"
    )
    parser.add_argument(
        "--pool-beta",
        action="store_true",
        help="pool per-rank beta_ms_per_token to their arithmetic mean for homogeneous replicas",
    )
    parser.add_argument(
        "--admission",
        choices=("off", "native_pressure", "native_gain", "native_ttft"),
        help="configure tier-aware admission with native fallback",
    )
    parser.add_argument(
        "--kv-pressure-threshold", type=float, help="native_pressure/native_ttft veto in [0,1]"
    )
    parser.add_argument("--min-net-saving-ms", type=float, help="optional strict unpriced gain floor in ms")
    parser.add_argument(
        "--balance-equal-cache",
        action="store_true",
        help="allow native_ttft to balance confirmed prefill work on equal quotes, including all cold",
    )
    parser.add_argument(
        "--legacy-equal-cache",
        action="store_true",
        help="reproduce the original all-rank Q equality test on shared offload",
    )
    parser.add_argument(
        "--conditional-reload",
        action="store_true",
        help="charge only uncovered tokens on a verified shared backup path",
    )
    parser.add_argument(
        "--throughput-mode",
        choices=("off", "observe", "active", "pd_observe", "pd_balanced"),
        help="project or use decode interference / soft PD balancing on shared Q",
    )
    parser.add_argument(
        "--hbm-stickiness-ratio",
        type=float,
        help="shared-offload HBM residency protection ratio in [0, 0.5) of beta per external token",
    )
    parser.add_argument(
        "--hbm-capacity-guard",
        action="store_true",
        help="use exact engine_contract HBM block-pool admission guard instead of static kv_usage veto",
    )
    parser.add_argument(
        "--hbm-capacity-headroom",
        type=float,
        help="safety headroom fraction in [0, 0.5] of usable HBM pool blocks (requires --hbm-capacity-guard)",
    )
    parser.add_argument(
        "--soft-prefix-home",
        action="store_true",
        help="enable soft consistent-hash prefix homing for cold and equal-shared-cache requests",
    )
    parser.add_argument(
        "--soft-prefix-home-max-skew",
        type=int,
        help="maximum inflight skew above native permitted for soft prefix homing (default 1)",
    )
    parser.add_argument(
        "--auto-adapt",
        action="store_true",
        help="enable unified zero-knob online closed-loop adaptation across pure HBM, standalone DRAM, shared DRAM-only, and 3-tier offload",
    )
    parser.add_argument(
        "--observe-engine-progress",
        action="store_true",
        help="collect progress after the selection budget without changing Q routing",
    )
    args = parser.parse_args()
    if args.balance_equal_cache and args.admission != "native_ttft" and not args.auto_adapt:
        parser.error("--balance-equal-cache requires --admission native_ttft or --auto-adapt")
    if args.auto_adapt and args.admission not in (None, "native_ttft"):
        parser.error("--auto-adapt requires native_ttft admission")
    config = Config.load(args.config)
    if args.admission is not None or args.auto_adapt:
        # An explicit ablation must not silently inherit the previous arm's switches.
        config.affinity_legacy_equal_cache = False
        config.affinity_conditional_reload = False
        config.affinity_throughput_mode = "off"
        config.affinity_hbm_stickiness_ratio = 0.0
        config.affinity_hbm_capacity_guard = False
        config.affinity_hbm_capacity_headroom = 0.05
        config.affinity_soft_prefix_home = False
        config.affinity_soft_prefix_home_max_skew = 1
        config.affinity_auto_adapt = False
        if config.affinity_ttft_priority and config.hbm_load_mode == "observe":
            config.hbm_load_mode, config.hbm_load_model = "off", None
    overrides = (args.workers, args.served_model, args.namespace)
    retargeting = any(value is not None for value in overrides)
    if retargeting:
        if any(value is None for value in overrides):
            parser.error("set --workers, --served-model and --namespace together")
        config = retarget_base(
            config, workers=args.workers, served_model=args.served_model, namespace=args.namespace
        )
        if Path(args.output).exists():
            parser.error("retarget output already exists; choose a new model-specific output path")
    if args.gamma is not None:
        config.gamma_ms_per_token = args.gamma
    if args.gamma_ssd is not None:
        config.gamma_ssd_ms_per_token = args.gamma_ssd
    if args.ssd_fixed_overhead_ms is not None:
        config.ssd_fixed_overhead_ms = args.ssd_fixed_overhead_ms
    config = generate_config(config, Path(args.log).read_text(encoding="utf-8"))
    if args.cut_mode:
        config.cut_mode = args.cut_mode
    if args.engine_state_period_s is not None:
        config.engine_state_period_s = args.engine_state_period_s
    if args.index_capacity is not None:
        config.index_capacity = args.index_capacity
    if args.max_nodes_per_rank is not None:
        config.max_nodes_per_rank = args.max_nodes_per_rank
    if args.cpu_scope is not None:
        config.cpu_scope = args.cpu_scope
    if args.ssd_scope is not None:
        config.ssd_scope = args.ssd_scope
    if args.pool_beta:
        config = pool_beta(config)
    if args.auto_adapt:
        config = apply_admission(config, "native_ttft", balance_equal_cache=True)
        config.affinity_conditional_reload = bool(config.shared_offload)
        config.affinity_throughput_mode = args.throughput_mode or "pd_balanced"
        config.affinity_hbm_capacity_guard = True
        config.affinity_soft_prefix_home = True
        config.affinity_auto_adapt = True
    elif args.admission is not None:
        config = apply_admission(config, args.admission, balance_equal_cache=args.balance_equal_cache)
    if args.kv_pressure_threshold is not None:
        if not config.affinity_native_pressure_guard:
            parser.error("--kv-pressure-threshold requires native_pressure or native_ttft")
        config.affinity_kv_pressure_threshold = args.kv_pressure_threshold
    if args.min_net_saving_ms is not None:
        config.affinity_min_net_saving_ms = args.min_net_saving_ms
    if args.legacy_equal_cache:
        config.affinity_legacy_equal_cache = True
    if args.conditional_reload:
        config.affinity_conditional_reload = True
    if args.throughput_mode is not None:
        config.affinity_throughput_mode = args.throughput_mode
    if args.hbm_stickiness_ratio is not None:
        config.affinity_hbm_stickiness_ratio = args.hbm_stickiness_ratio
    if args.hbm_capacity_guard:
        config.affinity_hbm_capacity_guard = True
    if args.hbm_capacity_headroom is not None:
        config.affinity_hbm_capacity_headroom = args.hbm_capacity_headroom
    if args.soft_prefix_home:
        config.affinity_soft_prefix_home = True
    if args.soft_prefix_home_max_skew is not None:
        config.affinity_soft_prefix_home_max_skew = args.soft_prefix_home_max_skew
    if args.observe_engine_progress:
        if not (config.affinity_ttft_priority and config.engine_state_offload_tiers):
            parser.error("--observe-engine-progress requires native_ttft on tiered offload")
        config.hbm_load_mode = "observe"
    config.validate()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("x" if retargeting else "w", encoding="utf-8") as stream:
        stream.write(json.dumps(config.to_dict(), indent=2))
    print(args.output)
