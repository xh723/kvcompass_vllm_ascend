"""Explicit configuration, independent of Ascend's process environment."""

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


def finite_number(value, name, *, minimum=0, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < minimum or (positive and value == minimum):
        raise ValueError(f"{name} outside its permitted range")


def positive_int(value, name, *, maximum=None):
    if type(value) is not int or value <= 0 or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be a positive integer within bounds")


def strict_json(text):
    def reject(value):
        raise ValueError(f"non-finite JSON number: {value}")

    return json.loads(text, parse_constant=reject)


@dataclass
class Config:
    upstream: str = "http://127.0.0.1:2411"
    served_model: str = "qwen3.8"
    namespace: str = "qwen3.5-9b:weights-v1:tp2:default-kv:text"
    workers: int = 4
    event_base_port: int = 5557
    replay_base_port: int = 6557
    event_host: str = "127.0.0.1"
    topic: str = "kvcompass"
    # Empty until actual engine cache groups have been identified on the server.
    group_modes: dict[int, str] = field(default_factory=dict)
    cuts: list[int] = field(default_factory=lambda: [256, 512, 1024, 2048, 4096, 8192, 16384, 32768])
    # fixed reproduces paper levels; observed also indexes verified checkpoint endpoints.
    cut_mode: str = "fixed"
    affinity_enabled: bool = False
    cpu_enabled: bool = False
    cpu_scope: str = "per_rank"
    ssd_enabled: bool = False
    ssd_scope: str = "per_rank"
    index_backend: str = "exact"
    original_root: str | None = None
    native_build_dir: str | None = None
    index_capacity: int = 65536
    max_nodes_per_rank: int = 131072
    # Verified single-host state snapshots; legacy PUB remains an explicit compatibility mode.
    engine_state_enabled: bool = True
    engine_state_offload: bool = False  # Connector deployments publish the local HBM directory only.
    engine_state_host: str = "127.0.0.1"
    engine_state_base_port: int = 7557
    engine_state_period_s: float = 0.1
    engine_state_timeout_s: float = 2.0
    engine_contract: dict | None = None
    native_filter_bits: int = 0
    hbm_load_mode: str = "off"
    hbm_load_model: dict | None = None
    # Reclaim metadata after verified stream inactivity, not a periodic directory reset.
    metadata_ttl_s: float = 120.0
    event_ttl_s: float = 5.0
    metrics_period_s: float = 0.1
    metrics_ttl_s: float = 2.0
    beta_ms_per_token: list[float] = field(default_factory=lambda: [0.1] * 4)
    gamma_ms_per_token: float = 0.0
    gamma_ssd_ms_per_token: float = 0.0
    ssd_fixed_overhead_ms: float = 0.0
    network_ms: list[float] = field(default_factory=lambda: [0.0] * 4)
    queue_ms_per_request: float = 10.0
    running_ms_per_request: float = 1.0
    # Experimental API-local legacy workload proxy; phase counts remain physical.
    prefill_reservation_release: str = "first_token"
    load_model: str = "legacy"
    phase_load_model: dict | None = None
    # Experimental admission for the API-local legacy policy; native owns fallback.
    affinity_admission_enabled: bool = False
    # None keeps only relative-reuse admission, without a request-count cutoff.
    affinity_max_inflight_skew: int | None = 2
    # Opt-in V7: compare with the actual native choice and preserve its KV-pressure preference.
    affinity_native_pressure_guard: bool = False
    # Opt-in V8: require a positive unpriced single-request gain over the native choice.
    affinity_native_gain_guard: bool = False
    # Only changes the veto. The native preview must still mirror vLLM's fixed 0.5.
    affinity_kv_pressure_threshold: float = 0.5
    affinity_min_net_saving_ms: float | None = None
    # Rerank feasible native-relative overrides by the single request's TTFT.
    affinity_ttft_priority: bool = False
    # Optional queue-only redirects restricted to identical cache opportunities.
    affinity_balance_equal_cache: bool = False
    # Shared offload only. Keep a reproducible pre-fix Q control.
    affinity_legacy_equal_cache: bool = False
    affinity_conditional_reload: bool = False
    affinity_throughput_mode: str = "off"
    # Opt-in shared-offload HBM residency protection (fraction of beta per external token, in [0, 0.5)).
    affinity_hbm_stickiness_ratio: float = 0.0
    # Opt-in physics-based HBM block-pool admission guard replacing blunt static kv_usage veto.
    affinity_hbm_capacity_guard: bool = False
    affinity_hbm_capacity_headroom: float = 0.05
    # Opt-in soft consistent-hash prefix homing for cold / equal-shared-cache requests.
    affinity_soft_prefix_home: bool = False
    affinity_soft_prefix_home_max_skew: int = 1
    # Opt-in zero-knob online closed-loop controller (replaces static stickiness/headroom/anchor knobs).
    affinity_auto_adapt: bool = False
    lambda_max: float = 8.0
    tau_ms: float = 100.0
    belief_alpha: float = 0.2
    policy: str = "kvcompass"
    request_timeout_s: float = 1800.0
    # Prompt shipping is an optional HBM extension; disabled in the baseline.
    migration_enabled: bool = False
    migration_hot_k: int = 3
    migration_window_s: float = 1.0
    migration_cooldown_s: float = 30.0
    migration_idle_s: float = 2.0
    migration_max_tokens: int = 8192

    @property
    def engine_state_dram(self) -> bool:
        return self.engine_state_enabled and self.cpu_enabled and not self.engine_state_offload

    @property
    def engine_state_offload_tiers(self) -> bool:
        return self.engine_state_enabled and self.engine_state_offload and self.cpu_enabled

    @property
    def engine_state_ssd(self) -> bool:
        return self.engine_state_enabled and self.ssd_enabled

    @property
    def shared_offload(self) -> bool:
        return (
            self.engine_state_offload_tiers
            and self.cpu_scope == "shared"
            and (not self.ssd_enabled or self.ssd_scope == "shared")
        )

    @property
    def pairwise_balance(self) -> bool:
        return (
            self.affinity_balance_equal_cache
            and not self.affinity_legacy_equal_cache
            and (self.shared_offload or self.affinity_auto_adapt)
        )

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = strict_json(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("configuration must be a JSON object")
        modes = raw.get("group_modes", {})
        if not isinstance(modes, dict) or any(not isinstance(k, str) or not k.isdecimal() for k in modes):
            raise ValueError("group_modes keys must be nonnegative integer strings")
        raw["group_modes"] = {int(k): v for k, v in modes.items()}
        if len(raw["group_modes"]) != len(modes):
            raise ValueError("duplicate numeric group IDs")
        obj = cls(**raw)
        obj.validate()
        return obj

    def validate(self) -> None:
        from .load_model import validate_model

        positive_int(self.workers, "workers", maximum=16)
        for name in (
            "affinity_enabled",
            "cpu_enabled",
            "ssd_enabled",
            "migration_enabled",
            "engine_state_enabled",
            "engine_state_offload",
            "affinity_legacy_equal_cache",
            "affinity_conditional_reload",
            "affinity_hbm_capacity_guard",
            "affinity_soft_prefix_home",
            "affinity_auto_adapt",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.cpu_scope not in ("per_rank", "shared"):
            raise ValueError("cpu_scope must be per_rank or shared")
        if not self.cpu_enabled and self.cpu_scope != "per_rank":
            raise ValueError("cpu_scope requires cpu_enabled=true")
        if self.engine_state_dram and self.cpu_scope != "per_rank":
            raise ValueError("standalone DRAM connector uses rank-local CPU memory; set cpu_scope=per_rank")
        if self.ssd_scope not in ("per_rank", "shared"):
            raise ValueError("ssd_scope must be per_rank or shared")
        if not self.ssd_enabled and self.ssd_scope != "per_rank":
            raise ValueError("ssd_scope requires ssd_enabled=true")
        if not isinstance(self.namespace, str) or not self.namespace.strip():
            raise ValueError("namespace must be nonempty")
        if not isinstance(self.served_model, str) or not self.served_model.strip():
            raise ValueError("served_model must be nonempty")
        if self.engine_state_host not in ("127.0.0.1", "localhost"):
            raise ValueError("engine state protocol supports this host's loopback only")
        for name in ("event_base_port", "replay_base_port", "engine_state_base_port"):
            positive_int(getattr(self, name), name, maximum=65536 - self.workers)
        for name in ("index_capacity", "max_nodes_per_rank", "migration_hot_k", "migration_max_tokens"):
            positive_int(getattr(self, name), name)
        if type(self.native_filter_bits) is not int or self.native_filter_bits not in (0, 8, 12, 16, 24, 32):
            raise ValueError("native_filter_bits must be 0/8/12/16/24/32")
        if self.index_backend != "native" and self.native_filter_bits:
            raise ValueError("membership filter applies only to native")
        if self.engine_state_offload and (not self.engine_state_enabled or self.migration_enabled):
            raise ValueError("offload EngineState requires engine_state_enabled with migration off")
        if self.engine_contract is not None:
            from .engine_state import validate_contract

            validate_contract(self.engine_contract, self)
        if self.hbm_load_mode not in ("off", "observe", "active"):
            raise ValueError("hbm_load_mode must be off/observe/active")
        if self.hbm_load_mode != "off" and (
            not self.engine_state_enabled
            or self.load_model != "legacy"
            or self.prefill_reservation_release != "first_token"
            or (
                self.affinity_admission_enabled
                and not (
                    self.hbm_load_mode == "observe"
                    and self.engine_state_offload_tiers
                    and self.affinity_ttft_priority
                    and self.engine_contract is not None
                )
            )
            or self.policy != "kvcompass"
            or not self.affinity_enabled
            or self.migration_enabled
        ):
            raise ValueError(
                "engine progress model requires verified engine state and first-token legacy baseline"
            )
        if self.hbm_load_model is not None or self.hbm_load_mode == "active":
            from .engine_load import validate_engine_model

            validate_engine_model(self)
        validate_model(self)
        if self.prefill_reservation_release not in ("first_token", "completion"):
            raise ValueError("prefill_reservation_release must be first_token or completion")
        if self.prefill_reservation_release == "completion" and (
            self.load_model != "legacy" or self.policy != "kvcompass"
        ):
            raise ValueError("completion reservation requires the legacy kvcompass policy")
        if type(self.affinity_admission_enabled) is not bool:
            raise ValueError("affinity_admission_enabled must be boolean")
        if type(self.affinity_native_pressure_guard) is not bool:
            raise ValueError("affinity_native_pressure_guard must be boolean")
        if type(self.affinity_native_gain_guard) is not bool:
            raise ValueError("affinity_native_gain_guard must be boolean")
        if type(self.affinity_ttft_priority) is not bool or (
            self.affinity_ttft_priority and not self.affinity_native_pressure_guard
        ):
            raise ValueError("affinity_ttft_priority must be boolean and requires native_pressure")
        if type(self.affinity_balance_equal_cache) is not bool or (
            self.affinity_balance_equal_cache and not self.affinity_ttft_priority
        ):
            raise ValueError("affinity_balance_equal_cache must be boolean and requires native_ttft")
        if self.affinity_throughput_mode not in ("off", "observe", "active", "pd_observe", "pd_balanced"):
            raise ValueError("affinity_throughput_mode must be off/observe/active/pd_observe/pd_balanced")
        finite_number(self.affinity_hbm_stickiness_ratio, "affinity_hbm_stickiness_ratio")
        if self.affinity_hbm_stickiness_ratio >= 0.5:
            raise ValueError("affinity_hbm_stickiness_ratio must be in [0, 0.5)")
        if self.affinity_hbm_stickiness_ratio > 0 and not (
            self.shared_offload and self.affinity_ttft_priority
        ):
            raise ValueError(
                "affinity_hbm_stickiness_ratio requires shared offload with native_ttft admission"
            )
        finite_number(self.affinity_hbm_capacity_headroom, "affinity_hbm_capacity_headroom")
        if self.affinity_hbm_capacity_headroom > 0.5 or (
            self.affinity_hbm_capacity_headroom != 0.05 and not self.affinity_hbm_capacity_guard
        ):
            raise ValueError(
                "affinity_hbm_capacity_headroom must be in [0, 0.5] and requires affinity_hbm_capacity_guard"
            )
        if self.affinity_hbm_capacity_guard and not self.affinity_native_pressure_guard:
            raise ValueError("affinity_hbm_capacity_guard requires native_pressure or native_ttft admission")
        if type(self.affinity_soft_prefix_home_max_skew) is not int or self.affinity_soft_prefix_home_max_skew < 0:
            raise ValueError("affinity_soft_prefix_home_max_skew must be a nonnegative integer")
        if self.affinity_soft_prefix_home_max_skew != 1 and not self.affinity_soft_prefix_home:
            raise ValueError("affinity_soft_prefix_home_max_skew requires affinity_soft_prefix_home")
        if self.affinity_soft_prefix_home and not (
            self.affinity_enabled
            and self.workers >= 2
            and self.policy == "kvcompass"
            and self.load_model == "legacy"
            and self.hbm_load_mode != "active"
        ):
            raise ValueError("affinity_soft_prefix_home requires legacy KVCompass with >=2 workers")
        if self.affinity_auto_adapt and not (
            self.workers >= 2
            and self.pairwise_balance
            and self.affinity_enabled
            and self.policy == "kvcompass"
            and self.load_model == "legacy"
            and self.hbm_load_mode != "active"
            and len(set(self.beta_ms_per_token)) == 1
            and self.affinity_throughput_mode in ("pd_observe", "pd_balanced")
            and self.affinity_hbm_capacity_guard
            and self.affinity_soft_prefix_home
        ):
            raise ValueError(
                "affinity_auto_adapt requires >=2-worker legacy KVCompass with native_ttft Q, "
                "pooled beta, pd_observe/pd_balanced throughput mode, hbm_capacity_guard and soft_prefix_home"
            )
        if self.affinity_auto_adapt and (
            self.affinity_hbm_stickiness_ratio > 0 or self.affinity_hbm_capacity_headroom != 0.05
        ):
            raise ValueError(
                "affinity_auto_adapt dynamically controls HBM stickiness and capacity headroom; "
                "leave static stickiness/headroom overrides unset"
            )
        if self.affinity_conditional_reload and not (
            self.shared_offload
            and self.affinity_enabled
            and self.policy == "kvcompass"
            and self.load_model == "legacy"
            and self.hbm_load_mode != "active"
        ):
            raise ValueError("conditional reload requires shared offload with legacy KVCompass")
        if self.affinity_legacy_equal_cache and not (
            self.shared_offload and self.affinity_balance_equal_cache
        ):
            raise ValueError("legacy equal-cache control requires shared offload Q")
        finite_number(self.affinity_kv_pressure_threshold, "affinity_kv_pressure_threshold")
        if self.affinity_kv_pressure_threshold > 1 or (
            self.affinity_kv_pressure_threshold != 0.5 and not self.affinity_native_pressure_guard
        ):
            raise ValueError("affinity_kv_pressure_threshold must be in [0, 1] and requires native_pressure")
        if self.affinity_min_net_saving_ms is not None:
            finite_number(self.affinity_min_net_saving_ms, "affinity_min_net_saving_ms")
            if not (self.affinity_native_pressure_guard or self.affinity_native_gain_guard):
                raise ValueError("affinity_min_net_saving_ms requires native_pressure or native_gain")
        if self.affinity_native_gain_guard and (
            not self.affinity_admission_enabled
            or self.affinity_native_pressure_guard
            or self.affinity_max_inflight_skew is not None
            or self.prefill_reservation_release != "first_token"
        ):
            raise ValueError(
                "native gain guard requires admission on, skew null, first_token and pressure guard off"
            )
        if self.affinity_native_pressure_guard and (
            not self.affinity_admission_enabled
            or self.affinity_max_inflight_skew is not None
            or self.prefill_reservation_release != "first_token"
        ):
            raise ValueError("native pressure guard requires admission on, skew null and first_token release")
        if self.affinity_max_inflight_skew is not None and (
            type(self.affinity_max_inflight_skew) is not int or self.affinity_max_inflight_skew < 0
        ):
            raise ValueError("affinity_max_inflight_skew must be null or a nonnegative integer")
        if self.affinity_admission_enabled and (self.load_model != "legacy" or self.policy != "kvcompass"):
            raise ValueError("affinity admission currently requires the legacy kvcompass policy")
        if (
            not isinstance(self.cuts, list)
            or not self.cuts
            or any(type(c) is not int or c <= 0 for c in self.cuts)
            or self.cuts != sorted(set(self.cuts))
        ):
            raise ValueError("cuts must be positive, sorted, unique token lengths")
        if self.cut_mode not in ("fixed", "observed"):
            raise ValueError("cut_mode must be fixed or observed")
        if not isinstance(self.group_modes, dict) or any(
            type(g) is not int or g < 0 or m not in ("full", "checkpoint")
            for g, m in self.group_modes.items()
        ):
            raise ValueError("group_modes must map group IDs to full or checkpoint")
        if self.affinity_enabled and not self.group_modes:
            raise ValueError("identify every runtime cache group before enabling affinity")
        if self.index_backend not in ("exact", "native"):
            raise ValueError("index_backend must be exact or native")
        if self.policy not in (
            "internal",
            "kvcompass",
            "kvcompass_no_price",
            "kvcompass_no_belief",
            "round_robin",
            "least_load",
            "prefix_only",
        ):
            raise ValueError("unknown policy")
        for name in ("beta_ms_per_token", "network_ms"):
            values = getattr(self, name)
            if not isinstance(values, list) or len(values) != self.workers:
                raise ValueError(f"{name} needs one nonnegative finite value per worker")
            for value in values:
                finite_number(value, name)
        if min(self.beta_ms_per_token) <= 0:
            raise ValueError("beta and tau must be positive")
        if self.affinity_throughput_mode != "off" and not (
            self.pairwise_balance and self.affinity_enabled and len(set(self.beta_ms_per_token)) == 1
        ):
            raise ValueError(
                "throughput mode requires native_ttft Q with pooled beta and pairwise balance"
            )
        if self.hbm_load_mode != "off" and len(set(self.beta_ms_per_token)) != 1:
            raise ValueError("HBM progress costs require the existing shared beta control")
        for name in (
            "event_ttl_s",
            "metadata_ttl_s",
            "metrics_ttl_s",
            "metrics_period_s",
            "request_timeout_s",
            "queue_ms_per_request",
            "index_capacity",
            "max_nodes_per_rank",
            "tau_ms",
            "engine_state_period_s",
            "engine_state_timeout_s",
            "migration_window_s",
            "migration_cooldown_s",
            "migration_idle_s",
        ):
            finite_number(getattr(self, name), name, positive=True)
        for name in (
            "running_ms_per_request",
            "gamma_ms_per_token",
            "gamma_ssd_ms_per_token",
            "ssd_fixed_overhead_ms",
            "lambda_max",
        ):
            finite_number(getattr(self, name), name)
        finite_number(self.belief_alpha, "belief_alpha", positive=True)
        if not math.isfinite(self.running_ms_per_request) or self.running_ms_per_request < 0:
            raise ValueError("running_ms_per_request must be finite and nonnegative")
        if (
            not 0 < self.belief_alpha <= 1
            or self.lambda_max < 0
            or self.gamma_ms_per_token < 0
            or self.gamma_ssd_ms_per_token < 0
            or self.ssd_fixed_overhead_ms < 0
        ):
            raise ValueError("invalid belief/capacity/reload parameters")
        if self.cpu_enabled and self.gamma_ms_per_token <= 0:
            raise ValueError("CPU tier requires a measured positive gamma_ms_per_token")
        if self.ssd_enabled and self.gamma_ssd_ms_per_token <= 0:
            raise ValueError("SSD tier requires a measured positive gamma_ssd_ms_per_token")
        if self.migration_enabled and not self.affinity_enabled:
            raise ValueError("migration requires verified cache discovery")
        if (
            not isinstance(self.upstream, str)
            or urlsplit(self.upstream).scheme not in ("http", "https")
            or not urlsplit(self.upstream).hostname
        ):
            raise ValueError("upstream must be an HTTP URL")

    def to_dict(self) -> dict:
        result = asdict(self)
        # Keep canonical fingerprints of existing first-token controls unchanged.
        if self.prefill_reservation_release == "first_token":
            result.pop("prefill_reservation_release")
        if not self.affinity_native_pressure_guard:
            result.pop("affinity_native_pressure_guard")
        if not self.affinity_native_gain_guard:
            result.pop("affinity_native_gain_guard")
        defaults = dict(
            affinity_ttft_priority=False,
            affinity_balance_equal_cache=False,
            affinity_legacy_equal_cache=False,
            affinity_conditional_reload=False,
            affinity_throughput_mode="off",
            affinity_hbm_stickiness_ratio=0.0,
            affinity_hbm_capacity_guard=False,
            affinity_hbm_capacity_headroom=0.05,
            affinity_soft_prefix_home=False,
            affinity_soft_prefix_home_max_skew=1,
            affinity_auto_adapt=False,
            affinity_kv_pressure_threshold=0.5,
            affinity_min_net_saving_ms=None,
            engine_state_enabled=True,
            engine_state_offload=False,
            engine_state_host="127.0.0.1",
            engine_state_base_port=7557,
            engine_state_period_s=0.1,
            engine_state_timeout_s=2.0,
            engine_contract=None,
            native_filter_bits=0,
            hbm_load_mode="off",
            hbm_load_model=None,
            cpu_scope="per_rank",
            ssd_enabled=False,
            ssd_scope="per_rank",
            gamma_ssd_ms_per_token=0.0,
            ssd_fixed_overhead_ms=0.0,
        )
        for name, value in defaults.items():
            if result[name] == value:
                result.pop(name)
        return result

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


def latency_cuts(
    round_trip_ms: float, beta_ms: float, block_size: int, levels: int = 6, local_minimum: int = 256
) -> list[int]:
    """Offline region-pair cut construction; round upward to legal cache boundaries."""
    if beta_ms <= 0 or block_size <= 0 or levels <= 0 or round_trip_ms < 0:
        raise ValueError("invalid cut calibration")
    if round_trip_ms == 0:
        return sorted({math.ceil(local_minimum * 2**i / block_size) * block_size for i in range(levels)})
    first = math.ceil(round_trip_ms / beta_ms / block_size) * block_size
    return sorted({math.ceil(first * (1 + i / 2) / block_size) * block_size for i in range(levels)})


def with_shared_beta(cfg: Config) -> Config:
    """Single-factor experiment for homogeneous DP replicas, using existing measured priors."""
    cfg.validate()
    if not (
        cfg.load_model == "legacy"
        and cfg.phase_load_model is None
        and cfg.policy == "kvcompass"
        and cfg.index_backend == "exact"
        and cfg.hbm_load_mode == "off"
        and cfg.hbm_load_model is None
        and cfg.affinity_enabled
        and cfg.prefill_reservation_release == "first_token"
        and not cfg.affinity_admission_enabled
        and not cfg.cpu_enabled
        and not cfg.ssd_enabled
        and not cfg.migration_enabled
    ):
        raise ValueError("shared beta requires a legacy exact V1 control with admission/CPU/migration off")
    candidate = copy.deepcopy(cfg)
    mean = math.fsum(cfg.beta_ms_per_token) / cfg.workers
    candidate.beta_ms_per_token = [mean] * cfg.workers
    candidate.validate()
    return candidate


def with_completion_reservation(cfg: Config) -> Config:
    """Change only reservation lifetime from an already shared-beta V5 control."""
    cfg.validate()
    # Reuse the V5 scope checks without silently pooling another beta vector.
    with_shared_beta(cfg)
    if len(set(cfg.beta_ms_per_token)) != 1:
        raise ValueError("completion experiment requires an already shared beta vector")
    candidate = copy.deepcopy(cfg)
    candidate.prefill_reservation_release = "completion"
    candidate.validate()
    return candidate


def with_native_pressure_guard(cfg: Config) -> Config:
    """Derive the conservative V7 branch from an unchanged shared-beta V5 control."""
    with_shared_beta(cfg)
    if len(set(cfg.beta_ms_per_token)) != 1:
        raise ValueError("native pressure experiment requires an already shared beta vector")
    candidate = copy.deepcopy(cfg)
    candidate.affinity_admission_enabled = True
    candidate.affinity_max_inflight_skew = None
    candidate.affinity_native_pressure_guard = True
    candidate.validate()
    return candidate


def with_native_gain_guard(cfg: Config) -> Config:
    """Derive V8 from V5; keep backend, beta, prices, belief and reservation lifetime fixed."""
    with_shared_beta(cfg)
    if len(set(cfg.beta_ms_per_token)) != 1:
        raise ValueError("native gain experiment requires an already shared beta vector")
    candidate = copy.deepcopy(cfg)
    candidate.affinity_admission_enabled = True
    candidate.affinity_max_inflight_skew = None
    candidate.affinity_native_gain_guard = True
    candidate.validate()
    return candidate
