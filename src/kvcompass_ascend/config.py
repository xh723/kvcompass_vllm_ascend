"""Explicit configuration, independent of Ascend's process environment."""

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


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
    index_backend: str = "exact"
    original_root: str | None = None
    native_build_dir: str | None = None
    index_capacity: int = 65536
    max_nodes_per_rank: int = 131072
    # Reclaim metadata after verified stream inactivity, not a periodic directory reset.
    metadata_ttl_s: float = 120.0
    event_ttl_s: float = 5.0
    metrics_period_s: float = 0.1
    metrics_ttl_s: float = 2.0
    beta_ms_per_token: list[float] = field(default_factory=lambda: [0.1] * 4)
    gamma_ms_per_token: float = 0.0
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

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        raw["group_modes"] = {int(k): v for k, v in raw.get("group_modes", {}).items()}
        obj = cls(**raw)
        obj.validate()
        return obj

    def validate(self) -> None:
        from .load_model import validate_model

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
        if not 1 <= self.workers <= 16:
            raise ValueError("this per-region 32-bit implementation supports 1..16 DP workers")
        if self.cuts != sorted(set(self.cuts)) or not self.cuts or self.cuts[0] <= 0:
            raise ValueError("cuts must be positive, sorted, unique token lengths")
        if self.cut_mode not in ("fixed", "observed"):
            raise ValueError("cut_mode must be fixed or observed")
        if any(g < 0 or m not in ("full", "checkpoint") for g, m in self.group_modes.items()):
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
            if len(values) != self.workers or any(not math.isfinite(x) or x < 0 for x in values):
                raise ValueError(f"{name} needs one nonnegative finite value per worker")
        if min(self.beta_ms_per_token) <= 0 or self.tau_ms <= 0:
            raise ValueError("beta and tau must be positive")
        for name in (
            "event_ttl_s",
            "metadata_ttl_s",
            "metrics_ttl_s",
            "metrics_period_s",
            "request_timeout_s",
            "queue_ms_per_request",
            "index_capacity",
            "max_nodes_per_rank",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not math.isfinite(self.running_ms_per_request) or self.running_ms_per_request < 0:
            raise ValueError("running_ms_per_request must be finite and nonnegative")
        if not 0 < self.belief_alpha <= 1 or self.lambda_max < 0 or self.gamma_ms_per_token < 0:
            raise ValueError("invalid belief/capacity/reload parameters")
        if self.cpu_enabled and self.gamma_ms_per_token <= 0:
            raise ValueError("CPU tier requires a measured positive gamma_ms_per_token")
        if self.migration_enabled and not self.affinity_enabled:
            raise ValueError("migration requires verified cache discovery")
        if not self.upstream.startswith(("http://", "https://")):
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
        and cfg.affinity_enabled
        and cfg.prefill_reservation_release == "first_token"
        and not cfg.affinity_admission_enabled
        and not cfg.cpu_enabled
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
