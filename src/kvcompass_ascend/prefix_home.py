"""Soft consistent-hash prefix homing for unshared per-DP local HBM pools.

When all DP ranks have identical cache opportunity (cold burst or equal shared
DRAM/SSD hit) and no live in-flight coalescing peer or queue/PD winner exists,
soft prefix homing maps each prefix family deterministically to a home DP rank
so repeated requests consolidate into a single private HBM pool instead of
duplicating hot prefixes across every replica.

Homing is strictly soft: it backs off immediately on health, capacity/KV
pressure, inflight skew, extra prefill queue, or decode cost degradation.
"""

import hashlib
from collections import Counter

from .hbm_capacity import hbm_capacity_veto
from .inflight_coalesce import DEFAULT_MIN_BLOCKS, _slice_bytes
from .native_gain import _lower_cost, pressure_veto

DEFAULT_ANCHOR_BLOCKS = 8
DEFAULT_HOME_MAX_SKEW = 1


def prefix_home_anchor(
    tokens: list[int],
    namespace: str,
    block_size: int,
    *,
    min_blocks: int = DEFAULT_MIN_BLOCKS,
    anchor_blocks: int = DEFAULT_ANCHOR_BLOCKS,
    checkpoints: list[tuple[int, bytes]] | None = None,
) -> tuple[int, bytes] | None:
    """Compute a length-invariant prefix anchor digest at an aligned block boundary."""
    if not tokens or block_size <= 0 or min_blocks <= 0 or anchor_blocks < min_blocks:
        return None
    usable = len(tokens) - 1
    if usable >= anchor_blocks * block_size:
        depth = anchor_blocks * block_size
    elif usable >= min_blocks * block_size:
        depth = min_blocks * block_size
    else:
        return None
    if checkpoints:
        for cp_depth, cp_digest in checkpoints:
            if cp_depth == depth:
                return depth, cp_digest
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(namespace.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(_slice_bytes(tokens, 0, depth))
    return depth, hasher.digest()


def verify_soft_prefix_home_guards(
    cfg,
    native_view: dict | None,
    home_rank: int,
    *,
    max_skew: int,
    unhealthy_ranks: set[int] | tuple[int, ...] = (),
    allowed_peers: set[int] | None = None,
    prefill_work_ms: list[float] | tuple[float, ...] | None = None,
    estimates: list[float] | tuple[float, ...] | None = None,
    throughput: dict | None = None,
    capacity_plan: dict | None = None,
    external_tokens: float = 0.0,
    stickiness_ratio_override: float | None = None,
) -> tuple[str | None, dict]:
    """Deterministic safety verification shared by runtime dispatch and offline audits."""
    if not isinstance(native_view, dict):
        return "native_preview_unavailable", {}
    required = ("scores", "waiting", "inflight", "kv_usage")
    if any(len(native_view.get(k, [])) != cfg.workers for k in required):
        return "native_preview_invalid", {}
    native = native_view.get("rank")
    if type(native) is not int or not 0 <= native < cfg.workers:
        return "native_preview_invalid", {}
    if type(home_rank) is not int or not 0 <= home_rank < cfg.workers:
        return "invalid_home_rank", {}
    if home_rank == native:
        return "already_home", {}
    if home_rank in set(unhealthy_ranks):
        return "home_unhealthy", {}
    if allowed_peers is not None and home_rank not in allowed_peers:
        return "home_not_equal_peer", {}
    if cfg.affinity_hbm_capacity_guard and capacity_plan is not None:
        if hbm_capacity_veto(capacity_plan, home_rank, native):
            return "home_hbm_capacity", {}
    elif cfg.affinity_native_pressure_guard and pressure_veto(cfg, native_view, home_rank):
        return "home_kv_pressure", {}

    skew = native_view["inflight"][home_rank] - native_view["inflight"][native]
    if skew > max_skew:
        return "home_inflight_skew", {"inflight_skew": skew}

    if prefill_work_ms is not None and len(prefill_work_ms) == cfg.workers:
        if _lower_cost(prefill_work_ms[native], prefill_work_ms[home_rank]):
            return "home_prefill_queue", {
                "inflight_skew": skew,
                "extra_prefill_ms": prefill_work_ms[home_rank] - prefill_work_ms[native],
            }

    tolerance = 0.0
    effective_stickiness = (
        float(stickiness_ratio_override)
        if stickiness_ratio_override is not None
        else float(cfg.affinity_hbm_stickiness_ratio)
    )
    if external_tokens > 0.0 and effective_stickiness > 0.0:
        tolerance = 0.5 * effective_stickiness * cfg.beta_ms_per_token[home_rank] * external_tokens

    if cfg.affinity_throughput_mode in ("active", "pd_balanced"):
        if not throughput or not throughput.get("available"):
            return "home_missing_load", {"inflight_skew": skew, "tolerance_ms": tolerance}
        costs = throughput["cost_ms"]
        if _lower_cost(costs[native] + tolerance, costs[home_rank]):
            return "home_decode_pressure", {
                "inflight_skew": skew,
                "cost_delta_ms": costs[home_rank] - costs[native],
                "tolerance_ms": tolerance,
            }
    elif estimates is not None and len(estimates) == cfg.workers:
        if _lower_cost(estimates[native] + tolerance, estimates[home_rank]):
            return "home_latency_worse", {
                "inflight_skew": skew,
                "latency_delta_ms": estimates[home_rank] - estimates[native],
                "tolerance_ms": tolerance,
            }

    return None, {"inflight_skew": skew, "tolerance_ms": tolerance}


class SoftPrefixHomer:
    """Stateless consistent-hash prefix homer with bounded safety telemetry."""

    def __init__(
        self,
        workers: int,
        block_size: int,
        *,
        min_blocks: int = DEFAULT_MIN_BLOCKS,
        anchor_blocks: int = DEFAULT_ANCHOR_BLOCKS,
        max_skew: int = DEFAULT_HOME_MAX_SKEW,
    ):
        if workers < 2 or block_size <= 0 or min_blocks <= 0 or anchor_blocks < min_blocks:
            raise ValueError("invalid soft prefix homer geometry")
        if type(max_skew) is not int or max_skew < 0:
            raise ValueError("max_skew must be a nonnegative integer")
        self.workers = workers
        self.block_size = block_size
        self.min_blocks = min_blocks
        self.anchor_blocks = anchor_blocks
        self.max_skew = max_skew
        self.counters: Counter[str] = Counter()

    def home_rank(self, digest: bytes) -> int:
        return int.from_bytes(digest, "little") % self.workers

    def recommend(
        self,
        anchor: tuple[int, bytes] | None,
        native_view: dict | None,
        *,
        cfg,
        unhealthy_ranks: set[int] | tuple[int, ...] = (),
        allowed_peers: set[int] | None = None,
        prefill_work_ms: list[float] | tuple[float, ...] | None = None,
        estimates: list[float] | tuple[float, ...] | None = None,
        throughput: dict | None = None,
        capacity_plan: dict | None = None,
        external_tokens: float = 0.0,
        stickiness_ratios: list[float] | tuple[float, ...] | None = None,
    ) -> dict:
        if anchor is None:
            self.counters["prompt_too_short"] += 1
            return {"reason": "prompt_too_short", "candidate_rank": None, "anchor_depth": 0}
        depth, digest = anchor
        home = self.home_rank(digest)
        native = native_view.get("rank") if isinstance(native_view, dict) else None
        ratio_override = (
            float(stickiness_ratios[home])
            if stickiness_ratios is not None and len(stickiness_ratios) == self.workers
            else None
        )
        gate, detail = verify_soft_prefix_home_guards(
            cfg,
            native_view,
            home,
            max_skew=self.max_skew,
            unhealthy_ranks=unhealthy_ranks,
            allowed_peers=allowed_peers,
            prefill_work_ms=prefill_work_ms,
            estimates=estimates,
            throughput=throughput,
            capacity_plan=capacity_plan,
            external_tokens=external_tokens,
            stickiness_ratio_override=ratio_override,
        )
        reason = "eligible" if gate is None else gate
        self.counters[reason] += 1
        return {
            "reason": reason,
            "candidate_rank": home,
            "anchor_depth": depth,
            "native_rank": native,
            **detail,
        }

    def snapshot(self) -> dict:
        return {
            "enabled": True,
            "block_size": self.block_size,
            "min_blocks": self.min_blocks,
            "anchor_blocks": self.anchor_blocks,
            "max_skew": self.max_skew,
            "counters": dict(self.counters),
        }
