"""Zero-knob online closed-loop adaptation for shared 3-tier offload routing.

Four bounded, zero-noise online loops replace dataset/pool-specific manual tuning:
  1. Primal-dual HBM duplication shadow price from Discovery GPU block occupancy
     (including unpinned cached prefixes) + shared SSD/DRAM spill pressure.
  2. Clean decode-only cluster TPOT (engine-step granularity, immune to prefill
     stalls and per-rank oscillation) for physically scaled makespan balancing.
  3. Preemption-driven AIMD HBM capacity headroom anchored at a 1-chunk floor
     derived from engine_contract geometry.
  4. Online prefix-branching entropy with hysteresis to select a length-invariant
     soft prefix home depth (automatically skipping global system prompts and
     disabling itself on non-repeating traffic).

Every per-request snapshot is frozen into load_snapshot["auto_adapt"] before
dispatch so audit_execution_path.py can verify every decision deterministically.
"""

import hashlib
import math
from collections import Counter, defaultdict, deque

from .index import DRAM
from .inflight_coalesce import DEFAULT_MIN_BLOCKS, _slice_bytes

STICKINESS_FLOOR = 0.03
STICKINESS_FULL_DELTA = 0.12
STICKINESS_SPILL_DELTA = 0.20
STICKINESS_MAX = 0.35

MIN_TPOT_STEP_MS = 1.0
MAX_TPOT_STEP_MS = 2000.0
TPOT_EWMA_ALPHA = 0.10
TPOT_MIN_SAMPLES = 3

AIMD_MAX_HEADROOM = 0.25
AIMD_MIN_FLOOR = 0.01
AIMD_MAX_FLOOR = 0.10
AIMD_STEP_UP = 0.03
AIMD_MULT_UP = 1.5
AIMD_STEP_DOWN = 0.005
AIMD_CLEAN_WINDOW = 32

HOME_WINDOW_SIZE = 64
HOME_TOP_SHARE_ENTER = 0.60
HOME_TOP_SHARE_EXIT = 0.75
HOME_REPEAT_ENTER = 0.15
HOME_REPEAT_EXIT = 0.08
HOME_MAX_LEVELS = 8


def canonical_ladder_depths(
    usable_tokens: int,
    block_size: int,
    *,
    min_blocks: int = DEFAULT_MIN_BLOCKS,
    max_levels: int = HOME_MAX_LEVELS,
) -> list[int]:
    """Length-invariant aligned depth ladder shared by prompts of different lengths."""
    if usable_tokens <= 0 or block_size <= 0 or min_blocks <= 0 or max_levels <= 0:
        return []
    min_depth = block_size * min_blocks
    if usable_tokens < min_depth:
        return []
    depths = []
    step = min_depth
    while step <= usable_tokens and len(depths) < max_levels:
        depths.append(step)
        mid = ((step * 3) // 2 // block_size) * block_size
        if min_depth < mid <= usable_tokens and mid != step and len(depths) < max_levels:
            depths.append(mid)
        step *= 2
    return sorted(set(depths))


def extract_ladder_digests(
    tokens: list[int],
    namespace: str,
    block_size: int,
    *,
    min_blocks: int = DEFAULT_MIN_BLOCKS,
    checkpoints: list[tuple[int, bytes]] | None = None,
) -> list[tuple[int, bytes]]:
    """Compute (depth, digest) pairs along the canonical ladder, reusing checkpoints when available."""
    if not tokens or block_size <= 0 or min_blocks <= 0:
        return []
    depths = canonical_ladder_depths(len(tokens) - 1, block_size, min_blocks=min_blocks)
    if not depths:
        return []
    cached = {d: digest for d, digest in (checkpoints or ())}
    if all(d in cached for d in depths):
        return [(d, cached[d]) for d in depths]
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(namespace.encode("utf-8"))
    hasher.update(b"\x00")
    out: list[tuple[int, bytes]] = []
    prev = 0
    for depth in depths:
        hasher.update(_slice_bytes(tokens, prev, depth))
        out.append((depth, hasher.copy().digest()))
        prev = depth
    return out


def compute_headroom_floor(cfg) -> float:
    """Derive minimum physical capacity reserve (~1 prefill chunk) from engine_contract."""
    contract = getattr(cfg, "engine_contract", None)
    if not isinstance(contract, dict):
        return 0.05
    pool_blocks = contract.get("pool_blocks")
    groups = contract.get("groups") or ()
    full_sizes = [
        g["block_size"]
        for g in groups
        if isinstance(g, dict)
        and g.get("kind") == "full_attention"
        and type(g.get("block_size")) is int
        and g["block_size"] > 0
    ]
    if type(pool_blocks) is not int or pool_blocks <= 1 or not full_sizes:
        return 0.05
    usable = pool_blocks - 1
    chunk_tokens = (contract.get("runtime_limits") or {}).get("max_num_batched_tokens")
    if type(chunk_tokens) is not int or chunk_tokens <= 0:
        chunk_tokens = max(full_sizes)
    chunk_blocks = sum(math.ceil(chunk_tokens / size) for size in full_sizes)
    return min(AIMD_MAX_FLOOR, max(AIMD_MIN_FLOOR, chunk_blocks / usable))


def validate_auto_adapt_snapshot(snapshot: dict | None, workers: int) -> dict | None:
    """Validate a frozen per-request auto_adapt snapshot before use in admission or audit."""
    if not isinstance(snapshot, dict):
        return None
    ratios = snapshot.get("hbm_stickiness_ratios")
    if (
        not isinstance(ratios, (list, tuple))
        or len(ratios) != workers
        or any(type(v) not in (int, float) or not math.isfinite(v) or not 0.0 <= v < 0.5 for v in ratios)
    ):
        raise ValueError("invalid auto_adapt hbm_stickiness_ratios")
    tpot = snapshot.get("cluster_tpot_ms")
    if tpot is not None and (type(tpot) not in (int, float) or not math.isfinite(tpot) or tpot <= 0):
        raise ValueError("invalid auto_adapt cluster_tpot_ms")
    headroom = snapshot.get("capacity_headroom")
    if type(headroom) not in (int, float) or not math.isfinite(headroom) or not 0.0 <= headroom <= 0.5:
        raise ValueError("invalid auto_adapt capacity_headroom")
    depth = snapshot.get("home_depth")
    if depth is not None and (type(depth) is not int or depth <= 0):
        raise ValueError("invalid auto_adapt home_depth")
    return snapshot


class AdaptivePrefixDepth:
    """Sliding-window branching entropy detector with hysteresis for Soft Prefix Home."""

    def __init__(
        self,
        workers: int,
        *,
        window_size: int = HOME_WINDOW_SIZE,
        min_samples: int | None = None,
    ):
        if workers < 2 or window_size <= 0:
            raise ValueError("invalid adaptive prefix depth bounds")
        self.workers = workers
        self.window_size = int(window_size)
        self.min_samples = int(min_samples) if min_samples is not None else max(8, 2 * workers)
        self.window: deque[list[tuple[int, bytes]]] = deque()
        self.depth_counts: dict[int, Counter[bytes]] = defaultdict(Counter)
        self.depth_totals: Counter[int] = Counter()
        self.active_depth: int | None = None
        self.depth_switches: int = 0

    def observe(self, ladder_digests: list[tuple[int, bytes]]) -> int | None:
        if len(self.window) >= self.window_size:
            oldest = self.window.popleft()
            for depth, digest in oldest:
                counts = self.depth_counts[depth]
                counts[digest] -= 1
                if counts[digest] <= 0:
                    del counts[digest]
                self.depth_totals[depth] -= 1
                if self.depth_totals[depth] <= 0:
                    del self.depth_totals[depth]
                    self.depth_counts.pop(depth, None)
        self.window.append(ladder_digests)
        for depth, digest in ladder_digests:
            self.depth_counts[depth][digest] += 1
            self.depth_totals[depth] += 1
        self._reselect()
        return self.active_depth

    def _stats(self, depth: int) -> tuple[int, float, float, int] | None:
        total = self.depth_totals.get(depth, 0)
        if total < self.min_samples:
            return None
        counts = self.depth_counts[depth]
        top_share = max(counts.values()) / total
        repeat_count = sum(c for c in counts.values() if c >= 2)
        repeat_rate = repeat_count / total
        families = sum(1 for c in counts.values() if c >= 2)
        return total, top_share, repeat_rate, families

    def _reselect(self) -> None:
        previous = self.active_depth
        if previous is not None:
            stats = self._stats(previous)
            if (
                stats is not None
                and stats[1] <= HOME_TOP_SHARE_EXIT
                and stats[2] >= HOME_REPEAT_EXIT
                and stats[3] >= 2
            ):
                return
        chosen = None
        for depth in sorted(self.depth_totals):
            stats = self._stats(depth)
            if stats is None:
                continue
            _, top_share, repeat_rate, families = stats
            if top_share > HOME_TOP_SHARE_ENTER:
                # Global shared prefix (e.g. system prompt): continue deeper.
                continue
            if repeat_rate >= HOME_REPEAT_ENTER and families >= 2:
                chosen = depth
                break
        if chosen != previous:
            self.active_depth = chosen
            if previous is not None or chosen is not None:
                self.depth_switches += 1

    def snapshot(self) -> dict:
        return {
            "window_len": len(self.window),
            "min_samples": self.min_samples,
            "active_depth": self.active_depth,
            "depth_switches": self.depth_switches,
            "tracked_depths": sorted(self.depth_totals),
        }


class AutoAdaptController:
    """Unified zero-knob online controller for shared-offload routing."""

    def __init__(self, cfg, *, home_window_size: int = HOME_WINDOW_SIZE, home_min_samples: int | None = None):
        self.cfg = cfg
        self.workers = cfg.workers
        # Loop 1: SSD quote share EWMA (complements Discovery SSD holder count).
        self.ssd_quote_ewma: float = 0.0
        # Loop 2: Clean decode-only cluster TPOT tracker (engine-step granularity).
        self.last_decode_step_ns: list[int | None] = [None] * self.workers
        self.cluster_tpot_ewma_ms: float | None = None
        self.tpot_samples: int = 0
        # Loop 3: Preemption-driven AIMD capacity headroom.
        self.headroom_floor: float = compute_headroom_floor(cfg)
        self.capacity_headroom: float = self.headroom_floor
        self.clean_completions: int = 0
        self.preemption_adjustments: int = 0
        # Loop 4: Adaptive prefix home depth detector.
        self.prefix_depth = AdaptivePrefixDepth(
            self.workers, window_size=home_window_size, min_samples=home_min_samples
        )

    def observe_quote_media(self, decision) -> None:
        """Track external SSD share seen in live routing quotes (zero latency noise)."""
        quotes = getattr(decision, "tier_quotes", None)
        if not quotes:
            return
        total_ext = sum(q.expected_dram + q.expected_ssd for q in quotes)
        if total_ext <= 0.0:
            return
        ssd_frac = sum(q.expected_ssd for q in quotes) / total_ext
        self.ssd_quote_ewma = 0.9 * self.ssd_quote_ewma + 0.1 * ssd_frac

    def observe_engine_step(
        self,
        rank: int,
        now_ns: int,
        *,
        decode_token_counts: list[int],
        prefill_active: bool,
        remaining_decodes: int,
    ) -> None:
        """Update clean decode-only cluster TPOT once per engine batch (no per-rank oscillation)."""
        if not 0 <= rank < self.workers:
            return
        if prefill_active or not decode_token_counts:
            # Prefill-interrupted steps or non-decode steps reset the timer so stalls never bias TPOT.
            self.last_decode_step_ns[rank] = None
            return
        prev_ns = self.last_decode_step_ns[rank]
        self.last_decode_step_ns[rank] = now_ns if remaining_decodes > 0 else None
        if prev_ns is None or now_ns <= prev_ns:
            return
        dt_ms = (now_ns - prev_ns) / 1e6
        if not (MIN_TPOT_STEP_MS <= dt_ms <= MAX_TPOT_STEP_MS):
            return
        mean_tokens = sum(decode_token_counts) / len(decode_token_counts)
        if mean_tokens <= 0.0:
            return
        sample = dt_ms / mean_tokens
        if not math.isfinite(sample) or sample <= 0.0:
            return
        if self.cluster_tpot_ewma_ms is None:
            self.cluster_tpot_ewma_ms = sample
            self.tpot_samples = 1
        else:
            # Winsorize outlier spikes once warmed up.
            if self.tpot_samples >= TPOT_MIN_SAMPLES:
                sample = min(2.0 * self.cluster_tpot_ewma_ms, max(0.5 * self.cluster_tpot_ewma_ms, sample))
            self.cluster_tpot_ewma_ms = (
                (1.0 - TPOT_EWMA_ALPHA) * self.cluster_tpot_ewma_ms + TPOT_EWMA_ALPHA * sample
            )
            self.tpot_samples += 1

    def observe_preemption(self, count: int = 1) -> None:
        """Multiplicatively tighten capacity headroom on real preemption evidence."""
        if type(count) is not int or count <= 0:
            return
        for _ in range(min(count, 4)):
            self.capacity_headroom = min(
                AIMD_MAX_HEADROOM,
                max(self.capacity_headroom * AIMD_MULT_UP, self.capacity_headroom + AIMD_STEP_UP),
            )
            self.preemption_adjustments += 1
        self.clean_completions = 0

    def observe_completion(self, *, preempted: bool = False) -> None:
        """Slowly relax capacity headroom back toward physical 1-chunk floor on clean runs."""
        if preempted:
            self.observe_preemption(1)
            return
        self.clean_completions += 1
        if self.clean_completions >= AIMD_CLEAN_WINDOW:
            self.clean_completions = 0
            if self.capacity_headroom > self.headroom_floor:
                self.capacity_headroom = max(self.headroom_floor, self.capacity_headroom - AIMD_STEP_DOWN)

    def observe_prefix_ladder(self, ladder_digests: list[tuple[int, bytes]]) -> int | None:
        if not ladder_digests:
            return self.prefix_depth.active_depth
        return self.prefix_depth.observe(ladder_digests)

    def _hbm_fill(self, discovery) -> list[float]:
        contract = getattr(self.cfg, "engine_contract", None) or {}
        pool_blocks = contract.get("pool_blocks")
        if type(pool_blocks) is not int or pool_blocks <= 1:
            return [0.0] * self.workers
        usable = pool_blocks - 1
        return [
            min(1.0, max(0.0, float(getattr(state, "gpu_resident_blocks", 0)) / usable))
            for state in discovery.ranks
        ]

    def _spill_pressure(self, discovery, policy) -> float:
        # Discovery._publish adds every shared DRAM key to shared_ssd_holders as well
        # (because DRAM can precede SSD along a mixed chain). Count only keys that have
        # actually spilled out of DRAM (ssd_holders - dram_holders) when SSD is enabled.
        if self.cfg.ssd_enabled:
            dram_holders = getattr(discovery, "shared_dram_holders", {})
            ssd_holders = getattr(discovery, "shared_ssd_holders", {})
            ssd_only = sum(1 for k in ssd_holders if k not in dram_holders)
            total_ext = len(dram_holders) + ssd_only
            disc_ssd_share = ssd_only / total_ext if total_ext > 0 else 0.0
            ssd_share = max(disc_ssd_share, self.ssd_quote_ewma)
        else:
            ssd_share = 0.0
        dram_belief = float(getattr(policy, "shared_belief", {}).get(DRAM, 1.0))
        dram_loss = max(0.0, min(1.0, 1.0 - dram_belief))
        return min(1.0, max(0.0, ssd_share + dram_loss))

    def snapshot_for_dispatch(self, discovery, policy, native_view: dict | None) -> dict:
        """Freeze deterministic per-dispatch auto-adapt state for routing and offline audit."""
        hbm_fill = self._hbm_fill(discovery)
        kv_usage = (
            native_view.get("kv_usage")
            if isinstance(native_view, dict)
            and isinstance(native_view.get("kv_usage"), (list, tuple))
            and len(native_view["kv_usage"]) == self.workers
            else [0.0] * self.workers
        )
        spill = self._spill_pressure(discovery, policy)
        ratios = []
        for r in range(self.workers):
            occ = max(float(kv_usage[r]), hbm_fill[r])
            fill_factor = min(1.0, max(0.0, (occ - 0.4) / 0.6))
            ratio = min(
                STICKINESS_MAX,
                STICKINESS_FLOOR
                + STICKINESS_FULL_DELTA * fill_factor
                + STICKINESS_SPILL_DELTA * spill * (0.25 + 0.75 * fill_factor),
            )
            ratios.append(ratio)
        cluster_tpot = self.cluster_tpot_ewma_ms if self.tpot_samples >= TPOT_MIN_SAMPLES else None
        return dict(
            hbm_fill=hbm_fill,
            spill_pressure=spill,
            hbm_stickiness_ratios=ratios,
            cluster_tpot_ms=cluster_tpot,
            capacity_headroom=self.capacity_headroom,
            home_depth=self.prefix_depth.active_depth,
        )

    def status_snapshot(self, discovery, policy) -> dict:
        return dict(
            enabled=True,
            hbm_fill=self._hbm_fill(discovery),
            spill_pressure=self._spill_pressure(discovery, policy),
            ssd_quote_ewma=self.ssd_quote_ewma,
            cluster_tpot_ms=self.cluster_tpot_ewma_ms if self.tpot_samples >= TPOT_MIN_SAMPLES else None,
            tpot_samples=self.tpot_samples,
            headroom_floor=self.headroom_floor,
            capacity_headroom=self.capacity_headroom,
            preemption_adjustments=self.preemption_adjustments,
            prefix_depth=self.prefix_depth.snapshot(),
        )
