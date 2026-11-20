"""2-bit holder slots, with an exact reference backend or the author's Ludo CP/DP."""

import hashlib
import importlib
import struct
import sys
import time
from collections import Counter
from pathlib import Path

from .native_build import binding_portability

NONE, HBM, DRAM = 0, 1, 2
KEY_MASK = (1 << 63) - 1


def new_digest(namespace: str):
    return hashlib.sha256(namespace.encode("utf-8") + b"\x00")


def token_bytes(tokens) -> bytes:
    if any(type(t) is not int or not 0 <= t < 2**32 for t in tokens):
        raise ValueError("token IDs must be uint32 integers")
    return struct.pack(f"<{len(tokens)}I", *tokens)


def digest_key(digest) -> int:
    return int.from_bytes(digest.digest()[:8], "little") & KEY_MASK


def prefix_keys(
    tokens: list[int], cuts: list[int], namespace: str, *, trusted_token_ids: bool = False
) -> dict[int, int]:
    state = new_digest(namespace)
    keys = {}
    previous = 0
    packed = None
    if trusted_token_ids:
        # Only the API's already-rendered vLLM uint32 token list takes this path.
        # struct still checks range/type in C; do not repeat the Python validation
        # loop for every request. No prompt or digest is retained across requests.
        limit = 0
        for cut in cuts:
            if cut > len(tokens):
                break
            limit = max(limit, cut)
        packed = memoryview(struct.pack(f"<{limit}I", *tokens[:limit]))
    for cut in cuts:
        if cut > len(tokens):
            break
        state.update(
            packed[previous * 4 : cut * 4] if packed is not None else token_bytes(tokens[previous:cut])
        )
        keys[cut] = digest_key(state)
        previous = cut
    return keys


class ExactIndex:
    name = "exact-reference"

    def __init__(self, workers: int):
        self.workers = workers
        self.values: dict[int, int] = {}

    def set(self, key: int, rank: int, tier: int) -> None:
        if not 0 <= rank < self.workers or tier not in (NONE, HBM, DRAM):
            raise ValueError("invalid slot")
        value = (self.values.get(key, 0) & ~(3 << (2 * rank))) | (tier << (2 * rank))
        if value:
            self.values[key] = value
        else:
            self.values.pop(key, None)

    def lookup(self, key: int) -> int:
        return self.values.get(key, 0)

    def stats(self) -> dict:
        return {
            "backend": self.name,
            "live_entries": len(self.values),
            "python_mapping_bytes_shallow": sys.getsizeof(self.values),
        }


class NativeIndex:
    """No silent fallback: lookup reads the author's keyless DataPlaneLudoTable."""

    name = "native-ludo"

    def __init__(self, cfg):
        root = (
            Path(cfg.original_root).resolve()
            if cfg.original_root
            else (Path(__file__).resolve().parents[2] / "third_party/kvcompass")
        )
        if not (root / "realmachine/src/ludo/authority_table.py").is_file():
            raise RuntimeError(
                "native Ludo source missing; set original_root or use the bundled source checkout"
            )
        sys.path.insert(0, str(root / "realmachine"))
        build_dir = Path(cfg.native_build_dir or ".build/native").resolve()
        sys.path.insert(0, str(build_dir))
        authority = importlib.import_module("src.ludo.authority_table")
        dataplane = importlib.import_module("src.ludo.dataplane_table")
        if any(
            not Path(module.__file__).resolve().is_relative_to(root.resolve())
            for module in (authority, dataplane)
        ):
            raise RuntimeError("another src.ludo package is already imported; start a fresh router process")
        if not authority._HAS_NATIVE or not dataplane._HAS_NATIVE:
            raise RuntimeError(
                "native Ludo requested but ludo_binding is unavailable; run scripts/build_ludo.py"
            )
        # Check before CP construction: the previous aarch64 binary can segfault on first insert.
        self.portability = binding_portability(authority._ext)
        binding_path = Path(authority._ext.__file__).resolve()
        if not binding_path.is_relative_to(build_dir):
            raise RuntimeError("loaded native binding is outside native_build_dir; start a fresh API process")
        self.binding = {
            "path": str(binding_path),
            "sha256": hashlib.sha256(binding_path.read_bytes()).hexdigest(),
        }
        names = [str(i) for i in range(cfg.workers)]
        self.cp = authority.AuthorityLudoTable(names, expected_entries=cfg.index_capacity)
        self.workers = cfg.workers
        self.dp = dataplane.DataPlaneLudoTable(names)
        self.delta_cls = authority.Delta
        self.counters = Counter()
        self.healthy, self.error = True, None
        self.rebuild_total_ms = self.rebuild_max_ms = self.set_total_ms = self.set_max_ms = 0.0
        self.snapshot_bytes = 0
        self._apply(self.delta_cls(kind="snapshot", snapshot=self.cp.serialize_dp()))

    def _apply(self, delta) -> None:
        if not self.dp.apply_delta(delta):
            self.healthy, self.error = False, "Ludo delta rejected; affinity disabled until restart"
            raise RuntimeError("Ludo delta rejected; stop rather than route with a corrupt view")
        self.counters["delta_" + delta.kind] += 1
        if delta.kind == "snapshot":
            self.snapshot_bytes = len(delta.snapshot)

    def rebuild(self, target_capacity=None) -> None:
        """Synchronous CP resize + atomic DP snapshot apply; measure the whole pause."""
        if not self.healthy:
            raise RuntimeError(self.error)
        started = time.perf_counter()
        try:
            self.cp.begin_rebuild()
            self._apply(self.cp.merge_fallback_and_snapshot(target_capacity))
        except Exception as exc:
            self.healthy, self.error = False, type(exc).__name__ + ": " + str(exc)
            raise
        elapsed = (time.perf_counter() - started) * 1000
        self.counters["rebuilds"] += 1
        self.rebuild_total_ms += elapsed
        self.rebuild_max_ms = max(self.rebuild_max_ms, elapsed)

    def set(self, key: int, rank: int, tier: int) -> None:
        if not 0 <= rank < self.workers or tier not in (NONE, HBM, DRAM):
            raise ValueError("invalid slot")
        if type(key) is not int or not 0 <= key <= KEY_MASK:
            raise ValueError("native key must be an unsigned 63-bit integer")
        if not self.healthy:
            self.counters["disabled_writes"] += 1
            return
        started = time.perf_counter()
        try:
            result = self.cp.apply_slot_change(key, rank, tier)
            if result.delta:
                self._apply(result.delta)
            if result.triggered_rebuild:
                # Single CPU event loop, synchronous rebuild; profile before scale-up.
                self.counters["automatic_rebuilds"] += 1
                self.rebuild()
        except Exception as exc:
            self.healthy, self.error = False, type(exc).__name__ + ": " + str(exc)
            raise
        elapsed = (time.perf_counter() - started) * 1000
        self.counters["sets"] += 1
        self.set_total_ms += elapsed
        self.set_max_ms = max(self.set_max_ms, elapsed)

    def lookup(self, key: int) -> int:
        if not self.healthy:
            return 0
        return self.dp.lookup_packed(key)

    def stats(self) -> dict:
        shadow = self.cp._live_state
        return {
            "backend": self.name,
            "healthy": self.healthy,
            "portability": self.portability,
            "binding": getattr(self, "binding", None),
            "error": self.error,
            "authority": self.cp.stats(),
            "dataplane": self.dp.stats(),
            "operations": dict(self.counters),
            "dp_snapshot_bytes": self.snapshot_bytes,
            "cp_shadow_bytes_estimate": sys.getsizeof(shadow)
            + sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in shadow.items()),
            "set_total_ms": self.set_total_ms,
            "set_max_ms": self.set_max_ms,
            "rebuild_total_ms": self.rebuild_total_ms,
            "rebuild_max_ms": self.rebuild_max_ms,
            "memory_scope": "DP serialized bytes and Python CP shadow; excludes C++ CP, discovery and HTTP",
        }


def make_index(cfg):
    return NativeIndex(cfg) if cfg.index_backend == "native" else ExactIndex(cfg.workers)
