"""2-bit holder slots, with an exact reference backend or the author's Ludo CP/DP."""

import hashlib
import importlib
import struct
import sys
from pathlib import Path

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


def prefix_keys(tokens: list[int], cuts: list[int], namespace: str) -> dict[int, int]:
    state = new_digest(namespace)
    keys = {}
    previous = 0
    for cut in cuts:
        if cut > len(tokens):
            break
        state.update(token_bytes(tokens[previous:cut]))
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


class NativeIndex:
    """No silent fallback: lookup reads the author's keyless DataPlaneLudoTable."""

    name = "native-ludo"

    def __init__(self, cfg):
        root = Path(cfg.original_root or "../KVCompass").resolve()
        sys.path.insert(0, str(root / "realmachine"))
        if cfg.native_build_dir:
            sys.path.insert(0, str(Path(cfg.native_build_dir).resolve()))
        authority = importlib.import_module("src.ludo.authority_table")
        dataplane = importlib.import_module("src.ludo.dataplane_table")
        if not authority._HAS_NATIVE or not dataplane._HAS_NATIVE:
            raise RuntimeError(
                "native Ludo requested but ludo_binding is unavailable; run scripts/build_ludo.py"
            )
        names = [str(i) for i in range(cfg.workers)]
        self.cp = authority.AuthorityLudoTable(names, expected_entries=cfg.index_capacity)
        self.dp = dataplane.DataPlaneLudoTable(names)
        self.delta_cls = authority.Delta
        self._apply(self.delta_cls(kind="snapshot", snapshot=self.cp.serialize_dp()))

    def _apply(self, delta) -> None:
        if not self.dp.apply_delta(delta):
            raise RuntimeError("Ludo delta rejected; stop rather than route with a corrupt view")

    def set(self, key: int, rank: int, tier: int) -> None:
        result = self.cp.apply_slot_change(key, rank, tier)
        if result.delta:
            self._apply(result.delta)
        if result.triggered_rebuild:
            # Single CPU event loop, synchronous rebuild. Profile rebuild pauses before scale-up.
            self._apply(self.cp.merge_fallback_and_snapshot())

    def lookup(self, key: int) -> int:
        return self.dp.lookup_packed(key)


def make_index(cfg):
    return NativeIndex(cfg) if cfg.index_backend == "native" else ExactIndex(cfg.workers)
