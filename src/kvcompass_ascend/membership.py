"""Compact approximate membership, independent of prefix depth; no full keys on the read path."""

import hashlib
import math
import struct
import time


class MembershipFilter:
    def __init__(self, capacity, bits_per_key):
        self.capacity, self.bits_per_key = capacity, bits_per_key
        self.hashes = max(1, min(16, round(bits_per_key * math.log(2))))
        self.bits = bytearray((max(64, capacity * bits_per_key) + 7) // 8)
        self.adds, self.queries, self.rejected, self.rebuilds = 0, 0, 0, 0
        self.rebuild_total_ms, self.rebuild_max_ms = 0.0, 0.0

    def positions(self, key):
        digest = hashlib.blake2b(struct.pack("<Q", key), digest_size=16, person=b"KVCompass-member").digest()
        first, step = struct.unpack("<QQ", digest)
        step |= 1
        size = len(self.bits) * 8
        for index in range(self.hashes):
            yield (first + index * step) % size

    def add(self, key):
        for position in self.positions(key):
            self.bits[position >> 3] |= 1 << (position & 7)
        self.adds += 1

    def contains(self, key):
        self.queries += 1
        found = all(self.bits[p >> 3] & (1 << (p & 7)) for p in self.positions(key))
        if not found:
            self.rejected += 1
        return found

    def rebuild(self, keys):
        started = time.perf_counter()
        keys = list(keys)  # Writer-only input; discarded after the new bit vector is constructed.
        replacement = MembershipFilter(max(self.capacity, len(keys)), self.bits_per_key)
        for key in keys:
            replacement.add(key)
        self.bits = replacement.bits
        self.capacity = replacement.capacity
        self.rebuilds += 1
        elapsed = (time.perf_counter() - started) * 1000
        self.rebuild_total_ms += elapsed
        self.rebuild_max_ms = max(self.rebuild_max_ms, elapsed)

    def stats(self):
        return dict(
            enabled=True,
            kind="bloom-membership-v1",
            capacity=self.capacity,
            add_calls=self.adds,
            bytes=len(self.bits),
            bits_per_key=self.bits_per_key,
            hashes=self.hashes,
            queries=self.queries,
            rejected=self.rejected,
            rebuilds=self.rebuilds,
            rebuild_total_ms=self.rebuild_total_ms,
            rebuild_max_ms=self.rebuild_max_ms,
            scope="Approximate: deletions leave stale positives until rebuild; never require shallower "
            "Mamba endpoints. Native CP remains the writer; lookup stores no full-key set.",
        )
