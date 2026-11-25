"""Bounded API CPU timings; neither NPU time nor a causal latency attribution."""


class RuntimeTimings:
    def __init__(self):
        self.values = {}

    def record(self, name, elapsed_us):
        entry = self.values.setdefault(name, dict(calls=0, total_us=0.0, max_us=0.0))
        entry["calls"] += 1
        entry["total_us"] += elapsed_us
        entry["max_us"] = max(entry["max_us"], elapsed_us)

    def snapshot(self):
        return {
            "methods": {name: dict(value) for name, value in self.values.items()},
            "scope": "API wall time for observer callbacks/flush and periodic loop wakeup lag. "
            "Counts are bounded aggregates, not NPU timings or proof of causality. "
            "Nested callbacks and flush may overlap; do not sum all methods as exclusive CPU time.",
        }
