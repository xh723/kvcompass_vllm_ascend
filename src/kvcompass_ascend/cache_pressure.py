"""Optional per-engine pressure telemetry; absence/reset is never reported as zero."""

import math
import time

from prometheus_client.parser import text_string_to_metric_families

PRESSURE_METRICS = {
    "vllm:kv_cache_usage_perc": "kv_usage",
    "vllm:num_preemptions_total": "preemptions",
    "vllm:prefix_cache_queries_total": "prefix_queries",
    "vllm:prefix_cache_hits_total": "prefix_hits",
}


class CachePressure:
    def __init__(self, workers):
        self.workers = workers
        self.states = {}
        self.errors = {key: "not sampled" for key in PRESSURE_METRICS.values()}

    def observe(self, samples):
        values = {key: {} for key in PRESSURE_METRICS.values()}
        errors = {}
        for sample in samples:
            key = PRESSURE_METRICS.get(sample.name)
            if key is None:
                continue
            try:
                rank, value = int(sample.labels["engine"]), sample.value
                if (
                    rank not in range(self.workers)
                    or rank in values[key]
                    or not math.isfinite(value)
                    or value < 0
                    or (key == "kv_usage" and value > 1)
                ):
                    raise ValueError("invalid or duplicate sample")
                values[key][rank] = value
            except (KeyError, ValueError, TypeError):
                errors[key] = "invalid, duplicated or unlabeled engine sample"
        now = time.monotonic()
        for key, vector in values.items():
            if key in errors or set(vector) != set(range(self.workers)):
                self.errors[key] = errors.get(key, "metric missing for some or all engines")
                continue
            self.errors.pop(key, None)
            vector = [vector[r] for r in range(self.workers)]
            if key not in self.states:
                self.states[key] = dict(
                    first=vector[:],
                    latest=vector[:],
                    peak=vector[:],
                    resets=[0] * self.workers,
                    samples=0,
                    started=now,
                )
            state = self.states[key]
            if key != "kv_usage":
                for rank, (old, new) in enumerate(zip(state["latest"], vector)):
                    state["resets"][rank] += new < old
            state.update(
                latest=vector,
                peak=[max(old, new) for old, new in zip(state["peak"], vector)],
                samples=state["samples"] + 1,
                updated=now,
            )

    def snapshot(self):
        metrics = {}
        now = time.monotonic()
        for key in PRESSURE_METRICS.values():
            state = self.states.get(key)
            entry = dict(available=key not in self.errors, error=self.errors.get(key))
            if state:
                entry.update(
                    first=list(state["first"]),
                    latest=list(state["latest"]),
                    peak=list(state["peak"]),
                    samples=state["samples"],
                    elapsed_s=state["updated"] - state["started"],
                    age_s=max(0, now - state["updated"]),
                )
                if key != "kv_usage":
                    entry["counter_resets"] = list(state["resets"])
                    entry["delta"] = [
                        None if reset or key in self.errors else last - first
                        for first, last, reset in zip(state["first"], state["latest"], state["resets"])
                    ]
            metrics[key] = entry
        return {
            "metrics": metrics,
            "scope": "Observed scrape interval only. KV peaks are sampled, not continuous maxima; "
            "counter deltas exclude work before the first scrape. Missing/reset metrics are not zero.",
        }


def metrics_pair(before, after, workers):
    """Read-only audit of saved metrics; two endpoints cannot establish a trial peak."""
    tracker = CachePressure(workers)
    baseline_available = {}
    for index, text in enumerate((before, after)):
        tracker.observe(
            sample for family in text_string_to_metric_families(text) for sample in family.samples
        )
        if index == 0:
            baseline_available = {key: key not in tracker.errors for key in PRESSURE_METRICS.values()}
    result = tracker.snapshot()
    for key, entry in result["metrics"].items():
        if not baseline_available[key]:
            entry.update(available=False, error="baseline metric missing or invalid")
            if key != "kv_usage":
                entry["delta"] = [None] * workers
    result["scope"] += (
        " This audit has only two endpoints; an idle before/after gauge cannot reveal the trial peak."
    )
    return result
