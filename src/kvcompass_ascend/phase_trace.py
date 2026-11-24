"""Read-only reconstruction of API-observed request phases, never GPU compute time."""

from bisect import bisect_right
from collections import Counter, defaultdict


class Timeline:
    def __init__(self, intervals, start, end):
        changes = defaultdict(lambda: [0, 0])
        changes[start]
        changes[end]
        for begin, finish, phase in intervals:
            changes[begin][phase] += 1
            changes[finish][phase] -= 1
        self.times = sorted(changes)
        self.counts = []
        self.areas = [[0], [0]]
        count = [0, 0]
        for begin, finish in zip(self.times, self.times[1:]):
            count = [count[p] + changes[begin][p] for p in (0, 1)]
            self.counts.append(count[:])
            for p in (0, 1):
                self.areas[p].append(self.areas[p][-1] + count[p] * (finish - begin))

    def area(self, phase, at):
        if at <= self.times[0]:
            return 0
        if at >= self.times[-1]:
            return self.areas[phase][-1]
        index = bisect_right(self.times, at) - 1
        return self.areas[phase][index] + self.counts[index][phase] * (at - self.times[index])

    def mean(self, phase, start, end):
        return (self.area(phase, end) - self.area(phase, start)) / (end - start) if end > start else 0

    def summary(self):
        span = self.times[-1] - self.times[0]
        weights = Counter()
        mixed = 0
        for begin, end, (prefill, decode) in zip(self.times, self.times[1:], self.counts):
            weights[decode] += end - begin
            if prefill and decode:
                mixed += end - begin
        target, running, p95 = span * 0.95, 0, 0
        for count, weight in sorted(weights.items()):
            running += weight
            if running >= target:
                p95 = count
                break
        return {
            "time_mean_await_first": self.mean(0, self.times[0], self.times[-1]),
            "time_mean_decode": self.mean(1, self.times[0], self.times[-1]),
            "time_p95_decode": p95,
            "max_await_first": max((v[0] for v in self.counts), default=0),
            "max_decode": max((v[1] for v in self.counts), default=0),
            "mixed_phase_time_fraction": mixed / span if span else None,
        }


def analyze_phase_trace(rows, distribution):
    relevant = [r for r in rows if r.get("type") in ("dispatch", "first_token", "finish")]
    if len({r.get("pid") for r in relevant}) > 1:
        return {"available": False, "reason": "select one API process with --pid"}
    joined = defaultdict(lambda: defaultdict(list))
    issues = Counter()
    for row in relevant:
        if not isinstance(row.get("request_id"), str) or not row["request_id"]:
            issues["missing_request_id"] += 1
            continue
        joined[row.get("request_id")][row["type"]].append(row)
    requests = []
    for events in joined.values():
        if len(events["dispatch"]) != 1 or len(events["finish"]) != 1 or len(events["first_token"]) > 1:
            issues["missing_or_duplicate_lifecycle"] += 1
            continue
        dispatch, finish = events["dispatch"][0], events["finish"][0]
        first = events["first_token"][0] if events["first_token"] else None
        if finish.get("first_token_seen") and first is None:
            issues["missing_first_token_event"] += 1
            continue
        if first is not None and finish.get("first_token_seen") is False:
            issues["inconsistent_first_token_evidence"] += 1
            continue
        ranks = [dispatch.get("dispatch_rank"), finish.get("engine_index")]
        if first:
            ranks.append(first.get("engine_index"))
        if any(type(r) is not int or r < 0 or r >= 16 or r != ranks[0] for r in ranks):
            issues["rank_mismatch"] += 1
            continue
        clocks = [dispatch.get("monotonic_ns"), finish.get("monotonic_ns")]
        if first:
            clocks.append(first.get("monotonic_ns"))
        if any(type(t) is not int or t < 0 for t in clocks):
            issues["missing_monotonic_clock"] += 1
            continue
        begin, end = clocks[:2]
        split = clocks[2] if first else end
        if not begin <= split <= end:
            issues["invalid_phase_order"] += 1
            continue
        requests.append(
            dict(
                rank=ranks[0],
                begin=begin,
                split=split,
                end=end,
                dispatch=dispatch,
                finish=finish,
                first=first,
            )
        )
    if not requests:
        return {"available": False, "issues": dict(issues), "reason": "no complete timed lifecycle"}
    start, end = min(r["begin"] for r in requests), max(r["end"] for r in requests)
    ranks = sorted({r["rank"] for r in requests})
    per_rank = {}
    for rank in ranks:
        subset = [r for r in requests if r["rank"] == rank]
        intervals = [(r["begin"], r["split"], 0) for r in subset]
        intervals += [(r["split"], r["end"], 1) for r in subset if r["first"]]
        timeline = Timeline(intervals, start, end)
        eligible = [
            r
            for r in subset
            if r["first"] and not (r["finish"].get("abort_requested") or r["finish"].get("engine_error"))
        ]
        skew, cold, reused, decode_spans, overlaps, competitors, normalized = [], [], [], [], [], [], []
        forecast_errors = []
        for r in subset:
            counts = r["dispatch"].get("load_snapshot", {}).get("native_inflight", [])
            if len(counts) > rank and all(type(n) is int and n >= 0 for n in counts):
                skew.append(counts[rank] - min(counts))
        for r in eligible:
            predictions = (r["dispatch"].get("decision") or {}).get("first_token_estimates_ms")
            if (
                r["dispatch"].get("routing_mode") == "active"
                and predictions
                and len(predictions) > rank
                and isinstance(predictions[rank], (int, float))
            ):
                forecast_errors.append(predictions[rank] - (r["split"] - r["begin"]) / 1e6)
            duration = (r["end"] - r["split"]) / 1e6
            decode_spans.append(duration)
            overlaps.append(timeline.mean(0, r["split"], r["end"]))
            competitors.append(max(0, timeline.mean(1, r["split"], r["end"]) - 1))
            cache = r["finish"].get("actual_cached_tokens")
            if type(cache) is int and cache >= 0:
                (cold if cache == 0 else reused).append(duration)
            tokens = r["finish"].get("generated_tokens")
            # A multi-token first frame obscures the first individual token time.
            if type(tokens) is int and tokens > 1 and r["first"].get("first_frame_tokens") == 1:
                normalized.append(duration / (tokens - 1))
        per_rank[str(rank)] = {
            **timeline.summary(),
            "requests": len(subset),
            "await_first_ms": distribution([(r["split"] - r["begin"]) / 1e6 for r in eligible]),
            "decode_span_ms": distribution(decode_spans),
            "decode_span_cold_ms": distribution(cold),
            "decode_span_reused_ms": distribution(reused),
            "mean_await_first_requests_during_decode": distribution(overlaps),
            "mean_other_decodes_during_decode": distribution(competitors),
            "dispatch_inflight_skew": distribution(skew),
            "dispatch_retained_prefill_ms": distribution(
                [
                    values[rank]
                    for r in subset
                    if len(values := r["dispatch"].get("load_snapshot", {}).get("retained_prefill_ms", []))
                    > rank
                ]
            ),
            "api_observed_decode_ms_per_output_gap": distribution(normalized),
            "first_token_prediction_error_ms": distribution(forecast_errors),
            "first_token_abs_prediction_error_ms": distribution([abs(v) for v in forecast_errors]),
        }
    dispatch_count = sum(r.get("type") == "dispatch" for r in relevant)
    return {
        "available": True,
        "complete_lifecycles": len(requests),
        "dispatches": dispatch_count,
        "coverage": len(requests) / dispatch_count if dispatch_count else None,
        "integrity_passed": not issues,
        "issues": dict(issues),
        "window_s": (end - start) / 1e9,
        "per_rank": per_rank,
        "scope": (
            "API-observed dispatch/first-token/finish intervals in one process. Await-first includes "
            "queue and prefill; overlap is association, not GPU compute time or proof of interference. "
            "Missing lifecycle records undercount occupancy. Normalized decode uses actual generated "
            "tokens only when the first frame contains one token; AISBench remains the client metric source."
        ),
    }
