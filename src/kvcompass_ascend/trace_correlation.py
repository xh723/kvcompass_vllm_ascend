"""Join engine diagnostics only to unique, completed requests in the same process epoch."""

from collections import Counter, defaultdict


def correlate_engine_records(records, rows, layouts):
    dispatches, finishes = defaultdict(list), defaultdict(list)
    for row in rows:
        if row.get("type") == "dispatch":
            dispatches[row.get("request_id")].append(row)
        elif row.get("type") == "finish":
            finishes[row.get("request_id")].append(row)
    exclusions, pairs, accepted = Counter(), defaultdict(list), {}
    api_pids = {row.get("pid") for row in rows if row.get("type") in ("dispatch", "finish")}
    for event in records:
        identity = event.get("request_id")
        ds, fs = dispatches.get(identity, []), finishes.get(identity, [])
        reason = None
        if len(ds) != 1 or len(fs) != 1:
            reason = "nonunique_or_missing_dispatch_finish"
        else:
            dispatch, finish = ds[0], fs[0]
            rank = dispatch.get("dispatch_rank")
            layout = (layouts or {}).get(rank, {})
            end, start = event.get("monotonic_ns"), event.get("start_monotonic_ns")
            if start is None and type(end) is int:
                duration = event.get("lookup_us", 0)
                if isinstance(duration, (int, float)) and 0 <= duration < float("inf"):
                    start = end - int(duration * 1000)
            if (
                len(api_pids) != 1
                or type(dispatch.get("pid")) is not int
                or finish.get("pid") != dispatch["pid"]
            ):
                reason = "api_epoch_mismatch"
            elif event.get("rank") != rank or finish.get("engine_index") != rank:
                reason = "rank_mismatch"
            elif type(layout.get("pid")) is not int or event.get("pid") != layout["pid"]:
                reason = "engine_epoch_mismatch_or_missing"
            elif layout.get("engine_epoch") and event.get("engine_epoch") != layout["engine_epoch"]:
                reason = "engine_epoch_mismatch_or_missing"
            elif (
                type(dispatch.get("prompt_tokens")) is not int
                or event.get("prompt_tokens") != dispatch["prompt_tokens"]
            ):
                reason = "prompt_mismatch_or_missing"
            elif not all(
                type(t) is int for t in (start, end, dispatch.get("monotonic_ns"), finish.get("monotonic_ns"))
            ):
                reason = "invalid_clock_or_order"
            elif not dispatch["monotonic_ns"] <= start <= end <= finish["monotonic_ns"]:
                reason = "invalid_clock_or_order"
            elif layout.get("engine_started_monotonic_ns", 0) > start:
                reason = "invalid_clock_or_order"
            elif finish.get("abort_requested") or finish.get("engine_error"):
                reason = "aborted_or_failed_request"
        if reason:
            exclusions[reason] += 1
            continue
        pairs[identity].append({**event, "start_monotonic_ns": start})
        accepted[identity] = {"dispatch": dispatch, "finish": finish}
    for events in pairs.values():
        events.sort(key=lambda event: event["monotonic_ns"])
    return dict(pairs), accepted, dict(exclusions)
