"""CPU-only helpers for engine identities and old/new startup-log layouts."""

import json
import re


def process_dp_rank(name: str) -> int | None:
    match = re.search(r"EngineCore_DP(\d+)(?!\d)", name)
    return int(match[1]) if match else None


def resolve_dp_rank(parallel_config, process_name: str) -> tuple[int, str]:
    # Same identity used by upstream Scheduler's EventPublisherFactory.create().
    index = getattr(parallel_config, "data_parallel_index", None)
    if type(index) is int and index >= 0:
        return index, "parallel_config.data_parallel_index"
    rank = process_dp_rank(process_name)
    if rank is not None:
        return rank, "process_name"
    raise ValueError("cannot resolve the event publisher's DP index; do not use replica-local rank")


def parse_layouts(text: str, workers: int) -> dict[int, dict]:
    layouts = {}
    for line in text.splitlines():
        if "KVCOMPASS_LAYOUT " not in line:
            continue
        value, _ = json.JSONDecoder().raw_decode(line.split("KVCOMPASS_LAYOUT ", 1)[1])
        prefix_rank = process_dp_rank(line.split("KVCOMPASS_LAYOUT ", 1)[0])
        process_rank = process_dp_rank(value.get("process_name", ""))
        if prefix_rank is not None and process_rank is not None and prefix_rank != process_rank:
            raise ValueError("layout process name conflicts with its log prefix")
        inferred = prefix_rank if prefix_rank is not None else process_rank
        if value.get("rank_source") == "parallel_config.data_parallel_index":
            rank = value["rank"]
            if inferred is not None and rank != inferred:
                raise ValueError("publisher DP index conflicts with EngineCore process identity")
        else:
            # v0.1.0 printed data_parallel_rank=0 for every dense DP=1 replica.
            rank = inferred if inferred is not None else value["rank"]
        if type(rank) is not int or rank not in range(workers):
            raise ValueError("layout rank outside configured DP workers")
        value = {**value, "reported_rank": value["rank"], "rank": rank}
        layouts[rank] = value
    if set(layouts) != set(range(workers)):
        raise ValueError("need KVCOMPASS_LAYOUT from every DP rank")
    return layouts
