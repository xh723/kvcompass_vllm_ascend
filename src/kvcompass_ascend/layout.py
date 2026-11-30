"""CPU-only helpers for engine identities and old/new startup-log layouts."""

import copy
import json
import math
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


def resolve_global_dp_size(value: str | None) -> tuple[int | None, str]:
    """Only the launcher knows global DP; an EngineCore's parallel config may report one."""
    if value is None:
        return None, "api_client_rank_set"
    if not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]*", value) or not 1 <= int(value) <= 16:
        raise ValueError("KVCOMPASS_GLOBAL_DP_SIZE must be an integer in 1..16")
    return int(value), "launcher_environment"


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
        if rank in layouts and (value.get("pid"), value.get("engine_epoch")) != (
            layouts[rank].get("pid"),
            layouts[rank].get("engine_epoch"),
        ):
            raise ValueError("multiple EngineCore epochs in one layout log; select one backend run")
        layouts[rank] = value
    if set(layouts) != set(range(workers)):
        raise ValueError("need KVCOMPASS_LAYOUT from every DP rank")
    return layouts


def capacity_profile(kv_cache_config, vllm_config, contexts=(33280, 41472, 49664, 65536)):
    """Group-aware no-sharing capacity using the specs' own memory functions, without changing config."""
    maximum = vllm_config.model_config.max_model_len
    lengths = sorted({n for n in (*contexts, maximum) if 0 < n <= maximum})
    profiles = []
    for length in lengths:
        view = copy.copy(vllm_config)
        view.model_config = copy.copy(vllm_config.model_config)
        view.model_config.max_model_len = length
        device, host = 0, 0
        per_group = []
        for index, group in enumerate(kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            blocks = math.ceil(spec.max_memory_usage_bytes(view) / spec.page_size_bytes)
            resident = bool(getattr(group, "host_resident", False))
            host += blocks if resident else 0
            device += 0 if resident else blocks
            per_group.append(dict(group_idx=index, required_blocks=blocks, host_resident=resident))
        if device <= 0 or kv_cache_config.num_blocks <= 0:
            raise ValueError("no positive device cache capacity")
        limits = [kv_cache_config.num_blocks / device]
        if host:
            host_blocks = getattr(kv_cache_config, "hisparse_host_num_blocks", None)
            if not host_blocks:
                raise ValueError("host group capacity unavailable")
            limits.append(host_blocks / host)
        profiles.append(dict(context_tokens=length, nominal_concurrency=min(limits), group_blocks=per_group))
    return dict(
        available=True,
        num_blocks=kv_cache_config.num_blocks,
        contexts=profiles,
        scope="Nominal no-sharing group-aware capacity, matching upstream memory/page accounting; "
        "not free tokens, measured active concurrency, or a guarantee against eviction/preemption.",
    )
