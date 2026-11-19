"""Startup layout inspection and event observation, preserving AsyncScheduler.

Opt in using --scheduler-cls kvcompass_ascend.diagnostics.InspectAsyncScheduler.
This module is imported only by the vLLM engine, never by the CPU router.
"""

import json
import multiprocessing
import os

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.kv_cache_interface import get_kv_cache_spec_kind

from .engine_events import install_pool_event_adapter
from .layout import resolve_dp_rank


class InspectAsyncScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        groups = []
        for index, group in enumerate(self.kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            kind = get_kv_cache_spec_kind(spec)
            groups.append(
                {
                    "group_idx": index,
                    "kind": getattr(kind, "value", str(kind)),
                    "class": type(spec).__name__,
                    "block_size": spec.block_size,
                    "layers": len(group.layer_names),
                }
            )
        process_name = multiprocessing.current_process().name
        rank, rank_source = resolve_dp_rank(self.parallel_config, process_name)
        record = {
            "rank": rank,
            "rank_source": rank_source,
            "configured_rank": self.parallel_config.data_parallel_rank,
            "process_name": process_name,
            "pid": os.getpid(),
            "groups": groups,
            "mamba_cache_mode": self.cache_config.mamba_cache_mode,
            "enable_prefix_caching": self.cache_config.enable_prefix_caching,
            "sparse_event_adapter": True,
        }
        pools = {self.kv_cache_manager.block_pool}
        pools.update(manager.block_pool for manager in self.kv_cache_manager.coordinator.single_type_managers)
        checkpoint_groups = [group["group_idx"] for group in groups if group["kind"] == "mamba"]
        for pool in pools:
            install_pool_event_adapter(pool, checkpoint_groups)
        init_logger("vllm.kvcompass_ascend.diagnostics").info("KVCOMPASS_LAYOUT %s", json.dumps(record))
