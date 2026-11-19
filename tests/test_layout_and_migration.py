import importlib.util
import json
import time
from pathlib import Path

import pytest
from test_discovery import metrics

from kvcompass_ascend.policy import HotReplicaPlanner, RouterPolicy


def load_configurator():
    spec = importlib.util.spec_from_file_location(
        "configure_from_log", Path(__file__).parents[1] / "scripts/configure_from_log.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_config


def layout_log(workers=2, kind="mamba"):
    return "\n".join(
        "INFO KVCOMPASS_LAYOUT "
        + json.dumps(
            {
                "rank": r,
                "enable_prefix_caching": True,
                "mamba_cache_mode": "align",
                "sparse_event_adapter": True,
                "groups": [
                    {"group_idx": 0, "kind": "full_attention", "block_size": 64},
                    {"group_idx": 1, "kind": kind, "block_size": 128},
                ],
            }
        )
        for r in range(workers)
    )


def test_layout_uses_actual_ids_and_alignment(cfg):
    cfg.cuts = [256, 300, 512]
    result = load_configurator()(cfg, layout_log())
    assert result.cuts == [256, 384, 512]
    assert result.group_modes == {0: "full", 1: "checkpoint"}
    assert result.affinity_enabled


def test_layout_rejects_incomplete_or_unsupported_groups(cfg):
    with pytest.raises(ValueError):
        load_configurator()(cfg, layout_log(workers=1))
    with pytest.raises(ValueError):
        load_configurator()(cfg, layout_log(kind="sliding_window"))
    with pytest.raises(ValueError, match="sparse checkpoint"):
        load_configurator()(
            cfg, layout_log().replace('"sparse_event_adapter": true', '"sparse_event_adapter": false')
        )


def test_migration_requires_persistent_idle_and_throttles(discovery, cfg):
    cfg.migration_enabled = True
    policy = RouterPolicy(cfg, discovery)
    policy.update_metrics(metrics())
    planner = HotReplicaPlanner(cfg, policy)
    decision = policy.decide([1, 2, 3, 4, 5])
    decision.rank, decision.matches = 0, [0, 4]
    policy.idle_since[0] -= cfg.migration_idle_s + 1
    for _ in range(cfg.migration_hot_k - 1):
        assert planner.consider([1, 2, 3, 4, 5], decision) is None
    assert planner.consider([1, 2, 3, 4, 5], decision) == 0
    assert planner.consider([1, 2, 3, 4, 5], decision) is None


def test_recently_busy_destination_not_used(discovery, cfg):
    cfg.migration_enabled = True
    cfg.migration_hot_k = 1
    policy = RouterPolicy(cfg, discovery)
    policy.update_metrics(metrics())
    planner = HotReplicaPlanner(cfg, policy)
    decision = policy.decide([1, 2, 3, 4, 5])
    decision.rank, decision.matches = 0, [0, 4]
    policy.idle_since[0] = time.monotonic()
    assert planner.consider([1, 2, 3, 4, 5], decision) is None
