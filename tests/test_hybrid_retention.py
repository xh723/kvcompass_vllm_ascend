"""Execute pinned retention masks/free-queue code and audit the optional configuration bridge."""

import ast
import os
import shutil
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import remove, store

from kvcompass_ascend.hybrid_retention import RETENTION_CONTRACT, configure_retention, retention_source_audit

ROOT = Path(__file__).resolve().parents[1]


def functions(filename, class_name, names, scope=None):
    path = ROOT / "evidence/upstream_vllm_v0_30_0/vllm/v1/core" / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    nodes = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    namespace = dict(scope or {})
    exec(compile(module, str(path), "exec"), namespace)
    return {n.name: namespace[n.name] for n in nodes}


class MambaSpec:
    block_size = 896


def runtime():
    base = type(
        "SingleTypeKVCacheManager",
        (),
        functions(
            "single_type_kv_cache_manager.py",
            "SingleTypeKVCacheManager",
            {"cache_blocks", "reachable_block_mask"},
        ),
    )
    mamba = type(
        "MambaManager",
        (base,),
        functions(
            "single_type_kv_cache_manager.py",
            "MambaManager",
            {"cache_blocks", "reachable_block_mask"},
            {"MambaSpec": MambaSpec},
        ),
    )
    pool_type = type(
        "SourcePool", (), functions("block_pool.py", "BlockPool", {"free_blocks", "get_new_blocks"})
    )
    pool = pool_type()
    groups = [
        {"group_idx": 0, "kind": "full_attention"},
        *[{"group_idx": i, "kind": "mamba"} for i in range(1, 4)],
    ]
    managers = [base(), mamba(), mamba(), mamba()]
    for index, manager in enumerate(managers):
        manager.mamba_cache_mode = "align"
        manager.cache_hit_alignment_tokens = 896
        manager.kv_cache_spec = MambaSpec() if index else SimpleNamespace()
    coordinator_type = type(
        "SourceCoordinator",
        (),
        functions("kv_cache_coordinator.py", "KVCacheCoordinator", {"cache_blocks", "get_replay_boundaries"}),
    )
    coordinator = coordinator_type()
    coordinator.retention_interval = None
    coordinator.kv_cache_config = SimpleNamespace(prefix_cache_retention_interval=0)
    coordinator.single_type_managers = managers
    coordinator.eagle_group_ids = set()
    coordinator.scheduler_block_size = 896
    coordinator.block_pool = pool
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=0, enable_prefix_caching=True, mamba_cache_mode="align"
        ),
        vllm_config=SimpleNamespace(kv_transfer_config=None, speculative_config=None),
        kv_cache_manager=SimpleNamespace(coordinator=coordinator),
    )
    return scheduler, groups


def test_bridge_restores_resolved_semantic_policy_after_all_contracts_pass_without_modifying_config(
    monkeypatch,
):
    monkeypatch.delenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", raising=False)
    scheduler, groups = runtime()
    coordinator = scheduler.kv_cache_manager.coordinator
    observed = configure_retention(scheduler, groups)
    assert (
        observed["configuration_gap"] and not observed["applied"] and coordinator.retention_interval is None
    )
    report = configure_retention(scheduler, groups, "semantic")
    assert report["applied"] and report["effective_before"] is None and report["effective_after"] == 0
    assert coordinator.retention_interval == scheduler.cache_config.prefix_cache_retention_interval == 0
    assert coordinator.kv_cache_config.prefix_cache_retention_interval == 0
    assert len(report["audit"]) >= len(RETENTION_CONTRACT)
    second = configure_retention(scheduler, groups, "semantic")
    assert not second["applied"] and second["reason"] == "configuration_already_honored"


@pytest.mark.parametrize(
    "fault", ["config", "resolved", "environment", "speculative", "connector", "group", "alignment", "method"]
)
def test_bridge_refuses_unsupported_conditions_before_mutating_any_retention_state(monkeypatch, fault):
    monkeypatch.delenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", raising=False)
    scheduler, groups = runtime()
    coordinator = scheduler.kv_cache_manager.coordinator
    if fault == "config":
        scheduler.cache_config.prefix_cache_retention_interval = None
    elif fault == "resolved":
        coordinator.kv_cache_config.prefix_cache_retention_interval = None
    elif fault == "environment":
        monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "3584")
    elif fault == "speculative":
        scheduler.vllm_config.speculative_config = object()
    elif fault == "connector":
        scheduler.vllm_config.kv_transfer_config = object()
    elif fault == "group":
        groups[1]["kind"] = "sliding_window"
    elif fault == "alignment":
        coordinator.single_type_managers[1].cache_hit_alignment_tokens = 0
    else:
        coordinator.cache_blocks = lambda *args: None
    with pytest.raises(ValueError):
        configure_retention(scheduler, groups, "semantic")
    assert coordinator.retention_interval is None


def test_actual_semantic_mask_keeps_prompt_replay_and_shared_junction_but_full_attention_stays_dense(
    monkeypatch,
):
    monkeypatch.delenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", raising=False)
    scheduler, groups = runtime()
    coordinator = scheduler.kv_cache_manager.coordinator
    configure_retention(scheduler, groups, "semantic")
    request = SimpleNamespace(request_id="r", num_prompt_tokens=8961, shared_prefix_boundary=4480)
    captured = {}
    pool = coordinator.block_pool
    pool.cache_full_blocks = lambda **kwargs: captured.update(
        {kwargs["kv_cache_group_id"]: kwargs["block_mask"]}
    )
    for index, manager in enumerate(coordinator.single_type_managers):
        manager.block_pool = pool
        manager.kv_cache_group_id = index
        manager.num_cached_block = {}
        manager.req_to_blocks = {"r": [object()] * 10}
        manager.block_size, manager.use_eagle, manager.dcp_world_size = 896, False, 1
        # Execute the real shared admission path, including its shared-prefix junction construction.
        base = next(c for c in type(manager).__mro__ if c.__name__ == "SingleTypeKVCacheManager")
        base.cache_blocks(
            manager,
            request,
            8960,
            coordinator.retention_interval,
            replay_boundaries=coordinator.get_replay_boundaries(request),
        )
    assert captured[0] is None
    for index in (1, 2, 3):
        assert [i for i, keep in enumerate(captured[index]) if keep] == [4, 9]


def test_actual_free_queue_prefers_uncached_intermediates_before_the_semantic_checkpoint():
    class Queue:
        def __init__(self):
            self.items = deque()

        @property
        def num_free_blocks(self):
            return len(self.items)

        def prepend_n(self, values):
            self.items.extendleft(reversed(values))

        def append_n(self, values):
            self.items.extend(values)

        def popleft_n(self, count):
            return [self.items.popleft() for _ in range(count)]

    freed_first = []
    for semantic in (False, True):
        scheduler, _ = runtime()
        pool = scheduler.kv_cache_manager.coordinator.block_pool
        pool.free_block_queue = Queue()
        pool.enable_caching, pool.metrics_collector, pool._reuse_watchers = True, None, {}
        pool.get_num_free_blocks = lambda: pool.free_block_queue.num_free_blocks
        evicted = []
        pool._maybe_evict_cached_block = lambda block: evicted.append(block.block_hash)
        checkpoint = SimpleNamespace(block_hash=100, ref_cnt=1, is_null=False, pool=pool)
        intermediate = SimpleNamespace(
            block_hash=None if semantic else 200, ref_cnt=1, is_null=False, pool=pool
        )
        pool.free_blocks([checkpoint, intermediate])
        allocated = pool.get_new_blocks(1)[0]
        freed_first.append(allocated is checkpoint)
        if semantic:
            assert checkpoint.ref_cnt == 0 and checkpoint in pool.free_block_queue.items
    assert freed_first == [True, False]


def test_patch_uses_resolved_config_even_when_the_old_os_variable_is_not_registered(monkeypatch):
    patch = (ROOT / "patches/ascend_resolved_retention.patch").read_text(encoding="utf-8")
    old = next(
        line[1:].strip() for line in patch.splitlines() if line.startswith("-        self.retention_interval")
    )
    new = next(
        line[1:].strip() for line in patch.splitlines() if line.startswith("+        self.retention_interval")
    )
    monkeypatch.setenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", "0")
    target = SimpleNamespace()
    scope = {
        "self": target,
        "envs_vllm": SimpleNamespace(),
        "kv_cache_config": SimpleNamespace(prefix_cache_retention_interval=0),
    }
    exec(old, scope)
    assert os.environ["VLLM_PREFIX_CACHE_RETENTION_INTERVAL"] == "0" and target.retention_interval is None
    exec(new, scope)
    assert target.retention_interval == 0


def test_event_and_hash_observations_are_kept_separate_and_do_not_claim_physical_churn(discovery):
    discovery.apply(0, store())
    discovery.apply(0, store())  # An existing prefix may be advertised again.
    discovery.apply(0, remove([10, 20]))
    status = discovery.snapshot()
    assert status["counters"]["BlockStored"] == 2 and status["counters"]["BlockRemoved"] == 1
    assert status["event_hash_observations"][0]["0"] == {"stored_hashes": 4, "removed_hashes": 2}


def test_preflight_contract_check_needs_no_vllm_import_and_matches_runtime_canonicalization():
    report = retention_source_audit(ROOT / "evidence/upstream_vllm_v0_30_0/vllm")
    assert report["matches_pinned_contract"]
    assert set(report["methods"]) == set(RETENTION_CONTRACT)


def test_preflight_rejects_changed_source_before_engine_start(tmp_path):
    original = ROOT / "evidence/upstream_vllm_v0_30_0/vllm/v1/core"
    target = tmp_path / "v1/core"
    target.mkdir(parents=True)
    for filename in ("kv_cache_coordinator.py", "single_type_kv_cache_manager.py", "block_pool.py"):
        shutil.copyfile(original / filename, target / filename)
    path = target / "kv_cache_coordinator.py"
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "retention_interval=self.retention_interval,", "retention_interval=None,"
        ),
        encoding="utf-8",
    )
    report = retention_source_audit(tmp_path)
    assert not report["matches_pinned_contract"]
    assert not report["methods"]["coordinator.cache_blocks"]["matches"]
