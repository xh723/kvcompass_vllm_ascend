"""Exercise audited upstream policies, conservative geometry and real-feedback gates."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_completion_reservation import script
from test_hybrid_retention import configure_retention, runtime, source_class
from test_prefix_learning import temporal_rows

from kvcompass_ascend.prefix_timing import replay_relation


def positive_runtime():
    scheduler, groups = runtime()
    scheduler.cache_config.prefix_cache_retention_interval = 14336
    coordinator = scheduler.kv_cache_manager.coordinator
    coordinator.kv_cache_config.prefix_cache_retention_interval = 14336
    coordinator.block_pool.hash_block_size = 896
    for group in groups:
        group.update(block_size=896, num_prefill_checkpoint_blocks=0)
    return scheduler, groups


def test_explicit_periodic_bridge_restores_positive_resolved_setting_without_config_or_source_edits(
    monkeypatch,
):
    monkeypatch.delenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", raising=False)
    scheduler, groups = positive_runtime()
    coordinator = scheduler.kv_cache_manager.coordinator
    with pytest.raises(ValueError, match="requires prefix_cache_retention_interval=0"):
        configure_retention(scheduler, groups, "semantic")
    assert coordinator.retention_interval is None
    report = configure_retention(scheduler, groups, "resolved")
    assert report["applied"] and report["effective_after"] == 14336
    assert scheduler.cache_config.prefix_cache_retention_interval == 14336
    assert coordinator.kv_cache_config.prefix_cache_retention_interval == 14336
    assert len(report["audit"]) >= 8


@pytest.mark.parametrize("fault", ["alignment", "partial", "hash", "group", "internal", "fine", "method"])
def test_positive_bridge_rejects_unaudited_geometry_before_mutation(monkeypatch, fault):
    monkeypatch.delenv("VLLM_PREFIX_CACHE_RETENTION_INTERVAL", raising=False)
    scheduler, groups = positive_runtime()
    coordinator = scheduler.kv_cache_manager.coordinator
    if fault == "alignment":
        scheduler.cache_config.prefix_cache_retention_interval = 14337
        coordinator.kv_cache_config.prefix_cache_retention_interval = 14337
    elif fault == "partial":
        coordinator.enable_partial_hash_hits = True
    elif fault == "hash":
        coordinator.block_pool.hash_block_size = 128
    elif fault == "group":
        groups[1]["block_size"] = 128
    elif fault == "internal":
        groups[1]["num_prefill_checkpoint_blocks"] = 1
    elif fault == "fine":
        coordinator.single_type_managers[1].fine_grained_prefix_cache = True
    else:
        coordinator.cache_blocks = lambda *args: None
    with pytest.raises(ValueError):
        configure_retention(scheduler, groups, "resolved")
    assert coordinator.retention_interval is None


@pytest.mark.parametrize(
    "length,shared,relation",
    [
        (40321, 40320, "at_replay_endpoint"),
        (40755, 40320, "at_replay_endpoint"),
        (41217, 40320, "before_replay_endpoint"),
        (40320, 40320, "after_replay_endpoint"),
    ],
)
def test_99_percent_overlap_does_not_imply_exact_replay_boundary(length, shared, relation):
    value = replay_relation(shared, length, 896)
    assert value["relation"] == relation
    assert value["shared_minus_replay_tokens"] % 896 == 0


def test_temporal_audit_counts_requests_separately_from_tied_predecessors(cfg):
    rows, text = temporal_rows(cfg)
    before = copy.deepcopy(rows)
    report = script("audit_prefix_opportunity").assess(cfg, rows, text)
    assert report["revision"] == 3 and rows == before
    assert report["coarse_replay_geometry"]["shared_requests"] == dict(
        requests=2, any_exact_replay_endpoint=1, no_exact_replay_endpoint=1
    )
    assert report["samples"][-1]["best_shared_predecessors"][0]["prompt_tokens"] == 5


def layout():
    groups = [
        dict(
            group_idx=i,
            kind="full_attention" if i == 0 else "mamba",
            block_size=896,
            page_size_bytes=917504,
            layers=16,
            dtype="torch.bfloat16" if i == 0 else None,
            state_content_size_bytes=None if i == 0 else 801792,
        )
        for i in range(4)
    ]
    return dict(
        groups=groups,
        capacity={"num_blocks": 846},
        mamba_cache_mode="align",
        enable_prefix_caching=True,
        cache_geometry=dict(
            hit_alignment_tokens=896,
            hash_block_size=896,
            scheduler_block_size=896,
            max_num_batched_tokens=4096,
        ),
    )


def test_interval_plan_uses_actual_aligned_chunk_size_and_rejects_rank_drift():
    layouts = {i: layout() for i in range(2)}
    report = script("plan_periodic_checkpoints").plan(layouts)
    assert report["retention_interval"] == 14336
    layouts[1]["cache_geometry"]["max_num_batched_tokens"] = 8192
    with pytest.raises(ValueError, match="rank geometries differ"):
        script("plan_periodic_checkpoints").plan(layouts)


def test_attention_only_quant_budget_does_not_halve_mamba_state_or_certify_kernel_support():
    report = script("audit_kv_quant_budget").assess({0: layout()})
    row = report["per_rank"]["0"]
    assert row["additional_bytes_same_geometry"] == 5754585088
    assert row["attention8_unchanged_padding_blocks"] == 846
    assert 960 < row["attention8_optimistic_repacked_blocks"] < 980
    assert not row["optimistic_target_reached"] and not report["compatibility_verified"]
    broken = layout()
    broken["groups"][1]["state_content_size_bytes"] = None
    with pytest.raises(ValueError, match="actual Mamba raw sizes"):
        script("audit_kv_quant_budget").assess({0: broken})


def test_actual_block_pool_does_not_publish_unmaterialized_slots_even_when_periodic_mask_allows():
    cls = source_class(
        "block_pool.py",
        "BlockPool",
        {"cache_full_blocks"},
        scope={
            "resolve_block_hashes": lambda values, *args: values,
            "make_block_hash_with_group_id": lambda value, group: (value, group),
        },
    )
    pool = cls()
    pool.hash_block_size, pool.enable_kv_cache_events = 896, False
    inserted = []
    pool._insert_block_hash = lambda key, block, **kw: inserted.append((key, kw["num_tokens"]))
    blocks = [SimpleNamespace(is_null=True, block_hash=None), SimpleNamespace(is_null=False, block_hash=None)]
    pool.cache_full_blocks(
        SimpleNamespace(block_hashes=[1, 2]), blocks, 0, 2, 896, 1, block_mask=[True, True]
    )
    assert inserted == [((2, 1), 1792)]


@pytest.mark.parametrize("tail", [1, 435, 896])
def test_probe_supports_near_endpoint_forks_and_fractional_tails(monkeypatch, tail):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    probe = script("probe_hybrid_checkpoint")

    def tokenize(text):
        return {" Alpha": [7], " Beta": [8], " Gamma": [9]}.get(text, list(range(len(text))))

    prompts, junction = probe.build_family(tokenize, 896, 4096, 32768, 0, "marker", tail)
    assert len(prompts["A"]) == junction + tail
    assert prompts["A"][:junction] == prompts["B"][:junction]
    assert prompts["A"][junction] != prompts["B"][junction]


@pytest.mark.parametrize("fault", [None, "engine", "cold", "output", "protocol"])
def test_first_fork_gate_cannot_pass_on_proxy_claims_or_warm_reference(monkeypatch, fault):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    probe = script("probe_hybrid_checkpoint")

    def row(cached):
        return dict(cached_tokens=cached, engine_cached_tokens=cached, output_sha256="same")

    steps = dict(A=row(0), replay=row(40320), B=row(28672), C=row(28672), cold_B=row(0))
    if fault == "engine":
        steps["B"]["engine_cached_tokens"] = 0
    elif fault == "cold":
        steps["cold_B"]["cached_tokens"] = 896
    elif fault == "output":
        steps["cold_B"]["output_sha256"] = "different"
    family = dict(
        steps=steps, expected_first_fork_min_tokens=28672, junction_tokens=33152, replay_endpoint=40320
    )
    assert probe.first_fork_gate([family], fault != "protocol")["passed"] == (fault is None)
