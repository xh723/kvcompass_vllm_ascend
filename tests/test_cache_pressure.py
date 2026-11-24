"""Group-aware capacity, truthful telemetry and one-call engine lookup observation."""

import ast
import copy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_completion_reservation import script
from test_discovery import metrics

from kvcompass_ascend.cache_lookup_observer import install_cache_lookup_observer
from kvcompass_ascend.cache_pressure import metrics_pair
from kvcompass_ascend.layout import capacity_profile
from kvcompass_ascend.policy import RouterPolicy


def pressure_metrics(usage, preemptions, *, queries=1000, hits=10):
    return "\n".join(
        f'{name}{{engine="{rank}"}} {value}'
        for name, values in (
            ("vllm:kv_cache_usage_perc", usage),
            ("vllm:num_preemptions_total", preemptions),
            ("vllm:prefix_cache_queries_total", [queries] * len(usage)),
            ("vllm:prefix_cache_hits_total", [hits] * len(usage)),
        )
        for rank, value in enumerate(values)
    )


def test_pressure_shares_the_existing_scrape_and_reports_sampled_peaks_and_counter_deltas(cfg, discovery):
    policy = RouterPolicy(cfg, discovery)
    policy.update_metrics(metrics() + "\n" + pressure_metrics([0.2, 0.5], [10, 20]))
    policy.update_metrics(metrics() + "\n" + pressure_metrics([0.99, 0.7], [17, 25], queries=1200, hits=30))
    report = policy.cache_pressure.snapshot()["metrics"]
    assert policy.metrics_fresh()
    assert report["kv_usage"]["peak"] == [0.99, 0.7]
    assert report["preemptions"]["delta"] == [7, 5]
    assert report["prefix_queries"]["delta"] == [200, 200]
    assert report["prefix_hits"]["delta"] == [20, 20]
    policy.update_metrics(metrics())
    assert policy.metrics_fresh() and not policy.cache_pressure.snapshot()["metrics"]["kv_usage"]["available"]


@pytest.mark.parametrize("fault", ["reset", "missing", "missing_before", "duplicate", "bad_usage"])
def test_saved_metrics_do_not_turn_resets_absence_or_invalid_data_into_zero(fault):
    first = pressure_metrics([0.3, 0.4], [10, 20])
    second = pressure_metrics([0.7, 0.8], [11, 25])
    if fault == "reset":
        second = pressure_metrics([0.7, 0.8], [1, 25])
    elif fault == "missing_before":
        first = ""
    elif fault == "missing":
        second = ""
    elif fault == "duplicate":
        second += '\nvllm:kv_cache_usage_perc{engine="0"} 0.6'
    else:
        second = pressure_metrics([70, 0.8], [11, 25])
    report = metrics_pair(first, second, 2)["metrics"]
    if fault == "reset":
        assert report["preemptions"]["delta"] == [None, 5]
        assert report["preemptions"]["counter_resets"] == [1, 0]
    elif fault in ("missing", "missing_before"):
        assert not report["preemptions"]["available"]
        assert report["preemptions"]["delta"] == [None, None]
    else:
        assert not report["kv_usage"]["available"]


def test_group_capacity_matches_executed_upstream_accounting_and_preserves_live_model_config():
    class Spec:
        page_size_bytes = 1024

        def __init__(self, sparse):
            self.sparse = sparse

        def max_memory_usage_bytes(self, cfg):
            return (3 if self.sparse else math.ceil(cfg.model_config.max_model_len / 896)) * 1024

    groups = [SimpleNamespace(kv_cache_spec=Spec(i > 0), host_resident=False) for i in range(4)]
    config = SimpleNamespace(num_blocks=1000, kv_cache_groups=groups)
    model = SimpleNamespace(model_config=SimpleNamespace(max_model_len=262144))
    before = copy.deepcopy(vars(model.model_config))
    report = capacity_profile(config, model)
    path = (
        Path(__file__).resolve().parents[1] / "evidence/upstream_vllm_v0_30_0/vllm/v1/core/kv_cache_utils.py"
    )
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "get_max_concurrency_for_kv_cache_config"
    )
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    scope = {"cdiv": lambda a, b: math.ceil(a / b)}
    exec(compile(module, str(path), "exec"), scope)
    assert report["contexts"][-1]["nominal_concurrency"] == scope[node.name](model, config)
    assert vars(model.model_config) == before
    assert report["contexts"][0]["group_blocks"][1]["required_blocks"] == 3
    # Sparse-state storage is constant in this fixture; layer count is not a reuse cap.
    assert report["contexts"][0]["nominal_concurrency"] > report["contexts"][-1]["nominal_concurrency"]


def test_engine_observer_never_repeats_or_replaces_lookup_and_logs_changed_results():
    rows, calls = [], []
    sentinel = (object(), 35840, 0)
    manager = SimpleNamespace()

    def original(req):
        calls.append(req.request_id)
        return sentinel

    manager.get_computed_blocks = original
    install_cache_lookup_observer(manager, 2, rows.append)
    install_cache_lookup_observer(manager, 2, rows.append)
    req = SimpleNamespace(request_id="r", num_computed_tokens=0, num_prompt_tokens=40960)
    assert manager.get_computed_blocks(req) is sentinel
    assert manager.get_computed_blocks(req) is sentinel
    assert len(calls) == 2 and len(rows) == 1 and rows[0]["cached_tokens"] == 35840
    sentinel = (object(), 0, 35840)
    assert manager.get_computed_blocks(req) is sentinel
    assert len(calls) == 3 and len(rows) == 2 and rows[-1]["shared_prefix_boundary"] == 35840
    assert manager._kvcompass_lookup_observer_errors == 0


def test_engine_observer_preserves_original_exceptions_and_diagnostic_failure_is_not_inference_failure():
    def failure(_):
        raise RuntimeError("native lookup failed")

    manager = SimpleNamespace(get_computed_blocks=failure)
    install_cache_lookup_observer(manager, 0, lambda _: None)
    with pytest.raises(RuntimeError, match="native lookup failed"):
        manager.get_computed_blocks(object())
    sentinel = (object(), 0, 0)
    manager = SimpleNamespace(get_computed_blocks=lambda _: sentinel)
    install_cache_lookup_observer(manager, 0, lambda _: None)
    assert manager.get_computed_blocks(object()) is sentinel
    assert manager._kvcompass_lookup_observer_errors == 1


def test_offline_engine_lookup_correlation_separates_delay_and_group_divergence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    audit = script("audit_cache_pressure")
    import json

    dispatch = dict(
        type="dispatch",
        request_id="r",
        pid=7,
        prompt_tokens=40000,
        dispatch_rank=1,
        monotonic_ns=1000,
        decision={"matches": [0, 35840]},
    )
    first = dict(
        request_id="r",
        rank=1,
        pid=9,
        prompt_tokens=40000,
        monotonic_ns=101000,
        cached_tokens=35840,
        shared_prefix_boundary=0,
    )
    finish = dict(type="finish", request_id="r", pid=7, engine_index=1, monotonic_ns=200001000)
    rows, layouts = [dispatch, finish], {1: {"pid": 9}}
    last = {**first, "monotonic_ns": 100001000, "cached_tokens": 0, "shared_prefix_boundary": 35840}
    text = "\n".join("KVCOMPASS_CACHE_LOOKUP " + json.dumps(r) for r in (first, last))
    result = audit.lookup_assessment(text, rows, layouts=layouts)
    assert result["paired_requests"] == 1 and result["rank_mismatches"] == 0
    assert result["positive_first_lookup_became_zero"] == 1
    assert result["group_divergence_observations"] == 1
    assert result["samples"][0]["api_to_first_lookup_ms"] == pytest.approx(0.1)
    bad = audit.lookup_assessment(
        "KVCOMPASS_CACHE_LOOKUP " + json.dumps({**first, "monotonic_ns": 1}), rows, layouts=layouts
    )
    assert bad["paired_requests"] == 0 and bad["invalid_clock_or_order"] == 1


def test_claim_fulfillment_uses_unique_actual_engine_feedback_instead_of_request_coverage():
    rows = []
    for identity, actual, delay in (("met", 35840, 10), ("lost", 0, 100000)):
        rows.extend(
            [
                dict(
                    type="dispatch",
                    pid=1,
                    request_id=identity,
                    dispatch_rank=1,
                    monotonic_ns=1000,
                    decision={"matches": [0, 35840]},
                ),
                dict(
                    type="first_token",
                    pid=1,
                    request_id=identity,
                    engine_index=1,
                    monotonic_ns=1000 + delay * 1_000_000,
                ),
                dict(type="finish", pid=1, request_id=identity, engine_index=1, actual_cached_tokens=actual),
            ]
        )
    result = script("analyze_router_log").claim_fulfillment(rows)
    assert result["met"]["requests"] == result["shortfall"]["requests"] == 1
    assert result["shortfall"]["dispatch_to_first_token_ms"]["p50"] == 100000
    assert result["met"]["dispatch_to_first_token_ms"]["p50"] == 10
    rows.append(copy.deepcopy(rows[-1]))
    assert script("analyze_router_log").claim_fulfillment(rows)["shortfall"]["requests"] == 0
