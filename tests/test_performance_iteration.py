import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from test_discovery import metrics

from kvcompass_ascend import __version__
from kvcompass_ascend.index import NativeIndex
from kvcompass_ascend.policy import RouterPolicy
from kvcompass_ascend.service import create_app

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_independent_ablation_changes_only_price_or_belief(cfg, discovery):
    policy = RouterPolicy(cfg, discovery)
    policy.update_metrics(metrics())
    policy.waiting = [10, 10.7]  # queue costs 100 and 107 ms
    policy.lookup = lambda tokens: ([0, 5], [0, 1])
    full = policy.decide(list(range(10)))
    assert full.rank == 1 and full.capacity_price == 1
    cfg.policy = "kvcompass_no_price"
    no_price = policy.decide(list(range(10)))
    assert no_price.rank == 0 and no_price.capacity_price == 0
    assert no_price.queue_ms == full.queue_ms and no_price.matches == full.matches
    cfg.policy = "kvcompass"
    policy.belief = [1, 0.1]
    assert policy.decide(list(range(10))).rank == 0
    cfg.policy = "kvcompass_no_belief"
    no_belief = policy.decide(list(range(10)))
    assert no_belief.rank == 1 and no_belief.effective_belief == [1, 1]
    assert policy.belief == [1, 0.1]  # collection continues even when its effect is disabled
    policy.reserve("test", no_belief, 10, 1)
    assert policy.reservations["test"][1] == 6


@pytest.mark.parametrize("mode", ["kvcompass_no_price", "kvcompass_no_belief"])
def test_ablation_respects_stale_metrics_fallback(cfg, discovery, mode):
    cfg.policy = mode
    assert RouterPolicy(cfg, discovery).decide([1, 2]).reason == "stale_metrics_fallback"


@pytest.mark.asyncio
async def test_same_proxy_internal_bypasses_tokenize_lookup_and_rank_pinning(cfg, caplog):
    cfg.policy = "internal"
    body = {"model": cfg.served_model, "prompt": "unchanged text", "stream": True}
    data = b'data: {"choices":[{"text":"yes"}]}\n\ndata: [DONE]\n\n'
    received = []

    def handle(request):
        received.append(request)
        assert request.url.path == "/v1/completions"
        assert "X-data-parallel-rank" not in request.headers
        assert json.loads(request.content) == body
        return httpx.Response(200, content=data)

    caplog.set_level("INFO", logger="kvcompass_ascend.service")
    async with httpx.AsyncClient(base_url=cfg.upstream, transport=httpx.MockTransport(handle)) as backend:
        app = create_app(cfg, start_background=False, http_client=backend)
        app.state.policy.lookup = lambda tokens: pytest.fail("internal must not query the index")
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://router"
            ) as client:
                response = await client.post(
                    "/v1/completions", json=body, headers={"X-data-parallel-rank": "1"}
                )
                assert response.content == data
                assert "X-KVCompass-DP-Rank" not in response.headers
                assert float(response.headers["X-KVCompass-Pre-Dispatch-Ms"]) >= 0
                assert response.headers["X-KVCompass-Version"] == __version__
                status = (await client.get("/status")).json()
                assert status["config_sha256"] == cfg.fingerprint()
        assert not app.state.policy.reservations
    assert len(received) == 1
    row = next(json.loads(r.message) for r in caplog.records if r.message.startswith('{"type": "request"'))
    timing = row["timing_ms"]
    assert row["decision"]["rank"] is None and row["tokenize_path"] == "bypass"
    assert row["ttft_ms"] == pytest.approx(timing["pre_dispatch_ms"] + timing["upstream_first_token_ms"])


def test_profile_distinguishes_inactive_mechanisms_and_legacy_fields():
    report = script("analyze_router_log").analyze(
        [
            {
                "type": "request",
                "decision": {"rank": 0, "capacity_price": 0, "effective_belief": [1, 1]},
                "timing_ms": {"upstream_first_token_ms": None, "tokenize_ms": 0.01},
            },
            {
                "type": "request",
                "decision": {"rank": 1, "capacity_price": 0.5, "effective_belief": [1, 0.8]},
                "timing_ms": {"tokenize_ms": 0.03},
            },
            {"type": "request", "decision": {"rank": None, "capacity_price": 0}},
        ]
    )
    assert report["requests"] == 3
    assert report["capacity_price_nonzero_requests"] == 1
    assert report["effective_belief_below_one_slots"] == 1
    assert report["timing_ms"]["tokenize_ms"]["p50"] == pytest.approx(0.02)
    assert report["timing_ms"]["upstream_first_token_ms"] == {"samples": 0}


def test_arm_build_flags_and_unmodified_vendored_closure():
    build = script("build_ludo")
    assert "-maes" not in build.compile_flags("aarch64")
    assert "-mavx" in build.compile_flags("x86_64")
    with pytest.raises(ValueError):
        build.compile_flags("unsupported")
    result = build.verify_bundle(ROOT / "third_party/kvcompass")
    assert result["verified"] and result["files"] == 18


def test_native_rejected_delta_disables_all_affinity_without_exact_fallback():
    native = NativeIndex.__new__(NativeIndex)
    native.membership = None
    native.healthy, native.error = True, None
    native.workers, native.counters = 2, Counter()
    native.dp = SimpleNamespace(apply_delta=lambda d: False, lookup_packed=lambda k: 5)
    native.cp = SimpleNamespace(
        apply_slot_change=lambda *a: SimpleNamespace(
            delta=SimpleNamespace(kind="update"), triggered_rebuild=False
        )
    )
    with pytest.raises(RuntimeError, match="delta rejected"):
        native.set(42, 0, 1)
    assert not native.healthy
    assert native.lookup(42) == 0  # even previously advertised live keys are no longer trusted
    native.set(43, 1, 1)
    assert native.counters["disabled_writes"] == 1


def test_native_synchronous_rebuild_measures_snapshot_apply():
    native = NativeIndex.__new__(NativeIndex)
    native.membership = None
    native.healthy, native.error = True, None
    native.counters = Counter()
    native.rebuild_total_ms = native.rebuild_max_ms = 0.0
    native.cp = SimpleNamespace(
        begin_rebuild=lambda: None,
        merge_fallback_and_snapshot=lambda cap: SimpleNamespace(kind="snapshot", snapshot=b"fixture"),
    )
    native.dp = SimpleNamespace(apply_delta=lambda d: True)
    native.rebuild(256)
    assert native.snapshot_bytes == 7 and native.counters["rebuilds"] == 1
    assert native.rebuild_max_ms >= 0


def test_warmup_requires_real_cold_usage_and_unique_token_prefixes(cfg, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    module = script("warm_workload")
    prefixes = module.unique_prefixes([{"prompt": [1, 2, 3]}, {"prompt": [1, 2, 4]}], 2)
    assert prefixes == [[1, 2]]
    with pytest.raises(ValueError):
        module.unique_prefixes([{"prompt": "text"}], 2)

    def handle(request):
        return httpx.Response(
            200,
            content=(
                b'data: {"choices":[{"text":"x"}],"usage":{"prompt_tokens_details":{"cached_tokens":1}}}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    with httpx.Client(base_url=cfg.upstream, transport=httpx.MockTransport(handle)) as client:
        result = {"families": [], "passed": False}
        with pytest.raises(RuntimeError, match="not cold"):
            module.warm(cfg, prefixes, client, result, require_cold=True)
        assert not result["passed"] and result["families"][0]["cached_tokens"] == 1


@pytest.mark.asyncio
async def test_benchmark_records_actual_config_trace_and_timing(tmp_path, monkeypatch):
    module = script("benchmark")
    real_client = httpx.AsyncClient

    def handle(request):
        if request.url.path == "/status":
            return httpx.Response(
                200,
                json={
                    "policy": "internal",
                    "index_backend": "exact-reference",
                    "config_sha256": "example",
                    "discovery": {},
                },
            )
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"text":"x"}]}\n\ndata: [DONE]\n\n',
            headers={"X-Request-Id": "example-id", "X-KVCompass-Pre-Dispatch-Ms": "0.12"},
        )

    monkeypatch.setattr(
        module.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(**kwargs, transport=httpx.MockTransport(handle)),
    )
    workload = tmp_path / "trace.jsonl"
    workload.write_text(json.dumps({"model": "qwen3.8", "prompt": [1, 2, 3]}) + "\n")
    output = tmp_path / "bench.jsonl"
    args = argparse.Namespace(
        rate=100,
        concurrency=1,
        workload=str(workload),
        seed=1,
        output=str(output),
        url="http://test",
        timeout=5,
        label="fixture",
        expect_policy="internal",
        expect_index="exact-reference",
    )
    await module.run(args)
    summary = json.loads(output.with_suffix(".summary.json").read_text())
    row = json.loads(output.read_text())
    assert summary["workload_prompt_types"] == {"token_ids": 1}
    assert summary["router_status_before"]["config_sha256"] == "example"
    assert summary["proxy_timing_p50_ms"]["pre_dispatch"] == 0.12
    assert row["request_id"] == "example-id" and row["e2e_ms"] <= row["arrival_e2e_ms"] + 0.1
    args.expect_policy = "kvcompass"
    with pytest.raises(RuntimeError, match="policy does not match"):
        await module.run(args)
