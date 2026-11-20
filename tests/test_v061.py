"""Digest compatibility, independent hot/cold experiments and opportunity attribution."""

import hashlib
import json
import random
import struct
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from kvcompass_ascend.index import KEY_MASK, prefix_keys


@pytest.mark.parametrize("length", [4, 8192, 131072])
@pytest.mark.parametrize("namespace", ["model:tp2", "模型:权重版本:tp2"])
def test_rendered_identity_matches_independent_full_prefix_digest(length, namespace):
    rng = random.Random(91)
    tokens = [rng.randrange(2**32) for _ in range(length)]
    tokens[:2] = [0, 2**32 - 1]
    cuts = sorted({1, length // 2, length - 1, length, length + 1})
    expected = {}
    for cut in cuts[:-1]:
        digest = hashlib.sha256(namespace.encode() + b"\x00" + struct.pack(f"<{cut}I", *tokens[:cut]))
        expected[cut] = int.from_bytes(digest.digest()[:8], "little") & KEY_MASK
    assert prefix_keys(tokens, cuts, namespace) == expected
    assert prefix_keys(tokens, cuts, namespace, trusted_token_ids=True) == expected
    assert prefix_keys(tokens, [], namespace, trusted_token_ids=True) == {}


@pytest.mark.parametrize("invalid", [-1, 2**32, 1.5])
def test_fast_identity_retains_c_uint32_range_and_type_checks(invalid):
    with pytest.raises((struct.error, OverflowError, TypeError)):
        prefix_keys([invalid], [1], "model", trusted_token_ids=True)
    with pytest.raises(ValueError):
        prefix_keys([invalid], [1], "model")


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.mark.parametrize("defect", [None, "warm_cold_rank", "missing_done", "http_error", "no_hot_reuse"])
def test_locality_probe_never_reuses_cold_document_and_preserves_failures(
    tmp_path, monkeypatch, scripts, defect
):
    import probe_cache_locality as probe

    args = SimpleNamespace(
        seed=101,
        pairs=4,
        workers=4,
        hot_rank=2,
        cold_rank=0,
        prefix_tokens=1024,
        output_tokens=8,
        min_hot_fraction=0.5,
        max_cold_cached=0,
        url="http://127.0.0.1:2411",
        timeout=10,
        document=None,
        model="test",
        status_file=None,
        journal=None,
        output=str(tmp_path / "probe.json"),
    )
    seen, calls, query_hashes = set(), Counter(), []

    def handle(request):
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": list(body["prompt"].encode())})
        assert "cache_salt" not in body
        tokens = body["prompt"]
        rank = int(request.headers["X-data-parallel-rank"])
        key = tuple(tokens[: args.prefix_tokens])
        cached = 768 if (rank, key) in seen else 0
        seen.add((rank, key))
        if len(tokens) > args.prefix_tokens:
            query_hashes.append((rank, key, tuple(tokens)))
            calls[rank, key] += 1
            if rank == args.cold_rank:
                if defect == "warm_cold_rank":
                    cached = 768
                if defect == "http_error":
                    raise httpx.ReadError("retained failure")
            elif defect == "no_hot_reuse":
                cached = 0
        data = {
            "choices": [{"text": "answer"}],
            "usage": {
                "prompt_tokens": len(tokens),
                "completion_tokens": 1,
                "prompt_tokens_details": {"cached_tokens": cached},
            },
        }
        stream = "data: " + json.dumps(data) + "\n\n"
        if defect != "missing_done":
            stream += "data: [DONE]\n\n"
        return httpx.Response(200, content=stream.encode())

    client_type = httpx.Client
    monkeypatch.setattr(
        probe.httpx, "Client", lambda **kwargs: client_type(transport=httpx.MockTransport(handle), **kwargs)
    )
    result = {"passed": False}
    if defect == "missing_done":
        with pytest.raises(RuntimeError, match="sentinel"):
            probe.run(args, result)
        assert result["records"][0]["failed"]
        return
    probe.run(args, result)
    assert result["passed"] == (defect is None)
    assert len(result["pairs"]) == 4
    assert len(result["records"]) == args.workers + 3 * args.pairs
    assert len({p["prefix_sha256"] for p in result["pairs"]}) == args.pairs
    assert Counter(p["order"][0] for p in result["pairs"]) == {"hot": 2, "cold": 2}
    assert all(count == 1 for count in calls.values())
    for key in {item[1] for item in query_hashes}:
        # Within-pair prompts are identical; questions vary across fresh documents.
        assert len({item[2] for item in query_hashes if item[1] == key}) == 1
    if defect:
        assert result["assessment"]["invalid_pair_ids"] == list(range(args.pairs))


def test_locality_analyzer_distinguishes_asymmetry_and_excludes_native_fallback(scripts):
    import analyze_router_log as analyzer

    rows = []
    for i, matches in enumerate(([0, 0, 0, 0], [0, 0, 7680, 0], [7680] * 4, [3840, 7680, 3840, 3840])):
        rows.append({"decision": {"matches": matches, "queue_ms": [0, 1, 2, 3]}})
    rows += [
        {"decision": {"matches": [0, 0, 7680, 0]}, "fallback_reason": "time_budget"},
        {"decision": None, "bypass": "explicit_rank"},
    ]
    result = analyzer.locality_profile(rows)
    assert result["requests"] == 4
    assert set(result["categories"]) == {
        "all_cold",
        "partial_hot_some_cold",
        "all_positive_equal",
        "all_positive_unequal",
    }
    assert result["partial_hot_some_cold_fraction"] == 0.25
    assert result["unequal_visible_reuse_fraction"] == 0.5
    assert result["chronological_quarters"][1]["categories"] == {"partial_hot_some_cold": 1}
    assert result["queue_estimate_ms_per_rank"]["3"]["p50"] == 3
