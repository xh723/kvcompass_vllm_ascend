import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from test_completion_reservation import script
from test_hybrid_retention import MambaSpec, prepare_admission, runtime, source_class

from kvcompass_ascend.checkpoint_observer import install_checkpoint_observer
from kvcompass_ascend.layout import parse_layouts
from kvcompass_ascend.trace_correlation import correlate_engine_records


def joined():
    dispatch = dict(
        type="dispatch",
        pid=10,
        request_id="r",
        dispatch_rank=2,
        prompt_tokens=40000,
        monotonic_ns=1000,
        decision={"matches": [0, 0, 35840, 0]},
    )
    finish = dict(type="finish", pid=10, request_id="r", engine_index=2, monotonic_ns=10000)
    event = dict(
        request_id="r",
        rank=2,
        pid=20,
        engine_epoch="epoch",
        prompt_tokens=40000,
        monotonic_ns=5000,
        start_monotonic_ns=4000,
        cached_tokens=0,
        shared_prefix_boundary=35840,
        group_lookups=[
            dict(group_ids=[0], manager_class="full", max_length=40000, hit_tokens=35840),
            dict(group_ids=[1, 2, 3], manager_class="mamba", max_length=35840, hit_tokens=0),
        ],
    )
    return [dispatch, finish], event, {2: dict(pid=20, engine_epoch="epoch", engine_started_monotonic_ns=500)}


@pytest.mark.parametrize(
    "fault",
    [
        "orphan",
        "rank",
        "engine_pid",
        "engine_epoch",
        "prompt",
        "late",
        "early",
        "duplicate_dispatch",
        "duplicate_finish",
        "api_pid",
        "missing_finish",
    ],
)
def test_bad_trace_associations_never_enter_group_or_claim_statistics(monkeypatch, fault):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    audit = script("audit_cache_pressure")
    rows, good, layouts = joined()
    bad = {**good, "group_lookups": list(good["group_lookups"])}
    if fault == "orphan":
        bad["request_id"] = "orphan"
    elif fault == "rank":
        bad["rank"] = 0
    elif fault == "engine_pid":
        bad["pid"] = 21
    elif fault == "engine_epoch":
        bad["engine_epoch"] = "old"
    elif fault == "prompt":
        bad["prompt_tokens"] = 39999
    elif fault == "late":
        bad["monotonic_ns"] = 10001
    elif fault == "early":
        bad["start_monotonic_ns"] = 999
    elif fault == "duplicate_dispatch":
        rows.append(dict(rows[0]))
    elif fault == "duplicate_finish":
        rows.append(dict(rows[1]))
    elif fault == "api_pid":
        rows[1]["pid"] = 11
    else:
        rows.pop()
    result = audit.lookup_assessment(
        "KVCOMPASS_CACHE_LOOKUP " + json.dumps(bad),
        rows,
        {0: "full_attention", 1: "mamba", 2: "mamba", 3: "mamba"},
        layouts,
    )
    assert result["raw_observations"] == 1 and result["observations"] == result["paired_requests"] == 0
    assert result["group_divergence_requests"] == 0 and result["group_finder_calls"] == {}
    assert result["claim_first_lookup"]["positive_claim_requests"] == 0
    assert sum(result["excluded_observations"].values()) == 1


def test_old_lookup_duration_is_separated_from_dispatch_to_start_and_legacy_pid_is_explicit():
    rows, event, layouts = joined()
    event.pop("start_monotonic_ns")
    event["lookup_us"] = 1
    event.pop("engine_epoch")
    layouts[2].pop("engine_epoch")
    pairs, _, excluded = correlate_engine_records([event], rows, layouts)
    assert pairs["r"][0]["start_monotonic_ns"] == 4000 and not excluded
    assert not correlate_engine_records([event], rows, None)[0]


def test_multiple_engine_epochs_in_one_backend_log_are_rejected():
    base = dict(rank=0, process_name="EngineCore_DP0", pid=10, groups=[])
    text = "\n".join("KVCOMPASS_LAYOUT " + json.dumps(row) for row in (base, {**base, "pid": 11}))
    with pytest.raises(ValueError, match="multiple EngineCore epochs"):
        parse_layouts(text, 1)


def observer_runtime(emit, limit=20000):
    calls = []
    sentinel = object()

    def cache(request, blocks, first, last, size, group, block_mask=None):
        calls.append("cache")
        for index in range(first, last):
            if not blocks[index].is_null and (block_mask is None or block_mask[index - first]):
                blocks[index].block_hash = b"real-hash"
        return sentinel

    def evict(block):
        calls.append("evict")
        block.block_hash = None
        return sentinel

    def split(request, count, local=0, external=0):
        calls.append("split")
        return count // 896 * 896

    pool = SimpleNamespace(
        cache_full_blocks=cache, _maybe_evict_cached_block=evict, free_blocks=lambda blocks: None
    )

    def allocate(request, *args, **kwargs):
        calls.append("allocate")
        return sentinel

    scheduler = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(block_pool=pool, allocate_slots=allocate),
        _mamba_block_aligned_split=split,
    )
    install_checkpoint_observer(scheduler, 2, "epoch", [{"group_idx": 1, "kind": "mamba"}], emit, limit=limit)
    request = SimpleNamespace(
        request_id="r", num_prompt_tokens=40000, num_computed_tokens=0, shared_prefix_boundary=3584
    )
    return scheduler, pool, request, calls, sentinel


def test_checkpoint_observer_preserves_original_calls_results_masks_and_hash_changes():
    events = []
    scheduler, pool, request, calls, sentinel = observer_runtime(events.append)
    blocks = [SimpleNamespace(block_id=i, is_null=i == 0, block_hash=None) for i in range(4)]
    mask = [True, False, True, True]
    assert scheduler._mamba_block_aligned_split(request, 4096) == 3584
    assert pool.cache_full_blocks(request, blocks, 0, 4, 896, 1, block_mask=mask) is sentinel
    assert pool._maybe_evict_cached_block(blocks[2]) is sentinel
    assert scheduler.kv_cache_manager.allocate_slots(request, 4096) is sentinel
    assert calls == ["split", "cache", "evict", "allocate"]
    assert [e["kind"] for e in events] == ["chunk", "publication", "hash_removed_or_replaced", "allocation"]
    slots = events[1]["slots"]
    assert slots[0]["is_null"] and slots[0]["hash_signature"] is None
    assert not slots[1]["allowed"] and slots[1]["hash_signature"] is None
    assert slots[2]["hash_signature"] == events[2]["hash_signature"]
    assert scheduler._kvcompass_checkpoint_trace["errors"] == 0


def test_trace_emit_failure_and_budget_exhaustion_never_change_the_native_path():
    def broken(event):
        raise RuntimeError("log failure")

    scheduler, _, request, calls, _ = observer_runtime(broken)
    assert scheduler._mamba_block_aligned_split(request, 4096) == 3584
    assert calls == ["split"] and scheduler._kvcompass_checkpoint_trace["errors"] == 1
    events = []
    scheduler, _, request, calls, _ = observer_runtime(events.append, limit=1)
    for _ in range(4):
        assert scheduler._mamba_block_aligned_split(request, 4096) == 3584
    assert len(calls) == 4 and [e["kind"] for e in events] == ["chunk", "trace_limit"]


def test_zero_extra_checkpoint_blocks_still_uses_real_chunk_end_and_junction_stops():
    cls = source_class(
        "sched/scheduler.py",
        "Scheduler",
        {"_mamba_block_aligned_split"},
        scope={
            "get_mamba_prefill_checkpoint_position": lambda n, block, **kw: (n - 1) // block * block,
        },
    )
    scheduler = cls()
    scheduler.cache_config = SimpleNamespace(block_size=896)
    scheduler.hash_block_size, scheduler.max_num_scheduled_tokens = 896, 4096
    scheduler.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0)
    scheduler.mamba_has_prefill_checkpoint_blocks = False
    scheduler.use_eagle_block_drop = scheduler.mamba_partial_cache_hit = (
        scheduler.mamba_fine_grained_prefix_cache
    ) = False
    request = SimpleNamespace(
        num_tokens=40864, num_prompt_tokens=40864, num_computed_tokens=0, shared_prefix_boundary=37632
    )
    stops = []
    while request.num_computed_tokens < request.num_prompt_tokens:
        remaining = min(4096, request.num_prompt_tokens - request.num_computed_tokens)
        count = scheduler._mamba_block_aligned_split(request, remaining)
        assert count > 0
        request.num_computed_tokens += count
        stops.append(request.num_computed_tokens)
    assert 37632 in stops and 40320 in stops and stops[-1] == 40864


def test_functional_probe_builds_exact_shared_tokens_and_reports_failed_learning_honestly(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    probe = script("probe_hybrid_checkpoint")

    def tokenize(text):
        return {" Alpha": [7], " Beta": [8], " Gamma": [9]}.get(text, list(range(len(text))))

    prompts, junction = probe.build_family(tokenize, 896, 4096, 32768, 8, "fresh marker")
    assert junction == 33152 and len(prompts["A"]) == junction + 8 * 896 + 1
    assert prompts["A"][:junction] == prompts["B"][:junction] == prompts["C"][:junction]
    assert len({prompts[name][junction] for name in prompts}) == 3

    def row(cached):
        return dict(failed=False, cached_tokens=cached, usage={"completion_tokens": 512})

    steps = dict(A=row(0), replay=row(40320), B=row(0), C=row(0))
    family = dict(junction_tokens=junction, steps=steps)
    result = probe.assess(list(steps.values()), [family], 512)
    assert result["protocol_valid"] and result["junction_reused_by_C_families"] == 0


def test_checkpoint_audit_links_published_junction_and_later_unpublication_before_C(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    audit = script("audit_cache_pressure")
    rows, lookup, layouts = joined()
    rows[0]["external_request_id"] = "client-B"
    c_dispatch = {**rows[0], "request_id": "c", "external_request_id": "client-C", "monotonic_ns": 11000}
    c_finish = {**rows[1], "request_id": "c", "monotonic_ns": 20000}
    c_lookup = {**lookup, "request_id": "c", "start_monotonic_ns": 14000, "monotonic_ns": 15000}
    publication = {
        **lookup,
        "kind": "publication",
        "group": 1,
        "slots": [dict(end_tokens=35840, is_null=False, allowed=True, hash_signature="sig", block_id=1)],
    }
    removed = dict(
        kind="hash_removed_or_replaced",
        rank=2,
        pid=20,
        engine_epoch="epoch",
        hash_signature="sig",
        monotonic_ns=12000,
    )
    probe = {
        "families": [
            dict(
                family=0,
                junction_tokens=35840,
                steps={"B": {"client_request_id": "client-B"}, "C": {"client_request_id": "client-C"}},
            )
        ]
    }
    text = "\n".join(
        [
            "KVCOMPASS_CHECKPOINT_TRACE " + json.dumps(publication),
            "KVCOMPASS_CHECKPOINT_TRACE " + json.dumps(removed),
            "KVCOMPASS_CACHE_LOOKUP " + json.dumps(c_lookup),
        ]
    )
    result = audit.checkpoint_assessment(text, [*rows, c_dispatch, c_finish], layouts, probe)
    sample = next(r for r in result["samples"] if r["case"] == "B")
    assert (
        sample["groups"]["1"]["published_endpoints"][0]["hash_unpublication_observed_before_C_lookup"] is True
    )
    assert sample["C_first_lookup_observed"]


@pytest.mark.parametrize(
    "after_fill_cached,periodic", [(None, False), (0, False), (33152, False), (None, True)]
)
def test_pinned_probe_runs_streaming_requests_with_real_usage_and_unique_journal_pairing(
    monkeypatch, tmp_path, after_fill_cached, periodic
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    probe = script("probe_hybrid_checkpoint")
    layout_path, journal = tmp_path / "backend.log", tmp_path / "journal.jsonl"
    geometry = dict(hash_block_size=896, hit_alignment_tokens=896, max_num_batched_tokens=4096)
    layout = dict(
        rank=0,
        process_name="EngineCore_DP0",
        pid=2,
        engine_epoch="epoch",
        checkpoint_trace=True,
        enable_prefix_caching=True,
        mamba_cache_mode="align",
        cache_group_trace=True,
        cache_geometry=geometry,
        groups=[dict(block_size=896)],
        checkpoint_retention={"effective_after": 14336 if periodic else 0},
    )
    layouts = [layout, {**layout, "rank": 1, "process_name": "EngineCore_DP1", "engine_epoch": "cold"}]
    layout_path.write_text(
        "\n".join("KVCOMPASS_LAYOUT " + json.dumps(row) for row in layouts[: 2 if periodic else 1]),
        encoding="utf-8",
    )
    generated, log = [], []

    def handle(request):
        payload = json.loads(request.content)
        if request.url.path == "/tokenize":
            tokens = {" Alpha": [7], " Beta": [8], " Gamma": [9]}.get(
                payload["prompt"], list(range(len(payload["prompt"])))
            )
            return httpx.Response(200, json={"tokens": tokens})
        rank = int(request.headers["X-data-parallel-rank"])
        assert rank == (1 if periodic and len(generated) == 4 else 0) and payload["ignore_eos"] is True
        assert payload["max_tokens"] == 512
        cache_sequence = [0, 40320, 28672 if periodic else 0, 33152] + (
            [0] if periodic else [0, after_fill_cached] if after_fill_cached is not None else []
        )
        cached = cache_sequence[len(generated)]
        rid = payload["request_id"]
        generated.append(rid)
        log.extend(
            [
                dict(type="dispatch", pid=1, request_id=rid, external_request_id=rid, dispatch_rank=rank),
                dict(
                    type="finish",
                    pid=1,
                    request_id=rid,
                    external_request_id=rid,
                    engine_index=rank,
                    actual_cached_tokens=cached,
                ),
            ]
        )
        journal.write_text("\n".join(map(json.dumps, log)), encoding="utf-8")
        usage = dict(
            prompt_tokens=len(payload["prompt"]),
            completion_tokens=512,
            prompt_tokens_details={"cached_tokens": cached},
        )
        stream = "data: " + json.dumps({"choices": [{"text": "answer"}]}) + "\n\n"
        stream += "data: " + json.dumps({"choices": [], "usage": usage}) + "\n\ndata: [DONE]\n\n"
        return httpx.Response(200, text=stream)

    original_client = httpx.Client
    monkeypatch.setattr(
        probe.httpx, "Client", lambda **kw: original_client(transport=httpx.MockTransport(handle), **kw)
    )
    monkeypatch.setattr(
        probe,
        "local_status",
        lambda path: dict(
            pid=1,
            updated_at=time.time() + 1,
            pending_tracking=0,
            reservation_count=0,
            counters={"dispatches": len(generated), "finished": len(generated)},
        ),
    )
    args = SimpleNamespace(
        layout_log=str(layout_path),
        workers=2 if periodic else 1,
        require_periodic_first_fork=periodic,
        cold_reference_rank=1 if periodic else None,
        rank=0,
        status_file=str(tmp_path / "status"),
        url="http://test",
        model="qwen3.8",
        timeout=1,
        families=1,
        junction_tokens=32768,
        suffix_blocks=8,
        output_tokens=512,
        output=str(tmp_path / "probe.json"),
        journal=str(journal),
        idle_seconds=0,
        filler_requests=int(after_fill_cached is not None),
    )
    result = {}
    probe.run(args, result)
    assert result["protocol_valid"] and result["mechanism_recovered"]
    assert len(generated) == len(set(generated)) == (5 if periodic else 4 if after_fill_cached is None else 6)
    if periodic:
        assert result["first_fork_gate"]["passed"]
    assert result["residency_preserved"] == (
        None if after_fill_cached is None else after_fill_cached >= 33152
    )
    assert result["families"][0]["output_text_checks"]["A_replay_matches"] is True


@pytest.mark.parametrize("retention, first_fork_hit", [(None, 39424), (0, 0), (14336, 28672)])
def test_real_admission_and_finder_distinguish_replay_from_unknown_and_learned_junctions(
    retention, first_fork_hit
):
    # Symbolic blocks; only ordinary chunk ends are assumed materialized. No eviction or NPU execution.
    scheduler, _ = runtime()
    coordinator = scheduler.kv_cache_manager.coordinator
    coordinator.retention_interval = retention
    request = SimpleNamespace(request_id="A", num_prompt_tokens=40864, shared_prefix_boundary=0)
    coordinator, records = prepare_admission(scheduler, request, count=48)
    chunk_ends = [*range(3584, 40320, 3584), 40320, 40864]
    for end in chunk_ends:
        coordinator.cache_blocks(request, end)
    materialized = {end for end in chunk_ends if end % 896 == 0}
    kept, previous = set(), 0
    for row in (r for r in records if r["kv_cache_group_id"] == 1):
        for index in range(previous, row["num_full_blocks"]):
            if (row["block_mask"] is None or row["block_mask"][index - previous]) and (
                index + 1
            ) * 896 in materialized:
                kept.add(index + 1)
        previous = row["num_full_blocks"]
    pool = SimpleNamespace(
        hash_block_size=896,
        null_block=object(),
        get_cached_block=lambda key, groups: tuple(object() for _ in groups) if key in kept else None,
    )
    finder = source_class(
        "single_type_kv_cache_manager.py",
        "MambaManager",
        {"find_longest_cache_hit"},
        scope={"MambaSpec": MambaSpec, "resolve_block_hashes": lambda hashes, *args, **kw: hashes},
    )
    finder.supports_fine_grained_hash_lookup = False

    def hit(length):
        return finder.find_longest_cache_hit(
            list(range(1, 49)), length, [1, 2, 3], pool, MambaSpec(), False, 896
        )[1]

    assert hit(40863) == 40320
    assert hit(40000) == first_fork_hit
    request = SimpleNamespace(request_id="B", num_prompt_tokens=40864, shared_prefix_boundary=39424)
    coordinator, records = prepare_admission(scheduler, request, count=48)
    coordinator.cache_blocks(request, 39424)
    mask = next(r["block_mask"] for r in records if r["kv_cache_group_id"] == 1)
    assert mask is None or mask[-1]
    kept.add(39424 // 896)
    assert hit(40000) == 39424


def test_preflight_keeps_nested_recurrent_state_dtype_separate_from_weight_quantization(
    monkeypatch, tmp_path
):
    import sys

    preflight = script("preflight")
    model = tmp_path / "model"
    model.mkdir()
    raw = dict(
        model_type="qwen3_5",
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config=dict(
            model_type="qwen3_5_text",
            num_hidden_layers=64,
            dtype="bfloat16",
            mamba_ssm_dtype="float32",
            linear_conv_kernel_dim=4,
            mtp_num_hidden_layers=1,
        ),
        quantization_config={"quant_method": "ascend"},
    )
    (model / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    output = tmp_path / "preflight.json"
    monkeypatch.setattr(preflight.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(sys, "argv", ["preflight.py", "--model", str(model), "--output", str(output)])
    preflight.main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["model"]["dtype"] == "bfloat16" and result["model"]["mamba_ssm_dtype"] == "float32"
    assert result["model"]["linear_conv_kernel_dim"] == 4
    assert result["quantization_config"] == {"quant_method": "ascend"}


def test_checkpoint_audit_uses_after_fill_lookup_as_its_target_instead_of_first_C(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    audit = script("audit_cache_pressure")
    rows, lookup, layouts = joined()
    rows[0]["external_request_id"] = "client-B"
    for identity, client_id, start, end in (
        ("c", "client-C", 11000, 20000),
        ("after", "client-after", 25000, 40000),
    ):
        rows.extend(
            [
                {**rows[0], "request_id": identity, "external_request_id": client_id, "monotonic_ns": start},
                {**rows[1], "request_id": identity, "monotonic_ns": end},
            ]
        )
    publication = {
        **lookup,
        "kind": "publication",
        "group": 1,
        "slots": [dict(end_tokens=35840, is_null=False, allowed=True, hash_signature="sig", block_id=1)],
    }
    removed = dict(
        kind="hash_removed_or_replaced",
        rank=2,
        pid=20,
        engine_epoch="epoch",
        hash_signature="sig",
        monotonic_ns=22000,
    )
    text = "\n".join(
        ["KVCOMPASS_CHECKPOINT_TRACE " + json.dumps(r) for r in (publication, removed)]
        + [
            "KVCOMPASS_CACHE_LOOKUP "
            + json.dumps(
                {**lookup, "request_id": identity, "start_monotonic_ns": start, "monotonic_ns": start + 1000}
            )
            for identity, start in (("c", 14000), ("after", 30000))
        ]
    )
    probe = {
        "families": [
            dict(
                family=0,
                junction_tokens=35840,
                steps={
                    "B": {"client_request_id": "client-B"},
                    "C": {"client_request_id": "client-C"},
                    "after_fill_C": {"client_request_id": "client-after"},
                },
            )
        ]
    }
    before = audit.checkpoint_assessment(text, rows, layouts, probe)
    after = audit.checkpoint_assessment(text, rows, layouts, probe, target_case="after_fill_C")

    def endpoint(result):
        return next(r for r in result["samples"] if r["case"] == "B")["groups"]["1"]["published_endpoints"][0]

    assert endpoint(before)["hash_unpublication_observed_before_target_lookup"] is False
    assert endpoint(after)["hash_unpublication_observed_before_target_lookup"] is True
    assert "hash_unpublication_observed_before_C_lookup" not in endpoint(after)


def test_generated_text_digest_is_independent_of_sse_and_utf8_chunk_boundaries(monkeypatch):
    import hashlib

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    probe = script("probe_cache_locality")
    digest = probe.DigestObserver()
    for text in ("天", "地"):
        frame = ("data: " + json.dumps({"choices": [{"text": text}]}, ensure_ascii=False) + "\n\n").encode()
        for byte in frame:
            digest.feed(bytes([byte]))
    assert digest.output_digest.hexdigest() == hashlib.sha256("天地".encode()).hexdigest()
