"""Active passthrough owns no dispatch; matched pools and gain audits reject invalid evidence."""

import copy
import json
import random

import pytest
from test_active import active, dispatch_rows
from test_completion_reservation import script
from test_discovery import metrics
from test_inprocess import batch, request, source_type

from kvcompass_ascend.config import with_native_gain_guard
from kvcompass_ascend.index import new_digest, token_bytes
from kvcompass_ascend.inprocess import InProcessRuntime
from kvcompass_ascend.prefix_opportunity import sketch


@pytest.mark.asyncio
@pytest.mark.parametrize("gain_guard", [False, True])
async def test_passthrough_matches_unwrapped_native_with_active_reservations_and_cleanup(
    cfg, tmp_path, gain_guard
):
    if gain_guard:
        cfg = with_native_gain_guard(cfg)
    client, state = active(cfg, tmp_path, passthrough=True)
    state.policy.queues = lambda: [0.0, 0.0]
    baseline, rng, ranks = source_type()(), random.Random(51), {}
    for i in range(14):
        loads = [[rng.randrange(4), rng.randrange(8), rng.choice([0, 0.7, 0.99])] for _ in range(2)]
        client.lb_engines, baseline.lb_engines = copy.deepcopy(loads), copy.deepcopy(loads)
        req = request(str(i), data_parallel_rank=1 if i == 5 else None)
        original = copy.deepcopy(vars(req))
        expected = baseline.get_core_engine_for_request(copy.deepcopy(req))
        assert client.get_core_engine_for_request(req) == expected and vars(req) == original
        assert client.reqs_in_flight == baseline.reqs_in_flight
        assert client.engine_inflight == baseline.engine_inflight
        assert client.eng_start_index == baseline.eng_start_index
        ranks[str(i)] = client.core_engines.index(expected)
        assert state.phases.entries[str(i)]["rank"] == ranks[str(i)]
    for rid, rank in ranks.items():
        await baseline.process_engine_outputs(baseline, batch(rid, rank, done=False))
        await client.process_engine_outputs(client, batch(rid, rank, done=False))
        assert state.phases.entries[rid]["phase"] == "decode"
        await baseline.process_engine_outputs(baseline, batch(rid, rank))
        await client.process_engine_outputs(client, batch(rid, rank))
        assert client.engine_inflight == baseline.engine_inflight
    state.flush()
    status = state.snapshot()
    # Flushed rows live in the journal; no tokens are stored by the observer.
    rows = [json.loads(line) for line in state.journal.read_text().splitlines()]
    assert any(r.get("candidate_override_rank") is not None for r in dispatch_rows_from(rows))
    assert not any(r.get("override_rank") is not None for r in dispatch_rows_from(rows))
    assert not state.pending and not state.phases.entries and not state.policy.reservations
    assert not client.reqs_in_flight and not any(client.engine_inflight.values())
    assert state.counters["reservation_created"] == state.counters["reservation_released"] == 14
    assert script("audit_execution_path").assess(cfg, rows, status, True)["passed"]
    assert not script("audit_execution_path").assess(
        cfg, rows, {**status, "active_disabled_by_file": True}, True
    )["passed"]
    assert status["observer_timings"]["methods"]["outputs"]["calls"] == 28


def dispatch_rows_from(rows):
    return [row for row in rows if row["type"] == "dispatch"]


@pytest.mark.parametrize("mode,passthrough", [("shadow", True), ("active", "1")])
def test_invalid_passthrough_cannot_silently_activate_overrides(cfg, tmp_path, mode, passthrough):
    with pytest.raises(ValueError, match="passthrough"):
        InProcessRuntime(cfg, tmp_path / "log", tmp_path / "status", {}, mode=mode, passthrough=passthrough)


@pytest.mark.asyncio
async def test_nonterminal_output_avoids_inflight_recopy_but_preserves_token_and_phase_tracking(
    cfg, tmp_path, monkeypatch
):
    client, state = active(cfg, tmp_path)
    client.get_core_engine_for_request(request())
    calls, original = [], state._native_counts

    def record(client):
        calls.append(True)
        original(client)

    monkeypatch.setattr(state, "_native_counts", record)
    await client.process_engine_outputs(client, batch("r", 1, done=False))
    assert not calls and state.pending["r"]["generated_tokens"] == 1
    assert state.phases.entries["r"]["phase"] == "decode"
    await client.process_engine_outputs(client, batch("r", 1))
    assert len(calls) == 1 and not state.pending
    assert not any(state.native_engine_inflight)


def test_preemption_samples_mark_counter_resets_and_do_not_invent_missing_metrics(cfg, tmp_path):
    _, state = active(cfg, tmp_path)
    state.observe_preemptions()
    assert not [r for r in state.rows if r["type"] == "preemption_sample"]
    for value in (0, 2, 2, 1):
        state.policy.update_metrics(
            metrics() + f'\nvllm:num_preemptions_total{{engine="0"}} 0\n'
            f'vllm:num_preemptions_total{{engine="1"}} {value}\n'
        )
        state.observe_preemptions()
    samples = [r for r in state.rows if r["type"] == "preemption_sample"]
    assert [r["counts"] for r in samples] == [[0, 0], [0, 2], [0, 1]]
    assert samples[0]["previous"] is None and samples[-1]["previous"] == [0, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", [None, "bad_net", "negative_gain", "wrong_engine", "missing_finish"])
async def test_execution_audit_recomputes_actual_overrides_and_rejects_inconsistent_evidence(
    cfg, tmp_path, fault
):
    cfg = with_native_gain_guard(cfg)
    client, state = active(cfg, tmp_path)
    state.policy.queues = lambda: [0.0, 0.0]
    client.get_core_engine_for_request(request())
    await client.process_engine_outputs(client, batch("r", 1))
    rows, status = copy.deepcopy(list(state.rows)), state.snapshot()
    dispatch = next(r for r in rows if r["type"] == "dispatch")
    if fault == "bad_net":
        dispatch["admission"]["estimated_net_saving_ms"] = 100
    if fault == "negative_gain":
        dispatch["decision"]["queue_ms"] = [0, 1000]
    if fault == "wrong_engine":
        next(r for r in rows if r["type"] == "finish")["engine_index"] = 0
    if fault == "missing_finish":
        rows = [r for r in rows if r["type"] != "finish"]
    report = script("audit_execution_path").assess(cfg, rows, status)
    assert report["passed"] == (fault is None)
    assert report["preemption_timeline_available"] is False
    if fault is None:
        assert report["gain_contract"][0]["recomputed"]["estimated_net_saving_ms"] == 4
        assert not script("audit_execution_path").assess(cfg, rows, status, True)["passed"]


def pool_layout(blocks, epoch):
    return dict(
        engine_epoch=epoch,
        capacity={"num_blocks": blocks},
        groups=[{"kind": "full_attention", "block_size": 896, "page_size_bytes": 917504}],
        cache_geometry={"hash_block_size": 896},
        mamba_cache_mode="align",
        enable_prefix_caching=True,
        checkpoint_retention={"effective_after": 0},
        cache_replacement={"policy": "native"},
        cache_lookup_trace=True,
        cache_group_trace=False,
        checkpoint_trace=False,
    )


@pytest.mark.parametrize("fault", [None, "blocks", "layout", "trace", "epoch"])
def test_pool_control_requires_real_cap_and_same_geometry_without_claiming_bf16_equivalence(fault):
    reference = {r: pool_layout(1238, "ref" + str(r)) for r in range(2)}
    candidate = {r: pool_layout(846, "new" + str(r)) for r in range(2)}
    if fault == "blocks":
        candidate[1]["capacity"]["num_blocks"] = 1238
    if fault == "layout":
        candidate[1]["groups"][0]["block_size"] = 640
    if fault == "trace":
        candidate[1]["cache_lookup_trace"] = False
    if fault == "epoch":
        candidate[1]["engine_epoch"] = "ref1"
    report = script("audit_pool_control").assess(reference, candidate, 846)
    assert report["passed"] == (fault is None)
    assert "does not emulate BF16 compute" in report["scope"]


def test_prefix_signatures_use_real_tokens_namespace_and_exclude_final_logits_position():
    tokens = [1, 2, 3, 4]
    value = sketch(tokens, "namespace", 2)
    digest = new_digest("namespace")
    digest.update(token_bytes(tokens[:2]))
    assert value["prefixes"] == [[2, digest.hexdigest()]]
    assert sketch(tokens, "another", 2)["prefixes"] != value["prefixes"]
    assert sketch(tokens * 3, "namespace", 2, limit=1)["available"] is False
    assert "tokens" not in value


def test_prefix_audit_distinguishes_unfinished_overlap_from_previously_completed_requests(cfg):
    rows = [dict(type="start", pid=1, config_sha256=cfg.fingerprint(), prefix_audit_alignment=2)]
    for rid, ns, finish_ns, rank, tokens in (
        ("a", 1, 10, 0, [1, 2, 3, 4, 5]),
        ("b", 2, 20, 1, [1, 2, 3, 9, 5]),
        ("c", 11, 21, 1, [1, 2, 3, 9, 7]),
        ("d", 22, 30, 0, [1, 2, 3, 9, 8]),
    ):
        rows += [
            dict(
                type="dispatch",
                pid=1,
                request_id=rid,
                monotonic_ns=ns,
                prompt_tokens=5,
                prefix_sketch=sketch(tokens, cfg.namespace, 2),
                dispatch_rank=rank,
            ),
            dict(type="finish", pid=1, request_id=rid, monotonic_ns=finish_ns, engine_index=rank),
        ]
    report = script("audit_prefix_opportunity").assess(cfg, rows)
    assert [r["shared_with_prior_arrivals_aligned_tokens"] for r in report["samples"]] == [0, 2, 4, 4]
    assert [r["shared_with_prior_completions_per_rank"] for r in report["samples"]] == [
        [0, 0],
        [0, 0],
        [2, 0],
        [2, 4],
    ]
    assert report["no_eviction_aligned_shared_token_fraction"] == 0.5
    rows[-2]["prefix_sketch"] = {"available": False, "reason": "prefix_budget"}
    partial = script("audit_prefix_opportunity").assess(cfg, rows)
    assert partial["observed"] == 3 and partial["unavailable"] == 1


def test_prefix_audit_is_opt_in_and_cannot_change_active_benefit_arm(cfg, tmp_path):
    with pytest.raises(ValueError, match="prefix audit"):
        active(cfg, tmp_path, prefix_audit_alignment=896)
    client, state = active(cfg, tmp_path, passthrough=True, prefix_audit_alignment=2)
    client.get_core_engine_for_request(request())
    assert dispatch_rows(state)[0]["prefix_sketch"]["available"]
    assert dispatch_rows(state)[0]["override_rank"] is None


@pytest.mark.asyncio
async def test_preemption_intervals_bound_changes_and_do_not_attribute_them_to_one_override(cfg, tmp_path):
    client, state = active(cfg, tmp_path)
    client.get_core_engine_for_request(request())
    await client.process_engine_outputs(client, batch("r", 1))
    rows = list(state.rows)
    ns, pid = dispatch_rows(state)[0]["monotonic_ns"], state.snapshot()["pid"]
    for offset, counts in ((-10, [0, 0]), (-5, [0, 2]), (5, [0, 4]), (10, [0, 1])):
        rows.append(dict(type="preemption_sample", pid=pid, monotonic_ns=ns + offset, counts=counts))
    rows.sort(key=lambda r: r["monotonic_ns"])
    intervals = script("audit_execution_path").assess(cfg, rows, state.snapshot())["preemption_intervals"]
    assert [r["delta"] for r in intervals] == [2, 2, None]
    assert [r["overrides_inside_interval"] for r in intervals] == [0, 1, 0]
    assert intervals[-1]["counter_reset"] is True
