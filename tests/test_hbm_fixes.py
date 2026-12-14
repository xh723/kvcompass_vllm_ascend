"""Regression for audit findings, not tests that declare a reproduced defect a pass."""

import asyncio
import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import asdict
from types import SimpleNamespace as NS

import msgpack
import pytest
from conftest import remove, store

from kvcompass_ascend.batch_profile import install
from kvcompass_ascend.config import Config
from kvcompass_ascend.events import END_SEQ, Discovery, EventSubscriber
from kvcompass_ascend.index import ExactIndex
from kvcompass_ascend.policy import RouterPolicy


@pytest.mark.parametrize(
    "field",
    [
        "lambda_max",
        "tau_ms",
        "gamma_ms_per_token",
        "migration_window_s",
        "engine_state_timeout_s",
        "running_ms_per_request",
    ],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), True, "1"])
def test_invalid_cost_or_time_rejected_before_runtime(cfg, field, value):
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        cfg.validate()


@pytest.mark.parametrize(
    "field,value",
    [
        ("cuts", [2.5, 4]),
        ("cuts", [True, 4]),
        ("workers", 2.0),
        ("index_capacity", 10.5),
        ("engine_state_base_port", 65535),
    ],
)
def test_invalid_integer_geometry_rejected(cfg, field, value):
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        cfg.validate()


def test_nonstandard_json_numbers_rejected_even_in_unused_fields(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text('{"lambda_max":NaN}')
    with pytest.raises(ValueError, match="non-finite JSON"):
        Config.load(path)


def test_original_configuration_canonical_fingerprint_is_preserved(cfg):
    cfg.engine_state_enabled = True
    original = asdict(cfg)
    for key in (
        "engine_state_enabled",
        "engine_state_offload",
        "engine_state_host",
        "engine_state_base_port",
        "engine_state_period_s",
        "engine_state_timeout_s",
        "engine_contract",
        "native_filter_bits",
        "hbm_load_mode",
        "hbm_load_model",
        "cpu_scope",
        "ssd_enabled",
        "ssd_scope",
        "gamma_ssd_ms_per_token",
        "ssd_fixed_overhead_ms",
        "prefill_reservation_release",
        "affinity_native_pressure_guard",
        "affinity_native_gain_guard",
        "affinity_kv_pressure_threshold",
        "affinity_min_net_saving_ms",
        "affinity_ttft_priority",
        "affinity_balance_equal_cache",
        "affinity_legacy_equal_cache",
        "affinity_conditional_reload",
        "affinity_throughput_mode",
        "affinity_hbm_stickiness_ratio",
        "affinity_hbm_capacity_guard",
        "affinity_hbm_capacity_headroom",
        "affinity_soft_prefix_home",
        "affinity_soft_prefix_home_max_skew",
        "affinity_auto_adapt",
    ):
        original.pop(key)
    assert cfg.to_dict() == original
    assert cfg.fingerprint() == hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize("previously_fresh", [False, True])
async def test_historical_replay_cannot_renew_a_recovering_view_before_end(cfg, previously_fresh):
    discovery = Discovery(cfg, ExactIndex(2))
    if previously_fresh:
        discovery.heartbeat(0)
    paused, resume = asyncio.Event(), asyncio.Event()

    class Socket:
        count = 0

        async def send_multipart(self, frames):
            pass

        async def recv_multipart(self):
            self.count += 1
            if self.count == 1:
                payload = msgpack.packb([1.0, [store(), store(group=1)], 0], use_bin_type=True)
                return [b"", cfg.topic.encode(), (0).to_bytes(8, "big"), payload]
            if self.count == 2:
                paused.set()
                await resume.wait()
                payload = msgpack.packb(
                    [2.0, [remove([10, 20]), remove([10, 20], group=1)], 0], use_bin_type=True
                )
                return [b"", cfg.topic.encode(), (1).to_bytes(8, "big"), payload]
            return [b"", b"", END_SEQ, b""]

        def setsockopt(self, *args):
            pass

        def connect(self, *args):
            pass

        def close(self):
            pass

    sub = object.__new__(EventSubscriber)
    sub.cfg, sub.discovery, sub.rank = cfg, discovery, 0
    sub.sequence, sub.last_timestamp = -1, 0.0
    sub.context = NS(socket=lambda *args: Socket())
    task = asyncio.create_task(sub.replay())
    await paused.wait()
    assert not discovery.fresh(0)
    assert RouterPolicy(cfg, discovery).lookup([1, 2, 3, 4, 5])[0] == [0, 0]
    resume.set()
    await task
    assert discovery.fresh(0) and not discovery.ranks[0].published


@pytest.mark.parametrize("fault", ["construct", "enter", "exit", "native"])
def test_profiler_faults_never_skip_or_repeat_native_forward(fault):
    calls = []

    class Runner:
        def __init__(self):
            self.vllm_config = NS(
                speculative_config=None, parallel_config=NS(enable_dbo=False, data_parallel_index=0)
            )
            self.input_batch = NS(
                num_reqs=1, req_ids=["r"], num_computed_tokens_cpu=[0], num_prompt_tokens=[2]
            )

        def execute_model(self, scheduler_output):
            return self._model_forward(1)

        def _model_forward(self, num_tokens_padded):
            calls.append(1)
            if fault == "native":
                raise ArithmeticError("original")
            return "native-result"

        def _dummy_run(self):
            return self._model_forward(1)

    @contextmanager
    def scope():
        if fault == "enter":
            raise RuntimeError("enter")
        try:
            yield
        finally:
            if fault in ("exit", "native"):
                raise RuntimeError("exit")

    def record(name):
        if fault == "construct":
            raise RuntimeError("construct")
        return scope()

    install(
        Runner, get_context=lambda: NS(cudagraph_runtime_mode=NS(name="NONE"), num_tokens=1), record=record
    )
    runner = Runner()
    output = NS(num_scheduled_tokens={"r": 1}, total_num_scheduled_tokens=1)
    if fault == "native":
        with pytest.raises(ArithmeticError, match="original"):
            runner.execute_model(output)
    else:
        assert runner.execute_model(output) == "native-result"
    assert calls == [1] and runner._kvcompass_profile_schedule is None


def test_score_defensively_rejects_corrupted_nonfinite_state(cfg, discovery):
    policy = RouterPolicy(cfg, discovery)
    policy.reservations["bad"] = (0, math.inf)
    with pytest.raises(ValueError, match="non-finite"):
        policy.decide([1, 2, 3])
