"""Preserve real inference/dummy paths while adding opt-in CPU profiler ranges."""

import importlib.util
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from kvcompass_ascend.batch_profile import PREFIX, batch_shape, install, summarize

ROOT = Path(__file__).resolve().parents[1]


class Mode(Enum):
    NONE = 0
    FULL = 2


def runner_state(computed=(40000, 32767), prompts=(39000, 32768)):
    return dict(
        vllm_config=NS(speculative_config=None, parallel_config=NS(enable_dbo=False, data_parallel_index=1)),
        input_batch=NS(
            num_reqs=2,
            req_ids=["decode", "tail"],
            num_computed_tokens_cpu=computed,
            num_prompt_tokens=prompts,
        ),
    )


def test_prompt_tail_is_prefill_even_with_q1_and_graph_padding():
    state = NS(**runner_state())
    schedule = NS(num_scheduled_tokens={"decode": 1, "tail": 1}, total_num_scheduled_tokens=2)
    shape = batch_shape(state, schedule, NS(cudagraph_runtime_mode=Mode.NONE, num_tokens=4))
    assert (shape["phase"], shape["prefill_requests"], shape["decode_requests"]) == ("mixed", 1, 1)
    assert shape["prefill_tokens"] == shape["decode_tokens"] == 1
    assert shape["padded_tokens"] == 4 and shape["batch"] == 2
    assert shape["context_min"] == 32767 and shape["context_max"] == 40000
    assert shape["graph_dispatch"] == "NONE" and shape["graph_replay_verified"] is False
    state.input_batch.num_computed_tokens_cpu = (40000, 32768)
    shape = batch_shape(state, schedule, NS(cudagraph_runtime_mode=Mode.FULL, num_tokens=4))
    assert shape["phase"] == "decode" and shape["graph_dispatch"] == "FULL"
    schedule.total_num_scheduled_tokens = 3
    with pytest.raises(ValueError, match="real tokens"):
        batch_shape(state, schedule, NS())


def test_wrappers_execute_once_reset_on_exception_and_exclude_nested_dummy():
    labels, calls = [], []

    @contextmanager
    def record(name):
        labels.append(name)
        yield

    class Runner:
        def __init__(self):
            self.__dict__.update(runner_state())

        def execute_model(self, scheduler_output, *, fail=False):
            # Mimic a native idle-DP/dummy call nested in the real execution scope.
            self._dummy_run()
            result = self._model_forward(4)
            if fail:
                raise RuntimeError("original inference failure")
            return result

        def _model_forward(self, num_tokens_padded):
            calls.append(num_tokens_padded)
            return object_sentinel

        def _dummy_run(self):
            return self._model_forward(128)

    object_sentinel = object()
    install(Runner, get_context=lambda: NS(cudagraph_runtime_mode=Mode.FULL, num_tokens=4), record=record)
    installed = Runner.execute_model
    install(Runner)
    assert Runner.execute_model is installed
    runner = Runner()
    schedule = NS(num_scheduled_tokens={"decode": 1, "tail": 1}, total_num_scheduled_tokens=2)
    assert runner.execute_model(schedule) is object_sentinel
    assert calls == [128, 4] and len(labels) == 1
    assert runner._kvcompass_profile_schedule is None
    with pytest.raises(RuntimeError, match="original inference"):
        runner.execute_model(schedule, fail=True)
    assert calls == [128, 4, 128, 4] and len(labels) == 2
    assert runner._kvcompass_profile_schedule is None
    # Unsupported metadata yields explicit missing evidence while still forwarding once.
    runner.vllm_config.speculative_config = object()
    assert runner.execute_model(schedule) is object_sentinel
    assert json.loads(labels[-1][len(PREFIX) :])["phase"] == "unavailable"
    assert runner._dummy_run() is object_sentinel and len(labels) == 3


def test_profile_summary_retains_worker_and_padded_batch_and_never_counts_device_durations(tmp_path):
    shape = batch_shape(
        NS(**runner_state()),
        NS(num_scheduled_tokens={"decode": 1, "tail": 1}, total_num_scheduled_tokens=2),
        NS(cudagraph_runtime_mode=Mode.NONE, num_tokens=4),
    )
    rows = [dict(name=PREFIX + json.dumps(shape), ph="X", pid=1, tid=2, dur=999999)]
    rows.append(dict(rows[0], pid=3))
    rows.append(dict(rows[0], name=PREFIX + json.dumps(dict(shape, padded_tokens=8))))
    rows.append(dict(rows[0], ph="M"))
    report = summarize(rows)
    assert report["labelled_forwards"] == 3 and len(report["groups"]) == 3
    assert not any("duration" in key or key == "dur" for g in report["groups"] for key in g)
    trace = tmp_path / "trace_view.json"
    trace.write_text(json.dumps(dict(traceEvents=rows)))
    command = [sys.executable, str(ROOT / "scripts/summarize_batch_profile.py"), "--trace", str(trace)]
    assert json.loads(subprocess.check_output(command, text=True))["labelled_forwards"] == 3
    trace.write_text(json.dumps(dict(traceEvents=[])))
    assert subprocess.run(command, capture_output=True).returncode != 0


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_plugin_registration_has_no_torch_model_or_npu_import(enabled):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from kvcompass_ascend.batch_profile import register; "
            "register(); register(); "
            "assert not ({'torch','torch_npu','vllm','vllm_ascend'} & sys.modules.keys())",
        ],
        env=dict(os.environ, KVCOMPASS_BATCH_PROFILE=enabled),
        check=True,
    )


def test_deferred_loader_preserves_native_loader_and_excludes_dummy(monkeypatch):
    from kvcompass_ascend import batch_profile

    class Runner:
        def execute_model(self, scheduler_output):
            return scheduler_output

        def _model_forward(self, num_tokens_padded):
            return num_tokens_padded

        def _dummy_run(self):
            return self._model_forward(128)

    labels = []

    @contextmanager
    def record(name):
        labels.append(name)
        yield

    actual_install = install
    monkeypatch.setattr(
        batch_profile, "install", lambda cls: actual_install(cls, get_context=lambda: NS(), record=record)
    )

    class NativeLoader:
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            module.NPUModelRunner = Runner

    class NativeFinder:
        def find_spec(self, fullname, path=None, target=None):
            return importlib.util.spec_from_loader(fullname, NativeLoader())

    profile = batch_profile._Finder()
    monkeypatch.setattr(sys, "meta_path", [profile, NativeFinder()])
    spec = profile.find_spec(batch_profile.TARGET)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runner = module.NPUModelRunner()
    assert runner._dummy_run() == 128 and not labels
    sentinel = object()
    assert runner.execute_model(sentinel) is sentinel
    assert runner._kvcompass_profile_schedule is None
