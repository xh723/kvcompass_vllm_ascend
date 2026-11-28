"""Opt-in native profiler labels outside model/graph execution; no device reads or timing claims."""

import functools
import importlib.abc
import inspect
import json
import os
import sys

PREFIX = "KVCOMPASS_BATCH "
TARGET = "vllm_ascend.worker.model_runner_v1"
_finder = None


def batch_shape(runner, schedule, context):
    """Read v0.30 host arrays only. A one-token prompt tail is still prefill."""
    native = runner.vllm_config
    if native.speculative_config is not None or native.parallel_config.enable_dbo:
        raise ValueError("batch profiling supports no-MTP/no-DBO only")
    batch = runner.input_batch
    n = int(batch.num_reqs)
    rows, prefixes = [], []
    for i, request_id in enumerate(batch.req_ids[:n]):
        count = int(schedule.num_scheduled_tokens[request_id])
        computed = int(batch.num_computed_tokens_cpu[i])
        prompt = int(batch.num_prompt_tokens[i])
        if count <= 0 or computed < 0 or prompt < 0:
            raise ValueError("invalid native host schedule")
        rows.append((count, computed < prompt))
        prefixes.append(computed)
    if len(rows) != n or sum(count for count, _ in rows) != schedule.total_num_scheduled_tokens:
        raise ValueError("runner rows do not match scheduled real tokens")
    prefill = sum(is_prefill for _, is_prefill in rows)
    decode = n - prefill
    if n == 0:
        raise ValueError("empty real batch")
    if any(count != 1 for count, is_prefill in rows if not is_prefill):
        raise ValueError("non-q1 decode outside this profiling contract")
    mode = getattr(context.cudagraph_runtime_mode, "name", str(context.cudagraph_runtime_mode))
    return dict(
        phase="mixed" if prefill and decode else "prefill" if prefill else "decode",
        batch=n,
        prefill_requests=prefill,
        decode_requests=decode,
        prefill_tokens=sum(count for count, is_prefill in rows if is_prefill),
        decode_tokens=decode,
        tokens=int(schedule.total_num_scheduled_tokens),
        padded_tokens=int(context.num_tokens),
        max_query=max(count for count, _ in rows),
        context_min=min(prefixes),
        context_max=max(prefixes),
        graph_dispatch=mode,
        skip_compiled=bool(getattr(context, "skip_compiled", False)),
        # Dispatch is observed; graph capture/replay internals are not inferred.
        graph_replay_verified=False,
        dp_rank=int(native.parallel_config.data_parallel_index),
    )


def install(cls, *, get_context=None, record=None):
    if cls.__dict__.get("_kvcompass_batch_profile", False):
        return
    for name, required in (("execute_model", "scheduler_output"), ("_model_forward", "num_tokens_padded")):
        if required not in inspect.signature(getattr(cls, name)).parameters:
            raise ValueError("unsupported native batch profiling seam: " + name)
    if get_context is None:
        from vllm.forward_context import get_forward_context

        get_context = get_forward_context
    if record is None:
        from torch.profiler import record_function

        record = record_function
    execute, forward, dummy = cls.execute_model, cls._model_forward, cls._dummy_run

    @functools.wraps(execute)
    def executed(runner, scheduler_output, *args, **kwargs):
        previous = getattr(runner, "_kvcompass_profile_schedule", None)
        runner._kvcompass_profile_schedule = scheduler_output
        try:
            return execute(runner, scheduler_output, *args, **kwargs)
        finally:
            runner._kvcompass_profile_schedule = previous

    @functools.wraps(dummy)
    def dummy_run(runner, *args, **kwargs):
        previous = getattr(runner, "_kvcompass_profile_schedule", None)
        runner._kvcompass_profile_schedule = None
        try:
            return dummy(runner, *args, **kwargs)
        finally:
            runner._kvcompass_profile_schedule = previous

    @functools.wraps(forward)
    def labelled(runner, *args, **kwargs):
        schedule = getattr(runner, "_kvcompass_profile_schedule", None)
        if schedule is None:
            return forward(runner, *args, **kwargs)
        try:
            shape = batch_shape(runner, schedule, get_context())
        except Exception as exc:
            # No inferred shapes on an unsupported runtime; inference still runs once.
            shape = dict(phase="unavailable", error=type(exc).__name__ + ": " + str(exc))
        try:
            scope = record(PREFIX + json.dumps(shape, separators=(",", ":")))
            scope.__enter__()
        except Exception:
            runner._kvcompass_profile_errors = getattr(runner, "_kvcompass_profile_errors", 0) + 1
            return forward(runner, *args, **kwargs)
        try:
            result = forward(runner, *args, **kwargs)
        except BaseException:
            exc = sys.exc_info()
            try:
                scope.__exit__(*exc)
            except Exception:
                runner._kvcompass_profile_errors = getattr(runner, "_kvcompass_profile_errors", 0) + 1
            raise
        try:
            scope.__exit__(None, None, None)
        except Exception:
            runner._kvcompass_profile_errors = getattr(runner, "_kvcompass_profile_errors", 0) + 1
        return result

    cls.execute_model, cls._model_forward, cls._dummy_run = executed, labelled, dummy_run
    cls._kvcompass_batch_profile = True


class _Loader(importlib.abc.Loader):
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        create = getattr(self.loader, "create_module", None)
        return create(spec) if create else None

    def exec_module(self, module):
        self.loader.exec_module(module)
        install(module.NPUModelRunner)

    def __getattr__(self, name):
        return getattr(self.loader, name)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        # Delegate to subsequent finders so editable installs and OSCAR's own
        # deferred loader retain their callbacks regardless of registration order.
        following = False
        for finder in tuple(sys.meta_path):
            if finder is self:
                following = True
                continue
            if following and hasattr(finder, "find_spec"):
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    if not hasattr(spec.loader, "exec_module"):
                        raise ValueError("unsupported native runner loader")
                    spec.loader = _Loader(spec.loader)
                    return spec
        return None


def register():
    global _finder
    enabled = os.environ.get("KVCOMPASS_BATCH_PROFILE", "0")
    if enabled not in ("0", "1"):
        raise ValueError("KVCOMPASS_BATCH_PROFILE must be 0/1")
    if enabled == "0" or _finder is not None:
        return
    # Registration never imports torch or initializes a model/device.
    if TARGET in sys.modules:
        install(sys.modules[TARGET].NPUModelRunner)
    _finder = _Finder()
    sys.meta_path.insert(0, _finder)


def summarize(events):
    """Summarize CPU range labels, never misreport their duration as device latency."""
    from collections import Counter

    groups, unavailable = Counter(), Counter()
    for event in events:
        name = event.get("name", "")
        if not name.startswith(PREFIX) or event.get("ph") != "X":
            continue
        shape = json.loads(name[len(PREFIX) :])
        if shape["phase"] == "unavailable":
            unavailable[shape["error"]] += 1
            continue
        # Keep pid/tid: TP ranks and duplicate profiler exports are not independent steps.
        key = (
            event.get("pid"),
            event.get("tid"),
            shape["dp_rank"],
            shape["phase"],
            shape["batch"],
            shape["decode_requests"],
            shape["prefill_requests"],
            shape["tokens"],
            shape["padded_tokens"],
            shape["max_query"],
            shape["graph_dispatch"],
            shape["skip_compiled"],
            shape["context_min"] // 4096,
            shape["context_max"] // 4096,
        )
        groups[key] += 1
    names = (
        "pid",
        "tid",
        "dp_rank",
        "phase",
        "batch",
        "decode_requests",
        "prefill_requests",
        "tokens",
        "padded_tokens",
        "max_query",
        "graph_dispatch",
        "skip_compiled",
        "context_min_4k_bucket",
        "context_max_4k_bucket",
    )
    return dict(
        labelled_forwards=sum(groups.values()),
        unavailable=dict(unavailable),
        groups=[dict(zip(names, key), calls=count) for key, count in groups.items()],
        scope="Native model forward dispatch shapes, excluding dummy/capture calls. "
        "CPU range durations are NOT NPU latency; graph dispatch mode is NOT verified replay. "
        "Compare same rank, batch, phase, context, tokens and graph mode before kernel costs.",
    )
