"""Opt-in shadow/active plugin; original selector owns registration and exceptions."""

import ast
import asyncio
import functools
import hashlib
import inspect
import logging
import os
import textwrap
import time

LOG = logging.getLogger(__name__)


def failed_readiness(mode, exc):
    from . import __version__
    from .native_build import save_progress

    save_progress(
        os.environ.get("KVCOMPASS_INPROCESS_STATUS", f"logs/inprocess_{mode}.status.json"),
        dict(
            version=__version__,
            pid=os.getpid(),
            mode=mode,
            updated_at=time.time(),
            effective_active=False,
            readiness=dict(ready=False, disabled_reasons=["runtime_initialization_failed"]),
            last_error=type(exc).__name__ + ": " + str(exc),
        ),
    )


# AST digests from audited, pinned v0.30.0 core_client.py. Comments may differ.
CONTRACT = {
    "get_core_engine_for_request": "97506f181edd5077586c678370bd7579f7236528cf0f281bb8818a45379ac7ac",
    "process_engine_outputs": "30e0db1e8ca8ca8466fe607d00806fdcb019b1f6f141e3bc4d542b76146e9f2a",
    "abort_requests_async": "5520d631921cd982d4112b5cf942b83b87612ce34abfad28f12ea251afd0ed23",
}


def audit_client(cls):
    methods = {}
    for name, expected in CONTRACT.items():
        method = getattr(cls, name)
        if hasattr(method, "__wrapped__"):
            raise RuntimeError(f"installed DP method already wrapped: {name}; retain native dispatch")
        source = inspect.getsource(method)
        node = ast.parse(textwrap.dedent(source)).body[0]
        digest = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
        methods[name] = {"ast_sha256": digest, "source_sha256": hashlib.sha256(source.encode()).hexdigest()}
        if digest != expected:
            raise RuntimeError(f"unsupported installed DP method: {name}; retain native dispatch")
    return {"class": cls.__name__, "source_file": inspect.getfile(cls), "methods": methods}


def observe(runtime, method, *args):
    started = time.perf_counter_ns()
    try:
        return getattr(runtime, method)(*args)
    except Exception as exc:
        runtime.error(method, exc)
        return None
    finally:
        runtime.timings.record(method, (time.perf_counter_ns() - started) / 1000)


def install(cls, factory, *, eager=False):
    """Keep native signatures, registration and exceptions; never retry a selector."""
    if cls.__dict__.get("_kvcompass_shadow_installed", False):
        return False
    audit = audit_client(cls)
    original_select = cls.get_core_engine_for_request
    original_outputs = cls.process_engine_outputs
    original_abort = cls.abort_requests_async
    original_add = cls.add_request_async
    original_shutdown = cls.shutdown
    original_init = cls.__init__

    def runtime(client):
        if not hasattr(client, "_kvcompass_shadow_runtime"):
            try:
                client._kvcompass_shadow_runtime = factory(client, audit)
            except Exception as exc:
                LOG.exception("KVCOMPASS_SHADOW disabled for this client: %s", exc)
                client._kvcompass_shadow_runtime = None
        return client._kvcompass_shadow_runtime

    @functools.wraps(original_init)
    def initialized(client, *args, **kwargs):
        original_init(client, *args, **kwargs)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return  # Synchronous library callers may initialize on first selection.
        runtime(client)

    @functools.wraps(original_select)
    def select(client, request):
        state = runtime(client)
        record = observe(state, "before_select", client, request) if state else None
        override = record.get("override_rank") if record else None
        original_rank = request.data_parallel_rank
        if override is not None and (
            original_rank is not None
            or type(override) is not int
            or not 0 <= override < len(client.core_engines)
        ):
            state.error("override", ValueError("invalid active override; native dispatch retained"))
            override = None
            record.update(override_rank=None, fallback_reason="invalid_override")
        started = time.perf_counter_ns()
        try:
            if override is not None:
                request.data_parallel_rank = override
            chosen = original_select(client, request)  # Exactly once, including exceptions.
        finally:
            if override is not None:
                request.data_parallel_rank = original_rank
        elapsed = (time.perf_counter_ns() - started) / 1000
        if state:
            observe(state, "dispatched", client, request, chosen, record, elapsed)
        return chosen

    @functools.wraps(original_outputs)
    async def outputs(client, batch):
        await original_outputs(client, batch)
        state = getattr(client, "_kvcompass_shadow_runtime", None)
        if state:
            observe(state, "outputs", client, batch)

    @functools.wraps(original_abort)
    async def abort(client, request_ids):
        try:
            return await original_abort(client, request_ids)
        finally:
            state = getattr(client, "_kvcompass_shadow_runtime", None)
            if state:
                observe(state, "abort", request_ids)

    @functools.wraps(original_add)
    async def add(client, request):
        try:
            return await original_add(client, request)
        except BaseException as exc:
            state = getattr(client, "_kvcompass_shadow_runtime", None)
            if state:
                observe(state, "send_failed", request.request_id, exc)
            raise

    @functools.wraps(original_shutdown)
    def shutdown(client, *args, **kwargs):
        state = getattr(client, "_kvcompass_shadow_runtime", None)
        if state:
            observe(state, "close")
        return original_shutdown(client, *args, **kwargs)

    cls.get_core_engine_for_request = select
    cls.process_engine_outputs = staticmethod(outputs)
    cls.abort_requests_async = abort
    cls.add_request_async = add
    cls.shutdown = shutdown
    if eager:
        cls.__init__ = initialized
    cls._kvcompass_shadow_installed = True
    return True


def _validate_state_env(cfg):
    fields = (
        "engine_state_enabled",
        "engine_state_offload",
        "engine_state_dram",
        "engine_state_offload_tiers",
    )
    if cfg.engine_state_offload_tiers:
        fields += ("engine_state_ssd",)
    for field in fields:
        env_name = f"KVCOMPASS_{field.upper()}"
        value = os.environ.get(env_name)
        if value is not None and value != str(int(getattr(cfg, field))):
            raise ValueError(f"{env_name} must match {field} in KVCOMPASS_INPROCESS_CONFIG")


def register():
    mode = os.environ.get("KVCOMPASS_INPROCESS_MODE", "off")
    if mode == "off":
        return
    if mode not in ("shadow", "active"):
        LOG.error("KVCOMPASS disabled: accepts off/shadow/active, received %r", mode)
        return
    passthrough = os.environ.get("KVCOMPASS_ACTIVE_PASSTHROUGH", "0")
    if passthrough not in ("0", "1") or (passthrough == "1" and mode != "active"):
        LOG.error("KVCOMPASS disabled: passthrough accepts 0/1 and requires active mode")
        return
    try:
        from vllm.v1.engine.core_client import DPLBAsyncMPClient

        def factory(client, audit):
            from .config import Config
            from .inprocess import InProcessRuntime

            try:
                cfg = Config.load(os.environ["KVCOMPASS_INPROCESS_CONFIG"])
                _validate_state_env(cfg)
                state = InProcessRuntime(
                    cfg,
                    os.environ.get("KVCOMPASS_INPROCESS_LOG", f"logs/inprocess_{mode}.jsonl"),
                    os.environ.get("KVCOMPASS_INPROCESS_STATUS", f"logs/inprocess_{mode}.status.json"),
                    audit,
                    mode=mode,
                    budget_ms=float(os.environ.get("KVCOMPASS_SELECTION_BUDGET_MS", "10")),
                    max_prompt_tokens=int(os.environ.get("KVCOMPASS_MAX_PROMPT_TOKENS", "262144")),
                    max_query_cuts=int(os.environ.get("KVCOMPASS_MAX_QUERY_CUTS", "512")),
                    disable_file=os.environ.get("KVCOMPASS_ACTIVE_DISABLE_FILE", "logs/active.disable"),
                    passthrough=passthrough == "1",
                    prefix_audit_alignment=int(os.environ.get("KVCOMPASS_PREFIX_AUDIT_ALIGNMENT", "0")),
                    prefix_learning_mode=os.environ.get("KVCOMPASS_PREFIX_LEARNING", "off"),
                    prefix_learning_alignment=int(os.environ.get("KVCOMPASS_PREFIX_LEARNING_ALIGNMENT", "0")),
                    inflight_coalesce=os.environ.get("KVCOMPASS_INFLIGHT_COALESCE", "0") == "1",
                    inflight_coalesce_block=int(os.environ.get("KVCOMPASS_INFLIGHT_COALESCE_BLOCK", "0")),
                    inflight_coalesce_min_blocks=int(
                        os.environ.get("KVCOMPASS_INFLIGHT_COALESCE_MIN_BLOCKS", "4")
                    ),
                    inflight_coalesce_max_skew=int(
                        os.environ.get("KVCOMPASS_INFLIGHT_COALESCE_MAX_SKEW", "2")
                    ),
                    inflight_coalesce_ttl_s=float(
                        os.environ.get("KVCOMPASS_INFLIGHT_COALESCE_TTL_S", "30.0")
                    ),
                    inflight_coalesce_grace_s=float(
                        os.environ.get("KVCOMPASS_INFLIGHT_COALESCE_GRACE_S", "2.0")
                    ),
                    inflight_coalesce_prefill_tolerance=float(
                        os.environ.get("KVCOMPASS_INFLIGHT_COALESCE_PREFILL_TOLERANCE", "1.5")
                    ),
                )
                state.attach_client(client)
                state.start()
                return state
            except Exception as exc:
                failed_readiness(mode, exc)
                raise

        install(DPLBAsyncMPClient, factory, eager=True)
    except Exception as exc:
        try:
            failed_readiness(mode, exc)
        except Exception:
            LOG.exception("Could not write disabled readiness status")
        LOG.exception("KVCOMPASS_SHADOW compatibility check failed; native selector retained")
