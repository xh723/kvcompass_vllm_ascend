"""Single-process OpenAI proxy with DP pinning, event ingestion and streaming cleanup."""

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from . import __version__
from .events import Discovery, EventSubscriber
from .index import make_index
from .policy import HotReplicaPlanner, RouterPolicy

LOG = logging.getLogger(__name__)
TOKENIZE_FIELDS = {
    "model",
    "prompt",
    "messages",
    "add_special_tokens",
    "add_generation_prompt",
    "continue_final_message",
    "chat_template",
    "chat_template_kwargs",
}


def affinity_supported(body: dict, model: str) -> bool:
    if body.get("model") != model or any(
        body.get(k) is not None
        for k in (
            "cache_salt",
            "prompt_embeds",
            "tools",
            "tool_choice",
            "documents",
            "truncate_prompt_tokens",
            "mm_processor_kwargs",
            "media_io_kwargs",
            "chat_template_content_format",
            "tokenization_kwargs",
        )
    ):
        return False
    if "messages" in body:
        messages = body["messages"]
        return (
            isinstance(messages, list)
            and bool(messages)
            and all(
                isinstance(m, dict)
                and isinstance(m.get("content"), str)
                and m.get("role") in ("system", "user", "assistant")
                and set(m) <= {"role", "content", "name"}
                for m in messages
            )
        )
    prompt = body.get("prompt")
    return isinstance(prompt, str) or (
        isinstance(prompt, list) and bool(prompt) and all(type(t) is int for t in prompt)
    )


class ResponseObserver:
    """Read usage and first generated text while forwarding the original SSE bytes."""

    def __init__(self):
        self.buffer = b""
        self.cached: int | None = None
        self.usage: dict | None = None
        self.first_token_at: float | None = None
        self.error = False

    def object(self, obj: dict) -> None:
        if not isinstance(obj, dict):
            return
        self.error = self.error or bool(obj.get("error"))
        usage = obj.get("usage")
        if isinstance(usage, dict):
            self.usage = usage
            details = usage.get("prompt_tokens_details") or {}
            cached = details.get("cached_tokens")
            if type(cached) is int and cached >= 0:
                self.cached = cached
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or choice.get("message") or {}
            text = (
                choice.get("text")
                or delta.get("content")
                or delta.get("reasoning")
                or delta.get("reasoning_content")
            )
            if text and self.first_token_at is None:
                self.first_token_at = time.perf_counter()

    def feed(self, data: bytes) -> None:
        self.buffer += data
        if len(self.buffer) > 4 * 1024 * 1024:
            self.buffer = b""
            return
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            if line.startswith(b"data:"):
                try:
                    obj = json.loads(line[5:].strip())
                    if isinstance(obj, dict):
                        self.object(obj)
                except (ValueError, UnicodeDecodeError):
                    pass  # Includes [DONE]; original bytes still go to the caller.


def create_app(cfg, *, start_background: bool = True, http_client=None) -> FastAPI:
    if cfg.prefill_reservation_release == "completion":
        raise ValueError("completion reservation requires in-process active mode, not the proxy")
    if cfg.affinity_admission_enabled:
        raise ValueError("affinity admission requires the in-process active path")
    if cfg.load_model != "legacy":
        raise ValueError("calibrated phase model requires the in-process active path")
    if cfg.hbm_load_mode != "off":
        raise ValueError("engine-progress costs require API-local phase and request identities")
    cfg.validate()
    discovery = Discovery(cfg, make_index(cfg), require_layout=cfg.engine_state_enabled)
    policy = RouterPolicy(cfg, discovery)
    planner = HotReplicaPlanner(cfg, policy)
    config_sha256 = cfg.fingerprint()
    tasks: set[asyncio.Task] = set()

    async def scrape_loop(client):
        while True:
            try:
                response = await client.get("/metrics", timeout=2)
                response.raise_for_status()
                policy.update_metrics(response.text)
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                policy.metrics_error = type(exc).__name__ + ": " + str(exc)
            discovery.expire()
            await asyncio.sleep(cfg.metrics_period_s)

    @asynccontextmanager
    async def lifespan(app):
        client = http_client or httpx.AsyncClient(
            base_url=cfg.upstream.rstrip("/"),
            timeout=cfg.request_timeout_s,
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=32),
            trust_env=False,
        )
        app.state.client = client
        if start_background:
            tasks.add(asyncio.create_task(scrape_loop(client)))
            for rank in range(cfg.workers):
                if cfg.engine_state_enabled:
                    from .engine_subscriber import EngineStateSubscriber

                    subscriber = EngineStateSubscriber(
                        cfg, discovery, rank, on_progress=policy.update_engine_progress
                    )
                else:
                    subscriber = EventSubscriber(cfg, discovery, rank)
                tasks.add(asyncio.create_task(subscriber.run()))
        try:
            yield
        finally:
            for task in list(tasks):
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if http_client is None:
                await client.aclose()

    app = FastAPI(title="KVCompass Ascend", lifespan=lifespan)
    app.state.discovery, app.state.policy = discovery, policy

    @app.get("/health")
    async def health():
        return {"status": "running", "upstream_verified": policy.metrics_fresh()}

    @app.get("/status")
    async def status():
        return {
            "version": __version__,
            "config_sha256": config_sha256,
            "cost_model": {
                k: getattr(cfg, k)
                for k in (
                    "beta_ms_per_token",
                    "queue_ms_per_request",
                    "running_ms_per_request",
                    "tau_ms",
                    "lambda_max",
                    "belief_alpha",
                )
            },
            "index_backend": discovery.index.name,
            "index_stats": discovery.index.stats(),
            "affinity_enabled": cfg.affinity_enabled,
            "group_modes": cfg.group_modes,
            "policy": cfg.policy,
            "metrics_fresh": policy.metrics_fresh(),
            "metrics_error": policy.metrics_error,
            "belief": policy.belief,
            "queue_ms": policy.queues(),
            "inflight": len(policy.reservations),
            "discovery": discovery.snapshot(),
        }

    @app.get("/v1/models")
    async def models(request: Request):
        headers = (
            {"authorization": request.headers["authorization"]} if "authorization" in request.headers else {}
        )
        try:
            response = await app.state.client.get("/v1/models", headers=headers)
            return Response(response.content, status_code=response.status_code, media_type="application/json")
        except httpx.HTTPError as exc:
            raise HTTPException(502, "upstream unavailable") from exc

    @app.post("/debug/lookup")
    async def debug_lookup(request: Request):
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(400, "request must contain valid JSON") from exc
        tokens = body.get("prompt") if isinstance(body, dict) else None
        if (
            not isinstance(tokens, list)
            or not tokens
            or any(type(t) is not int or not 0 <= t < 2**32 for t in tokens)
        ):
            raise HTTPException(400, "prompt must be a nonempty list of uint32 token IDs")
        matches, tiers = policy.lookup(tokens)
        return {
            "affinity_enabled": cfg.affinity_enabled,
            "cut_mode": cfg.cut_mode,
            "matched_tokens": matches,
            "tiers": tiers,
            "fresh": [discovery.fresh(r) for r in range(cfg.workers)],
            "metrics_fresh": policy.metrics_fresh(),
            "queue_ms": policy.queues(),
        }

    async def migrate(tokens, rank, client, auth):
        # Persistent idleness was checked by the planner; recheck after task scheduling.
        request_id = "migration-" + uuid.uuid4().hex
        decision = policy.decide(tokens, allow_affinity=False)
        decision.rank = rank
        decision.matches = [0] * cfg.workers
        try:
            if not policy.metrics_fresh() or policy.queues()[rank] > 0:
                return
            policy.reserve(request_id, decision, len(tokens), 1)
            response = await client.post(
                "/v1/completions",
                headers={**auth, "X-data-parallel-rank": str(rank)},
                json={"model": cfg.served_model, "prompt": tokens, "max_tokens": 1, "temperature": 0},
            )
            response.raise_for_status()
            discovery.counters["migration_completed"] += 1
            # Admission must arrive via engine events; do not advertise on HTTP success.
        except httpx.HTTPError:
            discovery.counters["migration_failed"] += 1
        finally:
            policy.finish(request_id, decision, None)
            planner.inflight.discard(rank)

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    async def generate(request: Request):
        started = time.perf_counter()
        timing = {}
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(400, "request must contain valid JSON") from exc
        if not isinstance(body, dict):
            raise HTTPException(400, "request must be a JSON object")
        timing["parse_ms"] = (time.perf_counter() - started) * 1000
        tokenize_started = time.perf_counter()
        tokens, tokenize_ok = [], False
        auth = (
            {"authorization": request.headers["authorization"]} if "authorization" in request.headers else {}
        )
        supported = cfg.policy != "internal" and affinity_supported(body, cfg.served_model)
        if supported:
            if isinstance(body.get("prompt"), list):
                tokens, tokenize_ok = body["prompt"], True
            else:
                try:
                    tokenize_body = {k: v for k, v in body.items() if k in TOKENIZE_FIELDS}
                    response = await app.state.client.post(
                        "/tokenize", json=tokenize_body, headers=auth, timeout=30
                    )
                    response.raise_for_status()
                    tokens = response.json()["tokens"]
                    if not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens):
                        raise ValueError("invalid tokenizer output")
                    tokenize_ok = True
                except (httpx.HTTPError, ValueError, KeyError):
                    discovery.counters["tokenize_fallback"] += 1
                    tokens = []
        if any(t < 0 or t >= 2**32 for t in tokens):
            raise HTTPException(400, "token IDs outside uint32 range")
        timing["tokenize_ms"] = (time.perf_counter() - tokenize_started) * 1000
        request_id = uuid.uuid4().hex
        decision_started = time.perf_counter()
        decision = policy.decide(tokens, allow_affinity=tokenize_ok)
        timing["decision_ms"] = (time.perf_counter() - decision_started) * 1000
        output_limit = body.get("max_completion_tokens", body.get("max_tokens", 128))
        output_limit = output_limit if type(output_limit) is int and output_limit > 0 else 128
        policy.reserve(request_id, decision, len(tokens), output_limit)
        headers = {**auth, "X-Request-Id": request_id}
        if decision.rank is not None:
            headers["X-data-parallel-rank"] = str(decision.rank)
        observer = ResponseObserver()
        upstream = None
        finished = False

        def finish(failed=False, cancelled=False, penalize_rank=None):
            nonlocal finished
            if finished:
                return
            finished = True
            policy.finish(
                request_id, decision, observer.cached, failed if penalize_rank is None else penalize_rank
            )
            ttft = (
                (observer.first_token_at - started) * 1000
                if observer.first_token_at is not None and body.get("stream")
                else None
            )
            LOG.info(
                json.dumps(
                    {
                        "type": "request",
                        "version": __version__,
                        "config_sha256": config_sha256,
                        "index_backend": discovery.index.name,
                        "tokenize_path": "token_ids"
                        if tokenize_ok and isinstance(body.get("prompt"), list)
                        else "remote"
                        if supported
                        else "bypass",
                        "request_id": request_id,
                        "time": time.time(),
                        "decision": decision.to_dict(),
                        "prompt_tokens": len(tokens) if tokenize_ok else None,
                        "actual_cached_tokens": observer.cached,
                        "usage": observer.usage,
                        "failed": failed,
                        "cancelled": cancelled,
                        "ttft_ms": ttft,
                        "timing_ms": {
                            **timing,
                            "upstream_first_token_ms": (
                                (observer.first_token_at - dispatch_started) * 1000
                                if observer.first_token_at is not None and body.get("stream")
                                else None
                            ),
                        },
                        "e2e_ms": (time.perf_counter() - started) * 1000,
                    }
                )
            )

        try:
            upstream_request = app.state.client.build_request(
                "POST", request.url.path, json=body, headers=headers
            )
            dispatch_started = time.perf_counter()
            timing["pre_dispatch_ms"] = (dispatch_started - started) * 1000
            upstream = await app.state.client.send(upstream_request, stream=True)
            timing["upstream_headers_ms"] = (time.perf_counter() - dispatch_started) * 1000
            response_headers = {
                "X-Request-Id": request_id,
                "X-KVCompass-Version": __version__,
                **{
                    f"X-KVCompass-{name.replace('_', '-')}": f"{timing[name]:.3f}"
                    for name in ("pre_dispatch_ms", "tokenize_ms", "decision_ms")
                },
            }
            if decision.rank is not None:
                response_headers["X-KVCompass-DP-Rank"] = str(decision.rank)
            if not body.get("stream") or upstream.status_code != 200:
                content = await upstream.aread()
                if upstream.status_code == 200:
                    try:
                        observer.object(json.loads(content))
                    except (ValueError, TypeError):
                        pass
                finish(
                    failed=upstream.status_code != 200 or observer.error,
                    penalize_rank=upstream.status_code >= 500 or observer.error,
                )
                await upstream.aclose()
                return Response(
                    content,
                    status_code=upstream.status_code,
                    headers=response_headers,
                    media_type=upstream.headers.get("content-type", "application/json"),
                )

            async def chunks():
                failed = cancelled = False
                try:
                    async for chunk in upstream.aiter_bytes():
                        observer.feed(chunk)
                        yield chunk
                except asyncio.CancelledError:
                    cancelled = True
                    raise
                except httpx.HTTPError:
                    failed = True
                    raise
                finally:
                    finish(failed=failed or observer.error, cancelled=cancelled)
                    await upstream.aclose()

            # Migration is limited to explicitly supported prompts and length.
            dst = planner.consider(tokens, decision) if tokenize_ok else None
            if dst is not None:
                task = asyncio.create_task(
                    migrate(tokens[: cfg.migration_max_tokens], dst, app.state.client, auth)
                )
                tasks.add(task)
                task.add_done_callback(tasks.discard)
            return StreamingResponse(chunks(), media_type="text/event-stream", headers=response_headers)
        except asyncio.CancelledError:
            finish(cancelled=True)
            if upstream:
                await upstream.aclose()
            raise
        except httpx.HTTPError as exc:
            finish(failed=True)
            if upstream:
                await upstream.aclose()
            raise HTTPException(502, "upstream request failed") from exc

    return app
