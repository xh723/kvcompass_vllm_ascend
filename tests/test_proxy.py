import asyncio
import json

import httpx
import pytest
from conftest import store
from test_discovery import metrics

from kvcompass_ascend.service import ResponseObserver, affinity_supported, create_app


@pytest.mark.asyncio
async def test_proxy_pins_dp_preserves_sse_and_uses_usage(cfg):
    received = []
    data = (
        b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1,'
        b'"prompt_tokens_details":{"cached_tokens":2}}}\n\ndata: [DONE]\n\n'
    )

    def upstream(request):
        received.append(request)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3, 4, 9]})
        return httpx.Response(200, content=data, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(base_url=cfg.upstream, transport=httpx.MockTransport(upstream)) as backend:
        app = create_app(cfg, start_background=False, http_client=backend)
        for group in (0, 1):
            app.state.discovery.apply(0, store(group=group))
        app.state.discovery.heartbeat(0)
        app.state.policy.update_metrics(metrics())
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://router"
            ) as client:
                body = {
                    "model": cfg.served_model,
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                    "max_tokens": 8,
                    "stream_options": {"include_usage": True},
                }
                response = await client.post(
                    "/v1/chat/completions", json=body, headers={"X-data-parallel-rank": "1"}
                )
                assert response.content == data
                assert response.headers["X-KVCompass-DP-Rank"] == "0"
                assert received[-1].headers["X-data-parallel-rank"] == "0"
                assert json.loads(received[-1].content) == body
                assert app.state.policy.belief[0] == pytest.approx(0.9)
                assert not app.state.policy.reservations


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["http500", "network", "bad_tokenize"])
async def test_proxy_failure_and_tokenize_fallback_release_reservations(cfg, mode):
    def upstream(request):
        if request.url.path == "/tokenize":
            return (
                httpx.Response(503)
                if mode == "bad_tokenize"
                else httpx.Response(200, json={"tokens": [1, 2]})
            )
        if mode == "network":
            raise httpx.ConnectError("test failure", request=request)
        return httpx.Response(500 if mode == "http500" else 200, json={"choices": [], "usage": {}})

    async with httpx.AsyncClient(base_url=cfg.upstream, transport=httpx.MockTransport(upstream)) as backend:
        app = create_app(cfg, start_background=False, http_client=backend)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://router"
            ) as client:
                response = await client.post(
                    "/v1/completions", json={"model": cfg.served_model, "prompt": "hi"}
                )
                assert response.status_code == {"http500": 500, "network": 502, "bad_tokenize": 200}[mode]
                assert not app.state.policy.reservations
                assert not app.state.discovery.ranks[0].published


def test_sse_fragmented_utf8_and_usage():
    for field in ("content", "reasoning", "reasoning_content"):
        observer = ResponseObserver()
        raw = (
            "data: " + json.dumps({"choices": [{"delta": {field: "中文"}}]}, ensure_ascii=False) + "\r\n\r\n"
        ).encode()
        for byte in raw:
            observer.feed(bytes([byte]))
        assert observer.first_token_at is not None
        assert observer.cached is None


@pytest.mark.asyncio
async def test_debug_lookup_is_read_only_and_validates_tokens(cfg):
    def upstream(request):
        raise AssertionError("debug lookup must not dispatch an upstream request")

    async with httpx.AsyncClient(base_url=cfg.upstream, transport=httpx.MockTransport(upstream)) as backend:
        app = create_app(cfg, start_background=False, http_client=backend)
        for group in (0, 1):
            app.state.discovery.apply(0, store(group=group))
        app.state.discovery.heartbeat(0)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://router"
            ) as client:
                response = await client.post("/debug/lookup", json={"prompt": [1, 2, 3, 4, 9]})
                assert response.json()["matched_tokens"] == [4, 0]
                for tokens in ([], [True], [-1], [2**32]):
                    assert (await client.post("/debug/lookup", json={"prompt": tokens})).status_code == 400
                assert app.state.policy.rotation == 0
                assert not app.state.policy.reservations


def test_unsupported_prompt_shapes_bypass_affinity(cfg):
    assert not affinity_supported({"model": cfg.served_model, "prompt": ["a", "b"]}, cfg.served_model)
    assert not affinity_supported(
        {
            "model": cfg.served_model,
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}],
        },
        cfg.served_model,
    )
    assert not affinity_supported({"model": "adapter", "prompt": "hi"}, cfg.served_model)
    for messages in (None, [], "hello", [None], [{"content": "hi"}]):
        assert not affinity_supported({"model": cfg.served_model, "messages": messages}, cfg.served_model)


@pytest.mark.asyncio
async def test_cancel_before_upstream_headers_releases_reservation(cfg):
    entered = asyncio.Event()

    async def upstream(request):
        entered.set()
        await asyncio.Event().wait()

    async with httpx.AsyncClient(base_url=cfg.upstream, transport=httpx.MockTransport(upstream)) as backend:
        app = create_app(cfg, start_background=False, http_client=backend)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://router"
            ) as client:
                task = asyncio.create_task(
                    client.post(
                        "/v1/completions",
                        json={"model": cfg.served_model, "prompt": [1, 2, 3], "stream": True},
                    )
                )
                await asyncio.wait_for(entered.wait(), 2)
                assert app.state.policy.reservations
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert not app.state.policy.reservations


@pytest.mark.asyncio
async def test_cancel_during_stream_releases_reservation_and_closes_upstream(cfg):
    entered, closed = asyncio.Event(), asyncio.Event()

    class WaitingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            entered.set()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    def upstream(request):
        return httpx.Response(200, stream=WaitingStream(), headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(base_url=cfg.upstream, transport=httpx.MockTransport(upstream)) as backend:
        app = create_app(cfg, start_background=False, http_client=backend)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://router"
            ) as client:
                task = asyncio.create_task(
                    client.post(
                        "/v1/completions",
                        json={"model": cfg.served_model, "prompt": [1, 2, 3], "stream": True},
                    )
                )
                await asyncio.wait_for(entered.wait(), 2)
                assert app.state.policy.reservations
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert not app.state.policy.reservations
                await asyncio.wait_for(closed.wait(), 2)


@pytest.mark.asyncio
async def test_invalid_json_rejected_before_dispatch(cfg):
    def upstream(request):
        raise AssertionError("malformed JSON must not reach the backend")

    async with httpx.AsyncClient(base_url=cfg.upstream, transport=httpx.MockTransport(upstream)) as backend:
        app = create_app(cfg, start_background=False, http_client=backend)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://router"
            ) as client:
                response = await client.post("/v1/completions", content=b'{"model":')
                assert response.status_code == 400
                assert not app.state.policy.reservations


@pytest.mark.asyncio
async def test_http200_stream_error_is_recorded_as_failed(cfg, caplog):
    data = b'data: {"error":{"message":"engine unavailable"}}\n\ndata: [DONE]\n\n'
    with caplog.at_level("INFO", logger="kvcompass_ascend.service"):
        async with httpx.AsyncClient(
            base_url=cfg.upstream,
            transport=httpx.MockTransport(lambda request: httpx.Response(200, content=data)),
        ) as backend:
            app = create_app(cfg, start_background=False, http_client=backend)
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://router"
                ) as client:
                    response = await client.post(
                        "/v1/completions",
                        json={"model": cfg.served_model, "prompt": [1, 2, 3], "stream": True},
                    )
                    assert response.content == data
                    assert not app.state.policy.reservations
    record = next(json.loads(r.message) for r in caplog.records if r.name == "kvcompass_ascend.service")
    assert record["failed"] is True
