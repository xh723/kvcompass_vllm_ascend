"""Defend the API against an older engine serving an incomplete authoritative view."""

import asyncio
from types import SimpleNamespace

import pytest
from conftest import store
from test_engine_state import DirectClient, cached, layout

from kvcompass_ascend import engine_subscriber
from kvcompass_ascend.engine_state import EngineRegistry
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import ExactIndex


def populated_registry(epoch):
    registry = EngineRegistry(layout(epoch=epoch))
    registry.ingest([store(), store(group=1), store((30, 40), (123456, 654321, 3, 4))])
    return registry


class LegacyClient(DirectClient):
    fault = "ancestor"
    closed = False

    async def call(self, body):
        if self.fault == "timeout":
            raise TimeoutError("test timeout")
        response = await super().call(body)
        if self.fault == "ancestor" and body["op"] == "page":
            # Corrupt only the wire copy. A valid, publishable prefix is also present.
            response["nodes"] = [
                dict(node, parent=b"private-parent") if node["hash"] == 30 else node
                for node in response["nodes"]
            ]
        return response

    def close(self):
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["epoch", "revision", "success", "timeout"])
async def test_corrupt_snapshot_backoff_is_bounded_and_resets(cfg, monkeypatch, caplog, change):
    cfg.engine_state_enabled = True
    client = LegacyClient(populated_registry("first"))
    discovery = Discovery(cfg, ExactIndex(cfg.workers), require_layout=True)
    subscriber = EngineStateSubscriber(cfg, discovery, 0, client=client)
    delays = []

    async def observe_sleep(delay):
        delays.append(delay)
        state = discovery.ranks[0]
        if client.fault == "success":
            assert discovery.fresh(0) and cached(discovery) == [4, 0]
            assert delay == cfg.engine_state_period_s and state.error is None
            discovery.clear_rank(0)
            client.fault = "ancestor"
            return
        assert not discovery.fresh(0) and not state.layout_verified
        assert subscriber.revision == -1 and cached(discovery) == [0, 0]
        if client.fault == "timeout":
            assert delay == 0.5 and state.error == "TimeoutError: test timeout"
            client.fault = "ancestor"
            return
        assert state.error.startswith("ValueError: snapshot lacks a resident prefix's ancestor descriptors")
        assert "unresolved=2 group=0 media=GPU parent_tag=" in state.error
        if len(delays) == 5:
            if change == "epoch":
                client.registry = populated_registry("next")
            elif change == "revision":
                client.registry.ingest([store((41,), (5, 6))])
            else:
                client.fault = change
        elif len(delays) > 5:
            raise asyncio.CancelledError

    monkeypatch.setattr(engine_subscriber, "asyncio", SimpleNamespace(sleep=observe_sleep))
    with pytest.raises(asyncio.CancelledError):
        await subscriber.run()
    assert client.closed
    assert delays[:5] == [0.5, 1.0, 2.0, 4.0, 4.0] and delays[-1] == 0.5
    assert discovery.counters["snapshot_missing_ancestors"] == 6
    assert discovery.counters["snapshot_ancestor_backoff"] == 4
    for private in ("private-parent", b"private-parent".hex(), "123456", "654321"):
        assert private not in caplog.text
