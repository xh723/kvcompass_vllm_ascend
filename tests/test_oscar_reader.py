"""CPU-only OSCAR checkpoint contract, without importing vLLM, MemCache or an accelerator."""

import hashlib
import sys
from collections import namedtuple
from threading import Lock
from types import SimpleNamespace as NS

import pytest

from kvcompass_ascend.oscar_reader import OscarReader

DIGEST = b"\x00" + bytes(range(1, 32))
Plan = namedtuple("Plan", "request_id generation version epoch committed_tokens block_ids base_key")


def expected_keys(namespace, world, plan, geometry):
    # Sentinels in the same TP/layer/page-or-component order as OSCAR.
    return tuple(
        f"{namespace}/{plan.base_key}/{rank}/{i}/{j}"
        for rank in range(world)
        for i, layer in enumerate(geometry)
        for j in range(
            plan.committed_tokens // layer["storage_block_size"]
            if layer["cache_family"] == "oscar_full"
            else len(layer["components"])
        )
    )


def info(size, media=(1,), addresses=(1,)):
    return NS(size=lambda: size, type_list=lambda: media, gva_list=lambda: addresses)


class Connector:
    __module__ = "test_oscar.offload.connector"
    namespace = "n"
    _prefix_view = "shared"
    world_size = 2
    geometry = (
        dict(cache_family="oscar_full", storage_block_size=4, components=[dict(page_bytes=3)] * 4),
        dict(cache_family="gdn", storage_block_size=2, components=[dict(page_bytes=5), dict(page_bytes=7)]),
    )

    def _prefix_index_key(self, base, view):
        return "oscar-kv-index-v3:" + hashlib.sha256(f"{self.namespace}:{view}:{base}".encode()).hexdigest()

    def __init__(self, pages=4):
        self.depth = pages * 4
        self.index = self._prefix_index_key("prefix/state/" + DIGEST.hex(), self._prefix_view)
        plan = Plan("req", 1, 0, 1, self.depth, (), "prefix/data/snapshot/step1")
        self.keys = list(expected_keys(self.namespace, self.world_size, plan, self.geometry))
        self.manifest = dict(
            namespace=self.namespace,
            prefix_view=self._prefix_view,
            committed_tokens=self.depth,
            index_key=self.index,
            base_key=plan.base_key,
            keys=self.keys.copy(),
        )
        self.metadata_client = {self.index: self.manifest}
        self.objects = dict(zip(self.keys, ([info(12)] * pages + [info(5), info(7)]) * 2, strict=True))
        self.calls = []
        self.transport = NS(store=self, _lock=Lock())

    def batch_get_key_info(self, keys, *, flag):
        assert self.transport._lock.locked()
        assert flag == 0
        self.calls.append(keys)
        return [self.objects.get(k) for k in keys]


@pytest.fixture(autouse=True)
def plans(monkeypatch):
    module = NS(expected_keys=expected_keys, PayloadPlan=Plan)
    monkeypatch.setitem(sys.modules, "test_oscar.offload.plans", module)


def lookup(c, **kwargs):
    return OscarReader(c, ssd_enabled=True, **kwargs).lookup(
        DIGEST, c.depth, namespace=c.namespace, view=c._prefix_view
    )


def test_full_hash_and_private_view_use_actual_connector_key():
    c = Connector()
    assert lookup(c) == ("hit", ())
    assert c.calls == [c.keys]
    c._prefix_view = "private-reset"
    assert lookup(c) == ("missing", ())
    assert len(c.calls) == 1
    c.index = c._prefix_index_key("prefix/state/" + DIGEST.hex(), c._prefix_view)
    c.manifest.update(prefix_view=c._prefix_view, index_key=c.index)
    c.metadata_client[c.index] = c.manifest
    assert lookup(c) == ("hit", ())


def test_observer_uses_a_private_bounded_metadata_client_and_only_closes_its_own():
    c = Connector()
    clients = []

    class Client:
        def __init__(self, endpoint, *, timeout_seconds):
            self.endpoint = endpoint
            self.timeout_seconds = timeout_seconds
            self.closed = False
            clients.append(self)

        def get(self, key):
            assert self is not c.metadata_client and not self.closed
            assert self.endpoint == c.metadata_client.endpoint and key == c.index
            return c.manifest

        def close(self):
            self.closed = True

    c.metadata_client = Client("ipc://original", timeout_seconds=60)
    reader = OscarReader(c, ssd_enabled=True)
    for _ in range(2):
        assert reader.lookup(DIGEST, 16, namespace="n", view="shared") == ("hit", ())
    assert len(clients) == 2 and clients[1].timeout_seconds == 1
    c.metadata_client.endpoint = "ipc://replacement"
    assert reader.lookup(DIGEST, 16, namespace="n", view="shared") == ("hit", ())
    assert clients[1].closed and not clients[2].closed
    reader.close()
    assert clients[2].closed and not c.metadata_client.closed


def test_page_intervals_union_across_tp_terminal_gdn_and_dual_residency():
    c = Connector()
    c.objects[c.keys[0]] = info(12, (2,), (0,))
    c.objects[c.keys[6]] = info(12, (2,), (0,))  # same page on another TP
    c.objects[c.keys[7]] = info(12, (2,), (0,))  # adjoining page
    c.objects[c.keys[8]] = info(12, (2, 1), (0, 28))  # DRAM satisfies this page
    c.objects[c.keys[-1]] = info(7, (2,), (0,))  # terminal GDN state
    c.transport.max_batch_objects = 5
    reader = OscarReader(c, ssd_enabled=True)
    assert reader.lookup(DIGEST, 16, namespace="n", view="shared") == ("hit", ((0, 8), (12, 16)))
    assert reader.counters["ssd_only_shards"] == 4
    assert reader.counters["ssd_with_gva_shards"] == 1
    assert list(map(len, c.calls)) == [5, 5, 2]
    assert OscarReader(c, ssd_enabled=False).lookup(DIGEST, 16, namespace="n", view="shared") == (
        "ssd_disabled",
        (),
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("prefix_view", "reset"),
        ("namespace", "foreign"),
        ("index_key", "another"),
        ("committed_tokens", 8),
        ("committed_tokens", 16.0),
        ("base_key", "prefix/state/incompatible"),
        ("base_key", "prefix/data/replaced"),
        ("keys", []),
    ],
)
def test_malformed_or_mixed_generation_rejected_before_sdk(field, value):
    c = Connector()
    c.manifest[field] = value
    assert lookup(c) == ("incomplete", ())
    assert c.calls == []


@pytest.mark.parametrize("index", [0, 4, -1])
@pytest.mark.parametrize("replacement", [None, info(0), info(9999), info(0, (2,), (0,))])
def test_missing_or_wrong_size_full_or_gdn_shard(index, replacement):
    c = Connector()
    c.objects[c.keys[index]] = replacement
    assert lookup(c) == ("incomplete", ())


def test_each_256_key_batch_is_checked_before_publication():
    c = Connector(128)
    assert lookup(c) == ("hit", ())
    assert list(map(len, c.calls)) == [256, 4]
    c.batch_get_key_info = lambda keys, flag: [info(12)] * (len(keys) - 1)
    with pytest.raises(RuntimeError, match="incomplete OSCAR"):
        lookup(c)
    assert not c.transport._lock.locked()


def test_fence_inflight_media_after_connector_reset():
    c = Connector()
    original = c.batch_get_key_info

    def raced(keys, *, flag):
        c._prefix_view = "changed"
        return original(keys, flag=flag)

    c.batch_get_key_info = raced
    assert lookup(c) == ("view_changed", ())


def test_busy_closed_or_unsupported_sdk_never_uses_load_fallback():
    c = Connector()
    with c.transport._lock:
        assert lookup(c) == ("busy", ())
    c.transport._closed = True
    assert lookup(c) == ("unavailable", ())
    c.transport._closed = False
    c.batch_get_key_info = lambda keys: pytest.fail("implicit layer-wise flag")
    with pytest.raises(RuntimeError, match="flag=0"):
        lookup(c)
    assert not c.transport._lock.locked()


def test_uncertain_identity_is_never_padded_or_queried():
    c = Connector()
    reader = OscarReader(c, ssd_enabled=True)
    with pytest.raises(ValueError, match="complete native"):
        reader.lookup(DIGEST[-8:], 16, namespace="n", view="shared")
    assert reader.lookup(DIGEST, 14, namespace="n", view="shared") == ("unaligned", ())
    assert reader.lookup(DIGEST, 16, namespace="x", view="shared") == ("view_changed", ())
    assert reader.counters["primary_queries"] == 0
