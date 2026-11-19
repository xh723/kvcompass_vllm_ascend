"""Exercise the actual pinned upstream message classes and threaded ZMQ publisher."""

import ast
import asyncio
import logging
import queue
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import msgpack
import msgspec
import pytest
import zmq

from kvcompass_ascend.events import EventSubscriber, decode_batch


def upstream_classes():
    source = Path(__file__).parents[1] / "evidence/upstream_vllm_v0_30_0/vllm/distributed/kv_events.py"
    names = {
        "EventBatch",
        "KVCacheEvent",
        "BlockStored",
        "BlockRemoved",
        "AllBlocksCleared",
        "KVEventBatch",
        "EventPublisher",
        "ZmqEventPublisher",
    }
    tree = ast.parse(source.read_text(encoding="utf-8"))
    # Only the original, unchanged classes are executed; avoid importing the NPU engine.
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    namespace = dict(
        msgspec=msgspec,
        zmq=zmq,
        Any=Any,
        ExternalBlockHash=int | bytes,
        ABC=ABC,
        abstractmethod=abstractmethod,
        KVEventsConfig=SimpleNamespace,
        Queue=queue.Queue,
        queue=queue,
        deque=deque,
        count=count,
        threading=threading,
        time=time,
        logger=logging.getLogger("upstream-publisher-test"),
    )
    exec(compile(tree, str(source), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


def test_real_msgspec_schema_decodes_and_rejects_wrong_rank():
    original = upstream_classes()
    event = original.BlockStored(
        block_hashes=[b"a"],
        parent_block_hash=None,
        token_ids=[1, 2],
        block_size=2,
        lora_id=None,
        lora_name=None,
        medium="GPU",
        group_idx=0,
    )
    payload = msgspec.msgpack.encode(
        original.KVEventBatch(ts=time.time(), events=[event], data_parallel_rank=1)
    )
    assert decode_batch(payload, 1)[0]["block_hashes"] == [b"a"]
    with pytest.raises(ValueError):
        decode_batch(payload, 0)
    with pytest.raises(ValueError):
        decode_batch(msgpack.packb({"events": []}), 1)


def test_real_publisher_replay_and_buffer_gap(discovery, cfg, unused_tcp_port_factory):
    # PyZMQ needs a selector loop; Windows' default Proactor loop has no add_reader.
    loop = asyncio.SelectorEventLoop()
    try:
        loop.run_until_complete(publisher_scenario(discovery, cfg, unused_tcp_port_factory))
    finally:
        loop.close()


async def publisher_scenario(discovery, cfg, unused_tcp_port_factory):
    original = upstream_classes()
    cfg.event_base_port, cfg.replay_base_port = unused_tcp_port_factory(), unused_tcp_port_factory()
    # replay buffer holds only two of three events: force an unrecoverable initial gap.
    publisher = original.ZmqEventPublisher(
        0,
        endpoint=f"tcp://*:{cfg.event_base_port}",
        replay_endpoint=f"tcp://127.0.0.1:{cfg.replay_base_port}",
        buffer_steps=2,
        topic=cfg.topic,
    )
    subscriber = EventSubscriber(cfg, discovery, 0)
    try:
        for i in range(3):
            publisher.publish(original.KVEventBatch(ts=time.time(), events=[original.AllBlocksCleared()]))
        await asyncio.to_thread(publisher._event_queue.join)
        await subscriber.replay()
        assert subscriber.sequence == 2
        assert discovery.fresh(0)
        assert discovery.counters["unrecoverable_gap"] == 1
        await subscriber.replay()  # Empty replay is a valid idle heartbeat.
        assert subscriber.sequence == 2
        assert discovery.counters["AllBlocksCleared"] == 2
    finally:
        subscriber.sub.close()
        subscriber.monitor.close()
        subscriber.context.destroy(linger=0)
        publisher.shutdown()


def test_live_disconnect_invalidates_even_idle_publisher(discovery, cfg, unused_tcp_port_factory):
    loop = asyncio.SelectorEventLoop()
    try:
        loop.run_until_complete(disconnect_scenario(discovery, cfg, unused_tcp_port_factory))
    finally:
        loop.close()


async def disconnect_scenario(discovery, cfg, unused_tcp_port_factory):
    original = upstream_classes()
    cfg.event_base_port, cfg.replay_base_port = unused_tcp_port_factory(), unused_tcp_port_factory()
    publisher = original.ZmqEventPublisher(
        0,
        endpoint=f"tcp://*:{cfg.event_base_port}",
        replay_endpoint=f"tcp://127.0.0.1:{cfg.replay_base_port}",
        topic=cfg.topic,
    )
    subscriber = EventSubscriber(cfg, discovery, 0)
    task = asyncio.create_task(subscriber.run())
    try:
        publisher.publish(original.KVEventBatch(ts=time.time(), events=[original.AllBlocksCleared()]))
        for _ in range(200):
            if subscriber.sequence == 0:
                break
            await asyncio.sleep(0.01)
        assert subscriber.sequence == 0
        previous = discovery.counters["publisher_connection_change"]
        publisher.shutdown()
        for _ in range(200):
            if discovery.counters["publisher_connection_change"] > previous:
                break
            await asyncio.sleep(0.01)
        assert discovery.counters["publisher_connection_change"] > previous
        assert subscriber.sequence == -1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if publisher._running:
            publisher.shutdown()
