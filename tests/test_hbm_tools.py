"""Compatibility of real capture tooling with replay safety, plus trace-driven exact validation."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import msgpack
import pytest
from conftest import store

from kvcompass_ascend.events import EventSubscriber


def script(name):
    path = Path(__file__).parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.asyncio
async def test_event_capture_preserves_historical_payload_and_replay_keyword(cfg, tmp_path, monkeypatch):
    module = script("capture_events")
    config, output = tmp_path / "cfg.json", tmp_path / "capture.jsonl"
    config.write_text(json.dumps(cfg.to_dict()))

    def initialize(sub, config, discovery, rank):
        sub.rank, sub.sequence, sub.last_timestamp = rank, -1, 0

    async def run(sub):
        payload = msgpack.packb([1.0, [store(), store(group=1)], sub.rank], use_bin_type=True)
        sub._accept(0, payload, verified=False)
        sub._accept(0, payload, verified=False)

    monkeypatch.setattr(EventSubscriber, "__init__", initialize)
    monkeypatch.setattr(EventSubscriber, "run", run)
    await module.capture(NS(config=str(config), output=str(output), seconds=0.001))
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == cfg.workers
    assert {row["rank"] for row in rows} == {0, 1}
    assert all(
        msgpack.unpackb(bytes.fromhex(row["payload_hex"]), raw=False)[2] == row["rank"] for row in rows
    )


def test_real_capture_exact_worker_validates_sparse_joint_state_and_total_process_scope(cfg, tmp_path):
    module = script("validate_hbm_indexes")
    config, events = tmp_path / "cfg.json", tmp_path / "events.jsonl"
    config.write_text(json.dumps(cfg.to_dict()))
    payload = msgpack.packb([1.0, [store(), store(group=1)], 0], use_bin_type=True)
    events.write_text(json.dumps(dict(rank=0, seq=0, payload_hex=payload.hex())) + "\n")
    result = module.worker(NS(config=str(config), events=str(events), worker="exact"))
    assert result["passed"] and result["live_entries"] == 2
    assert result["nonmember_false_hits"] == 0 and result["lookup_us"]["samples"] == 10000
    assert "CP/DP, Discovery" in result["scope"] and not result["live_heartbeat_verified"]


def test_rejected_cost_input_saves_failure_report_without_active_config(cfg, tmp_path):
    module = script("fit_hbm_cost")
    config, manifest = tmp_path / "cfg.json", tmp_path / "inputs.json"
    output, active = tmp_path / "report.json", tmp_path / "active.json"
    config.write_text(json.dumps(cfg.to_dict()))
    manifest.write_text("{}")
    report = module.run(config, manifest, output, active)
    assert not report["passed"] and report["error"]
    assert output.exists() and not active.exists()
    with pytest.raises(ValueError, match="distinct new"):
        module.run(config, manifest, output, active)
