"""Verify DRAM affinity probe input checks and end-to-end journal assertions."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import probe_dram_affinity as probe  # noqa: E402

from kvcompass_ascend.index import DRAM, NONE  # noqa: E402


def test_read_inputs_rejects_shared_first_block(tmp_path):
    prompt = tmp_path / "prompt.json"
    fillers = tmp_path / "fillers.json"
    prompt.write_text(json.dumps([1, 2, 3, 4, 5]), encoding="utf-8")
    fillers.write_text(json.dumps([[1, 2, 9, 9, 9]]), encoding="utf-8")
    args = NS(prompt_tokens=str(prompt), filler_tokens=str(fillers), minimum_hit=4)
    cfg = NS(engine_contract={"geometry": {"hash_block_size": 2}})
    with pytest.raises(ValueError, match="first hash block"):
        probe.read_inputs(args, cfg)


def test_assess_records_accepts_evicted_hbm_and_reloaded_dram():
    records = [
        {"case": "cold", "client_request_id": "c0", "requested_rank": 1, "cached_tokens": 0, "output_sha256": "a"},
        {"case": "hbm", "client_request_id": "c1", "requested_rank": 1, "cached_tokens": 2048, "output_sha256": "a"},
        {"case": "filler:0", "client_request_id": "c2", "requested_rank": 1, "cached_tokens": 0, "output_sha256": "b"},
        {"case": "dram", "client_request_id": "c3", "requested_rank": None, "cached_tokens": 2048, "output_sha256": "a"},
    ]
    rows = [
        {"type": "dispatch", "request_id": "r0", "external_request_id": "c0", "explicit_rank": 1, "dispatch_rank": 1, "routing_mode": "native"},
        {"type": "finish", "request_id": "r0", "external_request_id": "c0", "engine_index": 1, "actual_cached_tokens": 0, "actual_local_cached_tokens": 0, "actual_external_cached_tokens": 0},
        {"type": "dispatch", "request_id": "r1", "external_request_id": "c1", "explicit_rank": 1, "dispatch_rank": 1, "routing_mode": "native"},
        {"type": "finish", "request_id": "r1", "external_request_id": "c1", "engine_index": 1, "actual_cached_tokens": 2048, "actual_local_cached_tokens": 2048, "actual_external_cached_tokens": 0},
        {"type": "dispatch", "request_id": "r2", "external_request_id": "c2", "explicit_rank": 1, "dispatch_rank": 1, "routing_mode": "native"},
        {"type": "finish", "request_id": "r2", "external_request_id": "c2", "engine_index": 1, "actual_cached_tokens": 0, "actual_local_cached_tokens": 0, "actual_external_cached_tokens": 0},
        {
            "type": "dispatch",
            "request_id": "r3",
            "external_request_id": "c3",
            "explicit_rank": None,
            "dispatch_rank": 1,
            "routing_mode": "active",
            "override_rank": 1,
            "recommended_rank": 1,
            "decision": {"matches": [0, 2048], "tiers": [NONE, DRAM]},
        },
        {"type": "finish", "request_id": "r3", "external_request_id": "c3", "engine_index": 1, "actual_cached_tokens": 2048, "actual_local_cached_tokens": 0, "actual_external_cached_tokens": 2048},
    ]
    checks, _ = probe.assess_records(records, rows, 2, 1, 2048)
    assert all(checks.values())
