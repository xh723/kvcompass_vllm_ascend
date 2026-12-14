"""AscendStore shared DRAM without SSD is independent of the standalone CPU connector."""

import json
import os
import time

import pytest
from test_offload_freshness import DRAM, SSD, gpu, media
from test_offload_tier_observer import (
    FakeKeyInfo,
    _layout,
    _make_offload_scheduler,
    configure_from_log,
    configure_hbm,
)

from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_observer import install_engine_state
from kvcompass_ascend.engine_state import layout_contract, validate_contract
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import DRAM as CPU_TIER
from kvcompass_ascend.index import HBM, NONE, ExactIndex
from kvcompass_ascend.policy import RouterPolicy
from kvcompass_ascend.readiness import assess
from kvcompass_ascend.vllm_plugin import _validate_state_env


def layouts():
    return {r: dict(_layout(r), engine_state_ssd=False) for r in range(2)}


def test_explicit_tier_environment_matches_bound_config(monkeypatch):
    cfg = bind(layouts())
    for name, val in (
        ("ENABLED", "1"),
        ("OFFLOAD", "1"),
        ("DRAM", "0"),
        ("OFFLOAD_TIERS", "1"),
        ("SSD", "0"),
    ):
        monkeypatch.setenv("KVCOMPASS_ENGINE_STATE_" + name, val)
    _validate_state_env(cfg)
    monkeypatch.setenv("KVCOMPASS_ENGINE_STATE_SSD", "1")
    with pytest.raises(ValueError, match="ENGINE_STATE_SSD"):
        _validate_state_env(cfg)
    monkeypatch.setenv("KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS", "0")
    with pytest.raises(ValueError, match="ENGINE_STATE_OFFLOAD_TIERS"):
        _validate_state_env(cfg)


def bind(records, **overrides):
    log = "\n".join(f"EngineCore_DP{r} KVCOMPASS_LAYOUT {json.dumps(v)}" for r, v in records.items())
    cfg = Config(
        workers=2,
        gamma_ms_per_token=0.002,
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
        cuts=[4],
        **overrides,
    )
    return configure_from_log.generate_config(cfg, log)


def test_bind_dram_only_without_ssd_calibration_or_inherited_scope():
    rows = layouts()
    cfg = bind(rows)
    assert cfg.cpu_enabled and cfg.engine_state_offload_tiers
    assert cfg.cpu_scope == "shared" and not cfg.engine_state_dram
    assert not cfg.ssd_enabled and cfg.ssd_scope == "per_rank"
    assert not cfg.engine_contract.get("engine_state_ssd")
    assert cfg.gamma_ssd_ms_per_token == 0
    for variant in configure_hbm.variants(cfg, rows).values():
        assert variant.cpu_scope == "shared" and not variant.ssd_enabled
        assert variant.engine_contract == cfg.engine_contract
    rebound = bind(rows, ssd_enabled=True, ssd_scope="shared", gamma_ssd_ms_per_token=0.01)
    assert not rebound.ssd_enabled and rebound.ssd_scope == "per_rank"
    with pytest.raises(ValueError, match="engine_state_ssd contract differs"):
        validate_contract(layout_contract(_layout()), cfg)
    rows[1]["engine_state_ssd"] = True
    with pytest.raises(ValueError, match="DP layouts must agree on engine_state_ssd"):
        bind(rows)


def observer():
    scheduler, _ = _make_offload_scheduler({})
    registry = install_engine_state(scheduler, layouts()[0], start_server=False, converter=dict)
    assert registry.media == {"GPU", "CPU"}
    obs = registry.offload_tier_observer
    obs.store_scheduler.store.batch_get_key_info = lambda keys, flag: [DRAM] * len(keys)
    return obs


async def test_dram_only_restore_rejects_ssd_suffix_and_revokes_previous_dram():
    obs = observer()
    gpu(obs, b"a")
    obs.poll_once()
    assert media(obs) == ["CPU", "GPU"]
    cfg = bind(layouts())
    discovery = Discovery(cfg, ExactIndex(2), require_layout=True)
    policy = RouterPolicy(cfg, discovery)
    tokens = [1, 2, 3, 4, 99]

    class Client:
        async def call(self, body):
            return obs.registry.request(body)

    sub = EngineStateSubscriber(cfg, discovery, 0, client=Client())
    await sub.restore()
    discovery.ranks[1].layout_verified = True
    discovery.ranks[1].coverage = "complete"
    discovery.heartbeat(1)
    assert policy.lookup(tokens) == ([4, 4], [HBM, CPU_TIER])

    # Only one of two TP shards is in DRAM. Revoke the whole previous shared block.
    obs.store_scheduler.store.batch_get_key_info = lambda keys, flag: [DRAM, SSD]
    events = obs.poll_once()
    assert [(e["type"], e["medium"]) for e in events] == [("BlockRemoved", "CPU")]
    assert media(obs) == ["GPU"] and obs.status()["ssd_filtered_blocks"] == 1
    assert obs.status()["per_group"]["0"]["query_results"] == {"CPU": 1, "unconfirmed": 1}
    await sub.poll()
    assert policy.lookup(tokens) == ([4, 0], [HBM, NONE])
    await sub.restore()
    assert policy.lookup(tokens) == ([4, 0], [HBM, NONE])
    # If both shards have valid DRAM copies, a second SSD blob never overrides those copies.
    dual = FakeKeyInfo(1024, (2, 1), (0, 1000))
    obs.store_scheduler.store.batch_get_key_info = lambda keys, flag: [dual, DRAM]
    assert obs.poll_once()[0]["medium"] == "CPU"
    await sub.poll()
    assert policy.lookup(tokens) == ([4, 4], [HBM, CPU_TIER])
    assert not obs.registry.error


def test_dram_only_registry_pressure_clears_only_contracted_media():
    obs = observer()
    gpu(obs, b"a")
    obs.registry.ingest(
        [
            dict(
                type="BlockStored",
                group_idx=0,
                block_hashes=[b"a"],
                token_ids=[1, 2, 3, 4],
                block_size=4,
                medium="SSD",
            ),
            dict(type="AllBlocksCleared", medium="SSD"),
        ]
    )
    assert media(obs) == ["GPU"] and not obs.registry.error
    obs.poll_once()
    gpu(obs, b"a", remove=True)
    obs.registry.max_token_ids = 7
    gpu(obs, b"b")
    assert obs.registry.error is None and media(obs, b"b") == ["GPU"]
    result = obs.registry.request({"op": "poll", "after": 0})
    assert all(e["medium"] != "SSD" for _, events in result["updates"] for e in events)
    assert [
        e["medium"] for _, events in result["updates"] for e in events if e["type"] == "AllBlocksCleared"
    ] == ["CPU"]


def test_dram_only_readiness_requires_positive_dram_and_no_ssd_evidence():
    obs = observer()
    gpu(obs, b"a")
    obs.poll_once()
    first, second = obs.status(), obs.status()
    status = dict(
        mode="active",
        pid=os.getpid(),
        started_at=time.time(),
        updated_at=time.time(),
        readiness={"ready": True},
        effective_active=True,
        engine_state_offload=True,
        engine_state_offload_tiers=True,
        engine_state_ssd=False,
        cpu_scope="shared",
        engine_progress=[
            dict(received_age_s=0.1, registry={"offload_tier_observer": o}) for o in (first, second)
        ],
    )

    def check():
        return assess(status, require_dram_only=True)

    assert check()["passed"]
    assert not assess(status, require_ssd_evidence=True)["passed"]
    second["ssd_enabled"] = True
    assert not check()["checks"]["shared_dram_only"]
    second["ssd_enabled"] = False
    first["per_group"]["0"]["ssd_with_gva_shards"] = 1
    assert not check()["checks"]["no_ssd_observed"]
    first["per_group"]["0"]["ssd_with_gva_shards"] = 0
    first["per_group"]["0"]["query_results"] = {}
    second["per_group"]["0"]["query_results"] = {}
    assert not check()["checks"]["dram_block_observed"]
