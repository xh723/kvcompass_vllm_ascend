"""No live vLLM, MemCache or special OSCAR state64 helper is needed."""

import sys
import time
from types import SimpleNamespace as NS

import msgpack
import pytest
from test_engine_state import DirectClient
from test_offload_and_dram_030 import _make_ascend_store_scheduler, _sample_layout
from test_oscar_reader import DIGEST, Connector, Plan, expected_keys

from kvcompass_ascend.engine_observer import install_engine_state
from kvcompass_ascend.engine_subscriber import EngineStateSubscriber
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import DRAM, ExactIndex
from kvcompass_ascend.policy import RouterPolicy
from kvcompass_ascend.readiness import assess


def setup(monkeypatch, *, legacy=False):
    monkeypatch.delenv("KVCOMPASS_INPROCESS_CONFIG", raising=False)
    monkeypatch.setitem(
        sys.modules, "test_oscar.offload.plans", NS(PayloadPlan=Plan, expected_keys=expected_keys)
    )
    scheduler = _make_ascend_store_scheduler()
    scheduler.vllm_config.kv_transfer_config.kv_connector = "OscarAscendStoreConnector"
    connector = scheduler.connector = Connector()
    connector._oscar_offload = connector.load_async = True
    connector._prefix_matches = {}
    connector._read_complete_prefix = lambda index_key, plan, **kwargs: plan
    connector._prefix_publications = {}
    connector._hash_block_size = lambda: 2
    connector._prefix_policy = lambda: NS(alignment_tokens=4, terminal_position=lambda length: length - 1)
    index = connector._prefix_index_key
    connector._prefix_index_key = lambda base, view=None: index(base, view or connector._prefix_view)
    if legacy:
        connector._prefix_index_key = lambda *args: "oscar-kv-index-v2:legacy"
    req = NS(
        request_id="req",
        num_prompt_tokens=17,
        prompt_token_ids=list(range(17)),
        block_hashes=[b"x" * 32] * 7 + [DIGEST],
    )
    scheduler.requests = {"req": req}
    plan = Plan("req", 1, 0, 1, 16, (), "prefix/state/" + DIGEST.hex())
    connector.build_connector_meta = lambda output: NS(prefixes=(plan,), prefix_view=connector._prefix_view)
    connector.get_num_new_matched_tokens = lambda request, num_computed_tokens: (16, True)
    connector.update_connector_output = lambda connector_output: "done"
    connector.reset_cache = lambda: setattr(connector, "_prefix_view", "unique-private-id")
    layout = _sample_layout(offload=True)
    layout.update(engine_state_offload_tiers=True, engine_state_ssd=True, tp_size=2, mamba_cache_mode="align")
    layout["groups"].append(dict(group_idx=1, kind="mamba", block_size=2))
    layout["cache_geometry"]["hash_block_size"] = 2
    registry = install_engine_state(scheduler, layout, start_server=False)
    return registry, connector, req, plan


def test_oscar_is_opt_in_and_rejects_main_v2(monkeypatch):
    monkeypatch.delenv("KVCOMPASS_ALLOW_EXTERNAL_CONNECTOR", raising=False)
    with pytest.raises(ValueError, match="ALLOW_EXTERNAL"):
        setup(monkeypatch)
    monkeypatch.setenv("KVCOMPASS_ALLOW_EXTERNAL_CONNECTOR", "1")
    with pytest.raises(ValueError, match="de82d07"):
        setup(monkeypatch, legacy=True)


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setenv("KVCOMPASS_ALLOW_EXTERNAL_CONNECTOR", "1")
    return setup(monkeypatch)


def commit(c, plan):
    receipt = NS(
        index_key=c.index, plan=plan._replace(base_key=c.manifest["base_key"]), prefix_view=c._prefix_view
    )
    output = NS(kv_connector_worker_meta=NS(prefixes=[receipt]))
    assert c.update_connector_output(output) == "done"


def test_incomplete_tp_and_private_reset(engine):
    reg, c, req, plan = engine
    obs = reg.offload_tier_observer
    assert c.build_connector_meta(None).prefixes == (plan,)
    c._prefix_publications[c.index, c.manifest["base_key"]] = {0: object()}
    commit(c, plan)
    assert not obs.poll_once() and not c.calls
    c._prefix_publications.clear()
    commit(c, plan)
    assert not c.calls
    assert obs.poll_once() and obs.status()["confirmed"] == 1
    assert not reg.nodes
    c.reset_cache()
    assert not obs.snapshot(None)["rows"]
    c.index = c._prefix_index_key(plan.base_key)
    c.manifest.update(index_key=c.index, prefix_view=c._prefix_view)
    c.metadata_client = {c.index: c.manifest}
    c._prefix_matches["req"] = plan
    assert c.get_num_new_matched_tokens(req, 0) == (16, True)
    assert obs.poll_once()
    snapshot = obs.snapshot(None)
    assert not snapshot["shared"] and len(snapshot["rows"]) == 1


def test_already_present_manifest_skips_worker_save(engine):
    reg, c, req, plan = engine
    obs = reg.offload_tier_observer
    c._read_complete_prefix("wrong-key", plan)
    assert obs.stats["identity_mismatch"] == 1
    assert not obs.poll_once()
    c._read_complete_prefix(c.index, plan)
    assert obs.poll_once()
    assert obs.status()["confirmed"] == 1 and not c._prefix_publications
    assert not reg.nodes


def test_native_hash_root_change_fences_old_shared_scope(engine, monkeypatch):
    reg, c, req, plan = engine
    obs = reg.offload_tier_observer
    c.build_connector_meta(None)
    commit(c, plan)
    assert obs.poll_once()
    old = obs.snapshot(None)
    monkeypatch.setitem(sys.modules, "vllm.v1.core.kv_cache_utils", NS(NONE_HASH=b"new"))
    new = obs.snapshot(old["revision"])
    assert old["scope"] != new["scope"] and old["rows"] and not new["rows"]


def test_held_lease_ttl_unknown_and_authoritative_miss(engine):
    reg, c, req, plan = engine
    obs = reg.offload_tier_observer
    t = [1.0]
    obs.clock = lambda: t[0]
    c._prefix_matches["req"] = plan
    c.get_num_new_matched_tokens(req, 0)
    assert obs.poll_once()
    first = obs.snapshot(None)
    t[0] += obs.ttl / 2
    c.metadata_client = None
    assert obs.poll_once()
    assert obs.snapshot(None) == first
    t[0] += obs.ttl / 2
    assert not obs.snapshot(None)["rows"]
    c.metadata_client = {c.index: c.manifest}
    assert obs.poll_once()
    assert obs.status()["confirmed"] == 1
    t[0] += obs.ttl / 2
    c.metadata_client.clear()
    assert obs.poll_once()
    assert not obs.snapshot(None)["rows"]
    assert obs.status()["counters"]["missing"] == 1


def test_race_reset_and_observation_exception_do_not_break_native_calls(engine):
    reg, c, req, plan = engine
    obs = reg.offload_tier_observer
    c._prefix_matches["req"] = plan
    assert c.get_num_new_matched_tokens(req, 0) == (16, True)

    def reset_while_waiting(*args, **kwargs):
        c.reset_cache()
        return "hit", ()

    obs.reader.lookup = reset_while_waiting
    assert obs.poll_once()
    assert obs.stats["stale_results"] == 1 and not obs.snapshot(None)["rows"]
    req.block_hashes = []
    assert c.get_num_new_matched_tokens(req, 0) == (16, True)
    assert obs.stats["capture_errors"] == 1
    assert reg.error is None


@pytest.mark.parametrize("field", ["cache_salt", "mm_features", "lora_request", "skip_reading_prefix_cache"])
def test_ineligible_prompts_do_not_generate_shared_evidence(engine, field):
    reg, c, req, plan = engine
    setattr(req, field, True)
    c.build_connector_meta(None)
    commit(c, plan)
    assert not reg.offload_tier_observer.poll_once()
    assert not c.calls


async def test_idle_revision_restore_and_revoke(engine, cfg):
    reg, c, req, plan = engine
    cfg.engine_state_enabled = cfg.engine_state_offload = cfg.cpu_enabled = cfg.ssd_enabled = True
    cfg.cpu_scope = cfg.ssd_scope = "shared"
    cfg.gamma_ms_per_token = 0.01
    cfg.gamma_ssd_ms_per_token = 0.1
    cfg.cut_mode = "observed"

    class Client(DirectClient):
        async def call(self, body):
            reply = await super().call(body)
            return msgpack.unpackb(msgpack.packb(reply), raw=False)

    d = Discovery(cfg, ExactIndex(2), require_layout=True)
    sub = EngineStateSubscriber(cfg, d, 0, client=Client(reg))
    policy = RouterPolicy(cfg, d)
    await sub.restore()
    assert policy.lookup(req.prompt_token_ids)[0] == [0, 0]
    c.build_connector_meta(None)
    commit(c, plan)
    assert reg.offload_tier_observer.poll_once()
    assert reg.revision == 0
    await sub.poll()
    assert policy.lookup(req.prompt_token_ids) == ([16, 0], [DRAM, 0])
    await sub.poll()
    await sub.restore()
    assert policy.lookup(req.prompt_token_ids) == ([16, 0], [DRAM, 0])
    c.reset_cache()
    await sub.poll()
    assert policy.lookup(req.prompt_token_ids)[0] == [0, 0]


def test_warm_readiness_requires_fresh_real_checkpoint_and_shared_view(engine):
    reg, c, req, plan = engine
    obs = reg.offload_tier_observer

    def gate():
        row = dict(received_age_s=0, registry=dict(offload_tier_observer=obs.status()))
        status = dict(
            engine_state_offload_tiers=True,
            engine_progress=[row],
            cpu_scope="shared",
            engine_state_ssd=True,
            updated_at=time.time(),
        )
        return assess(status, require_oscar_checkpoints=True)["checks"]

    assert not gate()["oscar_verified_checkpoints"]
    c.build_connector_meta(None)
    commit(c, plan)
    obs.poll_once()
    assert gate()["oscar_verified_checkpoints"] and gate()["oscar_shared_view"]
    c.reset_cache()
    assert not gate()["oscar_shared_view"] and not gate()["oscar_verified_checkpoints"]
