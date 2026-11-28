import pytest

from kvcompass_ascend.config import Config
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import ExactIndex


@pytest.fixture
def cfg():
    return Config(
        workers=2,
        group_modes={0: "full", 1: "checkpoint"},
        cuts=[2, 4, 8],
        affinity_enabled=True,
        beta_ms_per_token=[1.0, 1.0],
        network_ms=[0.0, 0.0],
        engine_state_enabled=False,  # These protocol fixtures explicitly exercise the legacy stream.
    )


@pytest.fixture
def discovery(cfg):
    return Discovery(cfg, ExactIndex(cfg.workers))


def store(hashes=(10, 20), tokens=(1, 2, 3, 4), group=0, parent=None, size=2, medium="GPU", **kw):
    return {
        "type": "BlockStored",
        "block_hashes": list(hashes),
        "token_ids": list(tokens),
        "group_idx": group,
        "parent_block_hash": parent,
        "block_size": size,
        "medium": medium,
        "lora_id": None,
        "lora_name": None,
        **kw,
    }


def remove(hashes, group=0, medium="GPU"):
    return {"type": "BlockRemoved", "block_hashes": list(hashes), "group_idx": group, "medium": medium}
