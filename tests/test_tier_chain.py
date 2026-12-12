"""AscendStore can append a store suffix only to one joint HBM hit."""

from conftest import remove, store

from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_subscriber import add_descriptor, commit_snapshot
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import DRAM, NONE, ExactIndex, prefix_keys
from kvcompass_ascend.policy import RouterPolicy

ZERO = (0, 0, 0)


def directory(groups=None, *, cpu_scope="shared", ssd_scope="shared", fixed=None):
    cfg = Config(
        workers=2,
        group_modes=groups or {0: "full"},
        cuts=fixed or [4, 8, 12],
        cut_mode="fixed" if fixed else "observed",
        affinity_enabled=True,
        cpu_enabled=True,
        cpu_scope=cpu_scope,
        ssd_enabled=True,
        ssd_scope=ssd_scope,
        engine_state_offload=True,
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
        gamma_ms_per_token=0.002,
        gamma_ssd_ms_per_token=0.02,
    )
    cfg.validate()
    result = Discovery(cfg, ExactIndex(2))
    result.heartbeat(0)
    result.heartbeat(1)
    return result


def put(d, rank, medium, start, end, *, group=0, size=4):
    d.apply(
        rank,
        store(
            hashes=range(start + size, end + 1, size),
            tokens=range(start, end),
            parent=start or None,
            group=group,
            size=size,
            medium=medium,
        ),
    )


def segments(d, length=13):
    keys = prefix_keys(list(range(length)), d.query_cuts(length), d.cfg.namespace)
    return d.tier_segments(keys)


def test_gpu_island_after_external_block_cannot_extend_the_prefix():
    d = directory()
    put(d, 0, "CPU", 0, 4)
    put(d, 0, "GPU", 4, 8)
    put(d, 0, "SSD", 8, 12)
    assert RouterPolicy(d.cfg, d).lookup(list(range(13))) == ([4, 4], [DRAM, DRAM])
    assert segments(d)[12] == [ZERO, ZERO]
    key = prefix_keys(list(range(8)), [8], d.cfg.namespace)[8]
    assert d.index.lookup(key) == NONE
    # The island is usable only while the external copy itself exists.
    put(d, 0, "CPU", 4, 8)
    assert segments(d)[12] == [(0, 8, 4)] * 2
    d.apply(0, remove([8], medium="CPU"))
    assert segments(d)[12] == [ZERO, ZERO]


def test_shared_suffix_can_extend_other_rank_local_hit_only_with_contiguous_coverage():
    d = directory()
    put(d, 0, "GPU", 0, 4)
    put(d, 1, "GPU", 0, 4)
    put(d, 1, "CPU", 4, 8)
    put(d, 0, "SSD", 8, 12)
    # Resolve the missing 8-token descriptor on rank 0 without retaining its tensor.
    put(d, 0, "GPU", 4, 8)
    d.apply(0, remove([8]))
    d.apply(1, remove([4]))
    assert segments(d)[12] == [(4, 4, 4), ZERO]
    put(d, 0, "CPU", 0, 4)
    assert segments(d)[12] == [(4, 4, 4), (0, 8, 4)]
    d.ranks[1].recovering = True
    assert segments(d)[12] == [ZERO, ZERO]
    d.heartbeat(1)
    d.apply(1, {"type": "AllBlocksCleared", "medium": "CPU"})
    assert segments(d)[12] == [ZERO, ZERO]
    assert not d.ranks[1].external_depths


def test_joint_hbm_boundary_required_and_sparse_checkpoint_is_terminal_only():
    d = directory({0: "full", 1: "checkpoint", 2: "checkpoint"})
    put(d, 0, "GPU", 0, 4)
    put(d, 0, "CPU", 4, 12)
    put(d, 0, "CPU", 0, 12, group=1, size=12)
    put(d, 0, "SSD", 0, 12, group=2, size=12)
    # HBM has no jointly valid checkpoint at depth 4.
    assert segments(d)[12] == [ZERO, ZERO]
    for g in (1, 2):
        put(d, 0, "GPU", 0, 4, group=g)
    assert segments(d)[12] == [(4, 4, 4), ZERO]
    # A local-only checkpoint cannot complete an external endpoint.
    put(d, 0, "GPU", 0, 12, group=2, size=12)
    d.apply(0, remove([12], group=2, medium="SSD"))
    assert segments(d)[12] == [ZERO, ZERO]
    put(d, 0, "CPU", 0, 12, group=2, size=12)
    assert segments(d)[12] == [(4, 8, 0), ZERO]
    d.apply(0, remove([4], group=1))
    assert segments(d)[12] == [ZERO, ZERO]


def test_sparse_ssd_state_at_a_shallow_cut_does_not_charge_a_deeper_dram_checkpoint():
    d = directory({0: "full", 1: "checkpoint"})
    put(d, 0, "CPU", 0, 12)
    put(d, 0, "SSD", 0, 8, group=1, size=8)
    put(d, 0, "CPU", 8, 12, group=1)
    assert segments(d)[8] == [(0, 4, 4)] * 2
    assert segments(d)[12] == [(0, 12, 0)] * 2


def test_fixed_candidates_keep_hidden_dependencies_and_no_private_dram_leak():
    d = directory(cpu_scope="per_rank", fixed=[12])
    put(d, 0, "GPU", 0, 4)
    put(d, 0, "CPU", 0, 8)
    put(d, 0, "SSD", 0, 12)
    assert segments(d) == {12: [(4, 4, 4), (0, 0, 12)]}
    d.apply(0, remove([8], medium="SSD"))
    assert segments(d) == {12: [(4, 4, 4), ZERO]}
    assert segments(d, length=12) == {}


def test_local_attachment_must_obey_contract_hit_alignment():
    d = directory()
    d.ranks[0].contract = {"geometry": {"hit_alignment_tokens": 8}}
    put(d, 0, "GPU", 0, 4)
    put(d, 0, "CPU", 4, 12)
    assert segments(d)[12] == [ZERO, ZERO]
    put(d, 0, "GPU", 4, 8)
    assert segments(d)[12] == [(8, 4, 0), ZERO]


def test_offload_with_rank_local_dram_alone_also_rejects_a_gpu_island():
    cfg = directory(cpu_scope="per_rank", ssd_scope="per_rank").cfg
    cfg.ssd_enabled = False
    cfg.validate()
    d = Discovery(cfg, ExactIndex(2))
    d.heartbeat(0)
    d.heartbeat(1)
    put(d, 0, "CPU", 0, 4)
    put(d, 0, "GPU", 4, 8)
    assert RouterPolicy(cfg, d).lookup(list(range(9))) == ([4, 0], [DRAM, NONE])


def test_multiple_full_groups_require_joint_coverage_and_price_overlaps_once():
    d = directory({0: "full", 1: "full"})
    put(d, 0, "SSD", 0, 4, size=2)
    put(d, 0, "CPU", 4, 8, size=2)
    put(d, 0, "SSD", 8, 12, size=2)
    put(d, 0, "CPU", 0, 6, group=1, size=6)
    put(d, 0, "SSD", 6, 12, group=1, size=6)
    assert segments(d)[12] == [(0, 2, 10)] * 2
    d.apply(0, remove([6], group=1, medium="CPU"))
    assert segments(d)[12] == [ZERO, ZERO]


def test_external_edges_are_replaced_with_snapshot_and_discarded_with_epoch():
    d, staging = directory(), directory()
    put(d, 0, "CPU", 0, 12)
    for block, parent, media in ((8, 4, ["SSD"]), (4, None, ["GPU"])):
        add_descriptor(
            staging,
            0,
            dict(group=0, hash=block, parent=parent, tokens=list(range(block - 4, block)), media=media),
        )
    commit_snapshot(d, staging, 0)
    d.heartbeat(0)
    assert segments(d) == {4: [(4, 0, 0), ZERO], 8: [(4, 0, 4), ZERO]}
    d.clear_rank(0)
    assert not d.query_cuts(13)
