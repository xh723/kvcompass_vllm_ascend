"""CPU tests for a single AscendStore lookup over sparse Mamba endpoints."""

from types import SimpleNamespace as NS

import pytest

from kvcompass_ascend.offload_lookup_guard import install_offload_lookup_guard


class AscendStoreConnector:
    def __init__(self, pool):
        self.connector_scheduler = pool


class Pool:
    """Equivalent scheduler branch with full attention and sparse joint checkpoints."""

    kv_role = "kv_both"
    backend_name = "memcache"
    use_eagle = use_hybrid = load_async = _discard_partial_chunks = True
    use_layerwise = False
    cacheable_group_ids = kv_cache_group_ids = (0, 1, 2, 3)

    def __init__(self, block):
        self.cache_transfer_granularity = self.lcm_block_size = block
        self.hash_block_size = block // 2
        self.load_specs, self.views, self.calls = {}, [], []
        # Last endpoint and an earlier checkpoint are present. Its immediate
        # predecessor is missing in just one group.
        self.endpoints = [set(range(1, 6)) for _ in self.kv_cache_group_ids]
        self.endpoints[3].remove(3)

    def lookup(self, length, hashes, local):
        self.calls.append((length, hashes, local))
        block = self.lcm_block_size
        return max((i * block for i in set.intersection(*self.endpoints) if i * block <= length), default=0)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        self.views.append(request)
        self.load_specs.pop(request.request_id, None)
        block = self.lcm_block_size
        length = len(request.prompt_token_ids)
        if self._discard_partial_chunks:
            length = length // block * block
        if length < block or num_computed_tokens >= length:
            return 0, False
        hit = self.lookup(length, request.block_hashes, num_computed_tokens)
        skip = hit
        if self.use_eagle and hit > (request.num_tokens - 1) // block * block:
            hit = max(num_computed_tokens, hit - block)
        if hit <= num_computed_tokens:
            return 0, False
        self.load_specs[request.request_id] = NS(
            vllm_cached_tokens=num_computed_tokens,
            kvpool_cached_tokens=hit,
            kvpool_store_skip_tokens=skip,
        )
        return hit - num_computed_tokens, self.load_async


def deployment(block=384, *, extra=0):
    pool = Pool(block)
    scheduler = NS(connector=AscendStoreConnector(pool))
    layout = dict(
        vllm_version="0.30.0+ascend",
        engine_state_offload=True,
        mamba_cache_mode="align",
        groups=[dict(group_idx=i, kind="mamba" if i else "full_attention") for i in pool.kv_cache_group_ids],
    )
    n = block * 4 + extra
    req = NS(
        request_id="r",
        prompt_token_ids=list(range(n)),
        num_tokens=n,
        block_hashes=list(range(n // pool.hash_block_size)),
    )
    return scheduler, layout, pool, req


@pytest.fixture(autouse=True)
def clear_env(monkeypatch):
    monkeypatch.delenv("KVCOMPASS_OFFLOAD_LOOKUP_GUARD", raising=False)


@pytest.mark.parametrize("block", [384, 896])
@pytest.mark.parametrize("hbm_blocks", [0, 1])
def test_queries_the_last_verified_joint_checkpoint_once(block, hbm_blocks):
    scheduler, layout, pool, req = deployment(block)
    hbm = hbm_blocks * block
    # Native selected the absent arithmetic predecessor.
    assert pool.get_num_new_matched_tokens(req, hbm) == (3 * block - hbm, True)
    assert pool.load_specs["r"].kvpool_store_skip_tokens == 4 * block
    pool.calls.clear()

    stats = install_offload_lookup_guard(scheduler, layout)
    assert stats["applied"] and install_offload_lookup_guard(scheduler, layout) is stats
    assert pool.get_num_new_matched_tokens(req, hbm) == (2 * block - hbm, True)
    assert pool.calls == [(3 * block, req.block_hashes[:6], hbm)]
    spec = pool.load_specs["r"]
    assert spec.vllm_cached_tokens == hbm
    assert spec.kvpool_cached_tokens == spec.kvpool_store_skip_tokens == 2 * block
    assert pool.views[-1].prompt_token_ids[:] == req.prompt_token_ids[: 3 * block]
    assert pool.views[-1].prompt_token_ids[-1] == req.prompt_token_ids[3 * block - 1]
    assert pool.views[-1].num_tokens == req.num_tokens == len(req.prompt_token_ids) == 4 * block
    assert req.block_hashes == list(range(8))
    assert stats["capped_requests"] == stats["guarded_loads"] == 1

    # A valid immediate predecessor must not get trimmed twice.
    pool.endpoints[3].add(3)
    assert pool.get_num_new_matched_tokens(req, hbm) == (3 * block - hbm, True)


def test_no_legal_hit_and_hbm_only_retries_clear_stale_plans():
    scheduler, layout, pool, req = deployment()
    stats = install_offload_lookup_guard(scheduler, layout)
    pool.load_specs["r"] = "old"
    pool.endpoints[1] = {4}
    assert pool.get_num_new_matched_tokens(req, 0) == (0, False)
    assert not pool.load_specs
    pool.load_specs["r"] = "old"
    assert pool.get_num_new_matched_tokens(req, 3 * 384) == (0, False)
    assert not pool.load_specs and len(pool.calls) == 1
    req.prompt_token_ids = req.prompt_token_ids[:384]
    req.num_tokens = 384
    assert pool.get_num_new_matched_tokens(req, 0) == (0, False)
    assert len(pool.calls) == 1 and stats["local_only"] == 2


@pytest.mark.parametrize("extra,output", [(1, 0), (128, 0), (0, 1), (0, 512)])
def test_natural_partial_boundary_or_preempted_request_preserves_native_input(extra, output):
    scheduler, layout, pool, req = deployment(extra=extra)
    req.num_tokens += output
    stats = install_offload_lookup_guard(scheduler, layout)
    assert pool.get_num_new_matched_tokens(req, 384) == (3 * 384, True)
    assert pool.views == [req] and pool.views[0] is req
    assert pool.calls == [(4 * 384, req.block_hashes, 384)]
    assert stats["capped_requests"] == 0


def test_inconsistent_worker_response_cannot_authorize_an_unverified_plan():
    scheduler, layout, pool, req = deployment()
    stats = install_offload_lookup_guard(scheduler, layout)
    pool.lookup = lambda *args: req.num_tokens
    assert pool.get_num_new_matched_tokens(req, 0) == (0, False)
    assert not pool.load_specs and stats["rejected_plans"] == 1


def test_aligned_lookup_never_copies_the_prompt():
    scheduler, layout, pool, req = deployment()

    class NoRead(list):
        def __getitem__(self, item):
            pytest.fail("lookup should read length only")

    req.prompt_token_ids = NoRead(req.prompt_token_ids)
    install_offload_lookup_guard(scheduler, layout)
    assert pool.get_num_new_matched_tokens(req, 0) == (2 * 384, True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("use_layerwise", True),
        ("backend_name", "mooncake"),
        ("load_async", False),
        ("use_hybrid", False),
        ("use_eagle", False),
        ("cacheable_group_ids", [0, 1]),
    ],
)
def test_no_patch_for_other_paths(field, value):
    scheduler, layout, pool, _ = deployment()
    setattr(pool, field, value)
    assert not install_offload_lookup_guard(scheduler, layout)["applied"]
    assert "get_num_new_matched_tokens" not in vars(pool)


def test_layout_and_opt_out(monkeypatch):
    scheduler, layout, pool, _ = deployment()
    for update in (
        {"vllm_version": "0.23.0"},
        {"mamba_cache_mode": "none"},
        {"groups": [{"group_idx": 0, "kind": "full_attention"}]},
    ):
        assert not install_offload_lookup_guard(scheduler, {**layout, **update})["applied"]
    monkeypatch.setenv("KVCOMPASS_OFFLOAD_LOOKUP_GUARD", "0")
    assert not install_offload_lookup_guard(scheduler, layout)["applied"]
    monkeypatch.setenv("KVCOMPASS_OFFLOAD_LOOKUP_GUARD", "invalid")
    assert not install_offload_lookup_guard(None, {})["applied"]
    with pytest.raises(ValueError, match="must be 0/1"):
        install_offload_lookup_guard(scheduler, layout)
    assert "get_num_new_matched_tokens" not in vars(pool)


def test_bad_geometry_fails_before_installation():
    scheduler, layout, pool, _ = deployment()
    pool.hash_block_size = 7
    with pytest.raises(ValueError, match="lookup contract"):
        install_offload_lookup_guard(scheduler, layout)
    assert "get_num_new_matched_tokens" not in vars(pool)
