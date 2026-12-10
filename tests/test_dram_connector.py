"""Exercise vLLM Ascend 0.30 (#51718) KV cache geometry with an in-memory DMA stand-in."""

import importlib
import math
import sys
from types import SimpleNamespace as NS

import pytest


class Storage(bytearray):
    def data_ptr(self):
        return id(self)

    def nbytes(self):
        return len(self)


class Tensor:
    device = "npu:0"

    def __init__(self, storage=None, shape=(0,), offset=0, element_bytes=1, strides=None):
        self.storage = storage
        self.shape = tuple(shape)
        self.offset = offset
        self.element_bytes = element_bytes
        if strides is None:
            computed = []
            running = 1
            for dim in reversed(self.shape):
                computed.append(running)
                running *= dim
            self._strides = tuple(reversed(computed))
        else:
            self._strides = tuple(strides)

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        return math.prod(self.shape) if self.shape else 0

    def stride(self, axis=None):
        return self._strides if axis is None else self._strides[axis]

    def is_contiguous(self):
        expected = 1
        for size, s in zip(reversed(self.shape), reversed(self._strides)):
            if size > 1 and s != expected:
                return False
            expected *= size
        return True

    def element_size(self):
        return self.element_bytes

    def storage_offset(self):
        return self.offset

    def untyped_storage(self):
        return self.storage

    def unbind(self, axis=0):
        assert axis == 0
        return tuple(
            Tensor(
                self.storage,
                self.shape[1:],
                offset=self.offset + i * self._strides[0],
                element_bytes=self.element_bytes,
                strides=self._strides[1:],
            )
            for i in range(self.shape[0])
        )

    def set_(self, storage, offset, shape, stride):
        assert stride == (shape[1], 1)
        return Tensor(storage, shape, offset, element_bytes=1, strides=stride)

    def copy_row(self, index, source, source_index):
        size = self.shape[1]
        assert source.shape[1] == size
        dst, src = self.offset + index * size, source.offset + source_index * size
        self.storage[dst : dst + size] = source.storage[src : src + size]


class Worker:
    def __init__(self, vllm_config, kv_cache_config, cpu_capacity_bytes):
        self.kv_cache_config = kv_cache_config
        self.cpu_capacity_bytes = cpu_capacity_bytes
        self._backend = NS(init=lambda *args: None)


@pytest.fixture
def connector_module(monkeypatch):
    def derive(config, capacity):
        total = config.kv_cache_tensors[0].size
        return NS(num_blocks=max(1, config.num_blocks * capacity // total))

    class NativeConnector:
        def __init__(self, vllm_config, role, kv_cache_config):
            self.scheduler_manager = object() if role == "scheduler" else None
            self.worker_handler = NS(cpu_capacity_bytes=57) if role == "worker" else None

    ascend_connector = (
        "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.simple_cpu_offload_connector"
    )
    ascend_worker = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.worker"
    modules = {
        "torch": NS(
            Tensor=Tensor,
            int8=object(),
            npu=NS(Stream=object),
            empty=lambda *args, **kwargs: Tensor(),
            zeros=lambda shape, **kwargs: Tensor(Storage(shape[0] * shape[1]), shape),
        ),
        "vllm": NS(__version__="0.30.0+empty"),
        "vllm.distributed.kv_transfer.kv_connector.v1.base": NS(
            KVConnectorRole=NS(WORKER="worker", SCHEDULER="scheduler")
        ),
        "vllm.utils.platform_utils": NS(is_pin_memory_available=lambda: False),
        "vllm.v1.simple_kv_offload.manager": NS(SimpleCPUOffloadScheduler=NS(_derive_cpu_config=derive)),
        ascend_connector: NS(AscendSimpleCPUOffloadConnector=NativeConnector),
        ascend_worker: NS(SimpleCPUOffloadNPUWorker=Worker),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    name = "kvcompass_ascend.dram_connector"
    monkeypatch.delitem(sys.modules, name, raising=False)
    try:
        yield importlib.import_module(name)
    finally:
        sys.modules.pop(name, None)


def hybrid_030_overlaid_pages():
    """vLLM 0.30 (#51718) hybrid layout: Attention & Mamba overlay one shared backing.

    - 4 scheduler blocks, 16-byte common page_size_bytes, 4-byte leading alignment.
    - Group 0 Attention: block-interleaved non-contiguous K/V with 4 kernel rows per block
      (each kernel row has K=2B, V=2B -> row stride=4B -> 4 rows * 4B = 16B/block).
    - Group 1 Mamba: page-strided non-contiguous conv (4B) + ssm (8B) + 4B pad per 16B page.
    """
    align = 4
    num_blocks = 4
    page_bytes = 16
    storage = Storage(range(align + num_blocks * page_bytes + 8))

    # Interleaved K/V: stride=(4, 1) in 1-byte elements, K at align+0, V at align+2.
    k = Tensor(storage, (num_blocks * 4, 2), offset=align, element_bytes=1, strides=(4, 1))
    v = Tensor(storage, (num_blocks * 4, 2), offset=align + 2, element_bytes=1, strides=(4, 1))
    assert not k.is_contiguous() and not v.is_contiguous()

    # Page-strided Mamba: conv (2 x int16 = 4B) at align+0, ssm (2 x int32 = 8B) at align+4.
    conv = Tensor(storage, (num_blocks, 2), offset=align // 2, element_bytes=2, strides=(page_bytes // 2, 1))
    ssm = Tensor(
        storage, (num_blocks, 2), offset=(align + 4) // 4, element_bytes=4, strides=(page_bytes // 4, 1)
    )
    assert not conv.is_contiguous() and not ssm.is_contiguous()

    caches = {"attention.0": (k, v), "mamba.0": [conv, ssm]}
    attn_spec = NS(page_size_bytes=page_bytes, unpadded_page_size_bytes=page_bytes)
    mamba_spec = NS(page_size_bytes=page_bytes, shapes=((2,), (2,)))
    config = NS(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            NS(
                size=num_blocks * page_bytes,
                layers=["attention.0"],
                layer_stride=num_blocks * page_bytes,
                block_stride=page_bytes,
                offset=0,
            ),
            NS(
                size=num_blocks * page_bytes,
                layers=["mamba.0"],
                layer_stride=num_blocks * page_bytes,
                block_stride=page_bytes,
                offset=0,
            ),
        ],
        kv_cache_groups=[
            NS(kv_cache_spec=attn_spec, layer_names=["attention.0"]),
            NS(kv_cache_spec=mamba_spec, layer_names=["mamba.0"]),
        ],
    )
    return storage, caches, config


def test_hybrid_030_overlaid_noncontiguous_pages_deduplicate_and_round_trip(connector_module):
    storage, caches, config = hybrid_030_overlaid_pages()
    connector = connector_module.KVCompassCPUOffloadConnector(None, "worker", config)
    worker = connector.worker_handler
    worker.register_kv_caches(caches)

    # 57 bytes capacity with 64-byte GPU pool (4 blocks * 16B) -> 4 * 57 // 64 == 3 CPU blocks.
    assert worker.num_cpu_blocks == 3
    assert [view.shape for view in worker.gpu_kv_caches.values()] == [(4, 16)]
    assert [view.offset for view in worker.gpu_kv_caches.values()] == [4]

    expected = bytearray(storage)
    expected[4 + 3 * 16 : 4 + 4 * 16] = storage[4 + 2 * 16 : 4 + 3 * 16]
    gpu = worker.gpu_kv_caches["0"]
    cpu = worker.cpu_kv_caches["0"]
    cpu.copy_row(1, gpu, 2)
    gpu.copy_row(3, cpu, 1)
    assert storage == expected


def test_separate_kv_storages_with_kernel_subblocks(connector_module):
    k_storage = Storage(range(40))
    v_storage = Storage(range(100, 140))
    # 4 scheduler blocks, 2 kernel rows per block, 4 bytes per kernel row -> 8B K + 8B V = 16B/block.
    k = Tensor(k_storage, (8, 4), offset=4, element_bytes=1)
    v = Tensor(v_storage, (8, 4), offset=4, element_bytes=1)
    spec = NS(page_size_bytes=16, unpadded_page_size_bytes=16)
    config = NS(
        num_blocks=4,
        kv_cache_tensors=[
            NS(size=4 * 16, layers=["attn.0"], layer_stride=4 * 16, block_stride=16, offset=0)
        ],
        kv_cache_groups=[NS(kv_cache_spec=spec, layer_names=["attn.0"])],
    )
    connector = connector_module.KVCompassCPUOffloadConnector(None, "worker", config)
    worker = connector.worker_handler
    worker.register_kv_caches({"attn.0": (k, v)})
    assert worker.num_cpu_blocks == 3
    assert sorted(view.shape for view in worker.gpu_kv_caches.values()) == [(4, 8), (4, 8)]


def test_padding_and_scheduler_role(connector_module):
    config = NS(
        num_blocks=4,
        kv_cache_tensors=[NS(size=40, layers=["attention"], layer_stride=40, block_stride=10, offset=0)],
        kv_cache_groups=[NS(kv_cache_spec=NS(page_size_bytes=10), layer_names=["attention"])],
    )
    connector = connector_module.KVCompassCPUOffloadConnector(None, "worker", config)
    worker = connector.worker_handler
    worker.register_kv_caches({"attention": (Tensor(Storage(20), (4, 5)),)})
    assert worker.num_cpu_blocks == 5
    assert worker.cpu_kv_caches["0"].shape == (5, 5)
    scheduler = connector_module.KVCompassCPUOffloadConnector(None, "scheduler", config)
    assert scheduler.scheduler_manager is not None and scheduler.worker_handler is None


def test_rejects_wrong_vllm_version(connector_module, monkeypatch):
    monkeypatch.setattr(sys.modules["vllm"], "__version__", "0.23.0")
    with pytest.raises(ValueError, match="vLLM 0.30.0"):
        connector_module.KVCompassCPUOffloadConnector(None, "worker", None)
    monkeypatch.setattr(sys.modules["vllm"], "__version__", "0.31.2+ascend")
    connector = connector_module.KVCompassCPUOffloadConnector(None, "worker", None)
    assert connector.worker_handler is not None


def test_rejects_legacy_shared_by_without_layers(connector_module):
    config = NS(
        num_blocks=4,
        kv_cache_tensors=[NS(size=40, shared_by=["attention"])],
        kv_cache_groups=[NS(kv_cache_spec=NS(page_size_bytes=10), layer_names=["attention"])],
    )
    with pytest.raises(ValueError, match="KVCacheTensor.layers"):
        connector_module._block_views({"attention": (Tensor(Storage(40), (4, 10)),)}, config)


def test_rejects_incompatible_overlay_and_out_of_bounds(connector_module):
    storage, caches, config = hybrid_030_overlaid_pages()
    # Shift Mamba conv offset by +2B so its block 0 starts at 6 instead of 4 -> overlaps Attention.
    caches["mamba.0"][0].offset += 1
    with pytest.raises(ValueError, match="overlap"):
        connector_module._block_views(caches, config)

    _, caches2, config2 = hybrid_030_overlaid_pages()
    caches2["attention.0"][0].offset = 200
    with pytest.raises(ValueError, match="exceeds storage"):
        connector_module._block_views(caches2, config2)


def test_scheduler_role_backfills_ascend_hybrid_coordinator_contract(connector_module, monkeypatch):
    class AscendHybridKVCacheCoordinator:
        def __init__(self, *, allow_partial_hash_hits=True):
            self.allow_partial_hash_hits = allow_partial_hash_hits
            self.enable_partial_hash_hits = True
            self.hash_block_size = 128
            self.scheduler_block_size = 1024
            self.lcm_block_size = 1024
            self.tail_pool_alignment = 1
            self.single_type_managers = (
                NS(block_size=1024, cache_hit_alignment_tokens=128),
                NS(block_size=1024, cache_hit_alignment_tokens=128),
            )

        @property
        def _cache_hit_alignment_tokens(self):
            return self.hash_block_size if self.enable_partial_hash_hits else self.scheduler_block_size

    patch_mod = NS(AscendHybridKVCacheCoordinator=AscendHybridKVCacheCoordinator)
    monkeypatch.setitem(sys.modules, "vllm_ascend.patch.platform.patch_kv_cache_coordinator", patch_mod)
    monkeypatch.setitem(sys.modules, "vllm_ascend.patch.platform", NS(patch_kv_cache_coordinator=patch_mod))

    connector_module.KVCompassCPUOffloadConnector(None, "scheduler", None)
    # Idempotent on repeated scheduler construction.
    connector_module.KVCompassCPUOffloadConnector(None, "scheduler", None)

    eager = AscendHybridKVCacheCoordinator(allow_partial_hash_hits=True)
    assert eager.group_block_sizes == (1024, 1024)
    assert eager.enable_partial_hash_hits is True

    lazy = AscendHybridKVCacheCoordinator(allow_partial_hash_hits=False)
    assert lazy.group_block_sizes == (1024, 1024)
    assert lazy.enable_partial_hash_hits is False
    assert all(m.cache_hit_alignment_tokens == 1024 for m in lazy.single_type_managers)


def test_dram_connector_uses_vllm_logger_namespace(connector_module):
    assert connector_module.logger.name == "vllm.kvcompass_ascend.dram_connector"
