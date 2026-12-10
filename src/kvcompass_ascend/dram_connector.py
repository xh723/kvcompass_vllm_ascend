"""Preserve the physical KV pages used by Ascend 0.30 CPU offload."""

import math
from functools import wraps
from logging import getLogger

import torch
import vllm
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.simple_cpu_offload_connector import (
    AscendSimpleCPUOffloadConnector,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.worker import (
    SimpleCPUOffloadNPUWorker,
)

logger = getLogger("vllm.kvcompass_ascend.dram_connector")


def _layer_specs(config):
    specs = {}
    for group in config.kv_cache_groups:
        spec = group.kv_cache_spec
        per_layer = getattr(spec, "kv_cache_specs", {})
        for name in group.layer_names:
            specs[name] = per_layer.get(name, spec)
    return specs


def _allocation_descriptors(config, specs):
    descriptors = {}
    for allocation in config.kv_cache_tensors:
        if getattr(allocation, "host_resident", False):
            raise ValueError("Ascend DRAM offload does not support host-resident KV groups")
        layers = getattr(allocation, "layers", None)
        if not isinstance(layers, (list, tuple)) or not layers:
            raise ValueError("Ascend 0.30 DRAM offload requires KVCacheTensor.layers")
        block_stride = getattr(allocation, "block_stride", None)
        if type(block_stride) is not int or block_stride <= 0:
            raise ValueError("Ascend 0.30 DRAM offload requires positive KVCacheTensor.block_stride")
        if allocation.size < config.num_blocks * block_stride:
            raise ValueError("Ascend DRAM allocation is smaller than num_blocks * block_stride")
        for name in layers:
            if name not in specs:
                raise ValueError(f"Ascend DRAM allocation names unknown layer: {name}")
            if block_stride < specs[name].page_size_bytes:
                raise ValueError(f"Ascend DRAM block_stride is smaller than page_size_bytes for {name}")
            descriptors[name] = allocation
    return descriptors


def _inner_contiguous(tensor):
    if tensor.ndim <= 1:
        return True
    strides = tensor.stride() if callable(getattr(tensor, "stride", None)) else None
    if not isinstance(strides, tuple):
        return tensor.is_contiguous()
    expected = 1
    for size, stride in zip(reversed(tensor.shape[1:]), reversed(strides[1:])):
        if size > 1 and stride != expected:
            return False
        expected *= size
    return True


def _rows_per_block(tensors, spec, num_blocks, name):
    item_bytes = [math.prod(tensor.shape[1:]) * tensor.element_size() for tensor in tensors]
    if any(size <= 0 for size in item_bytes):
        raise ValueError(f"Empty Ascend DRAM cache view for {name}")
    # Mamba layers store one recurrent state row per scheduler block.
    if getattr(spec, "shapes", None) is not None:
        rows = 1
    else:
        unpadded = getattr(spec, "unpadded_page_size_bytes", None)
        total_item_bytes = sum(item_bytes)
        if type(unpadded) is int and unpadded > 0 and unpadded % total_item_bytes == 0:
            rows = unpadded // total_item_bytes
        else:
            first_dim = tensors[0].shape[0]
            rows, remainder = divmod(first_dim, num_blocks)
            if remainder or rows <= 0:
                raise ValueError(f"Unsupported Ascend DRAM block axis for {name}: {tuple(tensors[0].shape)}")
    for tensor in tensors:
        physical_blocks, remainder = divmod(tensor.shape[0], rows)
        if remainder or physical_blocks < num_blocks:
            raise ValueError(f"Unsupported Ascend DRAM block axis for {name}: {tuple(tensor.shape)}")
    return rows, item_bytes


def _flatten_layer_tensors(value, num_blocks, name):
    if isinstance(value, torch.Tensor):
        if value.ndim >= 2 and value.shape[0] < num_blocks and value.shape[1] >= num_blocks:
            value = value.unbind(0)
        else:
            value = (value,)
    if not isinstance(value, (tuple, list)) or not value:
        raise ValueError(f"Unsupported Ascend DRAM cache entry for {name}")
    for tensor in value:
        if not isinstance(tensor, torch.Tensor) or tensor.ndim < 1 or not tensor.numel():
            raise ValueError(f"Unsupported Ascend DRAM cache view for {name}")
    return tuple(value)


def _block_views(kv_caches, config):
    """Map each scheduler block ID to all its distinct physical byte segments."""
    specs = _layer_specs(config)
    descriptors = _allocation_descriptors(config, specs)
    missing = descriptors.keys() - kv_caches.keys()
    if missing:
        raise ValueError(f"Ascend DRAM caches are missing allocated layers: {sorted(missing)}")

    geometries = {}
    device = None
    for name, descriptor in descriptors.items():
        spec = specs[name]
        tensors = _flatten_layer_tensors(kv_caches[name], config.num_blocks, name)
        for tensor in tensors:
            if device is None:
                device = tensor.device
            if tensor.device != device:
                raise ValueError("Ascend DRAM cache views span multiple devices")
            if not _inner_contiguous(tensor):
                raise ValueError(f"Unsupported non-contiguous inner Ascend DRAM view for {name}")

        rows, item_bytes = _rows_per_block(tensors, spec, config.num_blocks, name)
        if all(tensor.is_contiguous() for tensor in tensors):
            for tensor in tensors:
                element_bytes = tensor.element_size()
                page_bytes = rows * tensor.stride(0) * element_bytes
                offset = tensor.storage_offset() * element_bytes
                storage = tensor.untyped_storage()
                end = offset + page_bytes * config.num_blocks
                if page_bytes <= 0 or offset < 0 or end > storage.nbytes():
                    raise ValueError(f"Ascend DRAM cache view exceeds storage for {name}")
                geometries[(storage.data_ptr(), offset, page_bytes)] = storage
        else:
            # vLLM 0.30 hybrid Attention (block-interleaved K/V) and Mamba
            # (page-strided conv/ssm) share one backing per layer with uniform
            # block_stride; coalesce all constituent tensors into one page view
            # so overlaid hybrid groups deduplicate cleanly.
            storages = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage() for tensor in tensors}
            if len(storages) != 1:
                raise ValueError(f"Non-contiguous Ascend DRAM views span multiple storages for {name}")
            ptr, storage = next(iter(storages.items()))
            block_strides = {rows * tensor.stride(0) * tensor.element_size() for tensor in tensors}
            if len(block_strides) != 1:
                raise ValueError(f"Non-contiguous Ascend DRAM views disagree on block stride for {name}")
            page_bytes = next(iter(block_strides))
            if page_bytes != descriptor.block_stride:
                raise ValueError(
                    f"Ascend DRAM page stride {page_bytes} differs from descriptor block_stride "
                    f"{descriptor.block_stride} for {name}"
                )
            starts, ends = [], []
            for tensor, elem_bytes_per_row in zip(tensors, item_bytes):
                el = tensor.element_size()
                row_stride = tensor.stride(0) * el
                if row_stride < elem_bytes_per_row:
                    raise ValueError(f"Ascend DRAM rows overlap in storage for {name}")
                start = tensor.storage_offset() * el
                starts.append(start)
                ends.append(start + (rows - 1) * row_stride + elem_bytes_per_row)
            offset = min(starts)
            block0_span = max(ends) - offset
            end = offset + page_bytes * config.num_blocks
            if block0_span > page_bytes or offset < 0 or end > storage.nbytes():
                raise ValueError(f"Ascend DRAM cache view exceeds storage or block stride for {name}")
            geometries[(ptr, offset, page_bytes)] = storage

    if not geometries:
        raise ValueError("No Ascend cache block views for DRAM offload")

    views = {}
    previous_ptr, previous_end = None, 0
    for (ptr, offset, page_bytes), storage in sorted(geometries.items()):
        if ptr == previous_ptr and offset < previous_end:
            raise ValueError("Ascend DRAM cache views overlap with different block geometry")
        previous_ptr, previous_end = ptr, offset + page_bytes * config.num_blocks
        name = str(len(views))
        views[name] = torch.empty(0, dtype=torch.int8, device=device).set_(
            storage, offset, (config.num_blocks, page_bytes), (page_bytes, 1)
        )
    return device, views


class _AscendDRAMWorker(SimpleCPUOffloadNPUWorker):
    def register_kv_caches(self, kv_caches):
        config = self.kv_cache_config
        if config is None or not config.kv_cache_tensors:
            raise ValueError("Ascend DRAM offload requires a KV cache configuration")
        device, npu_caches = _block_views(kv_caches, config)
        page_bytes = sum(t.shape[1] for t in npu_caches.values())
        # vLLM 0.30 (#51718): every KVCacheTensor describes placement in one shared
        # backing allocation, so kv_cache_tensors[0].size is the total GPU KV pool.
        reserved_bytes = config.kv_cache_tensors[0].size
        if page_bytes * config.num_blocks > reserved_bytes:
            raise ValueError("Ascend DRAM copy views exceed the scheduler's cache reservation")
        cpu_blocks = SimpleCPUOffloadScheduler._derive_cpu_config(config, self.cpu_capacity_bytes).num_blocks
        if page_bytes * cpu_blocks > self.cpu_capacity_bytes:
            raise ValueError("Ascend DRAM budget cannot hold a cache block")
        pin_memory = is_pin_memory_available()
        if not pin_memory:
            logger.warning("Pinned host memory is unavailable for Ascend DRAM offload")
        self.gpu_kv_caches = npu_caches
        self.cpu_kv_caches = {
            name: torch.zeros(
                (cpu_blocks, view.shape[1]), dtype=torch.int8, device="cpu", pin_memory=pin_memory,
            )
            for name, view in npu_caches.items()
        }
        self.device = device
        self.num_cpu_blocks = cpu_blocks
        self.load_stream = torch.npu.Stream()
        self.store_stream = torch.npu.Stream()
        self._backend.init(npu_caches, self.cpu_kv_caches, device, self.load_stream, self.store_stream)
        logger.info(
            "KVCompass DRAM: registered %d physical segments, %d bytes/block, %d HBM blocks, %d CPU blocks",
            len(npu_caches), page_bytes, config.num_blocks, cpu_blocks,
        )


def _ensure_ascend_coordinator_contract():
    """Backfill upstream KVCacheCoordinator attributes omitted by vllm-ascend 0.30.

    vllm-ascend 0.30's AscendHybridKVCacheCoordinator.__init__ replaces
    HybridKVCacheCoordinator.__init__ without calling super().__init__, omitting
    ``group_block_sizes`` (read by vLLM 0.30 SimpleCPUOffloadScheduler) and not
    gating ``enable_partial_hash_hits`` on ``allow_partial_hash_hits``.
    """
    try:
        from vllm_ascend.patch.platform import patch_kv_cache_coordinator as patch_mod
    except ImportError:
        return
    cls = getattr(patch_mod, "AscendHybridKVCacheCoordinator", None)
    if cls is None or cls.__dict__.get("_kvcompass_coordinator_compat", False):
        return
    original_init = cls.__init__

    @wraps(original_init)
    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if not hasattr(self, "group_block_sizes"):
            self.group_block_sizes = tuple(manager.block_size for manager in self.single_type_managers)
        if getattr(self, "allow_partial_hash_hits", True) is False and getattr(
            self, "enable_partial_hash_hits", False
        ):
            self.enable_partial_hash_hits = False
            alignment = self._cache_hit_alignment_tokens
            for manager in self.single_type_managers:
                manager.cache_hit_alignment_tokens = alignment

    cls.__init__ = patched_init
    cls._kvcompass_coordinator_compat = True


def _supports_vllm_030_plus(version):
    if not isinstance(version, str):
        return False
    base = version.split("+", 1)[0]
    parts = []
    for token in base.split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
        if len(parts) == 2:
            break
    return len(parts) == 2 and tuple(parts) >= (0, 30)


class KVCompassCPUOffloadConnector(AscendSimpleCPUOffloadConnector):
    """Use vLLM 0.30+'s native offload scheduler with the corrected Ascend worker."""

    def __init__(self, vllm_config, role, kv_cache_config=None):
        if not _supports_vllm_030_plus(getattr(vllm, "__version__", None)):
            raise ValueError("KVCompass CPU offload requires vLLM 0.30.0 or newer")
        if role == KVConnectorRole.SCHEDULER:
            _ensure_ascend_coordinator_contract()
        super().__init__(vllm_config, role, kv_cache_config)
        if role == KVConnectorRole.WORKER and self.worker_handler is not None:
            self.worker_handler = _AscendDRAMWorker(
                vllm_config, kv_cache_config, self.worker_handler.cpu_capacity_bytes,
            )
