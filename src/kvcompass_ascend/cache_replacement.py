"""Opt-in, bounded reuse-priority replacement. All free blocks remain allocatable; no pinning."""

import ast
import hashlib
import inspect
import math
import textwrap
from collections import Counter, OrderedDict
from functools import wraps
from pathlib import Path

REPLACEMENT_CONTRACT = {
    "BlockPool.touch": "5255e66183021fc325ee1478814ef42aa77278c2e5e2e7db642ffcb8abbf2226",
    "BlockPool.free_blocks": "2a45ca69358c473be4c0e1a45b0257d16f48d92213247cbf3a2091207ca35388",
    "BlockPool.get_new_blocks": "4c77b48d19e1fd63c395f283d722fc4a7f0a99b66ed507689c8f94b2dadfdf75",
    "BlockPool.reset_prefix_cache": "fea2af503f79468d29c153dce8e3c5abd644569287dc83f9c8e8bd79882ed9be",
    "BlockPool._maybe_evict_cached_block": "1ba1f6370c25cd7dc64ed40d4eae8579741080656e6b76f4c4f9417609f93f75",
    "FreeKVCacheBlockQueue.__init__": "c2c52ef286ea511e030dd08084d7c891f20bf7c51e24c8cd72ada43bcee808ec",
    "FreeKVCacheBlockQueue.popleft": "7c089da74548274fb393a6c249636a90bcec60497e474a98fe6524392a4a1d46",
    "FreeKVCacheBlockQueue.popleft_n": "23bd56067aee38cabbec8c1a55141a5650ca1652cbab26c3d8a82ef7984d6b78",
    "FreeKVCacheBlockQueue.remove": "e7ffcc803d3d9b1768481e0b498d33cb21fcda2631bbb35d3e15ce2239d8908b",
    "FreeKVCacheBlockQueue.append": "4a224122b6118529da0b3a1aa8128662f27f5dc6a3721faf320a1f139db7aa93",
    "FreeKVCacheBlockQueue.prepend_n": "c8398b51193b6fbd3cf037e7ecf628f0b178b6cfc88f0cf10e23276777acea6b",
    "FreeKVCacheBlockQueue.append_n": "3f255a1fa002754c767332028e87ca853a24ab10a0845350bd049bb13854ed9d",
    "FreeKVCacheBlockQueue.get_all_free_blocks": (
        "0fbb8a2160087966a180a6c399e66e554c42ccd878681322d2343ac7dae6524f"
    ),
    "FreeKVCacheBlockQueue.iter_blocks_after": (
        "d6c78110c99d6345bda27bc368f87c493424c31e6e4a2f1d7f80f98599dea2f7"
    ),
}


def _digest(source):
    return hashlib.sha256(
        ast.dump(ast.parse(textwrap.dedent(source)).body[0], include_attributes=False).encode()
    ).hexdigest()


def replacement_source_audit(vllm_root):
    methods = {}
    for key, expected in REPLACEMENT_CONTRACT.items():
        class_name, name = key.split(".")
        path = (
            Path(vllm_root)
            / "v1/core"
            / ("block_pool.py" if class_name == "BlockPool" else "kv_cache_utils.py")
        )
        try:
            source = path.read_text(encoding="utf-8")
            cls = next(
                n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == class_name
            )
            node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
            start = min([node.lineno, *[d.lineno for d in node.decorator_list]])
            actual = _digest("\n".join(source.splitlines()[start - 1 : node.end_lineno]))
            methods[key] = dict(path=str(path), expected=expected, actual=actual, matches=actual == expected)
        except (OSError, SyntaxError, StopIteration) as exc:
            methods[key] = dict(matches=False, error=type(exc).__name__)
    return dict(
        contract_revision=1,
        methods=methods,
        matches_pinned_contract=all(m["matches"] for m in methods.values()),
    )


class ReusePriorityQueue:
    """Two intrusive native queues; promotion follows a real prefix hit, never a router claim."""

    def __init__(self, regular, capacity, protected_fraction):
        self.regular, self.priority = regular, type(regular)([])
        self.capacity = capacity
        self.protected_fraction = protected_fraction
        self.protected = OrderedDict()
        self.priority_free_ids = set()
        self.counters = Counter()

    @property
    def num_free_blocks(self):
        return self.regular.num_free_blocks + self.priority.num_free_blocks

    def promote(self, blocks):
        for block in blocks:
            if block.is_null or block.block_hash is None:
                continue
            if block.block_id not in self.protected:
                self.counters["promotions"] += 1
            self.protected[block.block_id] = block
            self.protected.move_to_end(block.block_id)
            while len(self.protected) > self.capacity:
                _, demoted = self.protected.popitem(last=False)
                self.counters["capacity_demotions"] += 1
                if demoted.block_id in self.priority_free_ids:
                    self.priority.remove(demoted)
                    self.priority_free_ids.remove(demoted.block_id)
                    self.regular.append(demoted)

    def _partition(self, blocks):
        regular, priority = [], []
        for block in blocks:
            if block.block_hash is None:
                self.protected.pop(block.block_id, None)
            if block.block_id in self.protected:
                priority.append(block)
                self.priority_free_ids.add(block.block_id)
            else:
                regular.append(block)
        return regular, priority

    def append(self, block):
        self.append_n([block])

    def append_n(self, blocks):
        regular, priority = self._partition(blocks)
        self.regular.append_n(regular)
        self.priority.append_n(priority)

    def prepend_n(self, blocks):
        regular, priority = self._partition(blocks)
        self.regular.prepend_n(regular)
        self.priority.prepend_n(priority)

    def remove(self, block):
        if block.block_id in self.priority_free_ids:
            self.priority.remove(block)
            self.priority_free_ids.remove(block.block_id)
        else:
            self.regular.remove(block)

    def popleft(self):
        if not self.num_free_blocks:
            raise ValueError("No free blocks available")
        return self.popleft_n(1)[0]

    def popleft_n(self, n):
        if n < 0 or n > self.num_free_blocks:
            raise ValueError("allocation exceeds free capacity")
        ordinary = min(n, self.regular.num_free_blocks)
        result = self.regular.popleft_n(ordinary)
        promoted = self.priority.popleft_n(n - ordinary)
        self.counters["regular_allocations"] += ordinary
        self.counters["priority_fallback_allocations"] += len(promoted)
        for block in promoted:
            self.priority_free_ids.remove(block.block_id)
            self.protected.pop(block.block_id, None)
        return result + promoted

    def get_all_free_blocks(self):
        return self.regular.get_all_free_blocks() + self.priority.get_all_free_blocks()

    def iter_blocks_after(self, cursor):
        if cursor is not None and cursor.block_id in self.priority_free_ids:
            yield from self.priority.iter_blocks_after(cursor)
        else:
            yield from self.regular.iter_blocks_after(cursor)
            yield from self.priority.iter_blocks_after(None)

    def clear_protection(self):
        self.regular.append_n(self.priority.popleft_n(self.priority.num_free_blocks))
        self.priority_free_ids.clear()
        self.protected.clear()
        self.counters["successful_cache_resets"] += 1

    def forget(self, block):
        self.protected.pop(block.block_id, None)
        if block.block_id in self.priority_free_ids:
            self.priority.remove(block)
            self.priority_free_ids.remove(block.block_id)
            self.regular.prepend_n([block])
        self.counters["invalidated_blocks"] += 1

    def snapshot(self):
        return dict(
            policy="reuse_priority",
            protected_capacity=self.capacity,
            protected_tracking_entries=len(self.protected),
            protected_free_blocks=self.priority.num_free_blocks,
            regular_free_blocks=self.regular.num_free_blocks,
            total_free_blocks=self.num_free_blocks,
            counters=dict(self.counters),
        )


def configure_cache_replacement(scheduler, groups, mode="native", fraction=0.2):
    if mode not in ("native", "reuse_priority") or not math.isfinite(fraction) or not 0 < fraction <= 0.5:
        raise ValueError("cache replacement must be native/reuse_priority, protected fraction in (0, 0.5]")
    pool = scheduler.kv_cache_manager.block_pool
    report = dict(
        policy=mode,
        enabled=False,
        protected_fraction=fraction,
        contract_revision=1,
        num_gpu_blocks=pool.num_gpu_blocks,
        original_queue_class=type(pool.free_block_queue).__name__,
    )
    installed = getattr(pool, "_kvcompass_replacement", None)
    if installed is not None:
        if mode != "reuse_priority" or fraction != installed.protected_fraction:
            raise ValueError("cache replacement settings cannot change on an initialized pool")
        return {**report, "enabled": True, "snapshot": installed.snapshot()}
    if mode == "native":
        return report
    cfg = scheduler.vllm_config
    if (
        not scheduler.cache_config.enable_prefix_caching
        or cfg.kv_transfer_config is not None
        or cfg.speculative_config is not None
        or scheduler.cache_config.mamba_cache_mode != "align"
        or {g["kind"] for g in groups} != {"full_attention", "mamba"}
        or any(m.block_pool is not pool for m in scheduler.kv_cache_manager.coordinator.single_type_managers)
        or pool.get_num_free_blocks() != pool.num_gpu_blocks - 1
    ):
        raise ValueError(
            "replacement candidate requires an idle standalone full/Mamba pool before scheduling"
        )
    original_queue = pool.free_block_queue
    audit = {}
    for key, expected in REPLACEMENT_CONTRACT.items():
        cls, method = key.split(".")
        obj = pool if cls == "BlockPool" else type(original_queue)
        function = getattr(obj, method)
        actual = _digest(inspect.getsource(function))
        if hasattr(function, "__wrapped__") or actual != expected:
            raise ValueError(f"unsupported replacement method {key}; expected={expected}; actual={actual}")
        audit[key] = actual
    capacity = max(1, math.floor((pool.num_gpu_blocks - 1) * fraction))
    queue = ReusePriorityQueue(original_queue, capacity, fraction)
    original_touch, original_reset, original_evict = (
        pool.touch,
        pool.reset_prefix_cache,
        pool._maybe_evict_cached_block,
    )

    @wraps(original_touch)
    def touch(blocks):
        result = original_touch(blocks)
        queue.promote(blocks)
        return result

    @wraps(original_reset)
    def reset():
        result = original_reset()
        if result:
            queue.clear_protection()
        return result

    @wraps(original_evict)
    def evict(block):
        result = original_evict(block)
        if block.block_hash is None and block.block_id in queue.protected:
            queue.forget(block)
        return result

    # Install only after every guard passes. Native allocation/free/refcount/hash logic stays authoritative.
    pool.free_block_queue, pool.touch, pool.reset_prefix_cache = queue, touch, reset
    pool._maybe_evict_cached_block = evict
    pool._kvcompass_replacement = queue
    return {**report, "enabled": True, "snapshot": queue.snapshot(), "audit": audit}
