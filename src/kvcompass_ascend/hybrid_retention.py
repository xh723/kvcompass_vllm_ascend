"""Opt-in compatibility bridge for Ascend's legacy retention setting; no tensor or kernel changes."""

import ast
import hashlib
import inspect
import os
import textwrap
from pathlib import Path

RETENTION_CONTRACT = {
    "coordinator.cache_blocks": "d1985bdebd22fc210e80df3c409854140967fed7cca13cfb6af2b35e1bb5d4c2",
    "coordinator._align_cacheable": "14c636244a9b3f3771e8f50063892314675715ca579f61610d4f1437421a29af",
    "coordinator.get_replay_boundaries": "8cab680a16e624646f20f6d5403fc50c5487800603ba0d9b7d57b7a16843d7bf",
    "base.cache_blocks": "ff24d35352f43b2e80f238f44c9a009078da02d39ca2013ebc7b255d7e71ceb5",
    "mamba.cache_blocks": "31534c1380eab926cd1bcc7e8844e7c24d99ad6c72d3f975a736879bbe88203c",
    "mamba._cache_partial_tail_block": "a83e5b33fd9d28c68dc59c644eedcb46cb759d739bd66073f0e41f69e874cd8c",
    "mamba.reachable_block_mask": "4a68e223bdae145d806c60fb8305cead6b73a2bce745e8cada0fd8b67ca58af3",
    "pool.free_blocks": "2a45ca69358c473be4c0e1a45b0257d16f48d92213247cbf3a2091207ca35388",
}
RETENTION_CONTRACT_REVISION = 2


def retention_source_audit(vllm_root):
    """Check shipped source without importing torch/vllm or creating an engine."""
    targets = {
        "coordinator.cache_blocks": ("kv_cache_coordinator.py", "HybridKVCacheCoordinator", "cache_blocks"),
        "coordinator._align_cacheable": (
            "kv_cache_coordinator.py",
            "HybridKVCacheCoordinator",
            "_align_cacheable",
        ),
        "coordinator.get_replay_boundaries": (
            "kv_cache_coordinator.py",
            "KVCacheCoordinator",
            "get_replay_boundaries",
        ),
        "base.cache_blocks": ("single_type_kv_cache_manager.py", "SingleTypeKVCacheManager", "cache_blocks"),
        "mamba.cache_blocks": ("single_type_kv_cache_manager.py", "MambaManager", "cache_blocks"),
        "mamba._cache_partial_tail_block": (
            "single_type_kv_cache_manager.py",
            "MambaManager",
            "_cache_partial_tail_block",
        ),
        "mamba.reachable_block_mask": (
            "single_type_kv_cache_manager.py",
            "MambaManager",
            "reachable_block_mask",
        ),
        "pool.free_blocks": ("block_pool.py", "BlockPool", "free_blocks"),
    }
    methods = {}
    for name, (filename, class_name, method_name) in targets.items():
        path = Path(vllm_root) / "v1/core" / filename
        try:
            source = path.read_text(encoding="utf-8")
            cls = next(
                n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == class_name
            )
            method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
            start = min([method.lineno, *[n.lineno for n in method.decorator_list]])
            segment = "\n".join(source.splitlines()[start - 1 : method.end_lineno])
            node = ast.parse(textwrap.dedent(segment)).body[0]
            digest = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
            methods[name] = {
                "path": str(path),
                "source_owner": f"{class_name}.{method_name}",
                "expected_ast_sha256": RETENTION_CONTRACT[name],
                "ast_sha256": digest,
                "matches": digest == RETENTION_CONTRACT[name],
            }
        except (OSError, SyntaxError, StopIteration) as exc:
            methods[name] = {"path": str(path), "matches": False, "error": type(exc).__name__}
    return {
        "contract_revision": RETENTION_CONTRACT_REVISION,
        "coordinator_profile": "HybridKVCacheCoordinator with inherited replay boundaries",
        "methods": methods,
        "matches_pinned_contract": all(m["matches"] for m in methods.values()),
        "scope": "Static source precheck; runtime bridge separately checks the actual bound methods.",
    }


def _audit(method, name):
    if hasattr(method, "__wrapped__"):
        raise ValueError(f"retention method already wrapped: {name}")
    source = inspect.getsource(method)
    node = ast.parse(textwrap.dedent(source)).body[0]
    digest = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
    if digest != RETENTION_CONTRACT[name]:
        raise ValueError(
            f"unsupported retention method: {name}; bound={method.__qualname__}; "
            f"expected={RETENTION_CONTRACT[name]}; actual={digest}; source={inspect.getfile(method)}"
        )
    return {
        "source_file": inspect.getfile(method),
        "bound_qualname": method.__qualname__,
        "ast_sha256": digest,
    }


def configure_retention(scheduler, groups, mode="observe"):
    """Restore an audited resolved setting; semantic remains the existing zero-only repair."""
    if mode not in ("observe", "semantic", "resolved"):
        raise ValueError("KVCOMPASS_HYBRID_RETENTION must be observe, semantic or resolved")
    cache = scheduler.cache_config
    coordinator = scheduler.kv_cache_manager.coordinator
    configured = getattr(cache, "prefix_cache_retention_interval", "missing")
    resolved = getattr(coordinator.kv_cache_config, "prefix_cache_retention_interval", "missing")
    effective = getattr(coordinator, "retention_interval", "missing")
    report = {
        "contract_revision": RETENTION_CONTRACT_REVISION,
        "mode": mode,
        "configured_interval": configured,
        "resolved_interval": resolved,
        "effective_before": effective,
        "effective_after": effective,
        "applied": False,
        "configuration_gap": type(configured) is int
        and configured >= 0
        and type(resolved) is int
        and resolved == configured
        and effective is None,
        "coordinator_class": type(coordinator).__module__ + "." + type(coordinator).__qualname__,
        "legacy_environment": os.environ.get("VLLM_PREFIX_CACHE_RETENTION_INTERVAL"),
    }
    if mode == "observe":
        return report
    if type(configured) is not int or type(resolved) is not int or configured < 0 or resolved != configured:
        raise ValueError("retention bridge requires identical nonnegative configured/resolved intervals")
    if mode == "semantic" and configured != 0:
        raise ValueError("semantic bridge requires prefix_cache_retention_interval=0 in the resolved config")
    if configured > 0:
        block = coordinator.scheduler_block_size
        if type(block) is not int or block <= 0 or configured % block:
            raise ValueError("positive retention must align to scheduler_block_size")
        if (
            getattr(coordinator, "enable_partial_hash_hits", False)
            or getattr(coordinator.block_pool, "hash_block_size", None) != block
            or any(g.get("block_size") != block for g in groups)
            or any(g.get("num_prefill_checkpoint_blocks", 0) not in (None, 0) for g in groups)
            or any(getattr(m, "fine_grained_prefix_cache", False) for m in coordinator.single_type_managers)
        ):
            raise ValueError("positive retention experiment requires verified coarse common-block geometry")
    legacy = report["legacy_environment"]
    if legacy is not None and legacy.strip() != str(configured):
        raise ValueError("retention bridge conflicts with the explicit legacy retention environment")
    if effective == configured and type(effective) is int:
        report["reason"] = "configuration_already_honored"
        return report
    if effective is not None:
        raise ValueError("semantic bridge only repairs an unset effective retention interval")
    config = scheduler.vllm_config
    if (
        not cache.enable_prefix_caching
        or cache.mamba_cache_mode != "align"
        or config.kv_transfer_config is not None
        or config.speculative_config is not None
        or {g["kind"] for g in groups} != {"full_attention", "mamba"}
        or getattr(coordinator, "eagle_group_ids", None)
    ):
        raise ValueError("semantic bridge requires standalone non-speculative full-attention + Mamba align")
    managers = coordinator.single_type_managers
    if len(managers) != len(groups):
        raise ValueError("cache groups and managers differ")
    audit = {
        key: _audit(getattr(coordinator, key.split(".")[1]), key)
        for key in (
            "coordinator.cache_blocks",
            "coordinator._align_cacheable",
            "coordinator.get_replay_boundaries",
        )
    }
    audit["pool.free_blocks"] = _audit(coordinator.block_pool.free_blocks, "pool.free_blocks")
    for manager, group in zip(managers, groups):
        if group["kind"] != "mamba":
            continue
        if (
            manager.mamba_cache_mode != "align"
            or type(manager.cache_hit_alignment_tokens) is not int
            or manager.cache_hit_alignment_tokens <= 0
        ):
            raise ValueError("Mamba state geometry is not aligned")
        base = next(
            (cls for cls in type(manager).__mro__ if cls.__name__ == "SingleTypeKVCacheManager"), None
        )
        if base is None:
            raise ValueError("unsupported Mamba manager inheritance")
        prefix = f"group_{group['group_idx']}."
        audit[prefix + "base.cache_blocks"] = _audit(base.cache_blocks, "base.cache_blocks")
        for name in ("cache_blocks", "_cache_partial_tail_block", "reachable_block_mask"):
            audit[prefix + name] = _audit(getattr(manager, name), "mamba." + name)
    # Last operation, before scheduling starts. No changes survive a failed audit.
    coordinator.retention_interval = configured
    report.update(
        applied=True,
        effective_after=configured,
        reason="configured_semantic_retention_restored"
        if configured == 0
        else "configured_periodic_retention_restored",
        audit=audit,
    )
    return report
