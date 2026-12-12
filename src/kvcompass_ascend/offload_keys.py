"""Bind the AscendStore query formatter to the non-layerwise worker's key geometry."""

from types import SimpleNamespace


class OffloadKeys:
    """No mutation of the live scheduler, including during concurrent lookups."""

    def __init__(self, pool, layout):
        self.generate = pool._generate_store_query_keys
        self.contexts = {}
        self.shards = {}
        self.normalized_name = False
        config = getattr(pool, "vllm_config", None)
        if config is None and not hasattr(pool, "tp_size"):
            # Minimal clients expose a self-contained formatter without AscendStore geometry.
            return
        additional = getattr(config, "additional_config", None) or {}
        if (
            getattr(pool, "tp_mismatch", False)
            or getattr(pool, "use_layerwise", False)
            or getattr(pool, "pcp_size", 1) != 1
            or getattr(pool, "dcp_size", 1) != 1
            or additional.get("enable_kvpp")
        ):
            raise ValueError("unsupported AscendStore offload tier key topology")
        model = getattr(getattr(config, "model_config", None), "model", None)
        name = model.rstrip("/").split("/")[-1] if isinstance(model, str) else None
        tp, step, pp = pool.tp_size, pool.put_step, pool.pp_size
        if (
            not name
            or not hasattr(self.generate, "__func__")
            or any(type(n) is not int or n <= 0 for n in (tp, step, pp))
            or tp % step
            or layout.get("tp_size", tp) != tp
        ):
            raise ValueError("invalid AscendStore offload tier key geometry")
        self.normalized_name = name != pool.model_name
        align = set(getattr(pool, "num_speculative_blocks_by_group", {}))
        # KVPoolWorker._infer_group_uses_align_state handles uniform wrappers too.
        cache = getattr(pool, "kv_cache_config", None)
        for idx, group in enumerate(getattr(cache, "kv_cache_groups", ())):
            spec = group.kv_cache_spec
            wrapped = getattr(spec, "kv_cache_specs", None)
            specs = (wrapped[layer] for layer in group.layer_names) if wrapped is not None else [spec]
            if any(getattr(item, "mamba_cache_mode", None) == "align" for item in specs):
                align.add(idx)
        for group in layout["groups"]:
            idx = group["group_idx"]
            if group["kind"] == "mamba" and idx not in align:
                raise ValueError("AscendStore Mamba group lacks align-state metadata")
            # KVPoolWorker._init_metadata: replicated attention heads use a
            # compressed rank range. Recurrent state is distinct on every TP.
            group_step = 1 if idx in align else step
            self.shards[idx] = (tp // group_step) * pp
            self.contexts[idx] = SimpleNamespace(
                model_name=name,
                tp_size=tp,
                put_step=group_step,
                dcp_size=1,
                pp_size=pp,
                kv_cache_group_families=tuple(pool.kv_cache_group_families),
            )

    def for_group(self, group, hashes):
        kwargs = dict(include_layers=False, kv_cache_group_id=group)
        if self.contexts:
            keys = self.generate.__func__(self.contexts[group], hashes, **kwargs)
        else:
            keys = self.generate(hashes, **kwargs)
        if len(keys) != len(hashes):
            raise RuntimeError("MemCache query key count mismatch")
        expected = self.shards.get(group)
        if any(not row or (expected and (len(row) != expected or len(set(row)) != expected)) for row in keys):
            raise RuntimeError("MemCache query shard count mismatch")
        return keys
