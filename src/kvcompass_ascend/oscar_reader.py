"""Verify a complete OSCAR prefix using read-only metadata on the scheduler."""

from collections import Counter
from importlib import import_module

from .offload_tier_observer import MEMCACHE_ALL_MEDIA_FLAG, _inspect_memcache_infos


def _shards(geometry, depth, terminal_page):
    """One TP rank in OSCAR plans.expected_keys order, with physical transfer sizes."""
    for layer in geometry:
        components = layer.get("components", ())
        sizes = [component.get("page_bytes") for component in components]
        if any(size is not None and (type(size) is not int or size <= 0) for size in sizes):
            raise ValueError("invalid OSCAR component byte count")
        if layer["cache_family"] == "oscar_full":
            step = layer["storage_block_size"]
            # FULL packs all components into one object per page. The byte
            # count excludes inter-page stride/padding in the NPU pool.
            total = sum(sizes) if sizes and None not in sizes else None
            for start in range(0, depth, step):
                yield start, start + step, total
        elif layer["cache_family"] == "gdn" and sizes:
            # Each terminal state is a separate object, including any zero tail.
            for size in sizes:
                yield depth - terminal_page, depth, size
        else:
            raise ValueError("unsupported OSCAR cache geometry")


def _merge(intervals):
    runs = []
    for start, end in sorted(intervals):
        if runs and start <= runs[-1][1]:
            runs[-1] = (runs[-1][0], max(runs[-1][1], end))
        else:
            runs.append((start, end))
    return tuple(runs)


class OscarReader:
    """Read one immutable payload generation. Never load KV, touch LRU via a payload Get or write."""

    def __init__(self, connector, *, ssd_enabled: bool, ssd_media_type=2):
        self.connector = connector
        self.ssd_enabled = ssd_enabled
        self.ssd_media_type = ssd_media_type
        self.counters = Counter()
        self._client = None

    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None

    def _manifest(self, key):
        # de82d07 holds MetadataClient._lock across send + recv. Give the
        # polling thread its own bounded client so a timeout cannot pin the
        # scheduler's RPC lock. In-memory transports have no IPC endpoint.
        native = self.connector.metadata_client
        endpoint = getattr(native, "endpoint", None)
        if endpoint is None:
            return native.get(key)
        if self._client is None or self._client.endpoint != endpoint:
            self.close()
            self._client = type(native)(endpoint, timeout_seconds=min(1.0, native.timeout_seconds))
        return self._client.get(key)

    def lookup(self, full_hash: bytes, depth: int, *, namespace: str, view: str):
        """Return (reason, absolute SSD token intervals). Only 'hit' certifies the whole prefix."""
        c = self.connector
        if not isinstance(full_hash, bytes) or len(full_hash) != 32:
            raise ValueError("OSCAR lookup requires a complete native block hash")
        if not namespace or not view or c.metadata_client is None or not c.geometry:
            return "unavailable", ()
        if (namespace, view) != (c.namespace, c._prefix_view):
            return "view_changed", ()
        geometry = c.geometry
        world = c.world_size
        full_pages = {g["storage_block_size"] for g in geometry if g["cache_family"] == "oscar_full"}
        if (
            type(world) is not int
            or world < 1
            or not full_pages
            or any(type(size) is not int or size <= 0 for size in full_pages)
        ):
            raise ValueError("invalid OSCAR TP world or missing FULL layer")
        if type(depth) is not int or depth <= 0 or any(depth % page for page in full_pages):
            return "unaligned", ()

        # The de82d07 v3 encoding is verified at installation. Always use the writer's key.
        index = c._prefix_index_key("prefix/state/" + full_hash.hex(), view)
        self.counters["primary_queries"] += 1
        manifest = self._manifest(index)
        if (namespace, view) != (c.namespace, c._prefix_view):
            return "view_changed", ()
        if manifest is None:
            return "missing", ()
        self.counters["primary_readable"] += 1
        if (
            not isinstance(manifest, dict)
            or manifest.get("namespace") != namespace
            or manifest.get("prefix_view") != view
            or manifest.get("index_key") != index
            or type(manifest.get("committed_tokens")) is not int
            or manifest["committed_tokens"] != depth
            or not isinstance(manifest.get("base_key"), str)
            or not manifest["base_key"].startswith("prefix/data/")
        ):
            return "incomplete", ()

        # Import from the connector's own package, including vendored deployments.
        # The read plan uses the committed payload base, never the prefix index digest.
        package = type(c).__module__.rpartition(".")[0]
        plans = import_module(".plans", package)
        plan = plans.PayloadPlan("", 0, 0, 0, depth, (), manifest["base_key"])
        keys = plans.expected_keys(namespace, world, plan, geometry)
        if not keys or manifest.get("keys") != list(keys):
            return "incomplete", ()
        spans = tuple(_shards(geometry, depth, min(full_pages)))
        if len(keys) != world * len(spans):
            raise ValueError("OSCAR physical shard count disagrees with plans.expected_keys")
        self.counters["manifest_valid"] += 1
        result = self._media(keys, spans)
        # A concurrent reset can keep the previous payload physically readable.
        if (namespace, view) != (c.namespace, c._prefix_view):
            return "view_changed", ()
        return result

    def _media(self, keys, spans):
        transport = self.connector.transport
        lock = getattr(transport, "_lock", None)
        limit = getattr(transport, "max_batch_objects", 256)
        if type(limit) is not int or limit < 1:
            raise ValueError("invalid OSCAR metadata batch size")
        step = min(256, limit)
        ssd = set()
        for start in range(0, len(keys), step):
            batch = list(keys[start : start + step])
            if lock is not None and not lock.acquire(blocking=False):
                self.counters["transport_busy"] += 1
                return "busy", ()
            try:
                store = getattr(transport, "store", None)
                if (
                    store is None
                    or getattr(transport, "_closed", False)
                    or getattr(transport, "_closing", False)
                ):
                    return "unavailable", ()
                self.counters["media_query_calls"] += 1
                self.counters["media_query_keys"] += len(batch)
                try:
                    infos = store.batch_get_key_info(batch, flag=MEMCACHE_ALL_MEDIA_FLAG)
                except TypeError as exc:
                    raise RuntimeError("OSCAR media lookup requires flag=0") from exc
            finally:
                if lock is not None:
                    lock.release()
            if infos is None or len(infos) != len(batch):
                raise RuntimeError("incomplete OSCAR key-info response")
            self.counters["media_records"] += len(infos)
            for pos, info in enumerate(infos, start):
                left, right, expected = spans[pos % len(spans)]
                medium, only, dual = _inspect_memcache_infos((info,), self.ssd_media_type)
                if medium is None:
                    return "incomplete", ()
                if expected is not None:
                    size = info.size() if callable(info.size) else info.size
                    if size != expected:
                        return "incomplete", ()
                if only:
                    self.counters["ssd_only_shards"] += only
                    ssd.add((left, right))
                if dual:
                    self.counters["ssd_with_gva_shards"] += dual
        if ssd and not self.ssd_enabled:
            return "ssd_disabled", ()
        return "hit", _merge(ssd)
