"""Loopback-only, epoch-scoped engine metadata. No NPU reads, cache allocation or inferred tokens."""

import copy
import hashlib
import json
import threading
import time
import uuid
from collections import OrderedDict, deque

import msgpack
import zmq

from .events import hash_id
from .index import token_bytes

SCHEMA = "kvcompass-engine-state-v1"
LAYOUT_SCHEMA = "engine-layout-v2"
DRAM_CONNECTOR_NAME = "KVCompassCPUOffloadConnector"
DRAM_CONNECTOR_REVISION = 2
MAX_MESSAGE = 16 * 1024 * 1024


def validate_replacement(replacement):
    if not isinstance(replacement, dict) or set(replacement) != {"policy", "protected_fraction"}:
        raise ValueError("invalid cache replacement contract")
    policy, fraction = replacement["policy"], replacement["protected_fraction"]
    if policy == "native" and fraction is None:
        return
    if policy != "reuse_priority" or type(fraction) not in (int, float) or not 0 < fraction <= 0.5:
        raise ValueError("invalid cache replacement policy or protected fraction")


def validate_dram_scope(dram, connector):
    if not dram:
        if connector is not None:
            raise ValueError("DRAM connector contract requires DRAM scope")
        return
    if (
        not isinstance(connector, dict)
        or set(connector) != {"name", "revision", "cpu_blocks"}
        or connector["name"] != DRAM_CONNECTOR_NAME
        or type(connector["revision"]) is not int
        or connector["revision"] != DRAM_CONNECTOR_REVISION
        or type(connector["cpu_blocks"]) is not int
        or connector["cpu_blocks"] <= 0
    ):
        raise ValueError("invalid DRAM connector contract; regenerate from the current rank layouts")


def _validate_verifier(geometry, groups):
    verifier = geometry.get("eagle_full_groups", [])
    full = {g["group_idx"] for g in groups if g["kind"] == "full_attention"}
    if (
        not isinstance(verifier, list)
        or any(type(g) is not int or g not in full for g in verifier)
        or verifier != sorted(set(verifier))
    ):
        raise ValueError("invalid EAGLE full-attention group list")


def layout_contract(layout):
    offload = layout.get("engine_state_offload", False)
    if type(offload) is not bool:
        raise ValueError("engine_state_offload layout flag must be boolean")
    dram = layout.get("engine_state_dram", False)
    if type(dram) is not bool or (offload and dram):
        raise ValueError("invalid EngineState DRAM scope")
    offload_tiers = layout.get("engine_state_offload_tiers", False)
    if type(offload_tiers) is not bool or (offload_tiers and (not offload or dram)):
        raise ValueError("engine_state_offload_tiers requires engine_state_offload without standalone DRAM")
    ssd = layout.get("engine_state_ssd", False)
    if type(ssd) is not bool:
        raise ValueError("engine_state_ssd layout flag must be boolean")
    dram_connector = layout.get("dram_connector")
    validate_dram_scope(dram, dram_connector)
    groups = []
    seen = set()
    for group in layout["groups"]:
        index, kind, block = group["group_idx"], group["kind"], group["block_size"]
        if (
            type(index) is not int
            or index < 0
            or index in seen
            or kind not in ("full_attention", "mamba")
            or type(block) is not int
            or block <= 0
        ):
            raise ValueError("unsupported or duplicate cache group")
        seen.add(index)
        groups.append(
            {
                k: copy.deepcopy(group.get(k))
                for k in (
                    "group_idx",
                    "kind",
                    "block_size",
                    "layers",
                    "page_size_bytes",
                    "dtype",
                    "state_dtypes",
                    "state_content_size_bytes",
                    "prefill_checkpoint_alignment",
                    "num_prefill_checkpoint_blocks",
                )
            }
        )
    if not groups or not layout.get("enable_prefix_caching"):
        raise ValueError("engine state requires prefix caching and known groups")
    geometry = layout["cache_geometry"]
    _validate_verifier(geometry, groups)
    for key in ("hash_block_size", "scheduler_block_size", "hit_alignment_tokens"):
        if type(geometry.get(key)) is not int or geometry[key] <= 0:
            raise ValueError("missing actual cache geometry")
    replacement = layout.get("cache_replacement")
    if not isinstance(replacement, dict) or replacement.get("policy") not in ("native", "reuse_priority"):
        raise ValueError("missing actual cache replacement policy")
    policy = replacement["policy"]
    if replacement.get("enabled") is not (policy == "reuse_priority"):
        raise ValueError("cache replacement policy differs from enabled state")
    replacement = dict(
        policy=policy,
        protected_fraction=replacement.get("protected_fraction") if policy == "reuse_priority" else None,
    )
    validate_replacement(replacement)
    return dict(
        schema=LAYOUT_SCHEMA,
        groups=sorted(groups, key=lambda g: g["group_idx"]),
        geometry={
            k: copy.deepcopy(geometry[k])
            for k in ("hash_block_size", "scheduler_block_size", "hit_alignment_tokens", "eagle_full_groups")
            if k in geometry
        },
        mamba_cache_mode=layout.get("mamba_cache_mode"),
        enable_prefix_caching=True,
        model_identity=copy.deepcopy(layout.get("model_identity")),
        runtime_limits=copy.deepcopy(layout.get("runtime_limits")),
        pool_blocks=layout.get("capacity", {}).get("num_blocks"),
        retention={
            key: layout.get("checkpoint_retention", {}).get(key)
            for key in (
                "mode",
                "contract_revision",
                "configured_interval",
                "resolved_interval",
                "effective_after",
            )
        },
        replacement=replacement,
        # mp can rewrite EngineCore's data_parallel_size to one. It is not a global count.
        workers=layout.get("global_dp_size"),
        tensor_parallel_size=layout.get("tp_size"),
        **({"engine_state_offload": True} if offload else {}),
        **({"engine_state_offload_tiers": True} if offload_tiers else {}),
        **({"engine_state_dram": True, "dram_connector": dict(dram_connector)} if dram else {}),
        **({"engine_state_ssd": True} if ssd else {}),
    )


def contract_digest(contract):
    return hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_contract(contract, cfg):
    if isinstance(contract, dict) and contract.get("schema") == "engine-layout-v1":
        raise ValueError("engine-layout-v1 omits actual replacement settings; regenerate from rank layouts")
    if not isinstance(contract, dict) or contract.get("schema") != LAYOUT_SCHEMA:
        raise ValueError("invalid engine layout contract")
    if contract.get("engine_state_offload", False) is not cfg.engine_state_offload:
        raise ValueError("engine_state_offload contract differs from configuration")
    if contract.get("engine_state_offload_tiers", False) is not cfg.engine_state_offload_tiers:
        raise ValueError("engine_state_offload_tiers contract differs from configuration")
    if contract.get("engine_state_dram", False) is not cfg.engine_state_dram:
        raise ValueError("engine_state_dram contract differs from configuration")
    if contract.get("engine_state_ssd", False) is not cfg.engine_state_ssd:
        raise ValueError("engine_state_ssd contract differs from configuration")
    validate_dram_scope(cfg.engine_state_dram, contract.get("dram_connector"))
    validate_replacement(contract.get("replacement"))
    modes = {}
    for group in contract.get("groups", []):
        index = group.get("group_idx")
        if type(index) is not int or index < 0 or index in modes:
            raise ValueError("duplicate or invalid contracted group")
        if group.get("kind") not in ("full_attention", "mamba"):
            raise ValueError("unsupported contracted group")
        if type(group.get("block_size")) is not int or group["block_size"] <= 0:
            raise ValueError("invalid actual group block size")
        modes[index] = "full" if group["kind"] == "full_attention" else "checkpoint"
    if modes != cfg.group_modes:
        raise ValueError("actual required cache groups differ from configuration")
    if not contract.get("enable_prefix_caching"):
        raise ValueError("actual engine prefix cache disabled")
    geometry = contract.get("geometry", {})
    _validate_verifier(geometry, contract["groups"])
    if any(
        type(geometry.get(key)) is not int or geometry[key] <= 0
        for key in ("hash_block_size", "scheduler_block_size", "hit_alignment_tokens")
    ):
        raise ValueError("invalid actual geometry")
    workers = contract.get("workers")
    if workers is not None and (type(workers) is not int or workers != cfg.workers):
        raise ValueError("engine DP topology differs")
    if "checkpoint" in modes.values() and contract.get("mamba_cache_mode") != "align":
        raise ValueError("hybrid state requires align mode")
    contract_digest(contract)


class EngineRegistry:
    """Descriptors retained while resident states need them; bounded revision log and snapshot leases."""

    def __init__(
        self,
        layout,
        *,
        max_nodes=262144,
        log_bytes=32 * 1024 * 1024,
        log_entries=8192,
        max_token_ids=8 * 1024 * 1024,
    ):
        self.layout = copy.deepcopy(layout)
        self.contract = layout_contract(layout)
        self.media = {"GPU"}
        if self.contract.get("engine_state_dram") or self.contract.get("engine_state_offload_tiers"):
            self.media.add("CPU")
        if self.contract.get("engine_state_ssd"):
            self.media.add("SSD")
        self._dram_only_offload = self.contract.get("engine_state_offload_tiers", False) and (
            "SSD" not in self.media
        )
        self.epoch = layout["engine_epoch"]
        self.rank = layout["rank"]
        self.max_nodes, self.log_bytes, self.log_entries = max_nodes, log_bytes, log_entries
        self.nodes, self.log, self.leases = {}, deque(), OrderedDict()
        self._hash_counts: dict[str, int] = {}
        self.revision, self.log_size = 0, 0
        self.error = None
        self.removals_since_compact = 0
        self.orphans_skipped = 0
        self.orphans_pruned = 0
        self.token_ids, self.max_token_ids = 0, max_token_ids
        self.progress = {"available": False, "reason": "not yet sampled"}
        self.lock = threading.RLock()
        self.offload_tier_observer = None

    def has_hash(self, hid: str) -> bool:
        return bool(self._hash_counts.get(hid))

    def _rebuild_hash_counts(self) -> None:
        counts: dict[str, int] = {}
        for _, hid in self.nodes:
            counts[hid] = counts.get(hid, 0) + 1
        self._hash_counts = counts

    def _root_reachable_hashes(self) -> set[str]:
        children: dict[str, set[str]] = {}
        roots: set[str] = set()
        for (_, hid), node in self.nodes.items():
            parent = hash_id(node["parent"])
            if parent is None:
                roots.add(hid)
            else:
                children.setdefault(parent, set()).add(hid)
        reachable = set(roots)
        pending = deque(roots)
        while pending:
            curr = pending.popleft()
            for child in children.get(curr, ()):
                if child not in reachable:
                    reachable.add(child)
                    pending.append(child)
        return reachable

    def fail(self, exc):
        with self.lock:
            self.error = type(exc).__name__ + ": " + str(exc)

    def _apply(self, event):
        kind = event.get("type")
        if kind == "AllBlocksCleared":
            medium = event.get("medium")
            if medium is None:
                self.nodes.clear()
                self._hash_counts.clear()
                self.token_ids = 0
            else:
                if medium not in self.media:
                    raise ValueError("cache reset names a tier outside the engine contract")
                for key, node in self.nodes.items():
                    if medium in node["media"]:
                        remaining = [tier for tier in node["media"] if tier != medium]
                        self.nodes[key] = {**node, "media": remaining}
                self.compact()
            return [event]
        group, medium = event.get("group_idx"), event.get("medium")
        if group not in {g["group_idx"] for g in self.contract["groups"]}:
            raise ValueError("event cache group outside actual layout")
        if medium not in self.media or event.get("locality") == "REMOTE" or event.get("ownership"):
            return [event]
        if kind == "BlockRemoved":
            for raw in event["block_hashes"]:
                key = (group, hash_id(raw))
                node = self.nodes.get(key)
                if node is not None and medium in node["media"]:
                    self.nodes[key] = {**node, "media": [tier for tier in node["media"] if tier != medium]}
            return [event]
        if kind != "BlockStored":
            raise ValueError("unsupported engine cache event")
        if (
            event.get("lora_id") not in (None, 0)
            or event.get("lora_name")
            or any(event.get("extra_keys") or [])
        ):
            return [event]
        hashes, tokens, block = event["block_hashes"], event["token_ids"], event["block_size"]
        if type(block) is not int or block <= 0 or len(tokens) != block * len(hashes):
            raise ValueError("invalid normalized cache range")
        token_bytes(tokens)
        parent = event.get("parent_block_hash")
        extra = event.get("extra_keys")
        external = medium != "GPU"
        accepted = []
        skipped_any = False
        for index, raw in enumerate(hashes):
            hid = hash_id(raw)
            parent_hid = hash_id(parent)
            key = (group, hid)
            if hid is None or hid == parent_hid:
                raise ValueError("invalid engine hash chain")
            if external and parent_hid is not None and not self.has_hash(parent_hid) and not self.has_hash(hid):
                # Never allow an unanchored external hint whose ancestor chain was already
                # evicted/compacted away to poison self.nodes or trigger restore loops.
                self.orphans_skipped += 1
                skipped_any = True
                parent = raw
                continue
            chunk = tuple(tokens[index * block : (index + 1) * block])
            node = dict(
                group=group,
                hash=raw,
                parent=parent,
                tokens=chunk,
                media=[medium],
            )
            old = self.nodes.get(key)
            if old and any(old[k] != node[k] for k in ("parent", "tokens")):
                raise ValueError("ambiguous engine descriptor")
            if old:
                node["tokens"] = old["tokens"]
                node["media"] = sorted({*old["media"], medium})
            else:
                self.token_ids += len(node["tokens"])
                self._hash_counts[hid] = self._hash_counts.get(hid, 0) + 1
            self.nodes[key] = node
            if external:
                accepted.append(
                    {
                        **event,
                        "block_hashes": [raw],
                        "parent_block_hash": parent,
                        "token_ids": tokens[index * block : (index + 1) * block],
                        "extra_keys": extra[index : index + 1] if extra else None,
                    }
                )
            parent = raw
        if external and skipped_any:
            return accepted
        return [event]

    def compact(self):
        """Keep nonresident ancestors of root-reachable resident states; never ship unresolvable orphans."""
        by_hash: dict[str, list[dict]] = {}
        for key, node in self.nodes.items():
            by_hash.setdefault(key[1], []).append(node)
        reachable = self._root_reachable_hashes()
        pruned = sum(1 for key, node in self.nodes.items() if node["media"] and key[1] not in reachable)
        if pruned:
            self.orphans_pruned += pruned
        needed = {key[1] for key, node in self.nodes.items() if node["media"] and key[1] in reachable}
        pending = list(needed)
        while pending:
            for node in by_hash.get(pending.pop(), ()):
                parent = hash_id(node["parent"])
                if parent is not None and parent in reachable and parent not in needed:
                    needed.add(parent)
                    pending.append(parent)
        self.nodes = {key: node for key, node in self.nodes.items() if key[1] in needed}
        self._rebuild_hash_counts()
        self.token_ids = sum(len(node["tokens"]) for node in self.nodes.values())

    def ingest(self, events):
        if not events:
            return
        with self.lock:
            if self.error:
                return
            try:
                # Native event batches can contain connector events too. Do not
                # leak disabled SSD hints or clears through the replay log.
                if self._dram_only_offload:
                    events = [event for event in events if event.get("medium") != "SSD"]
                logged_events = []
                for event in events:
                    logged_events.extend(self._apply(event))
                events = logged_events
                self.removals_since_compact += sum(
                    len(e["block_hashes"]) for e in events if e["type"] == "BlockRemoved"
                )
                if (
                    len(self.nodes) > self.max_nodes
                    or self.token_ids > self.max_token_ids
                    or self.removals_since_compact >= max(256, len(self.nodes) // 4)
                ):
                    self.compact()
                    self.removals_since_compact = 0
                if self.offload_tier_observer is not None and (
                    len(self.nodes) > self.max_nodes or self.token_ids > self.max_token_ids
                ):
                    # External hints must not poison the authoritative HBM stream.
                    # Invalidate the observer generation before logging the reset,
                    # including any outstanding query for an older set of keys.
                    self.offload_tier_observer.reset_for_capacity()
                    clears = [dict(type="AllBlocksCleared", medium=m) for m in sorted(self.media - {"GPU"})]
                    for event in clears:
                        self._apply(event)
                    events = [*events, *clears]
                if len(self.nodes) > self.max_nodes:
                    raise ValueError("resident descriptor capacity exceeded")
                if self.token_ids > self.max_token_ids:
                    raise ValueError("resident descriptor token budget exceeded")
                batch, size = [], 0
                for event in self.fragments(events):
                    event_size = len(msgpack.packb(event, use_bin_type=True))
                    if batch and size + event_size > 1024 * 1024:
                        self.append_log(batch)
                        batch, size = [], 0
                    batch.append(event)
                    size += event_size
                if batch:
                    self.append_log(batch)
                while self.log and (len(self.log) > self.log_entries or self.log_size > self.log_bytes):
                    self.log_size -= len(self.log.popleft()[1])
            except Exception as exc:
                self.fail(exc)

    def append_log(self, events):
        packed = msgpack.packb(events, use_bin_type=True)
        self.revision += 1
        self.log.append((self.revision, packed))
        self.log_size += len(packed)

    @staticmethod
    def fragments(events):
        for event in events:
            if event["type"] != "BlockStored":
                yield event
                continue
            parent, size = event.get("parent_block_hash"), event["block_size"]
            for index, raw in enumerate(event["block_hashes"]):
                extra = event.get("extra_keys")
                yield {
                    **event,
                    "block_hashes": [raw],
                    "parent_block_hash": parent,
                    "token_ids": event["token_ids"][index * size : (index + 1) * size],
                    "extra_keys": extra[index : index + 1] if extra else None,
                }
                parent = raw

    def request(self, body):
        with self.lock:
            if self.offload_tier_observer is not None:
                # Include any lease expirations in the advertised revision even
                # if the independent watchdog hasn't reached its next tick yet.
                self.offload_tier_observer.expire_due()
            now = time.monotonic()
            self.leases = OrderedDict((k, v) for k, v in self.leases.items() if now - v["time"] < 15)
            result = dict(
                schema=SCHEMA,
                rank=self.rank,
                engine_epoch=self.epoch,
                revision=self.revision,
                error=self.error,
                coverage="complete" if not self.error else "unavailable",
                registry=dict(
                    descriptors=len(self.nodes),
                    token_ids=self.token_ids,
                    token_budget=self.max_token_ids,
                    revision_log_bytes=self.log_size,
                    revision_log_entries=len(self.log),
                    snapshot_leases=len(self.leases),
                    orphans_skipped=self.orphans_skipped,
                    orphans_pruned=self.orphans_pruned,
                ),
            )
            if self.offload_tier_observer is not None:
                result["registry"]["offload_tier_observer"] = self.offload_tier_observer.status()
            if body.get("epoch") not in (None, self.epoch):
                return {**result, "error": "epoch_changed"}
            kind = body.get("op")
            if kind == "hello":
                return {
                    **result,
                    "contract": self.contract,
                    "contract_sha256": contract_digest(self.contract),
                }
            if kind == "snapshot":
                self.compact()
                token = uuid.uuid4().hex
                self.leases[token] = dict(time=now, revision=self.revision, nodes=list(self.nodes.values()))
                while len(self.leases) > 4:
                    self.leases.popitem(last=False)
                return {**result, "snapshot_id": token, "nodes": len(self.nodes)}
            if kind == "page":
                lease = self.leases.get(body.get("snapshot_id"))
                offset = body.get("offset", 0)
                if lease is None or type(offset) is not int or not 0 <= offset <= len(lease["nodes"]):
                    return {**result, "error": "snapshot_expired_or_invalid"}
                rows = lease["nodes"][offset : offset + 64]
                return {
                    **result,
                    "snapshot_revision": lease["revision"],
                    "nodes": rows,
                    "next_offset": offset + len(rows),
                    "done": offset + len(rows) == len(lease["nodes"]),
                }
            if kind == "poll":
                after = body.get("after")
                if type(after) is not int or not 0 <= after <= self.revision:
                    return {**result, "error": "invalid_revision"}
                if after < self.revision and (not self.log or self.log[0][0] > after + 1):
                    return {**result, "error": "revision_gap"}
                rows, size = [], 0
                for revision, packed in self.log:
                    if revision > after:
                        if rows and size + len(packed) > 2 * 1024 * 1024:
                            break
                        rows.append([revision, msgpack.unpackb(packed, raw=False)])
                        size += len(packed)
                        if len(rows) == 128:
                            break
                return {
                    **result,
                    "updates": rows,
                    "caught_up": not rows or rows[-1][0] == self.revision,
                    "progress": copy.deepcopy(self.progress),
                }
            return {**result, "error": "unsupported_operation"}


class EngineStateServer:
    """Thread reads immutable host metadata, never scheduler objects or device tensors."""

    def __init__(self, registry, port):
        self.registry, self.port = registry, port
        self.stop_event, self.ready = threading.Event(), threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._serve, name="kvcompass-engine-state", daemon=True)

    def start(self):
        self.thread.start()
        if not self.ready.wait(3) or self.error:
            raise RuntimeError("engine state server failed: " + str(self.error))

    def _serve(self):
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.MAXMSGSIZE, MAX_MESSAGE)
        socket.setsockopt(zmq.SNDTIMEO, 1000)
        try:
            socket.bind(f"tcp://127.0.0.1:{self.port}")
            self.ready.set()
            while not self.stop_event.is_set():
                if not socket.poll(100):
                    continue
                try:
                    body = msgpack.unpackb(socket.recv(), raw=False)
                    if not isinstance(body, dict):
                        raise ValueError("request must be a map")
                    result = msgpack.packb(self.registry.request(body), use_bin_type=True)
                    if len(result) > MAX_MESSAGE:
                        raise ValueError("state response exceeds limit")
                except Exception as exc:
                    result = msgpack.packb({"error": type(exc).__name__ + ": " + str(exc)}, use_bin_type=True)
                socket.send(result)
        except Exception as exc:
            self.error = str(exc)
            self.ready.set()
        finally:
            socket.close()
            context.destroy(linger=0)

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2)
