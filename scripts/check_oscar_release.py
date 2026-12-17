"""End-to-end CPU check for the pinned OSCAR scheduler and the KVCompass API.

Run in a clean test interpreter with --oscar-root pointing to a trusted de82d07
checkout including tests/. The upstream fixture stubs vLLM and device storage.
"""

import argparse
import os
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

from kvcompass_ascend.config import Config
from kvcompass_ascend.engine_state import EngineRegistry
from kvcompass_ascend.events import Discovery
from kvcompass_ascend.index import DRAM, SSD, ExactIndex
from kvcompass_ascend.oscar_observer import install_oscar_observer
from kvcompass_ascend.policy import RouterPolicy

REVISION = "de82d0717d0bdb608d044141b113771939e596a9"


def check(root):
    git = ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("expected oscar-release-vllm-0.30.0 @ " + REVISION)
    fixture = "tests/test_offload_pc_and_ssd_fixes.py"
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "oscar_ascend", fixture], check=True)
    sys.path.insert(0, str(root))
    if sys.platform == "win32":
        # identity.py imports Linux file locks for weight fingerprinting. The
        # host fixture supplies its own namespace and never fingerprints weights.
        sys.modules.setdefault("fcntl", NS())
    env = runpy.run_path(str(root / fixture))
    cfg = Config(
        workers=2,
        affinity_enabled=True,
        engine_state_offload=True,
        cpu_enabled=True,
        cpu_scope="shared",
        ssd_enabled=True,
        ssd_scope="shared",
        group_modes={0: "full", 1: "checkpoint", 2: "checkpoint", 3: "checkpoint"},
        cut_mode="observed",
        beta_ms_per_token=[0.1, 0.1],
        network_ms=[0.0, 0.0],
        gamma_ms_per_token=0.001,
        gamma_ssd_ms_per_token=0.01,
    )
    discovery = Discovery(cfg, ExactIndex(2))
    policy = RouterPolicy(cfg, discovery)
    with TemporaryDirectory() as directory:
        store = env["_DirStoreBackedMemory"](Path(directory))
        test = env["TestOffloadPCAndSSDFixes"]()
        components = [test._build_scheduler_connector(store) for _ in range(2)]
        ssd = set()

        def key_info(keys, *, flag):
            assert flag == 0 and len(keys) <= 256
            return [
                NS(size=1, type_list=[2], gva_list=[0])
                if key in ssd
                else NS(size=int(key in store.objects), type_list=[1], gva_list=[1])
                for key in keys
            ]

        observers = []
        for rank, (module, connector, scheduler, *_) in enumerate(components):
            assert Path(module.__file__).resolve().is_relative_to(root)
            connector.dp_index = rank
            full, gdn = connector.geometry
            connector.geometry = tuple(
                dict(full if i % 4 == 3 else gdn, layer_name=f"layer-{i}") for i in range(64)
            )
            connector.transport.store = NS(batch_get_key_info=key_info)
            registry = EngineRegistry(
                dict(
                    rank=rank,
                    engine_epoch=f"cpu-{rank}",
                    global_dp_size=2,
                    tp_size=4,
                    engine_state_offload=True,
                    engine_state_offload_tiers=True,
                    engine_state_ssd=True,
                    oscar_checkpoint_protocol=1,
                    enable_prefix_caching=True,
                    mamba_cache_mode="align",
                    groups=[
                        dict(
                            group_idx=i,
                            kind="mamba" if i else "full_attention",
                            block_size=768 if i else 2304,
                        )
                        for i in range(4)
                    ],
                    cache_geometry=dict(
                        hash_block_size=768, scheduler_block_size=2304, hit_alignment_tokens=2304
                    ),
                    cache_replacement=dict(policy="native", enabled=False),
                )
            )
            obs = install_oscar_observer(scheduler, registry, start_thread=False)
            observers.append(obs)
            discovery.ranks[rank].contract = registry.contract

        _, c, _, requests, blocks, publish = components[0]
        hashes = env["_make_block_hashes"](b"prefix", 45)
        req = env["_make_request"]("a", 32768, hashes)
        requests["a"] = req
        blocks["a"] = (tuple(range(15)), tuple(range(45)))
        batch = NS(num_scheduled_tokens={"a": 16128}, scheduled_spec_decode_tokens={})
        meta = c.build_connector_meta(batch)
        assert meta.prefixes and not observers[0].poll_once()
        publish(meta)
        assert observers[0].poll_once()
        assert observers[0].status()["confirmed"] == 1

        def quote():
            for rank, observer in enumerate(observers):
                snapshot = observer.registry.request(dict(op="poll", after=0))["oscar"]
                discovery.set_oscar_snapshot(rank, snapshot)
                discovery.heartbeat(rank)
            return policy.lookup(req.all_token_ids)

        assert quote() == ([16128, 16128], [DRAM, DRAM])
        peer = components[1][1]
        replay = env["_make_request"]("b", 32768, hashes)
        assert peer.get_num_new_matched_tokens(replay, 0) == (16128, True)
        # One GDN terminal component on one TP is SSD-only. Do not charge
        # every page, or multiply the SSD cost by the number of TP ranks.
        keys = next(iter(store.manifests.values()))["keys"]
        assert len(keys) == 4 * (16 * 7 + 48 * 2)
        ssd.add(keys[0])
        assert observers[1].poll_once()
        assert quote() == ([16128, 16128], [SSD, SSD])
        assert all(q.reload_ms > 0 and q.ssd == 2304 and q.dram == 13824 for q in policy.lookup_quotes)
        peer.reset_cache()
        assert quote() == ([16128, 0], [DRAM, 0])
        c.reset_cache()
        assert quote() == ([0, 0], [0, 0])
        requests["private"] = env["_make_request"]("private", 32768, hashes)
        blocks["private"] = blocks["a"]
        private = c.build_connector_meta(
            NS(num_scheduled_tokens={"private": 16128}, scheduled_spec_decode_tokens={})
        )
        publish(private)
        assert observers[0].poll_once()
        assert quote() == ([16128, 0], [DRAM, 0])
        for obs in observers:
            obs.close()
        print(f"PASS {REVISION} | TP4 | 16128 tokens | shared DRAM / SSD / view reset")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("this CPU probe requires assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oscar-root", type=Path, required=True)
    os.environ.pop("KVCOMPASS_INPROCESS_CONFIG", None)
    check(parser.parse_args().oscar_root.resolve())
