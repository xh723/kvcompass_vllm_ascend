import argparse
import json
from dataclasses import replace
from pathlib import Path

import msgpack

from kvcompass_ascend.config import Config
from kvcompass_ascend.events import Discovery, decode_batch
from kvcompass_ascend.index import make_index


def replay_trace(cfg, rows):
    discovery = Discovery(cfg, make_index(cfg))
    sequences, timestamps = {}, {}
    for row in rows:
        rank, seq = row["rank"], row["seq"]
        payload = bytes.fromhex(row["payload_hex"])
        timestamp = float(msgpack.unpackb(payload, raw=False)[0])
        events = decode_batch(payload, rank)
        if rank in sequences and seq <= sequences[rank]:
            if timestamp <= timestamps[rank]:
                discovery.counters["offline_duplicate"] += 1
                continue
            discovery.clear_rank(rank, "offline_restart")
        elif seq > sequences.get(rank, -1) + 1:
            discovery.clear_rank(rank, "offline_gap")
        for event in events:
            discovery.apply(rank, event)
        sequences[rank], timestamps[rank] = seq, timestamp
    result = discovery.snapshot()
    result["index_backend"] = discovery.index.name
    result["index_stats"] = discovery.index.stats()
    result["source"] = "offline_replay"
    result["live_heartbeat_verified"] = False
    result["rows"] = len(rows)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dp4_tp2.json")
    parser.add_argument("--events", required=True)
    parser.add_argument("--output")
    parser.add_argument("--compare-fixed-cuts", action="store_true")
    parser.add_argument(
        "--require-prefixes", action="store_true", help="fail if any DP rank has zero prefixes"
    )
    args = parser.parse_args()
    cfg = Config.load(args.config)
    rows = [
        json.loads(line)
        for line in Path(args.events).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    result = replay_trace(cfg, rows)
    if args.compare_fixed_cuts:
        fixed = replay_trace(replace(cfg, cut_mode="fixed"), rows)
        result["fixed_cuts_comparison"] = {
            "prefixes_per_rank": [rank["prefixes"] for rank in fixed["ranks"]],
            "common_endpoint_depths": [rank["common_endpoint_depths"] for rank in fixed["ranks"]],
        }
    text = json.dumps(result, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.require_prefixes and any(rank["prefixes"] == 0 for rank in result["ranks"]):
        raise SystemExit("Discovery acceptance failed: inspect common endpoints, unresolved nodes and groups")


if __name__ == "__main__":
    main()
