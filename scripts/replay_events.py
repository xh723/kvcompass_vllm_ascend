import argparse
import json
from pathlib import Path

from kvcompass_ascend.config import Config
from kvcompass_ascend.events import Discovery, decode_batch
from kvcompass_ascend.index import make_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dp4_tp2.json")
    parser.add_argument("--events", required=True)
    args = parser.parse_args()
    cfg = Config.load(args.config)
    discovery = Discovery(cfg, make_index(cfg))
    sequences = {}
    for line in Path(args.events).read_text().splitlines():
        row = json.loads(line)
        rank, seq = row["rank"], row["seq"]
        if rank in sequences and seq != sequences[rank] + 1:
            discovery.clear_rank(rank, "offline_gap")
        for event in decode_batch(bytes.fromhex(row["payload_hex"]), rank):
            discovery.apply(rank, event)
        sequences[rank] = seq
        discovery.heartbeat(rank)
    print(json.dumps(discovery.snapshot(), indent=2))


if __name__ == "__main__":
    main()
