"""Capture raw real engine events for schema validation and offline replay tests."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import msgpack

from kvcompass_ascend.config import Config
from kvcompass_ascend.events import Discovery, EventSubscriber
from kvcompass_ascend.index import ExactIndex


async def capture(args):
    cfg = Config.load(args.config)
    discovery = Discovery(cfg, ExactIndex(cfg.workers))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:

        class CaptureSubscriber(EventSubscriber):
            def _accept(self, sequence, payload, *, verified=True):
                if sequence <= self.sequence:
                    return
                # Preserve msgpack bytes, including binary/int block hashes, without lossy JSON conversion.
                stream.write(
                    json.dumps({"rank": self.rank, "seq": sequence, "payload_hex": payload.hex()}) + "\n"
                )
                stream.flush()
                batch = msgpack.unpackb(payload, raw=False)
                for event in batch[1]:
                    print(
                        json.dumps(
                            {
                                "rank": self.rank,
                                "type": event.get("type"),
                                "group_idx": event.get("group_idx"),
                                "kind": event.get("kv_cache_spec_kind"),
                                "block_size": event.get("block_size"),
                                "blocks": len(event.get("block_hashes", [])),
                                "tokens": len(event.get("token_ids", [])),
                                "medium": event.get("medium"),
                            },
                            ensure_ascii=False,
                        )
                    )
                self.sequence = sequence
                self.last_timestamp = float(batch[0])

        tasks = [asyncio.create_task(CaptureSubscriber(cfg, discovery, r).run()) for r in range(cfg.workers)]
        try:
            await asyncio.sleep(args.seconds)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    print(json.dumps({"output": str(output), "finished": time.time()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dp4_tp2.json")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--output", default="results/events.jsonl")
    asyncio.run(capture(parser.parse_args()))
