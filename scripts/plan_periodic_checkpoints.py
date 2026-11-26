"""Plan a sparse retention interval from actual coarse geometry; no source edits or inference."""

import argparse
import json
from pathlib import Path

from kvcompass_ascend.layout import parse_layouts


def plan(layouts, chunks=4):
    if type(chunks) is not int or not 2 <= chunks <= 16:
        raise ValueError("retention needs 2..16 nominal chunks per segment")
    template, entries = None, {}
    for rank, layout in layouts.items():
        geometry = layout["cache_geometry"]
        block, budget = geometry["hit_alignment_tokens"], geometry["max_num_batched_tokens"]
        if not (
            type(block) is int
            and block > 0
            and budget >= block
            and geometry["hash_block_size"] == geometry["scheduler_block_size"] == block
            and {g["kind"] for g in layout["groups"]} == {"full_attention", "mamba"}
            and all(g["block_size"] == block for g in layout["groups"])
            and layout["mamba_cache_mode"] == "align"
            and layout["enable_prefix_caching"]
        ):
            raise ValueError("requires verified coarse full/Mamba APC geometry")
        nominal_chunk = budget // block * block
        interval = chunks * nominal_chunk
        current = (block, budget, interval, layout["groups"])
        if template is not None and current != template:
            raise ValueError("rank geometries differ")
        template = current
        entries[str(rank)] = dict(
            alignment=block,
            nominal_chunk_tokens=nominal_chunk,
            interval_tokens=interval,
            expected_blocks=layout["capacity"]["num_blocks"],
        )
    if not entries:
        raise ValueError("no layouts")
    return dict(
        retention_interval=template[2],
        chunks_per_segment=chunks,
        per_rank=entries,
        scope="Retention only: masks cannot create states in null/unmaterialized slots. Actual "
        "scheduler chunk ends can differ under load. More retained states consume cache capacity. "
        "Requires a first-fork real-hit and cold-output gate before business measurement.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-log", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = plan(parse_layouts(Path(args.layout_log).read_text(encoding="utf-8"), args.workers), args.chunks)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"PREFIX_CACHE_RETENTION_INTERVAL": report["retention_interval"]}))
