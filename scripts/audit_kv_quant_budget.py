"""Read-only fixed-geometry attention-C8 budget; no quantization or kernel support claim."""

import argparse
import json
from pathlib import Path

from kvcompass_ascend.layout import parse_layouts


def assess(layouts, target_blocks=1238):
    if type(target_blocks) is not int or target_blocks <= 1 or not layouts:
        raise ValueError("invalid target or empty layouts")
    ranks = {}
    for rank, layout in layouts.items():
        groups = layout["groups"]
        if (
            len(groups) != 4
            or [g["kind"] for g in groups].count("full_attention") != 1
            or [g["kind"] for g in groups].count("mamba") != 3
            or len({g["layers"] for g in groups}) != 1
            or len({g["page_size_bytes"] for g in groups}) != 1
            or len({g["block_size"] for g in groups}) != 1
        ):
            raise ValueError("requires measured uniform-page 1 full + 3 Mamba groups")
        full = next(g for g in groups if g["kind"] == "full_attention")
        mamba = [g for g in groups if g["kind"] == "mamba"]
        if full.get("dtype") not in ("torch.bfloat16", "torch.float16"):
            raise ValueError("attention cache must currently be 16 bit")
        page, layers = full["page_size_bytes"], full["layers"]
        raw = [g.get("state_content_size_bytes") for g in mamba]
        blocks = layout["capacity"]["num_blocks"]
        if (
            any(type(n) is not int or n <= 0 or n > page for n in raw)
            or type(blocks) is not int
            or blocks <= 1
            or layers <= 0
            or page <= 0
        ):
            raise ValueError("need actual Mamba raw sizes, layers and pool capacity")
        # Optimistic: no quantization metadata and fully repacked Mamba pages. This is not an allocator.
        floor_page = max((page + 1) // 2, *raw)
        pool_bytes = blocks * page * layers
        modeled_blocks = pool_bytes // (floor_page * layers)
        gap = max(0, target_blocks - blocks) * page * layers
        ranks[str(rank)] = dict(
            measured_blocks=blocks,
            current_block_tokens=full["block_size"],
            measured_pool_page_bytes=page,
            mamba_content_bytes=raw,
            target_blocks_same_geometry=target_blocks,
            additional_bytes_same_geometry=gap,
            additional_GiB_same_geometry=gap / 2**30,
            attention8_unchanged_padding_blocks=blocks,
            attention8_optimistic_repacked_page_bytes=floor_page,
            attention8_optimistic_repacked_blocks=modeled_blocks,
            optimistic_target_reached=modeled_blocks >= target_blocks,
        )
    return dict(
        per_rank=ranks,
        compatibility_verified=False,
        scope="Fixed token-block geometry, fixed modeled pool budget, attention only; recurrent "
        "SSM/conv state stays unchanged. No scale/metadata cost or free-budget remainder modeled. "
        "Actual C8 may change physical block size and group accounting: compare group-aware "
        "capacity at the same context, not block counts across geometries. This calculation "
        "does not enable C8, export calibration weights, compress Mamba or certify NPU kernels.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-log", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--target-blocks", type=int, default=1238)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = assess(
        parse_layouts(Path(args.layout_log).read_text(encoding="utf-8"), args.workers), args.target_blocks
    )
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(args.output)
