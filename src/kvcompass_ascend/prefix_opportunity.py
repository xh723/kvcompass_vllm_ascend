"""Opt-in signatures of actual API-rendered token prefixes; not cache residency evidence."""

import struct

from .index import new_digest


def sketch(tokens, namespace, alignment, limit=512):
    blocks = (len(tokens) - 1) // alignment
    if blocks > limit:
        return dict(available=False, reason="prefix_budget", alignment=alignment)
    packed = memoryview(struct.pack(f"<{blocks * alignment}I", *tokens[: blocks * alignment]))
    state, prefixes = new_digest(namespace), []
    for block in range(blocks):
        state.update(packed[block * alignment * 4 : (block + 1) * alignment * 4])
        prefixes.append([(block + 1) * alignment, state.hexdigest()])
    return dict(
        available=True, alignment=alignment, prefixes=prefixes, scheme="namespace-sha256-u32le-cumulative-v1"
    )
