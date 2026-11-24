"""Optional engine lookup tracing; calls the real method once and returns its exact result."""

import os
import time
from collections import OrderedDict
from functools import wraps


def install_cache_lookup_observer(manager, rank, emit, *, capacity=4096):
    if getattr(manager, "_kvcompass_lookup_observer", False):
        return
    original = manager.get_computed_blocks
    seen = OrderedDict()

    @wraps(original)
    def lookup(request):
        start = time.monotonic_ns()
        result = original(request)
        end = time.monotonic_ns()
        try:
            # Do not issue a second per-group lookup: even a diagnostic must preserve lookup semantics.
            _, cached, boundary = result
            identity = request.request_id
            signature = (cached, boundary, request.num_computed_tokens)
            previous = seen.pop(identity, None)
            seen[identity] = signature
            if len(seen) > capacity:
                seen.popitem(last=False)
            if previous != signature:
                emit(
                    dict(
                        request_id=identity,
                        rank=rank,
                        pid=os.getpid(),
                        time=time.time(),
                        monotonic_ns=end,
                        lookup_us=(end - start) / 1000,
                        prompt_tokens=request.num_prompt_tokens,
                        num_computed_tokens=request.num_computed_tokens,
                        cached_tokens=cached,
                        shared_prefix_boundary=boundary,
                    )
                )
        except Exception:
            # Observation failure cannot alter inference or cause a second call.
            manager._kvcompass_lookup_observer_errors += 1
        return result

    manager._kvcompass_lookup_observer_errors = 0
    manager.get_computed_blocks = lookup
    manager._kvcompass_lookup_observer = True
