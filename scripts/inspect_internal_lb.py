"""Record the installed dispatch method instead of inferring its mechanism from APC hits."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/internal_lb_source.json")
    parser.add_argument(
        "--upstream", help="Read OpenAPI to discover cache reset routes; never executes a reset"
    )
    args = parser.parse_args()
    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    method = DPLBAsyncMPClient.get_core_engine_for_request
    source = inspect.getsource(method)
    result = {
        "class": str(DPLBAsyncMPClient),
        "module_file": inspect.getfile(method),
        "sha256": hashlib.sha256(source.encode()).hexdigest(),
        "source": source,
        "note": "Inspect the recorded installed method; cache hit totals do not establish prefix affinity.",
    }
    if args.upstream:
        try:
            with httpx.Client(base_url=args.upstream, timeout=10, trust_env=False) as client:
                response = client.get("/openapi.json")
                response.raise_for_status()
                result["cache_reset_routes"] = {
                    path: spec
                    for path, spec in response.json().get("paths", {}).items()
                    if "reset" in path and "cache" in path
                }
        except (httpx.HTTPError, ValueError) as exc:
            result["openapi_error"] = type(exc).__name__ + ": " + str(exc)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(str(output))


if __name__ == "__main__":
    main()
