"""Derive an observation-only relay configuration and serve its loopback ports."""

import argparse
import asyncio
from dataclasses import replace
from urllib.parse import urlparse

from kvcompass_ascend.config import Config
from kvcompass_ascend.faults import FaultRelay
from kvcompass_ascend.native_build import save_progress


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-config", required=True)
    parser.add_argument("--event-base-port", type=int, default=15557)
    parser.add_argument("--replay-base-port", type=int, default=16557)
    parser.add_argument("--metrics-port", type=int, default=12411)
    parser.add_argument("--control", default="logs/fault_control.json")
    parser.add_argument("--status", default="logs/fault_relay.status.json")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    upstream = urlparse(cfg.upstream)
    if cfg.event_host not in ("localhost", "127.0.0.1") or upstream.hostname not in (
        "localhost",
        "127.0.0.1",
    ):
        parser.error("this fault experiment supports the current loopback deployment only")
    if upstream.scheme != "http" or upstream.path not in ("", "/"):
        parser.error("expected a local HTTP metrics upstream without a path")
    routes = [("metrics", args.metrics_port, upstream.hostname, upstream.port or 80)]
    for rank in range(cfg.workers):
        routes += [
            ("events", args.event_base_port + rank, cfg.event_host, cfg.event_base_port + rank),
            ("events", args.replay_base_port + rank, cfg.event_host, cfg.replay_base_port + rank),
        ]
    if {r[1] for r in routes} & {r[3] for r in routes}:
        parser.error("relay listen ports must not overlap target ports")
    modified = replace(
        cfg,
        event_host="127.0.0.1",
        event_base_port=args.event_base_port,
        replay_base_port=args.replay_base_port,
        upstream=f"http://127.0.0.1:{args.metrics_port}",
    )
    modified.validate()
    save_progress(args.output_config, modified.to_dict())
    asyncio.run(FaultRelay(routes, args.control, args.status).run())


if __name__ == "__main__":
    main()
