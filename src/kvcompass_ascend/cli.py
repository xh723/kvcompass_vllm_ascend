import argparse
import logging

import uvicorn

from .config import Config
from .service import create_app


def main():
    parser = argparse.ArgumentParser(description="Run the KVCompass CPU discovery/router process")
    parser.add_argument("--config", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2410)
    parser.add_argument("--log-file")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        filename=args.log_file,
        encoding="utf-8" if args.log_file else None,
    )
    cfg = Config.load(args.config)
    # Multiple uvicorn workers would have independent discovery/load state.
    uvicorn.run(create_app(cfg), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
