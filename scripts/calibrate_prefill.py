"""Estimate beta from idle, cold, streamed TTFT. Does not calibrate a batched queue model."""

import argparse
import json
import math
import statistics
import time
import uuid
from pathlib import Path

import httpx

from kvcompass_ascend.config import Config
from kvcompass_ascend.service import ResponseObserver


def fit_slope(points: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Return OLS (slope, intercept, r_squared) for (x, y) pairs."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    if len(set(xs)) < 2:
        raise ValueError("need at least two distinct x values for linear regression")
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(ys)
    ss_xx = sum((x - x_mean) ** 2 for x in xs)
    ss_xy = sum((x - x_mean) * (y - y_mean) for x, y in points)
    slope = ss_xy / ss_xx
    intercept = y_mean - slope * x_mean
    ss_tot = sum((y - y_mean) ** 2 for y in ys)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in points)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else (1.0 if ss_res == 0 else 0.0)
    return slope, intercept, r_squared


def pool_beta_vector(betas: list[float]) -> list[float]:
    """Pool per-rank beta_ms_per_token to their arithmetic mean for homogeneous replicas."""
    if not betas:
        raise ValueError("beta vector must be nonempty")
    mean = math.fsum(betas) / len(betas)
    return [mean] * len(betas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dp4_tp2_affinity.json")
    parser.add_argument("--lengths", default="512,1024,2048,4096,8192")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default="configs/dp4_tp2_calibrated.json")
    parser.add_argument("--measurements", default="results/prefill_calibration.json")
    parser.add_argument(
        "--pool-beta",
        action="store_true",
        help="pool per-rank beta_ms_per_token to their arithmetic mean for homogeneous replicas",
    )
    args = parser.parse_args()
    lengths = list(map(int, args.lengths.split(",")))
    if args.repeats < 1 or len(set(lengths)) < 2 or min(lengths) <= 0:
        parser.error("need positive repeats and at least two distinct positive prompt lengths")
    cfg = Config.load(args.config)
    measurements = []
    per_rank_fits = []
    with httpx.Client(base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False) as client:
        for rank in range(cfg.workers):
            points = []
            for length in lengths:
                samples = []
                for _ in range(args.repeats):
                    prompt = (
                        uuid.uuid4().hex + "\n" + ("Calibrate cold prefill on an idle replica. " * length)
                    )
                    response = client.post("/tokenize", json={"model": cfg.served_model, "prompt": prompt})
                    response.raise_for_status()
                    tokens = response.json()["tokens"][:length]
                    if len(tokens) != length:
                        raise RuntimeError("tokenized calibration prompt is shorter than requested")
                    observer = ResponseObserver()
                    start = time.perf_counter()
                    with client.stream(
                        "POST",
                        "/v1/completions",
                        headers={"X-data-parallel-rank": str(rank)},
                        json={
                            "model": cfg.served_model,
                            "prompt": tokens,
                            "max_tokens": 1,
                            "temperature": 0,
                            "stream": True,
                            "stream_options": {"include_usage": True},
                        },
                    ) as response:
                        response.raise_for_status()
                        for chunk in response.iter_bytes():
                            observer.feed(chunk)
                    if observer.first_token_at is None or observer.cached != 0 or observer.error:
                        raise RuntimeError("need generated token and confirmed cold cache (cached_tokens=0)")
                    elapsed = (observer.first_token_at - start) * 1000
                    samples.append(elapsed)
                    measurements.append({"rank": rank, "tokens": len(tokens), "ttft_ms": elapsed})
                points.append((length, statistics.median(samples)))
            slope, intercept, r_squared = fit_slope(points)
            if slope <= 0:
                raise RuntimeError("nonpositive prefill slope: stabilize idle environment and sample again")
            cfg.beta_ms_per_token[rank] = slope
            per_rank_fits.append(
                {
                    "rank": rank,
                    "beta_ms_per_token": slope,
                    "intercept_ms": intercept,
                    "r_squared": r_squared,
                }
            )
    per_rank_beta = list(cfg.beta_ms_per_token)
    if args.pool_beta:
        cfg.beta_ms_per_token = pool_beta_vector(cfg.beta_ms_per_token)
    cfg.validate()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    output = Path(args.measurements)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "measurements": measurements,
                "per_rank_fits": per_rank_fits,
                "per_rank_beta_ms_per_token": per_rank_beta,
                "beta_ms_per_token": cfg.beta_ms_per_token,
                "pooled": bool(args.pool_beta),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "config": args.output,
                "beta_ms_per_token": cfg.beta_ms_per_token,
                "per_rank_beta_ms_per_token": per_rank_beta,
                "pooled": bool(args.pool_beta),
            }
        )
    )


if __name__ == "__main__":
    main()
