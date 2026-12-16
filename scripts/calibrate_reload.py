"""Calibrate DRAM (gamma_ms_per_token) or SSD (gamma_ssd_ms_per_token + ssd_fixed_overhead_ms) reload costs.

Measures paired idle TTFT on the same DP rank and prefix depth:
    delta_ttft_ms = reload_ttft_ms - hbm_ttft_median_ms

Supports three deployment tiers without model/version hardcoding:
  - dram         : standalone KVCompassCPUOffloadConnector per-rank pinned DRAM
  - offload_dram : 3-tier AscendStoreConnector + MemCache shared DRAM
  - offload_ssd  : 3-tier AscendStoreConnector + MemCache + DirStore SSD

Supports both single-session multi-length calibration and per-length restart workflows:
  1) Single session:
       python scripts/calibrate_reload.py --tier dram --config base.json \
         --lengths 8192,24576,40960 --evict-count 6 --evict-length 32768 \
         --measurements results/gamma_dram.json --output bound.json
  2) Per-length fresh-restart workflow (recommended for offload_ssd):
       python scripts/calibrate_reload.py --tier offload_ssd --config base.json \
         --lengths 8192 --evict-count 10 --evict-length 32768 --drop-caches \
         --meta-metrics-url http://127.0.0.1:18000/metrics --require-ssd-hits \
         --measurements results/ssd_8192.json
       # Repeat for remaining lengths, then fit & write back:
       python scripts/calibrate_reload.py --tier offload_ssd --config base.json \
         --fit-from results/ssd_8192.json results/ssd_20480.json results/ssd_32768.json --require-ssd-hits \
         --measurements results/gamma_ssd_fit.json --output bound.json
"""

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import time
import uuid
from pathlib import Path

import httpx
from prometheus_client.parser import text_string_to_metric_families

from kvcompass_ascend.config import Config
from kvcompass_ascend.service import ResponseObserver

TIERS = ("dram", "offload_dram", "offload_ssd")
DEFAULT_SSD_METRIC_REGEX = r"(?:get_hit_ssd|ssd_hit)"


class TextResponseObserver(ResponseObserver):
    """Stream SSE observer that also captures generated text for deterministic SHA256 checks."""

    def __init__(self):
        super().__init__()
        self.text_chunks: list[str] = []

    def object(self, obj: dict) -> None:
        super().object(obj)
        if not isinstance(obj, dict):
            return
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or choice.get("message") or {}
            text = (
                choice.get("text")
                or delta.get("content")
                or delta.get("reasoning")
                or delta.get("reasoning_content")
            )
            if isinstance(text, str) and text:
                self.text_chunks.append(text)

    @property
    def output_text(self) -> str:
        return "".join(self.text_chunks)

    @property
    def output_sha256(self) -> str:
        return hashlib.sha256(self.output_text.encode("utf-8")).hexdigest()


def validate_lengths(
    lengths: list[int],
    *,
    require_mod: int | None = None,
    avoid_mod: int | None = None,
) -> list[int]:
    if not lengths or any(type(v) is not int or v <= 0 for v in lengths):
        raise ValueError("lengths must be positive integers")
    if require_mod is not None:
        if require_mod <= 0:
            raise ValueError("--require-mod must be a positive integer")
        bad = [v for v in lengths if v % require_mod != 0]
        if bad:
            raise ValueError(f"lengths {bad} do not satisfy L % {require_mod} == 0")
    if avoid_mod is not None:
        if avoid_mod <= 0:
            raise ValueError("--avoid-mod must be a positive integer")
        bad = [v for v in lengths if v % avoid_mod == 0]
        if bad:
            raise ValueError(f"lengths {bad} violate L % {avoid_mod} != 0")
    return lengths


def fit_reload_ols(points: list[tuple[float, float]]) -> dict:
    """Fit delta_ttft_ms = intercept_ms + slope_ms_per_token * reused_tokens via OLS."""
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    if len(set(xs)) < 2:
        return {
            "valid": False,
            "error": "need at least two distinct reused token lengths for OLS fit",
            "count": len(points),
            "slope_ms_per_token": None,
            "intercept_ms": None,
            "r_squared": None,
            "points": [{"reused_tokens": x, "delta_ttft_ms": y} for x, y in zip(xs, ys)],
        }
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(ys)
    ss_xx = sum((x - x_mean) ** 2 for x in xs)
    ss_xy = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    slope = ss_xy / ss_xx
    intercept = y_mean - slope * x_mean
    ss_tot = sum((y - y_mean) ** 2 for y in ys)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else (1.0 if ss_res == 0 else 0.0)
    valid = math.isfinite(slope) and math.isfinite(intercept) and math.isfinite(r_squared) and slope > 0
    return {
        "valid": valid,
        "error": None if valid else f"nonpositive or non-finite reload slope ({slope!r})",
        "count": len(points),
        "slope_ms_per_token": slope,
        "intercept_ms": intercept,
        "r_squared": r_squared,
        "points": [
            {
                "reused_tokens": x,
                "delta_ttft_ms": y,
                "predicted_ms": slope * x + intercept,
                "residual_ms": y - (slope * x + intercept),
            }
            for x, y in zip(xs, ys)
        ],
    }


def parse_vllm_cache_counters(metrics_text: str, rank: int) -> dict[str, float | None]:
    """Parse per-rank vLLM prefix_cache_hits and external_prefix_cache_hits from /metrics."""
    targets = {
        "local_hits": ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"),
        "external_hits": ("vllm:external_prefix_cache_hits_total", "vllm:external_prefix_cache_hits"),
    }
    matched: dict[str, float | None] = {"local_hits": None, "external_hits": None}
    fallback: dict[str, float | None] = {"local_hits": None, "external_hits": None}
    rank_label = str(rank)
    for family in text_string_to_metric_families(metrics_text):
        for sample in family.samples:
            for field, names in targets.items():
                if sample.name not in names:
                    continue
                engine = sample.labels.get("engine")
                if engine == rank_label:
                    matched[field] = float(sample.value)
                elif engine is None and fallback[field] is None:
                    fallback[field] = float(sample.value)
    return {field: matched[field] if matched[field] is not None else fallback[field] for field in targets}


def parse_metric_value(text: str, metric_regex: str) -> float | None:
    """Extract a numeric counter matching metric_regex from Prometheus text, JSON, or key=value text."""
    pattern = re.compile(metric_regex, re.IGNORECASE)
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            payload = json.loads(stripped)
        except ValueError:
            payload = None
        if payload is not None:
            values: list[float] = []

            def walk(node, key_path=""):
                if isinstance(node, dict):
                    for k, v in node.items():
                        walk(v, f"{key_path}.{k}" if key_path else str(k))
                elif isinstance(node, list):
                    for item in node:
                        walk(item, key_path)
                elif type(node) in (int, float) and math.isfinite(node) and pattern.search(key_path):
                    values.append(float(node))

            walk(payload)
            if values:
                return sum(values)

    total = 0.0
    found = False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not pattern.search(line):
            continue
        # Prometheus permits a timestamp after the value. A trailing-number
        # regex would turn every scrape interval into apparent SSD reads.
        pair = re.fullmatch(r"[^\s{}=]+\s*[:=]\s*(\S+)", line)
        try:
            if pair:
                value = float(pair.group(1))
            else:
                families = text_string_to_metric_families(line)
                value = next(sample.value for family in families for sample in family.samples)
        except (ValueError, StopIteration):
            return None
        if not math.isfinite(value):
            return None
        total += value
        found = True
    return total if found else None


def drop_os_page_caches() -> None:
    """Flush Linux OS page caches so SSD reload calibration measures true NVMe I/O."""
    subprocess.run(["sync"], check=True)
    Path("/proc/sys/vm/drop_caches").write_text("3\n", encoding="utf-8")


def _fetch_vllm_counters(client: httpx.Client, rank: int) -> dict[str, float | None]:
    try:
        resp = client.get("/metrics")
        resp.raise_for_status()
        return parse_vllm_cache_counters(resp.text, rank)
    except (httpx.HTTPError, ValueError):
        return {"local_hits": None, "external_hits": None}


def _fetch_external_metric(url: str | None, regex: str, timeout: float) -> float | None:
    if not url:
        return None
    resp = httpx.get(url, timeout=timeout, trust_env=False)
    resp.raise_for_status()
    return parse_metric_value(resp.text, regex)


def make_unique_tokens(client: httpx.Client, served_model: str, target_len: int, tag: str) -> list[int]:
    """Generate an exact-length token sequence with a unique prefix block via /tokenize."""
    seed = f"{tag}-{uuid.uuid4().hex}"
    unit = (
        f"Calibration block {seed} measures KV cache transfer latency across storage tiers "
        "using deterministic token sequences without shared prefix collisions. "
    )
    # Estimate ~24 tokens per repeat; overshoot cleanly and trim to exact target_len.
    repeats = max(4, math.ceil(target_len / 18) + 4)
    for _ in range(4):
        prompt = f"{seed}\n" + (unit * repeats)
        resp = client.post("/tokenize", json={"model": served_model, "prompt": prompt})
        resp.raise_for_status()
        tokens = resp.json()["tokens"]
        if len(tokens) >= target_len:
            return list(tokens[:target_len])
        repeats = math.ceil(repeats * (target_len / max(1, len(tokens))) * 1.25) + 4
    raise RuntimeError(f"failed to tokenize prompt to length {target_len}")


def run_completion(
    client: httpx.Client,
    *,
    served_model: str,
    tokens: list[int],
    rank: int,
    max_tokens: int,
    metrics_rank: int | None = None,
    meta_metrics_url: str | None = None,
    ssd_metric_regex: str = DEFAULT_SSD_METRIC_REGEX,
    meta_timeout_s: float = 10.0,
) -> dict:
    """Execute one pinned streaming completion and record TTFT, cache deltas, and output digest."""
    before = _fetch_vllm_counters(client, metrics_rank) if metrics_rank is not None else {}
    ssd_before = _fetch_external_metric(meta_metrics_url, ssd_metric_regex, meta_timeout_s)
    observer = TextResponseObserver()
    started = time.perf_counter()
    error = None
    try:
        with client.stream(
            "POST",
            "/v1/completions",
            headers={"X-data-parallel-rank": str(rank)},
            json={
                "model": served_model,
                "prompt": tokens,
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_bytes():
                observer.feed(chunk)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    after = _fetch_vllm_counters(client, metrics_rank) if metrics_rank is not None else {}
    ssd_after = _fetch_external_metric(meta_metrics_url, ssd_metric_regex, meta_timeout_s)

    def delta(key: str) -> int | None:
        b, a = before.get(key), after.get(key)
        if b is None or a is None:
            return None
        return int(round(a - b))

    ssd_delta = None
    if ssd_before is not None and ssd_after is not None:
        ssd_delta = ssd_after - ssd_before

    ttft_ms = (observer.first_token_at - started) * 1000.0 if observer.first_token_at is not None else None
    failed = bool(error or observer.error or ttft_ms is None)
    return {
        "rank": rank,
        "prompt_tokens": len(tokens),
        "ttft_ms": ttft_ms,
        "cached_tokens": observer.cached,
        "delta_local_hits": delta("local_hits"),
        "delta_external_hits": delta("external_hits"),
        "delta_ssd_hits": ssd_delta,
        "output_sha256": observer.output_sha256 if not failed else None,
        "usage": observer.usage,
        "failed": failed,
        "error": error
        or ("stream error" if observer.error else ("no first token" if ttft_ms is None else None)),
    }


def _positive_ssd_hits(delta) -> bool:
    return type(delta) in (int, float) and math.isfinite(delta) and delta > 0


def evaluate_reload_cycle(
    sample: dict,
    *,
    min_hit: int,
    expected_sha256: str | None,
    check_output: bool,
    metrics_gate: bool,
    require_ssd_hits: bool,
) -> tuple[bool, list[str], int | None]:
    """Validate one reload sample against hard correctness and tier-isolation gates."""
    reasons: list[str] = []
    if sample.get("failed") or sample.get("ttft_ms") is None:
        reasons.append(f"request_failed:{sample.get('error')}")
        return False, reasons, None

    local_delta = sample.get("delta_local_hits")
    ext_delta = sample.get("delta_external_hits")
    cached = sample.get("cached_tokens")

    if metrics_gate:
        if local_delta is None or ext_delta is None:
            reasons.append("missing_vllm_cache_metrics")
        else:
            if local_delta != 0:
                reasons.append(f"unexpected_local_hbm_hit:{local_delta}")
            if ext_delta < min_hit:
                reasons.append(f"external_hit_below_threshold:{ext_delta}<{min_hit}")
        reused = ext_delta
    else:
        if cached is None or cached < min_hit:
            reasons.append(f"cached_tokens_below_threshold:{cached}<{min_hit}")
        reused = cached

    if check_output:
        if not expected_sha256:
            reasons.append("missing_output_reference")
        elif sample.get("output_sha256") != expected_sha256:
            reasons.append("output_sha256_mismatch")

    if require_ssd_hits:
        ssd_delta = sample.get("delta_ssd_hits")
        if not _positive_ssd_hits(ssd_delta):
            reasons.append(f"missing_ssd_hit_delta:{ssd_delta}")

    return len(reasons) == 0, reasons, reused


def calibrate_length(
    client: httpx.Client,
    cfg: Config,
    *,
    length: int,
    rank: int,
    hbm_repeats: int,
    reload_cycles: int,
    evict_count: int,
    evict_length: int,
    evict_all_ranks: bool,
    max_tokens: int,
    min_hit_ratio: float,
    quiet_seconds: float,
    drop_caches: bool,
    strict_hbm_local: bool,
    check_output: bool,
    metrics_gate: bool,
    meta_metrics_url: str | None,
    ssd_metric_regex: str,
    require_ssd_hits: bool,
) -> dict:
    """Run HBM baseline + repeated eviction/reload cycles for one prompt length."""
    min_hit = max(1, int(math.floor(length * min_hit_ratio)))
    main_tokens = make_unique_tokens(client, cfg.served_model, length, f"main-L{length}")

    # 1. Cold warm-up to populate HBM and trigger background offload.
    warm = run_completion(
        client,
        served_model=cfg.served_model,
        tokens=main_tokens,
        rank=rank,
        max_tokens=max_tokens,
        metrics_rank=rank if metrics_gate else None,
    )
    if quiet_seconds > 0:
        time.sleep(quiet_seconds)

    # 2. HBM baseline probes (median of hbm_repeats).
    hbm_samples = []
    valid_hbm_ttfts = []
    reference_sha = warm.get("output_sha256") if not warm.get("failed") else None
    reference_error = None
    if check_output and not reference_sha:
        reference_error = "missing_warm_output"
    for _ in range(hbm_repeats):
        sample = run_completion(
            client,
            served_model=cfg.served_model,
            tokens=main_tokens,
            rank=rank,
            max_tokens=max_tokens,
            metrics_rank=rank if metrics_gate else None,
        )
        ok = not sample["failed"] and sample["ttft_ms"] is not None
        if ok and metrics_gate:
            local_h = sample["delta_local_hits"]
            ext_h = sample["delta_external_hits"]
            if strict_hbm_local:
                ok = local_h is not None and local_h >= min_hit and (ext_h in (None, 0))
            else:
                total_h = (local_h or 0) + (ext_h or 0)
                ok = total_h >= min_hit
        elif ok:
            ok = (sample["cached_tokens"] or 0) >= min_hit
        sample["reasons"] = []
        if ok and check_output:
            if not reference_sha:
                sample["reasons"].append("missing_warm_output")
                ok = False
            elif sample.get("output_sha256") != reference_sha:
                reference_error = "hbm_output_sha256_mismatch"
                sample["reasons"].append(reference_error)
                ok = False
        sample["valid"] = ok
        hbm_samples.append(sample)
        if ok:
            valid_hbm_ttfts.append(sample["ttft_ms"])

    # Never fit a length with conflicting baseline outputs, even if another
    # repeat happened to agree with the warm-up.
    hbm_median = statistics.median(valid_hbm_ttfts) if valid_hbm_ttfts and not reference_error else None

    # 3. Eviction + target-tier reload cycles.
    reload_samples = []
    valid_deltas = []
    valid_reused = []
    for cycle in range(reload_cycles):
        if cycle > 0:
            # Re-populate the prompt before each eviction cycle. SSD reads may rewarm DRAM.
            run_completion(
                client,
                served_model=cfg.served_model,
                tokens=main_tokens,
                rank=rank,
                max_tokens=max_tokens,
            )
            if quiet_seconds > 0:
                time.sleep(quiet_seconds)

        for idx in range(evict_count):
            evict_rank = (rank + idx) % cfg.workers if evict_all_ranks else rank
            filler_tokens = make_unique_tokens(
                client, cfg.served_model, evict_length, f"evict-L{length}-c{cycle}-i{idx}"
            )
            evict_res = run_completion(
                client,
                served_model=cfg.served_model,
                tokens=filler_tokens,
                rank=evict_rank,
                max_tokens=1,
            )
            if evict_res["failed"]:
                raise RuntimeError(
                    f"eviction filler failed at L={length} cycle={cycle} idx={idx}: {evict_res['error']}"
                )

        if quiet_seconds > 0:
            time.sleep(quiet_seconds)
        if drop_caches:
            drop_os_page_caches()

        probe = run_completion(
            client,
            served_model=cfg.served_model,
            tokens=main_tokens,
            rank=rank,
            max_tokens=max_tokens,
            metrics_rank=rank if metrics_gate else None,
            meta_metrics_url=meta_metrics_url,
            ssd_metric_regex=ssd_metric_regex,
        )
        ok, reasons, reused = evaluate_reload_cycle(
            probe,
            min_hit=min_hit,
            expected_sha256=reference_sha,
            check_output=check_output,
            metrics_gate=metrics_gate,
            require_ssd_hits=require_ssd_hits,
        )
        delta_ms = (
            probe["ttft_ms"] - hbm_median
            if ok and hbm_median is not None and probe["ttft_ms"] is not None
            else None
        )
        if reference_error:
            ok = False
            reasons.append(reference_error)
        elif ok and hbm_median is None:
            ok = False
            reasons.append("no_valid_hbm_baseline")
        probe.update(
            cycle=cycle,
            valid=ok,
            reasons=reasons,
            reused_tokens=reused,
            delta_ttft_ms=delta_ms,
        )
        reload_samples.append(probe)
        if ok and delta_ms is not None and reused is not None:
            valid_deltas.append(delta_ms)
            valid_reused.append(reused)

    return {
        "length": length,
        "min_hit": min_hit,
        "rank": rank,
        "warm": warm,
        "reference_error": reference_error,
        "hbm_samples": hbm_samples,
        "hbm_ttft_median_ms": hbm_median,
        "reload_samples": reload_samples,
        "valid_reload_cycles": len(valid_deltas),
        "reused_tokens_median": statistics.median(valid_reused) if valid_reused else None,
        "delta_ttft_median_ms": statistics.median(valid_deltas) if valid_deltas else None,
        "valid": bool(valid_deltas and hbm_median is not None),
    }


def extract_fit_points(records: list[dict]) -> list[tuple[float, float]]:
    """Extract valid (reused_tokens_median, delta_ttft_median_ms) pairs from length summaries."""
    points = []
    for row in records:
        if (
            row.get("valid")
            and row.get("reused_tokens_median")
            and row.get("delta_ttft_median_ms") is not None
        ):
            points.append((float(row["reused_tokens_median"]), float(row["delta_ttft_median_ms"])))
    return points


def _valid_samples(record: dict, field: str) -> list[dict]:
    samples = record.get(field)
    if not isinstance(samples, list) or any(
        not isinstance(s, dict) or type(s.get("valid")) is not bool for s in samples
    ):
        raise ValueError(f"missing or malformed {field}")
    selected = [s for s in samples if s["valid"]]
    if not selected or any(s.get("failed") for s in selected):
        raise ValueError(f"missing successful {field}")
    return selected


def _check_fit_evidence(record: dict, *, check_output: bool, require_ssd_hits: bool) -> None:
    """Recheck the samples used by the original median, never silently drop a cycle."""
    if not (check_output or require_ssd_hits):
        return
    reloads = _valid_samples(record, "reload_samples")
    if record.get("valid_reload_cycles", len(reloads)) != len(reloads):
        raise ValueError("valid_reload_cycles differs from reload_samples")
    if require_ssd_hits and any(not _positive_ssd_hits(s.get("delta_ssd_hits")) for s in reloads):
        raise ValueError("--require-ssd-hits needs a positive delta_ssd_hits for every valid reload")
    if check_output:
        warm = record.get("warm")
        if not isinstance(warm, dict) or warm.get("failed") or not warm.get("output_sha256"):
            raise ValueError("missing successful warm output for --fit-from")
        baselines = _valid_samples(record, "hbm_samples")
        if record.get("reference_error") or any(
            s.get("output_sha256") != warm["output_sha256"] for s in baselines + reloads
        ):
            raise ValueError("warm/HBM/reload output_sha256 mismatch")


def load_length_records(
    paths: list[str | Path], *, tier: str, check_output: bool, require_ssd_hits: bool
) -> list[dict]:
    """Read full JSON reports or tier-tagged JSONL rows and validate before pooling."""
    records: list[dict] = []
    for raw_path in paths:
        text = Path(raw_path).read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"empty calibration file: {raw_path}")
        try:
            items = [json.loads(text)]
        except json.JSONDecodeError:
            items = [json.loads(line) for line in text.splitlines() if line.strip()]
        for item in items:
            if not isinstance(item, dict) or "tier" not in item:
                raise ValueError(f"{raw_path}: missing tier, use the original tier-tagged JSON report")
            if item["tier"] != tier:
                raise ValueError(f"{raw_path}: expected tier {tier}, found {item['tier']!r}")
            rows = item.get("lengths", [item])
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"{raw_path}: expected calibration length records")
            for row in rows:
                if not isinstance(row, dict) or "length" not in row or type(row.get("valid")) is not bool:
                    raise ValueError(f"{raw_path}: malformed calibration length record")
                if row.get("tier", tier) != tier:
                    raise ValueError(f"{raw_path}: length {row['length']} has a conflicting tier")
                if row["valid"]:
                    try:
                        _check_fit_evidence(row, check_output=check_output, require_ssd_hits=require_ssd_hits)
                    except ValueError as exc:
                        raise ValueError(f"{raw_path}: length {row['length']}: {exc}") from exc
                records.append({**row, "tier": tier})
    return records


def apply_calibration_to_config(cfg: Config, tier: str, fit: dict) -> Config:
    """Write fitted reload coefficients into Config according to target tier."""
    if tier not in TIERS:
        raise ValueError(f"unsupported tier: {tier!r}")
    if not fit.get("valid"):
        raise ValueError(f"cannot apply invalid calibration fit: {fit.get('error')}")
    slope = float(fit["slope_ms_per_token"])
    intercept = float(fit["intercept_ms"])
    if tier in ("dram", "offload_dram"):
        cfg.gamma_ms_per_token = slope
    elif tier == "offload_ssd":
        cfg.gamma_ssd_ms_per_token = slope
        cfg.ssd_fixed_overhead_ms = max(0.0, intercept)
    cfg.validate()
    return cfg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tier", choices=TIERS, required=True, help="target reload tier to calibrate")
    parser.add_argument("--config", required=True, help="input KVCompass JSON config")
    parser.add_argument("--output", help="optional output config path to write fitted coefficients")
    parser.add_argument(
        "--measurements", default="results/reload_calibration.json", help="output JSON report path"
    )
    parser.add_argument("--append-jsonl", help="optional JSONL file to append per-length summary rows")
    parser.add_argument(
        "--fit-from",
        nargs="+",
        help="fit tier-tagged JSON/JSONL reports offline, rechecking output and requested SSD evidence",
    )
    parser.add_argument("--lengths", default="8192,20480,32768", help="comma-separated prompt token lengths")
    parser.add_argument(
        "--require-mod", type=int, help="require every length to satisfy L %% N == 0 (e.g. 4096)"
    )
    parser.add_argument(
        "--avoid-mod", type=int, help="require every length to satisfy L %% M != 0 (e.g. 384)"
    )
    parser.add_argument("--rank", type=int, default=0, help="pinned DP rank to probe")
    parser.add_argument(
        "--hbm-repeats", type=int, default=5, help="number of HBM baseline repeats per length"
    )
    parser.add_argument(
        "--reload-cycles", type=int, default=3, help="number of eviction+reload cycles per length"
    )
    parser.add_argument(
        "--evict-count", type=int, default=6, help="number of unique filler prompts per eviction cycle"
    )
    parser.add_argument(
        "--evict-length", type=int, default=32768, help="token length of each eviction filler prompt"
    )
    parser.add_argument(
        "--evict-all-ranks",
        action="store_true",
        help="spread eviction fillers across all DP ranks (useful to spill shared MemCache DRAM to SSD)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=16, help="generated tokens per probe for output SHA256 check"
    )
    parser.add_argument(
        "--min-hit-ratio",
        type=float,
        default=0.8,
        help="minimum fraction of prompt tokens that must be cached/reloaded to accept a sample",
    )
    parser.add_argument(
        "--quiet-seconds", type=float, default=1.5, help="settle delay after warm/eviction phases"
    )
    parser.add_argument(
        "--drop-caches", action="store_true", help="sync and drop Linux OS page caches before reload"
    )
    parser.add_argument(
        "--allow-split-hbm",
        action="store_true",
        help="allow HBM baseline hits to combine local+external cache counters (useful on offload backends)",
    )
    parser.add_argument(
        "--no-check-output", action="store_true", help="disable deterministic output SHA256 gate"
    )
    parser.add_argument(
        "--no-metrics-gate", action="store_true", help="disable vLLM /metrics local==0 external>=min gate"
    )
    parser.add_argument(
        "--meta-metrics-url", help="optional MemCache/MetaService metrics URL for SSD hit gating"
    )
    parser.add_argument(
        "--ssd-metric-regex", default=DEFAULT_SSD_METRIC_REGEX, help="regex matching SSD hit counter"
    )
    parser.add_argument(
        "--require-ssd-hits",
        action="store_true",
        help="require positive SSD hit delta on every fitted reload (--meta-metrics-url or saved evidence)",
    )
    parser.add_argument("--min-r2", type=float, default=0.5, help="minimum R^2 required to accept OLS fit")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    cfg = Config.load(args.config)
    if args.require_ssd_hits and args.tier != "offload_ssd":
        parser.error("--require-ssd-hits requires --tier offload_ssd")
    if args.require_ssd_hits and not args.meta_metrics_url and not args.fit_from:
        parser.error("--require-ssd-hits requires --meta-metrics-url")
    if not 0 <= args.rank < cfg.workers:
        parser.error(f"--rank must be in 0..{cfg.workers - 1}")
    if not 0 < args.min_hit_ratio <= 1.0:
        parser.error("--min-hit-ratio must be in (0, 1]")

    if args.fit_from:
        try:
            length_records = load_length_records(
                args.fit_from,
                tier=args.tier,
                check_output=not args.no_check_output,
                require_ssd_hits=args.require_ssd_hits,
            )
        except ValueError as exc:
            parser.error(str(exc))
    else:
        lengths = validate_lengths(
            [int(x.strip()) for x in args.lengths.split(",") if x.strip()],
            require_mod=args.require_mod,
            avoid_mod=args.avoid_mod,
        )
        length_records = []
        with httpx.Client(base_url=cfg.upstream, timeout=cfg.request_timeout_s, trust_env=False) as client:
            for length in lengths:
                rec = calibrate_length(
                    client,
                    cfg,
                    length=length,
                    rank=args.rank,
                    hbm_repeats=args.hbm_repeats,
                    reload_cycles=args.reload_cycles,
                    evict_count=args.evict_count,
                    evict_length=args.evict_length,
                    evict_all_ranks=args.evict_all_ranks,
                    max_tokens=args.max_tokens,
                    min_hit_ratio=args.min_hit_ratio,
                    quiet_seconds=args.quiet_seconds,
                    drop_caches=args.drop_caches,
                    strict_hbm_local=not args.allow_split_hbm,
                    check_output=not args.no_check_output,
                    metrics_gate=not args.no_metrics_gate,
                    meta_metrics_url=args.meta_metrics_url,
                    ssd_metric_regex=args.ssd_metric_regex,
                    require_ssd_hits=args.require_ssd_hits,
                )
                # Standalone JSONL rows must carry the same provenance as full reports.
                rec["tier"] = args.tier
                length_records.append(rec)
                if args.append_jsonl:
                    jpath = Path(args.append_jsonl)
                    jpath.parent.mkdir(parents=True, exist_ok=True)
                    with jpath.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(rec) + "\n")

    points = extract_fit_points(length_records)
    fit = fit_reload_ols(points)
    passed = bool(fit["valid"] and (fit["r_squared"] is not None) and fit["r_squared"] >= args.min_r2)
    if fit["valid"] and not passed:
        fit["error"] = f"r_squared {fit['r_squared']:.4f} below --min-r2 {args.min_r2}"

    report = {
        "tier": args.tier,
        "config": args.config,
        "passed": passed,
        "min_r2": args.min_r2,
        "fit": fit,
        "lengths": length_records,
    }
    mpath = Path(args.measurements)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary = {
        "tier": args.tier,
        "passed": passed,
        "count": fit["count"],
        "slope_ms_per_token": fit["slope_ms_per_token"],
        "intercept_ms": fit["intercept_ms"],
        "r_squared": fit["r_squared"],
        "measurements": str(mpath),
        "error": fit.get("error"),
    }
    if passed and args.output:
        apply_calibration_to_config(cfg, args.tier, fit)
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
        summary["output_config"] = str(out)
        if args.tier in ("dram", "offload_dram"):
            summary["gamma_ms_per_token"] = cfg.gamma_ms_per_token
        else:
            summary["gamma_ssd_ms_per_token"] = cfg.gamma_ssd_ms_per_token
            summary["ssd_fixed_overhead_ms"] = cfg.ssd_fixed_overhead_ms

    print(json.dumps(summary, indent=2))
    # In single-length collection mode (no --output and len == 1), succeed if that length is valid.
    if not args.fit_from and not args.output and len(length_records) == 1 and length_records[0]["valid"]:
        return
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
