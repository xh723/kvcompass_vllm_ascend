#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -n "${QUANTIZATION:-}" || -n "${NUM_GPU_BLOCKS_OVERRIDE:-}" ]]; then
    echo "Unset QUANTIZATION and NUM_GPU_BLOCKS_OVERRIDE for the BF16 capacity probe" >&2
    exit 1
fi
if [[ "${DP_SIZE:-2}" != 2 || "${TP_SIZE:-4}" != 4 || "${EXECUTION_MODE:-graph}" != graph ]]; then
    echo "This capacity probe uses DP2/TP4 and graph execution" >&2
    exit 1
fi
if [[ "${MAX_MODEL_LEN:-262144}" != 262144 || "${MAX_NUM_BATCHED_TOKENS:-4096}" != 4096 ||
      "${MAX_NUM_SEQS:-128}" != 128 || "${GPU_MEMORY_UTILIZATION:-0.9}" != 0.9 ]]; then
    echo "Restore the frozen BF16 maxlen/batch/seq/memory settings before a graph-only probe" >&2
    exit 1
fi
export MODEL_PATH="${MODEL_PATH:-/softwarePlatform/models_directory/Qwen3.8-27B/}"
export DP_SIZE=2 TP_SIZE=4 EXECUTION_MODE=graph
export KVCOMPASS_INPROCESS_MODE=off KVCOMPASS_ACTIVE_PASSTHROUGH=0
export KVCOMPASS_PREFIX_AUDIT_ALIGNMENT=0 KVCOMPASS_PREFIX_LEARNING=off KVCOMPASS_PREFIX_LEARNING_ALIGNMENT=0
export KVCOMPASS_OBSERVE_EVENTS=1 KVCOMPASS_HYBRID_RETENTION=semantic KVCOMPASS_CACHE_REPLACEMENT=native
export KVCOMPASS_TRACE_CACHE_LOOKUPS=1 KVCOMPASS_TRACE_CACHE_GROUPS=0 KVCOMPASS_TRACE_CHECKPOINTS=0
export COMPILATION_CONFIG='{"cudagraph_capture_sizes":[1,4,8,12,16,24,32],"cudagraph_mode":"FULL_DECODE_ONLY"}'
# Startup only. No health-generation request, warmup, calibration or AISBench is launched here.
exec bash scripts/serve_backend.sh
