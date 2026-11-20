#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs results
MODEL_PATH="${MODEL_PATH:-/softwarePlatform/models_directory/qwen3.5-9b/}"
EXECUTION_MODE="${EXECUTION_MODE:-graph}"
KVCOMPASS_OBSERVE_EVENTS="${KVCOMPASS_OBSERVE_EVENTS:-1}"
case "$KVCOMPASS_OBSERVE_EVENTS" in
    0|1) ;;
    *) echo "KVCOMPASS_OBSERVE_EVENTS must be 0 or 1" >&2; exit 1 ;;
esac
if [[ "$KVCOMPASS_OBSERVE_EVENTS" == 0 && "${KVCOMPASS_INPROCESS_MODE:-off}" != off ]]; then
    echo "shadow/active requires event observation; A0 must use mode=off" >&2
    exit 1
fi
help_text="$(vllm serve --help=all)"
for option in --kv-events-config --enable-prompt-tokens-details --mamba-cache-mode --device-ids --scheduler-cls; do
    if ! [[ "$help_text" == *"$option"* ]]; then
        echo "Installed vLLM lacks required option: $option" >&2
        exit 1
    fi
done
execution=()
case "$EXECUTION_MODE" in
    graph) execution+=(--compilation-config '{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128],"cudagraph_mode":"FULL_DECODE_ONLY"}') ;;
    eager) execution+=(--enforce-eager) ;;
    *) echo "EXECUTION_MODE must be graph or eager" >&2; exit 1 ;;
esac
cmd=(vllm serve "$MODEL_PATH"
    --served-model-name qwen3.8 --host 0.0.0.0 --port 2411
    --api-server-count 1 --distributed-executor-backend mp
    --data-parallel-size 4 --data-parallel-size-local 4 --tensor-parallel-size 2
    --device-ids 0,1,2,3,4,5,6,7 --max-model-len 262144
    --max-num-batched-tokens 4096 --max-num-seqs 128 --gpu-memory-utilization 0.9
    --enable-prefix-caching --mamba-cache-mode align
    --enable-prompt-tokens-details
    --generation-config vllm --trust-remote-code --async-scheduling)
cmd+=("${execution[@]}")
if [[ "$KVCOMPASS_OBSERVE_EVENTS" == 1 ]]; then
    cmd+=(--scheduler-cls kvcompass_ascend.diagnostics.InspectAsyncScheduler
        --kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:6557","topic":"kvcompass","buffer_steps":10000}')
fi
# Foreground by design: launch under the user's existing supervisor/nohup.
exec "${cmd[@]}"
