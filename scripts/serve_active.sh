#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${KVCOMPASS_INPROCESS_CONFIG:?Set the absolute path of the calibrated in-process config}"
[[ -f "$KVCOMPASS_INPROCESS_CONFIG" ]] || { echo "Missing active config" >&2; exit 1; }
export KVCOMPASS_INPROCESS_MODE=active
export KVCOMPASS_INPROCESS_LOG="${KVCOMPASS_INPROCESS_LOG:-logs/inprocess_active.jsonl}"
export KVCOMPASS_INPROCESS_STATUS="${KVCOMPASS_INPROCESS_STATUS:-logs/inprocess_active.status.json}"
export KVCOMPASS_ACTIVE_DISABLE_FILE="${KVCOMPASS_ACTIVE_DISABLE_FILE:-logs/active.disable}"
export KVCOMPASS_SELECTION_BUDGET_MS="${KVCOMPASS_SELECTION_BUDGET_MS:-10}"
if [[ -v VLLM_PLUGINS ]]; then
    case ",$VLLM_PLUGINS," in
        *,kvcompass_inprocess,*) ;;
        *) export VLLM_PLUGINS="${VLLM_PLUGINS:+$VLLM_PLUGINS,}kvcompass_inprocess" ;;
    esac
fi
exec bash scripts/serve_backend.sh
