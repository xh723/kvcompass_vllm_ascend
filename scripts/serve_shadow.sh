#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${KVCOMPASS_INPROCESS_CONFIG:?Set the absolute path of the calibrated exact R2 config}"
[[ -f "$KVCOMPASS_INPROCESS_CONFIG" ]] || { echo "Missing shadow config" >&2; exit 1; }
export KVCOMPASS_INPROCESS_MODE=shadow
export KVCOMPASS_INPROCESS_LOG="${KVCOMPASS_INPROCESS_LOG:-logs/inprocess_shadow.jsonl}"
export KVCOMPASS_INPROCESS_STATUS="${KVCOMPASS_INPROCESS_STATUS:-logs/inprocess_shadow.status.json}"
# Unset means load all installed plugins. Preserve an existing allowlist, including Ascend entries.
if [[ -v VLLM_PLUGINS ]]; then
    case ",$VLLM_PLUGINS," in
        *,kvcompass_inprocess,*) ;;
        *) export VLLM_PLUGINS="${VLLM_PLUGINS:+$VLLM_PLUGINS,}kvcompass_inprocess" ;;
    esac
fi
exec bash scripts/serve_backend.sh
