#!/usr/bin/env bash
# =============================================================================
# 单机 8 卡 910B (vLLM Ascend 0.30.0+ / CANN 9.2.1)：
# 三级卸载 (AscendStoreConnector / MemCache + DirStore SSD) + KVCompass 三级调度
#
# 同时支持三种运行态（均保证独立 HBM+DRAM 脚本 serve_backend.sh 互不干扰）：
#   1) KVCOMPASS_INPROCESS_MODE=off  KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1
#      → 原生 DP + 三级卸载对照臂（同时产出含 engine_state_offload_tiers 的布局日志）
#   2) KVCOMPASS_INPROCESS_MODE=active KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1
#      → 三级卸载 + KVCompass 完整三级调度（HBM + 共享 MemCache DRAM + 共享 DirStore SSD）
#   3) KVCOMPASS_INPROCESS_MODE=active KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=0
#      → 三级卸载 + KVCompass 仅本地 HBM 调度（用于与完整三级调度做消融对照）
# 共享 DRAM-only 对照用 MMC_STORAGE_ENABLED=0 KVCOMPASS_ENGINE_STATE_SSD=0。
# 切回三级用 MMC_STORAGE_ENABLED=1 KVCOMPASS_ENGINE_STATE_SSD=1，并重启 MetaService。
# =============================================================================
set -eo pipefail

# ---------------------------- 可调参数 ---------------------------------------
MEM_PER_NPU="${MEM_PER_NPU:-40}"                 # 每个 rank 贡献的 MemCache DRAM (GB)
KV_DIR="${KV_DIR:-/home/kvcache}"                # DirStore SSD 落盘目录
PROTOCOL="${PROTOCOL:-host_shm}"                 # 单机验证默认 host_shm
SHM_SIZE="${SHM_SIZE:-512G}"                     # /dev/shm 大小（须 > 8*MEM_PER_NPU）
HUGEPAGES="${HUGEPAGES:-200000}"
MODEL_PATH="${MODEL_PATH:-/softwarePlatform/models_directory/Qwen3.8-9B-Distill/}"
SERVED_NAME="${SERVED_NAME:-qwen3.8}"
VLLM_PORT="${VLLM_PORT:-2411}"
BACKEND_ID="${MMC_LOCAL_SERVICE_BACKEND_ID:-1}"
META_LOG="${META_LOG:-/tmp/mmc_meta_service.log}"
META_METRICS_PORT="${META_METRICS_PORT:-18000}"
RESTART_META="${RESTART_META:-1}"                # 默认每次重启 MetaService，避免清 KV_DIR 后元数据错乱或 A/B 串扰
MMC_STORAGE_ENABLED="${MMC_STORAGE_ENABLED-1}" # 物理 DirStore 开关，独立于 EngineState

# ---------------------------- KVCompass 参数 ---------------------------------
KVCOMPASS_ROOT="${KVCOMPASS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
KVCOMPASS_CONFIG="${KVCOMPASS_CONFIG:-${KVCOMPASS_ROOT}/configs/qwen9b_dp4tp2_030_offload_3tier_bound.local.json}"
DP_SIZE="${DP_SIZE:-4}"
TP_SIZE="${TP_SIZE:-2}"
RUN="${RUN:-${KVCOMPASS_ROOT}/logs/kvcompass_offload_030_$(date +%Y%m%d_%H%M%S)}"

CONFIG_DIR=/usr/local/memcache_hybrid/latest/config
MMC_META_CONFIG_PATH="${CONFIG_DIR}/mmc-meta.conf"
MMC_LOCAL_CONFIG_PATH="${CONFIG_DIR}/mmc-local.conf"
export MMC_META_CONFIG_PATH MMC_LOCAL_CONFIG_PATH

log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "[$(date '+%F %T')] ERROR: $*" >&2; exit 1; }

# ---------------------------- 前置检查 ---------------------------------------
[[ "${MMC_STORAGE_ENABLED}" =~ ^[01]$ ]] || die "MMC_STORAGE_ENABLED 必须为 0 或 1"
[[ "${RESTART_META}" =~ ^[01]$ ]] || die "RESTART_META 必须为 0 或 1"
export KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS="${KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS:-1}"
export KVCOMPASS_ENGINE_STATE_SSD="${KVCOMPASS_ENGINE_STATE_SSD-${MMC_STORAGE_ENABLED}}"
[[ "${KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS}" =~ ^[01]$ ]] || die "KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS 必须为 0 或 1"
[[ "${KVCOMPASS_ENGINE_STATE_SSD}" =~ ^[01]$ ]] || die "KVCOMPASS_ENGINE_STATE_SSD 必须为 0 或 1"
if [[ "${KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS}" == 1 && "${KVCOMPASS_ENGINE_STATE_SSD}" != "${MMC_STORAGE_ENABLED}" ]]; then
    die "分层观察时 KVCOMPASS_ENGINE_STATE_SSD 必须与 MMC_STORAGE_ENABLED 一致"
fi
[ -f "${MMC_META_CONFIG_PATH}" ]  || die "找不到 ${MMC_META_CONFIG_PATH}，请先安装 memcache_hybrid"
[ -f "${MMC_LOCAL_CONFIG_PATH}" ] || die "找不到 ${MMC_LOCAL_CONFIG_PATH}，请先安装 memcache_hybrid"
[ -f /usr/local/memfabric_hybrid/set_env.sh ] || die "找不到 memfabric set_env.sh"
[ -f /usr/local/memcache_hybrid/set_env.sh ]  || die "找不到 memcache set_env.sh"
[ -d "${MODEL_PATH}" ] || die "模型目录不存在: ${MODEL_PATH}"
if [ "${KVCOMPASS_INPROCESS_MODE:-active}" != "off" ]; then
    [ -f "${KVCOMPASS_CONFIG}" ] || die "找不到 KVCompass 配置: ${KVCOMPASS_CONFIG}"
fi
python -c "import kvcompass_ascend" 2>/dev/null || die "kvcompass_ascend 未安装，请先 pip install --no-deps --no-build-isolation -e ${KVCOMPASS_ROOT}"

# ---------------------------- 环境准备 ---------------------------------------
export PYTHONHASHSEED=0
export MF_CONFIG_STORE_HEARTBEAT_TIMEOUT_S="${MF_CONFIG_STORE_HEARTBEAT_TIMEOUT_S:-600}"

log "配置 hugepages=${HUGEPAGES}（2MB/页）"
echo "${HUGEPAGES}" > /proc/sys/vm/nr_hugepages || die "写入 nr_hugepages 失败"
log "当前 HugePages_Total: $(grep HugePages_Total /proc/meminfo | awk '{print $2}')"

log "调整 /dev/shm 大小"
if [ "${PROTOCOL}" = "host_shm" ]; then
    mount -o remount,size="${SHM_SIZE}" /dev/shm
else
    mount -o remount,size=32G /dev/shm
fi

log "source 运行环境（自动兼容 CANN 9.2.1 路径）"
set +u
if [ -f /usr/local/Ascend/cann/set_env.sh ]; then
    source /usr/local/Ascend/cann/set_env.sh
elif [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
else
    die "未找到 CANN set_env.sh"
fi
[ -f /usr/local/Ascend/nnal/atb/set_env.sh ] && source /usr/local/Ascend/nnal/atb/set_env.sh
source /usr/local/memfabric_hybrid/set_env.sh
source /usr/local/memcache_hybrid/set_env.sh

log "修改 memcache 配置，dram.size=${MEM_PER_NPU}GB, protocol=${PROTOCOL}, storage=${MMC_STORAGE_ENABLED}"
local_config=(python "${KVCOMPASS_ROOT}/scripts/configure_memcache_storage.py"
    --config "${MMC_LOCAL_CONFIG_PATH}" --storage-enabled "${MMC_STORAGE_ENABLED}"
    --memory "${MEM_PER_NPU}" --protocol "${PROTOCOL}" --directory "${KV_DIR}")
if [[ "${RESTART_META}" == 0 ]]; then local_config+=(--reuse-meta); fi
"${local_config[@]}" --apply

sed -i "s#ock.mmc.log_level.*#ock.mmc.log_level = error#g" "${MMC_META_CONFIG_PATH}"
sed -i "s#ock.mmc.evict_threshold_high.*#ock.mmc.evict_threshold_high = 70#g" "${MMC_META_CONFIG_PATH}"
sed -i "s#ock.mmc.evict_threshold_low.*#ock.mmc.evict_threshold_low = 60#g" "${MMC_META_CONFIG_PATH}"

# 清理残留 lookup IPC socket，避免重启绑定冲突
rm -f /tmp/lookup_rpc_port_*

# ---------------------------- 拉起/重启 MetaService --------------------------
if [ "${RESTART_META}" = "1" ]; then
    log "重启 MetaService"
    pkill -f "/tmp/start_meta.py" 2>/dev/null || true
    sleep 2
    if curl -sf "http://127.0.0.1:${META_METRICS_PORT}/health" >/dev/null 2>&1; then
        die "旧 MetaService 仍在运行，停止服务后再重试"
    fi
    if [[ "${MMC_STORAGE_ENABLED}" == 1 ]]; then
        log "重建专用 DirStore 缓存目录 ${KV_DIR}"
        rm -rf -- "${KV_DIR}"
        mkdir -p "${KV_DIR}"
    fi
fi

META_READY=0
if curl -sf "http://127.0.0.1:${META_METRICS_PORT}/health" >/dev/null 2>&1; then
    log "检测到 MetaService 已在运行，跳过启动"
    META_READY=1
fi
if [ "${META_READY}" -eq 0 ]; then
    if [[ "${MMC_STORAGE_ENABLED}" == 1 ]]; then mkdir -p "${KV_DIR}"; fi
    log "后台拉起 MetaService，日志: ${META_LOG}"
    cat > /tmp/start_meta.py <<'EOF'
from memcache_hybrid import MetaService
MetaService.main()
EOF
    nohup python /tmp/start_meta.py > "${META_LOG}" 2>&1 &
    META_PID=$!
    log "MetaService PID=${META_PID}"
    log "等待 MetaService 就绪（最多 120s）..."
    for _ in $(seq 1 120); do
        if curl -sf "http://127.0.0.1:${META_METRICS_PORT}/health" >/dev/null 2>&1; then META_READY=1; break; fi
        if ! kill -0 "${META_PID}" 2>/dev/null; then tail -n 50 "${META_LOG}" >&2 || true; die "MetaService 进程已退出"; fi
        sleep 1
    done
    [ "${META_READY}" -eq 1 ] || { tail -n 50 "${META_LOG}" >&2 || true; die "MetaService 120s 内未就绪"; }
    log "MetaService 就绪"
fi

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MMC_LOCAL_SERVICE_BACKEND_ID="${BACKEND_ID}"

# ---------------------------- 叠加 KVCompass 环境变量 -------------------------
mkdir -p "${RUN}"
log "KVCompass RUN 目录: ${RUN}"

export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_ENGINE_STATE_ENABLED="${KVCOMPASS_ENGINE_STATE_ENABLED:-1}"
export KVCOMPASS_ENGINE_STATE_OFFLOAD="${KVCOMPASS_ENGINE_STATE_OFFLOAD:-1}"
export KVCOMPASS_ENGINE_STATE_DRAM=0                                                       # 必须为 0（与 AscendStoreConnector 互斥）
export KVCOMPASS_OFFLOAD_TIER_POLL_S="${KVCOMPASS_OFFLOAD_TIER_POLL_S:-0.1}"
export KVCOMPASS_OFFLOAD_TIER_BATCH="${KVCOMPASS_OFFLOAD_TIER_BATCH:-1024}"
export KVCOMPASS_OFFLOAD_TIER_TTL_S="${KVCOMPASS_OFFLOAD_TIER_TTL_S:-10}"
export KVCOMPASS_OFFLOAD_TIER_MAX_FAILURES="${KVCOMPASS_OFFLOAD_TIER_MAX_FAILURES:-3}"
export KVCOMPASS_ENGINE_STATE_BASE_PORT="${KVCOMPASS_ENGINE_STATE_BASE_PORT:-7557}"
export KVCOMPASS_HYBRID_RETENTION="${KVCOMPASS_HYBRID_RETENTION:-observe}"
export KVCOMPASS_CACHE_REPLACEMENT="${KVCOMPASS_CACHE_REPLACEMENT:-native}"
export KVCOMPASS_TRACE_CHECKPOINTS="${KVCOMPASS_TRACE_CHECKPOINTS:-0}"
export KVCOMPASS_TRACE_CACHE_LOOKUPS="${KVCOMPASS_TRACE_CACHE_LOOKUPS:-0}"                 # 压测保持 0，排障再开 1
export KVCOMPASS_TRACE_CACHE_GROUPS="${KVCOMPASS_TRACE_CACHE_GROUPS:-0}"
export KVCOMPASS_BATCH_PROFILE="${KVCOMPASS_BATCH_PROFILE:-0}"
export KVCOMPASS_SELECTION_BUDGET_MS="${KVCOMPASS_SELECTION_BUDGET_MS:-10}"
export KVCOMPASS_MAX_QUERY_CUTS="${KVCOMPASS_MAX_QUERY_CUTS:-512}"
export KVCOMPASS_GLOBAL_DP_SIZE="${DP_SIZE}"
export KVCOMPASS_INPROCESS_MODE="${KVCOMPASS_INPROCESS_MODE:-active}"
export KVCOMPASS_ACTIVE_PASSTHROUGH="${KVCOMPASS_ACTIVE_PASSTHROUGH:-0}"
export KVCOMPASS_INPROCESS_CONFIG="${KVCOMPASS_CONFIG}"
export KVCOMPASS_PREFIX_LEARNING="${KVCOMPASS_PREFIX_LEARNING:-off}"
export KVCOMPASS_PREFIX_LEARNING_ALIGNMENT="${KVCOMPASS_PREFIX_LEARNING_ALIGNMENT:-0}"
export KVCOMPASS_INFLIGHT_COALESCE="${KVCOMPASS_INFLIGHT_COALESCE:-1}"                      # 1=尝试同前缀同址，实际复用以引擎反馈为准
export KVCOMPASS_INFLIGHT_COALESCE_MAX_SKEW="${KVCOMPASS_INFLIGHT_COALESCE_MAX_SKEW:-2}"
export KVCOMPASS_INPROCESS_LOG="${RUN}/kvcompass.journal.jsonl"
export KVCOMPASS_INPROCESS_STATUS="${RUN}/kvcompass.status.json"
export KVCOMPASS_RECOVERY_REQUEST_FILE="${RUN}/kv.recovery"
export KVCOMPASS_ACTIVE_DISABLE_FILE="${RUN}/kvcompass.disable"
rm -f "${KVCOMPASS_ACTIVE_DISABLE_FILE}"

# 保留 vllm_ascend 全部插件（ascend_kv_connector 等），仅在外部显式设置 VLLM_PLUGINS 时追加 kvcompass_inprocess
if [ -n "${VLLM_PLUGINS:-}" ]; then
    case ",${VLLM_PLUGINS}," in
        *,kvcompass_inprocess,*) ;;
        *) export VLLM_PLUGINS="${VLLM_PLUGINS},kvcompass_inprocess" ;;
    esac
fi

# ---------------------------- 启动 vLLM 0.30.0+ ------------------------------
"${local_config[@]}" --check-only
# 不设置时沿用 9B 的已验证参数。显式设置为空时保留权重原生 RoPE 或停用 MTP。
if [[ ! -v HF_OVERRIDES ]]; then
    HF_OVERRIDES='{"text_config": {"rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "yarn", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "factor": 4.0, "original_max_position_embeddings": 262144}}}'
fi
if [[ ! -v SPECULATIVE_CONFIG ]]; then
    SPECULATIVE_CONFIG='{"method": "mtp", "num_speculative_tokens": 3, "enforce_eager": true}'
fi
if [[ -z "${COMPILATION_CONFIG:-}" ]]; then
    COMPILATION_CONFIG='{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512], "cudagraph_mode":"FULL_DECODE_ONLY"}'
fi
model_args=()
if [[ -n "${HF_OVERRIDES}" ]]; then model_args+=(--hf-overrides "${HF_OVERRIDES}"); fi
if [[ -n "${SPECULATIVE_CONFIG}" ]]; then model_args+=(--speculative-config "${SPECULATIVE_CONFIG}"); fi
log "启动 vLLM：${SERVED_NAME} @ :${VLLM_PORT}（DP${DP_SIZE} x TP${TP_SIZE}，mode=${KVCOMPASS_INPROCESS_MODE}，offload_tiers=${KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS}，state_ssd=${KVCOMPASS_ENGINE_STATE_SSD}）"
exec vllm serve "${MODEL_PATH}" \
    --served-model-name "${SERVED_NAME}" \
    --host 0.0.0.0 \
    --port "${VLLM_PORT}" \
    --api-server-count 1 \
    --distributed-executor-backend mp \
    --data-parallel-size "${DP_SIZE}" \
    --data-parallel-size-local "${DP_SIZE}" \
    --tensor-parallel-size "${TP_SIZE}" \
    --max-model-len "${MAX_MODEL_LEN:-262144}" \
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-4096}" \
    --max-num-seqs "${MAX_NUM_SEQS:-128}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}" \
    --enable-prefix-caching \
    --mamba-cache-dtype bfloat16 \
    --mamba-ssm-cache-dtype bfloat16 \
    --mm-processor-cache-gb 0 \
    --enable-prompt-tokens-details \
    --compilation-config "${COMPILATION_CONFIG}" \
    --generation-config vllm \
    --trust-remote-code \
    --allowed-local-media-path / \
    --async-scheduling \
    --additional-config '{"enable_cpu_binding":true}' \
    --scheduler-cls kvcompass_ascend.diagnostics.InspectAsyncScheduler \
    --kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:6557","topic":"kvcompass","buffer_steps":10000}' \
    --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"lookup_rpc_port":"0","load_async":true}}' \
    "${model_args[@]}"
