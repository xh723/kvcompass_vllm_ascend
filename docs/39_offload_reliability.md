# vLLM Ascend 0.30.0 单机可靠性验收与四臂回归

本轮固定 B2 和 A3 Q0 的调度规则。主要指标为完成相同有效工作量的输出 token/s。功能探针、校准、故障复现、性能压测分开启动。使用现有 AISBench 和 aisbench_auto_tools_prefix，保留有序输入与逐条输出。

## 1. 本轮范围

| 项目 | 生效范围与验收重点 |
|---|---|
| D1 | 对 0.30.0 的 AscendStoreConnector、MemCache、kv_both、异步非分层传输、全组可缓存、混合 align 且启用 Eagle/MTP 的组合，在 worker 查询前限制最后可复用边界。仍走一次原生联合查询。若本地已覆盖上限，或 worker 的结果与合法边界不符，不提交该外部计划。A1 与 A3 同时启用。 |
| D2 | 收到 invalid_block_ids 后，先隔离该 rank 的旧视图，由 vLLM 处置请求，再用原生块表与已有描述交集恢复。撤销外层证据、废弃旧快照租约、拒绝晚到回复，API 获取新快照。无法验证块表或发现独立契约错误时继续安全回退。 |
| D6 | 统一用一个共享卸载脚本，显式写入并读回 MemCache 的物理开关，同时校验分层观测开关。 |
| 统计 | 从完整 Prometheus 样本按 engine 做差，分开 lookup 命中、实际 prefill 来源及 MemCache 访问数。矩阵支持自定义请求量、并发、DP 数和定长输出。 |

D1 消除的是以算术方式回退一块时选中不存在的稀疏 Mamba checkpoint 这条路径。不能仅凭 -3007 和受影响的 token 数认定现场两次都出在这里。原生查询完成后到 Get 前发生的物理替换仍可能报错。保持 failure_policy=fail，混合模型不要强开 recompute。D2 不重试或篡改首个失败请求，不放宽健康检查。独立 CPU offload connector、纯 HBM 不安装共享卸载的恢复逻辑。

## 2. 准备

先停止使用这个 editable checkout 的服务。检查服务器热修，确认差异只属于旧 storage.enabled 补丁时，才执行注释中的单文件暂存。保留其他现场变更，更新后不要把旧补丁自动覆盖回来。

```bash
cd /softwarePlatform/l00951468/kvcompass_vllm_ascend
git status --short --branch
git diff HEAD -- scripts/deploy_offload_kvcompass_030.sh
# git stash push -m keep-server-storage-hotfix -- scripts/deploy_offload_kvcompass_030.sh
git switch main-0.30.0
git pull --ff-only origin main-0.30.0
git rev-parse HEAD
python -m pip install -e . --no-deps --no-build-isolation
python -m pytest -q
bash -n scripts/deploy_offload_kvcompass_030.sh
```

**使用独占测试机。** 共享卸载启动器会修改 hugepages、/dev/shm、MemCache 配置，清理 lookup IPC，重启 MetaService，并在三级模式重建 KV_DIR。确认该目录专供本次试验使用，切勿指向已有数据目录。先备份 mmc-local.conf 与 mmc-meta.conf，核对设备、端口和权限。若配置没有唯一的有效 storage.enabled、dram.size、protocol 和三级所需的 dir_store.base_path，先核对实际安装及配置格式。不要启用裸盘 UBSIO。

9B 回归沿用 d88a575 的实际模型路径、MTP、图、retention、采样参数与标定。以下示例按 9B DP4×TP2、MTP3、observe、device_rdma、每卡 16 GB 编写。若与归档不同，以冻结启动参数为准，记录差异。脚本默认为 host_shm 和每卡 40 GB，测试时显式覆盖。

```bash
export D="$PWD/results/reliability_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$D"
export MODEL_PATH=/softwarePlatform/models_directory/Qwen3.8-9B-Distill/
export DP_SIZE=4 TP_SIZE=2 VLLM_PORT=2411 SERVED_NAME=qwen3.8 SERVED_MODEL_NAME=qwen3.8
export MAX_MODEL_LEN=262144 MAX_NUM_BATCHED_TOKENS=4096 MAX_NUM_SEQS=128 GPU_MEMORY_UTILIZATION=0.9
export MAMBA_CACHE_DTYPE=bfloat16 MAMBA_SSM_CACHE_DTYPE=bfloat16 MM_PROCESSOR_CACHE_GB=0
export ADDITIONAL_CONFIG='{"enable_cpu_binding":true}' EXECUTION_MODE=graph
export COMPILATION_CONFIG='{"cudagraph_capture_sizes":[1,4,8,12,16,24,32,48,56,64,72,84,96,108,112,128,160,172,196,200,212,232,272,288,312,328,344,360,384,400,416,432,448,480,512],"cudagraph_mode":"FULL_DECODE_ONLY"}'
export HF_OVERRIDES='{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":4.0,"original_max_position_embeddings":262144}}}'
export SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}'
export PROTOCOL=device_rdma MEM_PER_NPU=16 RESTART_META=1 KV_DIR=/home/kvcache/kvcompass-p0
export MMC_LOCAL_CONFIG_PATH=/usr/local/memcache_hybrid/latest/config/mmc-local.conf
export META_METRICS_URL=http://127.0.0.1:18000/metrics
export KVCOMPASS_ENGINE_STATE_ENABLED=1 KVCOMPASS_ENGINE_STATE_DRAM=0 KVCOMPASS_ENGINE_STATE_BASE_PORT=7557
export KVCOMPASS_OBSERVE_EVENTS=1 KVCOMPASS_HYBRID_RETENTION=observe KVCOMPASS_CACHE_REPLACEMENT=native
export KVCOMPASS_ACTIVE_PASSTHROUGH=0 KVCOMPASS_PREFIX_LEARNING=off KVCOMPASS_PREFIX_AUDIT_ALIGNMENT=0
export KVCOMPASS_TRACE_CACHE_LOOKUPS=0 KVCOMPASS_TRACE_CACHE_GROUPS=0 KVCOMPASS_TRACE_CHECKPOINTS=0
export KVCOMPASS_BATCH_PROFILE=0 KVCOMPASS_OFFLOAD_LOOKUP_GUARD=1 KVCOMPASS_SELECTION_BUDGET_MS=10
export KVCOMPASS_INFLIGHT_COALESCE_BLOCK=0 KVCOMPASS_INFLIGHT_COALESCE_MIN_BLOCKS=4 KVCOMPASS_INFLIGHT_COALESCE_MAX_SKEW=2
export KVCOMPASS_OFFLOAD_TIER_POLL_S=0.1 KVCOMPASS_OFFLOAD_TIER_BATCH=1024 KVCOMPASS_OFFLOAD_TIER_TTL_S=10
```

## 3. 固定策略及启动

| 臂 | 服务 | 策略 |
|---|---|---|
| B1 | 无 transfer，off | 原生 DP，保留相同观测 |
| B2 | 无 transfer，active | 纯 HBM，admission off，合流开启 |
| A1 | 共享卸载，off | 原生 DP 与 A3 使用相同的连接器和边界防护 |
| A3 | 共享卸载，active | Q0，native_ttft、全 rank 等价缓存分流、合流，关闭条件计价与吞吐实验 |

保留 exact、observed、legacy 负载模型、hbm_load_mode=off、单 API 进程、异步布尔 true。共享 DRAM-only 与三级分别绑定。相同服务栈可直接用已有的 B2 和 **显式 Q0** 配置。核对 status 中 A3 的 affinity_admission 为 native_ttft、balance_equal_cache=true、pairwise_balance=false、conditional_reload=false、throughput_mode=off。只写 native_ttft 和 balance_equal_cache 会得到另一种策略。

以下函数在已初始化 vLLM/CANN 环境的 Bash 中定义。一次只运行一条启动命令，前台运行，另一个终端做探针或压测。通过 `D` 和运行标签定位日志。每次停止上一个服务并确认退出，再用唯一标签冷启动。A1/A3 的第三个参数指定 SSD，1 表示三级，0 表示共享 DRAM-only。active 臂的第四个参数是本次绑定配置绝对路径。

```bash
start_validation_arm() (
  set -eo pipefail
  local arm="$1" tag="$2" ssd="$3" cfg="$4"
  export RUN="$D/$tag"
  mkdir "$RUN" || exit 1
  export META_LOG="$RUN/meta.log"
  export KVCOMPASS_INPROCESS_LOG="$RUN/kvcompass.journal.jsonl"
  export KVCOMPASS_INPROCESS_STATUS="$RUN/kvcompass.status.json"
  export KVCOMPASS_ACTIVE_DISABLE_FILE="$RUN/kvcompass.disable"
  export KVCOMPASS_INPROCESS_MODE=off KVCOMPASS_INFLIGHT_COALESCE=0
  if [[ "$arm" == B2 || "$arm" == A3 ]]; then
    test -r "$cfg" || exit 1
    export KVCOMPASS_CONFIG="$cfg" KVCOMPASS_INPROCESS_CONFIG="$cfg"
    export KVCOMPASS_INPROCESS_MODE=active KVCOMPASS_INFLIGHT_COALESCE=1
    cp "$cfg" "$RUN/config.json"
  fi
  case "$arm" in
    B1|B2)
      export KVCOMPASS_ENGINE_STATE_OFFLOAD=0 KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=0 KVCOMPASS_ENGINE_STATE_SSD=0
      if [[ "$arm" == B1 ]]; then
        bash scripts/serve_backend.sh
      else
        bash scripts/serve_active.sh
      fi >"$RUN/backend.log" 2>&1 ;;
    A1|A3)
      export KVCOMPASS_ENGINE_STATE_OFFLOAD=1 KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1
      export MMC_STORAGE_ENABLED="$ssd" KVCOMPASS_ENGINE_STATE_SSD="$ssd"
      bash scripts/deploy_offload_kvcompass_030.sh >"$RUN/backend.log" 2>&1 ;;
    *) return 2 ;;
  esac
)
# 每次选一行。B2_CFG、Q0_CFG、DRAM_CFG 分别指向该栈的实际配置。
# start_validation_arm B1 hbm_layout 0 ''
# start_validation_arm B2 hbm_active 0 "$B2_CFG"
# start_validation_arm A1 tier_layout 1 ''
# start_validation_arm A3 tier_active 1 "$Q0_CFG"
# start_validation_arm A1 dram_layout 0 ''
# start_validation_arm A3 dram_active 0 "$DRAM_CFG"
```

新日志的 MODEL、TP、全局 DP、组、实际对齐、每实例块数、MTP 和存储模式需逐 rank 核对。进程内 dp_size=1 可以正常，global_dp_size 应等于 DP_SIZE。若要重新生成 9B 配置，分别用 B1 或 A1 的完整启动日志和对应既有标定文件。更换模型见第 6 节。

```bash
python scripts/configure_from_log.py --config "$PREV_HBM" --log "$D/hbm_layout/backend.log" \
  --cut-mode observed --admission off --output "$D/B2.local.json"
python scripts/configure_from_log.py --config "$PREV_TIER" --log "$D/tier_layout/backend.log" \
  --cut-mode observed --admission native_ttft --balance-equal-cache --legacy-equal-cache \
  --min-net-saving-ms 0 --kv-pressure-threshold 0.5 --output "$D/Q0.local.json"
```

共享 DRAM-only 采用第二条命令，换成对应两级标定文件、dram_layout 及新输出文件。4 GB 复现与 16 GB 正式组也要分开保留配置和日志。

## 4. 先做独立功能验收

1. **D6 切换**。按共享 DRAM-only 16 GB → 三级 4 GB → 共享 DRAM-only 16 GB 切回，每次从单独的 A1 日志绑定同栈 Q0，再用 A3 验收。显式设置 `MEM_PER_NPU` 与 `RESTART_META=1`。核对 MetaService PID/启动时间、mmc-local.conf、worker 实际加载路径、DirStore 启动日志、所有 KVCOMPASS_LAYOUT 与实际读写计数。两级期应有 DRAM 命中且无 SSD 活动。三级验证应观察到 SSD-only 窗口、SSD 报价和独立的真实 SSD 读回证据。只看到目录或文件无法证明本轮 SSD 工作。
2. **D1 边界与替换**。复用上次 stage3 探针的顺序共享前缀、驱逐与同 rank 重放，保留原来触发 500 的实际输入。另按 `offload_lookup_guard.lcm_block_size=L` 选择接近业务长度的 `kL-1、kL、kL+1`，以实际 token ID 数为准。在同一族先建立可用的较早 checkpoint，再冷算恰好 kL 的端点，尽量使紧邻前一块没有联合状态。用不同前缀填充至该 rank 的本地命中消失，同时目标端点仍在外层，重放 kL。对于无可用前驱的样本，允许原生冷算。正例需要另有可用的较早联合切点，覆盖非零回载。每种模式至少覆盖一次正例，按原问题的频率建议每场景做 120 次以上重放，分多个 epoch，保留首次异常。不要把连续热 HBM 重放算成外层验证次数。
3. 查看所有 rank 的 `offload_lookup_guard.applied/reason`。命中防护条件时 capped_requests 应增长，存在合法短前缀时 guarded_loads 应增长，rejected_plans 应为 0。guarded_loads 是计划数，实际读回还需匹配 finish 的 actual_external_cached_tokens、请求返回和介质计数。输出按相同 token、模板、采样配置和固定 seed 对照冷算/HBM/回载。若不同，单独重启关闭 MTP 进行确定性复核，保留失败样本。关闭 MTP 后防护不生效，不能代替 MTP 功能验收。不要绕过输出一致性门。
4. **D2 故障恢复**。先跑 `python -m pytest -q tests/test_receive_recovery.py`。若隔离测试环境有可控的单次 Get 失败注入能力，可用它复现。不要破坏共享目录制造失败。也可对自然复现的第一次失败观察。记录故障前后相同 epoch 的 rank 和 revision，原请求按实际结果计失败。检查 `KVCOMPASS_RECEIVE_RECOVERY rebuilt`，保存 failures、rebuilds、last_waiting、quarantined_keys 和 last_kept_gpu。核对 scheduled_tokens 与 prompt_tokens，reported_blocks_by_group 是上报集合的交集，不能指认哪一组物理读取失败。
5. 暂停发流，等待 API 快照追平，建议每秒归档 status，记录恢复耗时。要求同一进程、同一引擎 epoch，pending=false、failures=rebuilds、API revision 不小于恢复 revision、所有 rank 新鲜且 effective_active=true。再用新业务请求验证 active 重新派发、正常生成和外层重新发现。若没有存活 HBM 记录，须在新写入后才做外层专项检查。若本轮无失败，记录“故障恢复实机未触发”，不要把零故障当成恢复实证。无法重建时保留拒绝日志并停止扩测。

以下命令在探针运行的 A3 服务上执行。将 RUN、MEM_PER_NPU、SSD 设置为目标目录、实际每卡 GB 和 0 或 1，客户端也要设置 MMC_LOCAL_CONFIG_PATH。冷启动只检查通用 readiness，外层专项检查放在有效写入和驱逐之后。

```bash
python scripts/configure_memcache_storage.py --config "$MMC_LOCAL_CONFIG_PATH" \
  --storage-enabled "$SSD" --memory "$MEM_PER_NPU" --protocol "$PROTOCOL" \
  --directory "$KV_DIR" --check-only
ready=(python -m kvcompass_ascend.readiness --mode active --timeout 30 \
  --config "$RUN/config.json" --status "$RUN/kvcompass.status.json")
"${ready[@]}"
# 完成对应功能探针后
if [[ "$SSD" == 1 ]]; then
  "${ready[@]}" --require-ssd-evidence
else
  "${ready[@]}" --require-dram-only
fi
# 只用于带 MTP 且有合法早期切点的对齐正例
"${ready[@]}" --require-guarded-load
# 只在发生回载失败的隔离诊断 epoch 执行
# "${ready[@]}" --require-receive-recovery
```

出现 -3007 时保留请求真实长度、边界、worker 逐分片查询与 Get 时间、缺失 group 和脱敏哈希、发布/删除记录、卡号及 rank。可仅在隔离复现时开相关 DEBUG。若 capped_requests 没有增长，或发生在非对齐输入，不能把该故障归给 MTP 最后一块裁剪。若同键在查询成功与 Get 之间消失，需转查存储侧的并发替换与读保障。保留 failure_policy、HTTP 状态码和输出证据。

## 5. 统计与回归

功能验收过关后再启动全新进程。保持 warmup=0、相同输入顺序及输出约束。性能 epoch 不运行生成探针和预热 hook。B1/A1 无调度 journal，保存真实 API 前后计数和后端日志。B2/A3 在测前先做通用 readiness，测后先等 journal 完整结清。每个 RUN 独立。

```bash
# 设 ARM=B1/B2/A1/A3，N 为有序数据集实测前确定的请求数，OUT_LEN 为定长输出。
export OUT_LEN=512
snapshot_metrics() {
  local phase="$1"
  curl -fsS --max-time 30 "http://127.0.0.1:$VLLM_PORT/metrics" >"$RUN/$phase.prom" || return 1
  if [[ "$ARM" == A1 || "$ARM" == A3 ]]; then
    curl -fsS --max-time 30 "$META_METRICS_URL" >"$RUN/meta.$phase.prom" || return 1
  fi
}
snapshot_metrics before
# 运行一次现有 AISBench 业务任务，检查成功数、逐请求输出和 prompt 合计。
# 保持服务运行，等指标反映本轮全部请求，连续两次采样计数一致再存 after。
snapshot_metrics after
extra=()
external=disabled
if [[ "$ARM" == A1 || "$ARM" == A3 ]]; then external=enabled; fi
if [[ "$ARM" == B2 || "$ARM" == A3 ]]; then
  # status 中 dispatches=finished=N，pending_tracking、reservation_count、journal_queued 均为 0
  cp "$RUN/kvcompass.status.json" "$RUN/status.final.json"
  extra=(--journal "$RUN/kvcompass.journal.jsonl" --status "$RUN/status.final.json" --requests "$N")
  python scripts/analyze_router_log.py --log "$RUN/kvcompass.journal.jsonl" --output "$RUN/profile.json"
fi
python scripts/audit_cache_counters.py --before "$RUN/before.prom" --after "$RUN/after.prom" \
  --workers "$DP_SIZE" --external "$external" --output-tokens-per-request "$OUT_LEN" \
  "${extra[@]}" --output "$RUN/cache-audit.json"
```

* 使用 `2411/metrics` 的完整原文。按 rank 解析科学计数法、时间戳及标签。缺失、重复、负差、可见重置、同一进程标识冲突、journal 混入探针或未结清等须处理后再用。前后两点无法排除中间重置又追平，保留 API PID、所有 engine_epoch 和周期采样。旧表中 HBM=7 或外部=5 只能用原始记录重算。
* 本地 lookup 命中率为 Δlocal_hits / Δlocal_queries，外层同理。两者分母不同。实际 prompt 复用率使用 prefill 来源的 (local_cache_hit + external_kv_transfer) / prompt_tokens，逐 rank 对账。重试等可能导致 lookup 与实际 prefill 不一致。查看 warnings，追加 `--strict-reconciliation` 可把差异升级为失败，输出路径须为新文件。保留 MetaService 读写、DRAM/SSD 命中与错误的差值及原始文件，不把访问次数当成 token 数。
* 核对 A3 报价可使用 `python scripts/audit_tier_pricing.py --config "$RUN/config.json" --journal "$RUN/kvcompass.journal.jsonl" --require-media external --output "$RUN/pricing.json"`。三级 SSD 专项将 external 换成 ssd。低命中性能轮若没有对应机会，报告该层未触发，不能把报价直接解释为回载成功。
* 成功请求数必须等于计划，逐条输出等于定长要求，合计 N × 输出长度，0 错误、0 空响应、无 500、无异常恢复、无持续 stale 或 journal 丢失。失败轮留档，排查后另建新 epoch 补测。若业务允许提前 EOS，另列变长试验，不能套用定长验收。
* 9B 首先在 16 GB 下以 hit80、hit50、hit30 各跑一轮四臂共 12 次。无异常后补足每臂三轮，共 36 次。仅保护 B2 和 A3 时可先各做三档一轮，共 6 次，只有完整配对才计算增益。历史 B2 三轮均值约 986.9、688.6、580.8 tok/s，A3 Q0 16 GB 单轮约 1077.8、717.5、586.1，仅作异常提示。建议同口径三轮下降超过 3% 暂停推广，优先核对布局、有效输出、负载与回退，同机交替复核。单轮差异不下回归结论。

```bash
plan=(--workers 4 --cc 64 --datasets hit80 hit50 hit30 --output-tokens-per-request 512 --reps 3)
python scripts/audit_four_arm_matrix.py "${plan[@]}" --template "$D/plan.csv"
# 按顺序填完每一行，保留实际未舍入的 AISBench 数据
python scripts/audit_four_arm_matrix.py "${plan[@]}" --input "$D/plan.csv" --output "$D/report.json"
```

engine_epoch 按 rank 顺序用竖线拼接，各轮不可复用。dataset_sha256 对应有序输入，deployment_sha256 取共同实验清单摘要，清单含模型、版本、图、拓扑、池、策略组合、客户端与冷启动方式，不含动态时间、臂名或输出目录。逐臂另存命令与配置 SHA。每个模型、并发、池和存储模式使用独立矩阵。以总有效输出 / 总时长为主，附三轮各自吞吐、算术均值、配对方向及 TTFT、TPOT、E2EL 的均值和分位。B2/B1 与 A3/A1 分别衡量调度增益，A3/B1 是整体方案增益。审核通过只说明数据一致。

## 6. Qwen3.8-27B BF16、DP2×TP4、C32

本节以未量化权重为例。采用同一 vLLM/Ascend 0.30.0、单机 8 卡、纯文本、DP2×TP4、两 rank 同构。若改 W8A8，权重与量化身份变化，按另一部署重新绑定和校准。沿用第 2 节环境及第 3 节函数，在新目录工作。

```bash
export D="$PWD/results/validation_27b_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$D"
export MODEL_PATH=/softwarePlatform/models_directory/Qwen3.8-27B/
export DP_SIZE=2 TP_SIZE=4 HF_OVERRIDES='' MEM_PER_NPU=16
unset QUANTIZATION NUM_GPU_BLOCKS_OVERRIDE PREFIX_CACHE_RETENTION_INTERVAL
# 仅启动检查时核实 BF16、MTP3 和图是否能在两组 TP4 上启用。未支持 MTP 时显式设为空。
# export SPECULATIVE_CONFIG=''
# start_validation_arm B1 hbm_layout 0 ''
```

不要继承 9B 的 YaRN。若 27B 更改图捕获大小、最大上下文、MTP 或缓存精度，四臂采用相同设置，重采布局与标定。核对每个 rank 的实际池、缓存组、hash / scheduler / hit alignment、TP 分片、MTP 和最大可承载并发。不要预填 384 或历史 896。若 262144 无法启动，可根据新工作集的最大实际 prompt 加生成长度及运行时额外要求选择服务上限，再从 B1 开始。C32 在 AISBench 侧设置，保持引擎 max_num_seqs 与客户端并发分开。

**B1 运行时**，从无绑定模板生成两副本配置并测量纯 HBM 的 β。以下长度为长上下文示例，按真实业务覆盖区间调整。检查每个 rank 实际冷算、正斜率、拟合与离群点。两副本硬件及拟合接近才使用池化系数。

```bash
python scripts/configure_from_log.py --config configs/dp4_tp2.json --workers 2 \
  --served-model "$SERVED_NAME" --namespace "qwen38-27b:bf16:dp2tp4:hbm:v1" \
  --log "$D/hbm_layout/backend.log" --cut-mode observed --admission off --output "$D/h.base.json"
python scripts/calibrate_prefill.py --config "$D/h.base.json" --lengths 4096,8192,16384,32768 \
  --repeats 3 --pool-beta --measurements "$D/h.beta.json" --output "$D/B2.local.json"
```

**切换至 A1**。以 `start_validation_arm A1 tier_layout 1 ''` 启动。先用同一别名、端口和 DP 数的 h.base.json 作为校准客户端参数。该文件不用于卸载调度。单独测 DRAM、SSD 的 γ 和 SSD 固定成本。根据实际池容量和探针确定 NEVICT_DRAM 及 NEVICT_SSD。先用少量不同首块、固定 rank 的 filler 逐步增加，直到目标本地命中为零、外层回载足够且 SSD 增量为零，单独确认 DRAM 命中。SSD 轮再增加总填充量并跨 rank，验证 SSD-only 和读回。evict-all-ranks 的 count 是总数。服务器独占测试，保持输出校验，不依赖清 OS 页缓存。

```bash
python scripts/calibrate_reload.py --tier offload_dram --config "$D/h.base.json" --rank 0 \
  --lengths 8192,20480,32768 --evict-length 32768 --evict-count "$NEVICT_DRAM" \
  --meta-metrics-url "$META_METRICS_URL" --measurements "$D/dram.fit.json" --output "$D/gd.json"
# 查看每个有效样本的 delta_ssd_hits 必须为 0，并核实业务读来自 DRAM，再继续
python scripts/calibrate_reload.py --tier offload_ssd --config "$D/gd.json" --rank 0 \
  --lengths 8192,20480,32768 --evict-length 32768 --evict-count "$NEVICT_SSD" --evict-all-ranks \
  --meta-metrics-url "$META_METRICS_URL" --require-ssd-hits \
  --measurements "$D/ssd.fit.json" --output "$D/gs.json"
```

检查采样长度、缓存深度、输出 SHA、介质计数与拟合门，另在 rank 1 抽查。若 MetaService 抓取失败，先用 curl 核对响应，不能把缺失当作 0。无足够 DRAM/SSD 正例或拟合不合格时不要沿用 9B 系数。以下重新从无绑定模板生成专属卸载配置，γ 来自上述有效测量，然后在同一 A1 服务上独立标定 β。

```bash
read -r GD GS FIXED < <(python -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c["gamma_ms_per_token"],c["gamma_ssd_ms_per_token"],c["ssd_fixed_overhead_ms"])' "$D/gs.json")
python scripts/configure_from_log.py --config configs/dp4_tp2.json --workers 2 \
  --served-model "$SERVED_NAME" --namespace "qwen38-27b:bf16:dp2tp4:tier16:v1" \
  --log "$D/tier_layout/backend.log" --gamma "$GD" --gamma-ssd "$GS" --ssd-fixed-overhead-ms "$FIXED" \
  --cut-mode observed --admission native_ttft --balance-equal-cache --legacy-equal-cache \
  --min-net-saving-ms 0 --kv-pressure-threshold 0.5 --output "$D/t.base.json"
python scripts/calibrate_prefill.py --config "$D/t.base.json" --lengths 4096,8192,16384,32768 \
  --repeats 3 --pool-beta --measurements "$D/t.beta.json" --output "$D/Q0.local.json"
export B2_CFG="$D/B2.local.json" Q0_CFG="$D/Q0.local.json"
sha256sum "$B2_CFG" "$Q0_CFG"
```

新数据集先确认有序文件 SHA、请求总数、实际 tokenizer 与模板、prompt 长度分位、对齐后共同前缀深度和最大上下文。只变客户端并发或数据集通常可共用同栈标定，若长度范围明显超出标定区间，增补冷算及回载点。每个文件在四臂使用同一顺序、同一模板和采样条件。新数据集名和 N80、N50、N30 用预先冻结的真实计划替换。先从最有缓存机会的数据集四臂试跑一轮，确认功能健康再补齐三轮矩阵。若完全相同的计划从一开始就冻结且 epoch 独立，可计入第一轮。

```bash
plan=(--workers 2 --cc 32 --datasets "new80=$N80" "new50=$N50" "new30=$N30" \
  --output-tokens-per-request 512 --reps 3)
python scripts/audit_four_arm_matrix.py "${plan[@]}" --template "$D/plan.csv"
# 按第 5 节运行、归档和填写
python scripts/audit_four_arm_matrix.py "${plan[@]}" --input "$D/plan.csv" --output "$D/report.json"
```

并发平均每 rank 约 16，和 9B 的 C64/DP4 数值相同。实际活跃序列、KV 容量、TP 通信和到达重复度都会变。重点核对实际 local / external、真实改派、同价分流、合流兑现、按 rank 的抢占和完成尾部。新模型需要新的 B1、A1 对照，不能用 9B 或历史 27B 的吞吐直接归因。

交回每轮的命令与配置摘要、模型与数据 SHA、布局、启动/结束时间、API PID、逐 rank epoch、AISBench 原始结果、前后 metrics、异常窗口日志。active 臂另交结清状态、journal、执行与计数报告。若命中失败，先给首个失败的最小复现与时间线。无需提供提示正文。
