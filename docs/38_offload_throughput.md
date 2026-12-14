# 0.30 单机共享卸载调度与输出吞吐验证

目标是提高完成相同生成任务的输出 token/s，同时守住纯 HBM 收益、输出正确性和业务延迟上限。先对照上轮策略，筛选后再确认三级卸载下的增量。使用原 AISBench 与 aisbench_auto_tools_prefix，保持数据内容、顺序及请求构造一致。无需先重跑 198 个 trial。

## 1. 版本与启动条件

停止使用本 checkout 的 editable 服务后再更新。先检查服务器的本地差异。若 `diagnostics.py` 只有上次临时修复，单独暂存这一个文件，保留现场的 DRAM-only 启动器和本地配置。新版本已接入该开关，不要把旧实现直接覆盖回来。

```bash
cd /softwarePlatform/l00951468/kvcompass_vllm_ascend
git status --short --branch
git diff HEAD -- src/kvcompass_ascend/diagnostics.py
# 只有确认上述差异属于旧临时修复时才执行下一行
git stash push -m "keep server DRAM-only hotfix" -- src/kvcompass_ascend/diagnostics.py
git switch main-0.30.0
git pull --ff-only origin main-0.30.0
git rev-parse HEAD
python -m pip install -e . --no-deps --no-build-isolation
python -m pytest -q
```

沿用 8×910B4、Qwen3.8-9B-Distill、DP4×TP2、vLLM / vllm-ascend 0.30.0，固定 MTP、图、并发上限、可用显存、retention、replacement、采样参数、观测开关及间隔。核实布局中的真实组、块大小、池块数。A1/A3 使用相同的 AscendStoreConnector、MemCache、`device_rdma`、布尔 `load_async=true` 与 `use_layerwise=false`。DRAM 容量均指每卡。相同部署复用该栈上次的标定，B2 保留无卸载 β，A3 保留卸载栈四 rank 相同的池化 β 和对应介质的 γ、固定费。只改准入无需重标定。

| 场景 | INPROCESS_MODE | ENGINE_STATE_OFFLOAD | ENGINE_STATE_OFFLOAD_TIERS | ENGINE_STATE_SSD | INFLIGHT_COALESCE | 后端 |
|---|---|---|---|---|---|---|
| B1 | off | 0 | 0 | 0 | 0 | 无 transfer |
| B2 | active | 0 | 0 | 0 | 1 | 无 transfer，沿用旧 B2 准入 off |
| A1 / A3 共享 DRAM-only | off / active | 1 | 1 | 0 | 0 / 1 | storage.enabled=false |
| A1 / A3 三级 | off / active | 1 | 1 | 1 | 0 / 1 | storage.enabled=true |

表头环境变量统一加 `KVCOMPASS_`。所有臂设置 `KVCOMPASS_ENGINE_STATE_ENABLED=1`、`KVCOMPASS_ENGINE_STATE_DRAM=0`、`KVCOMPASS_ACTIVE_PASSTHROUGH=0`、`KVCOMPASS_PREFIX_LEARNING=off`。共享 DRAM 使用 MemCache，独立 CPU connector 保持关闭。`KVCOMPASS_ENGINE_STATE_SSD` 只决定共享介质视图，不能启停 DirStore。两级要同时关闭物理 SSD，并确认没有旧 SSD 记录。三级默认开启 SSD 观测。启动器可能重建 KV 目录，使用独占测试目录并核实配置生效。

## 2. 逐栈生成可回退的策略配置

每个栈分别设定 `BASE`（上轮对应 A3 绑定配置）、`LAYOUT_LOG`（新代码同栈四 rank 的完整布局日志，可用 mode=off 单独启动采集）、`OUT`（新的配置目录）。不同池大小及存储开关分目录。以下使用上轮 Q 的 0 ms 门槛和 0.5 压力阈值，若现场冻结值不同，所有臂一起沿用现场值。不要改 B2。

```bash
set -e
test -r "$BASE" && test -r "$LAYOUT_LOG"
mkdir -p "$OUT"
build_arm() {
  local name="$1"
  shift
  python scripts/configure_from_log.py --config "$BASE" --log "$LAYOUT_LOG" \
    --cut-mode observed --admission native_ttft --balance-equal-cache \
    --min-net-saving-ms 0 --kv-pressure-threshold 0.5 \
    "$@" --output "$OUT/$name.local.json"
}
build_arm Q0 --legacy-equal-cache
build_arm Q
build_arm C --conditional-reload
build_arm T --throughput-mode active
build_arm CT --conditional-reload --throughput-mode active
build_arm S --conditional-reload --throughput-mode observe --observe-engine-progress
sha256sum "$OUT"/*.local.json
```

| 策略 | 比较对象 | 验证内容 |
|---|---|---|
| Q0 | 上轮 Q | 同一提交恢复旧规则，全部 rank 报价相同才允许同价分流。仍包含本次契约修复 |
| Q | Q0 | P0 逐对比较原生与候选，保留有效本地证据、队列、预填充工作量与压力约束。无关 rank 报价差异不再阻断可行分流 |
| C | Q | P1 同切点有完整共享备份时，按本地覆盖置信度估计剩余回载，未覆盖后缀仍需计费。避免重复收取同一段的本地及共享成本 |
| T | Q | 只增加解码干扰估计，便于区分两项 P1 的贡献 |
| CT | C、T、Q0 | 两项 P1 一起开启，验证相对现有部署的最终吞吐 |
| S | C | 仍按 C 派发，额外记录吞吐建议与引擎进度。单独诊断，不参与性能排名 |

**行为变化。** 原有共享分层 `native_ttft` 加 `affinity_balance_equal_cache=true` 的配置默认走新 Q。复现旧策略显式使用 Q0。两项 P1 默认关闭，禁止在纯 HBM 上开启。若代码需要回退，保留原始配置供旧提交使用。切换策略均重新启动服务。

**吞吐估计。** 设 T 为单请求预计时间，已含网络、排队、服务、剩余 prefill 和外层回载。R 为 β 乘以预计还要计算的 prompt token 数，D 为当前 rank 处于 decode 阶段的请求数，N 为各 rank 平均在途数，最小取 1。新成本 `C_i = T_i + R_i × D_i / N`，优先避开会让多条解码流等待的长 prefill。异步回载只在 T 中计一次。沿用原有安全门槛，普通改派及合流都要求新成本优于原生，负载缺失或不一致时主动模式回退。这个分数用于比较候选，不能换算成吞吐增益。S 的普通建议在最终合流之前比较，影子采集本身也可能增加开销。

## 3. 功能验收先行

按表设置环境并调用原正式启动器。下面给出 A3 三级 16G 的环境示例。`CFG` 取第 2 节生成的绝对路径，`RUN` 取实际启动日志记录的运行目录。

```bash
export PROTOCOL=device_rdma MEM_PER_NPU=16 DP_SIZE=4 TP_SIZE=2
export KVCOMPASS_ENGINE_STATE_ENABLED=1 KVCOMPASS_ENGINE_STATE_DRAM=0
export KVCOMPASS_ENGINE_STATE_OFFLOAD=1 KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1
export KVCOMPASS_ENGINE_STATE_SSD=1 KVCOMPASS_INPROCESS_MODE=active
export KVCOMPASS_INFLIGHT_COALESCE=1 KVCOMPASS_ACTIVE_PASSTHROUGH=0
export KVCOMPASS_PREFIX_LEARNING=off
CFG="$(realpath "$OUT/CT.local.json")"
export KVCOMPASS_CONFIG="$CFG" KVCOMPASS_INPROCESS_CONFIG="$CFG"
unset PRE_BENCH_CMD POST_BENCH_CMD
# 在同一环境用原矩阵的启动命令拉起本臂，保留现场模型和目录参数
```

1. **共享 DRAM-only 16G。** 使用现场 `deploy_offload_dramonly_030.sh`，明确传 `KVCOMPASS_ENGINE_STATE_SSD=0`。四 rank 布局和 API 都应为 `engine_state_ssd=false`，配置 `cpu_scope=shared`、`ssd_enabled=false`。用独立功能进程做冷算、同 rank HBM 和跨 rank 外部回载，记录输出一致性与真实外层 tokens。产生 CPU 块后执行两级专用检查。
2. **三级 4G。** 切回三级配置和存储，使用此前通过的 [分层验收流程](36_tier_routing_validation.md) 制造 SSD-only 窗口，再查 SSD 证据。核对四 rank `key_info_flag=0`、完整 SSD 块、SSD 非零线性报价、真实介质计数和生成一致性。完整块数是累计观测次数，不等同于物理 IO 次数。
3. **性能进程。** 每个 active trial 先看普通 readiness。不要在冷启动空池上要求已经出现 SSD/DRAM 命中。若 runtime 为懒创建，按现场非生成初始化流程处理，真实介质检查留给独立功能进程或已有业务请求之后。A1、B1 的 mode=off 不跑 active 验收。

```bash
ready_active() {
  python -m kvcompass_ascend.readiness --mode active --config "$CFG" \
    --status "$RUN/kvcompass.status.json" "$@"
}
# 以下按场景分别执行
ready_active                               # B2
ready_active --require-offload-tiers       # A3 常规
ready_active --require-dram-only           # 两级已有 CPU 证据后
ready_active --require-ssd-evidence        # 三级已有 SSD 证据后
```

## 4. AISBench 分阶段测试

保持原顺序、并发 64、warmup=0、每条固定生成 512。核对成功数、逐请求长度、总输出和吞吐，只有设置最大长度不足以保证定长。沿用 `/softwarePlatform/l00951468/dataset/kvcompass` 下的数据。

| 数据集 | 相对路径 | 成功数 | 总输出 token |
|---|---|---:|---:|
| hit80 | 32k_228/gsm8k.jsonl | 228 | 116736 |
| hit50 | 32k_233_hit50_mean20/gsm8k.jsonl | 233 | 119296 |
| hit30 | 32k_190_hit30_mean20/gsm8k.jsonl | 190 | 97280 |

每次使用独立 EngineCore epoch、新的 RUN、相同冷池初态。移除前后探针钩子，不混入预热请求，记录 SSD 页缓存条件。每臂先核对实际启动参数、配置摘要、四 rank 布局、电源和时钟状态。每轮结束等 dispatch、first_token、finish 结清，`pending_tracking`、`reservation_count`、`journal_queued` 为零，再归档日志和同一进程的 `status.final.json`。保存失败 trial 和原因，另启补测。上轮 A1_dram16 hit50 r2 只有 118784 个输出 token，不能纳入定长对照。需要正式两级对比时在本版本重建对应配对。

| 阶段 | 场景 | 策略与轮数 | 目的 |
|---|---|---|---|
| 先保护 B2 | 纯 HBM hit80、hit50、hit30 | 原 B2 各 3 轮，先跑 hit80 | 同口径对照上轮 940.9 / 690.0 / 571.0 tok/s，观察命中、合流、stale 及决策耗时 |
| 影子 | 三级 hit50 16G | S 两次独立启动 | 一次拟合、一次验证，确认报价、投影和实际命中可核验 |
| 筛查一 | 三级 hit50 4G、hit50 16G、hit30 40G | 每组 Q0 / Q / C / CT 各一轮，共 12 轮 | 看同价分流、条件回载和解码干扰的逐项贡献 |
| 筛查二 | 三级 hit80 16G、hit30 16G、共享 DRAM-only hit50 16G | 每组 Q0 / CT 各一轮，共 6 轮 | 检查高命中上限、低命中回退、无 SSD 的差异 |
| 归因加测 | C 与 CT 结果反向或 C 几乎未触发的场景 | 加 T 与 Q 对照 | 隔离解码干扰项 |
| 正式确认 | 三级 16G 三个数据集 | 固定 Q0 与一个同样的入选策略，各 3 轮，共 18 轮 | 对照旧策略的吞吐变化，不按命中率临时换策略 |

前四阶段共 29 个业务 trial，不含功能探针。筛查轮不并入正式结果。若没有候选值得入选，保留 Q0，不扩大矩阵。若要重新给出新版本相对原生和卸载的完整收益，用最后一节的四臂表。上轮同条件的 B1、A1 可用于历史参照，跨提交数据不放进新表。

### 4.1 每个 active trial 的审核

`CFG` 指实际加载的配置，`RUN` 指本轮归档。以下命令用于结清后离线检查。若使用环境变量覆盖 JSON，也要保留当轮有效配置。

```bash
J="$RUN/kvcompass.journal.jsonl"
python scripts/audit_execution_path.py --config "$CFG" --status "$RUN/status.final.json" \
  --journal "$J" --output "$RUN/execution.json"
python scripts/analyze_router_log.py --log "$J" --output "$RUN/profile.json"
# 仅对有外层线性报价的 A3 执行。专门验证 SSD 时把 external 改为 ssd
python scripts/audit_tier_pricing.py --config "$CFG" --journal "$J" \
  --require-media external --output "$RUN/pricing.json"
```

* 检查 `execution.passed`、实际 rank、计数和回退，记录 `fallback_stale*`、`fallback_time_budget`、抢占、各引擎 KV 压力、派发耗时。报价审核缺乏正样本时标为未验证，勿向正式轮追加探针。
* P0 在 `tier_routing.cache` 看 `pairwise_queue_redirects` 和 `queue_only_redirects`。P1 看 `conditional_candidates`、`conditional_selected`、`conditional_expected_local_tokens`、`conditional_expected_external_tokens`，并核对实际 local 和 external。没有入选报价时不能归因于新计费。外部命中总量不能单独证明每条请求的介质。
* S、T、CT 记录 `throughput_evaluated`、`throughput_ordinary_changes`、`throughput_requests_with_veto`、`throughput_missing_load`、`throughput_shadow_errors` 和 `progress_shadow_errors`。审核要求有实际评估且与 status 计数一致。缺失负载单列并排查。`admission.throughput` 中的 `q_override` 与 `proposed_override` 比较普通改派，最终效果看实际派发、合流、回退和 AISBench。S 中建议变化为零时先核对应用范围。
* 同时报出 HBM、外层、总命中和 DRAM/SSD 业务期计数增量，按轮保存原始请求级结果。量化性能时只使用 AISBench 的有效请求和计时。

### 4.2 S 的独立校验

两轮使用完全相同且不带拟合模型的 S 配置。`manifest.json` 中路径相对其所在目录，以实际目录名替换下例。

```json
{
  "schema": "hbm-cost-inputs-v1",
  "fit": [{"journal":"fit/kvcompass.journal.jsonl","status":"fit/status.final.json"}],
  "validation": [{"journal":"hold/kvcompass.journal.jsonl","status":"hold/status.final.json"}]
}
```

```bash
python scripts/fit_hbm_cost.py --config "$OUT/S.local.json" \
  --manifest "$OUT/manifest.json" --output "$OUT/validation.json" \
  --output-config "$OUT/forecast.observe.local.json"
```

拟合要求独立验证覆盖率至少 80%，覆盖内 MAE 相对常数和旧预测均改善至少 10%，并检查分 rank 退化。未通过时保留拒绝报告。即使通过，新的分层 Q 拟合配置也仅用于观察，不能替代 CT 或直接上线。CT 无需拟合模型。

## 5. 正式结论和回退

优先按 Σ生成 token / Σ实测 Duration 比较各数据集的输出吞吐。保留三轮吞吐均值以便和上轮报告比较，另报逐轮变化、正向轮数、Duration、TTFT、TPOT、E2EL 的均值及 P50/P95/P99。跨轮分位数均值与请求合池分位数分别标识。

```bash
D=results/throughput_validation
python scripts/audit_four_arm_matrix.py --template "$D/pair.csv" \
  --routing-pair --datasets hit80 hit50 hit30 --reps 3
# 按模板顺序交替执行，control=Q0，candidate=预先锁定的同一个策略。填完后执行
python scripts/audit_four_arm_matrix.py --input "$D/pair.csv" --routing-pair \
  --datasets hit80 hit50 hit30 --reps 3 --output "$D/pair.json"
```

每行填写同一次 AISBench 的未舍入值，`duration_s` 用秒，延迟用毫秒。`commit` 为同一提交，`engine_epoch` 用竖线连接四个唯一 epoch，`dataset_sha256` 为对应有序文件摘要。`deployment_sha256` 为共同实验条件摘要，包含策略对照计划，排除臂选择、时间、输出路径等变化项。保留各臂真实配置和 SHA 供独立核对。每个池及存储模式单独一表。执行可选完整四臂验收时去掉两条命令中的 `--routing-pair`，换新文件名，按模板跑 B1、B2、A1 和入选 A3，共 36 轮。

读取 `datasets.<数据集>.aggregate_output_change_pct.candidate_vs_control` 和 `paired_spread.candidate_vs_control.output_tok_s`。四臂另看 `A3_vs_A1`、`A3_vs_B2` 和 `B2_vs_B1`。`passed` 只表示输入一致性审核通过。

建议在开测前锁定以下决策规则，现场 SLO 优先。

* B2 三轮均值比同条件历史值下降超过 3% 时暂停扩测，核对环境、配置、回退和日志开销。必要时用旧版本独立安装做同机交替复核。
* 主目标 hit50 三级 16G 的合计输出吞吐相对 Q0 至少提高 2%，且至少两对同向。hit80、hit30 各自下降不超过 2%，延迟不能违反业务 SLO。若没有预设 SLO，任一 P99 恶化超过 5% 先复核，报告收益与代价。
* 同时对照 A1，尤其关心 hit30 能否消除上轮落后。若差异落在轮间波动内，只报趋势。需要扩大样本时另开独立三轮批次，不挑选最快轮。仅 TTFT 或 TPOT 降低不足以推广。候选未达标回到 Q0，B2 无需跟随调整。
