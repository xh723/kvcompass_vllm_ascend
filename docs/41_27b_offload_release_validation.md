# 41 · Qwen3.8-27B DP2×TP4 共享 DRAM 和 SSD 验收

适用于 `main-0.30.0` 的 D7～D11 修复。以 `e16fe1b` 为修复前参照。本轮先证明目录与标定正确，再验证同等有效输出下的吞吐。保留 `event_ttl_s=5`、既有选路策略和参数。各项阈值是本轮建议的验收条件，不会写回运行配置。

## 1. 核对版本与测试边界

在独占测试机上使用实际的 27B 权重、tokenizer、vLLM / vllm-ascend 0.30.0 和 CANN 9.2.1。记录精度、驱动、MTP、图配置、模型最大长度、每步 token 上限、最大序列数、显存利用率、KV 精度、连接器和 MemCache 版本。BF16 和 W8A8 分开验收。共享 HBM 关闭，每个实例使用自己的 vLLM BlockPool。

- 单机 8 卡、DP2×TP4，API 进程数 1。DRAM **全机共 12 GB**、SSD **全机共 512 GB**。核对单位、每卡贡献和去重后的实际可分配总量。8 卡等额贡献 DRAM 时算术值为 1.5 GB/卡。确认现场后端支持该粒度。保留已验收的存储配置，勿将 `MEM_PER_NPU` 填成 12，也勿把同一 SSD 挂载点的容量累计 8 次。启动日志和 MetaService 总量不符就暂停对照。
- 为 32K、64K 分别记录渲染后的 token 长度分布、输入顺序、样本数、数据与模板 SHA256、请求参数和种子。若一份混合集共 740 条，保持原混排，以请求 ID 分桶。若两套各 740 条，分开统计与冷启。固定并发 32、每请求生成 512 tokens，确认最大上下文覆盖最长实际输入加 512，避免截断和早停。
- 在干净的测试副本上执行以下命令。将 `REV` 设为本次交付的完整提交号，旧版对照另用干净环境。确保实际启动进程加载当前副本。

```bash
set -euo pipefail
git fetch origin main-0.30.0
git switch main-0.30.0
git merge --ff-only origin/main-0.30.0
test "$(git rev-parse HEAD)" = "${REV:?请填写交付 SHA}"
git status --short
python -m pip install -e . --no-deps
python -c 'import kvcompass_ascend as k; print(k.__file__)'
python -m pytest -q tests/test_hbm_duplicates.py tests/test_ancestor_recovery.py \
  tests/test_offload_tier_observer.py tests/test_receive_recovery.py \
  tests/test_calibrate_reload.py
```

| 项目 | 定向测试必须证明的行为 |
| --- | --- |
| D7 同组同哈希多副本 | 非末份移除后增量和重建快照均保留命中，最后一份移除后 HBM 报价归零。重复复用通知不能增加物理副本数。保留原生事件和异常块隔离 |
| D8 同批乱序 | 父块第 4 次未命中和子块确认在同一批，交换批内顺序均能补链。未确认前不报价，撤销、过期、容量清理后不复活旧证据 |
| D9 时间戳 | 计数器保持 42，时间戳增 1000，命中增量为 0。同步检查无时间戳、带标签、科学计数法和 JSON |
| D10 输出参照 | 预热、HBM、回载摘要为 A/B/A 时拒绝该长度，保留冲突原因。另有正确重复也不能掩盖冲突 |
| D11 离线拟合 | 拒绝介质不符、缺失介质标签、缺少所需样本或启用 SSD 命中门后有效样本缺少正增量。失败不覆盖配置 |

## 2. 固定启动条件

沿用 [README 第 4 节](../README.md#calibrate-shared) 的接入流程及已验证的 27B 启动器。以下为两臂共用的环境。每次给 `RUN` 分配独立目录，`CFG` 指向核实过的 27B 绑定配置。使用仓库集成启动器时核实其最终导出的路径和容量，避免直接套用默认的 9B 模型参数或池大小。

```bash
export DP_SIZE=2 TP_SIZE=4 KVCOMPASS_GLOBAL_DP_SIZE=2
export MMC_STORAGE_ENABLED=1
export KVCOMPASS_ENGINE_STATE_ENABLED=1 KVCOMPASS_ENGINE_STATE_OFFLOAD=1
export KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1 KVCOMPASS_ENGINE_STATE_SSD=1
export KVCOMPASS_ENGINE_STATE_DRAM=0 KVCOMPASS_ACTIVE_PASSTHROUGH=0
export KVCOMPASS_OFFLOAD_LOOKUP_GUARD=1
export KVCOMPASS_CONFIG="${CFG:?27B 配置路径}" KVCOMPASS_INPROCESS_CONFIG="$CFG"
export KVCOMPASS_INPROCESS_STATUS="${RUN:?独立 trial 目录}/kvcompass.status.json"
export KVCOMPASS_INPROCESS_LOG="$RUN/kvcompass.journal.jsonl"
export KVCOMPASS_RECOVERY_REQUEST_FILE="$RUN/kv.recovery"
export KVCOMPASS_ACTIVE_DISABLE_FILE="$RUN/kvcompass.disable"
# B5 设为 off，A3 设为 active
export KVCOMPASS_INPROCESS_MODE=active
```

- 使用 `AscendStoreConnector`、`kv_role=kv_both`、`backend=memcache`、`use_layerwise=false`、`load_async=true`，后两项均为 JSON 布尔值。`ENGINE_STATE_DRAM=0` 对应关闭独立 CPU 卸载路径，仍可观测共享 DRAM。两臂使用相同 scheduler、事件配置和连接器，保留原有 retention、replacement、合流、准入、选择预算和轮询参数。
- 核查两个 `KVCOMPASS_LAYOUT` 的 rank、`global_dp_size=2`、`tp_size=4`、各组类型、块长、页尺寸、缓存池块数、对齐和契约摘要。以实际布局确定合法的联合前缀。异构组不要复用 9B 的 384 或旧版 27B 的固定块长。若出现持续无法补齐的亚块父链，保存组哈希与对齐信息单独分析。D8 只处理仍可查询的依赖，不合成不存在的父描述。
- 首次绑定或部署发生变化时先 `off` 采集布局并按 README 第 2.2、4.2 节标定、绑定。保留已有 27B 的策略参数。检查生成配置，比较运行时 `affinity_admission` 和 `active_options.inflight_coalesce` 的有效开关、对齐和阈值。若原方案为 Q0，确认 `native_ttft`、`balance_equal_cache=true`、`pairwise_balance=false`、`conditional_reload=false`、`throughput_mode=off`。全程不切换策略。

```bash
python - "$CFG" <<'PY'
import sys
from kvcompass_ascend.config import Config
c = Config.load(sys.argv[1])
assert c.workers == 2 and c.event_ttl_s == 5 and c.affinity_enabled
assert c.shared_offload and c.engine_state_ssd and not c.engine_state_dram
assert c.engine_contract["workers"] == 2 and c.engine_contract["tensor_parallel_size"] == 4
assert len(c.beta_ms_per_token) == 2 and min(c.beta_ms_per_token) > 0
assert min(c.gamma_ms_per_token, c.gamma_ssd_ms_per_token) > 0
print(c.namespace, c.beta_ms_per_token, c.gamma_ms_per_token, c.gamma_ssd_ms_per_token,
      c.ssd_fixed_overhead_ms, c.event_ttl_s, c.metadata_ttl_s, c.metrics_ttl_s)
PY
sha256sum "$CFG"
```

## 3. 先复核标定证据

同一部署已有可靠标定时保留原值。本次修复不改变 β 或 γ 的计算公式。9B 系数不能直接用于 27B。对历史 SSD 报告，先用原始指标确认采样时间戳没有被当成计数。离线脚本只能核对保存的增量，无法逆推出旧采集器是否误读。若历史指标含时间戳且无法重算，补测相应介质。旧 JSONL 缺 `tier` 时改用带介质和完整样本的原始 JSON，勿手工添加标签猜测来源。

以下离线复核只生成报告，不写运行配置。`DRAM_REPORT` 和 `SSD_REPORT` 各指向一份包含多种回载深度的完整报告。分开采集时在各自 `--fit-from` 后列出同一介质的全部文件。

```bash
check=$(mktemp -d)
python scripts/calibrate_reload.py --config "$CFG" --tier offload_dram \
  --fit-from "$DRAM_REPORT" --measurements "$check/dram.json"
python scripts/calibrate_reload.py --config "$CFG" --tier offload_ssd --require-ssd-hits \
  --fit-from "$SSD_REPORT" --measurements "$check/ssd.json"
```

1. 仅在证据不全、计算或传输路径变更时补标定。以实际外层服务 `off`、同 rank、同前缀、同输出参数独占测量。选至少三个覆盖 32K、64K 的有效长度，每长度先做 5 次 HBM 参照、3 次独立驱逐回载，另一 rank 复核。启用默认输出和指标门。根据 12 GB 总池实测递增填充，记录各轮驱逐量。
2. DRAM 有效样本须有 DRAM 读回增量且 SSD 读回增量为零。SSD 使用 `--require-ssd-hits --meta-metrics-url "$META_METRICS_URL"`，每个有效回载都应有正 SSD 增量。无关流量会污染共享计数，需隔离。检查本地命中为零、实际外层命中、三段输出和逐样本拒绝原因。若本地尚未逐出时共享 DRAM 已经替换目标，记录无法取得纯 DRAM 样本，不把混合回载当 DRAM 标定。
3. 验收每个拟合报告的 `passed=true`、有效深度至少两种、斜率为正、默认 R² ≥ 0.5。新标定若必需，先固定好同一组系数再跑所有对照，避免把校准变化计入补丁收益。

## 4. 独立功能验收

在新版本 A3 的专用进程上运行。记录每步起止时间、rank、请求 ID、介质计数和输出摘要。以下命令中的环境变量应取实际服务路径，若启动器在子进程内导出变量，先在核验终端设置同样路径。

```bash
ready=(python -m kvcompass_ascend.readiness --mode active --timeout 120 \
       --config "$KVCOMPASS_INPROCESS_CONFIG" --status "$KVCOMPASS_INPROCESS_STATUS")
"${ready[@]}"
# 完成两 rank 的写入、填充和 SSD 重放后再执行
"${ready[@]}" --require-ssd-evidence
# 仅在 MTP 已开启且完成了有合法早期切点的正例后执行
# "${ready[@]}" --require-guarded-load
```

1. **冷算、本地重放、共享回载**。分别固定 DP0、DP1 写入独立前缀，同 rank 重放应观察到 `actual_local_cached_tokens>0`。再从本地冷的另一 rank 重放，并用无关前缀填充到目标先后离开 HBM 和 DRAM。关联 `actual_external_cached_tokens`、MetaService 的 DRAM/SSD 读回增量、介质报价、输出摘要。最后用不指定 rank 的请求验收真实选路。SSD 目录证据、报价、实际物理读回须分别核查。
2. **D7**。在同一 rank 冷态并发提交多份相同长前缀，以不同后缀结束。逐步增加无关填充，查看 `engine_progress[*].registry.duplicate_gpu_removals`。若捕获非末份移除，核实同组同哈希仍有有效物理副本、其他必要组齐全，检查增量与无流量快照中的本地报价。待最后一份移除后本地报价应消失，合法外层报价可保留。以复现测试或带块映射证据的诊断为准，计数增加本身不能证明单条报价正确。
3. **D8**。用多个深前缀族交替填充，覆盖 DRAM、SSD 确认和撤销。对同一父子链检查等待期、父描述补齐、联合前缀发布、回载和过期。按 rank 记录 `registry.ancestor_recovery` 的 `pending/deferred/promoted/capacity_drops`。没有触发副本或乱序窗口时标记“实机未触发”，保留定向测试结果。容量回收或实际替换后不保证恢复原命中。
4. **无流量恢复**。确认两次状态刷新均已结清，对启动器实际监听的 `KVCOMPASS_RECOVERY_REQUEST_FILE` 写入一次新 nonce，详见[手册 40](40_engine_state_ancestor_recovery.md)。两 rank 的 `recovery_generation` 都应增长，`engine_epoch` 不变，恢复窗口无新增派发。恢复就绪后再重放。快照缺祖先、反复退避或长期失去 active 均阻断验收。
5. **边界及故障**。按[手册 39](39_offload_reliability.md)在 32K 和 64K 附近选 `kL−1、kL、kL+1`，L 使用实际联合对齐。建议合计至少 120 次独立外层重放，覆盖两 rank。输出不一致时保存样本，同条件对照冷算、HBM、回载，再单独关 MTP 复核。未解释的差异不得通过。只有隔离环境具备可控单次失败能力时才验证 `--require-receive-recovery`。自然故障为零时记录未触发，禁止破坏共享存储制造故障。

## 5. 性能对照与统计

| 臂 | 版本 | 路由 | 用途 |
| --- | --- | --- | --- |
| B5 | 本次修复 | `off`，保留相同三级卸载和观测 | 测量卸载基线 |
| A3 | 本次修复 | `active` | A3 对 B5 测调度增量 |
| A3-old | `e16fe1b` | 同配置 `active` | A3 对 A3-old 测本次修复影响 |

每个独立数据集先用 32～64 条做短测，短测不入正式统计。正式每臂 3 轮，顺序建议 B5/A3/A3-old、A3/A3-old/B5、A3-old/B5/A3。一个 740 条混合集合计 9 个 trial，两套独立集合共 18 个。无法安排旧版时保留 B5/A3 三对，只报告新版相对卸载基线的增量。若另需纯 HBM 保障，分开执行同配置的旧版与新版纯 HBM 对照，不与 B5 混算。

1. **每轮重启** API 和 EngineCore，确保两个新 epoch、相同实测 HBM 容量。外层采用隔离的空测试命名空间或等价可验证初态。保留冷启前存量、配置与数据哈希。关闭生成探针、预热、标定及诊断 trace。A3 两版本先过通用 readiness，SSD 专项门留给有真实外层流量的阶段。
2. **压测过程**。只运行一次约定的 AISBench 任务，保存原始逐请求结果、实际 prompt 与输出 token、Duration、Output Token Throughput、TTFT/TPOT/E2EL 均值及 P95/P99、抢占、队列和 KV usage。推荐每秒归档 status 和每个 rank 的新鲜度，保留完整 journal、后端日志、API 和 MetaService 计数器的初末及中间采样。避免仅取末态。
3. **结清后再审计**。以下 Bash 需在同一终端分步执行，`ARM` 取表中名称，`N` 取本轮真实预定请求数。设置 `API_URL` 为服务根地址，`META_METRICS_URL` 为实际指标端点。

```bash
snapshot_metrics() {
  curl -fsS --max-time 30 "$API_URL/metrics" >"$RUN/$1.prom"
  curl -fsS --max-time 30 "$META_METRICS_URL" >"$RUN/meta.$1.prom"
}
snapshot_metrics before
# 在此执行 AISBench。等业务结束、API 计数连续两次稳定，A3 等 journal 刷盘。
snapshot_metrics after
extra=()
if [[ "$ARM" == A3 || "$ARM" == A3-old ]]; then
  cp "$KVCOMPASS_INPROCESS_STATUS" "$RUN/status.final.json"
  extra=(--journal "$KVCOMPASS_INPROCESS_LOG" --status "$RUN/status.final.json" --requests "$N")
  python scripts/analyze_router_log.py --log "$KVCOMPASS_INPROCESS_LOG" --output "$RUN/profile.json"
fi
python scripts/audit_cache_counters.py --before "$RUN/before.prom" --after "$RUN/after.prom" \
  --workers 2 --external enabled --output-tokens-per-request 512 \
  "${extra[@]}" --output "$RUN/cache-audit.json"
```

4. **检查完整性**。每 740 条要求 740 成功、零空响应、每条输出 512，合计 **378,880** tokens。逐轮复算总输出除以 Duration 秒。A3 要求 `dispatches=finished=N`，`pending_tracking=reservation_count=journal_queued=0`。核实请求 ID 一一对应、无混入探针、无计数器重置、无丢失。审计报告须 `passed=true`，逐项解释 `warnings` 中 lookup 与最终 prefill 差额。失败轮留档，不与有效轮求均值，查明原因后补齐同条件对照。
5. **检查选路和新鲜度**。两个 rank 的 `discovery.ranks[*].last_sync_age_s`、`fresh`、`engine_progress[*].received_age_s` 分别统计 P95、P99、最大值和超限时段。`event_ttl_s=5` 衡量最近成功同步的年龄。单请求排队或生成超过 5 秒不会直接清空目录。任一 rank 视图不新鲜会使主动路由失去资格。另查指标新鲜度（默认 2 秒）、外层证据 TTL（默认 10 秒）、元数据清理（默认 120 秒），保持各自原值。
6. **对账异常**。稳态要求 `engine_views_verified`、`effective_active` 为真。检查 `discovery.counters` 的 `engine_state_error/snapshot_missing_ancestors/snapshot_ancestor_backoff/metadata_ttl_clear` 和 `counters.fallback_stale_events/fallback_stale_metrics` 增量，目标为零。若出现增长，关联 rank、时间窗、同步年龄、轮询超时、`capacity_drops`、`offload_tier_observer.expired` 与派发日志，先定位再判断。正常准入回退、无改派和时间预算回退分别统计。外层替换或证据到期不等于全局目录失效。

## 6. 交付判定与回退

- 以逐轮有效输出吞吐为主。逐对报告 `100 × (A3/B5 − 1)` 和 `100 × (A3/A3-old − 1)`，提供三轮原值、配对中位数和范围。混合集按统一墙钟算吞吐，按长度分别报告延迟与命中。不同长度并发交错时不要用分桶 token 数除以各自累计时延当作独立吞吐。
- 建议同策略新版对旧版若中位吞吐下降超过 3%，或 TTFT/E2EL P99 上升超过 10%，补至 5 对并排查。三轮方向不一致、差异落在轮间波动内，报告“增益未证实”。目录修复通过与相对 B5 获得吞吐增益分开判断。
- 出现持续快照失败、输出不一致、错派、未解释的空响应或异常回退时暂停推广。按 [README 第 3.3 节](../README.md)临时停用主动选择并确认生效。停用选路仍保留连接器与引擎观测。若问题仍在，停止本次测试，用已验证的旧环境和对应配置重启整套进程。保留原始日志，不要只更换 API 进程。
