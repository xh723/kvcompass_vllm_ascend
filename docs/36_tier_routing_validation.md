# 0.30 三级调度升级与验收

适用单机 `AscendStoreConnector`、`kv_both`、MemCache + DirStore、`use_layerwise=false`、`load_async=true`。这两个值为 JSON 布尔值。保留现有 AISBench、数据集、模型和输出设置。既有矩阵用原提交完成，避免一个配对里途中的代码变更。

## 1. 可验证的行为

* Observer 使用 worker 的模型短名与组分片集合。模型目录末尾的斜线不改变键，Mamba align 查询完整 TP，其他组遵循 put_step。缺分片时不声明该块。观测器直接对已有的调度端 SDK 客户端调用 `store.batch_get_key_info(keys, flag=0)`，只读查询全部介质。vllm-ascend 0.30.0 包装层的 `for_load=False` 仅控制回温，现场 MemCache 1.3 的默认 `flag=1` 会隐藏 SSD 副本。SDK 不支持显式参数时记录查询失败，不重试默认值。不替换连接器方法，不改变原生读写、预取或回温。
* 单批默认 1024，轮询间隔 0.1 秒。驱逐块优先，每四个查询位置保留一个给全体轮转。默认每块外层证据 10 秒到期，连续 3 次空响应、异常或畸形批响应撤销全部外层声明。单个分片明确缺失立即撤销对应块。可用 `KVCOMPASS_OFFLOAD_TIER_TTL_S`、`KVCOMPASS_OFFLOAD_TIER_MAX_FAILURES` 配置。独立看门狗处理挂起查询，丢弃迟到结果。底层阻塞期间不会并发发起替代查询。
* 失效或预算紧张先撤销外层，保持可验证的本地 HBM。单独 HBM 已超过目录硬限制时仍触发恢复或原生回退。外层状态是按块采样，存在采样、引擎同步和排队延迟。多个 rank 观察同一共享键时，最后一个有效来源消失后才停止声明。
* 混合前缀的起点 H 需要本地各组在同一边界命中。若 Ascend hybrid coordinator 实际启用 EAGLE 验证窗口，在 `cache_geometry.eagle_full_groups` 中记录需要额外后继证据的 full 组。只有后继内容也匹配且位于 prompt 的可查范围内，才认可 H。稀疏 Mamba 只需对应终点。外层独立检查全注意力后缀连续性和联合终点，不用中间的孤立 HBM 块填补缺口。该检查不会改变后端实际 MTP 查找或加载行为。
* `decision.tier_quotes[rank]` 给出不重叠的 `hbm, dram, ssd`，其和等于 `matches[rank]`。同一段依赖多个组时按较慢层计算一次。先分别乘各自置信度，再用 `γ_dram × expected_dram + γ_ssd × expected_ssd` 估计回载时间。只要存在正的预期 SSD 回载，再加一次固定开销。剩余 prefill 按 β 计费。选路、负载预留和准入使用相同的报价，原生收益判断不加容量价格 λ。路由器不能强制后端采用某个切点。
* 完成反馈使用本地实际命中检验 H，使用总命中超出 H 的部分检验后缀。DRAM 和 SSD 同时出现时只可检验联合后缀覆盖。引擎没有分介质字节计数，`tiers` 是兼容标签，不能据此统计真实磁盘流量。
* `WAITING_FOR_REMOTE_KVS` 只计未确认的外部增量。实时负载模型及离线拟合在介质未知时采用两种已配置估算中的较大值，每个传输单独计固定项。缺失可靠拆分时该次进度特征不可用。启用实时外层负载模型前，需以新 observe 日志重新拟合并独立验证 `reload_accounting=external-delta-v1`。本轮主测继续用 `hbm_load_mode=off`，无需拟合。

## 2. 用独立运行目录绑定配置

保留原 checkout，另用新代码安装和启动。部署脚本会修改主机配置、重启 MetaService、重建指定缓存目录，请使用独占测试机与专属 `KV_DIR`。复用本轮生产脚本时务必显式沿用原来的 `PROTOCOL`、MTP、模型、精度、布局和卡数，避免将脚本默认的 host_shm 与 device_rdma 结果混用。各臂的 `PYTHONHASHSEED` 相同。

以部署脚本的 `KVCOMPASS_INPROCESS_MODE=off`、`KVCOMPASS_ENGINE_STATE_OFFLOAD=1`、`KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1` 取得新日志。该启动可用于 A1 带观测原生对照。若实际启用了验证组，旧绑定与新布局不匹配会拒绝恢复。每种不同布局单独绑定，包括只观察本地 HBM 的 A2。检查每个 rank 的 KVCOMPASS_LAYOUT。

以下示例在仓库根目录执行，`LAYOUT_LOG` 指向该次日志。使用上一轮同几何、同设备协议、同模型的已标定配置作为输入，保留 β、γ 和轮询周期。参数改变了硬件或传输路径时重新标定。

```bash
python -m pip install -e .
BASE=configs/matrix_final/A3opt_pressure.local.json
OUT=configs/tier_validation
mkdir -p "$OUT"
for mode in native_pressure off; do
    python scripts/configure_from_log.py --config "$BASE" --log "$LAYOUT_LOG" \
      --cut-mode observed --admission "$mode" --output "$OUT/$mode.local.json"
done
```

确认服务绑定文件中 `cpu_scope=shared`、`ssd_scope=shared`、`engine_state_offload=true`、`cpu_enabled=true`、`ssd_enabled=true`。核对 `beta_ms_per_token` 数组和两个 γ 与 SSD 固定开销。相同 β 标定轮保持不变。

## 3. 功能验收与旧日志复核

用单独的功能 epoch。启动 active，配置文件与部署脚本的 `KVCOMPASS_CONFIG` 一致，`RUN` 为该 epoch 目录。

```bash
CFG="$OUT/native_pressure.local.json"
python -m kvcompass_ascend.readiness --mode active \
  --config "$CFG" --status "$RUN/kvcompass.status.json"
```

普通检查允许尚无外层键的空池。向各 rank 发真实文本写入，再运行以下检查。严格检查要求每个 rank 最近成功查询过元数据。成功查询可以返回全未命中，还要用真实回载验证键。

```bash
python -m kvcompass_ascend.readiness --mode active --require-offload-tiers \
  --config "$CFG" --status "$RUN/kvcompass.status.json"
```

1. 同前缀冷算、本地命中、跨 rank 外层命中、部分本地加外层。比较确定性生成 token、实际 local/external 和总量。增加整块边界前后各一条，记录真实首查、MTP 设置和联合切点。输出不一致时停止性能归因。
2. 仅在隔离诊断环境检查外层撤销与恢复。使用真实逐出或可控只读客户端故障，保留推理链路。观察 `engine_progress[r].registry.offload_tier_observer` 下的 `per_group`、`coverage`、`shards`、`query_results`、`oldest_evidence_age_s`、`timeouts`、`empty_responses`、`expired`、`capacity_resets`。若其他 rank 仍有新鲜证据，分别核对来源。验证本地目录继续工作及查询恢复后重新发现外层。
3. 记录正常负载的选择 P50/P95/P99、`time_budget`、`engine_state_error`、抢占增量、每 rank 负载、journal 丢失和最终结清。功能探针不要混入正式压测。

对新旧日志均可执行第一条只读命令。只分析单个 API epoch。第二条使用同一 trial 的配置与结清状态，输出路径需尚不存在。

```bash
python scripts/analyze_router_log.py --log "$RUN/kvcompass.journal.jsonl" \
  --output "$RUN/profile.tiers.json"
python scripts/audit_execution_path.py --config "$CFG" --journal "$RUN/kvcompass.journal.jsonl" \
  --status "$RUN/kvcompass.status.json" --output "$RUN/execution.tiers.json"
```

查看 `tier_routing`。按原生预览区分实际改派、同 rank 覆盖和缺预览。原始准入决定保存在 `admission.gate`，最终回退原因单独统计。旧日志缺失的信息标为未知。合流单独报告 eligible、applied、local_met、external_positive。合流仅影响放置，不能保证 I/O 去重。dispatch 到首 token 的时长不包含客户端全部开销。缓存实际值要求同进程、唯一请求配对、引擎一致并且 local + external = total。对原始数据保留 PID、输入和配置指纹。

### 3.1 SSD 专项复验

1. 在独立的三级调度进程中复用原配置和标定值。先用相同前缀确认正常的 HBM、DRAM 复用和确定性输出。向各 rank 写入不同的长前缀，用小 DRAM 池制造替换。确保目标已写入 DirStore。重放目标前，在填充过程中用 `flag=0` 只读抽样，寻找有 SSD 标签、大小大于零且没有正 GVA 的分片。避免提前 Get 将目标回温。
2. 观察时运行下列检查。它要求所有 rank 的全介质查询新鲜，本轮至少一个 rank 见过一个分片完整且需要 SSD 的块。计数覆盖观测器启动以来的采样，不能证明某个键此刻仍在 SSD。大池或空池未制造 SSD-only 条件时使用普通检查。

```bash
python -m kvcompass_ascend.readiness --mode active --config "$CFG" \
  --status "$RUN/kvcompass.status.json" --require-ssd-evidence --timeout 60
```

3. 检查各 rank 的 `key_info_flag=0`。按组查看 `ssd_with_gva_shards`（SSD 标签且有可读内存地址）、`ssd_only_shards`（SSD 标签且没有可读内存地址）和 `query_results.SSD`（需要 SSD 的完整块）。前两者按分片、后者按块累计，重复轮询会重复计数。双驻留且各分片均有正 GVA 时按 CPU 计费。只有部分分片存在时记为 unconfirmed。
4. 在目标仍为 SSD-only 时，不指定 rank 重放相同前缀。执行上方 `analyze_router_log.py`，查看 `tier_routing.candidate_quotes`。要求 `ssd_quotes`、`priced_ssd_quotes` 和 `requests_with_ssd` 均大于零。前两项按候选 rank、后一项按请求统计。若查到了 SSD 块却没有报价，核对完整 attention 链、Mamba 联合端点、切点选择与派发时序。
5. 用 `tier_routing.cache.predicted_ssd_tokens` 查看实际派发 rank 的报价。若 HBM 或 DRAM 胜出，候选有 SSD 报价而派发 rank 的 SSD 预测为零是允许的。另用隔离请求、前后 MetaService SSD 计数差、finish 的本地和外层 token 以及冷算输出核验回载。后端外层 token 合计不能独立证明读取介质。

## 4. 最小业务复测顺序

1. 使用同一提交先测 hit50、每卡 40 GB。每臂新引擎、相同初态、固定 C64、输出 512，使用现有 AISBench 与原始数据顺序。四臂共享三级观测与标定。正式比较各臂独立 3 次，交替顺序，同轮次配对。若要定量归因于本次代码，另与旧提交同配置的轮次配对。
2. 在 hit80 每卡 4 GB 验证小池优势，在 hit30 每卡 40 GB 检查退化。复用相同条件下可信基线做筛查。正式归因用新观察器的同条件 A1。改变了池大小或硬件应单独分组。
3. 只有在 `kv_pressure` 确实频繁拒绝有价值的候选时，固定合流，仅加 `--kv-pressure-threshold 0.8` 验证。默认 0.5，设为 1 仅取消压力否决，保留相对缓存优势和同选回退。原生预览公式保持原样。可另测 `--min-net-saving-ms 0`，要求单请求不含 λ 的估计节省严格大于零。两个实验分开做。

| 测试臂 | KVCOMPASS_INPROCESS_MODE | KVCOMPASS_CONFIG 文件名 | KVCOMPASS_INFLIGHT_COALESCE |
| --- | --- | --- | --- |
| A1 | off | 无需 | 0 |
| 压力准入 | active | native_pressure.local.json | 0 |
| 压力准入加合流 | active | native_pressure.local.json | 1 |
| 无准入 | active | off.local.json | 0 |
| 无准入加合流 | active | off.local.json | 1 |

交付每轮时长、成功失败、请求吞吐、输出与总 token/s、TTFT、TPOT、E2E 的均值与 P50/P95/P99、既定 SLO goodput、尾批完成时间。另留 MetaService 分介质读取、SSD 实际读字节与页缓存条件。先确认 SSD 物理读取影响尾延迟，再评估主动回温。不要把外层 token 命中直接折算为 SSD 读写量。
