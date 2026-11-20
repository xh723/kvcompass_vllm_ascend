# 0.6.3：P0 验收接受，执行一次同 trace 的 A3 诊断

更新：P1 已由服务器报告通过，目录漏报清零、TTFT P95/P99 对旧 A3 改善。当前按 [0.6.4 同期原生收益对照](15_current_native_benefit.md) 执行；不要先停止仍可捕获启动证据的 P1 API 进程。本页保留 P1 历史步骤。

## 1. 审核结论与边界

用户汇总保存在 `evidence/server_feedback_v062_2026-11-20.json`；开发端未连接服务器或重读 raw JSON。

- 接受 TTL 漏报的定量证据：旧 514s trial 的 metadata_ttl_clear 增加 16，且目录全零的 468 请求中 423 个实际命中，约 90.4%。这确认目录遗忘，不能再解释为四副本同热。
- 423 是所有 rank 声明为零的集合；427 是选中 rank 声明为零的集合。工具的 `selected_zero_claim_actual_hit_tokens` 汇总后者。用户给的 3279360 恰好等于 427×7680；原 JSON 字段名未提供，不能直接把该总量归给 423 个请求。
- 接受 125s 空闲、无周期 clear、派发前仍有 holder、真实 cached 和结清的 lease 验收。
- 接受 ARM identity key 一致性与局部优化生效。active 分组 P50 约 1674→441.7µs，identity 1499→298.6µs；样本 8/7 个，仍不能当作端到端加速。128K identity 约 5ms 也不代表整个 selection 必然低于 10ms 预算。

“TTL→漏报”已有证据；“因此解释了全部 TTFT/E2E 退化”尚未成立。P1 测的是旧 A3 与修复后 A3 的探索性变化，包含 TTL 和 identity 两项软件变化；没有同期 A0 和多 seed，不能据此作净收益或单机制因果结论。

0.6.3 只补齐诊断流程与实验记录，评分公式、beta、queue/running 系数、KV admission 和原生 selector 保持本次已验收实现。warmup 现在也要求完整 DONE，防止部分响应被当作成功初态。

## 2. 为什么需要再完整重启一次

当前实例已经跑过 active / lease smoke，包含额外的长前缀驻留，不能当作与旧 A3 相同的初态。P1 使用现有 8K trace、同 seed=101、rate=2、相同配置与定向预热，**先按 supervisor 完整停止旧后端、重启全部 DP engines，再执行下面的 runner**。

这次重启后不要先跑 smoke，也不要先手工 warmup。只读的 `/v1/models` ready 检查可以执行；runner 自己完成唯一一次预热、压测与审计。节点 API dispatch/finish 计数必须恰好等于 family 预热数，之后增量恰好等于 workload 请求数；额外请求、已有 trial 目录和旧日志会被拒绝。

首次 cached=0 不能独立证明 HBM 没有其他内容；完整 EngineCore 重启和共同部署值仍是操作者记录的实验条件。runner 自动读取 Linux `/proc` 的实际 API PID/启动信息，并保存首次预热后的状态，但不停止/启动任何进程。

## 3. 启动与一次命令执行

在后端同一容器 / PID namespace 执行命令。继续使用已验收的 `configs/dp4_tp2_active_v062.json`，以保留原配置指纹。若它与旧 A3 的指纹不一致，应先核对真实差异，不要改旧 manifest 来绕过检查。native 无需重编译。

```bash
git pull --ff-only origin main
python -m pip install --no-deps -e .
python -m pytest -q
mkdir -p logs results

export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_INPROCESS_CONFIG="$(realpath configs/dp4_tp2_active_v062.json)"
export KVCOMPASS_INPROCESS_LOG="$(pwd)/logs/p1_A3_v063_s101_r2.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$(pwd)/logs/p1_A3_v063_s101_r2.status.json"
export KVCOMPASS_ACTIVE_DISABLE_FILE="$(pwd)/logs/active.disable"
export KVCOMPASS_SELECTION_BUDGET_MS=10
test ! -e "$KVCOMPASS_ACTIVE_DISABLE_FILE"

# 旧后端已经按 supervisor 完整停止、卡已释放后执行。
setsid nohup bash scripts/serve_active.sh > logs/p1_A3_v063_s101_r2.backend.log 2>&1 < /dev/null &
echo $! > logs/p1_A3_v063_s101_r2.pid
```

确认模型 ready，且没有其他推理流量。新 log/status 路径不能复用已有 trial；如果此前用过本例名字，改一个新后缀并保持下面参数一致。

```bash
python scripts/run_p1_trial.py \
  --config configs/dp4_tp2_active_v062.json \
  --workload results/hot_8k_seed101.jsonl \
  --reference-manifest results/r4_trials.json \
  --reference-audit results/A3_visibility_audit_v062.json \
  --status "$KVCOMPASS_INPROCESS_STATUS" \
  --journal "$KVCOMPASS_INPROCESS_LOG" \
  --trial-dir results/p1_A3_v063_s101_r2 \
  --prefix-tokens 8192 --seed 101 --rate 2 --concurrency 256
```

runner 从原 manifest 自动选出同 SHA256 / seed / rate 的唯一干净 A3，读取对应 warmup 和原 SLO；不生成新 trace、不替换原 manifest、不使用旧 A0。SLO、cold warmup、配置、API PID、完整关联不匹配时失败并保存产物。无法读取 `/proc` 时才需手动补 `--backend-epoch 'ACTUAL_API_PID:ACTUAL_START_TIME'`；不能使用 nohup 包装 PID。

预热映射沿用现有脚本的“trace 首次出现顺序→family_order%4”，并与原 warmup 对照。旧 warmup 没有 prefix SHA 时，内容对应依赖相同 trace 和相同脚本顺序；若历史上手工按另一映射预热，先核对，不能假装相同初态。新 warmup 会保存每个 prefix 的 SHA 和完整响应标记。

1000 请求、rate=2 的测量约需 8.5 分钟，另加预热与启动时间。中途不要跑 smoke / 额外 rewarm。失败后不重试、不删请求；保留目录，下次使用新目录和新 backend。此工具不会自动重启模型或绕过 cold 检查。

## 4. 输出与审核重点

trial 目录包含：

- `run.json`：阶段、通过条件、错误和版本；`passed=true` 表示证据完整，不表示更快。
- `manifest.json`、`config.json`、`reference.*.json`：实际 PID / epoch、输入指纹、旧 A3 和条件快照。
- `warmup.json`、`warmup.status.json`：全冷定向初态及请求计数。
- `benchmark.jsonl`、`benchmark.summary.json`：全部客户端结果、真实 rank/cache、原 SLO goodput 与输出量。
- `router_profile.json`、`diagnosis.json`：仅本 trial 请求的可见性对账、失效、分组开销、历史 A3 变化及预测误差。

优先看 `diagnosis.json`：

1. `checks` 全通过、没有 clear/loss、请求全成功。新旧 trace/seed/rate/config/layout 必须一致。旧文件与原 manifest 不改写。
2. `reference_discovery_counter_delta` 与当前 `discovery_counter_delta`：旧 16 次 TTL clear 是否变为 0。
3. `reference_backend_visibility` 对照 `profile.backend_visibility`：分别报告 all-zero 与 selected-zero 的实际命中，保留分母和缺失反馈，不能把两个人群相加。
4. `arrival_windows_120s`：按计划到达时间切段，看漏报是否又随时间累积；这不是按目录创建时间对齐的 TTL 周期，也不是独立统计重复。
5. `historical_A3_changes`、rank 分布及每 rank client 指标：TTFT P50/P95/P99、E2E、cache 和分配是否变化。请求比例不是工作量比例，仍结合 cache 和输出 tokens。
6. `forecast`：`queue_ms + prefill_ms` 对比 API journal dispatch→first EngineCore token，检查系统性低估/高估。后者含传输、调度和 prefill；时间来自同 API 的 wall clock，异常负跨度/重复记录会排除并计数。lambda 是价格，不加入延迟预测；不把差值直接当作纯队列或自动改参数。

## 5. 后续分支

若仍有大量零声明实际命中，先定位 group/端点覆盖、容量回收或事件失效；不直接进入收益宣称。若可见性稳定但热 rank 的时延/预测误差仍大，再设计批处理竞争校准，测实际等待与剩余工作，避免拍脑袋调 1ms/10ms 常数。

若可见性稳定、A3 延迟改善，下一步是新的同期 A0/A3、代表性 32K/64K 流量或 exact shadow 机会测量；正式结论仍需要独立 seed、逐 trial 重启和升载拐点。若该 8K 场景仍无净收益，也应保留并报告。CPU tier、迁移和跨机暂不扩展。

本轮先反馈 `run.json`、`diagnosis.json`、`benchmark.summary.json` 和 `warmup.json` 摘要即可；无需再重复 0.6.2 的五项验收，也无需先铺开 A0/A3/A4 全矩阵。
