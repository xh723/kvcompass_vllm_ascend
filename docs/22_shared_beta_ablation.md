# 0.9.2：同构副本共享 beta 的单因素试验

V5 已由服务器报告执行。偏向明显收敛，但收益门槛未全部通过；下一步见 [0.9.3 预留生命周期与 27B 迁移](23_completion_reservation_and_27b.md)。以下保留 V5 的原试验设计。

## 1. 本轮审核与结论边界

0.9.1 汇总的请求、派发、finish 与回退计数相符，五次均由用户报告零失败。30% 的 V4 相对 V1 明显改善 TPOT/E2E 尾部，但 TTFT 中位数变慢；相对本轮 A0 t03 的 TTFT P99 约 +0.4%，不能称为所有指标都优于原生。80% 的 V4 相对 V1 吞吐约下降 10.2%，未通过原定 5% 的保留门槛。

数据支持保留 30% V4 作为候选、80% 继续使用 V1 控制，不支持把 V4 统一默认。当前仍是单次点估计；V1 自身跨次耗时也有变化，不能把差异全部认定为一个确定原因。不同后端 PID 的三臂是同一测量窗口内的独立 epoch，不是同一个 epoch。

还需避免三个过度归因：

- `all_cold` 只是目录全零声明，不等于所有 rank 真实无缓存。即时 `forgone=0` 也不证明改变首次派发后，后续缓存分布和复用量保持不变。
- 80% 实际命中从 72.3% 降到 65.8%，说明去掉固定 skew 后，无优势回退本身仍改变了执行过程。V4 同时将原先按工作量选择的请求交给原生计数/压力 LB，不能仅由 active 减少推导“拒绝一定正确”。
- 汇总中 active rank 分布只是部分请求。分析负载需要 profile 的全量 `routed_requests_per_rank` 和时间加权 `phase_pressure`，不能用 active 子集代表全部派发。

按用户选择，30% 固定基线为 **hit30_A0_t03**；80% 继续复用 **hit80_A0_t01**。后续不切换分母、不因 KVCompass 更新重测 A0。其余组沿用已固定的对应 A0；明确标注 trial ID。

## 2. 代码中的问题与实施方向

legacy 的全冷评分仍含 `(1+lambda) × beta[r] × prompt_tokens`。同构 910B4、同 TP2 下，已有 beta 差异约 2%，约 40K 输入时带来约 60ms 的副本间差异；decode 占位却只有约 1ms/请求。这个组合可能在无即时复用时偏向某个 rank，0.9.1 的 CPU 回归已重现该机制。

V4 用原生 LB 避开了这类覆盖，但也丢掉了 KVCompass 对在途 residual prefill 工作量的选择。下一步优先保留联合评分与工作量队列，只改变 beta 向量，避免同时更改冷请求派发规则、容量价格、decode 系数和预留生命周期。

V5 使用同构副本假设下的共享先验：

```text
beta_shared = (beta[0] + ... + beta[workers-1]) / workers
beta_ms_per_token = [beta_shared] * workers
```

这只是对已有测量值取算术均值，不读取业务标签、不做回归或 LLM 训练。按此前已报告 beta，均值约为 0.06988 ms/token。共享值同时用于新请求评分和 pending prefill 预留，保持单位一致；缓存发现、belief、容量价格、decode 占位与 native 生命周期均沿用 V1。

共享 beta 并不证明各 rank 的实际性能完全相同。如果差异真实且稳定，池化也可能损失性能。因此 V5 只作为当前同构单机的可选试验，默认配置保持 V1，不对异构硬件推广。

另一个已确认的移植差异仍存在：作者 `load_tracker.py` 的 residual 工作预留在请求完成后释放；当前 Ascend 在首 token 后释放，decode 仅保留占位。这是后续负载建模需要验证的内容，不能把 V5 宣称为已解决 decode 成本。先隔离 beta 因素，再决定是否单独试验生命周期/真实 decode 负载，避免多个变化混在一起。

## 3. 生成 V5

更新 KVCompass 后，在原服务环境运行配置生成工具，已有 AISBench 无需安装或改写：

```bash
git pull --ff-only origin main
python -m pip install -e '.[test]'
pytest -q
python scripts/configure_shared_beta.py \
  --config configs/dp4_tp2_control_v080.json \
  --output configs/dp4_tp2_shared_beta_v092.json
```

输入必须是已验收的 V1：legacy、exact、kvcompass、affinity 开启，固定准入/CPU/migration 关闭，无拟合 phase 模型。工具只改变 `beta_ms_per_token`，保留源文件并拒绝覆盖已有输出。控制台应显示 `changed_fields=["beta_ms_per_token"]`，四个副本的输出 beta 相同。如果为空列表，说明原先 beta 已共享，不需要重复运行相同方案。

生成配置属于机器私有产物，已忽略提交；本次不提交服务器反馈原文、PID 表或生成报告。原 source beta、算术均值与配置 SHA 可随测试反馈，便于核对实际生效条件。

## 4. 最小服务器试验

先只新跑 V5：30%、80% 各一次，共两次独立完整重启。直接与各组固定 A0、已验收 V1/V4 比较；本轮不要求重跑 A0 或 V1。候选接近门槛或有希望时，再只对候选做独立重复；50% 留到通过主要门槛后。

每个新 trial 按原运维方式停止 API 与全部 EngineCore，再启动。以下示例在 KVCompass 项目目录执行：

```bash
arm=hit30_V5_t01
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/dp4_tp2_shared_beta_v092.json"
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_MAX_QUERY_CUTS=512
export KVCOMPASS_SELECTION_BUDGET_MS=10
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/$arm.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/$arm.status.json"
setsid nohup bash scripts/serve_active.sh > "logs/$arm.backend.log" 2>&1 < /dev/null &
```

AISBench 沿用 [业务测试命令](18_business_32k_512_c64.md)：用户原文件、目标 32K（以实际约 34K–43K 报告）、输出精确 512、客户端 C64、stream、单次尝试、warmup=0。各组用新的 OUTPUT_DIR、日志与 metrics 前后快照，无 smoke 或定向预热污染性能 epoch。80% 替换组名与文件，完整重启后单独执行。

V5 的状态应满足：

- `load_model=legacy`、`index_backend=exact-reference`、`affinity_admission.mode=off`；新 `beta_ms_per_token` 字段四项相同且等于生成工具均值。
- 没有 `no_cache_advantage` / `inflight_skew` 门控回退；stale、time budget 等原保护仍保留，分别报告。
- dispatch/finish、实际 engine、输出长度正确，tracking/reservation/journal 结清，无 observer error 或丢失。

结束后照常运行 `scripts/analyze_router_log.py`，反馈完整 AISBench TTFT/TPOT/E2E 分布、Output Token Throughput、成功/失败、实际输入/输出、缓存计数差，以及 status/profile。尤其保留全派发 rank 分布、逐 rank 平均/峰值 decode、mixed-phase 占比、派发时偏差和 capacity_price 分布。

## 5. 下一步判定

先看是否同时保留 80% 相对冻结 V1 的吞吐（原门槛不下降超过 5%），并改善 30% 的 TPOT/E2E 尾部；TTFT 单列，不能用缓存命中或平均吞吐掩盖尾部退化。固定基线比较是工程点估计，不能自动推导置信区间或稳定性。

若 V5 保住高复用却仍有低复用 decode 退化，则 beta 偏向只解释了部分问题，下一步单独验证预留生命周期/在线阶段压力；若它仍损失高复用，不把共享先验默认化，继续保留已有分流量候选。没有通过收益门槛前，不引入 CPU tier、跨机复制或更多参数拟合。
