# 0.6.1：先验证缓存价值与空间差异，再决定策略优化

更新：32K 配对已由服务器报告通过；旧 A3 的 partial 减少伴随全零声明增加，不能解释为全副本同热。0.6.2 已修复健康流的定时目录遗忘，当前按 [lease 与投入计划](13_visibility_lease_and_investment_plan.md) 审计旧结果并验收修复。本页保留 0.6.1 的测试设计。

## 1. 本轮可以作出的判断

0.6.0 native API 23/23、真实断流 9/9 以及请求结清，接受为核心功能通过。用户汇总保存于 `evidence/server_feedback_v060_2026-11-20.json`，原始产物未复制到开发机。

**DP4×TP2 的当前实现，在这一个 8K 热前缀、rate=2、seed=101 的公平 pilot 中没有超过原生 DP。** 这既不是整个 DP4×TP2 部署的“不可能性结论”，也不是继续扩展 CPU tier / 迁移的充分理由。优先确认缓存复用是否节省实际 TTFT、流量是否持续存在可利用的 rank 间差异，再决定优化投入。

| 指标 | A0 原生 | A3 exact active | A4 native active |
| --- | --- | --- | --- |
| TTFT P50 / P95 / P99 ms | 162 / 737 / 766 | 261 / 636 / 843 | 270 / 736 / 825 |
| E2E P99 ms | 1930 | 2516 | 2412 |
| reported goodput req/s | 1.945 | 1.941 | 1.941 |
| 实际 cached tokens，约 | 6.97M | 7.30M | 7.28M |

A3 的 P95 有改善，但 P50、P99 和 E2E P99 恶化；不能只选一个分位数称为全面加速。A4 相对 A3 的 P99 小幅下降不足以证明 native 更快，单 seed、无 CI。goodput 接近 offered rate；本轮没有测出最大可持续 SLO 吞吐。

第一次 A3 有 1 个 ReadError，比较工具拒绝后独立重启重跑是合理的证据修复，但保留旧失败产物和重跑规则仍很必要。正式实验报告全部尝试，不能按性能好坏挑选 trial。

## 2. 原因：已测事实与待证实解释

1. **缓存增量较小。** A3/A4 只额外复用了约 330/310 tokens 每请求。按旧 beta≈0.07ms/token，只相当于约 23/22ms 的线性冷 prefill 工作量，且这不是实测墙钟节省。总缓存量高本身不能证明四 rank 都热，更不能证明这种差异在整段流量中一直存在。
2. **分配集中已经观测到。** A4 的 503/1000 请求去了一个 rank；请求数不能替代实际工作量，但提示应看该 rank 的 TTFT、decode、排队和输出 token 数。热 rank 的真实排队增量可能超过省掉的 prefill。
3. **当前负载模型有明显的近似。** `running_ms_per_request=1`、`queue_ms_per_request=10` 是占位值；首 token 后每条 decode 只预留约 1ms。它们不是实测的等待/剩余 decode 时间，也不能准确代表连续 batching 下的服务竞争。每 rank beta 校准无法修复这部分误差。不要简单把整个 decode E2E 加到队列，因为 batch 内请求可并行推进。
4. **capacity price 不能单独纠正所有热点。** 当前论文形式是 `q_r + (1+lambda)*beta_r*(N-belief_r*hit_r)`。相同 beta / HBM 时，热端被选中的条件近似为 `q_hot-q_cold < (1+lambda)*beta*hit`。lambda 放大未复用工作成本；它不是对最繁忙 rank 单独加的罚分。q 严重偏低时，lambda 甚至可能强化亲和偏好，不能用“已实现 lambda”推断热点一定受到控制。
5. **哈希成本已定位，但解释不了全部差距。** active 仅 8 个 profile 样本，identity P50=1499µs、总 P50=1674µs。约九成来自身份计算；不同分项的中位数不能严格相加。约 1.5ms 本身不足以解释 P50 增加 99/108ms 或 E2E P99 增加数百 ms。还需 A1/A2 区分事件、发现、日志等后台成本，以及输出长度、调度竞争。索引扫描约 42.6µs，不是这次首要瓶颈。

## 3. 先做 hot R2 / cold R0 的实际 TTFT 配对

这一步先测 APC 的“可利用价值”，不经过 KVCompass 的推荐选路。对两端都显式指定 `X-data-parallel-rank`，从而排除 selector 选择差异。

新增 `scripts/probe_cache_locality.py`，可以先对现有空闲 2411 执行，**不要求为了脚本先重启模型**。若后端仍是 0.6.0，报告应明确后端版本；0.6.1 的 API 哈希优化要重启后才生效。不得有其他压测/生产流量同时运行，也不要在 2410 代理上测。

```bash
git pull --ff-only origin main
python -m pip install --no-deps -e .
python -m pytest -q

python scripts/probe_cache_locality.py \
  --url http://127.0.0.1:2411 --model qwen3.8 \
  --hot-rank 2 --cold-rank 0 --prefix-tokens 32768 \
  --pairs 12 --output-tokens 16 --seed 101 \
  --output results/cache_locality_32k_R2_R0_v061.json
```

测试设计：

- 测量前，四 rank 都以独立 sentinel 走一次相同长度的长 prefill，减少首个长请求的内核热身偏差。tokenize 位于所有计时区间之外。
- 每对文档从第一个 block 起有新的随机标记；只把文档预热到 R2，并要求首次真实 cached=0。
- 在这段文档后追加问题。**同一对的热、冷请求使用完全相同 token 数组和生成参数**，不同 pair 使用不同文档/问题。这样测量只改变 rank 的缓存初态，预热请求也不会提前缓存完整问答。
- 热/冷顺序平衡并打乱，每个新文档在 R0 只测一次。R0 处理后也会变热，不能拿同一文档的后续 R0 请求充当冷样本。
- 默认要求热端至少复用半篇文档、冷端 cached=0。hybrid 以实际 checkpoint 为准，不要求 cached 恰好等于文档长度。失败、无 usage、缺 DONE、热端无复用、冷端已有复用都保留并使协议验收失败，不偷偷删样本或重试。

`passed=true` 只表示实验协议有效。看 `assessment.overall` 的 hot/cold cached、TTFT、paired_ttft_saved_p50_ms、hot_faster_pairs，并检查 `by_order` 两种顺序是否一致；同时阅读所有 invalid/failed 原因。正的 paired saving 表示该对冷端更慢，不是 KVCompass 净收益。

可再交换 `--hot-rank 0 --cold-rank 2`，以及按需要测试 8K / 64K。若反转后结论变化很大，应先查 rank 背景负载、NPU 状态与内核热身。脚本也支持 `--document path/to/long_document.txt`；文档必须足够长，仍会为每对添加独立标记。

如果当前后端有观测，可附加**实际同一 API 进程**的参数：

```bash
# 替换为当前运行实例的真实路径；纯原生 off 不传这两个参数。
python scripts/probe_cache_locality.py --prefix-tokens 32768 --pairs 12 \
  --journal logs/inprocess_active.jsonl --status-file logs/inprocess_active.status.json \
  --output results/cache_locality_with_engine_v061.json
```

这会额外关联实际 engine、dispatch/finish 和清理状态。无 journal 时只声称使用了已通过 R3 验收的 header 定向，actual engine 保留为未观测。无论是否有 journal，cached tokens 都来自 backend usage。

## 4. 再测“真实流量是否经常有部分副本热”

先用现有 **A3 exact journal**，不必重跑完整 pilot。参数替换为该 trial 的实际日志路径；多进程追加日志加 `--pid`：

```bash
python scripts/analyze_router_log.py --log logs/inprocess_active.jsonl \
  --output results/locality_profile_v061.json
```

新增 `cache_locality`：全冷、部分热且有冷 rank、全部正命中相等、全部正命中但深度不等的请求数；`unequal_visible_reuse_fraction`、max−min cached 差距、时间四分段趋势，以及每 rank 的 q 估计分布。

该统计是 **按请求加权的当前索引声明**，不是未选 rank 的实际 usage。native 的假阳性会混入，优先用 fresh exact。A3 的 dispatch 会改变缓存分布，因此它也不能替代原生流量的机会估计。若现有合成负载显示差异很快消失，下一步应在有代表性的真实流量中以 **A2 exact shadow** 观察原生派发，并同时核对 freshness 和 fallback/错误。

“部分热”的零/非零二分类还不够：若各 rank 都有命中，但一个能复用 60K、另一个仅 4K，也存在机会。应结合命中差距、到达时间、热点持续时间、模型/namespace 与实际热冷 TTFT 节省；不要只统计唯一 prefix 数。

## 5. 本版可验证的局部优化及下一步决策

0.6.1 对 API 已渲染的 token-ID 列表，省掉重复 Python uint32 校验，改为一次 C 侧 struct 编码、memoryview 切片与增量 SHA256。C 侧仍检查整数范围/类型。公开发现/代理入口保留严格校验，namespace、字节序、切点和 63-bit key **保持一致**；无跨请求 token/digest memoization，无额外 prefix 缓存。未修改 native binding 和评分公式。

```bash
python scripts/benchmark_identity.py --output results/identity_v061.json
```

本地 AMD64 / Python 3.12 微基准与独立 full-prefix digest 回归已通过；`results/local_identity_v061.json` 是本机结果，不能当作 ARM 或端到端收益。服务器重启进入本版后，用原分组 profile 再测 active identity / 总选择成本，确认正确性和 time_budget fallback。无需重建 `.build/native_v031`。

benchmark summary 还新增实际输出 token 总量/分位数、first-token 后耗时、每 rank 客户端 TTFT/E2E/cache/output 汇总。A0 的 rank 未观测时保持未知，不能凭空补分布；它们用于判断 E2E 差距是否与输出量/集中度相关。

按证据决定投入：

| 结果 | 优先行动 |
| --- | --- |
| 有真实命中，但热端 TTFT 没有稳定降低 | 查 hybrid APC 实际复用、未缓存尾部、内核/网络固定成本；暂缓策略扩展 |
| 热端明显更快，但真实流量很快全副本同热 | 原生 DP 可能已足够；重点报告无收益场景，无需硬造热点 |
| 热端更快，且实际流量持续存在较大 rank 间差异 | 校准负载竞争与剩余工作估计，再测亲和策略；这是有条件的优化依据 |
| 低负载有收益、升载后热点抵消收益 | 对照同 API 的 least_load / no_price，依据 q 误差设计受负载约束的亲和，明确其与原公式的差别 |

正式净收益仍按 docs/11：A0/A3/A4 同 trace、逐 trial 重启、同 warmup、至少 5 seeds，先扫 rate 找拐点，再比较 **P99 TTFT 与满足预先声明 SLO 的最大可持续 goodput**。同时查失败率、发生器积压、实际输出量、cache 反馈和 CPU/内存；不能以 rate=2 下接近 2 的 goodput 代表峰值容量。

本轮先反馈 `cache_locality_32k_R2_R0_v061.json` 和基于 A3 journal 的 `locality_profile_v061.json`；若方便补充原 pilot 三臂的 completion_tokens_s/输出 token 数与客户端排队即可。当前资料足够完成本轮工具和优化，不要求先上传全部原始日志。
