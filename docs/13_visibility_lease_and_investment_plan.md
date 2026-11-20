# 0.6.2：修复目录定时遗忘，再判断后续投入

更新：本页五项已由服务器报告通过，TTL 漏报已量化、lease 和 ARM identity 已验收。当前按 [0.6.3 P1 手册](14_p1_diagnostic_trial.md) 做同 trace A3 诊断；本页保留修复与验证过程。

## 1. 核实这轮结果

用户报告见 `evidence/server_feedback_v061_2026-11-20.json`。原始产物仍在服务器，本地核实的是汇总内部的一致性、代码行为和 CPU 回归，不能替代重读服务器 raw JSON。

32K 配对确实支持 **真实 KV 复用能显著降低空闲 TTFT**：热端实际 cached=32640，冷端=0，12 对均有效，配对节省 2710–2885ms。均值之比 303/3095≈0.098，中位数之比 332/3091≈0.107，准确表述为约 9–10 倍。配对差的中位数不必等于两组中位数之差。cached=0 排除了该前缀已复用，不能仅凭它声称排除了所有背景干扰。

输出速率 / goodput 约等于每请求 64 tokens，三臂相近；客户端排队约 2ms，相对数百 ms 的退化很小。因此优先查服务端调度、负载估计与观测成本，输出量/发生器积压不是当前首要解释。

**需要修正“热点扩散到各 rank”的归因。** 525 partial + 468 all_cold = 993，报告没有任何 all-positive 类别；Q1→Q4 是索引全零从 22 增到 220，不是全 rank 正命中增加。旧字段 `all_cold` 实际仅指“目录没有可用声明”，不是“引擎没有 KV”。如果是缓存扩散，应看到更多 rank 同时有正命中，或有独立引擎证据。

38/576/573/570ms 是 q **估计** P99，后三 rank 相近；不能把它当作实测等待，或据此认定 rank 3 独自最忙。原 A4 请求分配集中仍是事实，但这是不同证据。

## 2. 代码确认的缺陷与本轮修复

旧代码每次 `expire()` 都判断 `now-reset_at > metadata_ttl_s`，而 `reset_at` 只在创建目录时设置。即使 PUB/replay 持续正常，约每 120 秒仍整 rank 清空目录；底层 HBM KV 并不随之清除。订阅 sequence 还在前进，后续空 replay END 只更新 freshness，不重发全部历史根节点，可能造成持续漏报。

这是已由源码和本地回归确认的缺陷。我此前将 metadata TTL 当作保守上限，但遗漏了健康流的续期条件；这会影响长时间性能实验的解释，现已修复。它对旧 A3 退化的具体贡献仍需旧计数/反馈核对，不能直接把全部退化归给它。

0.6.2 将 TTL 改为 **自上次已验证流同步以来的闲置回收时间**。连续接受有序事件或成功 replay END 会续期；请求完成和“猜测命中”不续期、不创造 holder。事件 stale 门控、PUB 断线/重连、不可恢复 gap、真实 BlockRemoved/AllBlocksCleared、未知 group 和 max_nodes_per_rank 上限保持有效。

这不是把 TTL 改大或设为无限。停止验证后先受 event_ttl_s 门控，再按 metadata_ttl_s 回收。健康流可能保留更久的历史父链，内存仍由节点上限约束；如果后续频繁触发 capacity clear，应设计依赖安全的增量回收，不能只提高上限掩盖问题。

新 status 公开 `metadata_expiration=verified_stream_inactivity`、每 rank lease/sync age、累计 invalidations 和最后失效原因。API journal 新增 `discovery_invalidation`，记录原因、rank、遗忘节点/声明数；无 token/hash 明文。旧日志没有该事件，不能把“新事件计数为零”当作从未清过目录。

## 3. 先离线审计旧 A3，不需要模型重启

以下日志/summary 要替换成 **同一最终干净 A3 trial** 的路径。86975 是此前报告的 A3 PID；若实际不同应使用实际值。不要拿首次 ReadError 的 trial 与重跑 summary 混合。

```bash
git pull --ff-only origin main
python -m pip install --no-deps -e .
python -m pytest -q

python scripts/analyze_router_log.py \
  --log logs/inprocess_active.jsonl --pid 86975 \
  --benchmark-summary results/bench_A3_s101_r2.summary.json \
  --output results/A3_visibility_audit_v062.json
```

重点反馈：

- `benchmark_discovery.counter_delta.metadata_ttl_clear`：旧 benchmark before/after discovery 计数差。四 rank 每 120s 周期清空时，一个约 500s trial 可能出现多次失效；实际以计数为准。
- `backend_visibility.no_visible_reuse_with_actual_hit` 及其 fraction：同一请求派发时所有 rank 声明为零，但 **被选 rank** 的 EngineCore 实际 cached>0。这直接证明目录漏报，不能叫作“全冷”。
- `selected_zero_claim_with_actual_hit`、`unusable_or_missing_feedback`：区分选中冷端与整个目录全零，排除重复 finish、abort/error 和 engine 不一致。
- `cache_locality.visibility_categories`：新名称明确是可见声明；保留旧 `categories` 方便读历史结果。

若旧 summary 无可用 status，可暂时省略 `--benchmark-summary`，反馈配对审计即可。工具会拒绝不同 PID 或计数倒退的 summary；旧计数只有时间区间总量，不能精确定位每个 miss 的失效时刻。

## 4. 一次重启验收 lease，同时加载 0.6.1 identity 优化

准备直接连接的 exact 配置，保持 beta / queue / running / policy 不变，便于单独检查可见性修复。不要使用此前的 fault relay 配置。

```bash
python scripts/prepare_experiment.py \
  --config configs/dp4_tp2_active_v050.json --policy kvcompass \
  --index-backend exact --output configs/dp4_tp2_active_v062.json

export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_INPROCESS_CONFIG="$(realpath configs/dp4_tp2_active_v062.json)"
export KVCOMPASS_INPROCESS_LOG="$(pwd)/logs/inprocess_active_v062.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$(pwd)/logs/inprocess_active_v062.status.json"
export KVCOMPASS_ACTIVE_DISABLE_FILE="$(pwd)/logs/active.disable"
export KVCOMPASS_SELECTION_BUDGET_MS=10
test ! -e "$KVCOMPASS_ACTIVE_DISABLE_FILE"

# 先按已有 supervisor 停止旧 2411；所有卡释放后再执行。
setsid nohup bash scripts/serve_active.sh > logs/dp4_tp2_active_v062.log 2>&1 < /dev/null &
echo $! > logs/dp4_tp2_active_v062.pid
```

模型 ready 后先做原核心回归，再做长时间 lease 验收；两者都先于任何正式 warmup/性能 trial。

```bash
python scripts/smoke_active.py --expect-index exact-reference \
  --journal logs/inprocess_active_v062.jsonl --status logs/inprocess_active_v062.status.json \
  --output results/inprocess_active_smoke_v062.json

python scripts/smoke_metadata_lease.py --config configs/dp4_tp2_active_v062.json \
  --journal logs/inprocess_active_v062.jsonl --status logs/inprocess_active_v062.status.json \
  --output results/metadata_lease_v062.json

python scripts/analyze_router_log.py --log logs/inprocess_active_v062.jsonl \
  --output results/inprocess_profile_v062.json
python scripts/benchmark_identity.py --output results/identity_v062.json
```

lease 验收要求独占空闲测试窗口：3 个请求（新前缀定向 warm、idle 前 active、idle 后 active），中间不发推理、不 rewarm，等待配置 TTL+5s（默认约 125s）。期间四 rank 持续 fresh、没有周期 metadata_ttl_clear；之后 **派发前 decision** 仍找到原 warm rank，并由客户端和 EngineCore 双侧验证 cached。它不是“请求执行后重新学回目录就算通过”。9 项 checks、唯一派发/finish 和计数结清均须通过，失败保留中间采样。

本版无需重编译 `.build/native_v031`，没有修改 Ascend kernel、KV tensor、原生 selector 三方法、评分公式或队列系数。0.6.1 的 API identity 优化只有这次重启后才加载；CPU 微基准与少量 smoke profile 仍不能代替净收益主测。

## 5. 后续投入顺序

| 优先级 | 投入 | 进入下一步的依据 |
| --- | --- | --- |
| P0 | 修复目录可见性，审计旧试验，跨 TTL 验收 | 已验证流不再定时遗忘；真实 cached 与声明差距可解释 |
| P1 | 同一个 8K trace 做新 A3 诊断 trial | 看可见性/分配/延迟是否变化；不用旧 A0 单 seed 宣称新版本净收益 |
| P2 | 代表性的 32K/64K 会话、长文档、agent 共享上下文，先 exact shadow | 确认原生派发下持续存在 rank 间差异，观测漏报已受控 |
| P3 | 校准批处理竞争与剩余工作估计，再优化受负载约束的亲和 | 证据表明亲和收益被 holder 的真实等待/竞争抵消；不能随意把 1ms 改成任意常数 |
| P4 | A0/A3，必要时 A4，至少 5 seeds、逐 trial 重启、升载找拐点 | 以 P99 TTFT、预声明 SLO goodput、失败率与总 CPU/内存评估净收益 |

32K 热冷 oracle 说明重算可昂贵，但只是机会的幅度。它不是“真实业务经常单 rank 热”的证明，也不能把空闲收益直接乘到高负载下。新的 workload 应来自实际会话到达/复用间隔/工作集；合成场景要明确参数，不能靠永久阻止原生复制制造业务收益。

目前优先把已实现的 HBM 单机路径做对并解释清楚。CPU tier、tensor 迁移、跨地域和大规模压缩索引暂不优先扩展；native 的既有功能验收继续有效，但当前瓶颈证据首先指向目录生命周期和负载估计。

本轮请先反馈 `A3_visibility_audit_v062.json`、`inprocess_active_smoke_v062.json`、`metadata_lease_v062.json`、`inprocess_profile_v062.json` 与 `identity_v062.json` 摘要。旧 A3 的负面结果完整保留；本修复的实机效果尚待这轮验收，不预先承诺能超过 A0。
