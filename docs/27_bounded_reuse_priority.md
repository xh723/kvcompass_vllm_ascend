# 0.13.0：有界复用优先替换候选

后续进展：W8A8 DP2×TP4 在 native 替换下已恢复高复用收益，本候选业务测试暂缓；当前执行 [0.14 计划](28_dp2_benefit_and_native_gain.md)，不同时叠加两项策略。本页保留为独立替换实验操作说明。

## 1. 本轮判断

0.12 功能验证显示：相同 prompt 可命中 40,320，识别新分叉后可命中 33,152；120s 空等不丢失，8 个不相交 filler 后 C 命中为 0。用户进一步确认三组 junction hash 在 filler 分配窗口被撤销，支持本功能场景中的驻留/替换失效。四请求与十四请求在同一 epoch，合计十八，不是十四。after_fill 重放的是 C；A 端点在填充后未测。slot 的 null/allowed 是发布路径 metadata，不是查询时对实际 map 的独立探测。

这些证据排除了“此形态完全不能生成/复用 Mamba 状态”的解释。不能推广为所有输入和精度均无缺陷、业务中所有声明必然过期或容量是唯一原因。330 是全组共享的物理块池计数，null 块也占一块；`330×896` 不是纯 token 容量，活跃状态、缓存页和组共享需分别记账。当前 group-aware 容量仍用于无共享情景估算。

27B 的更高权重占用、每页状态成本与工作负载共同压缩可驻留前缀，长等待又拉大 API 观察与引擎查询间隔。真实共同缓存不足使缓存选路很难增加跳过的 prefill。调 beta 不会增加已丢失的状态。此次先保持模型、DP/TP 和物理池不变，改善一次性冷文档对已复用前缀的冲刷；若活跃工作集本身耗尽物理池，再推进独立容量/拓扑方案。

## 2. 候选实现及边界

`KVCOMPASS_CACHE_REPLACEMENT=reuse_priority` 默认关闭，`native` 保持原队列和调用。只支持已审查的 standalone、非 speculative、同一 HBM pool 的 full+Mamba align；在首次调度前检查 14 个真实 BlockPool/FreeKVCacheBlockQueue 方法 AST，全部通过才安装实例级队列适配，不修改安装文件、张量、权重或算子。

- 原 BlockPool.touch 成功执行后，仅将非 null、实际有 hash 的块提升优先级。它来自原生缓存命中使用路径，不能由 KVCompass 声明触发。所有参与组都可提升，因此不只保护 Mamba 而遗失必要 full 链。
- 原生双向链表形成 regular/priority 两队列。新冷块留在 regular，已复用块释放后进 priority。两队列内部保持原有顺序，先从 regular 取；不足时直接取 priority。没有增加引用计数、pin、拒绝冷请求或隐藏 free capacity。
- 跟踪上限为 `max(1, floor((num_gpu_blocks−1)×fraction))`，默认 fraction=0.2，允许 (0,0.5]。330 块时上限 65，包含 active 与 free 的提升条目。超限按提升 recency 降级，不保证任何家族被永久保留；无法容纳的长链、无真实命中的启动阶段或高活跃压力仍可能无收益。
- hash 失效会移除对应优先级；成功 reset 清空优先级；原始 refcount、缓存 map、回收回调和总 free 数仍由原 BlockPool 管理。模式 native 不安装适配。回退需要完整重启并设 native；路由 disable marker 只影响路由，不撤销后端缓存策略。

这是本项目新的缓存替换实验，不是原论文路由算法的逐字复现。改善后端缓存与 KVCompass 路由的收益必须分开。候选尚未经过本轮 NPU 验证，不提前承诺恢复 9B 或论文中的收益比例。

CPU 回归执行固定原生链表和 BlockPool：330 块、48 个已复用 full/state 物理块、8 轮 48 块冷填充；native 丢失该集合，候选保留。还验证所有 free 块可一次分配、共享引用、null padding、降级、失效、reset、回收回调、cursor 和 2,000 次随机生命周期操作。这是符号块机制验证，不是 NPU 性能结果。

## 3. 先跑一次十四请求功能 gate

旧 native 功能 epoch 已有，不重跑。新 epoch 只运行一次带 idle/fill 的探针，其前四步已覆盖即时功能，无需另跑四请求。

```bash
git pull --ff-only origin main
python -m pip install -e '.[test]'
pytest -q
python scripts/preflight.py \
  --model /softwarePlatform/models_directory/Qwen3.8-27B-w8a8/ \
  --output results/27b/replacement_preflight_v0130.json
```

确认 retention_source_contract revision=2/8 项通过，以及 replacement_source_contract revision=1/14 项通过。随后按既有运维方式完整停止旧 API/EngineCore。沿用 [0.11 的原模型/graph/DP/TP 部署变量](25_semantic_checkpoint_repair.md)，不改变物理池参数，再设置：

```bash
unset VLLM_PREFIX_CACHE_RETENTION_INTERVAL
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_HYBRID_RETENTION=semantic
export KVCOMPASS_CACHE_REPLACEMENT=reuse_priority
export KVCOMPASS_CACHE_PROTECTED_FRACTION=0.2
export KVCOMPASS_TRACE_CACHE_LOOKUPS=1
export KVCOMPASS_TRACE_CACHE_GROUPS=1
export KVCOMPASS_TRACE_CHECKPOINTS=1
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/qwen27b_dp4_tp2_v5.local.json"
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/reuse_priority_functional_v0130.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/reuse_priority_functional_v0130.status.json"
setsid nohup bash scripts/serve_shadow.sh > logs/reuse_priority_functional_v0130.backend.log 2>&1 < /dev/null &
```

四 rank 的 layout 应为 retention effective_after=0，cache_replacement.enabled=true、policy=reuse_priority、protected_fraction=0.2、audit 共 14 项。读取实际 num_gpu_blocks 与 protected_capacity，不硬编码必须 330/65；若物理池与旧 epoch 不同，要单列，不能把增容效果归因替换。

```bash
python scripts/probe_hybrid_checkpoint.py \
  --model qwen3.8 --rank 2 --workers 4 --families 1 \
  --junction-tokens 32768 --output-tokens 512 \
  --idle-seconds 120 --filler-requests 8 \
  --layout-log logs/reuse_priority_functional_v0130.backend.log \
  --journal logs/reuse_priority_functional_v0130.jsonl \
  --status-file logs/reuse_priority_functional_v0130.status.json \
  --output results/27b/reuse_priority_functional_v0130.json

python scripts/audit_cache_pressure.py \
  --layout-log logs/reuse_priority_functional_v0130.backend.log \
  --journal logs/reuse_priority_functional_v0130.jsonl \
  --status logs/reuse_priority_functional_v0130.status.json \
  --checkpoint-probe results/27b/reuse_priority_functional_v0130.json \
  --checkpoint-target after_fill_C \
  --workers 4 --prompt-tokens 40321 --output-tokens 512 --concurrency 1 \
  --output results/27b/reuse_priority_functional_audit_v0130.json
```

Gate：protocol_valid=true、immediate_mechanism_recovered=true、residency_preserved=true，十四次派发/完成结清；after_fill_C 至少命中该家族 junction（预期 33,152），不要求自身整串端点一定保留。不能仅凭旧 mechanism_recovered=true 判定抗填充成功。退出码 0 仍只验证协议。

审计现在以 after_fill_C 查询为边界，`hash_unpublication_observed_before_target_lookup` 才用于解释填充窗口；默认 target=C 的旧字段不代表填充后情况。检查 latest_replacement_by_rank：protected_tracking_entries≤protected_capacity，total_free=regular_free+protected_free，空闲结算预期 total_free=num_gpu_blocks−1。priority_fallback_allocations>0 表示原生实际用了优先队列，不是拒绝请求；记录其量。无 trace error/limit，无 rank/time mismatch。

探针同时对生成文本作流式 SHA256，比较 A/replay、C/idle、C/after_fill；不保存正文。输出摘要相同是确定采样下的一致性信号，不代替业务标注精度；出现差异先保留真实结果，核查数值/批调度条件，不能直接归因为缓存损坏。

## 4. Gate 通过后的最小业务验证

先关闭三项详细 trace，保持其他条件和替换比例不变。在原 80% 文件、512、C64 上做一份新条件的原生 R0（mode=off、OBSERVE_EVENTS=1、semantic、reuse_priority）和一份 V5 active（同缓存策略及实测 27B 配置），各完整重启。继续服务器已有 AISBench/aisbench_auto_tools_prefix、原文件/顺序、warmup=0、单次尝试。

旧 A0 原样保留，不因代码迭代重跑。R0 只为新缓存策略建立一次后固定；旧 A0→新 R0 是后端策略变化，新 R0→同策略 V5 才是本条件下路由增量。默认 native 和改后端的 reuse_priority 不混作相同部署条件。

完整报告实际 input/output、cached token 与非零请求、抢占/usage 时序、Output Token Throughput、RPS、TTFT/TPOT/E2E 的均值/P50/P95/P99、失败和输出质量。约 1%–2% 的单轮差距不作稳定收益；有希望的候选再做独立重复，不一开始扩展六臂。80% 无明确方向前暂停 hit30/hit50 与 V7。

若功能 gate 通过而业务仍无收益：先看真实命中是否仍稀少（无法形成提升集合）或活跃请求是否频繁消耗 priority（物理池不足），再决定容量分支，不直接扩大 fraction。若首次功能 gate 就无法保住端点，按目标窗口中的撤销与 priority fallback 记录定位，不盲调路由。

## 5. 容量分支与反馈

若有效工作集仍超过可用池，独立评估同 W8A8 权重的 DP2×TP4，或单项 graph/模型长度/seq cap 配置。每次读取真实全组池与每组物理页、dtype、实际空闲与活跃量，再为该部署条件建立一次原生基线；正式客户端仍 C64。更多 TP 不保证缓存或吞吐提高，减少副本与增加 TP 通信的代价必须实测。降低 max_num_seqs 也不能承诺等待降为秒级。

本轮先反馈功能 JSON 与 audit 摘要：四 rank 启用/池大小/预算、十四请求计数、即时/空等/填充后三类命中、B/junction 至 after_fill 的撤销、最新队列快照、priority fallback、输出摘要一致性、trace/rank/time 错误。生成报告留服务器，不提交业务数据、日志或 PID 表。
