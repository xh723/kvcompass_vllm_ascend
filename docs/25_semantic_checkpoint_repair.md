# 0.11.1：混合 coordinator 契约与 checkpoint 保留修复

该修复已由服务器确认四 rank 生效，实际命中仍约 3.07%。不要重复本页业务诊断，下一步按 [0.12 checkpoint 因果诊断](26_checkpoint_causality.md) 隔离状态端点与撤销时序；以下保留修复机制与原操作条件。

0.11.0 在赋值前拒绝，未改变四个 rank 的保留策略，也未产生新的 AISBench trial。原因是开发端误将基类 `KVCacheCoordinator.cache_blocks` 当作混合部署的实际绑定方法，静态预检查和原测试夹具都漏掉了 hybrid 覆盖。本版修正这处适配与测试缺陷，继续使用运行时桥接，不要求修改服务器安装源码。既有失败启动日志保留，以下新日志使用 t02，避免覆盖；这不表示已经执行第二个有效 trial。

## 1. 已确认的失效机制与结论边界

0.10 shadow 的 228 请求完整，真实命中约 1.74%，与固定原生基线一致。16 个 API 正声明在首次 engine lookup 全部未兑现，查缓存延迟中位数 108s。核心失效链是：**缺少全组一致的可用前缀 → 长 prefill 重算 → 等待加长 → 派发快照更难在执行时兑现**。继续调 beta/V6 或扩大 active 比例不能生成已经不存在的状态。

同时纠正三点：

- `shared_prefix_boundary` 是最长单组命中形成的提示，不是所有组都已有约 40K 的共同状态。它与 cached 不同，证明有组间不一致，尚不能单凭此字段断言状态生成 kernel 有 bug。新分组 trace 观察原 coordinator 已调用的 finder，不额外查询。
- 6.23 的容量是指定长度、无共享的名义资源折算。客户端 C64 含等待，是闭环窗口；64/25 不是系统不稳定的证明。下调 engine max_num_seqs 可能只改变等待位置/运行批量，甚至降低吞吐，不能承诺排队降至秒级。本轮不把 128 直接改为 6。
- BlockStored/Removed 事件可以批量携带不同数量的 hash，并可重报同一前缀，11,168 与 17,361 不能直接换算为“驱逐超过存储 55%”。新状态按 rank/group 分别记录 hash 观察数，仍不称为唯一物理块的驱逐率。

108s 不是 metadata TTL=120 被触发的证明。健康流的 metadata lease 会续期，派发快照失效与目录周期遗忘不同。只有同一请求的实际查询记录、缓存移除证据才能继续定位。

## 2. 本轮确认并修复的代码缺陷

服务器已确认 `vllm.envs` 未注册旧 retention 环境属性，Ascend patch 却仍读取：

```python
self.retention_interval = getattr(envs_vllm, "VLLM_PREFIX_CACHE_RETENTION_INTERVAL", None)
```

OS export 不会自动在此模块注册属性，所以这条链路得到 None。正确来源是已解析的 KVCacheConfig：

```python
self.retention_interval = kv_cache_config.prefix_cache_retention_interval
```

固定上游的配置默认 0，表示只保留语义 checkpoint（可重放尾部及已发现的共享 junction）；None 表示密集保留，而非关闭缓存。原始 `BlockPool.free_blocks()` 优先复用无 hash 的临时块，把有 hash 的块留在 LRU 队列尾部；密集缓存中间状态可能令低价值 checkpoint 与真正复用端点争夺较小的 free pool。源码执行回归覆盖了 mask、共享 junction、full-attention 不变以及这条 free-queue 差异。

这是已确认的配置传递缺陷；它对 27B 退化的贡献仍需实机单变量验证，不能提前宣布它解释全部损失。修复不会增加物理 KV 池，也不生成原 kernel 未计算的状态。

项目提供两种替代交付，当前优先第一种：

1. **可选运行时桥接**：`KVCOMPASS_HYBRID_RETENTION=semantic`。在 engine 调度开始前核对配置值与 resolved 值均为 0、实际 coordinator 为 None，再核查固定 v0.30 的 cache/mask/free 方法 AST，最后只把该实例的 retention 设为 0。只支持当前 standalone、非 speculative、full+Mamba align；不改变张量、算子、权重或原安装文件。默认 observe 只记录，不改变策略。
2. [Ascend 配置读取补丁](../patches/ascend_resolved_retention.patch)。一处行为修复并移除无用的旧 env import，已在提供源码的临时副本校验应用，原 checkout 未改动。长期可在对应 Ascend 源码修复后重新构建；不要靠注册已淘汰的 env 属性恢复旋钮。该方式与桥接择一，已正确读取配置时桥接会报告 applied=false。

### 混合路径的语义审查与 revision=2

Ascend 子类继承 `HybridKVCacheCoordinator.cache_blocks`。它先通过 `_align_cacheable` 限制可发布长度：粗粒度路径向下对齐 scheduler block，partial-hit 路径保持原长度；再把原有 `retention_interval` 和继承的 `get_replay_boundaries` 结果传给各 manager。因此保留配置的传递语义一致，但可发布长度与基类不同，不能用基类 hash 作为等价替代。

revision=2 独立固定 hybrid cache（完整 AST `d1985bdebd22fc210e80df3c409854140967fed7cca13cfb6af2b35e1bb5d4c2`）、`_align_cacheable`、继承的 replay、SingleType admission、Mamba cache/mask/partial-tail、free-queue 共 8 个方法。静态检查也覆盖这 8 项；运行时继续核查实际绑定方法，漂移时输出方法名、文件、预期与实际 digest，并在赋值前拒绝，不加入宽松通配或放行未知实现。

CPU 回归在类作用域编译固定方法，保留真正的 `super()` 调用，执行 hybrid → Mamba → SingleType 的 admission 链；覆盖分块 prefill、共享 junction、整块 prompt 的末 token 重算、粗/细对齐，以及保留策略为 0 时临时 checkpoint 只留 request-local 的分支。未执行 NPU 状态生成，不能据此声称内核精度或收益通过。

## 3. 下一次只做一个 80% 修复诊断

不改数据、C64、512 输出、DP/TP、max_num_seqs、max_model_len、graph、量化或 beta；不启动 V7。所有旧 A0/9B 产物保留。更新安装并运行 pytest，然后按既有运维方式完整停止 API 和 EngineCore。

```bash
git pull --ff-only origin main
python -m pip install -e '.[test]'
pytest -q
python scripts/preflight.py \
  --model /softwarePlatform/models_directory/Qwen3.8-27B-w8a8/ \
  --output results/27b/retention_precheck_v0111.json
```

先确认 preflight 的 `retention_source_contract.contract_revision=2`、`matches_pinned_contract=true`，methods 共 8 项，且 coordinator.cache_blocks.source_owner 是 HybridKVCacheCoordinator.cache_blocks。这是不加载模型的源文件检查，不代替平台 patch 加载后的实际绑定检查；若源码预检失败先提供差异，不启动模型。然后完整停止旧后端，再设置：

```bash
export MODEL_PATH=/softwarePlatform/models_directory/Qwen3.8-27B-w8a8/
export SERVED_MODEL_NAME=qwen3.8
export QUANTIZATION=ascend
export DP_SIZE=4 TP_SIZE=2
export MAX_MODEL_LEN=262144
export MAX_NUM_BATCHED_TOKENS=4096 MAX_NUM_SEQS=128
export GPU_MEMORY_UTILIZATION=0.9 EXECUTION_MODE=graph
unset COMPILATION_CONFIG
unset VLLM_PREFIX_CACHE_RETENTION_INTERVAL
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_HYBRID_RETENTION=semantic
export KVCOMPASS_TRACE_CACHE_LOOKUPS=1
export KVCOMPASS_TRACE_CACHE_GROUPS=1
export KVCOMPASS_MAX_QUERY_CUTS=512
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/qwen27b_dp4_tp2_v5.local.json"
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/hit80_27b_semantic_shadow_t02.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/hit80_27b_semantic_shadow_t02.status.json"
setsid nohup bash scripts/serve_shadow.sh > logs/hit80_27b_semantic_shadow_t02.backend.log 2>&1 < /dev/null &
```

先检查启动 layout 的 checkpoint_retention：采用运行时桥接时，四 rank 应为 contract_revision=2、configured_interval=resolved_interval=0、effective_before=null、effective_after=0、applied=true；audit 中 coordinator.cache_blocks.bound_qualname 为 HybridKVCacheCoordinator.cache_blocks、coordinator.get_replay_boundaries.bound_qualname 为 KVCacheCoordinator.get_replay_boundaries。未应用源码补丁却 already_honored/applied=false 时，没有发生预期策略改变，不把相同条件重复登记为修复对照；若已应用源码补丁，before=after=0/applied=false 表示无需桥接，按实际源码版本标记修复条件。源码不匹配会拒绝 opt-in 修复，保留完整异常供适配，不能删掉 guard 冒充通过。

接着使用服务器现有 AISBench 和原 80% 文件，新 OUTPUT_DIR，32K 目标/实际长度完整报告、512、C64、stream、warmup=0、retry=1、repeat=1。不要在这个 epoch 先做 smoke/定向预热。该 trial 验证缓存行为，新增 group trace 不作为正式时延净收益证据。

待 journal/tracking 结清后保存 final status/metrics，运行：

```bash
python scripts/audit_cache_pressure.py \
  --layout-log logs/hit80_27b_semantic_shadow_t02.backend.log \
  --journal logs/hit80_27b_semantic_shadow_t02.jsonl \
  --status logs/hit80_27b_semantic_shadow_t02.status.json \
  --metrics-before /本次OUTPUT_DIR/metrics.before.prom \
  --metrics-after /本次OUTPUT_DIR/metrics.after.prom \
  --workers 4 --prompt-tokens 40864 --output-tokens 512 --concurrency 64 \
  --output results/27b/hit80_semantic_shadow_v0111_audit.json
```

反馈 checkpoint_retention、真实 token 命中率/非零请求数、API→lookup 分布、claim 兑现、group_finder_calls、full_positive_checkpoint_zero_requests、逐 group 的 stored/removed hash 观察，以及 AISBench 全指标。rank mismatch/坏时钟/异常/失败均须单列。group_ids=[1,2,3] 的 finder 是三个组的共同查询，不是三份独立 oracle；事件仍会抑制不变的重试，observations 不等于全部 lookup attempts。

## 4. 后续投入分支

恢复目标分三层，不用启动成功代替收益：第一层是修复实际施加、无错误/计数遗漏，真实 token 命中与 full/Mamba 一致性相对旧 1.74% 诊断有改善；第二层是关闭 trace 后，27B KV 路由相对同缓存策略原生 R0 的 Output Token Throughput 提升，同时分别检查 TTFT/TPOT/E2E 的均值与 P50/P90/P95/P99、失败和输出长度；第三层才是多次独立 epoch 的重复性与业务 SLO goodput。AISBench 原始语料、512、C64 保持不变。若第一层无改善，不立即扩大 active 比例。

9B V5 曾报告 80% 吞吐 +60.2%、30% +8.2%，但 30% TTFT/TPOT P99 仍退化，这不是所有指标均已达到的成熟目标。27B 的目标应是相对它自己匹配原生条件的收益比例与尾部控制，不是达到 9B 的绝对 token/s。论文的三洲 14-worker 实机与 64-worker 跨区模拟不同于本机四 worker，不能将其中 P99 TTFT 倍数当作本机吞吐承诺；WAN/DRAM/完整复制尚未复现。先恢复本地可用缓存，再验证联合选路的净价值。

- 若配置确已修复，真实命中与 checkpoint 一致性明显改善，再关闭两项 trace，以相同语义保留策略评估原生 R0 与 KV 路由。旧 A0 留作旧 backend 条件参考；R0 是变更缓存策略后的新条件基线，只新增一次后固定，不因后续 KV 修改重跑。原生 checkpoint 修复带来的收益与 KVCompass 选路收益分别报告。
- 若仍是 full finder 正命中、Mamba bundle 为零，聚焦对应组的 checkpoint 产生/保留时序；若 full 组也普遍丢失，则容量/替换是更直接限制。不能仅用公共边界 hint 指认某个 kernel。
- 若共享状态依旧留不住，再独立评估同一 W8A8 权重的 DP2×TP4 或经测量的内存/graph 配置。它们改变物理资源条件，先读取新 pool/容量，再做该条件自己的原生对照；客户端保持 C64。缩小 max_num_seqs 是可测候选，不能作为已证明的排队修复。
- 若接口配置或内核路径不支持这些前提，明确保留“此部署无收益”的结论；不以更多 beta 拟合、V6 长期预留或提高 active 比例代替可用缓存。

开发端仅完成 CPU 源码/协议与临时副本补丁验证，未运行新的 NPU 生成或收益测试。该修复不涉及量化算法；正式精度仍需用同权重同生成条件、带业务标注的数据验证。
