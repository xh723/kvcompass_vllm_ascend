# 0.10.0：27B W8A8 的复用兑现与 KV 压力

该诊断已完成，后续按 [0.11 语义 checkpoint 修复](25_semantic_checkpoint_repair.md) 执行。最长单组边界不是共同可复用前缀，C64/名义槽位也不能直接证明不稳定过载；新手册修正这些解释，并处理已确认的 retention 配置链路缺口。

## 1. 审核结论与原因边界

本轮六臂零失败、配置/计数/生命周期完整，支持“当前 27B 部署未获得整体净收益”。仍有部分单指标改善，不能称为所有指标都变差。V6 没有改善实际复用，暂不继续作为优先候选；没有置信区间，不能把 1%–2% 差距全部归为某一种开销。

补充信息把两类问题分开：30% 有明显抢占和容量压力；80% A0/V5 无抢占，却仍只有约 2%–3% 命中。80% V5 的 53 个正复用声明有 52 个 shortfall，V6 为 42/43。反馈 coverage=1 说明关联完整，不说明目录声明可兑现。不能据此断言“观测无缺陷”，也不能把 80% 归因于持续抢占。

三个需要纠正的解释：

- Mamba/linear attention 可通过状态 checkpoint 复用前缀，并与 full-attention 取共同边界；16/64 层不产生“收益上限四分之一”。见固定上游 [MambaManager](../evidence/upstream_vllm_v0_30_0/vllm/v1/core/single_type_kv_cache_manager.py)。能否在业务共享前缀边界兑现，取决于实际驻留 checkpoint 和实现支持。
- 7–9M 是累计输入，不是同时驻留的独立工作集。上游打印的 token capacity 由最大上下文下的 group-aware concurrency 换算，混合组还包含常数状态页，不能直接线性外推到每个业务长度。见 [容量计算](../evidence/upstream_vllm_v0_30_0/vllm/v1/core/kv_cache_utils.py)。
- KV usage <100% / preemptions=0 不代表没有 APC 驱逐。[BlockPool](../evidence/upstream_vllm_v0_30_0/vllm/v1/core/block_pool.py) 的无引用缓存块可仍在 free queue，分配时会替换缓存；usage 按 free blocks 计算。运行请求抢占、APC 块替换与 checkpoint 不相交是不同问题。

因此当前最明确的是：**可兑现的缓存优势极少，且声明与执行存在差距**。27B 的实测 beta 约 0.2377，相比此前约 0.0699 为 3.4 倍，长 prefill 更重；单位是一个逻辑 TP2 worker 的 ms/token，不应再乘 TP 卡数。C64 下 API 到真正查缓存可能隔很久；派发时的驻留证据不承诺在排队结束后仍有效。

补充核对已纠正：9B 也是 full+3 个 Mamba 组（block 640，各组 8 层），27B 为 block 896、各组 16 层，混合模式本身不是新增差异，更不存在按四分之一统一限幅。模型改变了权重/状态占用、块大小和计算成本，即使启动参数相同，也不是相同缓存条件。9B/27B A0 均带 InspectAsyncScheduler/kv-events，应标注“带观测的原生调度”；不是无插件的纯净基线。冻结结果继续复用，不要求重跑。9B 30% layout 有直接日志，较早 80%/50% 的 layout 来自同代模型与启动配置佐证，证据等级不混用。

## 2. 本轮实现

1. **V7 可选原生压力保护**。原生 [DP selector](../evidence/upstream_vllm_v0_30_0/vllm/v1/engine/core_client.py) 的 score 为 `max(client_count*inflight, waiting+running)`，另加 `waiting*6*max(0,kv_usage-0.5)`。旧 KVCompass queue 未利用该压力项。V7 只读预测原生候选：无额外缓存优势或原生已选中同 rank 时保留原生；若候选有 waiting、usage>0.5 且原生分数更差，也保留原生；其余仍由 KVCompass 联合评分选择有优势的 holder。没有固定请求数 cutoff，也没有把原生分数误当毫秒。
2. **可兑现性诊断**。默认关闭的引擎 trace 记录真实 `get_computed_blocks()` 返回的 cached tokens、共享边界和时间，只调用原方法一次、不重新查组、不改变返回值。按请求关联 API 派发和实际查缓存，区分排队时失效与共同 checkpoint 缺失的候选原因。
3. **容量/指标观测**。启动 layout 记录 page size、checkpoint alignment 和按实际 specs 计算的多上下文容量；同一次 metrics scrape 收集逐 rank KV 峰值采样、preemptions/cache counters，缺失或 reset 不冒充零。离线工具也可读取已有 metrics/status/journal，旧日志缺新字段时明确不可得。

V7 从 V5 派生，保留共享 beta 和 first_token，不混入 V6。默认配置行为及旧 canonical fingerprint 保持不变。所有派发、inflight 和 abort 仍归原 selector；这是减少无效覆盖的可选方案，不承诺创造新的缓存容量或保证 27B 收益。

本轮 30% 的 A0 抢占数实际上高于 V5，所以回退原生也不自动等于减少抢占或超过 V5。V7 必须同时对照固定 A0 和 V5，先完成引擎兑现诊断，不能只凭“保留原生”宣称性能修复。

## 3. 先只读审核已有产物

更新安装、pytest 后，在项目目录运行，路径替换为已保存的对应 trial。下例是旧 80% V5，没有新推理：

```bash
git pull --ff-only origin main
python -m pip install -e '.[test]'
pytest -q
python scripts/audit_cache_pressure.py \
  --layout-log logs/实际80_V5.backend.log \
  --metrics-before /实际80_V5/metrics.before.prom \
  --metrics-after /实际80_V5/metrics.after.prom \
  --journal logs/实际80_V5.jsonl --status /实际80_V5/status.final.json \
  --workers 4 --prompt-tokens 40864 --output-tokens 512 --concurrency 64 \
  --output results/27b/hit80_v5_pressure_audit.json
```

输出保留 shortfall/met 两类的 API→首 token 分布。旧版本没有引擎 lookup/新容量记录时报告 unavailable，不能据此认定不存在延迟/压力。before/after 空闲 usage=0 无法恢复 trial 峰值；仍保留已有后端周期日志的峰值摘要。

## 4. 下一次只做一个诊断 epoch

优先 80%，因为它无/少抢占仍有大量落空声明。保留当前 27B W8A8 DP4×TP2、原数据、512、C64、原 graph/内存/batch 条件；不要降低并发或预热数据来制造命中。完整停止旧 API/EngineCore 后：

```bash
export MODEL_PATH=/softwarePlatform/models_directory/Qwen3.8-27B-w8a8/
export SERVED_MODEL_NAME=qwen3.8
export QUANTIZATION=ascend
export DP_SIZE=4 TP_SIZE=2
export MAX_MODEL_LEN=262144
export MAX_NUM_BATCHED_TOKENS=4096 MAX_NUM_SEQS=128
export GPU_MEMORY_UTILIZATION=0.9 EXECUTION_MODE=graph
unset COMPILATION_CONFIG
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_TRACE_CACHE_LOOKUPS=1
export KVCOMPASS_MAX_QUERY_CUTS=512
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/qwen27b_dp4_tp2_v5.local.json"
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/hit80_27b_lookup_shadow.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/hit80_27b_lookup_shadow.status.json"
setsid nohup bash scripts/serve_shadow.sh > logs/hit80_27b_lookup_shadow.backend.log 2>&1 < /dev/null &
```

运行服务器已有 AISBench，使用原 80% 文件、512 输出、C64、warmup=0、retry=1、repeat=1，新 OUTPUT_DIR。该 epoch 是带 trace 的原生派发诊断，不替代或新增冻结 A0。之后将它的 backend log/metrics/journal/final status 输入上一节工具。

反馈以下摘要即可：实际 layout 新字段/容量、cache_pressure、engine_lookup 的配对数和 rank mismatch、API→lookup 延迟分布、`claimed_but_first_lookup_zero`、`positive_first_lookup_became_zero`、`group_divergence_observations`，以及 claim_fulfillment。日志不含 prompt/token/hash 正文；文件保留服务器，不提交仓库。

判断顺序：

- 如果 lookup 很晚且正命中在重试中消失，优先处理驻留期限/容量与排队；不能只降低索引误差。
- 如果真实查缓存时 `shared_prefix_boundary > cached_tokens`，说明 backend 发现了更长的单组公共前缀但组间未兑现共同边界，重点检查 Mamba checkpoint 保留、block 896 边界和后端状态生成。它不是各组独立命中 oracle，不能由一个计数直接定位某个 kernel。
- 如果 API 声明正命中、很快 lookup 却为零，检查事件与 backend eligibility/清除时序；不能把“目录可见”视为可复用保证。
- 若实际缓存可稳定复用，再评估 V7；若仍无法留存业务前缀，先修缓存/部署条件，暂不跑更多 β 或 V6 消融。

## 5. V7 与容量方案分别验证

V7 已可生成，服务器确认条件后再做收益测试：

```bash
python scripts/configure_native_pressure.py \
  --config configs/qwen27b_dp4_tp2_v5.local.json \
  --output configs/qwen27b_dp4_tp2_v7.local.json
```

之后完整重启，`KVCOMPASS_TRACE_CACHE_LOOKUPS=0`，新日志，使用 `serve_active.sh` 与 V7 配置。按原 AISBench 只新增 80%/30% 各一臂；对照固定 `hit80_27b_A0_t01` / `hit30_27b_A0_t01` 及现有 V5，**不重跑 A0**。V7 status 模式为 `native_pressure`、first_token，profile 的 `active_overrode_higher_kv_pressure` 与 `fallback_native_rank_mismatches` 应为零。回退原因分开报告。active 比例下降本身既不是收益也不是故障，仍按实际 cached、完整 TTFT/TPOT/E2E/输出吞吐和失败率判定。

历史 `smoke_active.py` 验收的是强制 active 的 R3 条件，不能直接用于要求“原生已合理时回退”的 V7 性能 epoch；功能协议由 CPU 原生生命周期回归与本轮 journal/engine 对账检验。正常 benchmark epoch 不运行 smoke/trace/探针。

容量方案另立条件，不与 V7 同时改动：

- 依据 group-aware 容量选择实际可承载的 engine max_num_seqs；客户端仍 C64，排队与运行数分开。结合 actual preemptions、吞吐观察，不能盲定一个全局请求数上限。
- 若评估较小 max_model_len/graph capture 释放空间，启动器新增 `COMPILATION_CONFIG` JSON 透传，省略时原 capture 列表不变。实际 KV 池是否增长必须读取新启动数据，不保证改上限就增加容量。
- 可以独立评估 **同一 W8A8 权重的 DP2×TP4**，减少权重副本、改变 KV 分片；TP 通信和每实例负载也会变化，不保证更快。按实际 layout 重建 namespace、校准和容量，不能将 DP4 的 beta/capacity 拷贝过去。

改变上述 backend/拓扑条件时，各数据集只为新条件建立一次 A0 后固定。仅改 KVCompass 代码继续复用当前 A0，旧 9B 基线保持不变。精度仍需同权重同精度、带标注的业务集；W8A8 名称和性能结果不能代替精度验收。

本轮开发端不具备服务器 NPU 执行能力；压力保护、lookup 观测和容量工具是已实现候选，实际根因与净收益以服务器新证据为准。没有承诺从当前约 3% 命中直接得到论文中的吞吐倍数。
