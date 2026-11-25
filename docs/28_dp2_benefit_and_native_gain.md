# 0.14.0：保留高复用收益、相对原生准入与 BF16 最小业务验证

后续结果：V8 防退化未通过，BF16 已有两次无收益配对。本页保留实验定义，当前执行 [0.15 因果诊断](29_capacity_and_execution_controls.md)，不再重复普通 BF16 配对或扫 gate 参数。

## 1. 结果审核与现状

本轮六臂的请求数×512/耗时与吞吐吻合，平均 TTFT+511×平均 TPOT 与平均 E2E 在汇总舍入精度内一致，rank 请求数也分别合计 228/233/190；用户报告全部零失败、计数结清。补充确认六臂均为 0814338、max_model_len=262144、lookup trace=1、group/checkpoint trace=0、semantic retention revision 2、native 替换、各自独立重启。原始产物在服务器，本次是汇总和源码机制审核，开发端未代跑 NPU。不同 epoch 的耗时接近不能单独测出 trace 的净开销。

| W8A8 DP2×TP4，V5 对同条件 native | 输出吞吐变化 | TTFT P99 | E2E P99 | 真实 token 命中 |
| --- | ---: | ---: | ---: | --- |
| 80% | +145.1% | −28.4% | −47.5% | 12.64%→71.30% |
| 50% | −2.6% | +7.3% | +8.3% | 7.24%→5.89% |
| 30% | −0.5% | −4.1% | +4.4% | 7.37%→9.25% |

80% 已有很强的单轮方向性证据：吞吐约 2.45×、声明 142/143 兑现。额外复用降低 prefill 重算与混合阶段竞争，也能解释 TPOT/E2E 改善。它在相对吞吐上高于此前 9B V5 的单轮 +60.2%，但 393.2 与 9B 的绝对 token/s 不能直接类比，两者模型、精度和拓扑不同。论文跨区 P99 比值仍不是本机吞吐承诺。

拓扑变更把池与服务速度同时改变：1238/330≈3.75 每实例，两个实例对四个实例的整机无共享名义容量约增 1.88×，β 从 0.2377 降到约 0.12991。旧 DP4 对新 DP2 的差值不是纯路由收益；同 DP2 的 native/V5 对照才用于路由评估。报告中的模型/KV GiB 原始日志需保留“每 NPU worker”与“逻辑 DP 实例”的口径，不把 TP 内各卡显存相加后再重复计数。

50% 并未取得正收益，尾部退化也不能只凭单次吞吐差距小就一概称为噪声。“50%”是文件标签，不等于本模型的真实可复用 token 上界。rank 请求量/平均 decode 均衡不代表逐请求冷热相同，也不证明工作量均衡。要区分没有机会、候选声明落空、以及无缓存增量时仍覆盖原生，先审已有 journal，不从三份不同分布的文件拟合一个通用命中阈值。

50% 补充证据：229 个已分类决策中 221 全冷、8 部分热、0 全热，另 4 个请求未进入该分类。全冷占已分类的 96.5%（占全部 233 请求的 94.8%），不是 97.5%。8 个正声明中 7 个首次 lookup 为零、只有 1 个兑现；首次实际正 lookup 为 14/233，抢占 4 次。当前目录机会很少且声明多失效，但目录全冷不能证明文本无共享，7/8 落空也不能排除等待期间驻留变化。实际命中仍高于目录正声明数，需区分派发快照、引擎首次查询和最终反馈。

因此不以“换 gate 后必然获得 50% 收益”为目标承诺。先查 221 个零声明中有多少仍覆盖原生；若多，V8 是有依据的防退化候选。若少，则收益瓶颈在可用状态。后续仅在短诊断中核对该文件真实 token 共同前缀及可复用 checkpoint 端点、按 API→lookup 时长分层看声明落空；必要时沿用 docs/26 的即时/空等/填充探针和 group trace，不能靠放宽目录声明创造不存在的 checkpoint。不同模型/block_size 的差异须以真实 token 边界核对。

## 2. BF16 尚不能因容量被判定无收益

BF16 DP2×TP4 已启动，池 846 块，约 16/实例的无共享名义容量。它低于 W8A8 TP4，但每实例仍为旧 W8A8 TP2 的约 2.56×、整机名义容量约 1.28×。W8A8 总名义约 47<C64 也能取得大收益，因此不能以 BF16 总约 32<C64 推出“性能线没有价值”。共享改变实际物理需求，闭环 C64 包含等待。

BF16 是否追平 9B 的相对收益，当前没有业务对照证据。应相对 BF16 自己的 native 衡量吞吐与尾部，而非对齐 9B 绝对 token/s。先做最小 80% 配对，读取真实命中与实际非对称机会；不能复用 W8A8 β，也不能据较小池直接拒绝测试。该判断不承诺 BF16 一定优于 W8A8。

## 3. 已实施 V8：原生相对净收益准入

V5、默认配置及旧 canonical fingerprint 不变。新增默认关闭的 affinity_native_gain_guard，只用于 API 内 active、legacy、exact、共享 β、first_token；不与 V7 压力 guard 或 completion 叠加。

仍先由 V5 联合评分推荐 rank，再读取已存在的原生 selector 只读预览。只有同时满足以下条件才强制定向：

1. 推荐 rank 与原生不同；
2. belief-adjusted 匹配量比原生更多；
3. 不含容量价格 λ 的单请求估算成本更低。

估算为 `network + Q + service + β×(L−belief×match) + reload`。λ 表示全局重复计算价格，不作为该请求实际节省时间的乘数。相同/全冷缓存时保留原生选择；无原生预览时安全回退；原 selector 始终只执行一次并拥有请求登记、finish/abort 结算。没有新模型训练、在线 β 学习、工作负载阈值或数据集硬编码。

该 gate 不能修复错误的 Q 估计或缺失缓存。首要目标是减少缺乏增量证据的改派，先消除 50% 退化，再追求正收益。它也可能拒绝对全局吞吐有帮助的容量价格选择，因此不直接替换 80% V5。V7 仍为独立的压力分支，若旧日志明确显示压力覆盖是主项，再单独评估。

## 4. W8A8 先只读审核 50%，再跑一个候选

```bash
git pull --ff-only origin main
python -m pip install -e '.[test]'
pytest -q
python scripts/audit_native_gain.py \
  --config configs/qwen27b_dp2_tp4_v5.local.json \
  --journal /本轮hit50_V5实际journal路径.jsonl \
  --output results/27b/hit50_native_gain_audit_v0140.json

python scripts/configure_native_gain.py \
  --config configs/qwen27b_dp2_tp4_v5.local.json \
  --output configs/qwen27b_w8a8_dp2_tp4_v8.local.json
```

审核器要求 journal 的唯一 API epoch 和 config SHA 与输入 V5 匹配，不修改文件。报告各 gate 的请求数、现有改派数、有效实际反馈/声明不足、估算净节省与原生压力覆盖；缺证据单列。它只重算旧快照，不能预测改派后未来队列/缓存，拒绝数不等于预期收益。

若主要是 no_native_cache_advantage/no_native_latency_advantage 且当前确实改派，可在原 50% 文件新跑一次 V8。若几乎无可改变请求，或绝大多数正声明已因驻留失败，先反馈审核摘要，不花一次新试验追逐无支持的 gate。

沿用 W8A8 DP2×TP4 的已验证部署变量和 semantic retention；`KVCOMPASS_CACHE_REPLACEMENT=native`，保持 `KVCOMPASS_TRACE_CACHE_LOOKUPS=1`、`KVCOMPASS_TRACE_CACHE_GROUPS=0`、`KVCOMPASS_TRACE_CHECKPOINTS=0`，`KVCOMPASS_INPROCESS_CONFIG` 指向 V8，新 log/status/OUTPUT_DIR，完整重启后 `serve_active.sh`。保持原 AISBench 原文件/顺序、输入口径、512、C64、warmup=0、一次尝试；`--dp 2 --npu_num 8`。

复用 `outputs/hit50_27b_dp2tp4_native_t01/` 与旧 V5 作为已冻结参照，不重跑 W8A8 native。候选需看输出吞吐与 TTFT/TPOT/E2E 各自的均值/P50/P95/P99、缓存/抢占、实际输出和失败，不能用回退多或 rank 均衡当作收益。若接近 native 而未改善，说明 gate 达到防退化目的，不能称为正收益；若仍无缓存机会，不再扫描 β/λ 来追求不存在的增益。

收益有希望时再只重复候选，必要时检查 80% 保留性。80% 可先用原 V5 单独重复一次验证候选自身波动；原 native 基线继续固定，其方差未知，不由一份固定分母生成虚假的 CI。0.13 reuse_priority 即使已过功能 gate，业务效果仍未验证，本轮不叠加。

## 5. BF16 利用当前已启动后端先完成校准

当前 BF16 后端可用于独立校准；完成后正式 native/V5 两臂各完整重启，校准流量不混入性能 epoch。以下 log 取此前 BF16 实际启动文件，若名称不同使用真实路径。

```bash
python scripts/configure_from_log.py \
  --config configs/dp4_tp2.json --log logs/27b_bf16_dp2_tp4.backend.log \
  --workers 2 --served-model qwen3.8 \
  --namespace 'Qwen3.8-27B:weights-v1:bf16:dp2:tp4:template-v1' \
  --output configs/qwen27b_bf16_dp2_tp4_affinity.local.json
python scripts/calibrate_prefill.py \
  --config configs/qwen27b_bf16_dp2_tp4_affinity.local.json \
  --lengths 8192,16384,32768,40960,49152 --repeats 3 \
  --output configs/qwen27b_bf16_dp2_tp4_calibrated.local.json \
  --measurements results/27b/bf16_dp2_tp4_beta_v0140.json
python scripts/configure_shared_beta.py \
  --config configs/qwen27b_bf16_dp2_tp4_calibrated.local.json \
  --output configs/qwen27b_bf16_dp2_tp4_v5.local.json
```

原生臂：`MODEL_PATH=/softwarePlatform/models_directory/Qwen3.8-27B/`，unset QUANTIZATION，DP_SIZE=2、TP_SIZE=4，原长度/graph/batch/seq/利用率；KVCOMPASS_INPROCESS_MODE=off、KVCOMPASS_OBSERVE_EVENTS=1、KVCOMPASS_HYBRID_RETENTION=semantic、KVCOMPASS_CACHE_REPLACEMENT=native，lookup trace=1、group/checkpoint trace=0，使用 `serve_backend.sh`。V5 臂：同条件，KVCOMPASS_INPROCESS_CONFIG 指向 BF16 V5，使用 `serve_active.sh`。首轮仅原 80% 文件，512、C64、warmup=0，不跑 V8、不改 max_model_len、不叠加资源调优。新 BF16 native 只建立一次后固定。

若 BF16 有真实复用增量却吞吐未改善，再看 TPOT、混合阶段与排队；若缓存仍快速翻转，再独立评估内存/graph 配置或已实现的替换候选，每次改变一项并读取真实池。若仍无稳定收益，保留结论，不把更大模型的绝对吞吐强行对齐 9B。正式任务精度需要带业务标注的数据，空 answer 的性能文件或文本摘要不能替代准确率。

## 6. 最小反馈

优先给出 50% 旧日志审核各 gate 的 current_overrode_native/有效反馈/声明不足，以及 BF16 β；再反馈已执行的 V8 或 BF16 配对完整 AISBench 指标、claim/first lookup、逐 rank 阶段/压力、配置与 trace 条件、计数结清/错误。全部原始产物留服务器，不提交日志、PID 表、数据正文或生成报告。当前开发端只验证 CPU 逻辑与原生生命周期，尚未代跑新 NPU 试验。
