# 0.12.0：区分分叉状态未产生、保留过滤与发布后撤销

该功能诊断已通过，填充窗口捕获到三组 junction hash 撤销。下一步按 [0.13 有界复用优先替换](27_bounded_reuse_priority.md) 执行，先验证抗填充，再测业务；以下保留原机制和操作条件。0.13 已拆分即时与驻留结果，并可指定 after_fill_C 作为撤销审计边界。

## 1. 审核与结论边界

0.11.1 四 rank 的桥接已生效，不能再以“修复未加载”解释结果。285,824 / 9,316,977 ≈ 3.07%，228 × 512 / 754.2 ≈ 154.8 token/s；平均 TTFT + 511 × 平均 TPOT 与平均 E2E 在汇总精度内相符。约 0.5% 的吞吐差距不足以认定收益；trace 条件也不同于冻结 A0。完整原始产物仍在服务器，本次核实是汇总算术与源码机制，未代跑 NPU。

直接瓶颈仍是执行时很少有全组共同可用前缀。full finder 正命中、Mamba bundle 为零把候选原因收窄到状态端点产生/发布/驻留，但 bundle 不区分具体缺失组，也不等于 kernel 出错。35 个请求是关联记录上的现象，不代表其余请求都有同样的缺失原因。

新提供的 27B 参考配置实际为 `qwen3_5` / `Qwen3_5ForConditionalGeneration`，64 层包含 16 full + 48 linear，`dtype=bfloat16`、`mamba_ssm_dtype=float32`，线性 value/key heads=48/16、head dimensions=128/128、conv kernel=4。它与当前四组布局方向一致；服务别名不是架构名称。W8A8 不能由此推导 recurrent state 也为 int8，权重量化不自动解决状态页压力。参考文件未含实际 W8A8 量化配置，因此增加 preflight 的状态 dtype/conv/MTP 字段采集：服务器应读取 W8A8 目录的真实 config，与 runtime state_dtypes/page bytes 对账，不复制参考文件覆盖量化版本。

`num_prefill_checkpoint_blocks=0`、`prefill_checkpoint_alignment=null` 表示没有额外的块内 prefill checkpoint 路径。粗粒度 align 仍通过 chunk 末端产生状态，并在之后的步骤保留/复制；源码回归在 extra-checkpoint 关闭时仍会停在整块和已知 junction。这两个字段不能单独证明“prefill 没有任何状态”。不要直接把块数改成 1 或强开 fine-grained：布局、分配、算子写入必须共同支持。

保留配置修复也不是万能的：以固定 admission/finder、符号块和无驱逐为例，40,864-token A 的相同重放可命中 40,320；只有前 40,000 相同的新分叉，在密集保留下可用已物化的 39,424 状态，在 semantic=0 下可能为零。新分叉被识别并实际物化后，后继才可复用。这说明必须区分未知分叉与已经学到的分叉，不把 retention 修复视为所有后缀的命中保证。CPU 回归不执行 NPU 状态计算。

本轮采纳所给评审中的机制隔离、样本关联与收益分离建议，不提交原始评审/服务器记录，不重跑 D0/D1 全业务对照来追逐约 1% 差异。

## 2. 已实施内容

- `KVCOMPASS_TRACE_CHECKPOINTS=1` 默认关闭。只包装原实例已经调用的 chunk split、cache_full_blocks、hash 撤销和 allocate_slots，返回原结果，不新增查询/分配，不读取 NPU 张量。记录 chunk 止点、各 Mamba 槽位的 null/保留 mask/hash 签名、撤销与成功分配时刻；不输出 token 正文。每 rank 最多 20,000 条，超限显式记录，超限或观测错误时不作缺失状态结论。
- layout 增加实际 hash/scheduler/hit 粒度、manager 类、诊断 epoch；lookup 增加明确的开始时间。诊断 epoch 创建时刻不是 OS 进程启动时刻。
- 修复旧审计把未配对 lookup 混入 group 统计的缺口：唯一 dispatch/finish、同 API PID、实际 engine PID/epoch、rank、prompt 长度和完整时间窗通过后，所有分组与声明统计才纳入同一集合。重复/孤立/跨进程/完成后记录显式排除。旧日志可以用 layout PID + 请求窗重分析，缺失 layout 或必要字段会留空，不冒充完整关联。多 EngineCore epoch 的拼接日志直接拒绝。
- 新增 `probe_hybrid_checkpoint.py`：A → 原样 replay → 不同后缀 B → 不同后缀 C。显式 rank、真实 tokenizer IDs、精确的共同 token 前缀、无 salt、无自动重试、输出 512，客户端 usage 与 EngineCore feedback 对账。`protocol_valid` 和 `mechanism_recovered` 分开报告，退出码 0 只说明协议有效，不说明机制或性能通过。

这轮交付是消除归因盲区的实现，不宣称已经恢复 27B 性能。原安装文件、权重、算子、KV 池、DP/TP、graph 和路由默认行为均不改变。

## 3. 先只读复核已有 t02，不运行生成

```bash
git pull --ff-only origin main
python -m pip install -e '.[test]'
pytest -q
python scripts/audit_cache_pressure.py \
  --layout-log logs/hit80_27b_semantic_shadow_t02.backend.log \
  --journal logs/hit80_27b_semantic_shadow_t02.jsonl \
  --status logs/hit80_27b_semantic_shadow_t02.status.json \
  --workers 4 --prompt-tokens 40864 --output-tokens 512 --concurrency 64 \
  --output results/27b/hit80_semantic_strict_v0120.json
```

检查 association_revision=2、raw_observations、observations、paired_requests、excluded_observations、claim_first_lookup、group_frames_missing_or_not_invoked。分别报告 lookup 开始前间隔、lookup_us、返回前总间隔；开始前间隔仍包括 IPC/引擎等待，不称为精确纯排队。若排除数非零，先看原因；当前没有证据断言旧试验真的串样。

## 4. 一次独立功能 epoch，四个生成请求起步

这不是业务吞吐比较。用顺序显式 rank 隔离状态产生，生成输出仍为 512；正式收益测试继续原三份数据、AISBench、C64，绝不把本探针替换为正式评测数据。

按已有运维方式完整停止旧 API/EngineCore。沿用 27B W8A8 原启动环境：MODEL_PATH、QUANTIZATION=ascend、DP4/TP2、262144、4096、128、0.9、原 FULL_DECODE_ONLY capture 列表；不改这些条件、不启用 V7、不做 smoke 预热。按 [上一手册](25_semantic_checkpoint_repair.md) 的 MODEL/DP/TP 等 export 后设置：

```bash
unset VLLM_PREFIX_CACHE_RETENTION_INTERVAL
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_HYBRID_RETENTION=semantic
export KVCOMPASS_TRACE_CACHE_LOOKUPS=1
export KVCOMPASS_TRACE_CACHE_GROUPS=1
export KVCOMPASS_TRACE_CHECKPOINTS=1
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/qwen27b_dp4_tp2_v5.local.json"
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/checkpoint_functional_v0120.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/checkpoint_functional_v0120.status.json"
setsid nohup bash scripts/serve_shadow.sh > logs/checkpoint_functional_v0120.backend.log 2>&1 < /dev/null &
```

先核对四 rank retention revision=2 / applied=true / effective_after=0，checkpoint_trace=true；几何应为 coarse common block（预期 hash/scheduler/hit 均 896）。若实际不同，脚本拒绝，反馈几何后适配，不盲按 896 运行。

```bash
python scripts/probe_hybrid_checkpoint.py \
  --model qwen3.8 --rank 2 --workers 4 --families 1 \
  --junction-tokens 32768 --output-tokens 512 \
  --layout-log logs/checkpoint_functional_v0120.backend.log \
  --journal logs/checkpoint_functional_v0120.jsonl \
  --status-file logs/checkpoint_functional_v0120.status.json \
  --output results/27b/checkpoint_functional_v0120.json

python scripts/audit_cache_pressure.py \
  --layout-log logs/checkpoint_functional_v0120.backend.log \
  --journal logs/checkpoint_functional_v0120.jsonl \
  --status logs/checkpoint_functional_v0120.status.json \
  --checkpoint-probe results/27b/checkpoint_functional_v0120.json \
  --workers 4 --prompt-tokens 40321 --output-tokens 512 --concurrency 1 \
  --output results/27b/checkpoint_functional_audit_v0120.json
```

粗粒度 896、4096 budget 下，探针共同前缀选 33,152（避免恰为普通 chunk 止点），默认总 prompt 为 40,321；它是功能诊断长度，不标注为严格 32K。A/replay 相同；A/B/C 的 token LCP 精确到 33,152，后缀首 token 不同。预期 A 冷、replay 明显命中；B 可首次漏掉未知 junction；关键是 B 是否在 junction 停下并发布三组状态，以及 C 是否真正复用。B 已经命中也有效，不要求刻意制造 B=0。

首轮只做上述四请求。若 replay 和 C 都能立即命中，才做空等/填充隔离：在同一独占功能 epoch 用新的输出路径再次运行探针，增加 `--idle-seconds 120 --filler-requests 8`。它使用新家族，先测空等再施加同 rank 的不相交填充。保留所有填充请求，不把重复冷样本伪装成新冷样本；token/s/TTFT 不作为业务收益。

## 5. 根据具体断点修复

| 同 rank 无并发结果 | 下一项实施 |
| --- | --- |
| replay 也为零 | 优先检查尾部状态物化、发布、L−1 与实际 finder 入参；短时空闲下不先归因 C64。 |
| replay 有、B 零、C 有 | 基本路径支持分叉学习。回到原业务确认重复距离、同一模型实际渲染 LCP 上界、共享家族和调度顺序；已知长 full 命中证明部分机会存在，不以文件名 80% 当作 token 上界。若需分词审计，使用实际 AISBench payload/renderer，不臆造 question→messages 转换。 |
| B 没在 junction 停，且槽位为 null | 聚焦实际 Scheduler/Ascend split 与状态物化时机，修 chunk 止点/后端写入接口；先验证功能与精度，不虚设 hash/holder。 |
| B 在 junction 停，slot 非 null 但 allowed=false | 聚焦 replay/junction 传递与 mask；以记录中的具体长度增加回归后改 admission。 |
| B 端点三组已发布、C 前出现 hash 撤销 | 核对同 PID/epoch/签名时序，区分 retention 主动撤销与分配替换；再单变量试保留/池空间。撤销记录不是物理驱逐次数。 |
| B 三组端点曾发布，未捕获撤销，C 却为零 | 不能由未见撤销断言仍驻留；再核对键、L−1、对齐、finder 参数与每组实际 map。当前 metadata 不覆盖所有 alias/reset 路径，也不证明 NPU 状态数值正确。只有命中后生成不一致才进入算子精度定位。 |
| 即时和空等都命中，填充后消失 | 驻留/替换是更强候选；独立评估同权重 DP2×TP4 或单项内存/graph 调整，每项读取真实 pool，客户端正式业务仍 C64。 |

只在真实命中恢复后，关闭三项详细 trace，再验证同缓存策略 R0 与 V5 的额外路由收益；旧 A0 保留，新 backend 条件的 R0 只建立一次后固定。再按原文件 hit80→hit30→hit50，完整报告 TTFT/TPOT/E2E、输出吞吐、错误与实际长度。候选有希望后才独立重复；相对自身原生的收益与尾延迟控制是目标，不承诺 27B 的绝对 token/s 达到 9B，也不将论文跨区 P99 倍数当作本机吞吐指标。

## 6. 本轮反馈清单

提供两份 audit 和 functional JSON 的摘要即可：严格关联的分母/排除原因；四步骤实际 cached 与实际 rank；B 的 chunk_ends、三组 slots_at_junction/null/allowed/hash、发布及 C 前撤销；lookup→成功分配间隔；trace_errors_or_limits、counter_delta 与协议/机制两种结果。详细日志保留服务器，不提交数据正文或整份业务日志。本轮不要求新 AISBench 业务 trial，也不要求重跑冻结 A0。
