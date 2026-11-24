# 0.9.3：预留生命周期单因素试验与 27B 迁移

27B W8A8 DP4×TP2 已完成六臂，V6 机制通过、无净收益。后续按 [0.10.0 缓存兑现与压力诊断](24_hybrid_cache_pressure.md) 执行；以下保留原试验设计与迁移步骤。

## 1. 本轮判断

0.9.2 汇总中的 V5 配置和状态一致，rank 派发分别合计 190/228。30% 平均 decode 压力的最大/最小比从约 2.2 降至 1.11，支持共享 beta 收敛了本次测试中的偏向；不能推广为所有时间窗口和负载都完全均衡。

V5 仍未通过全部收益门槛：30% 相对固定 A0 t03 输出吞吐 +8.2%，但 TTFT P99 +5.5%、TPOT P99 +7.7%；80% 相对固定 A0 t01 吞吐 +60.2%，但比 V1 低 5.8%，略超原定 5% 保留门槛。V5 相对 V4 也不是逐指标更优，例如 80% E2E P99 略高。均为单次工程点估计，不能给出稳定性或置信区间结论。

因此保留 V1/V4 的已有候选，不把 V5 或本轮 V6 自动设为默认。偏向收敛后仍有尾部退化，预留生命周期是下一项可检验原因，不是已经确认的唯一根因。

## 2. V6 只改变释放时机

作者 `realmachine/ludo_sglang/router/load_tracker.py` 的 residual × rate 工作量，在 `ludo_router.py` 等待完整生成结果后释放。当前 Ascend 默认首 token 后释放，只剩约 1ms/request decode 占位。

新增可选 `prefill_reservation_release="completion"`：从已验收 V5 生成 V6，只改变此字段。共享 beta、联合评分、容量价格、belief、切点、准入关闭均保持 V5。没有新增拟合、在线 beta 学习、模型训练或算子修改。它只对齐作者的一项工作量生命周期，并非整个作者实现的逐项复现。

- 首 token 前：预留 residual 工作量 + 原 decode 占位。
- 首 token 后：阶段变为 decode，真实 `prefill_work_ms`/`prefill_counts` 清零；工作量估计放入单独的 `retained_prefill_ms`，仍进入 legacy queue。它不是尚未执行的 prefill，也不是实测 decode 成本。
- finish/error、abort、发送失败、tracking 过期或关闭时释放自己的预留；abort 仍等待原生 finish acknowledgment 才结清原生 inflight，不改其计数。
- `phase` 事件记录 `before_ms/after_ms/released_prefill_ms/release_policy`；status 暴露释放策略与逐 rank retained 工作量；profile 将此代理量与真实阶段时间线分开。

默认仍为 `first_token`。旧默认配置的 canonical fingerprint 保持不变，旧 V5 不需重新生成来充当对照。completion 当前只用于 API 内 active、legacy kvcompass；proxy/shadow 和 calibrated phase 拒绝混用。

长期保留可能过度惩罚已经完成 prefill 的请求，尤其长输出时。这是实验要验证的取舍。没有收益时不默认启用，也不靠同时调整 lambda/decode 参数掩盖结果。

## 3. 可选的 9B 机制验证

若 27B 仍未建立可运行的原生配置，可先新跑 30%/80% 各一次 V6。直接复用现有 A0/V1/V4/V5，不要求重跑 A0；30% 固定 t03，80% 固定 t01。9B 结果只验证机制，不作为正式 27B 收益。

```bash
git pull --ff-only origin main
python -m pip install -e '.[test]'
pytest -q
python scripts/configure_completion_reservation.py \
  --config configs/dp4_tp2_shared_beta_v092.json \
  --output configs/dp4_tp2_completion_v093.json
```

输出应为 `changed_fields=["prefill_reservation_release"]`，beta 与 V5 完全相同。工具拒绝未共享 beta、混合其他试验和覆盖已有文件。

每个性能 trial 完整重启 API/EngineCore，使用新日志：

```bash
arm=hit30_V6_t01
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/dp4_tp2_completion_v093.json"
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_MAX_QUERY_CUTS=512
export KVCOMPASS_SELECTION_BUDGET_MS=10
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/$arm.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/$arm.status.json"
setsid nohup bash scripts/serve_active.sh > "logs/$arm.backend.log" 2>&1 < /dev/null &
```

沿用 [现有 AISBench 命令](18_business_32k_512_c64.md)，原文件/原顺序、实际输入长度完整报告、512 输出、C64、stream、单次尝试、warmup=0。性能 epoch 不先跑 smoke 或定向预热。80% 更换 trial 名与数据文件，并完整重启。

若单独做功能验收，已有 `smoke_active.py` 支持 `--expect-reservation-release completion`。仅在独立功能 epoch 执行；性能测试前重新完整启动。默认 first_token 的 smoke 验收条件没有被降低为“有 phase 就通过”。

结束后运行：

```bash
python scripts/analyze_router_log.py \
  --log "logs/$arm.jsonl" --output "results/$arm.profile.json"
```

有效性要求：status 为 exact/legacy、准入 off、completion、beta 与 V5 一致；`prefill_retained_on_first_token` 与有预留的首 token 转换一致，`prefill_released_on_first_token=0`（缺省视为 0）。phase 的 before=after，至少有正 retained 样本；物理 prefill 转为 decode；结束后所有 reservation/retained/native inflight/tracking 清零，无错误/丢失、关联 coverage=1。

继续按原 5% 高复用吞吐保留门槛，并单列 30% 的 TTFT/TPOT/E2E 尾部；不能用均衡、命中率或平均吞吐替代收益判定。反馈完整 AISBench 指标、真实 cached delta、status/profile、全量回退原因和全 rank 时间压力。

## 4. 正式 27B：配置和算法分离

用户路径 `/softwarePlatform/models_directory/Qwen3.8-27B/` 对应所给 config 的 `Qwen3_5ForConditionalGeneration`，文本 BF16、64 层，full/linear attention 混合。以运行时 layout 为准；不根据目录名字猜 group 数、block size 或支持程度。当前只做文本亲和，MM 请求沿用原生旁路。

用户报告 BF16 DP4×TP2 启动时 KV cache 无可用显存。路由器不扩充 KV 内存，先确保原生配置可运行。可选择 BF16 DP2×TP4 或实际支持的 W8A8 权重；两者是独立条件，不能把量化/拓扑收益记成 KVCompass 收益。

启动器新增以下环境参数，省略时保持现有 9B 默认：`MODEL_PATH`、`SERVED_MODEL_NAME`、`DP_SIZE`、`TP_SIZE`、`DEVICE_IDS`、`MAX_MODEL_LEN`、`MAX_NUM_BATCHED_TOKENS`、`MAX_NUM_SEQS`、`GPU_MEMORY_UTILIZATION`。单机 DP×TP 必须等于设备数量，API 数仍固定 1。`QUANTIZATION` 仅透传已安装 vLLM 支持的参数，不将 BF16 权重转换成 W8A8。

DP2×TP4 的部署示例，尚未证明在服务器可启动：

```bash
export MODEL_PATH=/softwarePlatform/models_directory/Qwen3.8-27B/
export SERVED_MODEL_NAME=qwen3.8-27b
export DP_SIZE=2
export TP_SIZE=4
export DEVICE_IDS=0,1,2,3,4,5,6,7
export MAX_MODEL_LEN=65536
export KVCOMPASS_INPROCESS_MODE=off
export KVCOMPASS_OBSERVE_EVENTS=1
python scripts/preflight.py --model "$MODEL_PATH" --npu --output results/27b/preflight.json
setsid nohup bash scripts/serve_backend.sh > logs/27b_layout.backend.log 2>&1 < /dev/null &
```

65536 是覆盖当前约 34K–43K 输入加 512 输出的示例上限，不是显存容量保证。27B 需重新核对实际 tokenizer 的输入分布，不直接沿用 9B 长度；只有原生确实可启动、数据未截断时才能测试。两臂保持相同上限/内存/graph/batch 参数。采集实际 KV pool、cache groups、可承载并发和峰值内存；不借降低输入/输出或客户端 C64 让候选通过。

原生可运行后，按实际 DP 数重建配置。以下针对上面的 BF16 DP2×TP4；`weights-v1/template-v1` 应对应实际权重和模板版本：

```bash
python scripts/configure_from_log.py \
  --config configs/dp4_tp2.json --log logs/27b_layout.backend.log \
  --workers 2 --served-model qwen3.8-27b \
  --namespace 'Qwen3.8-27B:weights-v1:bf16:dp2:tp4:template-v1' \
  --output configs/qwen27b_dp2_tp4_affinity.local.json
python scripts/calibrate_prefill.py \
  --config configs/qwen27b_dp2_tp4_affinity.local.json \
  --lengths 8192,16384,32768,40960,49152 --repeats 3 \
  --output configs/qwen27b_dp2_tp4_calibrated.local.json \
  --measurements results/27b/prefill_calibration.json
python scripts/configure_shared_beta.py \
  --config configs/qwen27b_dp2_tp4_calibrated.local.json \
  --output configs/qwen27b_dp2_tp4_v5.local.json
python scripts/configure_completion_reservation.py \
  --config configs/qwen27b_dp2_tp4_v5.local.json \
  --output configs/qwen27b_dp2_tp4_v6.local.json
```

retarget 只接受未绑定的初始 base 和新 namespace，根据每个实际 rank 的 layout 生成所需组；不继承 9B beta/阶段拟合/准入。生成时 beta=0.1 明确是占位，必须在空闲 27B 上完成冷 prefill 测量后再进入收益测试。若改为 W8A8 DP4×TP2，替换真实量化模型路径/别名、DP/TP、namespace、输出文件，并重新完成 layout/校准；不要直接复用上面的 BF16 配置。

现有 `aisbench_auto_tools_prefix/config.py` 同步设 `MODEL_NAME="qwen3.8-27b"`、`MODEL_PATH` 为实际 27B 权重目录，各 trial 使用新 OUTPUT_DIR；命令的 `--dp` 改为实际 DP 数（上述示例为 2），`--npu_num 8` 保持 8。其余数据、512 输出、C64、重试和统计规则沿用原协议，不能照抄 9B 的模型别名或 `--dp 4`。W8A8 也不代表 KV/checkpoint 自动变为 8bit，实际精度和 pool 仍需读取后端运行信息。

发现、评分与预留按 `workers` 和实际 group 集合工作，当前支持 1..16 DP workers；TP 内部各卡共同构成一个 holder。原生源码契约、事件类型、单 API、本机通信和 cache 组支持范围仍有明确约束，不能称为对任意模型/后端无条件兼容。

## 5. 27B 的收益与精度验收

优先确定可部署的 27B 权重/精度/拓扑，再做正式投入；无需先穷举所有 9B 参数。第一轮可按 30%/80% 各做 A0、V5、V6，分别独立重启；V5/V6 隔离生命周期差异。27B 是新模型条件，需要各组建立一次自己的 A0 并固定，以后仅 KV 更新继续复用，不使用 9B A0 作分母。若需要确认每 rank beta 的真实价值，再加 27B V1 对照，不能沿用 9B V1 数字。

所有正式性能和精度结果使用同一 27B 权重组合。性能继续原 AISBench 的完整指标，保留真实输入/输出、失败、cached、rank 压力与实际精度/拓扑。50% 在方向明确后补齐，候选有希望时再独立重复。27B 的更长 prefill 可能增加缓存收益，但 TP 通信、KV 容量、复制数量和 decode 压力也会改变；不能保证复制 9B 的收益百分比。

精度使用有参考答案的长文档业务集，同一模板/采样/长度/精度配置对比 A0/KV；客户端仍按约定 32K/512/C64，实际长度完整报告。可以先查同一 prompt 的冷/热缓存确定性输出、token 一致率和截断/错误，再依据业务标注统计 EM/F1 或既有业务评分。相同权重的路由一致性不等于任务准确率；`answer=""` 无法计算有意义的准确率。批次/缓存路径导致的数值差异也需单列，不能一概归因路由逻辑。

若比较 BF16 与 W8A8，另列量化精度损失；KV 的收益和精度变化必须在各自相同权重/精度的 A0/KV 内比较。当前开发端仅验证 CPU 控制逻辑，未执行 27B 加载、量化、NPU 性能或业务精度评测。
