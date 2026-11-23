# 0.9.1：不依赖离线拟合的复用优势门控

更新：本页 V4 实机改善低复用尾部，但高复用吞吐保留未通过，下一步按 [0.9.2 共享 beta 单因素试验](22_shared_beta_ablation.md)。后续固定 30% A0 t03，不新增 A0 要求；本页保留原对照设计。

## 1. 结果审核与术语澄清

0.9.0 的候选被正确拒绝：总体 MAE 约改善 17.5%，但 rank0 的 P95 绝对预测误差恶化约 21.6%，且有一个 decode 特征超界样本。未生成 V3 配置、未进入 V3 性能测试，不能声称新成本模型已有收益。当前门槛保持不变。

`decode_ms_per_request` 全为零不代表硬件没有 decode 竞争，只说明在这些观察样本、特征、非负约束和 TTFT 目标下，回归没有得到正的独立 decode 项。相关性、选路造成的样本选择和目标不匹配都可能影响结果；目前没有证据把失败仅归因于样本数不足。因此下一步不要求先补充拟合数据。

KVCompass 本身不需要训练神经网络。论文使用硬件成本测量和负载反馈；作者 `realmachine/ludo_sglang/router/load_tracker.py` 从 prefill 成本先验启动，再用 TTFT 与队列估计作 EMA 更新。0.9 的 `train` 指拟合少量性能系数，输入是长度、缓存声明、阶段占用和耗时，不更新 Qwen 权重、tokenizer 或 attention kernel。更准确的名称是“性能参数标定”，属于本移植的可选实验，不是算法运行前提。数据划分字段 `train` 保留以兼容已有工具。

回退审计还需要保持两个口径：

- `all_cold` 是目录全零声明，已有实际派发的 cached 反馈可能为正，不能称为真实全副本冷缓存。30% 的 146/150≈97.3% 是无优势回退子集中的比例；全部准入拒绝 155 次中约为 94.2%。
- 80% 的 `no_cache_advantage` 没有报告元数据复用损失；`inflight_skew` 的 30 次候选声明更高，合计约 118 万 token。它支持优先拆分固定上限，但仍只是派发时的目录估计，不能当作未派发 rank 的真实反事实命中或 GPU 时间。

## 2. 本次实现

原来的一个开关同时启用“无相对复用交回原生”和“在途偏差大于 2 交回原生”，上一轮无法分别识别其收益。0.9.1 允许独立关闭后一个检查：

代码还有一个具体偏差来源：全零缓存声明时，legacy 仍比较 `queue + beta[r] × prompt_tokens`，首 token 后 decode 又只计约 1ms/请求。按已报告 beta，约 40K 输入在 rank0/rank3 的预填充估计差约 60ms，足以压过几十个这种占位 decode 单位；容量价格还可能放大该差异。这为时间局部偏向提供了机制解释，但不是已经测出的 GPU 因果分解。V4 在无相对复用时采用原生负载选择，先检验这一更直接的问题。

| 臂 | affinity_admission_enabled | affinity_max_inflight_skew | 行为 |
| --- | --- | --- | --- |
| V1 | false | 2 | 原有联合评分控制 |
| V2 | true | 2 | 复用优势门控 + 固定在途上限 |
| V4 | true | null | 只保留复用优势门控，使用原联合评分选候选 |

默认仍是 V1。V4 不强制选择最大缓存 holder：若联合评分因排队选择了没有相对复用优势的候选，仍交回原生。真正有复用优势的候选不会只因请求数多两个就被拒绝。freshness、显式 rank、salt、时间预算、原生唯一登记、阶段预留与 abort/finish 继续生效。该开关不需要 0.9 拟合报告，也不自动启用 `phase-load-v2`。

status 的 `affinity_admission.mode` 分别为 `off`、`reuse_and_skew`、`reuse_only`；后者应显示 `max_inflight_skew=null`。旧整数配置与默认值保持兼容。`null` 是 JSON 空值，不能写成字符串 `"null"`、`"none"` 或布尔值。

这一步是拆分机制的受控实验。少数高价值复用请求仍可能产生 decode 热点，所以不能提前宣布 V4 同时解决 TTFT、TPOT 与吞吐。

## 3. 生成 V4 配置

更新 KVCompass 后在原后端环境执行；已有 AISBench 和原始数据保持原来的使用方式：

```bash
git pull --ff-only origin main
python -m pip install -e '.[test]'
pytest -q
python - <<'PY'
import json
from pathlib import Path
from kvcompass_ascend.config import Config

cfg = Config.load('configs/dp4_tp2_control_v080.json')
assert cfg.load_model == 'legacy' and cfg.phase_load_model is None
assert cfg.index_backend == 'exact' and cfg.policy == 'kvcompass'
assert cfg.affinity_enabled and cfg.cut_mode == 'observed'
assert not cfg.cpu_enabled and not cfg.migration_enabled
cfg.affinity_admission_enabled = True
cfg.affinity_max_inflight_skew = None
cfg.validate()
path = Path('configs/dp4_tp2_reuse_v091.json')
with path.open('x') as output:
    output.write(json.dumps(cfg.to_dict(), indent=2) + '\n')
PY
```

只改变两个准入字段，其余 beta/价格/lease/目录参数沿用控制。配置存在时不覆盖，另取新路径。该机器配置按用户要求忽略提交；不修改或手工扩展失败的 V3 模型。

## 4. 最小实机对照

**A0 采用固定基线，不随 KVCompass 版本更新重复测试。** 每个数据集复用已经验收的原生 A0 原始产物，后续收益统一标注为“相对固定 A0 基线”。80% 的 222.1s 基线可继续使用；30%/50% 同样固定各自已验收的一份 A0。基线对应的数据 SHA、模型/模板、后端版本与启动参数、AISBench 设置及缓存初态应与候选一致。

只有影响原生性能的条件发生变化，才为新条件建立 A0，例如更换权重、vLLM/Ascend/CANN/torch 版本、后端启动参数、语料或测量协议。仅修改 KVCompass 选路代码不触发 A0 重测。这里的固定基线比较不声称测出了 A0 自身的波动区间，独立重复也不作为每轮工程迭代的前置条件。

先用 30% 原文件做**同版 V1/V4** 配对，再用 80% 原文件做同版 V1/V4 配对，共四次。每次完整重启 API 和全部 EngineCore，保持 graph、DP4×TP2、最大 batch tokens=4096、max seqs=128；客户端 C64、512 输出、单次尝试、warmup=0，无额外 smoke 或定向预热。继续调用现有 `aisbench_test.py`，命令与 [业务测评手册](18_business_32k_512_c64.md) 一致。

V1 加载原 control 配置。V4 完整重启后启动示例：

```bash
arm=hit30_V4_t01
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/dp4_tp2_reuse_v091.json"
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_MAX_QUERY_CUTS=512
export KVCOMPASS_SELECTION_BUDGET_MS=10
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/$arm.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/$arm.status.json"
setsid nohup bash scripts/serve_active.sh > "logs/$arm.backend.log" 2>&1 < /dev/null &
```

各个新执行的 KV 臂使用独立 AISBench OUTPUT_DIR、日志和 before/after metrics，输入仍是实际约 34K–43K 的用户原文件。V1/V4 的同版配对用于隔离新门控的影响，候选相对原生的收益直接使用该数据集固定 A0 计算；本轮不新增 A0。候选有希望后再扩展 50% 中间组与稳定性试验，不先扩大矩阵。

结束后照常运行 `scripts/analyze_router_log.py`。反馈完整 AISBench TTFT/TPOT/E2E 分布、输出吞吐、失败数、实际输入/输出、缓存计数差，另附 status/profile 中以下字段：

- `affinity_admission.mode=reuse_only`、`max_inflight_skew=null`、`load_model=legacy`；不应出现 `inflight_skew` 回退。
- active/no_cache_advantage/其他守卫计数、rank 分布、phase_pressure 和 admission_outcomes。active 比例无需接近 100%。
- dispatch/finish 与实际 engine 一致，tracking、reservation、journal 结清，无 observer error 或丢失。

优先看 V4 是否比 V1 改善 30% 的 decode/E2E 尾部，以及 80% 吞吐是否满足原先不回退超过 5% 的候选筛选门槛；TTFT 的变化仍必须单独报告。若去掉在途上限后 30% 退化回来了，就有证据需要更细的竞争控制，再研究参数标定与评分目标，不能只凭命中率选择赢家。
