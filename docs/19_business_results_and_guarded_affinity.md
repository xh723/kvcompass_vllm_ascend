# 0.8.0：业务收益审核、保守亲和准入与阶段竞争诊断

更新：本页试验已完成。固定 skew 在低复用与高复用之间存在明显取舍，下一步按 [0.9.0 日志校准联合评分](20_journal_phase_model.md)，不将固定准入升级为全局默认。本页保留原测试设计与筛选门槛。

## 1. 本轮结果审核

已读取用户提交的两份完整反馈，保存在 `evidence/server_aisbench_*_2026-11-23.txt`，结构化摘录见 [服务器反馈](../evidence/server_feedback_aisbench_v071_2026-11-23.json)，算术复核见 [summary audit](../results/server_aisbench_summary_audit_v080.json)。这属于对服务器汇总的核对，开发端没有原始 AISBench JSON/CSV、journal 或 NPU 连接，不能称为独立复测。

共六次有效尝试由用户报告：commit `495a850`、包 0.7.1、AISBench 3.1.20261010、DP4×TP2、C64、输出全部 512、各臂独立重启、warmup=0、单次尝试、零失败。最初误用 warmup=1 的 A0 已保留为 rejected，并完整重启重跑；不将其混入六次比较。请求数、active+fallback、四 rank 请求总数相符。吞吐与总耗时、平均并发与 RPS×平均 E2E、平均 TPOT 与固定 512 输出的关系在汇总舍入精度内一致。

| 分组 | A0→KV 实际 token 命中率 | 请求/输出吞吐变化 | TTFT P99 | TPOT P99 | E2E P99 |
| --- | --- | --- | --- | --- | --- |
| 80% | 28.7%→65.3% | +53.1% | −12.4% | −1.8% | −19.9% |
| 50% | 7.6%→38.1% | +25.7% | −14.3% | +28.1% | −9.0% |
| 30% | 9.5%→17.8% | 约 +0.4% | +8.7% | +46.0% | +25.0% |

80% 组直接报告输出吞吐 525.6→804.6 token/s。50%/30% 汇总只给 RPS；固定输出全部 512 时，输出吞吐应按相同比例变化，但不补造不存在的原始 AISBench 指标文件。

当前可以说：**高/中复用业务语料出现了初步部署收益；低复用语料仍有明显尾延迟退化。** 80% 是六次试验中表现最完整的一组，50% 已暴露 decode 尾部代价，30% 不适合直接把当前 legacy active 作为默认全量入口。

以下归因需要纠正：

1. 文件名是 32K，不代表实际输入严格 32768。80% 平均 40821.9、范围 34077–43192，50%/30% 平均约 36568/36620。继续保留用户原始文件，以实际分布报告；本轮不能标注为“严格 32K”。
2. 50% 实际路径为 `/softwarePlatform/l00951468/dataset/kvcompass/32k_233_hit50_mean20/gsm8k.jsonl`，用户已明确纠正早前 `hit30` 的登记错误。SHA 只收到前缀 `a63fe49e`，未补造完整值；30% 同样只收到 `86b1a9ce`。
3. rank 总请求数分别为 55/61/57/55、53/56/60/64、43/48/49/50，累计分布都较均衡，不能据此认定“请求都挤在一个热 rank”。可能存在时间局部的 prefill/decode 竞争，但需要 journal 时间线验证。
4. 三个数据集还同时改变了文档分布、输入长度与规模，不能由三点推导“实际命中低于 17.8% 就应禁用”的通用阈值。+0.4% 也不能在单次配对下视为稳定吞吐收益。
5. 每个文件约 190–233 请求，C64 下只有几轮请求，包含填充、建热与排空。当前没有独立重复/置信区间，也没有业务 SLO，不声称稳态容量或 SLO goodput 增益。

## 2. 与原论文、原生调度及当前代码的关系

论文 §5.2 / 图13明确指出，最大复用量不等于最大吞吐，KVCompass 为避免忙副本会主动接受部分重算。当前 80% 结果验证了发现真实缓存并引导请求的价值；30% 则说明当前 Ascend legacy 负载近似仍不足以保证尾部收益。

原论文图11是 14 worker、三洲实机 SGLang，图12是 64 worker、八 region 模拟；用户这里是单机四个逻辑 DP worker、混合 attention/Mamba、vLLM Ascend、用户自有文件与 C64。论文图12所述 1.3–14 倍是特定负载相对不同基线的 **P99 TTFT 比值**，不能设为本机的吞吐目标。WAN、CPU/DRAM reload、完整主动副本与论文扩展规模仍未复现。本轮有机制方向上的证据，不能称为完整复现论文收益。

代码侧已确认：

- 默认 `max_query_cuts=64` 让 80% 组 26/228 请求走 `cut_budget`。640-token block 下，超过 40960 的上下文可能出现超过 64 个真实端点；全请求回退会丢失这些端点的选路机会。
- legacy 在首 token 后释放 prefill 预留，decode 每请求默认只保留约 1ms；这是占位成本，远非实测的长输出竞争模型。2–4ms identity 开销也不足以直接解释几十秒的 E2E 尾部差异。
- 原生 selector 不只是一个静态计数公式：固定源码还对有 waiting 且 KV usage 高的 rank 增加压力惩罚，并维护在途计数与轮转。本轮不另写原生 selector 来模拟其最终选择，回退仍调用原函数一次。

## 3. 0.8.0 实现范围

**切点上限修复：** 默认查询上限改为 512，runtime 和插件一致；显式 `KVCOMPASS_MAX_QUERY_CUTS` 仍生效。保留全部已验证端点，不抽样、不把稀疏 Mamba 成员关系假定为单调，也不提高 10ms 时间预算。超过 512 或时间预算仍回退。新增回归实际建立 67 个 640-token 端点，验证能选中最深 holder，并验证显式 64 上限仍会触发保护。

**可开关的保守亲和准入：**

```json
{
  "affinity_admission_enabled": false,
  "affinity_max_inflight_skew": 2
}
```

默认关闭，便于同版控制。仅支持 API 内 legacy `kvcompass` active。开启后，先保留原评分候选，再检查：

- 设有效复用为 `R[r]=belief[r]×matches[r]`。若候选 `R` 不高于所有 rank 的最小 `R`，以 `no_cache_advantage` 交回原生；涵盖全冷、等复用以及评分最终选择了无相对缓存收益的候选。
- 若候选在本 API 的实际在途数比最少 rank 多超过 2，以 `inflight_skew` 交回原生。2 是本轮预先固定的试验参数，不是测出的最优值；不把在途数转换成 GPU 时间，也不保证 TPOT SLO。

该检查不预言原生一定选冷 rank，也不证明每次 override 都比原生更好。它只缩小覆盖原生的范围：有可见相对复用，且在途差距受限，才继续采用论文评分候选。保持原 selector 唯一登记、payload/rank 恢复、阶段预留、abort/finish、显式 rank 和 salt bypass。

**阶段时间线诊断：** 原 `scripts/analyze_router_log.py` 增加 `phase_pressure`。可直接分析旧 0.7.1 journal，无需新发请求：按单 PID 的 monotonic clock 对齐 dispatch→首 token→finish，报告逐 rank 的时间加权占用、峰值、prefill 等待与 decode 重叠、各请求 decode 期间的竞争暴露、cold/reused 分组时长和派发时在途偏差。重复、缺失、错 rank、坏时钟会记录 issues/coverage，多个 PID 必须用 `--pid` 选择。

await-first 区间包含排队与 prefill，不能冒充 GPU compute time；重叠也只是相关证据。0.8.0 另记录实际生成 token 数及第一帧 token 数，仅在第一帧一个 token 时给出 API 观察到的 decode 归一化时间；旧日志没有 token 数时留空，不补成 512。客户端 TTFT/TPOT/E2E 仍以 AISBench 为准。`candidate_cache_locality` 包含被准入拒绝的查询，避免把全冷回退过滤掉后虚报“全是热请求”。

## 4. 服务器先做已有日志诊断

更新 KVCompass，使用原后端环境；AISBench 无需安装或改写：

```bash
git pull --ff-only origin main
python -m pip install -e '.[test]'
pytest -q
```

先分别对三个旧 KV trial 的独立 journal 执行，换实际文件路径：

```bash
python scripts/analyze_router_log.py \
  --log /实际路径/hit30_KV_t01.jsonl \
  --output results/hit30_v071_phase_audit.json
```

若日志包含多个 API epoch，加 `--pid 实际API_PID`。同时保留原 status。反馈三组新报告的 `phase_pressure`、`backend_visibility`、`candidate_cache_locality`、`groups` 和 rank 分布；这一步只读历史日志，不需要重启后端或重新跑 AISBench。

## 5. 下一轮仍用相同 AISBench 做三臂诊断

先在 **30% 原文件**上做 A0、V1 控制、V2 准入三臂。每臂完整重启，沿用 [docs/18](18_business_32k_512_c64.md) 的相同 AISBench 命令、512 输出、C64、warmup=0、retry 单次、无 prefix_test、无定向 rank。首次不引入 native/CPU/phase 校准，保持数据和其他服务参数不变。

由服务器此前已验收的 legacy exact 配置生成两个新文件；若已有同名文件，不覆盖，另取新路径：

```bash
python - <<'PY'
import copy
import json
from pathlib import Path
from kvcompass_ascend.config import Config

base = Config.load('configs/dp4_tp2_legacy_v070.json')
assert base.load_model == 'legacy' and base.index_backend == 'exact'
assert base.policy == 'kvcompass' and base.affinity_enabled
assert base.cut_mode == 'observed' and not base.cpu_enabled and not base.migration_enabled
targets = [(False, Path('configs/dp4_tp2_control_v080.json')),
           (True, Path('configs/dp4_tp2_guarded_v080.json'))]
assert not any(path.exists() for _, path in targets), 'use new output names'
for enabled, path in targets:
    cfg = copy.deepcopy(base)
    cfg.affinity_admission_enabled = enabled
    cfg.affinity_max_inflight_skew = 2
    cfg.validate()
    path.write_text(json.dumps(cfg.to_dict(), indent=2) + '\n')
PY
```

A0 用 `INPROCESS_MODE=off`、`OBSERVE_EVENTS=0` 和 `scripts/serve_backend.sh`。V1/V2 在各自完整重启后分别加载 control/guarded 配置：

```bash
# KVCompass 项目目录；本例为 V2，V1 同时替换 arm 和配置。
arm=hit30_V2_t01
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/dp4_tp2_guarded_v080.json"
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_MAX_QUERY_CUTS=512
export KVCOMPASS_SELECTION_BUDGET_MS=10
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/$arm.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/$arm.status.json"
setsid nohup bash scripts/serve_active.sh > "logs/$arm.backend.log" 2>&1 < /dev/null &
```

V1 用 `hit30_V1_t01` 与 `dp4_tp2_control_v080.json`；A0 用独立 `hit30_A0_t02`。每臂 AISBench `OUTPUT_DIR`、before/after metrics、config 和 epoch 独立归档。status 应确认 `max_query_cuts=512`、V1 admission=false / V2=true。0.7.1 的旧 A0/KV 只作历史参照，不能替代本轮同期控制。

每个新 KV trial 结束后执行相同 analyzer，反馈完整 AISBench 表、status、profile。检查 dispatch/finish、actual_rank_mismatch、observer error、journal loss 和各类 reservation 结清；检查 generated tokens 与 AISBench 512 输出一致、phase coverage/完整性和 admission 原因。预期准入改变 active/fallback 比例，不再以“active 必须接近 100%”为验收目标。

## 6. 后续投入的判定

先判断 V2 是否改善 30% 的 TPOT/E2E 尾部，同时保住吞吐，再用 80% 原文件做同版控制/准入对照，检查高复用收益是否被限制在途数而损失。暂以相对同版控制的吞吐回退不超过 5% 作为候选筛选门槛，**不是业务 SLO，也不是统计显著性结论**；最终需至少三次独立重启重复并交替顺序。

若准入无改善或明显损失高复用吞吐，保持关闭，依据时间线确认竞争模式后，再校准实际约 34K–43K 输入、512 输出和 C64 覆盖的模型；不把旧 8199/occupancy≤4 的表外推。若在途偏差很小却仍长尾恶化，优先研究批内 prefill/decode 干扰和 KV memory pressure，不能继续只调 rank 请求数。

目标是可重复的吞吐收益与受控的 TTFT/TPOT/E2E 尾部，而非更高缓存命中率。单机收益稳定前，不把 CPU tier、跨机复制和内核改动同时引入。
