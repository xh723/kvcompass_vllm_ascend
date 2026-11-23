# 0.7.0：同期收益复核、论文对照与阶段负载校准

2026-11-23 更新：§4 校准已由服务器验收，总体留出 MAE 15.16ms 对 18.07ms；§5 原始 runner 有惰性启动死锁，已在 0.7.1 修复。**沿用已生成的模型，不重跑校准、不发创建 status 的探针。** 后续先读 [0.7.1 续测说明](17_lazy_startup_trial_fix.md)，再执行本页 §5 的三臂命令。v070 冻结推理 core 未改。

## 1. 这轮能够确认什么

依据用户汇总接受 0.6.4 配对的执行验收：近期 P1 A3、同 trace/seed/rate=2、相同定向冷预热映射与 SLO；A0 PID 107479 完整重启、off/OBSERVE_EVENTS=0、无自定义 scheduler。原始 JSON/日志仍在服务器，开发端复核了汇总的一致性，不能替代重新读取原始产物。记录见 `evidence/server_feedback_v064_2026-11-20.json`。

| 指标 | A0 | A3 | A3 相对变化 |
| --- | ---: | ---: | ---: |
| TTFT P50 | 163.5ms | 270.7ms | +65.6% |
| TTFT P95 | 736.6ms | 398.9ms | −45.8% |
| TTFT P99 | 754.1ms | 502.3ms | −33.4%（约 1.50 倍加速） |
| E2E P99 | 1925.0ms | 2333.6ms | +21.2% |
| 实际 cached | 约 6.98M | 约 7.66M | +9.7% |
| 汇报的 goodput | 1.9430/s | 1.9447/s | +0.09%，基本持平 |
| 成功/失败 | 999/1 | 1000/0 | A0 失败保留 |

A0 #865 在计划到达约 440.2s 发生 ReadError，约 4ms 即中断，非超时或 HTTP 状态错误。暂按一次已记录的 SSE 读取失败处理，根因未查明。成功请求的时延分位数仍是条件统计；失败保留在 offered 分母和 SLO 中。约 0.0017/s 的 goodput 差与一次请求/514s 的数量级相近，不能当作容量提升；需核对原 summary 的 goodput 字段及阈值。

前四个完整 120s 窗口中，A3 P99 分别 541/486/443/492ms，A0 773/739/736/737ms；A3 P50 均较高。末尾 480–600s 实际只覆盖到约 514s，A0/A3 P99 为 223/411ms，方向相反。必须带该窗口的请求数一起解读，不能称所有阶段均改善。窗口说明策略差异持续存在，但相邻时间窗口不是独立 seed，不能代替 CI。

“约四分之一请求落错 rank”尚无逐请求证据。累计 cached 差约 0.68M，除以 7680 约 89 个整前缀等价请求，约占 9%；这是粗核对，不能据此精确重建 miss 比例或断言副本已经铺满。此前 TTL 遗忘的错误归因不再使用。

当前结论是**尾 TTFT 收益与 P50/E2E 退化并存**。P50 差 107.2ms，而先前 active 选路约 0.44ms，不能用路由计算解释大部分差距。decode 集中、连续批处理竞争、服务时间建模、缓存分布都是待测因素。已有约 173ms forecast 误差含 API 到 EngineCore 的传输/调度/prefill，不是纯 queue。

## 2. 与论文和作者代码的对应

已核对本地 PDF 第 14–17 页图 11–15，并对照作者 `realmachine/ludo_sglang/router/load_tracker.py`、`router/schemes/ludo.py`。

| 论文结果 | 实验口径 | 与本机结果的关系 |
| --- | --- | --- |
| §5.2 / 图11，Mixed 吞吐相对部分基线最高约 4.7 倍 | 14 个 RTX5090 worker、三洲、Llama3.1-8B BF16/SGLang；吞吐单位 Ktok/s | 不是 DP4×TP2 的 vLLM 原生 LB 比较，也不是 rate=2 时的完成 req/s |
| §5.3 / 图12，P99 TTFT 约 1.3–14 倍 | 64 worker / 8 region 仿真，Mixed、3000 req/s；Dynamo 到 DHT 等不同基线 | 当前约 1.50 倍不能视为同场复现；本机仅四个逻辑 worker、无 WAN |
| §5.3 / 图14，峰值工作负载因子 1.03 | 按 GPU compute time 求和后与均值比较 | 本机请求分布 324/489/94/93 不等于工作负载因子；不能把 max share 0.489 与 1.03 直接比较 |
| §5.2 / 图13，KVCompass 复用并非最多但吞吐最高 | 负载感知转发的重要性高于单独最大化命中 | 本机缓存更多而 P50/E2E 变差，说明负载竞争成本仍需处理 |

作者 LoadTracker 保留 residual-prefill 工作直到请求完成，并从 TTFT 扣已估 queue 后更新 prefill-rate EMA，带 sanity clip；ludo.py 联合 q、residual、价格、WAN 和 reload，busy gate 默认关闭。我们的 R3 改为首 token 释放 prefill、decode 默认仅 1ms，因此不能称两者负载生命周期完全等价。也不能直接照搬作者 EMA：短 residual 上的固定服务项会被误认为极高的每 token prefill 成本。

目前已验收：真实多组缓存发现、exact/native 索引、belief/联合评分、API 内单次派发和结算、故障回退、健康流 lease。未完整复现：多 edge/region 控制面、CPU/DRAM KV reload、active 热副本复制、tensor 传输、论文工作负载/扩展规模。作者实机 migration 也使用 prompt shipping/re-prefill，不能当成真实 tensor-copy。先解决当前单机负载模型，再开展这些独立阶段。

## 3. 本版实现及适用范围

配置新增 `load_model=legacy|calibrated_phase`，默认 legacy。新模式仅支持 API 内 active；2410 代理和 shadow 拒绝启用。`phase_load_model` 带 namespace、模型、workers、beta、校准报告 SHA256、实测上下文范围和每 rank decode 曲线。

实测模型保留论文的 residual/价格项，但显式加入服务项：

```text
score_r = network_r + q_r + service_r
          + (1 + lambda) * beta_r * max(0, N - belief_r * match_r) + reload_r
q_r = 尚未首 token 的预留之和 + decode_penalty_r(活跃 decode + 未知竞争者)
prefill 预留 = service_r + beta_r * residual
```

首 token 仍释放本请求的 prefill 预留；decode 阶段保留计数，竞争成本来自聚合实测曲线，不是完整 decode 时长串行求和。未知竞争者取 native/metrics 总数减已跟踪请求，避免重复收费。固定 service 不加在空闲 q 中，也不直接抬高 lambda。存量 prefill 的 service 属于尚待服务的工作，会进入后续请求的 q。

曲线在已测 occupancy 内线性插值，拒绝外推。新请求上下文超范围、存在未完成的超范围请求、decode/未知竞争者超测量上限时，都回退原生；现有 stale events/metrics、预算、显式 rank、salt 等 guard 保留。该模型是适配连续批处理的工程扩展，仍不是 GPU 内核队列真值；存量 prefill 的线性累加假设也需后续验证。

`calibrate_phase_load.py` 定向每个 rank：独有文档冷 warmup，随后在 0/1/2/4 个已开始 decode 的请求下探测同长度热请求。默认各五次，顺序固定 seed 打乱。后台请求只用于制造竞争，必须真实生成规定输出量、完整 DONE，并在 EngineCore 时间线上覆盖 probe 的 dispatch→first token。client 与 EngineCore cached 必须一致、各 probe 实际 cached 不变、无后台 prefill、无额外流量、派发/rank/finish 全关联。每个 level 的第 5 次留出验证，不能参与拟合。

service = 空闲 probe 的 EngineCore 侧 dispatch→first token − beta×真实 residual；decode penalty 来自加载 probe 相对空闲的增量，以非负单调拟合抑制噪声。该 EngineCore 侧时间是 API journal 对 EngineCore 首 token 的观察，含进程间传输与调度，非 kernel 时间。新 journal 使用 monotonic_ns，避免墙钟校时误差。

只有留出 MAE 相对“恒定空闲服务”改善至少 10%，且各 rank 不恶化超过 10%+5ms，才生成 candidate 配置。**预测通过不代表路由收益通过。** 若无改善，保留记录、拒绝生成启用配置；不要手填 173ms 或删掉无效样本强行通过。当前只校准一个精确 prompt 长度，不能外推到其他上下文、不同输出长度、长会话或更大 batch。

## 4. 服务器第一步：测量与候选生成

先更新安装，保持 native 二进制不动。以下在项目根目录、服务所在容器执行，使用当前实际 `configs/r4_conditions.json`。校准需要独占后端，流量始终直连 2411。校准污染缓存，因此之后的收益 trial 必须再完整重启，不能复用此 epoch。

```bash
git pull origin main
python -m pip install -e '.[test]'
pytest -q
mkdir -p logs results/p3

# 将已有实测 beta、observed group 布局导入新版本默认字段。
python - <<'PY'
import json
from pathlib import Path
from kvcompass_ascend.config import Config
c = Config.load('configs/dp4_tp2_calibrated_v2.json')
c.index_backend = 'exact'
c.load_model, c.phase_load_model = 'legacy', None
c.validate()
Path('configs/dp4_tp2_legacy_v070.json').write_text(json.dumps(c.to_dict(), indent=2)+'\n')
PY
```

按现有运维方式完整停止旧 API 和其 EngineCore 后，启动一次 legacy 校准进程。以下命令只负责启动，不会自动停止现有服务；务必确认 2411 已释放。

```bash
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/dp4_tp2_legacy_v070.json"
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/p3_calibration.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/p3_calibration.status.json"
# 确认没有遗留的 active.disable marker。
setsid nohup bash scripts/serve_active.sh > logs/p3_calibration_backend.log 2>&1 < /dev/null &
echo $! > logs/p3_calibration_launcher.pid
```

等待后端 ready 后可执行已验收的 `scripts/smoke_active.py`（参数沿 docs/10，journal/status 换成本次校准路径；仅本校准 epoch 可先 smoke），然后独占执行：

```bash
python scripts/calibrate_phase_load.py \
  --config configs/dp4_tp2_legacy_v070.json \
  --workload results/hot_8k_seed101.jsonl \
  --status logs/p3_calibration.status.json --journal logs/p3_calibration.jsonl \
  --counts 0,1,2,4 --repeats 5 --background-tokens 512 \
  --output results/p3/phase_calibration_v070.json \
  --output-config configs/dp4_tp2_phase_v070.json
```

输出已有会拒绝，失败记录不会覆盖。若报后台提前结束或 overlap 不足，保留首次失败报告，检查其原始记录后另开输出路径增加后台输出；不能将不完整样本改成有效。若 `measurements_valid=true` 而 `validation.accepted=false`，先反馈，保留 legacy，不进入下一节的 candidate trial。

## 5. 预测通过后：同期三臂诊断

命名：A0=纯原生；L0=0.7.0 legacy exact active；L1=0.7.0 calibrated_phase exact active。L0/L1 只改变两个 load-model 字段，部署、beta、lambda、belief、索引保持相同；两者都含新观测字段。避免复用旧 P1，避免将更多观测的 L0 与旧代码当严格单变量对照。

`evidence/benefit_core_freeze_v070.json` 冻结本次推理源代码；历史 v063 freeze 不改。`run_phase_trial.py` 核对同容器的 API PID、启动参数、观测开关、软件版本、core SHA；执行一次冷 warmup 和压测，再检查反馈结算。每臂均完整停止并重启所有后端进程，新日志和新输出目录；**trial 启动后不跑 smoke、calibration 或其他业务流量**。APIServer PID 从进程/实际 status 获取，不能使用 nohup launcher PID。完整 EngineCore 重启和权重/CANN 版本仍需操作端保证。

先在一次诊断中按 L0→L1→A0 运行同一 trace/seed/rate。下一 seed 反转或随机平衡顺序。L0 启动参考上一节，换全新日志路径；L1 只将 `KVCOMPASS_INPROCESS_CONFIG` 指向 phase 配置。A0 启动用：

```bash
# 完整停止前一臂后再执行。
KVCOMPASS_INPROCESS_MODE=off KVCOMPASS_OBSERVE_EVENTS=0 \
  setsid nohup bash scripts/serve_backend.sh > logs/p3_A0_backend.log 2>&1 < /dev/null &
echo $! > logs/p3_A0_launcher.pid
```

各臂 ready 后运行下列命令。示例为 L0；L1 换 arm/status/journal/output-dir；A0 换 `--arm A0`，不传 status/journal，并填写 A0 的真实 API PID。三臂均传同一份 **candidate 配置** 供 runner 推导对应有效配置并绑定模型来源。填入与当前试验相同且事前约定的两个 SLO，不能看结果后调整。

```bash
python scripts/run_phase_trial.py \
  --config configs/dp4_tp2_phase_v070.json --conditions configs/r4_conditions.json \
  --workload results/hot_8k_seed101.jsonl \
  --arm L0 --api-pid ACTUAL_API_PID \
  --status logs/p3_L0_s101.status.json --journal logs/p3_L0_s101.jsonl \
  --seed 101 --rate 2 --prefix-tokens 8192 \
  --slo-ttft-ms YOUR_PREDECLARED_TTFT_SLO --slo-e2e-ms YOUR_PREDECLARED_E2E_SLO \
  --manifest results/p3/trials.json --output-dir results/p3/L0_s101_r2

python scripts/compare_trials.py --manifest results/p3/trials.json \
  --baseline L0 --candidate L1 --output results/p3/L1_vs_L0.json
python scripts/compare_trials.py --manifest results/p3/trials.json \
  --baseline A0 --candidate L1 --output results/p3/L1_vs_A0.json
```

先检查 L1 是否改善 P50/E2E，同时保住 TTFT P99。新表容量上限 4，较高并发会触发 `load_model_capacity`，必须报告 fallback 率；高 fallback 的 trial 只能说明保护路径行为，不能代表模型全程有效。按每 120s、每 rank 看 TTFT、实际 cached、输出量、selection、phase counts 和 native/metrics 计数；仍然不将请求数等同 GPU compute time。

第一 seed 只是机制诊断。确认无明显退化后，固定模型、不用测试 seed 重拟合，进行至少 5 个 seed 配对，再扫 rate 找 SLO goodput 的容量拐点；保留全部失败与未被采用的尝试，不只保留成功重跑。比较工具按 seed bootstrap，不能将 1000 个相关请求伪作独立重复。

## 6. 后续投入与反馈

本轮优先反馈校准 JSON、是否生成配置、held-out MAE、各 rank service/曲线、无效原因、smoke 结果。若可进入三臂，再提供三份 run/summary、两份 compare、每 rank 分布和 L1 各 fallback 计数。无需提供模型权重或原始 prompt。

后续依证据推进：若 decode 曲线有效而 L1 中位数/E2E 改善，进入多 seed 与容量测试；若曲线有效但选路不改善，检查存量 prefill 线性预留、metrics 滞后和 residual 模型，先不扩大迁移功能；若曲线不能预测，保留 legacy，设计按上下文/输出分组的在线观测或受控 prefill 竞争实验。不能据一个拟合报告自动上线新策略。

扩展工作负载时同时保留现有 8K 对照，增加 32K 长文档、不同输出长度和业务代表性 trace，事先说明是否存在持续部分副本热。CPU tier/复制/跨机在相应机制就绪并实测后再比较，不能人为制造 WAN 延迟来放大本单机场景的收益。阶段目标是可重复的 Pareto 改善和更高 SLO goodput，论文的倍数不是保证值。
