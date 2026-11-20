# 0.6.0：R3 验收分析、native 接入、故障与收益测试

更新：本页 §3 已由服务器报告全部通过，单 seed 公平 pilot 无净收益；当前先执行 [0.6.1 缓存价值判断与分析](12_locality_oracle_and_pilot_analysis.md)。本页保留 0.6.0 历史步骤和后续多 seed 公平主测方法。

## 1. 本轮结果说明什么

用户报告 `8f8c956` / 0.5.0 的 23/23 功能检查通过，R3 核心功能验收接受。记录见 `evidence/server_feedback_v050_2026-11-20.json`，服务器原始日志未复制到开发机。

- 真实 cached=7680 同时来自客户端 usage 与 EngineCore；idle 发往 rank 2、busy_probe 发往 rank 3，说明缓存与负载共同影响选路。rank 2 的 9126.7ms 是 **4 个 prefill 的估计预留**，不是实测排队时间。
- 16 个请求只有 5 个 active，另 11 个是显式 rank / salt / 人工关闭。混合 P50=28.4µs 主要受到 bypass 样本影响，不能当作 active P50。P95≈1700µs 尚无分项证据能归因于“目录首建”；异步目录构建不在 request selection 的计时范围内。
- belief 全为 1，不能据此认定 belief 带来了收益；这轮也没有独立的去 λ 消融。已证明联合路径能工作，尚未证明每个机制的因果收益。
- 15 次首 token 阶段释放和全部计数结清支持生命周期正确。`no_recommendation=1` 是统计分类，不是在 native_fallback=11 之外再加一个请求。

0.6.0 接入同一生命周期下的 native Ludo，并加入分项/分组计时、真实观测 TCP 断流工具、2411 压测关联与 SLO goodput、按 seed 配对的比较工具。Windows CPU 测试 146 项通过，包含真实 TCP/ZMQ 断连/恢复；**本版 native API、NPU 故障实验和收益结果仍待服务器执行**。未修改 18 份上游原生源码，不需要重新编译 `.build/native_v031`。

## 2. 对比原论文：尚未完整复现

详细依据见 [论文与源码解读](01_paper_and_source.md)。需要区分论文设计、作者可执行原型、当前代码和已验收结果。

| 机制 | 当前状态 | 尚缺证据或能力 |
| --- | --- | --- |
| identity 与 holder 位置分离、2-bit tier slot | 已实现；真实 HBM 事件闭环已验收 | 单机 4 worker，不能外推 Internet-scale |
| full attention 与 hybrid checkpoint 发现 | 已实现且已验收共同端点 3840/7680；是本次 Ascend 适配 | observed 切点数量、事件量、长上下文开销仍需测量 |
| 多级 keyless Ludo CP/DP | 原生 0.3.1 构建/oracle/真实代理路径已通过；0.6.0 新接 API 内 | API 内 native 本版待测；真实请求误判、rebuild、总 RSS 主测待做 |
| queue + residual prefill + capacity price + belief | exact API active 主路径已验收 | queue/running 仍近似；λ 与 belief 的独立消融、收益和模型误差待测 |
| 请求、first token、finish、abort、fallback | 核心实机通过；本版增加真实观测连接切断工具 | PUB/replay 和 metrics 故障恢复本轮实机待测 |
| HBM/CPU DRAM 分层与 reload gamma | 有 tier 元数据/评分接口；默认关闭 | 真正 NPU↔CPU KV 搬运、TP2/hybrid 一致性、copy 完成事件及 gamma 均未完成 |
| 热副本/迁移 | 2410 有默认关闭的 idle prompt-shipping 实验 | API 内未接入；无 tensor 迁移、无优先落 DRAM 保证；未作实机副本验收 |
| region、edge、本地视图跨地域分发 | 当前 CP/DP 同进程，network_ms=0 | 多 edge 更新协议、跨机/跨 region 同步、WAN 和距离级别均未复现 |
| 多 worker/多 region 和十亿 entry 实验 | 尚未复现 | 单机 8 NPU 无法直接证明该规模结论；不能用 DP snapshot 代替总服务内存 |

因此当前可准确表述为：**KVCompass 的单机 HBM 发现与联合路由工程复现，并完成 Qwen hybrid / vLLM-Ascend 生命周期适配**。尚不能称为“原论文全部功能完整复现”，也不能引用原论文加速倍数作为本机收益。

## 3. 下一轮先做 native + 真实断流功能验收

可以合并为一次后端重启：先启动观测中继，再让 native API 通过中继接收事件和 metrics；客户端始终直接访问 2411。中继只为故障实验使用，正式收益测试前恢复直接连接。

```bash
git pull --ff-only origin main
python -m pip install --no-deps -e .
python -m pytest -q
mkdir -p logs results

python scripts/prepare_experiment.py \
  --config configs/dp4_tp2_active_v050.json --policy kvcompass \
  --index-backend native --native-build-dir .build/native_v031 \
  --output configs/dp4_tp2_native_v060.json

# 新进程确认既有 binary 可用；不重编译。
python scripts/validate_native.py --config configs/dp4_tp2_native_v060.json \
  --output results/native_validation_v060.json

# 已有 fault_control.json 时先核对所属实验；不要直接覆盖。
test ! -e logs/fault_control.json
setsid nohup python scripts/fault_relay.py \
  --config configs/dp4_tp2_native_v060.json \
  --output-config configs/dp4_tp2_native_fault_v060.json \
  > logs/fault_relay_v060.log 2>&1 < /dev/null &
echo $! > logs/fault_relay_v060.pid
```

确认 `logs/fault_relay.status.json` 为新进程持续更新，blocked.events/metrics=false，last_error=null。默认中继监听 loopback 15557–15560、16557–16560、12411，分别转至原 5557–5560、6557–6560、2411。端口已占用时由显式参数指定其他空闲端口；不能与目标端口重合。中继不会停止后端，也不需要改 firewall。

```bash
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_INPROCESS_CONFIG="$(realpath configs/dp4_tp2_native_fault_v060.json)"
export KVCOMPASS_INPROCESS_LOG="$(pwd)/logs/inprocess_native_v060.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$(pwd)/logs/inprocess_native_v060.status.json"
export KVCOMPASS_ACTIVE_DISABLE_FILE="$(pwd)/logs/active.disable"
export KVCOMPASS_SELECTION_BUDGET_MS=10
test ! -e "$KVCOMPASS_ACTIVE_DISABLE_FILE"

# 按原 supervisor 停止旧 2411 后，在实验窗口重新启动：
setsid nohup bash scripts/serve_active.sh \
  > logs/dp4_tp2_native_v060.log 2>&1 < /dev/null &
echo $! > logs/dp4_tp2_native_v060.pid
```

等待 API ready。在无其他流量的窗口依次执行：

```bash
python scripts/smoke_active.py --expect-index native-ludo \
  --journal logs/inprocess_native_v060.jsonl \
  --status logs/inprocess_native_v060.status.json \
  --output results/inprocess_native_smoke_v060.json
cp logs/inprocess_native_v060.status.json results/inprocess_native_status_v060.json

python scripts/smoke_faults.py \
  --journal logs/inprocess_native_v060.jsonl \
  --status logs/inprocess_native_v060.status.json \
  --output results/inprocess_faults_v060.json

python scripts/analyze_router_log.py --log logs/inprocess_native_v060.jsonl \
  --output results/inprocess_profile_v060.json
```

验收条件：

1. native validator passed；native smoke 23/23，通过真实 cached、busy holder、stream/abort、清理检查。status.index_backend=native-ludo、index.healthy=true、index.portability.revision=1；保存 `index.binding.path/sha256`，确认加载 `.build/native_v031`。初始化失败保留原生派发，不偷偷换 exact；smoke 应失败并反馈。
2. fault smoke 共 7 个请求、9 项 checks：真正切断正在使用的 PUB 与 replay TCP 后，四 rank 不新鲜、后续请求 native fallback_reason=stale_events；恢复后 active。单独切断 metrics TCP 时 fallback_reason=stale_metrics，恢复后 active。原 inference API 始终直接访问 2411，实际 engine 一致、各计数结清、无 observer error/日志丢失。
3. 中继控制文件由脚本独占创建与清理，注入有到期时间；测试进程消失后最多在所设期限内解除阻断，期限不超过 120 秒。不要让它成为永久故障开关。故障恢复可能需要重新发布真实 reuse 事件；脚本会定向 rewarm，不凭空补 holder。
4. profile 分开报告 active:recommended、native:explicit_rank、salt、manual_disable/stale 等组。分项为身份计算、index+holder 扫描、queue+score；query_cuts 是数量，其他是 µs。不能混合后再称 active P50。多次运行同日志时用 `--pid` 选择本次 API 进程。

native nonmember false hit 不要求为零。旧 5.56% 是特定 validator 的结构样本；新压测的 selected_reuse_shortfalls 包含过期事件与后端复用限制，不等同于结构 false-hit。实现没有完整 key 过滤来掩盖 keyless 查询结果；引擎仍验证实际 APC，错误声明会增加重算而不直接读取错误 KV。

## 4. 如何测当前实现的收益

### 4.1 分清比较对象

所有主测客户端直接访问 **同一个 2411 API**，使用相同模型、DP4×TP2、align、graph、batch/seq 参数、trace 和采样。保持 `--enable-prompt-tokens-details`，观察真实缓存反馈。0.6.0 的 `serve_backend.sh` 新增 `KVCOMPASS_OBSERVE_EVENTS`，默认 1，既有部署不变。

| 实验臂 | mode | 事件观测 | index | 作用 |
| --- | --- | --- | --- | --- |
| A0 原生 | off | 0：无自定义 scheduler/事件 hook | 无 | 评价用户最终得到的净收益，作为主要分母 |
| A1 仅引擎观测 | off | 1 | 无 API 索引 | A1−A0 定位事件 instrumentation 成本 |
| A2 shadow | shadow | 1 | exact | A2−A1 定位 API 发现/计算/日志成本 |
| A3 exact active | active | 1 | exact | A3 对 A0 是净收益；对 A2 观察策略作用但仍包含预留成本 |
| A4 native active | active | 1 | native | A4 对 A3 分析索引代价、误判和内存；对 A0 才是 native 完整路径净收益 |

`mode=off` 不读取本项目 API-local status。A0/A1 用 `bash scripts/serve_backend.sh`；A2 用 `serve_shadow.sh`；A3/A4 用 `serve_active.sh`。包装会设置 mode，因此不能用 active 包装启动 A0。A0 的事件开关=0 时脚本去掉自定义 scheduler 与 KV events 配置，vLLM 原 async scheduler 保留；shadow/active 配合事件开关=0 会被拒绝。

例如 A0 的启动环境是：

```bash
export KVCOMPASS_INPROCESS_MODE=off
export KVCOMPASS_OBSERVE_EVENTS=0
# 旧 trial 后端按 supervisor 停止后执行；每个 trial 使用独立日志。
setsid nohup bash scripts/serve_backend.sh > logs/A0_s101_r2.log 2>&1 < /dev/null &
```

A3 则恢复 `KVCOMPASS_OBSERVE_EVENTS=1`、`KVCOMPASS_INPROCESS_CONFIG` 指向直接连接的 `configs/dp4_tp2_active_v050.json`，设置独立的 INPROCESS_LOG/STATUS 后使用 active 包装。A4 的配置指向直接 native_v060.json。A2 使用直接 exact 配置和 shadow 包装，A1 是 off/OBSERVE_EVENTS=1；先核对启动环境再开始 warmup。

### 4.2 每个 trial 都重新建初态

在实际安装环境没有 reset HTTP route 的前提下，**每个 arm × seed × rate 独立重启后端**。即使 7 分钟启动成本较高，也不要沿用前一策略的缓存。固定 seed 内用同一个 trace 文件；以不同文件名保存每轮 warmup、日志、status 和 benchmark。交换/轮换 arm 顺序，并记录实际 API PID + 启动时间为 backend_epoch。

先制作可复用 trace，生成阶段不计入压测。示例为合成 Zipf 热前缀，并非论文真实 trace 复现：

```bash
python scripts/make_workload.py --seed 101 --requests 1000 --families 32 \
  --prefix-tokens 8192 --output-tokens 64 \
  --output results/hot_8k_seed101.jsonl
```

每次后端就绪后，以直接 upstream=2411 的原始校准配置进行相同定向 warmup。不要用 fault 中继配置：

```bash
python scripts/warm_workload.py --config configs/dp4_tp2_calibrated_v2.json \
  --workload results/hot_8k_seed101.jsonl --prefix-tokens 8192 \
  --require-cold --output results/warm_A3_s101_r2.json
```

要求 passed、所有 family 首次 cached=0。该检查加 operator 的重启记录共同约束初态；它本身不能证明没有其他内容占用 HBM。**warmup 后不要再跑 smoke**，否则会添加额外 cache 副本。用统一的短 sentinel 提前完成内核/图热身，或确认启动阶段已完成捕图；所有 arm 处理一致，热身与正式测量分开。

同一 rate/seed 只用其中一个 arm 跑一次再重启切换，不要在同一 backend 上连跑多个正式 trial。

### 4.3 可直接执行的压测命令

先小规模 pilot：8K 前缀/64 输出、1000 请求、rate 0.5/1/2/4，找容量拐点后再细化。rate 不是已测容量承诺。主测至少 5 个独立 seed，每个 seed 在同一 rate 上有完整 A0/A3/A4 配对；每 trial 建议至少 5000 请求或足够长稳定窗口。小样本 P99 只作探索，不包装成稳定结论。

SLO 应在看结果前按业务定义；下面 1000ms TTFT / 5000ms E2E **仅为命令示例**，所有 arm 必须使用相同阈值。

```bash
# A3：先以直接 exact 配置重启、统一 warmup，确保 API-local status 新鲜。
python scripts/benchmark.py --url http://127.0.0.1:2411 \
  --workload results/hot_8k_seed101.jsonl --seed 101 --rate 2 \
  --label A3:s101:r2 --expect-mode active --expect-policy kvcompass \
  --expect-index exact-reference \
  --status-file logs/inprocess_active.status.json --journal logs/inprocess_active.jsonl \
  --slo-ttft-ms 1000 --slo-e2e-ms 5000 \
  --output results/bench_A3_s101_r2.jsonl

# A0：独立重启，mode=off / OBSERVE_EVENTS=0，再做同一 warmup 后执行。
python scripts/benchmark.py --url http://127.0.0.1:2411 \
  --workload results/hot_8k_seed101.jsonl --seed 101 --rate 2 \
  --label A0:s101:r2 --slo-ttft-ms 1000 --slo-e2e-ms 5000 \
  --output results/bench_A0_s101_r2.jsonl
```

A4 改为对应 native status/journal 和 `--expect-index native-ludo`；A2 改 expect-mode=shadow/index=exact。A1 没有 API 索引，不传 status/journal 参数。每轮需重启且保存独立日志路径，不能让命令实际指向上一轮状态文件。

benchmark schema=3 新增：客户端生成的 request_id 关联真实 dispatch/finish、rank/EngineCore cache 反馈、关联覆盖率、SLO goodput。失败、超时、无生成内容和缺 `[DONE]` 均不算成功。记录实际发出→首内容/结束，同时记录计划到达→首内容/结束与客户端排队；`arrival_goodput_req_s` 会惩罚发生器积压，不能拿 offered rate 当完成吞吐。

同时检查 `inprocess_routing_modes` 和 `inprocess_fallback_counts`。active 长请求若多数因预算/过期回原生，应如实计入最终净收益，并解释实际激活比例；不能只报告少数 active 样本的延迟。

`text_event_gap_p99_ms` 只是 SSE 文本事件间隔，一个事件可能含多个 token，**不是逐 token ITL**。若要论文级 ITL，需要另采实际 token 发出时间或证明流式粒度。A0 的 rank 在没有 instrumentation 时未知，工具保留 unknown，不编造均匀分配。API RSS 包含 vLLM，且不包含 EngineCore/NPU 子进程；各 arm 的外部进程树 RSS、CPU、NPU/HBM、preemption 还需同口径采集。

### 4.4 记录与配对比较

复制 `configs/r4_conditions.example.json` 到自己的实验条件文件，填实际权重 revision、安装源码和部署值；不同配置必须是不同实验。记录工具不会停止/重启任何进程，backend_epoch 必须来自本次实际 PID 和启动时间。

```bash
python scripts/record_trial.py --conditions configs/r4_conditions.json --arm A3 \
  --summary results/bench_A3_s101_r2.summary.json \
  --warmup results/warm_A3_s101_r2.json \
  --backend-epoch 'ACTUAL_API_PID:ACTUAL_PROCESS_START_TIME'

# 每臂每 seed/rate 记录后，再比较：
python scripts/compare_trials.py --manifest results/r4_trials.json \
  --baseline A0 --candidate A3 --output results/r4_A3_vs_A0.json
python scripts/compare_trials.py --manifest results/r4_trials.json \
  --baseline A0 --candidate A4 --output results/r4_A4_vs_A0.json
python scripts/compare_trials.py --manifest results/r4_trials.json \
  --baseline A3 --candidate A4 --output results/r4_A4_vs_A3.json
```

比较工具拒绝重复 epoch、不同 trace/初态 warmup、条件指纹或 SLO 不一致、缺少 arm、缺失 native/active 实际关联等情况。它不能独立证明操作者确实完成了重启，条件文件是记录，不是实际启动命令的自动审计。至少 5 个 seed pair 才给出跨 seed bootstrap CI；不把几千个相互相关请求当独立重复。负的 latency change% 与正的 goodput change% 表示改善，均需同时审查失败数、客户端排队、真实 cache 反馈和 CPU/内存成本。

### 4.5 工作负载与机制消融

先完成上面一种可重复的热前缀主测，再扩展 4K/16K/64K/128K 长度、输出长度变化、低复用冷请求、热点切换、burst、驱逐和长短混部；每一类独立恢复初态。冷热程度、prefix 工作集与可用 HBM 必须记录。全部 prefix 很快复制到所有 rank 时，原生 LB 也会高命中，KVCompass 没有显著净收益是合理结果。

冷请求实验不预热被测 prefix，需单独记录内核热身与空缓存证据；当前 `compare_trials.py` 专门校验定向 warmup 的热缓存实验，不用它把冷实验伪装成同一初态方案。

本版允许同一 API active 生命周期使用 `least_load`、`round_robin`、`prefix_only`、`kvcompass_no_price`、`kvcompass_no_belief`。用 prepare_experiment 生成配置并逐 trial 重启，保持其余字段不变。去价格只改该机制；prefix_only 同时去负载，不是单独去 λ。若 λ 恒为 0 或 belief 恒为 1，相关消融没有实际激活，不能从无差异声称机制已被验证。

**主结论优先看 A3/A4 对 A0 的 TTFT P95/P99 与 SLO goodput，并检查失败率无恶化。** A4 不一定比 A3 延迟更低；压缩索引更可能改善目录内存，需把结构误判重算、C++ CP、Python 元数据、订阅/日志和整个进程 RSS 一并计入，不能只用 593424-byte DP snapshot 宣称系统压缩倍数。

## 5. 本轮请反馈的产物

先反馈 `native_validation_v060.json`、`inprocess_native_smoke_v060.json`、`inprocess_native_status_v060.json`、`inprocess_faults_v060.json`、`inprocess_profile_v060.json` 摘要。native/故障都通过后，再进行最小 A0/A3/A4 公平 pilot，反馈每臂 summary、warmup、conditions 和重启 epoch；无需一次性跑完全部长度与负载矩阵。

正式主测前停止故障中继并将 config 恢复为直接 event/metrics 端点，按 arm 独立重启。当前已验收 exact active 仍是可用回退配置；native 出错时保留源日志，按既有 supervisor 重启回该配置，不用关闭 native 错误检查来继续实验。
