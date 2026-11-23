# 0.7.1：惰性启动修复与三臂续测

**后续用户已变更正式测评要求：直接使用服务器现有 AISBench 与 `aisbench_auto_tools_prefix`，指定原始业务数据，32K 输入 / 512 输出 / 并发 64。请按 [业务测评手册](18_business_32k_512_c64.md) 执行；本页 8K 三臂流程保留为历史诊断，旧校准配置不用于新业务试验。**

## 1. 校准结果审核

根据服务器汇总，接受 §4 的校准执行验收：`passed=true`、`accepted=true`，总体留出 MAE 15.16ms 对恒定空闲基线 18.07ms，约改善 16.1%，满足既定至少 10% 和各 rank 容差条件。第 5 次留出未参与拟合，候选配置已生成；仍只适用于 prompt=8199、已测 decode occupancy 0/1/2/4 和当前部署。原始校准 JSON 仍在服务器，开发端只核对了所报汇总与本地准入代码。

改善几乎全部来自 rank 0：MAE 27.31→15.58ms，其他 rank 基本持平。service 为约 147.0/180.3/180.2/181.7ms，decode 曲线主要在 rank 0 有非零增量。service 差与 decode 差是否同源还没有因果证据，不能仅由曲线归因到 NPU、CPU 亲和或时钟。模型会更偏向低 service 的 rank 0，所以三臂必须同时观察 rank 分布、各 fallback、TTFT P50/P99 与 E2E P99，不能用预测通过替代选路收益。

**本版只修复试验工具。** 已校准模型、beta/价格/belief、16 个 v070 冻结推理文件全部保持不变；只更新包版本元数据为 0.7.1。沿用 `configs/dp4_tp2_phase_v070.json` 与 legacy 配置，不重跑校准，不重建 native。

## 2. 根因与修复边界

`vllm_plugin.install()` 只在首次 `get_core_engine_for_request()` 内创建 runtime。此后 maintenance 才会周期写 journal/status。旧 runner 在预热前无条件读 status，并要求 `dispatches=0`，导致没有请求时读不到文件、发探针后又不再是零请求。此前全流程测试只有 A0，没有运行 active 惰性启动分支，这是工具实现遗漏。

0.7.1 的顺序为：

1. 通过实际 APIServer PID 的 `/proc` 核对启动与软件版本；status/journal 允许尚未创建。
2. 若文件已经存在，仍检查新鲜度、PID、配置和零请求；任何已有 dispatch、关闭状态、错误或旧日志都会拒绝。不自动删除文件，不给计数减去探针偏移。
3. 第一条正式定向冷预热初始化 runtime；无额外推理探针。
4. 预热完成后等待新 snapshot，默认最多 30 秒，可用 `--warmup-wait-s` 明确设置。检查实际 config/PID、active exact、计数恰为预热数、finished 对齐、reservations/native inflight 归零、目录和 metrics 新鲜、journal 已写盘。
5. 对 journal 验证每条预热 dispatch/finish 的唯一 ID、定向 rank、真实 engine、首 token 与客户端/EngineCore 双侧 cached=0，之后才压测。

新增 `warmup.status.json` 与 `warmup.audit.json`，`run.json` 保留 startup 和阶段进度。超时会指出缺失条件，observer 不工作或路径错误时停止，不带着缺失证据继续压测。原有启动/core/软件/配置/SLO 对照保持，已记录的 API epoch 还会在发预热前拒绝复用。

## 3. 从本轮失败恢复

已经发过 1-token 探针的 L0 不符合干净初态，需要完整重启 API 与全部 EngineCore。保留旧失败输出及探针日志，换新的日志/输出路径；不要删除 status 来掩盖旧请求。校准 epoch 已污染缓存，也不能用作三臂收益 trial。

在服务所在容器、项目目录更新：

```bash
git pull origin main
python -m pip install -e '.[test]'
pytest -q
```

确认部署、权重、CANN、beta 和模型条件与校准时相同。按现有运维方式完整停止旧服务、确认 2411 已释放，再启动全新 L0：

```bash
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/dp4_tp2_legacy_v070.json"
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/p3_L0_s101_v071.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/p3_L0_s101_v071.status.json"
setsid nohup bash scripts/serve_active.sh > logs/p3_L0_s101_v071.backend.log 2>&1 < /dev/null &
echo $! > logs/p3_L0_s101_v071.launcher.pid
```

日志与输出若已用于一次尝试，请另取新名称。确认没有遗留 disable marker。等待日志显示 backend ready，从进程表取得实际 APIServer PID；**此时 status 不存在是预期现象，不发送 completions 探针、smoke 或 calibration。** launcher PID 不能替代 API PID。

运行 L0，替换实际 PID 和事前约定的 SLO：

```bash
python scripts/run_phase_trial.py \
  --config configs/dp4_tp2_phase_v070.json --conditions configs/r4_conditions.json \
  --workload results/hot_8k_seed101.jsonl \
  --arm L0 --api-pid ACTUAL_API_PID \
  --status logs/p3_L0_s101_v071.status.json --journal logs/p3_L0_s101_v071.jsonl \
  --seed 101 --rate 2 --prefix-tokens 8192 --warmup-wait-s 30 \
  --slo-ttft-ms YOUR_PREDECLARED_TTFT_SLO --slo-e2e-ms YOUR_PREDECLARED_E2E_SLO \
  --manifest results/p3/trials_v071.json --output-dir results/p3/L0_s101_r2_v071
```

三臂 runner 的 `--config` 始终指向同一 candidate；L0 后端则加载 legacy，runner 会推导并核对两者关系。以 32 个实际 family 为例，`warmup.audit.json` 应恰有 32 个唯一 dispatch/finish，实际引擎匹配且 cached=0；具体数以 trace 去重后的 family 数为准，不能手填或放宽。

L0 完成后，按 [原手册 §5](16_phase_load_and_paper_benefits.md#5-预测通过后同期三臂诊断) 逐臂完整重启：L1 后端换 phase 配置和新 L1 日志，runner 换 `--arm L1`、status/journal/output 路径；A0 使用 `off`、`OBSERVE_EVENTS=0`、无自定义 scheduler，runner 传 `--arm A0` 且不传 status/journal。三臂共用 `trials_v071.json`、同一 trace/seed/rate/SLO/预热映射，配对保持在 6 小时窗口内。

```bash
python scripts/compare_trials.py --manifest results/p3/trials_v071.json \
  --baseline L0 --candidate L1 --output results/p3/L1_vs_L0_v071.json
python scripts/compare_trials.py --manifest results/p3/trials_v071.json \
  --baseline A0 --candidate L1 --output results/p3/L1_vs_A0_v071.json
```

若启动检查失败，保留该目录并反馈错误/阶段，不清除计数重跑。如果 readiness 超时是 events/metrics 不新鲜，应先修复观测链；单纯调大等待时间不能把无效证据变成有效。

## 4. 本地验证与下一步

新增回归执行真实 `install()` 惰性 factory、固定原生 selector/completion 和实际 HTTP 客户端（MockTransport），覆盖 L0/L1 的“文件不存在→第一条定向预热建状态→冷预热对账→压测→计数归零”。维护 flush 在 fixture 中模拟，不把此项称作真实 NPU 或服务器周期任务验收。另测 status 延迟创建、旧快照、完成滞后、metrics/events/原生计数等待，以及旧探针、错 PID/config、重复/错 engine/假 cached、observer 丢失和有界超时拒绝。

下一步仍是单 seed 三臂机制诊断，尚不进入多 seed 容量宣称。反馈三臂 `run.json`、summary、warmup audit、两份 compare，以及 L1 的实际 active/fallback 计数。预测已通过，但 rank 0 的校准优势是否能改善 P50/E2E 并保住 P99，需要这轮真实选路数据决定。
