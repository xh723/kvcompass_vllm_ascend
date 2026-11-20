# 0.6.4：回答当前 KVCompass 相比原生 DP 是否有收益

**历史实验手册。** 本轮同期 A0/A3 已完成；结果与后续操作见 [0.7.0 收益复核](16_phase_load_and_paper_benefits.md)。本页冻结的 0.6.3 core 保持不变，故 0.7.0 上重新运行本页 live capture/runner 会拒绝新 core；分析已保存的历史报告仍受支持。需要重做旧实验时使用独立的旧版本 checkout。

## 1. 对 P1 的审核

根据用户汇总，接受 0.6.3 P1：1000/1000、32 个 family 冷预热、完整关联、无 TTL/view clear，目录漏报已消除。记录见 `evidence/server_feedback_v063_2026-11-20.json`。开发端未连接服务器，raw JSON 未复制到本机。

当前结论是：**已修复实现缺陷，历史 A3 的长尾 TTFT 明显改善；相对当前纯原生 DP 的净收益尚未测得。** 需要新的同期 A0，不能拿旧 A0 的 766ms 直接宣布已超越原生。

几处归因需修正：

- 目录可见性由 metadata lease 修复，不是 lambda；本轮没有改价格或队列系数。
- P50 基本不变不能证明首次冷计算主导。约 7.66M cached 意味着绝大多数请求已复用前缀，剩余 prefill、固定服务成本和竞争还未拆开。
- 324/489/94/93 的前两 rank 占 81.3%，HHI≈0.3616。最大 share 略降不足以说明更均衡；此前明确给出的 0.503 来自 A4，旧 A3 的分配须按其原 summary 核对。请求数也不是实际 GPU 工作量。
- 四 rank 类似的约 173ms 预测误差可能包含共同服务项；不能直接称为纯队列低估，也不能给所有 rank 随意加同一常数。lambda 是价格，不是时延预测；加常数到 q 还可能改变 lambda。

相对历史 A0，当前 P99 TTFT 有改善信号，但 P50/E2E P99 较高。下一轮分别报告这些指标，不强行汇总成一个无条件的“有收益”。rate=2 下 goodput 接近到达率也不能证明最大吞吐。

## 2. 冻结实现，复用刚完成的 P1

0.6.4 只增加对照工具和结果分析；`evidence/benefit_core_freeze_v063.json` 固定 0.6.3 的 15 个推理源文件 SHA256。仅排除版本常量 `__init__.py`，不改路由/负载模型，不需要重建 native。

为了省一次 A3 的完整重启与压测，可复用刚完成的 P1，但需要：

1. **先不要停止 API PID 101800**；先从仍运行的实例捕获实际启动证据并绑定到 P1 的 process epoch。
2. 新 A0 与 P1 A3 的测量起点间隔默认不超过 **6 小时**。窗口必须在本轮运行前确定，不能为了接纳旧数据在看结果后扩大。若 P1 太旧或进程已结束，先完整重启重做一次 A3，再捕获它。
3. 同一容器/PID namespace 与 Python 环境执行工具。启动证据只保存允许的参数和两个 KVCOMPASS 开关，不输出完整 cmdline/environ，以免包含 API 凭据。

```bash
git pull --ff-only origin main
python -m pip install --no-deps -e .
python -m pytest -q

# 在停止 P1 后端之前执行；路径按实际 P1 目录替换。
python scripts/capture_benefit_launch.py \
  --p1-dir results/p1_A3_v063_s101_r2 --api-pid 101800 \
  --output results/p1_A3_launch_v064.json
```

工具验证已通过的 P1、实际 PID/启动时间、DP4×TP2、模型路径、graph/batch/seq 参数和 active 观测设置。实际 vLLM/Ascend/torch/torch-npu 包版本会记录并在两臂间核对。权重 revision、CANN、完整 EngineCore 重启和无其他流量仍是操作者记录的条件，不能仅由 `/proc` 独立证明。

进程识别也核对了官方 [v0.30.0 CLI 的单 API 分支](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/cli/serve.py#L139)；工具另支持沿父进程查启动参数，最终仍以服务器真实采集为准。

## 3. 完整重启为纯原生 A0，只再跑一臂

先按原 supervisor 完整停止 P1 后端。启动 A0 时使用 `serve_backend.sh`：

```bash
export KVCOMPASS_INPROCESS_MODE=off
export KVCOMPASS_OBSERVE_EVENTS=0
setsid nohup bash scripts/serve_backend.sh > logs/benefit_A0_v064.backend.log 2>&1 < /dev/null &
echo $! > logs/benefit_A0_v064.pid
```

确认 ready，读取启动日志里的 **APIServer 实际 PID**。不要用 nohup 包装 PID，不跑 smoke、不手工预热、不加入其他推理。下面将 `ACTUAL_API_PID` 替换为该 PID：

```bash
python scripts/run_native_trial.py \
  --p1-dir results/p1_A3_v063_s101_r2 \
  --candidate-launch results/p1_A3_launch_v064.json \
  --api-pid ACTUAL_API_PID --workload results/hot_8k_seed101.jsonl \
  --trial-dir results/native_pair_v064_s101_r2
```

runner 在发流量前核查 A0：mode=off、OBSERVE_EVENTS=0、没有自定义 scheduler 和 KV events，且两臂共同启动参数/包版本一致。随后用同 trace 顺序/rank 映射做全冷预热，复制 P1 的 seed、rate、concurrency、timeout 和预声明 SLO，再运行同一个 benchmark。API 进程及参数会在试验后复核，输入/旧 P1 不改写。已有 trial 目录拒绝覆盖，失败不自动重试。

A0 不加载项目 API 索引或 engine event hook，因此没有本项目的 rank/目录计数；工具将其保留为 unknown。首次 cached=0 只证明该前缀未复用，完整后端重启与隔离流量仍要如实执行。所有客户端失败也作为结果保留，不能为了漂亮延迟删除失败请求。

## 4. 怎么读“有没有收益”

输出目录包含 `run.json`、`benchmark.summary.json`、`warmup.json`、两臂 launch/参考快照、`benefit.manifest.json` 和 `benefit.json`。`run.passed` 表示试验/证据完整，不等于每个请求成功或 KVCompass 更快。

`benefit.json` 逐项给出 A3 相对 A0 的变化：

| 指标 | 改善方向 | 判断用途 |
| --- | --- | --- |
| TTFT P50/P95/P99、arrival TTFT P99 | 负 change% | 同时看中位数和长尾，不能只选有利分位数 |
| E2E P99 / arrival E2E P99 | 负 change% | 查看 decode 竞争及完整用户体验 |
| `slo.arrival_goodput_req_s` | 正 change% | 预声明 TTFT+E2E 双 SLO；不是 offered rate 或完成吞吐 |
| failures、输出 tokens、cached tokens、client queue | 作为约束和解释 | 延迟是成功请求条件下的统计，不能忽略失败和工作量 |

120s 到达窗口另外报告实际零缓存次数与 TTFT，用来区分原生初期复制成本和后续行为。不能把窗口当独立 seed。若整段 P99 改善而后段原生更快，应明确收益依赖持续新文档/工作集，而不是稳定热缓存下全面加速。

一对 seed=101 只回答该 workload 的方向，CI 留空，不宣称容量提升。即使 TTFT P99 改善而 P50/E2E 退化，也应报告为取舍。结果正负均保留。

## 5. 首个配对之后

若首对显示有业务价值，再按 docs/11 的流程做至少 5 个独立 seeds，交替 A0→A3 与 A3→A0，每臂独立完整重启、同 trace/warmup，正式每 trial 建议至少 5000 请求。更长 trial 可检验原生复制后的稳态；还需 rate sweep 才能回答最大 SLO goodput。先完成 8K 场景，再选代表性 32K/64K 工作集。

既有 `warm_workload.py` / `benchmark.py` / `record_trial.py` 可执行正式两臂；通用启动采集支持 `--conditions configs/r4_conditions.json --arm A0|A3 --api-pid PID`。原生臂在测量前后各采一次。对本版 benefit manifest 追加记录时，`record_trial.py` 还需 `--launch`、`--records`，A0 另需 `--launch-after`。随后运行：

```bash
python scripts/report_benefit.py --manifest results/native_pair_v064_s101_r2/benefit.manifest.json \
  --output results/current_benefit_v064.json
```

报告按 rate、独立 seed 配对计算变化；至少 5 对才提供描述性 bootstrap CI，另列是否交替顺序。CI 不能弥补错误初态、单一 workload 或缺少容量拐点，不使用历史 R4 manifest 冒充新对照。

本轮先反馈 `native_pair_v064_s101_r2/run.json`、`benefit.json` 和原生 `benchmark.summary.json` 摘要即可。此时就能给出当前 8K/rate=2 下的同期收益或取舍；负载模型调整留到这次当前版本对照之后，避免边改策略边换基线。
