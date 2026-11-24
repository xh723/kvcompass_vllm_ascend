# KVCompass on vLLM Ascend：DP4 × TP2

本目录包含论文与源码解读、面向昇腾 910B4 单机 8 卡的发现与路由实现。已验收路径为 Qwen3.5-9B / DP4×TP2；正式目标迁移至用户 Qwen3.8-27B（所给配置架构为 Qwen3_5ForConditionalGeneration），BF16 DP2×TP4 或实际 W8A8 DP4×TP2 需先验证可部署性。后端仍为 vllm-ascend 0.30.0、torch 2.10.0+cpu / torch_npu 2.10.0.post7。

**当前版本 0.9.3。** V5 实机显示共享 beta 收敛了本次低复用 decode 偏向，但仍未通过高复用吞吐保留门槛。新增 V6 可选 completion 预留：只改变 V5 的 residual 工作量释放时机，首 token 后保持路由估计至请求结束，同时将真实阶段计为 decode。默认仍是原 first_token/V1 行为。启动器和 layout 配置生成器支持更换模型、DP/TP、精度命名空间；不继承 9B 的实测 beta。开发端为 Windows，无 NPU / 远程服务器连接，V6 与 27B 收益待测。

**正式性能评测沿用服务器现有 AISBench 和 `aisbench_auto_tools_prefix`，直接指定用户原始文件，输出 512 / 客户端并发 64。** 当前按 [V6 与 27B 手册](docs/23_completion_reservation_and_27b.md)：优先确定可运行的 27B 原生配置；27B 尚未就绪时可只新跑 9B 的 30%/80% V6 作机制验证。完整 TTFT / TPOT / E2E / Output Token Throughput 仍取自 AISBench。

**A0 按数据集固定复用已验收结果，不因 KVCompass 代码迭代重新测试。** 30% 已由用户指定固定为 `hit30_A0_t03`，80% 为既有 `hit80_A0_t01`；其余组沿用已固定的对应产物。本轮仅执行 KV 候选，模型、后端或测量条件改变时再为新条件建立原生基线。

## 建议阅读顺序

1. [论文与源码详细解读](docs/01_paper_and_source.md)：算法、公式、实现位置和原型差异。
2. [适配设计与分阶段计划](docs/02_design_and_plan.md)：架构、任务依赖、每阶段交付和验收条件。
3. [服务器操作手册](docs/03_runbook.md)：从版本采集到启动、校准、故障排查的完整命令。
4. [实验与论文穿刺](docs/04_experiments_and_research.md)：对照实验、消融、统计口径和可研究问题。
5. [实现状态与限制](docs/05_implementation_status.md)：已经验证和仍需实机确认的边界。
6. [服务器反馈与下一轮操作](docs/06_server_feedback_and_next_steps.md)：CANN 修正、prefixes=0 分析、升级命令与反馈清单。
7. [原生 Ludo 与性能测量](docs/07_native_and_measurement_iteration.md)：最新验收、构建、同代理基线、独立消融和缓存初态控制。
8. [原生移植修复与单 API 路线](docs/08_native_portability_and_inprocess_plan.md)：aarch64 崩溃修复、重测命令、参考文档评审及内嵌接入计划。
9. [API 内 shadow 验收](docs/09_inprocess_shadow_runbook.md)：R1 通过记录、0.4.0 插件、启动与 R2 自动验证。
10. [API 内 active 验收](docs/10_inprocess_active_runbook.md)：R2 通过记录、0.5.0 阶段预留、启动、繁忙持有者与回退验证。
11. [native、真实断流与收益测试](docs/11_native_faults_and_benefit_runbook.md)：R3 分析、论文功能差距、A4 接入、故障验收与 A0–A4 公平收益命令。
12. [缓存价值判断与 pilot 分析](docs/12_locality_oracle_and_pilot_analysis.md)：0.6.0 实机结果、负载模型限制、独立热/冷对照、机会统计与 0.6.1 identity 优化。
13. [目录 lease 修复与投入计划](docs/13_visibility_lease_and_investment_plan.md)：0.6.1 汇总复核、零声明与实际缓存对账、健康流 TTL 修复、跨 TTL 验收和后续投入顺序。
14. [P1 同 trace A3 诊断](docs/14_p1_diagnostic_trial.md)：0.6.2 审核、一次命令的干净试验、历史 A3 对照、预测误差与后续分支。
15. [当前版本对原生 DP 的收益](docs/15_current_native_benefit.md)：P1 审核、冻结实现、近期候选复用、纯 A0 核查和同期分指标报告。
16. [收益复核与阶段负载校准](docs/16_phase_load_and_paper_benefits.md)：同期结果、论文收益口径、0.7.0 实测模型、定向校准与 A0/L0/L1 诊断。
17. [惰性启动修复与三臂续测](docs/17_lazy_startup_trial_fix.md)：0.7.0 校准审核、status 启动死锁修复、严格预热对账和 0.7.1 续测。
18. [现有 AISBench 业务评测](docs/18_business_32k_512_c64.md)：直接使用用户 80%/50%/30% 原始数据、32K/512/C64、公平两臂和完整性能结果。
19. [业务收益审核与保守亲和](docs/19_business_results_and_guarded_affinity.md)：六次结果复核、真实输入与路径纠正、切点上限、可开关准入和阶段竞争诊断。
20. [业务日志校准联合评分](docs/20_journal_phase_model.md)：回退代价分析、独立 epoch 非负拟合、范围保护与候选收益验证。
21. [复用优势门控对照](docs/21_reuse_only_ablation.md)：0.9 校准审核、参数标定与模型训练的区别、不依赖拟合的 V4 及同版测试。
22. [共享 beta 单因素试验](docs/22_shared_beta_ablation.md)：V4 结果边界、同构先验配置、固定 A0 与最小 V5 测试。
23. [预留生命周期与 27B 迁移](docs/23_completion_reservation_and_27b.md)：V5 审核、V6 单因素、DP/TP 可配置部署、新模型 layout/校准和性能/精度验收。

## 核心选择

保留 `vllm serve ... --data-parallel-size 4 --tensor-parallel-size 2 --port 2411`。已验证的代理入口 2410 仍用于诊断与对照；新路径直接进入 2411，使用已渲染 tokens，active 提供 rank、原 selector 负责唯一派发登记，shadow 只观察。TP 内部的 2 张卡共同组成一个缓存持有者，8 张卡不能被当成 8 个独立持有者。下图展示此前已验收的 2410 代理路径。

```mermaid
flowchart LR
    U[OpenAI 客户端] --> R[KVCompass CPU 路由器 :2410]
    R -->|请求及 DP rank header| A[vLLM API :2411]
    A --> D0[DP0 / TP2]
    A --> D1[DP1 / TP2]
    A --> D2[DP2 / TP2]
    A --> D3[DP3 / TP2]
    D0 -. KV 事件 :5557 .-> R
    D1 -. KV 事件 :5558 .-> R
    D2 -. KV 事件 :5559 .-> R
    D3 -. KV 事件 :5560 .-> R
    A -. 每 rank 负载 metrics .-> R
```

新代码不改 attention kernel、模型权重或 KV 张量布局。KVCompass 主路径把请求送到缓存所在处；它不是默认把各实例的 KV 物理汇成一个池。原论文中的 CPU 分层和主动副本策略被安排为后续独立验收项。

## 文件组成

| 位置 | 内容 |
| --- | --- |
| `src/kvcompass_ascend/events.py` | BlockStored/Removed/Cleared、父链、混合模型组证据、PUB/重放/断线处理 |
| `src/kvcompass_ascend/policy.py` | 论文联合评分、容量价格、缓存 belief、负载估计、可选热副本计划 |
| `src/kvcompass_ascend/index.py` | 2-bit 持有者集合、exact 参考后端、作者原生 Ludo CP/DP 后端 |
| `src/kvcompass_ascend/service.py` | OpenAI 代理、后端 tokenize、DP 定向、SSE、请求清理 |
| `src/kvcompass_ascend/vllm_plugin.py`、`inprocess.py`、`active.py` | opt-in shadow/active、源码契约、原生生命周期、阶段预留和回退 |
| `src/kvcompass_ascend/diagnostics.py` | AsyncScheduler 启动时打印真实 KV cache layout、安装事件适配 |
| `src/kvcompass_ascend/engine_events.py` | 修正 sparse Mamba hash/token 区间，复用事件只声明真实驻留 checkpoint |
| `scripts/` | 环境采集、部署、事件捕获/重放、校准、压测和原生索引验证 |
| `configs/dp4_tp2.json` | 对应现有部署的初始配置，待实机校准 |
| `tests/` | 逻辑、代理、真实上游消息格式和 ZMQ 发布器协议测试 |
| `evidence/` | 论文全文提取、固定 v0.30.0 上游接口源码及 SHA256 清单 |

本地 **385 项 CPU 测试通过**，新增 completion 的实际选路影响、真实阶段/保留估计分离、finish/abort/error/send/close 结算、两种释放模式 smoke 评估及不同 DP/模型 layout 配置回归。新测试报告与私有机器配置在本地保存，不提交；既有 `results/` 验证文件和交付 manifest 属于历史交付，本轮以 Git 提交和 pytest 结果为准。V6 和 27B 的 NPU 收益待测。

## 最短执行路径

当前业务收益迭代请直接使用 [docs/23](docs/23_completion_reservation_and_27b.md)。以下是从零开始的历史完整路径。

以下命令在 **910B Linux 服务器的现有 vLLM Python 环境**执行，工作目录是本项目目录。不要用本地 Windows Python 启动 NPU 推理。

```bash
python -m pip install -e '.[test]'
python scripts/preflight.py --npu --output results/preflight.json
python -m pytest -q
```

详细核对 `results/preflight.json` 后，使用运行手册启动带事件的后端。脚本不会停止现有 2411 服务；需要在你安排的重启窗口使用，已有进程占用端口时应先按现有运维方式处理。

```bash
mkdir -p logs
setsid nohup bash scripts/serve_backend.sh > logs/dp4_tp2_events.log 2>&1 < /dev/null &
echo $! > logs/dp4_tp2_events.pid

python scripts/configure_from_log.py --log logs/dp4_tp2_events.log
python scripts/smoke_backend.py
# 按手册 C 捕获事件并通过 --require-prefixes 回放验收，再继续 D。
python scripts/calibrate_prefill.py
kvcompass-ascend --config configs/dp4_tp2_calibrated.json --port 2410 --log-file logs/router.jsonl
```

初次联调可用 `EXECUTION_MODE=eager bash scripts/serve_backend.sh` 验证，之后回到默认 `graph`，与原部署的 `FULL_DECODE_ONLY` 比较。实际实机验收顺序、事件捕获命令及 native Ludo 切换见运行手册。

## 已确认的版本与布局

- 用户修正及服务器 preflight 汇总：**CANN 9.2.1**，路径 `/usr/local/Ascend/cann-9.2.1`，aarch64 / EulerOS 2.11 / Python 3.12.16；vLLM 0.30.0+empty、vllm-ascend 0.30.0、torch 2.10.0+cpu、torch-npu 2.10.0.post7。
- 实际 cache groups：group 0 为 8 层 full attention，group 1/2/3 各为 8 层 Mamba；四组 block_size 均为 **640**。各 rank 的 cold=0、repeat=7680/8193，DP 定向和 APC 已获实机反馈支持。
- 新提供的 `runtime-v9.2.1` 目录内实际为 `runtime-9.2.0`，组件 `version.cmake` 写 9.2.0。它用于 Runtime 接口参考，不覆盖容器已确认的 9.2.1。旧 devkit 9.1.0 留作历史证据，不再作为部署约束。

`qwen3.8` 在当前命令中是 API 模型别名；这里的模型架构与缓存语义仍依据磁盘上的 **Qwen3.5-9B**。
