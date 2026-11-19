# KVCompass on vLLM Ascend：DP4 × TP2

本目录包含论文与源码解读、面向你当前机器的实施计划，以及已经编写并在本地 CPU 环境验证的发现与路由服务。目标保持为：昇腾 910B4 单机 8 卡、4 个 DP 实例、每实例 TP=2、Qwen3.5-9B、vllm-ascend 0.30.0、torch 2.10.0+cpu / torch_npu 2.10.0.post7。

**当前版本 0.3.1。服务器已确认 HBM 发现和真实路由 APC 闭环；0.3.0 原生编译通过，但首次插入因 unsigned-char 缺陷 SIGSEGV。** 本版修复整条 Ludo/Othello 有符号依赖、拒绝旧 binary、增加构建后插入检查与阶段 journal。探索性性能数据仍有缓存初态混杂。开发工作空间是 Windows，没有 NPU 或远程服务器连接；服务器结果来自用户反馈，本版 native 修复仍需实机重测。

当前服务器先执行 [0.3.1 修复重测与后续方案](docs/08_native_portability_and_inprocess_plan.md)，可复用现有 2411 和 exact 路由。后续主线采用 API 进程内 off/shadow/active 接入，保留原生派发生命周期；该内嵌适配尚未交付。

## 建议阅读顺序

1. [论文与源码详细解读](docs/01_paper_and_source.md)：算法、公式、实现位置和原型差异。
2. [适配设计与分阶段计划](docs/02_design_and_plan.md)：架构、任务依赖、每阶段交付和验收条件。
3. [服务器操作手册](docs/03_runbook.md)：从版本采集到启动、校准、故障排查的完整命令。
4. [实验与论文穿刺](docs/04_experiments_and_research.md)：对照实验、消融、统计口径和可研究问题。
5. [实现状态与限制](docs/05_implementation_status.md)：已经验证和仍需实机确认的边界。
6. [服务器反馈与下一轮操作](docs/06_server_feedback_and_next_steps.md)：CANN 修正、prefixes=0 分析、升级命令与反馈清单。
7. [原生 Ludo 与性能测量](docs/07_native_and_measurement_iteration.md)：最新验收、构建、同代理基线、独立消融和缓存初态控制。
8. [原生移植修复与单 API 路线](docs/08_native_portability_and_inprocess_plan.md)：aarch64 崩溃修复、重测命令、参考文档评审及内嵌接入计划。

## 核心选择

保留 `vllm serve ... --data-parallel-size 4 --tensor-parallel-size 2 --port 2411`。新增 CPU 路由入口 `2410`，每次请求通过 `X-data-parallel-rank` 指定 0..3 中的一个实例。TP 内部的 2 张卡共同组成一个缓存持有者，8 张卡不能被当成 8 个独立持有者。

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
| `src/kvcompass_ascend/diagnostics.py` | AsyncScheduler 启动时打印真实 KV cache layout、安装事件适配 |
| `src/kvcompass_ascend/engine_events.py` | 修正 sparse Mamba hash/token 区间，复用事件只声明真实驻留 checkpoint |
| `scripts/` | 环境采集、部署、事件捕获/重放、校准、压测和原生索引验证 |
| `configs/dp4_tp2.json` | 对应现有部署的初始配置，待实机校准 |
| `tests/` | 逻辑、代理、真实上游消息格式和 ZMQ 发布器协议测试 |
| `evidence/` | 论文全文提取、固定 v0.30.0 上游接口源码及 SHA256 清单 |

本地验证：**77 项 CPU 测试通过**。包含有符号修复准备、旧 binary 拒绝、first-insert checkpoint、SIGSEGV 阶段保留，以及原有协议/路由回归。它们不替代编译后的 C++ oracle；本版需服务器重建原生扩展。记录见 `results/local_verification.json` 和 `results/local_pytest.xml`。

## 最短执行路径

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
