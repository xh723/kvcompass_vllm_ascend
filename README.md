# KVCompass on vLLM Ascend：DP4 × TP2 首版

本目录包含论文与源码解读、面向你当前机器的实施计划，以及已经编写并在本地 CPU 环境验证的发现与路由服务。目标保持为：昇腾 910B4 单机 8 卡、4 个 DP 实例、每实例 TP=2、Qwen3.5-9B、vllm-ascend 0.30.0、torch 2.10.0+cpu / torch_npu 2.10.0.post7。

**当前交付是可进入实机联调的首版，尚无 910B 推理、ACL Graph 或性能提升的实测结论。** 当前工作空间是 Windows，未提供远程服务器连接；本地没有 torch_npu/NPU。默认配置关闭缓存亲和，直到启动日志确认真实 cache groups，再由脚本生成开启亲和的配置。这一默认值避免把 full-attention 的局部命中误认为整个 Qwen3.5 模型可复用。

## 建议阅读顺序

1. [论文与源码详细解读](docs/01_paper_and_source.md)：算法、公式、实现位置和原型差异。
2. [适配设计与分阶段计划](docs/02_design_and_plan.md)：架构、任务依赖、每阶段交付和验收条件。
3. [服务器操作手册](docs/03_runbook.md)：从版本采集到启动、校准、故障排查的完整命令。
4. [实验与论文穿刺](docs/04_experiments_and_research.md)：对照实验、消融、统计口径和可研究问题。
5. [实现状态与限制](docs/05_implementation_status.md)：已经验证和仍需实机确认的边界。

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

本地验证：**45 项测试通过**，包含原始上游 msgspec/ZMQ 发布器，以及原始 BlockPool 事件生成函数的协议回归；后者使用轻量 cache 对象，不代表已经运行 NPU 推理。完整记录见 `results/local_verification.json` 和 `results/local_pytest.xml`。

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
python scripts/calibrate_prefill.py
kvcompass-ascend --config configs/dp4_tp2_calibrated.json --port 2410 --log-file logs/router.jsonl
```

初次联调可用 `EXECUTION_MODE=eager bash scripts/serve_backend.sh` 验证，之后回到默认 `graph`，与原部署的 `FULL_DECODE_ONLY` 比较。实际实机验收顺序、事件捕获命令及 native Ludo 切换见运行手册。

## 三项必须明确的版本事实

- 你提供的 devkit 源码 `version.cmake` 写的是 **9.1.0**。它是开发套件源码，不能代表服务器上完整 CANN toolkit/runtime/driver 的安装版本。
- 本地 `vllm-ascend-0.30.0/mkdocs.yml` 的发布配置写的是 **CANN 9.2.0**，requirements 明确包含 torch 2.10.0、torch-npu 2.10.0.post7。官方发布反馈页还出现 9.2.1，说明不能把不同时间的发布说明混为同一个固定环境。
- 因此保留你的 9.1.0 环境约束，先采集实际版本并验证现有 serving/APC。此处没有自动升级、替换或重编译你的 CANN、torch 和 vllm-ascend。

`qwen3.8` 在当前命令中是 API 模型别名；这里的模型架构与缓存语义仍依据磁盘上的 **Qwen3.5-9B**。
