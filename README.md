# KVCompass on vLLM Ascend（单机多实例 HBM / DRAM / SSD 三级调度）

从 `a8fe620` 升级三级卸载部署时，请按[分段计价与升级验收](docs/36_tier_routing_validation.md)用新启动日志重绑布局，检查 MTP 验证组与外层观测。旧稿中的已完成测试可离线复核。

面向昇腾 910B4 单机多卡（如 8 卡 DP4×TP2 / DP2×TP4）的 KVCompass 缓存感知路由与分级调度实现，当前分支 **`main-0.30.0`** 面向 **vLLM / vLLM Ascend 0.30.0+、CANN 9.2.1、torch 2.10.0+cpu、torch_npu 2.10.0.post7**。

本仓库同时支持三种部署形态（均复用同一套进程内 `kvcompass_inprocess` 插件与权威 `EngineState` 目录，不修改 attention kernel、模型权重或 KV 张量布局）：

| 部署模式 | 存储层级 | 启动脚本 | 适用场景 |
| --- | --- | --- | --- |
| **模式 A：纯 HBM 调度** | HBM | `scripts/serve_backend.sh` + `scripts/serve_active.sh` | 无外部卸载，仅跨 DP 实例做本地 HBM 前缀亲和与负载均衡 |
| **模式 B：独立 HBM + Host DRAM** | HBM + 每卡私有 pinned DRAM (`KVCompassCPUOffloadConnector`) | `scripts/serve_backend.sh` + `scripts/serve_active.sh` (`KVCOMPASS_ENGINE_STATE_DRAM=1`) | 无需外部 MemCache/SSD，单机利用宿主内存扩大 KV 容量 |
| **模式 C：叠加三级卸载（完整三级调度）** | HBM + 共享 MemCache DRAM + 共享 DirStore SSD (`AscendStoreConnector`) | `scripts/deploy_offload_kvcompass_030.sh` (`KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1`) | 叠加 MemFabric + MemCache + DirStore 三级卸载，统一对 HBM/DRAM/SSD 净收益选路 |

---

## 目录

1. [前置环境与插件安装](#1-前置环境与插件安装)
2. [完整部署流程（Clone 到 Active 上线）](#2-完整部署流程clone-到-active-上线)
   - [2.1 第 1 步：准备基础配置](#21-第-1-步准备基础配置)
   - [2.2 第 2 步：拉起原生基线采集缓存布局日志](#22-第-2-步拉起原生基线采集缓存布局日志)
   - [2.3 第 3 步：标定全部系数（β / γ_dram / γ_ssd）](#23-第-3-步标定全部系数β--γ_dram--γ_ssd)
   - [2.4 第 4 步：绑定引擎契约与配置（含可选实时负载模型）](#24-第-4-步绑定引擎契约与配置含可选实时负载模型)
   - [2.5 第 5 步：拉起 KVCompass Active 服务](#25-第-5-步拉起-kvcompass-active-服务)
   - [2.6 第 6 步：就绪门控与功能验收](#26-第-6-步就绪门控与功能验收)
3. [核心架构与文件组成](#3-核心架构与文件组成)
4. [关键环境变量与运维排障](#4-关键环境变量与运维排障)
5. [进阶文档索引](#5-进阶文档索引)

---

## 1. 前置环境与插件安装

以下命令在 **昇腾 Linux 服务器的 vLLM Python 环境** 中执行，工作目录为本仓库根目录。

### 1.1 系统前提检查

- 确认 vLLM / vLLM Ascend（0.30.0+）、CANN 9.2.1、`torch_npu` 已安装；若使用**模式 C（三级卸载）**，需预先安装 `memfabric_hybrid` 与 `memcache_hybrid`（含 `DirStore`）。
- **容器 `/dev/shm` 扩容（关键）**：vLLM 0.30.0 `ShmRingBuffer` 启动至少需要 160 MiB；若容器默认 `/dev/shm` 仅 64 MB，启动 `EngineCore` 会直接失败。建议先扩容（模式 C 的 `deploy_offload_kvcompass_030.sh` 会自动执行）：

```bash
mount -o remount,size=32G /dev/shm   # 模式 A/B；模式 C 用 host_shm 时需大于 8 * MEM_PER_NPU（如 512G）
```

### 1.2 干净安装 KVCompass 插件与环境自检

使用 [scripts/reinstall_clean.py](scripts/reinstall_clean.py) 会清理历史安装残留、以 editable 模式重新安装当前仓库，并审计已注册的 vLLM 插件入口点（仅保留 `kvcompass_inprocess` 与 `kvcompass_batch_profile`）：

```bash
git clone <repo-url> kvcompass_vllm_ascend
cd kvcompass_vllm_ascend
git checkout main-0.30.0

# 1) 干净安装插件并审计 entry points（如离线环境可加 --no-build-isolation）
python scripts/reinstall_clean.py

# 若只需运行 CPU 单元测试且缺少测试依赖：
# pip install pytest pytest-asyncio msgspec

# 2) 验证插件安装完整性
python -m kvcompass_ascend.installation

# 3) 硬件与环境预检
python scripts/preflight.py --npu --output results/preflight.json

# 4) 运行全量 CPU 单元测试（当前 756 passed）
pytest -q
```

> **重要提示（`VLLM_PLUGINS`）**：不要把 `VLLM_PLUGINS` 写死为仅 `kvcompass_inprocess`，否则会屏蔽 `vllm_ascend` 自带的 `ascend_kv_connector` / `ascend_model` 等插件（导致 `AscendStoreConnector` 无法注册）。保持 `VLLM_PLUGINS` 未设置即可，或仅在已有值后追加 `,kvcompass_inprocess`。

---

## 2. 完整部署流程（Clone 到 Active 上线）

全流程 6 步：**基础配置 → 原生基线采集布局 → 系数标定 → 绑定契约 → 拉起 Active → 门控验收**。

### 2.1 第 1 步：准备基础配置

以 [configs/dp4_tp2.json](configs/dp4_tp2.json) 为模板复制一份本地基配置（如 `configs/base.local.json`），核对 `upstream`（默认 `http://127.0.0.1:2411`）、`served_model`、`workers`（等于 `DP_SIZE`）和 `namespace`（不同模型/精度/拓扑必须使用唯一 `namespace`）：

```bash
cp configs/dp4_tp2.json configs/base.local.json
```

> 也可直接用 `scripts/configure_from_log.py --workers <DP> --served-model <name> --namespace <unique-ns>` 在绑定时自动重设目标模型拓扑（会拒绝复用旧模型拟合先验）。

---

### 2.2 第 2 步：拉起原生基线采集缓存布局日志

先以 **`KVCOMPASS_INPROCESS_MODE=off`**（原生 DP 路由，不接管选路）启动一次服务，供 `InspectAsyncScheduler` 在每个 DP rank 打印权威 `KVCOMPASS_LAYOUT` 日志，同时也直接用于下一步系数标定。

#### 模式 A：纯 HBM 调度

```bash
mkdir -p logs
MODEL_PATH=/path/to/model SERVED_MODEL_NAME=qwen3.8 DP_SIZE=4 TP_SIZE=2 \
KVCOMPASS_INPROCESS_MODE=off KVCOMPASS_ENGINE_STATE_ENABLED=1 KVCOMPASS_ENGINE_STATE_DRAM=0 \
  setsid nohup bash scripts/serve_backend.sh > logs/layout_hbm.log 2>&1 < /dev/null &
```

#### 模式 B：独立 HBM + Host DRAM（`KVCompassCPUOffloadConnector`）

```bash
mkdir -p logs
MODEL_PATH=/path/to/model SERVED_MODEL_NAME=qwen3.8 DP_SIZE=4 TP_SIZE=2 \
KVCOMPASS_INPROCESS_MODE=off \
KVCOMPASS_ENGINE_STATE_ENABLED=1 \
KVCOMPASS_ENGINE_STATE_DRAM=1 \
KVCOMPASS_DRAM_CPU_BYTES=85899345920 \
KVCOMPASS_DRAM_LAZY_OFFLOAD=0 \
  setsid nohup bash scripts/serve_backend.sh > logs/layout_dram.log 2>&1 < /dev/null &
```

> 启动完成后，在 `logs/layout_dram.log` 中应能看到全部 TP worker 打印 `KVCompass DRAM: registered ...`，以及全部 DP rank 打印 `KVCOMPASS_LAYOUT ... "engine_state_dram": true`。

#### 模式 C：叠加三级卸载（`AscendStoreConnector` + MemCache DRAM + DirStore SSD）

```bash
mkdir -p logs
MODEL_PATH=/path/to/model SERVED_NAME=qwen3.8 VLLM_PORT=2411 DP_SIZE=4 TP_SIZE=2 \
MEM_PER_NPU=40 KV_DIR=/home/kvcache PROTOCOL=device_rdma \
KVCOMPASS_INPROCESS_MODE=off \
KVCOMPASS_ENGINE_STATE_ENABLED=1 \
KVCOMPASS_ENGINE_STATE_OFFLOAD=1 \
KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1 \
  setsid nohup bash scripts/deploy_offload_kvcompass_030.sh > logs/layout_3tier.log 2>&1 < /dev/null &
```

> 单机如无 RoCE/RDMA 条件可将 `PROTOCOL=host_shm`。若仅需 HBM-only 对照臂，可将 `KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=0`。

等待健康检查通过：

```bash
curl -sf http://127.0.0.1:2411/health
```

---

### 2.3 第 3 步：标定全部系数（`β` / `γ_dram` / `γ_ssd`）

所有系数标定脚本均已内置在 `scripts/` 中，**clone 后可直接运行，无需自写脚本**。所有标定建议在 **服务空闲 + `KVCOMPASS_INPROCESS_MODE=off`** 状态下执行。

#### 3.1 标定 Prefill 系数 `β`（全部模式必做）

使用 [scripts/calibrate_prefill.py](scripts/calibrate_prefill.py)。同构单机多卡**强烈建议加 `--pool-beta`**，将各 rank `β` 池化为均值，避免测量噪声在 `(1+λ)` 放大下引起冷请求和共享层倾斜：

```bash
python scripts/calibrate_prefill.py \
  --config configs/base.local.json \
  --lengths 2048,4096,8192,16384 \
  --repeats 3 \
  --pool-beta \
  --measurements results/prefill_calibration.json \
  --output configs/base_beta.local.json
```

#### 3.2 标定 DRAM 回载系数 `γ_dram`（模式 B / 模式 C 必做）

使用 [scripts/calibrate_reload.py](scripts/calibrate_reload.py)（同 rank、空闲、同匹配深度下配对 HBM 中位数 vs 驱逐后 DRAM 回载中位数，自动校验 `local==0 && external>=min_hit` 与确定性输出 SHA256 一致性）：

- **模式 B（独立 DRAM）**：建议在小 HBM 池（或确保 `evict_count * evict_length` 显著大于单 rank HBM 池容量且不溢出 CPU 池）下运行：

```bash
python scripts/calibrate_reload.py \
  --tier dram \
  --config configs/base_beta.local.json \
  --lengths 8192,24576,40960 \
  --hbm-repeats 5 --reload-cycles 3 \
  --evict-count 6 --evict-length 32768 \
  --measurements results/gamma_dram.json \
  --output configs/base_dram.local.json
```

- **模式 C（MemCache 共享 DRAM）**：如使用混合模型 + MTP（`block_size=384`，chunk `4096`），可用 `--require-mod 4096 --avoid-mod 384` 自动校验长度避开上游 `vllm-ascend 0.30.0` 的边界缺陷：

```bash
python scripts/calibrate_reload.py \
  --tier offload_dram \
  --config configs/base_beta.local.json \
  --lengths 8192,20480,32768,45056 \
  --require-mod 4096 --avoid-mod 384 \
  --hbm-repeats 5 --reload-cycles 3 \
  --evict-count 36 --evict-length 32768 \
  --allow-split-hbm --quiet-seconds 2.0 \
  --measurements results/gamma_offload_dram.json \
  --output configs/base_dram.local.json
```

#### 3.3 标定 DirStore SSD 回载系数 `γ_ssd` 与固定开销 `ssd_fixed_overhead_ms`（模式 C 必做）

为避免跨长度缓存干扰和 Linux OS Page Cache 掩盖真实 NVMe 读盘延迟，**推荐逐档独立重启小 DRAM 池（如 `MEM_PER_NPU=4`）采集，再用 `--fit-from` 离线合并拟合**：

```bash
# 对每个长度 L ∈ {8192, 20480, 32768, 45056, 57344}：
# 1) 以 MEM_PER_NPU=4 KVCOMPASS_INPROCESS_MODE=off 重启 deploy_offload_kvcompass_030.sh
# 2) 运行单档采集（开启 --drop-caches 与 --require-ssd-hits 硬门控）：
python scripts/calibrate_reload.py \
  --tier offload_ssd \
  --config configs/base_dram.local.json \
  --lengths 8192 \
  --require-mod 4096 --avoid-mod 384 \
  --hbm-repeats 5 --reload-cycles 3 \
  --evict-count 10 --evict-length 32768 --evict-all-ranks \
  --allow-split-hbm --drop-caches --quiet-seconds 2.0 \
  --meta-metrics-url http://127.0.0.1:18000/metrics --require-ssd-hits \
  --measurements results/ssd_8192.json

# 全部档位采集完毕后，离线汇总拟合 γ_ssd 与 ssd_fixed_overhead_ms 并直接写入配置：
python scripts/calibrate_reload.py \
  --tier offload_ssd \
  --config configs/base_dram.local.json \
  --fit-from results/ssd_8192.json results/ssd_20480.json results/ssd_32768.json results/ssd_45056.json results/ssd_57344.json \
  --measurements results/gamma_ssd_fit.json \
  --output configs/base_3tier.local.json
```

> 也可在单次服务进程中通过 `--lengths 8192,20480,32768,45056,57344 --output configs/base_3tier.local.json` 一次性完成标定。

---

### 2.4 第 4 步：绑定引擎契约与配置（含可选实时负载模型）

使用 [scripts/configure_from_log.py](scripts/configure_from_log.py) 从第 2 步的原生布局日志自动提取全部 cache group、块对齐与 `engine_contract` 指纹，并将标定好的系数绑定为最终运行配置（任何几何变更如修改 `mamba-cache-dtype` / `max-model-len` / `speculative-config` 后均需重新绑定）：

```bash
# 模式 A（纯 HBM）
python scripts/configure_from_log.py \
  --config configs/base_beta.local.json \
  --log logs/layout_hbm.log \
  --output configs/bound_hbm.local.json \
  --pool-beta --engine-state-period-s 0.025

# 模式 B（独立 HBM + Host DRAM）
python scripts/configure_from_log.py \
  --config configs/base_dram.local.json \
  --log logs/layout_dram.log \
  --output configs/bound_dram.local.json \
  --pool-beta --engine-state-period-s 0.025

# 模式 C（叠加三级卸载：HBM + 共享 MemCache DRAM + 共享 DirStore SSD）
python scripts/configure_from_log.py \
  --config configs/base_3tier.local.json \
  --log logs/layout_3tier.log \
  --output configs/bound_3tier.local.json \
  --pool-beta --engine-state-period-s 0.025
```

> 也可直接用 `--gamma`、`--gamma-ssd`、`--ssd-fixed-overhead-ms` 在绑定命令中覆盖系数；模式 C 绑定时会自动写入 `engine_state_offload_tiers=true`、`cpu_enabled=true`、`cpu_scope="shared"`、`ssd_enabled=true`、`ssd_scope="shared"`。

**（可选）生成观测 / 原生 Ludo 变体与拟合实时负载模型 (`hbm_load_mode=active`)**：

```bash
# 一键生成 exact / observe / native_raw / native_filtered 四组配置
python scripts/configure_hbm.py \
  --config configs/bound_3tier.local.json \
  --layout-log logs/layout_3tier.log \
  --output-dir configs/variants_3tier

# 若已收集独立 train/val 的 observe 模式 journal，可离线拟合实时负载成本模型：
python scripts/fit_hbm_cost.py \
  --config configs/variants_3tier/observe.json \
  --manifest results/hbm_cost_manifest.json \
  --output results/hbm_cost_fit.json \
  --output-config configs/bound_3tier_hbm_load.local.json
```

---

### 2.5 第 5 步：拉起 KVCompass Active 服务

停止第 2 步的原生采集进程后，按对应模式拉起正式 **Active** 服务（请确保配置路径为绝对路径，且同一时刻只运行一个占用 2411 端口的实例）：

#### 模式 A：纯 HBM Active

```bash
MODEL_PATH=/path/to/model SERVED_MODEL_NAME=qwen3.8 DP_SIZE=4 TP_SIZE=2 \
KVCOMPASS_ENGINE_STATE_ENABLED=1 KVCOMPASS_ENGINE_STATE_DRAM=0 \
KVCOMPASS_INPROCESS_CONFIG="$(pwd)/configs/bound_hbm.local.json" \
KVCOMPASS_INPROCESS_LOG="$(pwd)/logs/active_hbm.jsonl" \
KVCOMPASS_INPROCESS_STATUS="$(pwd)/logs/active_hbm.status.json" \
  setsid nohup bash scripts/serve_active.sh > logs/serve_active_hbm.log 2>&1 < /dev/null &
```

#### 模式 B：独立 HBM + Host DRAM Active

```bash
MODEL_PATH=/path/to/model SERVED_MODEL_NAME=qwen3.8 DP_SIZE=4 TP_SIZE=2 \
KVCOMPASS_ENGINE_STATE_ENABLED=1 KVCOMPASS_ENGINE_STATE_DRAM=1 \
KVCOMPASS_DRAM_CPU_BYTES=85899345920 KVCOMPASS_DRAM_LAZY_OFFLOAD=0 \
KVCOMPASS_INPROCESS_CONFIG="$(pwd)/configs/bound_dram.local.json" \
KVCOMPASS_INPROCESS_LOG="$(pwd)/logs/active_dram.jsonl" \
KVCOMPASS_INPROCESS_STATUS="$(pwd)/logs/active_dram.status.json" \
  setsid nohup bash scripts/serve_active.sh > logs/serve_active_dram.log 2>&1 < /dev/null &
```

#### 模式 C：三级卸载 + KVCompass 完整三级调度 Active

```bash
MODEL_PATH=/path/to/model SERVED_NAME=qwen3.8 VLLM_PORT=2411 DP_SIZE=4 TP_SIZE=2 \
MEM_PER_NPU=40 KV_DIR=/home/kvcache PROTOCOL=device_rdma \
KVCOMPASS_INPROCESS_MODE=active \
KVCOMPASS_ENGINE_STATE_ENABLED=1 \
KVCOMPASS_ENGINE_STATE_OFFLOAD=1 \
KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1 \
KVCOMPASS_CONFIG="$(pwd)/configs/bound_3tier.local.json" \
RUN="$(pwd)/logs/run_3tier_active" \
  setsid nohup bash scripts/deploy_offload_kvcompass_030.sh > logs/serve_active_3tier.log 2>&1 < /dev/null &
```

---

### 2.6 第 6 步：就绪门控与功能验收

1. **无推理就绪门控（全部模式必过）**：

```bash
python -m kvcompass_ascend.readiness \
  --status logs/run_3tier_active/kvcompass.status.json \
  --config configs/bound_3tier.local.json
```

预期返回 `"passed": true`，且：
- `effective_active == true`、`readiness.ready == true`
- 对应作用域开关为 `true`（模式 B：`dram_scope`；模式 C：`offload_scope` + `offload_tiers_scope` + `dram_scope` + `ssd_scope`）
- `engine_progress` 各 rank `available == true`
- `counters.observer_errors == 0`、`actual_rank_mismatch == 0`、`tracking_expired == 0`、`journal_dropped == 0`
- 模式 C 可在 `kvcompass.status.json` 中实时观测 `shared_belief: {"dram": ..., "ssd": ...}` 与每 rank HBM `belief` 分离状态。

2. **模式 B（独立 DRAM）12 项功能探针验收**：

```bash
python scripts/probe_dram_affinity.py \
  --config configs/bound_dram.local.json \
  --status logs/active_dram.status.json \
  --journal logs/active_dram.jsonl \
  --prompt-tokens <main_tokens.json> \
  --filler-tokens <filler_tokens.json> \
  --rank 0 --minimum-hit 28000 \
  --output results/dram_probe.json
```

3. **紧急热降级（不重启服务即时回退原生 DP 选路）**：

```bash
touch logs/run_3tier_active/kvcompass.disable   # 立即停用 KVCompass 改派，回退原生 LB
rm -f logs/run_3tier_active/kvcompass.disable   # 恢复 KVCompass Active
```

---

## 3. 核心架构与文件组成

新路径以 **vLLM 进程内插件 (`kvcompass_inprocess`)** 直接挂载在 API Server（默认 `:2411`）的 `DPLBAsyncMPClient` 上，无需额外代理跳数：KVCompass 仅计算推荐 DP rank 并经准入守卫复核，原 vLLM selector 仍唯一拥有派发登记与 `engine_inflight` 生命周期。

```mermaid
flowchart LR
    U[OpenAI 客户端] --> A[vLLM API Server :2411 + kvcompass_inprocess]
    A --> D0["DP0 (EngineCore + EngineState :7557)"]
    A --> D1["DP1 (EngineCore + EngineState :7558)"]
    A --> D2["DP2 (EngineCore + EngineState :7559)"]
    A --> D3["DP3 (EngineCore + EngineState :7560)"]
    D0 -. "HBM/DRAM/SSD 权威快照 & 实时进度" .-> A
    D1 -. "HBM/DRAM/SSD 权威快照 & 实时进度" .-> A
    D2 -. "HBM/DRAM/SSD 权威快照 & 实时进度" .-> A
    D3 -. "HBM/DRAM/SSD 权威快照 & 实时进度" .-> A
    D0 <--> M["MemCache 共享 DRAM + DirStore SSD (模式 C) / 本地 DRAM (模式 B)"]
    D1 <--> M
    D2 <--> M
    D3 <--> M
```

| 路径 | 职责 |
| --- | --- |
| `src/kvcompass_ascend/vllm_plugin.py`、`inprocess.py`、`active.py`、`native_gain.py` | 进程内插件入口、shadow/active 生命周期、层级净收益准入守卫与安全回退 |
| `src/kvcompass_ascend/policy.py` | 联合评分、容量价格 `λ`、per-rank HBM `belief` 与共享层 `shared_belief` 隔离、实时进度融合 |
| `src/kvcompass_ascend/index.py` | 2-bit 四态槽位编码 (`NONE=0, HBM=1, DRAM=2, SSD=3`)、`ExactIndex` 与可选 `NativeIndex` (Ludo + Bloom) |
| `src/kvcompass_ascend/events.py`、`engine_state.py`、`engine_subscriber.py` | 组感知前缀链验证、共享 DRAM/SSD 传播、epoch 快照恢复与按层清空 |
| `src/kvcompass_ascend/engine_observer.py`、`dram_connector.py`、`dram_observer.py` | 0.30.0+ `KVCompassCPUOffloadConnector` v2（#51718 非连续混合视图合并）、`AscendHybridKVCacheCoordinator` 契约补齐、实时 `WAITING_FOR_REMOTE_KVS` 进度观测 |
| `src/kvcompass_ascend/offload_tier_observer.py` | 非阻塞只读 MemCache DRAM/SSD 层级观测器（兼容 0.30.0 整数块哈希，不触发 SSD→DRAM Rewarm） |
| `src/kvcompass_ascend/diagnostics.py`、`engine_events.py` | `InspectAsyncScheduler` 布局采集与稀疏 Mamba checkpoint 区间修正 |
| `src/kvcompass_ascend/engine_load.py`、`engine_fit.py`、`readiness.py` | 实时引擎负载特征、离线非负拟合与无推理就绪门控 |
| `scripts/reinstall_clean.py`、`preflight.py` | 干净安装/插件审计与 NPU 环境预检 |
| `scripts/calibrate_prefill.py`、`calibrate_reload.py`、`fit_hbm_cost.py` | 全套系数标定（`β`、`γ_dram`、`γ_ssd`、`ssd_fixed_overhead_ms` 与实时负载模型） |
| `scripts/configure_from_log.py`、`configure_hbm.py` | 布局契约绑定（含 `--pool-beta`）与多变体配置生成 |
| `scripts/serve_backend.sh`、`serve_active.sh`、`deploy_offload_kvcompass_030.sh` | 纯 HBM、独立 DRAM 与叠加三级卸载的一键启动脚本 |
| `tests/` | 756 项 CPU 回归测试（涵盖协议、三层编码、观测器、准入守卫与标定流程） |

---

## 4. 关键环境变量与运维排障

### 核心环境变量速查

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `KVCOMPASS_INPROCESS_MODE` | `off` | `off`（原生基线/布局采集）、`shadow`（只观测不改派）、`active`（正式接管路由） |
| `KVCOMPASS_INPROCESS_CONFIG` / `KVCOMPASS_CONFIG` | — | 绑定后的 JSON 配置文件路径（`serve_active.sh` 用前者，`deploy_offload_kvcompass_030.sh` 用后者） |
| `KVCOMPASS_ENGINE_STATE_ENABLED` | `1` | 启用权威 `EngineState` 本地快照（推荐开启） |
| `KVCOMPASS_ENGINE_STATE_DRAM` | `0` | 模式 B 置 `1`（启用 `KVCompassCPUOffloadConnector`）；模式 A/C 必须为 `0` |
| `KVCOMPASS_DRAM_CPU_BYTES` / `KVCOMPASS_DRAM_LAZY_OFFLOAD` | `0` / `0` | 模式 B 每 DP rank 分配的 CPU DRAM 字节数，以及是否开启 `lazy_offload` |
| `KVCOMPASS_ENGINE_STATE_OFFLOAD` | `0` | 模式 C 置 `1`（与 `AscendStoreConnector` 叠加时的权威本地 HBM + 延迟入池守护） |
| `KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS` | `0` | 模式 C 置 `1` 开启 MemCache DRAM + DirStore SSD 非阻塞实时层级观测（`0` 为仅 HBM 消融） |
| `KVCOMPASS_OFFLOAD_TIER_POLL_S` / `KVCOMPASS_OFFLOAD_TIER_BATCH` | `0.1` / `1024` | 模式 C 双队列优先级观测器轮询周期（秒）与单批上限（驱逐块优先即时对账） |
| `KVCOMPASS_OFFLOAD_TIER_TTL_S` / `KVCOMPASS_OFFLOAD_TIER_MAX_FAILURES` | `10` / `3` | 单块外层证据有效秒数与连续失败清理阈值，保留 HBM |
| `KVCOMPASS_INFLIGHT_COALESCE` / `KVCOMPASS_INFLIGHT_COALESCE_MAX_SKEW` | `0`（模式 C 脚本默认 `1`） / `2` | 尝试把共享前缀发往同一副本，并限制相对原生的在途请求数差。实际读取次数由后端决定 |
| `KVCOMPASS_ACTIVE_DISABLE_FILE` | `logs/active.disable` | 创建该文件即时热降级回退原生，删除后自动恢复 |

### 常见排障清单

1. **模式 C `kv-transfer-config` 约束**：`load_async` 必须为 JSON 布尔值 `true`（不可写字符串 `"false"`，Python 中非空字符串会按真值解析），`use_layerwise` 必须为 `false`，`backend` 为 `"memcache"`，`kv_role` 为 `"kv_both"`。
2. **契约指纹不匹配（`engine_state_error` / `engine_progress: not received`）**：只要修改了影响 KV 几何的启动参数（如 `mamba-cache-dtype`、`speculative-config`、`gpu-memory-utilization`、`max-model-len`），必须重新以 `MODE=off` 采集日志并执行 `scripts/configure_from_log.py` 重新绑定契约。
3. **A/B 压测串扰**：模式 C 每次切换对照臂或数据集前必须完整重启 vLLM、重启 `MetaService` 并清空 `KV_DIR`（`deploy_offload_kvcompass_030.sh` 默认 `RESTART_META=1` 已自动执行）。
4. **C++ `NativeIndex`（Ludo）可选加速**：默认 `index_backend="exact"` 无需编译；若需启用 `native` 索引，运行 `python scripts/build_ludo.py`（依赖系统 `openssl` 开发头文件 `openssl/evp.h`）。

---

## 5. 进阶文档索引

- [EngineState 祖先缺失与快照恢复验收](docs/40_engine_state_ancestor_recovery.md) 说明迟到的驻留事件如何处理，以及如何复查各 rank 的订阅健康状态。
- **[docs/35_vllm_030_offload_and_dram.md](docs/35_vllm_030_offload_and_dram.md)**：vLLM Ascend 0.30.0 外部三级卸载、非连续混合页 DRAM 连接器与完整三级调度技术细节（**推荐首先阅读**）。
- **[docs/33_single_host_hbm_fix_main.md](docs/33_single_host_hbm_fix_main.md)**：单机 HBM 架构、epoch 恢复、实时进度成本模型与 readiness 验收规范。
- **[docs/34_dp_topology_and_clean_install.md](docs/34_dp_topology_and_clean_install.md)**：DP2/DP4 拓扑契约核验与干净安装迁移说明。
- **[docs/01_paper_and_source.md](docs/01_paper_and_source.md)** / **[docs/02_design_and_plan.md](docs/02_design_and_plan.md)**：原论文算法公式、系统设计与适配差异。
- **[docs/03_runbook.md](docs/03_runbook.md)** / **[docs/22_shared_beta_ablation.md](docs/22_shared_beta_ablation.md)**：基础运维手册与同构 `β` 池化分析。
