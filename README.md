# KVCompass on vLLM Ascend（单机多实例 HBM / DRAM / SSD 统一自适应调度）

> 从历史版本（非 `--auto-adapt` 配置或旧布局契约）升级部署时，请按本文第 2 节使用当前版本的启动日志重新绑定引擎契约；三级计价与离线核验细节另见 [docs/36_tier_routing_validation.md](docs/36_tier_routing_validation.md) 与 [docs/38_offload_throughput.md](docs/38_offload_throughput.md)。

面向昇腾 NPU 单机多卡多实例（支持任意 `DP × TP = 可见卡数`、`DP <= 16` 的单机拓扑）的 KVCompass 缓存感知路由与三级分层调度实现。当前分支 **`feat/offload-synergy-v2`** 面向 **vLLM / vLLM Ascend 0.30.0+**、配套 CANN 与 `torch_npu`（共享卸载模式叠加 **MemFabric / MemCache + DirStore**）。

本仓库以**单一零旋钮自适应形态（`--auto-adapt`）**统一覆盖以下四种部署形态——复用同一套进程内 `kvcompass_inprocess` 插件与权威 `EngineState` 目录，不修改 attention kernel、模型权重、KV 张量布局或底层 MemCache/vLLM 源码，也无需针对特定模型架构、上下文长度或数据集手工微调路由参数：

| 部署模式 | 存储层级 | 参考启动脚本 | 关键开关 | 适用场景 |
| --- | --- | --- | --- | --- |
| **模式 A：纯 HBM 调度** | HBM | `scripts/serve_backend.sh` + `scripts/serve_active.sh` | `KVCOMPASS_ENGINE_STATE_DRAM=0` | 无外部卸载，跨 DP 实例做本地 HBM 前缀亲和、容量防抢占与 Soft PD 均衡 |
| **模式 B：独立 HBM + Host DRAM** | HBM + 每 DP 私有 pinned DRAM (`KVCompassCPUOffloadConnector`) | `scripts/serve_backend.sh` + `scripts/serve_active.sh` | `KVCOMPASS_ENGINE_STATE_DRAM=1` | 无需 MemCache/SSD，单机利用宿主内存扩大 KV 容量 |
| **模式 C1：叠加共享 DRAM（关闭 SSD）** | HBM + 共享 MemCache DRAM (`AscendStoreConnector`) | `scripts/deploy_offload_kvcompass_030.sh` | `OFFLOAD=1`、`OFFLOAD_TIERS=1`、`MMC_STORAGE_ENABLED=0`（联动 `SSD=0` 与 `storage.enabled=false`） | 仅开启 MemCache 跨实例共享 DRAM，不落盘 SSD |
| **模式 C2：完整三级卸载（HBM + DRAM + SSD）** | HBM + 共享 MemCache DRAM + 共享 DirStore SSD (`AscendStoreConnector`) | `scripts/deploy_offload_kvcompass_030.sh` | `OFFLOAD=1`、`OFFLOAD_TIERS=1`、`MMC_STORAGE_ENABLED=1`（联动 `SSD=1` 与 `storage.enabled=true`） | 完整叠加 MemFabric + MemCache + DirStore 三级卸载，统一对 HBM/DRAM/SSD 净收益与实时溢出压力在线选路 |

---

## 目录

1. [前置环境与插件安装](#1-前置环境与插件安装)
2. [完整部署流程（Clone 到 Active 上线）](#2-完整部署流程clone-到-active-上线)
   - [2.1 第 1 步：声明实例参数并生成基础配置](#21-第-1-步声明实例参数并生成基础配置)
   - [2.2 第 2 步：拉起原生基线采集缓存布局日志](#22-第-2-步拉起原生基线采集缓存布局日志)
   - [2.3 第 3 步：标定系数（β / γ_dram / γ_ssd）](#23-第-3-步标定系数β--γ_dram--γ_ssd)
   - [2.4 第 4 步：绑定引擎契约与统一自适应配置](#24-第-4-步绑定引擎契约与统一自适应配置)
   - [2.5 第 5 步：拉起 KVCompass Active 服务](#25-第-5-步拉起-kvcompass-active-服务)
   - [2.6 第 6 步：就绪门控、功能验收与离线审计](#26-第-6-步就绪门控功能验收与离线审计)
3. [核心架构与文件组成](#3-核心架构与文件组成)
4. [关键环境变量与运维排障](#4-关键环境变量与运维排障)
5. [进阶文档索引](#5-进阶文档索引)

---

## 1. 前置环境与插件安装

以下命令在 **昇腾 Linux 服务器的 vLLM Python 环境** 中执行，工作目录为本仓库根目录。

### 1.1 系统前提检查

- 确认 `vllm` / `vllm_ascend`（0.30.0+）、CANN 与 `torch_npu` 已安装；若使用**模式 C1 / C2（共享卸载）**，需预先安装 `memfabric_hybrid` 与 `memcache_hybrid`（C2 含 `DirStore`）。
- **容器 `/dev/shm` 扩容（关键）**：vLLM `ShmRingBuffer` 启动至少需要数百 MiB；若容器默认 `/dev/shm` 过小（如 64 MB），启动 `EngineCore` 会直接失败。建议按本机规格先扩容：

```bash
mount -o remount,size=<SHM_SIZE> /dev/shm
# 取值建议：模式 A/B 或 RDMA 协议建议 >= 32G；模式 C 使用 host_shm 协议时须大于 (可见 NPU 卡数 × MEM_PER_NPU) 并预留余量
```

### 1.2 干净安装 KVCompass 插件与环境自检

使用 [scripts/reinstall_clean.py](scripts/reinstall_clean.py) 清理历史安装残留、以 editable 模式重新安装当前仓库，并审计已注册的 vLLM 插件入口点（仅保留 `kvcompass_inprocess` 与 `kvcompass_batch_profile`）：

```bash
git clone <repo-url> kvcompass_vllm_ascend
cd kvcompass_vllm_ascend
git checkout feat/offload-synergy-v2

# 1) 干净安装插件并审计 entry points
python scripts/reinstall_clean.py
# 若离线环境不需要联网拉取依赖，也可直接使用：
# pip install -e . --no-deps --no-build-isolation

# 若只需运行 CPU 单元测试且环境缺少测试依赖：
# pip install pytest pytest-asyncio msgspec

# 2) 验证插件安装完整性
python -m kvcompass_ascend.installation

# 3) 硬件与环境预检
python scripts/preflight.py --npu --output results/preflight.json

# 4) 运行全量 CPU 单元测试（预期全量通过，0 failed）
pytest -q
```

> **重要提示（`VLLM_PLUGINS`）**：不要把 `VLLM_PLUGINS` 写死为仅 `kvcompass_inprocess`，否则会屏蔽 `vllm_ascend` 自带的 `ascend_kv_connector` / `ascend_model` 等插件（导致 `AscendStoreConnector` 无法注册）。保持 `VLLM_PLUGINS` 未设置即可，或仅在已有值后追加 `,kvcompass_inprocess`。

---

## 2. 完整部署流程（Clone 到 Active 上线）

全流程 6 步：**声明参数与基础配置 → 原生基线采集布局 → 系数标定 → 绑定契约（`--auto-adapt`）→ 拉起 Active → 门控与离线审计**。

### 2.1 第 1 步：声明实例参数并生成基础配置

不同机器的卡数、端口、模型路径、并行度与存储目录各不相同。建议先在当前 shell 中统一导出本机实例变量，后续所有步骤直接复用：

```bash
# 必填：按当前机器与模型实例填写
export MODEL_PATH="/path/to/your/model"
export SERVED_NAME="<served-model-name>"
export SERVED_MODEL_NAME="${SERVED_NAME}"
export VLLM_PORT="<api-port>"                         # 确保本地端口空闲
export DP_SIZE="<dp-size>"                            # 数据并行实例数（1..16）
export TP_SIZE="<tp-size>"                            # 单实例张量并行卡数
export DEVICE_IDS="<comma-separated-npu-ids>"         # 卡数必须等于 DP_SIZE * TP_SIZE
export ASCEND_RT_VISIBLE_DEVICES="${DEVICE_IDS}"
export NAMESPACE="<model>:<precision>:dp${DP_SIZE}tp${TP_SIZE}"  # 不同模型/精度/拓扑保持唯一

# 可选（仅模式 B 使用）：每个 DP rank 分配的宿主 pinned DRAM 字节数
export KVCOMPASS_DRAM_CPU_BYTES="<bytes-per-dp-rank>"
export KVCOMPASS_DRAM_LAZY_OFFLOAD=0                  # 0=常规卸载，1=仅驱逐时延迟下沉

# 可选（仅模式 C1/C2 使用）：MemCache / DirStore 配置
export MEM_PER_NPU="<gb-per-npu>"                     # 单张 NPU 卡贡献的共享 DRAM (GB)，总共享池 = 可见卡数 × MEM_PER_NPU
export KV_DIR="/path/to/ssd/kvcache"                  # DirStore SSD 落盘目录（模式 C2 需足够 NVMe 空间）
export PROTOCOL="<device_rdma|host_shm>"              # 有 RoCE/RDMA 用 device_rdma，否则用 host_shm
export MMC_LOCAL_CONF="/usr/local/memcache_hybrid/latest/config/mmc-local.conf"
export META_METRICS_PORT="<meta-metrics-port>"        # MetaService 监控端口（须与 mmc-meta.conf 一致）
```

基于上述环境变量直接生成未绑定的基础配置文件 `configs/base.local.json`（不依赖任何固定拓扑或模型模板）：

```bash
mkdir -p configs logs results
python - <<'PY'
import json, os
from pathlib import Path
from kvcompass_ascend.config import Config

dp = int(os.environ["DP_SIZE"])
cfg = Config(
    upstream=f"http://127.0.0.1:{os.environ['VLLM_PORT']}",
    served_model=os.environ["SERVED_NAME"],
    namespace=os.environ["NAMESPACE"],
    workers=dp,
    beta_ms_per_token=[0.1] * dp,   # 占位初值，第 3 步实测标定后覆盖
    network_ms=[0.0] * dp,
)
cfg.validate()
Path("configs/base.local.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
print("wrote configs/base.local.json")
PY
```

> 如需在已有未绑定模板上切换其他模型/拓扑，也可在第 4 步 `scripts/configure_from_log.py` 中直接传入 `--workers "${DP_SIZE}" --served-model "${SERVED_NAME}" --namespace "${NAMESPACE}"`（会自动清空旧先验并拒绝覆盖已有文件）。

---

### 2.2 第 2 步：拉起原生基线采集缓存布局日志

先以 **`KVCOMPASS_INPROCESS_MODE=off`**（原生 DP 路由，不接管选路）启动一次服务，供 `InspectAsyncScheduler` 在每个 DP rank 打印权威 `KVCOMPASS_LAYOUT` 日志，同时也直接用于第 3 步系数标定。

#### 通用接入方式（推荐：直接接入你自己的 `vllm serve` 命令）

不同模型的 vLLM 参数（如 `--max-model-len`、`--quantization`、`--mamba-cache-dtype`、`--speculative-config`、`--hf-overrides`、`--gpu-memory-utilization` 等）差异很大。只要在你现有的 `vllm serve` 命令中追加以下最小必需参数，即可与 KVCompass 无缝对接（无需依赖仓库内特定模型的启动脚本）：

- **全部模式必加**：
  - `--enable-prefix-caching`
  - `--enable-prompt-tokens-details`
  - `--scheduler-cls kvcompass_ascend.diagnostics.InspectAsyncScheduler`
  - `--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:<EVT_PORT>","replay_endpoint":"tcp://*:<REPLAY_PORT>","topic":"kvcompass","buffer_steps":10000}'`（端口须与基础配置中的 `event_base_port` / `replay_base_port` 一致，默认 `5557` / `6557`）
  - 若模型为混合 Mamba + Attention 架构：加 `--mamba-cache-mode align`
  - 同时导出 `KVCOMPASS_GLOBAL_DP_SIZE="${DP_SIZE}"` 与下述各模式对应的 `KVCOMPASS_ENGINE_STATE_*` 环境变量
- **模式 B 追加**：`--kv-transfer-config '{"kv_connector":"KVCompassCPUOffloadConnector","kv_role":"kv_both","kv_connector_module_path":"kvcompass_ascend.dram_connector","kv_connector_extra_config":{"cpu_bytes_to_use":<BYTES>,"lazy_offload":<false|true>}}'`
- **模式 C1 / C2 追加**：`--kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"lookup_rpc_port":"0","load_async":true}}'`

#### 参考脚本启动示例（仓库内置脚本）

若直接使用仓库参考脚本，[scripts/serve_backend.sh](scripts/serve_backend.sh) 支持通过环境变量透传常见模型参数（`MAX_MODEL_LEN`、`MAX_NUM_BATCHED_TOKENS`、`MAX_NUM_SEQS`、`GPU_MEMORY_UTILIZATION`、`QUANTIZATION`、`MAMBA_CACHE_DTYPE`、`MAMBA_SSM_CACHE_DTYPE`、`SPECULATIVE_CONFIG`、`HF_OVERRIDES`、`COMPILATION_CONFIG`、`ADDITIONAL_CONFIG`）；[scripts/deploy_offload_kvcompass_030.sh](scripts/deploy_offload_kvcompass_030.sh) 支持通过 `HF_OVERRIDES`、`SPECULATIVE_CONFIG`、`COMPILATION_CONFIG`（显式设为空字符串 `""` 可关闭对应选项）与 `MMC_STORAGE_ENABLED=0|1`（通过 [scripts/configure_memcache_storage.py](scripts/configure_memcache_storage.py) 原子改写并回读校验 `mmc-local.conf`，默认与 `KVCOMPASS_ENGINE_STATE_SSD` 保持一致）适配不同模型与存储模式。

- **模式 A（纯 HBM）**：

```bash
KVCOMPASS_INPROCESS_MODE=off KVCOMPASS_ENGINE_STATE_ENABLED=1 KVCOMPASS_ENGINE_STATE_DRAM=0 \
  setsid nohup bash scripts/serve_backend.sh > logs/layout_hbm.log 2>&1 < /dev/null &
```

- **模式 B（独立 HBM + Host DRAM）**：

```bash
KVCOMPASS_INPROCESS_MODE=off KVCOMPASS_ENGINE_STATE_ENABLED=1 KVCOMPASS_ENGINE_STATE_DRAM=1 \
  setsid nohup bash scripts/serve_backend.sh > logs/layout_dram.log 2>&1 < /dev/null &
```

> 启动完成后，在 `logs/layout_dram.log` 中应能看到全部 TP worker 打印 `KVCompass DRAM: registered ...`，以及全部 DP rank 打印 `KVCOMPASS_LAYOUT ... "engine_state_dram": true`。

- **模式 C1（叠加 MemCache 共享 DRAM，关闭 SSD）**：

```bash
# deploy_offload_kvcompass_030.sh 会通过 configure_memcache_storage.py 自动写入并校验 storage.enabled=false
# 若使用自定义 vllm serve 命令，请先执行：
# python scripts/configure_memcache_storage.py --config "${MMC_LOCAL_CONF}" --storage-enabled 0 --apply
MMC_STORAGE_ENABLED=0 \
KVCOMPASS_INPROCESS_MODE=off \
KVCOMPASS_ENGINE_STATE_ENABLED=1 \
KVCOMPASS_ENGINE_STATE_OFFLOAD=1 \
KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1 \
KVCOMPASS_ENGINE_STATE_SSD=0 \
  setsid nohup bash scripts/deploy_offload_kvcompass_030.sh > logs/layout_dramonly.log 2>&1 < /dev/null &
```

- **模式 C2（叠加完整三级卸载：HBM + 共享 DRAM + 共享 SSD）**：

```bash
# deploy_offload_kvcompass_030.sh 会自动写入并校验 storage.enabled=true（默认 RESTART_META=1 重启 MetaService）
MMC_STORAGE_ENABLED=1 \
KVCOMPASS_INPROCESS_MODE=off \
KVCOMPASS_ENGINE_STATE_ENABLED=1 \
KVCOMPASS_ENGINE_STATE_OFFLOAD=1 \
KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1 \
KVCOMPASS_ENGINE_STATE_SSD=1 \
  setsid nohup bash scripts/deploy_offload_kvcompass_030.sh > logs/layout_3tier.log 2>&1 < /dev/null &
```

等待健康检查通过，并确认日志中每个 DP rank 均输出了 `KVCOMPASS_LAYOUT`：

```bash
curl -sf "http://127.0.0.1:${VLLM_PORT}/health"
```

---

### 2.3 第 3 步：标定系数（`β` / `γ_dram` / `γ_ssd`）

所有标定脚本均内置在 `scripts/` 中，**clone 后可直接运行，无需自写脚本**。所有标定在 **服务空闲 + `KVCOMPASS_INPROCESS_MODE=off`** 下执行。

> **系数复用说明**：`β`、`γ_dram`、`γ_ssd` 与 `ssd_fixed_overhead_ms` 取决于模型、并行度（TP）、NPU 算力与传输协议/存储带宽，**与 `MEM_PER_NPU` 容量大小无关**；同一套模型、TP 与协议下仅调整 `MEM_PER_NPU` 无需重标系数。

#### 3.1 标定 Prefill 系数 `β`（全部模式必做）

使用 [scripts/calibrate_prefill.py](scripts/calibrate_prefill.py)。同构单机多卡**必须加 `--pool-beta`**，将各 rank `β` 池化为均值，避免测量抖动导致冷请求和共享层倾斜：

```bash
python scripts/calibrate_prefill.py \
  --config configs/base.local.json \
  --lengths "<PREFILL_LENGTHS>" \
  --repeats 3 \
  --pool-beta \
  --measurements results/prefill_calibration.json \
  --output configs/base_beta.local.json
```

> `<PREFILL_LENGTHS>` 取 3–5 档递增 token 长度（均小于 `max_model_len` 且覆盖目标业务输入区间）。

#### 3.2 标定 DRAM 回载系数 `γ_dram`（模式 B / C1 / C2 必做）

使用 [scripts/calibrate_reload.py](scripts/calibrate_reload.py)（同 rank、空闲、同匹配深度下配对 HBM 中位数 vs 驱逐后 DRAM 回载中位数，自动校验 `local==0 && external>=min_hit` 与确定性输出 SHA256 一致性）：

- **驱逐容量选取原则**：单轮驱逐总量 `EVICT_COUNT × EVICT_LENGTH` 必须**显著大于单 DP rank 的 HBM KV 池容量**（确保测试前缀完全被逐出 HBM，从而测得真实外层回载），同时**小于可用 DRAM 池容量**（避免被挤出 DRAM 导致未命中或溢出到 SSD）。单 rank HBM KV 池容量可直接从第 2 步 `KVCOMPASS_LAYOUT` 日志的 `num_gpu_blocks` 与各 group `block_size` 推算。
- **混合架构长度对齐避让**：若在 `vllm-ascend 0.30.0` 上运行混合 Mamba+Attention 模型且启用 MTP，可按实际启动参数传入 `--require-mod <MAX_NUM_BATCHED_TOKENS> --avoid-mod <BLOCK_SIZE>`（`<BLOCK_SIZE>` 取自 `KVCOMPASS_LAYOUT` 中实际块大小），自动校验避开上游边界对齐缺陷。

```bash
# 模式 B（独立 DRAM）：--tier dram
# 模式 C1 / C2（共享 MemCache DRAM）：--tier offload_dram（可按需追加 --require-mod / --avoid-mod 与 --allow-split-hbm）
python scripts/calibrate_reload.py \
  --tier <dram|offload_dram> \
  --config configs/base_beta.local.json \
  --lengths "<RELOAD_LENGTHS>" \
  --hbm-repeats 5 --reload-cycles 3 \
  --evict-count <EVICT_COUNT> --evict-length <EVICT_LENGTH> \
  --quiet-seconds 2.0 \
  --measurements results/gamma_dram.json \
  --output configs/base_dram.local.json
```

#### 3.3 标定 DirStore SSD 回载系数 `γ_ssd` 与固定开销 `ssd_fixed_overhead_ms`（仅模式 C2 必做）

为避免跨长度缓存干扰和 Linux OS Page Cache 掩盖真实 NVMe 读盘延迟，**推荐逐档独立重启较小共享 DRAM 池（`MEM_PER_NPU=<SMALL_MEM_PER_NPU>`）采集，再用 `--fit-from` 离线合并拟合**：

- **溢出到 SSD 的驱逐原则**：配合 `--evict-all-ranks`，确保单轮驱逐总量 `EVICT_COUNT × EVICT_LENGTH` **大于共享 DRAM 触发落盘的高水位容量**（即 `可见 NPU 卡数 × SMALL_MEM_PER_NPU × 高水位比例`），从而保证 `--require-ssd-hits` 观测到真实 SSD 读盘命中。

```bash
# 对每个目标长度 L ∈ <RELOAD_LENGTHS>：
# 1) 以较小 MEM_PER_NPU、KVCOMPASS_INPROCESS_MODE=off、KVCOMPASS_ENGINE_STATE_SSD=1 重启服务
# 2) 运行单档采集（开启 --drop-caches 与 --require-ssd-hits 硬门控）：
python scripts/calibrate_reload.py \
  --tier offload_ssd \
  --config configs/base_dram.local.json \
  --lengths <L> \
  --hbm-repeats 5 --reload-cycles 3 \
  --evict-count <EVICT_COUNT> --evict-length <EVICT_LENGTH> --evict-all-ranks \
  --allow-split-hbm --drop-caches --quiet-seconds 2.0 \
  --meta-metrics-url "http://127.0.0.1:${META_METRICS_PORT}/metrics" --require-ssd-hits \
  --measurements "results/ssd_${L}.json"

# 全部档位采集完毕后，离线汇总拟合 γ_ssd 与 ssd_fixed_overhead_ms 并直接写入配置：
python scripts/calibrate_reload.py \
  --tier offload_ssd \
  --config configs/base_dram.local.json \
  --fit-from results/ssd_*.json \
  --measurements results/gamma_ssd_fit.json \
  --output configs/base_3tier.local.json
```

> 也可在单次服务进程中直接传入逗号分隔的 `--lengths "<RELOAD_LENGTHS>" --output configs/base_3tier.local.json` 一次性完成标定。

---

### 2.4 第 4 步：绑定引擎契约与统一自适应配置

使用 [scripts/configure_from_log.py](scripts/configure_from_log.py) 从第 2 步的原生布局日志自动提取全部 cache group、块对齐与 `engine_contract` 指纹，并**统一传入 `--pool-beta --auto-adapt`** 生成最终运行配置（任何影响 KV 几何或观测范围的参数变更后均需重新绑定）：

```bash
# 四种模式使用同一条绑定命令，仅按模式替换输入配置与布局日志：
#   模式 A ：--config configs/base_beta.local.json  --log logs/layout_hbm.log      --output configs/bound_hbm_auto.local.json
#   模式 B ：--config configs/base_dram.local.json  --log logs/layout_dram.log     --output configs/bound_dram_auto.local.json
#   模式 C1：--config configs/base_dram.local.json  --log logs/layout_dramonly.log --output configs/bound_dramonly_auto.local.json
#   模式 C2：--config configs/base_3tier.local.json --log logs/layout_3tier.log    --output configs/bound_3tier_auto.local.json
python scripts/configure_from_log.py \
  --config "<BASE_CALIBRATED_CONFIG>" \
  --log "<LAYOUT_LOG>" \
  --output "<BOUND_CONFIG>" \
  --pool-beta --auto-adapt
```

> 可选参数：`--engine-state-period-s` 默认 `0.1` 秒，高并发短请求场景可按需调小（如 `0.025`）以提升状态刷新频率；也支持用 `--gamma`、`--gamma-ssd`、`--ssd-fixed-overhead-ms` 在绑定时覆写系数。

**`--auto-adapt` 统一自动完成的全部配置与在线闭环（零手工旋钮）**：

1. **按布局日志自动识别模型架构与部署形态**：
   - 自动识别混合架构（`cut_mode="observed"`，并支持跨异构 `block_size` 自动对齐 Mamba checkpoint）或纯 Attention 架构（`cut_mode="fixed"`）；
   - 自动写入 `cpu_enabled` / `cpu_scope` / `ssd_enabled` / `ssd_scope`、`affinity_conditional_reload = bool(shared_offload)`、`affinity_throughput_mode = "pd_balanced"`、`affinity_hbm_capacity_guard = True`、`affinity_soft_prefix_home = True`。
2. **四路在线闭环控制器（[src/kvcompass_ascend/auto_adapt.py](src/kvcompass_ascend/auto_adapt.py)）**：
   - **Loop 1（动态 HBM 影子价）**：在共享卸载（C1/C2）下由 O(1) 实时溢出信号（`ssd_quote_ewma` 与 `1 - shared_belief[DRAM]`）驱动——零溢出时将本地 HBM 影子价保持在 `0.01~0.03 β` 不冲击 Decode 均衡，发生真实外部溢出时线性抬升至最高 `0.35 β` 保护热前缀留在 HBM；在纯 HBM / 独立 DRAM（A/B）下外层复用自动归零，并完整保留经典 KVCompass 的容量价格 `λ` 防冷重算保护。
   - **Loop 2（分块感知 Soft PD + 集群 TPOT 均衡）**：基于实时 `prefill_work_ms`、`decode_counts`、剩余输出估算及 `1/N` KV 带宽边际 Decode 拥塞代价，将冷 Prefill 推离重 Decode DP 并拉平各 DP 尾延迟。
   - **Loop 3（精确 HBM 块池守卫 + 抢占 AIMD）**：基于 `engine_contract` 统一 `BlockPool`（叠加 `ActivePrefixTracker` 在途共享块去重，避免重复扣减）做精确块级准入，按实时抢占信号动态调节安全余量。
   - **Loop 4（自适应软前缀归属 `SoftPrefixHomer`）**：基于前缀分叉熵自动跳过全局系统提示、在低重复流量自动静默，仅在受控 `inflight_skew` 内温和聚拢新公共前缀，减少冷 Prefill 跨 DP 重复写入。

> **对照消融选项**：如需复现经典纯 HBM 无准入对照臂，可用 `--admission off` 替代 `--auto-adapt`；仓库亦保留 [scripts/configure_hbm.py](scripts/configure_hbm.py) 与 [scripts/fit_hbm_cost.py](scripts/fit_hbm_cost.py) 用于观测变体与离线负载模型实验。

---

### 2.5 第 5 步：拉起 KVCompass Active 服务

停止第 2 步的原生采集进程后，按对应模式拉起正式 **Active** 服务（请确保配置路径为绝对路径，且同一时刻只运行一个占用 `${VLLM_PORT}` 的实例）。若使用自定义 `vllm serve` 命令，只需在原有启动环境上导出对应的 `KVCOMPASS_INPROCESS_MODE=active`、`KVCOMPASS_INPROCESS_CONFIG`、`KVCOMPASS_INPROCESS_LOG`、`KVCOMPASS_INPROCESS_STATUS` 与 `KVCOMPASS_ENGINE_STATE_*` 环境变量即可。

#### 模式 A：纯 HBM Active

```bash
KVCOMPASS_ENGINE_STATE_ENABLED=1 KVCOMPASS_ENGINE_STATE_DRAM=0 \
KVCOMPASS_INFLIGHT_COALESCE=1 \
KVCOMPASS_INPROCESS_CONFIG="$(pwd)/configs/bound_hbm_auto.local.json" \
KVCOMPASS_INPROCESS_LOG="$(pwd)/logs/active_hbm.jsonl" \
KVCOMPASS_INPROCESS_STATUS="$(pwd)/logs/active_hbm.status.json" \
  setsid nohup bash scripts/serve_active.sh > logs/serve_active_hbm.log 2>&1 < /dev/null &
```

#### 模式 B：独立 HBM + Host DRAM Active

```bash
KVCOMPASS_ENGINE_STATE_ENABLED=1 KVCOMPASS_ENGINE_STATE_DRAM=1 \
KVCOMPASS_INFLIGHT_COALESCE=1 \
KVCOMPASS_INPROCESS_CONFIG="$(pwd)/configs/bound_dram_auto.local.json" \
KVCOMPASS_INPROCESS_LOG="$(pwd)/logs/active_dram.jsonl" \
KVCOMPASS_INPROCESS_STATUS="$(pwd)/logs/active_dram.status.json" \
  setsid nohup bash scripts/serve_active.sh > logs/serve_active_dram.log 2>&1 < /dev/null &
```

#### 模式 C1：共享 MemCache DRAM-only Active（关闭 SSD）

```bash
MMC_STORAGE_ENABLED=0 \
KVCOMPASS_INPROCESS_MODE=active \
KVCOMPASS_ENGINE_STATE_ENABLED=1 \
KVCOMPASS_ENGINE_STATE_OFFLOAD=1 \
KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1 \
KVCOMPASS_ENGINE_STATE_SSD=0 \
KVCOMPASS_CONFIG="$(pwd)/configs/bound_dramonly_auto.local.json" \
RUN="$(pwd)/logs/run_dramonly_active" \
  setsid nohup bash scripts/deploy_offload_kvcompass_030.sh > logs/serve_active_dramonly.log 2>&1 < /dev/null &
```

#### 模式 C2：完整三级卸载 Active（HBM + 共享 DRAM + 共享 SSD）

```bash
MMC_STORAGE_ENABLED=1 \
KVCOMPASS_INPROCESS_MODE=active \
KVCOMPASS_ENGINE_STATE_ENABLED=1 \
KVCOMPASS_ENGINE_STATE_OFFLOAD=1 \
KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1 \
KVCOMPASS_ENGINE_STATE_SSD=1 \
KVCOMPASS_CONFIG="$(pwd)/configs/bound_3tier_auto.local.json" \
RUN="$(pwd)/logs/run_3tier_active" \
  setsid nohup bash scripts/deploy_offload_kvcompass_030.sh > logs/serve_active_3tier.log 2>&1 < /dev/null &
```

> `deploy_offload_kvcompass_030.sh` 默认已设置 `KVCOMPASS_INFLIGHT_COALESCE=1`、`KVCOMPASS_INFLIGHT_COALESCE_MAX_SKEW=2` 与 `RESTART_META=1`（每次启动自动重启 `MetaService` 并重建 `KV_DIR`，避免历史缓存串扰）。

---

### 2.6 第 6 步：就绪门控、功能验收与离线审计

1. **无推理就绪门控（全部模式必过）**：

```bash
# 模式 A / B
python -m kvcompass_ascend.readiness \
  --status "<STATUS_JSON>" \
  --config "<BOUND_CONFIG>" \
  --mode active

# 模式 C1（共享 DRAM-only；发过探针流量后可追加 --require-dram-only）
# 模式 C2（完整三级卸载；发过 SSD 落盘探针后可追加 --require-ssd-evidence）
python -m kvcompass_ascend.readiness \
  --status "<STATUS_JSON>" \
  --config "<BOUND_CONFIG>" \
  --mode active --require-offload-tiers
```

预期返回 `"passed": true`，且：
- `effective_active == true`、`readiness.ready == true`
- 对应作用域开关一致（模式 B：`dram_scope`；模式 C1：`offload_scope` + `offload_tiers_scope` + `dram_scope` 且 `ssd_scope == false`；模式 C2：`offload_scope` + `offload_tiers_scope` + `dram_scope` + `ssd_scope`）
- `engine_progress` 各 rank `available == true`
- `counters.observer_errors == 0`、`actual_rank_mismatch == 0`、`tracking_expired == 0`、`journal_dropped == 0`
- 状态文件中可实时观测 `active_options.auto_adapt` 闭环状态、每 rank HBM `belief` 及（C1/C2）共享层 `shared_belief: {"dram": ..., "ssd": ...}`。

2. **模式 B（独立 DRAM）12 项功能探针验收**：

```bash
python scripts/probe_dram_affinity.py \
  --config "<BOUND_CONFIG>" \
  --status "<STATUS_JSON>" \
  --journal "<JOURNAL_JSONL>" \
  --prompt-tokens <main_tokens.json> \
  --filler-tokens <filler_tokens.json> \
  --rank 0 --minimum-hit <MIN_HIT_TOKENS> \
  --output results/dram_probe.json
```

> `<MIN_HIT_TOKENS>` 设为略小于 `<main_tokens.json>` 长度的块对齐下界。

3. **压测后离线审计（验证选路、预算、准入与三级计价零异常）**：

```bash
# 1) 路由执行路径、准入守卫、软前缀归属与 HBM 容量守卫算术审计
python scripts/audit_execution_path.py \
  --config "<BOUND_CONFIG>" \
  --journal "<JOURNAL_JSONL>" \
  --status "<STATUS_JSON>" \
  --output results/audit_exec.json

# 2) 选路耗时、各 rank 分布、缓存命中反馈与回退原因汇总
python scripts/analyze_router_log.py \
  --log "<JOURNAL_JSONL>" \
  --output results/router_profile.json

# 3) 模式 C1/C2 分级计价与外层报价审计（无 SSD 命中时用 external；验证 SSD 报价用 ssd）
python scripts/audit_tier_pricing.py \
  --config "<BOUND_CONFIG>" \
  --journal "<JOURNAL_JSONL>" \
  --require-media <external|ssd> \
  --output results/audit_tier_pricing.json
```

4. **紧急热降级（不重启服务即时回退原生 DP 选路）**：

```bash
touch "${KVCOMPASS_ACTIVE_DISABLE_FILE}"   # 立即停用 KVCompass 改派，回退原生 LB
rm -f "${KVCOMPASS_ACTIVE_DISABLE_FILE}"   # 恢复 KVCompass Active
```

---

## 3. 核心架构与文件组成

新路径以 **vLLM 进程内插件 (`kvcompass_inprocess`)** 直接挂载在 API Server 的 `DPLBAsyncMPClient` 上，无需额外代理跳数：KVCompass 仅计算推荐 DP rank 并经准入守卫复核，原 vLLM selector 仍唯一拥有派发登记与 `engine_inflight` 生命周期。

```mermaid
flowchart LR
    U[OpenAI 客户端] --> A["vLLM API Server + kvcompass_inprocess (--auto-adapt)"]
    A --> D0["DP0 (EngineCore + EngineState BASE_PORT+0)"]
    A --> D1["DP1 (EngineCore + EngineState BASE_PORT+1)"]
    A --> DN["DP(N-1) (EngineCore + EngineState BASE_PORT+N-1)"]
    D0 -. "HBM/DRAM/SSD 权威快照 & 实时进度" .-> A
    D1 -. "HBM/DRAM/SSD 权威快照 & 实时进度" .-> A
    DN -. "HBM/DRAM/SSD 权威快照 & 实时进度" .-> A
    D0 <--> M["MemCache 共享 DRAM / DirStore SSD (模式 C1/C2) / 本地 DRAM (模式 B)"]
    D1 <--> M
    DN <--> M
```

| 路径 | 职责 |
| --- | --- |
| `src/kvcompass_ascend/vllm_plugin.py`、`inprocess.py`、`active.py`、`native_gain.py` | 进程内插件入口、shadow/active 生命周期、Soft PD/TPOT 准入守卫与安全回退 |
| `src/kvcompass_ascend/auto_adapt.py` | 统一零旋钮四路在线闭环控制器（O(1) 实时溢出影子价、抢占 AIMD 余量、分叉熵自适应前缀深度） |
| `src/kvcompass_ascend/hbm_capacity.py` | 基于 `engine_contract` 统一 `BlockPool` 的精确 HBM 块级容量守卫与 `ActivePrefixTracker` 在途共享块去重 |
| `src/kvcompass_ascend/prefix_home.py`、`inflight_coalesce.py` | 一致性哈希软前缀归属 (`SoftPrefixHomer`) 与在途同前缀温和聚合 (`InFlightPrefixCoalescer`) |
| `src/kvcompass_ascend/policy.py` | 联合评分、容量价格 `λ`、per-rank HBM `belief` 与共享层 `shared_belief` 隔离、实时进度融合 |
| `src/kvcompass_ascend/index.py` | 2-bit 四态槽位编码 (`NONE=0, HBM=1, DRAM=2, SSD=3`)、`ExactIndex` 与可选 `NativeIndex` (Ludo + Bloom) |
| `src/kvcompass_ascend/events.py`、`engine_state.py`、`engine_subscriber.py` | 组感知前缀链验证、共享 DRAM/SSD 传播、孤儿防环/压缩清理、坏快照有界指数退避、epoch 快照恢复与按层清空 |
| `src/kvcompass_ascend/engine_observer.py`、`dram_connector.py`、`dram_observer.py` | 0.30.0+ `KVCompassCPUOffloadConnector` v2（非连续混合视图合并）、`AscendHybridKVCacheCoordinator` 契约补齐、实时 `WAITING_FOR_REMOTE_KVS` 进度观测 |
| `src/kvcompass_ascend/offload_tier_observer.py` | 非阻塞只读 MemCache DRAM/SSD 层级观测器（兼容 0.30.0 整数块哈希、父先于子拓扑发布，不触发 SSD→DRAM Rewarm） |
| `src/kvcompass_ascend/diagnostics.py`、`engine_events.py` | `InspectAsyncScheduler` 布局采集与跨异构 `block_size` 的稀疏 Mamba checkpoint 对齐修正 |
| `src/kvcompass_ascend/engine_load.py`、`engine_fit.py`、`readiness.py` | 实时引擎负载特征、离线非负拟合与无推理就绪门控 |
| `scripts/reinstall_clean.py`、`preflight.py` | 干净安装/插件审计与 NPU 环境预检 |
| `scripts/calibrate_prefill.py`、`calibrate_reload.py`、`fit_hbm_cost.py` | 全套系数标定（`β`、`γ_dram`、`γ_ssd`、`ssd_fixed_overhead_ms` 与实时负载模型） |
| `scripts/configure_from_log.py`、`configure_hbm.py`、`configure_memcache_storage.py` | 布局契约绑定（含 `--pool-beta`、`--auto-adapt`）、多变体生成与 MemCache 存储开关原子校验 |
| `scripts/audit_execution_path.py`、`analyze_router_log.py`、`audit_tier_pricing.py`、`audit_cache_counters.py` | 压测后离线执行路径审计、选路画像分析、分级计价核验与 Prometheus 缓存计数对账 |
| `scripts/serve_backend.sh`、`serve_active.sh`、`deploy_offload_kvcompass_030.sh` | 纯 HBM、独立 DRAM、共享 DRAM-only 与完整三级卸载的参考启动脚本 |
| `tests/` | 全量 CPU 回归测试（涵盖协议、三层编码、孤儿防护与异构块对齐、四路 `--auto-adapt`、HBM 块池守卫、准入审计与标定流程） |

---

## 4. 关键环境变量与运维排障

### 核心环境变量速查

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `KVCOMPASS_INPROCESS_MODE` | `off` | `off`（原生基线/布局采集）、`shadow`（只观测不改派）、`active`（正式接管路由） |
| `KVCOMPASS_INPROCESS_CONFIG` / `KVCOMPASS_CONFIG` | — | 绑定后的 JSON 配置文件路径（`serve_active.sh` 用前者，`deploy_offload_kvcompass_030.sh` 用后者） |
| `KVCOMPASS_GLOBAL_DP_SIZE` | — | 单机总 DP 副本数（自定义 `vllm serve` 命令时须显式导出与 `--data-parallel-size` 一致） |
| `KVCOMPASS_ENGINE_STATE_ENABLED` | `1` | 启用权威 `EngineState` 本地快照（推荐开启） |
| `KVCOMPASS_ENGINE_STATE_BASE_PORT` | `7557` | `EngineState` 起始端口（rank `r` 使用 `BASE_PORT + r`；若改动需同步更新配置中的 `engine_state_base_port`） |
| `KVCOMPASS_ENGINE_STATE_DRAM` | `0` | 模式 B 置 `1`（启用 `KVCompassCPUOffloadConnector`）；模式 A/C1/C2 必须为 `0` |
| `KVCOMPASS_DRAM_CPU_BYTES` / `KVCOMPASS_DRAM_LAZY_OFFLOAD` | `0` / `0` | 模式 B 每 DP rank 分配的 CPU DRAM 字节数，以及是否开启 `lazy_offload` |
| `KVCOMPASS_ENGINE_STATE_OFFLOAD` | `0` | 模式 C1/C2 置 `1`（与 `AscendStoreConnector` 叠加时的权威本地 HBM + 延迟入池守护） |
| `KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS` | `0` | 模式 C1/C2 置 `1` 开启 MemCache 非阻塞实时外层观测（`0` 为仅 HBM 消融） |
| `MMC_STORAGE_ENABLED` | `1`（模式 C 脚本） | 物理 DirStore SSD 开关：`deploy_offload_kvcompass_030.sh` 自动同步改写/校验 `mmc-local.conf` 并强制与 `KVCOMPASS_ENGINE_STATE_SSD` 对齐 |
| `KVCOMPASS_ENGINE_STATE_SSD` | 同 `MMC_STORAGE_ENABLED`（默认 `1`） | 模式 C2 置 `1`（含 SSD 观测）、模式 C1 置 `0`（仅共享 DRAM 观测）；开启分层观测时须与物理 `storage.enabled` 一致 |
| `KVCOMPASS_OFFLOAD_TIER_POLL_S` / `KVCOMPASS_OFFLOAD_TIER_BATCH` | `0.1` / `1024` | 模式 C1/C2 双队列优先级观测器轮询周期（秒）与单批上限（驱逐块优先即时对账） |
| `KVCOMPASS_OFFLOAD_TIER_TTL_S` / `KVCOMPASS_OFFLOAD_TIER_MAX_FAILURES` | `10` / `3` | 单块外层证据有效秒数与连续失败清理阈值，保留 HBM |
| `KVCOMPASS_INFLIGHT_COALESCE` / `KVCOMPASS_INFLIGHT_COALESCE_MAX_SKEW` | `0`（模式 C1/C2 脚本默认 `1`） / `2` | 尝试把在途共享前缀聚拢到同一副本并限制相对原生在途请求数差 |
| `KVCOMPASS_ACTIVE_DISABLE_FILE` | `logs/active.disable` | 创建该文件即时热降级回退原生，删除后自动恢复 |

### 常见排障清单

1. **模式 C1 ↔ C2 切换与 `mmc-local.conf` 同步**：使用 `deploy_offload_kvcompass_030.sh` 时通过 `MMC_STORAGE_ENABLED=0|1`（默认联动 `KVCOMPASS_ENGINE_STATE_SSD` 并要求 `RESTART_META=1`）自动原子更新并回读校验 `ock.mmc.local_service.storage.enabled`；若使用自定义 `vllm serve` 命令，可先运行 `python scripts/configure_memcache_storage.py --config "${MMC_LOCAL_CONF}" --storage-enabled <0|1> --apply` 保证一致，切换后须用对应日志重新绑定配置。
2. **启动偶发 `zmq.error.ZMQError: Address already in use (ipc:///tmp/lookup_rpc_port_0_dp_rank0)`**：这是上游 `vllm-ascend 0.30.0` 在 dense-DP 场景下的已知缺陷（`pool_scheduler.py` 误用 `data_parallel_rank` 而非 `data_parallel_index` 拼接 IPC 路径；上游主干已通过 `vllm-project/vllm-ascend#19744` 修复，但 `0.30.0` 发布分支未合入），与 KVCompass 插件无关。遇到该启动竞态时，确认旧 `vllm` / `EngineCore` 进程全部退出，执行 `rm -f /tmp/lookup_rpc_port_*` 后重新拉起即可。
3. **模式 C1/C2 `kv-transfer-config` 约束**：`load_async` 必须为 JSON 布尔值 `true`（不可写字符串 `"false"`，Python 中非空字符串会按真值解析），`use_layerwise` 必须为 `false`，`backend` 为 `"memcache"`，`kv_role` 为 `"kv_both"`。
4. **契约指纹不匹配（`engine_state_error` / `engine_progress: not received`）**：只要修改了影响 KV 几何或观测范围的启动参数（如 `mamba-cache-dtype`、`speculative-config`、`gpu-memory-utilization`、`max-model-len`、`KVCOMPASS_ENGINE_STATE_SSD`），必须重新以 `MODE=off` 采集日志并执行 `scripts/configure_from_log.py` 重新绑定契约。
5. **A/B 压测串扰**：模式 C1/C2 每次切换对照臂或数据集前必须完整重启 vLLM、重启 `MetaService` 并清空 `KV_DIR`（`deploy_offload_kvcompass_030.sh` 默认 `RESTART_META=1` 已自动执行）。
6. **C++ `NativeIndex`（Ludo）可选加速**：默认 `index_backend="exact"` 无需编译；若需启用 `native` 索引，运行 `python scripts/build_ludo.py`（依赖系统 `openssl` 开发头文件 `openssl/evp.h`）。

---

## 5. 进阶文档索引

- **[docs/38_offload_throughput.md](docs/38_offload_throughput.md)**：0.30 单机共享卸载调度、输出吞吐优化与压测筛查矩阵。
- **[docs/37_ttft_and_four_arm_validation.md](docs/37_ttft_and_four_arm_validation.md)**：0.30 首 token 调度与四臂性能/报价离线审计规范。
- **[docs/36_tier_routing_validation.md](docs/36_tier_routing_validation.md)**：0.30 三级调度升级验收与分段计价核验。
- **[docs/35_vllm_030_offload_and_dram.md](docs/35_vllm_030_offload_and_dram.md)**：vLLM Ascend 0.30.0 外部三级卸载、非连续混合页 DRAM 连接器与三级架构技术细节。
- **[docs/33_single_host_hbm_fix_main.md](docs/33_single_host_hbm_fix_main.md)**：单机 HBM 架构、epoch 恢复、实时进度成本模型与 readiness 验收规范。
- **[docs/34_dp_topology_and_clean_install.md](docs/34_dp_topology_and_clean_install.md)**：DP 拓扑契约核验与干净安装迁移说明。
- **[docs/01_paper_and_source.md](docs/01_paper_and_source.md)** / **[docs/02_design_and_plan.md](docs/02_design_and_plan.md)**：原论文算法公式、系统设计与适配差异。
- **[docs/03_runbook.md](docs/03_runbook.md)** / **[docs/22_shared_beta_ablation.md](docs/22_shared_beta_ablation.md)**：基础运维手册与同构 `β` 池化分析。
