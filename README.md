# KVCompass on vLLM Ascend

KVCompass 在 vLLM API Server 进程内为请求选择 DP 实例，综合考虑前缀缓存命中和实例负载。**默认只使用各实例本地的 vLLM HBM KV cache**，无需额外代理、共享缓存服务或 SSD。客户端继续使用原有的 OpenAI 兼容接口。

本分支 `main-0.30.0` 面向单机多实例，已验证环境为 **vLLM 0.30.0、vLLM Ascend 0.30.0、CANN 9.2.1**。下文以 8×910B4、Qwen3.8-9B-Distill、DP4×TP2 为例。

| 你的场景 | 阅读路径 |
| --- | --- |
| 首次部署 KVCompass | [安装与参数](#setup) → [纯 HBM 部署](#hbm) → [验收与回退](#verify) |
| 已有同一纯 HBM 部署的标定配置 | [安装与参数](#setup) → [启动 Active](#active) → [验收与回退](#verify) |
| 已有共享 DRAM 或 SSD 服务 | [安装与参数](#setup) → [接入开关](#shared) → [标定 DRAM / SSD 并绑定](#calibrate-shared) → [验收与回退](#verify) |
| 已有 OSCAR 0.30.0 发布版服务 | [OSCAR de82d07 接入和完整前缀验收](docs/42_oscar_release_checkpoints.md) |
| 换模型、排查启动或路由异常 | [配置变更和排障](#ops) · [架构与源码](#architecture) · [专项文档](#guides) |

<a id="setup"></a>
## 1. 安装与参数

### 1.1 安装进程内插件

在 Ascend Linux 服务器运行 vLLM 的 Python 环境中操作。准备 Python ≥3.10、CANN、PyTorch、`torch_npu` 和 [pyproject.toml](pyproject.toml) 中的依赖。参考环境使用 `torch 2.10.0+cpu` 和 `torch_npu 2.10.0.post7`。先加载现场 CANN 环境，确认 `python` 与 `vllm` 来自同一环境。

```bash
# 首次获取仓库
git clone --branch main-0.30.0 https://gitee.com/dmsgk23/kvcompass_vllm_ascend.git
cd kvcompass_vllm_ascend
```

已有仓库时，先停止使用该 editable 目录的旧服务。用 `git status -sb` 检查并保留现场改动，再执行 `git switch main-0.30.0` 和 `git pull --ff-only origin main-0.30.0`。以下命令在仓库根目录的同一个 Bash 会话执行。

```bash
git rev-parse HEAD
python -m pip install -e . --no-deps --no-build-isolation
python -m kvcompass_ascend.installation --source-root "$PWD"
npu-smi info
df -h /dev/shm
# 可选，安装 test 依赖后运行 CPU 回归
# python -m pytest -q
```

- 检查本项目的两个插件入口 `kvcompass_inprocess` 和 `kvcompass_batch_profile`。若存在重复安装或旧入口，先用 `python scripts/reinstall_clean.py --audit-only` 检查，确认后用 `python scripts/reinstall_clean.py` 清理并重装。
- 通常保持 `VLLM_PLUGINS` 未设置。若环境使用插件白名单，需在保留 Ascend 原有插件的基础上加入 `kvcompass_inprocess`。
- 确认卡数、设备可见性和容器共享内存满足 vLLM 启动要求。下列脚本会在 `0.0.0.0` 监听 API，请按现场访问策略限制接口和事件端口的访问范围。

### 1.2 设置模型和实例

```bash
export MODEL_PATH=/softwarePlatform/models_directory/Qwen3.8-9B-Distill
export MODEL_ID=qwen38-9b-distill-bf16-v1   # 按实际权重版本及精度填写
export SERVED_MODEL_NAME=qwen3.8 VLLM_PORT=2411
export DP_SIZE=4 TP_SIZE=2 DEVICE_IDS=0,1,2,3,4,5,6,7
export MAX_MODEL_LEN=262144 MAX_NUM_BATCHED_TOKENS=4096 MAX_NUM_SEQS=128
export GPU_MEMORY_UTILIZATION=0.9
export MAMBA_CACHE_DTYPE=bfloat16 MAMBA_SSM_CACHE_DTYPE=bfloat16
export KVCOMPASS_ENGINE_STATE_ENABLED=1 KVCOMPASS_ENGINE_STATE_BASE_PORT=7557
export KVCOMPASS_OBSERVE_EVENTS=1 KVCOMPASS_ACTIVE_PASSTHROUGH=0
export KVCOMPASS_HYBRID_RETENTION=observe KVCOMPASS_CACHE_REPLACEMENT=native
export KVCOMPASS_INFLIGHT_COALESCE=1 KVCOMPASS_INFLIGHT_COALESCE_BLOCK=0
export KVCOMPASS_INFLIGHT_COALESCE_MIN_BLOCKS=4 KVCOMPASS_INFLIGHT_COALESCE_MAX_SKEW=2

# 纯 HBM 默认值。已有共享缓存的服务按第 4 节覆盖。
export KVCOMPASS_ENGINE_STATE_DRAM=0 KVCOMPASS_ENGINE_STATE_OFFLOAD=0
export KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=0 KVCOMPASS_ENGINE_STATE_SSD=0

# 换成 Qwen3.8-27B BF16 时，在预检前覆盖以下参数
# export MODEL_PATH=/softwarePlatform/models_directory/Qwen3.8-27B
# export MODEL_ID=qwen38-27b-bf16-v1 DP_SIZE=2 TP_SIZE=4

mkdir -p results
D=$(mktemp -d "$PWD/results/kvcompass.XXXXXXXX") && export D
echo "本轮目录 $D"
git rev-parse HEAD > "$D/commit.txt"
python scripts/preflight.py --npu --model "$MODEL_PATH" --output "$D/preflight.json"
```

检查 `preflight.json` 中的 `npu.available`、`npu.count`、安装版本和 `model_config_sha256`。`DP_SIZE × TP_SIZE` 应等于设备数。根据模型实际能力设置最大长度、MTP、RoPE 和图捕获参数。已有服务应保持原启动参数，避免改变测试条件。客户端并发 C32/C64 与引擎 `MAX_NUM_SEQS` 分开设置。

| 默认端口 | 用途 |
| --- | --- |
| `2411` | vLLM HTTP 接口，供客户端、标定脚本及健康检查使用 |
| `7557 + DP rank` | EngineState 本机快照和增量订阅，DP4 使用 `7557–7560` |
| `5557 / 6557` | KV 事件发布和回放的基准端口，按 DP rank 偏移 |

<a id="hbm"></a>
## 2. 纯 HBM 部署

### 2.1 启动原生 DP 服务并采集布局

`off` 关闭 KVCompass 选路，保留缓存事件与引擎状态观测。先用这个服务采集布局和标定 β。每次启动使用新的日志，避免混入旧的 EngineCore 记录。

```bash
export KVCOMPASS_INPROCESS_MODE=off
nohup bash scripts/serve_backend.sh > "$D/layout.log" 2>&1 </dev/null &
echo "$!" > "$D/layout.pid"

curl -fsS --retry 120 --retry-delay 5 --retry-connrefused "http://127.0.0.1:$VLLM_PORT/health"
curl -fsS "http://127.0.0.1:$VLLM_PORT/v1/models"
grep 'KVCOMPASS_LAYOUT' "$D/layout.log"
```

核对服务别名、所有 DP rank 的布局、各组块大小、实际 KV 池、Mamba 模式与 MTP 设置。EngineCore 本地 `dp_size=1` 可以正常，`global_dp_size` 应与 `DP_SIZE` 一致。混合模型需要 `mamba_cache_mode=align` 和稀疏 checkpoint 事件适配。

### 2.2 生成标定配置并测量 β

**按当前部署生成 `base.json`，无需为每种模型维护一份模板。** [dp4_tp2.json](configs/dp4_tp2.json) 是历史示例，含旧的 Qwen3.5-9B 标识、4 个副本和 β 占位值。即使同为 DP4×TP2，也不能直接把它当作已标定的 Active 配置。

| 参数 | 换模型或实例时如何处理 |
| --- | --- |
| `upstream`、`served_model`、`namespace` | 匹配实际端口和服务别名。用权重版本、精度、DP/TP 和缓存范围区分命名空间 |
| `workers`、`beta_ms_per_token`、`network_ms` | `workers=DP_SIZE`，两个数组各有 DP 个元素。DP4×TP2 填 4 项，DP2×TP4 填 2 项。单机网络附加成本从零开始，β 由下方冷算标定覆盖 |
| `group_modes`、`cuts`、`cut_mode`、`engine_contract` | 从当前启动日志生成。脚本把候选切点向上对齐至各组块大小的最小公倍数，纯全注意力用 `fixed`，混合模型用 `observed` |
| `queue_ms_per_request`、`running_ms_per_request`、`lambda_max`、`tau_ms` | 可先沿用代码默认值 10 ms、1 ms、8、100 ms。这些是调度初值，β 标定不会拟合它们，换负载后需通过配对压测确认效果 |
| DRAM / SSD 回载系数 | 纯 HBM 跳过。需要共享缓存感知时，先设定[作用域](#shared)，在对应服务上测 β，再按[第 4.2 节](#calibrate-shared)测 γ |

当前布局绑定支持 `full_attention` 和 `mamba`。新模型先检查第 2.1 节的实际布局。配置校验允许 1–16 个 DP 实例，只有一个实例时没有跨实例选路空间。

```bash
python - "$D/base.json" <<'PY'
import json, os, sys
from pathlib import Path
from kvcompass_ascend.config import Config

env = os.environ
dp, tp = int(env["DP_SIZE"]), int(env["TP_SIZE"])
scope = "offload-hbm" if env["KVCOMPASS_ENGINE_STATE_OFFLOAD"] == "1" else "hbm"
if env["KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS"] == "1":
    scope = "shared-dram-ssd" if env["KVCOMPASS_ENGINE_STATE_SSD"] == "1" else "shared-dram"
cfg = Config(
    upstream="http://127.0.0.1:" + env["VLLM_PORT"],
    served_model=env["SERVED_MODEL_NAME"],
    namespace=f"{env['MODEL_ID']}:dp{dp}tp{tp}:{scope}:text",
    workers=dp,
    engine_state_base_port=int(env["KVCOMPASS_ENGINE_STATE_BASE_PORT"]),
    beta_ms_per_token=[0.1] * dp,  # 只用于启动标定
    network_ms=[0.0] * dp,
)
cfg.validate()
Path(sys.argv[1]).write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
print(cfg.namespace, cfg.upstream, cfg.served_model, cfg.workers)
PY

python scripts/calibrate_prefill.py --config "$D/base.json" \
  --lengths 4096,8192,16384,32768 --repeats 3 --pool-beta \
  --measurements "$D/prefill.json" --output "$D/beta.json"
```

β 表示每多计算一个未命中 token 的 prefill 时间，单位为 ms/token。标定期间保持服务空闲，长度覆盖实际业务范围。检查 `prefill.json` 的 `per_rank_fits`、正斜率和拟合质量。`--pool-beta` 将同轮实测的各 rank 斜率取均值，适合同构且速度接近的实例。若各实例速度有稳定差异，去掉该参数保留各自的 β。

### 2.3 绑定纯 HBM 布局

需要共享 DRAM 或 SSD 感知时，保留 `$D/beta.json` 并直接转至[第 4.2 节](#calibrate-shared)。

```bash
python scripts/configure_from_log.py --config "$D/beta.json" --log "$D/layout.log" \
  --admission off --engine-state-period-s 0.025 --output "$D/active.json"
sha256sum "$D/active.json"
```

本例沿用纯 HBM 的回归配置，使用 `exact` 索引和 `legacy` 负载模型，开启在途合流。**`--admission off` 仅关闭准入过滤，KVCompass 仍会在 Active 模式下选路。** 脚本从真实布局推导缓存组、切点和引擎契约，混合模型自动采用 `observed`。标定后不要再次传入 `--workers --served-model --namespace` 组合，该操作会把 β 重置为占位值。

<a id="active"></a>
### 2.4 启动 Active

先通过现场服务管理工具停止采集服务，确认旧 API、EngineCore 和 TP worker 均已退出。复用已验证的配置时，把 `CFG` 改为该 JSON 的绝对路径。先设置下面的插件环境，每次启动用新的 `RUN` 目录。

```bash
CFG="$D/active.json"
RUN=$(mktemp -d "$D/active.XXXXXXXX") && export RUN
cp -- "$CFG" "$RUN/config.json"
export KVCOMPASS_INPROCESS_MODE=active
export KVCOMPASS_INPROCESS_CONFIG="$RUN/config.json"
export KVCOMPASS_INPROCESS_LOG="$RUN/kvcompass.journal.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$RUN/kvcompass.status.json"
export KVCOMPASS_ACTIVE_DISABLE_FILE="$RUN/kvcompass.disable"
export KVCOMPASS_RECOVERY_REQUEST_FILE="$RUN/kv.recovery"
echo "本次服务目录 $RUN"
```

**纯 HBM** 直接使用 [serve_active.sh](scripts/serve_active.sh)。使用已有外部缓存服务时，按[第 4 节](#shared)保留原启动命令和连接器。

```bash
nohup bash scripts/serve_active.sh > "$RUN/backend.log" 2>&1 </dev/null &
echo "$!" > "$RUN/launcher.pid"
```

<a id="verify"></a>
## 3. 验收与回退

### 3.1 确认主动路由就绪

在服务所在容器内检查当前进程的状态文件。`/health` 只能确认 vLLM 可用，KVCompass 有单独的就绪检查。

```bash
curl -fsS --retry 120 --retry-delay 5 --retry-connrefused "http://127.0.0.1:$VLLM_PORT/health"
python -m kvcompass_ascend.readiness --mode active --timeout 120 \
  --config "$KVCOMPASS_INPROCESS_CONFIG" --status "$KVCOMPASS_INPROCESS_STATUS"
```

预期 `passed=true`。再核对 `$RUN/kvcompass.status.json` 的运行时字段。

| 字段 | 预期 |
| --- | --- |
| `effective_active`、`readiness.checks.engine_views_verified` | 均为 `true` |
| `discovery.ranks[*].fresh` | 全部为 `true`，rank 数量等于 DP 数 |
| `affinity_admission.mode` | 本文纯 HBM 配置为 `off` |
| `active_options.inflight_coalesce.enabled` | 本文合流配置为 `true` |
| `engine_progress[*].registry.ancestor_recovery` | 允许暂时存在 `pending`，祖先补齐后可观察到 `promoted` 增长 |

### 3.2 验证实际派发与目录恢复

向原有业务接口发送带共同长前缀的请求，按请求 ID 关联 journal 的 `dispatch` 和 `finish`。检查实际派发 rank、回退原因与 `actual_local_cached_tokens`。主动选中的实例可能与原生选择一致，应分别统计主动决策次数和实际改派次数。

纯 HBM 可在空闲、独占的测试服务上运行[恢复探针](scripts/probe_hbm_recovery.py)。将当前 tokenizer 渲染的一维整数 token ID 数组保存为 `$D/prompt.json`。下例适用于可复用部分超过 28000 tokens 的长前缀。使用新的输出文件和事先不存在的恢复请求文件。

```bash
python scripts/probe_hbm_recovery.py \
  --config "$KVCOMPASS_INPROCESS_CONFIG" --status "$KVCOMPASS_INPROCESS_STATUS" \
  --journal "$KVCOMPASS_INPROCESS_LOG" --recovery-file "$KVCOMPASS_RECOVERY_REQUEST_FILE" \
  --prompt-tokens "$D/prompt.json" --rank 0 --minimum-hit 28000 --output "$RUN/recovery.json"
```

探针会主动使 API 目录失效，并验证同一引擎启动周期内能否在无新推理的情况下恢复。正式压测应另起干净的服务，保持原生与 Active 的后端配置、输入顺序、并发和输出长度一致。等派发与完成记录结清后，可执行 `python scripts/analyze_router_log.py --log "$KVCOMPASS_INPROCESS_LOG" --output "$RUN/profile.json"` 复核路由。

### 3.3 临时回退原生 DP 选择

创建禁用文件后，等待状态刷新，确认 `effective_active=false` 且 `manual_enabled` 检查失败。服务仍可接收请求。

```bash
touch "$KVCOMPASS_ACTIVE_DISABLE_FILE"
```

排障完成后执行 `rm -f -- "$KVCOMPASS_ACTIVE_DISABLE_FILE"`，再运行第 3.1 节就绪检查。热回退只影响新请求的选路，已派发请求继续执行。

<a id="shared"></a>
## 4. 可选接入已有的共享 DRAM 或 SSD

**纯 HBM 用户可以跳过本节。** 这里假设已有能独立读写共享缓存的 vLLM 服务。保留该服务的模型、连接器、存储配置与启动方式，只为 KVCompass 增加观测和选路。以下开关决定 KVCompass 可以使用哪些缓存证据，不负责创建、扩容或启停物理缓存。

### 4.1 在原启动环境中设置作用域

沿用第 1.2 节的模型和 DP 参数，按实际服务设置别名、端口与设备。原生共享层使用 `AscendStoreConnector`、`backend=memcache`、`kv_role=kv_both`、`use_layerwise=false`、`load_async=true`。布尔参数使用 JSON 布尔类型。已有 `OscarAscendStoreConnector` 服务请保留原连接器，按[手册 42](docs/42_oscar_release_checkpoints.md)显式启用适配并重新绑定布局。

| KVCompass 环境变量 | 纯 HBM | 已有共享 DRAM | 已有共享 DRAM + SSD |
| --- | :---: | :---: | :---: |
| `KVCOMPASS_ENGINE_STATE_ENABLED` | 1 | 1 | 1 |
| `KVCOMPASS_ENGINE_STATE_OFFLOAD` | 0 | 1 | 1 |
| `KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS` | 0 | 1 | 1 |
| `KVCOMPASS_ENGINE_STATE_DRAM` | 0 | 0 | 0 |
| `KVCOMPASS_ENGINE_STATE_SSD` | 0 | 0 | 1 |

`KVCOMPASS_ENGINE_STATE_DRAM=1` 专用于[各实例私有的 CPU 缓存](docs/35_vllm_030_offload_and_dram.md)，共享 DRAM 保持 `0`。若后端已使用外部缓存，只想让 KVCompass 按本地 HBM 选路，可保留 `KVCOMPASS_ENGINE_STATE_OFFLOAD=1` 并设置 `KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=0`，然后按第 2.3 节重新绑定。

```bash
export KVCOMPASS_GLOBAL_DP_SIZE="$DP_SIZE"
export KVCOMPASS_ENGINE_STATE_ENABLED=1 KVCOMPASS_ENGINE_STATE_DRAM=0
export KVCOMPASS_ENGINE_STATE_OFFLOAD=1 KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1
export KVCOMPASS_ENGINE_STATE_SSD=0    # 已有共享 DRAM + SSD 时改为 1
export KVCOMPASS_INPROCESS_MODE=off
```

以下是需要合并进现有 `vllm serve` 命令的参数片段。保持单 API 进程、单机内部 DP 负载均衡和异步调度。相同参数只保留一处。若设置了插件白名单，确保其中包含 `kvcompass_inprocess`。

```bash
--api-server-count 1 --distributed-executor-backend mp --async-scheduling \
--data-parallel-size "$DP_SIZE" --data-parallel-size-local "$DP_SIZE" --tensor-parallel-size "$TP_SIZE" \
--enable-prefix-caching --enable-prompt-tokens-details \
--scheduler-cls kvcompass_ascend.diagnostics.InspectAsyncScheduler \
--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:6557","topic":"kvcompass","buffer_steps":10000}'
```

<a id="calibrate-shared"></a>
### 4.2 执行共享 DRAM / SSD 标定并绑定

用第 4.1 节的 `off` 环境启动**已有服务**，保持目标缓存层开启。把本次所有 rank 的布局日志保存为 `$D/layout.log`，按第 2.2 节在这个服务上生成 `$D/beta.json`。标定会发送请求并替换缓存，请使用独占、空闲的测试服务。

[calibrate_reload.py](scripts/calibrate_reload.py) 在同一 rank 对比 HBM 命中与逐出后回载的 TTFT，按实际复用 token 数拟合增量成本。下面的 Bash 脚本根据 `KVCOMPASS_ENGINE_STATE_SSD` 自动选择流程，标定结果通过 `--output` 逐步传递，无需手工复制系数。

| 目标 | 脚本参数 | 配置传递顺序 |
| --- | --- | --- |
| 共享 DRAM | `--tier offload_dram` | `beta.json → dram.json → active.json` |
| 共享 DRAM + SSD | 先 `offload_dram`，再 `--tier offload_ssd --require-ssd-hits` | `beta.json → dram.json → ssd.json → active.json` |

以下按 32K 长前缀给出起点。`NEVICT_DRAM` 是每次向目标 rank 发送的填充请求数，需刚好能逐出本地 HBM 且在共享 DRAM 中保留目标。`NEVICT_SSD` 是分摊到所有 rank 的**总数**，需足以让目标从共享 DRAM 移到 SSD。按实际池容量调整，两者都不是模型常量。仅启用 SSD 时才需要提供可读的介质指标地址。

```bash
CALIB_RANK=0
RELOAD_LENGTHS=8192,20480,32768
EVICT_LENGTH=32768
NEVICT_DRAM=36
NEVICT_SSD=$((NEVICT_DRAM * DP_SIZE))  # DP4 示例共 144 次，按实际溢写情况调整
META_METRICS_URL="${META_METRICS_URL:-http://127.0.0.1:18000/metrics}"

(
  set -euo pipefail
  [[ "$KVCOMPASS_INPROCESS_MODE" == off && "$KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS" == 1 ]] ||
    { echo "请先按第 4.1 节启动带共享缓存的 off 服务"; exit 1; }
  [[ -s "$D/beta.json" && -s "$D/layout.log" && ! -e "$D/active.json" ]] ||
    { echo "检查本轮 beta.json、layout.log，勿复用已有 active.json 的目录"; exit 1; }
  fit=$(mktemp -d "$D/reload.XXXXXXXX")
  echo "标定报告目录 $fit"
  common=(--rank "$CALIB_RANK" --lengths "$RELOAD_LENGTHS" --evict-length "$EVICT_LENGTH"
          --hbm-repeats 5 --reload-cycles 3)
  if [[ "$KVCOMPASS_ENGINE_STATE_SSD" == 1 ]]; then
    common+=(--meta-metrics-url "$META_METRICS_URL")
  fi

  # 两种共享模式均测 DRAM γ，保留同一服务标定的 β
  python scripts/calibrate_reload.py --tier offload_dram --config "$D/beta.json" \
    "${common[@]}" --evict-count "$NEVICT_DRAM" \
    --measurements "$fit/dram.fit.json" --output "$fit/dram.json"
  measured="$fit/dram.json"

  if [[ "$KVCOMPASS_ENGINE_STATE_SSD" == 1 ]]; then
    # 标定脚本的外层命中数合并了 DRAM 和 SSD，单独排除 DRAM 拟合中的 SSD 读回
    python - "$fit/dram.fit.json" <<'PY'
import json, sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for row in report["lengths"]:
    for sample in row["reload_samples"]:
        if sample["valid"] and sample.get("delta_ssd_hits") != 0:
            raise SystemExit(f"长度 {row['length']} 的 DRAM 样本混入 SSD 或指标缺失，请检查计数器和填充量")
PY
    # 仅开启 SSD 时测 SSD γ 和每请求固定开销，保留 β 和 DRAM γ
    python scripts/calibrate_reload.py --tier offload_ssd --config "$fit/dram.json" \
      "${common[@]}" --evict-count "$NEVICT_SSD" --evict-all-ranks --require-ssd-hits \
      --measurements "$fit/ssd.fit.json" --output "$fit/ssd.json"
    measured="$fit/ssd.json"
  fi

  # 绑定实际布局，采用共享缓存回归配置 Q0
  python scripts/configure_from_log.py --config "$measured" --log "$D/layout.log" \
    --admission native_ttft --balance-equal-cache --legacy-equal-cache \
    --min-net-saving-ms 0 --kv-pressure-threshold 0.5 --throughput-mode off \
    --engine-state-period-s 0.025 --output "$D/active.json"
  sha256sum "$D/active.json"
)
```

**验收标定结果后再启用 Active。** 在打印的报告目录中查看 `dram.fit.json` 和适用的 `ssd.fit.json`。

- `passed=true` 要求至少两个不同的有效回载深度、正斜率和默认 R² ≥ 0.5。两种 γ 的单位均为 ms/token。SSD 固定开销为拟合截距与零的较大值，单位为 ms。
- 查看 `lengths[].reload_samples[]` 的 `valid` 与 `reasons`。默认要求本地命中为零、外层命中至少约为 prompt 的 80%，且输出摘要与有效 HBM 参照一致。若仍命中本地，增加目标 rank 的填充量。输出不一致时先排查回载正确性。
- DRAM 样本需核实已有缓存服务的 DRAM 读增量。启用 SSD 时，DRAM 有效样本的 `delta_ssd_hits` 必须为零，缺失值不能当零。SSD 有效样本要求该值为正，表示 SSD 参与回载，不能说明所有 token 都来自 SSD。若现场指标名称不同，给 `common` 增加 `--ssd-metric-regex` 匹配实际命中计数器。
- 离线 `--fit-from` 须使用与目标 `--tier` 一致的完整 JSON 报告或带介质标签的 JSONL。旧 JSONL 缺少 `tier` 时请用原始完整报告。默认复核预热、有效 HBM 与回载样本的输出摘要。SSD 拟合继续传 `--require-ssd-hits`，每次有效回载都须有正增量。旧采集若可能误读 Prometheus 时间戳，应先核对原始指标。

### 4.3 启用共享缓存感知并验收

停止采集服务，执行第 2.4 节的**第一段环境设置**，保留第 4.1 节的共享缓存开关，用原服务命令重新启动。确认原启动器没有覆盖 `KVCOMPASS_INPROCESS_CONFIG`、`KVCOMPASS_INPROCESS_MODE` 和日志路径。先按第 3.1 节验收，再核对 `cpu_scope=shared`、`engine_state_offload_tiers=true`、`engine_state_ssd` 与实际介质一致。上述状态由配置派生，不要直接将 `engine_state_offload_tiers` 或 `engine_state_ssd` 添加到顶层 JSON。

各 rank 有真实缓存流量后，按对应介质追加检查。开了 SSD 但还没有出现 SSD 块时，先补充能触发外层驻留的测试流量。

```bash
evidence=--require-dram-only
if [[ "$KVCOMPASS_ENGINE_STATE_SSD" == 1 ]]; then evidence=--require-ssd-evidence; fi
python -m kvcompass_ascend.readiness --mode active --timeout 120 \
  --config "$KVCOMPASS_INPROCESS_CONFIG" --status "$KVCOMPASS_INPROCESS_STATUS" "$evidence"
```

介质检查验证 KVCompass 已看到对应缓存块。实际回载量查看 `finish.actual_external_cached_tokens`。区分 DRAM 和 SSD 的真实读回还需结合现有缓存服务的介质计数。对比调度收益时，保持外部缓存条件相同，只切换 KVCompass 的 `off` 和 `active`。

<a id="ops"></a>
## 5. 配置变更和排障

| 变更或现象 | 建议操作 |
| --- | --- |
| 更换权重、量化方式、DP/TP 或推理版本 | 更新模型标识与实例数，重新采集布局、测 β 并绑定。启用共享层时复核对应 γ |
| 调整缓存精度、MTP、图、最大长度、池大小或可见介质 | 用实际启动日志重绑契约，核对各 rank 容量和缓存几何。计算或回载路径改变时重新标定 |
| 只换数据集或客户端并发 | 同一服务配置通常可复用标定。若 prompt 长度明显超出标定区间，补充测点 |
| `/health` 正常但无插件状态文件 | 检查插件入口、白名单、`KVCOMPASS_INPROCESS_MODE`、配置绝对路径、文件写权限和 API 日志 |
| `engine_views_verified=false` | 逐 rank 查看 `discovery.ranks[*].state_error`、`last_invalidation` 和 `engine_progress[*].received_age_s`。确认 API 与全部 EngineCore 使用相同提交、布局和端口 |
| `snapshot lacks a resident prefix's ancestor descriptors` | 更新并重启 API 和所有 EngineCore。观察 `snapshot_missing_ancestors`、`snapshot_ancestor_backoff`、`engine_state_error` 的增量。详见[快照恢复验收](docs/40_engine_state_ancestor_recovery.md) |
| 预期纯 HBM 关闭准入却出现大量压力回退 | 核对实际加载的 `affinity_admission.mode`、`active_options.inflight_coalesce.enabled` 和配置指纹，避免沿用 `native_pressure` 实验配置 |

`KVCOMPASS_HYBRID_RETENTION=observe` 和 `KVCOMPASS_CACHE_REPLACEMENT=native` 为本文的对照条件。若已有环境验证了 `semantic` 等其他策略，保持原生与 Active 两边一致并按实际布局绑定。升级时通过 `git rev-parse HEAD` 确认代码版本，避免仅凭 Python 包版本判断。

<a id="architecture"></a>
## 6. 架构与源码

`kvcompass_inprocess` 挂载到 API Server 的 `DPLBAsyncMPClient`。KVCompass 读取各 rank 的缓存目录和负载，计算推荐 rank。vLLM 负责最终派发、在途请求计数和完成登记。下图展示纯 HBM 的 DP4 部署。

```mermaid
flowchart LR
    U[OpenAI 客户端] --> A["vLLM API Server :2411 + KVCompass"]
    A --> D0["DP0 · 本地 HBM · EngineState :7557"]
    A --> D1["DP1 · 本地 HBM · EngineState :7558"]
    A --> D2["DP2 · 本地 HBM · EngineState :7559"]
    A --> D3["DP3 · 本地 HBM · EngineState :7560"]
    D0 -. 快照与增量 .-> A
    D1 -. 快照与增量 .-> A
    D2 -. 快照与增量 .-> A
    D3 -. 快照与增量 .-> A
```

| 路径 | 职责 |
| --- | --- |
| `src/kvcompass_ascend/vllm_plugin.py`、`inprocess.py`、`active.py`、`native_gain.py` | 进程内插件入口、shadow/active 生命周期、层级净收益准入守卫与安全回退 |
| `src/kvcompass_ascend/policy.py` | 联合评分、容量价格 `λ`、per-rank HBM `belief` 与共享层 `shared_belief` 隔离、实时进度融合 |
| `src/kvcompass_ascend/index.py` | 2-bit 四态槽位编码 (`NONE=0, HBM=1, DRAM=2, SSD=3`)、`ExactIndex` 与可选 `NativeIndex` (Ludo + Bloom) |
| `src/kvcompass_ascend/events.py`、`engine_state.py`、`engine_subscriber.py` | 组感知前缀链验证、共享 DRAM/SSD 传播、epoch 快照恢复与按层清空 |
| `src/kvcompass_ascend/engine_observer.py`、`dram_connector.py`、`dram_observer.py` | 0.30.0 `KVCompassCPUOffloadConnector` v2（#51718 非连续混合视图合并）、`AscendHybridKVCacheCoordinator` 契约补齐、实时 `WAITING_FOR_REMOTE_KVS` 进度观测 |
| `src/kvcompass_ascend/offload_tier_observer.py` | 非阻塞只读 MemCache DRAM/SSD 层级观测器（兼容 0.30.0 整数块哈希，不触发 SSD→DRAM Rewarm） |
| `src/kvcompass_ascend/diagnostics.py`、`engine_events.py` | `InspectAsyncScheduler` 布局采集与稀疏 Mamba checkpoint 区间修正 |
| `src/kvcompass_ascend/engine_load.py`、`engine_fit.py`、`readiness.py` | 实时引擎负载特征、离线非负拟合与无推理就绪门控 |
| `scripts/reinstall_clean.py`、`preflight.py` | 干净安装/插件审计与 NPU 环境预检 |
| `scripts/calibrate_prefill.py`、`calibrate_reload.py`、`fit_hbm_cost.py` | 全套系数标定（`β`、`γ_dram`、`γ_ssd`、`ssd_fixed_overhead_ms` 与实时负载模型） |
| `scripts/configure_from_log.py`、`configure_hbm.py` | 布局契约绑定（含 `--pool-beta`）与多变体配置生成 |
| `scripts/serve_backend.sh`、`serve_active.sh`、`serve_shadow.sh` | 原生选路、主动选路与只观测模式的启动入口 |
| `tests/` | CPU 回归测试（涵盖协议、三层编码、观测器、准入守卫与标定流程） |

<a id="guides"></a>
## 7. 专项文档

- [安装迁移与 DP 拓扑](docs/34_dp_topology_and_clean_install.md) · [单机 HBM、索引与负载模型](docs/33_single_host_hbm_fix_main.md)
- [同构副本 β 标定](docs/22_shared_beta_ablation.md) · [EngineState 祖先缺失与恢复验收](docs/40_engine_state_ancestor_recovery.md)
- [可选缓存层与连接器](docs/35_vllm_030_offload_and_dram.md) · [分段计价验证](docs/36_tier_routing_validation.md) · [可靠性验收与配对压测](docs/39_offload_reliability.md)
- [D7～D11 回归与 27B DP2×TP4 共享 DRAM、SSD 验收](docs/41_27b_offload_release_validation.md)
- [原论文和作者实现](docs/01_paper_and_source.md) · [设计与适配差异](docs/02_design_and_plan.md)
