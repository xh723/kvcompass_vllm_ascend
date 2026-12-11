# vLLM Ascend 0.30.0 + CANN 9.2.1：叠加外部卸载与独立 HBM/DRAM 调度

`main-0.30.0` 从 `origin/fix_main @ 4ff0928` 创建，目标栈为 **vLLM 0.30.0 / vLLM Ascend 0.30.0 / CANN 9.2.1 / torch 2.10.0+cpu / torch_npu 2.10.0.post7**。本分支保留 `fix_main` 的全部 0.30.0 HBM 能力（3 列含 KV 使用率的原生 LB 视图、`resolved` 周期 checkpoint 保留、`reuse_priority` 替换、`hbm_load_mode` 主机进度模型、`NativeIndex` Ludo + Bloom 过滤），并将 `main-0.23.0` 上的外部三级卸载与独立 HBM/DRAM 两级调度完整适配到 vLLM Ascend 0.30.0。

## 1. 相对 0.23.0 适配的关键 0.30.0 上游变更

1. **Connector 模块路径迁移**：`vllm-ascend 0.30.0` 将 `SimpleCPUOffload` 从 `simple_cpu_offload` / `simple_kv_offload` 迁至 `vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.{simple_cpu_offload_connector, worker}`，并在 `SimpleCPUOffloadNPUWorker` 中增加了 NPU 事件同步 `get_finished`。
2. **vLLM #51718 统一底层缓存布局与非连续混合视图**：
   - `KVCacheTensor` 的 `shared_by` 改名为 `layers`，且每个描述符共享同一份底层 `size`（`kv_cache_tensors[0].size` 为总 GPU KV 池字节数），混合模型各 cache group 从字节 0 叠加复用同一底层分配。
   - `vllm-ascend 0.30.0` 的混合 Attention（块内 K/V 交错 `stride=(hidden, 2*hidden, ...)`）与混合 Mamba（`_adjust_kv_layout` 按页步长交错 `conv`/`ssm`）均为**非连续视图**；而上游 `SimpleCPUOffloadNPUWorker.register_kv_caches` 仍按 `storage.data_ptr()` 去重并直接按 `stride(0)` 切块，会导致共享底层分配的多层或子块丢失。
   - [dram_connector.py](../src/kvcompass_ascend/dram_connector.py) 中的 `KVCompassCPUOffloadConnector`（`revision=2`）支持 0.30.0 `KVCacheTensor.layers`、非连续混合页视图合并（将同层共享存储的 K/V 或 Mamba conv/ssm 归并为 `[num_blocks, block_stride]` 连续字节视图，跨叠加组自动按 `(data_ptr, offset, page_bytes)` 去重）、分离 K/V 存储与多 kernel 子块，并复用 `SimpleCPUOffloadScheduler._derive_cpu_config` 计算 `num_cpu_blocks`。
3. **vLLM 0.30.0 原生 CPU 事件与完成签名**：
   - `SimpleCPUOffloadScheduler._process_store_completion` 签名扩展为 `(gpu_block_ids, cpu_block_ids, block_meta=None)`，且上游会在 `cpu_block_pool.kv_event_queue` 中直接追加原始 `BlockStored`（在 `block_meta` 缺失或尺寸不一致时可能带 `token_ids=[]`）。
   - [dram_observer.py](../src/kvcompass_ascend/dram_observer.py) 校验 `kv_event_medium == "CPU"`（拒绝磁盘模式）及 3 参数完成签名，忽略上游未归一化原始 `BlockStored`，在全部 TP worker 写完后从 `EngineRegistry` 发布权威归一化 `medium="CPU"` 事件（覆盖主 hash 与 `cached_block_hashes_by_block` 次级 hash），同时独立消费 `BlockRemoved`/`AllBlocksCleared`。
4. **AscendHybridKVCacheCoordinator 0.30.0 契约补齐**：`vllm-ascend 0.30.0` 重写的 `AscendHybridKVCacheCoordinator.__init__` 未调用上游 `super().__init__`，遗漏了 `group_block_sizes`（导致 `SimpleCPUOffloadScheduler.__init__` 报 `AttributeError`），且未将 `enable_partial_hash_hits` 按 `allow_partial_hash_hits` 门控（影响 `lazy_offload=True`）。[dram_connector.py](../src/kvcompass_ascend/dram_connector.py) 在 `SCHEDULER` 角色初始化 `SimpleCPUOffloadScheduler` 前自动、幂等地补齐这两项属性，无需手动改动容器内的 `vllm-ascend` 安装包。
5. **AscendStoreConnector 外部三级卸载**：
   - [engine_observer.py](../src/kvcompass_ascend/engine_observer.py) 校验 0.30.0 `AscendStoreConnector`（`kv_both`、`memcache`、`use_layerwise=False`、`load_async=True` 严格布尔值），并通过 `observe_offload_admission` 与 `invalid_block_ids` 守护本地 HBM 目录不被未完成外部回载污染。

## 2. 叠加三级卸载（AscendStoreConnector / MemCache + DirStore SSD）

- **PUB/replay 兼容模式**：`KVCOMPASS_ENGINE_STATE_ENABLED=0`，配置中 `engine_state_enabled=false`、`engine_contract=null`、`hbm_load_mode="off"`、`cpu_enabled=false`、`migration_enabled=false`。`events.py` 自动过滤缺少本地 `group_idx` 的外部 connector 事件；`inprocess.py` 按 `actual_local_cached_tokens` 更新 HBM belief（远端 MemCache DRAM/SSD 命中不误记为本 rank HBM 驻留）。
- **EngineState 本地 HBM 快照 + 实时引擎进度模式**：设置 `KVCOMPASS_ENGINE_STATE_ENABLED=1`、`KVCOMPASS_ENGINE_STATE_OFFLOAD=1`（connector 配置中 `load_async` 必须为 JSON 布尔值 `true`），配置设置 `engine_state_enabled=true`、`engine_state_offload=true`、`cpu_enabled=false`。
  - `engine_observer.py` 现已为三级卸载同步采集实时 `request_progress`（包含 `WAITING_FOR_REMOTE_KVS` 等待 MemCache DRAM/SSD 回载或 Rewarm 的请求计数与剩余 prefill token 数），支持通过 `scripts/configure_hbm.py` 生成 `observe` / `native_raw` / `native_filtered` 变体并在完成独立拟合验证后开启 `hbm_load_mode="active"`，在本地 HBM miss 需要走共享 MemCache 池时实现更精准的跨 rank 负载均衡。

## 3. 独立 HBM / Host DRAM 两级调度

启动器 [serve_backend.sh](../scripts/serve_backend.sh) 在启用 `KVCOMPASS_ENGINE_STATE_DRAM=1` 时自动加载 `KVCompassCPUOffloadConnector`（`kvcompass_ascend.dram_connector`），其 worker 注册日志输出在 `vllm.kvcompass_ascend.dram_connector` 命名空间下，可在启动日志中直接核对 `KVCompass DRAM: registered ...`（段数、`bytes/block`、`HBM blocks`、`CPU blocks`）：

```bash
export KVCOMPASS_ENGINE_STATE_ENABLED=1
export KVCOMPASS_ENGINE_STATE_DRAM=1
export KVCOMPASS_ENGINE_STATE_OFFLOAD=0
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_DRAM_CPU_BYTES=85899345920
export KVCOMPASS_DRAM_LAZY_OFFLOAD=0   # 默认 0 (eager)；可设为 1 对照 lazy offload
```

1. **绑定 0.30.0 DRAM 契约与可调参数**：以 `engine_contract=null`、`cpu_enabled=true`、正的 `gamma_ms_per_token` 配置为基底，先以 `KVCOMPASS_INPROCESS_MODE=off` 启动一次采集日志，再用 `scripts/configure_from_log.py`（支持 `--engine-state-period-s`、`--index-capacity`、`--max-nodes-per-rank`）绑定契约，确认全部 rank 的 `engine_state_dram=true` 且 `dram_connector.revision == 2`。
2. **HBM→DRAM 降级 `belief` 与按层清空语义**：
   - 独立 DRAM 模式下，`inprocess.py` 将本 rank 上 `HBM→DRAM` 飞行中降级但成功命中本地 DRAM 的请求计为有效本地复用（不再误判为 0 命中而拉低 `belief`），并累加 `counters["dram_tier_drift"]` 供观测轮询滞后；外部三级卸载仍严格仅以 `actual_local_cached_tokens` 衡量本地 HBM belief。
   - `events.py` 对带 `medium="GPU"/"CPU"` 的 `AllBlocksCleared` 执行按层清空，不误清另一存储层，也不会丢失 `layout_verified`。
3. **实时引擎进度模型与无键 Ludo 变体**：
   - `engine_observer.py`、`engine_load.py`、`engine_fit.py` 与 `scripts/configure_hbm.py` 均已打通独立 DRAM 与三级卸载模式：在 DRAM 模式下，`build_features` 会将 `WAITING_FOR_REMOTE_KVS` 请求的待回载字节按 `gamma_ms_per_token * remote_kv_tokens` 计入实时负载，`engine_fit` 会扣除 `gamma * actual_external_cached_tokens` 并把 `gamma_ms_per_token` 写入拟合模型校验字段。
   - 使用 `scripts/configure_hbm.py --config <bound_dram_or_offload.json> --layout-log <log> --output-dir <dir> [--engine-state-period-s 0.025 --index-capacity 262144 --max-nodes-per-rank 524288]` 可一键生成 `exact`、`observe`、`native_raw`、`native_filtered` 四组对照配置。
4. **功能探针与 γ 校准**：使用 [probe_dram_affinity.py](../scripts/probe_dram_affinity.py) 通过 12 项功能门（含 HBM 驱逐后主动选中 DRAM holder、`local=0`、`external >= minimum_hit` 及确定性输出一致），再使用仓库自带的 [calibrate_reload.py](../scripts/calibrate_reload.py)（`--tier dram`）在同 rank、空闲、同匹配深度下配对 HBM vs DRAM 拟合 `gamma_ms_per_token`（ms/token），并配合 [calibrate_prefill.py](../scripts/calibrate_prefill.py)（支持 `--pool-beta`）标定 `beta_ms_per_token`。
5. **对照试验口径**：
   - 比较 **KVCompass 路由增益（带 DRAM 后端）**：`native + DRAM` vs `KVCompass active + DRAM`（两臂开启相同的 `KVCompassCPUOffloadConnector` 与 `KVCOMPASS_DRAM_CPU_BYTES`）。
   - 比较 **DRAM 分层本身净收益**：需额外保留 `native (HBM-only)` 与 `KVCompass active (HBM-only)` 两组无 DRAM 基线，以及 `KVCOMPASS_DRAM_LAZY_OFFLOAD=0/1` 对照，确认 D2H 卸载开销与 DRAM 回载收益的净差值。

## 4. 三级卸载叠加完整三级调度（HBM + 共享 MemCache DRAM + 共享 DirStore SSD）

为同时保证**独立部署（HBM+DRAM，走 `KVCompassCPUOffloadConnector`）**与**叠加三级卸载（`AscendStoreConnector` + MemCache/DirStore SSD，走 HBM+DRAM+SSD 完整三级调度）**两条路径均能跑通并各自产生收益，当前分支已完成完整闭环实现：

1. **2-bit 原生四态编码与共享双层作用域**：
   - [index.py](../src/kvcompass_ascend/index.py) 利用每个 worker 已有 2-bit 槽位定义 `NONE=0, HBM=1, DRAM=2, SSD=3`（`0b00..0b11`），`ExactIndex` 与 `NativeIndex` 均直接支持。
   - [config.py](../src/kvcompass_ascend/config.py) 新增默认关闭的 `cpu_scope`（`"per_rank"` / `"shared"`）、`ssd_enabled`、`ssd_scope`（`"per_rank"` / `"shared"`）、`gamma_ssd_ms_per_token`、`ssd_fixed_overhead_ms`（不影响既有配置的 canonical fingerprint）。
   - 独立 DRAM（`engine_state_dram=true`）强制 `cpu_scope="per_rank"`（本卡私有 pinned DRAM）；三级卸载观测模式（`engine_state_offload_tiers=true`）使用 `cpu_scope="shared"` + `ssd_scope="shared"`，支持混合链路（前段共享 MemCache DRAM + 后段共享 DirStore SSD 自动按最差层 `SSD` 计费），并在上报 rank 过期或 MemCache 驱逐时立即 fail-closed。
2. **非阻塞 MemCache 实时层级观测器**：[offload_tier_observer.py](../src/kvcompass_ascend/offload_tier_observer.py)
   - 设置 `KVCOMPASS_ENGINE_STATE_ENABLED=1`、`KVCOMPASS_ENGINE_STATE_OFFLOAD=1`、`KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1`、`KVCOMPASS_ENGINE_STATE_DRAM=0` 后自动启用。
   - 复用 `AscendStoreConnector` 自身的 `pool_scheduler._generate_store_query_keys(..., include_layers=False)` 与只读元数据客户端 `store_scheduler.batch_get_key_info(keys, for_load=False)`（**不触发 SSD→DRAM Rewarm**、不阻塞 `scheduler.schedule()`），后台按 `KVCOMPASS_OFFLOAD_TIER_POLL_S`（默认 `0.25s`）批量对账 MemCache 的 DRAM 写入、DRAM→SSD 下沉、Rewarm 晋升回 DRAM 及 DirStore LRU 驱逐，并原子写入 `EngineRegistry`。
3. **三级统一成本与净收益选路**：[policy.py](../src/kvcompass_ascend/policy.py)、[active.py](../src/kvcompass_ascend/active.py)、[native_gain.py](../src/kvcompass_ascend/native_gain.py)、[engine_load.py](../src/kvcompass_ascend/engine_load.py) 与 [engine_fit.py](../src/kvcompass_ascend/engine_fit.py) 统一通过 `reload_cost_ms()` 对 `HBM / DRAM / SSD` 计费，按单请求净收益 `beta * cut - reload_cost_ms` 选出各 rank 最优切分，自动拒绝短前缀负收益外部回载并在浅层 HBM 与深层 DRAM/SSD 间择优。
4. **一键部署脚本、仓库内闭环标定与契约绑定**：
   - 使用 [calibrate_prefill.py](../scripts/calibrate_prefill.py)（支持 `--pool-beta` 同构均值池化）标定 `beta_ms_per_token`。
   - 使用 [calibrate_reload.py](../scripts/calibrate_reload.py) 直接完成 `gamma_ms_per_token`（`--tier dram` / `--tier offload_dram`）与 `gamma_ssd_ms_per_token` + `ssd_fixed_overhead_ms`（`--tier offload_ssd`）标定，支持对齐约束（`--require-mod` / `--avoid-mod`）、确定性输出 SHA256 校验、vLLM `/metrics` `local==0 && external>=min_hit` 门控、可选 `--drop-caches` 与 `--meta-metrics-url --require-ssd-hits`，以及**单长度逐档重启采集 + `--fit-from` 离线汇总回写配置**。
   - 使用 [deploy_offload_kvcompass_030.sh](../scripts/deploy_offload_kvcompass_030.sh)（已适配 0.30.0+、`--speculative-config`、默认重启 `MetaService` 避免清盘后元数据污染、`KVCOMPASS_TRACE_CACHE_LOOKUPS=0`、`KVCOMPASS_ENGINE_STATE_DRAM=0` 与自动识别 CANN 路径）：
     1. 先以 `KVCOMPASS_INPROCESS_MODE=off KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1 bash scripts/deploy_offload_kvcompass_030.sh` 跑原生对照臂并采集布局日志；
     2. 用 `scripts/configure_from_log.py --config <base> --log <log> --output <bound> --gamma <memcache_dram_gamma> --gamma-ssd <dirstore_ssd_gamma> --ssd-fixed-overhead-ms <ssd_fixed> --pool-beta --engine-state-period-s 0.025` 绑定三级卸载契约（自动写入 `engine_state_offload_tiers=true, cpu_enabled=true, cpu_scope="shared", ssd_enabled=true, ssd_scope="shared"`）；
     3. 再以 `KVCOMPASS_INPROCESS_MODE=active KVCOMPASS_CONFIG=<bound> bash scripts/deploy_offload_kvcompass_030.sh` 启动完整三级调度并过 `python -m kvcompass_ascend.readiness` 门控。
5. **去硬编码改造**：`dram_connector.py` / `dram_observer.py` / `engine_observer.py` 改为 `>= 0.30` 能力校验（不再写死精确 `0.30.0` 版本串）；`engine_fit.py` 自动从采样中推导一致的 `output_tokens`（不再写死 `512`）；`inprocess.py` 同时兼容 `FinishReason.ERROR` 枚举与整数码 `3`。
