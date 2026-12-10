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
4. **功能探针与 γ 校准**：使用 [probe_dram_affinity.py](../scripts/probe_dram_affinity.py) 通过 12 项功能门（含 HBM 驱逐后主动选中 DRAM holder、`local=0`、`external >= minimum_hit` 及确定性输出一致），再在同 rank、空闲、同匹配深度下配对 HBM vs DRAM 拟合 `gamma_ms_per_token`（ms/token）。
5. **对照试验口径**：
   - 比较 **KVCompass 路由增益（带 DRAM 后端）**：`native + DRAM` vs `KVCompass active + DRAM`（两臂开启相同的 `KVCompassCPUOffloadConnector` 与 `KVCOMPASS_DRAM_CPU_BYTES`）。
   - 比较 **DRAM 分层本身净收益**：需额外保留 `native (HBM-only)` 与 `KVCompass active (HBM-only)` 两组无 DRAM 基线，以及 `KVCOMPASS_DRAM_LAZY_OFFLOAD=0/1` 对照，确认 D2H 卸载开销与 DRAM 回载收益的净差值。

## 4. 三级存储（SSD = 3）调度底座（面向 MemCache DirStore SSD 适配）

为承接后续升级到 vLLM Ascend 0.30.0 的三级卸载（MemCache + DirStore SSD），当前仓库已在零内存扩容的前提下打通完整的 SSD 调度底座：

1. **2-bit 原生四态编码**：[index.py](../src/kvcompass_ascend/index.py) 利用每个 worker 已有 2-bit 槽位的第 4 个空置编码定义 `NONE=0, HBM=1, DRAM=2, SSD=3`（`0b00..0b11`），`ExactIndex` 与 `NativeIndex`（含对未修改上游 `AuthorityLudoTable` 的 2-bit 兼容路径）均直接支持。
2. **显式配置与两种作用域**：[config.py](../src/kvcompass_ascend/config.py) 新增默认关闭的 `ssd_enabled`、`ssd_scope`（`"per_rank"` 或 `"shared"`）、`gamma_ssd_ms_per_token`、`ssd_fixed_overhead_ms`（不影响既有 HBM/DRAM 配置的 canonical fingerprint）。
   - `ssd_scope="per_rank"`：适用于多机或按 NUMA/本地 NVMe 隔离的节点本地 SSD；
   - `ssd_scope="shared"`：适用于单机 8 卡共享同一 MemCache DirStore SSD 池——任一新鲜 rank 上报完整 `"SSD"` 链路后，其余无本地 HBM/DRAM 的 rank 自动可见共享 SSD 命中，用于在 HBM 热点卡高排队时果断分流到空闲卡走外部回载，并避免 `PhaseReservations` 高估排队负载；当上报 rank 过期或收到 `BlockRemoved(medium="SSD")` 时立即 fail-closed。
3. **三级统一成本与净收益选路**：[policy.py](../src/kvcompass_ascend/policy.py)、[active.py](../src/kvcompass_ascend/active.py)、[native_gain.py](../src/kvcompass_ascend/native_gain.py)、[engine_load.py](../src/kvcompass_ascend/engine_load.py) 与 [engine_fit.py](../src/kvcompass_ascend/engine_fit.py) 统一通过 `reload_cost_ms()` 对 `HBM / DRAM / SSD` 计费（`SSD` 为 `ssd_fixed_overhead_ms + gamma_ssd_ms_per_token * reused`）；启用 SSD 时 `lookup()` 按单请求净收益 `beta * cut - reload_cost_ms` 选出各 rank 最优切分，自动拒绝短前缀负收益 SSD 命中，并在浅层 HBM 与深层 SSD 间择优。
4. **事件与契约接入点（第二步对接 MemCache 0.30.0）**：[engine_state.py](../src/kvcompass_ascend/engine_state.py)、[engine_subscriber.py](../src/kvcompass_ascend/engine_subscriber.py) 与 [events.py](../src/kvcompass_ascend/events.py) 已支持 `engine_state_ssd` 契约字段与 `medium="SSD"` 的 `BlockStored` / `BlockRemoved` / 按层 `AllBlocksCleared`；待 MemCache 0.30.0 侧暴露真实 DirStore SSD 写入/Rewarm/驱逐状态后，直接喂入 `EngineRegistry` 即可闭环生效。
