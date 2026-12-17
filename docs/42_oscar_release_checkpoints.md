# 42. 接入 OSCAR 发布版的完整前缀缓存

适配基准为 [oscar-release-vllm-0.30.0 @ de82d07](https://github.com/ava131/oscar-offload-vllm-ascend0.30/tree/de82d0717d0bdb608d044141b113771939e596a9)。KVCompass 只在显式启用时连接已有的 OscarAscendStoreConnector。部署仍需 OSCAR 已有的缓存运行环境，适配、安装和 CPU 验证无需 MemCache 或 MemFabric 源码。纯 HBM 和原生 AscendStore 沿用原部署方式。

## 1. 版本与离线验证

在 KVCompass 仓库执行。指定包含发布版源码和 tests 的独立干净检出，运行前确认已安装本次 KVCompass。

```bash
export OSCAR_ROOT=/path/to/oscar-offload-vllm-ascend0.30
test "$(git -C "$OSCAR_ROOT" rev-parse HEAD)" = de82d0717d0bdb608d044141b113771939e596a9 || exit 1
python -m pip install -e . --no-deps --no-build-isolation
python scripts/check_oscar_release.py --oscar-root "$OSCAR_ROOT"
python -m pytest -q tests/test_oscar_reader.py tests/test_oscar_observer.py tests/test_oscar_routes.py
```

第一条检查脚本使用发布版自带的主机测试夹具和真实 connector 方法，模拟设备与介质。验证 TP4 提交、16,128 tokens 中间端点、跨 DP 报价、单个 GDN 分片转到 SSD 后仅计末页、重置隔离与新私有清单。运行时另检查 v3 主键算法与 TP 契约；该行为检查无法替代部署时的提交核对。

如果把补丁合入三合一仓库，保留现场独立修改的 EngineState 同步逻辑。合并本次 engine_observer、engine_state、engine_subscriber、events 与 readiness 的变更，带上 oscar_observer、oscar_reader、oscar_evidence 三个新模块。OSCAR 分支只安装一个观察器，停用此前 OscarPrefixTierBackend 的 state64 轮询。新路径无需三合一的 prefix_tier_keys、prefix_tier_media_infos 或 state64 写入补丁。合并时保留 poll 响应中的 oscar 快照处理和恢复后的首次完整同步。确认 API 和 EngineCore 从同一份 Python 包加载。

## 2. 27B DP2×TP4 服务配置

保留已经能独立运行的 OSCAR 服务命令、量化参数、内存配置与启动插件。使用 OSCAR 发布版的 kv_offload 配置生成 OscarAscendStoreConnector，kv_role 为 kv_both，load_async 使用 JSON 布尔 true。保留单 API 进程、异步调度、prefix caching、Mamba align、KV 事件、KVCompass InspectAsyncScheduler 及原有插件白名单中的 kvcompass_inprocess。详见 [README 4.1](../README.md#shared)。不要叠加第二个连接器。

所有 API 和 EngineCore 进程使用相同环境。保留 OSCAR 的 `--enable-oscar` 和统一的 `PYTHONHASHSEED`，发布版启动器默认使用 `0`。若共享视图的 scope 不一致，检查每个进程启动前的种子、模型命名空间和缓存重置记录。以下设置适用于已有 DRAM 和 SSD 的部署。

```bash
export KVCOMPASS_GLOBAL_DP_SIZE=2
export KVCOMPASS_ALLOW_EXTERNAL_CONNECTOR=1
export KVCOMPASS_ENGINE_STATE_ENABLED=1
export KVCOMPASS_ENGINE_STATE_OFFLOAD=1
export KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS=1
export KVCOMPASS_ENGINE_STATE_DRAM=0
export KVCOMPASS_ENGINE_STATE_SSD=1
export KVCOMPASS_INPROCESS_MODE=off
unset KVCOMPASS_INPROCESS_CONFIG
```

只使用共享 DRAM 时设置 `KVCOMPASS_ENGINE_STATE_SSD=0`。用上述环境启动布局采集服务，保存本次启动日志为 `$D/layout.log`。两个 rank 都需出现 `oscar_checkpoint_protocol=1`。若服务仍为早期三合一代码，请先确认日志实际使用的连接器和插件版本。

布局变更必须重新绑定。若模型、并行度、量化、外层与引擎参数相同，可使用同部署下已核验的系数和原调度策略做功能复验。以下命令的 `MEASURED` 是原已标定的 KVCompass 配置文件。更换模型或量化、服务版本、运行参数后应按 [README 4.2](../README.md#calibrate-shared) 在相同 OSCAR 部署下核对或重测 β 和 γ，保留真实的 DRAM、SSD 样本证明。未取得可靠 SSD 样本时可先验收 DRAM 作用域。

```bash
python scripts/configure_from_log.py --config "$MEASURED" --log "$D/layout.log" \
  --cut-mode observed --output "$D/oscar.active.json"
export KVCOMPASS_INPROCESS_MODE=active
export KVCOMPASS_INPROCESS_CONFIG="$D/oscar.active.json"
export KVCOMPASS_INPROCESS_LOG="$D/oscar.journal.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$D/oscar.status.json"
```

先停止布局采集服务，用同一 OSCAR 启动命令重启。保留当前策略与合流参数。默认每 0.1 秒检查最多 8 份到期或新提交的清单，每个引擎最多跟踪 1,024 份候选，租期 10 秒。可选参数为 `KVCOMPASS_OFFLOAD_TIER_POLL_S`、`KVCOMPASS_OSCAR_BATCH`、`KVCOMPASS_OSCAR_MAX_CHECKPOINTS` 和 `KVCOMPASS_OFFLOAD_TIER_TTL_S`。这些参数与 API 心跳的 event_ttl_s 独立。

## 3. 从冷启动到可验证的路由

1. 冷启动执行普通 readiness。确认两个引擎契约一致。此时没有业务清单属于正常情况。
2. 选一条新的普通文本长提示词，固定 rank 0 冷算，等完整发布后固定 rank 1 重放。再用另一条新提示词反向验证。确认输出内容、回载量以及两个引擎的 observer 统计。避免通过 reset_connector 制造本地未命中，它会改变 OSCAR 外层视图。
3. 在清单仍可读时执行专项检查。该检查要求每个 rank 有有效清单，配置为共享时还要求视图相同。只有专门制造了 SSD-only 必需分片时才追加 `--require-ssd-evidence`。

```bash
python -m kvcompass_ascend.readiness --status "$KVCOMPASS_INPROCESS_STATUS" \
  --config "$KVCOMPASS_INPROCESS_CONFIG" --mode active --require-oscar-checkpoints
jq '[.engine_progress[] | .registry.offload_tier_observer]' "$KVCOMPASS_INPROCESS_STATUS"
```

4. 去掉固定 rank 后再重放。挑选已从本地 HBM 淘汰、仍有外层证据且预计净节省为正的样本。检查 dispatch 的 tier_quotes、reload_ms、最终 rank 和 finish 的 actual_local_cached_tokens、actual_external_cached_tokens。两 rank 共享同一正报价也可能沿用原生选路。门禁通过只证明观测链路，不单独证明调度收益。
5. 另做负例。私有视图重置后原共享证据应退出，重新发布的私有清单只允许在本 rank 报价。若清单明确缺失或必要分片不完整，下一次核验应撤销该引擎对应证据。暂时无法查询时不续期。若测试要求全机共享，使用共享视图重新拉起后再测。

### 诊断字段

- `backend=oscar_checkpoint_v1`。新路径按完整端点统计，查看 checkpoint_results.CPU / SSD / unconfirmed。单个端点覆盖全部物理分片，避免把它乘以缓存组数。
- counters.planned / committed / business_hits / deduplicated 可区分计划、TP 提交、真实业务命中和写入去重。排查 invalid_depth、unsupported_hash、identity_mismatch、capture_errors、stale_results。普通文本以外的加盐、多模态、LoRA 等请求不提供外层报价。
- reader.primary_queries / primary_readable / manifest_valid / media_query_calls / media_query_keys / media_records 依次显示主键、清单验证和实际介质调用。key_info_flag 仅在拿到介质记录后显示 0。观察线程使用独立的清单 RPC 客户端，超时上限为 1 秒。介质查询仍共用底层服务和传输锁，检查 transport_busy、超时和过期量。命中清单后要验证 API 有报价。
- shared_view=false 表示当前 rank 的私有缓存视图。scope 只显示指纹。命名空间、视图、已初始化的 vLLM 哈希根不同均会阻止跨 rank 传播。不要直接把私有视图改成 shared。

## 4. 配对性能验证和回退

在同一 OSCAR 提交、同一 KVCompass 构建、同一量化模型及缓存初态下，交替运行 off 和 active 各至少三轮。采用原 740 条请求，C32、输出 512，DRAM 16 GB/卡、SSD 24 GB/卡，8 卡合计 128 GB 和 192 GB。保留数据顺序与哈希，探针使用独立服务周期。主指标为有效输出 token 总量除以 Duration。核对每轮 740 条成功、378,880 输出 tokens、零空响应，并报告 TTFT P99、TPOT、改派原因与报价兑现。对齐同一套观测开关后可单独测关闭观察器的开销。出现异常时先退回 off，保留 OSCAR 原有独立回载。若只需本地 HBM 选路，可关闭 OFFLOAD_TIERS 并重新绑定，OSCAR connector 的显式许可和 OFFLOAD 开关仍需保留。
