# EngineState 祖先缺失与快照恢复验收

## 故障边界

引擎压实目录时会保留已知驻留后代所需的祖先。若整条链都已撤销，压实后才到达的 CPU、SSD 或 GPU 子块事件可能只带父哈希。旧引擎会将这个无法还原的子块写入快照，导致 API 反复拒绝同一份快照。任一 rank 长期不新鲜就会关闭主动选路。

修复后，引擎只将可还原的描述写入增量日志和快照。其他声明在同一引擎内暂存，等父链或跨组等价端点补齐后，按依赖顺序发布仍有效的介质。外层租约过期、块撤销、清空和接收失败重建都会撤回相应证据。可计算前缀摘要仍需通过各组的驻留校验才能用于路由。

API 继续拒绝不完整快照。相同 epoch 和末尾 revision 的坏快照连续出现时，重试间隔从 0.5 秒逐次翻倍，最长 4 秒。恢复成功后重置。**仅更新 API 无法修好旧引擎持续生成的坏快照。**

## 服务器复验

1. 归档旧进程的日志、配置、状态和 journal。按现场流程更新同一环境下的 API 与全部 EngineCore，并完整重启。保持原模型、DP/TP、池大小、输入顺序、并发和路由配置。单独应用本修复无需重标定 β 或 γ。
2. 在仓库中执行专项回归。真实 ZMQ 测试需要本机回环连接，MemCache 使用测试替身。

```bash
python -m pytest -q tests/test_ancestor_recovery.py tests/test_subscriber_retries.py \
  tests/test_engine_state.py tests/test_offload_freshness.py tests/test_receive_recovery.py
```

3. 在验收终端把下列两个环境变量指向本次启动的实际配置文件和实时状态 JSON。服务就绪后留存一次快照，随后重放原故障负载，覆盖此前出错的时间窗口和多轮填充替换。压测期间定期留存状态，结束后再次执行相同检查。

```bash
python -m kvcompass_ascend.readiness --mode active \
  --config "$KVCOMPASS_INPROCESS_CONFIG" --status "$KVCOMPASS_INPROCESS_STATUS" --timeout 120
```

4. 单独安排一次无流量恢复。若启动时设置了 `KVCOMPASS_RECOVERY_REQUEST_FILE`，在请求结清后向该路径写入新的非空 nonce。核对 `metadata_recovery_requests` 增加一次、所有 rank 的 `recovery_generation` 增长、各自引擎 epoch 保持不变，且无新派发即可恢复就绪。手工恢复期间允许短暂的 recovering 状态。恢复后重放已知前缀，核对实际命中和输出一致性。

## 判据

- 稳态下 `readiness.checks.engine_views_verified` 和 `effective_active` 为真，`discovery.ranks[*].fresh` 全为真。检查 journal 中的实际派发和回退原因，单看进程健康检查无法确认主动选路。
- 同一进程内比较 `discovery.counters` 的增量。`snapshot_missing_ancestors`、`snapshot_ancestor_backoff`、`engine_state_error` 应无新增，未出现的计数按零处理。若仍报错，保留 rank、epoch、revision、group、media、parent_tag 及前后状态。
- 逐 rank 检查 `engine_progress[*].registry.ancestor_recovery`。`pending` 和 `pending_token_ids` 为当前暂存量，`deferred`、`promoted` 和 `capacity_drops` 分别累计暂存、补齐发布和超预算丢弃。撤销或过期的条目不会发布，因此不能用累计暂存减累计发布推算当前暂存量。
- 暂存非零时，其余有效链仍应可用。若 `capacity_drops` 持续增长，核对描述数和 token 预算，记录潜在漏报。若全程 `deferred=0`，只能说明本次现场未观察到该乱序路径，应结合定向回归结果判断。
