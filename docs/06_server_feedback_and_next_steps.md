# 0.2.0 服务器反馈、修复与下一轮操作

本文保留第一轮诊断背景。随后服务器已确认 observed 回放与实时路由通过；当前状态及操作以 [0.3.0 手册](07_native_and_measurement_iteration.md) 为准。

依据：用户于 2026-11-19 提供的服务器测试汇总。开发端没有连接服务器，也未收到原始 events_smoke.jsonl/preflight.json。已报告的结果记入 `evidence/server_feedback_2026-11-19.json`，与本地回归分开。

## 1. 当前能得出的结论

| 环节 | 判断 |
| --- | --- |
| 环境 | CANN **9.2.1**、aarch64/EulerOS 2.11、Python 3.12.16、8×910B4 可用；不再按 9.1.0 规划 |
| 模型/布局 | qwen3_5_text；32 层；group 0 full attention，group 1/2/3 Mamba，每组 8 层；各组 block_size=640 |
| M1 原服务/APC | 通过：四 rank cold=0、repeat=7680/8193，DP 定向和缓存隔离成立 |
| 事件通道 | 已观察到四组 GPU 事件、64 条 BlockStored、每 rank 36 nodes，没有 schema/subscriber/adapter error |
| M2 发现索引 | **未通过**：每 rank prefixes=0；真实 APC 命中不能证明路由器知道这个 holder |
| M3/M4 | 尚不能据此评价缓存路由效果或性能收益 |

下一关是让真实缓存证据进入发现索引并被实际请求利用，不需要重复验证底层 CANN 安装。

## 2. 已实施的修复

1. 诊断日志使用 `vllm.kvcompass_ascend.*` logger，遵循默认 vLLM 日志配置；不再依赖额外 logging JSON 才能输出 INFO。
2. 引擎 rank 取 `data_parallel_index`，与上游 event publisher 一致。原 `data_parallel_rank` 在 dense DP 的副本内被重置为 0，不适合作全局 DP 身份。新日志同时记录 rank_source、configured_rank、process_name 和 pid。
3. 配置生成器直接识别原始日志的 EngineCore_DPn 前缀，兼容旧 JSON 的 rank 恒为 0。新日志若 canonical index 与进程前缀冲突则报错，不静默改写。
4. hybrid 默认 `cut_mode=observed`：发布所有有完整组证据的共同端点，按实际已发布长度查询；固定 cuts 保留为 `--cut-mode fixed` 对照。删除/驱逐/clear 会撤回长度引用，重复事件不累加。
5. `/status` 和离线回放输出各组驻留/有效/未解析节点、共同 prefix 端点、固定 cuts 之外的共同端点和实际发布长度；不输出 token IDs/hash。
6. 回放新增 fixed 对照与 `--require-prefixes`，任一 rank 没有 prefix 就验收失败。离线 `fresh=false` 是预期：它没有验证实时 heartbeat。
7. 新增 `/debug/lookup` 和 `scripts/smoke_router.py`，检查“backend admission → 实时发现 → 路由到 holder → 实际 cached_tokens”的闭环。lookup 诊断不发起生成，不改变轮转或在途预留。

### prefixes=0 的判断边界

旧 cuts 对齐后是 `[640,1280,2560,4480,8320,16640,33280]`，**不含 7680**。若三个 Mamba 组只保留 7680 这一共同端点，旧模式会得到 0 prefix。这一场景已经用合成协议数据复现并修复；合成用例不代表已读取真实 trace。

离线原脚本没有调用 `expire()`，因此不能仅凭“过了 metadata TTL”解释该次离线 prefixes=0。其他可能包括父链缺失、各 Mamba 组实际端点不同、命名空间被过滤等。下一步用同一原 trace 比较两种模式；不能在没有原始证据时断言根因只有 cuts。

## 3. 服务器现在执行的最小步骤

以下命令在现有 Python/容器环境、仓库根目录执行。**保留当前 2411 后端**；这轮 CPU 侧修复能够消费它现有的事件。日志/rank 输出修复会在下一次安排好的引擎重启后生效，不必为它立即重载模型。

### 步骤 1：拉取和重建配置

```bash
git pull --ff-only origin main
python -m pip install --no-deps -e .
python -m pytest -q

python scripts/configure_from_log.py \
  --log logs/dp4_tp2_events.log \
  --output configs/dp4_tp2_affinity_v2.json
```

该配置应包含 `cut_mode="observed"`、group 0 full、group 1/2/3 checkpoint。它仍保留对齐后的固定 cuts 供对照。旧配置不会自动获得该字段，必须重新生成；不要直接复用旧 calibrated 配置就认为 observed 已开启。

### 步骤 2：用原 trace 验证发现索引

```bash
python scripts/replay_events.py \
  --config configs/dp4_tp2_affinity_v2.json \
  --events results/events_smoke.jsonl \
  --compare-fixed-cuts --require-prefixes \
  --output results/replay_v2.json
```

通过条件：四 rank `prefixes>0`、`published_depths` 有真实共同端点、unknown_groups 为空。fixed comparison 若为 0、observed 非 0，可确认该 trace 的固定切点问题。`fresh=false`/`live_heartbeat_verified=false` 不属于离线失败。

若仍为 0，先返回 `replay_v2.json`，不要继续做性能对照。看 `unresolved_nodes` 定位父链不足，或 `common_endpoint_depths=[]` 定位组间缺少相同内容端点；原始 trace 可能还需要进一步分析。输出没有 prompt/token 内容。

### 步骤 3：实时路由功能验收

如果 2410 已有 router，先使用现有进程管理方式停掉该 router；不要重启 2411，也不要在 2410 同时拉起两个服务。启动：

```bash
mkdir -p logs results
setsid nohup kvcompass-ascend \
  --config configs/dp4_tp2_affinity_v2.json \
  --host 127.0.0.1 --port 2410 --log-file logs/router_v2.jsonl \
  > logs/router_v2_console.log 2>&1 < /dev/null &
echo $! > logs/router_v2.pid

python scripts/smoke_router.py --rank 2 --tokens 8193 \
  --output results/router_smoke_v2.json
curl -s http://127.0.0.1:2410/status > results/router_status_v2.json
```

在空闲池运行 probe。它生成独立 nonce，直接在 rank 2 做一次 cold prefill，轮询该 prompt 的实际 lookup 与空闲遥测，再经 2410 发同 prompt：要求投递到该 holder，且 backend usage 报告至少 640 cached tokens。缺事件、过期、指标不全或仅有 proxy 声明而没有真实 usage 都不能通过。当前 beta 等仍是占位，只用于这一功能验收，不产出性能结论。

### 步骤 4：校准，再开始公平对照

步骤 2、3 均通过后，在空闲时段运行：

```bash
python scripts/calibrate_prefill.py \
  --config configs/dp4_tp2_affinity_v2.json \
  --output configs/dp4_tp2_calibrated_v2.json \
  --measurements results/prefill_calibration_v2.json
```

使用原管理方式仅重启 CPU router，改用 calibrated_v2 配置。然后按 `docs/04_experiments_and_research.md` 对比 round_robin、least_load、prefix_only、KVCompass exact，保持同 trace/初态/到达 seed。queue/running 系数还需负载 sweep，不能把 beta 的冷请求拟合等同精确队列模型。

功能闭环与性能对照完成后，再推进 native Ludo aarch64 编译与观测目录开销，最后独立验证 CPU KV offload/迁移；本轮不同时改变这几项。

## 4. 下一轮需要反馈什么

优先提供这四项结果：

- `results/replay_v2.json`：确认真实 trace 是否属于 fixed-cut 盲区。
- `results/router_smoke_v2.json` 和 `results/router_status_v2.json`：确认实时 holder、投递和实际 APC。
- `results/prefill_calibration_v2.json`：功能通过后用于评价 beta/拟合范围。
- 若 probe 失败，再附相应 request ID 附近的 `logs/router_v2.jsonl` 和 console 错误。若回放仍不能解析或共同端点为空，再提供对应实际 affinity 配置与原始 `events_smoke.jsonl`。

前面这些诊断 JSON 不含 token IDs。原始事件 trace 含 token IDs，应按实验数据处理。无需再次收集整套已通过的 A/B 环境信息，除非容器或启动参数改变。

## 5. CANN Runtime 源码的使用范围

新提供的 `runtime-v9.2.1` 实际含 `runtime-9.2.0/`，其 `version.cmake` 声明 npu-runtime 9.2.0。安装版本仍以服务器 `/usr/local/Ascend/cann-9.2.1` 和 preflight 汇总为准。

已核对参考头文件 `include/external/acl/acl_rt.h` 的 `aclrtMemcpyAsync`、`aclrtRecordEvent`、`aclrtQueryEventStatus`、`aclrtSynchronizeEvent`：异步 copy 的提交成功与完成不同。后续 M6 应使用框架/connector 的完成机制和 TP2 一致性后再发布 CPU residency；本轮没有新增 Runtime 调用或宣称 DRAM 分层完成。
