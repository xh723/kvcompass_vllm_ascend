# 910B4 单机八卡操作手册

命令在目标 Linux 服务器执行，先进入 `KVCompass_vllm_ascend`。本地工具未连接该服务器，以下实机步骤没有在当前 Windows 工作空间执行。

2026-11-19 已收到用户的 A→C 实机汇总，CANN 修正为 9.2.1、M1 已通过。已有该服务的机器先按 [0.2.0 增量操作](06_server_feedback_and_next_steps.md) 继续，无需重复启动一套模型。

后续更新：native API、真实观测断流、32K 热冷配对已通过，单 seed 公平 pilot 无净收益。当前按 [0.6.2 目录 lease 修复](13_visibility_lease_and_investment_plan.md) 审计旧 A3，再一次重启验证跨 TTL 保留；不用重复 native 构建。以下保留从零部署说明。

## A. 固定环境、确认原服务

在已经能运行原部署命令的 Python/容器环境安装本项目。它不依赖 pip 安装 torch 或 torch_npu，避免替换已验证的推理栈。

```bash
python -m pip install -e '.[test]'
python scripts/preflight.py --npu --output results/preflight.json
python -m pytest -q
curl -s http://127.0.0.1:2411/v1/models
```

保存原启动日志、容器镜像 digest、`pip freeze`、驱动/固件/CANN 安装信息。preflight 同时记录 upstream 关键接口的源码 SHA256 和 markers。如果版本是同名但有厂内补丁，markers 仅是必要条件，仍需后面的 wire/schema 和 APC 实测。

torch 显示 `2.10.0+cpu` 不表示这里用 CPU 推理；Ascend 通过 torch_npu 接管 NPU 后端。目标机器应以 `torch.npu.is_available()`、NPU 数量和实际服务为准。

当前 Docker 环境已确认 CANN 9.2.1；按该容器记录继续，不再保留旧 9.1.0 部署假设。源码包中的组件版本和发布配置作为参考，不能覆盖 installed runtime 的证据。本轮修复不要求更换 CANN、torch 或 vllm-ascend。

## B. 启动有观测能力的后端

原 2411 服务需要在安排好的重启窗口换为带事件参数的启动命令；不要同时在相同 8 卡上再启动一组模型副本。

```bash
mkdir -p logs results
setsid nohup bash scripts/serve_backend.sh > logs/dp4_tp2_events.log 2>&1 < /dev/null &
echo $! > logs/dp4_tp2_events.pid
```

脚本保持原模型路径、alias、8 卡、DP4/TP2、262144 长度、4096 batch tokens、128 seqs、0.9 memory utilization、async scheduling 和 FULL_DECODE_ONLY capture sizes。新增：

```text
--enable-prefix-caching --mamba-cache-mode align
--enable-prompt-tokens-details
--scheduler-cls kvcompass_ascend.diagnostics.InspectAsyncScheduler
--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq",
  "endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:6557",
  "topic":"kvcompass","buffer_steps":10000}'
```

`InspectAsyncScheduler` 继承当前 upstream `AsyncScheduler`，在 `__init__` 完成后读取 layout、安装 `engine_events.py` 的 BlockPool 事件包装，再打印 `KVCOMPASS_LAYOUT {json}`；不覆盖 schedule/update/model runner。事件包装修正 Mamba align 的 sparse hash/token 区间，并从真实 group cache map 过滤 reuse 的 checkpoint 声明。需要本项目能在所有 mp 子进程中 import。

若实际安装包缺少依赖接口，按 preflight 固定源码调整，不能忽略未知 group 后强制开启 affinity。若额外启用了 Ascend 的 Dyntra LB、ProfilingChunk、BatchJobAware、Recompute 等定制 scheduler，平台配置可能覆盖 `--scheduler-cls`；本轮保持这些附加功能关闭，核对四 rank 诊断日志确实出现。

初次功能定位可前台使用：

```bash
EXECUTION_MODE=eager bash scripts/serve_backend.sh
```

通过后再回到默认 graph。`cudagraph_*` 是 vLLM 配置接口名字，Ascend 侧实际走 ACL Graph；不把它改成未验证的自造参数。不要同时改变 batch size、graph、CPU offload 等多个变量。

## C. 验证四 rank、采集事件

先查看启动日志，确认四个 layout、各 group 类型与实际 block_size。可从日志生成配置：

```bash
python scripts/configure_from_log.py --log logs/dp4_tp2_events.log \
  --output configs/dp4_tp2_affinity.json
```

脚本要求四 rank layout 一致、APC 开启、Mamba=align、`sparse_event_adapter=true`；只接受 full_attention/mamba，按各 group block_size 的 LCM 对齐 cuts。出现 sliding_window/unknown 等类型会明确报错。**生成成功只表示布局可理解，不等于缓存实际能命中。**

0.2.0 可直接读取旧日志中 `(EngineCore_DPn ...)` 前缀来修复错误的 JSON rank=0。新引擎日志使用与 event publisher 相同的 `data_parallel_index`，logger 归属 `vllm.kvcompass_ascend`，无需仅为本包另加 logging 配置。hybrid 默认生成 `cut_mode=observed`，同时覆盖不在固定 cuts 内的真实共同 checkpoint。

在一个终端捕获事件，另一个终端执行 smoke；此时先不要把业务切到 2410。

```bash
python scripts/capture_events.py --config configs/dp4_tp2_affinity.json \
  --seconds 120 --output results/events_smoke.jsonl
```

```bash
python scripts/smoke_backend.py --url http://127.0.0.1:2411 \
  --model qwen3.8 --tokens 8193 --output results/backend_smoke.json
```

脚本默认在 rank 0、1、2、3 各发 cold/repeat 两次，共 8 次请求。检查 `usage.prompt_tokens_details.cached_tokens`，并核对请求 header 的 rank 与实际收到的各 rank 事件。若引擎的检查点粒度大于该长度，增大 smoke token 数至超过对齐后 cut，再做验证。不能通过降低 minimum-hit 到 0 让测试“通过”。

```bash
python scripts/replay_events.py --config configs/dp4_tp2_affinity.json \
  --events results/events_smoke.jsonl --compare-fixed-cuts --require-prefixes \
  --output results/replayed_state.json
```

验收：完整 prefix 在全部 required groups 上都有真实证据；移除 full group 祖先后不能继续认定后代可复用；`unknown_group` 为 0、没有 schema error，后端日志没有 `KVCOMPASS_EVENT_ADAPTER_ERROR`。真实 Qwen3.5 事件若与固定上游 tag 的字段不一致，应以实机 trace 补充适配和回归样本，不通过 HTTP success 补写 holder。

事件捕获文件含 token IDs，作为研究 trace 存在 `results/`；普通 router 日志只记录长度、score、usage 和 rank。

`--require-prefixes` 要求四 rank 都存在发布证据，不能把“nodes>0、schema 正常”当作发现完成。离线输出 `fresh=false, live_heartbeat_verified=false` 是预期行为：回放只验证结构，不证明现在连着引擎。状态含各组有效节点/未解析父链、共同端点和不在配置 cuts 内的端点。完整的实时验证使用 `scripts/smoke_router.py`，见增量操作文档。

## D. 校准后启动 CPU 路由器

在无业务竞争的稳定时段执行：

```bash
python scripts/calibrate_prefill.py --config configs/dp4_tp2_affinity.json \
  --output configs/dp4_tp2_calibrated.json
```

它为每个 rank 用独立 nonce 的冷 prompt 测量 TTFT–长度斜率，要求反馈 cached_tokens=0。拟合结果只初始化 beta；队列、running 系数仍需负载 sweep 校准，不能把默认 10 ms/request、1 ms/request 作为论文的 910B 数据。

```bash
setsid nohup kvcompass-ascend --config configs/dp4_tp2_calibrated.json \
  --host 127.0.0.1 --port 2410 --log-file logs/router.jsonl \
  > logs/router_console.log 2>&1 < /dev/null &
echo $! > logs/router.pid
curl -s http://127.0.0.1:2410/status
```

仅一个 router 进程/一个 uvicorn worker；多进程状态没有共享。远程客户端确需访问时，将 router 的 host 改为已有网络规划中的监听地址。

```bash
curl -N http://127.0.0.1:2410/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8","messages":[{"role":"user","content":"解释前缀缓存"}],"max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
```

`/status` 应显示：index=exact-reference、affinity=true、metrics_fresh=true；各 rank 在重放心跳后 fresh=true，真实负载 running/waiting 数据完整。大于 5 s 没有重放/事件通道心跳时，该 rank 不再贡献 cache affinity。metadata 定期或容量达到上限时会主动清除发现声明再学习，这是防止元数据无限增长的保守策略；统计这些清除对命中的影响。

## E. 切换作者 Native Ludo

0.3.0 在服务器发现 unsigned-char 首次插入崩溃，必须按 [0.3.1 修复手册](08_native_portability_and_inprocess_plan.md) 重建到新目录并通过 first-insert/validator。以下通用命令仅供已完成新版验收的环境参考。

目标 Linux 需要可用 C++17 编译器、Python 开发头文件、OpenSSL 开发库和 pybind11。0.3.0 已随库附带原生最小源码，默认不需要兄弟目录。最新分步验收与反馈见 [原生与计时手册](07_native_and_measurement_iteration.md)。

```bash
python -m pip install -e '.[native]'
python scripts/build_ludo.py --output .build/native
```

复制 calibrated 配置为 `configs/dp4_tp2_native.json`，设置：

```json
{
  "index_backend": "native",
  "original_root": null,
  "native_build_dir": ".build/native"
}
```

这是要合并修改的三个字段，不是完整配置文件；也可用 `prepare_experiment.py` 生成完整配置。original_root=null 使用随库原样 Python wrapper，外部来源仍可显式指定。编译产物来自本目录。Linux aarch64 不添加 x86 的 `-mavx/-maes`。

```bash
python scripts/validate_native.py --config configs/dp4_tp2_native.json
kvcompass-ascend --config configs/dp4_tp2_native.json --port 2410 --log-file logs/router_native.jsonl
```

`native` 缺 binding 会直接失败，不降级字典。验证程序检查所有 live keys 的 CP/DP 一致性并触发小容量 rebuild；对 never-inserted key 则统计 false hits，因为 keyless 表本来允许它。另测 rebuild 暂停和真实请求误路由；通过后才用 native 讨论论文的空间与性能特点。

## F. CPU tier 和迁移的后续开关

默认 `cpu_enabled=false`、`migration_enabled=false`。不启用 `--cpu-offload-gb` 来假装完成 KV 分层；该名字在不同版本通常涉及权重 offload，不能直接当作 prefix KV offload。

本地 Ascend 已提供 `OffloadingConnector` / `CPUOffloadingSpec` NPU 适配，源码位于 `vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/`，`offloading_connector.py` 已含 MambaSpec 布局分支。存在这个分支不等于本机组合已通过验收。迁入当前 Qwen3.5 前，需要确认 full/Mamba group 均可存取、TP2 两 worker 完成一致性、事件在异步 copy 完成后才可见、同 hash 多层/多块粒度对应正确，以及 align/async/ACL Graph 可组合。

建议独立小模型→当前模型 eager→TP2→DP4→graph 的顺序，保留每步 trace。测得 CPU reload gamma 后才开启 `cpu_enabled`。当前代码只消费 CPU residency 事件，不负责分配 host KV 内存和执行 NPU copy。

可选 `migration_enabled=true` 会由当前 streaming 请求路径对持续空闲的非 holder 做 prompt shipping，最多 `migration_max_tokens`，依靠真实事件学习副本。它会占用 HBM 和计算，不能视为论文“副本落 DRAM”已实现。先以关闭状态建立主结果，再独立消融。

## G. 故障定位与回退

| 表现 | 首先核对 |
| --- | --- |
| smoke 没有 cached_tokens | 后端 `--enable-prompt-tokens-details`、APC、Mamba align、检查点长度 |
| header 似乎不生效 | 实际 installed vLLM serving/base 与 core_client、event rank、原网关是否移除 header |
| unknown_group | 四 rank layout 与捕获事件一致性；不能忽略该 group |
| `subscriber_error` | 消息字段、topic、端口、replay socket、block_size/token 数；离线重放定位 |
| metrics_fresh=false | `/metrics` 中 running/waiting 必须有 engine=0..3；禁止以聚合值均分代替 |
| 亲和弱但没有错误 | metadata TTL、缺失祖先、稀疏 checkpoint 不在 cuts、引擎实际缓存驱逐 |
| 亲和命中高但 TTFT 差 | 队列系数失准、热点、native false hit、tokenize CPU 开销 |
| 只在 graph 模式出错 | 回到相同部署参数的 eager，区分 Ascend 图/APC 与 router 问题 |

回退可把客户端 endpoint 切回原 2411；停用本路由器即可，不需恢复模型文件或 attention kernel。恢复原始启动命令时去掉事件、usage、诊断子类和显式 Mamba 参数，使用保存的原部署命令。
