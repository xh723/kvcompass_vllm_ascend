# 0.5.0：R2 已验收，进入 R3 exact active

> 后续状态：用户报告 R3 23/23、16 dispatch/finish、真实 cached=7680、busy holder 让位和计数结清通过。0.6.0 已交付同路径 native、观测断流和收益工具，下一步执行 [docs/11](11_native_faults_and_benefit_runbook.md)。下文保留 0.5.0 的历史验收步骤与当时边界。

## 1. 验收结论与范围

用户报告 0.4.0 / `01dd45b` 的 R2 全部 18 项检查通过：16 dispatch / 16 finish、实际 engine 与原生登记一致、真实 cached=7680、显式 rank / salt、stream / abort、所有 tracking / inflight 归零。汇总存入 `evidence/server_feedback_v040_2026-11-20.json`，服务器原始 JSON/日志未复制到开发机。R2 结束，无需重跑 R1 或重建 `.build/native_v031`。

本版实现 **R3：2411 API 内 exact active、阶段化预留和回原生开关**。Windows CPU 完整回归 129 项通过；真实 NPU 上的 R3 仍待下面步骤验收。部署组合继续使用 CANN 9.2.1、vllm-ascend 0.30.0、torch 2.10.0+cpu / torch_npu 2.10.0.post7、DP4×TP2、单 API。2410 保持停止。

R2 的 shadow_us P50=1557µs、P95/P99=1588µs 仅是资格检查、lookup、评分的样本统计。异步事件目录构建不在这一计时范围内；现有汇总不足以将该耗时归因为首次全量目录构建。它也不能证明端到端性能收益。

## 2. R3 的行为与边界

1. 默认仍为 `off`。active 只接受受支持的无 salt 文本生成请求。显式 rank、pooling、LoRA、MM、embeds、会话/可恢复与 sampling extra_args 保留原生分支。
2. 四 rank 事件、完整负载 metrics、索引和原生引擎状态均可用时才使用 KVCompass 建议。临时设置 `request.data_parallel_rank`，调用已审计的原 selector **一次**，在 finally 中恢复原字段，再由原生完成发送和流式处理。显式 rank 永不覆盖；原生异常原样传播，不重复派发。
3. 保留 R2 的三方法 AST guard。拓扑不匹配、observer 异常、tracking 溢出等停止使用 active；metrics/事件过期、预算越界、索引不健康、引擎健康状态异常等逐请求回原生。事件重放/同步恢复且没有 sticky observer error 后可自动恢复；sticky error 需要排查后重启。`engine_dead` 回原生不等于引擎恢复可用，原生错误仍可返回客户端。
4. 预留绑定**实际派发 rank**。对受支持的文本，包括显式 rank 和原生 fallback，先保留 `beta[rank] × 未复用长度 + decode 占位`；没有安全 lookup 时按冷请求估算。首个真实 `new_token_ids` 到达后删除 prefill 部分，仅保留 `max(1ms, running_ms_per_request)` 的 decode 占位。空输出帧不触发阶段迁移。完成、abort、发送异常/取消幂等释放自己的预留；abort 的 tracking 等原生完成确认后结清。
5. 队列代价取 `max(阶段预留合计, 原生 inflight × decode 占位, metrics 负载估计)`，降低重复计费，也覆盖 unsupported 流量。插件不写原生 reqs_in_flight / engine_inflight；它们仍只由原方法维护。成功完成且有真实 cached 反馈才更新 belief；abort/error 不当作缓存未命中。
6. `KVCOMPASS_SELECTION_BUDGET_MS=10`、`KVCOMPASS_MAX_PROMPT_TOKENS=262144`、`KVCOMPASS_MAX_QUERY_CUTS=64` 控制选路。token/cut 数越界不做 lookup；计时超预算则放弃结果。Python 同步 lookup **不能在预算到达时被抢占**，这不是硬实时截止。journal 的 `shadow_us` 保留兼容字段，R3 报告中称 selection_us；不包含日志排队、API 渲染和整个服务税。
7. decode 占位、queue/running 系数仍是近似。chunked prefill、preemption 后重算、共享前缀的重复预留和 decode 带宽竞争尚无精确模型；本轮先验收生命周期与功能，R4 再校准和测量。没有开启 CPU tier、迁移或 in-process native。

## 3. 更新与启动

在目标 Linux 容器项目根目录、业务暂停的实验窗口执行。更新 Python 包后必须**按现有 supervisor 停止旧 2411 并重新启动**才能加载新 hooks；本脚本不会停止服务。若当前启动命令含额外已验证参数，保留它们并加入等价环境设置。

```bash
git pull --ff-only origin main
python -m pip install --no-deps -e .
python -m pytest -q
mkdir -p logs results

# 复用已验收 exact 配置和校准 beta；不更改 namespace/group/cuts。
python scripts/prepare_experiment.py \
  --config configs/dp4_tp2_shadow_v040.json --policy kvcompass \
  --index-backend exact --output configs/dp4_tp2_active_v050.json

export KVCOMPASS_INPROCESS_CONFIG="$(realpath configs/dp4_tp2_active_v050.json)"
export KVCOMPASS_INPROCESS_LOG="$(pwd)/logs/inprocess_active.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$(pwd)/logs/inprocess_active.status.json"
export KVCOMPASS_ACTIVE_DISABLE_FILE="$(pwd)/logs/active.disable"
export KVCOMPASS_SELECTION_BUDGET_MS=10

# 只检查；已有 marker 代表人工关闭，不要未经核对删除。
test ! -e "$KVCOMPASS_ACTIVE_DISABLE_FILE"

# 旧后端已由现有 supervisor 停止之后，执行：
setsid nohup bash scripts/serve_active.sh \
  > logs/dp4_tp2_active_v050.log 2>&1 < /dev/null &
echo $! > logs/dp4_tp2_active_v050.pid
```

包装脚本设置 mode=active；已有 VLLM_PLUGINS allowlist 时仅追加本插件，保留 Ascend 项。等待 API ready、四 rank layout、图捕获正常。API-local runtime 在首次 selector 调用时才创建；首次请求前没有新 status 文件不算故障。下面 smoke 会先定向 warmup 再等待本进程的新 status。

## 4. R3 自动功能验收

先停止其他业务/压测流量。脚本发少量真实长 prefill，默认 4 个互不共享前缀的 32769-token 请求定向到 rank 2，用来观察其繁忙窗口；这不是性能主测。最长参数不能越过模型上下文与输出预算。

```bash
python scripts/smoke_active.py --url http://127.0.0.1:2411 \
  --workers 4 --warm-rank 2 --tokens 8193 --minimum-hit 640 \
  --busy-tokens 32769 --busy-requests 4 \
  --journal logs/inprocess_active.jsonl \
  --status logs/inprocess_active.status.json \
  --disable-file logs/active.disable \
  --output results/inprocess_active_smoke_v050.json

cp logs/inprocess_active.status.json results/inprocess_active_status_v050.json
```

期待 `passed=true` 且 **23/23 checks=true**：

- 默认 DP4 / busy=4 共 **16 个 HTTP 请求、16 个唯一 dispatch、16 个 finish**。通过 completion 的 request_id 与 journal 关联，检查实际 engine、override、建议 rank 和请求字段恢复一致。
- idle 请求命中 warm holder=2；客户端 usage 与 EngineCore prefill_stats 均有真实 cached≥640；同 rank、temperature=0 的 warm/idle 输出相同。
- 真实繁忙期间 holder 仍有 cache 证据，但 `busy_probe` 选中其他 rank；报告保存当时 phase_reservations 快照和 busy_probe 的完整评分。
- 首 token 将非零 prefill 预留降为 decode 占位；显式 rank 0–3、salt、完整流式与真实断连 abort 正确；最后自己的预留、tracking、原生 inflight 全归零，created=released。
- 脚本独占创建人工关闭 marker，等待后台观察后发请求，确认 fallback_reason=manual_disable、routing_mode=native；清除自己创建的 marker 后确认 active 恢复。它不会覆盖已有 marker，也不会删除被运维改写的 marker。
- exact、四 rank fresh、metrics fresh，无 observer / rank mismatch / tracking expiry / 溢出 / 日志丢失 / send_failed 或引擎错误。

若 `busy prefill window missed` 或 busy-holder check 失败，保留失败 JSON 和对应 journal。确认没有其他流量、beta 和 4096 分块仍与验收一致，再用 `--busy-tokens 65537 --busy-requests 4` 单独重试；不要伪造 reservations 或把 check 手工改成 true。取消 check 失败时同样先查真实生成/断连是否及时。

选路预算过紧会有 `fallback_time_budget`，保留统计，不能通过无边界调大预算掩盖长尾。先返回长请求的长度、query cut 数和 selection_us；后续依据分项测量优化身份计算/lookup。10ms 是功能验收初值，不是生产延迟承诺。

## 5. 故障边界、回退与反馈

本地 CPU 回归已验证：事件/metrics 过期、索引不健康/抛错、健康状态异常、token/cut/time 预算、手动开关、原 selector 抛错、发送错误/取消、abort 和重复完成。原有真实 ZMQ 断线/重放回归继续通过。**本 smoke 实机注入的故障只有客户端断连和手动 active 关闭；尚未在服务器隔离 PUB/metrics。** 后续故障窗口应补真实断流与恢复，不将 CPU fixtures 当作设备验收。

运行中暂停 active 无需重启，后台约 1 秒轮询 marker，请以 status 确认生效；不会取消已派发请求：

```bash
touch logs/active.disable
# 等 status.active_disabled_by_file=true；后续受支持请求也走原生。
```

排查完成后由运维删除该 marker 可恢复；sticky observer error 不受删除影响。若要完全卸载 hooks、订阅和观测开销，设置 `KVCOMPASS_INPROCESS_MODE=off`，用已验证的 `serve_backend.sh` 重启；不要使用会强制 mode=active 的包装。`serve_shadow.sh` 也可用于回到已验收的 R2 模式。

请反馈两份产物：`results/inprocess_active_smoke_v050.json` 和 `results/inprocess_active_status_v050.json` 的 checks、counters、selection_us、idle/busy_probe decision、phase_reservations、audit。若失败，再补 backend 错误末段与相关 request ID 的 dispatch/reserve/phase/abort/release/finish 日志。无需提供令牌、原始 prompt 或重新编译 native。

R3 通过后，先补受控事件/负载断流验收，并接入同一生命周期下的 native A4，再进入 R4 的 A0 原始、A1 仅观测、A2 shadow、A3 exact active、A4 native active 公平对照。每臂恢复可核验缓存初态，多 seed/负载测 TTFT/E2E/ITL、goodput、真实重用、请求误判和总 RSS；200 请求旧表的残留缓存污染不能作为收益结论。
