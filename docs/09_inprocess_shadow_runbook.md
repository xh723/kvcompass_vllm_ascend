# 0.4.0：R1 验收完成，进入 R2 单 API shadow

> 后续状态：用户报告 R2 18/18 检查、16 dispatch/finish、真实 cached=7680、abort 和全部计数归零通过。当前版本 0.5.0 已交付 R3，下一步执行 [active 手册](10_inprocess_active_runbook.md)。以下保留 0.4.0 历史验收步骤与当时边界。

## 1. 当前决定

0.3.1 的 ARM native 修复、随机 CP/DP oracle、真实事件回放和真实 cached=7680 已由服务器反馈通过，R1 结束；无需重复编译。结果保存为 `evidence/server_feedback_v031_2026-11-19.json`。未注册 key 的 556/10000=5.56% 误报原样保留，这是本次 keyless DP 的结构测量，不等于真实请求误路由率。之后 A3/A4 再比较请求误判、实际重算和总 RSS，不能仅用 DP snapshot bytes 宣称整个服务内存压缩比例。

**下一步先验收 R2，不继续调 lambda/beta，也不直接开启 active。** 0.4.0 新交付 vLLM general plugin：在既有 API 中读取 EngineCoreRequest，旁路计算建议；实际仍走未改写的原 selector。先用 exact，是为了把生命周期问题与 keyless 误报分开，不需要卸载或重建已有 native binary。

本地已执行固定 v0.30.0 selector、completion、abort 函数体的 CPU 对照，验证状态/选择不变，并测试异常、取消、unsupported 和无预留。完整 NPU 引擎、真实 HTTP 断连和插件加载仍需服务器验收。安装本项目不默认启用插件；`KVCOMPASS_INPROCESS_MODE` 默认 `off`。本版只有 off/shadow，active 尚未交付。

## 2. 接入契约和可观察行为

- 插件 entry point 是 `kvcompass_inprocess`，由 `vllm.general_plugins` 加载。off 时不导入 vLLM、不安装 hooks。若设置了 `VLLM_PLUGINS` allowlist，必须保留 Ascend 的原有项并加入本插件；不要以本插件名称覆盖整个 allowlist。
- 启用时核对 installed selector、completion、abort 的 AST SHA256；忽略注释/空白差异，但方法逻辑不同则保留原生并记录 compatibility error，不猜测适配。selector 的固定完整源码 SHA256 是 `f9f091f3c1ab38c4de60ff58e216379bd6587570ac9bc3862c74ff9134f06255`，与此前服务器前缀吻合。
- 仅支持当前单 API、固定 rank 0..3 的 DP4×TP2 配置。shadow 直接使用已渲染的 `prompt_token_ids`，不调用 `/tokenize`，不在派发路径发 HTTP；事件消费和定期 `/metrics` 抓取在后台运行。后者和每秒状态/日志写盘仍有观测开销，需要 A1/A2 测量，不能宣称零开销。
- 原 selector 恰好调用一次，不写 request.data_parallel_rank，不重复登记原生 reqs_in_flight/engine_inflight。显式 rank、pooling、LoRA、MM、salt、embeds、会话/可恢复请求与 sampling extra_args 保留原生；跳过 affinity 并记录原因。MM/LoRA 的完整模型功能不由当前文本服务器 smoke 代验收。
- 原生 output handler 先处理 finished_requests，shadow 再读 EngineCoreOutputs.engine_index、new_token_ids 和可用的 prefill_stats。缺失 cached 记录 null，不写成 0。建议 rank 可以与实际派发不同；实际 engine 必须与原生选择一致。
- shadow 不调用 reserve。单独的 pending tracking 只存请求 ID、长度、cost 结果，不保留 prompt 数组。完成事件幂等清理；abort 继续交给原生按真实 engine 投递，由原生完成确认结清其 inflight。发送异常/取消只清理自己的 tracking，不修改引擎记账。
- 跟踪和日志队列有上限，过期/溢出/日志丢失/observer 错误均有计数；这些会使 R2 验收失败，不以“仍能生成”掩盖。原生异常照常传播，不因 observer 失败重复派发。
- 文件型状态和 journal 不增加新的 HTTP 管理路由。仅首次真实 EngineCore 请求才启动该 API client 的 observer，因此纯 `/health` 成功不代表插件已运行。

## 3. 服务器准备与启动

本轮需要一次后端重启来加载新插件。先安排实验窗口、排空当前请求，并按原 supervisor 管理 2410/2411。R2 流量全部直连 2411；暂停 2410 的业务/压测流量，避免混入其他请求。不要由脚本自动 kill 现有服务。

```bash
git pull --ff-only origin main
python -m pip install --no-deps -e .
python -m pytest -q
mkdir -p logs results

# 校准值不变；只将 R2 的目录后端选择为 exact。
python scripts/prepare_experiment.py \
  --config configs/dp4_tp2_calibrated_v2.json --policy kvcompass \
  --index-backend exact --output configs/dp4_tp2_shadow_v040.json

# 确认 editable install 注册了插件；只读，不启动模型。
python -c 'from importlib.metadata import entry_points; print([(e.name,e.value) for e in entry_points(group="vllm.general_plugins") if e.name=="kvcompass_inprocess"])'

export KVCOMPASS_INPROCESS_CONFIG="$(realpath configs/dp4_tp2_shadow_v040.json)"
export KVCOMPASS_INPROCESS_LOG="$(pwd)/logs/inprocess_shadow.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$(pwd)/logs/inprocess_shadow.status.json"
```

若使用本仓库已验收的 `serve_backend.sh` 参数，可由以下包装启动。它保留该脚本的模型、DP4×TP2、graph、AsyncScheduler、事件与 usage 配置；如实际启动命令有额外差异，应在实际已验证命令中只加入相同环境和插件 allowlist，而不是覆盖差异。

```bash
# 在已按 supervisor 停止旧后端之后执行；包装本身不管理停止/重启。
setsid nohup bash scripts/serve_shadow.sh \
  > logs/dp4_tp2_shadow_v040.log 2>&1 < /dev/null &
echo $! > logs/dp4_tp2_shadow_v040.pid
```

`serve_shadow.sh` 设置 mode=shadow，若已有 VLLM_PLUGINS 则只追加本插件，未设置时沿用 vLLM 自动发现。继续等待模型加载、编译、图捕获完成和 API ready。CPU/NPU 子进程可发现 general plugin，但不会在无 DPLB client 的 worker 中启动订阅器或写这份状态。

若使用自己的启动命令，需要额外 `export KVCOMPASS_INPROCESS_MODE=shadow`；其余部署参数维持实机已通过值。不要开启 active，也不要同时运行多个 API 进程写同一份状态文件。

## 4. R2 自动验收

启动就绪后，在业务流量暂停的窗口运行：

```bash
python scripts/smoke_inprocess.py --url http://127.0.0.1:2411 \
  --workers 4 --warm-rank 2 --tokens 8193 --minimum-hit 640 \
  --journal logs/inprocess_shadow.jsonl \
  --status logs/inprocess_shadow.status.json \
  --output results/inprocess_shadow_smoke_v040.json

cp logs/inprocess_shadow.status.json results/inprocess_shadow_status_v040.json
```

脚本只在准备测试输入时调用一次 `/tokenize`；这是测试客户端操作，不是插件热路径。随后执行一个 rank2 warm、8 个原生自由选路、四 rank 显式投递、salt bypass、完整 streaming 和首段生成文本后断开 streaming。DP4 共 16 次生成请求；比较的日志只取本轮开始后、当前 API pid 的记录。空闲窗口有额外请求、内部重试、n>1 或其他 fanout 时会使一请求一派发检查失败，应先查明，不能下调计数。

要求 `passed=true` 且全部 checks=true：

1. exact 目录的四 rank fresh、metrics fresh，有真实长 prefix 参与 KVCompass 建议；不能只看到 plugin entry point 就判成功。
2. 共 16 个唯一 dispatch，每个有 finish；显式 rank 0..3 与实际一致，salt 跳过 affinity。
3. engine_index 与原生 dispatch_rank 一致。recommended_rank 可以不同，`recommendation_differs_from_dispatch` 仅作统计，不要求为 0。
4. 存在来自 EngineCore prefill_stats 的真实 cached 值，不能以预测值代替；同时保留客户端 usage 供对照。
5. 至少一个真实 abort 被观察且完成确认到达；pending_tracking、原生 pending/inflight 与 shadow_reservations 全部归零。
6. observer_errors、actual_rank_mismatch、tracking_expired、tracking_overflow_or_duplicate、journal_dropped、send_failed 全为 0。

保留 shadow_us 的 P50/P95/P99，但它只覆盖资格检查/lookup/评分，不包含渲染、队列写日志或整个 API 的额外成本。R2 以行为正确为退出条件；本轮少量请求不能当作性能主结果。

若断开请求在取消前已自然完成，abort check 会失败。先确认真实生成和断连时机，保留日志再调整测试输出预算；不能把这项手工标成通过。若 installed 方法 guard 不匹配，反馈 backend 的 compatibility error 和 `scripts/inspect_internal_lb.py` 产物，原生服务仍可继续，不能绕过 verify。

## 5. 需要反馈什么，以及之后做什么

优先反馈 `inprocess_shadow_smoke_v040.json` 的 checks、计数与 shadow_us，及 `inprocess_shadow_status_v040.json` 的 audit、counters、pending 和 discovery 摘要。若失败，补 backend 错误末段、相关 dispatch/abort/finish 日志；无需重做 R1 构建。

R2 通过后才开发/启用 R3：支持文本请求的 active 选择、显式 rank 原语义、阶段化预留、输出反馈、超预算与事件失联回原生。届时会临时设置 rank 并调用原 selector 一次再恢复；0.4.0 shadow 不做这一操作。

R3 功能通过后进行 R4 的 A0/A1/A2/A3/A4 公平对照。queue/running 占位系数、长 prefill 模型、native 的实际请求误判和原生日志开销届时分别标定。当前 200 请求探索表仍有缓存污染，不能据此继续调参或宣布超越原生。

需要回退时在 supervisor 中恢复已验证的启动命令，设置 `KVCOMPASS_INPROCESS_MODE=off` 并重启后端，再按原方式启动 2410 native 路由。无需卸载包或删除 `.build/native_v031`。
