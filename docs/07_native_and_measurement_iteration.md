# 0.3.0：原生 Ludo、代理计时与可归因的对照

后续服务器已确认原生编译通过，但首次 insert 因 unsigned-char 缺陷 SIGSEGV。当前请先执行 [0.3.1 修复与新计划](08_native_portability_and_inprocess_plan.md)，不要复用旧二进制进入后续验收。

## 1. 本轮确认的进展与结论边界

用户反馈 0.2.0 在 CANN 9.2.1 / 910B4 DP4×TP2 上 56 项测试通过；真实 trace 中四 rank 均 prefixes=4、共同端点为 3840/7680，fixed 对照均为 0。固定切点盲区已获得真实回放支持。实时 probe 命中 rank 2，backend usage 报告 7680 cached tokens，M2/M3 主功能闭环通过。

校准使用的 beta 为 `[0.0706643,0.0701854,0.0695984,0.0690762]` ms/token。用户进一步确认各轮使用 calibrated_v2，queue=10ms/request、running=1ms/request 仍为占位。反馈与配置分别保存于 `evidence/server_feedback_v2_2026-11-19.json`、`evidence/server_config_v2_reported.json`；原始日志仍在服务器，开发端没有代跑 NPU 测试。

200 请求、2/s 结果中，KVCompass 的 TTFT P95/P99 为 309/420ms，round_robin 为 477/523ms，least_load 为 331/517ms；prefix_only 的 184/200 请求集中到一个 rank。这支持继续研究联合评分。以下限制需要保留：

- 各轮依次为 KVCompass→RR→least_load→prefix_only→internal，缓存未清空。重复 warmup 不能撤销前轮新增副本，最后 internal 的全命中不能作为其前缀感知的证据，也不能把这些百分比作为严格公平的主结论。
- 本仓库固定的 `DPLBAsyncMPClient.get_core_engine_for_request()` 使用 waiting/running、inflight、KV usage 与轮转，没有读取 prompt prefix。实际服务器是否不同，应由安装源码判断；新增只读脚本导出实际方法。
- `make_workload.py` 生成 token-ID 请求，已有代理对其跳过 `/tokenize`。224−157ms 是两个分布的 P50 差，不是已测得的分词或纯代理开销。
- prefix_only 同时去掉 queue 和容量价格，不能单独归因于 λ。belief 全为 1 的快照也没有证明 belief 的收益。新增独立消融并报告实际激活情况。
- 完成率约 1.87–1.88/s、零失败，不能推出容量提升；200 样本的 P99 主要由约两个尾部请求决定，需要多个独立重复和负载 sweep。

## 2. 本轮实现

| 内容 | 行为 |
| --- | --- |
| 同代理 internal | 经 2410 的相同 HTTP/SSE 转发，不 tokenize、不 lookup、不发送 rank header、不预留本地队列；由 2411 原 LB 选择实例 |
| 独立消融 | `kvcompass_no_price` 只令 λ=0；`kvcompass_no_belief` 只令有效 belief=1；其余队列/缓存评分和预留路径保留 |
| 阶段计时 | 日志含 parse、tokenize、decision、pre_dispatch、upstream_headers、upstream_first_token；响应头与 bench 保存前三个关键时间及 request ID |
| 配置与输入溯源 | status/请求日志保存配置指纹；bench 保存 trace SHA、输入表示、实际 policy/index/cost model 及前后 status，支持期望策略校验 |
| 原生源码 | 随库携带 18 个原样上游文件，包括最小 include 闭包、Python CP/DP adapter 和 MIT license；独立 manifest 校验，不需再克隆作者仓库 |
| Linux 构建 | aarch64 不添加 AVX/AES x86 参数；输出编译环境、源哈希、二进制哈希和失败原因到 JSON |
| 原生验收 | 独立子进程检查 live-key oracle、随机 slot 更新、自动/强制 rebuild、清空重建、nonmember false hit、Python adapter 查询/更新分位数和进程峰值 RSS |
| 原生在线观测 | status 含 CP/DP stats、delta 数、同步 rebuild 次数与总/最大暂停、DP 序列化字节和 Python shadow 估算；应用失败即禁用所有亲和查询，要求修复后重启 |
| 初态工具 | fresh cohort 生成器和真实冷 usage 校验的定向 warmup，减少前轮内容复用；它们不宣称清空 HBM 或严格等同初态 |

`index_backend=exact` 仍是默认。原生读取使用作者的 keyless DP，不用 exact membership guard 隐藏 false hit。控制面仍保存完整证据与 Python shadow，不能把 DP 字节当整个进程内存。native 不保证快于 Python dict，更不保证消除 HTTP 延迟，必须测量。

## 3. 服务器先做：升级与只读审计

在现有 Python 容器、仓库根目录执行。2411 可继续运行；新版代码在新启动的 CPU router 中生效，已有模型进程维持它已加载的代码。

```bash
git pull --ff-only origin main
python -m pip install --no-deps -e .
python -m pytest -q
mkdir -p logs results
python scripts/inspect_internal_lb.py --upstream http://127.0.0.1:2411 \
  --output results/internal_lb_source_v3.json
```

该脚本只读方法源码和 OpenAPI，不重置缓存。引擎接口确实有 `reset_prefix_cache(reset_running_requests=False, reset_connector=False)`，但当前采集的源码未含 HTTP handler 注册，安装环境也未核对；不据此声称必须重启七分钟，或直接猜测可用的 HTTP 重置命令。返回报告中的 `cache_reset_routes` 后可以按实际 handler 补充不重载模型的实验 reset 流程。即使存在该接口，也需在专用空闲实验窗口核对四 rank 的清空事件与冷 usage。

## 4. M5：构建和独立验证 native

需要现有 Python 的开发头文件、C++17 编译器、OpenSSL 开发头文件/库，以及 pybind11。先只安装这个 CPU 编译依赖，不替换 torch/torch_npu/CANN。

```bash
python -m pip install 'pybind11>=2.12'
python scripts/build_ludo.py --report results/native_build_v3.json \
  > logs/native_build_v3.log 2>&1

python scripts/prepare_experiment.py \
  --config configs/dp4_tp2_calibrated_v2.json \
  --policy kvcompass --index-backend native \
  --output configs/dp4_tp2_native_v3.json

python scripts/validate_native.py --config configs/dp4_tp2_native_v3.json \
  --output results/native_validation_v3.json

python scripts/replay_events.py --config configs/dp4_tp2_native_v3.json \
  --events results/events_smoke.jsonl --require-prefixes \
  --output results/native_replay_v3.json
```

每步成功后再继续。build JSON 必须 `passed=true`、machine=aarch64；validator 必须 `passed=true`、`empty_after_rebuild=true`，live-key 不匹配必须为零。nonmember false hit 允许非零，保留其比例，不能删去这些 probe。若编译缺头文件/库，反馈 build JSON 和编译日志中的错误即可。

validator 使用小 capacity=64 压测重建；在线配置仍使用原 calibrated 的 65536。默认 2000 次更新，每 500 步强制 snapshot；不是 NPU 推理 benchmark。其 lookup 分位数包含 Python adapter 和计时器开销；DP bytes 是序列化大小，RSS 包含整个验证进程。

然后按现有管理方式停掉旧 2410 router，启动 native 版本；2411 保持运行：

```bash
setsid nohup kvcompass-ascend --config configs/dp4_tp2_native_v3.json \
  --host 127.0.0.1 --port 2410 --log-file logs/router_native_v3.jsonl \
  > logs/router_native_v3_console.log 2>&1 < /dev/null &
echo $! > logs/router_native_v3.pid

python scripts/smoke_router.py --rank 2 --tokens 8193 \
  --output results/router_smoke_native_v3.json
curl -s http://127.0.0.1:2410/status > results/router_status_native_v3.json
```

status 应为 `index_backend=native-ludo`、`index_stats.healthy=true`，smoke 仍要求真实 cached usage。若出现错误或 false claims，不降低 smoke 门槛：返回诊断，先切回 exact。

## 5. 计时、同代理基线与独立消融

可先只做 exact + KVCompass / 同代理 internal / 直连 internal，查明链路开销；随后添加 native 和两个消融。每次换配置仅按现有管理方式重启 CPU router。不要在 2410 同时启动多个进程。

例如生成同代理 internal 配置：

```bash
python scripts/prepare_experiment.py \
  --config configs/dp4_tp2_calibrated_v2.json \
  --policy internal --index-backend exact \
  --output configs/dp4_tp2_internal_proxy_v3.json
```

用该配置启动 2410，日志使用独立路径。压测命令例：

```bash
python scripts/benchmark.py --url http://127.0.0.1:2410 \
  --workload results/hot_prefix_200.jsonl --rate 2 --seed 20261119 \
  --label internal_proxy_v3 --expect-policy internal --expect-index exact-reference \
  --output results/bench_internal_proxy_v3.jsonl

python scripts/analyze_router_log.py --log logs/router_internal_proxy_v3.jsonl \
  --output results/profile_internal_proxy_v3.json
```

KVCompass exact/native 分别使用 `--expect-policy kvcompass` 和实际 index 名；直连 2411 不加 `--expect-policy/--expect-index`，label 用 internal_direct。解析器会保留旧版日志未知计时，而不会编造为零。

**计时解释**：`pre_dispatch_ms` 包含服务收到请求后到上游发送前的解析/校验/lookup/评分/构造；`upstream_headers_ms`、`upstream_first_token_ms` 包含上游 API、后端调度/执行及这一段网络，不能称为纯引擎时间。客户端 TTFT 还包含进程入口/HTTP/转发等。各项单请求时间可分解，不能简单减两个策略的 P50 当作纯代理耗时。

benchmark summary schema=2 新增 `arrival_e2e_p99_ms`；`e2e_p99_ms` 从实际发送算起，旧版该字段从计划到达算起。比较旧数据时采用同定义字段。`proxy_timing_p50_ms.tokenize` 对 token-ID 请求应接近零。

独立消融配置只把 `--policy` 改为 `kvcompass_no_price` 或 `kvcompass_no_belief`，其余 calibrated 参数相同。日志中的 `capacity_price_nonzero_requests` / `effective_belief_below_one_slots` 先确认变量有变化；λ 一直为零或 belief 一直为一时，没有条件证明相应机制收益。RR/least_load 保留 0.2.0 的 token 获取、lookup 和在途代价估计路径；直接跳过其 lookup 还会改变预留代价，不能当作无行为变化的优化。

## 6. 初态与统计控制

严格比较仍需相同 trace、可核验的缓存 reset/统一 warmup、多个 seed、交换策略顺序。若暂不安排 reset，可用新 cohort 进行探索性实验，每个策略/重复用唯一 tag：

```bash
python scripts/make_workload.py --requests 200 --families 32 \
  --prefix-tokens 4096 --output-tokens 64 --seed 20261119 \
  --cohort v3_exact_seed1_run1 --output results/trace_v3_exact_seed1_run1.jsonl

python scripts/warm_workload.py --config configs/dp4_tp2_calibrated_v2.json \
  --workload results/trace_v3_exact_seed1_run1.jsonl --prefix-tokens 4096 \
  --require-cold --output results/warmup_v3_exact_seed1_run1.json
```

warmup 按 trace 中 family 的首次出现顺序去重、`family_order % 4` 分配，记录每个 family 真实 cached_tokens。`--require-cold` 不为零则失败，不继续使用该 cohort。新 tag 在首个 block 内改变内容；保持 RNG seed、长度与 family 采样结构，输出 `.meta.json` 记录 trace SHA。它减少逻辑内容污染，但不同 tag 不再是字节相同 trace，也不会清空已有 HBM 占用/驱逐历史，结果仍需注明这一限制。

先小规模检查，再在专用窗口考虑每组 ≥1000 请求、≥3 个独立 seed，2/4/8 req/s 到达率；记录实际排队、失败与完成吞吐。所有组保持 TTL 和队列系数一致，检查前后 status 中 `metadata_ttl_clear` 等计数。长压测跨越 120s 元数据 TTL 时，清空与重新学习也属于被测行为，不能只对 KVCompass 延长 TTL 来优化成绩。

## 7. 下一轮只需反馈的摘要

1. `internal_lb_source_v3.json`：实际 LB 方法与可用 reset route。
2. `native_build_v3.json`、`native_validation_v3.json`：失败时附对应日志末段；无需先跑完全部策略。
3. 成功后 `native_replay_v3.json`、`router_smoke_native_v3.json`、`router_status_native_v3.json`。
4. 链路对照的 bench summary 与 `profile_*_v3.json`；文件仍留服务器时，可只粘贴其中计时分位数、λ 非零数、belief 变化数、重建暂停/false-hit/RSS 和策略配置指纹。

M5 与开销定位之后，再按独立计划验证 CPU KV offload 的 hybrid group、TP2 copy 完成与 gamma；本轮不将 DRAM 驻留或 tensor 迁移标为已实现。
