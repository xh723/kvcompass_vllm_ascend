# 0.3.1：修复 unsigned-char 崩溃，并调整后续主线

更新：服务器已反馈本篇 R1 的全部验收通过，native 实际 cached=7680。当前不必重做构建，执行 [0.4.0 R2 shadow 手册](09_inprocess_shadow_runbook.md)。以下保留 0.3.1 的修复和验收过程。

## 1. 本轮服务器反馈

用户报告：aarch64 / GCC 11.4 / Python 3.12.16 下，0.3.0 的 18 文件来源校验和编译通过，耗时 19.6s；旧二进制大小 378064 bytes，SHA256 仅提供前缀 `9bb24206`。但任意第一次插入都会 SIGSEGV，validator worker=-11。gdb 指向 `ControlPlaneLudo::putItem`，slot=255、bucket 无效。

安装环境的 internal LB 已确认不读取请求前缀；当前 OpenAPI 的 cache_reset_routes 为空。上述结果保存在 `evidence/server_feedback_v3_2026-11-19.json`，并非开发端代跑结果。

## 2. 根因与完整修复范围

`char` 是否有符号由实现/编译选项决定。当前 aarch64 编译中 `char(-1)` 成为 255，使 `target_slot<0` 的搜索被跳过，而 `target_slot!=-1` 错误成立，最终越界访问 bucket。不是 capacity=64 或 Python ABI 引起的问题。

源码核对还发现同一依赖链中的其他隐患：

| 位置 | 原代码的风险 | 0.3.1 的准备副本 |
| --- | --- | --- |
| Ludo insert | `char target_slot=-1` | `int` |
| Ludo free-slot search | 两个 `FindFreeSlot()` 返回 char，BFS 的 free_slot 也是 char | 返回值与接收变量均为 `int` |
| Ludo seed mapping | slotWithNewKey/firstUnusedNewSlot 使用 -1 | 均为 `int` |
| Othello status | char status 承载 -1/-2，可能丢失 rebuild/fallback 信号 | `signed char`，保留一字节宽度 |
| Othello bit packing | 四个 left 表达式需要负数，unsigned char 会造成错误跨字访问/移位 | 显式 `int(offset)+int(width)-64`，读取时保持非负截断 |
| Ludo putItem | 非法 bucket/slot 直接下标访问 | 写入前做范围检查并抛异常 |

**修复不依赖全局 `-fsigned-char`。** 默认保留目标平台的 char 模式。`--char-mode signed/unsigned` 用于回归证明这两种模式均不应改变哨兵/位打包语义。

18 个上游文件保持原样及原始哈希。构建先复制到 `<output>/prepared_source/`，再对两份头文件和 binding 应用检查上下文计数的修复。生成的 `repairs.json` 与 build JSON 保留输入/准备后 SHA256。可审阅的逐行差异见 [修复 diff](../evidence/native_portability_revision1.patch)，它由构建准备逻辑生成；无需再手工打补丁。

binding 增加 compile-time signed-type 检查及 `portability_info()`。原生加载器在构造 CP 之前核对 revision=1，拒绝上一轮不含修复标记的旧 `.so`；不会回落到字典冒充 native。构建始终 force rebuild，避免仅改变头文件/flags 后 setuptools 复用旧 object。

构建通过的含义也更严格：编译完成后必须在新进程验证 first insert、增量 CP/DP、更新、resize snapshot、删除。随机 validator 在此之后运行，补充小容量、搬移/rebuild 与非成员误报测量。两者在调用 native 之前写入原子阶段记录，并启用 faulthandler；若再收到信号，将保留最近 checkpoint，而不是一律 stage=starting。

本地 Windows 环境完成 Python 回归、准备源码检查及失败路径验证，没有 Linux 编译器/WSL 运行环境，也没有 NPU。**实际 aarch64 编译和 CP/DP 数值一致性仍以以下服务器结果为准。**

## 3. 服务器最短重测路径

这一轮先保持 2411 和现有 exact router。无需重启模型，也不要在验收前把流量切到 native。使用新的输出目录，与上一轮失败的二进制分开。

```bash
git pull --ff-only origin main
python -m pip install --no-deps -e .
python -m pytest -q
mkdir -p logs results

python scripts/build_ludo.py --output .build/native_v031 \
  --report results/native_build_v031.json \
  > logs/native_build_v031.log 2>&1

python scripts/prepare_experiment.py \
  --config configs/dp4_tp2_calibrated_v2.json \
  --policy kvcompass --index-backend native --native-build-dir .build/native_v031 \
  --output configs/dp4_tp2_native_v031.json

python scripts/validate_native.py --config configs/dp4_tp2_native_v031.json \
  --output results/native_validation_v031.json
```

依次确认：

1. build `passed=true`、`repairs.portability_revision=1`；`first_insert_smoke.passed=true`、stage=complete、worker_exit_code=0。
2. portability 的 slot_index_signed/othello_status_signed 均为 true。aarch64 默认 plain_char_signed=false 是可接受且预期的：修复必须在这一模式下工作。
3. validator `passed=true`、empty_after_rebuild=true；live-key oracle 无不匹配，保存 nonmember false-hit、rebuild pause 和内存值。误报率无需被改成零。

若失败，先返回 build/validation JSON 以及错误日志末段，无需继续启动 native router或压测。build 的 repairs 字段可确认究竟编译了哪份头文件；旧目录里的 `.so` 不会因安装 Python 包而自动更新。

可选的第二个 CPU 编译对照，在上述默认构建通过后执行：

```bash
python scripts/build_ludo.py --char-mode signed --output .build/native_v031_signed \
  --report results/native_build_v031_signed.json \
  > logs/native_build_v031_signed.log 2>&1
python scripts/prepare_experiment.py --config configs/dp4_tp2_calibrated_v2.json \
  --policy kvcompass --index-backend native --native-build-dir .build/native_v031_signed \
  --output configs/dp4_tp2_native_v031_signed.json
python scripts/validate_native.py --config configs/dp4_tp2_native_v031_signed.json \
  --output results/native_validation_v031_signed.json
```

x86 Linux 的后续 CI 则用 `--char-mode unsigned` 主动复现 ARM 这一条件。每次编译后都需要新进程加载，不复用已导入旧扩展的 Python 进程。

两个基础工具通过后，再继续真实事件与请求：

```bash
python scripts/replay_events.py --config configs/dp4_tp2_native_v031.json \
  --events results/events_smoke.jsonl --require-prefixes \
  --output results/native_replay_v031.json
```

然后按现有进程管理方式仅替换 2410 router，使用 native_v031 配置和独立日志，执行：

```bash
python scripts/smoke_router.py --rank 2 --tokens 8193 \
  --output results/router_smoke_native_v031.json
curl -s http://127.0.0.1:2410/status > results/router_status_native_v031.json
```

仍要求真实 cached usage，不能以 native 模块成功导入代替命中验收。此次优先反馈 `native_build_v031.json` 与 `native_validation_v031.json`；通过后补 replay、smoke、status 摘要即可。上轮 internal LB 审计不必重做。

## 4. 对新实施文档的取舍

已完整阅读用户提供的 `KVCompass_vLLM-Ascend_910B4_实施方案.md`。采纳的主线是：**完成 vLLM 请求渲染后，在 API 进程内选择 DP rank，继续使用原 EngineCore 生命周期。** 这比长期把 2410 HTTP 代理当生产主入口更适合当前单 API / 单机拓扑；但需要安排一次后端重启加载新适配，不能把当前进程描述为已经完成内嵌。

| 建议 | 后续处理 |
| --- | --- |
| API 内读取 EngineCoreRequest.prompt_token_ids | 采纳，避免逐请求额外 HTTP/重复渲染；先 exact shadow，后 active，再 native |
| off/shadow/active 与显式 rank 优先 | 采纳；保留原 selector 恰好一次的 request→engine 登记及 inflight 更新 |
| 运行/完成/abort 与推荐 rank 分开 | 采纳；关联 EngineCoreOutputs.engine_index 和 request ID；shadow 不产生伪在途预留 |
| first-token 阶段化预留 | 采纳为下一版目标；当前整个生成期间保留估计工作的近似不标为已解决 |
| A0 原始、A1 观测、A2 shadow、A3 exact active、A4 native active | 采纳，以分离观测税、策略收益和索引压缩收益；同拓扑、同参数与可核验初态 |
| 长上下文分桶与 SLO goodput | 采纳；4K→16K→64K→128K→近256K，保留输出预算、HBM、preemption 和小样本边界 |
| DP2×TP4 | 作为第二拓扑；新 namespace/layout/标定与独立原生分母，不在这轮 bugfix 顺带更改 |
| CPU tier、主动复制、逻辑 WAN | 继续独立验收，安排在内嵌路由和单机收益定位之后 |

需要按现状修正的部分：

- 参考文档第 7 节指向旧草稿的 `kvcompass_vllm/*.py`；当前真实目录是 `src/kvcompass_ascend/`，不存在的文件不作为实施入口。
- 参考文档写出的本地 Ascend commit/tag 差异无法由当前无 Git 元数据的源码目录确认，后续仍以安装环境/实际源码记录为准。
- 不直接照搬参考文档的示例事件地址。当前部署 PUB 用 `tcp://*:5557`，因此 publisher.bind、subscriber.connect；文档的显式 IPv4 例子会触发 publisher.connect、subscriber.bind。现有已通过的端口/方向保持其契约，不能只改字符串而不改消费者。
- vLLM 链式 block hash 与当前 namespace+token digest 是两套身份协议。接入 API 内部不要求立即改变已验证的身份格式；若切到原生 block hash，需建立完整 extra_keys/盐/LoRA/MM/布局代际与截断冲突协议，不混用旧表。
- 当前安装环境没有 reset HTTP route。严格公平初态仍需实验窗口内可核验的 reset 或重启；新 cohort 只减少逻辑复用。未来如增加实验管理入口，要核对每 rank 的结果/清空事件，不能把 utility 返回的第一个 rank 的 bool 当四 rank 均成功。

## 5. 修订后的实施顺序与退出条件

| 顺序 | 交付 | 退出条件 |
| --- | --- | --- |
| R1 本轮 | 明确符号类型、强制重编译、binary revision、插入 smoke、崩溃 journal | aarch64 native default 编译、first insert、随机 CP/DP/rebuild oracle 均通过 |
| R2 API 内 shadow | 新的显式加载开关；绑定固定版本 selector；exact 目录/负载只观察 | 真实派发仍走原生；有效显式 rank、pooling、MM、LoRA 等未支持路径保持原语义；请求仅登记一次，取消/abort 无泄漏 |
| R3 API 内 active | 仅支持的文本请求写入合法 rank 并走原分支；阶段化预留/输出反馈 | 推荐与实际 engine 一致；忙 holder 可让位；事件失联、超预算、索引错误回原生；协议/输出与生命周期回归通过 |
| R4 公平主测 | A0–A4、多 seed/负载、控制初态与长短混部 | 客户端 TTFT/E2E/ITL、失败率、goodput、观测/路由 CPU、实际重用证据可归因；允许无净收益结论 |
| R5 扩展 | DP2×TP4，再分别验证 CPU tier/主动复制 | 独立校准；全部 hybrid/TP 分片与 copy 完成证据；真实 reload gamma 和输出一致性 |

R2/R3 的适配将围绕实际 `DPLBAsyncMPClient.get_core_engine_for_request()` 与输出/abort hooks 开发，不重写 vLLM 流式 API。active 要保留原 request.data_parallel_rank，在调用原 selector 时临时设置新 rank 并恢复；原 selector 持有的 reqs_in_flight/engine_inflight 仍是唯一派发登记源。失去证据应回原生选择器，不能固定 rank 0。

native 修复期间仍以已有 exact 路由为可运行基线。后续 API 内接入先用 exact 是为了先验证生命周期，再单独比较 keyless 误报与内存；不是将本轮 native 工作作废。2410 将继续保留为诊断与对照工具，生产主路径目标转向单一 2411。
