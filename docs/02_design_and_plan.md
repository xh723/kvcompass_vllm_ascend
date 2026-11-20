# 适配设计与实施计划

2026-11-20 更新：原生同期配对已获得尾 TTFT 收益与中位数/E2E 退化的取舍。当前优先实现并实测阶段负载模型，不以扩大命中数替代收益验收；执行 [0.7.0 手册](16_phase_load_and_paper_benefits.md)。CPU tier、tensor 迁移、多 region 仍为后续独立阶段。

## 1. 现有机器的映射

| 当前参数 | 适配含义 |
| --- | --- |
| 910B4 × 8、DP=4、TP=2 | 4 个逻辑 worker；rank 不是物理 device ID |
| 单 API server、mp executor | 保留 2411，由 header 指定 DP rank；不需要拆成四个端口 |
| qwen3.5-9b / served name qwen3.8 | 真实架构是 Qwen3.5，qwen3.8 仅 API alias |
| max len 262144 | 单请求上限；不代表 128 条满长度请求能同时驻留 |
| batch tokens 4096、max seqs 128 | 长 prefill 会分块；队列模型必须考虑 continuous batching |
| enable-prefix-caching | 还需确认混合状态缓存模式和实际 cached_tokens |
| async-scheduling / FULL_DECODE_ONLY | 先验证 eager，再按原参数启用 Ascend ACL Graph |

每个 rank 可能对应相邻两张卡，但不能在未检查启动日志时把 `rank→device` 的具体排列写死。路由依赖 DP rank，TP 卡间数据一致性和状态恢复继续由 vLLM/Ascend 管理。

## 2. 数据路径

请求端使用 `/v1/completions` 或 `/v1/chat/completions`。单条 token-ID completion 可以直接计算 prefix digest；文本/chat 通过后端 `/tokenize` 获得同一 renderer/tokenizer 的 token IDs，避免自行拼模板。工具调用、multimodal、LoRA、salt、batch prompts 等尚未完成等价性验证的输入，只做负载路由并原样转发。

远程 tokenize 会增加本机 CPU HTTP 和重复模板开销。首轮算法实验采用 token-ID trace 隔离这一成本，同时另做真实文本/chat 压测，完整计入 tokenize 开销，不能混报两种 TTFT。

路由决定后注入 `X-data-parallel-rank: 0..3`。返回新增 `X-KVCompass-DP-Rank` 和 request ID；不会改变客户端请求中的采样参数。SSE 逐块转发并读取 usage；客户端未请求 streaming usage 时，不强制改变它的返回协议，belief 暂不更新。

## 3. 事件路径与混合模型

上游 `KVEventBatch` 是 msgspec array-like；每个事件是含 `type` 的 map。PUB 是三帧 `[topic, seq(8-byte big-endian), msgpack payload]`。DP rank 自动添加到 payload，端口是 `base + rank`。

| 通道 | DP0 | DP1 | DP2 | DP3 |
| --- | --- | --- | --- | --- |
| KV PUB | 5557 | 5558 | 5559 | 5560 |
| replay ROUTER | 6557 | 6558 | 6559 | 6560 |

每 rank 一个消费者，有序处理、去重和补齐 gap；回放 buffer 不够则清除该 rank 的旧声明并从可用后缀重新学习。丢父块时不拼出不存在的前缀。断线/重连清空 rank 视图，避免 idle publisher 重启后仅收到 replay END 就错误延长旧缓存生命。

缓存证据以 `rank + group_idx + block_hash` 分开：

- full group：从根到当前端点的整个 attention block 链必须驻留；任意祖先被驱逐，相关后代失效。
- checkpoint group：Mamba/GDN 只需该 prefix 端点对应的状态 checkpoint，不要求所有较短端点的状态都存在；其内容身份可借助已知 attention 链重建。
- 发布某个 prefix holder 前，配置中的**全部 required groups** 必须在同一 prefix 边界都有证据。CPU/HBM 复制可同时存在，HBM 优先；所有组里有一个必须从 CPU 恢复才标为 DRAM。

### 必要的引擎事件适配

固定 v0.30.0 `BlockPool.cache_full_blocks()` 跳过 null/masked blocks 时，`block_hashes` 只含实际存入的 hash，而 `token_ids` 仍是整个逻辑区间。Mamba align 常有这种稀疏情况，不能把第 k 个 hash 直接配给第 k 段 tokens。另一个问题是 `emit_cached_block_events()` 按逻辑命中长度生成整段 hash，Mamba 逻辑列表包含 null block，不等于每个较短 checkpoint 都存在。

`engine_events.py` 在 scheduler 创建完成后，对本进程各 BlockPool 实例的这两个事件生产入口加包装：原 cache admission 方法仍先完整执行；随后仅修正事件。根据 request 的真实 hash 序列恢复绝对位置，full group 按连续段拆分，checkpoint 按 `hash_block_size` 单位生成与 partial-block 入口一致的描述；reuse 时从真实 group hash map 验证存在后才发布。不会创建、驱逐或搬移 KV，也不覆盖 `schedule()`。

该层字段或位置不兼容时，丢弃含糊事件并发布 AllBlocksCleared，仅清除发现视图，记录 `KVCOMPASS_EVENT_ADAPTER_ERROR`。启动 layout 必须包含 `sparse_event_adapter=true`。这项包装需要独立测量 CPU/事件流量成本，特别是较长缓存命中时的 hash-map 扫描。

因此，不照搬作者 radix 路由的“每一个浅层切点必须都有 holder”规则，否则会误伤 Qwen3.5 稀疏检查点。对于 full chain 的完整性验证仍然保留。这是面向 hybrid cache 的适配差异，native keyless 模式的业务误命中需重新测量。

namespace 包含模型权重版本、TP、KV 配置和输入类别。对 token IDs 采用固定 little-endian uint32 增量 SHA256，截为 63 bit。与作者 `SHA256(str(tuple(tokens)))` 的序列化不同，内部 insert/lookup 一致，但**不与旧 SGLang plane 混用 key**。

### 0.2.0：固定级别与实际 checkpoint 边界

`cut_mode=fixed` 保留配置中的多级查询，便于与原始设计对照。服务器 block_size=640 时，旧 cuts 对齐后为 640/1280/2560/4480/8320/16640/33280；实际命中的 7680 不在其中。如果该 prefix 的共同 checkpoint 只在 7680，就会出现真实 APC 存在、published prefixes 却为 0。

因此 hybrid 配置生成器默认使用 `cut_mode=observed`：为全部 required groups 有同一 prefix 内容证据的端点发布 holder，维护已发布长度的引用计数，查询这些已观察长度。删除/驱逐/clear 会撤回相应长度，重复事件不会增加引用。仍要求完整 attention 链和所有 checkpoint 组；不会为了命中补写 holder。`--cut-mode fixed` 可保留旧行为做消融。

这扩展了论文固定 levels 的选择，可能增加条目数和查询成本；需要分别测量。长度目录只有长度和引用计数，native 查询仍经作者 keyless DP，不用一个完整 key 集合过滤 nonmember。后续服务器反馈已用同一真实 trace 确认 fixed=0、observed 每 rank=4，共同端点为 3840/7680，固定切点盲区得到验证。

## 4. 负载路径

0.5.0 的 API 内 active 使用阶段预留、原生 inflight 下界与 metrics 的最大值；首 token 后只保留 decode 占位，证据过期回原 selector。完整模型边界见 [R3 手册](10_inprocess_active_runbook.md)。下述 least-load 退化及完整输出预算预留是保留的 2410 代理实现，不应混作 active 的行为。

后台每 100 ms 抓 `/metrics`，只接受有 `engine` label 且完整覆盖 0..3 的 running/waiting。缺 rank、聚合指标、超时、过期均不按 0 处理，KVCompass 退化为依据本路由器在途请求的 least-load。

首版排队代价为 `max(waiting * queue_coeff + running * running_coeff, 本路由器在途预估工作)`。使用 max 降低同一请求被 telemetry 和 reservation 重复计费的程度，但它仍是近似模型；reservation 内含预估 prefill 与 decode 工作，不是精确的 scheduler queue。直接绕过 2410 的请求依靠 metrics 可见，建议实验流量统一经过路由器。

beta 校准脚本用空闲时冷请求的 TTFT 对长度做线性拟合。queue/running 系数必须在真实负载 sweep 中继续拟合；Qwen hybrid、4096 分块、ACL Graph 下一个常数 beta 也可能不够。记录这种误差，而不是宣称获取了引擎精确排队时间。

## 5. 原生索引路线

功能阶段先用 exact：容易定位混合组、驱逐和事件丢失问题。随后编译作者原生 binding，复用 CP/DP，32-bit value 的 4 个 slot 有效。构建产物写入本目录 `.build/native`，不修改原作者源码；修正原 setup 对 Linux `aarch64` 识别不足时误加 x86 AVX/AES flags 的问题。

单机阶段把 maintenance 和 lookup 放在同一 CPU 服务，通过函数调用应用原生 delta。它没有实现多 edge 全量视图分发、WAN gossip、持久化 authority 或多 region recovery；那些是后续 scale-out 工作。native rebuild 当前同步执行，必须测量 event-loop pause。

0.3.0 的服务器编译已经通过，但首次 insert 因 Ludo 的 char(-1) 在 ARM 上变成 255 而 SIGSEGV。0.3.1 在独立准备副本修复 Ludo 槽位哨兵与 Othello 负 status/left 运算，强制重编译并要求 first-insert smoke；完整说明和新命令见 [修复手册](08_native_portability_and_inprocess_plan.md)。

生产主路径为 **2411 API 进程内、渲染后、EngineCore 派发前**。native/断流/热冷 oracle、lease、ARM identity 和 P1 均已由服务器报告通过；当前对原生净收益尚未测得。0.6.4 冻结策略，先做同期 A0/A3，再决定负载模型投入；CPU tier / 迁移暂不扩展。详见 [最新手册](15_current_native_benefit.md)。

## 6. 阶段与验收

| 阶段 | 已交付实施内容 | 必须满足的验收 | 当前状态 |
| --- | --- | --- | --- |
| M0 文献与版本 | 26 页解读、源码映射、固定上游源码、环境采集脚本 | 服务器实际栈与 preflight 源码 markers 对照 | 用户反馈 CANN 9.2.1 和源码 markers 通过 |
| M1 原服务/APC | 保留 DP4×TP2 的部署脚本、layout 诊断、定向 smoke | 四 rank 真实复用、异 rank 冷缓存区别、cached-token usage 可见 | 用户反馈通过：四 rank repeat=7680、cold=0 |
| M2 发现闭环 | sparse 事件、observed 端点、group 交集、驱逐、断线、回放诊断 | 所有 rank prefixes>0，无 schema/adapter error，驱逐后撤回 | 用户反馈主闭环通过：4/4/4/4，真实端点 3840/7680 |
| M3 联合路由 | score/lambda/belief、metrics、SSE、取消/错误清理 | 忙 holder 能输给空闲非 holder，rank 投递和反馈正确 | 用户反馈 rank 2 holder 被选中，真实 cached=7680；故障验收仍独立 |
| M4 性能对照 | trace、校准、Poisson、同代理基线与独立消融 | 可核验初态、多个重复，TTFT/吞吐/失败率 | beta 已校准；200 请求探索性结果已有，残留缓存混杂待控制 |
| M5 Native Ludo | 随库源码、准备副本修复、binary revision、first-insert/CP-DP oracle | aarch64 编译、live-key/rebuild/清空通过，false-hit 与内存可复查 | 0.3.1 实机全部通过；nonmember false-hit=5.56%，真实 cached=7680 |
| M6 CPU 与副本 | tier 事件状态机、关闭状态的 prompt-shipping 扩展 | 实际 NPU↔CPU 完成事件、gamma、HBM 容量影响、TP2 一致性 | 非默认实验功能；真实 offload/迁移未完成 |
| M7 研究扩展 | 实验设计和创新假设 | 实验支持假设、区分 paper 原有机制与新增机制 | 方案完成，结果待证据 |

已完成 M1–M3、M5 主闭环和 M4 探索性测量；R2 已通过，当前顺序是 R3 exact active 验收→同路径 native→A0–A4 公平主测→第二拓扑/独立 M6。细化退出条件见 R3 手册。发现 APC 本身不能真实命中时仍应停留在 M1 定位，不能靠路由器“显示命中”绕过此关。
