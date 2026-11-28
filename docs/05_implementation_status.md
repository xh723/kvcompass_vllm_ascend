# 实现状态与验收记录

本次在当前目录实际创建了 Python 项目、部署脚本、协议适配和测试。工作空间为 Windows AMD64 / Python 3.12，未连接目标 910B4 服务器。以下区分源代码完成、本地验证与真实设备验收。

main 0.17.1从main_oscar/6f54e57同步独立原生profiler入口、默认关闭的批形标注和汇总工具。两分支既有KVCompass核心算法一致；本分支不包含OSCAR scheduler/runtime/vendor/算法或依赖。差异边界、启动环境与回归范围见[同步手册](32_native_profile_and_branch_sync.md)。

0.16实机V9可改派筛查为0，BF16裁图未增加846块池。W8A8缩池因果与hit50同rank联合状态缺失的证据维持。0.17补齐精确重放端点审计、默认关闭的正周期retention桥接、首个分叉真实命中/冷输出功能门及attention-only量化预算；候选仅完成CPU/源码回归，未在910B4验证。按 [当前手册](31_periodic_checkpoints_and_quant_budget.md) 先只读与功能门，再决定新后端策略的原生控制和V5；原固定A0不替换。

## 已实现的主路径

| 功能 | 当前实现与验证 |
| --- | --- |
| 原部署映射 | 保留单 API 2411、DP4×TP2；新增 CPU router 2410，通过 header 定向到四个逻辑 worker |
| 真实缓存发现 | 消费 BlockStored/BlockRemoved/AllBlocksCleared；HTTP 成功不产生 holder |
| Qwen hybrid | 全部 required groups 取共同边界；full attention 验证驻留祖先链，Mamba 验证端点 checkpoint |
| sparse 事件适配 | 包装各 pool 的事件入口，按引擎 hash 序列修正位置；reuse 只发布 hash map 中真实存在的 checkpoint |
| 索引 | exact 功能基线；作者 native Ludo authority/dataplane adapter 和 Linux 构建入口 |
| 路由 | 所有 rank 的 queue+residual-prefill+capacity price+reload 联合评分、belief EWMA、tie rotation |
| 负载与过期 | 逐 rank metrics、阶段预留、freshness、节点上限与已验证流闲置 lease；不再按目录年龄周期清空 |
| 可靠性 | seq 去重、gap 重放、buffer 不足清空、断线重连清空、idle replay 心跳 |
| OpenAI 代理 | text/chat/token IDs、tokenize、SSE 原字节转发、usage 观察、错误/取消释放预留 |
| API 内 shadow | 默认 off、installed AST guard、原 selector 一次、输出/abort 观察、无预留；R2 已由服务器报告通过 |
| API 内 active | exact/native 的临时 rank/唯一登记、阶段释放、abort、人工回退与真实观测断流恢复已由服务器报告通过 |
| 保守亲和准入 | 0.8.0 可开关、默认关闭；无相对复用/在途偏差过大时原生一次派发，CPU 生命周期回归通过，实机收益待测 |
| 独立复用门控 | 0.9.1 支持 null 在途上限；实机低复用尾部改善、高复用保留门槛未通过，保持可选 |
| 共享 beta 配置 | 0.9.2 可选同构先验，用户报告偏向明显收敛；低/高复用仍有各自退化，未设为默认 |
| completion 工作预留 | 0.9.3 27B 机制通过、无净收益，保持可选并暂停优先测试 |
| 原生压力准入 | 0.10.0 可选 V7，相对实际 native rank 比较复用优势并保留其 KV 压力偏好；CPU 唯一派发验证通过，收益待测 |
| 原生相对净收益准入 | 0.14 可选 V8，CPU 生命周期通过；hit50 实机 230/233 回退仍无净收益，不作为有效性能优化 |
| 零改派与执行控制 | 0.15 实机零改派612.6s接近冻结原生610.9s；缩池实机复现命中崩塌。0.16纠正首token/finish/lookup口径并缩窄新抢占观测的时间界限 |
| 前缀学习亲和 | 0.16 默认off；实机只读筛查无可改派机会，按退出判据未跑候选业务，保留代码且不放宽压力门 |
| 模型/拓扑配置 | 按实际 layout 重建 1..16 worker 配置与 beta；W8A8 DP2×TP4 80% 有收益，BF16 两次 80% 配对均无收益 |
| 缓存压力诊断 | 实际 specs 的容量、同次 scrape 的 KV/抢占/cache counters；可选真实 lookup 时间和返回值，只观察一次，不改变分配或张量 |
| 语义保留兼容修复 | 0.11 可选，在配置和 resolved 均为 0、有效值为 None 且源码契约通过时恢复 0；默认只观察，未改原安装文件 |
| 周期状态保留候选 | 0.17显式正interval/coarse公共布局/AST通过才桥接；首个未知分叉需真实引擎命中和冷输出一致性门，CPU通过、NPU未验收，不替换hit80原V5 |
| KV量化预算 | 0.17只读固定geometry下attention8估算，保留Mamba大小，不宣称整个池翻倍；未实现910B4混合模型C8算子或Mamba压缩 |
| 混合组 trace | 只包装原 coordinator 已调用的 finder，记录 full/Mamba bundle 命中；不额外发起独立查询，不冒充逐组 oracle |
| 有界复用优先替换 | 0.13 可选，真实 touch 后提升，比例上限、普通/优先两队列均可分配；用户报告功能 gate 通过，业务收益未测，当前保持 native 替换 |
| 阶段竞争诊断 | 单 PID 的 monotonic 时间线、逐 rank 时间加权占用和混合阶段暴露；缺失/重复/坏时钟显式标记，不冒充 GPU 时间 |
| 业务日志阶段模型 | 0.9.0 独立验证未通过，未启用 V3；代码作为可选实验保留，不作为当前性能试验前置 |
| 收益工具 | 同一 2411 的 A0–A4 启动开关、实际 rank/cache 关联、SLO goodput、分组计时、重启/cold-warmup 记录和 seed 配对比较 |
| 实验工具 | 四 rank APC smoke、事件捕获/回放、冷 prefill 校准、合成 trace、Poisson 压测与分位数 |

Mamba 的事件包装属于本次 vLLM 适配，不是原论文已实现的机制。它保留原 cache admission 调用，改变其输出到发现面的观察事件；需要在实机比较 instrumentation 开销。对精确源码的依赖已记录在 evidence 中。

## 本地实际执行结果

0.16.0 本地 542 项 CPU 测试及 Ruff 检查通过；生成报告不再提交。历史 0.8.0 结构化记录：[local_verification.json](../results/local_verification.json)；逐用例记录：[local_pytest.xml](../results/local_pytest.xml)。

- **0.8.0 共 302 项本地 CPU 测试通过**；新增 25 项准入、原生生命周期、实际 token 计数、67 切点及时间线证据回归。真实 C++ / NPU 验收来自用户反馈，开发端未代跑新版本。
- Ruff 静态检查和格式检查通过。
- `serve_backend.sh`、`serve_shadow.sh`、`serve_active.sh` 通过 Git Bash 的 `bash -n` 语法检查。
- 项目 Python 文件完成 AST 语法检查，初始 DP4 配置通过显式验证。
- 固定来源文件的 SHA256 与 manifest 一致；原作者 Git checkout 无本次修改，提供的 Ascend/CANN 源文件没有被编辑。

协议验证不是仅手写相似 JSON：测试从固定上游 v0.30.0 源文件执行原始 msgspec 类、原始 ZmqEventPublisher，并用真实 TCP/ZMQ sockets 检查 replay/END/断线行为。引擎适配测试还执行原始 `BlockPool.cache_full_blocks()`、`_build_block_stored_event()`、`emit_cached_block_events()` 的函数体；cache 对象、hash 工具和模型 request 使用轻量替身，因此仍然属于 CPU 协议回归。

用例覆盖了：多组证据交集、checkpoint 不连续、缺父事件乱序、祖先驱逐与恢复、多 holder、CPU/HBM 多份证据、随机驱逐 oracle、命名空间隔离、busy holder 让位、metrics 缺 rank、belief、定向代理、fragmented UTF-8 SSE、连接失败、取消发生在 headers 前与 streaming 中、SSE error、null/masked Mamba 区间、全空事件、reuse 的假浅层 checkpoint、事件描述不兼容时清除视图。

本地测试安装在忽略目录 `tmp/python-deps`，没有向现有 torch/torch_npu 环境安装包。测试结果不能推导 910B 的算子正确性、速度或兼容性。

## 实机状态与待验收项目

| 项目 | 实机产物 / 通过条件 |
| --- | --- |
| 真实版本与 ABI | 用户汇总已确认 CANN 9.2.1、aarch64、8 张 NPU 和关键包/source markers；完整原始 preflight 未附 |
| 引擎启动 | 用户汇总已确认四 rank/TP2/8 卡启动；当前执行模式的原始命令未附，不扩展为 eager/graph 均已验证 |
| Qwen3.5 APC | 用户汇总已确认 8 次请求：各 rank cold=0、repeat=7680/8193，M1 通过 |
| 真实事件 | 用户反馈 observed 每 rank prefixes=4、共同端点 3840/7680、unresolved=0；实时 holder 和实际 APC 已通过，原始 trace 留在服务器 |
| 性能 | 用户报告六次独立重启的 AISBench 对照，高/中复用有初步吞吐收益，低复用尾部退化；queue/running 仍占位，独立重复和新准入收益待验证 |
| Native Ludo | 0.3.1 default unsigned-char 编译、first insert、2000 更新/rebuild/清空、真实 replay/APC 通过；nonmember false hits=5.56%，原样保留 |
| API 内 R2 | 用户报告 0.4.0 插件加载、真实缓存/stream/abort、原生 inflight 清理 18/18 通过 |
| API 内 R3 | 用户报告 0.5.0 23/23，真实 active、忙 holder、阶段释放、人工回退与全计数结清通过 |
| API native / 观测断流 | 已实机验收，lease / identity / P1 通过；当前对原生净收益待测，历史记录保留 |
| CPU DRAM | host KV 内存、真实 NPU copy 完成事件、所有 hybrid groups、TP2 一致性、gamma 和 graph 组合验收 |
| 主动副本 | 当前为默认关闭的 streaming prompt-shipping 实验；尚无副本落 DRAM 或 tensor 迁移实现 |

因此，**27B 收益依赖精度、拓扑与数据分布，不能外推到所有数据集或 BF16。** W8A8 DP2×TP4 高复用收益已恢复，低复用仍需区分目录机会与实际兑现。WAN、DRAM 与复制仍未完整复现，不为追求倍数同时修改多个条件。

当前顺序为：API 内 exact shadow → active → 原始/观测/shadow/exact/native 的公平主测 → 第二拓扑与独立 CPU/offload。2410 仍可用于开销定位。observed 需要测量目录与查询长度数。native 缺 binding 或旧 revision 时启动失败；运行中 CP/DP 应用失败会禁用亲和并暴露错误，不切换 exact 冒充 native。

## 实现取舍与研究限制

1. 默认 affinity=false，需要实机 layout 生成配置并校准；默认 beta=0.1、queue=10、running=1 仅占位。默认 exact 索引不能用来证明 Ludo 的压缩或 lookup 性能。
2. 所有 rank 同属单机 region，network_ms=0。未实现跨地区 plane 同步、WAN gossip、多 edge 复制、持久化 authority 或源协议 epoch。
3. 本地 holder 身份使用 namespace+uint32 token digest，与作者 tuple 字符串 hash 不互通。模型权重、TP、KV 精度或模板约束改变后需要更换 namespace，重建视图。
4. 标准 text/chat 才做 affinity；tools、MM、LoRA、salt、batch prompt 等直接按负载路由并交给原后端处理。客户端未请求 streaming usage 时，belief 不凭空更新。
5. 一个 CPU 进程保存状态；原生 rebuild 同步执行。元数据 TTL/容量清除会牺牲命中换取有限内存，需要记录清除频率。对 262144 长上下文的生产内存开销尚无测量。
6. 不自动重试生成请求；引擎故障由原始 HTTP/SSE 显示并暂时降低该 rank 优先级，避免重复生成。
7. 已给出三类研究假设和公平对照方法，但没有捏造实验结果，也未将平台移植直接称为论文创新。

## 后续修改应遵守的证据原则

新增 NPU 适配先保留真实 trace，再增加针对具体问题的回归。不可通过降低 smoke 命中阈值到 0、删掉未知 group、把 HTTP 200 当缓存存在、或手动写固定 holder 来让检查通过。native/CPU/migration 均应保留独立开关和可复查结果。
