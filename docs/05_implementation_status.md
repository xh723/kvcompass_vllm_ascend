# 实现状态与验收记录

本次在当前目录实际创建了 Python 项目、部署脚本、协议适配和测试。工作空间为 Windows AMD64 / Python 3.12，未连接目标 910B4 服务器。以下区分源代码完成、本地验证与真实设备验收。

服务器已反馈 R1/R2/R3、0.6.0 native API 23/23 与真实断流 9/9 通过。独立重启/冷 warmup 的单 seed 公平 pilot 中 A3/A4 没有超过 A0；早期残留缓存混杂结果不用于反驳该结果。0.6.1 交付 hot/cold 实测、空间差异统计与 key 兼容的 API identity 优化；局部优化的设备效果待测。CANN 为 9.2.1，beta 已校准，queue/running 仍是近似占位。下一轮见 [最新手册](12_locality_oracle_and_pilot_analysis.md)。

## 已实现的主路径

| 功能 | 当前实现与验证 |
| --- | --- |
| 原部署映射 | 保留单 API 2411、DP4×TP2；新增 CPU router 2410，通过 header 定向到四个逻辑 worker |
| 真实缓存发现 | 消费 BlockStored/BlockRemoved/AllBlocksCleared；HTTP 成功不产生 holder |
| Qwen hybrid | 全部 required groups 取共同边界；full attention 验证驻留祖先链，Mamba 验证端点 checkpoint |
| sparse 事件适配 | 包装各 pool 的事件入口，按引擎 hash 序列修正位置；reuse 只发布 hash map 中真实存在的 checkpoint |
| 索引 | exact 功能基线；作者 native Ludo authority/dataplane adapter 和 Linux 构建入口 |
| 路由 | 所有 rank 的 queue+residual-prefill+capacity price+reload 联合评分、belief EWMA、tie rotation |
| 负载与过期 | 逐 rank metrics、在途工作预留、缺失 metrics 退化、缓存 freshness、元数据上限与 TTL |
| 可靠性 | seq 去重、gap 重放、buffer 不足清空、断线重连清空、idle replay 心跳 |
| OpenAI 代理 | text/chat/token IDs、tokenize、SSE 原字节转发、usage 观察、错误/取消释放预留 |
| API 内 shadow | 默认 off、installed AST guard、原 selector 一次、输出/abort 观察、无预留；R2 已由服务器报告通过 |
| API 内 active | exact/native 的临时 rank/唯一登记、阶段释放、abort、人工回退与真实观测断流恢复已由服务器报告通过 |
| 收益工具 | 同一 2411 的 A0–A4 启动开关、实际 rank/cache 关联、SLO goodput、分组计时、重启/cold-warmup 记录和 seed 配对比较 |
| 实验工具 | 四 rank APC smoke、事件捕获/回放、冷 prefill 校准、合成 trace、Poisson 压测与分位数 |

Mamba 的事件包装属于本次 vLLM 适配，不是原论文已实现的机制。它保留原 cache admission 调用，改变其输出到发现面的观察事件；需要在实机比较 instrumentation 开销。对精确源码的依赖已记录在 evidence 中。

## 本地实际执行结果

最终结构化记录：[local_verification.json](../results/local_verification.json)；逐用例记录：[local_pytest.xml](../results/local_pytest.xml)。

- **161 项本地 CPU 测试通过**；固定上游 selector/completion/abort、真实 TCP/ZMQ 断流恢复、native adapter 误判反馈、收益比较、独立 full-prefix digest oracle 与热/冷配对协议参与执行，编译 binding/引擎对象为轻量替身。native 实际 C++、API/故障设备验收来自用户反馈，开发端未代跑。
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
| 性能 | beta 已校准，queue/running 仍占位；200 请求探索性对照已有。缓存初态、公平重复、同代理开销与机制独立贡献仍需验证 |
| Native Ludo | 0.3.1 default unsigned-char 编译、first insert、2000 更新/rebuild/清空、真实 replay/APC 通过；nonmember false hits=5.56%，原样保留 |
| API 内 R2 | 用户报告 0.4.0 插件加载、真实缓存/stream/abort、原生 inflight 清理 18/18 通过 |
| API 内 R3 | 用户报告 0.5.0 23/23，真实 active、忙 holder、阶段释放、人工回退与全计数结清通过 |
| API native / 观测断流 | 0.6.0 已有实机验收；公平 pilot 无净收益，先按 docs/12 验证机会和负载模型 |
| CPU DRAM | host KV 内存、真实 NPU copy 完成事件、所有 hybrid groups、TP2 一致性、gamma 和 graph 组合验收 |
| 主动副本 | 当前为默认关闭的 streaming prompt-shipping 实验；尚无副本落 DRAM 或 tensor 迁移实现 |

因此，**HBM 发现、代理联合路由、native 索引及 API 内 exact/native active 已有用户报告的实机主路径验证，WAN、DRAM 与复制场景尚未完整复现。** 下一轮按 [0.6.1 手册](12_locality_oracle_and_pilot_analysis.md) 判断缓存价值与真实流量机会；M6 暂不优先扩展。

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
