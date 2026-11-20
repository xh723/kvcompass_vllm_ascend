# 实验、论文穿刺与可研究方向

> 当前主测路径更新：R3 API 内 exact 已由服务器报告通过，0.6.0 的 [收益手册](11_native_faults_and_benefit_runbook.md) 提供同一 2411 上 A0–A4、SLO goodput、重启/冷 warmup 证据和 seed 配对工具。下文 2410 对照保留为历史诊断方案；不能用它替代当前同路径主测。

## 1. 本机可以验证什么

单机 DP4 的有效问题是：在相同模型副本之间，真实缓存位置与连续批处理负载联合路由，能否改善 TTFT 尾延迟或吞吐。它可以复现 score 的决策机理与控制面正确性，不能直接复现原论文真实 WAN、跨地区边缘冗余或十亿前缀内存实验。

**移植到 Ascend 本身是工程复现，不应直接写成新的系统算法创新。** 新论文贡献要来自可证实的问题、机制和系统收益；下面只给候选假设。

## 2. 对照与消融

| 对照 | 实现入口 | 解释 |
| --- | --- | --- |
| 原生内部 DP LB | 客户端直接访问 2411 | 用户现有部署能力，事件 instrumentation 单独量化成本 |
| round_robin | config `policy=round_robin`，访问 2410 | 相同代理开销，无缓存/负载偏好 |
| least_load | `policy=least_load` | 分离负载收益 |
| prefix_only | `policy=prefix_only` | 去掉 queue/capacity price，检验热门 holder 热点 |
| KVCompass exact | `policy=kvcompass,index_backend=exact` | 功能与 score 基线，无 keyless 结构误命中 |
| KVCompass native | `policy=kvcompass,index_backend=native` | 原生压缩索引的收益和误命中代价 |

再做 `lambda_max=0`、不同 belief alpha、不同 cut 个数、metrics 周期/延迟/缺失、metadata TTL、关闭/开启热副本等消融。CPU tier 仅在真实 offload 验证后纳入；单机不做“no-xregion”这一没有实际差异的消融。

每个策略复制完整 calibrated 配置，只改对应字段，重新启动 2410。不要只拿“原服务不经过代理”与“新服务经过代理”的两个数字，忽略代理本身的开销。

## 3. 工作负载

至少覆盖以下类型：

- 均匀分布 prefix、无复用冷请求，检查路由开销。
- Zipf 热 prefix、共享率/长度变化，观察 hotspot 与复用的取舍。
- 多会话、多轮聊天，保留真实 tokenizer/chat template。
- 4K/8K/16K/32K 的长前缀和不同输出长度；262144 是后续边界压力项，先不叠加 128 条超长请求。
- 显存压力导致的驱逐、缓存状态变化、burst 到达和稳定负载。

提供的 trace 生成器是**合成数据**，不称为 ToolBench/WildChat/LMSYS 复现：

```bash
python scripts/make_workload.py --prefix-tokens 4096 --families 32 \
  --requests 1000 --output results/hot_prefix.jsonl
python scripts/benchmark.py --url http://127.0.0.1:2410 \
  --workload results/hot_prefix.jsonl --rate 4 --output results/kvcompass_r4.jsonl
python scripts/benchmark.py --url http://127.0.0.1:2411 \
  --workload results/hot_prefix.jsonl --rate 4 --output results/internal_lb_r4.jsonl
```

4 req/s 只是起始测点，不是根据 910B 测得的容量。逐级增加 1、2、4、8 等，到实际拐点附近细化；请求数量与输出长度按运行时间调整。先短 smoke，再做持续稳定测量。

## 4. 控制实验条件

各策略使用相同 trace、Poisson 到达 seed、采样参数、model revision、TP/DP、prefix cache、Mamba align、graph 配置和精度。分别报告冷启动与统一热身后的稳态。不要让前一个策略预热的缓存直接成为下一个策略的起点。

0.2.0 服务器反馈已确认每轮统一定向 warmup，但没有清除前轮副本，internal 最后运行。因此其全命中不能证明前缀感知，当前延迟百分比归档为探索性结果。固定的 vLLM 0.30.0 内部 DP 方法仅按负载/KV usage/inflight 评分，安装源码以 `inspect_internal_lb.py` 的报告为准。新 token-ID trace 原本就跳过代理 tokenize，约 65ms 的 P50 差不能直接归因于分词。

0.3.0 增加同代理 internal（无定向/分词/lookup）、`kvcompass_no_price` 和 `kvcompass_no_belief`；prefix_only 不能充当单独去 λ 的消融。配置指纹、阶段计时、机制激活统计及 cohort/warmup 工具见 [最新手册](07_native_and_measurement_iteration.md)。fresh cohort 减少内容复用，但不恢复相同的 HBM 占用，不能冒充严格 cache reset。

清空 prefix cache 或重启模型会影响现有业务，因此压测在专用实验窗口进行，由部署流程安排一致初态；工具不会自动调用全局 reset。每组至少多个独立 seed/重复运行，交换策略顺序，给出原始样本及置信区间。

## 5. 指标定义

客户端 TTFT 从实际发送请求到首个非空生成文本/推理内容；忽略单纯 role SSE。基准同时输出从计划到达时刻算起的 TTFT/E2E 和客户端排队时间，以暴露 semaphore/连接池导致的负载发生器瓶颈。TTFT 包括 tokenize/路由等代理开销。

E2E 到 stream 结束；仅完成的成功请求参与服务延迟分位数，同时独立报告失败/超时比例，防止靠丢弃慢请求美化 P99。完成吞吐是完成请求数 / 总经过时间，token/s 来自 usage，而非 SSE chunk 数。不要拿 offered rate 当 achieved throughput。

benchmark schema=2 将 `e2e_p99_ms` 定义为实际发送→结束，计划到达→结束另记 `arrival_e2e_p99_ms`；旧版 `e2e_p99_ms` 使用后一定义。跨版本分析要先统一字段含义。

记录 P50/P95/P99 TTFT、P99 E2E、output tokens/s、失败率、实际 cached tokens、cache feedback coverage、各 rank 请求量、running/waiting、NPU 利用率和 HBM 占用。各 rank 请求量不是 compute-time load factor；如果要声称接近 Oracle，需要额外测量每 rank 实际计算工作和可比 Oracle。

控制面另测：digest、lookup、score、proxy tokenize、事件 ingress→可见、重放恢复、rebuild pause、CPU RSS、metadata bytes。原生表、控制面 Python shadow、事件描述符和 HTTP 开销分别统计，不能只报 CP/DP bucket 的内存作为整个系统内存。

## 6. 对论文的可检验质疑

1. **模型外推性**：原论文主要是 Llama full attention；Qwen3.5 的 attention 链与 GDN checkpoint 是否经常不同步？只看单组会产生多少“看似存在但不可复用”的 holder？
2. **成本函数误差**：常数 beta 和简单 queue 在分块 prefill、continuous batching、TP2、ACL Graph 下是否失准？误差是否改变 argmin，而不只是数值不同？
3. **压缩收益的代价**：nonmember false hit、level 数与 belief 收敛之间什么关系？结构 false positive 与最终选错 holder 的比例分别是多少？
4. **控制面可靠性**：更新丢失、断线、restart、旧 epoch、replay buffer 截断是否导致持久假 holder？恢复需要多久？原论文没有可靠重传上界，本实现的 replay/clear 有什么额外开销？
5. **副本经济性**：idle re-prefill 是否真不影响 serving？共享 NPU 内存带宽、HBM 容量、TP 通信和下一波 burst 都可能使“空闲计算免费”的近似失效。
6. **实验公平性**：原基线的目录 RTT、hash hotspot 和跨 region 假设对结果贡献多大？本机不能照搬这些惩罚项来制造更大提升。

## 7. 三个值得继续实现的方向

### 方向 A：面向 hybrid state 的可复用边界发现

假设：传统“最长 attention prefix”严重高估 hybrid 模型可复用程度，精确跟踪 checkpoint 与 attention 的共同边界可减少误路由。

本版已实现基础的 required-group intersection 与 sparse-checkpoint 语义。后续重点是利用 scheduler 实际可复用 frontier 压缩事件：输出“当前可恢复边界”而非所有 token block，减少 CPU 元数据与事件流量。对照单组估计、全组精确、原生近似，衡量 false claims、TTFT 和更新字节数。是否构成新贡献仍需对已有 hybrid APC/routing 工作做系统文献核查。

### 方向 B：面向 continuous batching 的在线代价校准

假设：只用常数 beta 与 waiting count 会在长短 prefill、decode 混部时选错实例。按 running decode 数、剩余 prefill token、图 bucket 和命中边界拟合小型在线代价模型，替换 score 中的 queue/residual 估计。

先收集不含 prompt 内容的执行数据，分离估计误差与路由后反馈偏差；与固定 beta、least-load、简单线性模型对比。研究重点是可解释和低开销，避免为预测引入主机/NPU 同步。

### 方向 C：带 epoch 和有界恢复的压缩发现面

假设：approximate view 的错误既来自结构 false hit，也来自过期事件，两者需要不同的置信度。将结构 belief 与 freshness 分开，使用 publisher epoch、seq、紧凑快照和 TTL 提供明确恢复边界。

当前实现已有 seq/replay、连接变化清空、元数据 TTL，但上游协议没有 epoch，maintenance 与 lookup 也尚未跨进程复制。后续可在不膨胀 keyless view 的前提下设计恢复协议；通过受控 kill/restart、丢包/慢消费和更新突发测量正确性、恢复时间与控制流量。不要把 TCP/ZMQ 自带重连本身写成创新。
