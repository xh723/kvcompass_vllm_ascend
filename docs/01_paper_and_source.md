# 论文与源码详细解读

研究对象为提供的 26 页 `2610.24179v1.pdf`，题目是 *KVCompass: A Discovery Plane for Internet-Scale Prefix Cache Sharing in LLM Serving*。逐页提取文本保存在 `evidence/paper_fulltext.txt`；关键设计图和公式另做了页面渲染核对。下面的页码按 PDF 页序计算。

## 1. 这项工作解决的具体问题

同一模型被部署到多个地区。请求在哪个 worker 上执行，KV 就自然产生在哪个 worker；命中后可跳过 shared prefix 的 prefill。传统 consistent hash/DHT 从 key 决定持有者，不能直接反映这种由实际执行和驱逐形成的动态位置。

KVCompass 将身份与位置分离：key 标识一个 token prefix，value 显式记录当前有哪些 worker 持有它，以及位于 HBM/VRAM 还是 CPU DRAM。维护端接受真实缓存事件，边缘端保留紧凑的本地查询视图，查询不需要先找远程目录。

论文的四个要求（§2，PDF 4–6 页）是位置与身份分离、按地理距离选择匹配长度、本地低成本查询，以及同时考虑缓存与负载。因而仅做“同一 prompt 永远发同一张卡”无法复现核心算法。

## 2. 多级 Ludo 索引

论文 §3.2（8–9 页）用 63-bit prefix digest 标识前缀，value 为每 worker 2 bit：`00` 不存在，`01` VRAM，`10` DRAM。32-bit value 支持 16 个 worker，64-bit 支持 32 个；更大规模按 region/表分区。

Ludo 的 maintenance/control plane 保存完整 key，并负责 cuckoo 位置调整与冲突处理；edge/data plane 只保留 classifier 和 slot value，因此 keyless lookup 可以出现 nonmember false hit。不要把 keyless table 的查询结果当作可直接绕过引擎验证的 KV 指针。

本地原生实现位于：

| 作者源码 | 作用 |
| --- | --- |
| `realmachine/src/ludo/ludo_binding.cpp` | ControlPlaneLudo / DataPlaneLudo 的 pybind11 封装，insert path、slot update、snapshot |
| `authority_table.py` | 单写者、每 worker slot 更新、fallback、rebuild、快照 |
| `dataplane_table.py` | 只读视图接收增量，查询走 DP，不保存完整 key |
| `sharded_dataplane.py` | 多 shard 视图汇合 |
| `ludo_table.py` | tier 编码、prefix key 和 gossip 路径的 Python 包装 |

本项目的 `NativeIndex` 直接复用作者的 authority/dataplane，不用字典伪装 keyless Ludo。`ExactIndex` 仅用于功能基线和调试，不能支持论文的压缩率和 nonmember 误命中结论。

### 距离决定查询长度

远端复用节省约 `beta * n` 毫秒，只有超过新增网络往返代价才值得远端转发。将测量的 RTT 统一为毫秒，最小远端级别为 `n1 ≈ RTT / beta`，后续采用 `n1, 1.5*n1, 2*n1, ...`，并按引擎可复用边界对齐。本地级别从短长度倍增。

论文符号 `WAN(o,r)` 定义为 one-way，而最短有利前缀的推导明确涉及新增 round trip。作者代码和不同实验脚本的 WAN 单位需要逐处核对，不能把 RTT 与 one-way 直接交换。新代码的 `latency_cuts()` 参数明确叫 `round_trip_ms`。当前单机所有实例同属一个 region，配置 `network_ms=0`，只采用本地级别，不能用这台机器证明 Internet-scale 的地理适配收益。

## 3. 联合路由公式

论文 §3.4（10–11 页）的候选集是**所有 worker**：

```text
effective_match[r] = belief[r] * matched_tokens[r]
lambda = min(lambda_max, min_r(queue_ms[r]) / tau_ms)
score[r] = network_ms[r] + queue_ms[r]
         + (1 + lambda) * beta[r] * (prompt_len - effective_match[r])
         + gamma * effective_match[r] * I[tier[r] == DRAM]
```

取 score 最小的实例。`beta` 的单位是 ms/token，并非 tokens/s；`gamma` 为 CPU 恢复的 ms/token。`belief` 为实际 reused tokens / edge claimed tokens 的 EWMA，并裁剪到 [0,1]。

一个示例：4096-token prompt，实例 A 命中 2048 token、排队 300 ms，实例 B 无缓存、排队 0，beta=0.1 ms/token、lambda≈0，则 A 约 504.8 ms，B 约 409.6 ms，B 应获胜。只选 longest-prefix holder 会错过这个决策。

有空闲实例时 lambda 低；池整体饱和时 lambda 增大，重复 prefill 会延误其他请求，因此更偏向复用。论文使用 lambda_max=8、负载广播周期 100 ms、EWMA w=0.5；这些不是对 910B 的测量结果。

主要源码对应 `realmachine/ludo_sglang/router/schemes/ludo.py` 的 `_chain_lookup()`、`route()`，以及 `load_tracker.py`、`lb_view.py`。前者实现按 region 的级别链、有效匹配、soft queue cost、容量价格和可配置 busy gate。

## 4. 更新闭环

Insert：prefill 完成且缓存真正驻留，更新该 worker 的 tier slot。

Update：VRAM/DRAM 间转换，更新 tier，不改变 prefix identity。Remove：该 worker 完全驱逐时清除它的 2 bit；最后一个 holder 离开才删除 entry。shard 为单写者，lookup 接收有序增量；原生表满时通过 fallback/rebuild/snapshot 更新视图。

作者 worker 侧位于 `tier_notifier.py` 和 `SGLANG_TIER_PATCH.md`，依赖 SGLang 的 Radix/HiRadix 缓存回调。不能将这些 hook 名称直接搬入 vLLM 的 hash-block cache manager。

作者原型包含 central authority 模式和 legacy gossip 模式。central 模式由 worker 发真实 advertise/tier 事件；gossip 路径仍可由 router 在 dispatch 后 advertise。新实现以引擎 BlockStored 为准，不从“HTTP 请求发出/完成”推断缓存仍存在。

## 5. 热副本与原型的实际差异

论文描述 family 的滑动窗口热度（H=3、窗口 1 s），只向持续空闲的目的实例生成副本。跨 region 发送 prompt 并重新 prefill，region 内理想情况复制 tensor，副本优先落 DRAM。

但作者 `ludo.py` 的注释和 `_run_migration()` 明确说明：实机 SGLang 原型两个方向都用 prompt shipping/re-prefill，因为没有跨实例 KV transfer 接口；正常 RadixCache admission 也不等于保证副本落 CPU DRAM。这是“论文设计”与“可执行原型”的差别。

本项目已有默认关闭的 idle-only prompt-shipping 扩展，生成结果仍需真实 KV event 才会被索引。它不是 TP2 tensor migration，不保证 DRAM 落点，因此单独做消融，不包装成完整复制论文的 migration。

## 6. 实验结论应如何解释

- §5.2：14 个 worker，三大洲 RTX 5090，模型 Llama-3.1-8B BF16，不是 Qwen3.5/NPU。
- §5.3：64-worker/8-region 事件模拟，主要校准对象 A100；更大的 128-worker/16-region 为附录 A。
- 作者明确没有量化“同配置 simulator 对 testbed”的仿真误差（§4）。
- §5.5 的 310 ns P50 lookup 是原生索引微基准；20.6 us forwarding 与 Python HTTP 代理全链路不是一个测量对象。
- §5.6 的 10^9-entry 内存实验为数组分配和写入，并非插入十亿条真实前缀；32-bit 布局测得约 48 bit/entry，不能直接乘到所有配置。
- §5.8：95% occupancy 下 never-inserted key 的结构误命中约 45.3%；实际业务选择到错误 holder 的比例远低于此。二者样本空间不同，不能只引用后一个数字证明索引“几乎不会误命中”。
- §5.7：原型不自动重传失败的更新 batch，后续更新/快照可能修复，但没有确定恢复上界。
- 附录 D 的生产 trace 缺少地理信息，其 region 来自人口比例分配；不是直接测到供应商真实跨区流量。

这些事实决定了本次复现应优先验证算法行为和测量口径，再评价在本机上的收益。原论文的 1.3–14×、4.7× 等结果不能作为这台服务器的性能承诺。

## 7. 固定来源

本地论文与作者源码为主要依据；vllm-ascend 目录没有同时附带完整 upstream vLLM core，因此补充读取并保存了 **vLLM v0.30.0 tag** 的必要接口源码，位于 `evidence/upstream_vllm_v0_30_0/`。下载路径与哈希记录在 `evidence/source_manifest.json`。

在线核对来源为 [vLLM v0.30.0 KV events](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/distributed/kv_events.py)、[DP header 提取](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/generate/base/serving.py)、[vllm-ascend v0.30.0 release](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0) 和 [发布栈反馈](https://github.com/vllm-project/vllm-ascend/issues/20317)。固定 tag 源码用于设计，服务器已安装包仍需通过 preflight 和 smoke 对照确认。
