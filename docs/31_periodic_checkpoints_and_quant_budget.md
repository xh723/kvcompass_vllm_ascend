# 0.17.0：精确重放边界、周期状态保留与 KV 量化预算

## 1. 这轮结果支持什么

0.16 的只读筛查没有可安全跨 rank 改派的请求，因此不跑 V9/AISBench是正确的退出路径。32 个已经同实例、前驱已观察到首 token、单组边界为正的请求仍然 joint cached=0，说明仅改变路由位置不能解决这批未命中。首 token 不是中间/末端 Mamba checkpoint 的存活证明，单组提示也不是三组 Mamba 状态的发布证明；目前不能据此断言事件摄入延迟或后端状态生成有 bug。

hit50 118/118 的共享深度接近前驱末端，纠正了“hit50 只有中间分叉、hit80 才有末端重放”的粗略分类。但 98.8%/99% 比例不足以证明它们共享**相同的可重放状态边界**。普通非推测请求的 coarse 重放端点为 `floor((L_predecessor−1)/B)*B`。B=896 时：

| 前驱 L | 最长共享 S | 重放端点 | 结论 |
| --- | --- | --- | --- |
| 40,755 | 40,320 | 40,320 | 恰好等于可重放端点；未命中应查该端点的三组发布/撤销/抢占 |
| 41,217 | 40,320 | 41,216 | 共享比例仍为97.8%，但比端点少一个块；不能假设对应 Mamba 状态存在 |

当前源码 `retention=0` 只保留重放端点和已知 junction；普通 prefill 分块产生但未被保留的状态不能服务首次未知分叉。真正的 hit50 根因已经收窄到**共享位置所需的联合状态未能复用**，而非文本共享少或单纯位置错。究竟是共享位置不同、状态未保留还是已撤销，仍需下面的精确边界与功能证据。服务器补充中32请求/33前驱的分母不同，审计按唯一request与并列前驱分别报告，避免混计。

BF16裁剪graph后仍为846块，未改变容量。W8A8成功条件只将池1238→846就出现命中71.3%→4.35%、抢占0→196、lookup前等待0.3→103.1s，是容量不足**足以破坏该业务闭环**的强证据；BF16本身还有较慢的prefill，不能认定容量是全部差异的唯一原因。1238是成功参照条件，不是保证BF16收益的数学阈值。846→1238在相同geometry下每worker差5,754,585,088 bytes，即5.75 GB / **5.36 GiB**。

## 2. 先只读补齐精确端点（无新 trial）

```bash
git pull --ff-only origin main
python -m pip install -e '.[test]'
pytest -q
python scripts/audit_prefix_opportunity.py \
  --config configs/qwen27b_w8a8_dp2_tp4_v8.local.json \
  --journal logs/hit50_passthrough_v0150.jsonl \
  --backend-log logs/hit50_passthrough_v0150.backend.log \
  --output results/27b/hit50_replay_geometry_v0170.json
```

沿用0.16实际配置和旧文件路径，替换示例名即可。新增 `coarse_replay_geometry`：按请求去重统计任一最佳前驱是否与S**精确同端点**；另统计实际派发同rank、前驱首token已观察且首次lookup仍为0的子集。每个最佳前驱附prompt长度、精确端点、S−端点。多个并列前驱不计成多个请求。没有该rank/时间证据不纳入子集；本计算仅适用于当前非推测coarse配置。

- 若大量零命中恰好位于同端点：优先核对端点三组hash是否发布、何时撤销；不能把周期保留当成已确认修复。
- 若零命中多在端点之前：周期状态保留可为首次未知分叉提供较短但真实的resume位置。
- 两种情况都不能靠把full组提示写进joint目录解决。不会在引擎不可复用时虚报holder，也不新增推理重试。

## 3. 已实施的独立候选：恢复显式周期 retention

新增 `KVCOMPASS_HYBRID_RETENTION=resolved`，必须显式设置正整数 `PREFIX_CACHE_RETENTION_INTERVAL`。原 `observe` 默认和 `semantic=0` 路径不变；默认V5配置指纹不变。启动器把该值传给真实 `--prefix-cache-retention-interval`，缺该参数则拒绝启动。桥接在实际绑定方法的原8项AST契约通过后，才将coordinator的失效None恢复为**configured=resolved的同一正值**；不改vLLM安装文件、不改解析后的配置、不绕过guard。

本候选限定full+Mamba、非推测、无connector、align、公共coarse block/hash、无fine-grained/internal-prefill-checkpoint，且不叠加V9/替换实验。正值启用源码既有的“周期端点 + 重放端点 + 已知junction”保留掩码。它不改变NPU张量/算子/SSM精度，不创建未物化槽位，不强制新的prefill切分，不pin缓存；所有空闲块仍可分配。周期位置未恰好成为实际chunk端点时也不保证产生状态，所以先做真实功能门。

为当前B=896、budget4096，单请求普通对齐chunk为3584；保守首候选每4个chunk保留一次，即14336。它是稀疏候选，不做参数搜索，不能保证最佳或保证收益。40K prompt通常新增至多两个周期位置、每个三组Mamba状态；保留状态会增加缓存工作集，可能损害hit80/压力下的容量，不能全局上线。

```bash
python scripts/plan_periodic_checkpoints.py \
  --layout-log logs/hit50_passthrough_v0150.backend.log --workers 2 \
  --output results/27b/periodic_plan_v0170.json
```

`retention_interval` 必须取实际输出，不照抄896/14336到其他模型。rank layout不同、非coarse布局均拒绝。原W8A8 hit80已获益的V5/semantic0保持原条件。

## 4. 一个独立功能 epoch，先检查首个分叉

保持已验收W8A8实际权重、DP2×TP4、maxlen262144/batch4096/seq128/util0.9、原graph；退出缩池/BF16/V7/V8/V9实验，停止旧后端后用新log/status。先设置上一轮已验收的MODEL_PATH和V5共享β配置。

```bash
: "${MODEL_PATH:?Set the validated W8A8 weight directory}"
export QUANTIZATION=ascend DP_SIZE=2 TP_SIZE=4
export MAX_MODEL_LEN=262144 MAX_NUM_BATCHED_TOKENS=4096 MAX_NUM_SEQS=128 GPU_MEMORY_UTILIZATION=0.9
unset NUM_GPU_BLOCKS_OVERRIDE COMPILATION_CONFIG VLLM_PREFIX_CACHE_RETENTION_INTERVAL
export KVCOMPASS_ACTIVE_PASSTHROUGH=0 KVCOMPASS_PREFIX_AUDIT_ALIGNMENT=0
export KVCOMPASS_PREFIX_LEARNING=off KVCOMPASS_PREFIX_LEARNING_ALIGNMENT=0
export KVCOMPASS_HYBRID_RETENTION=resolved KVCOMPASS_CACHE_REPLACEMENT=native
export PREFIX_CACHE_RETENTION_INTERVAL="$(python -c 'import json; print(json.load(open("results/27b/periodic_plan_v0170.json"))["retention_interval"])')"
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_TRACE_CACHE_LOOKUPS=1 KVCOMPASS_TRACE_CACHE_GROUPS=1 KVCOMPASS_TRACE_CHECKPOINTS=1
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/qwen27b_dp2_tp4_v5.local.json"
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/periodic_functional_v0170.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/periodic_functional_v0170.status.json"
setsid nohup bash scripts/serve_shadow.sh > logs/periodic_functional_v0170.backend.log 2>&1 < /dev/null &
```

确认两个rank configured/resolved/effective_after均等于规划值，applied=true或安装已正确honor，原layout/pool仍为预期。guard拒绝即保留错误，不运行功能生成。独占空闲后端执行两种分叉形状，每种1个新family/5请求，功能输出512：

```bash
python scripts/probe_hybrid_checkpoint.py \
  --workers 2 --rank 1 --cold-reference-rank 0 --families 1 \
  --junction-tokens 35000 --suffix-blocks 0 --tail-tokens 435 \
  --require-periodic-first-fork \
  --layout-log logs/periodic_functional_v0170.backend.log \
  --journal logs/periodic_functional_v0170.jsonl \
  --status-file logs/periodic_functional_v0170.status.json \
  --output results/27b/periodic_near_tail_v0170.json
python scripts/probe_hybrid_checkpoint.py \
  --workers 2 --rank 1 --cold-reference-rank 0 --families 1 \
  --junction-tokens 35000 --suffix-blocks 8 --tail-tokens 435 \
  --require-periodic-first-fork \
  --layout-log logs/periodic_functional_v0170.backend.log \
  --journal logs/periodic_functional_v0170.jsonl \
  --status-file logs/periodic_functional_v0170.status.json \
  --output results/27b/periodic_interior_v0170.json
```

每次A冷→相同A重放→首次分叉B→再次分叉C→另一rank冷B。near-tail检查共享位置恰好等于前驱coarse重放端点，interior检查未知分叉前是否有周期状态。两者均使用分数tail，补齐旧L mod B=1探针的局限。内部junction会避开普通chunk边界，取脚本输出为准。

必须 `protocol_valid=true` 和 **`first_fork_gate.passed=true`**：A实际冷、replay端点命中、B首个分叉真实cached至少达到`floor(junction/interval)*interval`且client/EngineCore一致、C仍有真实命中、冷B为0、B/冷B确定性文本摘要一致、唯一派发与计数结清，无observer/journal错误。原 `mechanism_recovered` 是旧“C精确学到junction”的门，周期候选允许真实较短resume，不能用旧字段替代本门。B=0或文本不一致即停止，不降阈值、不直接跑业务。文本一致是功能信号，正式业务精度还需原任务标注评测。

若near-tail通过、interior失败，说明当前实际chunk未生成/发布规划周期状态，应看trace槽位/掩码，不能声称周期桥接成功等于收益。若旧真实零命中绝大多数属于exact endpoint，而串行near-tail已成功，下一步是在同类实际请求的group发布/撤销路径定位压力时序；不假定新周期候选一定解决它们。

## 5. 功能通过后才决定 hit50 正式对照

两功能门通过且精确端点审计显示该候选有适用空间后，使用原AISBench/原hit50文件和顺序、512输出/C64/warmup0、一次尝试。每臂完整重启且新epoch，恢复正式trace=(lookup1,group0,checkpoint0)，不把功能缓存带入正式业务。

只新增两臂：R0=**新周期retention + shadow原生selector**；R1=相同周期retention + V5 active。原固定A0不重跑/不替换：R0 vs旧A0测后端状态保留改变的组合影响；R1 vs R0才测在新后端条件下KVCompass选路增量；R1 vs旧A0是整体方案收益。这里R0是新后端策略的一次控制，不能拿旧retention0 A0冒充相同条件。仅代码版本变化继续复用它，不反复新建基线。

若R0恢复实际命中而R1无额外收益，登记“后端保留获益，路由增量不足”；不能把R0的效果全部归于KVCompass。若两臂都未恢复命中，停止β/λ/gate搜索。反馈AISBench TTFT/TPOT/E2E全部分位、OutputTokenThroughput、完成/失败、真实cached/claim兑现、API→lookup、实际池/峰值usage/抢占、计数结清。无SLO阈值不虚构SLO goodput。hit80不做本候选常规回归，除非计划替换其配置。

## 6. BF16：KV量化可研究，但不是910B4上的即用开关

若不改变实际容量/工作集/缓存驻留或执行排队，继续仅调路由参数不可能补回被替换的状态。**这不等于所有代码迭代都无效**：压缩、真正的hybrid offload/恢复、减少工作集占用都改变前提。减小engine max_num_seqs只限制进入running的数量，不增加池，客户端C64仍会排队；不能保证总TTFT下降。

需要区分全注意力K/V和Mamba卷积/递归状态。当前ModelSlim C8类面向attention，Mamba的[bf16,fp32]不会自动随K/V变int8。不能按“KV8bit→整个hybrid池减半→blocks翻倍”估算，也不能按full层数占1/4就认为只可节省1/4内存。

```bash
python scripts/audit_kv_quant_budget.py \
  --layout-log logs/27b_bf16_dp2_tp4.backend.log --workers 2 \
  --target-blocks 1238 --output results/27b/bf16_attention8_budget_v0170.json
```

使用实际BF16启动日志路径。工具只读实际page/layers/Mamba rawstate，在**保持当前896块长**的限定下：attention page减半但保持Mamba padding，可能仍846块；即使乐观去掉Mamba padding，917504→801792 page下约968块，未达到相同geometry的1238参照。它不计算量化scale额外开销，不证明后端支持，不设置任何dtype。

实际量化后可能重新规划更大的物理block，减少同样41K上下文的full页数，从而改善group-aware容量。因此固定geometry预算不能作为“KV量化无效”的结论；启动后必须重新读取各group block/page/state dtype并按**相同上下文的nominal_concurrency**比较。geometry改变后不能继续用1238块作为阈值，必须重建namespace/目录/校准。

已核对的[官方Qwen3.8 v0.30教程](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/Qwen3.8-27B.html)明确：其W8A8C8-MXFP8/QFA路径只支持950PR/950DT，且需要对应C8权重与block约束。**不能在910B4/BF16上直接添加 `--kv-cache-dtype mxfp8`**。本地v0.30 attention后端的普通静态GQA C8也要求匹配量化配置/scale，纯BF16目录加int8参数不能视为已适配。已检查的TurboQuant后端是MLA/SFA/DSA特定结构，不能直接套到当前GQA混合模型。量化元数据与导出参考[官方量化指南](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/quantization.html)。

建议开发顺序：先确认910B4上Qwen GQA的int8 attention写入/读取/反量化kernel和ModelSlim scale格式；再单独验证BF16权重+C8 attention的可运行性、真实geometry/容量、冷输出和长文档标注精度；容量/精度成立后再做新量化native控制与相同量化KVCompass对照。若不支持，hybrid checkpoint压缩/CPU offload需要TP各rank一致的真实copy/codec/完成事件与resume，属于独立后端开发，不是Python cast补丁。Mamba FP32递归状态直接降为BF16改变数值行为，必须独立长上下文精度验证，不能为腾内存静默启用。

本版本没有实现或宣称已实现上述NPU量化kernel，没有修改BF16权重或SSM精度。当前最短可检验路径是先解决hit50联合状态保留证据；BF16停止同容量重复收益测试，进入实际可行的内存格式/硬件支持评估。
