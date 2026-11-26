# 0.16.0：前缀状态学习与 BF16 内存恢复

后续实机筛查V9可改派数为0，BF16裁图后仍846块，停止本页条件业务试验。当前使用[0.17精确端点与周期状态验证](31_periodic_checkpoints_and_quant_budget.md)，本页保留原设计和判据。

## 1. 结果审核与修正

W8A8 同一 V5/β/计算路径仅从 1238 缩到 846 块，就出现 71.30%→4.35% 命中、0→196 抢占、0.3→103.1s lookup 前等待、296.9→843.9s 时长。这是容量减少足以破坏该业务缓存闭环的强单变量证据；BF16/846 的相似剖面支持容量主导、较慢 prefill 放大。不能再以调 β/λ 为主要修复方向，也不能把容量认定为 BF16 所有差异的唯一原因。

hit50 零改派 612.6s 与冻结原生 610.9s 接近，不支持“active 簿记必然导致约7%退化”。但 +0.3% 不是严格的开销上界；两次运行可能波动，0.15 也包含逐token回调优化。V8 三次改派与28次抢占的直接因果仍未证明，不能由另一轮零改派就认定三次改派触发了全部抢占。

前缀审计证实约50%文本重叠、复用距离6–8请求，不能再说数据天然低共享。旧 completions 字段比较的是**整请求finish早于当前API派发**，不是 prefill 完成或当前实际lookup。因此此前“仅3个完成前驱→普遍未物化→应该等待”归因过强。补充已有记录显示：79/118在API派发前、117/118在实际lookup前已观察到前驱首token。

这也不能反推“共享32K checkpoint必然驻留→目录漏报”。full-attention连续块、Mamba中间checkpoint、末端decode状态是不同证据。源码 `KVCacheCoordinator.get_replay_boundaries()` 为普通请求主要返回 prompt L−1；Scheduler 对已发现的 shared-prefix junction 额外切分保存状态。一个40K前驱已生成首token，不证明其32K分叉的三组状态存在；在途请求还可能已被抢占。`shared_prefix_boundary`也只是单组提示。只有真实共同组事件能产生本项目的 HBM holder。

## 2. 先只读定位到实际实例和阶段

```bash
git pull --ff-only origin main
python -m pip install -e '.[test]'
pytest -q
python scripts/audit_prefix_opportunity.py \
  --config configs/qwen27b_w8a8_dp2_tp4_v8.local.json \
  --journal logs/hit50_passthrough_v0150.jsonl \
  --backend-log logs/hit50_passthrough_v0150.backend.log \
  --output results/27b/hit50_timing_v0160.json
python scripts/audit_prefix_learning.py \
  --config configs/qwen27b_w8a8_dp2_tp4_v8.local.json \
  --journal logs/hit50_passthrough_v0150.jsonl \
  --output results/27b/hit50_learning_screen_v0160.json
```

第一份新增first-token/finish分别在API派发/首次真实lookup之前的共享量，区分任意共享与最长共享，给出前驱rank、当前实际rank、实际cached与单组boundary提示。关联必须通过API/EngineCore epoch、rank、prompt长度和时间顺序；缺证据明确未知。

- 最长共享的已prefill前驱只在另一rank：考虑请求执行位置；不能把其他实例状态算成本地命中。
- 同rank且单组boundary为正、joint cached为零：先看hybrid checkpoint，不按“目录延迟”修宽holder。必要时独立功能epoch开启group trace区分full/Mamba，避免增加正式测量开销。
- 同rank有真实共同组驻留/发布证据而目录为零，才进一步审计发布/摄入时间和键；目前没有这条完整证据。

第二份在旧派发时间线模拟候选的有限metadata，不重跑推理。若 eligible_cross_rank_changes=0，不为这道策略跑业务。若只有少量可改派，也不据此预测收益。旧first-token的未来时间只描述旧执行，不能当等待策略的反事实预测。

## 3. 已实施：默认关闭的 V9 前缀学习亲和

`KVCOMPASS_PREFIX_LEARNING=off|observe|active`，开启时必须显式设置实际公共block对齐。仅支持API内active、V5的legacy/exact/共享β/first_token、已识别hybrid组；与V8/V7、passthrough、CPU/migration等实验不叠加。原配置与fingerprint不变，模型/权重/算子/缓存张量/安装源码不改。

它补充的是“共同checkpoint尚不可见时的执行位置线索”，属于本项目hybrid扩展，不是原论文已实现的前缀命中：

1. 仅在所有真实 joint matches 都为0时介入。有真实缓存仍用原V5评分。
2. 只查当前尚在途、**已观察到首token**的前驱；按真实已渲染token的namespace+SHA256对齐前缀匹配，至少4个block。不等整请求finish，不新增sleep、内部生成或请求合并。
3. 候选rank在原生score、waiting、inflight、KV usage四项均不高于原生所选rank时，才允许改变位置；实际多为负载打平时选择同文档实例。条件不满足就保留原生，不放宽守卫求命中。
4. cache_claim_tokens始终0，真实 matches/belief/索引均不因线索改写，仍预留完整冷prefill工作。请求由原selector登记一次，原rank恢复、abort/finish结算不变。
5. 线索最多256个请求，每个最多512个签名，仅存摘要；独立TTL、有界淘汰，finish/abort/send失败移除。它不是KV pin，不承诺源请求的中间checkpoint仍在。

目的是让后续请求有机会在同一实例发现/学习已有full前缀的Mamba junction，随后依靠真实发布和真实命中闭环。若数据只有首次分叉对而没有后续复用，或压力守卫没有允许的候选，仍可能没有收益。observe只记录候选；all-cold路径保留原生，不能冒充原V5控制。active也需先过下面的真实状态验证。

## 4. 先五请求功能验证，再决定一次hit50业务候选

仅当只读screen显示存在可改派机会，使用W8A8/1238池的独立新epoch；旧缩池、BF16、passthrough条件全部退出。恢复原graph、maxlen262144/batch4096/seq128/利用率0.9，保持原事件/retention/replacement/trace。

```bash
export MODEL_PATH=/softwarePlatform/models_directory/Qwen3.8-27B-w8a8/
export QUANTIZATION=ascend DP_SIZE=2 TP_SIZE=4
unset NUM_GPU_BLOCKS_OVERRIDE COMPILATION_CONFIG
export KVCOMPASS_ACTIVE_PASSTHROUGH=0 KVCOMPASS_PREFIX_AUDIT_ALIGNMENT=0
export KVCOMPASS_PREFIX_LEARNING=active KVCOMPASS_PREFIX_LEARNING_ALIGNMENT=896
export KVCOMPASS_HYBRID_RETENTION=semantic KVCOMPASS_CACHE_REPLACEMENT=native
export KVCOMPASS_TRACE_CACHE_LOOKUPS=1 KVCOMPASS_TRACE_CACHE_GROUPS=0 KVCOMPASS_TRACE_CHECKPOINTS=0
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/qwen27b_dp2_tp4_v5.local.json"
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/learning_functional_v0160.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/learning_functional_v0160.status.json"
setsid nohup bash scripts/serve_active.sh > logs/learning_functional_v0160.backend.log 2>&1 < /dev/null &
```

确认真实pool回到1238，实际geometry仍896，未留disable marker。以下仅功能诊断，不是正式warmup或AISBench替代：

```bash
python scripts/smoke_prefix_learning.py \
  --config configs/qwen27b_dp2_tp4_v5.local.json \
  --layout-log logs/learning_functional_v0160.backend.log \
  --journal logs/learning_functional_v0160.jsonl \
  --status-file logs/learning_functional_v0160.status.json \
  --output results/27b/learning_functional_v0160.json
```

A在rank1、无关D在rank0同时生成512token，观察两者首token后请求B；B必须真的通过无缓存主张的学习亲和到rank1。C必须真实复用新junction（client+EngineCore cached双验），最后将同一C强制发到冷rank0比对确定性单token文本摘要。总共5请求，完整流/真实usage/唯一派发/计数和线索结清都检查。文本一致信号不代替带标注任务精度。

若压力打平窗口不足、背景过早结束或C没有真实命中，保留失败记录并反馈，不自动重试、不放宽guard、不开始业务。功能通过后另一次完整重启，新log/status，才用**现有AISBench原hit50/原顺序/512/C64/warmup0/一次尝试**执行一个V9 trial，客户端直连2411；冻结native/V5/V8不重跑。功能缓存不能带入业务。报告TTFT/TPOT/E2E全部分位与输出吞吐、抢占/实际命中/候选来源/改派压力及所有计数。

## 5. BF16现在只做一次graph裁剪启动检查

容量因果已有证据，不再跑同配置普通配对。使用归档t02实际backend log为BF16_REFERENCE_LOG，原基线和输出保留。先恢复BF16实际权重路径、原maxlen/batch/seq/内存参数；脚本拒绝量化、override和混改资源参数，只将capture sizes改为1..32的原子集，保留FULL_DECODE_ONLY：

```bash
export MODEL_PATH=/softwarePlatform/models_directory/Qwen3.8-27B/
unset QUANTIZATION NUM_GPU_BLOCKS_OVERRIDE
export DP_SIZE=2 TP_SIZE=4
export MAX_MODEL_LEN=262144 MAX_NUM_BATCHED_TOKENS=4096 MAX_NUM_SEQS=128 GPU_MEMORY_UTILIZATION=0.9
setsid nohup bash scripts/serve_bf16_capacity_probe.sh > logs/bf16_graph32_v0160.backend.log 2>&1 < /dev/null &
```

该脚本不发生成/预热/校准/压测请求。核对加载的确是BF16权重（不能只凭KV dtype判断）、权重占用未变，两个rank都输出有效capacity后：

```bash
python scripts/audit_pool_control.py \
  --reference-log "$BF16_REFERENCE_LOG" \
  --candidate-log logs/bf16_graph32_v0160.backend.log \
  --workers 2 --target-blocks 1238 \
  --output results/27b/bf16_graph32_budget_v0160.json
```

`passed`仅代表cache geometry兼容、epoch独立，**不是池已恢复或性能成功**。报告actual_blocks、growth_blocks、target_reached以及每NPU到目标的额外bytes。846补回1238约需5.36GiB/NPU；目前只知道846失败、1238成功，精确临界点未知。裁图是否增加KV池取决于实际分配顺序与profile，可能完全不增加，不能强制override超分配。

若仍846或增量不足，反馈读数后再决定资源方案，不继续按相同条件压测。若池明显恢复，再决定一次hit80候选；graph范围缩小可能使大batch decode回退，必须测TPOT。新backend条件若要分离KVCompass额外收益，仅建立一次同条件native R0，原t02不覆盖。单独降MAX_NUM_SEQS属于下一项独立资源实验，客户端仍C64，不能保证更短排队；不与graph同时改。

## 6. 论文目标与本轮反馈

原论文包含14-worker三洲实机与更大规模模拟，Llama/full-attention、WAN/CPU tier/副本机制和本机两实例hybrid不同。文中的1.3–14× P99 TTFT、最高4.7×吞吐是各自基线/负载上的结果；本机80% W8A8约2.45×吞吐、P99 TTFT约1.40×改善可作为当前结果，不能冒充相同论文实验。当前优先恢复50%的**真实共同缓存和可控长尾**，再谈扩展；索引微秒优化不能修复100秒排队。CPU/DRAM张量搬运仍未实现，不通过配置开关虚构该能力。

本轮最小反馈：两项旧日志只读审计的摘要（长共享的rank/阶段/边界、eligible_cross_rank_changes）；BF16 graph32实际块数/内存缺口；如资格满足，再给功能probe及一个hit50候选的完整结果。0.15零改派与缩池诊断不重跑，原生基线全部固定。原始日志、签名、机器配置和生成报告留服务器，不提交仓库。
