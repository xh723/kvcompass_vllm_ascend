# 0.15.0：50% 无收益的断点与 BF16 容量因果对照

后续：两诊断已执行。缩池复现容量瓶颈；前缀约50%共享，但“前驱finish少”不能推断prefill未完成，也不能由首token推断中间Mamba checkpoint驻留。当前执行 [0.16计划](30_prefix_learning_and_bf16_budget.md)，本页保留实验定义，不重跑两诊断。

## 1. 本轮审核

服务器汇总的请求数×512/耗时与吞吐吻合；平均 TTFT+511×TPOT 与 E2E 一致。原始产物留服务器，开发端没有直接读取完整 trial，也没有代跑 NPU。

| 同条件新候选对冻结 native | 输出吞吐 | TTFT P99 | E2E P99 | 真实 token 命中 | 抢占 |
| --- | ---: | ---: | ---: | --- | --- |
| W8A8 hit50 V8 | −6.7% | +38.9% | +26.3% | 7.24%→7.59% | 0→28 |
| BF16 hit80 V5 | −4.3% | +9.6% | +5.4% | 6.11%→3.44% | 318→227 |

V8 没有达到防退化目的。此前零缓存优势改派确实存在，但阻断后仍退化，不能继续把它当成唯一根因。反过来，230/233 回退也不能证明 active 簿记造成了 7.2% 时长增加：选路合计约 0.37s，而总时长相差约 44s；输出回调、事件消费、flush 和时序扰动尚未被单独测量。三个改派仍可改变后续队列/缓存，接近容量边界时小扰动可能放大，不能凭请求数少排除。现有聚合抢占计数没有时序，不能断言发生在改派之前或之后。

用户已更正三次成本口径：旧表是按 rank 排列的 queue_ms，非 candidate/native 成本；真实 unpriced net saving 为 +137/+4841/+328ms，均通过 V8 设计条件。未发现该 gate 的实现矛盾。两次净优势很小，相对 4.6–4.8s 的额外队列估计并不稳健；本轮不再以调阈值代替根因验证。

hit50 旧 V5 的 229 个已分类请求中 221 全冷，8 个声明仅 1 个兑现。当前是“少有共同驻留状态 + 排队/压力 + 模型估算误差”的组合，尚不能把目录全冷等同于文本天然无共享。文件标签 50% 不是当前实际渲染 token、checkpoint 和驻留条件下的命中率保证。需要实际 token 的共享深度与完成顺序，才能决定是缺共享、缺状态物化，还是缺驻留。

BF16 已有两次独立 native/V5 配对，方向一致（V5 时长 +6.9%/+4.5%，声明均不兑现），当前配置下无收益的判断更稳固。新增冻结基线为 `outputs/hit80_27b_bf16_dp2tp4_native_t02/`，不要求再次跑 BF16 native。

## 2. BF16：容量是主要候选，仍需与计算速度分开

布局、KV dtype、page、retention 和 trace 已逐项确认一致；不能归因于“BF16 把 KV dtype 也变大”或不同混合架构。池从 W8A8 的 1238 块降为 846（−31.7%），单 rank 无共享名义容量约 23→16；BF16 自身 native 已有 318 次抢占。V5 API→lookup p50=132.8s、7 次声明全部落空，与驻留窗口不够吻合。

但两种权重同时改变了可用内存和计算：BF16 β=0.15296，比 W8A8 0.12991 高约 17.7%，会拉长冷 prefill 与等待，进一步改变驻留窗口。它不是纯内存对照。TPOT 也受混合阶段影响，不能把所有 BF16 算子一概判慢；W8A8 native 的平均 TPOT 反而高于本次 BF16 native。

同一 uniform-page 布局中，最大组 16 层×917504B=14680064B/池块。补回 1238−846=392 块约需 **5.36GiB/NPU**，不是整机总计。仅缩短 max_model_len 并不保证释放这部分内存；提高利用率或裁剪 graph 能释放多少必须以实际 pool 为准。不要直接对 BF16 强制 override=1238 来制造超出可用内存的池。

## 3. 代码已实施的控制与优化

- `KVCOMPASS_ACTIVE_PASSTHROUGH=1`：完整 active 的查索引、评分、准入、按实际 rank 预留、首 token/finish/abort 结算和日志仍运行；强制不设置请求 rank，原 selector 一次派发。状态/start 明确标记，另记 candidate_override_rank；这与不建立 active 预留的 shadow 不同。默认 0，旧 V5/V8 配置指纹不变。
- 有界 observer wall-time 汇总：before_select/dispatched/outputs/abort/flush 的 calls/total/max，以及 metrics 周期唤醒延迟。无逐 token 计时日志、无 NPU 同步。嵌套项不能重复求和，wall time 不能冒充独占 CPU 时间。
- 只有 native 的 finished_requests 改变在途计数，所以非终止输出帧不再逐 token 复制各 rank 在途向量；仍观察实际 token 数、首次 token、错误与反馈。固定原生方法生命周期有回归覆盖，不把该微优化预先当作 7% 性能修复。
- preemption counter 初次值/变化写入 journal，缺失不当零，reset 不当负抢占。给出 scrape 区间内的计数变化与改派先后界限，不冒充逐事件时间或因果证明。
- `KVCOMPASS_PREFIX_AUDIT_ALIGNMENT=896`：仅允许 active passthrough 诊断；对真实已渲染 token 的每个对齐前缀做 namespace+SHA256 累积签名，排除最后 logits 位置，最多 512 个。正文/token IDs 不写入，签名仍按敏感 metadata 留服务器。默认 0；不改数据，不额外 tokenize，不把签名写进缓存目录或用来选路。
- `NUM_GPU_BLOCKS_OVERRIDE=846`：启动脚本显式传递 vLLM 已有选项，检查正整数和安装 CLI 支持；默认不传。容量审核器检查真实布局和实际缩池，不能仅信命令已加参数。

## 4. 先审核旧 V8，再只跑一个 hit50 原生派发诊断

```bash
git pull --ff-only origin main
python -m pip install -e '.[test]'
pytest -q
```

先以现有 V8 配置、journal 和归档 final status 执行 `audit_execution_path.py`。下面 V8_STATUS 必须指向该 trial 的真实归档文件，不能使用当前 BF16 status：

```bash
python scripts/audit_execution_path.py \
  --config configs/qwen27b_w8a8_dp2_tp4_v8.local.json \
  --journal logs/hit50_27b_dp2tp4_v8_t01.jsonl \
  --status "$V8_STATUS" \
  --output results/27b/hit50_v8_execution_audit_v0150.json
```

它重算每次实际 V8 override 的 net saving、核对上报算术/实际 rank/最终真实 cached，检查 native 回退预览是否一致、唯一 dispatch/finish 与结清。旧报告缺 timing/preemption timeline 时明确 unavailable；不要求为缺历史记录重跑 V8。

新诊断沿用 W8A8 DP2×TP4 原部署、原 V8 配置、semantic retention、native 替换，lookup=1/group=0/checkpoint=0、原 maxlen/graph/batch/seq。完整重启后启动，设置新 log/status 路径：

```bash
export MODEL_PATH=/softwarePlatform/models_directory/Qwen3.8-27B-w8a8/
export QUANTIZATION=ascend
export DP_SIZE=2 TP_SIZE=4
unset NUM_GPU_BLOCKS_OVERRIDE
export KVCOMPASS_ACTIVE_PASSTHROUGH=1
export KVCOMPASS_PREFIX_AUDIT_ALIGNMENT=896
export KVCOMPASS_HYBRID_RETENTION=semantic KVCOMPASS_CACHE_REPLACEMENT=native
export KVCOMPASS_TRACE_CACHE_LOOKUPS=1 KVCOMPASS_TRACE_CACHE_GROUPS=0 KVCOMPASS_TRACE_CHECKPOINTS=0
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/qwen27b_w8a8_dp2_tp4_v8.local.json"
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/hit50_passthrough_v0150.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/hit50_passthrough_v0150.status.json"
setsid nohup bash scripts/serve_active.sh > logs/hit50_passthrough_v0150.backend.log 2>&1 < /dev/null &
```

用现有 AISBench 工具、原 hit50 文件/顺序、512/C64/warmup=0/一次尝试/DP2，期间不跑 smoke 或预热。保留新配置下的完整指标，但它是**诊断臂**，包含前缀签名计算，不能将与旧 trial 的差值全部归为旧 active 开销或正收益。

```bash
python scripts/audit_execution_path.py \
  --config configs/qwen27b_w8a8_dp2_tp4_v8.local.json \
  --journal logs/hit50_passthrough_v0150.jsonl \
  --status logs/hit50_passthrough_v0150.status.json --require-passthrough \
  --output results/27b/hit50_passthrough_execution_v0150.json
python scripts/audit_prefix_opportunity.py \
  --config configs/qwen27b_w8a8_dp2_tp4_v8.local.json \
  --journal logs/hit50_passthrough_v0150.jsonl \
  --output results/27b/hit50_prefix_opportunity_v0150.json
```

判定顺序：

1. 必须 active_selected=0、actual rank/原生预览一致、计数全结清。审核不通过先修代码，不解释性能。
2. 若真实对齐前缀重叠也很少，则这批流量没有足够缓存路由机会，使用原生；不能靠 gate 或把目录判宽达到目标命中。
3. 若有大量共享，但主要前驱尚未完成，则关注并发重复冷 prefill/状态尚未物化，不能把未完成签名当成热缓存。它为后续请求合并/等待完成策略提供依据，本轮不盲目增加排队。
4. 若已有完成前驱的长共享而共同目录几乎为零，结合现有 engine lookup 审核：短诊断再区分 full 有/Mamba 无（checkpoint 端点学习/保留）和各组均无（驻留/替换）。仅在此分支考虑已实现的 reuse_priority 候选，不把它的后端收益归为路由收益。
5. 若零改派仍发生大量抢占，能排除“本次 active override 是必要条件”，不能仅由此证明 CPU 簿记造成；查看 observer timings、loop lag、逐 rank 工作量与抢占区间。若开销证据不足，保留时序/方差边界，不凭一份冻结 A0 提供虚假的置信区间。

前缀报告给出“历史到达”和“历史已完成”的无驱逐对齐共享量与请求距离，**不是实际驻留、Mamba 可复用上界或性能预测**。观察不完整时 unavailable 单列，不能当全冷。已有 W8A8 native/V5/V8 全部固定，不再要求跑一次 A0。

## 5. 一个 W8A8 容量单变量对照

保持 W8A8 权重、DP2×TP4、V5 配置/beta=0.12991、原输入/512/C64、原 graph/maxlen/seq、semantic/native/trace 条件不变；只将池限为 BF16 实测的 846 块。它用于回答“容量减小本身能否使已有效的 W8A8 缓存循环崩塌”，不等同于 BF16，也不宣称路由收益。

完整重启，沿用上一节 W8A8 部署变量，替换以下字段，并使用新的日志/状态：

```bash
export NUM_GPU_BLOCKS_OVERRIDE=846
export KVCOMPASS_ACTIVE_PASSTHROUGH=0 KVCOMPASS_PREFIX_AUDIT_ALIGNMENT=0
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/qwen27b_dp2_tp4_v5.local.json"
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/hit80_w8_pool846_v0150.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/hit80_w8_pool846_v0150.status.json"
setsid nohup bash scripts/serve_active.sh > logs/hit80_w8_pool846_v0150.backend.log 2>&1 < /dev/null &
```

先用冻结 W8A8 V5 的真实 backend log 为 W8_REFERENCE_LOG，检查启动的两个 rank 确实 846，布局、retention、替换和 trace 未变，且 epoch 独立：

```bash
python scripts/audit_pool_control.py \
  --reference-log "$W8_REFERENCE_LOG" \
  --candidate-log logs/hit80_w8_pool846_v0150.backend.log \
  --workers 2 --expected-blocks 846 \
  --output results/27b/hit80_pool846_layout_v0150.json
```

仅通过后运行原 hit80 AISBench 一次；前后保存 metrics，沿用 `audit_cache_pressure.py --workers 2` 关联 layout/journal/status/实际 lookup。只与原 **W8A8 V5/1238** 比较容量敏感性；不拿 capped V5 对 uncapped native 宣称路由收益，也不要求为这个机制对照重跑 native。

- 若 W8A8/846 同样命中崩塌、等待/抢占增多，表明缩池足以在相同 W8A8 计算路径下破坏收益；BF16 较慢 prefill 还可能进一步放大，但不能说其唯一根因已被证明。
- 若 W8A8/846 仍高命中而 BF16/846 无命中，则容量大小不足以独立解释。再比较真实输入/token签名、请求阶段占用、计算与等待、首次 lookup 的 full/Mamba 分化；不继续把 31.7% 容量差当成完整答案。

## 6. BF16 的修复分支与停止条件

若容量对照支持驻留瓶颈，优先释放内存，保持客户端 C64。可先做**仅启动/容量检查**：BF16、unset QUANTIZATION/NUM_GPU_BLOCKS_OVERRIDE、DP2/TP4、其他参数不变，只把 COMPILATION_CONFIG 的 capture sizes 从原列表裁到 `[1,4,8,12,16,24,32]`、保留 FULL_DECODE_ONLY，读取实际 num_blocks 和启动日志。超过捕获范围的 decode 可能回退，不能只看池变大就认定性能提升。

只有实际池增长后才决定是否值得跑业务；若释放空间不足，先反馈实际块数，不批量试参数。单独限制 engine MAX_NUM_SEQS 可减少抢占、留缓存余量，但客户端仍 C64，API→lookup/总等待也可能更长，不能称其必然降低排队。graph 和 seq 不能同时改；新 backend 条件若要报告额外路由收益，需同条件的原生参照建立一次，旧 BF16 native_t02 保留。

若无法在精度/硬件约束下保留足够状态，就接受此 C64 BF16 条件无路由收益；持久 CPU/offload 需要完整 hybrid/TP 状态搬运和精度验收，当前实现没有这项能力，不能仅设置 cpu_enabled 冒充。相对自身 native 的收益是目标，不承诺 BF16 绝对吞吐追平 9B 或 W8A8。

本轮不再跑普通 BF16 native/V5 配对，不重跑 80% W8A8 已有效 V5，也不扫 β/λ。优先反馈：旧 V8 算术/实际缓存审核、hit50 零改派+前缀机会两份审核、W8A8/846 的真实池/命中/声明兑现/首次 lookup/抢占和 AISBench 完整指标。原始日志、签名、机器配置和生成报告全部留服务器，不提交到仓库。
