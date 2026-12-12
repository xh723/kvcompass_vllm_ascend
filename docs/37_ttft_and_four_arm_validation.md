# 0.30 首 token 调度与四臂性能验证

本轮先读第 4 节，按实际驻留证据选择报价审核模式。第 1 节的默认命令用于要求出现 SSD 报价的场景。

适用于单机 vLLM / vllm-ascend 0.30、legacy 评分、可选 AscendStoreConnector + MemCache + DirStore。沿用服务器的 AISBench 和有序数据。现有测试轮次继续用原提交，避免在正在使用的 editable 安装目录切分支或重装。新一轮另开独立环境，或等当前轮次结束再升级。探针和性能测试分别启动。

## 1. 只读复核已有 A3 日志

在新代码环境使用该轮原始绑定 JSON、同一 API epoch 的完整 journal。若使用环境变量覆盖配置，复核时需还原同样的有效配置。不要拿新模式的配置复核历史日志。

```bash
python -m pip install -e .
python scripts/audit_tier_pricing.py --config "$A3CFG" \
  --journal "$A3RUN/kvcompass.journal.jsonl" --output "$A3RUN/ssd-pricing.json"
python scripts/analyze_router_log.py --log "$A3RUN/kvcompass.journal.jsonl" \
  --output "$A3RUN/profile-ttft.json"
```

* `audit_tier_pricing` 校验身份、分层长度、置信度折算、DRAM 费用、SSD 线性项和一次固定费，逐 rank 重算含 λ 的评分。检查 `passed`、`errors`、`verified_requests`、`excluded` 与 `quotes.ssd_linear_positive`。仅有 `reload_ms > 0` 时，非零值也可能来自固定费或 DRAM。
* 固定已选切点、排队、置信度、λ、SSD 固定费，仅去掉 γ_ssd 线性项。看 `strict_best_rank_flips` 与 `tied_best_rank_comparisons`。普通改派和合流分别看 `redirect`、`coalesced` 的 `strict_flips_vs_native`、`gain_sign_flips` 和 `nonpositive_unpriced_gain`，对应含 λ 的候选与原生相对排序翻转、去 λ 后净节省变号、当前预计净节省非正。历史快照缺少全部可用性掩码与未选切点。翻转只能说明固定快照上的评分敏感性，无法给出重新执行时的实际改派次数和性能变化。
* `profile-ttft.json` 的 `tier_routing` 下核对 `placement`、`no_preview_reasons`、`by_outcome`、`paired_mixed_confusion` 和 `coalescing`。对照 `coalescing_local_shortfall_tokens` 和 `coalescing_total_shortfall_tokens` 的缺口。前者只减 HBM，后者减 HBM 加外层。两者各自只统计正短缺。用 `coalescing_dispatch_to_first_ms` 比较零、部分、足额本地复用的时间分布。API 派发至首 token 不含客户端此前的等待，正式 TTFT 使用 AISBench。外层 token 反馈不区分 DRAM 与 SSD。
* 分层报价审核仅适用于启用 SSD 的三级配置。A2 仅看本地 HBM 目录，使用日志分析器检查未预览原因。已有日志混有探针时，以业务请求 ID 关联并保留完整生命周期，无法分离时标注污染。没有同一请求的前后配对，不能从混合预测总数与实际总数推断预测准确率。

## 2. 验证首 token 候选

`--admission native_ttft` 显式开启。它保留原始含容量价格的 `decision.rank` 和 `scores_ms`，按当前各 rank 已选的合法切点计算单请求估计。legacy 模型下的公式如下。

```text
reload = γ_dram × expected_dram + γ_ssd × expected_ssd + F × 1[expected_ssd > 0]
T = network + queue + β_rank × (prompt - expected_tokens) + reload
```

比较缓存净价值时统一按原生 rank 的 β，扣减回载成本。普通改派要求健康、缓存净价值高于原生、通过压力检查，且 T_native − T_candidate 严格大于设定下限。可行候选按 T 最小选择。预计时间相同时保留原评分作为排序依据。无合格候选时走原生。日志里 `admission.price_rank`、`rank_gates`、`candidate_rank`、`override_rank` 和 `dispatch_rank` 分别给出原推荐、各候选否决原因、准入候选、最终覆盖与实际派发。最终回执以实际派发 rank 结算。

在所有 rank 缓存报价相同且无 HBM 优势时，开启合流可尝试同前缀的在途候选。匹配深度只代表文本相同，未发布的块不提前计成 HBM 节省。逐一检查同深度候选，优先选择符合约束且预计净节省最高的候选。新日志 `start.coalesce_guard_revision=1`。原 `native_pressure` 同样复核最终合流目标的压力，`native_gain` 和显式配置净节省门槛的路径也复核最终目标的预计时间。已有配置不会自动开启 `native_ttft`。旧日志按原契约复核。

先沿用 hit80、4 GB/卡、C64、输出 512、实测标定和原观测周期。分别提供 HBM 与三级路径的原标定配置、对应四 rank 完整布局日志。B2 的布局关闭卸载，A3 的布局开启卸载及三级观测。不要把 A3 的绑定、γ 或含卸载标定直接复制给 B2。若模型、硬件、拓扑和对应运行栈未变，切换准入无需单独重标定。

```bash
OUT=configs/ttft_validation
mkdir -p "$OUT"
for arm in B2 A3; do
  if [ "$arm" = B2 ]; then
    base="${B2CFG:?}"; layout="${B2_LAYOUT_LOG:?}"
  else
    base="${A3CFG:?}"; layout="${A3_LAYOUT_LOG:?}"
  fi
  python scripts/configure_from_log.py --config "$base" --log "$layout" \
    --cut-mode observed --admission native_ttft --min-net-saving-ms 0 \
    --kv-pressure-threshold 0.5 --output "$OUT/$arm.local.json"
done
```

先在独立功能 epoch 做相同输入的冷算、HBM、跨 rank 回载及输出一致性检查，沿用 [三级调度验收](36_tier_routing_validation.md)。在 A3 有 SSD-only 证据后执行下列命令。B2 去掉末尾两个选项。确认 status 中 `affinity_admission.mode=native_ttft`，检查计数结清、真实改派和最终 rank。

```bash
python -m kvcompass_ascend.readiness --mode active --config "$CFG" \
  --status "$RUN/kvcompass.status.json" --require-offload-tiers --require-ssd-evidence
```

先在新提交上比较 A1、原 `native_pressure` 加合流、`native_ttft` 加合流。需要隔离合流影响时再用相同配置关闭合流。关注 TTFT 均值、P50、P95、P99 和吞吐、TPOT、E2E 的取舍。只在候选改善目标且吞吐和尾延迟可接受时扩大验证。B2 对照同样要评估原在跑的纯 HBM 消融结果。先固定正式策略再开正式矩阵，筛查不并入三次正式配对。

## 3. 正式四臂矩阵

先用一个模型与拓扑、一个协议与池大小完成一份表。下表采用带相同观测的原生调度基线，用于隔离路由增量。B1/B2 都去掉 `--kv-transfer-config`，A1/A3 共用完全相同的 AscendStoreConnector、MetaService、DRAM 配额、DirStore、布尔 `load_async=true` 和 `use_layerwise=false`。独立 DRAM/SSD connector 均关闭。避免错误沿用卸载脚本中默认开启的环境变量。

| 臂 | 场景 | KVCOMPASS_INPROCESS_MODE | KVCOMPASS_ENGINE_STATE_OFFLOAD | KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS | KVCOMPASS_INFLIGHT_COALESCE |
|---|---|---|---|---|---|
| B1 | 原生调度 | off | 0 | 0 | 0 |
| A1 | 原生调度加三级卸载 | off | 1 | 1 | 0 |
| B2 | KVCompass 纯 HBM | active | 0 | 0 | 1 |
| A3 | KVCompass 加三级卸载 | active | 1 | 1 | 1 |

四臂启用相同的 `KVCOMPASS_ENGINE_STATE_ENABLED=1`、事件观测和观测调度器，`KVCOMPASS_ENGINE_STATE_DRAM=0`、`KVCOMPASS_ACTIVE_PASSTHROUGH=0`、`KVCOMPASS_PREFIX_LEARNING=off`。固定 retention、replacement、MTP、图、协议、卡数、启动参数和随机种子。B2 使用 `KVCOMPASS_INPROCESS_CONFIG`，仓库中的卸载启动脚本用 `KVCOMPASS_CONFIG` 传入 A3 文件。若正式选用关闭合流，两处 1 一起改为 0。若希望测完全不带观测的原生服务，可另列端到端部署对照，不能混入这份路由增量表。

1. 使用原服务器启动和 AISBench 工具。每臂新引擎、每次全新运行目录、相同缓存初态。卸载脚本可能重建指定目录，只能使用独占测试目录。性能进程移除 `PRE_BENCH_CMD`、`POST_BENCH_CMD`，不要注入生成探针或预热，保留非生成健康检查。独立记录 SSD 页缓存条件和后端实际读取量。
2. 每轮请求按原顺序，hit80 / hit50 / hit30 分别 228 / 233 / 190 条。C64，固定每条生成 512，核对每条输出和总数 116736 / 119296 / 97280。只设置上限可能提前结束。若总量不符，保留原结果并查 stop、EOS、请求级输出与统计口径，单列可变长度结果。
3. 先等 active 的 status 刷新到本轮 dispatches = finished = 业务数、pending 与预留清零，确认 journal 的每个 dispatch 均有 finish 后再归档。保存真实 AISBench 明细、各 rank 启动日志、配置、进程 epoch、指标前后差和时序。每个 active 臂用该臂自己的变量执行下方审核，A3 再执行第 1 节。

```bash
python scripts/audit_execution_path.py --config "$CFG" --journal "$RUN/kvcompass.journal.jsonl" \
  --status "$RUN/kvcompass.status.json" --output "$RUN/execution.json"
python scripts/analyze_router_log.py --log "$RUN/kvcompass.journal.jsonl" --output "$RUN/profile.json"
```

4. 在测试前生成轮换次序的空表，按每次实际结果填写。脚本只生成计划和复核数据，不启动服务。默认 3 数据集 × 4 臂 × 3 轮。筛查时两条命令都追加 `--reps 1 --datasets hit80`，另用独立文件名。

```bash
python scripts/audit_four_arm_matrix.py --template results/matrix.csv
# 运行试验并填写 CSV 后再执行
python scripts/audit_four_arm_matrix.py --input results/matrix.csv --output results/matrix.json
```

`engine_epoch` 填本轮唯一标识，多 rank 可用 `|` 拼接。`dataset_sha256` 对有序输入求哈希。`deployment_sha256` 对预先冻结的公共实验计划文件求哈希，含两套标定、四臂差异和冷启动步骤，排除时间、输出目录和当次臂名。各轮另留实际启动清单备核。输入和输出 token 用该次实测总量，时长为秒，延迟为毫秒。工具验证所填摘要的一致性，无法独立证明服务重启或回答准确性。

报告列出各臂均值、各轮配对变化、配对百分比均值及交互项 `(A3−A1)−(B2−B1)`。吞吐正值、延迟负值代表改善。分位数跨轮取均值，不能当作合池分位数。判断叠加价值先看 A3 相对 A1 与 B2，再看相对 B1 的整栈结果。保留三轮的离散度和既定 SLO goodput，不能用单轮改派计数推算可节省的秒数。

## 4. 同价请求、合流和双驻留复核

### 4.1 先复用旧日志

用原绑定配置、含 start 的完整 journal 和同一 API epoch 结清的 status 运行第 3 节的两条审核命令。适用于 `83f71c2` 与之后的 active 轮次。使用新目录保存报告。不要在旧 epoch 上追加流量。

* `tier_routing.redirect_attribution` 按普通改派和合流拆分。看 `ordinary`、`coalesced` 中的 `all_ranks_cold`、`all_ranks_same_quote`（包括全冷）、`queue_saving_positive` 和 `by_relation`。只有派发目标和原生预览不同才计改派。等深可能存在介质、置信度和费用差异。四个报价不全相同也不代表实际目标优于原生。无预览、同选、显式 rank 单独核对。
* `native_choice.active_overrode_higher_kv_pressure` 表示改派目标有等待、其引擎 KV 占用高于 0.5 且原生负载评分更差。该统计固定使用 0.5，不读取 MemCache DRAM 用量。结合 `fallback_kv_pressure` 查看真正的压力否决。原生同选不计为损失的改派机会。
* `execution.json` 的 `coalesced_local_targets` 使用原绑定的 `engine_contract.geometry` 复算合流目标。无绑定时不猜测。原始 `matched_depth` 及 `local_shortfall` 口径保持不变。若实际启用了 `eagle_full_groups`，保留各组所需最大后继验证窗口，再按命中对齐粒度向下取整。新 journal 记录 `local_target_depth`。比较 `text_shortfall`、`local_target_shortfall`、`text_short_but_target_met`。该目标只表示已匹配文本允许估计的深度，不能保证 checkpoint 已发布。
* A3 按第 1 节审核报价。SSD 专项保留默认严格门。业务仅涉及共享 DRAM 时用以下命令。至少要有一个可复算的正外层线性项。若 `ssd_slope_testable=false`，本次无法评估 SSD 斜率。A2/B2 没有外层报价，不执行此项。

```bash
python scripts/audit_tier_pricing.py --config "$CFG" --require-media external \
  --journal "$RUN/kvcompass.journal.jsonl" --output "$RUN/external-pricing.json"
```

### 4.2 本版行为与同版本筛查

有本地 HBM 证据时，只有从零连续、同一切点且所有组完整的共享链才可作为回载备选。局部私有块、单个 checkpoint 和过期观测都不满足要求。若受本地置信度折算影响，独立共享路径净价值更高，则只用它报价。原 HBM 深度另记 `shared_floor_hbm` 用于更新本地置信度，不叠加 token。查看 `tier_routing.cache.shared_floor_candidates` 和 `shared_floor_selected`。这两个值可能为零，不能用历史未记录的备选路径推断实际节省。

新实验只在 `native_ttft` 上显式追加 `--balance-equal-cache`。所有 rank 的缓存机会必须一致，包括全部为冷的情况。只有候选在途 prefill 工作量和预计队列时间都更低、预计首 token 净节省严格过门，且健康和压力检查通过，才允许按负载改派。计数微差不触发改派。合流候选不能覆盖更快且已经准入的负载候选。留意 `admission.candidate_basis=queue_only`、`inflight_coalesce.reason=queue_preferred` 和 `status.counters.ttft_queue_only_redirects`。未追加开关时保持严格缓存优势准入。

下面分别以对应路径的原标定文件和完整布局日志作为 `BASE` 和 `LAYOUT_LOG`，`OUT` 使用分开的新目录。确认 `hbm_load_mode=off`、`prefill_reservation_release=first_token`。P 使用原始 P 配置作为输入，确保未继承可选的 `affinity_min_net_saving_ms`。四种配置均使用相同的模型、拓扑和对应路径的标定。

```bash
mkdir -p "$OUT"
build_arm() {
  name="$1"
  shift
  python scripts/configure_from_log.py --config "$BASE" --log "$LAYOUT_LOG" \
    --cut-mode observed --output "$OUT/$name.local.json" "$@"
}
build_arm P --admission native_pressure --kv-pressure-threshold 0.5
build_arm O --admission off
build_arm T --admission native_ttft --min-net-saving-ms 0 --kv-pressure-threshold 0.5
build_arm Q --admission native_ttft --min-net-saving-ms 0 --kv-pressure-threshold 0.5 --balance-equal-cache
```

1. 完成功能 epoch 后独立启动每次筛查。先在 hit50/40 GB 固定合流开启，对照 P、O、T、Q。T→Q 只改变同价负载分流，比较 TTFT 均值与 P50、P95、P99、E2E 尾部及吞吐。P/O 保留为同版参照。若 Q 没有实际触发，不能将波动归给该开关。
2. 在 hit50/4 GB 和 hit80/4 GB 比较 T/Q，记录实际 HBM 命中、外层回载、SSD 计数、rewarm bytes、按 rank 等待与 KV 峰值。hit30/40 GB 检查低复用退化。没有 SSD-only 状态时不强行制造额外业务流量。各组分开报告。
3. 旧 P3 未完成时，用新提交在纯 HBM hit80 上补 B1 原生、B2 的 O 关合流、O 开合流、P 开合流与拟选配置。仅用同一 HBM 配置派生，无需引入 MemCache。筛查完成后预先锁定 B2/A3 的共同策略和合流设置，再执行第 3 节正式四臂。若分别选择各自最优策略，注明这是部署组合比较，不能独立归因于单一开关。
4. 每个池大小独立生成 CSV 和报告，单模型拓扑每池 36 次，完整 4 GB 与 40 GB 两套共 72 次。使用 AISBench 原始精度。看 `paired_spread` 的最小与最大变化及改善、持平、变差轮数。三轮方向仍反复的指标按不确定报告，不把单轮最优当成稳定收益。
