# 0.9.0：从业务日志校准联合评分

更新：服务器 0.9.0 候选因 rank0 尾部预测误差与特征超界被拒绝，未启用 V3。本页保留可选的性能参数标定实验；它不训练 Qwen，也不是 KVCompass 的运行前提。当前优先执行 [0.9.1 复用优势门控对照](21_reuse_only_ablation.md)，无需先增加拟合样本。

## 1. 为什么继续改负载模型

0.8.0 的固定在途偏差上限证明了一个取舍：低复用时 decode/E2E 尾部改善，高复用时却损失约 20% 吞吐。它没有比较缓存节省与竞争成本的量级，不适合作为统一默认。30% 准入臂相对 A0 的 TTFT 中位数/P99 仍恶化，不能称为全指标胜出。按用户后续确定的工程测评口径，各数据集已验收的 A0 固定复用，不要求每轮同期重测。

本轮共有五次新 trial，三份旧日志重分析不算 trial。新增工具不把 runtime 的惰性创建时间当成后端进程启动时间。服务器反馈原文、PID 表和生成的测试报告不随本次代码提交。

0.9.0 保留默认 legacy 与默认关闭的准入。新候选使用已有 `calibrated_phase` 模式下的 `phase-load-v2`，旧 v1 校准表仍可使用。继续用现有 AISBench、用户原始语料、512 输出、并发 64；不重写 AISBench，也不裁剪文件去凑 32768。

## 2. 模型与边界

对于每个 rank，使用 API 派发时已知的两个特征：

```text
P = 正在等待首 token 的请求，其 beta × 未复用 tokens 的总和（ms）
D = decode 数 + 未被 phase 跟踪的在途/metrics 请求数（不重复计数）
预测排队项 Q = prefill_scale × P + decode_ms_per_request × D
预测到首 token时间 = service_ms + beta × 当前请求未复用 tokens + Q
```

参数从已完成的 V1 控制日志作非负最小二乘拟合。`service_ms` 是经验延迟截距，P/等待首 token区间包含排队和 prefill，均不是测得的 GPU compute time。实际选路仍使用论文的 queue、residual prefill、capacity price 联合评分；不把固定 `skew=2` 再叠加上去。

`prefill_work_ms` 单独记录原始 residual 工作量，不把新拟合的固定截距反复累计到其他请求的特征中。首 token 后释放该工作量；decode 压力由 D 的系数计费。大复用可以胜过适量竞争，小复用也可能不值得等待，两者均以毫秒比较。

候选只在训练实测的输入范围、512 输出、总在途数、逐 rank 的 P/D 上界内启用。范围外、存在未测上下文/输出预算的在途请求、事件或 metrics 不新鲜时走原生。不会把旧 8199-token/occupancy≤4 的表外推到当前约 34K–43K/C64。

预测首 token误差改善不等于吞吐或 TPOT 改善。新模型必须回到 AISBench 验证 TTFT、TPOT、E2E 与输出吞吐，不能用离线拟合通过替代收益测试。

容量价格参数本轮沿用控制配置。journal 会额外记录不含容量价格的 `first_token_estimates_ms`，analyzer 在实际 active 样本上报告预测误差，避免把评分中的资源价格误当作经过时间。这样可以区分上线后的模型失准与选路目标本身的取舍。

## 3. 先分析已有 V2 的回退代价

更新代码、安装 KVCompass 后，对两个既有 V2 journal 执行原分析命令：

```bash
git pull --ff-only origin main
python -m pip install -e '.[test]'
pytest -q
python scripts/analyze_router_log.py \
  --log /实际归档路径/hit80_V2_t01/journal.jsonl \
  --output results/hit80_V2_admission_audit.json
```

30% 同样执行；多个 PID 时用 `--pid`。新增 `admission_outcomes.by_reason` 分开列出所有回退原因、全冷/全部等复用、原候选与实际派发 rank 是否相同、候选声明高于实际派发声明的次数与 token 差，以及实际派发 rank 的真实 cached 反馈。

特别检查 80% 的 `inflight_skew`，不要把全部 `no_cache_advantage` 都解释为丢失高价值缓存。未被选择的 rank 没有真实命中 oracle，声明差只能称为估计机会损失，不能称为已观察到的反事实缓存命中。该操作只读日志，无需重启服务。

这里比较的是原始声明 token 数；实际准入还使用 belief 加权。`candidate_raw_claim_no_better_than_minimum` 不应单独用来判定旧准入实现是否出错。

## 4. 用独立 epoch 做离线校准

使用 0.8.0 或更新版本、**准入关闭的 legacy exact V1** journal 和最终 status；0.7.1 没有完整输出 token 计数，不作为本工具输入。每个 trial 应来自原始数据、warmup=0、512 输出、C64、独立完整重启，且已经归档结清。不要使用仍在追加的工作日志。

最小路径：两个已有 V1（30%、80%）作训练，再独立重启运行一次 30% V1 作验证。**验证 epoch 不能与训练复用，V2 不混入训练。** 有独立的 80% V1 验证重复时，也应加入验证；50% 后续同理。这里只增加原有 AISBench 的重复，不新增压测程序。首次生成候选之后的正式收益测试还需新的 epoch。

复制 [输入模板](../configs/phase_fit_inputs.example.json) 为服务器自己的配置文件，填实际绝对路径；也支持相对 manifest 所在目录的路径。`dataset` 用于记录实际文件 SHA，选填。每个条目只有 label、journal、status 和可选 dataset，不需要正文、PID 表或重新整理 AISBench 指标。

```bash
cp configs/phase_fit_inputs.example.json configs/phase_fit_inputs.local.json
# 编辑 paths；验证条目必须是独立运行，不是把训练文件复制改名。
python scripts/fit_phase_from_journals.py \
  --config configs/dp4_tp2_control_v080.json \
  --manifest configs/phase_fit_inputs.local.json \
  --output results/phase_fit_v090.json \
  --output-config configs/dp4_tp2_phase_v090.json
```

这条命令只读文件、拟合小模型，不发送 HTTP 请求，不改变运行中的后端。`--config` 必须是生成日志时的同一 V1 控制配置；校验 canonical fingerprint，不能拿另一个上游/namespace/beta 的文件凑数。保留新输出路径，不覆盖任何旧报告或配置。

准入条件固定为：

- 所有原始请求都完整配对、实际输出 512，配置/PID/rank/时钟一致，dispatch/first-token/finish 计数对齐，无 abort、observer error、丢日志或未结清预留。
- 训练和验证使用不同 API PID 与不同 journal；runtime 创建时间仅用于配对 status，不冒充进程启动。完整后端重启仍按原操作流程执行。
- 每 rank 至少 24 个训练、12 个独立验证 active 样本；native 守卫样本保留排除计数，不偷偷混入或删掉失败请求。
- 验证特征全部位于训练范围；总体 MAE 比同一验证集的 legacy queue+prefill 预测至少改善 10%，每 rank 的 MAE 和 P95 绝对误差均不恶化超过 10%+5ms。

通过才生成 `dp4_tp2_phase_v090.json`，将 `source_sha256` 绑定实际校准报告；验证标签不用于拟合，参数全为非负。失败时保留报告、返回非零，不生成候选，不自动放宽边界。若出现 `out_of_scope`，先检查所缺的真实训练覆盖并反馈，不手改模型范围。重复调参后需新的最终验证，不能持续用同一留出集挑最好版本。

## 5. 通过后再测 V3

V3 为 `load_model=calibrated_phase`、`phase_load_model.schema=phase-load-v2`，固定准入仍关闭。按原启动方式完整重启，换独立 journal/status/output-dir：

```bash
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/dp4_tp2_phase_v090.json"
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_MAX_QUERY_CUTS=512
export KVCOMPASS_SELECTION_BUDGET_MS=10
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/hit30_V3_t01.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/hit30_V3_t01.status.json"
setsid nohup bash scripts/serve_active.sh > logs/hit30_V3_t01.backend.log 2>&1 < /dev/null &
```

若后续重新开展 V3 实验，先在 30% 比较新执行的 V1/V3，再检查 80% 的收益保留；各新臂完整重启、AISBench 相同命令和原文件。相对原生的收益使用各数据集固定 A0，80% 的旧 222.1s 基线继续复用。不把拟合或验证 trial 直接当作新候选的性能结果。

status 应显示 v2 schema、准入关闭、切点 512；反馈完整 AISBench 表、最终 status、analyzer 输出。尤其报告 `load_model_*` 范围回退与 active 比例；大量回退只能说明训练覆盖不足，不能声称新模型有效。最终仍需独立重复、交替顺序和预先约定业务 SLO，避免用一轮单指标改善称为统一胜出。

本轮先反馈两个 V2 的 `admission_outcomes`，再反馈校准报告的 `validation`（含 out_of_scope 和各 rank 误差）。未通过时继续用已有控制配置，不进入 V3 收益宣称。原始反馈、生成报告、日志和服务器私有配置保留在本地，不要求提交到仓库。
