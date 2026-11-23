# 业务评测：直接使用现有 AISBench，32K / 512 / 并发 64

更新：本页首次六次测试已由用户报告完成；实际输入平均约 36.6K–40.8K，不能称为严格 32768。下一轮按 [0.8.0 业务收益审核与准入试验](19_business_results_and_guarded_affinity.md)，本页共同测量口径继续适用。

## 1. 本轮决定

正式性能比较统一使用服务器已安装的 AISBench 和已下载的 [aisbench_auto_tools_prefix](https://github.com/rayn-zzz/aisbench_auto_tools_prefix)，直接执行现有 `aisbench_test.py --dataset ...`。本页记录 **0.7.1** 首次业务配对的协议；0.8.0 已增加独立可开关的准入，升级与试验配置见新手册。继续使用已有 AISBench，不另实现压测框架。

先比较 **A0 纯原生 DP** 与 **KV 当前已验收的 legacy exact active**，两者都直连 2411。暂不增加 native 索引、第三个负载模型等实验变量。旧 8199-token / decode occupancy 0/1/2/4 校准模型不适用于本次 32K/C64，不能把它的范围外 fallback 当作 KVCompass 性能。

高缓存命中率有利于复用，但**不等于 KVCompass 一定有收益**。亲和的价值取决于同一请求在不同 rank 上的缓存差异、避免的 prefill，以及热 rank 的排队和 decode 竞争。如果四个 rank 都已缓存相同内容，原生 DP 也可命中；反之，名义 30% 数据也可能有很有价值的局部长前缀。80% / 50% / 30% 都保留，观察适用边界，不只挑最有利的一组。

既有 smoke、事件回放、journal 审计继续承担功能验收和归因，不作为另一套正式性能口径。正式数据以 AISBench 原始产物为准；不在性能 trial 内额外执行 smoke、校准或推理探针。

## 2. 现有数据集和工具核对

路径按用户最后确认的顺序登记，目录名字不用于推断命中率：

| 名义分组 | 原始文件 |
| --- | --- |
| 80% | `/softwarePlatform/l00951468/dataset/kvcompass/32k_228/gsm8k.jsonl` |
| 50% | `/softwarePlatform/l00951468/dataset/kvcompass/32k_233_hit50_mean20/gsm8k.jsonl` |
| 30% | `/softwarePlatform/l00951468/dataset/kvcompass/32k_190_hit30_mean20/gsm8k.jsonl` |

登记见 [business_datasets.json](../configs/business_datasets.json)；[aisbench_business_profile.json](../configs/aisbench_business_profile.json) 只是协议参考，**不传给 AISBench，也不是新 runner 的配置**。原文件与请求顺序保持不变，不裁剪、不填充、不重生成。

已核对用户工具仓库提交 `d9c24f3822dfdcf01545388561d6138e059851e4`，并参考官方 AISBench 提交 `842d0dd6b87a3a8620b6931aafa1b9089d91485f`。服务器可以继续使用已经安装的版本，不要求升级；实际版本不同，以安装源码和输出为准。来源及 SHA 见 [工具核对记录](../evidence/aisbench_tools_source_audit.json)。开发端未读取服务器上的原始数据集，也未执行服务器压测。

开始前在**现有工具目录**记录版本即可：

```bash
git rev-parse HEAD
python -m pip show ais-bench-benchmark
ais_bench --help
```

需要明确三点：

- 指定 `--dataset` 后，工具直接使用该文件，`--input_len 32768` **不会强制输入变为 32768 tokens**，`--data_num` 也不保证遍历完整文件。核对最终 InputTokens 分布、Total Requests 和原文件非空记录数。若数据本来是约 32K，则如实报告实际分布；严格 32768 的要求不满足时，先反馈，不能悄悄改数据。
- 所核对的 GSM8K 性能配置使用 `question` / `answer`，模板为 `{question}`；若 `question` 内是 JSON 编码的对话字符串，该版本会把它作为字符串交给 chat 模型，不自动还原为多轮消息。先确认实际文件外层字段和安装版模板；两臂保持完全相同，暂不改写用户数据。
- 用户工具会覆盖共享的 `test.jsonl` 链接、`temp_api.py` 和日志；同一工具工作区的测试必须串行执行，不能并行启动多臂。

## 3. 只配置现有工具

在已有 `aisbench_auto_tools_prefix/config.py` 中使用当前服务信息，`WORK_PATH` 保留服务器实际 AISBench 根目录（内含 `ais_bench/`）：

```python
WORK_PATH = "/实际已安装的AISBench根目录"
MODEL_NAME = "qwen3.8"
MODEL_PATH = "/softwarePlatform/models_directory/qwen3.5-9b/"
HOST_IP = "127.0.0.1"
HOST_PORT = "2411"
URL = ""
API_KEY = ""
DEFAULT_PERFORMANCE_TEST = "default_perf"
OUTPUT_DIR = "/实际结果根目录/hit80_A0_t01"
POD_INFO = ["127.0.0.1:2411"]
```

每个数据集、每臂、每次重复使用新的 `OUTPUT_DIR`；不要覆盖旧失败结果。若压测客户端不在服务器本机，把 `HOST_IP` 和 `POD_INFO` 换成同一个真实地址。一个 2411 的 `/metrics` 已包含四 rank，不能把同一地址填四次当作四个 DP。

**单次尝试与分位数只调整现有配置：**

1. 核对安装版 AISBench 的重试语义。所读版本使用 `for _ in range(self.retry)`，因此 `default_api.py` 中 **`retry=1` 才是只尝试一次，`retry=0` 会零次执行**；默认 `retry=2` 可能掩盖瞬时失败。服务器若语义不同，以实际源码设为一次尝试。两臂一致，保存配置副本，不通过重试改善失败率。
2. 所读 `default_perf.py` 的 `stats_list` 没有 P95。需要完整尾延迟时，在服务器**现有** summarizer 配置中设为 `['Average', 'Min', 'Max', 'Median', 'P75', 'P90', 'P95', 'P99']`，保留 P90 原先的列位置。无需另写 summarizer 或指标计算器。
3. 核对生成的 `temp_api.py` 为流式请求、`max_out_len=512`、`batch_size=64`、`request_rate=0`、`temperature=0`、`ignore_eos=True`。保留同一 chat template / thinking 设置；最后以实际 OutputTokens 分布确认 512，而非只看请求上限。

现有脚本生成的正式 AISBench 命令含 `--num-warmups 0`。若安装版本不支持该参数，应先用该版本的已有配置关闭默认 warmup，不能简单删掉参数后接受隐式预热。首次正式比较不使用 `--prefix_test`，避免提前把公共前缀铺到所有 rank。

## 4. 两臂运行顺序

共 3 个数据集 × 2 个臂。**每次试验完整重启 API 和全部 EngineCore，形成独立冷缓存初态**；先沿用已有运维方式停止旧服务并确认端口释放。保留 DP4×TP2、8 卡、graph、batch tokens=4096、max seqs=128、APC、权重、模板和其他启动条件一致。本轮不是把服务改成 64 个 max seqs；64 指客户端并发上限。

A0 在 KVCompass 项目目录启动：

```bash
export KVCOMPASS_INPROCESS_MODE=off
export KVCOMPASS_OBSERVE_EVENTS=0
setsid nohup bash scripts/serve_backend.sh > logs/ais_hit80_A0_t01.backend.log 2>&1 < /dev/null &
```

KV 臂在另一次完整重启后启动，使用服务器已经生成并验收的 legacy exact 配置；下方路径来自上一轮手册，若实际名称不同则替换为已有文件：

```bash
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/dp4_tp2_legacy_v070.json"
export KVCOMPASS_OBSERVE_EVENTS=1
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/ais_hit80_KV_t01.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/ais_hit80_KV_t01.status.json"
setsid nohup bash scripts/serve_active.sh > logs/ais_hit80_KV_t01.backend.log 2>&1 < /dev/null &
```

确认配置为 `load_model=legacy`、`index_backend=exact`、`policy=kvcompass`、affinity 开启、observed cuts，CPU/migration 关闭；保持实测 beta，暂不调参。该 legacy 配置是之前在服务器生成的文件，不是本次新附带文件。确认无 disable marker。启动成功后保存实际 API / EngineCore PID 与启动时间、后端完整命令和配置 SHA；通过日志判断 ready，不发送生成请求。

切换到已有 `aisbench_auto_tools_prefix` 目录，设置本次独立 `OUTPUT_DIR` 后，**两臂执行相同现有命令**：

```bash
dataset=/softwarePlatform/l00951468/dataset/kvcompass/32k_228/gsm8k.jsonl
trial_dir=/实际结果根目录/hit80_A0_t01
mkdir -p "$trial_dir"
sha256sum "$dataset" > "$trial_dir/dataset.sha256"
curl -fsS http://127.0.0.1:2411/metrics > "$trial_dir/metrics.before.prom"
python aisbench_test.py \
  --dataset "$dataset" \
  --dataset_type normal \
  --input_len 32768 --output_len 512 \
  --concurrency 64 --request_rate 0 \
  --test_type stream --repeat 1 --npu_num 8 --dp 4
curl -fsS http://127.0.0.1:2411/metrics > "$trial_dir/metrics.after.prom"
```

KV 臂把 `trial_dir` 及 `config.py` 的 `OUTPUT_DIR` 都换成 `hit80_KV_t01`。50% / 30% 同样替换原始路径、分组名和所有输出/后端日志名。`--dataset_type normal` 只选择现有工具的执行分支，**不删除文件中的共享前缀**；无需生成 `prefix_cache` 数据。`--repeat_rate` 只影响此模式下的标签，不保证真实命中率，正式分组以文件 SHA 和上述映射为准。

本命令 `--repeat 1`，重复试验通过完整重启后重新执行完成，不能 `--repeat 5` 复用同一缓存当作五次独立试验。先完成六次首轮比较；值得继续后至少三次独立重复、交替 A0/KV 顺序。论文结论再扩展样本与置信区间。对已有文件调整 `--seed` 不会创建新数据顺序或新的独立 seed。

如果文件只有约 190–233 条，C64 仅有几轮请求，P99 和稳态吞吐会受填充/排空影响。先完整使用现有文件并报告规模、持续时间和实际并发；不把短试验表述成稳态容量，不通过同一 epoch 内重复文件隐式加热后冒充原始负载。

## 5. 完整指标与结果有效性

以 `OUTPUT_DIR` 下 AISBench 本身的 `performances/`、控制台和详细请求文件为准。所读版本常见产物为 `<dataset>.json`（总体指标）、同名 `.csv`（请求统计分布）、`<dataset>_details.jsonl`（逐请求）；具体目录层级依安装版而定。保留原文件，不只给 `aisbench_result.csv`。用户工具的汇总 CSV 有 `99999/9999` 缺失值占位，不能把它们当实测值。其内部 `tee` 管道也可能掩盖 AISBench 非零退出，必须检查原始日志和成功/失败计数。

| 类型 | 必须提供的指标 |
| --- | --- |
| 请求完整性 | Total / Success / Failed Requests、错误类型、Benchmark Duration |
| 输入/输出 | InputTokens、OutputTokens 的实际分布、Total Input / Generated Tokens；确认 32K 与 512 |
| TTFT | Average、Median/P50、P90、P95、P99、Min/Max，单位 ms |
| TPOT | 同上，单位 ms/token；使用 AISBench 原定义，不把 SSE 包间隔冒充逐 token 间隔 |
| E2E / E2EL | 同上，单位 ms |
| 吞吐 | Output Token Throughput、Input / Total / Prefill Token Throughput、Request Throughput |
| 并发 | 配置上限 64，以及 AISBench 报告的实际平均并发；`Max Concurrency` 在参考实现中是配置上限，不能当作观测峰值 |
| 缓存证据 | `/metrics` 同一 epoch 的 prefix query/hit counter 前后差，分别报告四 rank 和整体；缺失字段写不可得，不造值 |
| KV 激活 | active / fallback 计数及原因、rank 分布、目录/metrics freshness、错误、结束后 tracking / reservations 结清 |

请求级 TPOT 通常按 `(E2E−TTFT)/(实际输出 tokens−1)` 计算后再统计，不能用表中两个均值相减来推算 TPOT。延迟分布若仅包含成功请求，失败仍需单列；失败 trial 保留，不从比较中静默删除或仅挑干净重跑。

首轮比较表每个指标列 A0、KV、变化率：延迟 `(KV−A0)/A0`，吞吐同样计算但越大越好。**当前用户未提供 SLO，先报告完整性能，不自定门槛声称 SLO goodput。** 若后续约定 TTFT/TPOT/E2E SLO，再使用安装版 AISBench 已有功能报告，不另实现压测框架。

判读时同时看 TTFT P99、TPOT、E2E 与输出吞吐：缓存增多但 TPOT/E2E 恶化，可能只是把请求挤到热 rank；P99 变好但吞吐持平，只能声称尾延迟收益。名义 80%/50%/30% 与 metrics 的实际 token 命中率分开。这里测的是部署整体收益，KV 的观察/选路开销包括在结果内。

## 6. 本轮反馈及下一步

请提供六个 trial 的 AISBench 原始总体 JSON、统计 CSV（或完整控制台表）、错误数、实际输入/输出长度、持续时间、并发和缓存 counter 差；KV 另附最终 status 的 active/fallback 和 rank 分布。附工具提交号、AISBench 版本、配置及后端 epoch。无需提供文档正文、凭据或重新整理一套自定义格式。

先用这六次数据判断**当前实现**相对原生是否有业务收益。如果收益稳定，再做独立重复；若主要退化为排队/decode 集中，再针对 32K/C64 校准负载模型并重测。native 索引、CPU tier、主动复制按独立问题推进，不能为了追求论文数字同时改变负载、实现和评估方法。
