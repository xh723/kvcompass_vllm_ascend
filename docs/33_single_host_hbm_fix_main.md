# 0.18.0 / fix_main：单机 HBM 计划的代码落地和验收

**启动修订：** 0.18.0 的进程局部 DP 数误作全局契约已在0.18.1修复。服务器先按[DP契约与干净安装手册](34_dp_topology_and_clean_install.md)更新、清理旧插件 metadata，再执行本页功能门。

从 `main / 6903e6d / 0.17.1` 创建 `fix_main`，落实 2026-11-28 单机 HBM 计划。范围为一台机器、一个 API client、固定 2/4 个 DP 实例及各自 TP 卡组。下文区分代码实现与尚待服务器取得的收益证据；CPU 测试不代替 910B4 性能和精度验收。

## 1. 实现对应关系

| 计划项 | 本版实现 | 验证入口 |
| --- | --- | --- |
| F1 回放过早 fresh | 历史帧到达即 recovering；只有 publisher END 才续期；中间帧不续期 | `test_hbm_fixes.py`、真实 ZMQ publisher 回归 |
| F2 数值/类型 | 成本/超时有限值和范围；整数排除 bool；拒绝 NaN/Infinity；score 再校验 | `test_hbm_fixes.py` |
| F3 必需组绑定 | 实际完整 group/kind/block/page/dtype/state、几何、模型 config SHA、DP/TP、池/运行参数/retention；rank 契约一致 | `engine_state.py`、`test_engine_state.py` |
| F4 profiler 失败 | 构造/enter/exit 失败不跳过或重复 native forward，不替换其异常 | `test_hbm_fixes.py` |
| 无推理 readiness | native client 初始化即启动观测；错误写 disabled 状态；严格 CLI 校验配置、API epoch、索引/布局及有效 active | `readiness.py`、`test_hbm_readiness.py` |
| 目录恢复覆盖 | 引擎启动时登记真实规范化事件描述；epoch 快照+连续 revision；追平后原子替换 API rank 目录 | `engine_state.py`、`engine_subscriber.py`、`probe_hbm_recovery.py` |
| host 进度 | 原 schedule/update/drain 边界读取 CPU 元数据；completed=scheduled−in-flight；区分剩余 prefill/decode/API 未确认工作 | `engine_observer.py`、`engine_load.py` |
| 负载成本 | off/observe/active；保持共享 β，非负成本校准，独立 epoch 验证后才生成 active 配置 | `engine_fit.py`、`fit_hbm_cost.py` |
| 独立索引配置 | 同一 V5 生成 exact、observe、native raw、native+membership，不修改源配置/β | `configure_hbm.py` |
| 稀疏误命中过滤 | native DP 前独立 Bloom 位图；读路径不查 CP 全 key、不要求浅层连续命中 | `membership.py`、`test_hbm_native.py` |
| 内存/代价 | API RSS/峰值和分项估计；隔离进程真实事件回放、误命中、重建暂停对照 | status、`validate_hbm_indexes.py` |
| 安装闭包 | wheel/sdist 携带哈希锁定的18个作者源码文件，安装后 builder 不依赖原 checkout | `setup.py`、`test_distribution.py` |

主动副本、在线 β EMA、DRAM、跨机/跨地域按计划暂缓。本版没有默认更改 Mamba 状态生成/替换、NPU kernel、模型权重或精度。原 semantic0 和周期 retention 功能门继续作为独立后端实验。

## 2. 默认值和恢复协议

`engine_state_enabled=true` 为本版默认；原 PUB/replay 仍照常发布，但实际目录来自 loopback 状态通道。显式 false 才用旧 PUB 兼容路径，后者不承诺丢失历史后的完整覆盖。原有配置字段和 β 保留，新生成文件额外绑定 engine contract，不能将其指纹冒认旧 trial。

默认状态地址 `127.0.0.1:7557+rank`。环境 `KVCOMPASS_ENGINE_STATE_BASE_PORT` 与配置 `engine_state_base_port` 必须一致。关闭 KV events、使用 KV connector、实际缺组/布局或模型不匹配时拒绝认证。状态连接中断、epoch 变化、日志截断、容量或观测异常时回退 native；恢复完成前不能用旧 holder。

ledger 保存真实事件的 token 范围/父 hash，**不从 hash 反推 token**。非驻留祖先只为重建身份，`media=[]` 不算驻留。默认预算：262144 descriptors、8M token IDs、32 MiB revision log、最多4个15秒快照租约；这是 CPU 元数据预算，不是 KV 扩容。超限/适配器失败使 coverage unavailable，不带缺口继续认证。需调整容量/契约或修复后重启。

快照在 staging 构建，应用到当前引擎 watermark 后才发布。API 本地清空也重新读取 ledger，因此没有新 inference/BlockStored 仍可恢复驻留状态。`fresh/complete` 证明该 epoch 的观测覆盖，**不保证排队数十秒后仍驻留**；声明兑现继续用实际首次 lookup 与 EngineCore prefill_stats 审核。

契约包含模型路径/config SHA，不等于完整权重 SHA。同一路径替换权重但不改 config 时，仍须更新 namespace 和部署权重清单、重新校准。改变池、运行限额、retention、布局也不能沿用旧成本契约。

## 3. 更新、生成配置和无请求启动

```bash
git fetch origin
git switch fix_main
git pull --ff-only origin fix_main
python -m pip install -e '.[test,native]'
python -m pytest -q
```

首先保留已验证的 W8A8 DP2×TP4、semantic0、native replacement、共享 β，使用对应模型现有 V5 配置启动一次新版本。沿用原 MODEL_PATH、DP/TP、devices、长度、graph、retention 环境和进程管理方式；以下 serve 为前台示例，可用原 nohup/setsid 方式启动：

```bash
export KVCOMPASS_ENGINE_STATE_ENABLED=1
export KVCOMPASS_ENGINE_STATE_BASE_PORT=7557
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/your_existing_v5.json"
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/hbm_bootstrap.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/hbm_bootstrap.status.json"
bash scripts/serve_active.sh > logs/hbm_bootstrap.backend.log 2>&1
```

引擎启动需要原有时间。API 上线后不要发 token 探针，直接执行：

```bash
python -m kvcompass_ascend.readiness \
  --config configs/your_existing_v5.json \
  --status logs/hbm_bootstrap.status.json --mode active --timeout 120

python scripts/configure_hbm.py \
  --config configs/your_existing_v5.json \
  --layout-log logs/hbm_bootstrap.backend.log \
  --native-build-dir "$PWD/.build/native_v031" \
  --output-dir configs/hbm_v0180
```

生成 `exact.json / observe.json / native_raw.json / native_filtered.json`，绑定所有实际 rank 的新 state-enabled layout。输入须是已测共享 β 的 exact V5；工具不拟合/平均 β，不覆盖源文件。bootstrap 仅为获得完整新契约，之后重启使用新文件进入验收。

readiness 必须 exit=0、ready=true、effective_active=true，所有 rank 为 layout_verified=true、coverage=complete、recovering=false，未发请求时 dispatch=0。缺文件、模块导入、仅 health=200 不算通过。实际模型/组/池或参数不匹配时核对并重新生成正确配置，不能删契约绕过。

## 4. 功能与恢复门：独立 epoch

使用 `exact.json` 启动空闲专用 epoch，**启动前**设置一个不存在的专用 nonce 文件路径：

```bash
export KVCOMPASS_RECOVERY_REQUEST_FILE="$PWD/logs/hbm_recovery.nonce"
export KVCOMPASS_INPROCESS_CONFIG="$PWD/configs/hbm_v0180/exact.json"
export KVCOMPASS_INPROCESS_LOG="$PWD/logs/hbm_exact_functional.jsonl"
export KVCOMPASS_INPROCESS_STATUS="$PWD/logs/hbm_exact_functional.status.json"
# 按原管理流程停止 bootstrap 并确认清理，再以相同部署环境启动 serve_active.sh。

python -m kvcompass_ascend.readiness \
  --config "$KVCOMPASS_INPROCESS_CONFIG" --status "$KVCOMPASS_INPROCESS_STATUS" --timeout 120

python scripts/probe_hbm_recovery.py \
  --config "$KVCOMPASS_INPROCESS_CONFIG" \
  --status "$KVCOMPASS_INPROCESS_STATUS" --journal "$KVCOMPASS_INPROCESS_LOG" \
  --recovery-file "$KVCOMPASS_RECOVERY_REQUEST_FILE" \
  --prompt-tokens /path/to/rendered_unique_long_prompt.tokens.json \
  --rank 0 --minimum-hit 30000 --output results/hbm_recovery_exact.json
```

输入为该模型已渲染的合法 uint32 token 数组，建议独有的约32K长文。脚本是3请求/1输出token的**功能探针**，不替代正式数据：定向预热/重放，只清 API 元数据，无 inference 地恢复 snapshot，然后不指定 rank 发一次请求。核对派发前 holder、客户端+EngineCore 真 cached、同 engine epoch、输出 digest、唯一生命周期和计数结清。不清后端缓存、不改 retention；未配置 nonce 路径、混入流量、缓存前提不成立都拒绝通过。

raw/filtered 也分别独立重启，通过同一恢复门及已有完整 `smoke_active.py` 的 stream/abort/busy-holder/disable/enable 门；`--expect-index` 分别为 native-ludo、native-ludo+membership。不能退到 exact 冒充 native。功能 epoch 结束后重启，才进入业务 trial。

实机故障门：只切断状态端口、2411继续可达→rank 不可用/native fallback→恢复后 snapshot 重建；引擎重启后旧 epoch holder 不可用；缺必需组/错契约不能 ready。勿在收益 trial 注入故障。CPU 回归已有真实 TCP、断流/epoch/历史缺口/快照中途撤销/容量边界覆盖。

hit50 首次分叉的真实 checkpoint 前提仍按 docs/31 的精确端点与冷输出门验证。周期候选不能证明首次分叉真 cached 时，不宣称缓存恢复；改变 retention 后才需要新条件下一次 native 控制，旧 semantic0 证据保留。

## 5. 业务成本：observe→独立验证→active

`off` 保留 V5 评分。`observe` 记录真实进度及可用的新估计，不替换旧 score/rank；统一 budget/故障保护仍可回退。`active` 只在校准模型的长度、512输出、并发、工作量、decode、布局范围内用新成本，否则 native fallback。保持首 token 释放和固定共享 β，不恢复 completion-held prefill。

以 `observe.json` 运行两个独立重启 epoch：原 AISBench/auto_tools、原用户数据及顺序、512输出、C64、warmup=0、一次尝试。无请求 readiness 后直接业务，**不得插 smoke/预热/其它业务**。保留各自 journal、结束 settled status、AISBench完整结果及配置/数据 SHA。

引擎已确认请求用 completed progress 的剩余 prefill/decode，API 未确认工作补一次，不重复计整段 reservation。首 token 后不再收费已完成 prefill。新增 engine_preemption 记录和完成后短期 tombstone 用于排除抢占样本；它不是 NPU kernel 计时。

features 分列等待与执行中的 prefill token 缺口。尚未首次 cache lookup 的等待请求，其完成缺口仍可能被未来 APC 缩减；这是 host 计数上界，不是已确认必须执行的 NPU 工作。校准及独立验证负责检验该成本代理在当前业务竞争中是否可用，不能因采用了真实计数就跳过误差门。

manifest 路径相对该文件：

```json
{
  "schema": "hbm-cost-inputs-v1",
  "fit": [{"journal": "observe_fit.jsonl", "status": "observe_fit.final.json"}],
  "validation": [{"journal": "observe_validate.jsonl", "status": "observe_validate.final.json"}]
}
```

```bash
python scripts/fit_hbm_cost.py \
  --config configs/hbm_v0180/observe.json \
  --manifest results/hbm_cost/inputs.json \
  --output results/hbm_cost/validation.json \
  --output-config configs/hbm_v0180/engine_active.json
```

拟合三个非负成本系数：固定服务、剩余 prefill 工作、decode 竞争。β 不变，不训练 Qwen/神经网络。输入必须同配置、独立 epoch、实际派发 rank/真 cached/512输出/唯一 lifecycle 完整，无观测错误/丢日志/取消。每 rank 至少24个 fit、12个独立 validation 样本；边界只由 fit 决定。要求 validation 覆盖≥80%、总体 MAE 比 fit 常数服务基线改善≥10%、各 rank 不恶化超过10%+5ms。否则保存拒绝报告，不生成 active 文件。

目标为 dispatch→首 token，含竞争，不能称纯 prefill NPU 时间。验证只算**实际执行 rank** 误差；journal 新旧推荐差异/候选 score 是估计，不冒充未执行 rank 的反事实实测。误差改善也不等于吞吐收益。active 另起 epoch，与同条件 exact V5 比较；不扩大长度/并发边界来提高 active 比例。

如需在改派前进一步检查实时候选排序，可复制已接受的 `engine_active.json` 为新文件，仅把 `hbm_load_mode` 改为 `observe`，仍用 in-process active 生命周期运行原业务。它记录新旧建议但保留 V5 选路；不要覆盖原配置或用该轮反复拟合验证集。模型校准限于代表性业务，不能把某一命中率下的误差改善当作其它命中率/模型/拓扑都有效。

## 6. exact/native 的完整配对

本版不改 C++ ABI，可先复用已验收的 portability revision=1 ARM binding。需重建时：

```bash
kvcompass-build-native --output .build/native_v0180 --report results/native_build_v0180.json
# 也可 python -m kvcompass_ascend.build_native_cli；scripts/build_ludo.py 保持兼容。
```

换 build_dir 后重新生成 native 配置。缺源码、错误 binding 路径/ABI、delta/rebuild 不健康不能静默切 exact。wheel 携带未修改作者源码及 manifest，修复仅应用到 prepared_source 副本。

同一份标准 PUB capture 做离线三臂对照：

```bash
python scripts/validate_hbm_indexes.py \
  --config configs/hbm_v0180/native_raw.json \
  --events results/your_single_epoch_events.jsonl \
  --output-dir results/hbm_indexes_v0180
```

每 rank capture 单 epoch、seq 单调，跨 rank 允许交错。独立 exact/raw/filtered 子进程记录输入 SHA、live-key oracle digest、摄入/lookup、强制 rebuild 暂停、nonmember false hits、总进程 RSS/分项。native 不另建 exact 镜像污染内存。raw 非零 false-hit 合法且保留原值，filtered 也不假设必为0；深层稀疏 endpoint 不依赖浅层 key。

这不认证现场 residency，也不代替 inference。正式三臂仍独立重启，同 β/原数据/缓存策略/部署/512/C64/预热条件，差别仅索引；优先保持 hbm_load_mode=off，不同时切新成本。

API RSS/peak 包含 CP C++、DP、Discovery、HTTP、allocator，不是算法独占内存，不含 EngineCore/NPU。index.memory_scope 区分 DP 序列化、位图、CP Python shadow/fallback 和不能精确分离的 C++ CP；discovery_memory 每 rank 最多128 node、30秒缓存的抽样估计可能重复计算共享对象。engine_progress[].registry 另报引擎登记表 token/descriptor/log/lease 数量。**组件估计不能求和冒充总内存**；同业务 API RSS、selection 和 rebuild 暂停才是主要代价证据。

## 7. 必须反馈的退出条件

1. readiness/recovery：版本、配置/索引、完整契约、恢复前 decision、真 cached、同 epoch、唯一生命周期、fallback/错误/丢失和最终计数。
2. 成本：fit/validation 报告、每 rank MAE/覆盖/排除、新旧建议；active 的真实声明兑现、rank分配、首次 lookup 等待、抢占/KV usage、selection/observer 开销。
3. 索引：三臂 live oracle、raw/filtered FPR、摄入/lookup/rebuild、API RSS/分项、binding路径/hash/revision；业务声明/派发差异。
4. AISBench：请求/成功/失败数、实际输入/输出长度、Duration、TTFT/TPOT/E2E 的 avg/median/P95/P99、Output Token Throughput、请求吞吐；有 SLO 再报 SLO goodput。原数据 SHA/顺序、512输出、C64、warmup=0 不变，不把完成率叫 SLO goodput。

固定历史 A0 不动，不因 CPU 缺陷修复每轮重跑 A0。若需分离新 observer 开销，可额外做一次同版本 passthrough 控制；真正改变 backend retention/池/拓扑时，才需要新条件下一次 native 控制。索引/新成本分别与相应 exact V5 独立配对，避免组合多项变化或换分母制造收益。

代码完成不代表 BF16 容量或 hit50 首次分叉状态已解决。状态不存在或已替换时，恢复、过滤、负载模型都不能凭空恢复 KV；保持 native 或不宣称该场景收益是合法结果。服务器退出门通过后，再决定候选是否升为默认及是否接近论文收益。
