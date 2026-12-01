# 0.18.1：DP 进程视角契约修复与旧插件清理

本版修复服务器在 `6bb05d6 / 0.18.0` 上发现的启动阻断，继续使用 `fix_main`。不改变 retention、β、λ、评分、模型或 KV 池，不需要因此重测固定 A0。

## 1. DP2/DP4 契约错误及修复

mp 后端的 EngineCore 可看到 `parallel_config.data_parallel_size=1`，而 API 管理2/4个真实 engine。0.18.0 错将这个局部值放进全局 workers 契约，导致 StateClient/restore 每轮拒绝并回退；661个旧 CPU 测试没有覆盖该真实视角差异。

现在分别记录：

| 字段 | 含义 |
| --- | --- |
| `dp_size`、`dp_size_scope=engine_process` | EngineCore 的局部观测值，允许为1 |
| `global_dp_size` | 启动器验证后传入的全局 DP 数 |
| `global_dp_size_source=launcher_environment` | 来自 `KVCOMPASS_GLOBAL_DP_SIZE`，不是从当前 rank 猜测 |
| `contract.workers` | 只采用显式全局数，不再取局部 dp_size |

`serve_backend.sh` 在验证 DP×TP 与卡数后，自动导出 `KVCOMPASS_GLOBAL_DP_SIZE="$DP_SIZE"`，所有 EngineCore 继承一致值。DP2×TP4 应为 `dp_size=1 / global_dp_size=2 / workers=2 / tp=4`；DP4×TP2 对应全局4、TP2。若直接用 vllm 命令且没有这个 hint，contract.workers 为 null，表示引擎不知道全局数；API 仍严格验证 native client 管理的完整 ranks 为 `0..cfg.workers-1`，并逐端口核对实际 rank、epoch、布局和覆盖，不能用局部1伪造全局数。

显式全局数与 API 不符、rank 错误、缺必需组、模型/缓存契约冲突仍拒绝。没有把所有 workers 检查删除或改为无条件通过。新增回归覆盖 DP2/DP4、进程 local=1、process_name 身份、含/不含 launcher hint、原生 client rank 集合、真实 TCP StateClient 全 rank 恢复，以及唯一派发/finish 和计数结清。

## 2. 插件报错的安装来源

`No module named 'kvcompass_ascend.oscar.plugin'` 不应作为正常启动噪音保留。vLLM 从已安装 distribution 的 entry_points 加载插件；源码 pyproject 已删除入口，也不代表旧 metadata 被删除。本机复现了根目录旧 `kvcompass_ascend.egg-info`（0.20.0，含 kvcompass_oscar）与 src 下新 egg-info 同时存在的情况。

本版：

- 包发现只允许当前平铺的 `kvcompass_ascend` 包；构建重新创建自身生成包目录，不复用旧 build/lib 的子包、vendor 或模块。
- 删除运行时代码中的旧组件关联说明；启动器清除遗留组件环境变量和退役插件名，同时保留 Ascend/model/inprocess/profile 等当前插件配置。
- 启动前运行实际安装元数据检查；未知/退役的本项目插件入口、缺失新入口或残留 namespace 会失败并给出所属 distribution、版本、路径。不是屏蔽 import ERROR 后继续运行。
- 提供独立的 clean reinstall，归档本 checkout 中根目录及 src 的旧 egg-info、退役 namespace 和 build 缓存，再卸载旧项目分发并安装当前 checkout，最后用新解释器验证入口和实际源路径。

当前没有该组件的算法、kernel、配置或插件入口。历史说明和负向回归中的名称保留用于解释/检测残留；独立参考源码目录不参与本包构建。清理只针对本工程生成物，不删除 `.build/native_v031`、模型、CANN、results、其它项目；本地生成物备份在 `tmp/retired-install-*`，不会提交 Git。

## 3. 服务器更新顺序

在服务相同的 Docker/Python 环境，先按原运维方式停止 API 和 EngineCore，再执行：

```bash
git switch fix_main
git pull --ff-only origin fix_main

# 不只是再次 pip install；此步骤覆盖根目录和 src 两份旧 metadata。
python scripts/reinstall_clean.py
python -m kvcompass_ascend.installation --source-root "$PWD"
python -m pytest -q
```

clean reinstall 使用当前 Python、无依赖升级、无 build isolation；沿用已安装的 setuptools/wheel、运行依赖与 native binding，不编译 NPU 算子。必须 exit=0 / passed=true，注册项仅有本项目当前的 `kvcompass_inprocess` 与 `kvcompass_batch_profile`；版本应为0.18.1。若仍报告其它 distribution 注册旧目标，保留其 owner/path JSON，不绕过检查启动。

已有正确的 V5 配置继续使用，其 API workers 必须为实际2/4。若0.18.0曾写出错误 `engine_contract.workers=1`，不能沿用；用先前对应模型/拓扑、保留共享β的未绑定 V5 配置 bootstrap，再按 docs/33 重新生成完整契约。不要把 API workers 改成1，也不要关闭 engine state 绕过。旧错误布局日志保留用于故障记录，不再生成正式新配置。

替换策略契约修复后使用 `engine-layout-v2`。升级旧绑定时，以同部署的未绑定 exact V5 配置启动采集布局，或复制原 V5 JSON 并在副本中仅将 `engine_contract` 设为 `null` 用于采集。核对所有 rank 的实际替换策略，并在启用 `reuse_priority` 时核对保护比例。随后用 [HBM 配置生成流程](33_single_host_hbm_fix_main.md) 将新契约写入新目录，再使用生成的配置启动正式服务。该过程复用原配置的 β。目录回收可通过 status 中的 `metadata_descriptors_reclaimed` 和 `metadata_capacity_clear` 计数核对。

保持本轮其它条件不变，通过原启动器重新启动。启动器会自行设置全局 hint；直接手写 vllm 命令时，DP2额外显式导出 `KVCOMPASS_GLOBAL_DP_SIZE=2`（DP4为4），仍需使用 inspection scheduler 才有状态服务。

```bash
python -m kvcompass_ascend.readiness \
  --config /本轮实际配置.json \
  --status /本轮实际status.json --mode active --timeout 120
```

验收：

1. 启动不再出现退役插件加载 ERROR，当前 metadata 检查通过。
2. 所有 rank 新布局中局部/全局数含义明确；标准启动 DP2 的 global=2，DP4的global=4。
3. 无 token 探针也能 ready/effective_active=true，所有 rank layout_verified=true、coverage=complete、fresh=true。
4. 不再循环出现 engine DP topology differs；engine_progress 不再停留 not received（可有引擎尚未采样的独立 available=false，不能与传输未收到混淆）。
5. 继续 docs/33 第4节真实恢复/holder/cached 功能门。功能全部通过后，才恢复原80% AISBench、512输出、C64；保持 hbm_load_mode=off 和 exact，暂不混入新成本/索引候选。

反馈安装检查JSON、各rank新layout、readiness、恢复门JSON及最终status即可；这次启动缺陷修复不以额外完整性能 trial 代替功能验收。CPU/TCP/打包/安装回归不等同于 NPU 验收。
