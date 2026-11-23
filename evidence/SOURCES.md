# 固定来源

- 0.7.1 业务 AISBench 六次反馈见 `server_feedback_aisbench_v071_2026-11-23.json`，两份用户原文作为 `server_aisbench_*_2026-11-23.txt` 保留；是用户汇总，不是原始 AISBench JSON/CSV 或开发端 NPU 复测。最初 warmup=1 的 A0 rejected 尝试、实际输入大于 32768、SHA 仅有前缀及单次配对限制均保留。用户后续明确纠正 50% 路径为 `32k_233_hit50_mean20`，旧 requirements 记录作为历史原话保留，当前 registry 使用纠正值。
- 0.8.0 复核本地论文 §5.2 图11/13、§5.3 图12/14：最大复用不等于最大吞吐，图12的 1.3–14 倍针对 P99 TTFT，不能作为本机吞吐目标。新增 `benefit_core_freeze_v080.json` 固定本轮准入实现；旧 v063/v070 freeze 及全部固定上游/作者/native 源文件保持不变。
- 2026-11-23 业务评测方向：用户确认服务器已经安装 AISBench 并下载 `aisbench_auto_tools_prefix`，要求直接使用三个自有 GSM8K 格式文件，不另实现 AISBench。要求与路径见 `business_benchmark_requirements_2026-11-23.json`；开发端未读取原始数据或执行服务器测试。
- 只读核对 [用户工具仓库](https://github.com/rayn-zzz/aisbench_auto_tools_prefix/tree/d9c24f3822dfdcf01545388561d6138e059851e4) 的显式 dataset、临时配置、warmup、重试和 CSV 汇总路径，并参考 [官方 AISBench](https://github.com/AISBench/benchmark/tree/842d0dd6b87a3a8620b6931aafa1b9089d91485f) 的 GSM8K 模板、chat 模型、retry、分位数与原始指标输出。提交号与 LF 归一化 SHA 见 `aisbench_tools_source_audit.json`；没有在本项目附带、安装或改写这些项目。服务器安装版仍需按实际源码核对，不要求更新到参考提交。
- 用户提供的论文：工作区根目录中的 `2610.24179v1.pdf`，26 页。全文提取保存在本目录 `paper_fulltext.txt`；来源 SHA256 见 manifest。
- 用户提供的作者仓库：`../KVCompass`，Git HEAD `dd2bf779b66dc850fb8db65d978e3bf54a81184e`。构建脚本引用其原生 binding 和 vendored Smash；没有复制整个仓库，也没有修改其源文件。作者根目录 MIT license 保存在 `third_party/KVCompass_LICENSE.txt`。
- 0.3.0 在项目根目录 `third_party/kvcompass/` 附带 18 个原样上游文件（最小 C++ include 闭包、三个 Python adapter 和 MIT license），保留第三方版权头和 Apache license 文本；该目录有独立 SHA256 manifest。默认 native 构建/导入使用此副本，显式 original_root 仍可使用外部源码。
- 第二轮服务器反馈：`server_feedback_v2_2026-11-19.json`、`server_config_v2_reported.json`。M2/M3 通过、beta 校准和探索性性能表由用户报告；原始样本留在服务器，未将汇总伪造为原始日志。
- 第三轮服务器反馈：`server_feedback_v3_2026-11-19.json`。安装版 internal LB 不读取前缀、OpenAPI 无 reset 路由；aarch64 编译通过但首次 insert SIGSEGV。仅收到的 SHA 前缀明确标记为前缀，不补造完整 SHA。当时 0.3.1 修复待测，后续通过结果见下一条。
- 后续 0.3.1 验收反馈：`server_feedback_v031_2026-11-19.json`。ARM 修复、2000 次 CP/DP oracle、回放和真实 cached=7680 均通过；nonmember false-hit=5.56%，保留该实测。该结果由用户报告，不是开发端执行。
- 用户新提供的 `../KVCompass_vLLM-Ascend_910B4_实施方案.md` 已完整阅读，摘要取舍见 `implementation_plan_review.json` 和 `docs/08_native_portability_and_inprocess_plan.md`；文件哈希记录在 manifest。它是设计参考，不是已实现代码或实机证据。
- 0.3.1 的 native 修复在构建输出的独立副本应用；18 份附带上游源文件及其 manifest 保持不变。`native_portability_revision1.patch` 是准备逻辑生成的可审阅差异，不需要服务器手动应用。
- 用户提供的 `../vllm-ascend-0.30.0`，以本地文件内容为准；该目录没有 `.git` 元数据，不能推断它就是官方 tag 的无修改 checkout。
- 用户提供的 devkit：`C:/Users/Administrator/Downloads/asc-devkit-9.1.0/asc-devkit-9.1.0`，`version.cmake` 为 9.1.0；它不代表 Linux 服务器安装版本。
- 更新：用户于 2026-11-19 确认 Docker 安装的 CANN 为 **9.2.1**；汇总保存在 `server_feedback_2026-11-19.json`，原始 preflight/事件 trace 尚未收到。上述 9.1.0 devkit 仅为历史参考。
- 新 Runtime 参考目录：`../runtime-v9.2.1/runtime-9.2.0`（从项目根目录定位到工作区兄弟目录），组件版本为 9.2.0；核对了 `acl_rt.h` 中异步 copy 和 event 完成接口。它不覆盖容器已确认的完整 CANN 9.2.1。
- 补充的 upstream vLLM 源码固定到 [v0.30.0](https://github.com/vllm-project/vllm/tree/v0.30.0)。本目录保留必要 Python 文件及 Apache-2.0 LICENSE，文件头原样保留。它们用于接口审计及无 NPU 的原始协议测试，不是完整可安装的 vLLM。
- 0.4.0 补充固定 `vllm/v1/engine/__init__.py`、`vllm/plugins/__init__.py` 与 `vllm/v1/metrics/stats.py`，审计 general plugin、渲染后请求、engine_index 和 PrefillStats 契约。下载 URL 与 SHA256 见 manifest；R2 的 selector/completion/abort CPU 对照执行此前固定的 core_client.py 原函数体。
- R2 服务器验收反馈：`server_feedback_v040_2026-11-20.json`，18/18 checks、真实 cached=7680、abort 与全计数结清由用户报告。仅收到配置/source SHA 前缀，未补造完整 digest。0.5.0 R3 继续使用相同固定三方法契约，没有下载或替换上游源码。
- R3 服务器验收反馈：`server_feedback_v050_2026-11-20.json`，23/23、16 dispatch/finish、真实 cached=7680、busy holder 让位、阶段释放和关闭/恢复通过。混合 timing、估计预留与未激活 belief 的解释边界一并记录；0.6.0 尚无服务器测试结果。
- 后续 0.6.0 服务器反馈：`server_feedback_v060_2026-11-20.json`，native API 23/23、真实事件/metrics 断流 9/9、分组 identity 主导及独立重启的 A0/A3/A4 pilot。单 seed 无净收益、A3 首次失败与重跑均保留说明；raw artifacts 未复制到本机。0.6.1 使用相同固定源码契约与 native binary，未替换上游文件。
- 0.6.1 探测反馈：`server_feedback_v061_2026-11-20.json`，32K 热冷配对 12/12、hot cached=32640 / cold=0；后端仍是 0.6.0。A3 的 525 partial / 468 全零声明不支持全副本同热归因；0.6.2 修复健康流定时目录遗忘，旧 trial 的具体影响需用 counter delta 与实际 cache 反馈审计。本轮未替换任何上游源码。
- 0.6.2 验收反馈：`server_feedback_v062_2026-11-20.json`，旧 A3 clear=16、423/468 全零目录请求实际命中；lease 125s 与 ARM identity key 一致性通过。427 个 selected-zero 请求与 token 总量按独立口径记录；精确总量字段尚需以 raw JSON 为准。0.6.3 只增加 P1 流程与测量，没有替换固定上游源码或调整评分系数。
- 0.6.3 P1 反馈：`server_feedback_v063_2026-11-20.json`，1000/1000、14/14、clear/漏报清零，长尾改善，当前原生净收益尚无同期证据。`benefit_core_freeze_v063.json` 固定 8025f6b 的 15 个推理模块（版本常量除外）；0.6.4 只做测量/分析，没有替换算法或固定上游代码。
- 启动采集另在线核对官方 v0.30.0 的 [CLI 单 API 分支](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/cli/serve.py#L139)、[API entry](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/launchers/api_server/entry.py) 和 [日志装饰](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/utils/system_utils.py#L218)。这些只作路径设计依据，未替换或新增固定上游源码副本；实际 argv/环境仍由服务器采集验证。

`source_manifest.json` 记录路径、SHA256 和补充源码下载 URL。固定上游源码只作为开发证据；目标机器若安装了相同版本号的不同补丁，应以 preflight 的源码记录和真实事件决定适配。

0.7.0 补充审核：本地 PDF 图11–15（第14–17页）及作者 LoadTracker、路由调用和 SSE 客户端的完成生命周期，新增所读源文件 SHA。0.6.4 同期汇总与窗口/ReadError 补充保存在 `server_feedback_v064_2026-11-20.json`；原始服务器日志未复制到开发端。`paper_implementation_audit_v070.json` 记录口径差异与计算结果，`benefit_core_freeze_v070.json` 固定新模型和 legacy 对照所用 core；旧 v063 freeze 不变。

0.7.1 补充反馈：`server_feedback_v070_2026-11-23.json` 记录校准通过及 L0 惰性 status 启动死锁。已通过现有 factory/runner 源码确认时序不兼容，并新增 active 全流程回归。原始模型/校准文件仍由服务器保留，不重建或补造完整系数。v070 的 16 个推理文件 SHA 保持不变。
