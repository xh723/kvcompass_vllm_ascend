# main 0.17.1：同步独立 KVCompass 改动

## 1. 分支差异审核

本次来源为 `main_oscar` 的 `6f54e57`（0.20.0），目标原始版本为 `main` 的 `697d3a5`（0.17.0）。仓库实际分支名使用下划线 `main_oscar`。

缓存目录、事件适配、索引、identity、路由评分/准入、belief、metrics、预留释放、唯一派发与回退、prefix learning、原生 retention/replacement 实现在两分支一致。OSCAR 分支没有另一个未同步的 KVCompass 路由算法版本。以下按实际依赖同步，不将整个分支合并到 main。

| 差异 | main 的处理 |
| --- | --- |
| 原生 `--profiler-config` 启动入口 | 完整同步，默认关闭 |
| `batch_profile.py`、`summarize_batch_profile.py` | 完整同步，与来源文件逐字节一致 |
| 通用 profiler entry point 和启动参数保护 | 同步；保留已有 Ascend/inprocess 插件名单 |
| 通用批形回归 | 同步；来源中 OSCAR 专用的组合测试改为独立原生 loader 测试 |
| `diagnostics.py` 的 OSCAR scheduler 安装调用 | 排除，保留原生 main 文件 |
| OSCAR 强制 BF16/FP32 状态参数 | 排除；原生模型、量化与状态配置沿原路径 |
| `src/.../oscar*`、vendor、CANN、源码锁、专用证据与工具 | 排除 |
| OSCAR extras/entry point/package-data/package discovery | 排除 |
| 0.20 的 seq16/预算候选工具、OSCAR preflight 与功能门 | 排除，它们依赖 OSCAR runtime 配置契约 |
| `.gitignore` 的 build/dist 规则 | 同步通用规则 |

main 独立发布为 **0.17.1**，不复用组合分支0.20.0版本号。默认服务仍走原有原生模型/缓存/选路；新增观测仅显式启用时生效。包发现限制为带 `__init__.py` 的 KVCompass 包，避免切分支残留的空目录或字节码被识别成子包。实际 wheel 验收使用干净源码目录，避免旧 `build/lib` 污染。

## 2. 更新纯 KVCompass 部署

```bash
git switch main
git pull --ff-only origin main
python -m pip install -e '.[test]'
python -m pytest -q
```

如果从组合部署切换，在启动新进程前清理本shell的旧启用变量，并使用**原生模型对应的 KVCompass 路由配置**，不能将压缩 runtime JSON 或绑定压缩 namespace 的路由文件用于原生后端：

```bash
unset KVCOMPASS_OSCAR_ENABLED OSCAR_ENABLED OSCAR_TARGET_CONFIG OSCAR_BUILD_MANIFEST
unset KVCOMPASS_OSCAR_DP_SIZE KVCOMPASS_OSCAR_ROUTING OSCAR_TRACE_DIR
unset KVCOMPASS_NPU_PROFILE_DIR KVCOMPASS_BATCH_PROFILE
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model,kvcompass_inprocess

# 以下使用原来已验收的原生模型与实际拓扑/配置；不套用组合分支的配置。
: "${MODEL_PATH:?Set the existing native model directory}"
: "${KVCOMPASS_INPROCESS_CONFIG:?Set the matching native KVCompass routing config}"
# 原进程停止后，按原supervisor/nohup使用：
bash scripts/serve_active.sh
```

`serve_shadow.sh` 与直接 `serve_backend.sh` 的 A0/off 用法保持。DP/TP、模型长度、量化、graph、retention、观测开关和设备编号沿用已有原生启动条件；本次同步不要求重新跑完整AISBench或替换冻结A0。确认新版本、实际模型、`/health`、`KVCOMPASS_LAYOUT`、已有active功能门与结算状态即可。新的本地启动回归只模拟vLLM入口和native对象，不冒充真实910B4启动验收。

## 3. 可选原生 profiler 与批形范围

正常性能测试保持两个变量 unset。需要诊断时，在独立启动前设置：

```bash
export KVCOMPASS_NPU_PROFILE_DIR="$PWD/results/native_profile"
export KVCOMPASS_BATCH_PROFILE=1
# 重启诊断进程，使用原生启动脚本和已有AISBench命令、自有数据、C64/512。
curl --fail -X POST http://127.0.0.1:2411/start_profile
# 约10秒后
curl --fail -X POST http://127.0.0.1:2411/stop_profile

python scripts/summarize_batch_profile.py \
  --trace /实际路径/单个worker/trace_view.json \
  > results/native_batch_shapes.json
```

启动器检查 `--profiler-config` 支持，JSON编码目录（包括空格），在显式 `VLLM_PLUGINS` 名单中补入 `kvcompass_batch_profile`。batch标注要求profiler目录；仅设置目录也可保留普通原生profiler而不加批形hook。

记录位于 `_model_forward` 外：batch、prefill/decode请求与token数、padding、query/context范围、DP index和graph dispatch。读取已有CPU元数据，不修改输入/输出，不添加设备读取或同步；dummy/capture不计入，原生异常照常传递。当前仅支持无MTP/无DBO的q1 decode契约，无法核对时标`unavailable`而不推测。

汇总保留worker pid/tid与阶段、批形、上下文4K桶，不能将多TP worker的调用数当独立模型step。CPU范围时长不是NPU算子时延，`FULL` dispatch不等于已证明graph replay；实际replay证据不足仍报unavailable。正式性能测试前重新启动、关闭profiler，并沿用AISBench完整指标。

## 4. 回归范围

本次检查覆盖：

- 既有纯KVCompass测试，包括原生selector唯一调用、active/shadow、abort、缓存事件与预留结算。
- 阻止导入OSCAR模块时的inspection scheduler初始化。
- 实际Bash启动脚本的A0/off、shadow、active参数与插件名单，以及profiler目录空格处理。
- 批形分类、dummy排除、异常清理、导入不触发Torch/NPU、汇总不虚报设备时间。
- 干净wheel的包名/entry points、安装后CLI及普通导入，不含OSCAR包、依赖或入口。

这些检查验证源码和host启动契约。模型权重加载、真实KV池分配、graph capture和NPU算子执行仍由原服务器功能门确认。
