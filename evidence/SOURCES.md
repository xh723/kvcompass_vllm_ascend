# 固定来源

- 用户提供的论文：工作区根目录中的 `2610.24179v1.pdf`，26 页。全文提取保存在本目录 `paper_fulltext.txt`；来源 SHA256 见 manifest。
- 用户提供的作者仓库：`../KVCompass`，Git HEAD `dd2bf779b66dc850fb8db65d978e3bf54a81184e`。构建脚本引用其原生 binding 和 vendored Smash；没有复制整个仓库，也没有修改其源文件。作者根目录 MIT license 保存在 `third_party/KVCompass_LICENSE.txt`。
- 用户提供的 `../vllm-ascend-0.30.0`，以本地文件内容为准；该目录没有 `.git` 元数据，不能推断它就是官方 tag 的无修改 checkout。
- 用户提供的 devkit：`C:/Users/Administrator/Downloads/asc-devkit-9.1.0/asc-devkit-9.1.0`，`version.cmake` 为 9.1.0；它不代表 Linux 服务器安装版本。
- 更新：用户于 2026-11-19 确认 Docker 安装的 CANN 为 **9.2.1**；汇总保存在 `server_feedback_2026-11-19.json`，原始 preflight/事件 trace 尚未收到。上述 9.1.0 devkit 仅为历史参考。
- 新 Runtime 参考目录：`../runtime-v9.2.1/runtime-9.2.0`（从项目根目录定位到工作区兄弟目录），组件版本为 9.2.0；核对了 `acl_rt.h` 中异步 copy 和 event 完成接口。它不覆盖容器已确认的完整 CANN 9.2.1。
- 补充的 upstream vLLM 源码固定到 [v0.30.0](https://github.com/vllm-project/vllm/tree/v0.30.0)。本目录保留必要 Python 文件及 Apache-2.0 LICENSE，文件头原样保留。它们用于接口审计及无 NPU 的原始协议测试，不是完整可安装的 vLLM。

`source_manifest.json` 记录路径、SHA256 和补充源码下载 URL。固定上游源码只作为开发证据；目标机器若安装了相同版本号的不同补丁，应以 preflight 的源码记录和真实事件决定适配。
