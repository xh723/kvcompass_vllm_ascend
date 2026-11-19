# 固定来源

- 用户提供的论文：工作区根目录中的 `2610.24179v1.pdf`，26 页。全文提取保存在本目录 `paper_fulltext.txt`；来源 SHA256 见 manifest。
- 用户提供的作者仓库：`../KVCompass`，Git HEAD `dd2bf779b66dc850fb8db65d978e3bf54a81184e`。构建脚本引用其原生 binding 和 vendored Smash；没有复制整个仓库，也没有修改其源文件。作者根目录 MIT license 保存在 `third_party/KVCompass_LICENSE.txt`。
- 用户提供的 `../vllm-ascend-0.30.0`，以本地文件内容为准；该目录没有 `.git` 元数据，不能推断它就是官方 tag 的无修改 checkout。
- 用户提供的 devkit：`C:/Users/Administrator/Downloads/asc-devkit-9.1.0/asc-devkit-9.1.0`，`version.cmake` 为 9.1.0；它不代表 Linux 服务器安装版本。
- 补充的 upstream vLLM 源码固定到 [v0.30.0](https://github.com/vllm-project/vllm/tree/v0.30.0)。本目录保留必要 Python 文件及 Apache-2.0 LICENSE，文件头原样保留。它们用于接口审计及无 NPU 的原始协议测试，不是完整可安装的 vLLM。

`source_manifest.json` 记录路径、SHA256 和补充源码下载 URL。固定上游源码只作为开发证据；目标机器若安装了相同版本号的不同补丁，应以 preflight 的源码记录和真实事件决定适配。
