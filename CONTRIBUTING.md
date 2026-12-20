# Contributing to TriForge (三硅锻炉)

感谢参与 **TriForge** 裸金属三硅异构推理框架的工程共建。为保证在 32.0 GB 统一内存 Windows 11 设备上的确定性低延迟与零崩溃稳定性，提交 Pull Request 前请遵循以下工程准则。

## 1. 零重型外部依赖红线

- 工作区严格保持 **0 外部 `crates.io` 依赖**，所有 JSON 解析与序列化统一走内置 `crates/qwen4-json`，确保 `cargo build --release --offline --bins` 在完全断网环境下始终通过。
- 严禁引入 `tokio`、`openssl-sys`、`bindgen` 或需要 CMake/LLVM 本地编译链的第三方 C 包装库；Win32 IOCP、动态 `amdhip64.dll` 与 FastFlowLM 本地套接字均通过标准库与最小化 FFI 直连。

## 2. 热路径零分配与 SIMD 安全边界

- 解码与 Prefill 循环内（`qwen4-core/src/model.rs`、`qwen4-kernels-zen5`）不得出现每 Token 动态堆分配（`Vec::new`、`Box::new`、`format!`），所有中间张量必须从 64 字节对齐的 `AlignedExecutionWorkspace` 切分。
- 任何新增的 `AVX-512`（`VBMI` / `VNNI` / `BF16`）`unsafe` 算子必须同时保留标量或 `AVX2+FMA` 回退路径，并在 `CpuIsaCapabilities::detect()` 运行时门禁保护下分发，算子余弦相似度需满足 $\ge 0.9999$。

## 3. 32.0 GB 统一内存双红线准入测试

- 修改 `qwen4-hal-npu` 或模型目录参数时，必须验证 Windows 11 `27.8 GiB` 可用物理池与 `13.9 GiB` NPU 50% 共享内存上限两道守卫均正常拦截超限模型。

## 4. 提交前自检清单

1. 运行 `cargo build --release --bins` 确认 `triforge.exe`、`qwen4.exe` 与 `qwen4-baremetal.exe` 零警告通过编译。
2. 运行 `.\target\release\triforge.exe doctor` 与 `.\target\release\triforge.exe bench-10x --threads 8 --span 16` 附上实机吞吐与内存工作集数据。
3. 若改动了 `crates/qwen4-cli/ui/console.html` 或 `/foundry/admin/*` 接口，确认亮/暗双主题渲染与端口热切换正常。
