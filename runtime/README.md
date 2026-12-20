# TriForge 内置便携运行时 (`runtime/`)

本目录将 Windows 11 下的核心运行时依赖随项目就地整合，实现解压或拉取 `target\release\triforge.exe` 后零额外配置直接启动：

- `runtime/rocm/`:
  - `gfx1150_qwen4.hsaco`（~24 KB）：由 ROCm `hipcc` 预编译的 Radeon 880M (`gfx1150`) Wave32 融合算子机器码。
  - `amdhip64_7.dll`（~16.7 MB）：自包含 HIP 运行时动态库（仅依赖 Windows 系统 DLL）。
  - 注：4.05 GB 的 `hipcc.exe` / ROCm C++ 工具链属于**编译期编译器**，运行期无需携带，仅当修改 `kernels/gfx1150_qwen4.hip` 并重新编译内核时才需调用。
- `runtime/flm/`:
  - FastFlowLM 便携运行包（`flm.exe`、`*.dll`、`model_info.json`、`model_list.json`、`xclbins/` 及 `LICENSE_RUNTIME.txt` / `LICENSE_BINARY.txt` / `THIRD_PARTY_NOTICES.txt`），不含 `include/`、`lib/`、`share/` 开发头文件。

## 运行时自动发现优先级

1. 显式环境变量 / 参数覆盖：`TRIFORGE_FLM_BIN`、`TRIFORGE_HIP_DLL`、`--hsaco <PATH>`
2. 项目与可执行文件内置路径优先：`<exe_dir>/runtime/*` → `<exe_dir>/../../runtime/*` → `<cwd>/runtime/*`
3. 系统 `PATH` 与默认系统安装目录（`C:\Program Files\flm\`、`C:\Windows\System32\`）

## 刷新与打包便携发布包

```powershell
# 从本机已安装的 ROCm / FLM 同步更新 runtime/
.\scripts\bundle_win11_runtime.ps1

# 同步生成开箱即用的便携分发目录 dist\TriForge-win64\
.\scripts\bundle_win11_runtime.ps1 -PackageDist
```
