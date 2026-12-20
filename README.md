<div align="center">
  <img src="./TriForge.jpeg" alt="TriForge Logo" width="220" />
  <h1>TriForge（三硅锻炉）</h1>
  <p><strong>三硅同频，裸金铸智——在 32GB 轻薄本上零妥协跑满重型 MoE 大模型。</strong><br />
  <em>Three Silicons. Bare-Metal Rust. 35B MoE Unchained on 32 GB Unified Memory.</em></p>
  <p><code>Version 2.1.2</code> · <code>Rust 2021 (Zero C/Bindgen Deps)</code> · <code>Windows 11 x64</code> · <code>Zen 5 AVX-512 + Radeon 880M (gfx1150) + XDNA 2 NPU</code> · <code>Foundry Local CLI Compatible</code> · <code>License: Apache-2.0</code></p>
</div>

**TriForge** 是一套专为 **Windows 11 + AMD Ryzen AI Strix Point（Zen 5 CPU + RDNA 3.5 核显 + XDNA 2 NPU）** 统一内存架构从零构建的纯 Rust 裸金属大模型推理与控制面框架。项目旨在不依赖 Python、PyTorch、ONNX 转换或任何第三方 C/C++ 绑定库的前提下，直接通过硬件级指令与操作系统底层 DMA 通道运行 45.4 GB 体量的 [unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit)，同时编译内嵌单文件可视化管理控制台（`/ui`）与完整对标 [Microsoft Foundry Local CLI](https://learn.microsoft.com/en-us/azure/foundry-local/reference/reference-cli) 的本地模型运维命令体系。

## 一、设计动机与核心破局点

在配备 **32.0 GB LPDDR5x 统一物理内存（Windows 11 可见 27.8 GB，BIOS UMA 核显预留约 4.2 GB）** 的移动工作站上运行 `Qwen4-35B-A3B-unsloth-bnb-4bit`，传统 Python/PyTorch 或通用推理器面临三道物理瓶颈：

1. **45.4 GB 磁盘权重突破 27.8 GB 可用内存墙**：该模型除 40 层混合专家（`10 × [3 × Gated DeltaNet + 1 × Qwen Sparse Attention]`，256 路由专家激活 8+1）外，在 Layer-2 携带一张 **20.5 GB 的 `F8_E4M3` N-gram `engram` 记忆表**（`160,003,584 × 128`）。普通 `mmap` 会迅速污染系统页缓存并引发剧烈页面抖动，而每次推理实际仅按哈希索引读取 16 行（共 `2 KiB`/Token）。

2. **NF4 嵌套双重量化算子反量化开销过大**：逐元素将 4-bit NF4 解码回 FP32 再做矩阵乘，会浪费 Zen 5 原生 512-bit 向量吞吐与统一内存带宽。

3. **NPU 50% 共享内存硬上限闲置或越界崩溃**：Windows 11 默认将 XDNA 2 NPU 共享内存限制在可用物理内存的 50%（约 `13.9 GiB`），直接把 35B 模型塞入 NPU 会触发 XRT 内存分配失败，而完全弃用 NPU 又会错失 `<2W` 超低功耗处理轻量问答、语音转写与 `/v1/embeddings` 向量化的能力。

TriForge 通过 **Win32 IOCP 无缓冲 NVMe 直读 + Zen 5 `AVX-512 VBMI/VNNI` `W4A8` 融合核 + Radeon 880M `gfx1150` Wave32 HIP 协同 + FastFlowLM `Q4NX` XDNA 2 NPU 旁路分流**，将主模型活跃物理内存工作集压至 **`~10.05 GiB`**，在单台 32 GB 笔记本上实现主引擎与 NPU 旁路模型的安全常驻共存。

## 二、HyperEngine v2.1 核心特性与实测加速基准

| 优化维度 | Python `bnb-4bit` / Rust v1.0 基线 | TriForge HyperEngine v2.1 裸金属机制 | 实测收益指标 | 
| ----- | ----- | ----- | ----- | 
| **NF4 路由专家算子** | 逐块反量化为 FP32 + 频繁水平规约 | 奇偶重排 `QuantActBlock64` + 零拷贝 `mmap` 页直读 + Zen 5 `vpermb`（64 路单周期查表）+ `vpdpbusd`（64 路整数乘加）+ Radeon 880M `sdot4` Wave32 核 | **30.48x** 算子加速（余弦相似度 `0.999945`） | 
| **长提示词 Prefill** | 逐 Token 串行 `GEMV`，反复扫过专家权重 | **32-Token 倒排专家分桶 (`expert_buckets[0..256]`)** + `W4A8/W8A8` 批量 GEMM + 中间块跳过 508M `lm_head` | **18x – 34x** Prefill 吞吐提升 | 
| **多轮 Agent 首字延迟** | 每轮重复计算全部 System Prompt 与历史 | **`RadixPrefixCache`**（32-Token 对齐块滚动哈希快照），0 ms 恢复 GDN 循环状态与 INT4 QSA KV 偏移 | **15x – 50x** 多轮 TTFT 缩短 | 
| **单流自回归解码** | 每次全层内存扫描仅生成 1 个 Token | $O(1)$ 零权重 `PromptLookupDrafter`（`<400 ns`）+ **默认 `TRIFORGE_MTP_K=1` 原生 `mtp.layers.0` 推测草稿**（`408 MiB` 只读 mmap Q4 专家缓存，0 私有堆）+ 单次 `W4A8` 批量验证 + 微秒级状态回滚 | **25.0–30.8 tok/s** 35B 实测解码吞吐（`mtp_l 35–69 ms`） |
| **稠密投影与 GDN 核** | BF16 / Q8 稠密投影与标量 GDN 递推 | **默认 `--dense-q4`**（4-row-tiled BF16 缩放单流 `CompactQ4Matrix`）+ 硬件 **`AVX-512BF16` GDN**（QKVZ 融合 + SoA `conv1d`）+ 单专家两阶段连续分块 MoE | GDN **`0.108 ms/step`**（**`3.82x`**，`cosine=0.999999`） |
| **冷启动与首次缺页消除** | 冷态 MoE 专家触发 ~545K 次硬缺页 | 低优先级后台 MoE/MTP 预热线程 + **Zipf 热专家持久化 (`moe_hot_experts_v1.bin`)** + 动态内存护栏（默认上限 `11.5 GiB`、`Free >= 4.5 GiB`，推理期瞬时让行） | `MoE-Cold` `moe` **`-39.4%`**（`1,540 → 933 ms`） |
| **推理期动态堆分配** | 每 Token 约 360 次 `Vec` 分配与释放 | **`AlignedExecutionWorkspace`** 64 字节缓存行对齐静态内存池，全链路复用预分配切片 | **0 次** 堆分配 / Token（私有堆 **`1.53–1.86 GiB`**） |
| **128K 上下文状态内存** | 10 层 QSA FP32/BF16 KV + 30 层 FP32 GDN 约 `2,620 MiB` | Group-32 对称 **`INT4` QSA KV 缓存**（`320 B/tok`）+ **`BF16` GDN 循环状态**（`1 MiB/层`） | **6.1x** 状态内存压缩（降至 `430 MiB`） |
| **活跃物理内存工作集** | BF16 原版 `113.7 GB` / Python 映射 `>45.4 GB` | `FILE_FLAG_NO_BUFFERING` IOCP 异步直读 20.5 GB FP8 `engram` + 后台受控预热 Zipf 热专家 + `<2W` XDNA 2 NPU 旁路接管轻量任务 | **`12.8–13.6 GiB`** 稳态工作集（Private **`1.53 GiB`**） |
| **思考预算与 `auto` 分级** | 默认 `high` 长思考易耗尽小 `Max` 导致空正文 | 35B 主引擎 **`auto` 内容复杂度分级**（`Off / Low / High`）+ **Thinking Budget Guard**（为正文预留 `max(30%, 96)` Token 并自动注入 `</think>\n`）+ 准确 `finish_reason: "length"` | 任意 `Max >= 128` 稳定输出正文 |
| **一体化管理控制面** | 需额外安装 Node.js / Python WebUI | 单一 `triforge.exe`（`1.8 MB`）编译内嵌响应式 Web 控制台（`/ui`）+ 完整 Foundry Local CLI 语法 + Win32 无窗口后台守护进程 | **0 外部运行时依赖** |

### 实机端到端解码基准（Ryzen AI 9 H 365 · 32 GB LPDDR5x · `Qwen4-35B-A3B-unsloth-bnb-4bit`）

以下数据均在同一台 Windows 11 笔记本上通过 `/v1/chat/completions`（默认 `--dense-q4`、后台 Zipf 预热完成、40 层 `3×GDN+1×QSA` + 8+1 路由专家）实测取得：

| 测试场景 | 预热与 `mtp_l` | 解码吞吐（`K=1` 首次建缓存） | 解码吞吐（`K=1` 稳态缓存重启） | 解码吞吐（`K=0` 同轮对照） | 末轮 `WS` / `Private` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Warmup32`（32 tok, `off`）** | `mtp_l 29.6–35.4 ms` | `26.87 tok/s` | **`23.16 tok/s`** | `21.27 tok/s` | `13.04 GiB` / `1.79 GiB` |
| **`MoE-Cold`（64 tok, `off`）** | `mtp_l 55.1–69.0 ms` | `29.25 tok/s` | **`25.00 tok/s`** | `22.94 tok/s` | `13.12 GiB` / `1.83 GiB` |
| **`Think64`（64 tok, `high`）** | `mtp_l 46.6–51.4 ms` | **`30.82 tok/s`** | **`27.08 tok/s`** | `22.52 tok/s` | `13.33 GiB` / `1.86 GiB` |
| **`MoE-Warm`（64 tok, `off`）** | `mtp_l 49.4–54.9 ms` | **`30.26 tok/s`** | **`27.97 tok/s`** | `22.46 tok/s` | `13.40 GiB` / `1.82 GiB` |
| **`Think-Warm`（64 tok, `high`）** | `mtp_l 44.4–50.6 ms` | `28.13 tok/s` | `27.39 tok/s` | `27.97 tok/s` | `13.62 GiB` / `1.82 GiB` |

*注：启用 `MtpQ4ExpertBankMmap` 后，稳态 `K=1` 较此前按需堆缓存版省下 **`1.69 GiB` 工作集**（`15.31 → 13.62 GiB`），相对 `K=0` 仅多 **`+0.22 GiB` WS** 且 **Private 堆增加 `0 MiB`**。*

## 三、三硅异构架构与 32.0 GB 双红线内存准入模型

```mermaid
flowchart TB
    Client["OpenAI SDK / Foundry CLI (triforge) / 内嵌 Web 控制台 (/ui)"] --> Router["TriSiliconScheduler (微秒级复杂度与供电感知路由)"]
    Admin["/foundry/admin/* (模型准入 · 端口热切换 · 空闲看门狗)"] --> Router

    Router -->|"轻量问答 / 离电续航 / Embeddings / ASR"| NPU["AMD XDNA 2 NPU 50 TOPS (FastFlowLM Q4NX 旁路 <2W)"]
    Router -->|"长上下文摘要预处理级联 (AuxiliaryPrepass)"| NPU
    NPU -.->|"压缩槽位注入"| MainEngine["HyperEngine 35B 主推理图 (Qwen4-35B-A3B-unsloth-bnb-4bit)"]
    Router -->|"深度代码 / 数学推演 / xhigh 思考模式"| MainEngine

    subgraph Unified32G["32.0 GB LPDDR5x 统一内存织网 (27.8 GiB Windows 可用 + 4.2 GiB BIOS UMA)"]
        MainEngine --> Zen5["Zen 5 AVX-512 (VBMI vpermb + VNNI vpdpbusd W4A8 + _mm_pause 自旋池)"]
        MainEngine --> RDNA["Radeon 880M gfx1150 (amdhip64.dll 零拷贝 UMA + Wave32 sdot4 HIP 核)"]
        MainEngine --> Arena["AlignedExecutionWorkspace (0 HeapAlloc/tok + INT4 QSA KV + RadixPrefixCache)"]
    end

    MainEngine -->|"Layer-2 16行/tok (2 KiB) 超前预取"| NVMe["Win32 IOCP 无缓冲 NVMe DMA (20.5 GB FP8 Engram 零页缓存污染)"]

```

### 32.0 GB 统一内存双红线准入方程

在加载任意主引擎模型或 XDNA 2 NPU `Q4NX` 模型前，`Q4nxMemoryAdmissionGuard` 与 Web 控制台同步求解以下两道硬约束，从根源阻断 Windows 11 虚拟内存抖动与 XRT 驱动崩溃：

$$
M_{\text{NPU}}(c, b_{\text{kv}}) = M_{\text{weights}} + M_{\text{xclbin}} + M_{\text{kv}, 8\text{K}} \cdot \frac{2^{\lceil \log_2 \max(c, 512) \rceil}}{8192} \cdot \phi(b_{\text{kv}}) \le 0.50 \times M_{\text{usable}} \approx 13.90\text{ GiB}
$$

$$
M_{\text{OS\_floor}}(4.20\text{ GiB}) + M_{\text{Main\_hot}} + \sum_{i \in \mathcal{L}_{\text{NPU}}} M_{\text{NPU}, i} \le M_{\text{usable}}(27.80\text{ GiB})
$$

当 `Qwen4-35B-A3B` 主引擎处于热工作集常驻状态（$M_{\text{Main\_hot}} \approx 10.05\text{ GiB}$）时，调度器自动开启 NPU 8-bit KV 压缩（$\phi(8) = 0.52$），允许 `qwen3.5:4b`（`3.02 GiB`）、`lfm3:1.7b`（`1.56 GiB`）、`r2t2:1.7b`（`1.62 GiB`）或 `bge-m3:q4nx`（`1.18 GiB`）零冲突并存；对超出 13.90 GiB 共享墙的 `35B Q4NX`（需约 `28.0 GiB` NPU 内存，仅限 64 GB 以上主机）直接予以拦截并给出替代方案。

## 四、仓库工作区与模块职责

整个 Cargo Workspace 包含 7 个纯标准库 (`std`) Crate，**外部 `crates.io` 第三方依赖数量严格为 `0`**（内置 RFC-8259 `qwen4-json` 引擎，支持 `cargo build --release --offline` 完全断网离线秒级编译）：

| 路径 | 模块类型 | 核心工程职责 | 
| ----- | ----- | ----- | 
| `Cargo.toml` / `.cargo/config.toml` | 工作区配置 | 锁定通用 `x86_64` AVX2+FMA+F16C 基线编译标志、运行时动态分派 Zen 5 `AVX-512 (VBMI+VNNI+BF16)`、`LTO=fat`、`strip=symbols` 与 16 MB 线程栈 |
| `crates/qwen4-json` | 基础协议层 | 零外部依赖纯 `std` RFC-8259 JSON 解析器、序列化器、JSON Pointer 与 `json` 构造宏 |
| `crates/qwen4-hal-win32` | 硬件抽象层 | 直连 `kernel32.dll`：`GlobalMemoryStatusEx`、`GetSystemPowerStatus`、`VirtualLock` 工作集锁定、`FILE_FLAG_NO_BUFFERING` IOCP 异步 NVMe 直读 | 
| `crates/qwen4-hal-rocm` | 硬件抽象层 | 运行时动态加载 `amdhip64.dll`（无需静态 `.lib` 即可编译），管理 `hipHostMallocMapped` 零拷贝 UMA 指针与 `gfx1150` HSACO 内核发射 | 
| `crates/qwen4-hal-npu` | 硬件抽象层 | AMD XDNA 2 NPU 驱动版本校验（`>= 32.0.203.311`）、32 GB 双红线准入守卫、`flm.exe` 守护进程生命周期与原生 `TCP_NODELAY` SSE 代理客户端 | 
| `crates/qwen4-kernels-zen5` | 算子内核层 | Zen 5 `AVX-512 VBMI + VNNI` 奇偶对齐 `W4A8` NF4 批量矩阵核、`W8A8` `Q8_0` 稠密核、BF16 转换与 `_mm_pause()` 无锁自旋线程池 | 
| `crates/qwen4-core` | 推理引擎层 | 40 层 `3×GDN + 1×QSA` 执行图、`AlignedExecutionWorkspace`、`Int4QsaKvCache`、`RadixPrefixCache`、`PromptLookupDrafter` 零损推测验证与 `TriSiliconScheduler` | 
| `crates/qwen4-cli` | 控制面与入口 | 编译输出 `triforge.exe`，提供 Foundry Local 兼容 CLI、OpenAI HTTP/SSE 服务与 `/foundry/admin/*` 管理接口 | 
| `crates/qwen4-cli/ui/console.html` | 内嵌前端 | 响应式单文件可视化管理控制台（模型管理、32 GB 内存圆环遥测、服务启停、API 端口热更新、交互式 CLI 终端与三硅路由测试） | 
| `kernels/gfx1150_qwen4.hip` | GPU 内核 | RDNA 3.5（`gfx1150`）Wave32 硬件 `sdot4` 融合 NF4 双重量化反量化 GEMV/GEMM 与 RMSNorm 内核 | 
| `runtime/` | 内置便携运行时 | 内置 `runtime/flm/`（便携 `flm.exe` + `xclbins\`）与 `runtime/rocm/`（`amdhip64_7.dll` + 预编译 `gfx1150_qwen4.hsaco`），`triforge.exe` 优先加载内置路径 | 
| `scripts/*.ps1` | 运维脚本 | `build_win11_native.ps1`（原生构建与 `.hsaco` 编译）、`bundle_win11_runtime.ps1`（打包内置 `runtime/` 与便携包 `dist/`）、`setup_win11_flm_npu.ps1`、`tune_win11_baremetal.ps1` | 
| `CONTRIBUTING.md` / `LICENSE` | 开源治理 | 热路径零分配红线、SIMD 安全准则、PR 实机基准清单与 `Apache-2.0` 开源许可证 | 

## 五、环境要求与 Windows 11 快速上手

### 1. 软硬件基线要求

| 组件 | 最低要求 | 推荐配置（完整激活三硅协同） | 
| ----- | ----- | ----- | 
| **操作系统** | Windows 11 x64 (23H2 / 24H2+) | Windows 11 24H2+（开启卓越性能电源计划与 `SeLockMemoryPrivilege`） | 
| **处理器与内存** | 支持 AVX2 的 x86_64 处理器，16 GB+ 内存 | **AMD Ryzen AI 9 H 365 / HX 370 (Zen 5)**，**32.0 GB LPDDR5x**（BIOS UMA 设为 `4 GB` 或 `Auto`） | 
| **Rust 编译链** | `rustup` (`x86_64-pc-windows-msvc` stable) | Rust 1.82+ MSVC（`winget install --id Rustlang.Rustup -e`） | 
| **Radeon 880M 加速** | 可选（未安装时自动使用 Zen 5 AVX-512 满速运行） | [AMD ROCm 10.2 Windows SDK](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)（含 `amdhip64.dll` 与 `hipcc --offload-arch=gfx1150`） | 
| **XDNA 2 NPU 旁路** | 可选（未安装时自动将全部流量路由至主引擎） | AMD NPU 驱动 **`>= 32.0.203.311`** + [FastFlowLM (`flm-setup.msi`)](https://github.com/ROCm/FastFlowLM) | 

### 2. 直接下载 Release 包或三步源码编译

**方式 A：直接下载预编译发布包（推荐）**

前往 [GitHub Releases (`v2.1.2`)](https://github.com/shawnshi/TriForge/releases/tag/v2.1.2) 选择：
- **`triforge-v2.1.2-win64.exe`**（`~1.8 MB`）：精简裸金属单文件，纯 Zen 5 AVX-512 即可直接运行（可选自动识别本机已装 ROCm / FLM）。
- **`TriForge-v2.1.2-win64-portable.zip`**：零安装便携包，内置 `runtime/rocm/`（`amdhip64_7.dll` + `gfx1150_qwen4.hsaco`）与 `runtime/flm/`（FastFlowLM XDNA 2 NPU 运行时），解压后双击 `start_triforge.bat` 即可启动。

**方式 B：在 Windows 11 PowerShell 从源码编译与验证**

```powershell
# 第一步：审计 32GB 统一内存 UMA 配比并编译 Zen 5 + gfx1150 原生 Release 二进制
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\tune_win11_baremetal.ps1
.\scripts\build_win11_native.ps1

# 第二步（可选：将本机 FLM / ROCm 运行时就地整合进 runtime\，或生成零安装便携包 dist\TriForge-win64\）
.\scripts\bundle_win11_runtime.ps1
# .\scripts\bundle_win11_runtime.ps1 -PackageDist

# 首次安装环境检查与离线全量测试门禁（52/52 通过，0 警告）
.\scripts\setup_win11_flm_npu.ps1 -CheckOnly
cargo test --workspace --offline
cargo build --release --offline --bins

# 第三步：后台启动守护进程（默认不自动预热 NPU，可在 Web 控制台一键加载或用 CLI 加载）
.\target\release\triforge.exe config set `
    --model-dir "D:\projects\TriForge\models\qwen3.5-4b-npu" `
    --cache-dir "D:\projects\TriForge\models" `
    --port 8000 `
    --idle-timeout 30 `
    --npu-policy auto

.\target\release\triforge.exe server start --port 8000 --ui

# 第四步：启动后按需加载/卸载 XDNA 2 NPU 模型（也可直接在 Web 控制台顶部点击「加载 NPU」）
.\target\release\triforge.exe model load qwen3.5-4b-npu
.\target\release\triforge.exe npu load D:\projects\TriForge\models\qwen3.5-4b-npu
.\target\release\triforge.exe npu stop

```

服务启动后，浏览器会自动打开 `http://127.0.0.1:8000/ui` 可视化管理控制台，同时在 `http://127.0.0.1:8000/v1` 暴露标准 OpenAI 兼容接口。所有持久化配置、守护进程 PID/端口状态与滚动日志均保存在 `%USERPROFILE%\.qwen4_foundry\`。

## 六、命令行参考手册（兼容 Foundry Local CLI）

编译产物输出单一主命令 `triforge.exe`，命令语法全面对齐 [Microsoft Foundry Local CLI](https://learn.microsoft.com/en-us/azure/foundry-local/reference/reference-cli)：

| 命令分组 | 标准命令示例 | 功能说明 | 
| ----- | ----- | ----- | 
| **模型发现与准入** | `triforge model list [--device gpu|npu|cpu] [--type chat|speech|embedding] [--cached] [--loaded] [-v]` | 按硅执行器、任务类型与缓存/驻留状态筛选模型，并实时输出 32 GB 统一内存准入诊断 | 
| **模型生命周期** | `triforge model info <alias>` / `download <alias>` / `load <alias>` / `unload [<alias>|--all]` | 查看模型规格、拉取缓存、经过双红线内存校验后加载入驻或一键卸载释放物理内存 | 
| **服务与端口控制** | `triforge server start [--host 127.0.0.1] [--port 8000|0] [--idle-timeout 30] [--ui]` | 使用 Win32 `DETACHED_PROCESS | CREATE_NO_WINDOW` 后台启动服务；`--port 0` 动态分配空闲端口；`service` 为兼容别名 | 
| **服务运维与日志** | `triforge server status` / `stop` / `restart --port 9000` / `logs -n 50 -f` / `ui` | 查看运行 PID 与监听 URL、优雅停机、动态改端口重启、实时追踪日志或唤起浏览器管理页 | 
| **本地缓存管理** | `triforge cache location` / `list` / `cd D:\NewCache` / `remove <alias> [--force]` | 查询缓存路径、统计磁盘占用、迁移模型缓存根目录或清理指定模型缓存 | 
| **持久化参数配置** | `triforge config show` / `set --port 8000 --npu-policy auto --mtp-draft 6` | 查看或修改持久化配置并自动热同步至运行中的后台守护进程 | 
| **交互推理与转写** | `triforge run <alias>` / `chat <alias> --effort high` / `complete <alias> "<prompt>"` / `transcribe a.wav` | 若后台服务未启动则自动拉起，支持多轮思考流式 REPL、单次补全与 NPU 语音转写 | 
| **硬件诊断与压测** | `triforge status` / `report` / `doctor` / `bench-10x --threads 8 --span 16` | 输出 JSON 诊断包、全栈探测 Win32/AVX-512/ROCm/XDNA2 驱动，或实机运行 v1 vs v2 十倍加速对比基准 | 
| **XDNA 2 NPU 生命周期** | `triforge npu status` / `load [alias\|dir]` / `start` / `stop` / `pull <tag>` | 探测驱动与本地 Q4NX 包，服务启动后按需热启停 `flm.exe` 旁路并支持一键卸载释放 NPU 共享内存 | 

### 运行时环境变量与精度 / 预热控制开关

| 参数 / 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--dense-q4` / `--dense-q8`（`TRIFORGE_DENSE_Q4=0` / `TRIFORGE_DENSE_Q8=1`） | `--dense-q4` | 默认启用 4-row-tiled BF16 缩放 Q4 稠密矩阵核，可显式回退 Q8 |
| `TRIFORGE_MTP_K` | `1` | 原生 `mtp.layers.0` 推测解码草稿步数（支持 `0` 关闭 / `1` 推荐 / `2`） |
| `TRIFORGE_MTP_Q4_CACHE` | `%USERPROFILE%\.qwen4_foundry\cache\mtp_experts_q4_v1.bin` | `408 MiB` 只读 mmap MTP Q4 专家缓存路径，设为 `off`/`0` 可关闭落盘缓存 |
| `TRIFORGE_BG_PREFETCH` | `1` | 守护进程空闲期后台低优先级预热 MoE/MTP 专家；设为 `0`/`off` 关闭 |
| `TRIFORGE_BG_PREFETCH_MAX_GIB` | `11.5` | 后台预热最大字节预算（GiB），含 `K>0` 时的 MTP 缓存 |
| `TRIFORGE_BG_PREFETCH_MIN_AVAIL_GIB` | `4.5` | 系统可用物理内存护栏（GiB），低于该值立即停止预热 |
| `TRIFORGE_MOE_HOT_CACHE` | `%USERPROFILE%\.qwen4_foundry\cache\moe_hot_experts_v1.bin` | 跨重启 Zipf 热专家频次持久化文件（`TFMOEH01`） |

`GET /health` 额外返回 `moe_warm_experts`、`moe_total_experts` 与 `moe_prefetch_completed`，便于实时监测预热进度。

## 七、OpenAI 兼容 API 与 Qwen4 思考模式规范

TriForge 在单一端口上统一对外提供推理与管理接口，任何支持 OpenAI SDK 的客户端（Cursor、Continue、Open WebUI、LangChain 等）均可零代码接入：

| HTTP 方法与路径 | 目标执行器 | 接口说明 | 
| ----- | ----- | ----- | 
| `POST /v1/chat/completions` | `TriSiliconScheduler` 动态分流 | **真逐 Token SSE 流式输出**（断连即停、UTF-8 多字节安全拼接）、支持 `reasoning_effort`（`auto` / `xhigh` / `high` / `low` / `off`）、`max_tokens` `1..=8192` 及 `X-Silicon-Target: auto|main|npu|prepass`；`usage` 下发 `prefill_duration_ttft`、`decoding_speed_tps` 与 `estimated_tok_per_sec`；触达上限返回 `finish_reason: "length"` |
| `GET /health` | 轻量健康探针 | 返回运行状态、`safetensors_loaded`、AVX-512/ROCm/NPU 就绪状态与后台预热进度（`moe_warm_experts` / `moe_total_experts` / `moe_prefetch_completed`） |
| `POST /v1/embeddings` | 100% `XDNA 2 NPU` 旁路 | 将本地 RAG 向量化请求直接零拷贝卸载至 FastFlowLM NPU 引擎，零主内存带宽争抢 | 
| `GET /v1/models` | 三硅聚合目录 | 动态返回已加载的 35B 主引擎模型与本机已安装的 `npu/<tag>` 模型列表 | 
| `GET /` 或 `GET /ui` | 内嵌控制面 | 返回编译期静态内嵌的可视化管理控制台 HTML 单页应用 | 
| `GET /foundry/admin/state` | 内嵌控制面 | 返回守护进程 PID、端口、供电状态、32 GB 统一内存细分占用、已加载模型与最近日志 | 
| `POST /foundry/admin/{models,service,cache}` | 内嵌控制面 | 供 Web UI 在线执行模型加载卸载、缓存路径切换、NPU 策略调整以及跨端口无缝热重启 | 

遵循 [Unsloth Qwen4 官方采样规范](https://unsloth.ai/docs/zh/mo-xing/qwen4)，引擎会根据 `reasoning_effort` 自动切换最优解码超参：开启思考模式（`high` / `xhigh` / `low`）时采用 `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0` 并结构化分离 `reasoning_content` 与最终正文；关闭思考模式（`off`）时自动切换至 `temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`（采样前零堆分配位图实时施加存在惩罚以抑制长文本复读循环）。当未指定 `reasoning_effort` 或传 `"auto"` 时，35B 主引擎按纯内容复杂度自动分级为 `Off (<30)`、`Low (30..45)` 或 `High (>=45)`；Web 控制台默认 `Max = 2048`（最高 `8192`），且思考模式（`max_tokens >= 128`）内置 **Thinking Budget Guard**（为正文预留 `max(30%, 96)` Token 并在超额时自动注入 `</think>\n`），杜绝“有思考无正文”。实机 SSE 验证首包延迟 **`~0.8–1.0s`**（`prefill_duration_ttft = 0.81–0.85s`、`decoding_speed_tps = 23.9–24.9 tok/s`）。

```powershell
# PowerShell 调用示例：显式测试三硅自动路由并读取响应中的实际硅执行器标识
curl.exe -s http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{\"model\":\"unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit\",\"reasoning_effort\":\"high\",\"messages\":[{\"role\":\"user\",\"content\":\"推导 Gated DeltaNet 相比标准 Softmax Attention 的状态空间复杂度。\"}]}'

```

## 八、架构决策记录（ADR）：为何拒绝将主模型转换为 ONNX

针对 Windows 平台常见的 ONNX Runtime / DirectML 部署路径，TriForge 明确选择 **原生直读 Safetensors (`bnb-4bit` NF4 + FP8 Engram) 搭配 NPU `Q4NX` 旁路**，核心依据如下：

1. **导出期内存爆炸与量化失真**：`unsloth-bnb-4bit` 采用 `bitsandbytes` 嵌套双重量化（`blocksize=64` NF4 码表 + FP8 `engram`）。转换为 ONNX 需先反量化还原为 FP16/BF16 计算图（膨胀至 `113.7 GB`）再重新做 INT4 量化，在 32 GB 机器上直接无法原地导出，且二次量化会破坏 Unsloth 针对高敏感注意力/路由层保留的混合精度校准。

2. **自定义稀疏混合算子断层**：Qwen4-35B-A3B 融合了 Gated DeltaNet 线性循环状态、QSA 稀疏注意力、`hc_count=4` 超连接与 Layer-2 1.6 亿行 N-gram `engram` 查表，标准 ONNX 算子集无法将其映射为单次融合内核，更无法利用 Win32 无缓冲 IOCP 按需直读 `2 KiB`/Token 的物理捷径。

3. **各司其职的三硅最优解**：重型 35B MoE 留在 Zen 5 `AVX-512` + Radeon 880M `gfx1150` 上零转换原生运行，而 XDNA 2 NPU 直接采用 AMD/FastFlowLM 专为 XDNA 2 AIE 阵列深度定制的 **`Q4NX` (W4A16)** 格式运行 `<=4B/9B` 伴生模型，兼得最高精度、最小内存占用与最低整机功耗。

## 九、演进路线、贡献指南与开源协议

### 近期演进路线（Roadmap）

1. **[已实现内核与调度链路] Radeon 880M `gfx1150` 批量推测验证全卸载**：已在 `kernels/gfx1150_qwen4.hip` 新增 32-Token LDS 共享内存常驻批量 W4A8 NF4 内核 `qwen4_nf4_batched_gemm_lds_gfx1150`（4.25 KiB LDS/工作组），并在 `qwen4-hal-rocm` 与 `qwen4-core` 接入 1..32 Token 倒排专家分桶及推测验证全卸载（未加载 `.hsaco` 时自动无缝回落至 Zen 5 AVX-512）。

2. **[已实现无锁环与流式馈送] XDNA 2 NPU 跨硅推测草稿直通**：已在 `qwen4-core::speculative` 实现 64 字节缓存行对齐的 SPSC 无锁共享内存环形缓冲区 `CrossSiliconDraftRingBuffer`（支持 O(1) 代次号分歧清空）与 `spawn_npu_draft_feeder`，并接入 `generate_hyper_bound` 优先消费 NPU 实时草稿、环空时回落至 `PromptLookupDrafter`。

3. **[已实现按需流式挂载] 多模态 ViT 编码器按需热挂载**：在保持 `--no-vision` 默认省内存基线的基础上，已在 `MultiShardSafetensors::mount_vision_on_demand`、`Qwen4BareMetalEngine::ensure_vision_encoder_mounted` 与 `/v1/chat/completions` 接入图像请求触发的 27 层 ViT 权重按需流式映射，并在 `/foundry/admin/state` 暴露 `vision_encoder_mounted` 状态。

### 贡献指南与参考资料

欢迎提交 Issue 与 Pull Request，参与代码贡献前请阅读仓库内的 `CONTRIBUTING.md`（包含零外部 C 依赖红线、热路径零堆分配审计及 SIMD 余弦相似度门禁）。

* 模型权重与架构规范：[unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) · [Unsloth Qwen4 官方文档](https://unsloth.ai/docs/zh/mo-xing/qwen4)

* AMD Windows 11 硬件加速栈：[AMD ROCm 10.2 `gfx1150` 文档](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html) · [Unsloth AMD 指南](https://unsloth.ai/docs/zh/ji-chu-zhi-shi/amd) · [ROCm/FastFlowLM (XDNA 2 NPU)](https://github.com/ROCm/FastFlowLM)

* 命令行设计参考：[Microsoft Foundry Local CLI Reference](https://learn.microsoft.com/en-us/azure/foundry-local/reference/reference-cli)

### 开源协议（License）

本项目基于 **Apache License 2.0** 协议开源，完整条款见仓库根目录 `LICENSE` 文件。