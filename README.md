<div align="center">
  <img src="./TriForge.jpeg" alt="TriForge Logo" width="220" />
  <h1>TriForge（三硅锻炉）</h1>
  <p><strong>三硅同频，裸金铸智——在 32GB 轻薄本上零妥协跑满重型 MoE 大模型。</strong><br />
  <em>Three Silicons. Bare-Metal Rust. 35B MoE Unchained on 32 GB Unified Memory.</em></p>
  <p><code>Version 2.2.1</code> · <code>Rust 2021 (Zero C/Bindgen Deps)</code> · <code>Windows 11 x64</code> · <code>Zen 5 AVX-512 + Radeon 880M (gfx1150 WMMA) + XDNA 2 NPU</code> · <code>Foundry Local CLI Compatible</code> · <code>License: Apache-2.0</code></p>
</div>

**TriForge** 是一套专为 **Windows 11 + AMD Ryzen AI Strix Point（Zen 5 CPU + RDNA 3.5 核显 + XDNA 2 NPU）** 统一内存架构从零构建的纯 Rust 裸金属大模型推理与控制面框架。项目旨在不依赖 Python、PyTorch、ONNX 转换或任何第三方 C/C++ 绑定库的前提下，直接通过硬件级指令与操作系统底层 DMA 通道同时支持 **双原生权重后端**：45.4 GB 体量的 [unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit)（Safetensors NF4）与原生 **`UD-Q4_K_XL` GGUF（`25.10 GB`）+ `IQ4_NL` Engram Sidecar（`11.52 GB`）**（默认 **`QSA KV BF16`**），同时编译内嵌单文件可视化管理控制台（`/ui`）与完整对标 [Microsoft Foundry Local CLI](https://learn.microsoft.com/en-us/azure/foundry-local/reference/reference-cli) 的本地模型运维命令体系。

## 一、设计动机与核心破局点

在配备 **32.0 GB LPDDR5x 统一物理内存（Windows 11 可见 27.8 GB，BIOS UMA 核显预留约 4.2 GB）** 的移动工作站上运行 `Qwen4-35B-A3B-unsloth-bnb-4bit`，传统 Python/PyTorch 或通用推理器面临三道物理瓶颈：

1. **45.4 GB 磁盘权重突破 27.8 GB 可用内存墙**：该模型除 40 层混合专家（`10 × [3 × Gated DeltaNet + 1 × Qwen Sparse Attention]`，256 路由专家激活 8+1）外，在 Layer-2 携带一张 **20.5 GB 的 `F8_E4M3` N-gram `engram` 记忆表**（`160,003,584 × 128`）。普通 `mmap` 会迅速污染系统页缓存并引发剧烈页面抖动，而每次推理实际仅按哈希索引读取 16 行（共 `2 KiB`/Token）。

2. **NF4 嵌套双重量化算子反量化开销过大**：逐元素将 4-bit NF4 解码回 FP32 再做矩阵乘，会浪费 Zen 5 原生 512-bit 向量吞吐与统一内存带宽。

3. **NPU 50% 共享内存硬上限闲置或越界崩溃**：Windows 11 默认将 XDNA 2 NPU 共享内存限制在可用物理内存的 50%（约 `13.9 GiB`），直接把 35B 模型塞入 NPU 会触发 XRT 内存分配失败，而完全弃用 NPU 又会错失 `<2W` 超低功耗处理轻量问答、语音转写与 `/v1/embeddings` 向量化的能力。

TriForge 通过 **Win32 IOCP 无缓冲 NVMe 直读 + Zen 5 `AVX-512 VBMI/VNNI` `W4A8` 融合核 + Radeon 880M `gfx1150` Wave32 HIP 协同 + FastFlowLM `Q4NX` XDNA 2 NPU 旁路分流**，将主模型活跃物理内存工作集压至 **`~10.05 GiB`**，在单台 32 GB 笔记本上实现主引擎与 NPU 旁路模型的安全常驻共存。

## 二、HyperEngine v2.2 核心特性与实测加速基准

| 优化维度 | Python `bnb-4bit` / Rust v1.0 基线 | TriForge HyperEngine v2.2 裸金属机制 | 实测收益指标 | 
| ----- | ----- | ----- | ----- | 
| **NF4 路由专家算子** | 逐块反量化为 FP32 + 频繁水平规约 | 紧凑 `QuantActBlock64`（`128B → 72B`）+ `vpermb` / `vpdpbusd` + `HotMoE` 4-bit 面板缓存（默认 `K=256`, `bits=4`）+ 4 行缓存隔离 `SpinPool`（按 `EfficiencyClass` P/E 核绑定） | **30.48x** 算子加速；稳态单流 Decode **`25.75–40.13 tok/s`** |
| **长提示词 Prefill** | 逐 Token 串行 `GEMV`，反复扫过专家权重 | **`MAX_SPAN_BATCH = 1024`**（自 128 升级）+ GDN 分块 WY / 批量 AVX-512 核 + QSA 4-query 稀疏并集位掩码注意力 + **Radeon 880M `gfx1150` `Q4_K/Q5_K/Q6_K/Q8_0` 原生 WMMA + 平衡 GPU/CPU 并发切分与 `rocm_plans_v2` 缓存（`max_chunk=512`）** | `bnb-4bit` `778 tok` **`145.92 tok/s`**（`+32.9%`）；`GGUF` `12288×2048` **`2.08x`**、无缓存 `P1024` **`37.49 tok/s`**（续写 `931t` **`58.59 tok/s`**） |
| **持久化跨重启前缀缓存** | 每轮重复计算全部 System Prompt 与历史 | **`RadixPrefixCache`**（16-Token 对齐 + 落盘 **`TFRDX002`**，向下兼容 `TFRDX001`，支持 `BF16` KV / `FP32` GDN 状态 + 内存热快照，含仅内存态 `dflash2_kv_snapshot`） | `778 tok` 热命中 **`0.122s / 6,395 tok/s`**（`PARITY=True`）；`6497 tok` **`0.062s / 104,363 tok/s`**（对比 `109.8` 基线 **~950x**） |
| **连续批处理并发调度** | 仅支持单请求串行执行 | 微窗口合批（`3 ms`）+ `generate_multi_slot_batch` 多槽共享权重扫描 + per-slot 融合 `lm_head` Top-K 采样 | `UNIQUE_B16` 聚合解码 **`127.10 tok/s`**（`E2E 45.42 tok/s`, `16/16 OK`）；`SHARED_B16` **`63.38 tok/s`**（`saved=5408`） |
| **推测解码与按需 DFlash2** | 每次全层内存扫描仅生成 1 个 Token | 默认启用 **自适应 `MTP (max_k=4)` + `PLD (K=16)` + P3 无损 Top-2 双候选推测树验证（`TRIFORGE_MTP_TREE=1`, `MARGIN=2.2`）**；可选原生零依赖 **`DFlash2DraftModel`**（`dflash2.rs`，按需开启 `TRIFORGE_DFLASH2_DIR=auto\|<path>`） | `bnb-4bit` **`25.75–40.13 tok/s`**；`GGUF` `DEC_ZH` 热解码 **`+15.9%`**（alt 命中 `25.0%`）；按需 `DFlash2` 代码 `T3_RUST_T1` **`43.6% / 30.66 tok/s`** |
| **稠密投影与 GDN 核** | BF16 / Q8 稠密投影与标量 GDN 递推 | **默认 `--dense-q4`**（`bnb-4bit`）/ **无损原生 `Q8_0`/K-quant**（`GGUF`）+ **预计算 RoPE 表** + **`vrcp14ps + 1 NR`** + 硬件 **`AVX-512BF16` GDN** + AVX-512 BF16 KV 点积/累加与 RMSNorm（`simd_ops.rs`） | Zen 5 GDN **`0.015 ms/step`**；GPU **`0.190 ms`**（旧 `4.245 ms`，**`22.3x`**，`cosine=0.999999`） |
| **冷启动与首次缺页消除** | 冷态 MoE 专家触发 ~545K 次硬缺页 | 低优先级后台 MoE/MTP 预热线程 + **Zipf 热专家持久化 (`moe_hot_experts_v1.bin`)** + 按物理内存动态预算（默认 **`物理内存 − 6.25 GiB`**、`Free >= 1.0 GiB` + 专家 LRU 降级，推理期瞬时让行） | `MoE-Cold` `moe` **`-39.4%`**；空载 `WS` **`9.35 GiB`**、`MemComp` **`0.69–0.87 GiB`** |
| **推理期动态堆分配** | 每 Token 约 360 次 `Vec` 分配与释放 | **`AlignedExecutionWorkspace`** 64 字节缓存行对齐静态内存池，全链路复用预分配切片 | **0 次** 堆分配 / Token（私有堆 **`1.57–1.84 GiB`**） |
| **128K 上下文状态内存** | 10 层 QSA FP32/BF16 KV + 30 层 FP32 GDN 约 `2,620 MiB` | 默认 **`BF16` QSA KV + `BF16` GDN 循环状态**（高保真）；可选 `TRIFORGE_KV_PRECISION=int4`（Group-32 对称 `INT4`，`320 B/tok`） | 可选 `int4` 模式下 **6.1x** 状态内存压缩（降至 `430 MiB`） |
| **活跃物理内存工作集** | BF16 原版 `113.7 GB` / Python 映射 `>45.4 GB` | `FILE_FLAG_NO_BUFFERING` IOCP 异步直读 20.5 GB FP8 `engram`（`SECTOR_DEDUP_CAP=16384`）+ 同卷 NTFS 硬链接 NPU staging + XDNA 2 NPU 5s 误回收修复 | 空载 **`9.35 GiB`**（Private **`1.57 GiB`**，推理后 **`1.73–1.84 GiB`**） |
| **思考预算与 `auto` 分级** | 默认 `high` 长思考易耗尽小 `Max` 导致空正文 | 35B 主引擎 **`auto` 内容复杂度分级**（`Off / Low / High`）+ **Thinking Budget Guard**（为正文预留 `max(30%, 96)` Token 并自动注入 `</think>\n`）+ 准确 `finish_reason: "length"` | 任意 `Max >= 128` 稳定输出正文 |
| **一体化管理控制面** | 需额外安装 Node.js / Python WebUI | 单一 `triforge.exe`（`3.45 MiB`）编译内嵌响应式 Web 控制台（`/ui`）+ 完整 Foundry Local CLI 语法 + Win32 无窗口后台守护进程 | **0 外部运行时依赖** |

### `v2.2.1` 安全稳态加固、全覆盖 `K=256` Q4 热专家库与泛化中文多轮实测

- **全栈安全与稳定性加固（通过独立红队复核 `C-REVIEW-01`）**：
  - **便携基线与显式原生开关**：`scripts/build_win11_native.ps1` 默认沿用 `.cargo/config.toml` 的 AVX2+FMA+F16C 便携基线（运行时动态分派 Zen 5 AVX-512，集中校验 `avx512dq`/`avx512vl`），传入 `-NativeZen5` 才启用 `-C target-cpu=znver5`。
  - **内存与并发防崩**：Win32 IOCP DMA 取消排空超时自动隔离（含 OOM 场景）与 `ReadOnlyMmap` 空文件校验；ROCm 7.2 零拷贝页注册支持严格包含复用并拦截部分跨页重叠；`SpinPool` 重入保护与 panic 传递；`qwen4-json` `MAX_DEPTH`、迭代 `Drop` 与 UTF-16 代理对修复；`TFHMG001`/`TFHMG002` 校验重复/哨兵/总长并使用 `TempFileCleanup` RAII 原子替换；`tiled_small_batch (batch <= 9)` 栈缓冲越界修复。
  - **服务背压与管理面安全**：有界请求队列（`sync_channel`）、Chunked Prefill、断连自动取消（`CancelOnDropGuard`）、无锁遥测快照、双头 `Transfer-Encoding`+`Content-Length` `400` 拦截、空闲看门狗 `active_connections` 门禁；`/foundry/admin/*` 环回令牌（`to_canonical().is_loopback()`，非环回需 `TRIFORGE_ALLOW_LAN_ADMIN=1`）、前置 UNC 拦截与 Origin/Content-Type 校验。
- **性能与模块重构**：`ggml_quants.rs` `STRIDED_Y_TLS`（`TILE_ROWS=128`）零拷贝分块；`engram_nvme` 4 路组相联缓存与 QD 有界排序多波次 IOCP；`DFlash2RollingKv` 均摊压缩；`gdn.rs` `2x4` 无溢出瓦片、WY 病态保护与 AVX-512 `advance_state_only`；`console.html` `requestAnimationFrame` 增量流式 DOM 更新；从 `model.rs` 拆分 `cache_banks.rs`、`rocm_dispatch.rs` 并抽离共享 `http_util.rs`。
- **全覆盖 `K=256` Q4 热专家库（规范序稳定指纹 + 32-槽均衡预热 + 在线冷专家重叠预取）**：在 Ryzen AI 9 H 365（`UD-Q4_K_XL` + `TRIFORGE_GGUF_DENSE_Q4=1` + `TRIFORGE_HOT_MOE_GGUF_MODE=q4` + `TRIFORGE_HOT_MOE_GGUF_K=256` + `-NativeZen5`）上实测，一次性建库 `15.94 GiB` 仅需 `52.22s`，预热 **`10,144 / 10,240`（`99.1%`）**，`WS` 稳态 `18.28–18.66 GiB`、`FreePhys 1.34 GiB`，泛化中文与三轮医疗长对话稳定 **`22.03–29.21 tok/s`**（较无 Q4 热库的 `10.74–14.20 tok/s` 提升 **`1.55x–2.72x`**）：

| 场景（`temp=0.0`, `reasoning_effort=off`） | Token (`pt → ct`) | `TTFT` | `p_tps` | **`d_tps`** | `moe / turn` | 软缺页增量 | 磁盘读 | `WS` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ZH_TECH_128`**（泛化中文技术） | `52 → 128` | `0.131s` | `395.74` | **`29.21`** | `29.5 ms` | `65k` | `0.1 MiB` | `18.28 GiB` |
| **`ZH_MT_T1`**（医疗 HIS 架构第 1 轮） | `57 → 256` | `0.139s` | `409.00` | **`27.08`** | `31.8 ms` | `23k` | `0.2 MiB` | `18.37 GiB` |
| **`ZH_MT_T2`**（三年信创路径第 2 轮） | `359 → 256` | `3.703s` | `96.95` | **`22.03`** | `39.0 ms` | `276k` | `11.8 MiB` | `18.50 GiB` |
| **`ZH_MT_T3`**（风控验收清单第 3 轮） | `649 → 256` | `3.036s` | `213.77` | **`23.11`** | `27.3 ms` | `199k` | `16.2 MiB` | `18.59 GiB` |
| **`EN_NEW_256`**（英文分布式共识） | `55 → 256` | `0.145s` | `379.94` | **`23.59`** | `28.6 ms` | `14.5k` | `0.1 MiB` | `18.62 GiB` |
| **`CODE_128`**（Rust LRU 实现） | `49 → 128` | **`0.052s`** | `942.51` | **`28.09`** | `28.7 ms` | `9.6k` | `0.1 MiB` | `18.66 GiB` |

### `v2.2.0` 原生 GGUF (`UD-Q4_K_XL`) · P3 双候选推测树 · P4 `gfx1150` 异构 Prefill 与 PPL/KL 实测

以下数据在同一台 Ryzen AI 9 H 365（`Qwen4-35B-A3B-GGUF/UD-Q4_K_XL` + `IQ4_NL` Engram Sidecar，默认 `QSA KV BF16`、`TRIFORGE_MTP_TREE=1`、`TRIFORGE_ROCM_MOE_MIN_HITS=0`）上实测取得：

#### 1) P3 无损 Top-2 双候选推测树验证（默认开启，`TRIFORGE_MTP_TREE=1`, `MARGIN=2.2`）

| 测试场景 | `TREE=0` 冷/热 (t/s) | `TREE=1 (M=2.2)` 冷/热 (t/s) | `tok/turn` 变化 | Alt 命中率 | 精度 / 一致性 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`DEC_EN`** | `8.12 / 9.88` | **`10.45`** / `9.68` | `2.23 → 2.29` (`+2.7%`) | `20.5%` (`8/39`) | 自复现 100% 一致 |
| **`DEC_ZH`** | `9.99 / 9.18` | **`12.01 / 10.64`** (`+15.9%`) | `2.02 → 2.18` (`+7.9%`) | `25.0%` (`10/40`) | 自复现 100% 一致 |
| **`DEC_CODE`** | `9.36 / 10.72` | **`11.81 / 12.71`** (`+18.6%`) | `3.92 → 3.92` | `0.0%` (`0/5`) | **100% 字符逐字一致**（高置信零开销） |

*注：端到端 4 层合成 GGUF 测试（Tree + `alt` 提交 vs 独立分支）全部 11 组 logits/GDN/PLE/QSA/MTP 缓冲区最大误差 **`0.000e0`**（逐 bit 相同）；实机 `DEC_EN`/`DEC_ZH` 与 `TREE=0` 的首次文本分叉经全切片 FNV32 追踪定位在 `Layer 0 MoE` 的 `3e-9 ~ 4e-9`（1–2 ULP）batch-size FP32 归约顺序差异（保留原 LPT 归约顺序以锁定与旧 CPU 基线 `kl=0.000000`）。*

#### 2) P4 `Q4_K / Q5_K / Q6_K / Q8_0` 原生 WMMA 异构并发 Prefill 与 PPL/KL 门禁

- 新增原生对称有符号 `qwen4_gguf_q6_k_wmma_prefill_gfx1150`（`64x64` 双缓冲 LDS），`y_stage_ptr` 改为 `hipHostMallocDefault` 可缓存 pinned host RAM（修复 Windows ROCm 7.2 下 `NONCOHERENT` 读取 `0xC0000005`）；`max_chunk` 扩至 `512` 并重叠异步 D2H。
- 启动自标定并发 GPU/CPU 行切分计划并落盘缓存至 `%USERPROFILE%\.qwen4_foundry\cache\rocm_plans_v2\`（`TRIFORGE_ROCM_REPROBE=1` 重测）：
  - `12288×2048 (b=128)`：CPU `12.97 ms` vs 异构 **`6.24 ms`（`2.08x`）**, `gpu_rows=12288, min_b=64`
  - `8192×2048 (b=128)`：CPU `8.37 ms` vs 异构 **`3.98 ms`（`2.10x`）**, `gpu_rows=4800, min_b=64`
  - `2048×4096 (b=128)`：CPU `4.27 ms` vs 异构 **`2.87 ms`（`1.49x`）**, `gpu_rows=1024, min_b=64`
  - `1024×2048 (b=256)`：CPU `2.11 ms` vs 异构 **`1.67 ms`（`1.26x`）**, `gpu_rows=512, min_b=128`

| 配置 | `PPL_ZH_TECH` (320t) | `PPL_CODE_RUST` (704t) | 无缓存 `P1024` (~1850t) | Agg KL vs `OLD_CPU` | Top-1 | 跨进程 Self-KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `OLD_CPU` / CPU-only | `14.93–18.17 t/s` | `22.83–26.40 t/s` | — | **`0.000000`** | **`1.0000`** | `0.000000` |
| `PRE_ROCM_BASE`（改前 ROCm） | `24.66 t/s` | `32.91 t/s` | — | `0.011102` | `0.9600` | — |
| **`v2.2.0` 默认（`moe_min_hits=0`）** | **`25.85 / 28.23 t/s`** (`+4.8%~+14.5%`) | `31.78 / 23.05 t/s` | **`37.49 t/s`**（续写 931t **`58.59 t/s`**） | **`0.009710`** | **`0.9688`** | **`0.000000`**（`top1=1.0000`） |
| `TRIFORGE_ROCM_MOE_MIN_HITS=48` | `17.90 t/s` (`-36.6%`) | `21.68 t/s` (`-31.8%`) | `35.39 t/s` (`-5.6%`) | `0.010266` | `0.9609` | — |

*取舍说明：在 Radeon 880M APU UMA 共享带宽与 STAPM 功耗墙下，MoE GPU 卸载的 H2D 拷贝开销高于收益，故默认 `TRIFORGE_ROCM_MOE_MIN_HITS=0`（密集矩阵全速异构并发），保留环境变量供独显 / 高 TDP 平台按需开启。*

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

### `v2.1.3` 长文本 Prefill 与 Radeon 880M (`gfx1150`) WMMA 实测拐点

在同一台 **Ryzen AI 9 H 365（10C/20T Zen 5 + 6-WGP Radeon 880M, `System32\amdhip64_7.dll 10.0.3686.0`）** 上，`verify-silicon --threads 10`（全部 `cosine = 1.000000, max_err = 0.0000`）与在线守护进程实测如下：

| 算子 / 场景 | Batch / Token | GPU (`kern / e2e`) | 纯 Zen 5 AVX-512 | 比值 / 实测收益 |
| :--- | :--- | :--- | :--- | :--- |
| `q4_wmma [GDN qkv_z 12288x2048]` | `B=32` | `2.010 / 2.206 ms` | `1.186 ms` | `0.59x / 0.54x`（自动走 CPU） |
| **`q4_wmma [GDN qkv_z 12288x2048]`** | **`B=64`** | **`2.001 / 2.325 ms`** | `2.582 ms` | **`1.29x / 1.11x`**（跨过正收益拐点） |
| **`q4_wmma [GDN qkv_z 12288x2048]`** | **`B=128`** | **`4.035 / 4.660 ms`** | `5.176 ms` | **`1.28x / 1.11x`** |
| `q4_wmma [QSA q_proj 8192x2048]` | `B=64` | `1.614 / 1.836 ms` | `1.572 ms` | `0.97x / 0.86x`（4-launch/1-sync **`1.396 ms/launch`**） |
| **`q4_wmma [QSA q_proj 8192x2048]`** | **`B=128`** | **`2.885 / 3.351 ms`** | `3.437 ms` | **`1.19x / 1.03x`** |
| **Live E2E: `353 tok` Prefill** | `MAX_SPAN_BATCH=128` | **`3757.17 ms` (`93.95 tok/s`, `273` GPU 调度)** | `3893.60 ms` (`90.66 tok/s`) | **+3.6%**（较旧 `B=32` `70.36 tok/s` **+33.5%**） |
| **Live E2E: `512 tok` Prefill** | `MAX_SPAN_BATCH=128` | **`4841.59 ms` (`105.75 tok/s`, `364` GPU 调度)** | `4925.14 ms` (`103.96 tok/s`) | **+1.7%**（Decode 达 **`32.48 tok/s`**） |
| **Live E2E: 冷/热 `76 tok` 对照** | `temp=0`, `saved=64` | 冷 `91` GPU 调度 / 热 `0` GPU 调度 (`166.89 ms`) | — | **`PARITY_EXACT=True`**（逐字符与逐轮次一致） |

默认启动无需任何环境变量：ROI 自动门控按 `B=64 → B=128` 实测自动启用 **`zen5-avx512+gfx1150-wmma-prefill`**（`B < 64` 仍走 Zen 5 AVX-512）；`/health` 与响应头 `X-Silicon-Route` 如实反映实际激活路径与 `rocm_kernel_dispatches` 计数。

### 最新实机基准总表（`scripts/bench_triforge.py --bits 4`）

#### 1) 单流性能与长上下文稳定性（默认 `MTP+PLD`，`TRIFORGE_RADIX_DISK_CACHE=0`）

| 场景 | Token (`pt → ct`) | `ttft_s` | `p_tps` | `d_tps` | `disp` / `saved` | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`R2`** | `42 → 80` | `0.960 s` | `43.75` | **`25.75`** | `0 / 0` | `B<64` 自动走 Zen 5，`Free 5.95 GiB` |
| **`ZH`** | `47 → 80` | `0.625 s` | `75.18` | **`31.73`** | `0 / 0` | 短提示词阈值回调 `64`，`Free 4.60 GiB` |
| **`CODE_PLD_K16`** | `172 → 180` | `1.821 s` | `94.47` | `23.21` | `80 / 0` | `turns=67, acc=112/307`（同轮 `D2b` 曾达 `27.57`） |
| **`PREFILL_448_COLD`** | `778 → 48` | `5.332 s` | **`145.92`** | **`40.13`** | `160 / 0` | 相对 `v2.1.3` 基线 `109.8` **`+32.9%`** |
| **`PREFILL_448_WARM`** | `778 → 48` | **`0.122 s`** | **`6,395.09`** | **`40.05`** | `0 / 768` | **`PARITY_448_COLD_VS_WARM = True`** |
| **`LONGCTX_6500_COLD`** | `6497 → 186` | `44.311 s` | **`146.62`** | `16.51` | `1600 / 0` | `score=5/5`, `Free 1.57 GiB` |
| **`LONGCTX_6500_REPEAT`** | `6497 → 173` | **`0.062 s`** | **`104,363.11`** | `19.73` | `0 / 6496` | `score=5/5`, 冷/热约 **712x**（较 `109.8` 基线 **950x**） |

#### 2) 连续批处理并发扩展（`max_tokens=64, temp=0.0`）

| 场景 | 并发 `B` | 完成数 | 总完成 Token | `WALL_S` | `AGG_DEC_TPS` | `AGG_E2E_TPS` | `SAVED` | `MIN_FREE_GIB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `UNIQUE_B1` | `1` | `1/1` | `64` | `3.009 s` | `25.42` | `21.27` | `16` | `3.71 GiB` |
| `UNIQUE_B4` | `4` | `4/4` | `256` | `8.619 s` | `48.34` | `29.70` | `80` | `2.53 GiB` |
| `UNIQUE_B8` | `8` | `8/8` | `512` | `12.499 s` | `57.42` | `40.96` | `176` | `1.72 GiB` |
| **`UNIQUE_B16`** | **`16`** | **`16/16`** | **`1024`** | **`22.544 s`** | **`127.10`** | **`45.42`** | `352` | `1.31 GiB` |
| `SHARED_B8` | `8` | `8/8` | `512` | `15.318 s` | `58.62` | `33.43` | `2688` | `0.92 GiB` |
| **`SHARED_B16`** | **`16`** | **`16/16`** | **`1024`** | **`23.223 s`** | **`63.38`** | **`44.09`** | **`5408`** | `1.20 GiB` |

#### 3) 按需原生 `DFlash2DraftModel`（`TRIFORGE_DFLASH2_DIR=auto`，`Qwen4-35B-A3B-DFlash2`）

| 场景 | 接受率 / 回合 | `p_tps` | `d_tps` | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| **`T3_RUST_T1`** | **`647/1484 (43.6%)`, `160` turns** | `62.24` | **`30.66`** | 均步 **`4.04`** 接受（较对齐前 `18.01` **`+70%`**） |
| **`T3_RUST_T2`** | `1308 tok` | — | **`33.39`** | `compiled=True` |
| **`LONGCTX_6500_COLD`** | `6497 → 186` | `145.61` | **`29.26`** | **`score=5/5`**, `Free 1.35 GiB` |
| **`LONGCTX_6500_REPEAT`** | `6497 → 186` | `98,019.69` | **`25.50`** | **`score=5/5`**, `PARITY_448=True`, `POST_HEALTH ok=True` |

*硬件取舍说明：在 10 线程 Zen 5 CPU 上运行 256 专家 MoE 时，`DFlash2` 验证 `batch=8` 会放大专家集合发散（`moe_ms`/`gdn_ms` 约为默认 `MTP+PLD` 的 `1.7–2.0x`），叠加约 `16 ms/turn` CPU 草稿开销与 `+145 MB` 内存，因此在散文/摘要类单流负载上默认 `MTP+PLD` 仍更快（如 `R2 25.75 vs 10.11`、`ZH 31.73 vs 16.38`）。故默认关闭 `DFlash2` 自动挂载，保留为 `TRIFORGE_DFLASH2_DIR=auto|<path>` 显式按需开关，待后续将草稿卸载至 NPU/iGPU 时再行默认启用。*

## 三、三硅异构架构与 32.0 GB 双红线内存准入模型

```mermaid
flowchart TB
    Client["OpenAI SDK / Foundry CLI (triforge) / 内嵌 Web 控制台 (/ui)"] --> Router["TriSiliconScheduler (微秒级复杂度与供电感知路由)"]
    Admin["/foundry/admin/* (模型准入 · 端口热切换 · 空闲看门狗)"] --> Router

    Router -->|"轻量问答 / 离电续航 / Embeddings / ASR"| NPU["AMD XDNA 2 NPU 50 TOPS (FastFlowLM Q4NX 旁路 <2W)"]
    Router -->|"长上下文摘要预处理级联 (AuxiliaryPrepass)"| NPU
    NPU -.->|"压缩槽位注入"| MainEngine["HyperEngine 35B 主推理图 (GGUF UD-Q4_K_XL / bnb-4bit)"]
    Router -->|"深度代码 / 数学推演 / xhigh 思考模式"| MainEngine

    subgraph Unified32G["32.0 GB LPDDR5x 统一内存织网 (27.8 GiB Windows 可用 + 4.2 GiB BIOS UMA)"]
        MainEngine --> Zen5["Zen 5 AVX-512 (VBMI vpermb + VNNI vpdpbusd W4A8 + _mm_pause 自旋池)"]
        MainEngine --> RDNA["Radeon 880M gfx1150 (hipHostRegister 零拷贝 + Q4_K/Q5_K/Q6_K/Q8_0 WMMA 平衡切分 Prefill)"]
        MainEngine --> Arena["AlignedExecutionWorkspace (0 HeapAlloc/tok + BF16/INT4 QSA KV + RadixPrefixCache v2)"]
    end

    MainEngine -->|"Layer-2 16行/tok (2 KiB) 超前预取"| NVMe["Win32 IOCP 无缓冲 NVMe DMA (20.5 GB FP8 / 11.52 GB IQ4_NL Engram 零页缓存污染)"]

```

### 32.0 GB 统一内存双红线准入方程

在加载任意主引擎模型或 XDNA 2 NPU `Q4NX` 模型前，`Q4nxMemoryAdmissionGuard` 与 Web 控制台同步求解以下两道硬约束，从根源阻断 Windows 11 虚拟内存抖动与 XRT 驱动崩溃：

$$
M_{\text{NPU}}(c, b_{\text{kv}}) = M_{\text{weights}} + M_{\text{xclbin}} + M_{\text{kv}, 8\text{K}} \cdot \frac{2^{\lceil \log_2 \max(c, 512) \rceil}}{8192} \cdot \phi(b_{\text{kv}}) \le 0.50 \times M_{\text{usable}} \approx 13.90\text{ GiB}
$$

$$
M_{\text{OS\_floor}}(4.20\text{ GiB}) + M_{\text{Main\_hot}} + \sum_{i \in \mathcal{L}_{\text{NPU}}} M_{\text{NPU}, i} \le M_{\text{usable}}(27.80\text{ GiB})
$$

当 `Qwen4-35B-A3B` 主引擎处于热工作集常驻状态（$M_{\text{Main\_hot}} \approx 10.05\text{ GiB}$）时，红线 2 实时按 `usable_ram - (os_floor + main_hot) ≈ 13.54 GiB` 计算余量（含 `--prefix-cache-mb 512` 预算），自动开启 NPU 8-bit KV 压缩（$\phi(8) = 0.52$），实机验证 `lfm3:1.7b`、`qwen3.5:0.8b`、`r2t2:1.7b` 或 `bge-m3:q4nx` 零冲突并存（并已修复 NPU 加载 5 秒后误触发空闲回收的缺陷）；对超出 `13.90 GiB` 共享墙的 `35B Q4NX` 直接拦截。

## 四、仓库工作区与模块职责

整个 Cargo Workspace 包含 7 个纯标准库 (`std`) Crate，**外部 `crates.io` 第三方依赖数量严格为 `0`**（内置 RFC-8259 `qwen4-json` 引擎，支持 `cargo build --release --offline` 完全断网离线秒级编译）：

| 路径 | 模块类型 | 核心工程职责 | 
| ----- | ----- | ----- | 
| `Cargo.toml` / `.cargo/config.toml` | 工作区配置 | 锁定通用 `x86_64` AVX2+FMA+F16C 基线编译标志（兼容 `windows-msvc` 与 `windows-gnu`）、运行时动态分派 Zen 5 `AVX-512 (VBMI+VNNI+BF16)`、`LTO=fat`、`strip=symbols` 与 16 MB 线程栈 |
| `crates/qwen4-json` | 基础协议层 | 零外部依赖纯 `std` RFC-8259 JSON 解析器、序列化器、JSON Pointer 与 `json` 构造宏 |
| `crates/qwen4-hal-win32` | 硬件抽象层 | 直连 `kernel32.dll`：`GlobalMemoryStatusEx`、`GetSystemPowerStatus`、`GetLogicalProcessorInformationEx`（P/E 拓扑绑定）、`FILE_FLAG_NO_BUFFERING` IOCP 异步 NVMe 直读（含 `CancelIoEx` 取消排空与边界守卫） | 
| `crates/qwen4-hal-rocm` | 硬件抽象层 | 优先加载 `System32\amdhip64_7.dll`，管理 `HIP_HOST_MALLOC_COHERENT` / `hipHostRegister` 零拷贝视图（`RocmZeroCopyView`）、`RocmPrefillArena` 多槽异步发射、AVX-512 `i8` 激活暂存与 `hipModuleUnload` 安全释放 | 
| `crates/qwen4-hal-npu` | 硬件抽象层 | AMD XDNA 2 NPU 跨分支驱动版本校验（OEM/MCDM）、修正版 32 GB 双红线准入守卫、同卷硬链接文本 staging、`flm.exe` 生命周期与带超时分块 SSE 代理客户端 | 
| `crates/qwen4-kernels-zen5` | 算子内核层 | 紧凑 `QuantActBlock64`（`72B`）、`AVX-512 VBMI+VNNI` `W4A8` NF4、`W8A8`/`Q4_0` 动态窃取 L2 核、**`ggml_quants.rs` 原生 `Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL` 批量核**、**`gdn.rs` 分块 WY / 批量及 `alt_slot0` 零拷贝双分支 GDN**、**`q8_dense.rs` per-slot 融合 `lm_head` Top-K** 与 **`simd_ops.rs` AVX-512 BF16 KV / RMSNorm** 核 |
| `crates/qwen4-core` | 推理引擎层 | 40 层 `3×GDN + 1×QSA`、**`gguf.rs` 原生 GGUF v2/v3 解析器**、**`cache_banks.rs` 持久化热专家 mmap 银行**、**`rocm_dispatch.rs` gfx1150 切分与探针**、**`MAX_SPAN_BATCH=1024`**、持久化 **`RadixPrefixCache (TFRDX002/v1)`**（含内存字节预算）、**P3 Top-2 双候选推测树验证**、**多槽连续批处理**、**原生零依赖 `dflash2.rs`**（按需挂载）与 `TriSiliconScheduler` |
| `crates/qwen4-cli` | 控制面与入口 | 编译输出 `triforge.exe`，提供 Foundry Local 兼容 CLI、共享 **`http_util.rs`**（有界读行 / 环回与 UNC 守卫 / 恒定时间比对 / SSE 帧）、**微窗口并发合批与 Chunked Prefill 调度**、`/v1/eval/logprobs`、诚实动态 `silicon_route` OpenAI HTTP/SSE 服务与 `/foundry/admin/*` 管理接口 |
| `crates/qwen4-cli/ui/console.html` | 内嵌前端 | 响应式单文件可视化管理控制台（模型管理、32 GB 内存圆环遥测、服务启停、API 端口热更新、交互式 CLI 终端与三硅路由测试） |
| `kernels/gfx1150_qwen4.hip` | GPU 内核 | RDNA 3.5（`gfx1150`）原生 `v_wmma_i32_16x16x16_iu8`（`M=64xN=64` 双缓冲 LDS，覆盖 `CompactQ4` / **`Q4_K` / `Q5_K` / `Q6_K` / `Q8_0`**）、Wave32 `sdot4` NF4 与修复版 BF16 GDN 内核 |
| `runtime/` | 内置便携运行时 | 内置 `runtime/flm/`（便携 `flm.exe` + `xclbins\`）与 `runtime/rocm/`（`amdhip64_7.dll` + 预编译 `gfx1150_qwen4.hsaco`），`triforge.exe` 优先加载内置路径 |
| `scripts/` | 运维与基准脚本 | `build_win11_native.ps1`、`bundle_win11_runtime.ps1`、`setup_win11_flm_npu.ps1`、`tune_win11_baremetal.ps1`、**`pull_qwen4_gguf.ps1` / `pull_qwen4_modelscope.py`** 与 **`bench_triforge.py`**（含 `--mode speed` / `--mode ppl-kl` 抗噪质量与性能 A/B 基准套件） |
| `CONTRIBUTING.md` / `LICENSE` | 开源治理 | 热路径零分配红线、SIMD 安全准则、PR 实机基准清单与 `Apache-2.0` 开源许可证 | 

## 五、环境要求与 Windows 11 快速上手

### 1. 软硬件基线要求

| 组件 | 最低要求 | 推荐配置（完整激活三硅协同） | 
| ----- | ----- | ----- | 
| **操作系统** | Windows 11 x64 (23H2 / 24H2+) | Windows 11 24H2+（开启卓越性能电源计划与 `SeLockMemoryPrivilege`） | 
| **处理器与内存** | 支持 AVX2 的 x86_64 处理器，16 GB+ 内存 | **AMD Ryzen AI 9 H 365 / HX 370 (Zen 5)**，**32.0 GB LPDDR5x**（BIOS UMA 设为 `4 GB` 或 `Auto`） | 
| **Rust 编译链** | `rustup` (`x86_64-pc-windows-msvc` stable) | Rust 1.82+ MSVC（`winget install --id Rustlang.Rustup -e`） | 
| **Radeon 880M 加速** | 可选（未安装时自动使用 Zen 5 AVX-512 满速运行） | [AMD ROCm 7.2 Windows SDK](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)（含 `amdhip64_7.dll` 与 `hipcc --offload-arch=gfx1150`） | 
| **XDNA 2 NPU 旁路** | 可选（未安装时自动将全部流量路由至主引擎） | AMD NPU 驱动 **`>= 32.0.203.311`** + [FastFlowLM (`flm-setup.msi`)](https://github.com/ROCm/FastFlowLM) | 

### 2. 直接下载 Release 包或三步源码编译

**方式 A：直接下载预编译发布包（推荐）**

前往 [GitHub Releases (`v2.2.1`)](https://github.com/shawnshi/TriForge/releases/tag/v2.2.1) 选择：
- **`triforge-v2.2.1-win64.exe`**（`3.48 MiB`）：便携基线单文件（AVX2+FMA+F16C + 运行时动态分派 Zen 5 AVX-512，自动识别本机已装 ROCm / FLM）。
- **`triforge-v2.2.1-win64-znver5.exe`**（`3.76 MiB`）：AMD Zen 5（Ryzen AI 9 H 365 / HX 370）专有 `-C target-cpu=znver5` 编译版。
- **`TriForge-v2.2.1-win64-portable.zip`**（`60.68 MiB`）：零安装便携包，内置便携基线 `triforge.exe`、`runtime/rocm/`（`System32` 同步 `amdhip64_7.dll` + 含 `Q4_K/Q5_K/Q6_K/Q8_0` WMMA 的 `gfx1150_qwen4.hsaco`）与 `runtime/flm/`（FastFlowLM XDNA 2 NPU 运行时），解压后双击 `start_triforge.bat` 即可启动。
- **`SHA256SUMS.txt`**：上述三个发布产物的 SHA-256 校验值。

**方式 B：在 Windows 11 PowerShell 从源码编译与验证**

```powershell
# 第一步：审计 32GB 统一内存 UMA 配比并编译便携 AVX2 基线二进制（本机 Zen 5 极限编译加 -NativeZen5）
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\tune_win11_baremetal.ps1
.\scripts\build_win11_native.ps1
# .\scripts\build_win11_native.ps1 -NativeZen5

# 第二步（可选：将本机 FLM / ROCm 运行时就地整合进 runtime\，或生成零安装便携包 dist\TriForge-win64\）
.\scripts\bundle_win11_runtime.ps1
# .\scripts\bundle_win11_runtime.ps1 -PackageDist

# 首次安装环境检查与离线全量测试门禁（155/155 通过，0 失败，clippy 退出码 0）
.\scripts\setup_win11_flm_npu.ps1 -CheckOnly
cargo test --workspace --offline
cargo build --release --offline --bins

# 第三步：后台启动守护进程（默认推荐原生 GGUF，亦支持 Qwen4-35B-A3B-unsloth-bnb-4bit）
# 可选拉取 GGUF 分片：.\scripts\pull_qwen4_gguf.ps1 或 python .\scripts\pull_qwen4_modelscope.py
.\target\release\triforge.exe config set `
    --model-dir "D:\projects\TriForge\models\Qwen4-35B-A3B-GGUF\UD-Q4_K_XL" `
    --cache-dir "D:\projects\TriForge\models" `
    --port 8000 `
    --idle-timeout 30 `
    --npu-policy auto

.\target\release\triforge.exe server start --port 8000 --ui

# 第四步：启动后按需加载/卸载 XDNA 2 NPU 模型（也可直接在 Web 控制台顶部点击「加载 NPU」）
.\target\release\triforge.exe model load lfm3-1.7b-npu
.\target\release\triforge.exe npu load D:\projects\TriForge\models\lfm3-1.7b-npu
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
| **原生 GGUF 与 PLE Sidecar** | `triforge inspect-gguf <path> [--ple=<engram.gguf>] [--header-only]` / `triforge serve --model-dir <dir> --ple <engram.gguf>` | 支持 `UD-Q4_K_XL`（`25.10 GB`）+ 独立 `IQ4_NL` Engram Sidecar（`11.52 GB`）；可用 `.\scripts\pull_qwen4_gguf.ps1` 分片拉取；启动自动校验分片完整性（拒收 `_headers/` 截断探测包）并优先选择完整 GGUF |

### 运行时环境变量与精度 / 预热控制开关

| 参数 / 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--dense-q4` / `--dense-q8`（`TRIFORGE_DENSE_Q4=0` / `TRIFORGE_DENSE_Q8=1`） | `--dense-q4` | 默认启用 4-row-tiled BF16 缩放 Q4 稠密矩阵核，可显式回退 Q8 |
| `--high-precision`（`TRIFORGE_HIGH_PRECISION=1`） | 关闭 | 高保真精度档位：组合启用 `dense-q8` + 敏感层原生 BF16×FP32（Router/HC/Indexer/GDN `in_proj_a/b`）+ 10 层 QSA KV `BF16` + 30 层 GDN 循环状态 `FP32` |
| `TRIFORGE_SENSITIVE_BF16` / `TRIFORGE_KV_PRECISION` / `TRIFORGE_GDN_STATE` | `0` / `bf16` / `bf16` | 可选细粒度消融覆写（`1\|0`、`bf16\|int4`、`fp32\|bf16`），用于单独评估各高保真维度收益 |
| `TRIFORGE_GGUF_DENSE_Q4` | `0` | GGUF 后端稠密投影开关：默认 `0` 保持无损原生 `Q8_0`/K-quant；设为 `1` 启用 CompactQ4 缓存（`TFGDQ401`） |
| `TRIFORGE_HOT_MOE_GGUF_MODE` / `TRIFORGE_HOT_MOE_GGUF_K` | `native` / `48` | GGUF 热专家缓存模式（`native` 无损 / `q4` 启用 `TFHMG002`）与每层专家数；在 32 GiB 主机配合 `TRIFORGE_GGUF_DENSE_Q4=1` 设为 `q4` + `256` 可将全 40 层泛化中文/长对话稳定在 **`22–29 tok/s`**（首次建库 `15.94 GiB` 约 `52s`，规范序指纹跨重启秒挂） |
| `TRIFORGE_RADIX_MEM_MB` | `1536` | `RadixPrefixCache` 内存热快照 LRU 字节预算上限（MiB） |
| `TRIFORGE_ALLOW_LAN_ADMIN` | `0` | 设为 `1` 时允许非环回客户端从 `/ui` 接收 `X-TriForge-Token`（默认仅环回注入） |
| `TRIFORGE_LM_HEAD_Q8` | `0` | 设为 `1` 强制启用 Q8 LM Head（默认按模型精度自动选择） |
| `TRIFORGE_MTP_K` | `1` | 原生 `mtp.layers.0` 推测解码草稿步数（支持 `0` 关闭 / `1` 推荐 / `2`） |
| `TRIFORGE_MTP_Q4_CACHE` | `%USERPROFILE%\.qwen4_foundry\cache\mtp_experts_q4_v1.bin` | `408 MiB` 只读 mmap MTP Q4 专家缓存路径，设为 `off`/`0` 可关闭落盘缓存 |
| `TRIFORGE_BG_PREFETCH` | `1` | 守护进程空闲期后台低优先级预热 MoE/MTP 专家；设为 `0`/`off` 关闭 |
| `TRIFORGE_MEM_BUDGET_GIB` | 物理内存 − 6.25 | 进程常驻权重预算（GiB）：启动时作为硬性工作集下限保留，后台预热填充到 `预算 − 1 GiB`，超预算时按专家 LRU 降级冷专家 |
| `TRIFORGE_BG_PREFETCH_MAX_GIB` | `预算 − 1 − 当前 WS` | 后台预热最大字节预算（GiB），显式设置时覆盖内存预算推导，含 `K>0` 时的 MTP 缓存 |
| `TRIFORGE_BG_PREFETCH_MIN_AVAIL_GIB` | `1.0` | 系统可用物理内存护栏（GiB），低于该值立即停止预热 |
| `TRIFORGE_MOE_HOT_CACHE` | `%USERPROFILE%\.qwen4_foundry\cache\moe_hot_experts_v1.bin` | 跨重启 Zipf 热专家频次持久化文件（`TFMOEH01`） |
| `TRIFORGE_MTP_ADAPTIVE` / `TRIFORGE_MTP_ADAPTIVE_MAX_K` | 默认开启 / `4` | 自适应 `mtp.layers.0` 推测草稿深度上限（`1..=4`），设为 `0` 回退至 `TRIFORGE_MTP_K` |
| `TRIFORGE_MTP_TREE` / `TRIFORGE_MTP_TREE_MARGIN` | `1` / `2.2` | 无损 Top-2 双候选推测树验证开关及启用 margin 阈值（仅贪心解码在低置信首草稿位附挂次优分支） |
| `TRIFORGE_PROFILE_DECODE` | `0` | 设为 `1` 打印 `[mtp-tree]` 提议数、alt 命中率与 `tok/turn` 遥测 |
| `TRIFORGE_HOT_MOE_BITS` / `TRIFORGE_HOT_MOE_K` | `4` / `256`（3-bit 为 `160`） | `HotMoE` 热专家面板位宽（`4` 或 `3`）与每层缓存专家上限 |
| `TRIFORGE_RADIX_DISK_CACHE` | 默认开启 | 持久化 `RadixPrefixCache (TFRDX002)` 落盘缓存（向下兼容 `TFRDX001`）；设为 `0`/`off` 仅保留内存快照 |
| `TRIFORGE_CONTINUOUS_BATCH` | 默认开启 | 连续批处理多槽并发合批；设为 `0`/`off` 禁用，`always` 强制启用 |
| `TRIFORGE_MAX_BATCH_SLOTS` / `TRIFORGE_BATCH_COALESCE_MS` | `16` / `3` | 并发槽位上限与微窗口合批等待时长（ms） |
| `TRIFORGE_DFLASH2_DIR` / `TRIFORGE_DFLASH2_DEBUG` | 默认关闭 / `0` | 原生 `DFlash2DraftModel` 按需开关：设为 `auto`（探测同级 `Qwen4-35B-A3B-DFlash2`）或绝对路径；`DEBUG=1` 打印接受率与耗时 |
| `TRIFORGE_PROFILE_PREFILL` | `0` | 设为 `1` 输出 Prefill 分项耗时分解（`moe`/`gdn`/`qsa`/`mhc`/`mtp`/`ple`） |
| `TRIFORGE_ROCM_REPROBE` | `0` | 设为 `1` 强制忽略 `%USERPROFILE%\.qwen4_foundry\cache\rocm_plans_v2\` 缓存并重跑启动并发切分标定 |
| `TRIFORGE_ROCM_MOE_MIN_HITS` | `0` | MoE 热专家 GPU 卸载最小命中数（默认 `0` 关闭以规避 APU UMA H2D 带宽与 TDP 争用；独显/高 TDP 可设为 `48` 等） |
| `TRIFORGE_DISABLE_ROCM_PREFILL` | `0` | 设为 `1` 可显式禁用 Radeon 880M `gfx1150` WMMA 长 Prefill，强制纯 Zen 5 AVX-512 |
| `TRIFORGE_FORCE_ROCM_PREFILL` | `0` | 设为 `1` 跳过启动 ROI 探针并将 GPU WMMA 门限降至 `B >= 16` |

`GET /health` 额外返回 `weight_backend`（`gguf` / `safetensors`）、`gguf_loaded`、`gguf_architecture`、`engram_format`、`precision_profile`、`qsa_kv_precision`、`gdn_state_precision`、`sensitive_bf16`、`silicon_route`（诚实反映 `"zen5-avx512+gfx1150-wmma-prefill"` 或 `"zen5-avx512"`）、`rocm_gfx1150_active`、`rocm_kernel_dispatches` 与后台预热进度（`moe_warm_experts` / `moe_total_experts` / `moe_prefetch_completed`）。

## 七、OpenAI 兼容 API 与 Qwen4 思考模式规范

TriForge 在单一端口上统一对外提供推理与管理接口，任何支持 OpenAI SDK 的客户端（Cursor、Continue、Open WebUI、LangChain 等）均可零代码接入：

| HTTP 方法与路径 | 目标执行器 | 接口说明 | 
| ----- | ----- | ----- | 
| `POST /v1/chat/completions` | `TriSiliconScheduler` 动态分流 | **真逐 Token SSE 流式输出**（断连即停、UTF-8 多字节安全拼接）、支持 `reasoning_effort`（`auto` / `xhigh` / `high` / `low` / `off`）、`max_tokens` `1..=8192` 及 `X-Silicon-Target: auto|main|npu|prepass`；`usage` 下发 `prefill_duration_ttft`、`decoding_speed_tps` 与 `estimated_tok_per_sec`；触达上限返回 `finish_reason: "length"` |
| `GET /health` | 轻量健康探针 | 返回运行状态、`weight_backend`、`safetensors_loaded`、`gguf_loaded`、`gguf_architecture`、`engram_format`、`precision_profile`、`qsa_kv_precision`、`gdn_state_precision`、`sensitive_bf16`、动态 `silicon_route`、`rocm_gfx1150_active`、`rocm_kernel_dispatches`、AVX-512/NPU 就绪状态与后台预热进度 |
| `POST /v1/embeddings` | 100% `XDNA 2 NPU` 旁路 | 将本地 RAG 向量化请求直接零拷贝卸载至 FastFlowLM NPU 引擎，零主内存带宽争抢 | 
| `POST /v1/eval/logprobs` | 35B 主引擎 | Teacher-forcing 前向评估接口，支持 `chunk_size`、`eval_offset`、`top_k` 与 `probe_ids`，供 `bench_triforge.py --mode ppl-kl` 计算精确 PPL / KL 散度 / Top-1 一致率 |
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

针对 Windows 平台常见的 ONNX Runtime / DirectML 部署路径，TriForge 明确选择 **原生直读 GGUF (`UD-Q4_K_XL` + `IQ4_NL` Engram Sidecar) 与 Safetensors (`bnb-4bit` NF4 + FP8 Engram) 搭配 NPU `Q4NX` 旁路**，核心依据如下：

1. **导出期内存爆炸与量化失真**：`unsloth-bnb-4bit` 采用 `bitsandbytes` 嵌套双重量化（`blocksize=64` NF4 码表 + FP8 `engram`），而 `UD-Q4_K_XL` GGUF 采用混合 K-quant 动态量化。转换为 ONNX 需先反量化还原为 FP16/BF16 计算图（膨胀至 `113.7 GB`）再重新做 INT4 量化，在 32 GB 机器上直接无法原地导出，且二次量化会破坏 Unsloth 针对高敏感注意力/路由层保留的混合精度校准。

2. **自定义稀疏混合算子断层**：Qwen4-35B-A3B 融合了 Gated DeltaNet 线性循环状态、QSA 稀疏注意力、`hc_count=4` 超连接与 Layer-2 1.6 亿行 N-gram `engram` 查表，标准 ONNX 算子集无法将其映射为单次融合内核，更无法利用 Win32 无缓冲 IOCP 按需直读 `2 KiB`/Token 的物理捷径。

3. **各司其职的三硅最优解**：重型 35B MoE 留在 Zen 5 `AVX-512` + Radeon 880M `gfx1150` 上零转换原生运行，而 XDNA 2 NPU 直接采用 AMD/FastFlowLM 专为 XDNA 2 AIE 阵列深度定制的 **`Q4NX` (W4A16)** 格式运行 `<=4B/9B` 伴生模型，兼得最高精度、最小内存占用与最低整机功耗。

## 九、演进路线、贡献指南与开源协议

### 近期演进路线（Roadmap）

1. **[已完成并默认启用] 全栈安全/稳定性加固、模块化拆分与 `K=256` Q4 全覆盖提速 (`v2.2.1`)**：完成 Phase 0–2 与独立红队审查 `C-REVIEW-01` 全部 High/Medium/Low 项清零（含 IOCP DMA 隔离、ROCm 跨页重叠保护、Chunked Prefill/有界背压、环回管理面鉴权、便携 AVX2 默认 + `-NativeZen5` 开关、`cache_banks.rs`/`rocm_dispatch.rs`/`http_util.rs` 拆分），并通过 `K=256` Q4 热专家库消除泛化软缺页抖动（中文/三轮医疗长对话稳定 **`22.03–29.21 tok/s`**）。

2. **[已完成并默认启用] 原生 GGUF 后端、PPL/KL 门禁、P3 双候选推测树与 P4 `gfx1150` 异构并发 Prefill (`v2.2.0`)**：已完成 `UD-Q4_K_XL` + `IQ4_NL` Engram Sidecar 原生直读、`/v1/eval/logprobs` PPL/KL 回归门禁（CPU-only `kl=0.000000`）、P3 Top-2 双候选推测树（`DEC_ZH` 热解码 `+15.9%`、`DEC_CODE` 100% 逐字一致）、P4 `Q4_K/Q5_K/Q6_K/Q8_0` 原生 WMMA 平衡行切分并发与 `rocm_plans_v2` 缓存（`12288×2048` `2.08x`、跨进程 `self-KL=0.000000`、`kl=0.009710`）。

3. **[已完成并默认启用] 长 Prefill、持久化前缀与连续批处理栈**：已完成 `MAX_SPAN_BATCH=1024`、GDN 分块 WY/批量核、QSA 4-query 稀疏并集位掩码、`B >= 64` 形状自检 `gfx1150` WMMA 卸载、持久化 `RadixPrefixCache (TFRDX002/v1)`（`6.5K` 热命中 `104,363 tok/s`）与 16 槽连续批处理（`UNIQUE_B16` 聚合解码 `127.10 tok/s`）。

4. **[已完成并按需门控] 原生零依赖 `DFlash2DraftModel` 推测解码**：`crates/qwen4-core/src/dflash2.rs` 已完成 `layers [20,24,28,32,36]` `attn_hc` 折叠提取、块内因果注意力、贪心顺序 `CandidateSelector (pair_scale=0.5)` 与内存态 `PrefixSnapshot` 一致性（`T3_RUST_T1` 接受率 `43.6% / 30.66 tok/s`，`LONGCTX_6500` 双跑 `5/5`）。**下一阶段**：将 5 层草稿卸载至 XDNA 2 NPU / Radeon 880M iGPU 并探索 `k=2..4` 自适应验证截断，突破 Zen 5 CPU MoE 专家发散瓶颈。

5. **[已实现无锁环与按需多模态] XDNA 2 NPU 跨硅草稿直通与 ViT 热挂载**：`CrossSiliconDraftRingBuffer`（SPSC 无锁共享环）与 `MultiShardSafetensors::mount_vision_on_demand` 已落地并接入 `/v1/chat/completions`。

### 贡献指南与参考资料

欢迎提交 Issue 与 Pull Request，参与代码贡献前请阅读仓库内的 `CONTRIBUTING.md`（包含零外部 C 依赖红线、热路径零堆分配审计及 SIMD 余弦相似度门禁）。

* 模型权重与架构规范：[unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) · [Unsloth Qwen4 官方文档](https://unsloth.ai/docs/zh/mo-xing/qwen4)

* AMD Windows 11 硬件加速栈：[AMD ROCm 7.2 `gfx1150` 文档](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html) · [Unsloth AMD 指南](https://unsloth.ai/docs/zh/ji-chu-zhi-shi/amd) · [ROCm/FastFlowLM (XDNA 2 NPU)](https://github.com/ROCm/FastFlowLM)

* 命令行设计参考：[Microsoft Foundry Local CLI Reference](https://learn.microsoft.com/en-us/azure/foundry-local/reference/reference-cli)

### 开源协议（License）

本项目基于 **Apache License 2.0** 协议开源，完整条款见仓库根目录 `LICENSE` 文件。
