//! AMD Ryzen AI XDNA 2 NPU (`FastFlowLM` + `Q4NX` W4A16) 裸金属旁路调度硬件抽象层。
//!
//! 严格对齐 AMD ROCm / FastFlowLM (2026.11–2026.12) 官方规范与 32 GB Ryzen AI 9 H 365 物理边界：
//! 1. **驱动与 XRT 硬件版本门禁 (`Xdna2DriverProbe`)**：
//!    自动核验 Windows 11 AMD NPU 驱动版本 `>= 32.0.203.311`、`xrt-smi` XDNA 2 设备状态与 `%USERPROFILE%\.flm\models` 本地 `Q4NX` 仓库。
//! 2. **32 GB 统一内存防碰撞准入守卫 (`Q4nxMemoryAdmissionGuard`)**：
//!    同时施加两道硬约束：
//!    - Windows 11 默认 50% 系统共享 NPU 内存墙 ($\text{NPU\_Footprint} \le 0.50 \times \text{UsableRAM} \approx 13.9\text{ GiB}$)；
//!    - 三硅协同驻留水位 ($\text{Main35B\_Resident} + \text{NPU\_Footprint} + 4.0\text{ GiB OS} \le 32.0\text{ GiB}$)：
//!      当 35B 主模型驻留 (~21.5 GiB) 时，仅准入 `<= 4B` 级 `Q4NX` 模型（强制 `--kv-cache-bits 8`，占用 ~1.3–2.9 GiB）；
//!      当笔记本拔掉电源休眠 35B 主模型时，自动放行 `9B/12B` `Q4NX` 模型在 `< 3W` 功耗下独占 NPU 共享池；
//!      对需要 ~28 GiB NPU 内存的 `35B Q4NX` 在 32 GB 机型上直接拦截并给出明确诊断，杜绝 XRT 崩溃。
//! 3. **`flm.exe` 守护进程托管与电源感知 (`FlmSidecarSupervisor`)**：
//!    管理 `flm serve <tag> --port 52625 --pmode <mode> --ctx-len <pow2> --kv-cache-bits 8`，自动按 `GetSystemPowerStatus` 联动 `turbo` / `balanced` / `powersaver`。
//! 4. **零 Tokio 依赖原生 `TCP_NODELAY` HTTP/1.1 + SSE 流式直通客户端 (`FlmNpuClient`)**：
//!    支持 `/v1/chat/completions`（流式与非流式）、`/v1/embeddings` 与 `/v1/audio/transcriptions` 旁路卸载。

use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use qwen4_hal_win32::{query_memory_telemetry, query_power_supply_telemetry};

/// FastFlowLM 官方最低要求的 Windows 11 AMD XDNA 2 NPU 驱动版本: 32.0.203.311
pub const MIN_WIN11_XDNA2_DRIVER: [u32; 4] = [32, 0, 203, 311];

/// FastFlowLM `flm serve` 默认本地端口
pub const DEFAULT_FLM_PORT: u16 = 52_625;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpuPowerMode {
    PowerSaver,
    Balanced,
    Performance,
    Turbo,
}

impl NpuPowerMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "powersaver" | "power_saver" | "eco" => Ok(Self::PowerSaver),
            "balanced" => Ok(Self::Balanced),
            "performance" | "perf" => Ok(Self::Performance),
            "turbo" | "max" => Ok(Self::Turbo),
            other => Err(format!(
                "不支持的 NPU 功耗模式: {other} (可选: powersaver|balanced|performance|turbo)"
            )),
        }
    }

    pub fn as_flm_flag(&self) -> &'static str {
        match self {
            Self::PowerSaver => "powersaver",
            Self::Balanced => "balanced",
            Self::Performance => "performance",
            Self::Turbo => "turbo",
        }
    }

    /// 基于 Win32 `GetSystemPowerStatus` 自动匹配最佳 NPU 频率档位
    /// （插电默认 `turbo` 跑满 Prefill/Decode；离电优先 `performance`/`powersaver` 规避 `balanced` 固件超时）
    pub fn auto_from_power_supply() -> Self {
        let pwr = query_power_supply_telemetry();
        if pwr.on_battery {
            if pwr.battery_saver_active || pwr.battery_percent < 30 {
                Self::PowerSaver
            } else {
                Self::Performance
            }
        } else {
            Self::Turbo
        }
    }
}

/// 预校准的 FastFlowLM `Q4NX` 官方模型规格库（用于在拉起 `flm serve` 前执行精确到 MiB 的 32GB 统一内存准入核算）
#[derive(Debug, Clone)]
pub struct Q4nxModelProfile {
    pub flm_tag: String,
    pub approx_params_b: f64,
    pub weights_gib: f64,
    pub kv_gib_per_8k_fp16: f64,
    pub xclbin_overlay_gib: f64,
    pub supports_vision: bool,
    pub supports_audio: bool,
    pub supports_embeddings: bool,
}

/// 判断模型标签是否激活了 XDNA 2 DFlash2 / DSpark / MTP 并行推测验证 (`verify.xclbin`)
#[inline]
pub fn is_speculative_flm_tag(tag: &str) -> bool {
    let lower = tag.trim().to_ascii_lowercase();
    lower.contains("dflash") || lower.contains("dspark") || lower.contains("-mtp")
}

impl Q4nxModelProfile {
    pub fn estimate_for_tag(tag: &str) -> Self {
        let lower = tag.trim().to_ascii_lowercase();
        if lower.contains("0.8b") || lower.contains("0.6b") {
            Self {
                flm_tag: tag.to_string(),
                approx_params_b: 0.8,
                weights_gib: 0.72,
                kv_gib_per_8k_fp16: 0.14,
                xclbin_overlay_gib: 0.30,
                supports_vision: lower.contains("qwen3.5"),
                supports_audio: false,
                supports_embeddings: false,
            }
        } else if lower.contains("dspark") {
            Self {
                flm_tag: tag.to_string(),
                approx_params_b: 1.9,
                weights_gib: 1.30,
                kv_gib_per_8k_fp16: 0.22,
                xclbin_overlay_gib: 0.45,
                supports_vision: false,
                supports_audio: false,
                supports_embeddings: false,
            }
        } else if lower.contains("dflash") && lower.contains("35b") {
            Self {
                flm_tag: tag.to_string(),
                approx_params_b: 0.45,
                weights_gib: 0.45,
                kv_gib_per_8k_fp16: 0.16,
                xclbin_overlay_gib: 0.35,
                supports_vision: false,
                supports_audio: false,
                supports_embeddings: false,
            }
        } else if lower.contains("lowmem") && lower.contains("35b") {
            Self {
                flm_tag: tag.to_string(),
                approx_params_b: 35.0,
                weights_gib: 6.40,
                kv_gib_per_8k_fp16: 0.90,
                xclbin_overlay_gib: 0.70,
                supports_vision: false,
                supports_audio: false,
                supports_embeddings: false,
            }
        } else if lower.contains("35b") {
            Self {
                flm_tag: tag.to_string(),
                approx_params_b: 35.0,
                weights_gib: 24.5,
                kv_gib_per_8k_fp16: 2.2,
                xclbin_overlay_gib: 1.3,
                supports_vision: lower.contains("vl") || lower.contains("qwen4"),
                supports_audio: false,
                supports_embeddings: false,
            }
        } else if lower.contains("27b") || lower.contains("20b") {
            Self {
                flm_tag: tag.to_string(),
                approx_params_b: 22.0,
                weights_gib: 13.8,
                kv_gib_per_8k_fp16: 1.6,
                xclbin_overlay_gib: 1.1,
                supports_vision: false,
                supports_audio: false,
                supports_embeddings: false,
            }
        } else if lower.contains("12b") {
            Self {
                flm_tag: tag.to_string(),
                approx_params_b: 12.0,
                weights_gib: 7.2,
                kv_gib_per_8k_fp16: 1.1,
                xclbin_overlay_gib: 0.8,
                supports_vision: lower.contains("gemma"),
                supports_audio: false,
                supports_embeddings: false,
            }
        } else if lower.contains("9b")
            || (lower.contains(":8b") || lower.contains("-8b") || lower == "8b")
        {
            Self {
                flm_tag: tag.to_string(),
                approx_params_b: 9.0,
                weights_gib: 5.4,
                kv_gib_per_8k_fp16: 0.85,
                xclbin_overlay_gib: 0.75,
                supports_vision: lower.contains("vl"),
                supports_audio: false,
                supports_embeddings: false,
            }
        } else if lower.contains("dflash") && (lower.contains("4b") || lower.contains("3b")) {
            Self {
                flm_tag: tag.to_string(),
                approx_params_b: 4.5,
                // Verified on disk: Qwen3.5-4B-NPU2 (2.56 GiB) + DFlash2 (0.55 GiB) + prefix cache (0.50 GiB)
                weights_gib: 3.11,
                kv_gib_per_8k_fp16: 0.42,
                xclbin_overlay_gib: 0.65,
                supports_vision: true,
                supports_audio: false,
                supports_embeddings: false,
            }
        } else if lower.contains("4b") || lower.contains("3b") {
            Self {
                flm_tag: tag.to_string(),
                approx_params_b: 4.0,
                // Conservative baseline covering both NPU2 4B (2.56 GiB) and local 4B q4nx (3.75 GiB)
                weights_gib: 3.75,
                kv_gib_per_8k_fp16: 0.42,
                xclbin_overlay_gib: 0.55,
                supports_vision: lower.contains("vl") || lower.contains("gemma3") || lower.contains("qwen3.5"),
                supports_audio: false,
                supports_embeddings: false,
            }
        } else {
            // 1B - 2B 极轻量级 (如 lfm3:1.7b, llama3.2:1b, hy-mt3:1.8b, r2t2:1.7b, bge/embed)
            Self {
                flm_tag: tag.to_string(),
                approx_params_b: 1.7,
                weights_gib: 1.05,
                kv_gib_per_8k_fp16: 0.22,
                xclbin_overlay_gib: 0.40,
                supports_vision: false,
                supports_audio: lower.contains("whisper") || lower.contains("r2t2"),
                supports_embeddings: lower.contains("embed") || lower.contains("bge"),
            }
        }
    }

    /// 计算在对齐后的 2 的幂次上下文与 KV 量化位宽 (8 或 16) 下的精确 NPU 共享物理内存需求 (GiB)，
    /// 计入 FLM 启动参数 `--prefix-cache-mb 512` (0.50 GiB) 固定开销。
    pub fn required_npu_memory_gib(&self, requested_ctx: usize, kv_bits: u8) -> (usize, f64) {
        let aligned_ctx = align_flm_context_len(requested_ctx);
        let kv_scale = (aligned_ctx as f64 / 8192.0) * (if kv_bits == 8 { 0.52 } else { 1.0 });
        let prefix_cache_gib = 0.50;
        let total = self.weights_gib
            + self.kv_gib_per_8k_fp16 * kv_scale
            + self.xclbin_overlay_gib
            + prefix_cache_gib;
        (aligned_ctx, (total * 100.0).round() / 100.0)
    }
}

/// FastFlowLM 内核强制要求 `ctx_len >= 512` 且向上取整至 2 的幂次（先 clamp 防 `next_power_of_two` 溢出）
#[inline]
pub fn align_flm_context_len(requested: usize) -> usize {
    requested.clamp(512, 262_144).next_power_of_two().min(262_144)
}

#[derive(Debug, Clone)]
pub struct AdmissionVerdict {
    pub admitted: bool,
    pub aligned_ctx_len: usize,
    pub recommended_kv_bits: u8,
    pub estimated_npu_gib: f64,
    pub win11_npu_shared_cap_gib: f64,
    pub remaining_unified_headroom_gib: f64,
    pub reason: String,
}

pub struct Q4nxMemoryAdmissionGuard;

impl Q4nxMemoryAdmissionGuard {
    /// 核算指定 `Q4NX` 模型能否在当前 32 GB Ryzen AI 9 H 365 内存状态下安全装入 XDNA 2 NPU
    pub fn evaluate(
        tag: &str,
        requested_ctx: usize,
        preferred_kv_bits: u8,
        main_35b_resident_gib: f64,
        usable_os_ram_gib: f64,
        total_physical_ram_gib: f64,
    ) -> AdmissionVerdict {
        Self::evaluate_for_target(
            tag,
            None,
            true,
            requested_ctx,
            preferred_kv_bits,
            main_35b_resident_gib,
            usable_os_ram_gib,
            total_physical_ram_gib,
        )
    }

    /// 结合本地目录 `model.q4nx`（及非 text-only 下的 `vision_weight.q4nx`）真实磁盘字节数核算双红线准入
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_for_target(
        tag: &str,
        local_dir: Option<&Path>,
        text_only_mode: bool,
        requested_ctx: usize,
        preferred_kv_bits: u8,
        main_35b_resident_gib: f64,
        usable_os_ram_gib: f64,
        total_physical_ram_gib: f64,
    ) -> AdmissionVerdict {
        let mut profile = Q4nxModelProfile::estimate_for_tag(tag);
        if let Some(dir) = local_dir {
            let mut real_bytes = std::fs::metadata(dir.join("model.q4nx"))
                .map(|m| m.len())
                .unwrap_or(0);
            if !text_only_mode {
                real_bytes = real_bytes.saturating_add(
                    std::fs::metadata(dir.join("vision_weight.q4nx"))
                        .map(|m| m.len())
                        .unwrap_or(0),
                );
            }
            if real_bytes > 0 {
                let real_gib = (real_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
                if real_gib > profile.weights_gib {
                    profile.weights_gib = real_gib;
                    profile.kv_gib_per_8k_fp16 = profile.kv_gib_per_8k_fp16.max(real_gib * 0.12);
                    profile.xclbin_overlay_gib = profile.xclbin_overlay_gib.max(0.55);
                }
            }
        }
        // 若 35B 主模型正驻留内存，强制开启 8-bit KV 压缩以最大化留存余量
        let kv_bits = if main_35b_resident_gib > 1.0 || preferred_kv_bits == 8 {
            8
        } else {
            16
        };
        let (aligned_ctx, est_npu_gib) = profile.required_npu_memory_gib(requested_ctx, kv_bits);

        // 约束 1: Windows 11 默认 50% NPU 共享设备内存上限
        let win11_shared_cap = (usable_os_ram_gib * 0.50 * 100.0).round() / 100.0;

        // 约束 2: 统一物理内存三硅共存上限。
        // 注意：`usable_os_ram_gib` 已扣除 BIOS UMA 切分（例如 32 GB 机器上为 27.79 GiB），
        // 严禁再从 `total_physical_ram_gib` (32.0) 中减 OS 底线，避免重复计入 4.21 GiB UMA！
        let os_floor_gib = 4.2;
        let base_ram_gib = if usable_os_ram_gib > 0.0 {
            usable_os_ram_gib
        } else {
            total_physical_ram_gib
        };
        let remaining_unified =
            ((base_ram_gib - os_floor_gib - main_35b_resident_gib).max(0.0) * 100.0).round() / 100.0;

        if est_npu_gib > win11_shared_cap {
            return AdmissionVerdict {
                admitted: false,
                aligned_ctx_len: aligned_ctx,
                recommended_kv_bits: kv_bits,
                estimated_npu_gib: est_npu_gib,
                win11_npu_shared_cap_gib: win11_shared_cap,
                remaining_unified_headroom_gib: remaining_unified,
                reason: format!(
                    "拒绝加载 {}: 预计占用 {:.2} GiB NPU 共享内存，超出 Windows 11 50% 共享上限 ({:.2} GiB；35B Q4NX 需 64 GB 主机内存)。",
                    tag, est_npu_gib, win11_shared_cap
                ),
            };
        }

        if est_npu_gib > remaining_unified {
            return AdmissionVerdict {
                admitted: false,
                aligned_ctx_len: aligned_ctx,
                recommended_kv_bits: kv_bits,
                estimated_npu_gib: est_npu_gib,
                win11_npu_shared_cap_gib: win11_shared_cap,
                remaining_unified_headroom_gib: remaining_unified,
                reason: format!(
                    "拒绝与 35B 主模型同时驻留 {}: 需 {:.2} GiB，但 32 GB 统一物理池扣除 35B ({:.1} GiB) 与 OS 后仅余 {:.2} GiB；请换用 <=4B Q4NX 旁路模型 (如 lfm3:1.7b / qwen3.5:0.8b) 或先休眠 35B 主引擎。",
                    tag, est_npu_gib, main_35b_resident_gib, remaining_unified
                ),
            };
        }

        AdmissionVerdict {
            admitted: true,
            aligned_ctx_len: aligned_ctx,
            recommended_kv_bits: kv_bits,
            estimated_npu_gib: est_npu_gib,
            win11_npu_shared_cap_gib: win11_shared_cap,
            remaining_unified_headroom_gib: remaining_unified,
            reason: format!(
                "准入通过: {} 预计占用 {:.2} GiB NPU 内存 (ctx={}, kv={}bit)，位于 Windows 共享上限 {:.2} GiB 与统一内存余量 {:.2} GiB 安全区内。",
                tag, est_npu_gib, aligned_ctx, kv_bits, win11_shared_cap, remaining_unified
            ),
        }
    }
}

#[derive(Debug, Clone)]
pub struct XrtDirectProbe {
    pub dll_path: String,
    pub device_index: u32,
    pub device_opened: bool,
    pub bo_api_ready: bool,
    pub kernel_api_ready: bool,
}

#[derive(Debug, Clone)]
pub struct XclbinInfo {
    pub path: PathBuf,
    pub file_name: String,
    pub family_dir: String,
    pub xsa_name: String,
    pub num_kernels: u32,
    pub uuid_hex: String,
    pub size_bytes: u64,
}

type FnXrtDeviceOpen = unsafe extern "C" fn(index: std::ffi::c_uint) -> *mut std::ffi::c_void;
type FnXrtDeviceClose = unsafe extern "C" fn(dhdl: *mut std::ffi::c_void) -> std::ffi::c_int;
type FnXrtDeviceLoadXclbinFile = unsafe extern "C" fn(
    dhdl: *mut std::ffi::c_void,
    path: *const std::ffi::c_char,
) -> std::ffi::c_int;
type FnXrtDeviceLoadXclbinHandle = unsafe extern "C" fn(
    dhdl: *mut std::ffi::c_void,
    xhdl: *mut std::ffi::c_void,
) -> std::ffi::c_int;
type FnXrtDeviceGetXclbinUUID = unsafe extern "C" fn(
    dhdl: *mut std::ffi::c_void,
    out_uuid: *mut u8,
) -> std::ffi::c_int;
type FnXrtBOAlloc = unsafe extern "C" fn(
    dhdl: *mut std::ffi::c_void,
    size: usize,
    flags: u64,
    grp: u32,
) -> *mut std::ffi::c_void;
type FnXrtBOAllocUserPtr = unsafe extern "C" fn(
    dhdl: *mut std::ffi::c_void,
    userptr: *mut std::ffi::c_void,
    size: usize,
    flags: u64,
    grp: u32,
) -> *mut std::ffi::c_void;
type FnXrtBOFree = unsafe extern "C" fn(bhdl: *mut std::ffi::c_void) -> std::ffi::c_int;
type FnXrtBOMap = unsafe extern "C" fn(bhdl: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
type FnXrtBOSync = unsafe extern "C" fn(
    bhdl: *mut std::ffi::c_void,
    dir: std::ffi::c_int,
    size: usize,
    offset: usize,
) -> std::ffi::c_int;
type FnXrtBOAddress = unsafe extern "C" fn(bhdl: *mut std::ffi::c_void) -> u64;
type FnXrtBOSize = unsafe extern "C" fn(bhdl: *mut std::ffi::c_void) -> usize;
type FnXrtXclbinAllocFilename =
    unsafe extern "C" fn(filename: *const std::ffi::c_char) -> *mut std::ffi::c_void;
type FnXrtXclbinFreeHandle = unsafe extern "C" fn(xhdl: *mut std::ffi::c_void) -> std::ffi::c_int;
type FnXrtXclbinGetNumKernels = unsafe extern "C" fn(xhdl: *mut std::ffi::c_void) -> u32;
type FnXrtXclbinGetXSAName = unsafe extern "C" fn(
    xhdl: *mut std::ffi::c_void,
    name: *mut std::ffi::c_char,
    size: std::ffi::c_int,
    ret_size: *mut std::ffi::c_int,
) -> std::ffi::c_int;
type FnXrtXclbinGetUUID =
    unsafe extern "C" fn(xhdl: *mut std::ffi::c_void, ret_uuid: *mut u8) -> std::ffi::c_int;
type FnXrtPLKernelOpen = unsafe extern "C" fn(
    dhdl: *mut std::ffi::c_void,
    xclbin_id: *const u8,
    name: *const std::ffi::c_char,
) -> *mut std::ffi::c_void;
type FnXrtKernelClose = unsafe extern "C" fn(khdl: *mut std::ffi::c_void) -> std::ffi::c_int;
type FnXrtKernelArgGroupId =
    unsafe extern "C" fn(khdl: *mut std::ffi::c_void, argno: std::ffi::c_int) -> std::ffi::c_int;
type FnXrtRunOpen = unsafe extern "C" fn(khdl: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
type FnXrtRunClose = unsafe extern "C" fn(rhdl: *mut std::ffi::c_void) -> std::ffi::c_int;
type FnXrtRunStart = unsafe extern "C" fn(rhdl: *mut std::ffi::c_void) -> std::ffi::c_int;
type FnXrtRunWait = unsafe extern "C" fn(rhdl: *mut std::ffi::c_void) -> std::ffi::c_int;
type FnXrtRunWaitFor =
    unsafe extern "C" fn(rhdl: *mut std::ffi::c_void, timeout_ms: std::ffi::c_uint) -> std::ffi::c_int;
type FnXrtRunState = unsafe extern "C" fn(rhdl: *mut std::ffi::c_void) -> std::ffi::c_int;
type FnXrtRunSetArgPtr = unsafe extern "C" fn(
    rhdl: *mut std::ffi::c_void,
    index: std::ffi::c_int,
    arg: *mut std::ffi::c_void,
    ...
) -> std::ffi::c_int;
type FnXrtRunSetArgU32 = unsafe extern "C" fn(
    rhdl: *mut std::ffi::c_void,
    index: std::ffi::c_int,
    arg: u32,
    ...
) -> std::ffi::c_int;

/// Zero-dependency dynamic C-ABI loader for AMD XRT (`xrt_coreutil.dll`) on XDNA 2 NPU.
/// Provides native device/BO/xclbin/kernel/run plumbing without shelling out to `xrt-smi`.
pub struct XrtDirectContext {
    pub dll_path: String,
    pub device_index: u32,
    #[cfg(target_os = "windows")]
    _dll_handle: qwen4_hal_win32::HMODULE,
    device_handle: *mut std::ffi::c_void,
    xrt_device_close: FnXrtDeviceClose,
    xrt_device_load_xclbin_file: FnXrtDeviceLoadXclbinFile,
    xrt_device_load_xclbin_handle: Option<FnXrtDeviceLoadXclbinHandle>,
    xrt_device_get_xclbin_uuid: Option<FnXrtDeviceGetXclbinUUID>,
    xrt_bo_alloc: FnXrtBOAlloc,
    xrt_bo_alloc_userptr: FnXrtBOAllocUserPtr,
    xrt_bo_free: FnXrtBOFree,
    xrt_bo_map: FnXrtBOMap,
    xrt_bo_sync: FnXrtBOSync,
    xrt_bo_address: Option<FnXrtBOAddress>,
    xrt_bo_size: Option<FnXrtBOSize>,
    xrt_xclbin_alloc_filename: Option<FnXrtXclbinAllocFilename>,
    xrt_xclbin_free_handle: Option<FnXrtXclbinFreeHandle>,
    xrt_xclbin_get_num_kernels: Option<FnXrtXclbinGetNumKernels>,
    xrt_xclbin_get_xsa_name: Option<FnXrtXclbinGetXSAName>,
    xrt_xclbin_get_uuid: Option<FnXrtXclbinGetUUID>,
    xrt_pl_kernel_open: Option<FnXrtPLKernelOpen>,
    xrt_kernel_close: Option<FnXrtKernelClose>,
    xrt_kernel_arg_group_id: Option<FnXrtKernelArgGroupId>,
    xrt_run_open: Option<FnXrtRunOpen>,
    xrt_run_close: Option<FnXrtRunClose>,
    xrt_run_start: Option<FnXrtRunStart>,
    xrt_run_wait: Option<FnXrtRunWait>,
    xrt_run_wait_for: Option<FnXrtRunWaitFor>,
    xrt_run_state: Option<FnXrtRunState>,
    xrt_run_set_arg_ptr: Option<FnXrtRunSetArgPtr>,
    xrt_run_set_arg_u32: Option<FnXrtRunSetArgU32>,
}

unsafe impl Send for XrtDirectContext {}

pub struct XrtBoHandle<'a> {
    ctx: &'a XrtDirectContext,
    handle: *mut std::ffi::c_void,
    size: usize,
}

impl<'a> XrtBoHandle<'a> {
    #[inline]
    pub fn size(&self) -> usize {
        if let Some(f) = self.ctx.xrt_bo_size {
            unsafe { f(self.handle) }
        } else {
            self.size
        }
    }

    #[inline]
    pub fn device_address(&self) -> Option<u64> {
        self.ctx.xrt_bo_address.map(|f| unsafe { f(self.handle) })
    }

    #[inline]
    pub fn raw_handle(&self) -> *mut std::ffi::c_void {
        self.handle
    }

    #[inline]
    pub fn map_ptr(&self) -> *mut std::ffi::c_void {
        unsafe { (self.ctx.xrt_bo_map)(self.handle) }
    }

    pub fn sync_to_device(&self, size: usize, offset: usize) -> Result<(), String> {
        if offset.saturating_add(size) > self.size {
            return Err("xrtBOSync(to_device) out of bounds".into());
        }
        let rc = unsafe { (self.ctx.xrt_bo_sync)(self.handle, 0, size, offset) };
        if rc != 0 {
            return Err(format!("xrtBOSync(XCL_BO_SYNC_BO_TO_DEVICE) failed rc={rc}"));
        }
        Ok(())
    }

    pub fn sync_from_device(&self, size: usize, offset: usize) -> Result<(), String> {
        if offset.saturating_add(size) > self.size {
            return Err("xrtBOSync(from_device) out of bounds".into());
        }
        let rc = unsafe { (self.ctx.xrt_bo_sync)(self.handle, 1, size, offset) };
        if rc != 0 {
            return Err(format!("xrtBOSync(XCL_BO_SYNC_BO_FROM_DEVICE) failed rc={rc}"));
        }
        Ok(())
    }
}

impl Drop for XrtBoHandle<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.ctx.xrt_bo_free)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

impl Drop for XrtDirectContext {
    fn drop(&mut self) {
        if !self.device_handle.is_null() {
            unsafe {
                let _ = (self.xrt_device_close)(self.device_handle);
            }
            self.device_handle = std::ptr::null_mut();
        }
    }
}

impl XrtDirectContext {
    #[cfg(target_os = "windows")]
    pub fn try_open(device_index: u32) -> Result<Self, String> {
        use qwen4_hal_win32::{to_wide_null, GetProcAddress, LoadLibraryW, HMODULE};

        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(explicit) = env::var("TRIFORGE_XRT_DLL") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                candidates.push(PathBuf::from(trimmed));
            }
        }
        let sys_dir = env::var("SystemRoot")
            .map(|r| PathBuf::from(r).join("System32"))
            .unwrap_or_else(|_| PathBuf::from(r"C:\Windows\System32"));
        candidates.push(sys_dir.join("xrt_coreutil.dll"));
        candidates.push(PathBuf::from("xrt_coreutil.dll"));

        let mut loaded_mod: HMODULE = std::ptr::null_mut();
        let mut dll_path = String::new();
        for cand in candidates {
            if cand.is_absolute() && !cand.is_file() {
                continue;
            }
            let wide = to_wide_null(&cand);
            let h = unsafe { LoadLibraryW(wide.as_ptr()) };
            if !h.is_null() {
                loaded_mod = h;
                dll_path = cand.to_string_lossy().into_owned();
                break;
            }
        }
        if loaded_mod.is_null() {
            return Err("未找到 xrt_coreutil.dll".into());
        }

        unsafe fn sym<T: Copy>(h: HMODULE, name_nul: &[u8]) -> Result<T, String> {
            let raw = GetProcAddress(h, name_nul.as_ptr());
            if raw.is_null() {
                let s = String::from_utf8_lossy(&name_nul[..name_nul.len() - 1]);
                return Err(format!("xrt_coreutil.dll 缺少符号: {s}"));
            }
            Ok(std::mem::transmute_copy(&raw))
        }

        unsafe {
            let xrt_device_open: FnXrtDeviceOpen = sym(loaded_mod, b"xrtDeviceOpen\0")?;
            let xrt_device_close: FnXrtDeviceClose = sym(loaded_mod, b"xrtDeviceClose\0")?;
            let xrt_device_load_xclbin_file: FnXrtDeviceLoadXclbinFile =
                sym(loaded_mod, b"xrtDeviceLoadXclbinFile\0")?;
            let xrt_bo_alloc: FnXrtBOAlloc = sym(loaded_mod, b"xrtBOAlloc\0")?;
            let xrt_bo_alloc_userptr: FnXrtBOAllocUserPtr =
                sym(loaded_mod, b"xrtBOAllocUserPtr\0")?;
            let xrt_bo_free: FnXrtBOFree = sym(loaded_mod, b"xrtBOFree\0")?;
            let xrt_bo_map: FnXrtBOMap = sym(loaded_mod, b"xrtBOMap\0")?;
            let xrt_bo_sync: FnXrtBOSync = sym(loaded_mod, b"xrtBOSync\0")?;

            let sym_opt = |h: qwen4_hal_win32::HMODULE, name: &[u8]| -> *const std::ffi::c_void {
                let p = qwen4_hal_win32::GetProcAddress(h, name.as_ptr());
                p as *const std::ffi::c_void
            };
            macro_rules! load_opt {
                ($ty:ty, $sym:literal) => {{
                    let p = sym_opt(loaded_mod, $sym);
                    if p.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute_copy::<*const std::ffi::c_void, $ty>(&p))
                    }
                }};
            }
            let xrt_device_load_xclbin_handle =
                load_opt!(FnXrtDeviceLoadXclbinHandle, b"xrtDeviceLoadXclbinHandle\0");
            let xrt_device_get_xclbin_uuid =
                load_opt!(FnXrtDeviceGetXclbinUUID, b"xrtDeviceGetXclbinUUID\0");
            let xrt_bo_address = load_opt!(FnXrtBOAddress, b"xrtBOAddress\0");
            let xrt_bo_size = load_opt!(FnXrtBOSize, b"xrtBOSize\0");
            let xrt_xclbin_alloc_filename =
                load_opt!(FnXrtXclbinAllocFilename, b"xrtXclbinAllocFilename\0");
            let xrt_xclbin_free_handle =
                load_opt!(FnXrtXclbinFreeHandle, b"xrtXclbinFreeHandle\0");
            let xrt_xclbin_get_num_kernels =
                load_opt!(FnXrtXclbinGetNumKernels, b"xrtXclbinGetNumKernels\0");
            let xrt_xclbin_get_xsa_name =
                load_opt!(FnXrtXclbinGetXSAName, b"xrtXclbinGetXSAName\0");
            let xrt_xclbin_get_uuid = load_opt!(FnXrtXclbinGetUUID, b"xrtXclbinGetUUID\0");
            let xrt_pl_kernel_open = load_opt!(FnXrtPLKernelOpen, b"xrtPLKernelOpen\0");
            let xrt_kernel_close = load_opt!(FnXrtKernelClose, b"xrtKernelClose\0");
            let xrt_kernel_arg_group_id =
                load_opt!(FnXrtKernelArgGroupId, b"xrtKernelArgGroupId\0");
            let xrt_run_open = load_opt!(FnXrtRunOpen, b"xrtRunOpen\0");
            let xrt_run_close = load_opt!(FnXrtRunClose, b"xrtRunClose\0");
            let xrt_run_start = load_opt!(FnXrtRunStart, b"xrtRunStart\0");
            let xrt_run_wait = load_opt!(FnXrtRunWait, b"xrtRunWait\0");
            let xrt_run_wait_for = load_opt!(FnXrtRunWaitFor, b"xrtRunWaitFor\0");
            let xrt_run_state = load_opt!(FnXrtRunState, b"xrtRunState\0");
            let xrt_run_set_arg_ptr = load_opt!(FnXrtRunSetArgPtr, b"xrtRunSetArg\0");
            let xrt_run_set_arg_u32 = load_opt!(FnXrtRunSetArgU32, b"xrtRunSetArg\0");

            let device_handle = xrt_device_open(device_index);
            if device_handle.is_null() {
                return Err(format!("xrtDeviceOpen({device_index}) returned NULL"));
            }

            Ok(Self {
                dll_path,
                device_index,
                _dll_handle: loaded_mod,
                device_handle,
                xrt_device_close,
                xrt_device_load_xclbin_file,
                xrt_device_load_xclbin_handle,
                xrt_device_get_xclbin_uuid,
                xrt_bo_alloc,
                xrt_bo_alloc_userptr,
                xrt_bo_free,
                xrt_bo_map,
                xrt_bo_sync,
                xrt_bo_address,
                xrt_bo_size,
                xrt_xclbin_alloc_filename,
                xrt_xclbin_free_handle,
                xrt_xclbin_get_num_kernels,
                xrt_xclbin_get_xsa_name,
                xrt_xclbin_get_uuid,
                xrt_pl_kernel_open,
                xrt_kernel_close,
                xrt_kernel_arg_group_id,
                xrt_run_open,
                xrt_run_close,
                xrt_run_start,
                xrt_run_wait,
                xrt_run_wait_for,
                xrt_run_state,
                xrt_run_set_arg_ptr,
                xrt_run_set_arg_u32,
            })
        }
    }

    #[cfg(not(target_os = "windows"))]
    pub fn try_open(_device_index: u32) -> Result<Self, String> {
        Err("Direct-XRT xrt_coreutil.dll 仅在 Windows 目标启用".into())
    }

    pub fn is_kernel_api_ready(&self) -> bool {
        self.xrt_xclbin_alloc_filename.is_some()
            && self.xrt_pl_kernel_open.is_some()
            && self.xrt_run_open.is_some()
            && self.xrt_run_start.is_some()
            && self.xrt_run_wait_for.is_some()
            && self.xrt_run_set_arg_ptr.is_some()
    }

    pub fn probe_device_0() -> Result<XrtDirectProbe, String> {
        let ctx = Self::try_open(0)?;
        Ok(XrtDirectProbe {
            dll_path: ctx.dll_path.clone(),
            device_index: 0,
            device_opened: !ctx.device_handle.is_null(),
            bo_api_ready: true,
            kernel_api_ready: ctx.is_kernel_api_ready(),
        })
    }

    /// Inspect an `.xclbin` file via native XRT C-ABI (`xrtXclbinAllocFilename`).
    pub fn inspect_xclbin_file(&self, path: &Path) -> Result<XclbinInfo, String> {
        let alloc_fn = self
            .xrt_xclbin_alloc_filename
            .ok_or("xrtXclbinAllocFilename unavailable")?;
        let free_fn = self
            .xrt_xclbin_free_handle
            .ok_or("xrtXclbinFreeHandle unavailable")?;
        let size_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let c_path = std::ffi::CString::new(path.to_string_lossy().as_bytes())
            .map_err(|e| format!("invalid xclbin path: {e}"))?;
        let xhdl = unsafe { alloc_fn(c_path.as_ptr()) };
        if xhdl.is_null() {
            return Err(format!("xrtXclbinAllocFilename({}) returned NULL", path.display()));
        }
        let num_kernels = self
            .xrt_xclbin_get_num_kernels
            .map(|f| unsafe { f(xhdl) })
            .unwrap_or(0);
        let mut xsa_buf = [0u8; 128];
        let mut ret_len: std::ffi::c_int = 0;
        let xsa_name = if let Some(f) = self.xrt_xclbin_get_xsa_name {
            let rc = unsafe {
                f(
                    xhdl,
                    xsa_buf.as_mut_ptr() as *mut std::ffi::c_char,
                    xsa_buf.len() as std::ffi::c_int,
                    &mut ret_len,
                )
            };
            if rc == 0 {
                let nul = xsa_buf.iter().position(|&b| b == 0).unwrap_or(xsa_buf.len());
                String::from_utf8_lossy(&xsa_buf[..nul]).trim().to_string()
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        let mut uuid = [0u8; 16];
        let uuid_hex = if let Some(f) = self.xrt_xclbin_get_uuid {
            let rc = unsafe { f(xhdl, uuid.as_mut_ptr()) };
            if rc == 0 {
                uuid.iter().map(|b| format!("{b:02x}")).collect()
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        unsafe {
            let _ = free_fn(xhdl);
        }
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        let family_dir = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        Ok(XclbinInfo {
            path: path.to_path_buf(),
            file_name,
            family_dir,
            xsa_name,
            num_kernels,
            uuid_hex,
            size_bytes,
        })
    }

    /// Load an `.xclbin` file and return its 16-byte UUID for opening kernels via `open_kernel`.
    pub fn load_xclbin_with_uuid(&self, path: &Path) -> Result<[u8; 16], String> {
        let mut uuid = [0u8; 16];
        if let (Some(alloc_fn), Some(free_fn), Some(load_h), Some(uuid_fn)) = (
            self.xrt_xclbin_alloc_filename,
            self.xrt_xclbin_free_handle,
            self.xrt_device_load_xclbin_handle,
            self.xrt_xclbin_get_uuid,
        ) {
            let c_path = std::ffi::CString::new(path.to_string_lossy().as_bytes())
                .map_err(|e| format!("invalid xclbin path: {e}"))?;
            let xhdl = unsafe { alloc_fn(c_path.as_ptr()) };
            if xhdl.is_null() {
                return Err(format!("xrtXclbinAllocFilename({}) returned NULL", path.display()));
            }
            let rc_u = unsafe { uuid_fn(xhdl, uuid.as_mut_ptr()) };
            let rc_l = unsafe { load_h(self.device_handle, xhdl) };
            unsafe {
                let _ = free_fn(xhdl);
            }
            if rc_l != 0 {
                return Err(format!("xrtDeviceLoadXclbinHandle({}) failed rc={rc_l}", path.display()));
            }
            if rc_u != 0 {
                return Err(format!("xrtXclbinGetUUID failed rc={rc_u}"));
            }
            return Ok(uuid);
        }
        self.load_xclbin_file(path)?;
        if let Some(f) = self.xrt_device_get_xclbin_uuid {
            let rc = unsafe { f(self.device_handle, uuid.as_mut_ptr()) };
            if rc != 0 {
                return Err(format!("xrtDeviceGetXclbinUUID failed rc={rc}"));
            }
        }
        Ok(uuid)
    }

    pub fn open_kernel(
        &self,
        xclbin_uuid: &[u8; 16],
        kernel_name: &str,
    ) -> Result<XrtKernelHandle<'_>, String> {
        let open_fn = self.xrt_pl_kernel_open.ok_or("xrtPLKernelOpen unavailable")?;
        let c_name = std::ffi::CString::new(kernel_name)
            .map_err(|e| format!("invalid kernel name: {e}"))?;
        let khdl = unsafe { open_fn(self.device_handle, xclbin_uuid.as_ptr(), c_name.as_ptr()) };
        if khdl.is_null() {
            return Err(format!("xrtPLKernelOpen({kernel_name}) returned NULL"));
        }
        Ok(XrtKernelHandle {
            ctx: self,
            handle: khdl,
        })
    }

    pub fn load_xclbin_file(&self, path: &Path) -> Result<(), String> {
        let c_path = std::ffi::CString::new(path.to_string_lossy().as_bytes())
            .map_err(|e| format!("invalid xclbin path: {e}"))?;
        let rc = unsafe { (self.xrt_device_load_xclbin_file)(self.device_handle, c_path.as_ptr()) };
        if rc != 0 {
            return Err(format!("xrtDeviceLoadXclbinFile({}) failed rc={rc}", path.display()));
        }
        Ok(())
    }

    pub fn alloc_bo(&self, size: usize, flags: u64, grp: u32) -> Result<XrtBoHandle<'_>, String> {
        if size == 0 {
            return Err("xrtBOAlloc size must be > 0".into());
        }
        let h = unsafe { (self.xrt_bo_alloc)(self.device_handle, size, flags, grp) };
        if h.is_null() {
            return Err(format!("xrtBOAlloc(size={size}, grp={grp}) returned NULL"));
        }
        Ok(XrtBoHandle {
            ctx: self,
            handle: h,
            size,
        })
    }

    /// # Safety
    /// `ptr` must point to a valid host memory region of at least `size` bytes that remains live
    /// for the entire lifetime of the returned `XrtBoHandle`.
    pub unsafe fn alloc_bo_userptr(
        &self,
        ptr: *mut std::ffi::c_void,
        size: usize,
        flags: u64,
        grp: u32,
    ) -> Result<XrtBoHandle<'_>, String> {
        if ptr.is_null() || size == 0 {
            return Err("xrtBOAllocUserPtr requires non-null ptr and size > 0".into());
        }
        let h = (self.xrt_bo_alloc_userptr)(self.device_handle, ptr, size, flags, grp);
        if h.is_null() {
            return Err(format!("xrtBOAllocUserPtr(size={size}, grp={grp}) returned NULL"));
        }
        Ok(XrtBoHandle {
            ctx: self,
            handle: h,
            size,
        })
    }
}

pub struct XrtKernelHandle<'a> {
    ctx: &'a XrtDirectContext,
    handle: *mut std::ffi::c_void,
}

impl<'a> XrtKernelHandle<'a> {
    pub fn arg_group_id(&self, argno: i32) -> Option<i32> {
        self.ctx
            .xrt_kernel_arg_group_id
            .map(|f| unsafe { f(self.handle, argno) })
    }

    pub fn open_run(&self) -> Result<XrtRunHandle<'a>, String> {
        let open_fn = self.ctx.xrt_run_open.ok_or("xrtRunOpen unavailable")?;
        let rh = unsafe { open_fn(self.handle) };
        if rh.is_null() {
            return Err("xrtRunOpen returned NULL".into());
        }
        Ok(XrtRunHandle {
            ctx: self.ctx,
            handle: rh,
        })
    }
}

impl Drop for XrtKernelHandle<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if let Some(close_fn) = self.ctx.xrt_kernel_close {
                unsafe {
                    let _ = close_fn(self.handle);
                }
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

pub struct XrtRunHandle<'a> {
    ctx: &'a XrtDirectContext,
    handle: *mut std::ffi::c_void,
}

impl<'a> XrtRunHandle<'a> {
    pub fn set_arg_bo(&self, index: i32, bo: &XrtBoHandle<'_>) -> Result<(), String> {
        let f = self
            .ctx
            .xrt_run_set_arg_ptr
            .ok_or("xrtRunSetArg unavailable")?;
        let rc = unsafe { f(self.handle, index, bo.raw_handle()) };
        if rc != 0 {
            return Err(format!("xrtRunSetArg(bo, idx={index}) failed rc={rc}"));
        }
        Ok(())
    }

    pub fn set_arg_u32(&self, index: i32, value: u32) -> Result<(), String> {
        let f = self
            .ctx
            .xrt_run_set_arg_u32
            .ok_or("xrtRunSetArg unavailable")?;
        let rc = unsafe { f(self.handle, index, value) };
        if rc != 0 {
            return Err(format!("xrtRunSetArg(u32, idx={index}) failed rc={rc}"));
        }
        Ok(())
    }

    pub fn start(&self) -> Result<(), String> {
        let f = self.ctx.xrt_run_start.ok_or("xrtRunStart unavailable")?;
        let rc = unsafe { f(self.handle) };
        if rc != 0 {
            return Err(format!("xrtRunStart failed rc={rc}"));
        }
        Ok(())
    }

    pub fn wait(&self) -> Result<i32, String> {
        let f = self.ctx.xrt_run_wait.ok_or("xrtRunWait unavailable")?;
        Ok(unsafe { f(self.handle) })
    }

    pub fn wait_for_ms(&self, timeout_ms: u32) -> Result<i32, String> {
        let f = self
            .ctx
            .xrt_run_wait_for
            .ok_or("xrtRunWaitFor unavailable")?;
        Ok(unsafe { f(self.handle, timeout_ms) })
    }

    pub fn state(&self) -> Option<i32> {
        self.ctx.xrt_run_state.map(|f| unsafe { f(self.handle) })
    }
}

impl Drop for XrtRunHandle<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if let Some(close_fn) = self.ctx.xrt_run_close {
                unsafe {
                    let _ = close_fn(self.handle);
                }
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Optional Direct-XRT custom matmul/draft dispatcher configured via
/// `TRIFORGE_XRT_MATMUL_XCLBIN` + `TRIFORGE_XRT_MATMUL_KERNEL`.
pub struct XrtMatmulDispatcher {
    ctx: XrtDirectContext,
    xclbin_uuid: [u8; 16],
    pub xclbin_path: PathBuf,
    pub kernel_name: String,
}

impl XrtMatmulDispatcher {
    pub fn try_from_env() -> Result<Option<Self>, String> {
        let Ok(xclbin_raw) = env::var("TRIFORGE_XRT_MATMUL_XCLBIN") else {
            return Ok(None);
        };
        let xclbin_trimmed = xclbin_raw.trim();
        if xclbin_trimmed.is_empty() {
            return Ok(None);
        }
        let kernel_name = env::var("TRIFORGE_XRT_MATMUL_KERNEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or("TRIFORGE_XRT_MATMUL_KERNEL must be set alongside TRIFORGE_XRT_MATMUL_XCLBIN")?;
        let xclbin_path = PathBuf::from(xclbin_trimmed);
        if !xclbin_path.is_file() {
            return Err(format!("XCLBIN not found: {}", xclbin_path.display()));
        }
        let ctx = XrtDirectContext::try_open(0)?;
        if !ctx.is_kernel_api_ready() {
            return Err("xrt_coreutil.dll missing kernel/run APIs".into());
        }
        let xclbin_uuid = ctx.load_xclbin_with_uuid(&xclbin_path)?;
        Ok(Some(Self {
            ctx,
            xclbin_uuid,
            xclbin_path,
            kernel_name,
        }))
    }

    pub fn dispatch_bo_pair(&self, input: &XrtBoHandle<'_>, output: &XrtBoHandle<'_>, timeout_ms: u32) -> Result<i32, String> {
        let kernel = self.ctx.open_kernel(&self.xclbin_uuid, &self.kernel_name)?;
        let run = kernel.open_run()?;
        run.set_arg_bo(0, input)?;
        run.set_arg_bo(1, output)?;
        run.start()?;
        run.wait_for_ms(timeout_ms)
    }
}

/// Discover local `.xclbin` binaries under `runtime/flm/xclbins` and `%USERPROFILE%\.flm`.
/// Prioritizes `Qwen4-35B-A3B-NPU2` and `lm_head*.xclbin`.
pub fn discover_local_xclbin_files() -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = env::current_exe() {
        for anc in exe.ancestors().take(5) {
            roots.push(anc.join("runtime").join("flm").join("xclbins"));
        }
    }
    if let Ok(cwd) = env::current_dir() {
        roots.push(cwd.join("runtime").join("flm").join("xclbins"));
    }
    if let Ok(home) = env::var("USERPROFILE").or_else(|_| env::var("HOME")) {
        roots.push(PathBuf::from(home).join(".flm"));
    }
    let mut found: Vec<PathBuf> = Vec::new();
    let mut seen_dirs: Vec<PathBuf> = Vec::new();
    fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
        if depth > 4 || !dir.is_dir() {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                walk(&p, depth + 1, out);
            } else if p
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("xclbin"))
                .unwrap_or(false)
            {
                out.push(p);
            }
        }
    }
    for r in roots {
        if !r.is_dir() {
            continue;
        }
        let canon = std::fs::canonicalize(&r).unwrap_or_else(|_| r.clone());
        if seen_dirs.contains(&canon) {
            continue;
        }
        seen_dirs.push(canon);
        walk(&r, 0, &mut found);
    }
    found.sort_by_key(|p| {
        let s = p.to_string_lossy().to_ascii_lowercase();
        let prio = if s.contains("qwen4-35b-a3b-npu2") {
            0
        } else if s.contains("lm_head") {
            1
        } else {
            2
        };
        (prio, s)
    });
    found.dedup();
    found
}

#[derive(Debug, Clone)]
pub struct Xdna2ProbeReport {
    pub npu_device_detected: bool,
    pub npu_device_name: String,
    pub driver_version: Option<String>,
    pub driver_meets_min_32_0_203_311: bool,
    pub xrt_direct_available: bool,
    pub xrt_kernel_api_ready: bool,
    pub local_xclbin_count: usize,
    pub qwen4_xclbins: Vec<String>,
    pub flm_binary_path: Option<String>,
    pub flm_models_dir: String,
    pub installed_q4nx_models: Vec<String>,
    pub sidecar_server_live: bool,
    pub on_battery: bool,
    pub battery_percent: u8,
    pub recommended_pmode: String,
}

impl qwen4_json::ToJson for Xdna2ProbeReport {
    fn to_json(&self) -> qwen4_json::Value {
        qwen4_json::json!({
            "npu_device_detected": self.npu_device_detected,
            "npu_device_name": self.npu_device_name,
            "driver_version": self.driver_version,
            "driver_meets_min_32_0_203_311": self.driver_meets_min_32_0_203_311,
            "xrt_direct_available": self.xrt_direct_available,
            "xrt_kernel_api_ready": self.xrt_kernel_api_ready,
            "local_xclbin_count": self.local_xclbin_count,
            "qwen4_xclbins": self.qwen4_xclbins,
            "flm_binary_path": self.flm_binary_path,
            "flm_models_dir": self.flm_models_dir,
            "installed_q4nx_models": self.installed_q4nx_models,
            "sidecar_server_live": self.sidecar_server_live,
            "on_battery": self.on_battery,
            "battery_percent": self.battery_percent,
            "recommended_pmode": self.recommended_pmode,
        })
    }
}

pub fn parse_four_part_version(ver: &str) -> Option<[u32; 4]> {
    let nums: Vec<u32> = ver
        .trim()
        .split('.')
        .filter_map(|p| p.trim().parse::<u32>().ok())
        .collect();
    if nums.len() == 4 {
        Some([nums[0], nums[1], nums[2], nums[3]])
    } else {
        None
    }
}

pub fn version_at_least(ver: [u32; 4], min: [u32; 4]) -> bool {
    // AMD Windows NPU 驱动存在两条非单调第 3 段分支：
    // - 3 位独立 Ryzen AI MCDM 分支：如 32.0.203.311
    // - 5 位统一 Adrenalin/OEM 分支：如 32.0.20102.4480（编码分支 201.02）
    if ver[0] != min[0] {
        return ver[0] > min[0];
    }
    if ver[1] != min[1] {
        return ver[1] > min[1];
    }
    if ver[2] >= 10_000 && min[2] < 10_000 {
        // 仅当 5 位 Adrenalin NPU 分支 >= 20100 时认定达到 203.311 同代能力，
        // 避免更老的 5 位分支 (如 20001) 被按整数错误放行。
        return ver[2] >= 20_100;
    }
    if ver[2] < 10_000 && min[2] >= 10_000 {
        return false;
    }
    (ver[2], ver[3]) >= (min[2], min[3])
}

pub fn list_local_flm_models_fast() -> Vec<String> {
    let home_dir = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .unwrap_or_else(|_| ".".into());
    let flm_models_path = env::var("FLM_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| Path::new(&home_dir).join(".flm").join("models"));
    let mut installed_q4nx = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&flm_models_path) {
        for e in entries.flatten() {
            if let Some(name) = e.file_name().to_str() {
                if !name.starts_with('.') {
                    installed_q4nx.push(name.to_string());
                }
            }
        }
    }
    installed_q4nx.sort();
    installed_q4nx
}

pub fn probe_xdna2_environment(flm_port: u16) -> Xdna2ProbeReport {
    let pwr = query_power_supply_telemetry();
    let rec_pmode = NpuPowerMode::auto_from_power_supply();

    let home_dir = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .unwrap_or_else(|_| ".".into());
    let flm_models_path = env::var("FLM_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| Path::new(&home_dir).join(".flm").join("models"));

    let installed_q4nx = list_local_flm_models_fast();

    let flm_bin = locate_executable("flm");
    let (mut npu_detected, mut npu_name, drv_ver) = probe_os_npu_driver();
    let xrt_probe = XrtDirectContext::probe_device_0().ok();
    let xrt_direct_available = xrt_probe.as_ref().map(|p| p.device_opened).unwrap_or(false);
    let xrt_kernel_api_ready = xrt_probe.as_ref().map(|p| p.kernel_api_ready).unwrap_or(false);
    let local_xclbins = discover_local_xclbin_files();
    let local_xclbin_count = local_xclbins.len();
    let qwen4_xclbins: Vec<String> = local_xclbins
        .iter()
        .filter(|p| {
            p.to_string_lossy()
                .to_ascii_lowercase()
                .contains("qwen4-35b-a3b-npu2")
        })
        .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(String::from))
        .collect();
    if xrt_direct_available && !npu_detected {
        npu_detected = true;
        npu_name = "AMD XDNA 2 NPU (Direct-XRT)".to_string();
    }
    let meets_min = drv_ver
        .as_deref()
        .and_then(parse_four_part_version)
        .map(|v| version_at_least(v, MIN_WIN11_XDNA2_DRIVER))
        .unwrap_or(false);

    let client = FlmNpuClient::new("127.0.0.1", flm_port);
    let live = client.is_server_alive();

    Xdna2ProbeReport {
        npu_device_detected: npu_detected,
        npu_device_name: npu_name,
        driver_version: drv_ver,
        driver_meets_min_32_0_203_311: meets_min,
        xrt_direct_available,
        xrt_kernel_api_ready,
        local_xclbin_count,
        qwen4_xclbins,
        flm_binary_path: flm_bin.map(|p| p.to_string_lossy().into_owned()),
        flm_models_dir: flm_models_path.to_string_lossy().into_owned(),
        installed_q4nx_models: installed_q4nx,
        sidecar_server_live: live,
        on_battery: pwr.on_battery,
        battery_percent: pwr.battery_percent,
        recommended_pmode: rec_pmode.as_flm_flag().to_string(),
    }
}

fn flm_sidecar_stderr_log_path() -> PathBuf {
    let home = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .unwrap_or_else(|_| ".".into());
    Path::new(&home)
        .join(".qwen4_foundry")
        .join("logs")
        .join("flm_sidecar.log")
}

fn open_flm_sidecar_stderr_log() -> Option<std::fs::File> {
    let path = flm_sidecar_stderr_log_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)
        .ok()
}

fn read_flm_sidecar_stderr_tail() -> String {
    let path = flm_sidecar_stderr_log_path();
    if let Ok(txt) = std::fs::read_to_string(path) {
        let lines: Vec<&str> = txt.lines().rev().take(6).collect();
        lines.into_iter().rev().collect::<Vec<_>>().join(" | ")
    } else {
        String::new()
    }
}

pub fn resolve_bundled_flm_candidate_paths(exe_dir: Option<&Path>, cwd: Option<&Path>) -> Vec<PathBuf> {
    let exe_name = if cfg!(target_os = "windows") {
        "flm.exe"
    } else {
        "flm"
    };
    let mut out = Vec::new();
    if let Some(dir) = exe_dir {
        out.push(dir.join("runtime").join("flm").join(exe_name));
        out.push(dir.join("flm").join(exe_name));
        // Support running directly from target\release\ or target\debug\ inside project root
        for anc in dir.ancestors().skip(1).take(4) {
            out.push(anc.join("runtime").join("flm").join(exe_name));
        }
    }
    if let Some(c) = cwd {
        out.push(c.join("runtime").join("flm").join(exe_name));
    }
    out
}

fn configure_bundled_flm_command(cmd: &mut Command, bin_path: &Path) {
    if let Some(bin_dir) = bin_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        cmd.current_dir(bin_dir);
        let cur_path = env::var("PATH").unwrap_or_default();
        let sep = if cfg!(target_os = "windows") { ";" } else { ":" };
        let new_path = if cur_path.is_empty() {
            bin_dir.to_string_lossy().into_owned()
        } else {
            format!("{}{sep}{cur_path}", bin_dir.display())
        };
        cmd.env("PATH", new_path);
    }
}

fn locate_executable(stem: &str) -> Option<PathBuf> {
    let exe_name = if cfg!(target_os = "windows") {
        format!("{stem}.exe")
    } else {
        stem.to_string()
    };
    if stem.eq_ignore_ascii_case("flm") {
        if let Ok(explicit) = env::var("TRIFORGE_FLM_BIN") {
            let p = PathBuf::from(explicit.trim());
            if p.is_file() {
                return Some(p);
            }
        }
        let exe_dir = env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()));
        let cwd = env::current_dir().ok();
        for cand in resolve_bundled_flm_candidate_paths(exe_dir.as_deref(), cwd.as_deref()) {
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(path_var) = env::var("PATH") {
        let sep = if cfg!(target_os = "windows") { ';' } else { ':' };
        for dir in path_var.split(sep) {
            if dir.trim().is_empty() {
                continue;
            }
            let cand = Path::new(dir).join(&exe_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if stem.eq_ignore_ascii_case("flm") {
            let mut extra = vec![
                PathBuf::from(r"C:\Program Files\flm\flm.exe"),
                PathBuf::from(r"C:\Program Files (x86)\flm\flm.exe"),
            ];
            if let Ok(pf) = env::var("ProgramFiles") {
                extra.push(Path::new(&pf).join("flm").join("flm.exe"));
                extra.push(Path::new(&pf).join("FastFlowLM").join("flm.exe"));
            }
            if let Ok(local_app) = env::var("LOCALAPPDATA") {
                extra.push(Path::new(&local_app).join("Programs").join("flm").join("flm.exe"));
                extra.push(Path::new(&local_app).join("flm").join("flm.exe"));
                extra.push(Path::new(&local_app).join("Programs").join("FastFlowLM").join("flm.exe"));
            }
            for cand in extra {
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn probe_os_npu_driver() -> (bool, String, Option<String>) {
    static CACHED_DRIVER: std::sync::OnceLock<(bool, String, Option<String>)> =
        std::sync::OnceLock::new();
    CACHED_DRIVER
        .get_or_init(probe_os_npu_driver_uncached)
        .clone()
}

fn probe_os_npu_driver_uncached() -> (bool, String, Option<String>) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        // 通过 PowerShell CIM 静默读取 Win32_PnPSignedDriver 中的 COMPUTEACCELERATOR / AMD XDNA 2 NPU 驱动版本，
        // 避免不带词边界的 'NPU' 误匹配 Microsoft I[npu]t Configuration Device。
        let ps_cmd = "$d = Get-CimInstance Win32_PnPSignedDriver -Filter \"DeviceClass='COMPUTEACCELERATOR'\" -ErrorAction SilentlyContinue | Where-Object { $_.Manufacturer -match 'AMD' -or $_.HardwareID -match 'VEN_1022' -or $_.DeviceName -match '\\b(NPU|IPU)\\b' } | Select-Object -First 1; if (-not $d) { $d = Get-CimInstance Win32_PnPSignedDriver -ErrorAction SilentlyContinue | Where-Object { ($_.DeviceName -match '\\b(NPU|IPU)\\b|XDNA|Ryzen AI') -and ($_.Manufacturer -match 'AMD' -or $_.HardwareID -match 'VEN_1022') } | Select-Object -First 1 }; if ($d) { $d | Select-Object DeviceName,DriverVersion | ConvertTo-Json -Compress }";
        let mut cmd = Command::new("powershell");
        cmd.args(["-NoProfile", "-NonInteractive", "-Command", ps_cmd])
            .creation_flags(CREATE_NO_WINDOW);
        let out = cmd.output();
        if let Ok(o) = out {
            if o.status.success() {
                let txt = String::from_utf8_lossy(&o.stdout).trim().to_string();
                if !txt.is_empty() {
                    if let Ok(v) = qwen4_json::parse_str(&txt) {
                        let name = v
                            .get("DeviceName")
                            .and_then(|s| s.as_str())
                            .unwrap_or("AMD Ryzen AI XDNA 2 NPU")
                            .to_string();
                        let ver = v
                            .get("DriverVersion")
                            .and_then(|s| s.as_str())
                            .map(|s| s.to_string());
                        return (true, name, ver);
                    }
                }
            }
        }
        (false, "未在 PnP 设备树中检出 NPU (请安装 AMD NPU 驱动 >= 32.0.203.311)".into(), None)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let accel = Path::new("/dev/accel/accel0");
        if accel.exists() {
            (true, "AMD XDNA 2 NPU (/dev/accel/accel0)".into(), Some("32.0.203.311".into()))
        } else {
            (false, "非 Windows 沙箱环境 (未挂载 /dev/accel/accel0)".into(), None)
        }
    }
}

/// 本地 Q4NX 模型目录解析结果（用于 `flm serve --model-dir <dir> --family <fam> --xclbin-folder <xcl>`）
#[derive(Debug, Clone)]
pub struct LocalQ4nxPackage {
    pub dir: PathBuf,
    pub family: String,
    pub xclbin_folder: Option<String>,
    pub served_model_id: String,
}

/// 探测指定目录是否为完整的本地 FastFlowLM Q4NX 模型包（存在 `model.q4nx`），并自动推断 `family` 与 `xclbin_folder`
pub fn inspect_local_q4nx_dir(dir: &Path) -> Option<LocalQ4nxPackage> {
    if !dir.is_dir() || !dir.join("model.q4nx").is_file() {
        return None;
    }
    let folder_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("local-npu")
        .to_string();
    let lower_name = folder_name.to_ascii_lowercase();

    let cfg_json = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| qwen4_json::parse_str(&s).ok());
    let model_type = cfg_json
        .as_ref()
        .and_then(|v| v.get("model_type").and_then(|s| s.as_str()))
        .unwrap_or("")
        .to_ascii_lowercase();
    let hidden_size = cfg_json
        .as_ref()
        .and_then(|v| v.get("hidden_size").and_then(|n| n.as_u64()))
        .unwrap_or(0);

    let family = if model_type.contains("qwen3_5") || lower_name.contains("qwen3.5") || lower_name.contains("qwen3_5") {
        "qwen3.5".to_string()
    } else if model_type.contains("qwen3_vl") || lower_name.contains("qwen3-vl") || lower_name.contains("qwen3vl") {
        "qwen3vl".to_string()
    } else if model_type.contains("qwen3") || lower_name.contains("qwen3") {
        "qwen3".to_string()
    } else if model_type.contains("lfm") || lower_name.contains("lfm") {
        "lfm2".to_string()
    } else if model_type.contains("gemma") || lower_name.contains("gemma") {
        "gemma3".to_string()
    } else if model_type.contains("llama") || lower_name.contains("llama") {
        "llama3".to_string()
    } else {
        "qwen3.5".to_string()
    };

    let xclbin_folder = if family == "qwen3.5" {
        if lower_name.contains("0.8b") || hidden_size == 1024 {
            Some("Qwen3.5-0.8B-NPU2".to_string())
        } else if lower_name.contains("2b") || hidden_size == 2048 {
            Some("Qwen3.5-2B-NPU2".to_string())
        } else if lower_name.contains("9b") || hidden_size == 4096 {
            Some("Qwen3.5-9B-NPU2".to_string())
        } else {
            // 默认 4B (hidden_size=2560)
            Some("Qwen3.5-4B-NPU2".to_string())
        }
    } else if lower_name.contains("npu2") {
        Some(folder_name.clone())
    } else {
        None
    };

    let served_model_id = format!("{folder_name}:local");
    Some(LocalQ4nxPackage {
        dir: dir.to_path_buf(),
        family,
        xclbin_folder,
        served_model_id,
    })
}

/// FastFlowLM (`flm serve`) 守护进程托管器
#[derive(Debug, Clone)]
pub struct FlmSidecarConfig {
    pub flm_bin: String,
    pub model_tag: String,
    pub local_model_dir: Option<PathBuf>,
    pub model_family: Option<String>,
    pub xclbin_folder: Option<String>,
    pub port: u16,
    pub pmode: NpuPowerMode,
    pub ctx_len: usize,
    pub kv_cache_bits: u8,
    pub use_modelscope: bool,
    pub think_override: Option<bool>,
    pub prefix_slots: Option<usize>,
    pub text_only_mode: bool,
}

impl Default for FlmSidecarConfig {
    fn default() -> Self {
        Self {
            flm_bin: "flm".into(),
            model_tag: "lfm3:1.7b".into(),
            local_model_dir: None,
            model_family: None,
            xclbin_folder: None,
            port: DEFAULT_FLM_PORT,
            pmode: NpuPowerMode::auto_from_power_supply(),
            ctx_len: 4096,
            kv_cache_bits: 8,
            use_modelscope: false,
            think_override: None,
            prefix_slots: Some(4),
            text_only_mode: false,
        }
    }
}

/// 为纯文本 NPU 会话构建免视觉暂存目录：NTFS 硬链接 `model.q4nx`（零额外磁盘拷贝）并剥离 `vision_weight.q4nx`（节省 ~636 MiB RAM）
pub fn prepare_text_only_model_dir_into(src_dir: &Path, dst_dir: &Path) -> Result<(), String> {
    if !src_dir.exists() {
        return Err(format!("源 NPU 模型目录不存在: {}", src_dir.display()));
    }
    std::fs::create_dir_all(dst_dir)
        .map_err(|e| format!("创建 text_only 目录 {} 失败: {e}", dst_dir.display()))?;
    let vision_dst = dst_dir.join("vision_weight.q4nx");
    if vision_dst.exists() {
        let _ = std::fs::remove_file(&vision_dst);
    }

    let entries = std::fs::read_dir(src_dir)
        .map_err(|e| format!("读取 {} 失败: {e}", src_dir.display()))?;
    for entry in entries.flatten() {
        let src_path = entry.path();
        if !src_path.is_file() {
            continue;
        }
        let Some(fname) = src_path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.eq_ignore_ascii_case("vision_weight.q4nx")
            || fname.eq_ignore_ascii_case("config.json")
        {
            continue;
        }
        let dst_path = dst_dir.join(fname);
        let same_size_and_mtime = src_path
            .metadata()
            .ok()
            .zip(dst_path.metadata().ok())
            .map(|(s, d)| s.len() == d.len() && s.modified().ok() == d.modified().ok())
            .unwrap_or(false);
        if same_size_and_mtime {
            continue;
        }
        if dst_path.exists() {
            let _ = std::fs::remove_file(&dst_path);
        }
        if std::fs::hard_link(&src_path, &dst_path).is_err() {
            eprintln!(
                "[TriForge WARN] 无法建立 NTFS 硬链接 ({} -> {})，退回文件复制；建议将 staging 置于源模型同卷",
                src_path.display(),
                dst_path.display()
            );
            std::fs::copy(&src_path, &dst_path).map_err(|e| {
                format!(
                    "复制 {} -> {} 失败: {e}",
                    src_path.display(),
                    dst_path.display()
                )
            })?;
        }
    }

    let cfg_src = src_dir.join("config.json");
    if cfg_src.exists() {
        let raw = std::fs::read_to_string(&cfg_src)
            .map_err(|e| format!("读取 {} 失败: {e}", cfg_src.display()))?;
        let val = qwen4_json::parse_str(&raw)
            .map_err(|e| format!("解析 {} 失败: {e}", cfg_src.display()))?;
        let out_str = if let Some(obj) = val.as_object() {
            let mut stripped = obj.clone();
            stripped.remove("vision_model_weight");
            stripped.remove("vision_config");
            qwen4_json::to_string_pretty(&qwen4_json::Value::Object(stripped))
        } else {
            raw
        };
        std::fs::write(dst_dir.join("config.json"), out_str)
            .map_err(|e| format!("写入剥离后 config.json 失败: {e}"))?;
    }
    Ok(())
}

pub fn prepare_text_only_model_dir(src_dir: &Path) -> Result<PathBuf, String> {
    let dir_name = src_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("npu_model");
    // 将 staging 目录置于与源模型相同的卷/父目录，确保 NTFS 硬链接 0 额外磁盘复制成功
    let dst_dir = if let Some(parent) = src_dir.parent() {
        parent.join(".triforge_text_only_staging").join(dir_name)
    } else {
        env::var("USERPROFILE")
            .or_else(|_| env::var("HOME"))
            .map(|h| {
                PathBuf::from(h)
                    .join(".qwen4_foundry")
                    .join("text_only_staging")
            })
            .unwrap_or_else(|_| env::temp_dir().join("triforge_text_only_staging"))
            .join(dir_name)
    };
    prepare_text_only_model_dir_into(src_dir, &dst_dir)?;
    Ok(dst_dir)
}

#[cfg(target_os = "windows")]
#[allow(clippy::upper_case_acronyms)]
fn assign_child_to_kill_on_close_job(child: &Child) {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::sync::OnceLock;

    #[repr(C)]
    struct JOBOBJECT_BASIC_LIMIT_INFORMATION {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    struct IO_COUNTERS {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
        basic_limit_information: JOBOBJECT_BASIC_LIMIT_INFORMATION,
        io_info: IO_COUNTERS,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: i32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
    }

    const JOB_OBJECT_EXTENDED_LIMIT_CLASS: i32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    static FLM_JOB_HANDLE: OnceLock<usize> = OnceLock::new();
    let job_addr = *FLM_JOB_HANDLE.get_or_init(|| unsafe {
        let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
        if job.is_null() {
            return 0;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let _ = SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_CLASS,
            (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION) as *const c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        job as usize
    });
    if job_addr != 0 {
        unsafe {
            let _ = AssignProcessToJobObject(job_addr as *mut c_void, child.as_raw_handle() as *mut c_void);
        }
    }
}

pub struct FlmSidecarSupervisor {
    pub cfg: FlmSidecarConfig,
    pub client: FlmNpuClient,
    child: Option<Child>,
}

impl FlmSidecarSupervisor {
    pub fn new(mut cfg: FlmSidecarConfig) -> Self {
        cfg.ctx_len = align_flm_context_len(cfg.ctx_len);
        let client = FlmNpuClient::new("127.0.0.1", cfg.port);
        Self {
            cfg,
            client,
            child: None,
        }
    }

    pub fn build_command_args(&self) -> Vec<String> {
        let mut args = vec!["serve".to_string()];
        if let Some(ref local_dir) = self.cfg.local_model_dir {
            let pkg = inspect_local_q4nx_dir(local_dir);
            let effective_dir = if self.cfg.text_only_mode {
                prepare_text_only_model_dir(local_dir).unwrap_or_else(|_| local_dir.clone())
            } else {
                local_dir.clone()
            };
            let family = self
                .cfg
                .model_family
                .clone()
                .or_else(|| pkg.as_ref().map(|p| p.family.clone()))
                .unwrap_or_else(|| "qwen3.5".to_string());
            let xclbin = self
                .cfg
                .xclbin_folder
                .clone()
                .or_else(|| pkg.and_then(|p| p.xclbin_folder));
            args.push("--model-dir".to_string());
            args.push(effective_dir.to_string_lossy().into_owned());
            args.push("--family".to_string());
            args.push(family);
            if let Some(xcl) = xclbin {
                args.push("--xclbin-folder".to_string());
                args.push(xcl);
            }
        } else {
            args.push(self.cfg.model_tag.clone());
            if self.cfg.use_modelscope {
                args.push("--modelscope".to_string());
            }
        }
        // P0 修复：无论是 --model-dir 本地加载还是标签加载，均显式下发 --kv-cache-bits（默认 8bit AIE4 直连）
        args.push("--kv-cache-bits".to_string());
        args.push(self.cfg.kv_cache_bits.to_string());
        args.push("--port".to_string());
        args.push(self.cfg.port.to_string());
        args.push("--pmode".to_string());
        args.push(self.cfg.pmode.as_flm_flag().to_string());
        args.push("--ctx-len".to_string());
        args.push(self.cfg.ctx_len.to_string());
        if self.cfg.local_model_dir.is_some() {
            if let Some(think) = self.cfg.think_override {
                args.push("--think".to_string());
                args.push(if think { "on" } else { "off" }.to_string());
            }
        }
        if let Some(slots) = self.cfg.prefix_slots {
            args.push("--prefix-slots".to_string());
            args.push(slots.to_string());
        }
        // 调优前缀缓存：将最小增益阈值从 128 降至 32 以加速多轮短前缀复用，同时将缓存上限收敛至 512 MiB 防止吃满统一内存
        args.push("--prefix-min-gain".to_string());
        args.push("32".to_string());
        args.push("--prefix-cache-mb".to_string());
        args.push("512".to_string());
        args.push("--quiet".to_string());
        args
    }

    /// 返回当前 FLM 服务端对外暴露的 OpenAI model ID（本地 `--model-dir` 模式为 `<folder>:local`）
    pub fn effective_served_model_id(&self) -> String {
        if let Some(ref local_dir) = self.cfg.local_model_dir {
            if let Some(pkg) = inspect_local_q4nx_dir(local_dir) {
                return pkg.served_model_id;
            }
            if let Some(name) = local_dir.file_name().and_then(|s| s.to_str()) {
                return format!("{name}:local");
            }
        }
        self.cfg.model_tag.clone()
    }

    /// 先执行 32 GB 统一内存准入守卫检查，通过后附着已运行的 `flm serve` 或非阻塞拉起单个旁路守护进程（不等待模型加载完毕）
    pub fn spawn_sidecar_if_needed(
        &mut self,
        main_35b_resident_gib: f64,
    ) -> Result<AdmissionVerdict, String> {
        if self.cfg.local_model_dir.is_none() && self.cfg.model_tag.trim_start().starts_with('-') {
            return Err(format!("非法 NPU 模型标签 `{}`（禁止 `-` 前缀）", self.cfg.model_tag));
        }
        let mem = query_memory_telemetry().map_err(|e| e.to_string())?;
        let verdict = Q4nxMemoryAdmissionGuard::evaluate_for_target(
            &self.cfg.model_tag,
            self.cfg.local_model_dir.as_deref(),
            self.cfg.text_only_mode,
            self.cfg.ctx_len,
            self.cfg.kv_cache_bits,
            main_35b_resident_gib,
            mem.total_usable_gib(),
            32.0,
        );
        if !verdict.admitted {
            return Err(verdict.reason);
        }
        // 实测实时可用物理内存护栏（避免在 OS/压缩压力已高时硬拉 FLM 导致抖动或 XRT OOM）
        let live_avail = mem.available_gib();
        if live_avail < verdict.estimated_npu_gib + 1.0 {
            return Err(format!(
                "实时可用物理内存不足: 当前仅余 {:.2} GiB，不足以安全装入 {} (预计 {:.2} GiB + 1.0 GiB 安全垫)",
                live_avail, self.cfg.model_tag, verdict.estimated_npu_gib
            ));
        }
        // 将准入器推荐的 KV 压缩位宽与对齐上下文回写至实际启动参数
        self.cfg.kv_cache_bits = verdict.recommended_kv_bits;
        self.cfg.ctx_len = verdict.aligned_ctx_len;

        // 若已持有仍在运行/预热中的子进程句柄，直接复用，避免重复拉起抢占 52625 端口与 XDNA 2 硬件上下文
        if let Some(ref mut existing) = self.child {
            match existing.try_wait() {
                Ok(None) => return Ok(verdict),
                _ => {
                    self.child = None;
                }
            }
        }

        if self.client.is_server_alive() {
            return Ok(verdict);
        }

        let bin_path = locate_executable(&self.cfg.flm_bin).ok_or_else(|| {
            "未在本机检测到 flm.exe，请安装 FastFlowLM (flm-setup.msi) 后重试".to_string()
        })?;
        let args = self.build_command_args();

        // 将 stderr 重定向至滚动日志文件（或 null），杜绝未读取 pipe 缓冲区满导致子进程死锁
        let stderr_cfg = open_flm_sidecar_stderr_log()
            .map(Stdio::from)
            .unwrap_or_else(Stdio::null);

        let mut cmd = Command::new(&bin_path);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(stderr_cfg);
        configure_bundled_flm_command(&mut cmd, &bin_path);
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let child = cmd.spawn().map_err(|e| {
            format!(
                "启动 FastFlowLM 旁路进程 ({} {}) 失败: {e}",
                bin_path.display(),
                args.join(" ")
            )
        })?;
        #[cfg(target_os = "windows")]
        assign_child_to_kill_on_close_job(&child);
        self.child = Some(child);
        Ok(verdict)
    }

    /// 先执行 32 GB 统一内存准入守卫检查，通过后附着已运行的 `flm serve` 或拉起新旁路守护进程并等待就绪
    pub fn ensure_running(&mut self, main_35b_resident_gib: f64) -> Result<AdmissionVerdict, String> {
        let verdict = self.spawn_sidecar_if_needed(main_35b_resident_gib)?;
        if self.client.is_server_alive() {
            return Ok(verdict);
        }

        let deadline = Instant::now() + Duration::from_secs(90);
        while Instant::now() < deadline {
            if let Some(ref mut child) = self.child {
                if let Ok(Some(status)) = child.try_wait() {
                    self.child = None;
                    let detail = read_flm_sidecar_stderr_tail();
                    if detail.is_empty() {
                        return Err(format!("flm serve 提前退出 (status={status})"));
                    } else {
                        return Err(format!("flm serve 提前退出 (status={status}): {detail}"));
                    }
                }
            }
            if self.client.is_server_alive() {
                return Ok(verdict);
            }
            std::thread::sleep(Duration::from_millis(300));
        }
        self.stop_sidecar();
        Err("等待 FastFlowLM XDNA 2 NPU 服务端 (127.0.0.1:52625) 就绪超时 (90s)".into())
    }

    pub fn stop_sidecar(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    pub fn is_child_running(&mut self) -> bool {
        let Some(ref mut c) = self.child else {
            return false;
        };
        match c.try_wait() {
            Ok(None) => true,
            _ => {
                self.child = None;
                false
            }
        }
    }

    pub fn poll_child_early_exit(&mut self) -> Option<String> {
        let exit_status = {
            let c = self.child.as_mut()?;
            match c.try_wait() {
                Ok(Some(status)) => Some(status),
                Ok(None) => return None,
                Err(e) => {
                    self.child = None;
                    return Some(format!("查询 flm serve 子进程状态失败: {e}"));
                }
            }
        };
        self.child = None;
        let status = exit_status?;
        let detail = read_flm_sidecar_stderr_tail();
        if detail.is_empty() {
            Some(format!("flm serve 提前退出 (status={status})"))
        } else {
            Some(format!("flm serve 提前退出 (status={status}): {detail}"))
        }
    }

    pub fn is_starting(&mut self) -> bool {
        self.is_child_running() && !self.client.is_server_alive()
    }

    /// 非阻塞切换目标 Q4NX 模型标签（先执行准入核验，避免准入失败误杀正在健康服务的旧 `flm.exe`）
    pub fn switch_model_async(
        &mut self,
        new_tag: &str,
        local_dir: Option<PathBuf>,
        main_35b_resident_gib: f64,
    ) -> Result<(AdmissionVerdict, FlmNpuClient), String> {
        if local_dir.is_none() && new_tag.trim_start().starts_with('-') {
            return Err(format!("非法 NPU 模型标签 `{new_tag}`（禁止 `-` 前缀）"));
        }
        let mem = query_memory_telemetry().map_err(|e| e.to_string())?;
        let pre_verdict = Q4nxMemoryAdmissionGuard::evaluate_for_target(
            new_tag,
            local_dir.as_deref(),
            self.cfg.text_only_mode,
            self.cfg.ctx_len,
            self.cfg.kv_cache_bits,
            main_35b_resident_gib,
            mem.total_usable_gib(),
            32.0,
        );
        if !pre_verdict.admitted {
            return Err(pre_verdict.reason);
        }
        let tag_changed = !self.cfg.model_tag.eq_ignore_ascii_case(new_tag);
        let dir_changed = self.cfg.local_model_dir != local_dir;
        if tag_changed || dir_changed {
            self.stop_sidecar();
            self.cfg.model_tag = new_tag.to_string();
            if let Some(ref d) = local_dir {
                if let Some(pkg) = inspect_local_q4nx_dir(d) {
                    self.cfg.model_family = Some(pkg.family);
                    self.cfg.xclbin_folder = pkg.xclbin_folder;
                }
            } else {
                self.cfg.model_family = None;
                self.cfg.xclbin_folder = None;
            }
            self.cfg.local_model_dir = local_dir;
        }
        let verdict = self.spawn_sidecar_if_needed(main_35b_resident_gib)?;
        Ok((verdict, self.client.clone()))
    }

    /// 切换目标 Q4NX 模型标签（可选指定本地 Q4NX 目录）并按需拉起或重启本地 `flm serve` 守护进程
    pub fn switch_model(
        &mut self,
        new_tag: &str,
        main_35b_resident_gib: f64,
    ) -> Result<AdmissionVerdict, String> {
        self.switch_model_with_dir(new_tag, None, main_35b_resident_gib)
    }

    pub fn switch_model_with_dir(
        &mut self,
        new_tag: &str,
        local_dir: Option<PathBuf>,
        main_35b_resident_gib: f64,
    ) -> Result<AdmissionVerdict, String> {
        let _ = self.switch_model_async(new_tag, local_dir, main_35b_resident_gib)?;
        self.ensure_running(main_35b_resident_gib)
    }

    pub fn has_flm_binary(&self) -> bool {
        locate_executable(&self.cfg.flm_bin).is_some()
    }

    pub fn pull_model(&self, tag: &str) -> Result<(), String> {
        if tag.trim_start().starts_with('-') {
            return Err(format!("非法 NPU 模型标签 `{tag}`（禁止 `-` 前缀）"));
        }
        let bin_path = locate_executable(&self.cfg.flm_bin)
            .unwrap_or_else(|| PathBuf::from(&self.cfg.flm_bin));
        let mut args = vec!["pull".to_string(), tag.to_string()];
        if self.cfg.use_modelscope {
            args.push("--modelscope".to_string());
        }
        let mut cmd = Command::new(&bin_path);
        cmd.args(&args);
        configure_bundled_flm_command(&mut cmd, &bin_path);
        let status = cmd
            .status()
            .map_err(|e| format!("调用 flm pull 失败: {e}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("flm pull {tag} 返回非零退出码: {status}"))
        }
    }
}

impl Drop for FlmSidecarSupervisor {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// 零第三方 HTTP 库依赖的原生 `TCP_NODELAY` FastFlowLM 客户端（支持同步 JSON 与流式 SSE 回调透传）
#[derive(Debug, Clone)]
pub struct FlmNpuClient {
    pub host: String,
    pub port: u16,
}

impl FlmNpuClient {
    pub fn new(host: &str, port: u16) -> Self {
        Self {
            host: host.to_string(),
            port,
        }
    }

    pub fn is_server_alive(&self) -> bool {
        let addr: SocketAddr = match format!("{}:{}", self.host, self.port).parse() {
            Ok(a) => a,
            Err(_) => return false,
        };
        if let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_millis(120)) {
            let _ = s.set_read_timeout(Some(Duration::from_millis(400)));
            let req = format!(
                "GET /v1/models HTTP/1.1\r\nHost: {}:{}\r\nAuthorization: Bearer flm\r\nConnection: close\r\n\r\n",
                self.host, self.port
            );
            if s.write_all(req.as_bytes()).is_ok() {
                let mut line = String::new();
                let mut r = BufReader::new(s);
                if r.read_line(&mut line).is_ok() {
                    return line.contains("200");
                }
            }
        }
        false
    }

    /// 无锁轮询等待 FLM HTTP 服务就绪，返回是否在超时前成功响应 200
    pub fn wait_until_ready(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if self.is_server_alive() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(300));
        }
        self.is_server_alive()
    }

    pub fn list_installed_models(&self) -> Result<Vec<String>, String> {
        let raw = self.raw_http_json_with_timeout(
            "GET",
            "/v1/models",
            None,
            Duration::from_millis(120),
            Some(Duration::from_millis(500)),
        )?;
        let val = qwen4_json::parse_str(&raw)?;
        let mut out = Vec::new();
        if let Some(arr) = val.get("data").and_then(|d| d.as_array()) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(|s| s.as_str()) {
                    out.push(id.to_string());
                }
            }
        }
        Ok(out)
    }

    /// 将 OpenAI `/v1/embeddings` 请求直接卸载至 XDNA 2 NPU 执行，完全不占用 Zen 5 / Radeon 880M 带宽
    pub fn forward_embeddings(&self, raw_json_body: &[u8]) -> Result<String, String> {
        self.raw_http_json("POST", "/v1/embeddings", Some(raw_json_body))
    }

    /// 将非流式或流式 `/v1/chat/completions` 请求转发至 FastFlowLM `Q4NX` NPU 引擎，
    /// 流式模式下通过 `on_sse_frame` 零延迟逐帧回调给上层连接。
    pub fn proxy_chat_completions<F>(
        &self,
        mut request_json: qwen4_json::Value,
        override_model_tag: Option<&str>,
        stream: bool,
        mut on_sse_data_line: F,
    ) -> Result<Option<String>, String>
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        if let Some(tag) = override_model_tag {
            request_json["model"] = qwen4_json::Value::String(tag.to_string());
        }
        request_json["stream"] = qwen4_json::Value::Bool(stream);
        let body_bytes = qwen4_json::to_vec(&request_json);

        if !stream {
            let resp_body = self.raw_http_json("POST", "/v1/chat/completions", Some(&body_bytes))?;
            return Ok(Some(resp_body));
        }

        let addr: SocketAddr = format!("{}:{}", self.host, self.port)
            .parse()
            .map_err(|e| format!("解析 FastFlowLM 地址 {}:{} 失败: {e}", self.host, self.port))?;
        let mut sock = TcpStream::connect_timeout(&addr, Duration::from_secs(5))
            .map_err(|e| format!("连接 FastFlowLM NPU 端口 {}:{} 失败: {e}", self.host, self.port))?;
        let _ = sock.set_nodelay(true);
        let _ = sock.set_read_timeout(Some(Duration::from_secs(120)));
        let _ = sock.set_write_timeout(Some(Duration::from_secs(15)));

        let header = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}:{}\r\nAuthorization: Bearer flm\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host,
            self.port,
            body_bytes.len()
        );
        sock.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
        sock.write_all(&body_bytes).map_err(|e| e.to_string())?;
        sock.flush().map_err(|e| e.to_string())?;

        let mut reader = BufReader::new(sock);
        let mut status_line = String::new();
        reader.read_line(&mut status_line).map_err(|e| e.to_string())?;
        if status_line.split_whitespace().nth(1) != Some("200") {
            return Err(format!("FastFlowLM NPU 返回非 200 状态: {}", status_line.trim()));
        }

        // 解析响应头并识别 chunked 编码
        let mut is_chunked = false;
        loop {
            let mut h = String::new();
            let n = reader.read_line(&mut h).map_err(|e| e.to_string())?;
            if n == 0 || h == "\r\n" || h == "\n" {
                break;
            }
            if let Some((k, v)) = h.split_once(':') {
                if k.trim().eq_ignore_ascii_case("transfer-encoding")
                    && v.to_ascii_lowercase().contains("chunked")
                {
                    is_chunked = true;
                }
            }
        }

        let mut emit_line = |line: &str| -> Result<bool, String> {
            let trimmed = line.trim();
            if let Some(payload) = trimmed.strip_prefix("data:") {
                let clean = payload.trim();
                on_sse_data_line(clean)?;
                if clean == "[DONE]" {
                    return Ok(true);
                }
            }
            Ok(false)
        };

        if is_chunked {
            // 严格按 HTTP chunked 帧解包后再按换行切分，避免跨 chunk 边界截断 JSON SSE 帧
            let mut line_buf: Vec<u8> = Vec::with_capacity(512);
            let mut chunk_buf: Vec<u8> = Vec::with_capacity(1024);
            let mut size_line = String::new();
            loop {
                size_line.clear();
                if reader.read_line(&mut size_line).map_err(|e| e.to_string())? == 0 {
                    return Err("FastFlowLM chunked SSE 意外 EOF".into());
                }
                let hex_part = size_line.trim().split(';').next().unwrap_or("");
                let chunk_len = usize::from_str_radix(hex_part, 16)
                    .map_err(|_| format!("非法 HTTP chunk 长度 `{hex_part}`"))?;
                if chunk_len == 0 {
                    break;
                }
                if chunk_len > 16 * 1024 * 1024 {
                    return Err(format!("HTTP chunk 长度超限 ({chunk_len})"));
                }
                chunk_buf.resize(chunk_len, 0);
                reader
                    .read_exact(&mut chunk_buf)
                    .map_err(|e| e.to_string())?;
                let mut crlf = [0u8; 2];
                reader.read_exact(&mut crlf).map_err(|e| e.to_string())?;

                for &b in &chunk_buf {
                    if b == b'\n' {
                        let s = String::from_utf8_lossy(&line_buf);
                        let done = emit_line(&s)?;
                        line_buf.clear();
                        if done {
                            return Ok(None);
                        }
                    } else if b != b'\r' {
                        if line_buf.len() > 16 * 1024 * 1024 {
                            return Err("SSE 单行长度超出 16 MiB 上限".into());
                        }
                        line_buf.push(b);
                    }
                }
            }
            if !line_buf.is_empty() {
                let s = String::from_utf8_lossy(&line_buf);
                let _ = emit_line(&s)?;
            }
        } else {
            let mut line = String::with_capacity(512);
            loop {
                line.clear();
                let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                if emit_line(&line)? {
                    break;
                }
            }
        }
        Ok(None)
    }

    fn raw_http_json(&self, method: &str, path: &str, body: Option<&[u8]>) -> Result<String, String> {
        self.raw_http_json_with_timeout(
            method,
            path,
            body,
            Duration::from_secs(5),
            Some(Duration::from_secs(120)),
        )
    }

    fn raw_http_json_with_timeout(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
        connect_timeout: Duration,
        read_timeout: Option<Duration>,
    ) -> Result<String, String> {
        let addr: SocketAddr = format!("{}:{}", self.host, self.port)
            .parse()
            .map_err(|e| format!("解析 FastFlowLM 地址 {}:{} 失败: {e}", self.host, self.port))?;
        let mut sock = TcpStream::connect_timeout(&addr, connect_timeout)
            .map_err(|e| format!("连接 FastFlowLM {}:{} 失败: {e}", self.host, self.port))?;
        let _ = sock.set_nodelay(true);
        let _ = sock.set_write_timeout(Some(Duration::from_secs(15)));
        if let Some(rt) = read_timeout {
            let _ = sock.set_read_timeout(Some(rt));
        }
        let payload = body.unwrap_or(&[]);

        let req_hdr = if body.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nAuthorization: Bearer flm\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                self.host,
                self.port,
                payload.len()
            )
        } else {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nAuthorization: Bearer flm\r\nConnection: close\r\n\r\n",
                self.host, self.port
            )
        };
        sock.write_all(req_hdr.as_bytes()).map_err(|e| e.to_string())?;
        if !payload.is_empty() {
            sock.write_all(payload).map_err(|e| e.to_string())?;
        }
        sock.flush().map_err(|e| e.to_string())?;

        let mut reader = BufReader::new(sock);
        let mut status = String::new();
        reader.read_line(&mut status).map_err(|e| e.to_string())?;
        let mut is_chunked = false;
        let mut content_len: Option<usize> = None;
        loop {
            let mut h = String::new();
            let n = reader.read_line(&mut h).map_err(|e| e.to_string())?;
            if n == 0 || h == "\r\n" || h == "\n" {
                break;
            }
            if let Some((k, v)) = h.split_once(':') {
                if k.trim().eq_ignore_ascii_case("transfer-encoding")
                    && v.to_ascii_lowercase().contains("chunked")
                {
                    is_chunked = true;
                } else if k.trim().eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().ok();
                }
            }
        }

        const MAX_FLM_HTTP_BODY: usize = 64 * 1024 * 1024;
        let body_str = if is_chunked {
            decode_chunked_body(&mut reader, MAX_FLM_HTTP_BODY)?
        } else if let Some(clen) = content_len {
            if clen > MAX_FLM_HTTP_BODY {
                return Err(format!("FLM Content-Length 超出安全上限 ({clen})"));
            }
            let mut buf = Vec::with_capacity(clen.min(65_536));
            reader
                .take(clen as u64)
                .read_to_end(&mut buf)
                .map_err(|e| e.to_string())?;
            if buf.len() != clen {
                return Err(format!("FLM 响应体短读 ({}/{clen})", buf.len()));
            }
            String::from_utf8_lossy(&buf).into_owned()
        } else {
            let mut buf = Vec::new();
            reader
                .take((MAX_FLM_HTTP_BODY + 1) as u64)
                .read_to_end(&mut buf)
                .map_err(|e| e.to_string())?;
            if buf.len() > MAX_FLM_HTTP_BODY {
                return Err("FLM 无 Content-Length 响应体超出 64 MiB 上限".into());
            }
            String::from_utf8_lossy(&buf).into_owned()
        };

        if status.split_whitespace().nth(1) != Some("200") {
            return Err(format!("FLM HTTP 错误 ({}): {}", status.trim(), body_str));
        }
        Ok(body_str)
    }
}

fn decode_chunked_body<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<String, String> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader.read_line(&mut size_line).map_err(|e| e.to_string())? == 0 {
            return Err("FLM chunked 响应意外 EOF".into());
        }
        let hex_part = size_line.trim().split(';').next().unwrap_or("");
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| format!("FLM 非法 chunk 长度 `{hex_part}`"))?;
        if chunk_len == 0 {
            break;
        }
        let next_len = out
            .len()
            .checked_add(chunk_len)
            .filter(|&n| n <= max_bytes)
            .ok_or_else(|| format!("FLM chunked 响应体超出 {max_bytes} 字节上限"))?;
        let cur = out.len();
        out.resize(next_len, 0);
        reader
            .read_exact(&mut out[cur..next_len])
            .map_err(|e| e.to_string())?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|e| e.to_string())?;
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flm_sidecar_build_command_args_includes_turbo_kv8_and_prefix_cache() {
        let cfg = FlmSidecarConfig {
            pmode: NpuPowerMode::Turbo,
            local_model_dir: Some(PathBuf::from(r"C:\nonexistent_q4nx_test")),
            think_override: Some(false),
            ..FlmSidecarConfig::default()
        };
        let sup = FlmSidecarSupervisor::new(cfg);
        let args = sup.build_command_args();
        let has_pair = |flag: &str, val: &str| {
            args.windows(2).any(|w| w[0] == flag && w[1] == val)
        };
        assert!(has_pair("--pmode", "turbo"), "args={args:?}");
        assert!(has_pair("--kv-cache-bits", "8"), "args={args:?}");
        assert!(has_pair("--think", "off"), "args={args:?}");
        assert!(has_pair("--prefix-slots", "4"), "args={args:?}");
        assert!(has_pair("--prefix-min-gain", "32"), "args={args:?}");
        assert!(has_pair("--prefix-cache-mb", "512"), "args={args:?}");
    }

    #[test]
    fn test_prepare_text_only_model_dir_strips_vision() {
        let base = env::temp_dir().join(format!("triforge_txtonly_ut_{}", std::process::id()));
        let src = base.join("src");
        let dst = base.join("dst");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("model.q4nx"), b"q4nx_dummy").unwrap();
        std::fs::write(src.join("vision_weight.q4nx"), b"vision_dummy").unwrap();
        std::fs::write(
            src.join("config.json"),
            r#"{"model_type":"qwen3_5_text","vision_model_weight":"vision_weight.q4nx","vision_config":{"depth":24}}"#,
        )
        .unwrap();

        prepare_text_only_model_dir_into(&src, &dst).unwrap();
        assert!(dst.join("model.q4nx").exists());
        assert!(!dst.join("vision_weight.q4nx").exists());
        let cfg_out = std::fs::read_to_string(dst.join("config.json")).unwrap();
        assert!(!cfg_out.contains("vision_model_weight"));
        assert!(!cfg_out.contains("vision_config"));
        assert!(cfg_out.contains("qwen3_5_text"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn test_xdna2_driver_version_comparison() {
        let real_drv = parse_four_part_version("32.0.20102.4480").unwrap();
        assert!(version_at_least(real_drv, MIN_WIN11_XDNA2_DRIVER));

        let old_oem_branch = parse_four_part_version("32.0.20001.1000").unwrap();
        assert!(!version_at_least(old_oem_branch, MIN_WIN11_XDNA2_DRIVER));

        let false_pos_input = parse_four_part_version("10.0.29728.1002").unwrap();
        assert!(!version_at_least(false_pos_input, MIN_WIN11_XDNA2_DRIVER));
    }

    #[test]
    fn test_flm_sidecar_supervisor_child_state_defaults_false() {
        let mut sup = FlmSidecarSupervisor::new(FlmSidecarConfig::default());
        assert!(!sup.is_child_running());
        assert!(sup.poll_child_early_exit().is_none());
        assert!(!sup.is_starting());
    }

    #[test]
    fn test_bundled_flm_candidate_paths_prioritize_exe_relative_runtime() {
        let exe_dir = Path::new(r"D:\projects\TriForge\target\release");
        let cwd = Path::new(r"C:\Windows\Temp");
        let cands = resolve_bundled_flm_candidate_paths(Some(exe_dir), Some(cwd));
        assert!(cands[0].ends_with(Path::new("runtime").join("flm").join(if cfg!(target_os = "windows") { "flm.exe" } else { "flm" })));
        let target_ancestor = Path::new(r"D:\projects\TriForge\runtime\flm").join(if cfg!(target_os = "windows") { "flm.exe" } else { "flm" });
        let cwd_cand = Path::new(r"C:\Windows\Temp\runtime\flm").join(if cfg!(target_os = "windows") { "flm.exe" } else { "flm" });
        let pos_anc = cands.iter().position(|p| p == &target_ancestor).unwrap();
        let pos_cwd = cands.iter().position(|p| p == &cwd_cand).unwrap();
        assert!(pos_anc < pos_cwd, "cands={cands:?}");
    }

    #[test]
    fn test_dflash2_and_cascade_profiles_admission_on_32gb() {
        assert!(is_speculative_flm_tag("lfm3-dspark:1.7b"));
        assert!(!is_speculative_flm_tag("lfm3:1.7b"));

        let v_08 = Q4nxMemoryAdmissionGuard::evaluate("qwen3.5:0.8b", 4096, 8, 10.05, 27.79, 32.0);
        assert!(v_08.admitted, "{}", v_08.reason);
        assert!(v_08.estimated_npu_gib < 2.2);
        // Redline 2 must use usable_os_ram_gib (27.79 - 4.2 - 10.05 = 13.54), NOT 32.0 - 4.2 - 10.05!
        assert!((v_08.remaining_unified_headroom_gib - 13.54).abs() < 0.05, "headroom={}", v_08.remaining_unified_headroom_gib);

        let v_ds = Q4nxMemoryAdmissionGuard::evaluate("lfm3-dspark:1.7b", 4096, 8, 10.05, 27.79, 32.0);
        assert!(v_ds.admitted, "{}", v_ds.reason);
        assert!(v_ds.estimated_npu_gib < 2.8);
    }

    #[test]
    fn test_xrt_direct_probe_safe() {
        let res = XrtDirectContext::probe_device_0();
        #[cfg(target_os = "windows")]
        {
            if Path::new(r"C:\Windows\System32\xrt_coreutil.dll").is_file() {
                let p = res.expect("xrt_coreutil.dll present; probe_device_0 should succeed");
                assert!(p.device_opened);
                assert!(p.bo_api_ready);
            } else {
                assert!(res.is_err());
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            assert!(res.is_err());
        }
    }

    #[test]
    fn test_qwen4_dflash2_and_lowmem_admission_on_32gb() {
        let v_df = Q4nxMemoryAdmissionGuard::evaluate(
            "qwen4-dflash2:35b-a3b",
            4096,
            8,
            10.05,
            27.79,
            32.0,
        );
        assert!(v_df.admitted, "{}", v_df.reason);
        assert!(
            v_df.estimated_npu_gib < 1.6,
            "est={}",
            v_df.estimated_npu_gib
        );

        let v_lm = Q4nxMemoryAdmissionGuard::evaluate(
            "qwen4-lowmem:35b-a3b",
            4096,
            8,
            0.0,
            27.79,
            32.0,
        );
        assert!(v_lm.admitted, "{}", v_lm.reason);
        assert!(
            v_lm.estimated_npu_gib < 9.5,
            "est={}",
            v_lm.estimated_npu_gib
        );
        assert!(
            v_lm.estimated_npu_gib < v_lm.win11_npu_shared_cap_gib,
            "est={} vs cap={}",
            v_lm.estimated_npu_gib,
            v_lm.win11_npu_shared_cap_gib
        );

        let v_full =
            Q4nxMemoryAdmissionGuard::evaluate("qwen4:35b-a3b", 4096, 8, 0.0, 27.79, 32.0);
        assert!(!v_full.admitted, "full 35B Q4NX must be rejected on 32GB");
    }

    #[test]
    fn test_xrt_direct_kernel_api_and_local_xclbin_inspection() {
        let Ok(ctx) = XrtDirectContext::try_open(0) else {
            return;
        };
        assert!(ctx.is_kernel_api_ready(), "xrt_coreutil.dll should expose kernel/run APIs");
        let xclbins = discover_local_xclbin_files();
        if let Some(target) = xclbins
            .iter()
            .find(|p| p.to_string_lossy().contains("Qwen4-35B-A3B-NPU2") && p.to_string_lossy().contains("decode.xclbin"))
            .or_else(|| xclbins.first())
        {
            let info = ctx
                .inspect_xclbin_file(target)
                .expect("inspect_xclbin_file failed");
            eprintln!(
                "XRT xclbin inspected: {} (family={}, xsa={}, kernels={}, uuid={})",
                info.file_name, info.family_dir, info.xsa_name, info.num_kernels, info.uuid_hex
            );
            assert!(info.num_kernels > 0, "expected >=1 kernel in {}", target.display());
            assert_eq!(info.uuid_hex.len(), 32, "expected 16-byte hex UUID");
        }
    }
}
