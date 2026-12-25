//! AMD ROCm HIP 裸金属驱动直调层（动态加载 Windows `amdhip64_7.dll` / `amdhip64.dll`，零编译期 SDK 强耦合）。
//!
//! 针对 **AMD Ryzen AI 9 H 365 + Radeon 880M (`gfx1150`)** 的三项硬件级直通优化：
//! 1. **APU 统一内存零拷贝映射 (`hipHostMallocMapped | hipHostMallocCoherent`)**：
//!    Zen 5 CPU 与 Radeon 880M 共享同一物理 LPDDR5x 内存控制器。通过 `hipHostRegister` / `hipHostMalloc`，
//!    GPU Wave32 线程束通过 `hipHostGetDevicePointer` 直接读取主机内存中的权重与激活，**零 `hipMemcpy` PCIe 搬运开销**。
//! 2. **双轨 `.hsaco` 加载 + `hiprtc` 在线即时编译 (`--gpu-architecture=gfx1150`)**：
//!    优先加载预编译的 `gfx1150_qwen4.hsaco` 机器码；若不存在则自动调用 `hiprtc64_*.dll` 在线编译 `gfx1150_qwen4.hip`。
//! 3. **非阻塞异步流 (`hipStreamNonBlocking`)**：允许 GPU 执行 Dense / GDN 投影的同时，Zen 5 P-Core 并行执行路由器或 NVMe IOCP 预取。

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::ptr;

pub type HipError = c_int;
pub type HipStream = *mut c_void;
pub type HipModule = *mut c_void;
pub type HipFunction = *mut c_void;

pub const HIP_SUCCESS: HipError = 0;
pub const HIP_HOST_MALLOC_MAPPED: c_uint = 0x02;
pub const HIP_HOST_MALLOC_COHERENT: c_uint = 0x04;
pub const HIP_HOST_MALLOC_NONCOHERENT: c_uint = 0x2000_0000;
pub const HIP_HOST_REGISTER_MAPPED: c_uint = 0x02;
pub const HIP_STREAM_NON_BLOCKING: c_uint = 0x01;
const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;

#[derive(Debug, Clone)]
pub struct RocmDeviceIdentity {
    pub device_index: i32,
    pub name: String,
    pub gcn_arch_name: String,
    pub total_global_mem_bytes: usize,
    pub compute_units: i32,
    pub warp_size: i32,
    pub dll_loaded: String,
}

#[repr(C)]
struct HipDevicePropMinimal {
    name: [u8; 256],
    // ROCm 6/7/10 ABI layout varies after name; we also query explicit attributes via hipDeviceGetAttribute
    _opaque_tail: [u8; 2048],
}

// hipDeviceAttribute_t constants verified against ROCm 7.2 hip_runtime_api.h
const HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 63;
const HIP_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 87;

type FnHipInit = unsafe extern "C" fn(flags: c_uint) -> HipError;
type FnHipGetDeviceCount = unsafe extern "C" fn(count: *mut c_int) -> HipError;
type FnHipSetDevice = unsafe extern "C" fn(device_id: c_int) -> HipError;
type FnHipDeviceGetName = unsafe extern "C" fn(name: *mut c_char, len: c_int, device: c_int) -> HipError;
type FnHipDeviceTotalMem = unsafe extern "C" fn(bytes: *mut usize, device: c_int) -> HipError;
type FnHipDeviceGetAttribute = unsafe extern "C" fn(pi: *mut c_int, attr: c_int, device: c_int) -> HipError;
type FnHipGetDeviceProperties = unsafe extern "C" fn(prop: *mut HipDevicePropMinimal, device: c_int) -> HipError;
type FnHipHostMalloc = unsafe extern "C" fn(ptr: *mut *mut c_void, size: usize, flags: c_uint) -> HipError;
type FnHipHostFree = unsafe extern "C" fn(ptr: *mut c_void) -> HipError;
type FnHipMalloc = unsafe extern "C" fn(ptr: *mut *mut c_void, size: usize) -> HipError;
type FnHipFree = unsafe extern "C" fn(ptr: *mut c_void) -> HipError;
type FnHipMemcpy =
    unsafe extern "C" fn(dst: *mut c_void, src: *const c_void, size: usize, kind: c_int) -> HipError;
type FnHipMemcpyAsync = unsafe extern "C" fn(
    dst: *mut c_void,
    src: *const c_void,
    size: usize,
    kind: c_int,
    stream: HipStream,
) -> HipError;
type FnHipHostRegister = unsafe extern "C" fn(host_ptr: *mut c_void, size: usize, flags: c_uint) -> HipError;
type FnHipHostUnregister = unsafe extern "C" fn(host_ptr: *mut c_void) -> HipError;
type FnHipHostGetDevicePointer =
    unsafe extern "C" fn(dev_ptr: *mut *mut c_void, host_ptr: *mut c_void, flags: c_uint) -> HipError;
type FnHipStreamCreateWithFlags = unsafe extern "C" fn(stream: *mut HipStream, flags: c_uint) -> HipError;
type FnHipStreamSynchronize = unsafe extern "C" fn(stream: HipStream) -> HipError;
type FnHipStreamQuery = unsafe extern "C" fn(stream: HipStream) -> HipError;
type FnHipStreamDestroy = unsafe extern "C" fn(stream: HipStream) -> HipError;
type FnHipModuleLoad = unsafe extern "C" fn(module: *mut HipModule, fname: *const c_char) -> HipError;
type FnHipModuleLoadData = unsafe extern "C" fn(module: *mut HipModule, image: *const c_void) -> HipError;
type FnHipModuleUnload = unsafe extern "C" fn(module: HipModule) -> HipError;
type FnHipModuleGetFunction =
    unsafe extern "C" fn(func: *mut HipFunction, module: HipModule, kname: *const c_char) -> HipError;
type FnHipModuleLaunchKernel = unsafe extern "C" fn(
    f: HipFunction,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    stream: HipStream,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> HipError;

pub struct RocmDriverContext {
    pub identity: RocmDeviceIdentity,
    #[cfg(target_os = "windows")]
    dll_handle: qwen4_hal_win32::HMODULE,
    stream: HipStream,
    module: HipModule,
    pub fn_nf4_gemv: Option<HipFunction>,
    pub fn_nf4_batched_gemm: Option<HipFunction>,
    pub fn_gdn_step: Option<HipFunction>,
    pub fn_nf4_wmma_prefill: Option<HipFunction>,
    pub fn_q4_dense_wmma_prefill: Option<HipFunction>,
    hip_host_malloc: FnHipHostMalloc,
    hip_host_free: FnHipHostFree,
    hip_malloc: FnHipMalloc,
    hip_free: FnHipFree,
    hip_memcpy: FnHipMemcpy,
    hip_memcpy_async: Option<FnHipMemcpyAsync>,
    hip_host_register: FnHipHostRegister,
    hip_host_unregister: FnHipHostUnregister,
    hip_host_get_device_ptr: FnHipHostGetDevicePointer,
    hip_stream_sync: FnHipStreamSynchronize,
    hip_stream_query: Option<FnHipStreamQuery>,
    hip_stream_destroy: FnHipStreamDestroy,
    hip_module_load: FnHipModuleLoad,
    hip_module_load_data: FnHipModuleLoadData,
    hip_module_unload: Option<FnHipModuleUnload>,
    hip_module_get_function: FnHipModuleGetFunction,
    hip_launch_kernel: FnHipModuleLaunchKernel,
}

unsafe impl Send for RocmDriverContext {}
unsafe impl Sync for RocmDriverContext {}

impl RocmDriverContext {
    /// 动态探测项目中内置的 `runtime/rocm/amdhip64_*.dll` 或系统 AMD HIP 驱动 DLL 并初始化 Radeon 880M (`gfx1150`)
    #[cfg(target_os = "windows")]
    pub fn try_initialize(device_index: i32) -> Result<Self, String> {
        use qwen4_hal_win32::{to_wide_null, GetProcAddress, LoadLibraryW, HMODULE};
        use std::path::PathBuf;

        const DLL_NAMES: &[&str] = &[
            "amdhip64_7.dll",
            "amdhip64_10.dll",
            "amdhip64_6.dll",
            "amdhip64.dll",
        ];

        // 搜索优先级：1) TRIFORGE_HIP_DLL 显式指定；2) System32 最新驱动 DLL；3) 内置 runtime/rocm 便携回退
        let mut loaded_mod: HMODULE = ptr::null_mut();
        let mut dll_name = String::new();
        if let Ok(explicit) = std::env::var("TRIFORGE_HIP_DLL") {
            let p = PathBuf::from(explicit.trim());
            if p.is_file() {
                let wide = to_wide_null(&p);
                let h = unsafe { LoadLibraryW(wide.as_ptr()) };
                if !h.is_null() {
                    loaded_mod = h;
                    dll_name = p.to_string_lossy().into_owned();
                }
            }
        }
        if loaded_mod.is_null() {
            let sys_dir = std::env::var("SystemRoot")
                .map(|r| PathBuf::from(r).join("System32"))
                .unwrap_or_else(|_| PathBuf::from(r"C:\Windows\System32"));
            for dll in DLL_NAMES {
                let sys_cand = sys_dir.join(dll);
                if sys_cand.is_file() {
                    let wide = to_wide_null(&sys_cand);
                    let h = unsafe { LoadLibraryW(wide.as_ptr()) };
                    if !h.is_null() {
                        loaded_mod = h;
                        dll_name = sys_cand.to_string_lossy().into_owned();
                        break;
                    }
                }
            }
        }
        if loaded_mod.is_null() {
            let mut candidate_paths: Vec<PathBuf> = Vec::new();
            if let Ok(exe) = std::env::current_exe() {
                if let Some(exe_dir) = exe.parent() {
                    for dll in DLL_NAMES {
                        candidate_paths.push(exe_dir.join("runtime").join("rocm").join(dll));
                        candidate_paths.push(exe_dir.join(dll));
                    }
                    for anc in exe_dir.ancestors().skip(1).take(4) {
                        for dll in DLL_NAMES {
                            candidate_paths.push(anc.join("runtime").join("rocm").join(dll));
                        }
                    }
                }
            }
            if let Ok(cwd) = std::env::current_dir() {
                for dll in DLL_NAMES {
                    candidate_paths.push(cwd.join("runtime").join("rocm").join(dll));
                }
            }
            for cand in candidate_paths {
                if !cand.is_file() {
                    continue;
                }
                let wide = to_wide_null(&cand);
                let h = unsafe { LoadLibraryW(wide.as_ptr()) };
                if !h.is_null() {
                    loaded_mod = h;
                    dll_name = cand.to_string_lossy().into_owned();
                    break;
                }
            }
        }
        if loaded_mod.is_null() {
            for cand in DLL_NAMES {
                let wide = to_wide_null(Path::new(cand));
                let h = unsafe { LoadLibraryW(wide.as_ptr()) };
                if !h.is_null() {
                    loaded_mod = h;
                    dll_name = (*cand).to_string();
                    break;
                }
            }
        }
        if loaded_mod.is_null() {
            return Err("未找到 amdhip64*.dll；请执行 .\\scripts\\bundle_win11_runtime.ps1 整合运行时或安装 AMD Adrenalin 驱动。".into());
        }

        unsafe fn sym<T: Copy>(h: HMODULE, symbol_nul: &[u8]) -> Result<T, String> {
            let raw = GetProcAddress(h, symbol_nul.as_ptr());
            if raw.is_null() {
                let s = String::from_utf8_lossy(&symbol_nul[..symbol_nul.len() - 1]);
                return Err(format!("HIP 驱动缺少符号: {s}"));
            }
            Ok(std::mem::transmute_copy(&raw))
        }

        unsafe {
            let hip_init: FnHipInit = sym(loaded_mod, b"hipInit\0")?;
            let hip_count: FnHipGetDeviceCount = sym(loaded_mod, b"hipGetDeviceCount\0")?;
            let hip_set_dev: FnHipSetDevice = sym(loaded_mod, b"hipSetDevice\0")?;
            let hip_dev_name: FnHipDeviceGetName = sym(loaded_mod, b"hipDeviceGetName\0")?;
            let hip_total_mem: FnHipDeviceTotalMem = sym(loaded_mod, b"hipDeviceTotalMem\0")?;
            let hip_get_attr: FnHipDeviceGetAttribute = sym(loaded_mod, b"hipDeviceGetAttribute\0")?;
            let _hip_props: Option<FnHipGetDeviceProperties> =
                sym(loaded_mod, b"hipGetDevicePropertiesR0600\0")
                    .or_else(|_| sym(loaded_mod, b"hipGetDeviceProperties\0"))
                    .ok();

            let hip_host_malloc: FnHipHostMalloc = sym(loaded_mod, b"hipHostMalloc\0")?;
            let hip_host_free: FnHipHostFree = sym(loaded_mod, b"hipHostFree\0")?;
            let hip_malloc: FnHipMalloc = sym(loaded_mod, b"hipMalloc\0")?;
            let hip_free: FnHipFree = sym(loaded_mod, b"hipFree\0")?;
            let hip_memcpy: FnHipMemcpy = sym(loaded_mod, b"hipMemcpy\0")?;
            let hip_memcpy_async: Option<FnHipMemcpyAsync> =
                sym(loaded_mod, b"hipMemcpyAsync\0").ok();
            let hip_host_register: FnHipHostRegister = sym(loaded_mod, b"hipHostRegister\0")?;
            let hip_host_unregister: FnHipHostUnregister = sym(loaded_mod, b"hipHostUnregister\0")?;
            let hip_host_get_device_ptr: FnHipHostGetDevicePointer = sym(loaded_mod, b"hipHostGetDevicePointer\0")?;
            let hip_stream_create: FnHipStreamCreateWithFlags = sym(loaded_mod, b"hipStreamCreateWithFlags\0")?;
            let hip_stream_sync: FnHipStreamSynchronize = sym(loaded_mod, b"hipStreamSynchronize\0")?;
            let hip_stream_query: Option<FnHipStreamQuery> =
                sym(loaded_mod, b"hipStreamQuery\0").ok();
            let hip_stream_destroy: FnHipStreamDestroy = sym(loaded_mod, b"hipStreamDestroy\0")?;
            let hip_module_load: FnHipModuleLoad = sym(loaded_mod, b"hipModuleLoad\0")?;
            let hip_module_load_data: FnHipModuleLoadData = sym(loaded_mod, b"hipModuleLoadData\0")?;
            let hip_module_unload: Option<FnHipModuleUnload> =
                sym(loaded_mod, b"hipModuleUnload\0").ok();
            let hip_module_get_function: FnHipModuleGetFunction = sym(loaded_mod, b"hipModuleGetFunction\0")?;
            let hip_launch_kernel: FnHipModuleLaunchKernel = sym(loaded_mod, b"hipModuleLaunchKernel\0")?;

            let rc = hip_init(0);
            if rc != HIP_SUCCESS {
                return Err(format!("hipInit 失败 (code={rc})"));
            }
            let mut count: c_int = 0;
            if hip_count(&mut count) != HIP_SUCCESS || count <= device_index {
                return Err(format!("未检测到可用 ROCm GPU (count={count})"));
            }
            if hip_set_dev(device_index) != HIP_SUCCESS {
                return Err(format!("hipSetDevice({device_index}) 失败"));
            }

            let mut name_buf = [0i8; 256];
            let _ = hip_dev_name(name_buf.as_mut_ptr(), 256, device_index);
            let name = std::ffi::CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned();

            let mut total_mem: usize = 0;
            let _ = hip_total_mem(&mut total_mem, device_index);

            let mut cus: c_int = 12;
            let _ = hip_get_attr(&mut cus, HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device_index);
            let mut warp: c_int = 32;
            let _ = hip_get_attr(&mut warp, HIP_DEVICE_ATTRIBUTE_WARP_SIZE, device_index);

            let gcn_arch_name = if name.contains("880M") || name.contains("890M") {
                "gfx1150".to_string()
            } else if name.contains("8060S") || name.contains("8050S") {
                "gfx1151".to_string()
            } else if warp == 32 {
                "gfx11xx".to_string()
            } else {
                "gfx_rdna".to_string()
            };

            let mut stream: HipStream = ptr::null_mut();
            let src = hip_stream_create(&mut stream, HIP_STREAM_NON_BLOCKING);
            if src != HIP_SUCCESS {
                return Err(format!("hipStreamCreateWithFlags 失败 (code={src})"));
            }

            Ok(Self {
                identity: RocmDeviceIdentity {
                    device_index,
                    name,
                    gcn_arch_name,
                    total_global_mem_bytes: total_mem,
                    compute_units: cus,
                    warp_size: warp,
                    dll_loaded: dll_name,
                },
                dll_handle: loaded_mod,
                stream,
                module: ptr::null_mut(),
                fn_nf4_gemv: None,
                fn_nf4_batched_gemm: None,
                fn_gdn_step: None,
                fn_nf4_wmma_prefill: None,
                fn_q4_dense_wmma_prefill: None,
                hip_host_malloc,
                hip_host_free,
                hip_malloc,
                hip_free,
                hip_memcpy,
                hip_memcpy_async,
                hip_host_register,
                hip_host_unregister,
                hip_host_get_device_ptr,
                hip_stream_sync,
                hip_stream_query,
                hip_stream_destroy,
                hip_module_load,
                hip_module_load_data,
                hip_module_unload,
                hip_module_get_function,
                hip_launch_kernel,
            })
        }
    }

    #[cfg(not(target_os = "windows"))]
    pub fn try_initialize(_device_index: i32) -> Result<Self, String> {
        Err("当前处于非 Windows 编译目标；自动启用 Zen 5 AVX-512 裸金属计算引擎。".into())
    }

    /// 加载预编译的 `gfx1150_qwen4.hsaco` 机器码模块并绑定融合算子入口
    pub fn load_hsaco_kernels(&mut self, hsaco_path: &Path) -> Result<(), String> {
        let bytes = std::fs::read(hsaco_path)
            .map_err(|e| format!("无法读取 HSACO 内核文件 {}: {e}", hsaco_path.display()))?;
        unsafe {
            let mut module: HipModule = ptr::null_mut();
            let rc = (self.hip_module_load_data)(&mut module, bytes.as_ptr() as *const c_void);
            if rc != HIP_SUCCESS {
                let c_path = std::ffi::CString::new(hsaco_path.to_string_lossy().as_bytes())
                    .map_err(|e| e.to_string())?;
                let rc2 = (self.hip_module_load)(&mut module, c_path.as_ptr());
                if rc2 != HIP_SUCCESS {
                    return Err(format!("hipModuleLoadData/hipModuleLoad 失败 (rc={rc}/{rc2})"));
                }
            }
            if !self.module.is_null() {
                if let Some(unload) = self.hip_module_unload {
                    let _ = unload(self.module);
                }
                self.module = ptr::null_mut();
            }
            self.module = module;

            let mut f_nf4: HipFunction = ptr::null_mut();
            if (self.hip_module_get_function)(
                &mut f_nf4,
                module,
                b"qwen4_nf4_double_dequant_gemv_gfx1150\0".as_ptr() as *const c_char,
            ) == HIP_SUCCESS
            {
                self.fn_nf4_gemv = Some(f_nf4);
            }

            let mut f_nf4_batch: HipFunction = ptr::null_mut();
            if (self.hip_module_get_function)(
                &mut f_nf4_batch,
                module,
                b"qwen4_nf4_batched_gemm_lds_gfx1150\0".as_ptr() as *const c_char,
            ) == HIP_SUCCESS
            {
                self.fn_nf4_batched_gemm = Some(f_nf4_batch);
            }

            let mut f_gdn: HipFunction = ptr::null_mut();
            if (self.hip_module_get_function)(
                &mut f_gdn,
                module,
                b"qwen4_gdn_recurrent_step_gfx1150\0".as_ptr() as *const c_char,
            ) == HIP_SUCCESS
            {
                self.fn_gdn_step = Some(f_gdn);
            }

            let mut f_nf4_wmma: HipFunction = ptr::null_mut();
            if (self.hip_module_get_function)(
                &mut f_nf4_wmma,
                module,
                b"qwen4_nf4_wmma_prefill_gfx1150\0".as_ptr() as *const c_char,
            ) == HIP_SUCCESS
            {
                self.fn_nf4_wmma_prefill = Some(f_nf4_wmma);
            }

            let mut f_q4_wmma: HipFunction = ptr::null_mut();
            if (self.hip_module_get_function)(
                &mut f_q4_wmma,
                module,
                b"qwen4_q4_dense_wmma_prefill_gfx1150\0".as_ptr() as *const c_char,
            ) == HIP_SUCCESS
            {
                self.fn_q4_dense_wmma_prefill = Some(f_q4_wmma);
            }
        }
        Ok(())
    }

    pub fn is_wmma_prefill_ready(&self) -> bool {
        self.fn_nf4_wmma_prefill.is_some() && self.fn_q4_dense_wmma_prefill.is_some()
    }

    /// 零拷贝注册既有主机内存页（自动 4 KiB 页对齐）并返回 RAII 视图与精确设备偏移指针
    pub fn register_zero_copy_view(&self, slice: &[u8]) -> Result<RocmZeroCopyView, String> {
        if slice.is_empty() {
            return Err("empty slice cannot be registered".into());
        }
        let orig_addr = slice.as_ptr() as usize;
        let orig_end = orig_addr + slice.len();
        let aligned_start = orig_addr & !4095usize;
        let aligned_end = (orig_end + 4095usize) & !4095usize;
        let aligned_len = aligned_end - aligned_start;
        let offset = orig_addr - aligned_start;

        let dev_aligned = self.register_zero_copy_region(aligned_start as *const u8, aligned_len)?;
        let dev_ptr = unsafe { (dev_aligned as *mut u8).add(offset) as *mut c_void };
        Ok(RocmZeroCopyView {
            aligned_host_ptr: aligned_start as *mut c_void,
            dev_ptr,
            len: slice.len(),
            is_device_vram: false,
            hip_free: None,
            hip_host_unregister: self.hip_host_unregister,
        })
    }

    /// 将只读权重张量上传至 Radeon 880M 专用 VRAM (`hipMalloc`, ~78.7 GB/s D2D)，消除相干主机内存 snoop 争抢；
    /// 若 `hipMalloc` / `hipMemcpy` 失败则自动回退 `register_zero_copy_view`。
    pub fn upload_vram_view(&self, slice: &[u8]) -> Result<RocmZeroCopyView, String> {
        if slice.is_empty() {
            return Err("empty slice cannot be uploaded".into());
        }
        let mut dev_ptr: *mut c_void = ptr::null_mut();
        let rc = unsafe { (self.hip_malloc)(&mut dev_ptr, slice.len()) };
        if rc != HIP_SUCCESS || dev_ptr.is_null() {
            return self.register_zero_copy_view(slice);
        }
        let rc_cp = unsafe {
            (self.hip_memcpy)(
                dev_ptr,
                slice.as_ptr() as *const c_void,
                slice.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc_cp != HIP_SUCCESS {
            unsafe {
                let _ = (self.hip_free)(dev_ptr);
            }
            return self.register_zero_copy_view(slice);
        }
        Ok(RocmZeroCopyView {
            aligned_host_ptr: ptr::null_mut(),
            dev_ptr,
            len: slice.len(),
            is_device_vram: true,
            hip_free: Some(self.hip_free),
            hip_host_unregister: self.hip_host_unregister,
        })
    }

    /// 预分配供 WMMA Prefill 异步多算子合批使用的 VRAM 设备缓冲 + 非相干主机 staging 工作区
    pub fn alloc_prefill_arena(
        &self,
        max_batch: usize,
        max_in_cols: usize,
        y_arena_bytes: usize,
    ) -> Result<RocmPrefillArena, String> {
        let b = max_batch.max(32);
        let x_i8_cap = align_up(b * max_in_cols, 256);
        let x_sc_cap = align_up(b * ((max_in_cols / 64) + 1) * 4, 256);
        let y_cap = align_up(y_arena_bytes.max(4 * 1024 * 1024), 256);

        let x_i8_off = 0usize;
        let x_sc_off = x_i8_off + x_i8_cap;
        let host_x_bytes = x_sc_off + x_sc_cap;
        let y_off = host_x_bytes;
        let total = y_off + y_cap;

        let mut dev_vram: *mut c_void = ptr::null_mut();
        let rc_vram = unsafe { (self.hip_malloc)(&mut dev_vram, total) };
        if rc_vram == HIP_SUCCESS && !dev_vram.is_null() {
            let mut host_ptr: *mut c_void = ptr::null_mut();
            let mut rc_h = unsafe {
                (self.hip_host_malloc)(
                    &mut host_ptr,
                    host_x_bytes,
                    HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_NONCOHERENT,
                )
            };
            if rc_h != HIP_SUCCESS || host_ptr.is_null() {
                rc_h = unsafe {
                    (self.hip_host_malloc)(
                        &mut host_ptr,
                        host_x_bytes,
                        HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT,
                    )
                };
            }
            if rc_h == HIP_SUCCESS && !host_ptr.is_null() {
                return Ok(RocmPrefillArena {
                    host_base: host_ptr as *mut u8,
                    dev_base: dev_vram,
                    x_i8_off,
                    x_i8_cap,
                    x_sc_off,
                    x_sc_cap,
                    y_off,
                    y_cap,
                    uses_vram: true,
                    hip_free: Some(self.hip_free),
                    hip_memcpy: self.hip_memcpy,
                    hip_memcpy_async: self.hip_memcpy_async,
                    hip_host_free: self.hip_host_free,
                });
            }
            unsafe {
                let _ = (self.hip_free)(dev_vram);
            }
        }

        let (host_base, dev_base) = self.alloc_zero_copy_buffer(total)?;
        Ok(RocmPrefillArena {
            host_base,
            dev_base,
            x_i8_off,
            x_i8_cap,
            x_sc_off,
            x_sc_cap,
            y_off,
            y_cap,
            uses_vram: false,
            hip_free: None,
            hip_memcpy: self.hip_memcpy,
            hip_memcpy_async: self.hip_memcpy_async,
            hip_host_free: self.hip_host_free,
        })
    }

    /// 将 `batch * in_cols` FP32 激活按 64 维分块量化为有符号 `i8` 并写入 `RocmPrefillArena`
    /// （VRAM 模式下经 `hipMemcpyAsync` 冲刷至专用显存）
    pub fn stage_wmma_activations(
        &self,
        arena: &mut RocmPrefillArena,
        x_f32_batch: &[f32],
        batch_size: usize,
        in_cols: usize,
    ) -> Result<(), String> {
        let nblk = in_cols / 64;
        let xi_bytes = batch_size * in_cols;
        let sc_floats = batch_size * nblk;
        let sc_bytes = sc_floats * 4;
        if xi_bytes > arena.x_i8_cap || sc_bytes > arena.x_sc_cap {
            return Err("WMMA 激活尺寸超出 RocmPrefillArena 容量".into());
        }
        unsafe {
            let x_dst = std::slice::from_raw_parts_mut(arena.host_base.add(arena.x_i8_off) as *mut i8, xi_bytes);
            let s_dst = std::slice::from_raw_parts_mut(arena.host_base.add(arena.x_sc_off) as *mut f32, sc_floats);
            quantize_batch_f32_to_i8_block64(&x_f32_batch[..xi_bytes], x_dst, s_dst);

            if arena.uses_vram {
                let db = arena.dev_base as *mut u8;
                let rc1 = if let Some(mcpy_a) = arena.hip_memcpy_async {
                    mcpy_a(
                        db.add(arena.x_i8_off) as *mut c_void,
                        arena.host_base.add(arena.x_i8_off) as *const c_void,
                        xi_bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        self.stream,
                    )
                } else {
                    (arena.hip_memcpy)(
                        db.add(arena.x_i8_off) as *mut c_void,
                        arena.host_base.add(arena.x_i8_off) as *const c_void,
                        xi_bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                };
                if rc1 != HIP_SUCCESS {
                    return Err(format!("hipMemcpyAsync(x_i8 H2D) 失败 (code={rc1})"));
                }
                let rc2 = if let Some(mcpy_a) = arena.hip_memcpy_async {
                    mcpy_a(
                        db.add(arena.x_sc_off) as *mut c_void,
                        arena.host_base.add(arena.x_sc_off) as *const c_void,
                        sc_bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        self.stream,
                    )
                } else {
                    (arena.hip_memcpy)(
                        db.add(arena.x_sc_off) as *mut c_void,
                        arena.host_base.add(arena.x_sc_off) as *const c_void,
                        sc_bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                };
                if rc2 != HIP_SUCCESS {
                    return Err(format!("hipMemcpyAsync(x_sc H2D) 失败 (code={rc2})"));
                }
            }
        }
        Ok(())
    }

    /// 异步发射 RDNA 3.5 原生 WMMA NF4 Prefill 内核（零权重拷贝，写入 `arena` 指定 `y_slot_off` 字节偏移）
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_nf4_wmma_prefill_async(
        &self,
        dev_packed_nf4: *mut c_void,
        dev_q_absmax: *mut c_void,
        dev_nested_code: *mut c_void,
        dev_nested_absmax: *mut c_void,
        nested_offset: f32,
        arena: &RocmPrefillArena,
        y_slot_off: usize,
        out_rows: u32,
        in_cols: u32,
        nested_shift: u32,
        batch_size: u32,
    ) -> Result<(), String> {
        let func = self
            .fn_nf4_wmma_prefill
            .ok_or("qwen4_nf4_wmma_prefill_gfx1150 kernel 未加载")?;
        let y_bytes = (batch_size as usize) * (out_rows as usize) * 4;
        if y_slot_off + y_bytes > arena.y_cap {
            return Err("WMMA 输出槽位超出 RocmPrefillArena 容量".into());
        }
        let mut p0 = dev_packed_nf4;
        let mut p1 = dev_q_absmax;
        let mut p2 = dev_nested_code;
        let mut p3 = dev_nested_absmax;
        let mut p4 = nested_offset;
        let mut p5 = (arena.dev_base as *mut u8).add(arena.x_i8_off) as *mut c_void;
        let mut p6 = (arena.dev_base as *mut u8).add(arena.x_sc_off) as *mut c_void;
        let mut p7 = (arena.dev_base as *mut u8).add(arena.y_off + y_slot_off) as *mut c_void;
        let mut p8 = out_rows;
        let mut p9 = in_cols;
        let mut p10 = nested_shift;
        let mut p11 = batch_size;

        let mut params: [*mut c_void; 12] = [
            (&mut p0 as *mut *mut c_void) as *mut c_void,
            (&mut p1 as *mut *mut c_void) as *mut c_void,
            (&mut p2 as *mut *mut c_void) as *mut c_void,
            (&mut p3 as *mut *mut c_void) as *mut c_void,
            (&mut p4 as *mut f32) as *mut c_void,
            (&mut p5 as *mut *mut c_void) as *mut c_void,
            (&mut p6 as *mut *mut c_void) as *mut c_void,
            (&mut p7 as *mut *mut c_void) as *mut c_void,
            (&mut p8 as *mut u32) as *mut c_void,
            (&mut p9 as *mut u32) as *mut c_void,
            (&mut p10 as *mut u32) as *mut c_void,
            (&mut p11 as *mut u32) as *mut c_void,
        ];
        let grid_x = (out_rows + 63) / 64;
        let grid_y = (batch_size + 63) / 64;
        let rc = (self.hip_launch_kernel)(
            func,
            grid_x,
            grid_y,
            1,
            128,
            1,
            1,
            0,
            self.stream,
            params.as_mut_ptr(),
            ptr::null_mut(),
        );
        if rc != HIP_SUCCESS {
            return Err(format!("hipModuleLaunchKernel(nf4_wmma_prefill) 失败 (code={rc})"));
        }
        Ok(())
    }

    /// 异步发射 RDNA 3.5 原生 WMMA CompactQ4Matrix 稠密 Prefill 内核（零拷贝直读 4-row panel_data）
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_q4_dense_wmma_prefill_async(
        &self,
        dev_panel_data: *mut c_void,
        arena: &RocmPrefillArena,
        y_slot_off: usize,
        out_rows: u32,
        in_cols: u32,
        panel_bytes: u32,
        scales_bytes: u32,
        batch_size: u32,
    ) -> Result<(), String> {
        let func = self
            .fn_q4_dense_wmma_prefill
            .ok_or("qwen4_q4_dense_wmma_prefill_gfx1150 kernel 未加载")?;
        let y_bytes = (batch_size as usize) * (out_rows as usize) * 4;
        if y_slot_off + y_bytes > arena.y_cap {
            return Err("Q4 WMMA 输出槽位超出 RocmPrefillArena 容量".into());
        }
        let mut p0 = dev_panel_data;
        let mut p1 = (arena.dev_base as *mut u8).add(arena.x_i8_off) as *mut c_void;
        let mut p2 = (arena.dev_base as *mut u8).add(arena.x_sc_off) as *mut c_void;
        let mut p3 = (arena.dev_base as *mut u8).add(arena.y_off + y_slot_off) as *mut c_void;
        let mut p4 = out_rows;
        let mut p5 = in_cols;
        let mut p6 = panel_bytes;
        let mut p7 = scales_bytes;
        let mut p8 = batch_size;

        let mut params: [*mut c_void; 9] = [
            (&mut p0 as *mut *mut c_void) as *mut c_void,
            (&mut p1 as *mut *mut c_void) as *mut c_void,
            (&mut p2 as *mut *mut c_void) as *mut c_void,
            (&mut p3 as *mut *mut c_void) as *mut c_void,
            (&mut p4 as *mut u32) as *mut c_void,
            (&mut p5 as *mut u32) as *mut c_void,
            (&mut p6 as *mut u32) as *mut c_void,
            (&mut p7 as *mut u32) as *mut c_void,
            (&mut p8 as *mut u32) as *mut c_void,
        ];
        let grid_x = (out_rows + 63) / 64;
        let grid_y = (batch_size + 63) / 64;
        let rc = (self.hip_launch_kernel)(
            func,
            grid_x,
            grid_y,
            1,
            128,
            1,
            1,
            0,
            self.stream,
            params.as_mut_ptr(),
            ptr::null_mut(),
        );
        if rc != HIP_SUCCESS {
            return Err(format!("hipModuleLaunchKernel(q4_dense_wmma_prefill) 失败 (code={rc})"));
        }
        Ok(())
    }

    /// APU 统一内存零拷贝固定：将现有的 mmap / 对齐缓冲区直接注册进 Radeon 880M 页表，返回 GPU 可直访的设备虚拟地址
    pub fn register_zero_copy_region(&self, host_ptr: *const u8, size_bytes: usize) -> Result<*mut c_void, String> {
        unsafe {
            let rc = (self.hip_host_register)(host_ptr as *mut c_void, size_bytes, HIP_HOST_REGISTER_MAPPED);
            if rc != HIP_SUCCESS {
                return Err(format!("hipHostRegister 失败 (code={rc})"));
            }
            let mut dev_ptr: *mut c_void = ptr::null_mut();
            let rc2 = (self.hip_host_get_device_ptr)(&mut dev_ptr, host_ptr as *mut c_void, 0);
            if rc2 != HIP_SUCCESS {
                let _ = (self.hip_host_unregister)(host_ptr as *mut c_void);
                return Err(format!("hipHostGetDevicePointer 失败 (code={rc2})"));
            }
            Ok(dev_ptr)
        }
    }

    /// 分配 CPU + Radeon 880M 双端零拷贝共享内存（用于激活流、KV Cache 与 GDN 循环状态）
    pub fn alloc_zero_copy_buffer(&self, size_bytes: usize) -> Result<(*mut u8, *mut c_void), String> {
        unsafe {
            let mut host_ptr: *mut c_void = ptr::null_mut();
            let rc = (self.hip_host_malloc)(
                &mut host_ptr,
                size_bytes,
                HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT,
            );
            if rc != HIP_SUCCESS || host_ptr.is_null() {
                return Err(format!("hipHostMalloc 失败 (code={rc})"));
            }
            let mut dev_ptr: *mut c_void = ptr::null_mut();
            let rc2 = (self.hip_host_get_device_ptr)(&mut dev_ptr, host_ptr, 0);
            if rc2 != HIP_SUCCESS {
                let _ = (self.hip_host_free)(host_ptr);
                return Err(format!("hipHostGetDevicePointer 失败 (code={rc2})"));
            }
            Ok((host_ptr as *mut u8, dev_ptr))
        }
    }

    /// 发射 Wave32 融合 bitsandbytes NF4 路由专家矩阵乘内核
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_nf4_gemv_wave32(
        &self,
        dev_packed_nf4: *mut c_void,
        dev_q_absmax: *mut c_void,
        dev_nested_code: *mut c_void,
        dev_nested_absmax: *mut c_void,
        mut nested_offset: f32,
        dev_x_bf16: *mut c_void,
        dev_y_bf16: *mut c_void,
        mut out_rows: u32,
        mut in_cols: u32,
        mut nested_blocksize: u32,
    ) -> Result<(), String> {
        let func = self.fn_nf4_gemv.ok_or("NF4 Wave32 kernel 未加载")?;
        // 每个 block 256 线程 = 8 个 Wave32，处理 8 行输出
        let waves_per_block = 8u32;
        let grid_x = (out_rows + waves_per_block - 1) / waves_per_block;

        let mut p0 = dev_packed_nf4;
        let mut p1 = dev_q_absmax;
        let mut p2 = dev_nested_code;
        let mut p3 = dev_nested_absmax;
        let mut p5 = dev_x_bf16;
        let mut p6 = dev_y_bf16;

        let mut params: [*mut c_void; 10] = [
            (&mut p0 as *mut *mut c_void) as *mut c_void,
            (&mut p1 as *mut *mut c_void) as *mut c_void,
            (&mut p2 as *mut *mut c_void) as *mut c_void,
            (&mut p3 as *mut *mut c_void) as *mut c_void,
            (&mut nested_offset as *mut f32) as *mut c_void,
            (&mut p5 as *mut *mut c_void) as *mut c_void,
            (&mut p6 as *mut *mut c_void) as *mut c_void,
            (&mut out_rows as *mut u32) as *mut c_void,
            (&mut in_cols as *mut u32) as *mut c_void,
            (&mut nested_blocksize as *mut u32) as *mut c_void,
        ];

        let rc = (self.hip_launch_kernel)(
            func,
            grid_x,
            1,
            1,
            256,
            1,
            1,
            0,
            self.stream,
            params.as_mut_ptr(),
            ptr::null_mut(),
        );
        if rc != HIP_SUCCESS {
            return Err(format!("hipModuleLaunchKernel(nf4_gemv) 失败 (code={rc})"));
        }
        Ok(())
    }

    /// 非阻塞触发 WDDM / CLR 命令队列立即冲刷至 Radeon 880M 硬件，避免 CPU+GPU 并发假异步
    #[inline]
    pub fn flush_stream(&self) {
        if let Some(f) = self.hip_stream_query {
            unsafe {
                let _ = f(self.stream);
            }
        }
    }

    pub fn synchronize(&self) -> Result<(), String> {
        let rc = unsafe { (self.hip_stream_sync)(self.stream) };
        if rc != HIP_SUCCESS {
            return Err(format!("hipStreamSynchronize 失败 (code={rc})"));
        }
        Ok(())
    }

    pub fn is_nf4_kernel_ready(&self) -> bool {
        self.fn_nf4_gemv.is_some()
    }

    pub fn is_nf4_batched_kernel_ready(&self) -> bool {
        self.fn_nf4_batched_gemm.is_some()
    }

    pub fn is_gdn_kernel_ready(&self) -> bool {
        self.fn_gdn_step.is_some()
    }

    pub fn free_zero_copy_buffer(&self, host_ptr: *mut u8) {
        if !host_ptr.is_null() {
            unsafe {
                let _ = (self.hip_host_free)(host_ptr as *mut c_void);
            }
        }
    }

    pub fn unregister_zero_copy_region(&self, host_ptr: *const u8) {
        if !host_ptr.is_null() {
            unsafe {
                let _ = (self.hip_host_unregister)(host_ptr as *mut c_void);
            }
        }
    }

    /// 发射 Radeon 880M (`gfx1150`) Gated DeltaNet 循环状态步进内核 (32 blocks x 128 threads)
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gdn_recurrent_step(
        &self,
        dev_state_fp16: *mut c_void,
        dev_q_f32: *mut c_void,
        dev_k_f32: *mut c_void,
        dev_v_f32: *mut c_void,
        dev_alpha_f32: *mut c_void,
        dev_beta_f32: *mut c_void,
        dev_gate_f32: *mut c_void,
        dev_out_bf16: *mut c_void,
    ) -> Result<(), String> {
        let func = self.fn_gdn_step.ok_or("GDN recurrent kernel 未加载")?;
        let mut p0 = dev_state_fp16;
        let mut p1 = dev_q_f32;
        let mut p2 = dev_k_f32;
        let mut p3 = dev_v_f32;
        let mut p4 = dev_alpha_f32;
        let mut p5 = dev_beta_f32;
        let mut p6 = dev_gate_f32;
        let mut p7 = dev_out_bf16;

        let mut params: [*mut c_void; 8] = [
            (&mut p0 as *mut *mut c_void) as *mut c_void,
            (&mut p1 as *mut *mut c_void) as *mut c_void,
            (&mut p2 as *mut *mut c_void) as *mut c_void,
            (&mut p3 as *mut *mut c_void) as *mut c_void,
            (&mut p4 as *mut *mut c_void) as *mut c_void,
            (&mut p5 as *mut *mut c_void) as *mut c_void,
            (&mut p6 as *mut *mut c_void) as *mut c_void,
            (&mut p7 as *mut *mut c_void) as *mut c_void,
        ];

        let rc = (self.hip_launch_kernel)(
            func,
            32,
            1,
            1,
            128,
            1,
            1,
            0,
            self.stream,
            params.as_mut_ptr(),
            ptr::null_mut(),
        );
        if rc != HIP_SUCCESS {
            return Err(format!("hipModuleLaunchKernel(gdn_step) 失败 (code={rc})"));
        }
        Ok(())
    }

    /// 通过零拷贝共享内存执行单步 Gated DeltaNet 循环核 (`32 V-heads x 128 dim`)
    #[allow(clippy::too_many_arguments)]
    pub fn execute_gdn_recurrent_step_f32(
        &self,
        state_fp16: &mut [u16],
        q_f32: &[f32],
        k_f32: &[f32],
        v_f32: &[f32],
        alpha_f32: &[f32],
        beta_f32: &[f32],
        gate_f32: &[f32],
        out_f32: &mut [f32],
    ) -> Result<(), String> {
        if !self.is_gdn_kernel_ready() {
            return Err("GDN recurrent kernel 未加载".into());
        }
        const V_HEADS: usize = 32;
        const QK_HEADS: usize = 16;
        const DIM: usize = 128;
        let expected_state = V_HEADS * DIM * DIM;
        let expected_qk = QK_HEADS * DIM;
        let expected_v = V_HEADS * DIM;
        if state_fp16.len() < expected_state
            || q_f32.len() < expected_qk
            || k_f32.len() < expected_qk
            || v_f32.len() < expected_v
            || alpha_f32.len() < V_HEADS
            || beta_f32.len() < V_HEADS
            || gate_f32.len() < expected_v
            || out_f32.len() < expected_v
        {
            return Err("GDN recurrent 输入/输出切片长度不足".into());
        }

        let state_off = 0usize;
        let state_bytes = align_up(expected_state * 2, 256);
        let q_off = state_off + state_bytes;
        let q_bytes = align_up(expected_qk * 4, 256);
        let k_off = q_off + q_bytes;
        let k_bytes = align_up(expected_qk * 4, 256);
        let v_off = k_off + k_bytes;
        let v_bytes = align_up(expected_v * 4, 256);
        let a_off = v_off + v_bytes;
        let ab_bytes = align_up(V_HEADS * 4, 256);
        let b_off = a_off + ab_bytes;
        let g_off = b_off + ab_bytes;
        let g_bytes = align_up(expected_v * 4, 256);
        let out_off = g_off + g_bytes;
        let out_bytes = align_up(expected_v * 2, 256);
        let total_bytes = out_off + out_bytes;

        let (host_ptr, dev_ptr) = self.alloc_zero_copy_buffer(total_bytes)?;
        let res = (|| unsafe {
            ptr::copy_nonoverlapping(
                state_fp16.as_ptr() as *const u8,
                host_ptr.add(state_off),
                expected_state * 2,
            );
            ptr::copy_nonoverlapping(q_f32.as_ptr() as *const u8, host_ptr.add(q_off), expected_qk * 4);
            ptr::copy_nonoverlapping(k_f32.as_ptr() as *const u8, host_ptr.add(k_off), expected_qk * 4);
            ptr::copy_nonoverlapping(v_f32.as_ptr() as *const u8, host_ptr.add(v_off), expected_v * 4);
            ptr::copy_nonoverlapping(alpha_f32.as_ptr() as *const u8, host_ptr.add(a_off), V_HEADS * 4);
            ptr::copy_nonoverlapping(beta_f32.as_ptr() as *const u8, host_ptr.add(b_off), V_HEADS * 4);
            ptr::copy_nonoverlapping(gate_f32.as_ptr() as *const u8, host_ptr.add(g_off), expected_v * 4);

            let db = dev_ptr as *mut u8;
            self.launch_gdn_recurrent_step(
                db.add(state_off) as *mut c_void,
                db.add(q_off) as *mut c_void,
                db.add(k_off) as *mut c_void,
                db.add(v_off) as *mut c_void,
                db.add(a_off) as *mut c_void,
                db.add(b_off) as *mut c_void,
                db.add(g_off) as *mut c_void,
                db.add(out_off) as *mut c_void,
            )?;
            self.synchronize()?;

            ptr::copy_nonoverlapping(
                host_ptr.add(state_off),
                state_fp16.as_mut_ptr() as *mut u8,
                expected_state * 2,
            );
            let out_bf16 = host_ptr.add(out_off) as *const u16;
            for i in 0..expected_v {
                out_f32[i] = bf16_to_f32(*out_bf16.add(i));
            }
            Ok(())
        })();
        self.free_zero_copy_buffer(host_ptr);
        res
    }

    /// 预分配供单专家 NF4 Wave32 GEMV 与 32-Token LDS 批量 W4A8 GEMM 复用的零拷贝 UMA 暂存区
    pub fn alloc_nf4_staging(&self, max_packed_bytes: usize, max_dim: usize) -> Result<RocmNf4Staging, String> {
        const MAX_BATCH: usize = 32;
        let packed_cap = align_up(max_packed_bytes, 256);
        let q_absmax_cap = align_up((max_packed_bytes * 2) / 64 + 64, 256);
        let nested_code_cap = align_up(256 * 4, 256);
        let nested_absmax_cap = align_up(q_absmax_cap * 4, 256);
        let x_bf16_cap = align_up(max_dim * 2, 256);
        let y_bf16_cap = align_up(max_dim * 2, 256);
        let x_u8_batch_cap = align_up(MAX_BATCH * max_dim, 256);
        let x_scale_batch_cap = align_up(MAX_BATCH * ((max_dim / 64) + 1) * 4, 256);
        let y_f32_batch_cap = align_up(MAX_BATCH * max_dim * 4, 256);

        let mut off = 0usize;
        let packed_off = off; off += packed_cap;
        let q_absmax_off = off; off += q_absmax_cap;
        let nested_code_off = off; off += nested_code_cap;
        let nested_absmax_off = off; off += nested_absmax_cap;
        let x_bf16_off = off; off += x_bf16_cap;
        let y_bf16_off = off; off += y_bf16_cap;
        let x_u8_batch_off = off; off += x_u8_batch_cap;
        let x_scale_batch_off = off; off += x_scale_batch_cap;
        let y_f32_batch_off = off; off += y_f32_batch_cap;

        let (host_base, dev_base) = self.alloc_zero_copy_buffer(off)?;
        Ok(RocmNf4Staging {
            host_base,
            dev_base,
            total_bytes: off,
            packed_off,
            packed_cap,
            q_absmax_off,
            q_absmax_cap,
            nested_code_off,
            nested_absmax_off,
            nested_absmax_cap,
            x_bf16_off,
            x_bf16_cap,
            y_bf16_off,
            y_bf16_cap,
            x_u8_batch_off,
            x_u8_batch_cap,
            x_scale_batch_off,
            x_scale_batch_cap,
            y_f32_batch_off,
            y_f32_batch_cap,
            hip_host_free: self.hip_host_free,
        })
    }

    /// 发射 RDNA 3.5 (`gfx1150`) 32-Token LDS 共享内存常驻批量 W4A8 NF4 专家 GEMM 内核
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_nf4_batched_gemm_lds(
        &self,
        dev_packed_nf4: *mut c_void,
        dev_q_absmax: *mut c_void,
        dev_nested_code: *mut c_void,
        dev_nested_absmax: *mut c_void,
        mut nested_offset: f32,
        dev_x_u8_batch: *mut c_void,
        dev_x_scale_batch: *mut c_void,
        dev_y_f32_batch: *mut c_void,
        mut out_rows: u32,
        mut in_cols: u32,
        mut nested_blocksize: u32,
        mut batch_size: u32,
    ) -> Result<(), String> {
        let func = self
            .fn_nf4_batched_gemm
            .ok_or("NF4 32-Token LDS Batched GEMM kernel 未加载")?;
        let waves_per_block = 8u32;
        let grid_x = (out_rows + waves_per_block - 1) / waves_per_block;

        let mut p0 = dev_packed_nf4;
        let mut p1 = dev_q_absmax;
        let mut p2 = dev_nested_code;
        let mut p3 = dev_nested_absmax;
        let mut p5 = dev_x_u8_batch;
        let mut p6 = dev_x_scale_batch;
        let mut p7 = dev_y_f32_batch;

        let mut params: [*mut c_void; 12] = [
            (&mut p0 as *mut *mut c_void) as *mut c_void,
            (&mut p1 as *mut *mut c_void) as *mut c_void,
            (&mut p2 as *mut *mut c_void) as *mut c_void,
            (&mut p3 as *mut *mut c_void) as *mut c_void,
            (&mut nested_offset as *mut f32) as *mut c_void,
            (&mut p5 as *mut *mut c_void) as *mut c_void,
            (&mut p6 as *mut *mut c_void) as *mut c_void,
            (&mut p7 as *mut *mut c_void) as *mut c_void,
            (&mut out_rows as *mut u32) as *mut c_void,
            (&mut in_cols as *mut u32) as *mut c_void,
            (&mut nested_blocksize as *mut u32) as *mut c_void,
            (&mut batch_size as *mut u32) as *mut c_void,
        ];

        let rc = (self.hip_launch_kernel)(
            func,
            grid_x,
            1,
            1,
            256,
            1,
            1,
            0,
            self.stream,
            params.as_mut_ptr(),
            ptr::null_mut(),
        );
        if rc != HIP_SUCCESS {
            return Err(format!(
                "hipModuleLaunchKernel(nf4_batched_gemm_lds) 失败 (code={rc})"
            ));
        }
        Ok(())
    }

    /// 通过 UMA 零拷贝暂存区执行 1..=32 Token 批量 W4A8 NF4 专家 GEMM（供 32-Token 倒排专家分桶与推测验证全卸载）
    #[allow(clippy::too_many_arguments)]
    pub fn execute_nf4_batched_gemm_f32(
        &self,
        staging: &mut RocmNf4Staging,
        packed_nf4: &[u8],
        q_absmax: &[u8],
        nested_code: &[f32; 256],
        nested_absmax: &[f32],
        nested_offset: f32,
        x_batch_f32: &[f32],
        y_batch_f32: &mut [f32],
        batch_size: usize,
        out_rows: usize,
        in_cols: usize,
        nested_blocksize: usize,
    ) -> Result<(), String> {
        if !self.is_nf4_batched_kernel_ready() {
            return Err("NF4 32-Token LDS Batched GEMM kernel 未加载".into());
        }
        if batch_size == 0 || batch_size > 32 || in_cols % 64 != 0 {
            return Err("batch_size 必须位于 1..=32 且 in_cols 须为 64 倍数".into());
        }
        let nblk_per_row = in_cols / 64;
        let x_u8_bytes = batch_size * in_cols;
        let x_scale_bytes = batch_size * nblk_per_row * 4;
        let y_f32_bytes = batch_size * out_rows * 4;
        let nested_abs_bytes = nested_absmax.len() * 4;

        if packed_nf4.len() > staging.packed_cap
            || q_absmax.len() > staging.q_absmax_cap
            || nested_abs_bytes > staging.nested_absmax_cap
            || x_u8_bytes > staging.x_u8_batch_cap
            || x_scale_bytes > staging.x_scale_batch_cap
            || y_f32_bytes > staging.y_f32_batch_cap
        {
            return Err("NF4 批量 GEMM 尺寸超出预分配 UMA 暂存区容量".into());
        }

        unsafe {
            ptr::copy_nonoverlapping(
                packed_nf4.as_ptr(),
                staging.host_base.add(staging.packed_off),
                packed_nf4.len(),
            );
            ptr::copy_nonoverlapping(
                q_absmax.as_ptr(),
                staging.host_base.add(staging.q_absmax_off),
                q_absmax.len(),
            );
            ptr::copy_nonoverlapping(
                nested_code.as_ptr() as *const u8,
                staging.host_base.add(staging.nested_code_off),
                256 * 4,
            );
            if !nested_absmax.is_empty() {
                ptr::copy_nonoverlapping(
                    nested_absmax.as_ptr() as *const u8,
                    staging.host_base.add(staging.nested_absmax_off),
                    nested_abs_bytes,
                );
            }

            let x_u8_dst = std::slice::from_raw_parts_mut(
                staging.host_base.add(staging.x_u8_batch_off),
                x_u8_bytes,
            );
            let x_sc_dst = std::slice::from_raw_parts_mut(
                staging.host_base.add(staging.x_scale_batch_off) as *mut f32,
                batch_size * nblk_per_row,
            );
            quantize_batch_f32_to_u8_block64(
                &x_batch_f32[..batch_size * in_cols],
                x_u8_dst,
                x_sc_dst,
            );

            self.launch_nf4_batched_gemm_lds(
                (staging.dev_base as *mut u8).add(staging.packed_off) as *mut c_void,
                (staging.dev_base as *mut u8).add(staging.q_absmax_off) as *mut c_void,
                (staging.dev_base as *mut u8).add(staging.nested_code_off) as *mut c_void,
                (staging.dev_base as *mut u8).add(staging.nested_absmax_off) as *mut c_void,
                nested_offset,
                (staging.dev_base as *mut u8).add(staging.x_u8_batch_off) as *mut c_void,
                (staging.dev_base as *mut u8).add(staging.x_scale_batch_off) as *mut c_void,
                (staging.dev_base as *mut u8).add(staging.y_f32_batch_off) as *mut c_void,
                out_rows as u32,
                in_cols as u32,
                nested_blocksize as u32,
                batch_size as u32,
            )?;
            self.synchronize()?;

            let y_src = staging.host_base.add(staging.y_f32_batch_off) as *const f32;
            ptr::copy_nonoverlapping(y_src, y_batch_f32.as_mut_ptr(), batch_size * out_rows);
        }
        Ok(())
    }

    /// 一次性将指定 NF4 专家权重驻留至 Radeon 880M 零拷贝 UMA 设备缓冲区，后续多批调用零权重拷贝
    #[allow(clippy::too_many_arguments)]
    pub fn upload_persistent_nf4_weights(
        &self,
        packed_nf4: &[u8],
        q_absmax: &[u8],
        nested_code: &[f32; 256],
        nested_absmax: &[f32],
        nested_offset: f32,
        out_rows: usize,
        in_cols: usize,
        nested_blocksize: usize,
    ) -> Result<RocmPersistentNf4Weights, String> {
        let packed_cap = align_up(packed_nf4.len(), 256);
        let q_absmax_cap = align_up(q_absmax.len().max(64), 256);
        let nested_code_cap = align_up(256 * 4, 256);
        let nested_abs_bytes = nested_absmax.len() * 4;
        let nested_abs_cap = align_up(nested_abs_bytes.max(64), 256);

        let mut off = 0usize;
        let packed_off = off; off += packed_cap;
        let q_absmax_off = off; off += q_absmax_cap;
        let nested_code_off = off; off += nested_code_cap;
        let nested_absmax_off = off; off += nested_abs_cap;

        let (host_base, dev_base) = self.alloc_zero_copy_buffer(off)?;
        unsafe {
            ptr::copy_nonoverlapping(packed_nf4.as_ptr(), host_base.add(packed_off), packed_nf4.len());
            ptr::copy_nonoverlapping(q_absmax.as_ptr(), host_base.add(q_absmax_off), q_absmax.len());
            ptr::copy_nonoverlapping(nested_code.as_ptr() as *const u8, host_base.add(nested_code_off), 256 * 4);
            if nested_abs_bytes > 0 {
                ptr::copy_nonoverlapping(
                    nested_absmax.as_ptr() as *const u8,
                    host_base.add(nested_absmax_off),
                    nested_abs_bytes,
                );
            }
        }
        Ok(RocmPersistentNf4Weights {
            host_base,
            dev_base,
            packed_off,
            q_absmax_off,
            nested_code_off,
            nested_absmax_off,
            nested_offset,
            out_rows,
            in_cols,
            nested_blocksize,
            hip_host_free: self.hip_host_free,
        })
    }

    /// 异步发射持久权重批量 NF4 LDS GEMM（仅量化写入激活、不拷贝权重、不立即 `hipDeviceSynchronize`，供批量异步图合并同步）
    pub fn enqueue_nf4_batched_gemm_persistent_async(
        &self,
        staging: &mut RocmNf4Staging,
        weights: &RocmPersistentNf4Weights,
        x_batch_f32: &[f32],
        batch_size: usize,
        quantize_activations: bool,
    ) -> Result<(), String> {
        if !self.is_nf4_batched_kernel_ready() {
            return Err("NF4 32-Token LDS Batched GEMM kernel 未加载".into());
        }
        if batch_size == 0 || batch_size > 32 || weights.in_cols % 64 != 0 {
            return Err("batch_size 必须位于 1..=32 且 in_cols 须为 64 倍数".into());
        }
        let nblk_per_row = weights.in_cols / 64;
        let x_u8_bytes = batch_size * weights.in_cols;
        let x_scale_bytes = batch_size * nblk_per_row * 4;
        let y_f32_bytes = batch_size * weights.out_rows * 4;
        if x_u8_bytes > staging.x_u8_batch_cap
            || x_scale_bytes > staging.x_scale_batch_cap
            || y_f32_bytes > staging.y_f32_batch_cap
        {
            return Err("持久化异步 GEMM 尺寸超出暂存区容量".into());
        }
        unsafe {
            if quantize_activations {
                let x_u8_dst = std::slice::from_raw_parts_mut(
                    staging.host_base.add(staging.x_u8_batch_off),
                    x_u8_bytes,
                );
                let x_sc_dst = std::slice::from_raw_parts_mut(
                    staging.host_base.add(staging.x_scale_batch_off) as *mut f32,
                    batch_size * nblk_per_row,
                );
                quantize_batch_f32_to_u8_block64(
                    &x_batch_f32[..batch_size * weights.in_cols],
                    x_u8_dst,
                    x_sc_dst,
                );
            }
            let db = weights.dev_base as *mut u8;
            self.launch_nf4_batched_gemm_lds(
                db.add(weights.packed_off) as *mut c_void,
                db.add(weights.q_absmax_off) as *mut c_void,
                db.add(weights.nested_code_off) as *mut c_void,
                db.add(weights.nested_absmax_off) as *mut c_void,
                weights.nested_offset,
                (staging.dev_base as *mut u8).add(staging.x_u8_batch_off) as *mut c_void,
                (staging.dev_base as *mut u8).add(staging.x_scale_batch_off) as *mut c_void,
                (staging.dev_base as *mut u8).add(staging.y_f32_batch_off) as *mut c_void,
                weights.out_rows as u32,
                weights.in_cols as u32,
                weights.nested_blocksize as u32,
                batch_size as u32,
            )
        }
    }

    pub fn read_nf4_batched_staging_y(
        &self,
        staging: &RocmNf4Staging,
        batch_size: usize,
        out_rows: usize,
        y_batch_f32: &mut [f32],
    ) -> Result<(), String> {
        let len = batch_size * out_rows;
        if len * 4 > staging.y_f32_batch_cap || y_batch_f32.len() < len {
            return Err("y_batch_f32 缓冲区长度不足".into());
        }
        unsafe {
            let y_src = staging.host_base.add(staging.y_f32_batch_off) as *const f32;
            ptr::copy_nonoverlapping(y_src, y_batch_f32.as_mut_ptr(), len);
        }
        Ok(())
    }

    /// 通过预分配 UMA 零拷贝暂存区执行单向量 NF4 双重量化 Wave32 GEMV (`f32 -> bf16 -> gfx1150 -> f32`)
    #[allow(clippy::too_many_arguments)]
    pub fn execute_nf4_gemv_f32(
        &self,
        staging: &mut RocmNf4Staging,
        packed_nf4: &[u8],
        q_absmax: &[u8],
        nested_code: &[f32; 256],
        nested_absmax: &[f32],
        nested_offset: f32,
        x_f32: &[f32],
        y_f32: &mut [f32],
        out_rows: usize,
        in_cols: usize,
        nested_blocksize: usize,
    ) -> Result<(), String> {
        if !self.is_nf4_kernel_ready() {
            return Err("NF4 Wave32 kernel 未加载".into());
        }
        let nested_abs_bytes = nested_absmax.len() * 4;
        if packed_nf4.len() > staging.packed_cap
            || q_absmax.len() > staging.q_absmax_cap
            || nested_abs_bytes > staging.nested_absmax_cap
            || in_cols * 2 > staging.x_bf16_cap
            || out_rows * 2 > staging.y_bf16_cap
        {
            return Err("NF4 算子尺寸超出预分配 UMA 暂存区容量".into());
        }

        unsafe {
            ptr::copy_nonoverlapping(
                packed_nf4.as_ptr(),
                staging.host_base.add(staging.packed_off),
                packed_nf4.len(),
            );
            ptr::copy_nonoverlapping(
                q_absmax.as_ptr(),
                staging.host_base.add(staging.q_absmax_off),
                q_absmax.len(),
            );
            ptr::copy_nonoverlapping(
                nested_code.as_ptr() as *const u8,
                staging.host_base.add(staging.nested_code_off),
                256 * 4,
            );
            if !nested_absmax.is_empty() {
                ptr::copy_nonoverlapping(
                    nested_absmax.as_ptr() as *const u8,
                    staging.host_base.add(staging.nested_absmax_off),
                    nested_abs_bytes,
                );
            }
            let x_dst = staging.host_base.add(staging.x_bf16_off) as *mut u16;
            for i in 0..in_cols {
                *x_dst.add(i) = f32_to_bf16_rne(x_f32[i]);
            }

            self.launch_nf4_gemv_wave32(
                (staging.dev_base as *mut u8).add(staging.packed_off) as *mut c_void,
                (staging.dev_base as *mut u8).add(staging.q_absmax_off) as *mut c_void,
                (staging.dev_base as *mut u8).add(staging.nested_code_off) as *mut c_void,
                (staging.dev_base as *mut u8).add(staging.nested_absmax_off) as *mut c_void,
                nested_offset,
                (staging.dev_base as *mut u8).add(staging.x_bf16_off) as *mut c_void,
                (staging.dev_base as *mut u8).add(staging.y_bf16_off) as *mut c_void,
                out_rows as u32,
                in_cols as u32,
                nested_blocksize as u32,
            )?;
            self.synchronize()?;

            let y_src = staging.host_base.add(staging.y_bf16_off) as *const u16;
            for i in 0..out_rows {
                y_f32[i] = bf16_to_f32(*y_src.add(i));
            }
        }
        Ok(())
    }
}

/// 预分配的 Radeon 880M (`gfx1150`) 零拷贝 UMA 暂存区，生命周期结束时自动释放
pub struct RocmNf4Staging {
    host_base: *mut u8,
    dev_base: *mut c_void,
    pub total_bytes: usize,
    packed_off: usize,
    packed_cap: usize,
    q_absmax_off: usize,
    q_absmax_cap: usize,
    nested_code_off: usize,
    nested_absmax_off: usize,
    nested_absmax_cap: usize,
    x_bf16_off: usize,
    x_bf16_cap: usize,
    y_bf16_off: usize,
    y_bf16_cap: usize,
    x_u8_batch_off: usize,
    x_u8_batch_cap: usize,
    x_scale_batch_off: usize,
    x_scale_batch_cap: usize,
    y_f32_batch_off: usize,
    y_f32_batch_cap: usize,
    hip_host_free: FnHipHostFree,
}

/// 将 `batch * in_cols` FP32 激活按 64 维分块量化为 `+128` 偏置 `u8` 与 `scale`，供 RDNA 3.5 `sdot4` LDS 批量内核直接消费
pub fn quantize_batch_f32_to_u8_block64(x_f32: &[f32], out_u8: &mut [u8], out_scales: &mut [f32]) {
    for (blk_idx, (src, dst)) in x_f32
        .chunks_exact(64)
        .zip(out_u8.chunks_exact_mut(64))
        .enumerate()
    {
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let scale = if amax > 1e-12 { amax / 127.0 } else { 0.0 };
        let inv = if amax > 1e-12 { 127.0 / amax } else { 0.0 };
        out_scales[blk_idx] = scale;
        for i in 0..64 {
            let q = (src[i] * inv).round().clamp(-127.0, 127.0) as i32;
            dst[i] = (q + 128) as u8;
        }
    }
}

unsafe impl Send for RocmNf4Staging {}
unsafe impl Sync for RocmNf4Staging {}

impl Drop for RocmNf4Staging {
    fn drop(&mut self) {
        if !self.host_base.is_null() {
            unsafe {
                let _ = (self.hip_host_free)(self.host_base as *mut c_void);
            }
        }
    }
}

/// 持久驻留 Radeon 880M UMA 设备指针的 NF4 专家权重包（消除每层/每 Token 重复 `memcpy`）
pub struct RocmPersistentNf4Weights {
    host_base: *mut u8,
    dev_base: *mut c_void,
    packed_off: usize,
    q_absmax_off: usize,
    nested_code_off: usize,
    nested_absmax_off: usize,
    nested_offset: f32,
    pub out_rows: usize,
    pub in_cols: usize,
    nested_blocksize: usize,
    hip_host_free: FnHipHostFree,
}

unsafe impl Send for RocmPersistentNf4Weights {}
unsafe impl Sync for RocmPersistentNf4Weights {}

impl Drop for RocmPersistentNf4Weights {
    fn drop(&mut self) {
        if !self.host_base.is_null() {
            unsafe {
                let _ = (self.hip_host_free)(self.host_base as *mut c_void);
            }
        }
    }
}

#[inline(always)]
fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

#[inline(always)]
fn f32_to_bf16_rne(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return 0x7fc0;
    }
    let lsb = (u >> 16) & 1;
    ((u.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

#[inline(always)]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// RAII 设备视图（优先 `hipMalloc` 专用 VRAM，回退 `hipHostRegister(MAPPED)`）
pub struct RocmZeroCopyView {
    aligned_host_ptr: *mut c_void,
    pub dev_ptr: *mut c_void,
    pub len: usize,
    pub is_device_vram: bool,
    hip_free: Option<FnHipFree>,
    hip_host_unregister: FnHipHostUnregister,
}

unsafe impl Send for RocmZeroCopyView {}
unsafe impl Sync for RocmZeroCopyView {}

impl Drop for RocmZeroCopyView {
    fn drop(&mut self) {
        if self.is_device_vram {
            if let Some(hf) = self.hip_free {
                if !self.dev_ptr.is_null() {
                    unsafe {
                        let _ = hf(self.dev_ptr);
                    }
                    self.dev_ptr = ptr::null_mut();
                }
            }
        } else if !self.aligned_host_ptr.is_null() {
            unsafe {
                let _ = (self.hip_host_unregister)(self.aligned_host_ptr);
            }
            self.aligned_host_ptr = ptr::null_mut();
        }
    }
}

/// 供长文本 Prefill 异步多算子合批使用的 VRAM 设备缓冲 + 非相干主机 staging 工作区
pub struct RocmPrefillArena {
    host_base: *mut u8,
    dev_base: *mut c_void,
    x_i8_off: usize,
    x_i8_cap: usize,
    x_sc_off: usize,
    x_sc_cap: usize,
    y_off: usize,
    pub y_cap: usize,
    pub uses_vram: bool,
    hip_free: Option<FnHipFree>,
    hip_memcpy: FnHipMemcpy,
    hip_memcpy_async: Option<FnHipMemcpyAsync>,
    hip_host_free: FnHipHostFree,
}

impl RocmPrefillArena {
    /// 读取 `y_slot_off` 处 `len` 个 FP32 输出
    pub fn read_y_slot(&self, y_slot_off: usize, out: &mut [f32]) -> Result<(), String> {
        let bytes = out.len() * 4;
        if y_slot_off + bytes > self.y_cap {
            return Err("read_y_slot 越界".into());
        }
        unsafe {
            if self.uses_vram {
                let src = (self.dev_base as *mut u8).add(self.y_off + y_slot_off) as *const c_void;
                let rc = (self.hip_memcpy)(
                    out.as_mut_ptr() as *mut c_void,
                    src,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                );
                if rc != HIP_SUCCESS {
                    return Err(format!("hipMemcpy(y_slot D2H) 失败 (code={rc})"));
                }
            } else {
                ptr::copy_nonoverlapping(
                    self.host_base.add(self.y_off + y_slot_off) as *const f32,
                    out.as_mut_ptr(),
                    out.len(),
                );
            }
        }
        Ok(())
    }
}

unsafe impl Send for RocmPrefillArena {}
unsafe impl Sync for RocmPrefillArena {}

impl Drop for RocmPrefillArena {
    fn drop(&mut self) {
        if self.uses_vram {
            if let Some(hf) = self.hip_free {
                if !self.dev_base.is_null() {
                    unsafe {
                        let _ = hf(self.dev_base);
                    }
                    self.dev_base = ptr::null_mut();
                }
            }
        }
        if !self.host_base.is_null() {
            unsafe {
                let _ = (self.hip_host_free)(self.host_base as *mut c_void);
            }
            self.host_base = ptr::null_mut();
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn quantize_batch_f32_to_i8_block64_avx512(
    x_f32: &[f32],
    out_i8: &mut [i8],
    out_scales: &mut [f32],
) {
    use std::arch::x86_64::*;
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let vmin = _mm512_set1_ps(-127.0);
    let vmax = _mm512_set1_ps(127.0);
    let nblk = (x_f32.len() / 64).min(out_i8.len() / 64).min(out_scales.len());
    for b in 0..nblk {
        let sp = x_f32.as_ptr().add(b * 64);
        let dp = out_i8.as_mut_ptr().add(b * 64);
        let v0 = _mm512_loadu_ps(sp);
        let v1 = _mm512_loadu_ps(sp.add(16));
        let v2 = _mm512_loadu_ps(sp.add(32));
        let v3 = _mm512_loadu_ps(sp.add(48));

        let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
        let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
        let a2 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v2), abs_mask));
        let a3 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v3), abs_mask));
        let m01 = _mm512_max_ps(a0, a1);
        let m23 = _mm512_max_ps(a2, a3);
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(m01, m23));
        if amax > 1e-12 {
            *out_scales.get_unchecked_mut(b) = amax * (1.0 / 127.0);
            let inv = _mm512_set1_ps(127.0 / amax);
            let q0 = _mm512_cvtps_epi32(_mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(v0, inv), vmax), vmin));
            let q1 = _mm512_cvtps_epi32(_mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(v1, inv), vmax), vmin));
            let q2 = _mm512_cvtps_epi32(_mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(v2, inv), vmax), vmin));
            let q3 = _mm512_cvtps_epi32(_mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(v3, inv), vmax), vmin));
            _mm_storeu_si128(dp as *mut __m128i, _mm512_cvtepi32_epi8(q0));
            _mm_storeu_si128(dp.add(16) as *mut __m128i, _mm512_cvtepi32_epi8(q1));
            _mm_storeu_si128(dp.add(32) as *mut __m128i, _mm512_cvtepi32_epi8(q2));
            _mm_storeu_si128(dp.add(48) as *mut __m128i, _mm512_cvtepi32_epi8(q3));
        } else {
            *out_scales.get_unchecked_mut(b) = 0.0;
            ptr::write_bytes(dp, 0, 64);
        }
    }
}

/// 将 `batch * in_cols` FP32 激活按 64 维分块量化为有符号 `i8`（匹配 RDNA 3.5 WMMA A 片段布局）
pub fn quantize_batch_f32_to_i8_block64(x_f32: &[f32], out_i8: &mut [i8], out_scales: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
    {
        unsafe {
            quantize_batch_f32_to_i8_block64_avx512(x_f32, out_i8, out_scales);
        }
        return;
    }
    for (blk_idx, (src, dst)) in x_f32
        .chunks_exact(64)
        .zip(out_i8.chunks_exact_mut(64))
        .enumerate()
    {
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let scale = if amax > 1e-12 { amax / 127.0 } else { 0.0 };
        let inv = if amax > 1e-12 { 127.0 / amax } else { 0.0 };
        out_scales[blk_idx] = scale;
        for i in 0..64 {
            dst[i] = (src[i] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

impl Drop for RocmDriverContext {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                let _ = (self.hip_stream_destroy)(self.stream);
                self.stream = ptr::null_mut();
            }
            if !self.module.is_null() {
                if let Some(unload) = self.hip_module_unload {
                    let _ = unload(self.module);
                }
                self.module = ptr::null_mut();
            }
            #[cfg(target_os = "windows")]
            if !self.dll_handle.is_null() {
                let _ = qwen4_hal_win32::FreeLibrary(self.dll_handle);
                self.dll_handle = ptr::null_mut();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bf16_rne_roundtrip_and_align() {
        assert_eq!(align_up(1, 256), 256);
        assert_eq!(align_up(256, 256), 256);
        assert_eq!(align_up(257, 256), 512);
        for &v in &[0.0f32, 1.0, -1.5, 3.140625, -42.25] {
            let b = f32_to_bf16_rne(v);
            let back = bf16_to_f32(b);
            assert!((back - v).abs() < 1e-2, "v={v}, back={back}");
        }
    }

    #[test]
    fn test_quantize_batch_u8_block64_roundtrip() {
        let mut x = vec![0.0f32; 128];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) - 64.0) * 0.05;
        }
        let mut q = vec![0u8; 128];
        let mut sc = vec![0.0f32; 2];
        quantize_batch_f32_to_u8_block64(&x, &mut q, &mut sc);
        for blk in 0..2 {
            assert!(sc[blk] > 0.0);
            for i in 0..64 {
                let rec = (q[blk * 64 + i] as i32 - 128) as f32 * sc[blk];
                assert!((rec - x[blk * 64 + i]).abs() < 0.03);
            }
        }
    }

    #[test]
    fn test_vram_view_and_prefill_arena_roundtrip() {
        let Ok(ctx) = RocmDriverContext::try_initialize(0) else {
            return; // skip cleanly on hosts without ROCm GPU
        };
        let payload: Vec<u8> = (0..4096).map(|i| (i & 0xff) as u8).collect();
        let view = ctx.upload_vram_view(&payload).expect("upload_vram_view failed");
        assert!(!view.dev_ptr.is_null());
        assert_eq!(view.len, payload.len());
        let mut arena = ctx
            .alloc_prefill_arena(64, 256, 256 * 1024)
            .expect("alloc_prefill_arena failed");
        let x: Vec<f32> = (0..(64 * 256)).map(|i| ((i as f32) * 0.01).sin()).collect();
        ctx.stage_wmma_activations(&mut arena, &x, 64, 256)
            .expect("stage_wmma_activations failed");
        ctx.synchronize().expect("synchronize failed");
        drop(arena);
        drop(view);
    }
}
