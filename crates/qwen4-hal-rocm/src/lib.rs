//! AMD ROCm HIP 裸金属驱动直调层（动态加载 Windows `amdhip64_7.dll` / `amdhip64.dll`，零编译期 SDK 强耦合）。
//!
//! 针对 **AMD Ryzen AI 9 H 365 + Radeon 880M (`gfx1150`)** 的三项硬件级直通优化：
//! 1. **APU 统一内存零拷贝映射 (`hipHostMallocMapped | hipHostMallocCoherent`)**：
//!    Zen 5 CPU 与 Radeon 880M 共享同一物理 LPDDR5x 内存控制器。通过 `hipHostRegister` / `hipHostMalloc`，
//!    GPU Wave32 线程束通过 `hipHostGetDevicePointer` 直接读取主机内存中的权重与激活，**零 `hipMemcpy` PCIe 搬运开销**。
//! 2. **双轨 `.hsaco` 加载 + `hiprtc` 在线即时编译 (`--gpu-architecture=gfx1150`)**：
//!    优先加载预编译的 `gfx1150_qwen4.hsaco` 机器码；若不存在则自动调用 `hiprtc64_*.dll` 在线编译 `gfx1150_qwen4.hip`。
//! 3. **非阻塞异步流 (`hipStreamNonBlocking`)**：允许 GPU 执行 Dense / GDN 投影的同时，Zen 5 P-Core 并行执行路由器或 NVMe IOCP 预取。

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Mutex};

pub type HipError = c_int;
pub type HipStream = *mut c_void;
pub type HipModule = *mut c_void;
pub type HipFunction = *mut c_void;

pub const HIP_SUCCESS: HipError = 0;
pub const HIP_HOST_MALLOC_DEFAULT: c_uint = 0x00;
pub const HIP_HOST_MALLOC_PORTABLE: c_uint = 0x01;
pub const HIP_HOST_MALLOC_MAPPED: c_uint = 0x02;
pub const HIP_HOST_MALLOC_WRITE_COMBINED: c_uint = 0x04;
pub const HIP_HOST_MALLOC_COHERENT: c_uint = 0x4000_0000;
pub const HIP_HOST_MALLOC_NONCOHERENT: c_uint = 0x8000_0000;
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

/// Reference-counted HIP DLL lifetime & page-aligned registration table so RAII buffers/views
/// never invoke unloaded `amdhip64_*.dll` pointers or prematurely unregister shared 4 KiB pages.
struct HipRuntimeKeepAlive {
    #[cfg(target_os = "windows")]
    dll_handle: qwen4_hal_win32::HMODULE,
    hip_host_unregister: FnHipHostUnregister,
    registered_regions: Mutex<HashMap<(usize, usize), (usize, *mut c_void)>>,
}

unsafe impl Send for HipRuntimeKeepAlive {}
unsafe impl Sync for HipRuntimeKeepAlive {}

impl HipRuntimeKeepAlive {
    /// Reuse an existing region that strictly contains `[aligned_start, aligned_start + aligned_len)`
    /// (incrementing its refcount), or reject partial overlaps that would let one `Drop` unmap
    /// pages still backing another active view.
    fn acquire_existing_or_check_overlap(
        map: &mut HashMap<(usize, usize), (usize, *mut c_void)>,
        aligned_start: usize,
        aligned_len: usize,
    ) -> Result<Option<(usize, usize, *mut c_void)>, String> {
        let aligned_end = aligned_start
            .checked_add(aligned_len)
            .ok_or_else(|| "aligned slice end overflow".to_string())?;
        let mut found_containing: Option<(usize, usize)> = None;
        for &(reg_start, reg_len) in map.keys() {
            let reg_end = reg_start.saturating_add(reg_len);
            if reg_start <= aligned_start && reg_end >= aligned_end {
                found_containing = Some((reg_start, reg_len));
                break;
            }
            if reg_start < aligned_end && aligned_start < reg_end {
                return Err(format!(
                    "overlapping partial HIP host registration range: new=[{aligned_start:#x}..{aligned_end:#x}) vs existing=[{reg_start:#x}..{reg_end:#x})"
                ));
            }
        }
        if let Some(key) = found_containing {
            let entry = map.get_mut(&key).unwrap();
            entry.0 += 1;
            return Ok(Some((key.0, key.1, entry.1)));
        }
        Ok(None)
    }

    fn unregister_counted(&self, aligned_addr: usize, aligned_len: usize) {
        if aligned_addr == 0 || aligned_len == 0 {
            return;
        }
        let should_unreg = if let Ok(mut map) = self.registered_regions.lock() {
            if let Some(entry) = map.get_mut(&(aligned_addr, aligned_len)) {
                if entry.0 > 1 {
                    entry.0 -= 1;
                    false
                } else {
                    map.remove(&(aligned_addr, aligned_len));
                    true
                }
            } else {
                true
            }
        } else {
            true
        };
        if should_unreg {
            unsafe {
                let _ = (self.hip_host_unregister)(aligned_addr as *mut c_void);
            }
        }
    }
}

impl Drop for HipRuntimeKeepAlive {
    fn drop(&mut self) {
        if let Ok(mut map) = self.registered_regions.lock() {
            for (&(addr, _), _) in map.iter() {
                unsafe {
                    let _ = (self.hip_host_unregister)(addr as *mut c_void);
                }
            }
            map.clear();
        }
        #[cfg(target_os = "windows")]
        if !self.dll_handle.is_null() {
            unsafe {
                let _ = qwen4_hal_win32::FreeLibrary(self.dll_handle);
            }
            self.dll_handle = ptr::null_mut();
        }
    }
}

pub struct RocmDriverContext {
    pub identity: RocmDeviceIdentity,
    keepalive: Arc<HipRuntimeKeepAlive>,
    stream: HipStream,
    module: HipModule,
    pub fn_nf4_gemv: Option<HipFunction>,
    pub fn_nf4_batched_gemm: Option<HipFunction>,
    pub fn_gdn_step: Option<HipFunction>,
    pub fn_nf4_wmma_prefill: Option<HipFunction>,
    pub fn_q4_dense_wmma_prefill: Option<HipFunction>,
    pub fn_gguf_q8_0_wmma_prefill: Option<HipFunction>,
    pub fn_gguf_q4_k_wmma_prefill: Option<HipFunction>,
    pub fn_gguf_q5_k_wmma_prefill: Option<HipFunction>,
    pub fn_gguf_q6_k_wmma_prefill: Option<HipFunction>,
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

            let keepalive = Arc::new(HipRuntimeKeepAlive {
                dll_handle: loaded_mod,
                hip_host_unregister,
                registered_regions: Mutex::new(HashMap::new()),
            });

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
                keepalive,
                stream,
                module: ptr::null_mut(),
                fn_nf4_gemv: None,
                fn_nf4_batched_gemm: None,
                fn_gdn_step: None,
                fn_nf4_wmma_prefill: None,
                fn_q4_dense_wmma_prefill: None,
                fn_gguf_q8_0_wmma_prefill: None,
                fn_gguf_q4_k_wmma_prefill: None,
                fn_gguf_q5_k_wmma_prefill: None,
                fn_gguf_q6_k_wmma_prefill: None,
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
                if !self.stream.is_null() {
                    let _ = (self.hip_stream_sync)(self.stream);
                }
                self.fn_nf4_gemv = None;
                self.fn_nf4_batched_gemm = None;
                self.fn_gdn_step = None;
                self.fn_nf4_wmma_prefill = None;
                self.fn_q4_dense_wmma_prefill = None;
                self.fn_gguf_q8_0_wmma_prefill = None;
                self.fn_gguf_q4_k_wmma_prefill = None;
                self.fn_gguf_q5_k_wmma_prefill = None;
                self.fn_gguf_q6_k_wmma_prefill = None;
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

            let mut f_gguf_q8_0_wmma: HipFunction = ptr::null_mut();
            if (self.hip_module_get_function)(
                &mut f_gguf_q8_0_wmma,
                module,
                b"qwen4_gguf_q8_0_wmma_prefill_gfx1150\0".as_ptr() as *const c_char,
            ) == HIP_SUCCESS
            {
                self.fn_gguf_q8_0_wmma_prefill = Some(f_gguf_q8_0_wmma);
            }

            let mut f_gguf_q4_k_wmma: HipFunction = ptr::null_mut();
            if (self.hip_module_get_function)(
                &mut f_gguf_q4_k_wmma,
                module,
                b"qwen4_gguf_q4_k_wmma_prefill_gfx1150\0".as_ptr() as *const c_char,
            ) == HIP_SUCCESS
            {
                self.fn_gguf_q4_k_wmma_prefill = Some(f_gguf_q4_k_wmma);
            }

            let mut f_gguf_q5_k_wmma: HipFunction = ptr::null_mut();
            if (self.hip_module_get_function)(
                &mut f_gguf_q5_k_wmma,
                module,
                b"qwen4_gguf_q5_k_wmma_prefill_gfx1150\0".as_ptr() as *const c_char,
            ) == HIP_SUCCESS
            {
                self.fn_gguf_q5_k_wmma_prefill = Some(f_gguf_q5_k_wmma);
            }

            let mut f_gguf_q6_k_wmma: HipFunction = ptr::null_mut();
            if (self.hip_module_get_function)(
                &mut f_gguf_q6_k_wmma,
                module,
                b"qwen4_gguf_q6_k_wmma_prefill_gfx1150\0".as_ptr() as *const c_char,
            ) == HIP_SUCCESS
            {
                self.fn_gguf_q6_k_wmma_prefill = Some(f_gguf_q6_k_wmma);
            }
        }
        Ok(())
    }

    pub fn is_wmma_prefill_ready(&self) -> bool {
        self.fn_nf4_wmma_prefill.is_some() && self.fn_q4_dense_wmma_prefill.is_some()
    }

    pub fn is_gguf_wmma_prefill_ready(&self) -> bool {
        self.fn_gguf_q8_0_wmma_prefill.is_some()
            || self.fn_gguf_q4_k_wmma_prefill.is_some()
            || self.fn_gguf_q5_k_wmma_prefill.is_some()
            || self.fn_gguf_q6_k_wmma_prefill.is_some()
    }

    #[inline]
    pub fn stream(&self) -> HipStream {
        self.stream
    }

    /// 零拷贝注册既有主机内存页（自动 4 KiB 页对齐与引用计数）并返回 RAII 视图与精确设备偏移指针
    pub fn register_zero_copy_view(&self, slice: &[u8]) -> Result<RocmZeroCopyView, String> {
        if slice.is_empty() {
            return Err("empty slice cannot be registered".into());
        }
        let orig_addr = slice.as_ptr() as usize;
        let orig_end = orig_addr
            .checked_add(slice.len())
            .ok_or_else(|| "slice address overflow".to_string())?;
        let aligned_start = orig_addr & !4095usize;
        let aligned_end = orig_end
            .checked_add(4095usize)
            .ok_or_else(|| "aligned slice end overflow".to_string())?
            & !4095usize;
        let aligned_len = aligned_end - aligned_start;

        let (reg_start, reg_len, dev_aligned) = {
            let mut map = self
                .keepalive
                .registered_regions
                .lock()
                .map_err(|_| "HIP region registry mutex poisoned".to_string())?;
            if let Some(existing) =
                HipRuntimeKeepAlive::acquire_existing_or_check_overlap(
                    &mut map,
                    aligned_start,
                    aligned_len,
                )?
            {
                existing
            } else {
                let dptr = self.register_zero_copy_region(aligned_start as *const u8, aligned_len)?;
                map.insert((aligned_start, aligned_len), (1, dptr));
                (aligned_start, aligned_len, dptr)
            }
        };
        let offset = orig_addr - reg_start;
        let dev_ptr = unsafe { (dev_aligned as *mut u8).add(offset) as *mut c_void };
        Ok(RocmZeroCopyView {
            aligned_host_addr: reg_start,
            aligned_len: reg_len,
            dev_ptr,
            len: slice.len(),
            is_device_vram: false,
            hip_free: None,
            keepalive: Arc::clone(&self.keepalive),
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
            aligned_host_addr: 0,
            aligned_len: 0,
            dev_ptr,
            len: slice.len(),
            is_device_vram: true,
            hip_free: Some(self.hip_free),
            keepalive: Arc::clone(&self.keepalive),
        })
    }

    /// 预分配供 WMMA Prefill 异步多算子合批使用的 VRAM 设备缓冲 + 非相干主机 staging 工作区
    pub fn alloc_prefill_arena(
        &self,
        max_batch: usize,
        max_in_cols: usize,
        y_arena_bytes: usize,
    ) -> Result<RocmPrefillArena, String> {
        const EXPERT_W_CAP: usize = 4 * 1024 * 1024;
        let b = max_batch.max(32);
        let x_i8_cap = align_up(b * max_in_cols, 256);
        let x_sc_cap = align_up(b * ((max_in_cols / 32) + 1) * 4, 256);
        let y_cap = align_up(y_arena_bytes.max(4 * 1024 * 1024), 256);

        let x_i8_off = 0usize;
        let x_sc_off = x_i8_off + x_i8_cap;
        let host_x_bytes = x_sc_off + x_sc_cap;
        let y_off = host_x_bytes;
        let expert_w_off = y_off + y_cap;
        let total = expert_w_off + EXPERT_W_CAP;

        let mut dev_vram: *mut c_void = ptr::null_mut();
        let rc_vram = unsafe { (self.hip_malloc)(&mut dev_vram, total) };
        if rc_vram == HIP_SUCCESS && !dev_vram.is_null() {
            let mut host_ptr: *mut c_void = ptr::null_mut();
            let mut rc_h = unsafe {
                (self.hip_host_malloc)(
                    &mut host_ptr,
                    host_x_bytes,
                    HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT,
                )
            };
            if rc_h != HIP_SUCCESS || host_ptr.is_null() {
                rc_h = unsafe {
                    (self.hip_host_malloc)(
                        &mut host_ptr,
                        host_x_bytes,
                        HIP_HOST_MALLOC_DEFAULT,
                    )
                };
            }
            if rc_h == HIP_SUCCESS && !host_ptr.is_null() {
                let mut y_stage_ptr: *mut c_void = ptr::null_mut();
                let rc_ys = unsafe {
                    (self.hip_host_malloc)(
                        &mut y_stage_ptr,
                        y_cap,
                        HIP_HOST_MALLOC_DEFAULT, // cacheable pinned host RAM for D2H staging
                    )
                };
                let (ys_p, ys_c) = if rc_ys == HIP_SUCCESS && !y_stage_ptr.is_null() {
                    (y_stage_ptr as *mut u8, y_cap)
                } else {
                    (ptr::null_mut(), 0usize)
                };
                return Ok(RocmPrefillArena {
                    host_base: host_ptr as *mut u8,
                    dev_base: dev_vram,
                    x_i8_off,
                    x_i8_cap,
                    x_sc_off,
                    x_sc_cap,
                    y_off,
                    y_cap,
                    expert_w_off,
                    expert_w_cap: EXPERT_W_CAP,
                    y_stage_ptr: ys_p,
                    y_stage_cap: ys_c,
                    uses_vram: true,
                    hip_free: Some(self.hip_free),
                    hip_memcpy: self.hip_memcpy,
                    hip_memcpy_async: self.hip_memcpy_async,
                    hip_host_free: self.hip_host_free,
                    keepalive: Arc::clone(&self.keepalive),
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
            expert_w_off,
            expert_w_cap: EXPERT_W_CAP,
            y_stage_ptr: ptr::null_mut(),
            y_stage_cap: 0,
            uses_vram: false,
            hip_free: None,
            hip_memcpy: self.hip_memcpy,
            hip_memcpy_async: self.hip_memcpy_async,
            hip_host_free: self.hip_host_free,
            keepalive: Arc::clone(&self.keepalive),
        })
    }

    /// Parallelized activation staging helper (zero crate coupling via `par_for` callback).
    pub fn stage_wmma_activations_with<F>(
        &self,
        arena: &mut RocmPrefillArena,
        x_f32_batch: &[f32],
        batch_size: usize,
        in_cols: usize,
        par_for: F,
    ) -> Result<(), String>
    where
        F: FnOnce(usize, &(dyn Fn(usize, usize) + Sync)),
    {
        if batch_size < 32 {
            return self.stage_wmma_activations(arena, x_f32_batch, batch_size, in_cols);
        }
        if in_cols == 0 || in_cols % 64 != 0 {
            return Err("WMMA 激活 in_cols 必须为 64 正整数倍".into());
        }
        let nblk = in_cols / 64;
        let xi_bytes = batch_size
            .checked_mul(in_cols)
            .ok_or_else(|| "WMMA xi_bytes overflow".to_string())?;
        if x_f32_batch.len() < xi_bytes {
            return Err("WMMA x_f32_batch 切片长度不足".into());
        }
        let sc_floats = batch_size * nblk;
        let sc_bytes = sc_floats * 4;
        if xi_bytes > arena.x_i8_cap || sc_bytes > arena.x_sc_cap {
            return Err("WMMA 激活尺寸超出 RocmPrefillArena 容量".into());
        }
        let x_src_addr = x_f32_batch.as_ptr() as usize;
        let x_dst_addr = unsafe { arena.host_base.add(arena.x_i8_off) as usize };
        let s_dst_addr = unsafe { arena.host_base.add(arena.x_sc_off) as usize };
        let work = move |r0: usize, r1: usize| {
            let n = r1 - r0;
            if n == 0 {
                return;
            }
            unsafe {
                let xs = std::slice::from_raw_parts(
                    (x_src_addr as *const f32).add(r0 * in_cols),
                    n * in_cols,
                );
                let xd = std::slice::from_raw_parts_mut(
                    (x_dst_addr as *mut i8).add(r0 * in_cols),
                    n * in_cols,
                );
                let sd = std::slice::from_raw_parts_mut(
                    (s_dst_addr as *mut f32).add(r0 * nblk),
                    n * nblk,
                );
                quantize_batch_f32_to_i8_block64(xs, xd, sd);
            }
        };
        par_for(batch_size, &work);
        if arena.uses_vram {
            unsafe {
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

    /// 将 `batch * in_cols` FP32 激活按 64 维分块量化为有符号 `i8` 并写入 `RocmPrefillArena`
    /// （VRAM 模式下经 `hipMemcpyAsync` 冲刷至专用显存）
    pub fn stage_wmma_activations(
        &self,
        arena: &mut RocmPrefillArena,
        x_f32_batch: &[f32],
        batch_size: usize,
        in_cols: usize,
    ) -> Result<(), String> {
        if in_cols == 0 || in_cols % 64 != 0 {
            return Err("WMMA 激活 in_cols 必须为 64 正整数倍".into());
        }
        let nblk = in_cols / 64;
        let xi_bytes = batch_size
            .checked_mul(in_cols)
            .ok_or_else(|| "WMMA xi_bytes overflow".to_string())?;
        if x_f32_batch.len() < xi_bytes {
            return Err("WMMA x_f32_batch 切片长度不足".into());
        }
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

    /// Parallelized block-32 activation staging helper matching CPU `QuantActBlockQ8_32`.
    pub fn stage_wmma_activations_q8_32_with<F>(
        &self,
        arena: &mut RocmPrefillArena,
        x_f32_batch: &[f32],
        batch_size: usize,
        in_cols: usize,
        par_for: F,
    ) -> Result<(), String>
    where
        F: FnOnce(usize, &(dyn Fn(usize, usize) + Sync)),
    {
        if batch_size < 32 {
            return self.stage_wmma_activations_q8_32(arena, x_f32_batch, batch_size, in_cols);
        }
        if in_cols == 0 || in_cols % 32 != 0 {
            return Err("WMMA Q8_32 激活 in_cols 必须为 32 正整数倍".into());
        }
        let nblk = in_cols / 32;
        let xi_bytes = batch_size
            .checked_mul(in_cols)
            .ok_or_else(|| "WMMA Q8_32 xi_bytes overflow".to_string())?;
        if x_f32_batch.len() < xi_bytes {
            return Err("WMMA Q8_32 x_f32_batch 切片长度不足".into());
        }
        let sc_floats = batch_size * nblk;
        let sc_bytes = sc_floats * 4;
        if xi_bytes > arena.x_i8_cap || sc_bytes > arena.x_sc_cap {
            return Err("WMMA Q8_32 激活尺寸超出 RocmPrefillArena 容量".into());
        }
        let x_src_addr = x_f32_batch.as_ptr() as usize;
        let x_dst_addr = unsafe { arena.host_base.add(arena.x_i8_off) as usize };
        let s_dst_addr = unsafe { arena.host_base.add(arena.x_sc_off) as usize };
        let work = move |r0: usize, r1: usize| {
            let n = r1 - r0;
            if n == 0 {
                return;
            }
            unsafe {
                let xs = std::slice::from_raw_parts(
                    (x_src_addr as *const f32).add(r0 * in_cols),
                    n * in_cols,
                );
                let xd = std::slice::from_raw_parts_mut(
                    (x_dst_addr as *mut i8).add(r0 * in_cols),
                    n * in_cols,
                );
                let sd = std::slice::from_raw_parts_mut(
                    (s_dst_addr as *mut f32).add(r0 * nblk),
                    n * nblk,
                );
                quantize_batch_f32_to_i8_block32(xs, xd, sd);
            }
        };
        par_for(batch_size, &work);
        if arena.uses_vram {
            unsafe {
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

    /// Quantize `batch * in_cols` FP32 activations in 32-element blocks matching CPU `QuantActBlockQ8_32`.
    pub fn stage_wmma_activations_q8_32(
        &self,
        arena: &mut RocmPrefillArena,
        x_f32_batch: &[f32],
        batch_size: usize,
        in_cols: usize,
    ) -> Result<(), String> {
        if in_cols == 0 || in_cols % 32 != 0 {
            return Err("WMMA Q8_32 激活 in_cols 必须为 32 正整数倍".into());
        }
        let nblk = in_cols / 32;
        let xi_bytes = batch_size
            .checked_mul(in_cols)
            .ok_or_else(|| "WMMA Q8_32 xi_bytes overflow".to_string())?;
        if x_f32_batch.len() < xi_bytes {
            return Err("WMMA Q8_32 x_f32_batch 切片长度不足".into());
        }
        let sc_floats = batch_size * nblk;
        let sc_bytes = sc_floats * 4;
        if xi_bytes > arena.x_i8_cap || sc_bytes > arena.x_sc_cap {
            return Err("WMMA Q8_32 激活尺寸超出 RocmPrefillArena 容量".into());
        }
        unsafe {
            let x_dst = std::slice::from_raw_parts_mut(arena.host_base.add(arena.x_i8_off) as *mut i8, xi_bytes);
            let s_dst = std::slice::from_raw_parts_mut(arena.host_base.add(arena.x_sc_off) as *mut f32, sc_floats);
            quantize_batch_f32_to_i8_block32(&x_f32_batch[..xi_bytes], x_dst, s_dst);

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

    /// 异步发射 RDNA 3.5 原生 WMMA GGUF Q8_0 稠密 Prefill 内核（零拷贝直读 raw 34B/32-elem Q8_0）
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gguf_q8_0_wmma_prefill_async(
        &self,
        dev_q8_data: *mut c_void,
        arena: &RocmPrefillArena,
        y_slot_off: usize,
        out_rows: u32,
        in_cols: u32,
        batch_size: u32,
    ) -> Result<(), String> {
        let func = self
            .fn_gguf_q8_0_wmma_prefill
            .ok_or("qwen4_gguf_q8_0_wmma_prefill_gfx1150 kernel 未加载")?;
        let y_bytes = (batch_size as usize) * (out_rows as usize) * 4;
        if y_slot_off + y_bytes > arena.y_cap {
            return Err("GGUF Q8_0 WMMA 输出槽位超出 RocmPrefillArena 容量".into());
        }
        let mut p0 = dev_q8_data;
        let mut p1 = (arena.dev_base as *mut u8).add(arena.x_i8_off) as *mut c_void;
        let mut p2 = (arena.dev_base as *mut u8).add(arena.x_sc_off) as *mut c_void;
        let mut p3 = (arena.dev_base as *mut u8).add(arena.y_off + y_slot_off) as *mut c_void;
        let mut p4 = out_rows;
        let mut p5 = in_cols;
        let mut p6 = batch_size;

        let mut params: [*mut c_void; 7] = [
            (&mut p0 as *mut *mut c_void) as *mut c_void,
            (&mut p1 as *mut *mut c_void) as *mut c_void,
            (&mut p2 as *mut *mut c_void) as *mut c_void,
            (&mut p3 as *mut *mut c_void) as *mut c_void,
            (&mut p4 as *mut u32) as *mut c_void,
            (&mut p5 as *mut u32) as *mut c_void,
            (&mut p6 as *mut u32) as *mut c_void,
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
            return Err(format!("hipModuleLaunchKernel(gguf_q8_0_wmma_prefill) 失败 (code={rc})"));
        }
        Ok(())
    }

    /// 异步发射 RDNA 3.5 原生 WMMA GGUF Q4_K 稠密 Prefill 内核（零拷贝直读 raw 144B/256-elem Q4_K）
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gguf_q4_k_wmma_prefill_async(
        &self,
        dev_q4k_data: *mut c_void,
        arena: &RocmPrefillArena,
        y_slot_off: usize,
        out_rows: u32,
        in_cols: u32,
        batch_size: u32,
    ) -> Result<(), String> {
        let func = self
            .fn_gguf_q4_k_wmma_prefill
            .ok_or("qwen4_gguf_q4_k_wmma_prefill_gfx1150 kernel 未加载")?;
        let y_bytes = (batch_size as usize) * (out_rows as usize) * 4;
        if y_slot_off + y_bytes > arena.y_cap {
            return Err("GGUF Q4_K WMMA 输出槽位超出 RocmPrefillArena 容量".into());
        }
        let mut p0 = dev_q4k_data;
        let mut p1 = (arena.dev_base as *mut u8).add(arena.x_i8_off) as *mut c_void;
        let mut p2 = (arena.dev_base as *mut u8).add(arena.x_sc_off) as *mut c_void;
        let mut p3 = (arena.dev_base as *mut u8).add(arena.y_off + y_slot_off) as *mut c_void;
        let mut p4 = out_rows;
        let mut p5 = in_cols;
        let mut p6 = batch_size;

        let mut params: [*mut c_void; 7] = [
            (&mut p0 as *mut *mut c_void) as *mut c_void,
            (&mut p1 as *mut *mut c_void) as *mut c_void,
            (&mut p2 as *mut *mut c_void) as *mut c_void,
            (&mut p3 as *mut *mut c_void) as *mut c_void,
            (&mut p4 as *mut u32) as *mut c_void,
            (&mut p5 as *mut u32) as *mut c_void,
            (&mut p6 as *mut u32) as *mut c_void,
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
            return Err(format!("hipModuleLaunchKernel(gguf_q4_k_wmma_prefill) 失败 (code={rc})"));
        }
        Ok(())
    }

    /// 异步发射 RDNA 3.5 原生 WMMA GGUF Q5_K 稠密 Prefill 内核（零拷贝直读 raw 176B/256-elem Q5_K）
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gguf_q5_k_wmma_prefill_async(
        &self,
        dev_q5k_data: *mut c_void,
        arena: &RocmPrefillArena,
        y_slot_off: usize,
        out_rows: u32,
        in_cols: u32,
        batch_size: u32,
    ) -> Result<(), String> {
        let func = self
            .fn_gguf_q5_k_wmma_prefill
            .ok_or("qwen4_gguf_q5_k_wmma_prefill_gfx1150 kernel 未加载")?;
        let y_bytes = (batch_size as usize) * (out_rows as usize) * 4;
        if y_slot_off + y_bytes > arena.y_cap {
            return Err("GGUF Q5_K WMMA 输出槽位超出 RocmPrefillArena 容量".into());
        }
        let mut p0 = dev_q5k_data;
        let mut p1 = (arena.dev_base as *mut u8).add(arena.x_i8_off) as *mut c_void;
        let mut p2 = (arena.dev_base as *mut u8).add(arena.x_sc_off) as *mut c_void;
        let mut p3 = (arena.dev_base as *mut u8).add(arena.y_off + y_slot_off) as *mut c_void;
        let mut p4 = out_rows;
        let mut p5 = in_cols;
        let mut p6 = batch_size;

        let mut params: [*mut c_void; 7] = [
            (&mut p0 as *mut *mut c_void) as *mut c_void,
            (&mut p1 as *mut *mut c_void) as *mut c_void,
            (&mut p2 as *mut *mut c_void) as *mut c_void,
            (&mut p3 as *mut *mut c_void) as *mut c_void,
            (&mut p4 as *mut u32) as *mut c_void,
            (&mut p5 as *mut u32) as *mut c_void,
            (&mut p6 as *mut u32) as *mut c_void,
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
            return Err(format!("hipModuleLaunchKernel(gguf_q5_k_wmma_prefill) 失败 (code={rc})"));
        }
        Ok(())
    }

    /// 异步发射 RDNA 3.5 原生 WMMA GGUF Q6_K 稠密 Prefill 内核（零拷贝直读 raw 210B/256-elem Q6_K）
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gguf_q6_k_wmma_prefill_async(
        &self,
        dev_q6k_data: *mut c_void,
        arena: &RocmPrefillArena,
        y_slot_off: usize,
        out_rows: u32,
        in_cols: u32,
        batch_size: u32,
    ) -> Result<(), String> {
        let func = self
            .fn_gguf_q6_k_wmma_prefill
            .ok_or("qwen4_gguf_q6_k_wmma_prefill_gfx1150 kernel 未加载")?;
        let y_bytes = (batch_size as usize) * (out_rows as usize) * 4;
        if y_slot_off + y_bytes > arena.y_cap {
            return Err("GGUF Q6_K WMMA 输出槽位超出 RocmPrefillArena 容量".into());
        }
        let mut p0 = dev_q6k_data;
        let mut p1 = (arena.dev_base as *mut u8).add(arena.x_i8_off) as *mut c_void;
        let mut p2 = (arena.dev_base as *mut u8).add(arena.x_sc_off) as *mut c_void;
        let mut p3 = (arena.dev_base as *mut u8).add(arena.y_off + y_slot_off) as *mut c_void;
        let mut p4 = out_rows;
        let mut p5 = in_cols;
        let mut p6 = batch_size;

        let mut params: [*mut c_void; 7] = [
            (&mut p0 as *mut *mut c_void) as *mut c_void,
            (&mut p1 as *mut *mut c_void) as *mut c_void,
            (&mut p2 as *mut *mut c_void) as *mut c_void,
            (&mut p3 as *mut *mut c_void) as *mut c_void,
            (&mut p4 as *mut u32) as *mut c_void,
            (&mut p5 as *mut u32) as *mut c_void,
            (&mut p6 as *mut u32) as *mut c_void,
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
            return Err(format!("hipModuleLaunchKernel(gguf_q6_k_wmma_prefill) 失败 (code={rc})"));
        }
        Ok(())
    }

    /// Stage a raw expert weight slice into the reusable VRAM expert scratch slot inside `arena`.
    pub fn upload_expert_weights_async(
        &self,
        arena: &RocmPrefillArena,
        byte_off: usize,
        bytes: &[u8],
    ) -> Result<*mut c_void, String> {
        let aligned_off = align_up(byte_off, 256);
        if aligned_off + bytes.len() > arena.expert_w_cap {
            return Err("expert weight exceeds RocmPrefillArena expert_w_cap".into());
        }
        unsafe {
            let dst = (arena.dev_base as *mut u8).add(arena.expert_w_off + aligned_off) as *mut c_void;
            if arena.uses_vram {
                let rc = if let Some(mcpy_a) = arena.hip_memcpy_async {
                    mcpy_a(
                        dst,
                        bytes.as_ptr() as *const c_void,
                        bytes.len(),
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        self.stream,
                    )
                } else {
                    (arena.hip_memcpy)(
                        dst,
                        bytes.as_ptr() as *const c_void,
                        bytes.len(),
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                };
                if rc != HIP_SUCCESS {
                    return Err(format!("hipMemcpyAsync(expert_w H2D) 失败 (code={rc})"));
                }
            } else {
                ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len());
            }
            Ok(dst)
        }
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

    /// 分配 CPU + Radeon 880M 双端零拷贝可缓存相干共享内存（绝不使用 Write-Combined `0x04`）
    pub fn alloc_zero_copy_buffer(&self, size_bytes: usize) -> Result<(*mut u8, *mut c_void), String> {
        unsafe {
            let mut host_ptr: *mut c_void = ptr::null_mut();
            let mut rc = (self.hip_host_malloc)(
                &mut host_ptr,
                size_bytes,
                HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT,
            );
            if rc != HIP_SUCCESS || host_ptr.is_null() {
                rc = (self.hip_host_malloc)(&mut host_ptr, size_bytes, HIP_HOST_MALLOC_MAPPED);
            }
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

    /// 通过零拷贝共享内存执行单步 Gated DeltaNet 循环核 (`32 V-heads x 128 dim`, BF16 状态存储)
    #[allow(clippy::too_many_arguments)]
    pub fn execute_gdn_recurrent_step_f32(
        &self,
        state_bf16: &mut [u16],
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
        if state_bf16.len() < expected_state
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
                state_bf16.as_ptr() as *const u8,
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
                state_bf16.as_mut_ptr() as *mut u8,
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
            _keepalive: Arc::clone(&self.keepalive),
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
            _keepalive: Arc::clone(&self.keepalive),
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
    _keepalive: Arc<HipRuntimeKeepAlive>,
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
    _keepalive: Arc<HipRuntimeKeepAlive>,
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

/// RAII 设备视图（优先 `hipMalloc` 专用 VRAM，回退引用计数 `hipHostRegister(MAPPED)`）
pub struct RocmZeroCopyView {
    aligned_host_addr: usize,
    aligned_len: usize,
    pub dev_ptr: *mut c_void,
    pub len: usize,
    pub is_device_vram: bool,
    hip_free: Option<FnHipFree>,
    keepalive: Arc<HipRuntimeKeepAlive>,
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
        } else if self.aligned_host_addr != 0 {
            self.keepalive
                .unregister_counted(self.aligned_host_addr, self.aligned_len);
            self.aligned_host_addr = 0;
        }
    }
}

/// 供长文本 Prefill 异步多算子合批使用的 VRAM 设备缓冲 + 可缓存主机 staging 工作区
pub struct RocmPrefillArena {
    host_base: *mut u8,
    dev_base: *mut c_void,
    x_i8_off: usize,
    x_i8_cap: usize,
    x_sc_off: usize,
    x_sc_cap: usize,
    y_off: usize,
    pub y_cap: usize,
    expert_w_off: usize,
    pub expert_w_cap: usize,
    y_stage_ptr: *mut u8,
    y_stage_cap: usize,
    pub uses_vram: bool,
    hip_free: Option<FnHipFree>,
    hip_memcpy: FnHipMemcpy,
    hip_memcpy_async: Option<FnHipMemcpyAsync>,
    hip_host_free: FnHipHostFree,
    keepalive: Arc<HipRuntimeKeepAlive>,
}

impl RocmPrefillArena {
    /// Enqueue async D2H copy into pinned cacheable host staging buffer on `ctx`'s stream.
    pub fn read_y_slot_async(
        &self,
        ctx: &RocmDriverContext,
        y_slot_off: usize,
        len_f32: usize,
    ) -> Result<bool, String> {
        let bytes = len_f32
            .checked_mul(4)
            .ok_or_else(|| "read_y_slot_async byte size overflow".to_string())?;
        if y_slot_off.saturating_add(bytes) > self.y_cap {
            return Err("read_y_slot_async 越界".into());
        }
        if !self.uses_vram || self.y_stage_ptr.is_null() || y_slot_off + bytes > self.y_stage_cap {
            return Ok(false);
        }
        let Some(mcpy_a) = self.hip_memcpy_async else {
            return Ok(false);
        };
        let _ = &self.keepalive;
        unsafe {
            let src = (self.dev_base as *mut u8).add(self.y_off + y_slot_off) as *const c_void;
            let dst = self.y_stage_ptr.add(y_slot_off) as *mut c_void;
            let rc = mcpy_a(dst, src, bytes, HIP_MEMCPY_DEVICE_TO_HOST, ctx.stream());
            if rc != HIP_SUCCESS {
                return Err(format!("hipMemcpyAsync(y_slot D2H) 失败 (code={rc})"));
            }
        }
        Ok(true)
    }

    /// Copy finalized staged output from pinned noncoherent host buffer into `out`.
    pub fn copy_y_slot_staged(&self, y_slot_off: usize, out: &mut [f32]) -> Result<(), String> {
        let bytes = out.len() * 4;
        if self.y_stage_ptr.is_null() || y_slot_off + bytes > self.y_stage_cap {
            return self.read_y_slot(y_slot_off, out);
        }
        unsafe {
            ptr::copy_nonoverlapping(
                self.y_stage_ptr.add(y_slot_off) as *const f32,
                out.as_mut_ptr(),
                out.len(),
            );
        }
        Ok(())
    }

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
        if !self.y_stage_ptr.is_null() {
            unsafe {
                let _ = (self.hip_host_free)(self.y_stage_ptr as *mut c_void);
            }
            self.y_stage_ptr = ptr::null_mut();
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn quantize_batch_f32_to_i8_block32_avx512(
    x_f32: &[f32],
    out_i8: &mut [i8],
    out_scales: &mut [f32],
) {
    use std::arch::x86_64::*;
    let abs_mask = _mm512_set1_epi32(0x7fff_ffff);
    let vmin = _mm512_set1_ps(-127.0);
    let vmax = _mm512_set1_ps(127.0);
    let nblk = (x_f32.len() / 32).min(out_i8.len() / 32).min(out_scales.len());
    for b in 0..nblk {
        let sp = x_f32.as_ptr().add(b * 32);
        let dp = out_i8.as_mut_ptr().add(b * 32);
        let v0 = _mm512_loadu_ps(sp);
        let v1 = _mm512_loadu_ps(sp.add(16));

        let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
        let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        if amax < 1e-30 {
            *out_scales.get_unchecked_mut(b) = 0.0;
            ptr::write_bytes(dp, 0, 32);
            continue;
        }
        *out_scales.get_unchecked_mut(b) = amax / 127.0;
        let inv = _mm512_set1_ps(127.0 / amax);
        let q0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, inv), vmin), vmax));
        let q1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, inv), vmin), vmax));
        _mm_storeu_si128(dp as *mut __m128i, _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128(dp.add(16) as *mut __m128i, _mm512_cvtepi32_epi8(q1));
    }
}

/// Quantize `batch * in_cols` FP32 activations in 32-element signed `i8` blocks matching CPU `QuantActBlockQ8_32`.
pub fn quantize_batch_f32_to_i8_block32(x_f32: &[f32], out_i8: &mut [i8], out_scales: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512dq")
    {
        unsafe {
            quantize_batch_f32_to_i8_block32_avx512(x_f32, out_i8, out_scales);
        }
        return;
    }
    for (blk_idx, (src, dst)) in x_f32
        .chunks_exact(32)
        .zip(out_i8.chunks_exact_mut(32))
        .enumerate()
    {
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax < 1e-30 {
            out_scales[blk_idx] = 0.0;
            dst.fill(0);
            continue;
        }
        out_scales[blk_idx] = amax / 127.0;
        let inv = 127.0 / amax;
        for i in 0..32 {
            dst[i] = (src[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// 将 `batch * in_cols` FP32 激活按 64 维分块量化为有符号 `i8`（匹配 RDNA 3.5 WMMA A 片段布局）
pub fn quantize_batch_f32_to_i8_block64(x_f32: &[f32], out_i8: &mut [i8], out_scales: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512dq")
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
                let _ = (self.hip_stream_sync)(self.stream);
            }
            if !self.module.is_null() {
                if let Some(unload) = self.hip_module_unload {
                    let _ = unload(self.module);
                }
                self.module = ptr::null_mut();
            }
            if !self.stream.is_null() {
                let _ = (self.hip_stream_destroy)(self.stream);
                self.stream = ptr::null_mut();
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

    fn test_f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = bits & 0x007f_ffff;
        if exp <= 0 {
            if exp < -10 {
                return sign;
            }
            let m = mant | 0x0080_0000;
            return sign | (((m + (1 << (13 - exp))) >> (14 - exp)) as u16);
        }
        if exp >= 31 {
            return sign | 0x7c00;
        }
        sign | ((exp as u16) << 10) | (((mant + 0x1000) >> 13) as u16)
    }

    fn test_f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1f) as u32;
        let mant = (h & 0x03ff) as u32;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let v = (mant as f32) * (1.0 / 16_777_216.0);
            return if h & 0x8000 != 0 { -v } else { v };
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }

    fn test_cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    #[test]
    fn test_rocm_gguf_q8_0_wmma_prefill_hardware_parity() {
        let hsaco = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../kernels/gfx1150_qwen4.hsaco");
        if !hsaco.exists() {
            return;
        }
        let Ok(mut ctx) = RocmDriverContext::try_initialize(0) else {
            return;
        };
        ctx.load_hsaco_kernels(&hsaco).expect("load_hsaco_kernels failed");
        if ctx.fn_gguf_q8_0_wmma_prefill.is_none() {
            return;
        }

        let out_rows = 70usize; // non-multiple of 64
        let in_cols = 256usize;
        let nblk = in_cols / 32;
        let mut w_raw = Vec::with_capacity(out_rows * nblk * 34);
        let mut w_ref = vec![0.0f32; out_rows * in_cols];
        for r in 0..out_rows {
            for b in 0..nblk {
                let d_bits = test_f16_to_f16_safe(0.015 + (((r * 13 + b * 7) % 17) as f32) * 0.002);
                let d = test_f16_bits_to_f32(d_bits);
                w_raw.extend_from_slice(&d_bits.to_le_bytes());
                for l in 0..32 {
                    let q = (((r * 31 + b * 17 + l * 11) % 241) as i32 - 120) as i8;
                    w_raw.push(q as u8);
                    w_ref[r * in_cols + b * 32 + l] = d * (q as f32);
                }
            }
        }
        let w_view = ctx.upload_vram_view(&w_raw).expect("upload q8_0");

        for &batch in &[17usize, 64usize] {
            let x: Vec<f32> = (0..batch * in_cols)
                .map(|i| (((i * 29 + 13) % 199) as f32 - 99.0) * 0.012)
                .collect();
            let mut y_ref = vec![0.0f32; batch * out_rows];
            for t in 0..batch {
                for r in 0..out_rows {
                    let mut s = 0.0f32;
                    for c in 0..in_cols {
                        s = w_ref[r * in_cols + c].mul_add(x[t * in_cols + c], s);
                    }
                    y_ref[t * out_rows + r] = s;
                }
            }
            let mut arena = ctx
                .alloc_prefill_arena(batch, in_cols, batch * out_rows * 4)
                .expect("alloc arena");
            ctx.stage_wmma_activations_q8_32(&mut arena, &x, batch, in_cols)
                .expect("stage activations q8_32");
            unsafe {
                ctx.launch_gguf_q8_0_wmma_prefill_async(
                    w_view.dev_ptr,
                    &arena,
                    0,
                    out_rows as u32,
                    in_cols as u32,
                    batch as u32,
                )
                .expect("launch q8_0");
            }
            ctx.synchronize().expect("sync q8_0");
            let mut y_gpu = vec![0.0f32; batch * out_rows];
            arena.read_y_slot(0, &mut y_gpu).expect("read_y_slot");
            let cos = test_cosine(&y_ref, &y_gpu);
            eprintln!("GGUF Q8_0 WMMA parity (rows={out_rows}, cols={in_cols}, B={batch}): cosine={cos:.6}");
            assert!(cos >= 0.9995, "Q8_0 WMMA cosine too low: {cos}");
        }

        // Outlier stress test: inject 50.0 outlier in first 32-elem half while adjacent half stays ~0.1.
        let batch = 64usize;
        let mut x_out: Vec<f32> = (0..batch * in_cols)
            .map(|i| (((i * 29 + 13) % 199) as f32 - 99.0) * 0.001)
            .collect();
        for t in 0..batch {
            x_out[t * in_cols] = if t % 2 == 0 { 50.0 } else { -50.0 };
        }
        let mut y_ref_out = vec![0.0f32; batch * out_rows];
        for t in 0..batch {
            for r in 0..out_rows {
                let mut s = 0.0f32;
                for c in 0..in_cols {
                    s = w_ref[r * in_cols + c].mul_add(x_out[t * in_cols + c], s);
                }
                y_ref_out[t * out_rows + r] = s;
            }
        }
        let mut arena_out = ctx
            .alloc_prefill_arena(batch, in_cols, batch * out_rows * 4)
            .expect("alloc arena outlier");
        ctx.stage_wmma_activations_q8_32(&mut arena_out, &x_out, batch, in_cols)
            .expect("stage activations q8_32 outlier");
        unsafe {
            ctx.launch_gguf_q8_0_wmma_prefill_async(
                w_view.dev_ptr,
                &arena_out,
                0,
                out_rows as u32,
                in_cols as u32,
                batch as u32,
            )
            .expect("launch q8_0 outlier");
        }
        ctx.synchronize().expect("sync q8_0 outlier");
        let mut y_gpu_out = vec![0.0f32; batch * out_rows];
        arena_out.read_y_slot(0, &mut y_gpu_out).expect("read_y_slot outlier");
        let cos_out = test_cosine(&y_ref_out, &y_gpu_out);
        eprintln!("GGUF Q8_0 WMMA outlier parity (rows={out_rows}, cols={in_cols}, B={batch}): cosine={cos_out:.6}");
        assert!(cos_out >= 0.99995, "Q8_0 WMMA outlier cosine too low: {cos_out}");
    }

    fn test_f16_to_f16_safe(v: f32) -> u16 {
        test_f32_to_f16_bits(v)
    }

    #[test]
    fn test_rocm_gguf_q4_k_wmma_prefill_hardware_parity() {
        let hsaco = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../kernels/gfx1150_qwen4.hsaco");
        if !hsaco.exists() {
            return;
        }
        let Ok(mut ctx) = RocmDriverContext::try_initialize(0) else {
            return;
        };
        ctx.load_hsaco_kernels(&hsaco).expect("load_hsaco_kernels failed");
        if ctx.fn_gguf_q4_k_wmma_prefill.is_none() {
            return;
        }

        let out_rows = 70usize; // non-multiple of 64
        let in_cols = 512usize; // 2 super-blocks
        let n_sb = in_cols / 256;
        let mut w_raw = Vec::with_capacity(out_rows * n_sb * 144);
        let mut w_ref = vec![0.0f32; out_rows * in_cols];
        let get_sc_min = |j: usize, q: &[u8; 12]| -> (u8, u8) {
            if j < 4 {
                (q[j] & 63, q[j + 4] & 63)
            } else {
                (
                    (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
                    (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
                )
            }
        };
        for r in 0..out_rows {
            for sb in 0..n_sb {
                let d_bits = test_f32_to_f16_bits(0.01 + (((r * 7 + sb * 11) % 13) as f32) * 0.0015);
                let dm_bits = test_f32_to_f16_bits(0.008 + (((r * 5 + sb * 19) % 11) as f32) * 0.0012);
                let d = test_f16_bits_to_f32(d_bits);
                let dm = test_f16_bits_to_f32(dm_bits);
                let mut scales = [0u8; 12];
                for i in 0..12 {
                    scales[i] = (((r * 19 + sb * 23 + i * 37) % 251) as u8) | (if i >= 4 { 0x40 } else { 0 });
                }
                let mut qs = [0u8; 128];
                for i in 0..128 {
                    let lo = ((r * 13 + sb * 3 + i * 7) % 16) as u8;
                    let hi = ((r * 17 + sb * 5 + i * 11) % 16) as u8;
                    qs[i] = lo | (hi << 4);
                }
                w_raw.extend_from_slice(&d_bits.to_le_bytes());
                w_raw.extend_from_slice(&dm_bits.to_le_bytes());
                w_raw.extend_from_slice(&scales);
                w_raw.extend_from_slice(&qs);
                for chunk in 0..4 {
                    let (sc0, m0) = get_sc_min(chunk * 2, &scales);
                    let (sc1, m1) = get_sc_min(chunk * 2 + 1, &scales);
                    let d1 = d * (sc0 as f32);
                    let min1 = dm * (m0 as f32);
                    let d2 = d * (sc1 as f32);
                    let min2 = dm * (m1 as f32);
                    let base = sb * 256 + chunk * 64;
                    for l in 0..32 {
                        let b = qs[chunk * 32 + l];
                        w_ref[r * in_cols + base + l] = d1 * ((b & 0x0f) as f32) - min1;
                        w_ref[r * in_cols + base + 32 + l] = d2 * ((b >> 4) as f32) - min2;
                    }
                }
            }
        }
        let w_view = ctx.upload_vram_view(&w_raw).expect("upload q4_k");

        for &batch in &[17usize, 64usize] {
            let x: Vec<f32> = (0..batch * in_cols)
                .map(|i| (((i * 23 + 7) % 193) as f32 - 96.0) * 0.015)
                .collect();
            let mut y_ref = vec![0.0f32; batch * out_rows];
            for t in 0..batch {
                for r in 0..out_rows {
                    let mut s = 0.0f32;
                    for c in 0..in_cols {
                        s = w_ref[r * in_cols + c].mul_add(x[t * in_cols + c], s);
                    }
                    y_ref[t * out_rows + r] = s;
                }
            }
            let mut arena = ctx
                .alloc_prefill_arena(batch, in_cols, batch * out_rows * 4)
                .expect("alloc arena");
            ctx.stage_wmma_activations(&mut arena, &x, batch, in_cols)
                .expect("stage activations");
            unsafe {
                ctx.launch_gguf_q4_k_wmma_prefill_async(
                    w_view.dev_ptr,
                    &arena,
                    0,
                    out_rows as u32,
                    in_cols as u32,
                    batch as u32,
                )
                .expect("launch q4_k");
            }
            ctx.synchronize().expect("sync q4_k");
            let mut y_gpu = vec![0.0f32; batch * out_rows];
            arena.read_y_slot(0, &mut y_gpu).expect("read_y_slot");
            let cos = test_cosine(&y_ref, &y_gpu);
            eprintln!("GGUF Q4_K WMMA parity (rows={out_rows}, cols={in_cols}, B={batch}): cosine={cos:.6}");
            assert!(cos >= 0.9990, "Q4_K WMMA cosine too low: {cos}");
        }
    }

    #[test]
    fn test_rocm_gguf_q5_k_wmma_prefill_hardware_parity() {
        let hsaco = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../kernels/gfx1150_qwen4.hsaco");
        if !hsaco.exists() {
            return;
        }
        let Ok(mut ctx) = RocmDriverContext::try_initialize(0) else {
            return;
        };
        ctx.load_hsaco_kernels(&hsaco).expect("load_hsaco_kernels failed");
        if ctx.fn_gguf_q5_k_wmma_prefill.is_none() {
            return;
        }

        let out_rows = 70usize;
        let in_cols = 512usize;
        let n_sb = in_cols / 256;
        let mut w_raw = Vec::with_capacity(out_rows * n_sb * 176);
        let mut w_ref = vec![0.0f32; out_rows * in_cols];
        let get_sc_min = |j: usize, q: &[u8; 12]| -> (u8, u8) {
            if j < 4 {
                (q[j] & 63, q[j + 4] & 63)
            } else {
                (
                    (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
                    (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
                )
            }
        };
        for r in 0..out_rows {
            for sb in 0..n_sb {
                let d_bits = test_f32_to_f16_bits(0.01 + (((r * 7 + sb * 11) % 13) as f32) * 0.0015);
                let dm_bits = test_f32_to_f16_bits(0.008 + (((r * 5 + sb * 19) % 11) as f32) * 0.0012);
                let d = test_f16_bits_to_f32(d_bits);
                let dm = test_f16_bits_to_f32(dm_bits);
                let mut scales = [0u8; 12];
                for i in 0..12 {
                    scales[i] = (((r * 19 + sb * 23 + i * 37) % 251) as u8) | (if i >= 4 { 0x40 } else { 0 });
                }
                let mut qh = [0u8; 32];
                for i in 0..32 {
                    qh[i] = ((r * 31 + sb * 17 + i * 53) & 0xff) as u8;
                }
                let mut qs = [0u8; 128];
                for i in 0..128 {
                    let lo = ((r * 13 + sb * 3 + i * 7) % 16) as u8;
                    let hi = ((r * 17 + sb * 5 + i * 11) % 16) as u8;
                    qs[i] = lo | (hi << 4);
                }
                w_raw.extend_from_slice(&d_bits.to_le_bytes());
                w_raw.extend_from_slice(&dm_bits.to_le_bytes());
                w_raw.extend_from_slice(&scales);
                w_raw.extend_from_slice(&qh);
                w_raw.extend_from_slice(&qs);
                for chunk in 0..4 {
                    let u0 = chunk * 2;
                    let u1 = chunk * 2 + 1;
                    let (sc0, m0) = get_sc_min(u0, &scales);
                    let (sc1, m1) = get_sc_min(u1, &scales);
                    let d1 = d * (sc0 as f32);
                    let min1 = dm * (m0 as f32);
                    let d2 = d * (sc1 as f32);
                    let min2 = dm * (m1 as f32);
                    let base = sb * 256 + chunk * 64;
                    for l in 0..32 {
                        let b = qs[chunk * 32 + l];
                        let q0 = ((b & 0x0f) | (((qh[l] >> u0) & 1) << 4)) as f32;
                        let q1 = ((b >> 4) | (((qh[l] >> u1) & 1) << 4)) as f32;
                        w_ref[r * in_cols + base + l] = d1 * q0 - min1;
                        w_ref[r * in_cols + base + 32 + l] = d2 * q1 - min2;
                    }
                }
            }
        }
        let w_view = ctx.upload_vram_view(&w_raw).expect("upload q5_k");

        for &batch in &[17usize, 64usize] {
            let x: Vec<f32> = (0..batch * in_cols)
                .map(|i| (((i * 23 + 7) % 193) as f32 - 96.0) * 0.015)
                .collect();
            let mut y_ref = vec![0.0f32; batch * out_rows];
            for t in 0..batch {
                for r in 0..out_rows {
                    let mut s = 0.0f32;
                    for c in 0..in_cols {
                        s = w_ref[r * in_cols + c].mul_add(x[t * in_cols + c], s);
                    }
                    y_ref[t * out_rows + r] = s;
                }
            }
            let mut arena = ctx
                .alloc_prefill_arena(batch, in_cols, batch * out_rows * 4)
                .expect("alloc arena");
            ctx.stage_wmma_activations(&mut arena, &x, batch, in_cols)
                .expect("stage activations");
            unsafe {
                ctx.launch_gguf_q5_k_wmma_prefill_async(
                    w_view.dev_ptr,
                    &arena,
                    0,
                    out_rows as u32,
                    in_cols as u32,
                    batch as u32,
                )
                .expect("launch q5_k");
            }
            ctx.synchronize().expect("sync q5_k");
            let mut y_gpu = vec![0.0f32; batch * out_rows];
            arena.read_y_slot(0, &mut y_gpu).expect("read_y_slot");
            let cos = test_cosine(&y_ref, &y_gpu);
            eprintln!("GGUF Q5_K WMMA parity (rows={out_rows}, cols={in_cols}, B={batch}): cosine={cos:.6}");
            assert!(cos >= 0.9990, "Q5_K WMMA cosine too low: {cos}");
        }
    }

    #[test]
    fn test_rocm_gguf_q6_k_wmma_prefill_hardware_parity() {
        let hsaco = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../kernels/gfx1150_qwen4.hsaco");
        if !hsaco.exists() {
            return;
        }
        let Ok(mut ctx) = RocmDriverContext::try_initialize(0) else {
            return;
        };
        ctx.load_hsaco_kernels(&hsaco).expect("load_hsaco_kernels failed");
        if ctx.fn_gguf_q6_k_wmma_prefill.is_none() {
            return;
        }

        let out_rows = 70usize; // non-multiple of 64
        let in_cols = 512usize; // 2 super-blocks (tests odd-sb 210B unaligned reads)
        let n_sb = in_cols / 256;
        let mut w_raw = Vec::with_capacity(out_rows * n_sb * 210);
        let mut w_ref = vec![0.0f32; out_rows * in_cols];
        for r in 0..out_rows {
            for sb in 0..n_sb {
                let d_bits = test_f32_to_f16_bits(0.008 + (((r * 7 + sb * 11) % 13) as f32) * 0.0012);
                let d = test_f16_bits_to_f32(d_bits);
                let mut ql = [0u8; 128];
                let mut qh = [0u8; 64];
                let mut scales = [0i8; 16];
                for i in 0..128 {
                    let lo = ((r * 13 + sb * 3 + i * 7) % 16) as u8;
                    let hi = ((r * 17 + sb * 5 + i * 11) % 16) as u8;
                    ql[i] = lo | (hi << 4);
                }
                for i in 0..64 {
                    qh[i] = ((r * 31 + sb * 17 + i * 53) & 0xff) as u8;
                }
                for i in 0..16 {
                    scales[i] = (((r * 19 + sb * 23 + i * 37) % 127) as i8) - 63;
                }
                w_raw.extend_from_slice(&ql);
                w_raw.extend_from_slice(&qh);
                for &sc in &scales {
                    w_raw.push(sc as u8);
                }
                w_raw.extend_from_slice(&d_bits.to_le_bytes());

                for half in 0..2 {
                    let y_base = sb * 256 + half * 128;
                    let ql_h = &ql[half * 64..];
                    let qh_h = &qh[half * 32..];
                    let sc_h = &scales[half * 8..];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql_h[l] & 0x0f) | ((qh_h[l] & 3) << 4)) as i8) - 32;
                        let q2 = (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4)) as i8) - 32;
                        let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i8) - 32;
                        let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i8) - 32;
                        w_ref[r * in_cols + y_base + l] = d * (sc_h[is] as f32) * (q1 as f32);
                        w_ref[r * in_cols + y_base + l + 32] = d * (sc_h[is + 2] as f32) * (q2 as f32);
                        w_ref[r * in_cols + y_base + l + 64] = d * (sc_h[is + 4] as f32) * (q3 as f32);
                        w_ref[r * in_cols + y_base + l + 96] = d * (sc_h[is + 6] as f32) * (q4 as f32);
                    }
                }
            }
        }
        let w_view = ctx.upload_vram_view(&w_raw).expect("upload q6_k");

        for &batch in &[17usize, 64usize] {
            let x: Vec<f32> = (0..batch * in_cols)
                .map(|i| (((i * 23 + 7) % 193) as f32 - 96.0) * 0.015)
                .collect();
            let mut y_ref = vec![0.0f32; batch * out_rows];
            for t in 0..batch {
                for r in 0..out_rows {
                    let mut s = 0.0f32;
                    for c in 0..in_cols {
                        s = w_ref[r * in_cols + c].mul_add(x[t * in_cols + c], s);
                    }
                    y_ref[t * out_rows + r] = s;
                }
            }
            let mut arena = ctx
                .alloc_prefill_arena(batch, in_cols, batch * out_rows * 4)
                .expect("alloc arena");
            ctx.stage_wmma_activations(&mut arena, &x, batch, in_cols)
                .expect("stage activations");
            unsafe {
                ctx.launch_gguf_q6_k_wmma_prefill_async(
                    w_view.dev_ptr,
                    &arena,
                    0,
                    out_rows as u32,
                    in_cols as u32,
                    batch as u32,
                )
                .expect("launch q6_k");
            }
            ctx.synchronize().expect("sync q6_k");
            let mut y_gpu = vec![0.0f32; batch * out_rows];
            arena.read_y_slot(0, &mut y_gpu).expect("read_y_slot");
            let cos = test_cosine(&y_ref, &y_gpu);
            eprintln!("GGUF Q6_K WMMA parity (rows={out_rows}, cols={in_cols}, B={batch}): cosine={cos:.6}");
            assert!(cos >= 0.9990, "Q6_K WMMA cosine too low: {cos}");
        }
    }

    #[test]
    fn test_hip_region_containment_reuse_and_partial_overlap_reject() {
        let mut map: HashMap<(usize, usize), (usize, *mut c_void)> = HashMap::new();
        let base_ptr = 0x10000usize as *mut c_void;
        map.insert((0x1000, 0x4000), (1, base_ptr));

        // Exact match reuses entry and bumps refcount to 2.
        let exact = HipRuntimeKeepAlive::acquire_existing_or_check_overlap(&mut map, 0x1000, 0x4000)
            .expect("exact match should succeed")
            .expect("exact match should reuse");
        assert_eq!(exact, (0x1000, 0x4000, base_ptr));
        assert_eq!(map.get(&(0x1000, 0x4000)).unwrap().0, 2);

        // Strict subrange reuses containing entry and bumps refcount to 3.
        let sub = HipRuntimeKeepAlive::acquire_existing_or_check_overlap(&mut map, 0x2000, 0x1000)
            .expect("subrange should succeed")
            .expect("subrange should reuse container");
        assert_eq!(sub, (0x1000, 0x4000, base_ptr));
        assert_eq!(map.get(&(0x1000, 0x4000)).unwrap().0, 3);

        // Partial overlaps on either boundary must be rejected.
        assert!(HipRuntimeKeepAlive::acquire_existing_or_check_overlap(&mut map, 0x0000, 0x2000).is_err());
        assert!(HipRuntimeKeepAlive::acquire_existing_or_check_overlap(&mut map, 0x4000, 0x2000).is_err());
        assert!(HipRuntimeKeepAlive::acquire_existing_or_check_overlap(&mut map, 0x0000, 0x6000).is_err());

        // Disjoint adjacent range returns Ok(None) so caller registers separately.
        let disjoint = HipRuntimeKeepAlive::acquire_existing_or_check_overlap(&mut map, 0x5000, 0x1000)
            .expect("disjoint range should succeed");
        assert!(disjoint.is_none());
    }
}
