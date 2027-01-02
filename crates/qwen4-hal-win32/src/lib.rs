//! Windows 11 裸金属硬件抽象层 (`kernel32.dll` 直接 FFI，零第三方绑定依赖)。
//!
//! 直接操纵四项底层硬件资源：
//! 1. **无缓冲异步 NVMe DMA (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP)**：
//!    针对 `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit` 中 20.48 GB 的第 2 层 FP8 `engram` 表，
//!    彻底绕过 Windows OS 文件缓存（防止 20 GB 缓存挤出常驻内存中的 NF4 专家权重），
//!    通过单个完成端口并发读取每 Token 所需的 16 条 4 KiB 对齐扇区（延迟 ~30 µs）。
//! 2. **物理内存页锁定 (`VirtualLock` + `SetProcessWorkingSetSizeEx`)**：
//!    将高频访问的 Dense / Router / Shared Expert 页硬锁定在 32 GB LPDDR5x 物理帧中。
//! 3. **零拷贝大文件内存映射 (`CreateFileMappingW` + `MapViewOfFile` + `PrefetchVirtualMemory`)**：
//!    零拷贝直接映射多片 `.safetensors` 权重文件。
//! 4. **Ryzen AI 9 H 365 异构核心拓扑亲和性 (`SetThreadAffinityMask`)**：
//!    将重算力 AVX-512 线程绑定至前 4 颗原生 512-bit 流水线的 Zen 5 经典核，隔离后台调度抖动。

use std::ffi::c_void;
use std::io;
use std::path::Path;
use std::ptr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsoleCapabilities {
    pub stdin_tty: bool,
    pub stdout_tty: bool,
    pub stderr_tty: bool,
    pub vt_enabled: bool,
    pub cols: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PowerSupplyTelemetry {
    pub on_battery: bool,
    pub battery_percent: u8,
    pub battery_saver_active: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SystemMemoryTelemetry {
    pub total_usable_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub commit_limit_bytes: u64,
    pub commit_available_bytes: u64,
}

impl SystemMemoryTelemetry {
    pub fn total_usable_gib(&self) -> f64 {
        self.total_usable_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn available_gib(&self) -> f64 {
        self.available_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn pagefile_headroom_gib(&self) -> f64 {
        self.commit_limit_bytes
            .saturating_sub(self.total_usable_ram_bytes) as f64
            / (1024.0 * 1024.0 * 1024.0)
    }
}

/// 4 KiB 扇区对齐内存块（满足 `FILE_FLAG_NO_BUFFERING` NVMe DMA 硬件对齐要求）
pub struct Aligned4KBuffer {
    ptr: *mut u8,
    len: usize,
    layout: std::alloc::Layout,
}

unsafe impl Send for Aligned4KBuffer {}
unsafe impl Sync for Aligned4KBuffer {}

impl Aligned4KBuffer {
    pub fn new(size_bytes: usize) -> io::Result<Self> {
        let padded = size_bytes
            .max(4096)
            .checked_add(4095)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "4K buffer size overflow"))?;
        let aligned_len = padded & !4095;
        let layout = std::alloc::Layout::from_size_align(aligned_len, 4096)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        // SAFETY: aligned_len >= 4096, non-zero.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(io::Error::new(io::ErrorKind::OutOfMemory, "4K aligned alloc failed"));
        }
        Ok(Self {
            ptr,
            len: aligned_len,
            layout,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.ptr.is_null() {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.ptr.is_null() {
            return &mut [];
        }
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Replace this buffer with a newly allocated buffer while leaking the old allocation
    /// into the process-wide DMA quarantine if kernel NVMe IRPs did not drain within timeout.
    pub fn quarantine_and_reallocate(&mut self) -> io::Result<()> {
        let req_len = self.len.max(4096);
        match Self::new(req_len) {
            Ok(fresh) => {
                let old = std::mem::replace(self, fresh);
                quarantine_leaked_dma_buffer(old);
                Ok(())
            }
            Err(e) => {
                // Even under OOM, never deallocate DMA memory that kernel NVMe IRPs may still own.
                let empty = Self {
                    ptr: std::ptr::null_mut(),
                    len: 0,
                    layout: std::alloc::Layout::from_size_align(4096, 4096).unwrap(),
                };
                let old = std::mem::replace(self, empty);
                quarantine_leaked_dma_buffer(old);
                Err(e)
            }
        }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for Aligned4KBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { std::alloc::dealloc(self.ptr, self.layout) };
        }
    }
}

fn quarantine_leaked_dma_buffer(buf: Aligned4KBuffer) {
    static DMA_BUF_QUARANTINE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let addr = buf.ptr as usize;
    std::mem::forget(buf);
    if let Ok(mut g) = DMA_BUF_QUARANTINE.lock() {
        g.push(addr);
    }
}

// =============================================================================
// Windows x86_64 原生 kernel32.dll 实现
// =============================================================================
#[cfg(target_os = "windows")]
#[allow(clippy::upper_case_acronyms)]
mod imp {
    use super::*;
    use std::os::windows::ffi::OsStrExt;

    pub type HANDLE = *mut c_void;
    pub type HMODULE = *mut c_void;
    pub const INVALID_HANDLE_VALUE: HANDLE = (-1isize) as HANDLE;

    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;
    const ERROR_IO_PENDING: u32 = 997;
    const HIGH_PRIORITY_CLASS: u32 = 0x0000_0080;
    const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
    const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
    const QUOTA_LIMITS_HARDWS_MIN_ENABLE: u32 = 0x0000_0001;
    const STATUS_END_OF_FILE: usize = 0xC000_0011;
    const RELATION_PROCESSOR_CORE: u32 = 0;

    #[repr(C)]
    struct MEMORYSTATUSEX {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[repr(C)]
    pub struct OVERLAPPED {
        pub internal: usize,
        pub internal_high: usize,
        pub offset: u32,
        pub offset_high: u32,
        pub h_event: HANDLE,
    }

    #[repr(C)]
    pub struct OVERLAPPED_ENTRY {
        pub lp_completion_key: usize,
        pub lp_overlapped: *mut OVERLAPPED,
        pub internal: usize,
        pub dw_number_of_bytes_transferred: u32,
    }

    #[repr(C)]
    struct SYSTEM_POWER_STATUS {
        ac_line_status: u8,
        battery_flag: u8,
        battery_life_percent: u8,
        system_status_flag: u8,
        battery_life_time: u32,
        battery_full_life_time: u32,
    }

    #[repr(C)]
    struct COORD {
        x: i16,
        y: i16,
    }

    #[repr(C)]
    struct SMALL_RECT {
        left: i16,
        top: i16,
        right: i16,
        bottom: i16,
    }

    #[repr(C)]
    struct CONSOLE_SCREEN_BUFFER_INFO {
        dw_size: COORD,
        dw_cursor_position: COORD,
        w_attributes: u16,
        sr_window: SMALL_RECT,
        dw_maximum_window_size: COORD,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WIN32_MEMORY_RANGE_ENTRY {
        virtual_address: *mut c_void,
        number_of_bytes: usize,
    }

    #[repr(C)]
    struct PROCESS_MEMORY_COUNTERS {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn K32GetProcessMemoryInfo(
            h_process: HANDLE,
            ppsmem_counters: *mut PROCESS_MEMORY_COUNTERS,
            cb: u32,
        ) -> i32;
        fn GlobalMemoryStatusEx(lp_buffer: *mut MEMORYSTATUSEX) -> i32;
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *mut c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: HANDLE,
        ) -> HANDLE;
        fn GetFileSizeEx(h_file: HANDLE, lp_file_size: *mut i64) -> i32;
        fn CreateFileMappingW(
            h_file: HANDLE,
            lp_file_mapping_attributes: *mut c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> HANDLE;
        fn MapViewOfFile(
            h_file_mapping_object: HANDLE,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        fn PrefetchVirtualMemory(
            h_process: HANDLE,
            number_of_entries: usize,
            virtual_addresses: *const WIN32_MEMORY_RANGE_ENTRY,
            flags: u32,
        ) -> i32;
        fn VirtualLock(lp_address: *const c_void, dw_size: usize) -> i32;
        fn VirtualUnlock(lp_address: *const c_void, dw_size: usize) -> i32;
        fn GetSystemPowerStatus(lp_system_power_status: *mut SYSTEM_POWER_STATUS) -> i32;
        fn GetCurrentProcess() -> HANDLE;
        fn GetCurrentThread() -> HANDLE;
        fn SetProcessWorkingSetSizeEx(
            h_process: HANDLE,
            dw_minimum_working_set_size: usize,
            dw_maximum_working_set_size: usize,
            flags: u32,
        ) -> i32;
        fn SetPriorityClass(h_process: HANDLE, dw_priority_class: u32) -> i32;
        fn SetThreadPriority(h_thread: HANDLE, n_priority: i32) -> i32;
        fn SetThreadAffinityMask(h_thread: HANDLE, dw_thread_affinity_mask: usize) -> usize;
        fn CreateIoCompletionPort(
            file_handle: HANDLE,
            existing_completion_port: HANDLE,
            completion_key: usize,
            number_of_concurrent_threads: u32,
        ) -> HANDLE;
        fn ReadFile(
            h_file: HANDLE,
            lp_buffer: *mut c_void,
            n_number_of_bytes_to_read: u32,
            lp_number_of_bytes_read: *mut u32,
            lp_overlapped: *mut OVERLAPPED,
        ) -> i32;
        fn GetQueuedCompletionStatusEx(
            completion_port: HANDLE,
            lp_completion_port_entries: *mut OVERLAPPED_ENTRY,
            ul_count: u32,
            ul_num_entries_removed: *mut u32,
            dw_milliseconds: u32,
            f_alertable: i32,
        ) -> i32;
        fn CancelIoEx(h_file: HANDLE, lp_overlapped: *mut OVERLAPPED) -> i32;
        fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
        fn CloseHandle(h_object: HANDLE) -> i32;
        fn GetLastError() -> u32;
        pub fn LoadLibraryW(lp_lib_file_name: *const u16) -> HMODULE;
        pub fn GetProcAddress(h_module: HMODULE, lp_proc_name: *const u8) -> *mut c_void;
        pub fn FreeLibrary(h_lib_module: HMODULE) -> i32;
        fn GetStdHandle(n_std_handle: u32) -> HANDLE;
        fn GetConsoleMode(h_console_handle: HANDLE, lp_mode: *mut u32) -> i32;
        fn SetConsoleMode(h_console_handle: HANDLE, dw_mode: u32) -> i32;
        fn SetConsoleOutputCP(w_code_page_id: u32) -> i32;
        fn GetConsoleScreenBufferInfo(
            h_console_output: HANDLE,
            lp_console_screen_buffer_info: *mut CONSOLE_SCREEN_BUFFER_INFO,
        ) -> i32;
    }

    pub fn init_console_capabilities() -> ConsoleCapabilities {
        const STD_INPUT_HANDLE: u32 = (-10i32) as u32;
        const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
        const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
        const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;

        unsafe {
            let h_in = GetStdHandle(STD_INPUT_HANDLE);
            let h_out = GetStdHandle(STD_OUTPUT_HANDLE);
            let h_err = GetStdHandle(STD_ERROR_HANDLE);

            let mut mode_in = 0u32;
            let stdin_tty =
                !h_in.is_null() && h_in != INVALID_HANDLE_VALUE && GetConsoleMode(h_in, &mut mode_in) != 0;

            let mut mode_out = 0u32;
            let stdout_tty = !h_out.is_null()
                && h_out != INVALID_HANDLE_VALUE
                && GetConsoleMode(h_out, &mut mode_out) != 0;

            let mut mode_err = 0u32;
            let stderr_tty = !h_err.is_null()
                && h_err != INVALID_HANDLE_VALUE
                && GetConsoleMode(h_err, &mut mode_err) != 0;

            let mut vt_enabled = false;
            if stdout_tty {
                let _ = SetConsoleOutputCP(65001);
                if (mode_out & ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
                    || SetConsoleMode(h_out, mode_out | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
                {
                    vt_enabled = true;
                }
            }
            if stderr_tty && (mode_err & ENABLE_VIRTUAL_TERMINAL_PROCESSING) == 0 {
                let _ = SetConsoleMode(h_err, mode_err | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
            }

            let mut cols: u16 = 100;
            if stdout_tty {
                let mut info: CONSOLE_SCREEN_BUFFER_INFO = std::mem::zeroed();
                if GetConsoleScreenBufferInfo(h_out, &mut info) != 0 {
                    let w = (info.sr_window.right - info.sr_window.left + 1) as i32;
                    if w > 0 {
                        cols = (w as u16).clamp(60, 240);
                    }
                }
            }

            ConsoleCapabilities {
                stdin_tty,
                stdout_tty,
                stderr_tty,
                vt_enabled,
                cols,
            }
        }
    }

    pub fn to_wide_null(s: &Path) -> Vec<u16> {
        s.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
    }

    pub fn query_memory_telemetry() -> io::Result<SystemMemoryTelemetry> {
        let mut st = MEMORYSTATUSEX {
            dw_length: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut st) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(SystemMemoryTelemetry {
            total_usable_ram_bytes: st.ull_total_phys,
            available_ram_bytes: st.ull_avail_phys,
            commit_limit_bytes: st.ull_total_page_file,
            commit_available_bytes: st.ull_avail_page_file,
        })
    }

    /// Current process `(working_set_bytes, page_fault_count)`; `(0, 0)` on failure.
    pub fn query_process_memory_counters() -> (usize, u64) {
        let mut c = PROCESS_MEMORY_COUNTERS {
            cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        if ok == 0 {
            return (0, 0);
        }
        (c.working_set_size, c.page_fault_count as u64)
    }

    pub fn elevate_process_and_lock_working_set(min_lock_bytes: usize, max_ws_bytes: usize) -> bool {
        unsafe {
            let proc = GetCurrentProcess();
            let _ = SetPriorityClass(proc, HIGH_PRIORITY_CLASS);
            SetProcessWorkingSetSizeEx(
                proc,
                min_lock_bytes,
                max_ws_bytes,
                QUOTA_LIMITS_HARDWS_MIN_ENABLE,
            ) != 0
        }
    }

    /// 将当前计算工作线程绑定到指定逻辑核位掩码，并使用 ABOVE_NORMAL 避免 Priority 15 饥饿宿主 I/O 与 NPU 进程
    pub fn pin_current_thread_to_mask(affinity_mask: usize) -> bool {
        unsafe {
            let th = GetCurrentThread();
            let _ = SetThreadPriority(th, THREAD_PRIORITY_ABOVE_NORMAL);
            SetThreadAffinityMask(th, affinity_mask) != 0
        }
    }

    /// 通过 `GetLogicalProcessorInformationEx(RelationProcessorCore)` 探测物理核心拓扑，
    /// 返回 `(efficiency_class, affinity_mask)`，按 `efficiency_class` 降序（Zen 5 大核优先、Zen 5c 次之）排列。
    pub fn query_physical_core_masks() -> Vec<(u8, usize)> {
        let mut len: u32 = 0;
        unsafe {
            let _ = GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, ptr::null_mut(), &mut len);
        }
        if len == 0 {
            return Vec::new();
        }
        let mut buf = vec![0u8; len as usize];
        let ok = unsafe {
            GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len)
        };
        if ok == 0 {
            return Vec::new();
        }
        let mut cores = Vec::new();
        let mut off = 0usize;
        let total = (len as usize).min(buf.len());
        while off + 40 <= total {
            let rel = u32::from_ne_bytes(buf[off..off + 4].try_into().unwrap());
            let size = u32::from_ne_bytes(buf[off + 4..off + 8].try_into().unwrap()) as usize;
            if size == 0 || off + size > total {
                break;
            }
            if rel == RELATION_PROCESSOR_CORE {
                let eff_class = buf[off + 9];
                let mask = usize::from_ne_bytes(buf[off + 32..off + 40].try_into().unwrap());
                if mask != 0 {
                    cores.push((eff_class, mask));
                }
            }
            off += size;
        }
        cores.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        cores
    }

    pub fn set_current_thread_below_normal_priority() -> bool {
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) != 0 }
    }

    pub fn query_power_supply_telemetry() -> PowerSupplyTelemetry {
        let mut sps = SYSTEM_POWER_STATUS {
            ac_line_status: 1,
            battery_flag: 0,
            battery_life_percent: 100,
            system_status_flag: 0,
            battery_life_time: 0,
            battery_full_life_time: 0,
        };
        if unsafe { GetSystemPowerStatus(&mut sps) } != 0 {
            PowerSupplyTelemetry {
                on_battery: sps.ac_line_status == 0,
                battery_percent: if sps.battery_life_percent <= 100 { sps.battery_life_percent } else { 100 },
                battery_saver_active: sps.system_status_flag != 0,
            }
        } else {
            PowerSupplyTelemetry {
                on_battery: false,
                battery_percent: 100,
                battery_saver_active: false,
            }
        }
    }

    pub fn unlock_memory_region(ptr: *const u8, len: usize) -> bool {
        if ptr.is_null() || len == 0 {
            return false;
        }
        unsafe { VirtualUnlock(ptr as *const c_void, len) != 0 }
    }

    /// Demote a specific memory range from the process working set to the Windows Standby List
    /// without evicting unrelated hot weights (`VirtualUnlock` on unlocked pages).
    pub fn evict_working_set_range(ptr: *const u8, len: usize) {
        if ptr.is_null() || len == 0 {
            return;
        }
        unsafe {
            let _ = VirtualUnlock(ptr as *const c_void, len);
        }
    }

    pub fn lock_memory_region(ptr: *const u8, len: usize) -> bool {
        if ptr.is_null() || len == 0 {
            return false;
        }
        unsafe { VirtualLock(ptr as *const c_void, len) != 0 }
    }

    /// 建议 OS 修剪当前进程未锁定的冷 mmap 物理页（例如 35B 启动量化完毕后的 BF16 页或过期专家页）
    pub fn trim_process_working_set() -> bool {
        unsafe { SetProcessWorkingSetSizeEx(GetCurrentProcess(), usize::MAX, usize::MAX, 0) != 0 }
    }

    /// 批量触发 `PrefetchVirtualMemory`（栈上固定 64 槽零堆分配），在修剪冷 mmap 后或预热冷 MoE 专家时高效回拉物理页
    pub fn prefetch_memory_ranges(ranges: &[(*const u8, usize)]) -> bool {
        if ranges.is_empty() {
            return true;
        }
        let mut buf = [WIN32_MEMORY_RANGE_ENTRY {
            virtual_address: ptr::null_mut(),
            number_of_bytes: 0,
        }; 64];
        let proc = unsafe { GetCurrentProcess() };
        let mut count = 0usize;
        let mut all_ok = true;
        for &(p, len) in ranges {
            if p.is_null() || len == 0 {
                continue;
            }
            buf[count] = WIN32_MEMORY_RANGE_ENTRY {
                virtual_address: p as *mut c_void,
                number_of_bytes: len,
            };
            count += 1;
            if count == buf.len() {
                if unsafe { PrefetchVirtualMemory(proc, count, buf.as_ptr(), 0) } == 0 {
                    all_ok = false;
                }
                count = 0;
            }
        }
        if count > 0 && unsafe { PrefetchVirtualMemory(proc, count, buf.as_ptr(), 0) } == 0 {
            all_ok = false;
        }
        all_ok
    }

    pub struct ReadOnlyMmap {
        file_handle: HANDLE,
        map_handle: HANDLE,
        base_ptr: *const u8,
        len: usize,
    }

    unsafe impl Send for ReadOnlyMmap {}
    unsafe impl Sync for ReadOnlyMmap {}

    impl ReadOnlyMmap {
        pub fn open(path: &Path) -> io::Result<Self> {
            let wide = to_wide_null(path);
            unsafe {
                let fh = CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ,
                    ptr::null_mut(),
                    OPEN_EXISTING,
                    FILE_FLAG_RANDOM_ACCESS,
                    ptr::null_mut(),
                );
                if fh == INVALID_HANDLE_VALUE {
                    return Err(io::Error::last_os_error());
                }
                let mut fsize: i64 = 0;
                if GetFileSizeEx(fh, &mut fsize) == 0 {
                    let err = io::Error::last_os_error();
                    CloseHandle(fh);
                    return Err(err);
                }
                if fsize <= 0 {
                    CloseHandle(fh);
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "cannot mmap empty file",
                    ));
                }
                let mh = CreateFileMappingW(fh, ptr::null_mut(), PAGE_READONLY, 0, 0, ptr::null());
                if mh.is_null() {
                    let err = io::Error::last_os_error();
                    CloseHandle(fh);
                    return Err(err);
                }
                let view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
                if view.is_null() {
                    let err = io::Error::last_os_error();
                    CloseHandle(mh);
                    CloseHandle(fh);
                    return Err(err);
                }
                Ok(Self {
                    file_handle: fh,
                    map_handle: mh,
                    base_ptr: view as *const u8,
                    len: fsize as usize,
                })
            }
        }

        pub fn prefetch_range(&self, offset: usize, length: usize) {
            if offset >= self.len {
                return;
            }
            let clamped = length.min(self.len - offset);
            let entry = WIN32_MEMORY_RANGE_ENTRY {
                virtual_address: unsafe { self.base_ptr.add(offset) as *mut c_void },
                number_of_bytes: clamped,
            };
            unsafe {
                let _ = PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
            }
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.base_ptr, self.len) }
        }
    }

    impl Drop for ReadOnlyMmap {
        fn drop(&mut self) {
            unsafe {
                if !self.base_ptr.is_null() {
                    UnmapViewOfFile(self.base_ptr as *const c_void);
                }
                if !self.map_handle.is_null() {
                    CloseHandle(self.map_handle);
                }
                if self.file_handle != INVALID_HANDLE_VALUE {
                    CloseHandle(self.file_handle);
                }
            }
        }
    }

    /// 基于 Windows IOCP + `FILE_FLAG_NO_BUFFERING` 的零缓存污染并行 NVMe 扇区直读引擎
    pub struct DirectNvmeIocpReader {
        files: Vec<HANDLE>,
        iocp: HANDLE,
    }

    unsafe impl Send for DirectNvmeIocpReader {}
    unsafe impl Sync for DirectNvmeIocpReader {}

    fn quarantine_leaked_overlapped(ov: Box<[OVERLAPPED]>) {
        static OV_QUARANTINE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
        let raw = Box::into_raw(ov) as *mut OVERLAPPED as usize;
        if let Ok(mut g) = OV_QUARANTINE.lock() {
            g.push(raw);
        }
    }

    unsafe fn cancel_and_drain_exact(
        iocp: HANDLE,
        ov_slice: &mut [OVERLAPPED],
        slot_files: &[HANDLE],
        submitted_slots: usize,
        remaining: u32,
    ) -> bool {
        if remaining == 0 || iocp.is_null() {
            return true;
        }
        let base_ptr = ov_slice.as_ptr() as usize;
        let end_ptr = base_ptr + submitted_slots * std::mem::size_of::<OVERLAPPED>();
        for slot in 0..submitted_slots {
            let fh = slot_files[slot];
            if !fh.is_null() && fh != INVALID_HANDLE_VALUE {
                let _ = CancelIoEx(fh, &mut ov_slice[slot] as *mut OVERLAPPED);
            }
        }
        let mut entry = OVERLAPPED_ENTRY {
            lp_completion_key: 0,
            lp_overlapped: ptr::null_mut(),
            internal: 0,
            dw_number_of_bytes_transferred: 0,
        };
        let mut drained = 0u32;
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2500);
        while drained < remaining && std::time::Instant::now() < deadline {
            let mut got = 0u32;
            let ok = GetQueuedCompletionStatusEx(iocp, &mut entry, 1, &mut got, 250, 0);
            if ok == 0 || got == 0 {
                continue;
            }
            let ov_addr = entry.lp_overlapped as usize;
            if ov_addr >= base_ptr && ov_addr < end_ptr {
                drained += 1;
            }
        }
        drained >= remaining
    }

    /// 已投递到 IOCP 队列但尚未收割的异步读批次（绑定 reader 与 DMA 目标缓冲生命周期，超时未排空则隔离防 UAF）
    pub struct PendingIocpBatch<'a> {
        _overlapped: Box<[OVERLAPPED]>,
        slot_files: Vec<HANDLE>,
        submitted_slots: usize,
        pending: u32,
        iocp: HANDLE,
        scratch: Option<&'a mut Aligned4KBuffer>,
        _reader: std::marker::PhantomData<&'a DirectNvmeIocpReader>,
    }

    impl<'a> Drop for PendingIocpBatch<'a> {
        fn drop(&mut self) {
            if self.pending > 0 && !self.iocp.is_null() {
                let fully_drained = unsafe {
                    cancel_and_drain_exact(
                        self.iocp,
                        &mut self._overlapped,
                        &self.slot_files,
                        self.submitted_slots,
                        self.pending,
                    )
                };
                if !fully_drained {
                    let leaked_ov = std::mem::replace(
                        &mut self._overlapped,
                        Vec::new().into_boxed_slice(),
                    );
                    quarantine_leaked_overlapped(leaked_ov);
                    if let Some(buf) = self.scratch.take() {
                        let _ = buf.quarantine_and_reallocate();
                    }
                }
                self.pending = 0;
            }
        }
    }

    /// 可复用的零堆分配 IOCP 散列读工作区（`overlapped` 与 `entries` 仅在扩容时分配一次，
    /// 提交期间严禁重新分配 `overlapped`；若取消排空超时则自动隔离旧块并换新）。
    pub struct IocpScatterWorkspace {
        overlapped: Vec<OVERLAPPED>,
        slot_files: Vec<HANDLE>,
        entries: Vec<OVERLAPPED_ENTRY>,
        submitted_slots: usize,
    }

    unsafe impl Send for IocpScatterWorkspace {}
    unsafe impl Sync for IocpScatterWorkspace {}

    impl IocpScatterWorkspace {
        pub fn new(capacity: usize) -> Self {
            let cap = capacity.max(1);
            let overlapped = (0..cap)
                .map(|_| OVERLAPPED {
                    internal: 0,
                    internal_high: 0,
                    offset: 0,
                    offset_high: 0,
                    h_event: ptr::null_mut(),
                })
                .collect();
            let slot_files = vec![ptr::null_mut(); cap];
            let entries = (0..cap)
                .map(|_| OVERLAPPED_ENTRY {
                    lp_completion_key: 0,
                    lp_overlapped: ptr::null_mut(),
                    internal: 0,
                    dw_number_of_bytes_transferred: 0,
                })
                .collect();
            Self {
                overlapped,
                slot_files,
                entries,
                submitted_slots: 0,
            }
        }
    }

    impl DirectNvmeIocpReader {
        pub fn open_shards(paths: &[&Path]) -> io::Result<Self> {
            unsafe {
                let iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, ptr::null_mut(), 0, 0);
                if iocp.is_null() {
                    return Err(io::Error::last_os_error());
                }
                let mut files = Vec::with_capacity(paths.len());
                for (idx, p) in paths.iter().enumerate() {
                    let wide = to_wide_null(p);
                    let fh = CreateFileW(
                        wide.as_ptr(),
                        GENERIC_READ,
                        FILE_SHARE_READ,
                        ptr::null_mut(),
                        OPEN_EXISTING,
                        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                        ptr::null_mut(),
                    );
                    if fh == INVALID_HANDLE_VALUE {
                        let err = io::Error::last_os_error();
                        for opened in files {
                            CloseHandle(opened);
                        }
                        CloseHandle(iocp);
                        return Err(err);
                    }
                    let bound = CreateIoCompletionPort(fh, iocp, idx + 1, 0);
                    if bound.is_null() {
                        let err = io::Error::last_os_error();
                        CloseHandle(fh);
                        for opened in files {
                            CloseHandle(opened);
                        }
                        CloseHandle(iocp);
                        return Err(err);
                    }
                    files.push(fh);
                }
                Ok(Self { files, iocp })
            }
        }

        /// 单批次并发投递最多 N 条 (shard_idx, 4K对齐文件偏移) 并在一次 IOCP 收割中取回全部数据
        pub fn scatter_read_4k_sectors(
            &self,
            requests: &[(usize, u64)],
            scratch: &mut Aligned4KBuffer,
        ) -> io::Result<()> {
            let batch = self.submit_scatter_read_4k_sectors(requests, scratch)?;
            self.harvest_scatter_read(batch)
        }

        /// 异步阶段 1：向 NVMe IOCP 并发投递全部 4K 对齐散列读并立即返回（供 Layer-0 提前预取，与计算流水重叠）
        pub fn submit_scatter_read_4k_sectors<'a>(
            &'a self,
            requests: &[(usize, u64)],
            scratch: &'a mut Aligned4KBuffer,
        ) -> io::Result<PendingIocpBatch<'a>> {
            if requests.is_empty() {
                return Ok(PendingIocpBatch {
                    _overlapped: Vec::new().into_boxed_slice(),
                    slot_files: Vec::new(),
                    submitted_slots: 0,
                    pending: 0,
                    iocp: ptr::null_mut(),
                    scratch: None,
                    _reader: std::marker::PhantomData,
                });
            }
            let needed = requests.len().checked_mul(4096).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "IOCP request byte size overflow")
            })?;
            if scratch.len() < needed {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Aligned4KBuffer too small ({} < {needed})", scratch.len()),
                ));
            }
            for &(shard_idx, aligned_offset) in requests {
                if shard_idx >= self.files.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("shard_idx {shard_idx} out of range ({})", self.files.len()),
                    ));
                }
                if (aligned_offset & 4095) != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("NVMe offset 0x{aligned_offset:X} is not 4KiB aligned"),
                    ));
                }
            }
            let mut overlapped: Box<[OVERLAPPED]> = (0..requests.len())
                .map(|_| OVERLAPPED {
                    internal: 0,
                    internal_high: 0,
                    offset: 0,
                    offset_high: 0,
                    h_event: ptr::null_mut(),
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let mut slot_files = vec![ptr::null_mut(); requests.len()];

            let mut pending = 0u32;
            let mut submitted_slots = 0usize;
            let dst_base = scratch.as_mut_ptr();
            unsafe {
                for (slot, &(shard_idx, aligned_offset)) in requests.iter().enumerate() {
                    let ov = &mut overlapped[slot];
                    ov.offset = (aligned_offset & 0xffff_ffff) as u32;
                    ov.offset_high = (aligned_offset >> 32) as u32;
                    let dst = dst_base.add(slot * 4096) as *mut c_void;
                    let fh = self.files[shard_idx];
                    let ok = ReadFile(fh, dst, 4096, ptr::null_mut(), ov);
                    if ok != 0 {
                        slot_files[slot] = fh;
                        submitted_slots = slot + 1;
                        pending += 1;
                    } else {
                        let err = GetLastError();
                        if err == ERROR_IO_PENDING {
                            slot_files[slot] = fh;
                            submitted_slots = slot + 1;
                            pending += 1;
                        } else {
                            if pending > 0 {
                                drop(PendingIocpBatch {
                                    _overlapped: overlapped,
                                    slot_files,
                                    submitted_slots,
                                    pending,
                                    iocp: self.iocp,
                                    scratch: Some(scratch),
                                    _reader: std::marker::PhantomData,
                                });
                            }
                            return Err(io::Error::from_raw_os_error(err as i32));
                        }
                    }
                }
            }
            Ok(PendingIocpBatch {
                _overlapped: overlapped,
                slot_files,
                submitted_slots,
                pending,
                iocp: self.iocp,
                scratch: Some(scratch),
                _reader: std::marker::PhantomData,
            })
        }

        /// 零堆分配异步阶段 1：复用预分配 `IocpScatterWorkspace` 并发投递全部 4K 对齐散列读
        pub fn submit_scatter_read_4k_sectors_with_ws(
            &self,
            requests: &[(usize, u64)],
            scratch: &mut Aligned4KBuffer,
            ws: &mut IocpScatterWorkspace,
        ) -> io::Result<u32> {
            if requests.is_empty() {
                ws.submitted_slots = 0;
                return Ok(0);
            }
            let needed = requests.len().checked_mul(4096).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "IOCP request byte size overflow")
            })?;
            if scratch.len() < needed {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Aligned4KBuffer too small ({} < {needed})", scratch.len()),
                ));
            }
            for &(shard_idx, aligned_offset) in requests {
                if shard_idx >= self.files.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("shard_idx {shard_idx} out of range ({})", self.files.len()),
                    ));
                }
                if (aligned_offset & 4095) != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("NVMe offset 0x{aligned_offset:X} is not 4KiB aligned"),
                    ));
                }
            }
            if ws.overlapped.len() < requests.len() {
                ws.overlapped.resize_with(requests.len(), || OVERLAPPED {
                    internal: 0,
                    internal_high: 0,
                    offset: 0,
                    offset_high: 0,
                    h_event: ptr::null_mut(),
                });
            }
            if ws.slot_files.len() < requests.len() {
                ws.slot_files.resize(requests.len(), ptr::null_mut());
            }
            if ws.entries.len() < requests.len() {
                ws.entries.resize_with(requests.len(), || OVERLAPPED_ENTRY {
                    lp_completion_key: 0,
                    lp_overlapped: ptr::null_mut(),
                    internal: 0,
                    dw_number_of_bytes_transferred: 0,
                });
            }

            let mut pending = 0u32;
            ws.submitted_slots = 0;
            unsafe {
                for (slot, &(shard_idx, aligned_offset)) in requests.iter().enumerate() {
                    ws.slot_files[slot] = ptr::null_mut();
                    let ov = &mut ws.overlapped[slot];
                    ov.internal = 0;
                    ov.internal_high = 0;
                    ov.offset = (aligned_offset & 0xffff_ffff) as u32;
                    ov.offset_high = (aligned_offset >> 32) as u32;
                    ov.h_event = ptr::null_mut();
                    let dst = scratch.as_mut_ptr().add(slot * 4096) as *mut c_void;
                    let fh = self.files[shard_idx];
                    let ok = ReadFile(fh, dst, 4096, ptr::null_mut(), ov);
                    if ok != 0 {
                        ws.slot_files[slot] = fh;
                        ws.submitted_slots = slot + 1;
                        pending += 1;
                    } else {
                        let err = GetLastError();
                        if err == ERROR_IO_PENDING {
                            ws.slot_files[slot] = fh;
                            ws.submitted_slots = slot + 1;
                            pending += 1;
                        } else {
                            if pending > 0 {
                                self.cancel_and_quarantine_ws(pending, ws, Some(scratch));
                            }
                            return Err(io::Error::from_raw_os_error(err as i32));
                        }
                    }
                }
            }
            Ok(pending)
        }

        fn cancel_and_quarantine_ws(
            &self,
            remaining: u32,
            ws: &mut IocpScatterWorkspace,
            scratch: Option<&mut Aligned4KBuffer>,
        ) {
            let cap = ws.overlapped.len().max(1);
            let fully_drained = unsafe {
                cancel_and_drain_exact(
                    self.iocp,
                    &mut ws.overlapped,
                    &ws.slot_files,
                    ws.submitted_slots,
                    remaining,
                )
            };
            ws.submitted_slots = 0;
            if !fully_drained {
                let old_ov = std::mem::replace(
                    &mut ws.overlapped,
                    (0..cap)
                        .map(|_| OVERLAPPED {
                            internal: 0,
                            internal_high: 0,
                            offset: 0,
                            offset_high: 0,
                            h_event: ptr::null_mut(),
                        })
                        .collect(),
                );
                quarantine_leaked_overlapped(old_ov.into_boxed_slice());
                if let Some(buf) = scratch {
                    let _ = buf.quarantine_and_reallocate();
                }
            }
        }

        /// 显式取消并排空/隔离尚未收割的异步批次（用于调用方中途提前退出或 `Drop` 安全兜底）
        pub fn abort_scatter_read_with_ws(
            &self,
            pending: u32,
            ws: &mut IocpScatterWorkspace,
            scratch: Option<&mut Aligned4KBuffer>,
        ) {
            if pending > 0 {
                self.cancel_and_quarantine_ws(pending, ws, scratch);
            } else {
                ws.submitted_slots = 0;
            }
        }

        /// 零堆分配异步阶段 2：复用 `IocpScatterWorkspace` 收割并逐包校验 `NTSTATUS`、归属与短读清零
        pub fn harvest_scatter_read_with_ws(
            &self,
            pending: u32,
            ws: &mut IocpScatterWorkspace,
        ) -> io::Result<()> {
            self.harvest_scatter_read_with_ws_into(pending, ws, None)
        }

        pub fn harvest_scatter_read_with_ws_into(
            &self,
            pending: u32,
            ws: &mut IocpScatterWorkspace,
            mut scratch: Option<&mut Aligned4KBuffer>,
        ) -> io::Result<()> {
            if pending == 0 {
                ws.submitted_slots = 0;
                return Ok(());
            }
            if ws.entries.len() < pending as usize {
                ws.entries.resize_with(pending as usize, || OVERLAPPED_ENTRY {
                    lp_completion_key: 0,
                    lp_overlapped: ptr::null_mut(),
                    internal: 0,
                    dw_number_of_bytes_transferred: 0,
                });
            }

            let ov_stride = std::mem::size_of::<OVERLAPPED>();
            let base_ptr = ws.overlapped.as_ptr() as usize;
            let end_ptr = base_ptr + ws.submitted_slots * ov_stride;
            let mut harvested = 0u32;
            let mut first_err: Option<io::Error> = None;
            unsafe {
                while harvested < pending {
                    let mut got = 0u32;
                    let ok = GetQueuedCompletionStatusEx(
                        self.iocp,
                        ws.entries.as_mut_ptr(),
                        pending - harvested,
                        &mut got,
                        5000,
                        0,
                    );
                    if ok == 0 {
                        let err = io::Error::last_os_error();
                        self.cancel_and_quarantine_ws(pending - harvested, ws, scratch);
                        return Err(err);
                    }
                    for e in &ws.entries[..got as usize] {
                        let ov_addr = e.lp_overlapped as usize;
                        if ov_addr < base_ptr || ov_addr >= end_ptr {
                            continue;
                        }
                        harvested += 1;
                        let slot = (ov_addr - base_ptr) / ov_stride;
                        let status32 = e.internal as u32;
                        let bytes = e.dw_number_of_bytes_transferred as usize;
                        if status32 == 0 && bytes == 4096 {
                            continue;
                        }
                        if (status32 == 0 || status32 == STATUS_END_OF_FILE as u32)
                            && bytes > 0
                            && bytes < 4096
                        {
                            if let Some(buf) = scratch.as_deref_mut() {
                                let start = slot * 4096 + bytes;
                                let end = (slot + 1) * 4096;
                                if end <= buf.len() {
                                    buf.as_mut_slice()[start..end].fill(0);
                                }
                            }
                            continue;
                        }
                        if first_err.is_none() {
                            first_err = Some(io::Error::other(format!(
                                "IOCP async NVMe read failed: NTSTATUS=0x{status32:08X}, bytes={bytes}"
                            )));
                        }
                    }
                }
            }
            ws.submitted_slots = 0;
            if let Some(e) = first_err {
                return Err(e);
            }
            Ok(())
        }

        /// 异步阶段 2：在数据消费点（如 Layer-2 之前）收割并逐包校验 `NTSTATUS` 与传输字节数
        pub fn harvest_scatter_read(&self, mut batch: PendingIocpBatch<'_>) -> io::Result<()> {
            let pending = batch.pending;
            if pending == 0 {
                return Ok(());
            }
            let mut entries: Vec<OVERLAPPED_ENTRY> = (0..pending as usize)
                .map(|_| OVERLAPPED_ENTRY {
                    lp_completion_key: 0,
                    lp_overlapped: ptr::null_mut(),
                    internal: 0,
                    dw_number_of_bytes_transferred: 0,
                })
                .collect();

            let ov_stride = std::mem::size_of::<OVERLAPPED>();
            let base_ptr = batch._overlapped.as_ptr() as usize;
            let end_ptr = base_ptr + batch.submitted_slots * ov_stride;
            let mut harvested = 0u32;
            let mut first_err: Option<io::Error> = None;
            unsafe {
                while harvested < pending {
                    let mut got = 0u32;
                    let ok = GetQueuedCompletionStatusEx(
                        self.iocp,
                        entries.as_mut_ptr(),
                        pending - harvested,
                        &mut got,
                        5000,
                        0,
                    );
                    if ok == 0 {
                        let err = io::Error::last_os_error();
                        batch.pending = pending - harvested;
                        drop(batch);
                        return Err(err);
                    }
                    for e in &entries[..got as usize] {
                        let ov_addr = e.lp_overlapped as usize;
                        if ov_addr < base_ptr || ov_addr >= end_ptr {
                            continue;
                        }
                        harvested += 1;
                        let slot = (ov_addr - base_ptr) / ov_stride;
                        let status32 = e.internal as u32;
                        let bytes = e.dw_number_of_bytes_transferred as usize;
                        if status32 == 0 && bytes == 4096 {
                            continue;
                        }
                        if (status32 == 0 || status32 == STATUS_END_OF_FILE as u32)
                            && bytes > 0
                            && bytes < 4096
                        {
                            if let Some(buf) = batch.scratch.as_deref_mut() {
                                let start = slot * 4096 + bytes;
                                let end = (slot + 1) * 4096;
                                if end <= buf.len() {
                                    buf.as_mut_slice()[start..end].fill(0);
                                }
                            }
                            continue;
                        }
                        if first_err.is_none() {
                            first_err = Some(io::Error::other(format!(
                                "IOCP async NVMe read failed: NTSTATUS=0x{status32:08X}, bytes={bytes}"
                            )));
                        }
                    }
                }
            }
            batch.pending = 0;
            drop(batch);
            if let Some(e) = first_err {
                return Err(e);
            }
            Ok(())
        }
    }

    impl Drop for DirectNvmeIocpReader {
        fn drop(&mut self) {
            unsafe {
                for fh in &self.files {
                    CloseHandle(*fh);
                }
                if !self.iocp.is_null() {
                    CloseHandle(self.iocp);
                }
            }
        }
    }
}

// =============================================================================
// 非 Windows 跨平台开发/单测兼容层 (POSIX mmap + pread)
// =============================================================================
#[cfg(not(target_os = "windows"))]
mod imp {
    use super::*;
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};

    pub fn init_console_capabilities() -> ConsoleCapabilities {
        ConsoleCapabilities {
            stdin_tty: true,
            stdout_tty: true,
            stderr_tty: true,
            vt_enabled: true,
            cols: 100,
        }
    }

    pub fn query_memory_telemetry() -> io::Result<SystemMemoryTelemetry> {
        let content = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let mut total_kb = 29_150_000u64;
        let mut avail_kb = 22_000_000u64;
        let mut swap_kb = 67_108_864u64;
        for line in content.lines() {
            if let Some((k, rest)) = line.split_once(':') {
                let val = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
                match k.trim() {
                    "MemTotal" => total_kb = val,
                    "MemAvailable" => avail_kb = val,
                    "SwapTotal" => swap_kb = val,
                    _ => {}
                }
            }
        }
        Ok(SystemMemoryTelemetry {
            total_usable_ram_bytes: total_kb * 1024,
            available_ram_bytes: avail_kb * 1024,
            commit_limit_bytes: (total_kb + swap_kb) * 1024,
            commit_available_bytes: (avail_kb + swap_kb) * 1024,
        })
    }

    pub fn elevate_process_and_lock_working_set(_min: usize, _max: usize) -> bool {
        true
    }

    pub fn pin_current_thread_to_mask(_affinity_mask: usize) -> bool {
        true
    }

    pub fn query_physical_core_masks() -> Vec<(u8, usize)> {
        Vec::new()
    }

    pub fn set_current_thread_below_normal_priority() -> bool {
        true
    }

    pub fn query_power_supply_telemetry() -> PowerSupplyTelemetry {
        PowerSupplyTelemetry {
            on_battery: false,
            battery_percent: 100,
            battery_saver_active: false,
        }
    }

    pub fn unlock_memory_region(_ptr: *const u8, _len: usize) -> bool {
        true
    }

    pub fn evict_working_set_range(_ptr: *const u8, _len: usize) {}

    pub fn query_process_memory_counters() -> (usize, u64) {
        (0, 0)
    }

    pub fn lock_memory_region(_ptr: *const u8, _len: usize) -> bool {
        true
    }

    pub fn trim_process_working_set() -> bool {
        true
    }

    pub fn prefetch_memory_ranges(_ranges: &[(*const u8, usize)]) -> bool {
        false
    }

    pub struct ReadOnlyMmap {
        data: Vec<u8>,
    }

    impl ReadOnlyMmap {
        pub fn open(path: &Path) -> io::Result<Self> {
            Ok(Self {
                data: std::fs::read(path)?,
            })
        }

        pub fn prefetch_range(&self, _offset: usize, _length: usize) {}

        pub fn as_slice(&self) -> &[u8] {
            &self.data
        }
    }

    pub struct DirectNvmeIocpReader {
        paths: Vec<std::path::PathBuf>,
    }

    pub struct PendingIocpBatch<'a>(std::marker::PhantomData<&'a ()>);

    pub struct IocpScatterWorkspace;

    impl IocpScatterWorkspace {
        pub fn new(_capacity: usize) -> Self {
            Self
        }
    }

    impl DirectNvmeIocpReader {
        pub fn open_shards(paths: &[&Path]) -> io::Result<Self> {
            Ok(Self {
                paths: paths.iter().map(|p| p.to_path_buf()).collect(),
            })
        }

        pub fn submit_scatter_read_4k_sectors<'a>(
            &'a self,
            requests: &[(usize, u64)],
            scratch: &'a mut Aligned4KBuffer,
        ) -> io::Result<PendingIocpBatch<'a>> {
            self.scatter_read_4k_sectors(requests, scratch)?;
            Ok(PendingIocpBatch(std::marker::PhantomData))
        }

        pub fn harvest_scatter_read(&self, _batch: PendingIocpBatch<'_>) -> io::Result<()> {
            Ok(())
        }

        pub fn submit_scatter_read_4k_sectors_with_ws(
            &self,
            requests: &[(usize, u64)],
            scratch: &mut Aligned4KBuffer,
            _ws: &mut IocpScatterWorkspace,
        ) -> io::Result<u32> {
            self.scatter_read_4k_sectors(requests, scratch)?;
            Ok(requests.len() as u32)
        }

        pub fn harvest_scatter_read_with_ws(
            &self,
            _pending: u32,
            _ws: &mut IocpScatterWorkspace,
        ) -> io::Result<()> {
            Ok(())
        }

        pub fn abort_scatter_read_with_ws(
            &self,
            _pending: u32,
            _ws: &mut IocpScatterWorkspace,
            _scratch: Option<&mut Aligned4KBuffer>,
        ) {
        }

        pub fn harvest_scatter_read_with_ws_into(
            &self,
            _pending: u32,
            _ws: &mut IocpScatterWorkspace,
            _scratch: Option<&mut Aligned4KBuffer>,
        ) -> io::Result<()> {
            Ok(())
        }

        pub fn scatter_read_4k_sectors(
            &self,
            requests: &[(usize, u64)],
            scratch: &mut Aligned4KBuffer,
        ) -> io::Result<()> {
            let needed = requests.len().checked_mul(4096).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "IOCP request byte size overflow")
            })?;
            if scratch.len() < needed {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Aligned4KBuffer too small for batch",
                ));
            }
            for &(shard_idx, aligned_offset) in requests {
                if shard_idx >= self.paths.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "shard_idx out of range",
                    ));
                }
                if (aligned_offset & 4095) != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "NVMe offset must be 4KiB aligned",
                    ));
                }
            }
            let buf = scratch.as_mut_slice();
            for (slot, &(shard_idx, aligned_offset)) in requests.iter().enumerate() {
                let mut f = File::open(&self.paths[shard_idx])?;
                f.seek(SeekFrom::Start(aligned_offset))?;
                let dst = &mut buf[slot * 4096..(slot + 1) * 4096];
                dst.fill(0);
                let _ = f.read(dst)?;
            }
            Ok(())
        }
    }
}

pub use imp::{
    elevate_process_and_lock_working_set, evict_working_set_range, init_console_capabilities,
    lock_memory_region, pin_current_thread_to_mask, prefetch_memory_ranges,
    query_memory_telemetry, query_physical_core_masks, query_power_supply_telemetry,
    query_process_memory_counters,
    set_current_thread_below_normal_priority, trim_process_working_set, unlock_memory_region,
    DirectNvmeIocpReader, IocpScatterWorkspace, PendingIocpBatch, ReadOnlyMmap,
};

#[cfg(target_os = "windows")]
pub use imp::{to_wide_null, FreeLibrary, GetProcAddress, LoadLibraryW, HMODULE};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_query_physical_core_masks_sorted() {
        let cores = query_physical_core_masks();
        #[cfg(target_os = "windows")]
        assert!(!cores.is_empty());
        for w in cores.windows(2) {
            assert!(w[0].0 >= w[1].0);
        }
    }

    #[test]
    fn test_iocp_shard_idx_bounds_check() {
        let tmp = std::env::temp_dir().join(format!("triforge_iocp_ut_{}.bin", std::process::id()));
        std::fs::write(&tmp, vec![0x42u8; 4096]).unwrap();
        let reader = DirectNvmeIocpReader::open_shards(&[tmp.as_path()]).unwrap();
        let mut buf = Aligned4KBuffer::new(4096).unwrap();
        assert!(reader.submit_scatter_read_4k_sectors(&[(5, 0)], &mut buf).is_err());
        assert!(reader.submit_scatter_read_4k_sectors(&[(0, 128)], &mut buf).is_err());
        let mut ws = IocpScatterWorkspace::new(4);
        assert!(reader.submit_scatter_read_4k_sectors_with_ws(&[(5, 0)], &mut buf, &mut ws).is_err());
        assert!(reader.submit_scatter_read_4k_sectors_with_ws(&[(0, 64)], &mut buf, &mut ws).is_err());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_evict_working_set_range_safe() {
        evict_working_set_range(std::ptr::null(), 0);
        let buf = vec![0xA5u8; 8192];
        evict_working_set_range(buf.as_ptr(), buf.len());
        assert_eq!(buf[0], 0xA5);
        assert_eq!(buf[8191], 0xA5);
    }
}
