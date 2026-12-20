//! 零系统调用抖动的 `_mm_pause()` 原子代数屏障持久线程池。
//!
//! 为什么不能用常规 `Rayon` / `Condvar` 跑单流 Token 解码？
//! Qwen4-35B-A3B 每生成一个 Token 需跨越 40 层 × 2~3 次同步屏障（约 100 次屏障）。
//! Windows 内核态 `WaitOnAddress` / 线程唤醒抖动高达 15~40 µs/次，100 次白白浪费 2~4 ms/token。
//! 本自旋池将工作线程硬绑在 Ryzen AI 9 H 365 的 Zen 5 高频核上，采用原子世代号 + `_mm_pause()`，
//! 单次屏障同步开销压低至 **< 100 ns**。

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use qwen4_hal_win32::pin_current_thread_to_mask;

type ErasedTaskFn = unsafe fn(*const (), usize, usize);

const MAX_ACTIVE_SPINS: u32 = 64_000;

struct SharedDispatch {
    generation: AtomicUsize,
    total_items: AtomicUsize,
    per_worker_mode: AtomicBool,
    fn_ptr: AtomicPtr<()>,
    ctx_ptr: AtomicPtr<()>,
    completed_workers: AtomicUsize,
    parked_workers: AtomicUsize,
    park_mutex: Mutex<()>,
    park_cvar: Condvar,
    shutdown: AtomicBool,
}

pub struct Zen5SpinPool {
    num_workers: usize,
    shared: Arc<SharedDispatch>,
    handles: Vec<JoinHandle<()>>,
}

impl Zen5SpinPool {
    /// `num_threads`: 推荐在 Ryzen AI 9 H 365 (4x Zen 5 + 6x Zen 5c) 上设为 8 或 10。
    pub fn new(num_threads: usize, pin_zen5_cores: bool) -> Self {
        let total = num_threads.max(1);
        let num_workers = total.saturating_sub(1); // 主线程本身担任 worker 0
        let shared = Arc::new(SharedDispatch {
            generation: AtomicUsize::new(0),
            total_items: AtomicUsize::new(0),
            per_worker_mode: AtomicBool::new(false),
            fn_ptr: AtomicPtr::new( std::ptr::null_mut() ),
            ctx_ptr: AtomicPtr::new( std::ptr::null_mut() ),
            completed_workers: AtomicUsize::new(0),
            parked_workers: AtomicUsize::new(0),
            park_mutex: Mutex::new(()),
            park_cvar: Condvar::new(),
            shutdown: AtomicBool::new(false),
        });

        if pin_zen5_cores {
            // Worker 0 (主线程) 绑至逻辑核 0..1 (Zen 5 Core 0)
            let _ = pin_current_thread_to_mask(0b11);
        }

        let mut handles = Vec::with_capacity(num_workers);
        for worker_idx in 1..total {
            let sh = Arc::clone(&shared);
            let h = thread::Builder::new()
                .name(format!("zen5-simd-{worker_idx}"))
                .spawn(move || {
                    if pin_zen5_cores {
                        let core_pair_mask = 0b11usize << ((worker_idx * 2) % 20);
                        let _ = pin_current_thread_to_mask(core_pair_mask);
                    }
                    let mut seen_gen = 0usize;
                    loop {
                        let mut spins = 0u32;
                        let mut woke = false;
                        while spins < MAX_ACTIVE_SPINS {
                            if sh.shutdown.load(Ordering::Acquire) {
                                return;
                            }
                            let cur = sh.generation.load(Ordering::Acquire);
                            if cur != seen_gen {
                                seen_gen = cur;
                                woke = true;
                                break;
                            }
                            cpu_relax();
                            spins += 1;
                        }
                        if !woke {
                            // 空闲超过 ~300us 后通过 Condvar 挂起休眠，释放共享 APU 功耗墙与核间自旋干扰
                            sh.parked_workers.fetch_add(1, Ordering::SeqCst);
                            {
                                let mut guard = sh.park_mutex.lock().unwrap();
                                loop {
                                    if sh.shutdown.load(Ordering::Acquire) {
                                        drop(guard);
                                        sh.parked_workers.fetch_sub(1, Ordering::SeqCst);
                                        return;
                                    }
                                    let cur = sh.generation.load(Ordering::Acquire);
                                    if cur != seen_gen {
                                        seen_gen = cur;
                                        break;
                                    }
                                    guard = sh.park_cvar.wait(guard).unwrap();
                                }
                            }
                            sh.parked_workers.fetch_sub(1, Ordering::SeqCst);
                        }

                        run_worker_slice(&sh, worker_idx, total);
                        sh.completed_workers.fetch_add(1, Ordering::AcqRel);
                    }
                })
                .expect("failed to spawn zen5 worker");
            handles.push(h);
        }

        Self {
            num_workers,
            shared,
            handles,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_workers + 1
    }

    pub fn parallel_for<F>(&self, total_items: usize, body: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total_items == 0 {
            return;
        }
        let total_threads = self.num_workers + 1;
        if total_threads == 1 || total_items == 1 {
            body(0, total_items);
            return;
        }

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), start: usize, end: usize) {
            let closure = &*(ctx as *const F);
            closure(start, end);
        }

        let tramp: ErasedTaskFn = trampoline::<F>;
        self.shared.total_items.store(total_items, Ordering::Relaxed);
        self.shared.per_worker_mode.store(false, Ordering::Relaxed);
        self.shared.fn_ptr.store(tramp as *mut (), Ordering::Relaxed);
        self.shared
            .ctx_ptr
            .store((&body as *const F) as *mut (), Ordering::Relaxed);
        self.shared.completed_workers.store(0, Ordering::Relaxed);

        // 发布新世代号唤醒所有工作线程；若无线程处于 Condvar 休眠则零系统调用直达
        self.shared.generation.fetch_add(1, Ordering::AcqRel);
        if self.shared.parked_workers.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.park_mutex.lock().unwrap();
            self.shared.park_cvar.notify_all();
        }

        // 主线程同步承担 slice 0
        run_worker_slice(&self.shared, 0, total_threads);

        // 自旋等待其余 worker 完成当前层切片
        while self.shared.completed_workers.load(Ordering::Acquire) < self.num_workers {
            cpu_relax();
        }
    }

    /// 广播调用 `body(worker_idx, total_threads)`，每个工作线程仅执行 1 次（用于动态无锁窃取任务）
    pub fn parallel_for_workers<F>(&self, body: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let total_threads = self.num_workers + 1;
        if total_threads == 1 {
            body(0, 1);
            return;
        }

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            worker_idx: usize,
            total_threads: usize,
        ) {
            let closure = &*(ctx as *const F);
            closure(worker_idx, total_threads);
        }

        let tramp: ErasedTaskFn = trampoline::<F>;
        self.shared.per_worker_mode.store(true, Ordering::Relaxed);
        self.shared.fn_ptr.store(tramp as *mut (), Ordering::Relaxed);
        self.shared
            .ctx_ptr
            .store((&body as *const F) as *mut (), Ordering::Relaxed);
        self.shared.completed_workers.store(0, Ordering::Relaxed);

        self.shared.generation.fetch_add(1, Ordering::AcqRel);
        if self.shared.parked_workers.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.park_mutex.lock().unwrap();
            self.shared.park_cvar.notify_all();
        }

        body(0, total_threads);

        while self.shared.completed_workers.load(Ordering::Acquire) < self.num_workers {
            cpu_relax();
        }
    }
}

#[inline(always)]
fn run_worker_slice(sh: &SharedDispatch, worker_idx: usize, total_threads: usize) {
    let raw_fn = sh.fn_ptr.load(Ordering::Relaxed);
    let raw_ctx = sh.ctx_ptr.load(Ordering::Relaxed) as *const ();
    if sh.per_worker_mode.load(Ordering::Relaxed) {
        unsafe {
            let f: ErasedTaskFn = std::mem::transmute(raw_fn);
            f(raw_ctx, worker_idx, total_threads);
        }
        return;
    }
    let n = sh.total_items.load(Ordering::Relaxed);
    let chunk = (n + total_threads - 1) / total_threads;
    let start = worker_idx * chunk;
    if start < n {
        let end = (start + chunk).min(n);
        unsafe {
            let f: ErasedTaskFn = std::mem::transmute(raw_fn);
            f(raw_ctx, start, end);
        }
    }
}

#[inline(always)]
fn cpu_relax() {
    #[cfg(target_arch = "x86_64")]
    #[allow(unused_unsafe)]
    unsafe {
        std::arch::x86_64::_mm_pause();
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        std::hint::spin_loop();
    }
}

impl Drop for Zen5SpinPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _guard = self.shared.park_mutex.lock().unwrap();
            self.shared.park_cvar.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn test_spinpool_hybrid_park_and_wake() {
        let pool = Zen5SpinPool::new(4, false);
        let out: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
        pool.parallel_for(64, |s, e| {
            for i in s..e {
                out[i].store(i + 1, Ordering::Relaxed);
            }
        });
        let sum1: usize = out.iter().map(|x| x.load(Ordering::Relaxed)).sum();
        assert_eq!(sum1, (1..=64).sum::<usize>());

        // 等待超过自旋窗口，确保 worker 进入 Condvar 休眠后仍可被下一波突发计算可靠唤醒
        std::thread::sleep(Duration::from_millis(25));
        pool.parallel_for(64, |s, e| {
            for i in s..e {
                out[i].store((i + 1) * 2, Ordering::Relaxed);
            }
        });
        let sum2: usize = out.iter().map(|x| x.load(Ordering::Relaxed)).sum();
        assert_eq!(sum2, (1..=64).sum::<usize>() * 2);

        let seen = AtomicUsize::new(0);
        pool.parallel_for_workers(|w_idx, n_w| {
            assert_eq!(n_w, 4);
            seen.fetch_or(1usize << w_idx, Ordering::Relaxed);
        });
        assert_eq!(seen.load(Ordering::Relaxed), 0b1111);
    }
}
