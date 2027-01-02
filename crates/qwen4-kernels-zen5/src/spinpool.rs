//! 零系统调用抖动的 `_mm_pause()` 原子代数屏障持久线程池。
//!
//! 为什么不能用常规 `Rayon` / `Condvar` 跑单流 Token 解码？
//! Qwen4-35B-A3B 每生成一个 Token 需跨越 40 层 × 2~3 次同步屏障（约 100 次屏障）。
//! Windows 内核态 `WaitOnAddress` / 线程唤醒抖动高达 15~40 µs/次，100 次白白浪费 2~4 ms/token。
//! 本自旋池将工作线程硬绑在 Ryzen AI 9 H 365 的 Zen 5 高频核上，采用原子世代号 + `_mm_pause()`，
//! 单次屏障同步开销压低至 **< 100 ns**。

use std::cell::Cell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use qwen4_hal_win32::{pin_current_thread_to_mask, query_physical_core_masks};

type ErasedTaskFn = unsafe fn(*const (), usize, usize);

const MAX_ACTIVE_SPINS: u32 = 16_000;

thread_local! {
    static IN_SPINPOOL_WORKER: Cell<bool> = const { Cell::new(false) };
}

struct ReentrancyFlagGuard(bool);

impl ReentrancyFlagGuard {
    #[inline]
    fn enter() -> Self {
        let prev = IN_SPINPOOL_WORKER.with(|c| {
            let old = c.get();
            c.set(true);
            old
        });
        Self(prev)
    }
}

impl Drop for ReentrancyFlagGuard {
    #[inline]
    fn drop(&mut self) {
        let prev = self.0;
        IN_SPINPOOL_WORKER.with(|c| c.set(prev));
    }
}

#[repr(align(64))]
struct CacheAligned<T>(T);

struct DispatchMeta {
    total_items: AtomicUsize,
    per_worker_mode: AtomicBool,
    fn_ptr: AtomicPtr<()>,
    ctx_ptr: AtomicPtr<()>,
}

struct SharedDispatch {
    meta: CacheAligned<DispatchMeta>,
    gen_shutdown: CacheAligned<(AtomicUsize, AtomicBool)>,
    completed_workers: CacheAligned<AtomicUsize>,
    worker_panicked: CacheAligned<AtomicBool>,
    park_state: CacheAligned<(AtomicUsize, Mutex<()>, Condvar)>,
}

struct WorkerCompletionGuard<'a>(&'a SharedDispatch);

impl<'a> Drop for WorkerCompletionGuard<'a> {
    #[inline]
    fn drop(&mut self) {
        self.0.completed_workers.0.fetch_add(1, Ordering::AcqRel);
    }
}

struct CallerBarrierGuard<'a> {
    shared: &'a SharedDispatch,
    num_workers: usize,
}

impl<'a> CallerBarrierGuard<'a> {
    #[inline]
    fn wait_now(&self) {
        while self.shared.completed_workers.0.load(Ordering::Acquire) < self.num_workers {
            cpu_relax();
        }
    }
}

impl<'a> Drop for CallerBarrierGuard<'a> {
    #[inline]
    fn drop(&mut self) {
        self.wait_now();
    }
}

pub struct Zen5SpinPool {
    num_workers: usize,
    worker0_mask: Option<usize>,
    dispatch_lock: Mutex<()>,
    shared: Arc<SharedDispatch>,
    handles: Vec<JoinHandle<()>>,
}

impl Zen5SpinPool {
    /// `num_threads`: 推荐在 Ryzen AI 9 H 365 (4x Zen 5 + 6x Zen 5c) 上设为 10（或 8）。
    pub fn new(num_threads: usize, pin_zen5_cores: bool) -> Self {
        let total = num_threads.max(1);
        let num_workers = total.saturating_sub(1); // 主线程本身担任 worker 0
        let shared = Arc::new(SharedDispatch {
            meta: CacheAligned(DispatchMeta {
                total_items: AtomicUsize::new(0),
                per_worker_mode: AtomicBool::new(false),
                fn_ptr: AtomicPtr::new(std::ptr::null_mut()),
                ctx_ptr: AtomicPtr::new(std::ptr::null_mut()),
            }),
            gen_shutdown: CacheAligned((AtomicUsize::new(0), AtomicBool::new(false))),
            completed_workers: CacheAligned(AtomicUsize::new(0)),
            worker_panicked: CacheAligned(AtomicBool::new(false)),
            park_state: CacheAligned((AtomicUsize::new(0), Mutex::new(()), Condvar::new())),
        });

        let core_masks: Vec<usize> = if pin_zen5_cores {
            let detected = query_physical_core_masks();
            if !detected.is_empty() {
                detected.into_iter().map(|(_, m)| m).collect()
            } else {
                (0..total).map(|i| 0b11usize << ((i * 2) % 62)).collect()
            }
        } else {
            Vec::new()
        };

        let pick_smt_mask = |idx: usize| -> Option<usize> {
            if !pin_zen5_cores || core_masks.is_empty() {
                return None;
            }
            let raw = core_masks[idx % core_masks.len()];
            let primary = raw & raw.wrapping_neg();
            if primary == 0 {
                return Some(raw);
            }
            if idx < core_masks.len() {
                Some(primary)
            } else {
                let sibling = raw ^ primary;
                if sibling != 0 { Some(sibling) } else { Some(primary) }
            }
        };

        let worker0_mask = pick_smt_mask(0);
        if let Some(m0) = worker0_mask {
            let _ = pin_current_thread_to_mask(m0);
        }

        let mut handles = Vec::with_capacity(num_workers);
        for worker_idx in 1..total {
            let sh = Arc::clone(&shared);
            let worker_mask = pick_smt_mask(worker_idx);
            let h = thread::Builder::new()
                .name(format!("zen5-simd-{worker_idx}"))
                .stack_size(4 * 1024 * 1024)
                .spawn(move || {
                    if let Some(mask) = worker_mask {
                        let _ = pin_current_thread_to_mask(mask);
                    }
                    let mut seen_gen = 0usize;
                    loop {
                        let mut spins = 0u32;
                        let mut woke = false;
                        while spins < MAX_ACTIVE_SPINS {
                            if sh.gen_shutdown.0 .1.load(Ordering::Acquire) {
                                return;
                            }
                            let cur = sh.gen_shutdown.0 .0.load(Ordering::Acquire);
                            if cur != seen_gen {
                                seen_gen = cur;
                                woke = true;
                                break;
                            }
                            cpu_relax();
                            spins += 1;
                        }
                        if !woke {
                            sh.park_state.0 .0.fetch_add(1, Ordering::SeqCst);
                            {
                                let mut guard = sh
                                    .park_state
                                    .0
                                     .1
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                loop {
                                    if sh.gen_shutdown.0 .1.load(Ordering::SeqCst) {
                                        drop(guard);
                                        sh.park_state.0 .0.fetch_sub(1, Ordering::SeqCst);
                                        return;
                                    }
                                    let cur = sh.gen_shutdown.0 .0.load(Ordering::SeqCst);
                                    if cur != seen_gen {
                                        seen_gen = cur;
                                        break;
                                    }
                                    guard = sh
                                        .park_state
                                        .0
                                         .2
                                        .wait(guard)
                                        .unwrap_or_else(|e| e.into_inner());
                                }
                            }
                            sh.park_state.0 .0.fetch_sub(1, Ordering::SeqCst);
                        }

                        {
                            let _done = WorkerCompletionGuard(&sh);
                            let _reent = ReentrancyFlagGuard::enter();
                            let res = catch_unwind(AssertUnwindSafe(|| {
                                run_worker_slice(&sh, worker_idx, total);
                            }));
                            if res.is_err() {
                                sh.worker_panicked.0.store(true, Ordering::Release);
                            }
                        }
                    }
                })
                .expect("failed to spawn zen5 worker");
            handles.push(h);
        }

        Self {
            num_workers,
            worker0_mask,
            dispatch_lock: Mutex::new(()),
            shared,
            handles,
        }
    }

    /// 确保当前调用线程（承担 worker 0 角色）已绑定到 Zen 5 主核并具备 `ABOVE_NORMAL` 优先级
    #[inline]
    pub fn ensure_caller_pinned(&self) {
        if let Some(mask) = self.worker0_mask {
            thread_local! {
                static PINNED_MASK: Cell<usize> = const { Cell::new(0) };
            }
            PINNED_MASK.with(|cell| {
                if cell.get() != mask && pin_current_thread_to_mask(mask) {
                    cell.set(mask);
                }
            });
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
        self.ensure_caller_pinned();
        let total_threads = self.num_workers + 1;
        if total_threads == 1 || total_items == 1 || IN_SPINPOOL_WORKER.with(|c| c.get()) {
            body(0, total_items);
            return;
        }

        let _serial = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), start: usize, end: usize) {
            let closure = &*(ctx as *const F);
            closure(start, end);
        }

        let tramp: ErasedTaskFn = trampoline::<F>;
        self.shared.meta.0.total_items.store(total_items, Ordering::Relaxed);
        self.shared.meta.0.per_worker_mode.store(false, Ordering::Relaxed);
        self.shared.meta.0.fn_ptr.store(tramp as *mut (), Ordering::Relaxed);
        self.shared
            .meta
            .0
            .ctx_ptr
            .store((&body as *const F) as *mut (), Ordering::Relaxed);
        self.shared.completed_workers.0.store(0, Ordering::Relaxed);
        self.shared.worker_panicked.0.store(false, Ordering::Relaxed);

        let barrier = CallerBarrierGuard {
            shared: &self.shared,
            num_workers: self.num_workers,
        };
        self.shared.gen_shutdown.0 .0.fetch_add(1, Ordering::SeqCst);
        if self.shared.park_state.0 .0.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .shared
                .park_state
                .0
                 .1
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.park_state.0 .2.notify_all();
        }

        let caller_res = {
            let _reent = ReentrancyFlagGuard::enter();
            catch_unwind(AssertUnwindSafe(|| {
                run_worker_slice(&self.shared, 0, total_threads);
            }))
        };
        barrier.wait_now();
        drop(barrier);
        if let Err(payload) = caller_res {
            resume_unwind(payload);
        }
        assert!(
            !self.shared.worker_panicked.0.load(Ordering::Acquire),
            "Zen5SpinPool worker panicked during parallel_for"
        );
    }

    /// 异构核心友好的动态窃取 `parallel_for`：Zen 5 大核自然抢占更多分片，消除 Zen 5c 拖尾屏障
    pub fn parallel_for_dynamic<F>(&self, total_items: usize, min_chunk: usize, body: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total_items == 0 {
            return;
        }
        self.ensure_caller_pinned();
        let total_threads = self.num_workers + 1;
        let chunk = min_chunk.max(1);
        if total_threads == 1 || total_items <= chunk || IN_SPINPOOL_WORKER.with(|c| c.get()) {
            body(0, total_items);
            return;
        }
        let cursor = CacheAligned(AtomicUsize::new(0));
        self.parallel_for_workers(|_, _| loop {
            let start = cursor.0.fetch_add(chunk, Ordering::Relaxed);
            if start >= total_items {
                break;
            }
            let end = (start + chunk).min(total_items);
            body(start, end);
        });
    }

    /// 广播调用 `body(worker_idx, total_threads)`，每个工作线程仅执行 1 次（用于动态无锁窃取任务）
    pub fn parallel_for_workers<F>(&self, body: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let total_threads = self.num_workers + 1;
        if total_threads == 1 || IN_SPINPOOL_WORKER.with(|c| c.get()) {
            self.ensure_caller_pinned();
            body(0, 1);
            return;
        }
        self.ensure_caller_pinned();

        let _serial = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            worker_idx: usize,
            total_threads: usize,
        ) {
            let closure = &*(ctx as *const F);
            closure(worker_idx, total_threads);
        }

        let tramp: ErasedTaskFn = trampoline::<F>;
        self.shared.meta.0.per_worker_mode.store(true, Ordering::Relaxed);
        self.shared.meta.0.fn_ptr.store(tramp as *mut (), Ordering::Relaxed);
        self.shared
            .meta
            .0
            .ctx_ptr
            .store((&body as *const F) as *mut (), Ordering::Relaxed);
        self.shared.completed_workers.0.store(0, Ordering::Relaxed);
        self.shared.worker_panicked.0.store(false, Ordering::Relaxed);

        let barrier = CallerBarrierGuard {
            shared: &self.shared,
            num_workers: self.num_workers,
        };
        self.shared.gen_shutdown.0 .0.fetch_add(1, Ordering::SeqCst);
        if self.shared.park_state.0 .0.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .shared
                .park_state
                .0
                 .1
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.park_state.0 .2.notify_all();
        }

        let caller_res = {
            let _reent = ReentrancyFlagGuard::enter();
            catch_unwind(AssertUnwindSafe(|| {
                body(0, total_threads);
            }))
        };
        barrier.wait_now();
        drop(barrier);
        if let Err(payload) = caller_res {
            resume_unwind(payload);
        }
        assert!(
            !self.shared.worker_panicked.0.load(Ordering::Acquire),
            "Zen5SpinPool worker panicked during parallel_for_workers"
        );
    }
}

#[inline(always)]
fn run_worker_slice(sh: &SharedDispatch, worker_idx: usize, total_threads: usize) {
    let raw_fn = sh.meta.0.fn_ptr.load(Ordering::Relaxed);
    let raw_ctx = sh.meta.0.ctx_ptr.load(Ordering::Relaxed) as *const ();
    if sh.meta.0.per_worker_mode.load(Ordering::Relaxed) {
        unsafe {
            let f: ErasedTaskFn = std::mem::transmute(raw_fn);
            f(raw_ctx, worker_idx, total_threads);
        }
        return;
    }
    let n = sh.meta.0.total_items.load(Ordering::Relaxed);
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
        self.shared.gen_shutdown.0 .1.store(true, Ordering::SeqCst);
        {
            let _guard = self
                .shared
                .park_state
                .0
                 .1
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.park_state.0 .2.notify_all();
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

    #[test]
    fn test_spinpool_concurrent_callers_and_reentrant_dispatch() {
        let pool = Arc::new(Zen5SpinPool::new(4, false));
        let mut threads = Vec::new();
        for t in 0..4usize {
            let p = Arc::clone(&pool);
            threads.push(std::thread::spawn(move || {
                for iter in 0..16usize {
                    let sum = AtomicUsize::new(0);
                    p.parallel_for_dynamic(32, 4, |s, e| {
                        // Nested reentrant call on same pool must fall back sequentially without deadlock
                        let inner = AtomicUsize::new(0);
                        p.parallel_for(4, |is, ie| {
                            inner.fetch_add(ie - is, Ordering::Relaxed);
                        });
                        assert_eq!(inner.load(Ordering::Relaxed), 4);
                        for i in s..e {
                            sum.fetch_add(i + 1 + t + iter, Ordering::Relaxed);
                        }
                    });
                    let expected: usize = (0..32).map(|i| i + 1 + t + iter).sum();
                    assert_eq!(sum.load(Ordering::Relaxed), expected);
                }
            }));
        }
        for h in threads {
            h.join().expect("caller thread cleanly joined");
        }
    }
}
