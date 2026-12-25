//! AVX-512F 向量化 Gated DeltaNet (GDN) 循环状态步进内核 (`gdn_recurrent_step_zen5`)。
//!
//! 对齐 Qwen4-35B-A3B (`32 V-heads x 128 x 128` BF16 状态矩阵)：
//! - 全程 ZMM 寄存器驻留 `k_h[0..128]` (8 ZMM) 与 `q_h[0..128]` (8 ZMM)，单次读取 `state_bf16` 行完成
//!   `sk = <S[i], k>`、RNE 精确 `f32 -> bf16` 原地状态写回及 `sq = <S_new[i], q>`，消除 2 次 DRAM 往返；
//! - 融合每头可选 RMSNorm (`linear_attn.norm.weight [128]`) 与 SiLU / Sigmoid 门控。

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::q8_dense::{bf16_to_f32, f32_to_bf16};
use crate::spinpool::Zen5SpinPool;

#[inline(always)]
fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline(always)]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

pub fn gdn_recurrent_step_zen5(
    state_bf16: &mut [u16],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    beta: &[f32],
    gate: &[f32],
    norm_weight: Option<&[f32]>,
    rms_eps: f32,
    use_silu_gate: bool,
    out: &mut [f32],
    pool: &Zen5SpinPool,
) {
    let v_heads = alpha.len();
    let dim = 128usize;
    if v_heads == 0 {
        return;
    }
    debug_assert!(state_bf16.len() >= v_heads * dim * dim);
    debug_assert!(v.len() >= v_heads * dim);
    debug_assert!(gate.len() >= v_heads * dim);
    debug_assert!(out.len() >= v_heads * dim);
    debug_assert!(norm_weight.map(|w| w.len() >= dim).unwrap_or(true));

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("fma");
    #[cfg(target_arch = "x86_64")]
    let use_avx512_bf16 = use_avx512 && std::is_x86_feature_detected!("avx512bf16");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512_bf16 = false;

    let state_addr = state_bf16.as_mut_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let nw_slice = norm_weight.filter(|w| w.len() >= dim);
    let q_heads = (q.len() / dim).max(1);
    let next_head = AtomicUsize::new(0);

    pool.parallel_for_workers(|_worker_idx, _num_workers| {
        let s_base = state_addr as *mut u16;
        let o_base = out_addr as *mut f32;

        loop {
            let vh = next_head.fetch_add(1, Ordering::Relaxed);
            if vh >= v_heads {
                break;
            }
            let qkh = (vh / (v_heads / q_heads).max(1)).min(q_heads - 1);
            let q_h = &q[qkh * dim..(qkh + 1) * dim];
            let k_h = &k[qkh * dim..(qkh + 1) * dim];
            let v_h = &v[vh * dim..(vh + 1) * dim];
            let g_h = &gate[vh * dim..(vh + 1) * dim];
            let a = alpha[vh];
            let b = beta[vh];

            unsafe {
                let s_mat =
                    std::slice::from_raw_parts_mut(s_base.add(vh * dim * dim), dim * dim);
                let o_h = std::slice::from_raw_parts_mut(o_base.add(vh * dim), dim);

                if use_avx512_bf16 {
                    #[cfg(target_arch = "x86_64")]
                    gdn_head_step_avx512_bf16(
                        s_mat,
                        q_h,
                        k_h,
                        v_h,
                        a,
                        b,
                        g_h,
                        nw_slice,
                        rms_eps,
                        use_silu_gate,
                        o_h,
                    );
                } else if use_avx512 {
                    #[cfg(target_arch = "x86_64")]
                    gdn_head_step_avx512(
                        s_mat,
                        q_h,
                        k_h,
                        v_h,
                        a,
                        b,
                        g_h,
                        nw_slice,
                        rms_eps,
                        use_silu_gate,
                        o_h,
                    );
                } else {
                    gdn_head_step_scalar(
                        s_mat,
                        q_h,
                        k_h,
                        v_h,
                        a,
                        b,
                        g_h,
                        nw_slice,
                        rms_eps,
                        use_silu_gate,
                        o_h,
                    );
                }
            }
        }
    });
}

/// Multi-slot continuous-batching GDN recurrence:
/// advances `batch = slot_states.len()` independent slots in ONE SpinPool barrier across
/// `batch * v_heads` independent `(slot, head)` tasks, keeping every slot's state isolated.
#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_multi_slot_zen5(
    slot_states: &mut [&mut [u16]],
    qkv_batch: &[f32],
    qkv_stride: usize,
    gate_batch: &[f32],
    gate_stride: usize,
    gate_offset: usize,
    alpha_batch: &[f32],
    beta_batch: &[f32],
    v_heads: usize,
    q_heads: usize,
    norm_weight: Option<&[f32]>,
    rms_eps: f32,
    use_silu_gate: bool,
    out_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    let dim = 128usize;
    let head_elems = dim * dim;
    let batch = slot_states.len();
    if batch == 0 || v_heads == 0 || q_heads == 0 {
        return;
    }
    debug_assert!(qkv_stride >= (2 * q_heads + v_heads) * dim);
    debug_assert!(qkv_batch.len() >= batch * qkv_stride);
    debug_assert!(gate_offset + v_heads * dim <= gate_stride);
    debug_assert!(gate_batch.len() >= batch * gate_stride);
    debug_assert!(alpha_batch.len() >= batch * v_heads);
    debug_assert!(beta_batch.len() >= batch * v_heads);
    debug_assert!(out_batch.len() >= batch * v_heads * dim);
    debug_assert!(norm_weight.map(|w| w.len() >= dim).unwrap_or(true));

    let mut stack_ptrs = [0usize; 64];
    let mut heap_ptrs: Vec<usize> = Vec::new();
    let ptrs_slice: &[usize] = if batch <= stack_ptrs.len() {
        for (i, st) in slot_states.iter_mut().enumerate() {
            debug_assert!(st.len() >= v_heads * head_elems);
            stack_ptrs[i] = st.as_mut_ptr() as usize;
        }
        &stack_ptrs[..batch]
    } else {
        heap_ptrs.reserve(batch);
        for st in slot_states.iter_mut() {
            debug_assert!(st.len() >= v_heads * head_elems);
            heap_ptrs.push(st.as_mut_ptr() as usize);
        }
        &heap_ptrs
    };

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("fma");
    #[cfg(target_arch = "x86_64")]
    let use_avx512_bf16 = use_avx512 && std::is_x86_feature_detected!("avx512bf16");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512_bf16 = false;

    let out_addr = out_batch.as_mut_ptr() as usize;
    let nw_slice = norm_weight.filter(|w| w.len() >= dim);
    let k_off = q_heads * dim;
    let v_off = 2 * q_heads * dim;
    let out_stride = v_heads * dim;
    let group_ratio = (v_heads / q_heads).max(1);
    let total_tasks = batch * v_heads;
    let next_task = AtomicUsize::new(0);

    pool.parallel_for_workers(|_worker_idx, _num_workers| {
        let o_base = out_addr as *mut f32;
        loop {
            let task = next_task.fetch_add(1, Ordering::Relaxed);
            if task >= total_tasks {
                break;
            }
            let slot = task / v_heads;
            let vh = task % v_heads;
            let qkh = (vh / group_ratio).min(q_heads - 1);
            let qkv_base = slot * qkv_stride;
            let q_h = &qkv_batch[qkv_base + qkh * dim..qkv_base + (qkh + 1) * dim];
            let k_h = &qkv_batch[qkv_base + k_off + qkh * dim..qkv_base + k_off + (qkh + 1) * dim];
            let v_h = &qkv_batch[qkv_base + v_off + vh * dim..qkv_base + v_off + (vh + 1) * dim];
            let g_base = slot * gate_stride + gate_offset + vh * dim;
            let g_h = &gate_batch[g_base..g_base + dim];
            let a = alpha_batch[slot * v_heads + vh];
            let b = beta_batch[slot * v_heads + vh];

            unsafe {
                let s_mat = std::slice::from_raw_parts_mut(
                    (ptrs_slice[slot] as *mut u16).add(vh * head_elems),
                    head_elems,
                );
                let o_h = std::slice::from_raw_parts_mut(
                    o_base.add(slot * out_stride + vh * dim),
                    dim,
                );
                if use_avx512_bf16 {
                    #[cfg(target_arch = "x86_64")]
                    gdn_head_step_avx512_bf16(
                        s_mat,
                        q_h,
                        k_h,
                        v_h,
                        a,
                        b,
                        g_h,
                        nw_slice,
                        rms_eps,
                        use_silu_gate,
                        o_h,
                    );
                } else if use_avx512 {
                    #[cfg(target_arch = "x86_64")]
                    gdn_head_step_avx512(
                        s_mat,
                        q_h,
                        k_h,
                        v_h,
                        a,
                        b,
                        g_h,
                        nw_slice,
                        rms_eps,
                        use_silu_gate,
                        o_h,
                    );
                } else {
                    gdn_head_step_scalar(
                        s_mat,
                        q_h,
                        k_h,
                        v_h,
                        a,
                        b,
                        g_h,
                        nw_slice,
                        rms_eps,
                        use_silu_gate,
                        o_h,
                    );
                }
            }
        }
    });
}

/// Head-outer, token-inner batched GDN recurrence:
/// runs ONE spin-pool barrier per layer and keeps each head's `32 KiB` (`128x128` BF16) state
/// L1d-resident across all `batch` tokens. Optional `state_snaps` captures post-token states for
/// `t < snap_count` directly from L1 while hot.
#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_batch_zen5(
    state_bf16: &mut [u16],
    qkv_batch: &[f32],
    qkv_stride: usize,
    gate_batch: &[f32],
    gate_stride: usize,
    gate_offset: usize,
    alpha_batch: &[f32],
    beta_batch: &[f32],
    batch: usize,
    v_heads: usize,
    q_heads: usize,
    norm_weight: Option<&[f32]>,
    rms_eps: f32,
    use_silu_gate: bool,
    out_batch: &mut [f32],
    state_snaps: Option<&mut [&mut [u16]]>,
    pool: &Zen5SpinPool,
) {
    let dim = 128usize;
    let head_elems = dim * dim;
    if batch == 0 || v_heads == 0 || q_heads == 0 {
        return;
    }
    debug_assert!(state_bf16.len() >= v_heads * head_elems);
    debug_assert!(qkv_stride >= (2 * q_heads + v_heads) * dim);
    debug_assert!(qkv_batch.len() >= batch * qkv_stride);
    debug_assert!(gate_offset + v_heads * dim <= gate_stride);
    debug_assert!(gate_batch.len() >= batch * gate_stride);
    debug_assert!(alpha_batch.len() >= batch * v_heads);
    debug_assert!(beta_batch.len() >= batch * v_heads);
    debug_assert!(out_batch.len() >= batch * v_heads * dim);
    debug_assert!(norm_weight.map(|w| w.len() >= dim).unwrap_or(true));

    let mut snap_ptrs = [0usize; 32];
    let mut snap_count = 0usize;
    if let Some(snaps) = state_snaps {
        let max_snaps = snaps.len().min(batch.saturating_sub(1)).min(32);
        for t in 0..max_snaps {
            if snaps[t].len() >= v_heads * head_elems {
                snap_ptrs[t] = snaps[t].as_mut_ptr() as usize;
                snap_count += 1;
            } else {
                break;
            }
        }
    }

    if snap_count == 0 && batch >= 16 {
        gdn_chunkwise_prefill_zen5(
            state_bf16,
            qkv_batch,
            qkv_stride,
            gate_batch,
            gate_stride,
            gate_offset,
            alpha_batch,
            beta_batch,
            batch,
            v_heads,
            q_heads,
            norm_weight,
            rms_eps,
            use_silu_gate,
            out_batch,
            pool,
        );
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("fma");
    #[cfg(target_arch = "x86_64")]
    let use_avx512_bf16 = use_avx512 && std::is_x86_feature_detected!("avx512bf16");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512_bf16 = false;

    let state_addr = state_bf16.as_mut_ptr() as usize;
    let out_addr = out_batch.as_mut_ptr() as usize;
    let nw_slice = norm_weight.filter(|w| w.len() >= dim);
    let q_off = 0usize;
    let k_off = q_heads * dim;
    let v_off = 2 * q_heads * dim;
    let out_stride = v_heads * dim;
    let group_ratio = (v_heads / q_heads).max(1);
    let next_head = AtomicUsize::new(0);

    pool.parallel_for_workers(|_worker_idx, _num_workers| {
        let s_base = state_addr as *mut u16;
        let o_base = out_addr as *mut f32;

        loop {
            let vh = next_head.fetch_add(1, Ordering::Relaxed);
            if vh >= v_heads {
                break;
            }
            let qkh = (vh / group_ratio).min(q_heads - 1);
            let s_mat = unsafe {
                std::slice::from_raw_parts_mut(s_base.add(vh * head_elems), head_elems)
            };

            for t in 0..batch {
                let qkv_base = t * qkv_stride;
                let q_h = &qkv_batch[qkv_base + q_off + qkh * dim..qkv_base + q_off + (qkh + 1) * dim];
                let k_h = &qkv_batch[qkv_base + k_off + qkh * dim..qkv_base + k_off + (qkh + 1) * dim];
                let v_h = &qkv_batch[qkv_base + v_off + vh * dim..qkv_base + v_off + (vh + 1) * dim];
                let g_base = t * gate_stride + gate_offset + vh * dim;
                let g_h = &gate_batch[g_base..g_base + dim];
                let a = alpha_batch[t * v_heads + vh];
                let b = beta_batch[t * v_heads + vh];

                unsafe {
                    let o_h =
                        std::slice::from_raw_parts_mut(o_base.add(t * out_stride + vh * dim), dim);

                    if use_avx512_bf16 {
                        #[cfg(target_arch = "x86_64")]
                        gdn_head_step_avx512_bf16(
                            s_mat,
                            q_h,
                            k_h,
                            v_h,
                            a,
                            b,
                            g_h,
                            nw_slice,
                            rms_eps,
                            use_silu_gate,
                            o_h,
                        );
                    } else if use_avx512 {
                        #[cfg(target_arch = "x86_64")]
                        gdn_head_step_avx512(
                            s_mat,
                            q_h,
                            k_h,
                            v_h,
                            a,
                            b,
                            g_h,
                            nw_slice,
                            rms_eps,
                            use_silu_gate,
                            o_h,
                        );
                    } else {
                        gdn_head_step_scalar(
                            s_mat,
                            q_h,
                            k_h,
                            v_h,
                            a,
                            b,
                            g_h,
                            nw_slice,
                            rms_eps,
                            use_silu_gate,
                            o_h,
                        );
                    }

                    if t < snap_count {
                        let dst_p = (snap_ptrs[t] as *mut u16).add(vh * head_elems);
                        std::ptr::copy_nonoverlapping(s_mat.as_ptr(), dst_p, head_elems);
                    }
                }
            }
        }
    });
}

/// Chunkwise Parallel WY-GDN prefill kernel (`CHUNK = 32`).
///
/// Exact algebraic reformulation of `gdn_head_step_scalar`:
/// `S_r = gamma_init[r] * S_init + sum_{s=0..=r} gamma[r][s] * delta_s k_s^T`,
/// `delta_r + sum_{s<r} b_r * gamma[r][s] * (k_r . k_s) * delta_s = b_r * (v_r - gamma_init[r] * (S_init k_r))`.
/// Loads each head's BF16 state ONCE into L2-resident FP32 `[128 x 128]`, processes 32 tokens with
/// AVX-512F `4x4` matmul and `4x64` outer-product state-update microkernels, and writes BF16 back ONCE.
#[allow(clippy::too_many_arguments)]
pub fn gdn_chunkwise_prefill_zen5(
    state_bf16: &mut [u16],
    qkv_batch: &[f32],
    qkv_stride: usize,
    gate_batch: &[f32],
    gate_stride: usize,
    gate_offset: usize,
    alpha_batch: &[f32],
    beta_batch: &[f32],
    batch: usize,
    v_heads: usize,
    q_heads: usize,
    norm_weight: Option<&[f32]>,
    rms_eps: f32,
    use_silu_gate: bool,
    out_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    let dim = 128usize;
    let head_elems = dim * dim;
    if batch == 0 || v_heads == 0 || q_heads == 0 {
        return;
    }
    debug_assert!(state_bf16.len() >= v_heads * head_elems);
    debug_assert!(qkv_stride >= (2 * q_heads + v_heads) * dim);
    debug_assert!(qkv_batch.len() >= batch * qkv_stride);
    debug_assert!(gate_offset + v_heads * dim <= gate_stride);
    debug_assert!(gate_batch.len() >= batch * gate_stride);
    debug_assert!(alpha_batch.len() >= batch * v_heads);
    debug_assert!(beta_batch.len() >= batch * v_heads);
    debug_assert!(out_batch.len() >= batch * v_heads * dim);
    debug_assert!(norm_weight.map(|w| w.len() >= dim).unwrap_or(true));

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("fma");
    #[cfg(target_arch = "x86_64")]
    let use_avx512_bf16 = use_avx512 && std::is_x86_feature_detected!("avx512bf16");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512_bf16 = false;

    let state_addr = state_bf16.as_mut_ptr() as usize;
    let out_addr = out_batch.as_mut_ptr() as usize;
    let nw_slice = norm_weight.filter(|w| w.len() >= dim);
    let k_off = q_heads * dim;
    let v_off = 2 * q_heads * dim;
    let out_stride = v_heads * dim;
    let group_ratio = (v_heads / q_heads).max(1);
    let next_head = AtomicUsize::new(0);

    pool.parallel_for_workers(|_worker_idx, _num_workers| {
        let s_base = state_addr as *mut u16;
        let o_base = out_addr as *mut f32;

        loop {
            let vh = next_head.fetch_add(1, Ordering::Relaxed);
            if vh >= v_heads {
                break;
            }
            let qkh = (vh / group_ratio).min(q_heads - 1);
            unsafe {
                let s_mat =
                    std::slice::from_raw_parts_mut(s_base.add(vh * head_elems), head_elems);
                if use_avx512 {
                    #[cfg(target_arch = "x86_64")]
                    gdn_head_chunkwise_wy_avx512(
                        s_mat,
                        qkv_batch,
                        qkv_stride,
                        k_off,
                        v_off,
                        qkh,
                        vh,
                        gate_batch,
                        gate_stride,
                        gate_offset,
                        alpha_batch,
                        beta_batch,
                        batch,
                        v_heads,
                        out_stride,
                        nw_slice,
                        rms_eps,
                        use_silu_gate,
                        use_avx512_bf16,
                        o_base,
                    );
                } else {
                    gdn_head_chunkwise_wy_scalar(
                        s_mat,
                        qkv_batch,
                        qkv_stride,
                        k_off,
                        v_off,
                        qkh,
                        vh,
                        gate_batch,
                        gate_stride,
                        gate_offset,
                        alpha_batch,
                        beta_batch,
                        batch,
                        v_heads,
                        out_stride,
                        nw_slice,
                        rms_eps,
                        use_silu_gate,
                        o_base,
                    );
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
unsafe fn gdn_head_chunkwise_wy_scalar(
    s_mat: &mut [u16],
    qkv_batch: &[f32],
    qkv_stride: usize,
    k_off: usize,
    v_off: usize,
    qkh: usize,
    vh: usize,
    gate_batch: &[f32],
    gate_stride: usize,
    gate_offset: usize,
    alpha_batch: &[f32],
    beta_batch: &[f32],
    batch: usize,
    v_heads: usize,
    out_stride: usize,
    norm_weight: Option<&[f32]>,
    rms_eps: f32,
    use_silu_gate: bool,
    o_base: *mut f32,
) {
    const DIM: usize = 128;
    const CHUNK: usize = 32;
    let mut s_f32 = [0.0f32; DIM * DIM];
    for idx in 0..DIM * DIM {
        s_f32[idx] = bf16_to_f32(s_mat[idx]);
    }
    let mut q_chk = [[0.0f32; DIM]; CHUNK];
    let mut k_chk = [[0.0f32; DIM]; CHUNK];
    let mut delta = [[0.0f32; DIM]; CHUNK];
    let mut p_mat = [[0.0f32; DIM]; CHUNK];
    let mut b_chk = [0.0f32; CHUNK];
    let mut gamma_init = [0.0f32; CHUNK];
    let mut gamma = [[0.0f32; CHUNK]; CHUNK];

    let mut c0 = 0usize;
    while c0 < batch {
        let len = (batch - c0).min(CHUNK);
        for r in 0..len {
            let t = c0 + r;
            let qkv_base = t * qkv_stride;
            q_chk[r].copy_from_slice(&qkv_batch[qkv_base + qkh * DIM..qkv_base + (qkh + 1) * DIM]);
            k_chk[r].copy_from_slice(
                &qkv_batch[qkv_base + k_off + qkh * DIM..qkv_base + k_off + (qkh + 1) * DIM],
            );
            delta[r].copy_from_slice(
                &qkv_batch[qkv_base + v_off + vh * DIM..qkv_base + v_off + (vh + 1) * DIM],
            );
            let a = alpha_batch[t * v_heads + vh];
            b_chk[r] = beta_batch[t * v_heads + vh];
            gamma_init[r] = if r == 0 { a } else { gamma_init[r - 1] * a };
            gamma[r][r] = 1.0f32;
            for s in 0..r {
                gamma[r][s] = gamma[r - 1][s] * a;
            }
        }

        // GEMM #1: p_mat = K * S^T
        for r in 0..len {
            for i in 0..DIM {
                let mut acc = 0.0f32;
                let s_row = &s_f32[i * DIM..(i + 1) * DIM];
                for j in 0..DIM {
                    acc = k_chk[r][j].mul_add(s_row[j], acc);
                }
                p_mat[r][i] = acc;
            }
        }

        // (I + M) Delta = R
        for r in 0..len {
            let b = b_chk[r];
            let gi = gamma_init[r];
            for i in 0..DIM {
                delta[r][i] = b * (delta[r][i] - gi * p_mat[r][i]);
            }
            for s in 0..r {
                let mut kk = 0.0f32;
                for j in 0..DIM {
                    kk = k_chk[r][j].mul_add(k_chk[s][j], kk);
                }
                let m_rs = b * gamma[r][s] * kk;
                for i in 0..DIM {
                    delta[r][i] -= m_rs * delta[s][i];
                }
            }
        }

        // GEMM #2: p_mat reused as o_inter = Q * S^T
        for r in 0..len {
            for i in 0..DIM {
                let mut acc = 0.0f32;
                let s_row = &s_f32[i * DIM..(i + 1) * DIM];
                for j in 0..DIM {
                    acc = q_chk[r][j].mul_add(s_row[j], acc);
                }
                p_mat[r][i] = acc;
            }
        }

        // Intra-chunk output + finalize
        for r in 0..len {
            let gi = gamma_init[r];
            let mut raw_o = [0.0f32; DIM];
            for i in 0..DIM {
                raw_o[i] = gi * p_mat[r][i];
            }
            for s in 0..=r {
                let mut qk = 0.0f32;
                for j in 0..DIM {
                    qk = q_chk[r][j].mul_add(k_chk[s][j], qk);
                }
                let w_rs = gamma[r][s] * qk;
                for i in 0..DIM {
                    raw_o[i] = w_rs.mul_add(delta[s][i], raw_o[i]);
                }
            }
            let t = c0 + r;
            let g_base = t * gate_stride + gate_offset + vh * DIM;
            let g_h = &gate_batch[g_base..g_base + DIM];
            let o_h = std::slice::from_raw_parts_mut(o_base.add(t * out_stride + vh * DIM), DIM);
            finalize_gdn_head_output(&raw_o, g_h, norm_weight, rms_eps, use_silu_gate, o_h);
        }

        // GEMM #3: State update
        let g_last = gamma_init[len - 1];
        for s in 0..len {
            let g_s = gamma[len - 1][s];
            for i in 0..DIM {
                delta[s][i] *= g_s;
            }
        }
        for i in 0..DIM {
            let s_row = &mut s_f32[i * DIM..(i + 1) * DIM];
            for j in 0..DIM {
                let mut acc = g_last * s_row[j];
                for s in 0..len {
                    acc = delta[s][i].mul_add(k_chk[s][j], acc);
                }
                s_row[j] = acc;
            }
        }

        c0 += len;
    }

    for idx in 0..DIM * DIM {
        s_mat[idx] = f32_to_bf16(s_f32[idx]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma")]
unsafe fn matmul_rows_x_s_t_avx512(
    a_rows: &[[f32; 128]; 32],
    len: usize,
    s_f32: &[f32; 128 * 128],
    out: &mut [[f32; 128]; 32],
) {
    use std::arch::x86_64::*;

    let s_ptr = s_f32.as_ptr();
    let mut r = 0usize;
    while r + 4 <= len {
        let a0 = a_rows[r].as_ptr();
        let a1 = a_rows[r + 1].as_ptr();
        let a2 = a_rows[r + 2].as_ptr();
        let a3 = a_rows[r + 3].as_ptr();
        let mut i = 0usize;
        while i < 128 {
            let s0 = s_ptr.add(i * 128);
            let s1 = s_ptr.add((i + 1) * 128);
            let s2 = s_ptr.add((i + 2) * 128);
            let s3 = s_ptr.add((i + 3) * 128);

            let mut c00 = _mm512_setzero_ps();
            let mut c01 = _mm512_setzero_ps();
            let mut c02 = _mm512_setzero_ps();
            let mut c03 = _mm512_setzero_ps();
            let mut c10 = _mm512_setzero_ps();
            let mut c11 = _mm512_setzero_ps();
            let mut c12 = _mm512_setzero_ps();
            let mut c13 = _mm512_setzero_ps();
            let mut c20 = _mm512_setzero_ps();
            let mut c21 = _mm512_setzero_ps();
            let mut c22 = _mm512_setzero_ps();
            let mut c23 = _mm512_setzero_ps();
            let mut c30 = _mm512_setzero_ps();
            let mut c31 = _mm512_setzero_ps();
            let mut c32 = _mm512_setzero_ps();
            let mut c33 = _mm512_setzero_ps();

            let mut j = 0usize;
            while j < 128 {
                let sv0 = _mm512_loadu_ps(s0.add(j));
                let sv1 = _mm512_loadu_ps(s1.add(j));
                let sv2 = _mm512_loadu_ps(s2.add(j));
                let sv3 = _mm512_loadu_ps(s3.add(j));

                let av0 = _mm512_loadu_ps(a0.add(j));
                c00 = _mm512_fmadd_ps(av0, sv0, c00);
                c01 = _mm512_fmadd_ps(av0, sv1, c01);
                c02 = _mm512_fmadd_ps(av0, sv2, c02);
                c03 = _mm512_fmadd_ps(av0, sv3, c03);

                let av1 = _mm512_loadu_ps(a1.add(j));
                c10 = _mm512_fmadd_ps(av1, sv0, c10);
                c11 = _mm512_fmadd_ps(av1, sv1, c11);
                c12 = _mm512_fmadd_ps(av1, sv2, c12);
                c13 = _mm512_fmadd_ps(av1, sv3, c13);

                let av2 = _mm512_loadu_ps(a2.add(j));
                c20 = _mm512_fmadd_ps(av2, sv0, c20);
                c21 = _mm512_fmadd_ps(av2, sv1, c21);
                c22 = _mm512_fmadd_ps(av2, sv2, c22);
                c23 = _mm512_fmadd_ps(av2, sv3, c23);

                let av3 = _mm512_loadu_ps(a3.add(j));
                c30 = _mm512_fmadd_ps(av3, sv0, c30);
                c31 = _mm512_fmadd_ps(av3, sv1, c31);
                c32 = _mm512_fmadd_ps(av3, sv2, c32);
                c33 = _mm512_fmadd_ps(av3, sv3, c33);

                j += 16;
            }

            _mm_storeu_ps(
                out[r].as_mut_ptr().add(i),
                crate::simd_ops::hsum4_avx512(c00, c01, c02, c03),
            );
            _mm_storeu_ps(
                out[r + 1].as_mut_ptr().add(i),
                crate::simd_ops::hsum4_avx512(c10, c11, c12, c13),
            );
            _mm_storeu_ps(
                out[r + 2].as_mut_ptr().add(i),
                crate::simd_ops::hsum4_avx512(c20, c21, c22, c23),
            );
            _mm_storeu_ps(
                out[r + 3].as_mut_ptr().add(i),
                crate::simd_ops::hsum4_avx512(c30, c31, c32, c33),
            );
            i += 4;
        }
        r += 4;
    }

    while r < len {
        let a0 = a_rows[r].as_ptr();
        let mut i = 0usize;
        while i < 128 {
            let s0 = s_ptr.add(i * 128);
            let s1 = s_ptr.add((i + 1) * 128);
            let s2 = s_ptr.add((i + 2) * 128);
            let s3 = s_ptr.add((i + 3) * 128);
            let mut c0 = _mm512_setzero_ps();
            let mut c1 = _mm512_setzero_ps();
            let mut c2 = _mm512_setzero_ps();
            let mut c3 = _mm512_setzero_ps();
            let mut j = 0usize;
            while j < 128 {
                let av = _mm512_loadu_ps(a0.add(j));
                c0 = _mm512_fmadd_ps(av, _mm512_loadu_ps(s0.add(j)), c0);
                c1 = _mm512_fmadd_ps(av, _mm512_loadu_ps(s1.add(j)), c1);
                c2 = _mm512_fmadd_ps(av, _mm512_loadu_ps(s2.add(j)), c2);
                c3 = _mm512_fmadd_ps(av, _mm512_loadu_ps(s3.add(j)), c3);
                j += 16;
            }
            _mm_storeu_ps(
                out[r].as_mut_ptr().add(i),
                crate::simd_ops::hsum4_avx512(c0, c1, c2, c3),
            );
            i += 4;
        }
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn dot128_avx512(a: &[f32; 128], b: &[f32; 128]) -> f32 {
    use std::arch::x86_64::*;

    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut s0 = _mm512_mul_ps(_mm512_loadu_ps(ap), _mm512_loadu_ps(bp));
    let mut s1 = _mm512_mul_ps(_mm512_loadu_ps(ap.add(16)), _mm512_loadu_ps(bp.add(16)));
    let mut s2 = _mm512_mul_ps(_mm512_loadu_ps(ap.add(32)), _mm512_loadu_ps(bp.add(32)));
    let mut s3 = _mm512_mul_ps(_mm512_loadu_ps(ap.add(48)), _mm512_loadu_ps(bp.add(48)));
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(64)), _mm512_loadu_ps(bp.add(64)), s0);
    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(80)), _mm512_loadu_ps(bp.add(80)), s1);
    s2 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(96)), _mm512_loadu_ps(bp.add(96)), s2);
    s3 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(112)), _mm512_loadu_ps(bp.add(112)), s3);
    _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bf16,fma")]
unsafe fn store_f32_to_bf16_avx512(src: &[f32; 128 * 128], dst: &mut [u16]) {
    use std::arch::x86_64::*;

    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut idx = 0usize;
    while idx < 128 * 128 {
        let lo = _mm512_loadu_ps(sp.add(idx));
        let hi = _mm512_loadu_ps(sp.add(idx + 16));
        let bh: __m512bh = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512(
            dp.add(idx) as *mut __m512i,
            std::mem::transmute::<__m512bh, __m512i>(bh),
        );
        idx += 32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_head_chunkwise_wy_avx512(
    s_mat: &mut [u16],
    qkv_batch: &[f32],
    qkv_stride: usize,
    k_off: usize,
    v_off: usize,
    qkh: usize,
    vh: usize,
    gate_batch: &[f32],
    gate_stride: usize,
    gate_offset: usize,
    alpha_batch: &[f32],
    beta_batch: &[f32],
    batch: usize,
    v_heads: usize,
    out_stride: usize,
    norm_weight: Option<&[f32]>,
    rms_eps: f32,
    use_silu_gate: bool,
    use_avx512_bf16: bool,
    o_base: *mut f32,
) {
    use std::arch::x86_64::*;

    const DIM: usize = 128;
    const CHUNK: usize = 32;

    let mut s_f32 = [0.0f32; DIM * DIM];
    let sp_src = s_mat.as_ptr();
    let sp_dst = s_f32.as_mut_ptr();
    let mut idx = 0usize;
    while idx < DIM * DIM {
        let v16 = _mm256_loadu_si256(sp_src.add(idx) as *const __m256i);
        let f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16));
        _mm512_storeu_ps(sp_dst.add(idx), f);
        idx += 16;
    }

    let mut q_chk = [[0.0f32; DIM]; CHUNK];
    let mut k_chk = [[0.0f32; DIM]; CHUNK];
    let mut delta = [[0.0f32; DIM]; CHUNK];
    let mut p_mat = [[0.0f32; DIM]; CHUNK];
    let mut b_chk = [0.0f32; CHUNK];
    let mut gamma_init = [0.0f32; CHUNK];
    let mut gamma = [[0.0f32; CHUNK]; CHUNK];

    let mut c0 = 0usize;
    while c0 < batch {
        let len = (batch - c0).min(CHUNK);
        for r in 0..len {
            let t = c0 + r;
            let qkv_base = t * qkv_stride;
            std::ptr::copy_nonoverlapping(
                qkv_batch.as_ptr().add(qkv_base + qkh * DIM),
                q_chk[r].as_mut_ptr(),
                DIM,
            );
            std::ptr::copy_nonoverlapping(
                qkv_batch.as_ptr().add(qkv_base + k_off + qkh * DIM),
                k_chk[r].as_mut_ptr(),
                DIM,
            );
            std::ptr::copy_nonoverlapping(
                qkv_batch.as_ptr().add(qkv_base + v_off + vh * DIM),
                delta[r].as_mut_ptr(),
                DIM,
            );
            let a = alpha_batch[t * v_heads + vh];
            b_chk[r] = beta_batch[t * v_heads + vh];
            gamma_init[r] = if r == 0 { a } else { gamma_init[r - 1] * a };
            gamma[r][r] = 1.0f32;
            for s in 0..r {
                gamma[r][s] = gamma[r - 1][s] * a;
            }
        }

        // GEMM #1: p_mat = K * S^T
        matmul_rows_x_s_t_avx512(&k_chk, len, &s_f32, &mut p_mat);

        // Lower-triangular WY forward substitution: (I + M) Delta = R
        for r in 0..len {
            let b = b_chk[r];
            let bv = _mm512_set1_ps(b);
            let giv = _mm512_set1_ps(gamma_init[r]);
            let dp = delta[r].as_mut_ptr();
            let pp = p_mat[r].as_ptr();
            let mut d0 = _mm512_mul_ps(bv, _mm512_fnmadd_ps(giv, _mm512_loadu_ps(pp), _mm512_loadu_ps(dp)));
            let mut d1 = _mm512_mul_ps(bv, _mm512_fnmadd_ps(giv, _mm512_loadu_ps(pp.add(16)), _mm512_loadu_ps(dp.add(16))));
            let mut d2 = _mm512_mul_ps(bv, _mm512_fnmadd_ps(giv, _mm512_loadu_ps(pp.add(32)), _mm512_loadu_ps(dp.add(32))));
            let mut d3 = _mm512_mul_ps(bv, _mm512_fnmadd_ps(giv, _mm512_loadu_ps(pp.add(48)), _mm512_loadu_ps(dp.add(48))));
            let mut d4 = _mm512_mul_ps(bv, _mm512_fnmadd_ps(giv, _mm512_loadu_ps(pp.add(64)), _mm512_loadu_ps(dp.add(64))));
            let mut d5 = _mm512_mul_ps(bv, _mm512_fnmadd_ps(giv, _mm512_loadu_ps(pp.add(80)), _mm512_loadu_ps(dp.add(80))));
            let mut d6 = _mm512_mul_ps(bv, _mm512_fnmadd_ps(giv, _mm512_loadu_ps(pp.add(96)), _mm512_loadu_ps(dp.add(96))));
            let mut d7 = _mm512_mul_ps(bv, _mm512_fnmadd_ps(giv, _mm512_loadu_ps(pp.add(112)), _mm512_loadu_ps(dp.add(112))));

            for s in 0..r {
                let m_rs = b * gamma[r][s] * dot128_avx512(&k_chk[r], &k_chk[s]);
                let mv = _mm512_set1_ps(m_rs);
                let sp = delta[s].as_ptr();
                d0 = _mm512_fnmadd_ps(mv, _mm512_loadu_ps(sp), d0);
                d1 = _mm512_fnmadd_ps(mv, _mm512_loadu_ps(sp.add(16)), d1);
                d2 = _mm512_fnmadd_ps(mv, _mm512_loadu_ps(sp.add(32)), d2);
                d3 = _mm512_fnmadd_ps(mv, _mm512_loadu_ps(sp.add(48)), d3);
                d4 = _mm512_fnmadd_ps(mv, _mm512_loadu_ps(sp.add(64)), d4);
                d5 = _mm512_fnmadd_ps(mv, _mm512_loadu_ps(sp.add(80)), d5);
                d6 = _mm512_fnmadd_ps(mv, _mm512_loadu_ps(sp.add(96)), d6);
                d7 = _mm512_fnmadd_ps(mv, _mm512_loadu_ps(sp.add(112)), d7);
            }
            _mm512_storeu_ps(dp, d0);
            _mm512_storeu_ps(dp.add(16), d1);
            _mm512_storeu_ps(dp.add(32), d2);
            _mm512_storeu_ps(dp.add(48), d3);
            _mm512_storeu_ps(dp.add(64), d4);
            _mm512_storeu_ps(dp.add(80), d5);
            _mm512_storeu_ps(dp.add(96), d6);
            _mm512_storeu_ps(dp.add(112), d7);
        }

        // GEMM #2: p_mat reused as o_inter = Q * S^T
        matmul_rows_x_s_t_avx512(&q_chk, len, &s_f32, &mut p_mat);

        // Intra-chunk output + fused RMSNorm/gate
        let mut raw_o = [0.0f32; DIM];
        for r in 0..len {
            let giv = _mm512_set1_ps(gamma_init[r]);
            let pp = p_mat[r].as_ptr();
            let mut o0 = _mm512_mul_ps(giv, _mm512_loadu_ps(pp));
            let mut o1 = _mm512_mul_ps(giv, _mm512_loadu_ps(pp.add(16)));
            let mut o2 = _mm512_mul_ps(giv, _mm512_loadu_ps(pp.add(32)));
            let mut o3 = _mm512_mul_ps(giv, _mm512_loadu_ps(pp.add(48)));
            let mut o4 = _mm512_mul_ps(giv, _mm512_loadu_ps(pp.add(64)));
            let mut o5 = _mm512_mul_ps(giv, _mm512_loadu_ps(pp.add(80)));
            let mut o6 = _mm512_mul_ps(giv, _mm512_loadu_ps(pp.add(96)));
            let mut o7 = _mm512_mul_ps(giv, _mm512_loadu_ps(pp.add(112)));

            for s in 0..=r {
                let w_rs = gamma[r][s] * dot128_avx512(&q_chk[r], &k_chk[s]);
                let wv = _mm512_set1_ps(w_rs);
                let dp = delta[s].as_ptr();
                o0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(dp), o0);
                o1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(dp.add(16)), o1);
                o2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(dp.add(32)), o2);
                o3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(dp.add(48)), o3);
                o4 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(dp.add(64)), o4);
                o5 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(dp.add(80)), o5);
                o6 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(dp.add(96)), o6);
                o7 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(dp.add(112)), o7);
            }
            let op = raw_o.as_mut_ptr();
            _mm512_storeu_ps(op, o0);
            _mm512_storeu_ps(op.add(16), o1);
            _mm512_storeu_ps(op.add(32), o2);
            _mm512_storeu_ps(op.add(48), o3);
            _mm512_storeu_ps(op.add(64), o4);
            _mm512_storeu_ps(op.add(80), o5);
            _mm512_storeu_ps(op.add(96), o6);
            _mm512_storeu_ps(op.add(112), o7);

            let t = c0 + r;
            let g_base = t * gate_stride + gate_offset + vh * DIM;
            let g_h = &gate_batch[g_base..g_base + DIM];
            let o_h = std::slice::from_raw_parts_mut(o_base.add(t * out_stride + vh * DIM), DIM);
            finalize_gdn_head_output_avx512(&raw_o, g_h, norm_weight, rms_eps, use_silu_gate, o_h);
        }

        // Scale delta[s] *= gamma[len - 1][s] in-place
        let g_last_v = _mm512_set1_ps(gamma_init[len - 1]);
        for s in 0..len {
            let gsv = _mm512_set1_ps(gamma[len - 1][s]);
            let dp = delta[s].as_mut_ptr();
            let mut k = 0usize;
            while k < DIM {
                _mm512_storeu_ps(dp.add(k), _mm512_mul_ps(_mm512_loadu_ps(dp.add(k)), gsv));
                k += 16;
            }
        }

        // GEMM #3: 4x64 outer-product state update (zero horizontal reductions!)
        let s_p = s_f32.as_mut_ptr();
        let mut i = 0usize;
        while i < DIM {
            let r0 = s_p.add(i * DIM);
            let r1 = s_p.add((i + 1) * DIM);
            let r2 = s_p.add((i + 2) * DIM);
            let r3 = s_p.add((i + 3) * DIM);

            let mut a00 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r0));
            let mut a01 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r0.add(16)));
            let mut a02 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r0.add(32)));
            let mut a03 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r0.add(48)));
            let mut a10 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r1));
            let mut a11 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r1.add(16)));
            let mut a12 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r1.add(32)));
            let mut a13 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r1.add(48)));
            let mut a20 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r2));
            let mut a21 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r2.add(16)));
            let mut a22 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r2.add(32)));
            let mut a23 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r2.add(48)));
            let mut a30 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r3));
            let mut a31 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r3.add(16)));
            let mut a32 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r3.add(32)));
            let mut a33 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r3.add(48)));

            for s in 0..len {
                let kp = k_chk[s].as_ptr();
                let k0 = _mm512_loadu_ps(kp);
                let k1 = _mm512_loadu_ps(kp.add(16));
                let k2 = _mm512_loadu_ps(kp.add(32));
                let k3 = _mm512_loadu_ps(kp.add(48));

                let d0 = _mm512_set1_ps(delta[s][i]);
                a00 = _mm512_fmadd_ps(d0, k0, a00);
                a01 = _mm512_fmadd_ps(d0, k1, a01);
                a02 = _mm512_fmadd_ps(d0, k2, a02);
                a03 = _mm512_fmadd_ps(d0, k3, a03);

                let d1 = _mm512_set1_ps(delta[s][i + 1]);
                a10 = _mm512_fmadd_ps(d1, k0, a10);
                a11 = _mm512_fmadd_ps(d1, k1, a11);
                a12 = _mm512_fmadd_ps(d1, k2, a12);
                a13 = _mm512_fmadd_ps(d1, k3, a13);

                let d2 = _mm512_set1_ps(delta[s][i + 2]);
                a20 = _mm512_fmadd_ps(d2, k0, a20);
                a21 = _mm512_fmadd_ps(d2, k1, a21);
                a22 = _mm512_fmadd_ps(d2, k2, a22);
                a23 = _mm512_fmadd_ps(d2, k3, a23);

                let d3 = _mm512_set1_ps(delta[s][i + 3]);
                a30 = _mm512_fmadd_ps(d3, k0, a30);
                a31 = _mm512_fmadd_ps(d3, k1, a31);
                a32 = _mm512_fmadd_ps(d3, k2, a32);
                a33 = _mm512_fmadd_ps(d3, k3, a33);
            }
            _mm512_storeu_ps(r0, a00);
            _mm512_storeu_ps(r0.add(16), a01);
            _mm512_storeu_ps(r0.add(32), a02);
            _mm512_storeu_ps(r0.add(48), a03);
            _mm512_storeu_ps(r1, a10);
            _mm512_storeu_ps(r1.add(16), a11);
            _mm512_storeu_ps(r1.add(32), a12);
            _mm512_storeu_ps(r1.add(48), a13);
            _mm512_storeu_ps(r2, a20);
            _mm512_storeu_ps(r2.add(16), a21);
            _mm512_storeu_ps(r2.add(32), a22);
            _mm512_storeu_ps(r2.add(48), a23);
            _mm512_storeu_ps(r3, a30);
            _mm512_storeu_ps(r3.add(16), a31);
            _mm512_storeu_ps(r3.add(32), a32);
            _mm512_storeu_ps(r3.add(48), a33);

            // Second half: j = 64..128
            let mut b00 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r0.add(64)));
            let mut b01 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r0.add(80)));
            let mut b02 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r0.add(96)));
            let mut b03 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r0.add(112)));
            let mut b10 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r1.add(64)));
            let mut b11 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r1.add(80)));
            let mut b12 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r1.add(96)));
            let mut b13 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r1.add(112)));
            let mut b20 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r2.add(64)));
            let mut b21 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r2.add(80)));
            let mut b22 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r2.add(96)));
            let mut b23 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r2.add(112)));
            let mut b30 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r3.add(64)));
            let mut b31 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r3.add(80)));
            let mut b32 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r3.add(96)));
            let mut b33 = _mm512_mul_ps(g_last_v, _mm512_loadu_ps(r3.add(112)));

            for s in 0..len {
                let kp = k_chk[s].as_ptr();
                let k0 = _mm512_loadu_ps(kp.add(64));
                let k1 = _mm512_loadu_ps(kp.add(80));
                let k2 = _mm512_loadu_ps(kp.add(96));
                let k3 = _mm512_loadu_ps(kp.add(112));

                let d0 = _mm512_set1_ps(delta[s][i]);
                b00 = _mm512_fmadd_ps(d0, k0, b00);
                b01 = _mm512_fmadd_ps(d0, k1, b01);
                b02 = _mm512_fmadd_ps(d0, k2, b02);
                b03 = _mm512_fmadd_ps(d0, k3, b03);

                let d1 = _mm512_set1_ps(delta[s][i + 1]);
                b10 = _mm512_fmadd_ps(d1, k0, b10);
                b11 = _mm512_fmadd_ps(d1, k1, b11);
                b12 = _mm512_fmadd_ps(d1, k2, b12);
                b13 = _mm512_fmadd_ps(d1, k3, b13);

                let d2 = _mm512_set1_ps(delta[s][i + 2]);
                b20 = _mm512_fmadd_ps(d2, k0, b20);
                b21 = _mm512_fmadd_ps(d2, k1, b21);
                b22 = _mm512_fmadd_ps(d2, k2, b22);
                b23 = _mm512_fmadd_ps(d2, k3, b23);

                let d3 = _mm512_set1_ps(delta[s][i + 3]);
                b30 = _mm512_fmadd_ps(d3, k0, b30);
                b31 = _mm512_fmadd_ps(d3, k1, b31);
                b32 = _mm512_fmadd_ps(d3, k2, b32);
                b33 = _mm512_fmadd_ps(d3, k3, b33);
            }
            _mm512_storeu_ps(r0.add(64), b00);
            _mm512_storeu_ps(r0.add(80), b01);
            _mm512_storeu_ps(r0.add(96), b02);
            _mm512_storeu_ps(r0.add(112), b03);
            _mm512_storeu_ps(r1.add(64), b10);
            _mm512_storeu_ps(r1.add(80), b11);
            _mm512_storeu_ps(r1.add(96), b12);
            _mm512_storeu_ps(r1.add(112), b13);
            _mm512_storeu_ps(r2.add(64), b20);
            _mm512_storeu_ps(r2.add(80), b21);
            _mm512_storeu_ps(r2.add(96), b22);
            _mm512_storeu_ps(r2.add(112), b23);
            _mm512_storeu_ps(r3.add(64), b30);
            _mm512_storeu_ps(r3.add(80), b31);
            _mm512_storeu_ps(r3.add(96), b32);
            _mm512_storeu_ps(r3.add(112), b33);

            i += 4;
        }

        c0 += len;
    }

    if use_avx512_bf16 {
        store_f32_to_bf16_avx512(&s_f32, s_mat);
    } else {
        for idx in 0..DIM * DIM {
            s_mat[idx] = f32_to_bf16(s_f32[idx]);
        }
    }
}

fn gdn_head_step_scalar(
    s_mat: &mut [u16],
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    a: f32,
    b: f32,
    g_h: &[f32],
    norm_weight: Option<&[f32]>,
    rms_eps: f32,
    use_silu_gate: bool,
    o_h: &mut [f32],
) {
    let dim = 128usize;
    let mut raw_o = [0.0f32; 128];

    for i in 0..dim {
        let row = &mut s_mat[i * dim..(i + 1) * dim];
        let mut sk = 0.0f32;
        for j in 0..dim {
            sk = bf16_to_f32(row[j]).mul_add(k_h[j], sk);
        }
        let delta_i = b * (v_h[i] - a * sk);
        let mut sq = 0.0f32;
        for j in 0..dim {
            let prev = bf16_to_f32(row[j]);
            let updated = a.mul_add(prev, delta_i * k_h[j]);
            row[j] = f32_to_bf16(updated);
            sq = updated.mul_add(q_h[j], sq);
        }
        raw_o[i] = sq;
    }

    finalize_gdn_head_output(&raw_o, g_h, norm_weight, rms_eps, use_silu_gate, o_h);
}

#[inline]
fn finalize_gdn_head_output(
    raw_o: &[f32; 128],
    g_h: &[f32],
    norm_weight: Option<&[f32]>,
    rms_eps: f32,
    use_silu_gate: bool,
    o_h: &mut [f32],
) {
    if let Some(nw) = norm_weight {
        let mut sq_sum = 0.0f32;
        for &val in raw_o {
            sq_sum = val.mul_add(val, sq_sum);
        }
        let inv = 1.0f32 / ((sq_sum / 128.0f32) + rms_eps).sqrt();
        if use_silu_gate {
            for i in 0..128 {
                o_h[i] = raw_o[i] * inv * nw[i] * silu_f32(g_h[i]);
            }
        } else {
            for i in 0..128 {
                o_h[i] = raw_o[i] * inv * nw[i] * sigmoid_f32(g_h[i]);
            }
        }
    } else if use_silu_gate {
        for i in 0..128 {
            o_h[i] = raw_o[i] * silu_f32(g_h[i]);
        }
    } else {
        for i in 0..128 {
            o_h[i] = raw_o[i] * sigmoid_f32(g_h[i]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn finalize_gdn_head_output_avx512(
    raw_o: &[f32; 128],
    g_h: &[f32],
    norm_weight: Option<&[f32]>,
    rms_eps: f32,
    use_silu_gate: bool,
    o_h: &mut [f32],
) {
    use std::arch::x86_64::*;

    let rp = raw_o.as_ptr();
    let gp = g_h.as_ptr();
    let op = o_h.as_mut_ptr();
    let one = _mm512_set1_ps(1.0f32);
    let neg_zero = _mm512_set1_ps(-0.0f32);

    if let Some(nw) = norm_weight {
        let mut sq0 = _mm512_setzero_ps();
        let mut sq1 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i < 128 {
            let v0 = _mm512_loadu_ps(rp.add(i));
            let v1 = _mm512_loadu_ps(rp.add(i + 16));
            sq0 = _mm512_fmadd_ps(v0, v0, sq0);
            sq1 = _mm512_fmadd_ps(v1, v1, sq1);
            i += 32;
        }
        let sq_sum = _mm512_reduce_add_ps(_mm512_add_ps(sq0, sq1));
        let inv_v = _mm512_set1_ps(1.0f32 / ((sq_sum / 128.0f32) + rms_eps).sqrt());
        let np = nw.as_ptr();
        let mut j = 0usize;
        let two = _mm512_set1_ps(2.0f32);
        if use_silu_gate {
            while j < 128 {
                let r = _mm512_loadu_ps(rp.add(j));
                let g = _mm512_loadu_ps(gp.add(j));
                let w = _mm512_loadu_ps(np.add(j));
                let d = _mm512_add_ps(one, crate::simd_ops::fast_exp_avx512(_mm512_xor_ps(g, neg_zero)));
                let rc = _mm512_rcp14_ps(d);
                let sg = _mm512_mul_ps(g, _mm512_mul_ps(rc, _mm512_fnmadd_ps(d, rc, two)));
                _mm512_storeu_ps(op.add(j), _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(r, inv_v), w), sg));
                j += 16;
            }
        } else {
            while j < 128 {
                let r = _mm512_loadu_ps(rp.add(j));
                let g = _mm512_loadu_ps(gp.add(j));
                let w = _mm512_loadu_ps(np.add(j));
                let d = _mm512_add_ps(one, crate::simd_ops::fast_exp_avx512(_mm512_xor_ps(g, neg_zero)));
                let rc = _mm512_rcp14_ps(d);
                let sig = _mm512_mul_ps(rc, _mm512_fnmadd_ps(d, rc, two));
                _mm512_storeu_ps(op.add(j), _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(r, inv_v), w), sig));
                j += 16;
            }
        }
    } else if use_silu_gate {
        let two = _mm512_set1_ps(2.0f32);
        let mut j = 0usize;
        while j < 128 {
            let r = _mm512_loadu_ps(rp.add(j));
            let g = _mm512_loadu_ps(gp.add(j));
            let d = _mm512_add_ps(one, crate::simd_ops::fast_exp_avx512(_mm512_xor_ps(g, neg_zero)));
            let rc = _mm512_rcp14_ps(d);
            let sg = _mm512_mul_ps(g, _mm512_mul_ps(rc, _mm512_fnmadd_ps(d, rc, two)));
            _mm512_storeu_ps(op.add(j), _mm512_mul_ps(r, sg));
            j += 16;
        }
    } else {
        let two = _mm512_set1_ps(2.0f32);
        let mut j = 0usize;
        while j < 128 {
            let r = _mm512_loadu_ps(rp.add(j));
            let g = _mm512_loadu_ps(gp.add(j));
            let d = _mm512_add_ps(one, crate::simd_ops::fast_exp_avx512(_mm512_xor_ps(g, neg_zero)));
            let rc = _mm512_rcp14_ps(d);
            let sig = _mm512_mul_ps(rc, _mm512_fnmadd_ps(d, rc, two));
            _mm512_storeu_ps(op.add(j), _mm512_mul_ps(r, sig));
            j += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16,fma")]
unsafe fn gdn_head_step_avx512_bf16(
    s_mat: &mut [u16],
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    a: f32,
    b: f32,
    g_h: &[f32],
    norm_weight: Option<&[f32]>,
    rms_eps: f32,
    use_silu_gate: bool,
    o_h: &mut [f32],
) {
    use std::arch::x86_64::*;

    let kp = k_h.as_ptr();
    let qp = q_h.as_ptr();
    let k0 = _mm512_loadu_ps(kp);
    let k1 = _mm512_loadu_ps(kp.add(16));
    let k2 = _mm512_loadu_ps(kp.add(32));
    let k3 = _mm512_loadu_ps(kp.add(48));
    let k4 = _mm512_loadu_ps(kp.add(64));
    let k5 = _mm512_loadu_ps(kp.add(80));
    let k6 = _mm512_loadu_ps(kp.add(96));
    let k7 = _mm512_loadu_ps(kp.add(112));

    let q0 = _mm512_loadu_ps(qp);
    let q1 = _mm512_loadu_ps(qp.add(16));
    let q2 = _mm512_loadu_ps(qp.add(32));
    let q3 = _mm512_loadu_ps(qp.add(48));
    let q4 = _mm512_loadu_ps(qp.add(64));
    let q5 = _mm512_loadu_ps(qp.add(80));
    let q6 = _mm512_loadu_ps(qp.add(96));
    let q7 = _mm512_loadu_ps(qp.add(112));

    let a_v = _mm512_set1_ps(a);
    let mut raw_o = [0.0f32; 128];
    let s_ptr = s_mat.as_mut_ptr();

    #[inline(always)]
    unsafe fn load_bf16_16(p: *const u16) -> __m512 {
        let v16 = _mm256_loadu_si256(p as *const __m256i);
        _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16))
    }

    #[inline(always)]
    unsafe fn store_bf16_pair(p: *mut u16, lo: __m512, hi: __m512) {
        // NOTE: _mm512_cvtne2ps_pbh(a, b) puts `b` in low 16 lanes and `a` in high 16 lanes.
        let bh: __m512bh = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512(p as *mut __m512i, std::mem::transmute::<__m512bh, __m512i>(bh));
    }

    for i in 0..128usize {
        if i + 4 < 128 {
            let np = s_ptr.add((i + 4) * 128);
            _mm_prefetch(np as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(96) as *const i8, _MM_HINT_T0);
        }
        let rp = s_ptr.add(i * 128);
        let r0 = load_bf16_16(rp);
        let r1 = load_bf16_16(rp.add(16));
        let r2 = load_bf16_16(rp.add(32));
        let r3 = load_bf16_16(rp.add(48));
        let r4 = load_bf16_16(rp.add(64));
        let r5 = load_bf16_16(rp.add(80));
        let r6 = load_bf16_16(rp.add(96));
        let r7 = load_bf16_16(rp.add(112));

        let mut sk_a = _mm512_mul_ps(r0, k0);
        let mut sk_b = _mm512_mul_ps(r1, k1);
        let mut sk_c = _mm512_mul_ps(r2, k2);
        let mut sk_d = _mm512_mul_ps(r3, k3);
        sk_a = _mm512_fmadd_ps(r4, k4, sk_a);
        sk_b = _mm512_fmadd_ps(r5, k5, sk_b);
        sk_c = _mm512_fmadd_ps(r6, k6, sk_c);
        sk_d = _mm512_fmadd_ps(r7, k7, sk_d);
        let sk_sum = _mm512_add_ps(_mm512_add_ps(sk_a, sk_b), _mm512_add_ps(sk_c, sk_d));
        let sk = _mm512_reduce_add_ps(sk_sum);

        let delta_i = b * (v_h[i] - a * sk);
        let delta_v = _mm512_set1_ps(delta_i);

        let u0 = _mm512_fmadd_ps(a_v, r0, _mm512_mul_ps(delta_v, k0));
        let u1 = _mm512_fmadd_ps(a_v, r1, _mm512_mul_ps(delta_v, k1));
        store_bf16_pair(rp, u0, u1);
        let mut sq_a = _mm512_mul_ps(u0, q0);
        let mut sq_b = _mm512_mul_ps(u1, q1);

        let u2 = _mm512_fmadd_ps(a_v, r2, _mm512_mul_ps(delta_v, k2));
        let u3 = _mm512_fmadd_ps(a_v, r3, _mm512_mul_ps(delta_v, k3));
        store_bf16_pair(rp.add(32), u2, u3);
        sq_a = _mm512_fmadd_ps(u2, q2, sq_a);
        sq_b = _mm512_fmadd_ps(u3, q3, sq_b);

        let u4 = _mm512_fmadd_ps(a_v, r4, _mm512_mul_ps(delta_v, k4));
        let u5 = _mm512_fmadd_ps(a_v, r5, _mm512_mul_ps(delta_v, k5));
        store_bf16_pair(rp.add(64), u4, u5);
        sq_a = _mm512_fmadd_ps(u4, q4, sq_a);
        sq_b = _mm512_fmadd_ps(u5, q5, sq_b);

        let u6 = _mm512_fmadd_ps(a_v, r6, _mm512_mul_ps(delta_v, k6));
        let u7 = _mm512_fmadd_ps(a_v, r7, _mm512_mul_ps(delta_v, k7));
        store_bf16_pair(rp.add(96), u6, u7);
        sq_a = _mm512_fmadd_ps(u6, q6, sq_a);
        sq_b = _mm512_fmadd_ps(u7, q7, sq_b);

        raw_o[i] = _mm512_reduce_add_ps(_mm512_add_ps(sq_a, sq_b));
    }

    finalize_gdn_head_output_avx512(&raw_o, g_h, norm_weight, rms_eps, use_silu_gate, o_h);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma")]
unsafe fn gdn_head_step_avx512(
    s_mat: &mut [u16],
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    a: f32,
    b: f32,
    g_h: &[f32],
    norm_weight: Option<&[f32]>,
    rms_eps: f32,
    use_silu_gate: bool,
    o_h: &mut [f32],
) {
    use std::arch::x86_64::*;

    let kp = k_h.as_ptr();
    let qp = q_h.as_ptr();
    let k0 = _mm512_loadu_ps(kp);
    let k1 = _mm512_loadu_ps(kp.add(16));
    let k2 = _mm512_loadu_ps(kp.add(32));
    let k3 = _mm512_loadu_ps(kp.add(48));
    let k4 = _mm512_loadu_ps(kp.add(64));
    let k5 = _mm512_loadu_ps(kp.add(80));
    let k6 = _mm512_loadu_ps(kp.add(96));
    let k7 = _mm512_loadu_ps(kp.add(112));

    let q0 = _mm512_loadu_ps(qp);
    let q1 = _mm512_loadu_ps(qp.add(16));
    let q2 = _mm512_loadu_ps(qp.add(32));
    let q3 = _mm512_loadu_ps(qp.add(48));
    let q4 = _mm512_loadu_ps(qp.add(64));
    let q5 = _mm512_loadu_ps(qp.add(80));
    let q6 = _mm512_loadu_ps(qp.add(96));
    let q7 = _mm512_loadu_ps(qp.add(112));

    let a_v = _mm512_set1_ps(a);
    let bias_round = _mm512_set1_epi32(0x7fff);
    let one_i32 = _mm512_set1_epi32(1);
    let nan_mask = _mm512_set1_epi32(0x7fff_ffff);
    let inf_bits = _mm512_set1_epi32(0x7f80_0000);
    let qnan_bf16 = _mm256_set1_epi16(0x7fc0u16 as i16);

    let mut raw_o = [0.0f32; 128];
    let s_ptr = s_mat.as_mut_ptr();

    #[inline(always)]
    unsafe fn load_bf16_16(p: *const u16) -> __m512 {
        let v16 = _mm256_loadu_si256(p as *const __m256i);
        _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16))
    }

    #[inline(always)]
    unsafe fn store_bf16_16(
        p: *mut u16,
        v: __m512,
        bias_round: __m512i,
        one_i32: __m512i,
        nan_mask: __m512i,
        inf_bits: __m512i,
        qnan_bf16: __m256i,
    ) {
        let bits = _mm512_castps_si512(v);
        let is_nan = _mm512_cmpgt_epi32_mask(_mm512_and_si512(bits, nan_mask), inf_bits);
        let lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), one_i32);
        let rounded = _mm512_srli_epi32(
            _mm512_add_epi32(bits, _mm512_add_epi32(bias_round, lsb)),
            16,
        );
        let packed = _mm512_cvtepi32_epi16(rounded);
        let out256 = _mm256_mask_blend_epi16(is_nan, packed, qnan_bf16);
        _mm256_storeu_si256(p as *mut __m256i, out256);
    }

    for i in 0..128usize {
        if i + 4 < 128 {
            let np = s_ptr.add((i + 4) * 128);
            _mm_prefetch(np as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(96) as *const i8, _MM_HINT_T0);
        }
        let rp = s_ptr.add(i * 128);
        let r0 = load_bf16_16(rp);
        let r1 = load_bf16_16(rp.add(16));
        let r2 = load_bf16_16(rp.add(32));
        let r3 = load_bf16_16(rp.add(48));
        let r4 = load_bf16_16(rp.add(64));
        let r5 = load_bf16_16(rp.add(80));
        let r6 = load_bf16_16(rp.add(96));
        let r7 = load_bf16_16(rp.add(112));

        let mut sk_a = _mm512_mul_ps(r0, k0);
        let mut sk_b = _mm512_mul_ps(r1, k1);
        let mut sk_c = _mm512_mul_ps(r2, k2);
        let mut sk_d = _mm512_mul_ps(r3, k3);
        sk_a = _mm512_fmadd_ps(r4, k4, sk_a);
        sk_b = _mm512_fmadd_ps(r5, k5, sk_b);
        sk_c = _mm512_fmadd_ps(r6, k6, sk_c);
        sk_d = _mm512_fmadd_ps(r7, k7, sk_d);
        let sk_sum = _mm512_add_ps(_mm512_add_ps(sk_a, sk_b), _mm512_add_ps(sk_c, sk_d));
        let sk = _mm512_reduce_add_ps(sk_sum);

        let delta_i = b * (v_h[i] - a * sk);
        let delta_v = _mm512_set1_ps(delta_i);

        let u0 = _mm512_fmadd_ps(a_v, r0, _mm512_mul_ps(delta_v, k0));
        let u1 = _mm512_fmadd_ps(a_v, r1, _mm512_mul_ps(delta_v, k1));
        let u2 = _mm512_fmadd_ps(a_v, r2, _mm512_mul_ps(delta_v, k2));
        let u3 = _mm512_fmadd_ps(a_v, r3, _mm512_mul_ps(delta_v, k3));
        let u4 = _mm512_fmadd_ps(a_v, r4, _mm512_mul_ps(delta_v, k4));
        let u5 = _mm512_fmadd_ps(a_v, r5, _mm512_mul_ps(delta_v, k5));
        let u6 = _mm512_fmadd_ps(a_v, r6, _mm512_mul_ps(delta_v, k6));
        let u7 = _mm512_fmadd_ps(a_v, r7, _mm512_mul_ps(delta_v, k7));

        store_bf16_16(rp, u0, bias_round, one_i32, nan_mask, inf_bits, qnan_bf16);
        store_bf16_16(rp.add(16), u1, bias_round, one_i32, nan_mask, inf_bits, qnan_bf16);
        store_bf16_16(rp.add(32), u2, bias_round, one_i32, nan_mask, inf_bits, qnan_bf16);
        store_bf16_16(rp.add(48), u3, bias_round, one_i32, nan_mask, inf_bits, qnan_bf16);
        store_bf16_16(rp.add(64), u4, bias_round, one_i32, nan_mask, inf_bits, qnan_bf16);
        store_bf16_16(rp.add(80), u5, bias_round, one_i32, nan_mask, inf_bits, qnan_bf16);
        store_bf16_16(rp.add(96), u6, bias_round, one_i32, nan_mask, inf_bits, qnan_bf16);
        store_bf16_16(rp.add(112), u7, bias_round, one_i32, nan_mask, inf_bits, qnan_bf16);

        let mut sq_a = _mm512_mul_ps(u0, q0);
        let mut sq_b = _mm512_mul_ps(u1, q1);
        let mut sq_c = _mm512_mul_ps(u2, q2);
        let mut sq_d = _mm512_mul_ps(u3, q3);
        sq_a = _mm512_fmadd_ps(u4, q4, sq_a);
        sq_b = _mm512_fmadd_ps(u5, q5, sq_b);
        sq_c = _mm512_fmadd_ps(u6, q6, sq_c);
        sq_d = _mm512_fmadd_ps(u7, q7, sq_d);
        let sq_sum = _mm512_add_ps(_mm512_add_ps(sq_a, sq_b), _mm512_add_ps(sq_c, sq_d));
        raw_o[i] = _mm512_reduce_add_ps(sq_sum);
    }

    finalize_gdn_head_output_avx512(&raw_o, g_h, norm_weight, rms_eps, use_silu_gate, o_h);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_parity_case(with_norm: bool, use_silu: bool) {
        let v_heads = 32usize;
        let k_heads = 16usize;
        let dim = 128usize;

        let init_state: Vec<u16> = (0..(v_heads * dim * dim))
            .map(|i| f32_to_bf16(((i % 97) as f32 - 48.0) * 0.005))
            .collect();
        let q: Vec<f32> = (0..(k_heads * dim))
            .map(|i| ((i as f32) * 0.031).sin() * 0.25)
            .collect();
        let k: Vec<f32> = (0..(k_heads * dim))
            .map(|i| ((i as f32) * 0.017).cos() * 0.2)
            .collect();
        let v: Vec<f32> = (0..(v_heads * dim))
            .map(|i| ((i as f32) * 0.023).sin() * 0.5)
            .collect();
        let alpha: Vec<f32> = (0..v_heads).map(|h| 0.85 + (h as f32) * 0.003).collect();
        let beta: Vec<f32> = (0..v_heads).map(|h| 0.05 + (h as f32) * 0.002).collect();
        let gate: Vec<f32> = (0..(v_heads * dim))
            .map(|i| ((i as f32) * 0.041).cos() * 1.2)
            .collect();
        let nw: Vec<f32> = (0..dim).map(|i| 0.9 + (i as f32) * 0.001).collect();
        let nw_opt = if with_norm { Some(nw.as_slice()) } else { None };

        let mut state_scalar = init_state.clone();
        let mut out_scalar = vec![0.0f32; v_heads * dim];
        for vh in 0..v_heads {
            let qkh = vh >> 1;
            gdn_head_step_scalar(
                &mut state_scalar[vh * dim * dim..(vh + 1) * dim * dim],
                &q[qkh * dim..(qkh + 1) * dim],
                &k[qkh * dim..(qkh + 1) * dim],
                &v[vh * dim..(vh + 1) * dim],
                alpha[vh],
                beta[vh],
                &gate[vh * dim..(vh + 1) * dim],
                nw_opt,
                1e-6,
                use_silu,
                &mut out_scalar[vh * dim..(vh + 1) * dim],
            );
        }

        let init_state_for_fb = init_state.clone();
        let mut state_simd = init_state;
        let mut out_simd = vec![0.0f32; v_heads * dim];
        let pool = Zen5SpinPool::new(4, false);
        gdn_recurrent_step_zen5(
            &mut state_simd,
            &q,
            &k,
            &v,
            &alpha,
            &beta,
            &gate,
            nw_opt,
            1e-6,
            use_silu,
            &mut out_simd,
            &pool,
        );

        let mut max_out_diff = 0.0f32;
        for i in 0..out_scalar.len() {
            let d = (out_scalar[i] - out_simd[i]).abs();
            if d > max_out_diff {
                max_out_diff = d;
            }
        }
        assert!(
            max_out_diff < 1e-4,
            "GDN AVX-512 vs scalar output mismatch: max_diff={max_out_diff}"
        );
        let mut max_state_diff = 0.0f32;
        for (&a_bits, &b_bits) in state_scalar.iter().zip(state_simd.iter()) {
            let d = (bf16_to_f32(a_bits) - bf16_to_f32(b_bits)).abs();
            if d > max_state_diff {
                max_state_diff = d;
            }
        }
        assert!(
            max_state_diff < 1e-3,
            "GDN BF16 state mismatch: max_state_diff={max_state_diff}"
        );

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("fma")
        {
            let mut state_fb = init_state_for_fb;
            let mut out_fb = vec![0.0f32; v_heads * dim];
            for vh in 0..v_heads {
                let qkh = vh >> 1;
                unsafe {
                    gdn_head_step_avx512(
                        &mut state_fb[vh * dim * dim..(vh + 1) * dim * dim],
                        &q[qkh * dim..(qkh + 1) * dim],
                        &k[qkh * dim..(qkh + 1) * dim],
                        &v[vh * dim..(vh + 1) * dim],
                        alpha[vh],
                        beta[vh],
                        &gate[vh * dim..(vh + 1) * dim],
                        nw_opt,
                        1e-6,
                        use_silu,
                        &mut out_fb[vh * dim..(vh + 1) * dim],
                    );
                }
            }
            for i in 0..out_scalar.len() {
                let d = (out_scalar[i] - out_fb[i]).abs();
                assert!(d < 1e-4, "GDN non-bf16 fallback output mismatch: {d}");
            }
            for (&a_bits, &b_bits) in state_scalar.iter().zip(state_fb.iter()) {
                let d = (bf16_to_f32(a_bits) - bf16_to_f32(b_bits)).abs();
                assert!(d < 1e-3, "GDN non-bf16 fallback state mismatch: {d}");
            }
        }
    }

    #[test]
    fn test_gdn_avx512_matches_scalar_with_and_without_norm() {
        run_parity_case(false, false);
        run_parity_case(true, true);
    }

    fn run_batch_parity_case(with_norm: bool, use_silu: bool) {
        let batch = 17usize;
        let v_heads = 32usize;
        let q_heads = 16usize;
        let dim = 128usize;
        let qkv_stride = (2 * q_heads + v_heads) * dim + 256; // exercise non-tight stride
        let gate_stride = v_heads * dim + 128;
        let gate_offset = 64usize;
        let out_stride = v_heads * dim;
        let head_elems = dim * dim;

        let init_state: Vec<u16> = (0..(v_heads * head_elems))
            .map(|i| f32_to_bf16(((i % 97) as f32 - 48.0) * 0.004))
            .collect();
        let qkv_batch: Vec<f32> = (0..(batch * qkv_stride))
            .map(|i| ((i as f32) * 0.029).sin() * 0.25)
            .collect();
        let gate_batch: Vec<f32> = (0..(batch * gate_stride))
            .map(|i| ((i as f32) * 0.037).cos() * 1.1)
            .collect();
        let alpha_batch: Vec<f32> = (0..(batch * v_heads))
            .map(|i| 0.80 + ((i % 32) as f32) * 0.005)
            .collect();
        let beta_batch: Vec<f32> = (0..(batch * v_heads))
            .map(|i| 0.03 + ((i % 32) as f32) * 0.004)
            .collect();
        let nw: Vec<f32> = (0..dim).map(|i| 0.9 + (i as f32) * 0.001).collect();
        let nw_opt = if with_norm { Some(nw.as_slice()) } else { None };
        let pool = Zen5SpinPool::new(4, false);

        // Sequential reference
        let mut state_seq = init_state.clone();
        let mut out_seq = vec![0.0f32; batch * out_stride];
        let mut snaps_seq: Vec<Vec<u16>> = (0..batch - 1)
            .map(|_| vec![0u16; v_heads * head_elems])
            .collect();
        for t in 0..batch {
            let qkv_base = t * qkv_stride;
            let q = &qkv_batch[qkv_base..qkv_base + q_heads * dim];
            let k = &qkv_batch[qkv_base + q_heads * dim..qkv_base + 2 * q_heads * dim];
            let v = &qkv_batch[qkv_base + 2 * q_heads * dim..qkv_base + (2 * q_heads + v_heads) * dim];
            let g_base = t * gate_stride + gate_offset;
            let g = &gate_batch[g_base..g_base + v_heads * dim];
            let a = &alpha_batch[t * v_heads..(t + 1) * v_heads];
            let b = &beta_batch[t * v_heads..(t + 1) * v_heads];
            gdn_recurrent_step_zen5(
                &mut state_seq,
                q,
                k,
                v,
                a,
                b,
                g,
                nw_opt,
                1e-6,
                use_silu,
                &mut out_seq[t * out_stride..(t + 1) * out_stride],
                &pool,
            );
            if t + 1 < batch {
                snaps_seq[t].copy_from_slice(&state_seq);
            }
        }

        // Head-outer batched execution
        let mut state_bat = init_state;
        let mut out_bat = vec![0.0f32; batch * out_stride];
        let mut snaps_bat: Vec<Vec<u16>> = (0..batch - 1)
            .map(|_| vec![0u16; v_heads * head_elems])
            .collect();
        let mut snap_refs: Vec<&mut [u16]> = snaps_bat.iter_mut().map(|v| v.as_mut_slice()).collect();

        gdn_recurrent_step_batch_zen5(
            &mut state_bat,
            &qkv_batch,
            qkv_stride,
            &gate_batch,
            gate_stride,
            gate_offset,
            &alpha_batch,
            &beta_batch,
            batch,
            v_heads,
            q_heads,
            nw_opt,
            1e-6,
            use_silu,
            &mut out_bat,
            Some(&mut snap_refs),
            &pool,
        );

        assert_eq!(out_bat, out_seq, "GDN batch output must be bit-exact");
        assert_eq!(state_bat, state_seq, "GDN batch final state must be bit-exact");
        for t in 0..batch - 1 {
            assert_eq!(snaps_bat[t], snaps_seq[t], "GDN batch snap[{t}] must be bit-exact");
        }
    }

    #[test]
    fn test_gdn_batch_matches_sequential_with_snaps() {
        run_batch_parity_case(false, false);
        run_batch_parity_case(true, true);
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-18)
    }

    fn run_chunkwise_wy_case(batch: usize, with_norm: bool, use_silu: bool, edge_alpha: bool) {
        let v_heads = 32usize;
        let q_heads = 16usize;
        let dim = 128usize;
        let qkv_stride = (2 * q_heads + v_heads) * dim + 128;
        let gate_stride = v_heads * dim + 64;
        let gate_offset = 32usize;
        let out_stride = v_heads * dim;
        let head_elems = dim * dim;

        let init_state: Vec<u16> = (0..(v_heads * head_elems))
            .map(|i| f32_to_bf16(((i % 97) as f32 - 48.0) * 0.004))
            .collect();
        let qkv_batch: Vec<f32> = (0..(batch * qkv_stride))
            .map(|i| ((i as f32) * 0.029).sin() * 0.18)
            .collect();
        let gate_batch: Vec<f32> = (0..(batch * gate_stride))
            .map(|i| ((i as f32) * 0.037).cos() * 1.1)
            .collect();
        let alpha_batch: Vec<f32> = (0..(batch * v_heads))
            .map(|i| {
                let t = i / v_heads;
                let h = i % v_heads;
                if edge_alpha && t == 7 && h % 3 == 0 {
                    0.0
                } else if edge_alpha && t == 15 && h % 2 == 0 {
                    1.0
                } else {
                    0.82 + (h as f32) * 0.0045
                }
            })
            .collect();
        let beta_batch: Vec<f32> = (0..(batch * v_heads))
            .map(|i| 0.025 + ((i % 32) as f32) * 0.0025)
            .collect();
        let nw: Vec<f32> = (0..dim).map(|i| 0.9 + (i as f32) * 0.001).collect();
        let nw_opt = if with_norm { Some(nw.as_slice()) } else { None };
        let pool = Zen5SpinPool::new(4, false);

        // Sequential reference
        let mut state_seq = init_state.clone();
        let mut out_seq = vec![0.0f32; batch * out_stride];
        for t in 0..batch {
            let qkv_base = t * qkv_stride;
            let q = &qkv_batch[qkv_base..qkv_base + q_heads * dim];
            let k = &qkv_batch[qkv_base + q_heads * dim..qkv_base + 2 * q_heads * dim];
            let v = &qkv_batch[qkv_base + 2 * q_heads * dim..qkv_base + (2 * q_heads + v_heads) * dim];
            let g_base = t * gate_stride + gate_offset;
            let g = &gate_batch[g_base..g_base + v_heads * dim];
            let a = &alpha_batch[t * v_heads..(t + 1) * v_heads];
            let b = &beta_batch[t * v_heads..(t + 1) * v_heads];
            gdn_recurrent_step_zen5(
                &mut state_seq,
                q,
                k,
                v,
                a,
                b,
                g,
                nw_opt,
                1e-6,
                use_silu,
                &mut out_seq[t * out_stride..(t + 1) * out_stride],
                &pool,
            );
        }

        // Exact FP32 sequential reference (isolates WY algebra from per-step BF16 rounding drift)
        let mut state_f32_ref: Vec<f32> = init_state.iter().map(|&u| bf16_to_f32(u)).collect();
        let mut out_f32_ref = vec![0.0f32; batch * out_stride];
        for t in 0..batch {
            let qkv_base = t * qkv_stride;
            let g_base = t * gate_stride + gate_offset;
            for vh in 0..v_heads {
                let qkh = vh >> 1;
                let q_h = &qkv_batch[qkv_base + qkh * dim..qkv_base + (qkh + 1) * dim];
                let k_h = &qkv_batch[qkv_base + q_heads * dim + qkh * dim..qkv_base + q_heads * dim + (qkh + 1) * dim];
                let v_h = &qkv_batch[qkv_base + 2 * q_heads * dim + vh * dim..qkv_base + 2 * q_heads * dim + (vh + 1) * dim];
                let g_h = &gate_batch[g_base + vh * dim..g_base + (vh + 1) * dim];
                let a = alpha_batch[t * v_heads + vh];
                let b = beta_batch[t * v_heads + vh];
                let s_mat = &mut state_f32_ref[vh * head_elems..(vh + 1) * head_elems];
                let mut raw_o = [0.0f32; 128];
                for i in 0..dim {
                    let row = &mut s_mat[i * dim..(i + 1) * dim];
                    let mut sk = 0.0f32;
                    for j in 0..dim {
                        sk = row[j].mul_add(k_h[j], sk);
                    }
                    let delta_i = b * (v_h[i] - a * sk);
                    let mut sq = 0.0f32;
                    for j in 0..dim {
                        let updated = a.mul_add(row[j], delta_i * k_h[j]);
                        row[j] = updated;
                        sq = updated.mul_add(q_h[j], sq);
                    }
                    raw_o[i] = sq;
                }
                finalize_gdn_head_output(
                    &raw_o,
                    g_h,
                    nw_opt,
                    1e-6,
                    use_silu,
                    &mut out_f32_ref[t * out_stride + vh * dim..t * out_stride + (vh + 1) * dim],
                );
            }
        }

        // Chunkwise WY-GDN (dispatched automatically by gdn_recurrent_step_batch_zen5)
        let mut state_wy = init_state;
        let mut out_wy = vec![0.0f32; batch * out_stride];
        gdn_recurrent_step_batch_zen5(
            &mut state_wy,
            &qkv_batch,
            qkv_stride,
            &gate_batch,
            gate_stride,
            gate_offset,
            &alpha_batch,
            &beta_batch,
            batch,
            v_heads,
            q_heads,
            nw_opt,
            1e-6,
            use_silu,
            &mut out_wy,
            None,
            &pool,
        );

        let max_fp32_diff = out_wy
            .iter()
            .zip(&out_f32_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_fp32_diff < 1e-4,
            "WY-GDN algebra mismatch vs FP32 ref: batch={batch} norm={with_norm} silu={use_silu} edge={edge_alpha} max_fp32_diff={max_fp32_diff}"
        );
        let state_wy_f32: Vec<f32> = state_wy.iter().map(|&u| bf16_to_f32(u)).collect();
        let state_fp32_cos = cosine_sim(&state_wy_f32, &state_f32_ref);
        assert!(
            state_fp32_cos >= 0.99999,
            "WY-GDN state vs FP32 ref mismatch: batch={batch} state_fp32_cos={state_fp32_cos}"
        );

        let out_cos = cosine_sim(&out_wy, &out_seq);
        let max_out_diff = out_wy
            .iter()
            .zip(&out_seq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let state_seq_f32: Vec<f32> = state_seq.iter().map(|&u| bf16_to_f32(u)).collect();
        let state_cos = cosine_sim(&state_wy_f32, &state_seq_f32);
        assert!(
            out_cos >= 0.99999,
            "WY-GDN batch={batch} norm={with_norm} silu={use_silu} edge={edge_alpha} out_cos={out_cos}"
        );
        assert!(
            max_out_diff < 1e-2,
            "WY-GDN batch={batch} norm={with_norm} silu={use_silu} edge={edge_alpha} max_out_diff={max_out_diff}"
        );
        assert!(
            state_cos >= 0.9999,
            "WY-GDN batch={batch} norm={with_norm} silu={use_silu} edge={edge_alpha} state_cos={state_cos}"
        );
    }

    #[test]
    fn test_gdn_chunkwise_wy_matches_sequential() {
        run_chunkwise_wy_case(16, false, false, true);
        run_chunkwise_wy_case(32, true, true, false);
        run_chunkwise_wy_case(65, true, false, true);
        run_chunkwise_wy_case(128, false, true, false);
    }

    #[test]
    fn test_gdn_multi_slot_matches_independent_steps() {
        let pool = Zen5SpinPool::new(4, false);
        let batch = 8usize;
        let v_heads = 32usize;
        let q_heads = 16usize;
        let dim = 128usize;
        let qkv_stride = (2 * q_heads + v_heads) * dim + 64;
        let gate_stride = v_heads * dim + 32;
        let gate_offset = 16usize;
        let out_stride = v_heads * dim;
        let head_elems = dim * dim;

        for (with_norm, use_silu) in [(false, false), (true, true)] {
            let init_states: Vec<Vec<u16>> = (0..batch)
                .map(|s| {
                    (0..v_heads * head_elems)
                        .map(|i| f32_to_bf16((((i + s * 31) % 89) as f32 - 44.0) * 0.004))
                        .collect()
                })
                .collect();
            let qkv_batch: Vec<f32> = (0..batch * qkv_stride)
                .map(|i| ((i as f32) * 0.023).sin() * 0.22)
                .collect();
            let gate_batch: Vec<f32> = (0..batch * gate_stride)
                .map(|i| ((i as f32) * 0.031).cos() * 1.1)
                .collect();
            let alpha_batch: Vec<f32> = (0..batch * v_heads)
                .map(|i| 0.8 + ((i % 32) as f32) * 0.005)
                .collect();
            let beta_batch: Vec<f32> = (0..batch * v_heads)
                .map(|i| 0.04 + ((i % 17) as f32) * 0.003)
                .collect();
            let nw: Vec<f32> = (0..dim).map(|i| 0.9 + (i as f32) * 0.001).collect();
            let nw_opt = if with_norm { Some(nw.as_slice()) } else { None };

            let mut states_ref = init_states.clone();
            let mut out_ref = vec![0.0f32; batch * out_stride];
            for s in 0..batch {
                let qb = s * qkv_stride;
                let gb = s * gate_stride + gate_offset;
                gdn_recurrent_step_zen5(
                    &mut states_ref[s],
                    &qkv_batch[qb..qb + q_heads * dim],
                    &qkv_batch[qb + q_heads * dim..qb + 2 * q_heads * dim],
                    &qkv_batch[qb + 2 * q_heads * dim..qb + (2 * q_heads + v_heads) * dim],
                    &alpha_batch[s * v_heads..(s + 1) * v_heads],
                    &beta_batch[s * v_heads..(s + 1) * v_heads],
                    &gate_batch[gb..gb + v_heads * dim],
                    nw_opt,
                    1e-6,
                    use_silu,
                    &mut out_ref[s * out_stride..(s + 1) * out_stride],
                    &pool,
                );
            }

            let mut states_ms = init_states;
            let mut slot_refs: Vec<&mut [u16]> =
                states_ms.iter_mut().map(|v| v.as_mut_slice()).collect();
            let mut out_ms = vec![0.0f32; batch * out_stride];
            gdn_recurrent_step_multi_slot_zen5(
                &mut slot_refs,
                &qkv_batch,
                qkv_stride,
                &gate_batch,
                gate_stride,
                gate_offset,
                &alpha_batch,
                &beta_batch,
                v_heads,
                q_heads,
                nw_opt,
                1e-6,
                use_silu,
                &mut out_ms,
                &pool,
            );

            assert_eq!(out_ms, out_ref, "multi-slot GDN out must be bit-exact");
            assert_eq!(states_ms, states_ref, "multi-slot GDN state must be bit-exact");
        }
    }
}
