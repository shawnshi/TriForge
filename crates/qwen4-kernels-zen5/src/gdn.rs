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

#[inline(always)]
fn map_vh_to_qkh(vh: usize, q_heads: usize, v_heads: usize, v_head_modulo: bool) -> usize {
    if v_head_modulo {
        vh % q_heads.max(1)
    } else {
        (vh / (v_heads / q_heads.max(1)).max(1)).min(q_heads.saturating_sub(1))
    }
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
    gdn_recurrent_step_layout_zen5(
        state_bf16, q, k, v, alpha, beta, gate, norm_weight, rms_eps, use_silu_gate, false, out,
        pool,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_layout_zen5(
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
    v_head_modulo: bool,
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
    let use_avx512 = crate::has_avx512_bw_fma_dq();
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
            let qkh = map_vh_to_qkh(vh, q_heads, v_heads, v_head_modulo);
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

/// Advance GDN BF16 state only (`S_t = a_t * S_{t-1} + b_t * (v_t - a_t * S_{t-1} k_t) k_t^T`),
/// skipping Q dot-product, RMSNorm, gating, and output write for zero-copy speculative replay.
#[allow(clippy::too_many_arguments)]
pub fn gdn_advance_state_only_layout_zen5(
    state_bf16: &mut [u16],
    k_batch: &[f32],
    v_batch: &[f32],
    alpha_batch: &[f32],
    beta_batch: &[f32],
    batch: usize,
    v_heads: usize,
    q_heads: usize,
    v_head_modulo: bool,
    pool: &Zen5SpinPool,
) {
    const DIM: usize = 128;
    const HEAD_ELEMS: usize = DIM * DIM;
    if batch == 0 || v_heads == 0 || q_heads == 0 {
        return;
    }
    let k_stride = q_heads * DIM;
    let v_stride = v_heads * DIM;
    debug_assert!(state_bf16.len() >= v_heads * HEAD_ELEMS);
    debug_assert!(k_batch.len() >= batch * k_stride);
    debug_assert!(v_batch.len() >= batch * v_stride);
    debug_assert!(alpha_batch.len() >= batch * v_heads);
    debug_assert!(beta_batch.len() >= batch * v_heads);

    let state_addr = state_bf16.as_mut_ptr() as usize;
    let use_avx512 = crate::has_avx512_bw_fma_dq();
    let next_head = AtomicUsize::new(0);
    pool.parallel_for_workers(|_, _| {
        let s_base = state_addr as *mut u16;
        let mut s_f32 = [0.0f32; HEAD_ELEMS];
        let mut delta = [0.0f32; DIM];
        loop {
            let vh = next_head.fetch_add(1, Ordering::Relaxed);
            if vh >= v_heads {
                break;
            }
            let qkh = map_vh_to_qkh(vh, q_heads, v_heads, v_head_modulo);
            let s_mat = unsafe { std::slice::from_raw_parts_mut(s_base.add(vh * HEAD_ELEMS), HEAD_ELEMS) };
            for idx in 0..HEAD_ELEMS {
                s_f32[idx] = f32::from_bits((s_mat[idx] as u32) << 16);
            }
            if use_avx512 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    gdn_advance_state_only_head_avx512(
                        &mut s_f32,
                        k_batch,
                        v_batch,
                        alpha_batch,
                        beta_batch,
                        k_stride,
                        v_stride,
                        qkh,
                        vh,
                        v_heads,
                        batch,
                    );
                }
            } else {
                for t in 0..batch {
                    let k_h = &k_batch[t * k_stride + qkh * DIM..t * k_stride + (qkh + 1) * DIM];
                    let v_h = &v_batch[t * v_stride + vh * DIM..t * v_stride + (vh + 1) * DIM];
                    let a = alpha_batch[t * v_heads + vh];
                    let b = beta_batch[t * v_heads + vh];
                    for i in 0..DIM {
                        let row = &mut s_f32[i * DIM..(i + 1) * DIM];
                        let mut sk = 0.0f32;
                        for j in 0..DIM {
                            row[j] *= a;
                            sk = row[j].mul_add(k_h[j], sk);
                        }
                        let d = b * (v_h[i] - sk);
                        delta[i] = d;
                        for j in 0..DIM {
                            row[j] = d.mul_add(k_h[j], row[j]);
                        }
                    }
                }
            }
            for idx in 0..HEAD_ELEMS {
                s_mat[idx] = f32_to_bf16(s_f32[idx]);
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma,avx512dq")]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_advance_state_only_head_avx512(
    s_f32: &mut [f32],
    k_batch: &[f32],
    v_batch: &[f32],
    alpha_batch: &[f32],
    beta_batch: &[f32],
    k_stride: usize,
    v_stride: usize,
    qkh: usize,
    vh: usize,
    v_heads: usize,
    batch: usize,
) {
    use std::arch::x86_64::*;
    const DIM: usize = 128;
    let s_ptr = s_f32.as_mut_ptr();
    for t in 0..batch {
        let kp = k_batch.as_ptr().add(t * k_stride + qkh * DIM);
        let vp = v_batch.as_ptr().add(t * v_stride + vh * DIM);
        let a_v = _mm512_set1_ps(alpha_batch[t * v_heads + vh]);
        let b = beta_batch[t * v_heads + vh];
        let k0 = _mm512_loadu_ps(kp);
        let k1 = _mm512_loadu_ps(kp.add(16));
        let k2 = _mm512_loadu_ps(kp.add(32));
        let k3 = _mm512_loadu_ps(kp.add(48));
        let k4 = _mm512_loadu_ps(kp.add(64));
        let k5 = _mm512_loadu_ps(kp.add(80));
        let k6 = _mm512_loadu_ps(kp.add(96));
        let k7 = _mm512_loadu_ps(kp.add(112));
        for i in 0..DIM {
            let rp = s_ptr.add(i * DIM);
            let r0 = _mm512_mul_ps(_mm512_loadu_ps(rp), a_v);
            let r1 = _mm512_mul_ps(_mm512_loadu_ps(rp.add(16)), a_v);
            let r2 = _mm512_mul_ps(_mm512_loadu_ps(rp.add(32)), a_v);
            let r3 = _mm512_mul_ps(_mm512_loadu_ps(rp.add(48)), a_v);
            let r4 = _mm512_mul_ps(_mm512_loadu_ps(rp.add(64)), a_v);
            let r5 = _mm512_mul_ps(_mm512_loadu_ps(rp.add(80)), a_v);
            let r6 = _mm512_mul_ps(_mm512_loadu_ps(rp.add(96)), a_v);
            let r7 = _mm512_mul_ps(_mm512_loadu_ps(rp.add(112)), a_v);
            let mut acc0 = _mm512_mul_ps(r0, k0);
            let mut acc1 = _mm512_mul_ps(r1, k1);
            let mut acc2 = _mm512_mul_ps(r2, k2);
            let mut acc3 = _mm512_mul_ps(r3, k3);
            acc0 = _mm512_fmadd_ps(r4, k4, acc0);
            acc1 = _mm512_fmadd_ps(r5, k5, acc1);
            acc2 = _mm512_fmadd_ps(r6, k6, acc2);
            acc3 = _mm512_fmadd_ps(r7, k7, acc3);
            let sk = _mm512_reduce_add_ps(_mm512_add_ps(
                _mm512_add_ps(acc0, acc1),
                _mm512_add_ps(acc2, acc3),
            ));
            let d_v = _mm512_set1_ps(b * (*vp.add(i) - sk));
            _mm512_storeu_ps(rp, _mm512_fmadd_ps(d_v, k0, r0));
            _mm512_storeu_ps(rp.add(16), _mm512_fmadd_ps(d_v, k1, r1));
            _mm512_storeu_ps(rp.add(32), _mm512_fmadd_ps(d_v, k2, r2));
            _mm512_storeu_ps(rp.add(48), _mm512_fmadd_ps(d_v, k3, r3));
            _mm512_storeu_ps(rp.add(64), _mm512_fmadd_ps(d_v, k4, r4));
            _mm512_storeu_ps(rp.add(80), _mm512_fmadd_ps(d_v, k5, r5));
            _mm512_storeu_ps(rp.add(96), _mm512_fmadd_ps(d_v, k6, r6));
            _mm512_storeu_ps(rp.add(112), _mm512_fmadd_ps(d_v, k7, r7));
        }
    }
}

/// FP32 state variant of `gdn_advance_state_only_layout_zen5`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_advance_state_only_f32_layout_zen5(
    state_f32: &mut [f32],
    k_batch: &[f32],
    v_batch: &[f32],
    alpha_batch: &[f32],
    beta_batch: &[f32],
    batch: usize,
    v_heads: usize,
    q_heads: usize,
    v_head_modulo: bool,
    pool: &Zen5SpinPool,
) {
    const DIM: usize = 128;
    const HEAD_ELEMS: usize = DIM * DIM;
    if batch == 0 || v_heads == 0 || q_heads == 0 {
        return;
    }
    let k_stride = q_heads * DIM;
    let v_stride = v_heads * DIM;
    debug_assert!(state_f32.len() >= v_heads * HEAD_ELEMS);
    debug_assert!(k_batch.len() >= batch * k_stride);
    debug_assert!(v_batch.len() >= batch * v_stride);
    debug_assert!(alpha_batch.len() >= batch * v_heads);
    debug_assert!(beta_batch.len() >= batch * v_heads);

    let state_addr = state_f32.as_mut_ptr() as usize;
    let use_avx512 = crate::has_avx512_bw_fma_dq();
    let next_head = AtomicUsize::new(0);
    pool.parallel_for_workers(|_, _| {
        let s_base = state_addr as *mut f32;
        loop {
            let vh = next_head.fetch_add(1, Ordering::Relaxed);
            if vh >= v_heads {
                break;
            }
            let qkh = map_vh_to_qkh(vh, q_heads, v_heads, v_head_modulo);
            let s_mat = unsafe { std::slice::from_raw_parts_mut(s_base.add(vh * HEAD_ELEMS), HEAD_ELEMS) };
            if use_avx512 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    gdn_advance_state_only_head_avx512(
                        s_mat,
                        k_batch,
                        v_batch,
                        alpha_batch,
                        beta_batch,
                        k_stride,
                        v_stride,
                        qkh,
                        vh,
                        v_heads,
                        batch,
                    );
                }
            } else {
                for t in 0..batch {
                    let k_h = &k_batch[t * k_stride + qkh * DIM..t * k_stride + (qkh + 1) * DIM];
                    let v_h = &v_batch[t * v_stride + vh * DIM..t * v_stride + (vh + 1) * DIM];
                    let a = alpha_batch[t * v_heads + vh];
                    let b = beta_batch[t * v_heads + vh];
                    for i in 0..DIM {
                        let row = &mut s_mat[i * DIM..(i + 1) * DIM];
                        let mut sk = 0.0f32;
                        for j in 0..DIM {
                            row[j] *= a;
                            sk = row[j].mul_add(k_h[j], sk);
                        }
                        let d = b * (v_h[i] - sk);
                        for j in 0..DIM {
                            row[j] = d.mul_add(k_h[j], row[j]);
                        }
                    }
                }
            }
        }
    });
}

/// Bit-exact BF16 state-only advance matching `gdn_head_step_avx512_bf16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16,fma,avx512dq")]
unsafe fn gdn_advance_head_bf16_avx512_bf16(
    s_mat: &mut [u16],
    k_h: &[f32],
    v_h: &[f32],
    a: f32,
    b: f32,
) {
    use std::arch::x86_64::*;
    let kp = k_h.as_ptr();
    let k0 = _mm512_loadu_ps(kp);
    let k1 = _mm512_loadu_ps(kp.add(16));
    let k2 = _mm512_loadu_ps(kp.add(32));
    let k3 = _mm512_loadu_ps(kp.add(48));
    let k4 = _mm512_loadu_ps(kp.add(64));
    let k5 = _mm512_loadu_ps(kp.add(80));
    let k6 = _mm512_loadu_ps(kp.add(96));
    let k7 = _mm512_loadu_ps(kp.add(112));
    let a_v = _mm512_set1_ps(a);
    let s_ptr = s_mat.as_mut_ptr();

    #[inline(always)]
    unsafe fn load_bf16_16(p: *const u16) -> __m512 {
        let v16 = _mm256_loadu_si256(p as *const __m256i);
        _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16))
    }

    #[inline(always)]
    unsafe fn store_bf16_pair(p: *mut u16, lo: __m512, hi: __m512) {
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

        let delta_v = _mm512_set1_ps(b * (v_h[i] - a * sk));
        let u0 = _mm512_fmadd_ps(a_v, r0, _mm512_mul_ps(delta_v, k0));
        let u1 = _mm512_fmadd_ps(a_v, r1, _mm512_mul_ps(delta_v, k1));
        store_bf16_pair(rp, u0, u1);
        let u2 = _mm512_fmadd_ps(a_v, r2, _mm512_mul_ps(delta_v, k2));
        let u3 = _mm512_fmadd_ps(a_v, r3, _mm512_mul_ps(delta_v, k3));
        store_bf16_pair(rp.add(32), u2, u3);
        let u4 = _mm512_fmadd_ps(a_v, r4, _mm512_mul_ps(delta_v, k4));
        let u5 = _mm512_fmadd_ps(a_v, r5, _mm512_mul_ps(delta_v, k5));
        store_bf16_pair(rp.add(64), u4, u5);
        let u6 = _mm512_fmadd_ps(a_v, r6, _mm512_mul_ps(delta_v, k6));
        let u7 = _mm512_fmadd_ps(a_v, r7, _mm512_mul_ps(delta_v, k7));
        store_bf16_pair(rp.add(96), u6, u7);
    }
}

/// Bit-exact BF16 state-only advance matching `gdn_head_step_avx512`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma,avx512dq,avx512vl")]
unsafe fn gdn_advance_head_bf16_avx512(
    s_mat: &mut [u16],
    k_h: &[f32],
    v_h: &[f32],
    a: f32,
    b: f32,
) {
    use std::arch::x86_64::*;
    let kp = k_h.as_ptr();
    let k0 = _mm512_loadu_ps(kp);
    let k1 = _mm512_loadu_ps(kp.add(16));
    let k2 = _mm512_loadu_ps(kp.add(32));
    let k3 = _mm512_loadu_ps(kp.add(48));
    let k4 = _mm512_loadu_ps(kp.add(64));
    let k5 = _mm512_loadu_ps(kp.add(80));
    let k6 = _mm512_loadu_ps(kp.add(96));
    let k7 = _mm512_loadu_ps(kp.add(112));
    let a_v = _mm512_set1_ps(a);
    let bias_round = _mm512_set1_epi32(0x7fff);
    let one_i32 = _mm512_set1_epi32(1);
    let nan_mask = _mm512_set1_epi32(0x7fff_ffff);
    let inf_bits = _mm512_set1_epi32(0x7f80_0000);
    let qnan_bf16 = _mm256_set1_epi16(0x7fc0u16 as i16);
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

        let delta_v = _mm512_set1_ps(b * (v_h[i] - a * sk));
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
    }
}

/// Bit-exact FP32 state-only advance matching `gdn_head_step_f32_avx512`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn gdn_advance_head_f32_avx512(
    s_mat: &mut [f32],
    k_h: &[f32],
    v_h: &[f32],
    a: f32,
    b: f32,
) {
    use std::arch::x86_64::*;
    let kp = k_h.as_ptr();
    let k0 = _mm512_loadu_ps(kp);
    let k1 = _mm512_loadu_ps(kp.add(16));
    let k2 = _mm512_loadu_ps(kp.add(32));
    let k3 = _mm512_loadu_ps(kp.add(48));
    let k4 = _mm512_loadu_ps(kp.add(64));
    let k5 = _mm512_loadu_ps(kp.add(80));
    let k6 = _mm512_loadu_ps(kp.add(96));
    let k7 = _mm512_loadu_ps(kp.add(112));
    let a_v = _mm512_set1_ps(a);
    let s_ptr = s_mat.as_mut_ptr();

    for i in 0..128usize {
        if i + 4 < 128 {
            let np = s_ptr.add((i + 4) * 128);
            _mm_prefetch(np as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(96) as *const i8, _MM_HINT_T0);
        }
        let rp = s_ptr.add(i * 128);
        let r0 = _mm512_loadu_ps(rp);
        let r1 = _mm512_loadu_ps(rp.add(16));
        let r2 = _mm512_loadu_ps(rp.add(32));
        let r3 = _mm512_loadu_ps(rp.add(48));
        let r4 = _mm512_loadu_ps(rp.add(64));
        let r5 = _mm512_loadu_ps(rp.add(80));
        let r6 = _mm512_loadu_ps(rp.add(96));
        let r7 = _mm512_loadu_ps(rp.add(112));

        let mut sk_a = _mm512_mul_ps(r0, k0);
        let mut sk_b = _mm512_mul_ps(r1, k1);
        let mut sk_c = _mm512_mul_ps(r2, k2);
        let mut sk_d = _mm512_mul_ps(r3, k3);
        sk_a = _mm512_fmadd_ps(r4, k4, sk_a);
        sk_b = _mm512_fmadd_ps(r5, k5, sk_b);
        sk_c = _mm512_fmadd_ps(r6, k6, sk_c);
        sk_d = _mm512_fmadd_ps(r7, k7, sk_d);
        let sk = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(sk_a, sk_b), _mm512_add_ps(sk_c, sk_d)));

        let delta_v = _mm512_set1_ps(b * (v_h[i] - a * sk));
        _mm512_storeu_ps(rp, _mm512_fmadd_ps(a_v, r0, _mm512_mul_ps(delta_v, k0)));
        _mm512_storeu_ps(rp.add(16), _mm512_fmadd_ps(a_v, r1, _mm512_mul_ps(delta_v, k1)));
        _mm512_storeu_ps(rp.add(32), _mm512_fmadd_ps(a_v, r2, _mm512_mul_ps(delta_v, k2)));
        _mm512_storeu_ps(rp.add(48), _mm512_fmadd_ps(a_v, r3, _mm512_mul_ps(delta_v, k3)));
        _mm512_storeu_ps(rp.add(64), _mm512_fmadd_ps(a_v, r4, _mm512_mul_ps(delta_v, k4)));
        _mm512_storeu_ps(rp.add(80), _mm512_fmadd_ps(a_v, r5, _mm512_mul_ps(delta_v, k5)));
        _mm512_storeu_ps(rp.add(96), _mm512_fmadd_ps(a_v, r6, _mm512_mul_ps(delta_v, k6)));
        _mm512_storeu_ps(rp.add(112), _mm512_fmadd_ps(a_v, r7, _mm512_mul_ps(delta_v, k7)));
    }
}

/// Per-layer descriptor for single-barrier BF16 GDN restore + replay.
pub struct GdnReplayLayerBf16 {
    pub state_ptr: *mut u16,
    pub state_len: usize,
    pub base_ptr: *const u16,
    pub base_len: usize,
    pub conv_ptr: *mut f32,
    pub conv_src_ptr: *const f32,
    pub conv_len: usize,
    pub k_ptr: *const f32,
    pub v_ptr: *const f32,
    pub alpha_ptr: *const f32,
    pub beta_ptr: *const f32,
    pub replay_n: usize,
    pub v_heads: usize,
    pub q_heads: usize,
    pub v_head_modulo: bool,
}

unsafe impl Sync for GdnReplayLayerBf16 {}
unsafe impl Send for GdnReplayLayerBf16 {}

/// Single-barrier parallel BF16 restore + bit-exact AVX-512 replay across all GDN layers.
///
/// # Safety
/// Caller must ensure all pointers in `layers` are valid, properly aligned, and non-overlapping
/// for mutable destinations across the duration of this call.
pub unsafe fn gdn_restore_and_replay_layers_bf16_zen5(
    layers: &[GdnReplayLayerBf16],
    pool: &Zen5SpinPool,
) {
    const DIM: usize = 128;
    const HEAD_ELEMS: usize = DIM * DIM;
    if layers.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = crate::has_avx512_bw_fma_dq();
    #[cfg(target_arch = "x86_64")]
    let use_avx512_bf16 = use_avx512 && std::is_x86_feature_detected!("avx512bf16");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512_bf16 = false;

    let mut ends: Vec<usize> = Vec::with_capacity(layers.len());
    let mut total_tasks = 0usize;
    for l in layers {
        total_tasks += l.v_heads;
        ends.push(total_tasks);
    }
    if total_tasks == 0 {
        return;
    }
    let next_task = AtomicUsize::new(0);
    let ends_ref = ends.as_slice();
    pool.parallel_for_workers(|_, _| {
        let mut cur_l = 0usize;
        loop {
            let task = next_task.fetch_add(1, Ordering::Relaxed);
            if task >= total_tasks {
                break;
            }
            while cur_l < ends_ref.len() && task >= ends_ref[cur_l] {
                cur_l += 1;
            }
            let l_start = if cur_l == 0 { 0 } else { ends_ref[cur_l - 1] };
            let vh = task - l_start;
            let ld = &layers[cur_l];
            if vh == 0 && ld.conv_len > 0 && !ld.conv_ptr.is_null() && !ld.conv_src_ptr.is_null() {
                std::ptr::copy_nonoverlapping(ld.conv_src_ptr, ld.conv_ptr, ld.conv_len);
            }
            let need = (vh + 1) * HEAD_ELEMS;
            if ld.state_len < need || ld.base_len < need {
                continue;
            }
            let s_mat = std::slice::from_raw_parts_mut(ld.state_ptr.add(vh * HEAD_ELEMS), HEAD_ELEMS);
            std::ptr::copy_nonoverlapping(ld.base_ptr.add(vh * HEAD_ELEMS), s_mat.as_mut_ptr(), HEAD_ELEMS);
            if ld.replay_n > 0 {
                let qkh = map_vh_to_qkh(vh, ld.q_heads, ld.v_heads, ld.v_head_modulo);
                let k_stride = ld.q_heads * DIM;
                let v_stride = ld.v_heads * DIM;
                for t in 0..ld.replay_n {
                    let k_h = std::slice::from_raw_parts(ld.k_ptr.add(t * k_stride + qkh * DIM), DIM);
                    let v_h = std::slice::from_raw_parts(ld.v_ptr.add(t * v_stride + vh * DIM), DIM);
                    let a = *ld.alpha_ptr.add(t * ld.v_heads + vh);
                    let b = *ld.beta_ptr.add(t * ld.v_heads + vh);
                    if use_avx512_bf16 {
                        #[cfg(target_arch = "x86_64")]
                        gdn_advance_head_bf16_avx512_bf16(s_mat, k_h, v_h, a, b);
                    } else if use_avx512 {
                        #[cfg(target_arch = "x86_64")]
                        gdn_advance_head_bf16_avx512(s_mat, k_h, v_h, a, b);
                    } else {
                        for i in 0..DIM {
                            let row = &mut s_mat[i * DIM..(i + 1) * DIM];
                            let mut sk = 0.0f32;
                            for j in 0..DIM {
                                let sv = f32::from_bits((row[j] as u32) << 16);
                                sk = sv.mul_add(k_h[j], sk);
                            }
                            let delta_i = b * (v_h[i] - a * sk);
                            for j in 0..DIM {
                                let sv = f32::from_bits((row[j] as u32) << 16);
                                row[j] = f32_to_bf16(a.mul_add(sv, delta_i * k_h[j]));
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Per-layer descriptor for single-barrier FP32 GDN restore + replay.
pub struct GdnReplayLayerF32 {
    pub state_ptr: *mut f32,
    pub state_len: usize,
    pub base_ptr: *const f32,
    pub base_len: usize,
    pub conv_ptr: *mut f32,
    pub conv_src_ptr: *const f32,
    pub conv_len: usize,
    pub k_ptr: *const f32,
    pub v_ptr: *const f32,
    pub alpha_ptr: *const f32,
    pub beta_ptr: *const f32,
    pub replay_n: usize,
    pub v_heads: usize,
    pub q_heads: usize,
    pub v_head_modulo: bool,
}

unsafe impl Sync for GdnReplayLayerF32 {}
unsafe impl Send for GdnReplayLayerF32 {}

/// Single-barrier parallel FP32 restore + bit-exact AVX-512 replay across all GDN layers.
///
/// # Safety
/// Caller must ensure all pointers in `layers` are valid, properly aligned, and non-overlapping
/// for mutable destinations across the duration of this call.
pub unsafe fn gdn_restore_and_replay_layers_f32_zen5(
    layers: &[GdnReplayLayerF32],
    pool: &Zen5SpinPool,
) {
    const DIM: usize = 128;
    const HEAD_ELEMS: usize = DIM * DIM;
    if layers.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = crate::has_avx512_bw_fma_dq();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;

    let mut ends: Vec<usize> = Vec::with_capacity(layers.len());
    let mut total_tasks = 0usize;
    for l in layers {
        total_tasks += l.v_heads;
        ends.push(total_tasks);
    }
    if total_tasks == 0 {
        return;
    }
    let next_task = AtomicUsize::new(0);
    let ends_ref = ends.as_slice();
    pool.parallel_for_workers(|_, _| {
        let mut cur_l = 0usize;
        loop {
            let task = next_task.fetch_add(1, Ordering::Relaxed);
            if task >= total_tasks {
                break;
            }
            while cur_l < ends_ref.len() && task >= ends_ref[cur_l] {
                cur_l += 1;
            }
            let l_start = if cur_l == 0 { 0 } else { ends_ref[cur_l - 1] };
            let vh = task - l_start;
            let ld = &layers[cur_l];
            if vh == 0 && ld.conv_len > 0 && !ld.conv_ptr.is_null() && !ld.conv_src_ptr.is_null() {
                std::ptr::copy_nonoverlapping(ld.conv_src_ptr, ld.conv_ptr, ld.conv_len);
            }
            let need = (vh + 1) * HEAD_ELEMS;
            if ld.state_len < need || ld.base_len < need {
                continue;
            }
            let s_mat = std::slice::from_raw_parts_mut(ld.state_ptr.add(vh * HEAD_ELEMS), HEAD_ELEMS);
            std::ptr::copy_nonoverlapping(ld.base_ptr.add(vh * HEAD_ELEMS), s_mat.as_mut_ptr(), HEAD_ELEMS);
            if ld.replay_n > 0 {
                let qkh = map_vh_to_qkh(vh, ld.q_heads, ld.v_heads, ld.v_head_modulo);
                let k_stride = ld.q_heads * DIM;
                let v_stride = ld.v_heads * DIM;
                for t in 0..ld.replay_n {
                    let k_h = std::slice::from_raw_parts(ld.k_ptr.add(t * k_stride + qkh * DIM), DIM);
                    let v_h = std::slice::from_raw_parts(ld.v_ptr.add(t * v_stride + vh * DIM), DIM);
                    let a = *ld.alpha_ptr.add(t * ld.v_heads + vh);
                    let b = *ld.beta_ptr.add(t * ld.v_heads + vh);
                    if use_avx512 {
                        #[cfg(target_arch = "x86_64")]
                        gdn_advance_head_f32_avx512(s_mat, k_h, v_h, a, b);
                    } else {
                        for i in 0..DIM {
                            let row = &mut s_mat[i * DIM..(i + 1) * DIM];
                            let mut sk = 0.0f32;
                            for j in 0..DIM {
                                sk = row[j].mul_add(k_h[j], sk);
                            }
                            let delta_i = b * (v_h[i] - a * sk);
                            for j in 0..DIM {
                                row[j] = a.mul_add(row[j], delta_i * k_h[j]);
                            }
                        }
                    }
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
    gdn_recurrent_step_multi_slot_layout_zen5(
        slot_states,
        qkv_batch,
        qkv_stride,
        gate_batch,
        gate_stride,
        gate_offset,
        alpha_batch,
        beta_batch,
        v_heads,
        q_heads,
        norm_weight,
        rms_eps,
        use_silu_gate,
        false,
        out_batch,
        pool,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_multi_slot_layout_zen5(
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
    v_head_modulo: bool,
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
    let use_avx512 = crate::has_avx512_bw_fma_dq();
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
            let qkh = map_vh_to_qkh(vh, q_heads, v_heads, v_head_modulo);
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
    gdn_recurrent_step_batch_layout_zen5(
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
        false,
        out_batch,
        state_snaps,
        pool,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_batch_layout_zen5(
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
    v_head_modulo: bool,
    out_batch: &mut [f32],
    state_snaps: Option<&mut [&mut [u16]]>,
    pool: &Zen5SpinPool,
) {
    gdn_recurrent_step_batch_layout_with_base_zen5(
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
        v_head_modulo,
        out_batch,
        state_snaps,
        None,
        pool,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_batch_layout_with_base_zen5(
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
    v_head_modulo: bool,
    out_batch: &mut [f32],
    state_snaps: Option<&mut [&mut [u16]]>,
    initial_state_out: Option<&mut [u16]>,
    pool: &Zen5SpinPool,
) {
    gdn_recurrent_step_batch_layout_with_base_and_alt_zen5(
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
        v_head_modulo,
        out_batch,
        state_snaps,
        initial_state_out,
        None,
        pool,
    );
}

/// BF16 batched GDN recurrence with optional base-state capture and slot-0 sibling alt branch.
/// When `alt_slot0_idx` is `Some(alt_idx)` (`alt_idx >= 2` and `alt_idx < batch`), step `t == alt_idx`
/// runs against a TLS copy of `S_1` (the state right after `t == 0`), leaving the main-branch
/// `state_bf16` completely untouched by `alt_idx`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_batch_layout_with_base_and_alt_zen5(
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
    v_head_modulo: bool,
    out_batch: &mut [f32],
    state_snaps: Option<&mut [&mut [u16]]>,
    initial_state_out: Option<&mut [u16]>,
    alt_slot0_idx: Option<usize>,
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

    let alt_idx_eff = alt_slot0_idx.filter(|&idx| idx >= 2 && idx < batch);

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

    if snap_count == 0 && initial_state_out.is_none() && alt_idx_eff.is_none() && batch >= 16 {
        gdn_chunkwise_prefill_layout_zen5(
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
            v_head_modulo,
            out_batch,
            pool,
        );
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = crate::has_avx512_bw_fma_dq();
    #[cfg(target_arch = "x86_64")]
    let use_avx512_bf16 = use_avx512 && std::is_x86_feature_detected!("avx512bf16");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512_bf16 = false;

    thread_local! {
        static GDN_ALT_S1_BF16: std::cell::RefCell<Vec<u16>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    let state_addr = state_bf16.as_mut_ptr() as usize;
    let init_out_addr = initial_state_out
        .filter(|b| b.len() >= v_heads * head_elems)
        .map(|b| b.as_mut_ptr() as usize)
        .unwrap_or(0);
    let out_addr = out_batch.as_mut_ptr() as usize;
    let nw_slice = norm_weight.filter(|w| w.len() >= dim);
    let q_off = 0usize;
    let k_off = q_heads * dim;
    let v_off = 2 * q_heads * dim;
    let out_stride = v_heads * dim;
    let next_head = AtomicUsize::new(0);

    pool.parallel_for_workers(|_worker_idx, _num_workers| {
        let s_base = state_addr as *mut u16;
        let o_base = out_addr as *mut f32;
        GDN_ALT_S1_BF16.with(|s1_cell| {
            let mut s1_ref = s1_cell.borrow_mut();
            if alt_idx_eff.is_some() && s1_ref.len() < head_elems {
                s1_ref.resize(head_elems, 0u16);
            }
            loop {
                let vh = next_head.fetch_add(1, Ordering::Relaxed);
                if vh >= v_heads {
                    break;
                }
                let qkh = map_vh_to_qkh(vh, q_heads, v_heads, v_head_modulo);
                let s_mat = unsafe {
                    std::slice::from_raw_parts_mut(s_base.add(vh * head_elems), head_elems)
                };
                if init_out_addr != 0 {
                    unsafe {
                        let dst_p = (init_out_addr as *mut u16).add(vh * head_elems);
                        std::ptr::copy_nonoverlapping(s_mat.as_ptr(), dst_p, head_elems);
                    }
                }

                for t in 0..batch {
                    let is_alt = alt_idx_eff == Some(t);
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
                        let target_s: &mut [u16] = if is_alt {
                            &mut s1_ref[..head_elems]
                        } else {
                            &mut *s_mat
                        };

                        if use_avx512_bf16 {
                            #[cfg(target_arch = "x86_64")]
                            gdn_head_step_avx512_bf16(
                                target_s, q_h, k_h, v_h, a, b, g_h, nw_slice, rms_eps, use_silu_gate, o_h,
                            );
                        } else if use_avx512 {
                            #[cfg(target_arch = "x86_64")]
                            gdn_head_step_avx512(
                                target_s, q_h, k_h, v_h, a, b, g_h, nw_slice, rms_eps, use_silu_gate, o_h,
                            );
                        } else {
                            gdn_head_step_scalar(
                                target_s, q_h, k_h, v_h, a, b, g_h, nw_slice, rms_eps, use_silu_gate, o_h,
                            );
                        }

                        if t == 0 && alt_idx_eff.is_some() {
                            std::ptr::copy_nonoverlapping(
                                s_mat.as_ptr(),
                                s1_ref.as_mut_ptr(),
                                head_elems,
                            );
                        }
                        if !is_alt && t < snap_count {
                            let dst_p = (snap_ptrs[t] as *mut u16).add(vh * head_elems);
                            std::ptr::copy_nonoverlapping(s_mat.as_ptr(), dst_p, head_elems);
                        }
                    }
                }
            }
        });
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
    gdn_chunkwise_prefill_layout_zen5(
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
        false,
        out_batch,
        pool,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_chunkwise_prefill_layout_zen5(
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
    v_head_modulo: bool,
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
    let use_avx512 = crate::has_avx512_bw_fma_dq();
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
    let next_head = AtomicUsize::new(0);

    pool.parallel_for_workers(|_worker_idx, _num_workers| {
        let s_base = state_addr as *mut u16;
        let o_base = out_addr as *mut f32;

        loop {
            let vh = next_head.fetch_add(1, Ordering::Relaxed);
            if vh >= v_heads {
                break;
            }
            let qkh = map_vh_to_qkh(vh, q_heads, v_heads, v_head_modulo);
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
unsafe fn gdn_head_chunkwise_wy_core_scalar(
    s_f32: &mut [f32; 128 * 128],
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
    let mut s_f32 = [0.0f32; DIM * DIM];
    for idx in 0..DIM * DIM {
        s_f32[idx] = bf16_to_f32(s_mat[idx]);
    }
    gdn_head_chunkwise_wy_core_scalar(
        &mut s_f32,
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
        norm_weight,
        rms_eps,
        use_silu_gate,
        o_base,
    );
    for idx in 0..DIM * DIM {
        s_mat[idx] = f32_to_bf16(s_f32[idx]);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gdn_head_chunkwise_wy_f32_scalar(
    s_mat: &mut [f32],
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
    let s_f32: &mut [f32; DIM * DIM] = (&mut s_mat[..DIM * DIM]).try_into().unwrap();
    gdn_head_chunkwise_wy_core_scalar(
        s_f32,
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
        norm_weight,
        rms_eps,
        use_silu_gate,
        o_base,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma,avx512dq")]
unsafe fn matmul_kq_rows_x_s_t_avx512(
    k_rows: &[[f32; 128]; 32],
    q_rows: &[[f32; 128]; 32],
    len: usize,
    s_f32: &[f32; 128 * 128],
    out_k: &mut [[f32; 128]; 32],
    out_q: &mut [[f32; 128]; 32],
) {
    use std::arch::x86_64::*;

    let s_ptr = s_f32.as_ptr();
    // Spill-free 2x4 ZMM tile: 16 accumulators (8 kc + 8 qc) + 4 sv + 2 kv/qv = 22 live ZMMs (<= 32)
    let mut r = 0usize;
    while r + 2 <= len {
        let k0 = k_rows[r].as_ptr();
        let k1 = k_rows[r + 1].as_ptr();
        let q0 = q_rows[r].as_ptr();
        let q1 = q_rows[r + 1].as_ptr();
        let mut i = 0usize;
        while i < 128 {
            let s0 = s_ptr.add(i * 128);
            let s1 = s_ptr.add((i + 1) * 128);
            let s2 = s_ptr.add((i + 2) * 128);
            let s3 = s_ptr.add((i + 3) * 128);

            let (mut kc00, mut kc01, mut kc02, mut kc03) = (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
            let (mut kc10, mut kc11, mut kc12, mut kc13) = (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
            let (mut qc00, mut qc01, mut qc02, mut qc03) = (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
            let (mut qc10, mut qc11, mut qc12, mut qc13) = (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());

            let mut j = 0usize;
            while j < 128 {
                let sv0 = _mm512_loadu_ps(s0.add(j));
                let sv1 = _mm512_loadu_ps(s1.add(j));
                let sv2 = _mm512_loadu_ps(s2.add(j));
                let sv3 = _mm512_loadu_ps(s3.add(j));

                let kv0 = _mm512_loadu_ps(k0.add(j));
                kc00 = _mm512_fmadd_ps(kv0, sv0, kc00);
                kc01 = _mm512_fmadd_ps(kv0, sv1, kc01);
                kc02 = _mm512_fmadd_ps(kv0, sv2, kc02);
                kc03 = _mm512_fmadd_ps(kv0, sv3, kc03);
                let qv0 = _mm512_loadu_ps(q0.add(j));
                qc00 = _mm512_fmadd_ps(qv0, sv0, qc00);
                qc01 = _mm512_fmadd_ps(qv0, sv1, qc01);
                qc02 = _mm512_fmadd_ps(qv0, sv2, qc02);
                qc03 = _mm512_fmadd_ps(qv0, sv3, qc03);

                let kv1 = _mm512_loadu_ps(k1.add(j));
                kc10 = _mm512_fmadd_ps(kv1, sv0, kc10);
                kc11 = _mm512_fmadd_ps(kv1, sv1, kc11);
                kc12 = _mm512_fmadd_ps(kv1, sv2, kc12);
                kc13 = _mm512_fmadd_ps(kv1, sv3, kc13);
                let qv1 = _mm512_loadu_ps(q1.add(j));
                qc10 = _mm512_fmadd_ps(qv1, sv0, qc10);
                qc11 = _mm512_fmadd_ps(qv1, sv1, qc11);
                qc12 = _mm512_fmadd_ps(qv1, sv2, qc12);
                qc13 = _mm512_fmadd_ps(qv1, sv3, qc13);

                j += 16;
            }

            _mm_storeu_ps(out_k[r].as_mut_ptr().add(i), crate::simd_ops::hsum4_avx512(kc00, kc01, kc02, kc03));
            _mm_storeu_ps(out_k[r + 1].as_mut_ptr().add(i), crate::simd_ops::hsum4_avx512(kc10, kc11, kc12, kc13));
            _mm_storeu_ps(out_q[r].as_mut_ptr().add(i), crate::simd_ops::hsum4_avx512(qc00, qc01, qc02, qc03));
            _mm_storeu_ps(out_q[r + 1].as_mut_ptr().add(i), crate::simd_ops::hsum4_avx512(qc10, qc11, qc12, qc13));
            i += 4;
        }
        r += 2;
    }

    while r < len {
        let kp = k_rows[r].as_ptr();
        let qp = q_rows[r].as_ptr();
        let mut i = 0usize;
        while i < 128 {
            let s0 = s_ptr.add(i * 128);
            let s1 = s_ptr.add((i + 1) * 128);
            let s2 = s_ptr.add((i + 2) * 128);
            let s3 = s_ptr.add((i + 3) * 128);
            let (mut kc0, mut kc1, mut kc2, mut kc3) = (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
            let (mut qc0, mut qc1, mut qc2, mut qc3) = (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
            let mut j = 0usize;
            while j < 128 {
                let sv0 = _mm512_loadu_ps(s0.add(j));
                let sv1 = _mm512_loadu_ps(s1.add(j));
                let sv2 = _mm512_loadu_ps(s2.add(j));
                let sv3 = _mm512_loadu_ps(s3.add(j));
                let kv = _mm512_loadu_ps(kp.add(j));
                kc0 = _mm512_fmadd_ps(kv, sv0, kc0);
                kc1 = _mm512_fmadd_ps(kv, sv1, kc1);
                kc2 = _mm512_fmadd_ps(kv, sv2, kc2);
                kc3 = _mm512_fmadd_ps(kv, sv3, kc3);
                let qv = _mm512_loadu_ps(qp.add(j));
                qc0 = _mm512_fmadd_ps(qv, sv0, qc0);
                qc1 = _mm512_fmadd_ps(qv, sv1, qc1);
                qc2 = _mm512_fmadd_ps(qv, sv2, qc2);
                qc3 = _mm512_fmadd_ps(qv, sv3, qc3);
                j += 16;
            }
            _mm_storeu_ps(out_k[r].as_mut_ptr().add(i), crate::simd_ops::hsum4_avx512(kc0, kc1, kc2, kc3));
            _mm_storeu_ps(out_q[r].as_mut_ptr().add(i), crate::simd_ops::hsum4_avx512(qc0, qc1, qc2, qc3));
            i += 4;
        }
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[target_feature(enable = "avx512f,avx512bw,fma,avx512dq")]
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
#[target_feature(enable = "avx512f,fma,avx512dq")]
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
#[target_feature(enable = "avx512f,avx512bf16,fma,avx512dq")]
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
#[target_feature(enable = "avx512f,avx512bw,fma,avx512dq")]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_head_chunkwise_wy_core_avx512(
    s_f32: &mut [f32; 128 * 128],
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
    use std::arch::x86_64::*;

    const DIM: usize = 128;
    const CHUNK: usize = 32;

    let mut q_chk = [[0.0f32; DIM]; CHUNK];
    let mut k_chk = [[0.0f32; DIM]; CHUNK];
    let mut delta = [[0.0f32; DIM]; CHUNK];
    let mut p_mat = [[0.0f32; DIM]; CHUNK];
    let mut o_inter = [[0.0f32; DIM]; CHUNK];
    let mut b_chk = [0.0f32; CHUNK];
    let mut gamma_init = [0.0f32; CHUNK];
    let mut gamma = [[0.0f32; CHUNK]; CHUNK];

    let mut c0 = 0usize;
    while c0 < batch {
        let len = (batch - c0).min(CHUNK);
        let mut wy_ill_conditioned = false;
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
            let b = beta_batch[t * v_heads + vh];
            if !a.is_finite() || !b.is_finite() || a.abs() > 1e6 || b.abs() > 1e6 {
                wy_ill_conditioned = true;
            }
            b_chk[r] = b;
            gamma_init[r] = if r == 0 { a } else { gamma_init[r - 1] * a };
            if !gamma_init[r].is_finite() {
                wy_ill_conditioned = true;
            }
            gamma[r][r] = 1.0f32;
            for s in 0..r {
                gamma[r][s] = gamma[r - 1][s] * a;
                if !gamma[r][s].is_finite() {
                    wy_ill_conditioned = true;
                }
            }
        }
        if !wy_ill_conditioned {
            for r in 0..len {
                let kk_self = dot128_avx512(&k_chk[r], &k_chk[r]);
                if !kk_self.is_finite() || (b_chk[r] * kk_self).abs() > 1e4 {
                    wy_ill_conditioned = true;
                    break;
                }
            }
        }
        if wy_ill_conditioned {
            for r in 0..len {
                let t = c0 + r;
                let qkv_base = t * qkv_stride;
                let q_h = &qkv_batch[qkv_base + qkh * DIM..qkv_base + (qkh + 1) * DIM];
                let k_h = &qkv_batch[qkv_base + k_off + qkh * DIM..qkv_base + k_off + (qkh + 1) * DIM];
                let v_h = &qkv_batch[qkv_base + v_off + vh * DIM..qkv_base + v_off + (vh + 1) * DIM];
                let g_base = t * gate_stride + gate_offset + vh * DIM;
                let g_h = &gate_batch[g_base..g_base + DIM];
                let a = alpha_batch[t * v_heads + vh];
                let b = beta_batch[t * v_heads + vh];
                let mut raw_o = [0.0f32; DIM];
                for i in 0..DIM {
                    let row = &mut s_f32[i * DIM..(i + 1) * DIM];
                    let mut sk = 0.0f32;
                    for j in 0..DIM {
                        row[j] *= a;
                        sk = row[j].mul_add(k_h[j], sk);
                    }
                    let d = b * (v_h[i] - sk);
                    let mut qo = 0.0f32;
                    for j in 0..DIM {
                        row[j] = d.mul_add(k_h[j], row[j]);
                        qo = row[j].mul_add(q_h[j], qo);
                    }
                    raw_o[i] = qo;
                }
                let o_h = std::slice::from_raw_parts_mut(o_base.add(t * out_stride + vh * DIM), DIM);
                finalize_gdn_head_output_avx512(&raw_o, g_h, norm_weight, rms_eps, use_silu_gate, o_h);
            }
            c0 += len;
            continue;
        }

        // Single-pass fused GEMM #1+#2: p_mat = K * S^T and o_inter = Q * S^T (halves 64 KiB S scans)
        matmul_kq_rows_x_s_t_avx512(&k_chk, &q_chk, len, &s_f32, &mut p_mat, &mut o_inter);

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

        // Intra-chunk output + fused RMSNorm/gate (o_inter already computed in single pass above)
        let mut raw_o = [0.0f32; DIM];
        for r in 0..len {
            let giv = _mm512_set1_ps(gamma_init[r]);
            let pp = o_inter[r].as_ptr();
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
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma,avx512dq")]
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

    gdn_head_chunkwise_wy_core_avx512(
        &mut s_f32,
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
        norm_weight,
        rms_eps,
        use_silu_gate,
        o_base,
    );

    if use_avx512_bf16 {
        store_f32_to_bf16_avx512(&s_f32, s_mat);
    } else {
        for idx in 0..DIM * DIM {
            s_mat[idx] = f32_to_bf16(s_f32[idx]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma,avx512dq")]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_head_chunkwise_wy_f32_avx512(
    s_mat: &mut [f32],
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
    let s_f32: &mut [f32; DIM * DIM] = (&mut s_mat[..DIM * DIM]).try_into().unwrap();
    gdn_head_chunkwise_wy_core_avx512(
        s_f32,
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
        norm_weight,
        rms_eps,
        use_silu_gate,
        o_base,
    );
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
#[target_feature(enable = "avx512f,fma,avx512dq")]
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
#[target_feature(enable = "avx512f,avx512bw,avx512bf16,fma,avx512dq")]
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
#[target_feature(enable = "avx512f,avx512bw,fma,avx512dq,avx512vl")]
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

fn gdn_head_step_f32_scalar(
    s_mat: &mut [f32],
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

    finalize_gdn_head_output(&raw_o, g_h, norm_weight, rms_eps, use_silu_gate, o_h);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn gdn_head_step_f32_avx512(
    s_mat: &mut [f32],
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

    for i in 0..128usize {
        if i + 4 < 128 {
            let np = s_ptr.add((i + 4) * 128);
            _mm_prefetch(np as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(32) as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(96) as *const i8, _MM_HINT_T0);
        }
        let rp = s_ptr.add(i * 128);
        let r0 = _mm512_loadu_ps(rp);
        let r1 = _mm512_loadu_ps(rp.add(16));
        let r2 = _mm512_loadu_ps(rp.add(32));
        let r3 = _mm512_loadu_ps(rp.add(48));
        let r4 = _mm512_loadu_ps(rp.add(64));
        let r5 = _mm512_loadu_ps(rp.add(80));
        let r6 = _mm512_loadu_ps(rp.add(96));
        let r7 = _mm512_loadu_ps(rp.add(112));

        let mut sk_a = _mm512_mul_ps(r0, k0);
        let mut sk_b = _mm512_mul_ps(r1, k1);
        let mut sk_c = _mm512_mul_ps(r2, k2);
        let mut sk_d = _mm512_mul_ps(r3, k3);
        sk_a = _mm512_fmadd_ps(r4, k4, sk_a);
        sk_b = _mm512_fmadd_ps(r5, k5, sk_b);
        sk_c = _mm512_fmadd_ps(r6, k6, sk_c);
        sk_d = _mm512_fmadd_ps(r7, k7, sk_d);
        let sk = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(sk_a, sk_b), _mm512_add_ps(sk_c, sk_d)));

        let delta_v = _mm512_set1_ps(b * (v_h[i] - a * sk));

        let u0 = _mm512_fmadd_ps(a_v, r0, _mm512_mul_ps(delta_v, k0));
        let u1 = _mm512_fmadd_ps(a_v, r1, _mm512_mul_ps(delta_v, k1));
        let u2 = _mm512_fmadd_ps(a_v, r2, _mm512_mul_ps(delta_v, k2));
        let u3 = _mm512_fmadd_ps(a_v, r3, _mm512_mul_ps(delta_v, k3));
        let u4 = _mm512_fmadd_ps(a_v, r4, _mm512_mul_ps(delta_v, k4));
        let u5 = _mm512_fmadd_ps(a_v, r5, _mm512_mul_ps(delta_v, k5));
        let u6 = _mm512_fmadd_ps(a_v, r6, _mm512_mul_ps(delta_v, k6));
        let u7 = _mm512_fmadd_ps(a_v, r7, _mm512_mul_ps(delta_v, k7));

        _mm512_storeu_ps(rp, u0);
        _mm512_storeu_ps(rp.add(16), u1);
        _mm512_storeu_ps(rp.add(32), u2);
        _mm512_storeu_ps(rp.add(48), u3);
        _mm512_storeu_ps(rp.add(64), u4);
        _mm512_storeu_ps(rp.add(80), u5);
        _mm512_storeu_ps(rp.add(96), u6);
        _mm512_storeu_ps(rp.add(112), u7);

        let mut sq_a = _mm512_mul_ps(u0, q0);
        let mut sq_b = _mm512_mul_ps(u1, q1);
        let mut sq_c = _mm512_mul_ps(u2, q2);
        let mut sq_d = _mm512_mul_ps(u3, q3);
        sq_a = _mm512_fmadd_ps(u4, q4, sq_a);
        sq_b = _mm512_fmadd_ps(u5, q5, sq_b);
        sq_c = _mm512_fmadd_ps(u6, q6, sq_c);
        sq_d = _mm512_fmadd_ps(u7, q7, sq_d);
        raw_o[i] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(sq_a, sq_b), _mm512_add_ps(sq_c, sq_d)));
    }

    finalize_gdn_head_output_avx512(&raw_o, g_h, norm_weight, rms_eps, use_silu_gate, o_h);
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_f32_zen5(
    state_f32: &mut [f32],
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
    gdn_recurrent_step_f32_layout_zen5(
        state_f32, q, k, v, alpha, beta, gate, norm_weight, rms_eps, use_silu_gate, false, out,
        pool,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_f32_layout_zen5(
    state_f32: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    beta: &[f32],
    gate: &[f32],
    norm_weight: Option<&[f32]>,
    rms_eps: f32,
    use_silu_gate: bool,
    v_head_modulo: bool,
    out: &mut [f32],
    pool: &Zen5SpinPool,
) {
    let v_heads = alpha.len();
    let dim = 128usize;
    if v_heads == 0 {
        return;
    }
    debug_assert!(state_f32.len() >= v_heads * dim * dim);
    debug_assert!(v.len() >= v_heads * dim);
    debug_assert!(gate.len() >= v_heads * dim);
    debug_assert!(out.len() >= v_heads * dim);
    debug_assert!(norm_weight.map(|w| w.len() >= dim).unwrap_or(true));

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = crate::has_avx512_bw_fma_dq();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;

    let state_addr = state_f32.as_mut_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let nw_slice = norm_weight.filter(|w| w.len() >= dim);
    let q_heads = (q.len() / dim).max(1);
    let next_head = AtomicUsize::new(0);

    pool.parallel_for_workers(|_worker_idx, _num_workers| {
        let s_base = state_addr as *mut f32;
        let o_base = out_addr as *mut f32;

        loop {
            let vh = next_head.fetch_add(1, Ordering::Relaxed);
            if vh >= v_heads {
                break;
            }
            let qkh = map_vh_to_qkh(vh, q_heads, v_heads, v_head_modulo);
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

                if use_avx512 {
                    #[cfg(target_arch = "x86_64")]
                    gdn_head_step_f32_avx512(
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
                    gdn_head_step_f32_scalar(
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

#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_multi_slot_f32_zen5(
    slot_states: &mut [&mut [f32]],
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
    gdn_recurrent_step_multi_slot_f32_layout_zen5(
        slot_states,
        qkv_batch,
        qkv_stride,
        gate_batch,
        gate_stride,
        gate_offset,
        alpha_batch,
        beta_batch,
        v_heads,
        q_heads,
        norm_weight,
        rms_eps,
        use_silu_gate,
        false,
        out_batch,
        pool,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_multi_slot_f32_layout_zen5(
    slot_states: &mut [&mut [f32]],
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
    v_head_modulo: bool,
    out_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    let dim = 128usize;
    let head_elems = dim * dim;
    let batch = slot_states.len();
    if batch == 0 || v_heads == 0 || q_heads == 0 {
        return;
    }
    let state_ptrs: Vec<usize> = slot_states.iter_mut().map(|s| s.as_mut_ptr() as usize).collect();
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = crate::has_avx512_bw_fma_dq();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;

    let out_addr = out_batch.as_mut_ptr() as usize;
    let nw_slice = norm_weight.filter(|w| w.len() >= dim);
    let q_off = 0usize;
    let k_off = q_heads * dim;
    let v_off = 2 * q_heads * dim;
    let out_stride = v_heads * dim;
    let total_tasks = batch * v_heads;
    let next_task = AtomicUsize::new(0);

    pool.parallel_for_workers(|_worker_idx, _num_workers| {
        let o_base = out_addr as *mut f32;
        loop {
            let task = next_task.fetch_add(1, Ordering::Relaxed);
            if task >= total_tasks {
                break;
            }
            let s = task / v_heads;
            let vh = task % v_heads;
            let qkh = map_vh_to_qkh(vh, q_heads, v_heads, v_head_modulo);
            let qkv_base = s * qkv_stride;
            let q_h = &qkv_batch[qkv_base + q_off + qkh * dim..qkv_base + q_off + (qkh + 1) * dim];
            let k_h = &qkv_batch[qkv_base + k_off + qkh * dim..qkv_base + k_off + (qkh + 1) * dim];
            let v_h = &qkv_batch[qkv_base + v_off + vh * dim..qkv_base + v_off + (vh + 1) * dim];
            let g_base = s * gate_stride + gate_offset + vh * dim;
            let g_h = &gate_batch[g_base..g_base + dim];
            let a = alpha_batch[s * v_heads + vh];
            let b = beta_batch[s * v_heads + vh];

            unsafe {
                let s_mat = std::slice::from_raw_parts_mut(
                    (state_ptrs[s] as *mut f32).add(vh * head_elems),
                    head_elems,
                );
                let o_h = std::slice::from_raw_parts_mut(o_base.add(s * out_stride + vh * dim), dim);
                if use_avx512 {
                    #[cfg(target_arch = "x86_64")]
                    gdn_head_step_f32_avx512(
                        s_mat, q_h, k_h, v_h, a, b, g_h, nw_slice, rms_eps, use_silu_gate, o_h,
                    );
                } else {
                    gdn_head_step_f32_scalar(
                        s_mat, q_h, k_h, v_h, a, b, g_h, nw_slice, rms_eps, use_silu_gate, o_h,
                    );
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_batch_f32_zen5(
    state_f32: &mut [f32],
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
    state_snaps: Option<&mut [&mut [f32]]>,
    pool: &Zen5SpinPool,
) {
    gdn_recurrent_step_batch_f32_layout_zen5(
        state_f32,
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
        false,
        out_batch,
        state_snaps,
        pool,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_batch_f32_layout_zen5(
    state_f32: &mut [f32],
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
    v_head_modulo: bool,
    out_batch: &mut [f32],
    state_snaps: Option<&mut [&mut [f32]]>,
    pool: &Zen5SpinPool,
) {
    gdn_recurrent_step_batch_f32_layout_with_base_zen5(
        state_f32,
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
        v_head_modulo,
        out_batch,
        state_snaps,
        None,
        pool,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_batch_f32_layout_with_base_zen5(
    state_f32: &mut [f32],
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
    v_head_modulo: bool,
    out_batch: &mut [f32],
    state_snaps: Option<&mut [&mut [f32]]>,
    initial_state_out: Option<&mut [f32]>,
    pool: &Zen5SpinPool,
) {
    gdn_recurrent_step_batch_f32_layout_with_base_and_alt_zen5(
        state_f32,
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
        v_head_modulo,
        out_batch,
        state_snaps,
        initial_state_out,
        None,
        pool,
    );
}

/// FP32 batched GDN recurrence with optional base-state capture and slot-0 sibling alt branch.
#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step_batch_f32_layout_with_base_and_alt_zen5(
    state_f32: &mut [f32],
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
    v_head_modulo: bool,
    out_batch: &mut [f32],
    state_snaps: Option<&mut [&mut [f32]]>,
    initial_state_out: Option<&mut [f32]>,
    alt_slot0_idx: Option<usize>,
    pool: &Zen5SpinPool,
) {
    let dim = 128usize;
    let head_elems = dim * dim;
    if batch == 0 || v_heads == 0 || q_heads == 0 {
        return;
    }

    let alt_idx_eff = alt_slot0_idx.filter(|&idx| idx >= 2 && idx < batch);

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

    if snap_count == 0 && initial_state_out.is_none() && alt_idx_eff.is_none() && batch >= 16 {
        gdn_chunkwise_prefill_f32_layout_zen5(
            state_f32,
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
            v_head_modulo,
            out_batch,
            pool,
        );
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = crate::has_avx512_bw_fma_dq();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;

    thread_local! {
        static GDN_ALT_S1_F32: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    let state_addr = state_f32.as_mut_ptr() as usize;
    let init_out_addr = initial_state_out
        .filter(|b| b.len() >= v_heads * head_elems)
        .map(|b| b.as_mut_ptr() as usize)
        .unwrap_or(0);
    let out_addr = out_batch.as_mut_ptr() as usize;
    let nw_slice = norm_weight.filter(|w| w.len() >= dim);
    let q_off = 0usize;
    let k_off = q_heads * dim;
    let v_off = 2 * q_heads * dim;
    let out_stride = v_heads * dim;
    let next_head = AtomicUsize::new(0);

    pool.parallel_for_workers(|_worker_idx, _num_workers| {
        let s_base = state_addr as *mut f32;
        let o_base = out_addr as *mut f32;
        GDN_ALT_S1_F32.with(|s1_cell| {
            let mut s1_ref = s1_cell.borrow_mut();
            if alt_idx_eff.is_some() && s1_ref.len() < head_elems {
                s1_ref.resize(head_elems, 0.0f32);
            }
            loop {
                let vh = next_head.fetch_add(1, Ordering::Relaxed);
                if vh >= v_heads {
                    break;
                }
                let qkh = map_vh_to_qkh(vh, q_heads, v_heads, v_head_modulo);
                let s_mat = unsafe {
                    std::slice::from_raw_parts_mut(s_base.add(vh * head_elems), head_elems)
                };
                if init_out_addr != 0 {
                    unsafe {
                        let dst_p = (init_out_addr as *mut f32).add(vh * head_elems);
                        std::ptr::copy_nonoverlapping(s_mat.as_ptr(), dst_p, head_elems);
                    }
                }

                for t in 0..batch {
                    let is_alt = alt_idx_eff == Some(t);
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
                        let target_s: &mut [f32] = if is_alt {
                            &mut s1_ref[..head_elems]
                        } else {
                            &mut *s_mat
                        };
                        if use_avx512 {
                            #[cfg(target_arch = "x86_64")]
                            gdn_head_step_f32_avx512(
                                target_s, q_h, k_h, v_h, a, b, g_h, nw_slice, rms_eps, use_silu_gate, o_h,
                            );
                        } else {
                            gdn_head_step_f32_scalar(
                                target_s, q_h, k_h, v_h, a, b, g_h, nw_slice, rms_eps, use_silu_gate, o_h,
                            );
                        }
                        if t == 0 && alt_idx_eff.is_some() {
                            std::ptr::copy_nonoverlapping(
                                s_mat.as_ptr(),
                                s1_ref.as_mut_ptr(),
                                head_elems,
                            );
                        }
                        if !is_alt && t < snap_count {
                            let dst_p = (snap_ptrs[t] as *mut f32).add(vh * head_elems);
                            std::ptr::copy_nonoverlapping(s_mat.as_ptr(), dst_p, head_elems);
                        }
                    }
                }
            }
        });
    });
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_chunkwise_prefill_f32_zen5(
    state_f32: &mut [f32],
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
    gdn_chunkwise_prefill_f32_layout_zen5(
        state_f32,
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
        false,
        out_batch,
        pool,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_chunkwise_prefill_f32_layout_zen5(
    state_f32: &mut [f32],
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
    v_head_modulo: bool,
    out_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    let dim = 128usize;
    let head_elems = dim * dim;
    if batch == 0 || v_heads == 0 || q_heads == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = crate::has_avx512_bw_fma_dq();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;

    let state_addr = state_f32.as_mut_ptr() as usize;
    let out_addr = out_batch.as_mut_ptr() as usize;
    let nw_slice = norm_weight.filter(|w| w.len() >= dim);
    let k_off = q_heads * dim;
    let v_off = 2 * q_heads * dim;
    let out_stride = v_heads * dim;
    let next_head = AtomicUsize::new(0);

    pool.parallel_for_workers(|_worker_idx, _num_workers| {
        let s_base = state_addr as *mut f32;
        let o_base = out_addr as *mut f32;

        loop {
            let vh = next_head.fetch_add(1, Ordering::Relaxed);
            if vh >= v_heads {
                break;
            }
            let qkh = map_vh_to_qkh(vh, q_heads, v_heads, v_head_modulo);
            unsafe {
                let s_mat =
                    std::slice::from_raw_parts_mut(s_base.add(vh * head_elems), head_elems);
                if use_avx512 {
                    #[cfg(target_arch = "x86_64")]
                    gdn_head_chunkwise_wy_f32_avx512(
                        s_mat, qkv_batch, qkv_stride, k_off, v_off, qkh, vh, gate_batch,
                        gate_stride, gate_offset, alpha_batch, beta_batch, batch, v_heads,
                        out_stride, nw_slice, rms_eps, use_silu_gate, o_base,
                    );
                } else {
                    gdn_head_chunkwise_wy_f32_scalar(
                        s_mat, qkv_batch, qkv_stride, k_off, v_off, qkh, vh, gate_batch,
                        gate_stride, gate_offset, alpha_batch, beta_batch, batch, v_heads,
                        out_stride, nw_slice, rms_eps, use_silu_gate, o_base,
                    );
                }
            }
        }
    });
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
        if crate::has_avx512_bw_fma_dq()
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

    #[test]
    fn test_gdn_f32_step_batch_chunkwise_multislot_and_drift() {
        let v_heads = 4usize;
        let q_heads = 2usize;
        let dim = 128usize;
        let head_elems = dim * dim;
        let qkv_stride = (2 * q_heads + v_heads) * dim;
        let gate_stride = v_heads * dim;
        let out_stride = v_heads * dim;
        let pool = Zen5SpinPool::new(4, false);

        let nw: Vec<f32> = (0..dim).map(|i| 0.9 + (i as f32) * 0.001).collect();

        // 1) Batch=4 with snapshots vs scalar FP32 reference
        let batch4 = 4usize;
        let init_f32: Vec<f32> = (0..v_heads * head_elems)
            .map(|i| (((i % 89) as f32) - 44.0) * 0.00313)
            .collect();
        let qkv4: Vec<f32> = (0..batch4 * qkv_stride)
            .map(|i| ((i as f32) * 0.019).sin() * 0.25)
            .collect();
        let gate4: Vec<f32> = (0..batch4 * gate_stride)
            .map(|i| ((i as f32) * 0.027).cos() * 1.1)
            .collect();
        let alpha4: Vec<f32> = (0..batch4 * v_heads).map(|i| 0.88 + ((i % 7) as f32) * 0.01).collect();
        let beta4: Vec<f32> = (0..batch4 * v_heads).map(|i| 0.05 + ((i % 5) as f32) * 0.01).collect();

        let mut st_ref = init_f32.clone();
        let mut out_ref = vec![0.0f32; batch4 * out_stride];
        let mut snaps_ref = vec![vec![0.0f32; v_heads * head_elems]; 3];
        for t in 0..batch4 {
            for vh in 0..v_heads {
                let qkh = vh / (v_heads / q_heads);
                let qb = t * qkv_stride;
                let gb = t * gate_stride + vh * dim;
                gdn_head_step_f32_scalar(
                    &mut st_ref[vh * head_elems..(vh + 1) * head_elems],
                    &qkv4[qb + qkh * dim..qb + (qkh + 1) * dim],
                    &qkv4[qb + q_heads * dim + qkh * dim..qb + q_heads * dim + (qkh + 1) * dim],
                    &qkv4[qb + 2 * q_heads * dim + vh * dim..qb + 2 * q_heads * dim + (vh + 1) * dim],
                    alpha4[t * v_heads + vh],
                    beta4[t * v_heads + vh],
                    &gate4[gb..gb + dim],
                    Some(&nw),
                    1e-6,
                    true,
                    &mut out_ref[t * out_stride + vh * dim..t * out_stride + (vh + 1) * dim],
                );
            }
            if t < 3 {
                snaps_ref[t].copy_from_slice(&st_ref);
            }
        }

        let mut st_b4 = init_f32.clone();
        let mut out_b4 = vec![0.0f32; batch4 * out_stride];
        let mut snaps_b4 = vec![vec![0.0f32; v_heads * head_elems]; 3];
        let mut snap_refs: Vec<&mut [f32]> = snaps_b4.iter_mut().map(|v| v.as_mut_slice()).collect();
        gdn_recurrent_step_batch_f32_zen5(
            &mut st_b4, &qkv4, qkv_stride, &gate4, gate_stride, 0, &alpha4, &beta4, batch4,
            v_heads, q_heads, Some(&nw), 1e-6, true, &mut out_b4, Some(&mut snap_refs), &pool,
        );
        let max_o4 = out_b4.iter().zip(&out_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_s4 = st_b4.iter().zip(&st_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_o4 < 1e-4, "gdn f32 batch4 out err={max_o4}");
        assert!(max_s4 < 1e-4, "gdn f32 batch4 state err={max_s4}");
        for t in 0..3 {
            let err_sn = snaps_b4[t].iter().zip(&snaps_ref[t]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err_sn < 1e-4, "gdn f32 snap[{t}] err={err_sn}");
        }

        // 2) Multi-slot FP32 vs single-step FP32
        let mut ms_states = vec![init_f32.clone(), init_f32.clone(), init_f32.clone(), init_f32.clone()];
        let mut ms_out = vec![0.0f32; batch4 * out_stride];
        let mut ms_ref_states = ms_states.clone();
        let mut ms_ref_out = vec![0.0f32; batch4 * out_stride];
        for s in 0..batch4 {
            let qb = s * qkv_stride;
            let gb = s * gate_stride;
            gdn_recurrent_step_f32_zen5(
                &mut ms_ref_states[s],
                &qkv4[qb..qb + q_heads * dim],
                &qkv4[qb + q_heads * dim..qb + 2 * q_heads * dim],
                &qkv4[qb + 2 * q_heads * dim..qb + (2 * q_heads + v_heads) * dim],
                &alpha4[s * v_heads..(s + 1) * v_heads],
                &beta4[s * v_heads..(s + 1) * v_heads],
                &gate4[gb..gb + v_heads * dim],
                Some(&nw), 1e-6, true,
                &mut ms_ref_out[s * out_stride..(s + 1) * out_stride], &pool,
            );
        }
        let mut slot_refs: Vec<&mut [f32]> = ms_states.iter_mut().map(|v| v.as_mut_slice()).collect();
        gdn_recurrent_step_multi_slot_f32_zen5(
            &mut slot_refs, &qkv4, qkv_stride, &gate4, gate_stride, 0, &alpha4, &beta4,
            v_heads, q_heads, Some(&nw), 1e-6, true, &mut ms_out, &pool,
        );
        assert_eq!(ms_out, ms_ref_out, "multi-slot GDN f32 out must match single-step");
        assert_eq!(ms_states, ms_ref_states, "multi-slot GDN f32 state must match single-step");

        // 3) Batch=64 chunkwise WY FP32 vs scalar FP32 AND vs BF16 drift
        let steps = 64usize;
        let qkv64: Vec<f32> = (0..steps * qkv_stride)
            .map(|i| ((i as f32) * 0.017).sin() * 0.12)
            .collect();
        let gate64: Vec<f32> = (0..steps * gate_stride)
            .map(|i| ((i as f32) * 0.021).cos() * 0.9)
            .collect();
        let alpha64: Vec<f32> = (0..steps * v_heads).map(|i| 0.95 + ((i % 7) as f32) * 0.005).collect();
        let beta64: Vec<f32> = (0..steps * v_heads).map(|i| 0.06 + ((i % 5) as f32) * 0.01).collect();

        let mut ref64 = init_f32.clone();
        let mut out_ref64 = vec![0.0f32; steps * out_stride];
        for t in 0..steps {
            for vh in 0..v_heads {
                let qkh = vh / (v_heads / q_heads);
                let qb = t * qkv_stride;
                let gb = t * gate_stride + vh * dim;
                gdn_head_step_f32_scalar(
                    &mut ref64[vh * head_elems..(vh + 1) * head_elems],
                    &qkv64[qb + qkh * dim..qb + (qkh + 1) * dim],
                    &qkv64[qb + q_heads * dim + qkh * dim..qb + q_heads * dim + (qkh + 1) * dim],
                    &qkv64[qb + 2 * q_heads * dim + vh * dim..qb + 2 * q_heads * dim + (vh + 1) * dim],
                    alpha64[t * v_heads + vh],
                    beta64[t * v_heads + vh],
                    &gate64[gb..gb + dim],
                    Some(&nw), 1e-6, true,
                    &mut out_ref64[t * out_stride + vh * dim..t * out_stride + (vh + 1) * dim],
                );
            }
        }

        let mut st_wy_f32 = init_f32.clone();
        let mut out_wy_f32 = vec![0.0f32; steps * out_stride];
        gdn_recurrent_step_batch_f32_zen5(
            &mut st_wy_f32, &qkv64, qkv_stride, &gate64, gate_stride, 0, &alpha64, &beta64,
            steps, v_heads, q_heads, Some(&nw), 1e-6, true, &mut out_wy_f32, None, &pool,
        );
        let max_wy_o = out_wy_f32.iter().zip(&out_ref64).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_wy_s = st_wy_f32.iter().zip(&ref64).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_wy_o < 1e-4, "gdn f32 wy64 out err={max_wy_o}");
        assert!(max_wy_s < 1e-4, "gdn f32 wy64 state err={max_wy_s}");

        let mut st_bf16: Vec<u16> = init_f32.iter().copied().map(f32_to_bf16).collect();
        let mut out_bf16 = vec![0.0f32; steps * out_stride];
        gdn_recurrent_step_batch_zen5(
            &mut st_bf16, &qkv64, qkv_stride, &gate64, gate_stride, 0, &alpha64, &beta64,
            steps, v_heads, q_heads, Some(&nw), 1e-6, true, &mut out_bf16, None, &pool,
        );
        let err_bf16_state = st_bf16
            .iter()
            .zip(&ref64)
            .map(|(&b, &r)| (bf16_to_f32(b) - r).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_wy_s < err_bf16_state,
            "FP32 GDN state err ({max_wy_s}) must be strictly smaller than BF16 err ({err_bf16_state})"
        );
    }

    #[test]
    fn test_gdn_modulo_v_head_layout_matches_permuted_grouped() {
        let pool = Zen5SpinPool::new(4, false);
        let q_heads = 16usize;
        let v_heads = 32usize;
        let dim = 128usize;
        let head_elems = dim * dim;
        let perm: [usize; 32] = {
            let mut p = [0usize; 32];
            for i in 0..16 {
                p[i] = i * 2;
                p[16 + i] = i * 2 + 1;
            }
            p
        };

        let q: Vec<f32> = (0..q_heads * dim).map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.015).collect();
        let k: Vec<f32> = (0..q_heads * dim).map(|i| (((i * 7 + 11) % 89) as f32 - 44.0) * 0.015).collect();
        let v_grp: Vec<f32> = (0..v_heads * dim).map(|i| (((i * 19 + 3) % 83) as f32 - 41.0) * 0.02).collect();
        let g_grp: Vec<f32> = (0..v_heads * dim).map(|i| (((i * 17 + 1) % 79) as f32 - 39.0) * 0.02).collect();
        let alpha_grp: Vec<f32> = (0..v_heads).map(|h| 0.70 + (h as f32) * 0.008).collect();
        let beta_grp: Vec<f32> = (0..v_heads).map(|h| 0.05 + (h as f32) * 0.006).collect();
        let nw: Vec<f32> = (0..dim).map(|i| 0.8 + (i as f32) * 0.002).collect();

        let mut v_mod = vec![0.0f32; v_heads * dim];
        let mut g_mod = vec![0.0f32; v_heads * dim];
        let mut alpha_mod = vec![0.0f32; v_heads];
        let mut beta_mod = vec![0.0f32; v_heads];
        for (i, &src_h) in perm.iter().enumerate() {
            v_mod[i * dim..(i + 1) * dim].copy_from_slice(&v_grp[src_h * dim..(src_h + 1) * dim]);
            g_mod[i * dim..(i + 1) * dim].copy_from_slice(&g_grp[src_h * dim..(src_h + 1) * dim]);
            alpha_mod[i] = alpha_grp[src_h];
            beta_mod[i] = beta_grp[src_h];
        }

        // BF16 state path
        let mut s_grp_b = vec![0u16; v_heads * head_elems];
        let mut s_mod_b = vec![0u16; v_heads * head_elems];
        let mut o_grp_b = vec![0.0f32; v_heads * dim];
        let mut o_mod_b = vec![0.0f32; v_heads * dim];
        gdn_recurrent_step_layout_zen5(
            &mut s_grp_b, &q, &k, &v_grp, &alpha_grp, &beta_grp, &g_grp, Some(&nw), 1e-6, true, false, &mut o_grp_b, &pool,
        );
        gdn_recurrent_step_layout_zen5(
            &mut s_mod_b, &q, &k, &v_mod, &alpha_mod, &beta_mod, &g_mod, Some(&nw), 1e-6, true, true, &mut o_mod_b, &pool,
        );
        let mut max_err_b = 0.0f32;
        for (i, &src_h) in perm.iter().enumerate() {
            for d in 0..dim {
                max_err_b = max_err_b.max((o_mod_b[i * dim + d] - o_grp_b[src_h * dim + d]).abs());
            }
        }
        assert!(max_err_b < 1e-5, "GDN BF16 modulo layout err={max_err_b}");

        // FP32 state path
        let mut s_grp_f = vec![0.0f32; v_heads * head_elems];
        let mut s_mod_f = vec![0.0f32; v_heads * head_elems];
        let mut o_grp_f = vec![0.0f32; v_heads * dim];
        let mut o_mod_f = vec![0.0f32; v_heads * dim];
        gdn_recurrent_step_f32_layout_zen5(
            &mut s_grp_f, &q, &k, &v_grp, &alpha_grp, &beta_grp, &g_grp, Some(&nw), 1e-6, true, false, &mut o_grp_f, &pool,
        );
        gdn_recurrent_step_f32_layout_zen5(
            &mut s_mod_f, &q, &k, &v_mod, &alpha_mod, &beta_mod, &g_mod, Some(&nw), 1e-6, true, true, &mut o_mod_f, &pool,
        );
        let mut max_err_f = 0.0f32;
        for (i, &src_h) in perm.iter().enumerate() {
            for d in 0..dim {
                max_err_f = max_err_f.max((o_mod_f[i * dim + d] - o_grp_f[src_h * dim + d]).abs());
            }
        }
        assert!(max_err_f < 1e-5, "GDN FP32 modulo layout err={max_err_f}");
    }

    #[test]
    fn test_gdn_single_pass_wy_and_advance_state_only_replay_parity() {
        let pool = Zen5SpinPool::new(4, false);
        let q_heads = 16usize;
        let v_heads = 32usize;
        let dim = 128usize;
        let head_elems = dim * dim;
        let batch = 8usize;
        let qkv_stride = (2 * q_heads + v_heads) * dim;
        let k_off = q_heads * dim;
        let v_off = 2 * q_heads * dim;
        let out_stride = v_heads * dim;

        let init_f32: Vec<f32> = (0..v_heads * head_elems)
            .map(|i| (((i * 11 + 3) % 61) as f32 - 30.0) * 0.002)
            .collect();
        let qkv: Vec<f32> = (0..batch * qkv_stride)
            .map(|i| (((i * 17 + 7) % 83) as f32 - 41.0) * 0.01)
            .collect();
        let gate: Vec<f32> = (0..batch * out_stride)
            .map(|i| (((i * 13 + 5) % 73) as f32 - 36.0) * 0.02)
            .collect();
        let alpha: Vec<f32> = (0..batch * v_heads)
            .map(|i| 0.78 + ((i * 7) % 19) as f32 * 0.01)
            .collect();
        let beta: Vec<f32> = (0..batch * v_heads)
            .map(|i| 0.06 + ((i * 5) % 13) as f32 * 0.01)
            .collect();
        let nw: Vec<f32> = (0..dim).map(|i| 0.85 + (i as f32) * 0.002).collect();

        let mut k_only = vec![0.0f32; batch * q_heads * dim];
        let mut v_only = vec![0.0f32; batch * v_heads * dim];
        for t in 0..batch {
            k_only[t * q_heads * dim..(t + 1) * q_heads * dim]
                .copy_from_slice(&qkv[t * qkv_stride + k_off..t * qkv_stride + v_off]);
            v_only[t * v_heads * dim..(t + 1) * v_heads * dim]
                .copy_from_slice(&qkv[t * qkv_stride + v_off..t * qkv_stride + qkv_stride]);
        }

        // 1) Replay parity for BF16 and FP32 states across accepted in 0..=batch-1
        for acc in 0..batch {
            let n = acc + 1;
            let mut st_full_b: Vec<u16> = init_f32.iter().copied().map(f32_to_bf16).collect();
            let mut out_b = vec![0.0f32; n * out_stride];
            gdn_recurrent_step_batch_layout_zen5(
                &mut st_full_b, &qkv[..n * qkv_stride], qkv_stride,
                &gate[..n * out_stride], out_stride, 0,
                &alpha[..n * v_heads], &beta[..n * v_heads],
                n, v_heads, q_heads, Some(&nw), 1e-6, true, false,
                &mut out_b, None, &pool,
            );
            let mut st_rep_b: Vec<u16> = init_f32.iter().copied().map(f32_to_bf16).collect();
            gdn_advance_state_only_layout_zen5(
                &mut st_rep_b, &k_only[..n * q_heads * dim], &v_only[..n * v_heads * dim],
                &alpha[..n * v_heads], &beta[..n * v_heads],
                n, v_heads, q_heads, false, &pool,
            );
            let err_b = st_full_b.iter().zip(&st_rep_b)
                .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
                .fold(0.0f32, f32::max);
            assert!(err_b < 1e-2, "BF16 replay parity failed at acc={acc}: err={err_b}");

            let mut st_full_f = init_f32.clone();
            let mut out_f = vec![0.0f32; n * out_stride];
            gdn_recurrent_step_batch_f32_layout_zen5(
                &mut st_full_f, &qkv[..n * qkv_stride], qkv_stride,
                &gate[..n * out_stride], out_stride, 0,
                &alpha[..n * v_heads], &beta[..n * v_heads],
                n, v_heads, q_heads, Some(&nw), 1e-6, true, false,
                &mut out_f, None, &pool,
            );
            let mut st_rep_f = init_f32.clone();
            gdn_advance_state_only_f32_layout_zen5(
                &mut st_rep_f, &k_only[..n * q_heads * dim], &v_only[..n * v_heads * dim],
                &alpha[..n * v_heads], &beta[..n * v_heads],
                n, v_heads, q_heads, false, &pool,
            );
            let err_f = st_full_f.iter().zip(&st_rep_f)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_f < 1e-5, "FP32 replay parity failed at acc={acc}: err={err_f}");
        }

        // 2) Single-pass WY (batch=24) vs sequential step-by-step FP32 reference
        let b24 = 24usize;
        let qkv24: Vec<f32> = (0..b24 * qkv_stride)
            .map(|i| (((i * 17 + 7) % 83) as f32 - 41.0) * 0.01)
            .collect();
        let gate24: Vec<f32> = (0..b24 * out_stride)
            .map(|i| (((i * 13 + 5) % 73) as f32 - 36.0) * 0.02)
            .collect();
        let alpha24: Vec<f32> = (0..b24 * v_heads)
            .map(|i| 0.78 + ((i * 7) % 19) as f32 * 0.01)
            .collect();
        let beta24: Vec<f32> = (0..b24 * v_heads)
            .map(|i| 0.06 + ((i * 5) % 13) as f32 * 0.01)
            .collect();
        let mut st_seq = init_f32.clone();
        let mut out_seq = vec![0.0f32; b24 * out_stride];
        for t in 0..b24 {
            let q_t = &qkv24[t * qkv_stride..t * qkv_stride + k_off];
            let k_t = &qkv24[t * qkv_stride + k_off..t * qkv_stride + v_off];
            let v_t = &qkv24[t * qkv_stride + v_off..t * qkv_stride + qkv_stride];
            gdn_recurrent_step_f32_layout_zen5(
                &mut st_seq, q_t, k_t, v_t,
                &alpha24[t * v_heads..(t + 1) * v_heads],
                &beta24[t * v_heads..(t + 1) * v_heads],
                &gate24[t * out_stride..(t + 1) * out_stride],
                Some(&nw), 1e-6, true, false,
                &mut out_seq[t * out_stride..(t + 1) * out_stride], &pool,
            );
        }
        let mut st_wy = init_f32.clone();
        let mut out_wy = vec![0.0f32; b24 * out_stride];
        gdn_recurrent_step_batch_f32_layout_zen5(
            &mut st_wy, &qkv24, qkv_stride, &gate24, out_stride, 0,
            &alpha24, &beta24, b24, v_heads, q_heads, Some(&nw), 1e-6, true, false,
            &mut out_wy, None, &pool,
        );
        let wy_o_err = out_wy.iter().zip(&out_seq).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let wy_s_err = st_wy.iter().zip(&st_seq).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(wy_o_err < 1e-4, "single-pass WY out err={wy_o_err}");
        assert!(wy_s_err < 1e-4, "single-pass WY state err={wy_s_err}");
    }

    #[test]
    fn test_gdn_restore_and_replay_bit_exact_and_base_capture() {
        let pool = Zen5SpinPool::new(4, false);
        let (v_heads, q_heads, dim, batch) = (8usize, 4usize, 128usize, 5usize);
        let head_elems = dim * dim;
        let k_off = q_heads * dim;
        let v_off = 2 * q_heads * dim;
        let qkv_stride = v_off + v_heads * dim;
        let out_stride = v_heads * dim;

        let init_f32: Vec<f32> = (0..v_heads * head_elems)
            .map(|i| (((i * 31 + 7) % 101) as f32 - 50.0) * 0.002)
            .collect();
        let init_bf16: Vec<u16> = init_f32.iter().copied().map(f32_to_bf16).collect();
        let qkv: Vec<f32> = (0..batch * qkv_stride)
            .map(|i| (((i * 17 + 3) % 89) as f32 - 44.0) * 0.01)
            .collect();
        let gate: Vec<f32> = (0..batch * out_stride)
            .map(|i| (((i * 11 + 5) % 67) as f32 - 33.0) * 0.02)
            .collect();
        let alpha: Vec<f32> = (0..batch * v_heads)
            .map(|i| 0.8 + ((i * 3) % 17) as f32 * 0.01)
            .collect();
        let beta: Vec<f32> = (0..batch * v_heads)
            .map(|i| 0.05 + ((i * 5) % 11) as f32 * 0.01)
            .collect();
        let nw = vec![0.1f32; dim];

        let mut k_only = vec![0.0f32; batch * q_heads * dim];
        let mut v_only = vec![0.0f32; batch * v_heads * dim];
        for t in 0..batch {
            k_only[t * q_heads * dim..(t + 1) * q_heads * dim]
                .copy_from_slice(&qkv[t * qkv_stride + k_off..t * qkv_stride + v_off]);
            v_only[t * v_heads * dim..(t + 1) * v_heads * dim]
                .copy_from_slice(&qkv[t * qkv_stride + v_off..t * qkv_stride + qkv_stride]);
        }

        // BF16 base capture + output parity + bit-exact replay
        let mut st_ref_b = init_bf16.clone();
        let mut out_ref_b = vec![0.0f32; batch * out_stride];
        gdn_recurrent_step_batch_layout_zen5(
            &mut st_ref_b, &qkv, qkv_stride, &gate, out_stride, 0, &alpha, &beta,
            batch, v_heads, q_heads, Some(&nw), 1e-6, true, false, &mut out_ref_b, None, &pool,
        );
        let mut st_cap_b = init_bf16.clone();
        let mut base_b = vec![0u16; init_bf16.len()];
        let mut out_cap_b = vec![0.0f32; batch * out_stride];
        gdn_recurrent_step_batch_layout_with_base_zen5(
            &mut st_cap_b, &qkv, qkv_stride, &gate, out_stride, 0, &alpha, &beta,
            batch, v_heads, q_heads, Some(&nw), 1e-6, true, false, &mut out_cap_b, None,
            Some(&mut base_b), &pool,
        );
        assert_eq!(base_b, init_bf16);
        assert_eq!(st_cap_b, st_ref_b);
        for (a, b) in out_cap_b.iter().zip(&out_ref_b) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        for &n in &[1usize, 3, 5] {
            let mut st_n = init_bf16.clone();
            let mut out_n = vec![0.0f32; n * out_stride];
            gdn_recurrent_step_batch_layout_zen5(
                &mut st_n, &qkv[..n * qkv_stride], qkv_stride, &gate[..n * out_stride], out_stride, 0,
                &alpha[..n * v_heads], &beta[..n * v_heads], n, v_heads, q_heads, Some(&nw), 1e-6, true, false,
                &mut out_n, None, &pool,
            );
            let mut st_rep = vec![0u16; init_bf16.len()];
            let mut conv_dst = vec![0.0f32; 16];
            let conv_src: Vec<f32> = (0..16).map(|i| i as f32 * 0.25).collect();
            let desc = [GdnReplayLayerBf16 {
                state_ptr: st_rep.as_mut_ptr(),
                state_len: st_rep.len(),
                base_ptr: base_b.as_ptr(),
                base_len: base_b.len(),
                conv_ptr: conv_dst.as_mut_ptr(),
                conv_src_ptr: conv_src.as_ptr(),
                conv_len: conv_dst.len(),
                k_ptr: k_only.as_ptr(),
                v_ptr: v_only.as_ptr(),
                alpha_ptr: alpha.as_ptr(),
                beta_ptr: beta.as_ptr(),
                replay_n: n,
                v_heads,
                q_heads,
                v_head_modulo: false,
            }];
            unsafe { gdn_restore_and_replay_layers_bf16_zen5(&desc, &pool) };
            assert_eq!(conv_dst, conv_src);
            assert_eq!(st_rep, st_n, "BF16 replay must be bit-identical at n={n}");
        }

        // FP32 base capture + output parity + bit-exact replay
        let mut st_ref_f = init_f32.clone();
        let mut out_ref_f = vec![0.0f32; batch * out_stride];
        gdn_recurrent_step_batch_f32_layout_zen5(
            &mut st_ref_f, &qkv, qkv_stride, &gate, out_stride, 0, &alpha, &beta,
            batch, v_heads, q_heads, Some(&nw), 1e-6, true, false, &mut out_ref_f, None, &pool,
        );
        let mut st_cap_f = init_f32.clone();
        let mut base_f = vec![0.0f32; init_f32.len()];
        let mut out_cap_f = vec![0.0f32; batch * out_stride];
        gdn_recurrent_step_batch_f32_layout_with_base_zen5(
            &mut st_cap_f, &qkv, qkv_stride, &gate, out_stride, 0, &alpha, &beta,
            batch, v_heads, q_heads, Some(&nw), 1e-6, true, false, &mut out_cap_f, None,
            Some(&mut base_f), &pool,
        );
        assert_eq!(base_f, init_f32);
        assert_eq!(st_cap_f, st_ref_f);
        for (a, b) in out_cap_f.iter().zip(&out_ref_f) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for &n in &[1usize, 3, 5] {
            let mut st_n = init_f32.clone();
            let mut out_n = vec![0.0f32; n * out_stride];
            gdn_recurrent_step_batch_f32_layout_zen5(
                &mut st_n, &qkv[..n * qkv_stride], qkv_stride, &gate[..n * out_stride], out_stride, 0,
                &alpha[..n * v_heads], &beta[..n * v_heads], n, v_heads, q_heads, Some(&nw), 1e-6, true, false,
                &mut out_n, None, &pool,
            );
            let mut st_rep = vec![0.0f32; init_f32.len()];
            let mut conv_dst = vec![0.0f32; 16];
            let conv_src: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
            let desc = [GdnReplayLayerF32 {
                state_ptr: st_rep.as_mut_ptr(),
                state_len: st_rep.len(),
                base_ptr: base_f.as_ptr(),
                base_len: base_f.len(),
                conv_ptr: conv_dst.as_mut_ptr(),
                conv_src_ptr: conv_src.as_ptr(),
                conv_len: conv_dst.len(),
                k_ptr: k_only.as_ptr(),
                v_ptr: v_only.as_ptr(),
                alpha_ptr: alpha.as_ptr(),
                beta_ptr: beta.as_ptr(),
                replay_n: n,
                v_heads,
                q_heads,
                v_head_modulo: false,
            }];
            unsafe { gdn_restore_and_replay_layers_f32_zen5(&desc, &pool) };
            assert_eq!(conv_dst, conv_src);
            for (i, (a, b)) in st_rep.iter().zip(&st_n).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "FP32 replay must be bit-identical at n={n} i={i}");
            }
        }
    }

    #[test]
    fn test_gdn_alt_slot0_bit_exact_bf16_and_f32() {
        let pool = Zen5SpinPool::new(4, false);
        let v_heads = 4usize;
        let q_heads = 2usize;
        let dim = 128usize;
        let qkv_stride = (2 * q_heads + v_heads) * dim;
        let gate_stride = v_heads * dim;
        let batch = 4usize; // [t0, t1_main, t2_main, t1_alt]
        let alt_idx = 3usize;

        let qkv: Vec<f32> = (0..batch * qkv_stride)
            .map(|i| (((i * 31 + 11) % 97) as f32 - 48.0) * 0.015)
            .collect();
        let gate: Vec<f32> = (0..batch * gate_stride)
            .map(|i| (((i * 17 + 5) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let alpha: Vec<f32> = (0..batch * v_heads)
            .map(|i| 0.72 + ((i * 7) % 15) as f32 * 0.015)
            .collect();
        let beta: Vec<f32> = (0..batch * v_heads)
            .map(|i| 0.12 + ((i * 5) % 11) as f32 * 0.025)
            .collect();
        let norm_w: Vec<f32> = (0..dim).map(|i| 0.9 + (i % 7) as f32 * 0.03).collect();

        let make_alt_seq = |stride: usize, src: &[f32]| -> Vec<f32> {
            let mut v = Vec::with_capacity(2 * stride);
            v.extend_from_slice(&src[0..stride]);
            v.extend_from_slice(&src[alt_idx * stride..(alt_idx + 1) * stride]);
            v
        };
        let qkv_alt = make_alt_seq(qkv_stride, &qkv);
        let gate_alt = make_alt_seq(gate_stride, &gate);
        let alpha_alt = make_alt_seq(v_heads, &alpha);
        let beta_alt = make_alt_seq(v_heads, &beta);

        // BF16
        let init_b: Vec<u16> = (0..v_heads * dim * dim)
            .map(|i| f32_to_bf16((((i * 13 + 3) % 71) as f32 - 35.0) * 0.01))
            .collect();
        let mut st_tree = init_b.clone();
        let mut out_tree = vec![0.0f32; batch * gate_stride];
        gdn_recurrent_step_batch_layout_with_base_and_alt_zen5(
            &mut st_tree, &qkv, qkv_stride, &gate, gate_stride, 0, &alpha, &beta,
            batch, v_heads, q_heads, Some(&norm_w), 1e-6, true, false, &mut out_tree,
            None, None, Some(alt_idx), &pool,
        );
        let mut st_main = init_b.clone();
        let mut out_main = vec![0.0f32; 3 * gate_stride];
        gdn_recurrent_step_batch_layout_with_base_zen5(
            &mut st_main, &qkv[..3 * qkv_stride], qkv_stride, &gate[..3 * gate_stride], gate_stride, 0,
            &alpha[..3 * v_heads], &beta[..3 * v_heads], 3, v_heads, q_heads,
            Some(&norm_w), 1e-6, true, false, &mut out_main, None, None, &pool,
        );
        let mut st_alt = init_b;
        let mut out_alt = vec![0.0f32; 2 * gate_stride];
        gdn_recurrent_step_batch_layout_with_base_zen5(
            &mut st_alt, &qkv_alt, qkv_stride, &gate_alt, gate_stride, 0,
            &alpha_alt, &beta_alt, 2, v_heads, q_heads,
            Some(&norm_w), 1e-6, true, false, &mut out_alt, None, None, &pool,
        );
        assert_eq!(st_tree, st_main, "BF16 main state polluted by alt branch");
        for i in 0..3 * gate_stride {
            assert_eq!(out_tree[i].to_bits(), out_main[i].to_bits(), "BF16 main out mismatch at {i}");
        }
        for i in 0..gate_stride {
            assert_eq!(
                out_tree[alt_idx * gate_stride + i].to_bits(),
                out_alt[gate_stride + i].to_bits(),
                "BF16 alt out mismatch at {i}"
            );
        }

        // FP32
        let init_f: Vec<f32> = (0..v_heads * dim * dim)
            .map(|i| (((i * 13 + 3) % 71) as f32 - 35.0) * 0.01)
            .collect();
        let mut st_tree_f = init_f.clone();
        let mut out_tree_f = vec![0.0f32; batch * gate_stride];
        gdn_recurrent_step_batch_f32_layout_with_base_and_alt_zen5(
            &mut st_tree_f, &qkv, qkv_stride, &gate, gate_stride, 0, &alpha, &beta,
            batch, v_heads, q_heads, Some(&norm_w), 1e-6, true, false, &mut out_tree_f,
            None, None, Some(alt_idx), &pool,
        );
        let mut st_main_f = init_f.clone();
        let mut out_main_f = vec![0.0f32; 3 * gate_stride];
        gdn_recurrent_step_batch_f32_layout_with_base_zen5(
            &mut st_main_f, &qkv[..3 * qkv_stride], qkv_stride, &gate[..3 * gate_stride], gate_stride, 0,
            &alpha[..3 * v_heads], &beta[..3 * v_heads], 3, v_heads, q_heads,
            Some(&norm_w), 1e-6, true, false, &mut out_main_f, None, None, &pool,
        );
        let mut st_alt_f = init_f;
        let mut out_alt_f = vec![0.0f32; 2 * gate_stride];
        gdn_recurrent_step_batch_f32_layout_with_base_zen5(
            &mut st_alt_f, &qkv_alt, qkv_stride, &gate_alt, gate_stride, 0,
            &alpha_alt, &beta_alt, 2, v_heads, q_heads,
            Some(&norm_w), 1e-6, true, false, &mut out_alt_f, None, None, &pool,
        );
        for (i, (a, b)) in st_tree_f.iter().zip(&st_main_f).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "FP32 main state polluted at {i}");
        }
        for i in 0..3 * gate_stride {
            assert_eq!(out_tree_f[i].to_bits(), out_main_f[i].to_bits(), "FP32 main out mismatch at {i}");
        }
        for i in 0..gate_stride {
            assert_eq!(
                out_tree_f[alt_idx * gate_stride + i].to_bits(),
                out_alt_f[gate_stride + i].to_bits(),
                "FP32 alt out mismatch at {i}"
            );
        }
    }

    #[test]
    fn test_gdn_advance_state_only_avx512_parity_and_wy_guard() {
        let pool = Zen5SpinPool::new(4, false);
        let v_heads = 4usize;
        let q_heads = 2usize;
        let dim = 128usize;
        let batch = 5usize;
        let k_stride = q_heads * dim;
        let v_stride = v_heads * dim;
        let init_f: Vec<f32> = (0..v_heads * dim * dim)
            .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.002)
            .collect();
        let k_b: Vec<f32> = (0..batch * k_stride)
            .map(|i| (((i * 11 + 5) % 83) as f32 - 41.0) * 0.01)
            .collect();
        let v_b: Vec<f32> = (0..batch * v_stride)
            .map(|i| (((i * 13 + 7) % 79) as f32 - 39.0) * 0.01)
            .collect();
        let alpha: Vec<f32> = (0..batch * v_heads)
            .map(|i| 0.85 + (i % 5) as f32 * 0.02)
            .collect();
        let beta: Vec<f32> = (0..batch * v_heads)
            .map(|i| 0.1 + (i % 4) as f32 * 0.05)
            .collect();

        // Reference scalar
        let mut st_ref = init_f.clone();
        for vh in 0..v_heads {
            let qkh = vh / 2;
            let sm = &mut st_ref[vh * dim * dim..(vh + 1) * dim * dim];
            for t in 0..batch {
                let kh = &k_b[t * k_stride + qkh * dim..t * k_stride + (qkh + 1) * dim];
                let vh_sl = &v_b[t * v_stride + vh * dim..t * v_stride + (vh + 1) * dim];
                let a = alpha[t * v_heads + vh];
                let b = beta[t * v_heads + vh];
                for i in 0..dim {
                    let row = &mut sm[i * dim..(i + 1) * dim];
                    let mut sk = 0.0f32;
                    for j in 0..dim {
                        row[j] *= a;
                        sk = row[j].mul_add(kh[j], sk);
                    }
                    let d = b * (vh_sl[i] - sk);
                    for j in 0..dim {
                        row[j] = d.mul_add(kh[j], row[j]);
                    }
                }
            }
        }
        let mut st_fast = init_f;
        gdn_advance_state_only_f32_layout_zen5(
            &mut st_fast, &k_b, &v_b, &alpha, &beta, batch, v_heads, q_heads, false, &pool,
        );
        let max_diff = st_ref
            .iter()
            .zip(&st_fast)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "gdn_advance_state_only AVX-512 mismatch: {max_diff}");

        // Ill-conditioned beta*||k||^2 chunkwise WY must fall back cleanly to sequential recurrence without NaN/Inf.
        // Use chk_batch = 3 and k = 1.0 (||k||^2 = 128, beta*||k||^2 = 12800 > 1e4) so the chunk triggers the WY
        // guard while remaining strictly within finite f32 range for exact sequential recurrence (and RMSNorm).
        let qkv_stride = (2 * q_heads + v_heads) * dim;
        let chk_batch = 3usize;
        let qkv = vec![1.0f32; chk_batch * qkv_stride];
        let gate = vec![0.1f32; chk_batch * v_stride];
        let alpha_bad = vec![0.9f32; chk_batch * v_heads];
        let beta_bad = vec![100.0f32; chk_batch * v_heads];
        let mut st_wy = vec![0u16; v_heads * dim * dim];
        let mut out_wy = vec![0.0f32; chk_batch * v_stride];
        gdn_chunkwise_prefill_layout_zen5(
            &mut st_wy, &qkv, qkv_stride, &gate, v_stride, 0, &alpha_bad, &beta_bad,
            chk_batch, v_heads, q_heads, None, 1e-6, true, false, &mut out_wy, &pool,
        );
        assert!(
            out_wy.iter().all(|x| x.is_finite()),
            "WY ill-conditioned chunk produced non-finite output"
        );
        // Also verify against sequential FP32 single-step reference on the same chunk.
        let mut st_seq_f32 = vec![0.0f32; v_heads * dim * dim];
        let mut out_seq = vec![0.0f32; chk_batch * v_stride];
        let k_off = q_heads * dim;
        let v_off = 2 * q_heads * dim;
        for t in 0..chk_batch {
            let row = &qkv[t * qkv_stride..(t + 1) * qkv_stride];
            gdn_recurrent_step_f32_layout_zen5(
                &mut st_seq_f32,
                &row[..k_off],
                &row[k_off..v_off],
                &row[v_off..v_off + v_stride],
                &alpha_bad[t * v_heads..(t + 1) * v_heads],
                &beta_bad[t * v_heads..(t + 1) * v_heads],
                &gate[t * v_stride..(t + 1) * v_stride],
                None,
                1e-6,
                true,
                false,
                &mut out_seq[t * v_stride..(t + 1) * v_stride],
                &pool,
            );
        }
        let max_wy_diff = out_wy
            .iter()
            .zip(&out_seq)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(
            max_wy_diff < 1e-4,
            "WY ill-conditioned fallback diverged from sequential: rel_diff={max_wy_diff}"
        );
    }
}
