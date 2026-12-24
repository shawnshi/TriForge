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
}
