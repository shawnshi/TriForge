//! AVX-512F + FMA vectorized vector/norm/activation/reduction kernels for Zen 5.
//! Eliminates scalar `f32::exp()` loops in mHC (`663K exp/tok`), MoE SwiGLU, RMSNorm(+1),
//! and reads `block_inject` inputs once across all 4 hyper-connection streams.

#[inline(always)]
fn has_avx512_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
#[inline]
pub(crate) unsafe fn fast_exp_avx512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;

    let x_clamped = _mm512_min_ps(
        _mm512_max_ps(x, _mm512_set1_ps(-87.33654_f32)),
        _mm512_set1_ps(88.37626_f32),
    );
    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    let fx = _mm512_roundscale_ps(_mm512_mul_ps(x_clamped, log2e), 0x08); // round-to-nearest-even

    let ln2_hi = _mm512_set1_ps(0.693145751953125_f32);
    let ln2_lo = _mm512_set1_ps(1.428606765330187e-6_f32);
    let r = _mm512_fnmadd_ps(fx, ln2_lo, _mm512_fnmadd_ps(fx, ln2_hi, x_clamped));

    let one = _mm512_set1_ps(1.0_f32);
    let mut y = _mm512_set1_ps(1.0_f32 / 720.0_f32);
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.0_f32 / 120.0_f32));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.0_f32 / 24.0_f32));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.0_f32 / 6.0_f32));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(0.5_f32));
    y = _mm512_fmadd_ps(y, r, one);
    y = _mm512_fmadd_ps(y, r, one);

    let k_i32 = _mm512_cvtps_epi32(fx);
    let exp_bits = _mm512_slli_epi32(_mm512_add_epi32(k_i32, _mm512_set1_epi32(127)), 23);
    _mm512_mul_ps(y, _mm512_castsi512_ps(exp_bits))
}

#[inline]
pub fn rmsnorm_1p_zen5(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(n, out.len());
    debug_assert!(weight.len() >= n);
    if n == 0 {
        return;
    }

    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            rmsnorm_1p_avx512(x, weight, eps, out);
            return;
        }
    }
    rmsnorm_1p_scalar(x, weight, eps, out);
}

#[inline]
pub fn grouped_rmsnorm_1p_zen5(
    x: &[f32],
    weight: &[f32],
    group_size: usize,
    eps: f32,
    out: &mut [f32],
) {
    let gs = group_size.max(1);
    debug_assert_eq!(x.len(), out.len());
    debug_assert!(weight.len() >= x.len());
    for (g_idx, (x_g, out_g)) in x.chunks_exact(gs).zip(out.chunks_exact_mut(gs)).enumerate() {
        rmsnorm_1p_zen5(x_g, &weight[g_idx * gs..(g_idx + 1) * gs], eps, out_g);
    }
}

#[inline]
pub fn dot4_rows_bf16_zen5(x: &[f32], mat_4rows_bf16: &[u16], cols: usize) -> [f32; 4] {
    debug_assert!(x.len() >= cols && mat_4rows_bf16.len() >= 4 * cols);
    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            return dot4_rows_bf16_avx512(x, mat_4rows_bf16, cols);
        }
    }
    let mut res = [0.0f32; 4];
    for s in 0..4 {
        let row = &mat_4rows_bf16[s * cols..(s + 1) * cols];
        let mut dot = 0.0f32;
        for d in 0..cols {
            dot = x[d].mul_add(f32::from_bits((row[d] as u32) << 16), dot);
        }
        res[s] = dot;
    }
    res
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn dot4_rows_bf16_avx512(x: &[f32], mat_4rows_bf16: &[u16], cols: usize) -> [f32; 4] {
    use std::arch::x86_64::*;

    let xp = x.as_ptr();
    let r0 = mat_4rows_bf16.as_ptr();
    let r1 = r0.add(cols);
    let r2 = r1.add(cols);
    let r3 = r2.add(cols);

    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();

    let mut i = 0usize;
    while i + 16 <= cols {
        let xv = _mm512_loadu_ps(xp.add(i));
        let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(r0.add(i) as *const __m256i)),
            16,
        ));
        let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(r1.add(i) as *const __m256i)),
            16,
        ));
        let w2 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(r2.add(i) as *const __m256i)),
            16,
        ));
        let w3 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(r3.add(i) as *const __m256i)),
            16,
        ));
        a0 = _mm512_fmadd_ps(xv, w0, a0);
        a1 = _mm512_fmadd_ps(xv, w1, a1);
        a2 = _mm512_fmadd_ps(xv, w2, a2);
        a3 = _mm512_fmadd_ps(xv, w3, a3);
        i += 16;
    }

    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), hsum4_avx512(a0, a1, a2, a3));
    while i < cols {
        let xv = *xp.add(i);
        out[0] = xv.mul_add(f32::from_bits((*r0.add(i) as u32) << 16), out[0]);
        out[1] = xv.mul_add(f32::from_bits((*r1.add(i) as u32) << 16), out[1]);
        out[2] = xv.mul_add(f32::from_bits((*r2.add(i) as u32) << 16), out[2]);
        out[3] = xv.mul_add(f32::from_bits((*r3.add(i) as u32) << 16), out[3]);
        i += 1;
    }
    out
}

#[inline]
pub fn dot4_rows_f32_zen5(x: &[f32], mat_4rows: &[f32], cols: usize) -> [f32; 4] {
    debug_assert!(x.len() >= cols && mat_4rows.len() >= 4 * cols);
    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            return dot4_rows_f32_avx512(x, mat_4rows, cols);
        }
    }
    let mut res = [0.0f32; 4];
    for s in 0..4 {
        let row = &mat_4rows[s * cols..(s + 1) * cols];
        let mut dot = 0.0f32;
        for d in 0..cols {
            dot = x[d].mul_add(row[d], dot);
        }
        res[s] = dot;
    }
    res
}

#[inline]
pub fn hc_collapse_gated_mean_zen5(
    hc_normed: &[f32],
    mix_weights: &[f32],
    h_dim: usize,
    out: &mut [f32],
) {
    debug_assert!(hc_normed.len() >= 4 * h_dim);
    debug_assert!(mix_weights.len() >= 4 * h_dim);
    debug_assert!(out.len() >= h_dim);
    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            hc_collapse_gated_mean_avx512(hc_normed, mix_weights, h_dim, out);
            return;
        }
    }
    for d in 0..h_dim {
        let w0 = 1.0f32 / (1.0f32 + (-mix_weights[d]).exp());
        let w1 = 1.0f32 / (1.0f32 + (-mix_weights[h_dim + d]).exp());
        let w2 = 1.0f32 / (1.0f32 + (-mix_weights[2 * h_dim + d]).exp());
        let w3 = 1.0f32 / (1.0f32 + (-mix_weights[3 * h_dim + d]).exp());
        out[d] = 0.25f32
            * (w0 * hc_normed[d]
                + w1 * hc_normed[h_dim + d]
                + w2 * hc_normed[2 * h_dim + d]
                + w3 * hc_normed[3 * h_dim + d]);
    }
}

#[inline]
pub fn silu_scale_inplace_zen5(v: &mut [f32], scale: f32) {
    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            silu_scale_inplace_avx512(v, scale);
            return;
        }
    }
    for x in v.iter_mut() {
        let s = *x * scale;
        *x = s / (1.0f32 + (-s).exp());
    }
}

/// Vectorized `out[i] *= sigmoid(gate[i])` using AVX-512 `fast_exp_avx512` + 1 NR step.
#[inline]
pub fn sigmoid_gate_mul_inplace_zen5(out: &mut [f32], gate: &[f32]) {
    let n = out.len().min(gate.len());
    if n == 0 {
        return;
    }
    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            sigmoid_gate_mul_inplace_avx512(&mut out[..n], &gate[..n]);
            return;
        }
    }
    for i in 0..n {
        out[i] *= 1.0f32 / (1.0f32 + (-gate[i]).exp());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn sigmoid_gate_mul_inplace_avx512(out: &mut [f32], gate: &[f32]) {
    use std::arch::x86_64::*;

    let n = out.len();
    let op = out.as_mut_ptr();
    let gp = gate.as_ptr();
    let one = _mm512_set1_ps(1.0f32);
    let two = _mm512_set1_ps(2.0f32);
    let neg_zero = _mm512_set1_ps(-0.0f32);
    let mut i = 0usize;
    while i + 16 <= n {
        let g = _mm512_loadu_ps(gp.add(i));
        let o = _mm512_loadu_ps(op.add(i));
        let d = _mm512_add_ps(one, fast_exp_avx512(_mm512_xor_ps(g, neg_zero)));
        let rc = _mm512_rcp14_ps(d);
        let sig = _mm512_mul_ps(rc, _mm512_fnmadd_ps(d, rc, two));
        _mm512_storeu_ps(op.add(i), _mm512_mul_ps(o, sig));
        i += 16;
    }
    while i < n {
        *op.add(i) *= 1.0f32 / (1.0f32 + (-*gp.add(i)).exp());
        i += 1;
    }
}

/// Vectorized in-place softmax over `scores` using AVX-512 `fast_exp_avx512`.
#[inline]
pub fn fast_softmax_inplace_zen5(scores: &mut [f32]) {
    if scores.is_empty() {
        return;
    }
    if has_avx512_fma() && scores.len() >= 16 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            fast_softmax_inplace_avx512(scores);
            return;
        }
    }
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exp_sum = 0.0f32;
    for s in scores.iter_mut() {
        let e = (*s - max_s).exp();
        *s = e;
        exp_sum += e;
    }
    let inv = 1.0f32 / exp_sum.max(1e-12);
    for s in scores.iter_mut() {
        *s *= inv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn fast_softmax_inplace_avx512(scores: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = scores.len();
    let sp = scores.as_mut_ptr();
    let mut max_v = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(sp.add(i));
        max_v = _mm512_max_ps(max_v, v);
        i += 16;
    }
    let mut max_s = _mm512_reduce_max_ps(max_v);
    while i < n {
        let v = *sp.add(i);
        if v > max_s {
            max_s = v;
        }
        i += 1;
    }

    let max_b = _mm512_set1_ps(max_s);
    let mut sum_v = _mm512_setzero_ps();
    i = 0;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(sp.add(i));
        let e = fast_exp_avx512(_mm512_sub_ps(v, max_b));
        _mm512_storeu_ps(sp.add(i), e);
        sum_v = _mm512_add_ps(sum_v, e);
        i += 16;
    }
    let mut exp_sum = _mm512_reduce_add_ps(sum_v);
    while i < n {
        let e = (*sp.add(i) - max_s).exp();
        *sp.add(i) = e;
        exp_sum += e;
        i += 1;
    }

    let inv = 1.0f32 / exp_sum.max(1e-12);
    let inv_v = _mm512_set1_ps(inv);
    i = 0;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(sp.add(i));
        _mm512_storeu_ps(sp.add(i), _mm512_mul_ps(v, inv_v));
        i += 16;
    }
    while i < n {
        *sp.add(i) *= inv;
        i += 1;
    }
}

/// Vectorized in-place `exp(score - max)` returning `(max_score, exp_sum)` for Split-K online softmax.
#[inline]
pub fn fast_softmax_exp_stats_inplace_zen5(scores: &mut [f32]) -> (f32, f32) {
    if scores.is_empty() {
        return (f32::NEG_INFINITY, 0.0);
    }
    if has_avx512_fma() && scores.len() >= 16 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            return fast_softmax_exp_stats_inplace_avx512(scores);
        }
    }
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exp_sum = 0.0f32;
    for s in scores.iter_mut() {
        let e = (*s - max_s).exp();
        *s = e;
        exp_sum += e;
    }
    (max_s, exp_sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn fast_softmax_exp_stats_inplace_avx512(scores: &mut [f32]) -> (f32, f32) {
    use std::arch::x86_64::*;

    let n = scores.len();
    let sp = scores.as_mut_ptr();
    let mut max_v = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(sp.add(i));
        max_v = _mm512_max_ps(max_v, v);
        i += 16;
    }
    let mut max_s = _mm512_reduce_max_ps(max_v);
    while i < n {
        let v = *sp.add(i);
        if v > max_s {
            max_s = v;
        }
        i += 1;
    }

    let max_b = _mm512_set1_ps(max_s);
    let mut sum_v = _mm512_setzero_ps();
    i = 0;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(sp.add(i));
        let e = fast_exp_avx512(_mm512_sub_ps(v, max_b));
        _mm512_storeu_ps(sp.add(i), e);
        sum_v = _mm512_add_ps(sum_v, e);
        i += 16;
    }
    let mut exp_sum = _mm512_reduce_add_ps(sum_v);
    while i < n {
        let e = (*sp.add(i) - max_s).exp();
        *sp.add(i) = e;
        exp_sum += e;
        i += 1;
    }
    (max_s, exp_sum)
}

/// Fast partial RoPE with precomputed `RopeTable64` for `rotary_dim == 64 && theta == 10_000_000.0`
/// up to `MAX_ROPE_POS = 16384`.
#[inline]
pub fn apply_partial_rope_fast(vec: &mut [f32], pos: usize, rotary_dim: usize, theta: f64) {
    const MAX_ROPE_POS: usize = 16384;
    const ROPE_HALF_64: usize = 32;
    struct RopeTable64 {
        inv_freq: [f64; ROPE_HALF_64],
        cos: Vec<f32>,
        sin: Vec<f32>,
    }
    static ROPE_TABLE_10M: std::sync::OnceLock<RopeTable64> = std::sync::OnceLock::new();
    let half = rotary_dim / 2;
    if rotary_dim == 64 && theta == 10_000_000.0 && vec.len() >= 64 {
        let tbl = ROPE_TABLE_10M.get_or_init(|| {
            let mut inv_freq = [0.0f64; ROPE_HALF_64];
            for i in 0..ROPE_HALF_64 {
                inv_freq[i] = 1.0 / 10_000_000.0f64.powf((2 * i) as f64 / 64.0);
            }
            let mut cos = vec![0.0f32; MAX_ROPE_POS * ROPE_HALF_64];
            let mut sin = vec![0.0f32; MAX_ROPE_POS * ROPE_HALF_64];
            for p in 0..MAX_ROPE_POS {
                let row = p * ROPE_HALF_64;
                for i in 0..ROPE_HALF_64 {
                    let a = (p as f64) * inv_freq[i];
                    cos[row + i] = a.cos() as f32;
                    sin[row + i] = a.sin() as f32;
                }
            }
            RopeTable64 { inv_freq, cos, sin }
        });
        let (cos_slice, sin_slice): (&[f32; ROPE_HALF_64], &[f32; ROPE_HALF_64]);
        let mut cos_dyn = [0.0f32; ROPE_HALF_64];
        let mut sin_dyn = [0.0f32; ROPE_HALF_64];
        if pos < MAX_ROPE_POS {
            let row = pos * ROPE_HALF_64;
            cos_slice = tbl.cos[row..row + ROPE_HALF_64].try_into().unwrap();
            sin_slice = tbl.sin[row..row + ROPE_HALF_64].try_into().unwrap();
        } else {
            let pos_f = pos as f64;
            for i in 0..ROPE_HALF_64 {
                let (s, c) = (pos_f * tbl.inv_freq[i]).sin_cos();
                sin_dyn[i] = s as f32;
                cos_dyn[i] = c as f32;
            }
            cos_slice = &cos_dyn;
            sin_slice = &sin_dyn;
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx512_fma() {
            unsafe {
                apply_rope64_avx512(vec, cos_slice, sin_slice);
            }
            return;
        }
        for i in 0..ROPE_HALF_64 {
            let cos_a = cos_slice[i];
            let sin_a = sin_slice[i];
            let x0 = vec[i];
            let x1 = vec[i + ROPE_HALF_64];
            vec[i] = x0 * cos_a - x1 * sin_a;
            vec[i + ROPE_HALF_64] = x0 * sin_a + x1 * cos_a;
        }
        return;
    }
    for i in 0..half {
        let freq = 1.0 / theta.powf((2 * i) as f64 / (rotary_dim as f64));
        let angle = (pos as f64) * freq;
        let (sin_a, cos_a) = (angle.sin() as f32, angle.cos() as f32);
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i] = x0 * cos_a - x1 * sin_a;
        vec[i + half] = x0 * sin_a + x1 * cos_a;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
#[inline]
unsafe fn apply_rope64_avx512(vec: &mut [f32], cos: &[f32; 32], sin: &[f32; 32]) {
    use std::arch::x86_64::*;
    let vp = vec.as_mut_ptr();
    let cp = cos.as_ptr();
    let sp = sin.as_ptr();
    let x0a = _mm512_loadu_ps(vp);
    let x1a = _mm512_loadu_ps(vp.add(32));
    let ca = _mm512_loadu_ps(cp);
    let sa = _mm512_loadu_ps(sp);
    _mm512_storeu_ps(vp, _mm512_fmsub_ps(x0a, ca, _mm512_mul_ps(x1a, sa)));
    _mm512_storeu_ps(vp.add(32), _mm512_fmadd_ps(x0a, sa, _mm512_mul_ps(x1a, ca)));

    let x0b = _mm512_loadu_ps(vp.add(16));
    let x1b = _mm512_loadu_ps(vp.add(48));
    let cb = _mm512_loadu_ps(cp.add(16));
    let sb = _mm512_loadu_ps(sp.add(16));
    _mm512_storeu_ps(vp.add(16), _mm512_fmsub_ps(x0b, cb, _mm512_mul_ps(x1b, sb)));
    _mm512_storeu_ps(vp.add(48), _mm512_fmadd_ps(x0b, sb, _mm512_mul_ps(x1b, cb)));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
#[inline]
pub(crate) unsafe fn hsum4_avx512(
    a0: std::arch::x86_64::__m512,
    a1: std::arch::x86_64::__m512,
    a2: std::arch::x86_64::__m512,
    a3: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;

    let v0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1));
    let v1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1));
    let v2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1));
    let v3 = _mm256_add_ps(_mm512_castps512_ps256(a3), _mm512_extractf32x8_ps(a3, 1));

    let x0 = _mm_add_ps(_mm256_castps256_ps128(v0), _mm256_extractf128_ps(v0, 1));
    let x1 = _mm_add_ps(_mm256_castps256_ps128(v1), _mm256_extractf128_ps(v1, 1));
    let x2 = _mm_add_ps(_mm256_castps256_ps128(v2), _mm256_extractf128_ps(v2, 1));
    let x3 = _mm_add_ps(_mm256_castps256_ps128(v3), _mm256_extractf128_ps(v3, 1));

    let t0 = _mm_unpacklo_ps(x0, x1);
    let t1 = _mm_unpackhi_ps(x0, x1);
    let t2 = _mm_unpacklo_ps(x2, x3);
    let t3 = _mm_unpackhi_ps(x2, x3);

    let c0 = _mm_movelh_ps(t0, t2);
    let c1 = _mm_movehl_ps(t2, t0);
    let c2 = _mm_movelh_ps(t1, t3);
    let c3 = _mm_movehl_ps(t3, t1);

    _mm_add_ps(_mm_add_ps(c0, c1), _mm_add_ps(c2, c3))
}

#[inline]
pub fn causal_conv1d_silu_soa_zen5(
    x: &mut [f32],
    conv_state_soa: &mut [f32],
    weight_soa: &[f32],
) {
    let channels = x.len();
    if channels == 0 || weight_soa.len() < channels * 4 || conv_state_soa.len() < channels * 3 {
        return;
    }
    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            causal_conv1d_silu_soa_avx512(x, conv_state_soa, weight_soa, channels);
            return;
        }
    }
    causal_conv1d_silu_soa_scalar(x, conv_state_soa, weight_soa, channels);
}

#[inline]
fn causal_conv1d_silu_soa_scalar(
    x: &mut [f32],
    conv_state_soa: &mut [f32],
    weight_soa: &[f32],
    channels: usize,
) {
    let (s0, rest) = conv_state_soa[..channels * 3].split_at_mut(channels);
    let (s1, s2) = rest.split_at_mut(channels);
    let w0 = &weight_soa[..channels];
    let w1 = &weight_soa[channels..2 * channels];
    let w2 = &weight_soa[2 * channels..3 * channels];
    let w3 = &weight_soa[3 * channels..4 * channels];
    for c in 0..channels {
        let cur = x[c];
        let acc = s0[c].mul_add(w0[c], s1[c].mul_add(w1[c], s2[c].mul_add(w2[c], cur * w3[c])));
        s0[c] = s1[c];
        s1[c] = s2[c];
        s2[c] = cur;
        x[c] = acc / (1.0f32 + (-acc).exp());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn causal_conv1d_silu_soa_avx512(
    x: &mut [f32],
    conv_state_soa: &mut [f32],
    weight_soa: &[f32],
    channels: usize,
) {
    use std::arch::x86_64::*;

    let xp = x.as_mut_ptr();
    let s0p = conv_state_soa.as_mut_ptr();
    let s1p = s0p.add(channels);
    let s2p = s1p.add(channels);
    let w0p = weight_soa.as_ptr();
    let w1p = w0p.add(channels);
    let w2p = w1p.add(channels);
    let w3p = w2p.add(channels);
    let one = _mm512_set1_ps(1.0f32);
    let neg_zero = _mm512_set1_ps(-0.0f32);

    let mut c = 0usize;
    while c + 16 <= channels {
        let cur = _mm512_loadu_ps(xp.add(c));
        let h0 = _mm512_loadu_ps(s0p.add(c));
        let h1 = _mm512_loadu_ps(s1p.add(c));
        let h2 = _mm512_loadu_ps(s2p.add(c));
        let acc = _mm512_fmadd_ps(
            h0,
            _mm512_loadu_ps(w0p.add(c)),
            _mm512_fmadd_ps(
                h1,
                _mm512_loadu_ps(w1p.add(c)),
                _mm512_fmadd_ps(
                    h2,
                    _mm512_loadu_ps(w2p.add(c)),
                    _mm512_mul_ps(cur, _mm512_loadu_ps(w3p.add(c))),
                ),
            ),
        );
        _mm512_storeu_ps(s0p.add(c), h1);
        _mm512_storeu_ps(s1p.add(c), h2);
        _mm512_storeu_ps(s2p.add(c), cur);
        let two = _mm512_set1_ps(2.0f32);
        let denom = _mm512_add_ps(one, fast_exp_avx512(_mm512_xor_ps(acc, neg_zero)));
        let r = _mm512_rcp14_ps(denom);
        let inv_d = _mm512_mul_ps(r, _mm512_fnmadd_ps(denom, r, two));
        _mm512_storeu_ps(xp.add(c), _mm512_mul_ps(acc, inv_d));
        c += 16;
    }
    while c < channels {
        let cur = *xp.add(c);
        let h0 = *s0p.add(c);
        let h1 = *s1p.add(c);
        let h2 = *s2p.add(c);
        let acc = h0.mul_add(
            *w0p.add(c),
            h1.mul_add(*w1p.add(c), h2.mul_add(*w2p.add(c), cur * *w3p.add(c))),
        );
        *s0p.add(c) = h1;
        *s1p.add(c) = h2;
        *s2p.add(c) = cur;
        *xp.add(c) = acc / (1.0f32 + (-acc).exp());
        c += 1;
    }
}

/// Channel-outer, token-inner batched causal Conv1D (k=4, SoA) + SiLU.
/// Keeps `h0..h2` and `w0..w3` register-resident across all `batch` tokens and optionally
/// writes post-token conv state snapshots for `t < snap_count`.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d_silu_soa_batch_zen5(
    qkv_batch: &mut [f32],
    qkv_stride: usize,
    channels: usize,
    batch: usize,
    conv_state_soa: &mut [f32],
    weight_soa: &[f32],
    conv_snaps: Option<&mut [&mut [f32]]>,
    pool: &crate::spinpool::Zen5SpinPool,
) {
    if batch == 0
        || channels == 0
        || qkv_stride < channels
        || qkv_batch.len() < batch * qkv_stride
        || weight_soa.len() < channels * 4
        || conv_state_soa.len() < channels * 3
    {
        return;
    }

    let mut snap_ptrs = [0usize; 32];
    let mut snap_count = 0usize;
    if let Some(snaps) = conv_snaps {
        let max_snaps = snaps.len().min(batch.saturating_sub(1)).min(32);
        for t in 0..max_snaps {
            if snaps[t].len() >= channels * 3 {
                snap_ptrs[t] = snaps[t].as_mut_ptr() as usize;
                snap_count += 1;
            } else {
                break;
            }
        }
    }

    let use_avx512 = has_avx512_fma();
    let qkv_addr = qkv_batch.as_mut_ptr() as usize;
    let st_addr = conv_state_soa.as_mut_ptr() as usize;
    let w_addr = weight_soa.as_ptr() as usize;

    let run_range = |c_start: usize, c_end: usize| {
        if use_avx512 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                causal_conv1d_silu_soa_range_avx512(
                    qkv_addr as *mut f32,
                    qkv_stride,
                    channels,
                    batch,
                    st_addr as *mut f32,
                    w_addr as *const f32,
                    &snap_ptrs,
                    snap_count,
                    c_start,
                    c_end,
                );
                return;
            }
        }
        unsafe {
            causal_conv1d_silu_soa_range_scalar(
                qkv_addr as *mut f32,
                qkv_stride,
                channels,
                batch,
                st_addr as *mut f32,
                w_addr as *const f32,
                &snap_ptrs,
                snap_count,
                c_start,
                c_end,
            );
        }
    };

    if batch >= 2 && pool.num_threads() > 1 {
        pool.parallel_for_dynamic(channels, 256, run_range);
    } else {
        run_range(0, channels);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn causal_conv1d_silu_soa_range_scalar(
    qkv_base: *mut f32,
    qkv_stride: usize,
    channels: usize,
    batch: usize,
    st_base: *mut f32,
    w_base: *const f32,
    snap_ptrs: &[usize; 32],
    snap_count: usize,
    c_start: usize,
    c_end: usize,
) {
    let s0p = st_base;
    let s1p = st_base.add(channels);
    let s2p = st_base.add(2 * channels);
    let w0p = w_base;
    let w1p = w_base.add(channels);
    let w2p = w_base.add(2 * channels);
    let w3p = w_base.add(3 * channels);

    for c in c_start..c_end {
        let mut h0 = *s0p.add(c);
        let mut h1 = *s1p.add(c);
        let mut h2 = *s2p.add(c);
        let w0 = *w0p.add(c);
        let w1 = *w1p.add(c);
        let w2 = *w2p.add(c);
        let w3 = *w3p.add(c);
        for t in 0..batch {
            let xp = qkv_base.add(t * qkv_stride + c);
            let cur = *xp;
            let acc = h0.mul_add(w0, h1.mul_add(w1, h2.mul_add(w2, cur * w3)));
            h0 = h1;
            h1 = h2;
            h2 = cur;
            *xp = acc / (1.0f32 + (-acc).exp());
            if t < snap_count {
                let sp = snap_ptrs[t] as *mut f32;
                *sp.add(c) = h0;
                *sp.add(channels + c) = h1;
                *sp.add(2 * channels + c) = h2;
            }
        }
        *s0p.add(c) = h0;
        *s1p.add(c) = h1;
        *s2p.add(c) = h2;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
#[allow(clippy::too_many_arguments)]
unsafe fn causal_conv1d_silu_soa_range_avx512(
    qkv_base: *mut f32,
    qkv_stride: usize,
    channels: usize,
    batch: usize,
    st_base: *mut f32,
    w_base: *const f32,
    snap_ptrs: &[usize; 32],
    snap_count: usize,
    c_start: usize,
    c_end: usize,
) {
    use std::arch::x86_64::*;

    let s0p = st_base;
    let s1p = st_base.add(channels);
    let s2p = st_base.add(2 * channels);
    let w0p = w_base;
    let w1p = w_base.add(channels);
    let w2p = w_base.add(2 * channels);
    let w3p = w_base.add(3 * channels);
    let one = _mm512_set1_ps(1.0f32);
    let two = _mm512_set1_ps(2.0f32);
    let neg_zero = _mm512_set1_ps(-0.0f32);

    let mut c = c_start;
    while c + 16 <= c_end {
        let mut h0 = _mm512_loadu_ps(s0p.add(c));
        let mut h1 = _mm512_loadu_ps(s1p.add(c));
        let mut h2 = _mm512_loadu_ps(s2p.add(c));
        let w0 = _mm512_loadu_ps(w0p.add(c));
        let w1 = _mm512_loadu_ps(w1p.add(c));
        let w2 = _mm512_loadu_ps(w2p.add(c));
        let w3 = _mm512_loadu_ps(w3p.add(c));
        for t in 0..batch {
            let xp = qkv_base.add(t * qkv_stride + c);
            let cur = _mm512_loadu_ps(xp);
            let acc = _mm512_fmadd_ps(
                h0,
                w0,
                _mm512_fmadd_ps(
                    h1,
                    w1,
                    _mm512_fmadd_ps(h2, w2, _mm512_mul_ps(cur, w3)),
                ),
            );
            h0 = h1;
            h1 = h2;
            h2 = cur;
            let denom = _mm512_add_ps(one, fast_exp_avx512(_mm512_xor_ps(acc, neg_zero)));
            let r = _mm512_rcp14_ps(denom);
            let inv_d = _mm512_mul_ps(r, _mm512_fnmadd_ps(denom, r, two));
            _mm512_storeu_ps(xp, _mm512_mul_ps(acc, inv_d));
            if t < snap_count {
                let sp = snap_ptrs[t] as *mut f32;
                _mm512_storeu_ps(sp.add(c), h0);
                _mm512_storeu_ps(sp.add(channels + c), h1);
                _mm512_storeu_ps(sp.add(2 * channels + c), h2);
            }
        }
        _mm512_storeu_ps(s0p.add(c), h0);
        _mm512_storeu_ps(s1p.add(c), h1);
        _mm512_storeu_ps(s2p.add(c), h2);
        c += 16;
    }
    if c < c_end {
        causal_conv1d_silu_soa_range_scalar(
            qkv_base,
            qkv_stride,
            channels,
            batch,
            st_base,
            w_base,
            snap_ptrs,
            snap_count,
            c,
            c_end,
        );
    }
}

#[inline]
pub fn l2_norm_heads_zen5(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    extra_scale: f32,
    eps: f32,
) {
    if num_heads == 0 || head_dim == 0 || vec.len() < num_heads * head_dim {
        return;
    }
    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            l2_norm_heads_avx512(vec, num_heads, head_dim, extra_scale, eps);
            return;
        }
    }
    l2_norm_heads_scalar(vec, num_heads, head_dim, extra_scale, eps);
}

#[inline]
fn l2_norm_heads_scalar(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    extra_scale: f32,
    eps: f32,
) {
    for h in 0..num_heads {
        let slice = &mut vec[h * head_dim..(h + 1) * head_dim];
        let mut sq = 0.0f32;
        for &v in slice.iter() {
            sq = v.mul_add(v, sq);
        }
        let inv = extra_scale / (sq + eps).sqrt();
        for v in slice.iter_mut() {
            *v *= inv;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn l2_norm_heads_avx512(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    extra_scale: f32,
    eps: f32,
) {
    use std::arch::x86_64::*;

    let base = vec.as_mut_ptr();
    for h in 0..num_heads {
        let hp = base.add(h * head_dim);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= head_dim {
            let v0 = _mm512_loadu_ps(hp.add(i));
            let v1 = _mm512_loadu_ps(hp.add(i + 16));
            acc0 = _mm512_fmadd_ps(v0, v0, acc0);
            acc1 = _mm512_fmadd_ps(v1, v1, acc1);
            i += 32;
        }
        while i + 16 <= head_dim {
            let v0 = _mm512_loadu_ps(hp.add(i));
            acc0 = _mm512_fmadd_ps(v0, v0, acc0);
            i += 16;
        }
        let mut sq = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        while i < head_dim {
            let v = *hp.add(i);
            sq = v.mul_add(v, sq);
            i += 1;
        }
        let inv = extra_scale / (sq + eps).sqrt();
        let inv_v = _mm512_set1_ps(inv);
        let mut j = 0usize;
        while j + 16 <= head_dim {
            _mm512_storeu_ps(hp.add(j), _mm512_mul_ps(_mm512_loadu_ps(hp.add(j)), inv_v));
            j += 16;
        }
        while j < head_dim {
            *hp.add(j) *= inv;
            j += 1;
        }
    }
}

#[inline]
pub fn weighted_accum_f32_zen5(dst: &mut [f32], src: &[f32], weight: f32) {
    let n = dst.len().min(src.len());
    if n == 0 {
        return;
    }
    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            weighted_accum_f32_avx512(dst, src, weight, n);
            return;
        }
    }
    for i in 0..n {
        dst[i] = weight.mul_add(src[i], dst[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn weighted_accum_f32_avx512(dst: &mut [f32], src: &[f32], weight: f32, n: usize) {
    use std::arch::x86_64::*;

    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let wv = _mm512_set1_ps(weight);
    let mut i = 0usize;
    while i + 32 <= n {
        let d0 = _mm512_loadu_ps(dp.add(i));
        let d1 = _mm512_loadu_ps(dp.add(i + 16));
        let s0 = _mm512_loadu_ps(sp.add(i));
        let s1 = _mm512_loadu_ps(sp.add(i + 16));
        _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(wv, s0, d0));
        _mm512_storeu_ps(dp.add(i + 16), _mm512_fmadd_ps(wv, s1, d1));
        i += 32;
    }
    while i + 16 <= n {
        let d0 = _mm512_loadu_ps(dp.add(i));
        let s0 = _mm512_loadu_ps(sp.add(i));
        _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(wv, s0, d0));
        i += 16;
    }
    while i < n {
        *dp.add(i) = weight.mul_add(*sp.add(i), *dp.add(i));
        i += 1;
    }
}

#[inline]
pub fn swiglu_zen5(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = out.len();
    debug_assert!(gate.len() >= n && up.len() >= n);
    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            swiglu_avx512(gate, up, out);
            return;
        }
    }
    for i in 0..n {
        let g = gate[i];
        out[i] = (g / (1.0f32 + (-g).exp())) * up[i];
    }
}

#[inline]
fn rmsnorm_1p_scalar(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mut sq = 0.0f32;
    for &v in x {
        sq = v.mul_add(v, sq);
    }
    let inv = 1.0f32 / ((sq / (x.len() as f32)) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * (1.0f32 + weight[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn rmsnorm_1p_avx512(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let wp = weight.as_ptr();
    let op = out.as_mut_ptr();

    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let v0 = _mm512_loadu_ps(xp.add(i));
        let v1 = _mm512_loadu_ps(xp.add(i + 16));
        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
        acc1 = _mm512_fmadd_ps(v1, v1, acc1);
        i += 32;
    }
    while i + 16 <= n {
        let v0 = _mm512_loadu_ps(xp.add(i));
        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
        i += 16;
    }
    let mut sq = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    while i < n {
        let v = *xp.add(i);
        sq = v.mul_add(v, sq);
        i += 1;
    }

    let inv = 1.0f32 / ((sq / (n as f32)) + eps).sqrt();
    let inv_v = _mm512_set1_ps(inv);
    let one = _mm512_set1_ps(1.0f32);
    let mut j = 0usize;
    while j + 16 <= n {
        let xv = _mm512_loadu_ps(xp.add(j));
        let wv = _mm512_add_ps(one, _mm512_loadu_ps(wp.add(j)));
        _mm512_storeu_ps(op.add(j), _mm512_mul_ps(_mm512_mul_ps(xv, inv_v), wv));
        j += 16;
    }
    while j < n {
        *op.add(j) = *xp.add(j) * inv * (1.0f32 + *wp.add(j));
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn dot4_rows_f32_avx512(x: &[f32], mat_4rows: &[f32], cols: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let xp = x.as_ptr();
    let r0 = mat_4rows.as_ptr();
    let r1 = r0.add(cols);
    let r2 = r1.add(cols);
    let r3 = r2.add(cols);

    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();

    let mut i = 0usize;
    while i + 16 <= cols {
        let xv = _mm512_loadu_ps(xp.add(i));
        a0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(r0.add(i)), a0);
        a1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(r1.add(i)), a1);
        a2 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(r2.add(i)), a2);
        a3 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(r3.add(i)), a3);
        i += 16;
    }

    let mut out = [
        _mm512_reduce_add_ps(a0),
        _mm512_reduce_add_ps(a1),
        _mm512_reduce_add_ps(a2),
        _mm512_reduce_add_ps(a3),
    ];
    while i < cols {
        let xv = *xp.add(i);
        out[0] = xv.mul_add(*r0.add(i), out[0]);
        out[1] = xv.mul_add(*r1.add(i), out[1]);
        out[2] = xv.mul_add(*r2.add(i), out[2]);
        out[3] = xv.mul_add(*r3.add(i), out[3]);
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn hc_collapse_gated_mean_avx512(
    hc_normed: &[f32],
    mix_weights: &[f32],
    h_dim: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let np0 = hc_normed.as_ptr();
    let np1 = np0.add(h_dim);
    let np2 = np1.add(h_dim);
    let np3 = np2.add(h_dim);
    let mp0 = mix_weights.as_ptr();
    let mp1 = mp0.add(h_dim);
    let mp2 = mp1.add(h_dim);
    let mp3 = mp2.add(h_dim);
    let op = out.as_mut_ptr();

    let one = _mm512_set1_ps(1.0f32);
    let two = _mm512_set1_ps(2.0f32);
    let qtr = _mm512_set1_ps(0.25f32);
    let neg_zero = _mm512_set1_ps(-0.0f32);

    #[inline(always)]
    unsafe fn rcp_nr_avx512(d: __m512, two: __m512) -> __m512 {
        let r = _mm512_rcp14_ps(d);
        _mm512_mul_ps(r, _mm512_fnmadd_ps(d, r, two))
    }

    let mut d = 0usize;
    while d + 16 <= h_dim {
        let s0 = rcp_nr_avx512(_mm512_add_ps(one, fast_exp_avx512(_mm512_xor_ps(_mm512_loadu_ps(mp0.add(d)), neg_zero))), two);
        let s1 = rcp_nr_avx512(_mm512_add_ps(one, fast_exp_avx512(_mm512_xor_ps(_mm512_loadu_ps(mp1.add(d)), neg_zero))), two);
        let s2 = rcp_nr_avx512(_mm512_add_ps(one, fast_exp_avx512(_mm512_xor_ps(_mm512_loadu_ps(mp2.add(d)), neg_zero))), two);
        let s3 = rcp_nr_avx512(_mm512_add_ps(one, fast_exp_avx512(_mm512_xor_ps(_mm512_loadu_ps(mp3.add(d)), neg_zero))), two);

        let mut acc = _mm512_mul_ps(s0, _mm512_loadu_ps(np0.add(d)));
        acc = _mm512_fmadd_ps(s1, _mm512_loadu_ps(np1.add(d)), acc);
        acc = _mm512_fmadd_ps(s2, _mm512_loadu_ps(np2.add(d)), acc);
        acc = _mm512_fmadd_ps(s3, _mm512_loadu_ps(np3.add(d)), acc);
        _mm512_storeu_ps(op.add(d), _mm512_mul_ps(acc, qtr));
        d += 16;
    }
    while d < h_dim {
        let w0 = 1.0f32 / (1.0f32 + (-*mp0.add(d)).exp());
        let w1 = 1.0f32 / (1.0f32 + (-*mp1.add(d)).exp());
        let w2 = 1.0f32 / (1.0f32 + (-*mp2.add(d)).exp());
        let w3 = 1.0f32 / (1.0f32 + (-*mp3.add(d)).exp());
        *op.add(d) = 0.25f32
            * (w0 * *np0.add(d) + w1 * *np1.add(d) + w2 * *np2.add(d) + w3 * *np3.add(d));
        d += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn silu_scale_inplace_avx512(v: &mut [f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = v.len();
    let vp = v.as_mut_ptr();
    let sc_v = _mm512_set1_ps(scale);
    let one = _mm512_set1_ps(1.0f32);
    let two = _mm512_set1_ps(2.0f32);
    let neg_zero = _mm512_set1_ps(-0.0f32);

    let mut i = 0usize;
    while i + 16 <= n {
        let x = _mm512_mul_ps(_mm512_loadu_ps(vp.add(i)), sc_v);
        let denom = _mm512_add_ps(one, fast_exp_avx512(_mm512_xor_ps(x, neg_zero)));
        let r = _mm512_rcp14_ps(denom);
        let inv_d = _mm512_mul_ps(r, _mm512_fnmadd_ps(denom, r, two));
        _mm512_storeu_ps(vp.add(i), _mm512_mul_ps(x, inv_d));
        i += 16;
    }
    while i < n {
        let s = *vp.add(i) * scale;
        *vp.add(i) = s / (1.0f32 + (-s).exp());
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn swiglu_avx512(gate: &[f32], up: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let gp = gate.as_ptr();
    let up_p = up.as_ptr();
    let op = out.as_mut_ptr();
    let one = _mm512_set1_ps(1.0f32);
    let two = _mm512_set1_ps(2.0f32);
    let neg_zero = _mm512_set1_ps(-0.0f32);

    let mut i = 0usize;
    while i + 16 <= n {
        let gv = _mm512_loadu_ps(gp.add(i));
        let uv = _mm512_loadu_ps(up_p.add(i));
        let denom = _mm512_add_ps(one, fast_exp_avx512(_mm512_xor_ps(gv, neg_zero)));
        let r = _mm512_rcp14_ps(denom);
        let inv_d = _mm512_mul_ps(r, _mm512_fnmadd_ps(denom, r, two));
        let sig_g = _mm512_mul_ps(gv, inv_d);
        _mm512_storeu_ps(op.add(i), _mm512_mul_ps(sig_g, uv));
        i += 16;
    }
    while i < n {
        let g = *gp.add(i);
        *op.add(i) = (g / (1.0f32 + (-g).exp())) * *up_p.add(i);
        i += 1;
    }
}

#[inline]
pub fn rmsnorm_std_zen5(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(n, out.len());
    debug_assert!(weight.len() >= n);
    if n == 0 {
        return;
    }
    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            rmsnorm_std_avx512(x, weight, eps, out);
            return;
        }
    }
    let mut sq = 0.0f32;
    for &v in x {
        sq = v.mul_add(v, sq);
    }
    let inv = 1.0f32 / ((sq / (n as f32)) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn rmsnorm_std_avx512(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let wp = weight.as_ptr();
    let op = out.as_mut_ptr();
    let mut acc = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(xp.add(i));
        acc = _mm512_fmadd_ps(v, v, acc);
        i += 16;
    }
    let mut sq = _mm512_reduce_add_ps(acc);
    while i < n {
        let v = *xp.add(i);
        sq = v.mul_add(v, sq);
        i += 1;
    }
    let inv = 1.0f32 / ((sq / (n as f32)) + eps).sqrt();
    let inv_v = _mm512_set1_ps(inv);
    i = 0;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(xp.add(i));
        let w = _mm512_loadu_ps(wp.add(i));
        _mm512_storeu_ps(op.add(i), _mm512_mul_ps(_mm512_mul_ps(v, inv_v), w));
        i += 16;
    }
    while i < n {
        *op.add(i) = *xp.add(i) * inv * *wp.add(i);
        i += 1;
    }
}

#[inline]
pub fn dot_bf16_f32_zen5(q: &[f32], k_bf16: &[u16]) -> f32 {
    let n = q.len();
    debug_assert!(k_bf16.len() >= n);
    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            return dot_bf16_f32_avx512(q, k_bf16);
        }
    }
    let mut dot = 0.0f32;
    for i in 0..n {
        dot = q[i].mul_add(f32::from_bits((k_bf16[i] as u32) << 16), dot);
    }
    dot
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn dot_bf16_f32_avx512(q: &[f32], k_bf16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let qp = q.as_ptr();
    let kp = k_bf16.as_ptr();
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let q0 = _mm512_loadu_ps(qp.add(i));
        let k0 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(kp.add(i) as *const __m256i)),
            16,
        ));
        let q1 = _mm512_loadu_ps(qp.add(i + 16));
        let k1 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(kp.add(i + 16) as *const __m256i)),
            16,
        ));
        a0 = _mm512_fmadd_ps(q0, k0, a0);
        a1 = _mm512_fmadd_ps(q1, k1, a1);
        i += 32;
    }
    while i + 16 <= n {
        let q0 = _mm512_loadu_ps(qp.add(i));
        let k0 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(kp.add(i) as *const __m256i)),
            16,
        ));
        a0 = _mm512_fmadd_ps(q0, k0, a0);
        i += 16;
    }
    let mut dot = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    while i < n {
        dot = (*qp.add(i)).mul_add(f32::from_bits((*kp.add(i) as u32) << 16), dot);
        i += 1;
    }
    dot
}

#[inline]
pub fn weighted_accum_bf16_f32_zen5(dst: &mut [f32], v_bf16: &[u16], weight: f32) {
    let n = dst.len();
    debug_assert!(v_bf16.len() >= n);
    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            weighted_accum_bf16_f32_avx512(dst, v_bf16, weight);
            return;
        }
    }
    for i in 0..n {
        dst[i] = weight.mul_add(f32::from_bits((v_bf16[i] as u32) << 16), dst[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn weighted_accum_bf16_f32_avx512(dst: &mut [f32], v_bf16: &[u16], weight: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let vp = v_bf16.as_ptr();
    let wv = _mm512_set1_ps(weight);
    let mut i = 0usize;
    while i + 32 <= n {
        let d0 = _mm512_loadu_ps(dp.add(i));
        let v0 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(vp.add(i) as *const __m256i)),
            16,
        ));
        let d1 = _mm512_loadu_ps(dp.add(i + 16));
        let v1 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(vp.add(i + 16) as *const __m256i)),
            16,
        ));
        _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(wv, v0, d0));
        _mm512_storeu_ps(dp.add(i + 16), _mm512_fmadd_ps(wv, v1, d1));
        i += 32;
    }
    while i + 16 <= n {
        let d0 = _mm512_loadu_ps(dp.add(i));
        let v0 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(vp.add(i) as *const __m256i)),
            16,
        ));
        _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(wv, v0, d0));
        i += 16;
    }
    while i < n {
        *dp.add(i) = weight.mul_add(f32::from_bits((*vp.add(i) as u32) << 16), *dp.add(i));
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_ops_parity_with_scalar() {
        let n = 2048usize;
        let x: Vec<f32> = (0..n).map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.08).collect();
        let w: Vec<f32> = (0..n).map(|i| ((i % 73) as f32 - 36.0) * 0.01).collect();
        let mut out_simd = vec![0.0f32; n];
        let mut out_ref = vec![0.0f32; n];
        rmsnorm_1p_zen5(&x, &w, 1e-6, &mut out_simd);
        rmsnorm_1p_scalar(&x, &w, 1e-6, &mut out_ref);
        let max_norm_err = out_simd
            .iter()
            .zip(&out_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_norm_err < 1e-5, "rmsnorm_1p max_err={max_norm_err}");

        let hc_n: Vec<f32> = (0..4 * n).map(|i| ((i as f32) * 0.013).sin() * 2.0).collect();
        let mw: Vec<f32> = (0..4 * n).map(|i| ((i as f32) * 0.029).cos() * 4.0).collect();
        let mut col_simd = vec![0.0f32; n];
        hc_collapse_gated_mean_zen5(&hc_n, &mw, n, &mut col_simd);
        for d in 0..n {
            let w0 = 1.0f32 / (1.0f32 + (-mw[d]).exp());
            let w1 = 1.0f32 / (1.0f32 + (-mw[n + d]).exp());
            let w2 = 1.0f32 / (1.0f32 + (-mw[2 * n + d]).exp());
            let w3 = 1.0f32 / (1.0f32 + (-mw[3 * n + d]).exp());
            let r = 0.25 * (w0 * hc_n[d] + w1 * hc_n[n + d] + w2 * hc_n[2 * n + d] + w3 * hc_n[3 * n + d]);
            assert!((col_simd[d] - r).abs() < 1e-5, "collapse drift at {d}");
        }

        let dots = dot4_rows_f32_zen5(&x, &hc_n, n);
        for s in 0..4 {
            let ref_d: f32 = x.iter().zip(&hc_n[s * n..(s + 1) * n]).map(|(a, b)| a * b).sum();
            assert!((dots[s] - ref_d).abs() < 1e-3, "dot4 stream {s}");
        }

        let hc_bf16: Vec<u16> = hc_n
            .iter()
            .map(|&v| crate::q8_dense::f32_to_bf16(v))
            .collect();
        let dots_bf16 = dot4_rows_bf16_zen5(&x, &hc_bf16, n);
        for s in 0..4 {
            let ref_d: f32 = x
                .iter()
                .zip(&hc_bf16[s * n..(s + 1) * n])
                .map(|(&a, &b)| a * crate::q8_dense::bf16_to_f32(b))
                .sum();
            assert!(
                (dots_bf16[s] - ref_d).abs() < 1e-3,
                "dot4_bf16 stream {s}: got {} vs {}",
                dots_bf16[s],
                ref_d
            );
        }

        let mut s_v = mw[..256].to_vec();
        let s_orig = s_v.clone();
        silu_scale_inplace_zen5(&mut s_v, 0.25);
        for i in 0..256 {
            let sc = s_orig[i] * 0.25;
            let r = sc / (1.0f32 + (-sc).exp());
            assert!((s_v[i] - r).abs() < 1e-5, "silu_scale at {i}");
        }

        let mut sw_out = vec![0.0f32; 512];
        swiglu_zen5(&mw[..512], &hc_n[..512], &mut sw_out);
        for i in 0..512 {
            let g = mw[i];
            let r = (g / (1.0f32 + (-g).exp())) * hc_n[i];
            assert!((sw_out[i] - r).abs() < 1e-5, "swiglu at {i}");
        }
    }

    #[test]
    fn test_causal_conv1d_silu_soa_and_l2_norm_parity() {
        let channels = 147usize; // non-multiple of 16 to exercise tail
        let x_init: Vec<f32> = (0..channels).map(|c| ((c as f32) * 0.11).sin() * 0.9).collect();
        let state_aos_init: Vec<f32> = (0..channels * 3)
            .map(|i| ((i as f32) * 0.07).cos() * 0.5)
            .collect();
        let weight_aos: Vec<f32> = (0..channels * 4)
            .map(|i| ((i as f32) * 0.05).sin() * 0.4)
            .collect();

        // Scalar AoS reference
        let mut x_ref = x_init.clone();
        let mut st_aos = state_aos_init.clone();
        for c in 0..channels {
            let hs = &mut st_aos[c * 3..c * 3 + 3];
            let w = &weight_aos[c * 4..c * 4 + 4];
            let cur = x_ref[c];
            let acc = hs[0].mul_add(w[0], hs[1].mul_add(w[1], hs[2].mul_add(w[2], cur * w[3])));
            hs[0] = hs[1];
            hs[1] = hs[2];
            hs[2] = cur;
            x_ref[c] = acc / (1.0f32 + (-acc).exp());
        }

        // Convert to SoA
        let mut st_soa = vec![0.0f32; channels * 3];
        let mut w_soa = vec![0.0f32; channels * 4];
        for c in 0..channels {
            for t in 0..3 {
                st_soa[t * channels + c] = state_aos_init[c * 3 + t];
            }
            for t in 0..4 {
                w_soa[t * channels + c] = weight_aos[c * 4 + t];
            }
        }
        let mut x_simd = x_init;
        causal_conv1d_silu_soa_zen5(&mut x_simd, &mut st_soa, &w_soa);
        for c in 0..channels {
            let dx = (x_simd[c] - x_ref[c]).abs();
            assert!(dx < 1e-5, "conv1d out drift at {c}: {dx}");
            for t in 0..3 {
                let ds = (st_soa[t * channels + c] - st_aos[c * 3 + t]).abs();
                assert!(ds < 1e-6, "conv1d state drift at ({t},{c}): {ds}");
            }
        }

        // l2_norm_heads parity
        let num_heads = 16usize;
        let head_dim = 128usize;
        let mut v_simd: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 2.0)
            .collect();
        let mut v_ref = v_simd.clone();
        l2_norm_heads_zen5(&mut v_simd, num_heads, head_dim, 1.0 / 128.0f32.sqrt(), 1e-6);
        l2_norm_heads_scalar(&mut v_ref, num_heads, head_dim, 1.0 / 128.0f32.sqrt(), 1e-6);
        let max_err = v_simd
            .iter()
            .zip(&v_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "l2_norm_heads max_err={max_err}");

        let n_acc = 2067usize;
        let src: Vec<f32> = (0..n_acc).map(|i| ((i as f32) * 0.017).sin() * 1.5).collect();
        let mut dst_simd: Vec<f32> = (0..n_acc).map(|i| ((i as f32) * 0.023).cos() * 0.8).collect();
        let mut dst_ref = dst_simd.clone();
        let w_acc = 0.37f32;
        weighted_accum_f32_zen5(&mut dst_simd, &src, w_acc);
        for i in 0..n_acc {
            dst_ref[i] = w_acc.mul_add(src[i], dst_ref[i]);
        }
        let acc_err = dst_simd
            .iter()
            .zip(&dst_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(acc_err < 1e-6, "weighted_accum max_err={acc_err}");
    }

    #[test]
    fn test_causal_conv1d_silu_soa_batch_matches_sequential_with_snaps() {
        let batch = 17usize;
        let channels = 512usize;
        let qkv_stride = 1024usize;
        let init_qkv: Vec<f32> = (0..(batch * qkv_stride))
            .map(|i| ((i as f32) * 0.037).sin() * 0.8)
            .collect();
        let init_state: Vec<f32> = (0..(channels * 3))
            .map(|i| ((i as f32) * 0.071).cos() * 0.5)
            .collect();
        let weight: Vec<f32> = (0..(channels * 4))
            .map(|i| ((i as f32) * 0.053).sin() * 0.4)
            .collect();

        let mut qkv_seq = init_qkv.clone();
        let mut st_seq = init_state.clone();
        let mut snaps_seq: Vec<Vec<f32>> = (0..batch - 1)
            .map(|_| vec![0.0f32; channels * 3])
            .collect();
        for t in 0..batch {
            let base = t * qkv_stride;
            causal_conv1d_silu_soa_zen5(&mut qkv_seq[base..base + channels], &mut st_seq, &weight);
            if t + 1 < batch {
                snaps_seq[t].copy_from_slice(&st_seq);
            }
        }

        let mut qkv_bat = init_qkv;
        let mut st_bat = init_state;
        let mut snaps_bat: Vec<Vec<f32>> = (0..batch - 1)
            .map(|_| vec![0.0f32; channels * 3])
            .collect();
        let mut snap_refs: Vec<&mut [f32]> = snaps_bat.iter_mut().map(|v| v.as_mut_slice()).collect();
        let pool = crate::spinpool::Zen5SpinPool::new(4, false);
        causal_conv1d_silu_soa_batch_zen5(
            &mut qkv_bat,
            qkv_stride,
            channels,
            batch,
            &mut st_bat,
            &weight,
            Some(&mut snap_refs),
            &pool,
        );

        assert_eq!(qkv_bat, qkv_seq, "conv1d batch output must be bit-exact");
        assert_eq!(st_bat, st_seq, "conv1d batch final state must be bit-exact");
        for t in 0..batch - 1 {
            assert_eq!(snaps_bat[t], snaps_seq[t], "conv1d batch snap[{t}] must be bit-exact");
        }
    }

    #[test]
    fn test_sigmoid_gate_softmax_and_rope_parity() {
        let n = 259usize;
        let gate: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07 - 9.0).clamp(-12.0, 12.0)).collect();
        let mut out_simd: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.031).sin() * 2.5).collect();
        let mut out_ref = out_simd.clone();
        sigmoid_gate_mul_inplace_zen5(&mut out_simd, &gate);
        for i in 0..n {
            out_ref[i] *= 1.0f32 / (1.0f32 + (-gate[i]).exp());
        }
        let max_sig_err = out_simd
            .iter()
            .zip(&out_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_sig_err < 1e-5, "sigmoid_gate_mul max_err={max_sig_err}");

        let mut scores_simd: Vec<f32> = (0..197).map(|i| ((i as f32) * 0.13).cos() * 6.0).collect();
        let mut scores_ref = scores_simd.clone();
        fast_softmax_inplace_zen5(&mut scores_simd);
        let max_s = scores_ref.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for s in &mut scores_ref {
            *s = (*s - max_s).exp();
            sum += *s;
        }
        for s in &mut scores_ref {
            *s /= sum;
        }
        let max_sm_err = scores_simd
            .iter()
            .zip(&scores_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_sm_err < 1e-5, "fast_softmax max_err={max_sm_err}");

        for &pos in &[0usize, 17, 1024, 8191, 16383] {
            let mut v_tbl: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.05).sin()).collect();
            let mut v_ref = v_tbl.clone();
            apply_partial_rope_fast(&mut v_tbl, pos, 64, 10_000_000.0);
            for i in 0..32 {
                let freq = 1.0 / 10_000_000.0f64.powf((2 * i) as f64 / 64.0);
                let angle = (pos as f64) * freq;
                let (s, c) = (angle.sin() as f32, angle.cos() as f32);
                let x0 = v_ref[i];
                let x1 = v_ref[i + 32];
                v_ref[i] = x0 * c - x1 * s;
                v_ref[i + 32] = x0 * s + x1 * c;
            }
            let max_rope_err = v_tbl
                .iter()
                .zip(&v_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_rope_err < 1e-6, "rope pos={pos} max_err={max_rope_err}");
        }
    }
}
