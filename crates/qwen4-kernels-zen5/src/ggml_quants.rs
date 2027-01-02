//! 纯 Rust 零依赖 Zen 5 AVX-512 GGML 量化解码与批量 GEMM 内核。
//!
//! 覆盖 `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL` + `IQ4_NL` Engram) 全量 912 个张量及 `Q5_1` 扩展：
//! - 激活量化：`QuantActBlockK256` (`Q8_K`, 256 元素/块)、`QuantActBlockQ8_32` (`Q8_0`, 32 元素/块)
//! - 行解码器（Engram IOCP 直读 / 嵌入 / 校验参考）：`F16`, `Q8_0`, `IQ4_NL`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`
//! - 批量 GEMM（`_st` 单线程 + `Zen5SpinPool` 并行）：`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `F32`
//!
//! 字节布局严格对齐 `llama.cpp/ggml/src/ggml-common.h` 与 `ggml-quants.c`：
//! - `IQ4_NL`, `Q5_1`, `Q4_K`, `Q5_K` 的 4-bit 打包均为分段低/高半字节（低 4 位 = 前半段，高 4 位 = 后半段），非奇偶交错。
//! - AVX-512VL + VNNI (`_mm512_dpbusd_epi32` / `_mm256_dpbusd_epi32`) 始终保持第一数据操作数为 `u8`、第二数据操作数为 `i8`。

use crate::q8_dense::{eval_per_slot_penalty, f32_to_bf16, LmHeadPenaltySpec, LocalTopK};
use crate::spinpool::Zen5SpinPool;

pub const GGML_QK8_0: usize = 32;
pub const GGML_Q8_0_BYTES: usize = 34;
pub const GGML_QK4_NL: usize = 32;
pub const GGML_IQ4_NL_BYTES: usize = 18;
pub const GGML_QK5_1: usize = 32;
pub const GGML_Q5_1_BYTES: usize = 24;
pub const GGML_QK_K: usize = 256;
pub const GGML_Q4_K_BYTES: usize = 144;
pub const GGML_Q5_K_BYTES: usize = 176;
pub const GGML_Q6_K_BYTES: usize = 210;

pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[cfg(any(target_arch = "x86_64", test))]
const KVALUES_IQ4NL_U8: [u8; 16] = [
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
];

#[cfg(target_arch = "x86_64")]
#[repr(align(64))]
struct Align64U8([u8; 64]);

#[cfg(target_arch = "x86_64")]
const KVALUES_IQ4NL_U8_64: Align64U8 = Align64U8([
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
]);

#[inline(always)]
fn has_avx512_fma() -> bool {
    crate::has_avx512_fma_dq()
}

#[inline(always)]
fn has_avx512_vnni_vl() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::has_avx512_vnni_dq()
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "f16c")]
unsafe fn read_f16_le_hw(ptr: *const u8) -> f32 {
    use std::arch::x86_64::*;
    let bits = std::ptr::read_unaligned(ptr as *const u16) as i32;
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)))
}

#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            let v = (mant as f32) * (1.0_f32 / 16_777_216.0_f32);
            if sign != 0 { -v } else { v }
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits((sign << 31) | 0x7F80_0000)
        } else {
            f32::from_bits((sign << 31) | 0x7FC0_0000 | (mant << 13))
        }
    } else {
        f32::from_bits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
    }
}

#[inline(always)]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant != 0 {
            return sign | 0x7E00 | ((mant >> 13) as u16);
        }
        return sign | 0x7C00;
    }

    let mut new_exp = exp - 112;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }

    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut q = m >> shift;
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }

    let rem = mant & 0x1FFF;
    let mut q = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        q += 1;
        if q == 1024 {
            q = 0;
            new_exp += 1;
            if new_exp >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | ((new_exp as u16) << 10) | (q as u16)
}

#[inline(always)]
fn read_f16_le(bytes: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
}

#[inline(always)]
fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct QuantActBlockK256 {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

impl Default for QuantActBlockK256 {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct QuantActBlockQ8_32 {
    pub d: f32,
    pub sum: i32,
    pub neg128_sum_d: f32,
    pub qs: [i8; 32],
}

impl Default for QuantActBlockQ8_32 {
    fn default() -> Self {
        Self {
            d: 0.0,
            sum: 0,
            neg128_sum_d: 0.0,
            qs: [0i8; 32],
        }
    }
}

pub fn quantize_row_q8_k256(x: &[f32], out: &mut [QuantActBlockK256]) {
    assert_eq!(x.len() % GGML_QK_K, 0, "Q8_K256 length must be multiple of 256");
    let nblk = x.len() / GGML_QK_K;
    assert!(out.len() >= nblk);

    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            quantize_row_q8_k256_avx512(x, &mut out[..nblk]);
            return;
        }
    }
    quantize_row_q8_k256_scalar(x, &mut out[..nblk]);
}

pub fn quantize_activations_q8_k256(
    x_batch: &[f32],
    batch_size: usize,
    cols: usize,
    out: &mut [QuantActBlockK256],
) {
    assert_eq!(cols % GGML_QK_K, 0, "Q8_K256 cols must be multiple of 256");
    let nblk = cols / GGML_QK_K;
    assert!(x_batch.len() >= batch_size * cols);
    assert!(out.len() >= batch_size * nblk);
    for t in 0..batch_size {
        quantize_row_q8_k256(
            &x_batch[t * cols..(t + 1) * cols],
            &mut out[t * nblk..(t + 1) * nblk],
        );
    }
}

pub fn quantize_activations_q8_k256_par(
    x_batch: &[f32],
    batch_size: usize,
    cols: usize,
    out: &mut [QuantActBlockK256],
    pool: &Zen5SpinPool,
) {
    if batch_size < 16 {
        quantize_activations_q8_k256(x_batch, batch_size, cols, out);
        return;
    }
    assert_eq!(cols % GGML_QK_K, 0, "Q8_K256 cols must be multiple of 256");
    let nblk = cols / GGML_QK_K;
    assert!(x_batch.len() >= batch_size * cols);
    assert!(out.len() >= batch_size * nblk);
    let x_addr = x_batch.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let chunk = (batch_size / (pool.num_threads().max(1) * 2)).max(2);
    pool.ensure_caller_pinned();
    pool.parallel_for_dynamic(batch_size, chunk, move |t_start, t_end| {
        let x_ptr = x_addr as *const f32;
        let o_ptr = out_addr as *mut QuantActBlockK256;
        for t in t_start..t_end {
            let src = unsafe { std::slice::from_raw_parts(x_ptr.add(t * cols), cols) };
            let dst = unsafe { std::slice::from_raw_parts_mut(o_ptr.add(t * nblk), nblk) };
            quantize_row_q8_k256(src, dst);
        }
    });
}

fn quantize_row_q8_k256_scalar(x: &[f32], out: &mut [QuantActBlockK256]) {
    for (b, dst) in out.iter_mut().enumerate() {
        let src = &x[b * GGML_QK_K..(b + 1) * GGML_QK_K];
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax < 1e-30 {
            *dst = QuantActBlockK256::default();
            continue;
        }
        let d = amax / 127.0;
        let iscale = 127.0 / amax;
        dst.d = d;
        for j in 0..16 {
            let mut sum = 0i32;
            for l in 0..16 {
                let idx = j * 16 + l;
                let q = (src[idx] * iscale).round_ties_even().clamp(-127.0, 127.0) as i32;
                dst.qs[idx] = q as i8;
                sum += q;
            }
            dst.bsums[j] = sum as i16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn quantize_row_q8_k256_avx512(x: &[f32], out: &mut [QuantActBlockK256]) {
    use std::arch::x86_64::*;

    let abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
    let v_lo = _mm512_set1_ps(-127.0);
    let v_hi = _mm512_set1_ps(127.0);

    for (b, dst) in out.iter_mut().enumerate() {
        let src_ptr = x.as_ptr().add(b * GGML_QK_K);
        let mut vmax = _mm512_setzero_ps();
        for j in 0..16 {
            let v = _mm512_loadu_ps(src_ptr.add(j * 16));
            vmax = _mm512_max_ps(vmax, _mm512_and_ps(v, abs_mask));
        }
        let amax = _mm512_reduce_max_ps(vmax);
        if amax < 1e-30 {
            *dst = QuantActBlockK256::default();
            continue;
        }
        dst.d = amax / 127.0;
        let v_iscale = _mm512_set1_ps(127.0 / amax);
        let q_ptr = dst.qs.as_mut_ptr();
        for j in 0..16 {
            let v = _mm512_loadu_ps(src_ptr.add(j * 16));
            let scaled = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, v_iscale), v_lo), v_hi);
            let qi = _mm512_cvtps_epi32(scaled);
            dst.bsums[j] = _mm512_reduce_add_epi32(qi) as i16;
            let q8 = _mm512_cvtepi32_epi8(qi);
            _mm_storeu_si128(q_ptr.add(j * 16) as *mut __m128i, q8);
        }
    }
}

pub fn quantize_row_q8_32(x: &[f32], out: &mut [QuantActBlockQ8_32]) {
    assert_eq!(x.len() % GGML_QK8_0, 0, "Q8_32 length must be multiple of 32");
    let nblk = x.len() / GGML_QK8_0;
    assert!(out.len() >= nblk);

    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            quantize_row_q8_32_avx512(x, &mut out[..nblk]);
            return;
        }
    }
    quantize_row_q8_32_scalar(x, &mut out[..nblk]);
}

pub fn quantize_activations_q8_32(
    x_batch: &[f32],
    batch_size: usize,
    cols: usize,
    out: &mut [QuantActBlockQ8_32],
) {
    assert_eq!(cols % GGML_QK8_0, 0, "Q8_32 cols must be multiple of 32");
    let nblk = cols / GGML_QK8_0;
    assert!(x_batch.len() >= batch_size * cols);
    assert!(out.len() >= batch_size * nblk);
    for t in 0..batch_size {
        quantize_row_q8_32(
            &x_batch[t * cols..(t + 1) * cols],
            &mut out[t * nblk..(t + 1) * nblk],
        );
    }
}

pub fn quantize_activations_q8_32_par(
    x_batch: &[f32],
    batch_size: usize,
    cols: usize,
    out: &mut [QuantActBlockQ8_32],
    pool: &Zen5SpinPool,
) {
    if batch_size < 16 || pool.num_threads() <= 1 {
        quantize_activations_q8_32(x_batch, batch_size, cols, out);
        return;
    }
    assert_eq!(cols % GGML_QK8_0, 0, "Q8_32 cols must be multiple of 32");
    let nblk = cols / GGML_QK8_0;
    assert!(x_batch.len() >= batch_size * cols);
    assert!(out.len() >= batch_size * nblk);
    let x_addr = x_batch.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;
    let chunk = (batch_size / (pool.num_threads().max(1) * 2)).max(2);
    pool.ensure_caller_pinned();
    pool.parallel_for_dynamic(batch_size, chunk, move |t_start, t_end| {
        let x_ptr = x_addr as *const f32;
        let o_ptr = out_addr as *mut QuantActBlockQ8_32;
        for t in t_start..t_end {
            let src = unsafe { std::slice::from_raw_parts(x_ptr.add(t * cols), cols) };
            let dst = unsafe { std::slice::from_raw_parts_mut(o_ptr.add(t * nblk), nblk) };
            quantize_row_q8_32(src, dst);
        }
    });
}

fn quantize_row_q8_32_scalar(x: &[f32], out: &mut [QuantActBlockQ8_32]) {
    for (b, dst) in out.iter_mut().enumerate() {
        let src = &x[b * GGML_QK8_0..(b + 1) * GGML_QK8_0];
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax < 1e-30 {
            *dst = QuantActBlockQ8_32::default();
            continue;
        }
        let d = amax / 127.0;
        let iscale = 127.0 / amax;
        dst.d = d;
        let mut sum = 0i32;
        for i in 0..32 {
            let q = (src[i] * iscale).round_ties_even().clamp(-127.0, 127.0) as i32;
            dst.qs[i] = q as i8;
            sum += q;
        }
        dst.sum = sum;
        dst.neg128_sum_d = -128.0 * (sum as f32) * d;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn quantize_row_q8_32_avx512(x: &[f32], out: &mut [QuantActBlockQ8_32]) {
    use std::arch::x86_64::*;

    let abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
    let v_lo = _mm512_set1_ps(-127.0);
    let v_hi = _mm512_set1_ps(127.0);

    for (b, dst) in out.iter_mut().enumerate() {
        let src_ptr = x.as_ptr().add(b * GGML_QK8_0);
        let v0 = _mm512_loadu_ps(src_ptr);
        let v1 = _mm512_loadu_ps(src_ptr.add(16));
        let vmax = _mm512_max_ps(_mm512_and_ps(v0, abs_mask), _mm512_and_ps(v1, abs_mask));
        let amax = _mm512_reduce_max_ps(vmax);
        if amax < 1e-30 {
            *dst = QuantActBlockQ8_32::default();
            continue;
        }
        dst.d = amax / 127.0;
        let v_iscale = _mm512_set1_ps(127.0 / amax);
        let q0i = _mm512_cvtps_epi32(_mm512_min_ps(
            _mm512_max_ps(_mm512_mul_ps(v0, v_iscale), v_lo),
            v_hi,
        ));
        let q1i = _mm512_cvtps_epi32(_mm512_min_ps(
            _mm512_max_ps(_mm512_mul_ps(v1, v_iscale), v_lo),
            v_hi,
        ));
        let sum = _mm512_reduce_add_epi32(_mm512_add_epi32(q0i, q1i));
        dst.sum = sum;
        dst.neg128_sum_d = -128.0 * (sum as f32) * dst.d;
        let q_ptr = dst.qs.as_mut_ptr();
        _mm_storeu_si128(q_ptr as *mut __m128i, _mm512_cvtepi32_epi8(q0i));
        _mm_storeu_si128(q_ptr.add(16) as *mut __m128i, _mm512_cvtepi32_epi8(q1i));
    }
}

// ---------------------------------------------------------------------------
// 行解码器（Engram IOCP / Embedding / 参考验证）
// ---------------------------------------------------------------------------

pub fn dequant_row_f16_to_f32(raw_bytes: &[u8], out: &mut [f32]) {
    assert_eq!(raw_bytes.len(), out.len() * 2);
    #[cfg(target_arch = "x86_64")]
    {
        if out.len() >= 16 && crate::has_avx512_dq() {
            unsafe {
                dequant_row_f16_to_f32_avx512(raw_bytes, out);
            }
            return;
        }
    }
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = read_f16_le(raw_bytes, i * 2);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn dequant_row_f16_to_f32_avx512(raw_bytes: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let sp = raw_bytes.as_ptr();
    let dp = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let h = _mm256_loadu_si256(sp.add(i * 2) as *const __m256i);
        let f = _mm512_cvtph_ps(h);
        _mm512_storeu_ps(dp.add(i), f);
        i += 16;
    }
    while i < n {
        *dp.add(i) = read_f16_le(raw_bytes, i * 2);
        i += 1;
    }
}

pub fn dequant_row_q8_0_to_f32(raw_bytes: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % GGML_QK8_0, 0);
    let nblk = out.len() / GGML_QK8_0;
    assert_eq!(raw_bytes.len(), nblk * GGML_Q8_0_BYTES);
    #[cfg(target_arch = "x86_64")]
    {
        if nblk > 0 && crate::has_avx512_dq() {
            unsafe {
                dequant_row_q8_0_to_f32_avx512(raw_bytes, out, nblk);
            }
            return;
        }
    }
    for b in 0..nblk {
        let blk = &raw_bytes[b * GGML_Q8_0_BYTES..(b + 1) * GGML_Q8_0_BYTES];
        let d = read_f16_le(blk, 0);
        let dst = &mut out[b * GGML_QK8_0..(b + 1) * GGML_QK8_0];
        for i in 0..32 {
            dst[i] = d * (blk[2 + i] as i8 as f32);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn dequant_row_q8_0_to_f32_avx512(raw_bytes: &[u8], out: &mut [f32], nblk: usize) {
    use std::arch::x86_64::*;
    let sp = raw_bytes.as_ptr();
    let dp = out.as_mut_ptr();
    for b in 0..nblk {
        let blk = sp.add(b * GGML_Q8_0_BYTES);
        let d = _mm512_set1_ps(read_f16_le(
            std::slice::from_raw_parts(blk, 2),
            0,
        ));
        let lo8 = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let hi8 = _mm_loadu_si128(blk.add(18) as *const __m128i);
        let lo_f = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo8)), d);
        let hi_f = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi8)), d);
        let dst = dp.add(b * GGML_QK8_0);
        _mm512_storeu_ps(dst, lo_f);
        _mm512_storeu_ps(dst.add(16), hi_f);
    }
}

pub fn dequant_row_q8_0_to_bf16(raw_bytes: &[u8], out: &mut [u16]) {
    assert_eq!(out.len() % GGML_QK8_0, 0);
    let nblk = out.len() / GGML_QK8_0;
    assert_eq!(raw_bytes.len(), nblk * GGML_Q8_0_BYTES);
    for b in 0..nblk {
        let blk = &raw_bytes[b * GGML_Q8_0_BYTES..(b + 1) * GGML_Q8_0_BYTES];
        let d = read_f16_le(blk, 0);
        let dst = &mut out[b * GGML_QK8_0..(b + 1) * GGML_QK8_0];
        for i in 0..32 {
            dst[i] = f32_to_bf16(d * (blk[2 + i] as i8 as f32));
        }
    }
}

pub fn dequant_row_iq4_nl_to_f32(raw_bytes: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % GGML_QK4_NL, 0);
    let nblk = out.len() / GGML_QK4_NL;
    assert_eq!(raw_bytes.len(), nblk * GGML_IQ4_NL_BYTES);
    #[cfg(target_arch = "x86_64")]
    {
        if nblk > 0
            && crate::has_avx512_dq()
            && std::is_x86_feature_detected!("ssse3")
        {
            unsafe {
                dequant_row_iq4_nl_to_f32_avx512(raw_bytes, out, nblk);
            }
            return;
        }
    }
    for b in 0..nblk {
        let blk = &raw_bytes[b * GGML_IQ4_NL_BYTES..(b + 1) * GGML_IQ4_NL_BYTES];
        let d = read_f16_le(blk, 0);
        let qs = &blk[2..18];
        let dst = &mut out[b * GGML_QK4_NL..(b + 1) * GGML_QK4_NL];
        for j in 0..16 {
            dst[j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32);
            dst[j + 16] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,ssse3,avx512dq")]
unsafe fn dequant_row_iq4_nl_to_f32_avx512(raw_bytes: &[u8], out: &mut [f32], nblk: usize) {
    use std::arch::x86_64::*;
    let lut_bytes: [i8; 16] = [
        KVALUES_IQ4NL[0], KVALUES_IQ4NL[1], KVALUES_IQ4NL[2], KVALUES_IQ4NL[3],
        KVALUES_IQ4NL[4], KVALUES_IQ4NL[5], KVALUES_IQ4NL[6], KVALUES_IQ4NL[7],
        KVALUES_IQ4NL[8], KVALUES_IQ4NL[9], KVALUES_IQ4NL[10], KVALUES_IQ4NL[11],
        KVALUES_IQ4NL[12], KVALUES_IQ4NL[13], KVALUES_IQ4NL[14], KVALUES_IQ4NL[15],
    ];
    let lut = _mm_loadu_si128(lut_bytes.as_ptr() as *const __m128i);
    let mask0f = _mm_set1_epi8(0x0F);
    let sp = raw_bytes.as_ptr();
    let dp = out.as_mut_ptr();
    for b in 0..nblk {
        let blk = sp.add(b * GGML_IQ4_NL_BYTES);
        let d = _mm512_set1_ps(read_f16_le(
            std::slice::from_raw_parts(blk, 2),
            0,
        ));
        let qs = _mm_loadu_si128(blk.add(2) as *const __m128i);
        let lo_idx = _mm_and_si128(qs, mask0f);
        let hi_idx = _mm_and_si128(_mm_srli_epi16(qs, 4), mask0f);
        let lo_i8 = _mm_shuffle_epi8(lut, lo_idx);
        let hi_i8 = _mm_shuffle_epi8(lut, hi_idx);
        let lo_f = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8)), d);
        let hi_f = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8)), d);
        let dst = dp.add(b * GGML_QK4_NL);
        _mm512_storeu_ps(dst, lo_f);
        _mm512_storeu_ps(dst.add(16), hi_f);
    }
}

pub fn dequant_row_iq4_nl_to_bf16(raw_bytes: &[u8], out: &mut [u16]) {
    assert_eq!(out.len() % GGML_QK4_NL, 0);
    let nblk = out.len() / GGML_QK4_NL;
    assert_eq!(raw_bytes.len(), nblk * GGML_IQ4_NL_BYTES);
    for b in 0..nblk {
        let blk = &raw_bytes[b * GGML_IQ4_NL_BYTES..(b + 1) * GGML_IQ4_NL_BYTES];
        let d = read_f16_le(blk, 0);
        let qs = &blk[2..18];
        let dst = &mut out[b * GGML_QK4_NL..(b + 1) * GGML_QK4_NL];
        for j in 0..16 {
            dst[j] = f32_to_bf16(d * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32));
            dst[j + 16] = f32_to_bf16(d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32));
        }
    }
}

pub fn dequant_row_q5_1_to_f32(raw_bytes: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % GGML_QK5_1, 0);
    let nblk = out.len() / GGML_QK5_1;
    assert_eq!(raw_bytes.len(), nblk * GGML_Q5_1_BYTES);
    for b in 0..nblk {
        let blk = &raw_bytes[b * GGML_Q5_1_BYTES..(b + 1) * GGML_Q5_1_BYTES];
        let d = read_f16_le(blk, 0);
        let m = read_f16_le(blk, 2);
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let dst = &mut out[b * GGML_QK5_1..(b + 1) * GGML_QK5_1];
        for j in 0..16 {
            let xh_0 = (((qh >> j) & 1) << 4) as u8;
            let xh_1 = (((qh >> (j + 16)) & 1) << 4) as u8;
            let x0 = (qs[j] & 0x0F) | xh_0;
            let x1 = (qs[j] >> 4) | xh_1;
            dst[j] = (x0 as f32) * d + m;
            dst[j + 16] = (x1 as f32) * d + m;
        }
    }
}

pub fn dequant_row_q5_1_to_bf16(raw_bytes: &[u8], out: &mut [u16]) {
    assert_eq!(out.len() % GGML_QK5_1, 0);
    let nblk = out.len() / GGML_QK5_1;
    assert_eq!(raw_bytes.len(), nblk * GGML_Q5_1_BYTES);
    for b in 0..nblk {
        let blk = &raw_bytes[b * GGML_Q5_1_BYTES..(b + 1) * GGML_Q5_1_BYTES];
        let d = read_f16_le(blk, 0);
        let m = read_f16_le(blk, 2);
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let dst = &mut out[b * GGML_QK5_1..(b + 1) * GGML_QK5_1];
        for j in 0..16 {
            let xh_0 = (((qh >> j) & 1) << 4) as u8;
            let xh_1 = (((qh >> (j + 16)) & 1) << 4) as u8;
            let x0 = (qs[j] & 0x0F) | xh_0;
            let x1 = (qs[j] >> 4) | xh_1;
            dst[j] = f32_to_bf16((x0 as f32) * d + m);
            dst[j + 16] = f32_to_bf16((x1 as f32) * d + m);
        }
    }
}

pub fn dequant_row_q4_k_to_f32(raw_bytes: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % GGML_QK_K, 0);
    let nblk = out.len() / GGML_QK_K;
    assert_eq!(raw_bytes.len(), nblk * GGML_Q4_K_BYTES);
    for b in 0..nblk {
        let blk = &raw_bytes[b * GGML_Q4_K_BYTES..(b + 1) * GGML_Q4_K_BYTES];
        let d = read_f16_le(blk, 0);
        let dmin = read_f16_le(blk, 2);
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let dst = &mut out[b * GGML_QK_K..(b + 1) * GGML_QK_K];
        for chunk in 0..4 {
            let (sc0, m0) = get_scale_min_k4(chunk * 2, scales);
            let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, scales);
            let d1 = d * (sc0 as f32);
            let min1 = dmin * (m0 as f32);
            let d2 = d * (sc1 as f32);
            let min2 = dmin * (m1 as f32);
            let q_chunk = &qs[chunk * 32..(chunk + 1) * 32];
            let base = chunk * 64;
            for l in 0..32 {
                dst[base + l] = d1 * ((q_chunk[l] & 0x0F) as f32) - min1;
                dst[base + 32 + l] = d2 * ((q_chunk[l] >> 4) as f32) - min2;
            }
        }
    }
}

pub fn dequant_row_q5_k_to_f32(raw_bytes: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % GGML_QK_K, 0);
    let nblk = out.len() / GGML_QK_K;
    assert_eq!(raw_bytes.len(), nblk * GGML_Q5_K_BYTES);
    for b in 0..nblk {
        let blk = &raw_bytes[b * GGML_Q5_K_BYTES..(b + 1) * GGML_Q5_K_BYTES];
        let d = read_f16_le(blk, 0);
        let dmin = read_f16_le(blk, 2);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let dst = &mut out[b * GGML_QK_K..(b + 1) * GGML_QK_K];
        for chunk in 0..4 {
            let (sc0, m0) = get_scale_min_k4(chunk * 2, scales);
            let (sc1, m1) = get_scale_min_k4(chunk * 2 + 1, scales);
            let d1 = d * (sc0 as f32);
            let min1 = dmin * (m0 as f32);
            let d2 = d * (sc1 as f32);
            let min2 = dmin * (m1 as f32);
            let u1 = 1u8 << (chunk * 2);
            let u2 = 1u8 << (chunk * 2 + 1);
            let q_chunk = &qs[chunk * 32..(chunk + 1) * 32];
            let base = chunk * 64;
            for l in 0..32 {
                let lo = (q_chunk[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let hi = (q_chunk[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                dst[base + l] = d1 * (lo as f32) - min1;
                dst[base + 32 + l] = d2 * (hi as f32) - min2;
            }
        }
    }
}

pub fn dequant_row_q6_k_to_f32(raw_bytes: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % GGML_QK_K, 0);
    let nblk = out.len() / GGML_QK_K;
    assert_eq!(raw_bytes.len(), nblk * GGML_Q6_K_BYTES);
    for b in 0..nblk {
        let blk = &raw_bytes[b * GGML_Q6_K_BYTES..(b + 1) * GGML_Q6_K_BYTES];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = read_f16_le(blk, 208);
        let dst = &mut out[b * GGML_QK_K..(b + 1) * GGML_QK_K];
        for half in 0..2 {
            let y_base = half * 128;
            let ql_h = &ql[half * 64..];
            let qh_h = &qh[half * 32..];
            let sc_h = &scales[half * 8..];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_h[l] & 0x0F) | ((qh_h[l] & 3) << 4)) as i8) - 32;
                let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i8) - 32;
                let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i8) - 32;
                let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i8) - 32;
                dst[y_base + l] = d * (sc_h[is] as i8 as f32) * (q1 as f32);
                dst[y_base + l + 32] = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
                dst[y_base + l + 64] = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
                dst[y_base + l + 96] = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 内部 SIMD 归约辅助
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512dq")]
#[inline]
unsafe fn hsum_m256i_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let sum128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32(sum128, 0x4E);
    let sum64 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32(sum64, 0xB1);
    _mm_cvtsi128_si32(_mm_add_epi32(sum64, shuf2))
}

const BATCH_TILE: usize = 8;

// ---------------------------------------------------------------------------
// Q4_K Batched GEMM
// ---------------------------------------------------------------------------

pub fn ggml_q4_k_batched_gemm_st(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    if rows == 0 || batch_size == 0 {
        return;
    }
    assert_eq!(cols % GGML_QK_K, 0, "Q4_K cols must be multiple of 256");
    let nblk = cols / GGML_QK_K;
    let row_bytes = nblk * GGML_Q4_K_BYTES;
    assert!(raw_bytes.len() >= rows * row_bytes);
    assert!(act_batch.len() >= batch_size * nblk);
    assert!(y_batch.len() >= batch_size * rows);

    if has_avx512_vnni_vl() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            ggml_q4_k_rows_avx512_vnni(raw_bytes, 0, rows, rows, nblk, act_batch, batch_size, y_batch);
            return;
        }
    }
    ggml_q4_k_rows_scalar(raw_bytes, 0, rows, rows, nblk, act_batch, batch_size, y_batch);
}

pub fn ggml_q4_k_batched_gemm(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    if rows == 0 || batch_size == 0 {
        return;
    }
    assert_eq!(cols % GGML_QK_K, 0, "Q4_K cols must be multiple of 256");
    let nblk = cols / GGML_QK_K;
    let row_bytes = nblk * GGML_Q4_K_BYTES;
    assert!(raw_bytes.len() >= rows * row_bytes);
    assert!(act_batch.len() >= batch_size * nblk);
    assert!(y_batch.len() >= batch_size * rows);

    if pool.num_threads() <= 1 || rows * cols * batch_size < 65_536 {
        ggml_q4_k_batched_gemm_st(raw_bytes, rows, cols, act_batch, batch_size, y_batch);
        return;
    }

    let raw_addr = raw_bytes.as_ptr() as usize;
    let raw_len = raw_bytes.len();
    let act_addr = act_batch.as_ptr() as usize;
    let act_len = act_batch.len();
    let y_addr = y_batch.as_mut_ptr() as usize;
    let use_avx = has_avx512_vnni_vl();

    let chunk_mult = if rows <= 1024 { 4 } else { 8 };
    let target_chunks = pool.num_threads().max(1) * chunk_mult;
    let chunk_rows = (((rows + target_chunks - 1) / target_chunks).max(4) + 3) & !3;
    pool.ensure_caller_pinned();
    pool.parallel_for_dynamic(rows, chunk_rows, move |r_start, r_end| {
        let raw = unsafe { std::slice::from_raw_parts(raw_addr as *const u8, raw_len) };
        let act = unsafe { std::slice::from_raw_parts(act_addr as *const QuantActBlockK256, act_len) };
        dispatch_disjoint_strided_rows(
            raw,
            row_bytes,
            rows,
            r_start,
            r_end,
            batch_size,
            y_addr,
            |sub_raw, n_r, y_tile| {
                if use_avx {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        ggml_q4_k_rows_avx512_vnni(sub_raw, 0, n_r, n_r, nblk, act, batch_size, y_tile);
                        return;
                    }
                }
                ggml_q4_k_rows_scalar(sub_raw, 0, n_r, n_r, nblk, act, batch_size, y_tile);
            },
        );
    });
}

fn ggml_q4_k_rows_scalar(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    rows: usize,
    nblk: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    let row_bytes = nblk * GGML_Q4_K_BYTES;
    for r in r_start..r_end {
        let r_ptr = &raw_bytes[r * row_bytes..(r + 1) * row_bytes];
        let mut t0 = 0usize;
        while t0 < batch_size {
            let tc = (batch_size - t0).min(BATCH_TILE);
            let mut acc = [0.0f32; BATCH_TILE];
            for b in 0..nblk {
                let blk = &r_ptr[b * GGML_Q4_K_BYTES..(b + 1) * GGML_Q4_K_BYTES];
                let d = read_f16_le(blk, 0);
                let dmin = read_f16_le(blk, 2);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut sc = [0i32; 8];
                let mut mn = [0i32; 8];
                for is in 0..8 {
                    let (s, m) = get_scale_min_k4(is, scales);
                    sc[is] = s as i32;
                    mn[is] = m as i32;
                }
                for ti in 0..tc {
                    let ab = &act_batch[(t0 + ti) * nblk + b];
                    let mut sum_pos = 0i32;
                    let mut sum_min = 0i32;
                    for chunk in 0..4 {
                        let qc = &qs[chunk * 32..(chunk + 1) * 32];
                        let is0 = chunk * 2;
                        let is1 = is0 + 1;
                        let a_lo = &ab.qs[chunk * 64..chunk * 64 + 32];
                        let a_hi = &ab.qs[chunk * 64 + 32..chunk * 64 + 64];
                        let mut d0 = 0i32;
                        let mut d1 = 0i32;
                        for l in 0..32 {
                            d0 += ((qc[l] & 0x0F) as i32) * (a_lo[l] as i32);
                            d1 += ((qc[l] >> 4) as i32) * (a_hi[l] as i32);
                        }
                        sum_pos += sc[is0] * d0 + sc[is1] * d1;
                        sum_min += mn[is0] * (ab.bsums[is0 * 2] as i32 + ab.bsums[is0 * 2 + 1] as i32)
                            + mn[is1] * (ab.bsums[is1 * 2] as i32 + ab.bsums[is1 * 2 + 1] as i32);
                    }
                    acc[ti] += ab.d * (d * (sum_pos as f32) - dmin * (sum_min as f32));
                }
            }
            for ti in 0..tc {
                y_batch[(t0 + ti) * rows + r] = acc[ti];
            }
            t0 += tc;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q4_k_load_block_512(
    blk_ptr: *const u8,
) -> (
    f32,
    f32,
    [std::arch::x86_64::__m512i; 4],
    [std::arch::x86_64::__m512i; 4],
    [i32; 8],
) {
    use std::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let d = read_f16_le_hw(blk_ptr);
    let dmin = read_f16_le_hw(blk_ptr.add(2));
    let scales = std::slice::from_raw_parts(blk_ptr.add(4), 12);
    let qs_ptr = blk_ptr.add(16);

    let mut sc = [0i32; 8];
    let mut mn = [0i32; 8];
    for is in 0..8 {
        let (s, m) = get_scale_min_k4(is, scales);
        sc[is] = s as i32;
        mn[is] = m as i32;
    }

    let mut u512 = [_mm512_setzero_si512(); 4];
    let mut sc512 = [_mm512_setzero_si512(); 4];
    for c in 0..4 {
        let raw_q = _mm256_loadu_si256(qs_ptr.add(c * 32) as *const __m256i);
        let u_lo = _mm256_and_si256(raw_q, mask_lo);
        let u_hi = _mm256_and_si256(_mm256_srli_epi16(raw_q, 4), mask_lo);
        u512[c] = _mm512_inserti64x4(_mm512_castsi256_si512(u_lo), u_hi, 1);
        sc512[c] = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set1_epi32(sc[c * 2])),
            _mm256_set1_epi32(sc[c * 2 + 1]),
            1,
        );
    }
    (d, dmin, u512, sc512, mn)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q4_k_1row_k_tile<const K: usize>(
    r_base: *const u8,
    nblk: usize,
    rows: usize,
    r: usize,
    act_batch: &[QuantActBlockK256],
    t_base: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let mut acc_ps = [_mm512_setzero_ps(); K];
    let mut acc_bias = [0.0f32; K];

    for b in 0..nblk {
        if b + 2 < nblk {
            _mm_prefetch(r_base.add((b + 2) * GGML_Q4_K_BYTES) as *const i8, _MM_HINT_T0);
        }
        let (d, dmin, u512, sc512, mn) = q4_k_load_block_512(r_base.add(b * GGML_Q4_K_BYTES));
        for kt in 0..K {
            let ab = act_batch.get_unchecked((t_base + kt) * nblk + b);
            let aq_ptr = ab.qs.as_ptr();
            let mut pos = zero;
            for c in 0..4 {
                let a512 = _mm512_loadu_si512(aq_ptr.add(c * 64) as *const __m512i);
                let p = _mm512_dpbusd_epi32(zero, u512[c], a512);
                pos = _mm512_add_epi32(pos, _mm512_mullo_epi32(p, sc512[c]));
            }
            let mut sum_min = 0i32;
            for is in 0..8 {
                sum_min += mn[is] * (ab.bsums[is * 2] as i32 + ab.bsums[is * 2 + 1] as i32);
            }
            acc_ps[kt] = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(pos),
                _mm512_set1_ps(d * ab.d),
                acc_ps[kt],
            );
            acc_bias[kt] -= (dmin * ab.d) * (sum_min as f32);
        }
    }
    for kt in 0..K {
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r) =
            _mm512_reduce_add_ps(acc_ps[kt]) + acc_bias[kt];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q4_k_2rows_gemv(
    r0_base: *const u8,
    r1_base: *const u8,
    nblk: usize,
    rows: usize,
    r0: usize,
    act_batch: &[QuantActBlockK256],
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut bias0 = 0.0f32;
    let mut bias1 = 0.0f32;

    for b in 0..nblk {
        if b + 2 < nblk {
            _mm_prefetch(r0_base.add((b + 2) * GGML_Q4_K_BYTES) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add((b + 2) * GGML_Q4_K_BYTES) as *const i8, _MM_HINT_T0);
        }
        let ab = act_batch.get_unchecked(b);
        let aq_ptr = ab.qs.as_ptr();
        let a0 = _mm512_loadu_si512(aq_ptr as *const __m512i);
        let a1 = _mm512_loadu_si512(aq_ptr.add(64) as *const __m512i);
        let a2 = _mm512_loadu_si512(aq_ptr.add(128) as *const __m512i);
        let a3 = _mm512_loadu_si512(aq_ptr.add(192) as *const __m512i);
        let bs = [
            ab.bsums[0] as i32 + ab.bsums[1] as i32,
            ab.bsums[2] as i32 + ab.bsums[3] as i32,
            ab.bsums[4] as i32 + ab.bsums[5] as i32,
            ab.bsums[6] as i32 + ab.bsums[7] as i32,
            ab.bsums[8] as i32 + ab.bsums[9] as i32,
            ab.bsums[10] as i32 + ab.bsums[11] as i32,
            ab.bsums[12] as i32 + ab.bsums[13] as i32,
            ab.bsums[14] as i32 + ab.bsums[15] as i32,
        ];

        let (d0, dmin0, u0, sc0, mn0) = q4_k_load_block_512(r0_base.add(b * GGML_Q4_K_BYTES));
        let mut pos0 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[0], a0), sc0[0]);
        pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[1], a1), sc0[1]));
        pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[2], a2), sc0[2]));
        pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[3], a3), sc0[3]));
        let mut sm0 = 0i32;
        for is in 0..8 {
            sm0 += mn0[is] * bs[is];
        }
        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos0), _mm512_set1_ps(d0 * ab.d), acc0);
        bias0 -= (dmin0 * ab.d) * (sm0 as f32);

        let (d1, dmin1, u1, sc1, mn1) = q4_k_load_block_512(r1_base.add(b * GGML_Q4_K_BYTES));
        let mut pos1 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[0], a0), sc1[0]);
        pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[1], a1), sc1[1]));
        pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[2], a2), sc1[2]));
        pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[3], a3), sc1[3]));
        let mut sm1 = 0i32;
        for is in 0..8 {
            sm1 += mn1[is] * bs[is];
        }
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos1), _mm512_set1_ps(d1 * ab.d), acc1);
        bias1 -= (dmin1 * ab.d) * (sm1 as f32);
    }
    *y_batch.get_unchecked_mut(r0) = _mm512_reduce_add_ps(acc0) + bias0;
    *y_batch.get_unchecked_mut(r0 + 1) = _mm512_reduce_add_ps(acc1) + bias1;
    let _ = rows;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q4_k_4rows_gemv(
    r0_base: *const u8,
    row_bytes: usize,
    nblk: usize,
    r0: usize,
    act_batch: &[QuantActBlockK256],
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let r1_base = r0_base.add(row_bytes);
    let r2_base = r1_base.add(row_bytes);
    let r3_base = r2_base.add(row_bytes);
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut bias0 = 0.0f32;
    let mut bias1 = 0.0f32;
    let mut bias2 = 0.0f32;
    let mut bias3 = 0.0f32;

    for b in 0..nblk {
        if b + 2 < nblk {
            let off = (b + 2) * GGML_Q4_K_BYTES;
            _mm_prefetch(r0_base.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r2_base.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r3_base.add(off) as *const i8, _MM_HINT_T0);
        }
        let ab = act_batch.get_unchecked(b);
        let aq_ptr = ab.qs.as_ptr();
        let a0 = _mm512_loadu_si512(aq_ptr as *const __m512i);
        let a1 = _mm512_loadu_si512(aq_ptr.add(64) as *const __m512i);
        let a2 = _mm512_loadu_si512(aq_ptr.add(128) as *const __m512i);
        let a3 = _mm512_loadu_si512(aq_ptr.add(192) as *const __m512i);
        let bs = [
            ab.bsums[0] as i32 + ab.bsums[1] as i32,
            ab.bsums[2] as i32 + ab.bsums[3] as i32,
            ab.bsums[4] as i32 + ab.bsums[5] as i32,
            ab.bsums[6] as i32 + ab.bsums[7] as i32,
            ab.bsums[8] as i32 + ab.bsums[9] as i32,
            ab.bsums[10] as i32 + ab.bsums[11] as i32,
            ab.bsums[12] as i32 + ab.bsums[13] as i32,
            ab.bsums[14] as i32 + ab.bsums[15] as i32,
        ];
        macro_rules! eval_row {
            ($rb:expr, $acc:expr, $bias:expr) => {{
                let (d, dmin, u, sc, mn) = q4_k_load_block_512($rb.add(b * GGML_Q4_K_BYTES));
                let mut pos = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u[0], a0), sc[0]);
                pos = _mm512_add_epi32(pos, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u[1], a1), sc[1]));
                pos = _mm512_add_epi32(pos, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u[2], a2), sc[2]));
                pos = _mm512_add_epi32(pos, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u[3], a3), sc[3]));
                let mut sm = 0i32;
                for is in 0..8 {
                    sm += mn[is] * bs[is];
                }
                $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos), _mm512_set1_ps(d * ab.d), $acc);
                $bias -= (dmin * ab.d) * (sm as f32);
            }};
        }
        eval_row!(r0_base, acc0, bias0);
        eval_row!(r1_base, acc1, bias1);
        eval_row!(r2_base, acc2, bias2);
        eval_row!(r3_base, acc3, bias3);
    }
    let sum4 = _mm_add_ps(
        crate::simd_ops::hsum4_avx512(acc0, acc1, acc2, acc3),
        _mm_set_ps(bias3, bias2, bias1, bias0),
    );
    _mm_storeu_ps(y_batch.as_mut_ptr().add(r0), sum4);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q4_k_2rows_k_tile<const K: usize>(
    r0_base: *const u8,
    row_bytes: usize,
    nblk: usize,
    rows: usize,
    r0: usize,
    act_batch: &[QuantActBlockK256],
    t_base: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let r1_base = r0_base.add(row_bytes);
    let mut acc0 = [_mm512_setzero_ps(); K];
    let mut acc1 = [_mm512_setzero_ps(); K];
    let mut bias0 = [0.0f32; K];
    let mut bias1 = [0.0f32; K];

    for b in 0..nblk {
        if b + 2 < nblk {
            let off = (b + 2) * GGML_Q4_K_BYTES;
            _mm_prefetch(r0_base.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add(off) as *const i8, _MM_HINT_T0);
        }
        let (d0, dmin0, u0, sc0, mn0) = q4_k_load_block_512(r0_base.add(b * GGML_Q4_K_BYTES));
        let (d1, dmin1, u1, sc1, mn1) = q4_k_load_block_512(r1_base.add(b * GGML_Q4_K_BYTES));
        for kt in 0..K {
            let ab = act_batch.get_unchecked((t_base + kt) * nblk + b);
            let aq_ptr = ab.qs.as_ptr();
            let a0 = _mm512_loadu_si512(aq_ptr as *const __m512i);
            let a1 = _mm512_loadu_si512(aq_ptr.add(64) as *const __m512i);
            let a2 = _mm512_loadu_si512(aq_ptr.add(128) as *const __m512i);
            let a3 = _mm512_loadu_si512(aq_ptr.add(192) as *const __m512i);

            let mut pos0 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[0], a0), sc0[0]);
            pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[1], a1), sc0[1]));
            pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[2], a2), sc0[2]));
            pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[3], a3), sc0[3]));

            let mut pos1 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[0], a0), sc1[0]);
            pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[1], a1), sc1[1]));
            pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[2], a2), sc1[2]));
            pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[3], a3), sc1[3]));

            let mut sm0 = 0i32;
            let mut sm1 = 0i32;
            for is in 0..8 {
                let bsum = ab.bsums[is * 2] as i32 + ab.bsums[is * 2 + 1] as i32;
                sm0 += mn0[is] * bsum;
                sm1 += mn1[is] * bsum;
            }
            acc0[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos0), _mm512_set1_ps(d0 * ab.d), acc0[kt]);
            acc1[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos1), _mm512_set1_ps(d1 * ab.d), acc1[kt]);
            bias0[kt] -= (dmin0 * ab.d) * (sm0 as f32);
            bias1[kt] -= (dmin1 * ab.d) * (sm1 as f32);
        }
    }
    for kt in 0..K {
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r0) =
            _mm512_reduce_add_ps(acc0[kt]) + bias0[kt];
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r0 + 1) =
            _mm512_reduce_add_ps(acc1[kt]) + bias1[kt];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn ggml_q4_k_rows_avx512_vnni(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    rows: usize,
    nblk: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    let row_bytes = nblk * GGML_Q4_K_BYTES;
    if batch_size == 1 {
        let mut r = r_start;
        while r + 4 <= r_end {
            q4_k_4rows_gemv(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, r, act_batch, y_batch);
            r += 4;
        }
        while r + 2 <= r_end {
            let r0 = raw_bytes.as_ptr().add(r * row_bytes);
            q4_k_2rows_gemv(r0, r0.add(row_bytes), nblk, rows, r, act_batch, y_batch);
            r += 2;
        }
        if r < r_end {
            let r0 = raw_bytes.as_ptr().add(r * row_bytes);
            q4_k_1row_k_tile::<1>(r0, nblk, rows, r, act_batch, 0, y_batch);
        }
        return;
    }

    const ROW_BLK: usize = 64;
    let mut r_blk = r_start;
    while r_blk < r_end {
        let blk_end = (r_blk + ROW_BLK).min(r_end);
        let mut t_base = 0usize;
        while t_base < batch_size {
            let rem = batch_size - t_base;
            let k_tile = if rem >= 8 { 8 } else { rem.min(4) };
            let mut r = r_blk;
            match k_tile {
                8 => {
                    while r < blk_end {
                        let rb = raw_bytes.as_ptr().add(r * row_bytes);
                        q4_k_1row_k_tile::<8>(rb, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 1;
                    }
                }
                4 => {
                    while r + 2 <= blk_end {
                        q4_k_2rows_k_tile::<4>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 2;
                    }
                    if r < blk_end {
                        q4_k_1row_k_tile::<4>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                    }
                }
                3 => {
                    // 1-row x K-token tiles keep the dequantized block in registers (2-row tiles spill).
                    while r < blk_end {
                        q4_k_1row_k_tile::<3>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                        r += 1;
                    }
                }
                2 => {
                    // 1-row x K-token tiles keep the dequantized block in registers (2-row tiles spill).
                    while r < blk_end {
                        q4_k_1row_k_tile::<2>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                        r += 1;
                    }
                }
                _ => {
                    while r + 4 <= blk_end {
                        q4_k_4rows_gemv(
                            raw_bytes.as_ptr().add(r * row_bytes),
                            row_bytes,
                            nblk,
                            r,
                            &act_batch[t_base * nblk..],
                            &mut y_batch[t_base * rows..],
                        );
                        r += 4;
                    }
                    while r < blk_end {
                        q4_k_1row_k_tile::<1>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                        r += 1;
                    }
                }
            }
            t_base += k_tile;
        }
        r_blk = blk_end;
    }
}

// ---------------------------------------------------------------------------
// Q5_K Batched GEMM
// ---------------------------------------------------------------------------

pub fn ggml_q5_k_batched_gemm_st(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    if rows == 0 || batch_size == 0 {
        return;
    }
    assert_eq!(cols % GGML_QK_K, 0, "Q5_K cols must be multiple of 256");
    let nblk = cols / GGML_QK_K;
    let row_bytes = nblk * GGML_Q5_K_BYTES;
    assert!(raw_bytes.len() >= rows * row_bytes);
    assert!(act_batch.len() >= batch_size * nblk);
    assert!(y_batch.len() >= batch_size * rows);

    if has_avx512_vnni_vl() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            ggml_q5_k_rows_avx512_vnni(raw_bytes, 0, rows, rows, nblk, act_batch, batch_size, y_batch);
            return;
        }
    }
    ggml_q5_k_rows_scalar(raw_bytes, 0, rows, rows, nblk, act_batch, batch_size, y_batch);
}

pub fn ggml_q5_k_batched_gemm(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    if rows == 0 || batch_size == 0 {
        return;
    }
    assert_eq!(cols % GGML_QK_K, 0, "Q5_K cols must be multiple of 256");
    let nblk = cols / GGML_QK_K;
    let row_bytes = nblk * GGML_Q5_K_BYTES;
    assert!(raw_bytes.len() >= rows * row_bytes);
    assert!(act_batch.len() >= batch_size * nblk);
    assert!(y_batch.len() >= batch_size * rows);

    if pool.num_threads() <= 1 || rows * cols * batch_size < 65_536 {
        ggml_q5_k_batched_gemm_st(raw_bytes, rows, cols, act_batch, batch_size, y_batch);
        return;
    }

    let raw_addr = raw_bytes.as_ptr() as usize;
    let raw_len = raw_bytes.len();
    let act_addr = act_batch.as_ptr() as usize;
    let act_len = act_batch.len();
    let y_addr = y_batch.as_mut_ptr() as usize;
    let use_avx = has_avx512_vnni_vl();

    let chunk_mult = if rows <= 1024 { 4 } else { 8 };
    let target_chunks = pool.num_threads().max(1) * chunk_mult;
    let chunk_rows = (((rows + target_chunks - 1) / target_chunks).max(4) + 3) & !3;
    pool.ensure_caller_pinned();
    pool.parallel_for_dynamic(rows, chunk_rows, move |r_start, r_end| {
        let raw = unsafe { std::slice::from_raw_parts(raw_addr as *const u8, raw_len) };
        let act = unsafe { std::slice::from_raw_parts(act_addr as *const QuantActBlockK256, act_len) };
        dispatch_disjoint_strided_rows(
            raw,
            row_bytes,
            rows,
            r_start,
            r_end,
            batch_size,
            y_addr,
            |sub_raw, n_r, y_tile| {
                if use_avx {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        ggml_q5_k_rows_avx512_vnni(sub_raw, 0, n_r, n_r, nblk, act, batch_size, y_tile);
                        return;
                    }
                }
                ggml_q5_k_rows_scalar(sub_raw, 0, n_r, n_r, nblk, act, batch_size, y_tile);
            },
        );
    });
}

fn ggml_q5_k_rows_scalar(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    rows: usize,
    nblk: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    let row_bytes = nblk * GGML_Q5_K_BYTES;
    for r in r_start..r_end {
        let r_ptr = &raw_bytes[r * row_bytes..(r + 1) * row_bytes];
        let mut t0 = 0usize;
        while t0 < batch_size {
            let tc = (batch_size - t0).min(BATCH_TILE);
            let mut acc = [0.0f32; BATCH_TILE];
            for b in 0..nblk {
                let blk = &r_ptr[b * GGML_Q5_K_BYTES..(b + 1) * GGML_Q5_K_BYTES];
                let d = read_f16_le(blk, 0);
                let dmin = read_f16_le(blk, 2);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut sc = [0i32; 8];
                let mut mn = [0i32; 8];
                for is in 0..8 {
                    let (s, m) = get_scale_min_k4(is, scales);
                    sc[is] = s as i32;
                    mn[is] = m as i32;
                }
                for ti in 0..tc {
                    let ab = &act_batch[(t0 + ti) * nblk + b];
                    let mut sum_pos = 0i32;
                    let mut sum_min = 0i32;
                    for chunk in 0..4 {
                        let qc = &qs[chunk * 32..(chunk + 1) * 32];
                        let is0 = chunk * 2;
                        let is1 = is0 + 1;
                        let u1 = 1u8 << is0;
                        let u2 = 1u8 << is1;
                        let a_lo = &ab.qs[chunk * 64..chunk * 64 + 32];
                        let a_hi = &ab.qs[chunk * 64 + 32..chunk * 64 + 64];
                        let mut d0 = 0i32;
                        let mut d1 = 0i32;
                        for l in 0..32 {
                            let q0 = (qc[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                            let q1 = (qc[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                            d0 += (q0 as i32) * (a_lo[l] as i32);
                            d1 += (q1 as i32) * (a_hi[l] as i32);
                        }
                        sum_pos += sc[is0] * d0 + sc[is1] * d1;
                        sum_min += mn[is0] * (ab.bsums[is0 * 2] as i32 + ab.bsums[is0 * 2 + 1] as i32)
                            + mn[is1] * (ab.bsums[is1 * 2] as i32 + ab.bsums[is1 * 2 + 1] as i32);
                    }
                    acc[ti] += ab.d * (d * (sum_pos as f32) - dmin * (sum_min as f32));
                }
            }
            for ti in 0..tc {
                y_batch[(t0 + ti) * rows + r] = acc[ti];
            }
            t0 += tc;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q5_k_load_block_512(
    blk_ptr: *const u8,
) -> (
    f32,
    f32,
    [std::arch::x86_64::__m512i; 4],
    [std::arch::x86_64::__m512i; 4],
    [i32; 8],
) {
    use std::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let bit_16 = _mm256_set1_epi8(0x10);
    let d = read_f16_le_hw(blk_ptr);
    let dmin = read_f16_le_hw(blk_ptr.add(2));
    let scales = std::slice::from_raw_parts(blk_ptr.add(4), 12);
    let qh_vec = _mm256_loadu_si256(blk_ptr.add(16) as *const __m256i);
    let qs_ptr = blk_ptr.add(48);

    let mut sc = [0i32; 8];
    let mut mn = [0i32; 8];
    for is in 0..8 {
        let (s, m) = get_scale_min_k4(is, scales);
        sc[is] = s as i32;
        mn[is] = m as i32;
    }

    let mut u512 = [_mm512_setzero_si512(); 4];
    let mut sc512 = [_mm512_setzero_si512(); 4];
    for c in 0..4 {
        let raw_q = _mm256_loadu_si256(qs_ptr.add(c * 32) as *const __m256i);
        let u1 = _mm256_set1_epi8((1u8 << (c * 2)) as i8);
        let u2 = _mm256_set1_epi8((1u8 << (c * 2 + 1)) as i8);
        let h1 = _mm256_and_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, u1), u1),
            bit_16,
        );
        let h2 = _mm256_and_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(qh_vec, u2), u2),
            bit_16,
        );
        let u_lo = _mm256_or_si256(_mm256_and_si256(raw_q, mask_lo), h1);
        let u_hi = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(raw_q, 4), mask_lo),
            h2,
        );
        u512[c] = _mm512_inserti64x4(_mm512_castsi256_si512(u_lo), u_hi, 1);
        sc512[c] = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_set1_epi32(sc[c * 2])),
            _mm256_set1_epi32(sc[c * 2 + 1]),
            1,
        );
    }
    (d, dmin, u512, sc512, mn)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q5_k_1row_k_tile<const K: usize>(
    r_base: *const u8,
    nblk: usize,
    rows: usize,
    r: usize,
    act_batch: &[QuantActBlockK256],
    t_base: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let mut acc_ps = [_mm512_setzero_ps(); K];
    let mut acc_bias = [0.0f32; K];

    for b in 0..nblk {
        if b + 2 < nblk {
            _mm_prefetch(r_base.add((b + 2) * GGML_Q5_K_BYTES) as *const i8, _MM_HINT_T0);
        }
        let (d, dmin, u512, sc512, mn) = q5_k_load_block_512(r_base.add(b * GGML_Q5_K_BYTES));
        for kt in 0..K {
            let ab = act_batch.get_unchecked((t_base + kt) * nblk + b);
            let aq_ptr = ab.qs.as_ptr();
            let mut pos = zero;
            for c in 0..4 {
                let a512 = _mm512_loadu_si512(aq_ptr.add(c * 64) as *const __m512i);
                let p = _mm512_dpbusd_epi32(zero, u512[c], a512);
                pos = _mm512_add_epi32(pos, _mm512_mullo_epi32(p, sc512[c]));
            }
            let mut sum_min = 0i32;
            for is in 0..8 {
                sum_min += mn[is] * (ab.bsums[is * 2] as i32 + ab.bsums[is * 2 + 1] as i32);
            }
            acc_ps[kt] = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(pos),
                _mm512_set1_ps(d * ab.d),
                acc_ps[kt],
            );
            acc_bias[kt] -= (dmin * ab.d) * (sum_min as f32);
        }
    }
    for kt in 0..K {
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r) =
            _mm512_reduce_add_ps(acc_ps[kt]) + acc_bias[kt];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q5_k_2rows_gemv(
    r0_base: *const u8,
    r1_base: *const u8,
    nblk: usize,
    rows: usize,
    r0: usize,
    act_batch: &[QuantActBlockK256],
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut bias0 = 0.0f32;
    let mut bias1 = 0.0f32;

    for b in 0..nblk {
        if b + 2 < nblk {
            _mm_prefetch(r0_base.add((b + 2) * GGML_Q5_K_BYTES) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add((b + 2) * GGML_Q5_K_BYTES) as *const i8, _MM_HINT_T0);
        }
        let ab = act_batch.get_unchecked(b);
        let aq_ptr = ab.qs.as_ptr();
        let a0 = _mm512_loadu_si512(aq_ptr as *const __m512i);
        let a1 = _mm512_loadu_si512(aq_ptr.add(64) as *const __m512i);
        let a2 = _mm512_loadu_si512(aq_ptr.add(128) as *const __m512i);
        let a3 = _mm512_loadu_si512(aq_ptr.add(192) as *const __m512i);
        let bs = [
            ab.bsums[0] as i32 + ab.bsums[1] as i32,
            ab.bsums[2] as i32 + ab.bsums[3] as i32,
            ab.bsums[4] as i32 + ab.bsums[5] as i32,
            ab.bsums[6] as i32 + ab.bsums[7] as i32,
            ab.bsums[8] as i32 + ab.bsums[9] as i32,
            ab.bsums[10] as i32 + ab.bsums[11] as i32,
            ab.bsums[12] as i32 + ab.bsums[13] as i32,
            ab.bsums[14] as i32 + ab.bsums[15] as i32,
        ];

        let (d0, dmin0, u0, sc0, mn0) = q5_k_load_block_512(r0_base.add(b * GGML_Q5_K_BYTES));
        let mut pos0 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[0], a0), sc0[0]);
        pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[1], a1), sc0[1]));
        pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[2], a2), sc0[2]));
        pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[3], a3), sc0[3]));
        let mut sm0 = 0i32;
        for is in 0..8 {
            sm0 += mn0[is] * bs[is];
        }
        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos0), _mm512_set1_ps(d0 * ab.d), acc0);
        bias0 -= (dmin0 * ab.d) * (sm0 as f32);

        let (d1, dmin1, u1, sc1, mn1) = q5_k_load_block_512(r1_base.add(b * GGML_Q5_K_BYTES));
        let mut pos1 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[0], a0), sc1[0]);
        pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[1], a1), sc1[1]));
        pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[2], a2), sc1[2]));
        pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[3], a3), sc1[3]));
        let mut sm1 = 0i32;
        for is in 0..8 {
            sm1 += mn1[is] * bs[is];
        }
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos1), _mm512_set1_ps(d1 * ab.d), acc1);
        bias1 -= (dmin1 * ab.d) * (sm1 as f32);
    }
    *y_batch.get_unchecked_mut(r0) = _mm512_reduce_add_ps(acc0) + bias0;
    *y_batch.get_unchecked_mut(r0 + 1) = _mm512_reduce_add_ps(acc1) + bias1;
    let _ = rows;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q5_k_4rows_gemv(
    r0_base: *const u8,
    row_bytes: usize,
    nblk: usize,
    r0: usize,
    act_batch: &[QuantActBlockK256],
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let r1_base = r0_base.add(row_bytes);
    let r2_base = r1_base.add(row_bytes);
    let r3_base = r2_base.add(row_bytes);
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut bias0 = 0.0f32;
    let mut bias1 = 0.0f32;
    let mut bias2 = 0.0f32;
    let mut bias3 = 0.0f32;

    for b in 0..nblk {
        if b + 2 < nblk {
            let off = (b + 2) * GGML_Q5_K_BYTES;
            _mm_prefetch(r0_base.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r2_base.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r3_base.add(off) as *const i8, _MM_HINT_T0);
        }
        let ab = act_batch.get_unchecked(b);
        let aq_ptr = ab.qs.as_ptr();
        let a0 = _mm512_loadu_si512(aq_ptr as *const __m512i);
        let a1 = _mm512_loadu_si512(aq_ptr.add(64) as *const __m512i);
        let a2 = _mm512_loadu_si512(aq_ptr.add(128) as *const __m512i);
        let a3 = _mm512_loadu_si512(aq_ptr.add(192) as *const __m512i);
        let bs = [
            ab.bsums[0] as i32 + ab.bsums[1] as i32,
            ab.bsums[2] as i32 + ab.bsums[3] as i32,
            ab.bsums[4] as i32 + ab.bsums[5] as i32,
            ab.bsums[6] as i32 + ab.bsums[7] as i32,
            ab.bsums[8] as i32 + ab.bsums[9] as i32,
            ab.bsums[10] as i32 + ab.bsums[11] as i32,
            ab.bsums[12] as i32 + ab.bsums[13] as i32,
            ab.bsums[14] as i32 + ab.bsums[15] as i32,
        ];
        macro_rules! eval_row {
            ($rb:expr, $acc:expr, $bias:expr) => {{
                let (d, dmin, u, sc, mn) = q5_k_load_block_512($rb.add(b * GGML_Q5_K_BYTES));
                let mut pos = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u[0], a0), sc[0]);
                pos = _mm512_add_epi32(pos, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u[1], a1), sc[1]));
                pos = _mm512_add_epi32(pos, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u[2], a2), sc[2]));
                pos = _mm512_add_epi32(pos, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u[3], a3), sc[3]));
                let mut sm = 0i32;
                for is in 0..8 {
                    sm += mn[is] * bs[is];
                }
                $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos), _mm512_set1_ps(d * ab.d), $acc);
                $bias -= (dmin * ab.d) * (sm as f32);
            }};
        }
        eval_row!(r0_base, acc0, bias0);
        eval_row!(r1_base, acc1, bias1);
        eval_row!(r2_base, acc2, bias2);
        eval_row!(r3_base, acc3, bias3);
    }
    let sum4 = _mm_add_ps(
        crate::simd_ops::hsum4_avx512(acc0, acc1, acc2, acc3),
        _mm_set_ps(bias3, bias2, bias1, bias0),
    );
    _mm_storeu_ps(y_batch.as_mut_ptr().add(r0), sum4);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q5_k_2rows_k_tile<const K: usize>(
    r0_base: *const u8,
    row_bytes: usize,
    nblk: usize,
    rows: usize,
    r0: usize,
    act_batch: &[QuantActBlockK256],
    t_base: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let r1_base = r0_base.add(row_bytes);
    let mut acc0 = [_mm512_setzero_ps(); K];
    let mut acc1 = [_mm512_setzero_ps(); K];
    let mut bias0 = [0.0f32; K];
    let mut bias1 = [0.0f32; K];

    for b in 0..nblk {
        if b + 2 < nblk {
            let off = (b + 2) * GGML_Q5_K_BYTES;
            _mm_prefetch(r0_base.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add(off) as *const i8, _MM_HINT_T0);
        }
        let (d0, dmin0, u0, sc0, mn0) = q5_k_load_block_512(r0_base.add(b * GGML_Q5_K_BYTES));
        let (d1, dmin1, u1, sc1, mn1) = q5_k_load_block_512(r1_base.add(b * GGML_Q5_K_BYTES));
        for kt in 0..K {
            let ab = act_batch.get_unchecked((t_base + kt) * nblk + b);
            let aq_ptr = ab.qs.as_ptr();
            let a0 = _mm512_loadu_si512(aq_ptr as *const __m512i);
            let a1 = _mm512_loadu_si512(aq_ptr.add(64) as *const __m512i);
            let a2 = _mm512_loadu_si512(aq_ptr.add(128) as *const __m512i);
            let a3 = _mm512_loadu_si512(aq_ptr.add(192) as *const __m512i);

            let mut pos0 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[0], a0), sc0[0]);
            pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[1], a1), sc0[1]));
            pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[2], a2), sc0[2]));
            pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[3], a3), sc0[3]));

            let mut pos1 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[0], a0), sc1[0]);
            pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[1], a1), sc1[1]));
            pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[2], a2), sc1[2]));
            pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[3], a3), sc1[3]));

            let mut sm0 = 0i32;
            let mut sm1 = 0i32;
            for is in 0..8 {
                let bsum = ab.bsums[is * 2] as i32 + ab.bsums[is * 2 + 1] as i32;
                sm0 += mn0[is] * bsum;
                sm1 += mn1[is] * bsum;
            }
            acc0[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos0), _mm512_set1_ps(d0 * ab.d), acc0[kt]);
            acc1[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos1), _mm512_set1_ps(d1 * ab.d), acc1[kt]);
            bias0[kt] -= (dmin0 * ab.d) * (sm0 as f32);
            bias1[kt] -= (dmin1 * ab.d) * (sm1 as f32);
        }
    }
    for kt in 0..K {
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r0) =
            _mm512_reduce_add_ps(acc0[kt]) + bias0[kt];
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r0 + 1) =
            _mm512_reduce_add_ps(acc1[kt]) + bias1[kt];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn ggml_q5_k_rows_avx512_vnni(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    rows: usize,
    nblk: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    let row_bytes = nblk * GGML_Q5_K_BYTES;
    if batch_size == 1 {
        let mut r = r_start;
        while r + 4 <= r_end {
            q5_k_4rows_gemv(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, r, act_batch, y_batch);
            r += 4;
        }
        while r + 2 <= r_end {
            let r0 = raw_bytes.as_ptr().add(r * row_bytes);
            q5_k_2rows_gemv(r0, r0.add(row_bytes), nblk, rows, r, act_batch, y_batch);
            r += 2;
        }
        if r < r_end {
            let r0 = raw_bytes.as_ptr().add(r * row_bytes);
            q5_k_1row_k_tile::<1>(r0, nblk, rows, r, act_batch, 0, y_batch);
        }
        return;
    }

    const ROW_BLK: usize = 64;
    let mut r_blk = r_start;
    while r_blk < r_end {
        let blk_end = (r_blk + ROW_BLK).min(r_end);
        let mut t_base = 0usize;
        while t_base < batch_size {
            let rem = batch_size - t_base;
            let k_tile = if rem >= 8 { 8 } else { rem.min(4) };
            let mut r = r_blk;
            match k_tile {
                8 => {
                    while r < blk_end {
                        q5_k_1row_k_tile::<8>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                        r += 1;
                    }
                }
                4 => {
                    while r + 2 <= blk_end {
                        q5_k_2rows_k_tile::<4>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 2;
                    }
                    if r < blk_end {
                        q5_k_1row_k_tile::<4>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                    }
                }
                3 => {
                    // 1-row x K-token tiles keep the dequantized block in registers (2-row tiles spill).
                    while r < blk_end {
                        q5_k_1row_k_tile::<3>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                        r += 1;
                    }
                }
                2 => {
                    // 1-row x K-token tiles keep the dequantized block in registers (2-row tiles spill).
                    while r < blk_end {
                        q5_k_1row_k_tile::<2>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                        r += 1;
                    }
                }
                _ => {
                    while r + 4 <= blk_end {
                        q5_k_4rows_gemv(
                            raw_bytes.as_ptr().add(r * row_bytes),
                            row_bytes,
                            nblk,
                            r,
                            &act_batch[t_base * nblk..],
                            &mut y_batch[t_base * rows..],
                        );
                        r += 4;
                    }
                    while r < blk_end {
                        q5_k_1row_k_tile::<1>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                        r += 1;
                    }
                }
            }
            t_base += k_tile;
        }
        r_blk = blk_end;
    }
}

// ---------------------------------------------------------------------------
// Q6_K Batched GEMM
// ---------------------------------------------------------------------------

pub fn ggml_q6_k_batched_gemm_st(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    if rows == 0 || batch_size == 0 {
        return;
    }
    assert_eq!(cols % GGML_QK_K, 0, "Q6_K cols must be multiple of 256");
    let nblk = cols / GGML_QK_K;
    let row_bytes = nblk * GGML_Q6_K_BYTES;
    assert!(raw_bytes.len() >= rows * row_bytes);
    assert!(act_batch.len() >= batch_size * nblk);
    assert!(y_batch.len() >= batch_size * rows);

    if has_avx512_vnni_vl() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            ggml_q6_k_rows_avx512_vnni(raw_bytes, 0, rows, rows, nblk, act_batch, batch_size, y_batch);
            return;
        }
    }
    ggml_q6_k_rows_scalar(raw_bytes, 0, rows, rows, nblk, act_batch, batch_size, y_batch);
}

pub fn ggml_q6_k_batched_gemm(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    if rows == 0 || batch_size == 0 {
        return;
    }
    assert_eq!(cols % GGML_QK_K, 0, "Q6_K cols must be multiple of 256");
    let nblk = cols / GGML_QK_K;
    let row_bytes = nblk * GGML_Q6_K_BYTES;
    assert!(raw_bytes.len() >= rows * row_bytes);
    assert!(act_batch.len() >= batch_size * nblk);
    assert!(y_batch.len() >= batch_size * rows);

    if pool.num_threads() <= 1 || rows * cols * batch_size < 65_536 {
        ggml_q6_k_batched_gemm_st(raw_bytes, rows, cols, act_batch, batch_size, y_batch);
        return;
    }

    let raw_addr = raw_bytes.as_ptr() as usize;
    let raw_len = raw_bytes.len();
    let act_addr = act_batch.as_ptr() as usize;
    let act_len = act_batch.len();
    let y_addr = y_batch.as_mut_ptr() as usize;
    let use_avx = has_avx512_vnni_vl();

    let chunk_mult = if rows <= 1024 { 4 } else { 8 };
    let target_chunks = pool.num_threads().max(1) * chunk_mult;
    let chunk_rows = (((rows + target_chunks - 1) / target_chunks).max(4) + 3) & !3;
    pool.ensure_caller_pinned();
    pool.parallel_for_dynamic(rows, chunk_rows, move |r_start, r_end| {
        let raw = unsafe { std::slice::from_raw_parts(raw_addr as *const u8, raw_len) };
        let act = unsafe { std::slice::from_raw_parts(act_addr as *const QuantActBlockK256, act_len) };
        dispatch_disjoint_strided_rows(
            raw,
            row_bytes,
            rows,
            r_start,
            r_end,
            batch_size,
            y_addr,
            |sub_raw, n_r, y_tile| {
                if use_avx {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        ggml_q6_k_rows_avx512_vnni(sub_raw, 0, n_r, n_r, nblk, act, batch_size, y_tile);
                        return;
                    }
                }
                ggml_q6_k_rows_scalar(sub_raw, 0, n_r, n_r, nblk, act, batch_size, y_tile);
            },
        );
    });
}

fn ggml_q6_k_rows_scalar(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    rows: usize,
    nblk: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    let row_bytes = nblk * GGML_Q6_K_BYTES;
    for r in r_start..r_end {
        let r_ptr = &raw_bytes[r * row_bytes..(r + 1) * row_bytes];
        let mut t0 = 0usize;
        while t0 < batch_size {
            let tc = (batch_size - t0).min(BATCH_TILE);
            let mut acc = [0.0f32; BATCH_TILE];
            for b in 0..nblk {
                let blk = &r_ptr[b * GGML_Q6_K_BYTES..(b + 1) * GGML_Q6_K_BYTES];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let scales = &blk[192..208];
                let d = read_f16_le(blk, 208);
                for ti in 0..tc {
                    let ab = &act_batch[(t0 + ti) * nblk + b];
                    let mut sum_pos = 0i32;
                    let mut offset_sum = 0i32;
                    for half in 0..2 {
                        let ql_h = &ql[half * 64..];
                        let qh_h = &qh[half * 32..];
                        let sc_h = &scales[half * 8..];
                        let a_base = half * 128;
                        for g in 0..8 {
                            offset_sum += (sc_h[g] as i8 as i32) * (ab.bsums[half * 8 + g] as i32);
                        }
                        let mut p0_lo = 0i32;
                        let mut p0_hi = 0i32;
                        let mut p1_lo = 0i32;
                        let mut p1_hi = 0i32;
                        let mut p2_lo = 0i32;
                        let mut p2_hi = 0i32;
                        let mut p3_lo = 0i32;
                        let mut p3_hi = 0i32;
                        for l in 0..16 {
                            let u1 = ((ql_h[l] & 0x0F) | ((qh_h[l] & 3) << 4)) as i32;
                            let u2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i32;
                            let u3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32;
                            let u4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32;
                            p0_lo += u1 * (ab.qs[a_base + l] as i32);
                            p1_lo += u2 * (ab.qs[a_base + 32 + l] as i32);
                            p2_lo += u3 * (ab.qs[a_base + 64 + l] as i32);
                            p3_lo += u4 * (ab.qs[a_base + 96 + l] as i32);
                        }
                        for l in 16..32 {
                            let u1 = ((ql_h[l] & 0x0F) | ((qh_h[l] & 3) << 4)) as i32;
                            let u2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i32;
                            let u3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32;
                            let u4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32;
                            p0_hi += u1 * (ab.qs[a_base + l] as i32);
                            p1_hi += u2 * (ab.qs[a_base + 32 + l] as i32);
                            p2_hi += u3 * (ab.qs[a_base + 64 + l] as i32);
                            p3_hi += u4 * (ab.qs[a_base + 96 + l] as i32);
                        }
                        sum_pos += (sc_h[0] as i8 as i32) * p0_lo
                            + (sc_h[1] as i8 as i32) * p0_hi
                            + (sc_h[2] as i8 as i32) * p1_lo
                            + (sc_h[3] as i8 as i32) * p1_hi
                            + (sc_h[4] as i8 as i32) * p2_lo
                            + (sc_h[5] as i8 as i32) * p2_hi
                            + (sc_h[6] as i8 as i32) * p3_lo
                            + (sc_h[7] as i8 as i32) * p3_hi;
                    }
                    acc[ti] += d * ab.d * ((sum_pos - 32 * offset_sum) as f32);
                }
            }
            for ti in 0..tc {
                y_batch[(t0 + ti) * rows + r] = acc[ti];
            }
            t0 += tc;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q6_k_load_block_512(
    blk_ptr: *const u8,
) -> (
    f32,
    [std::arch::x86_64::__m512i; 4],
    [std::arch::x86_64::__m512i; 4],
    [i32; 16],
) {
    use std::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mask_qh = _mm256_set1_epi8(0x03);
    let ql_ptr = blk_ptr;
    let qh_ptr = blk_ptr.add(128);
    let scales = std::slice::from_raw_parts(blk_ptr.add(192), 16);
    let d = read_f16_le_hw(blk_ptr.add(208));

    let mut sc_i32 = [0i32; 16];
    for g in 0..16 {
        sc_i32[g] = scales[g] as i8 as i32;
    }

    let mut u_vecs = [_mm256_setzero_si256(); 8];
    for half in 0..2 {
        let ql0 = _mm256_loadu_si256(ql_ptr.add(half * 64) as *const __m256i);
        let ql1 = _mm256_loadu_si256(ql_ptr.add(half * 64 + 32) as *const __m256i);
        let qh = _mm256_loadu_si256(qh_ptr.add(half * 32) as *const __m256i);

        let qh0 = _mm256_slli_epi16(_mm256_and_si256(qh, mask_qh), 4);
        let qh1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), mask_qh), 4);
        let qh2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), mask_qh), 4);
        let qh3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), mask_qh), 4);

        u_vecs[half * 4] = _mm256_or_si256(_mm256_and_si256(ql0, mask_lo), qh0);
        u_vecs[half * 4 + 1] = _mm256_or_si256(_mm256_and_si256(ql1, mask_lo), qh1);
        u_vecs[half * 4 + 2] = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo),
            qh2,
        );
        u_vecs[half * 4 + 3] = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo),
            qh3,
        );
    }

    let mut u512 = [_mm512_setzero_si512(); 4];
    let mut sc512 = [_mm512_setzero_si512(); 4];
    for c in 0..4 {
        u512[c] = _mm512_inserti64x4(_mm512_castsi256_si512(u_vecs[c * 2]), u_vecs[c * 2 + 1], 1);
        let s0 = sc_i32[c * 4];
        let s1 = sc_i32[c * 4 + 1];
        let s2 = sc_i32[c * 4 + 2];
        let s3 = sc_i32[c * 4 + 3];
        sc512[c] = _mm512_set_epi32(
            s3, s3, s3, s3, s2, s2, s2, s2, s1, s1, s1, s1, s0, s0, s0, s0,
        );
    }
    (d, u512, sc512, sc_i32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q6_k_1row_k_tile<const K: usize>(
    r_base: *const u8,
    nblk: usize,
    rows: usize,
    r: usize,
    act_batch: &[QuantActBlockK256],
    t_base: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let mut acc_ps = [_mm512_setzero_ps(); K];

    for b in 0..nblk {
        if b + 2 < nblk {
            _mm_prefetch(r_base.add((b + 2) * GGML_Q6_K_BYTES) as *const i8, _MM_HINT_T0);
        }
        let (d, u512, sc512, sc_i32) = q6_k_load_block_512(r_base.add(b * GGML_Q6_K_BYTES));
        for kt in 0..K {
            let ab = act_batch.get_unchecked((t_base + kt) * nblk + b);
            let aq_ptr = ab.qs.as_ptr();
            let mut pos = zero;
            for c in 0..4 {
                let a512 = _mm512_loadu_si512(aq_ptr.add(c * 64) as *const __m512i);
                let p = _mm512_dpbusd_epi32(zero, u512[c], a512);
                pos = _mm512_add_epi32(pos, _mm512_mullo_epi32(p, sc512[c]));
            }
            let mut offset_sum = 0i32;
            for g in 0..16 {
                offset_sum += sc_i32[g] * (ab.bsums[g] as i32);
            }
            // Cancel -32 * offset_sum in exact i32 in lane 0 before converting to f32.
            pos = _mm512_add_epi32(pos, _mm512_maskz_set1_epi32(1, -32 * offset_sum));
            acc_ps[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos), _mm512_set1_ps(d * ab.d), acc_ps[kt]);
        }
    }
    for kt in 0..K {
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r) = _mm512_reduce_add_ps(acc_ps[kt]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q6_k_2rows_gemv(
    r0_base: *const u8,
    r1_base: *const u8,
    nblk: usize,
    rows: usize,
    r0: usize,
    act_batch: &[QuantActBlockK256],
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();

    for b in 0..nblk {
        if b + 2 < nblk {
            _mm_prefetch(r0_base.add((b + 2) * GGML_Q6_K_BYTES) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add((b + 2) * GGML_Q6_K_BYTES) as *const i8, _MM_HINT_T0);
        }
        let ab = act_batch.get_unchecked(b);
        let aq_ptr = ab.qs.as_ptr();
        let a0 = _mm512_loadu_si512(aq_ptr as *const __m512i);
        let a1 = _mm512_loadu_si512(aq_ptr.add(64) as *const __m512i);
        let a2 = _mm512_loadu_si512(aq_ptr.add(128) as *const __m512i);
        let a3 = _mm512_loadu_si512(aq_ptr.add(192) as *const __m512i);

        let (d0, u0, sc0, sc_i0) = q6_k_load_block_512(r0_base.add(b * GGML_Q6_K_BYTES));
        let mut pos0 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[0], a0), sc0[0]);
        pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[1], a1), sc0[1]));
        pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[2], a2), sc0[2]));
        pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[3], a3), sc0[3]));
        let mut off0 = 0i32;
        for g in 0..16 {
            off0 += sc_i0[g] * (ab.bsums[g] as i32);
        }
        pos0 = _mm512_add_epi32(pos0, _mm512_maskz_set1_epi32(1, -32 * off0));
        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos0), _mm512_set1_ps(d0 * ab.d), acc0);

        let (d1, u1, sc1, sc_i1) = q6_k_load_block_512(r1_base.add(b * GGML_Q6_K_BYTES));
        let mut pos1 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[0], a0), sc1[0]);
        pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[1], a1), sc1[1]));
        pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[2], a2), sc1[2]));
        pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[3], a3), sc1[3]));
        let mut off1 = 0i32;
        for g in 0..16 {
            off1 += sc_i1[g] * (ab.bsums[g] as i32);
        }
        pos1 = _mm512_add_epi32(pos1, _mm512_maskz_set1_epi32(1, -32 * off1));
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos1), _mm512_set1_ps(d1 * ab.d), acc1);
    }
    *y_batch.get_unchecked_mut(r0) = _mm512_reduce_add_ps(acc0);
    *y_batch.get_unchecked_mut(r0 + 1) = _mm512_reduce_add_ps(acc1);
    let _ = rows;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q6_k_4rows_gemv(
    r0_base: *const u8,
    row_bytes: usize,
    nblk: usize,
    r0: usize,
    act_batch: &[QuantActBlockK256],
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let r1_base = r0_base.add(row_bytes);
    let r2_base = r1_base.add(row_bytes);
    let r3_base = r2_base.add(row_bytes);
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    for b in 0..nblk {
        if b + 2 < nblk {
            let off = (b + 2) * GGML_Q6_K_BYTES;
            _mm_prefetch(r0_base.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r2_base.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r3_base.add(off) as *const i8, _MM_HINT_T0);
        }
        let ab = act_batch.get_unchecked(b);
        let aq_ptr = ab.qs.as_ptr();
        let a0 = _mm512_loadu_si512(aq_ptr as *const __m512i);
        let a1 = _mm512_loadu_si512(aq_ptr.add(64) as *const __m512i);
        let a2 = _mm512_loadu_si512(aq_ptr.add(128) as *const __m512i);
        let a3 = _mm512_loadu_si512(aq_ptr.add(192) as *const __m512i);
        macro_rules! eval_row {
            ($rb:expr, $acc:expr) => {{
                let (d, u, sc, sc_i) = q6_k_load_block_512($rb.add(b * GGML_Q6_K_BYTES));
                let mut pos = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u[0], a0), sc[0]);
                pos = _mm512_add_epi32(pos, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u[1], a1), sc[1]));
                pos = _mm512_add_epi32(pos, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u[2], a2), sc[2]));
                pos = _mm512_add_epi32(pos, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u[3], a3), sc[3]));
                let mut off_s = 0i32;
                for g in 0..16 {
                    off_s += sc_i[g] * (ab.bsums[g] as i32);
                }
                pos = _mm512_add_epi32(pos, _mm512_maskz_set1_epi32(1, -32 * off_s));
                $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos), _mm512_set1_ps(d * ab.d), $acc);
            }};
        }
        eval_row!(r0_base, acc0);
        eval_row!(r1_base, acc1);
        eval_row!(r2_base, acc2);
        eval_row!(r3_base, acc3);
    }
    _mm_storeu_ps(
        y_batch.as_mut_ptr().add(r0),
        crate::simd_ops::hsum4_avx512(acc0, acc1, acc2, acc3),
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q6_k_2rows_k_tile<const K: usize>(
    r0_base: *const u8,
    row_bytes: usize,
    nblk: usize,
    rows: usize,
    r0: usize,
    act_batch: &[QuantActBlockK256],
    t_base: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let r1_base = r0_base.add(row_bytes);
    let mut acc0 = [_mm512_setzero_ps(); K];
    let mut acc1 = [_mm512_setzero_ps(); K];

    for b in 0..nblk {
        if b + 2 < nblk {
            let off = (b + 2) * GGML_Q6_K_BYTES;
            _mm_prefetch(r0_base.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add(off) as *const i8, _MM_HINT_T0);
        }
        let (d0, u0, sc0, sc_i0) = q6_k_load_block_512(r0_base.add(b * GGML_Q6_K_BYTES));
        let (d1, u1, sc1, sc_i1) = q6_k_load_block_512(r1_base.add(b * GGML_Q6_K_BYTES));
        for kt in 0..K {
            let ab = act_batch.get_unchecked((t_base + kt) * nblk + b);
            let aq_ptr = ab.qs.as_ptr();
            let a0 = _mm512_loadu_si512(aq_ptr as *const __m512i);
            let a1 = _mm512_loadu_si512(aq_ptr.add(64) as *const __m512i);
            let a2 = _mm512_loadu_si512(aq_ptr.add(128) as *const __m512i);
            let a3 = _mm512_loadu_si512(aq_ptr.add(192) as *const __m512i);

            let mut pos0 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[0], a0), sc0[0]);
            pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[1], a1), sc0[1]));
            pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[2], a2), sc0[2]));
            pos0 = _mm512_add_epi32(pos0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u0[3], a3), sc0[3]));

            let mut pos1 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[0], a0), sc1[0]);
            pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[1], a1), sc1[1]));
            pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[2], a2), sc1[2]));
            pos1 = _mm512_add_epi32(pos1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, u1[3], a3), sc1[3]));

            let mut off0 = 0i32;
            let mut off1 = 0i32;
            for g in 0..16 {
                let bs = ab.bsums[g] as i32;
                off0 += sc_i0[g] * bs;
                off1 += sc_i1[g] * bs;
            }
            pos0 = _mm512_add_epi32(pos0, _mm512_maskz_set1_epi32(1, -32 * off0));
            pos1 = _mm512_add_epi32(pos1, _mm512_maskz_set1_epi32(1, -32 * off1));
            acc0[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos0), _mm512_set1_ps(d0 * ab.d), acc0[kt]);
            acc1[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pos1), _mm512_set1_ps(d1 * ab.d), acc1[kt]);
        }
    }
    for kt in 0..K {
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r0) = _mm512_reduce_add_ps(acc0[kt]);
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r0 + 1) = _mm512_reduce_add_ps(acc1[kt]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn ggml_q6_k_rows_avx512_vnni(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    rows: usize,
    nblk: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    let row_bytes = nblk * GGML_Q6_K_BYTES;
    if batch_size == 1 {
        let mut r = r_start;
        while r + 4 <= r_end {
            q6_k_4rows_gemv(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, r, act_batch, y_batch);
            r += 4;
        }
        while r + 2 <= r_end {
            let r0 = raw_bytes.as_ptr().add(r * row_bytes);
            q6_k_2rows_gemv(r0, r0.add(row_bytes), nblk, rows, r, act_batch, y_batch);
            r += 2;
        }
        if r < r_end {
            let r0 = raw_bytes.as_ptr().add(r * row_bytes);
            q6_k_1row_k_tile::<1>(r0, nblk, rows, r, act_batch, 0, y_batch);
        }
        return;
    }

    const ROW_BLK: usize = 64;
    let mut r_blk = r_start;
    while r_blk < r_end {
        let blk_end = (r_blk + ROW_BLK).min(r_end);
        let mut t_base = 0usize;
        while t_base < batch_size {
            let rem = batch_size - t_base;
            let k_tile = if rem >= 8 { 8 } else { rem.min(4) };
            let mut r = r_blk;
            match k_tile {
                8 => {
                    while r < blk_end {
                        q6_k_1row_k_tile::<8>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                        r += 1;
                    }
                }
                4 => {
                    while r + 2 <= blk_end {
                        q6_k_2rows_k_tile::<4>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 2;
                    }
                    if r < blk_end {
                        q6_k_1row_k_tile::<4>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                    }
                }
                3 => {
                    // 1-row x K-token tiles keep the dequantized block in registers (2-row tiles spill).
                    while r < blk_end {
                        q6_k_1row_k_tile::<3>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                        r += 1;
                    }
                }
                2 => {
                    // 1-row x K-token tiles keep the dequantized block in registers (2-row tiles spill).
                    while r < blk_end {
                        q6_k_1row_k_tile::<2>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                        r += 1;
                    }
                }
                _ => {
                    while r + 4 <= blk_end {
                        q6_k_4rows_gemv(
                            raw_bytes.as_ptr().add(r * row_bytes),
                            row_bytes,
                            nblk,
                            r,
                            &act_batch[t_base * nblk..],
                            &mut y_batch[t_base * rows..],
                        );
                        r += 4;
                    }
                    while r < blk_end {
                        q6_k_1row_k_tile::<1>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                        r += 1;
                    }
                }
            }
            t_base += k_tile;
        }
        r_blk = blk_end;
    }
}

// ---------------------------------------------------------------------------
// Q8_0 Batched GEMM
// ---------------------------------------------------------------------------

pub fn ggml_q8_0_batched_gemm_st(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    act_batch: &[QuantActBlockQ8_32],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    if rows == 0 || batch_size == 0 {
        return;
    }
    assert_eq!(cols % GGML_QK8_0, 0, "Q8_0 cols must be multiple of 32");
    let nblk = cols / GGML_QK8_0;
    let row_bytes = nblk * GGML_Q8_0_BYTES;
    assert!(raw_bytes.len() >= rows * row_bytes);
    assert!(act_batch.len() >= batch_size * nblk);
    assert!(y_batch.len() >= batch_size * rows);

    if has_avx512_vnni_vl() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let use_pre = batch_size >= 2 && nblk % 2 == 0 && nblk >= 2;
            if use_pre {
                let n_pairs = nblk / 2;
                let n_groups = (batch_size + 3) / 4;
                let need_ad = batch_size * n_pairs * 2;
                let need_nb = n_groups * n_pairs * 2;
                thread_local! {
                    static Q8_PRE_ST: std::cell::RefCell<(Vec<Align64Bytes>, Vec<Align16Bytes>)> =
                        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
                }
                Q8_PRE_ST.with(|c| {
                    let mut bufs = c.borrow_mut();
                    let (ref mut ad_buf, ref mut nb_buf) = *bufs;
                    if ad_buf.len() < need_ad {
                        ad_buf.resize(need_ad, Align64Bytes([0u8; 64]));
                    }
                    if nb_buf.len() < need_nb {
                        nb_buf.resize(need_nb, Align16Bytes([0u8; 16]));
                    }
                    let ad_m512 = std::slice::from_raw_parts_mut(
                        ad_buf.as_mut_ptr() as *mut std::arch::x86_64::__m512,
                        need_ad,
                    );
                    let nb_m128 = std::slice::from_raw_parts_mut(
                        nb_buf.as_mut_ptr() as *mut std::arch::x86_64::__m128,
                        need_nb,
                    );
                    q8_0_prepack_act_pairs(act_batch, batch_size, nblk, ad_m512, nb_m128);
                    ggml_q8_0_rows_avx512_vnni(
                        raw_bytes,
                        0,
                        rows,
                        rows,
                        nblk,
                        act_batch,
                        batch_size,
                        y_batch,
                        Some((ad_m512.as_ptr(), nb_m128.as_ptr())),
                    );
                    trim_q8_pre_tls(ad_buf, nb_buf);
                });
            } else {
                ggml_q8_0_rows_avx512_vnni(
                    raw_bytes,
                    0,
                    rows,
                    rows,
                    nblk,
                    act_batch,
                    batch_size,
                    y_batch,
                    None,
                );
            }
            return;
        }
    }
    ggml_q8_0_rows_scalar(raw_bytes, 0, rows, rows, nblk, act_batch, batch_size, y_batch);
}

pub fn ggml_q8_0_batched_gemm(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    act_batch: &[QuantActBlockQ8_32],
    batch_size: usize,
    y_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    if rows == 0 || batch_size == 0 {
        return;
    }
    assert_eq!(cols % GGML_QK8_0, 0, "Q8_0 cols must be multiple of 32");
    let nblk = cols / GGML_QK8_0;
    let row_bytes = nblk * GGML_Q8_0_BYTES;
    assert!(raw_bytes.len() >= rows * row_bytes);
    assert!(act_batch.len() >= batch_size * nblk);
    assert!(y_batch.len() >= batch_size * rows);

    if pool.num_threads() <= 1 || rows * cols * batch_size < 65_536 {
        ggml_q8_0_batched_gemm_st(raw_bytes, rows, cols, act_batch, batch_size, y_batch);
        return;
    }

    let raw_addr = raw_bytes.as_ptr() as usize;
    let raw_len = raw_bytes.len();
    let act_addr = act_batch.as_ptr() as usize;
    let act_len = act_batch.len();
    let y_addr = y_batch.as_mut_ptr() as usize;
    let use_avx = has_avx512_vnni_vl();

    let weight_bytes = rows * row_bytes;
    let chunk_mult = if weight_bytes <= 4 * 1024 * 1024 {
        2
    } else if rows <= 1024 {
        4
    } else {
        8
    };
    let target_chunks = pool.num_threads().max(1) * chunk_mult;
    let chunk_rows = (((rows + target_chunks - 1) / target_chunks).max(4) + 3) & !3;
    pool.ensure_caller_pinned();

    #[cfg(target_arch = "x86_64")]
    {
        let use_pre = use_avx && batch_size >= 2 && nblk % 2 == 0 && nblk >= 2;
        if use_pre {
            let n_pairs = nblk / 2;
            let n_groups = (batch_size + 3) / 4;
            let need_ad = batch_size * n_pairs * 2;
            let need_nb = n_groups * n_pairs * 2;
            thread_local! {
                static Q8_PRE_TOP: std::cell::RefCell<(Vec<Align64Bytes>, Vec<Align16Bytes>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
            }
            Q8_PRE_TOP.with(|c| {
                {
                    let mut bufs = c.borrow_mut();
                    let (ref mut ad_buf, ref mut nb_buf) = *bufs;
                    if ad_buf.len() < need_ad {
                        ad_buf.resize(need_ad, Align64Bytes([0u8; 64]));
                    }
                    if nb_buf.len() < need_nb {
                        nb_buf.resize(need_nb, Align16Bytes([0u8; 16]));
                    }
                    unsafe {
                        let ad_m512 = std::slice::from_raw_parts_mut(
                            ad_buf.as_mut_ptr() as *mut std::arch::x86_64::__m512,
                            need_ad,
                        );
                        let nb_m128 = std::slice::from_raw_parts_mut(
                            nb_buf.as_mut_ptr() as *mut std::arch::x86_64::__m128,
                            need_nb,
                        );
                        q8_0_prepack_act_pairs(act_batch, batch_size, nblk, ad_m512, nb_m128);
                    }
                }
                {
                    let pre_borrow = c.borrow();
                    let pre_ad_addr = pre_borrow.0.as_ptr() as usize;
                    let pre_nb_addr = pre_borrow.1.as_ptr() as usize;
                    pool.parallel_for_dynamic(rows, chunk_rows, move |r_start, r_end| {
                        let raw = unsafe { std::slice::from_raw_parts(raw_addr as *const u8, raw_len) };
                        let act = unsafe {
                            std::slice::from_raw_parts(act_addr as *const QuantActBlockQ8_32, act_len)
                        };
                        dispatch_disjoint_strided_rows(
                            raw,
                            row_bytes,
                            rows,
                            r_start,
                            r_end,
                            batch_size,
                            y_addr,
                            |sub_raw, n_r, y_tile| unsafe {
                                ggml_q8_0_rows_avx512_vnni(
                                    sub_raw,
                                    0,
                                    n_r,
                                    n_r,
                                    nblk,
                                    act,
                                    batch_size,
                                    y_tile,
                                    Some((
                                        pre_ad_addr as *const std::arch::x86_64::__m512,
                                        pre_nb_addr as *const std::arch::x86_64::__m128,
                                    )),
                                );
                            },
                        );
                    });
                }
                let mut bufs = c.borrow_mut();
                let (ref mut ad_buf, ref mut nb_buf) = *bufs;
                trim_q8_pre_tls(ad_buf, nb_buf);
            });
            return;
        }
    }

    pool.parallel_for_dynamic(rows, chunk_rows, move |r_start, r_end| {
        let raw = unsafe { std::slice::from_raw_parts(raw_addr as *const u8, raw_len) };
        let act = unsafe { std::slice::from_raw_parts(act_addr as *const QuantActBlockQ8_32, act_len) };
        dispatch_disjoint_strided_rows(
            raw,
            row_bytes,
            rows,
            r_start,
            r_end,
            batch_size,
            y_addr,
            |sub_raw, n_r, y_tile| {
                if use_avx {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        ggml_q8_0_rows_avx512_vnni(sub_raw, 0, n_r, n_r, nblk, act, batch_size, y_tile, None);
                        return;
                    }
                }
                ggml_q8_0_rows_scalar(sub_raw, 0, n_r, n_r, nblk, act, batch_size, y_tile);
            },
        );
    });
}

fn ggml_q8_0_rows_scalar(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    rows: usize,
    nblk: usize,
    act_batch: &[QuantActBlockQ8_32],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    let row_bytes = nblk * GGML_Q8_0_BYTES;
    for r in r_start..r_end {
        let r_ptr = &raw_bytes[r * row_bytes..(r + 1) * row_bytes];
        let mut t0 = 0usize;
        while t0 < batch_size {
            let tc = (batch_size - t0).min(BATCH_TILE);
            let mut acc = [0.0f32; BATCH_TILE];
            for b in 0..nblk {
                let blk = &r_ptr[b * GGML_Q8_0_BYTES..(b + 1) * GGML_Q8_0_BYTES];
                let d = read_f16_le(blk, 0);
                let w_qs = &blk[2..34];
                for ti in 0..tc {
                    let ab = &act_batch[(t0 + ti) * nblk + b];
                    let mut dot = 0i32;
                    for i in 0..32 {
                        dot += (w_qs[i] as i8 as i32) * (ab.qs[i] as i32);
                    }
                    acc[ti] += d * ab.d * (dot as f32);
                }
            }
            for ti in 0..tc {
                y_batch[(t0 + ti) * rows + r] = acc[ti];
            }
            t0 += tc;
        }
    }
}

/// Pack `QuantActBlockQ8_32` pairs into:
/// - `out_ad`: `[a(64 x i8), d_a (8|8 lanes)]` (2 x `__m512` per `(t, p)`)
/// - `out_nb`: `[nb0(t0..t3), nb1(t0..t3)]` (2 x `__m128` per `(t_group, p)`)
/// Eliminating STLF stalls on the hot Q8_0 multi-token tile loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q8_0_prepack_act_pairs(
    act_batch: &[QuantActBlockQ8_32],
    batch_size: usize,
    nblk: usize,
    out_ad: &mut [std::arch::x86_64::__m512],
    out_nb: &mut [std::arch::x86_64::__m128],
) {
    use std::arch::x86_64::*;
    let n_pairs = nblk / 2;
    let n_groups = (batch_size + 3) / 4;
    for g in 0..n_groups {
        let t0 = g * 4;
        let tc = (batch_size - t0).min(4);
        for p in 0..n_pairs {
            let mut nb0 = [0.0f32; 4];
            let mut nb1 = [0.0f32; 4];
            for kt in 0..tc {
                let t = t0 + kt;
                let ab0 = act_batch.get_unchecked(t * nblk + 2 * p);
                let ab1 = act_batch.get_unchecked(t * nblk + 2 * p + 1);
                let a0 = _mm256_loadu_si256(ab0.qs.as_ptr() as *const __m256i);
                let a1 = _mm256_loadu_si256(ab1.qs.as_ptr() as *const __m256i);
                let o = (t * n_pairs + p) * 2;
                *out_ad.get_unchecked_mut(o) =
                    _mm512_castsi512_ps(_mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1));
                *out_ad.get_unchecked_mut(o + 1) = _mm512_insertf32x8(
                    _mm512_castps256_ps512(_mm256_set1_ps(ab0.d)),
                    _mm256_set1_ps(ab1.d),
                    1,
                );
                nb0[kt] = ab0.neg128_sum_d;
                nb1[kt] = ab1.neg128_sum_d;
            }
            let no = (g * n_pairs + p) * 2;
            *out_nb.get_unchecked_mut(no) = _mm_loadu_ps(nb0.as_ptr());
            *out_nb.get_unchecked_mut(no + 1) = _mm_loadu_ps(nb1.as_ptr());
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn transpose4_128(
    b0: std::arch::x86_64::__m128,
    b1: std::arch::x86_64::__m128,
    b2: std::arch::x86_64::__m128,
    b3: std::arch::x86_64::__m128,
) -> (
    std::arch::x86_64::__m128,
    std::arch::x86_64::__m128,
    std::arch::x86_64::__m128,
    std::arch::x86_64::__m128,
) {
    use std::arch::x86_64::*;
    let t0 = _mm_unpacklo_ps(b0, b1);
    let t1 = _mm_unpacklo_ps(b2, b3);
    let t2 = _mm_unpackhi_ps(b0, b1);
    let t3 = _mm_unpackhi_ps(b2, b3);
    (
        _mm_movelh_ps(t0, t1),
        _mm_movehl_ps(t1, t0),
        _mm_movelh_ps(t2, t3),
        _mm_movehl_ps(t3, t2),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn hsum4_512_bit_exact(
    v0: std::arch::x86_64::__m512,
    v1: std::arch::x86_64::__m512,
    v2: std::arch::x86_64::__m512,
    v3: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let a0 = _mm256_add_ps(_mm512_castps512_ps256(v0), _mm512_extractf32x8_ps(v0, 1));
    let a1 = _mm256_add_ps(_mm512_castps512_ps256(v1), _mm512_extractf32x8_ps(v1, 1));
    let a2 = _mm256_add_ps(_mm512_castps512_ps256(v2), _mm512_extractf32x8_ps(v2, 1));
    let a3 = _mm256_add_ps(_mm512_castps512_ps256(v3), _mm512_extractf32x8_ps(v3, 1));

    let b0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    let b1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
    let b2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    let b3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));

    let (c0, c1, c2, c3) = transpose4_128(b0, b1, b2, b3);
    _mm_add_ps(_mm_add_ps(c0, c2), _mm_add_ps(c1, c3))
}

/// 4-row x K-token Q8_0 tile over pre-packed activations (even `nblk` only, `K` in 2..=4).
/// Direct aligned `__m128` bias loads (zero STLF stalls) + 4-row transpose epilogue.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
#[allow(clippy::too_many_arguments)]
unsafe fn q8_0_4rows_k_pre<const K: usize>(
    r0_base: *const u8,
    row_bytes: usize,
    n_pairs: usize,
    rows: usize,
    r0: usize,
    pre_ad: *const std::arch::x86_64::__m512,
    pre_nb: *const std::arch::x86_64::__m128,
    tok_stride: usize,
    t_base: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let bias_80_512 = _mm512_set1_epi8(0x80u8 as i8);
    let zero_512 = _mm512_setzero_si512();
    let bases = [
        r0_base,
        r0_base.add(row_bytes),
        r0_base.add(2 * row_bytes),
        r0_base.add(3 * row_bytes),
    ];
    let mut acc = [[_mm512_setzero_ps(); K]; 4]; // [row][token]
    let mut bias = [_mm_setzero_ps(); 4]; // [row], lane kt = token kt bias
    for p in 0..n_pairs {
        let off = p * 2 * GGML_Q8_0_BYTES;
        if p + 4 < n_pairs {
            let poff = off + 8 * GGML_Q8_0_BYTES;
            for b in &bases {
                _mm_prefetch(b.add(poff) as *const i8, _MM_HINT_T0);
            }
        }
        let nb0_v = *pre_nb.add(p * 2);
        let nb1_v = *pre_nb.add(p * 2 + 1);
        if K <= 3 {
            let mut a_v = [zero_512; K];
            let mut da_v = [_mm512_setzero_ps(); K];
            for kt in 0..K {
                let pv = pre_ad.add(kt * tok_stride + p * 2);
                a_v[kt] = _mm512_castps_si512(*pv);
                da_v[kt] = *pv.add(1);
            }
            for ri in 0..4 {
                let (d0, d1, w) = q8_0_load_pair_u8(
                    bases[ri].add(off),
                    bases[ri].add(off + GGML_Q8_0_BYTES),
                    bias_80_512,
                );
                let wd = _mm512_insertf32x8(
                    _mm512_castps256_ps512(_mm256_set1_ps(d0)),
                    _mm256_set1_ps(d1),
                    1,
                );
                for kt in 0..K {
                    let dp = _mm512_dpbusd_epi32(zero_512, w, a_v[kt]);
                    acc[ri][kt] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(dp),
                        _mm512_mul_ps(wd, da_v[kt]),
                        acc[ri][kt],
                    );
                }
                bias[ri] = _mm_fmadd_ps(
                    _mm_set1_ps(d0),
                    nb0_v,
                    _mm_fmadd_ps(_mm_set1_ps(d1), nb1_v, bias[ri]),
                );
            }
        } else {
            for ri in 0..4 {
                let (d0, d1, w) = q8_0_load_pair_u8(
                    bases[ri].add(off),
                    bases[ri].add(off + GGML_Q8_0_BYTES),
                    bias_80_512,
                );
                let wd = _mm512_insertf32x8(
                    _mm512_castps256_ps512(_mm256_set1_ps(d0)),
                    _mm256_set1_ps(d1),
                    1,
                );
                for kt in 0..K {
                    let pv = pre_ad.add(kt * tok_stride + p * 2);
                    let dp = _mm512_dpbusd_epi32(zero_512, w, _mm512_castps_si512(*pv));
                    acc[ri][kt] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(dp),
                        _mm512_mul_ps(wd, *pv.add(1)),
                        acc[ri][kt],
                    );
                }
                bias[ri] = _mm_fmadd_ps(
                    _mm_set1_ps(d0),
                    nb0_v,
                    _mm_fmadd_ps(_mm_set1_ps(d1), nb1_v, bias[ri]),
                );
            }
        }
    }
    let (bc0, bc1, bc2, bc3) = transpose4_128(bias[0], bias[1], bias[2], bias[3]);
    let bias_col = [bc0, bc1, bc2, bc3];
    for kt in 0..K {
        let sum4 = _mm_add_ps(
            hsum4_512_bit_exact(acc[0][kt], acc[1][kt], acc[2][kt], acc[3][kt]),
            bias_col[kt],
        );
        _mm_storeu_ps(y_batch.as_mut_ptr().add((t_base + kt) * rows + r0), sum4);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q8_0_load_pair_u8(
    blk0_ptr: *const u8,
    blk1_ptr: *const u8,
    bias_80_512: std::arch::x86_64::__m512i,
) -> (f32, f32, std::arch::x86_64::__m512i) {
    use std::arch::x86_64::*;
    let d0 = read_f16_le_hw(blk0_ptr);
    let d1 = read_f16_le_hw(blk1_ptr);
    let w0 = _mm256_loadu_si256(blk0_ptr.add(2) as *const __m256i);
    let w1 = _mm256_loadu_si256(blk1_ptr.add(2) as *const __m256i);
    let w512 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
    (d0, d1, _mm512_xor_si512(w512, bias_80_512))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q8_0_4rows_gemv(
    r0_base: *const u8,
    row_bytes: usize,
    nblk: usize,
    r0: usize,
    act_batch: &[QuantActBlockQ8_32],
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let bias_80_512 = _mm512_set1_epi8(0x80u8 as i8);
    let zero_512 = _mm512_setzero_si512();
    let r1_base = r0_base.add(row_bytes);
    let r2_base = r1_base.add(row_bytes);
    let r3_base = r2_base.add(row_bytes);

    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut bias0 = 0.0f32;
    let mut bias1 = 0.0f32;
    let mut bias2 = 0.0f32;
    let mut bias3 = 0.0f32;

    let n_pairs = nblk / 2;
    for p in 0..n_pairs {
        let b0 = p * 2;
        let off = b0 * GGML_Q8_0_BYTES;
        if p + 4 < n_pairs {
            let poff = (p + 4) * 2 * GGML_Q8_0_BYTES;
            _mm_prefetch(r0_base.add(poff) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add(poff) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r2_base.add(poff) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r3_base.add(poff) as *const i8, _MM_HINT_T0);
        }
        let ab0 = act_batch.get_unchecked(b0);
        let ab1 = act_batch.get_unchecked(b0 + 1);
        let a0 = _mm256_loadu_si256(ab0.qs.as_ptr() as *const __m256i);
        let a1 = _mm256_loadu_si256(ab1.qs.as_ptr() as *const __m256i);
        let a512 = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
        let ad = _mm512_insertf32x8(
            _mm512_castps256_ps512(_mm256_set1_ps(ab0.d)),
            _mm256_set1_ps(ab1.d),
            1,
        );
        let nb0 = ab0.neg128_sum_d;
        let nb1 = ab1.neg128_sum_d;

        let (d00, d01, w0) = q8_0_load_pair_u8(r0_base.add(off), r0_base.add(off + GGML_Q8_0_BYTES), bias_80_512);
        let sc0 = _mm512_mul_ps(
            ad,
            _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d00)), _mm256_set1_ps(d01), 1),
        );
        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero_512, w0, a512)), sc0, acc0);
        bias0 = d00.mul_add(nb0, d01.mul_add(nb1, bias0));

        let (d10, d11, w1) = q8_0_load_pair_u8(r1_base.add(off), r1_base.add(off + GGML_Q8_0_BYTES), bias_80_512);
        let sc1 = _mm512_mul_ps(
            ad,
            _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d10)), _mm256_set1_ps(d11), 1),
        );
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero_512, w1, a512)), sc1, acc1);
        bias1 = d10.mul_add(nb0, d11.mul_add(nb1, bias1));

        let (d20, d21, w2) = q8_0_load_pair_u8(r2_base.add(off), r2_base.add(off + GGML_Q8_0_BYTES), bias_80_512);
        let sc2 = _mm512_mul_ps(
            ad,
            _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d20)), _mm256_set1_ps(d21), 1),
        );
        acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero_512, w2, a512)), sc2, acc2);
        bias2 = d20.mul_add(nb0, d21.mul_add(nb1, bias2));

        let (d30, d31, w3) = q8_0_load_pair_u8(r3_base.add(off), r3_base.add(off + GGML_Q8_0_BYTES), bias_80_512);
        let sc3 = _mm512_mul_ps(
            ad,
            _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d30)), _mm256_set1_ps(d31), 1),
        );
        acc3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero_512, w3, a512)), sc3, acc3);
        bias3 = d30.mul_add(nb0, d31.mul_add(nb1, bias3));
    }

    if (nblk & 1) != 0 {
        let b = nblk - 1;
        let off = b * GGML_Q8_0_BYTES;
        let bias_80_256 = _mm256_set1_epi8(0x80u8 as i8);
        let zero_256 = _mm256_setzero_si256();
        let ab = act_batch.get_unchecked(b);
        let a256 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);

        let bases = [r0_base, r1_base, r2_base, r3_base];
        let accs = [&mut acc0, &mut acc1, &mut acc2, &mut acc3];
        let biases = [&mut bias0, &mut bias1, &mut bias2, &mut bias3];
        for i in 0..4 {
            let blk_ptr = bases[i].add(off);
            let d = read_f16_le_hw(blk_ptr);
            let w_u8 = _mm256_xor_si256(_mm256_loadu_si256(blk_ptr.add(2) as *const __m256i), bias_80_256);
            let dp = _mm256_dpbusd_epi32(zero_256, w_u8, a256);
            let tps = _mm256_mul_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(d * ab.d));
            *accs[i] = _mm512_add_ps(*accs[i], _mm512_castps256_ps512(tps));
            *biases[i] = d.mul_add(ab.neg128_sum_d, *biases[i]);
        }
    }

    *y_batch.get_unchecked_mut(r0) = _mm512_reduce_add_ps(acc0) + bias0;
    *y_batch.get_unchecked_mut(r0 + 1) = _mm512_reduce_add_ps(acc1) + bias1;
    *y_batch.get_unchecked_mut(r0 + 2) = _mm512_reduce_add_ps(acc2) + bias2;
    *y_batch.get_unchecked_mut(r0 + 3) = _mm512_reduce_add_ps(acc3) + bias3;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q8_0_2rows_k_tile<const K: usize>(
    r0_base: *const u8,
    row_bytes: usize,
    nblk: usize,
    rows: usize,
    r0: usize,
    act_batch: &[QuantActBlockQ8_32],
    t_base: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let bias_80_512 = _mm512_set1_epi8(0x80u8 as i8);
    let zero_512 = _mm512_setzero_si512();
    let r1_base = r0_base.add(row_bytes);

    let mut acc0 = [_mm512_setzero_ps(); K];
    let mut acc1 = [_mm512_setzero_ps(); K];
    let mut bias0 = [0.0f32; K];
    let mut bias1 = [0.0f32; K];

    let n_pairs = nblk / 2;
    for p in 0..n_pairs {
        let b0 = p * 2;
        let off = b0 * GGML_Q8_0_BYTES;
        if p + 4 < n_pairs {
            let poff = (p + 4) * 2 * GGML_Q8_0_BYTES;
            _mm_prefetch(r0_base.add(poff) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add(poff) as *const i8, _MM_HINT_T0);
        }
        let (d00, d01, w0) = q8_0_load_pair_u8(r0_base.add(off), r0_base.add(off + GGML_Q8_0_BYTES), bias_80_512);
        let (d10, d11, w1) = q8_0_load_pair_u8(r1_base.add(off), r1_base.add(off + GGML_Q8_0_BYTES), bias_80_512);
        let wd0 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d00)), _mm256_set1_ps(d01), 1);
        let wd1 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d10)), _mm256_set1_ps(d11), 1);

        for kt in 0..K {
            let ab0 = act_batch.get_unchecked((t_base + kt) * nblk + b0);
            let ab1 = act_batch.get_unchecked((t_base + kt) * nblk + b0 + 1);
            let a0 = _mm256_loadu_si256(ab0.qs.as_ptr() as *const __m256i);
            let a1 = _mm256_loadu_si256(ab1.qs.as_ptr() as *const __m256i);
            let a512 = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
            let ad = _mm512_insertf32x8(
                _mm512_castps256_ps512(_mm256_set1_ps(ab0.d)),
                _mm256_set1_ps(ab1.d),
                1,
            );
            let nb0 = ab0.neg128_sum_d;
            let nb1 = ab1.neg128_sum_d;

            let dp0 = _mm512_dpbusd_epi32(zero_512, w0, a512);
            acc0[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), _mm512_mul_ps(wd0, ad), acc0[kt]);
            bias0[kt] = d00.mul_add(nb0, d01.mul_add(nb1, bias0[kt]));

            let dp1 = _mm512_dpbusd_epi32(zero_512, w1, a512);
            acc1[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), _mm512_mul_ps(wd1, ad), acc1[kt]);
            bias1[kt] = d10.mul_add(nb0, d11.mul_add(nb1, bias1[kt]));
        }
    }

    if (nblk & 1) != 0 {
        let b = nblk - 1;
        let off = b * GGML_Q8_0_BYTES;
        let bias_80_256 = _mm256_set1_epi8(0x80u8 as i8);
        let zero_256 = _mm256_setzero_si256();
        let blk0 = r0_base.add(off);
        let blk1 = r1_base.add(off);
        let d0 = read_f16_le_hw(blk0);
        let d1 = read_f16_le_hw(blk1);
        let w0 = _mm256_xor_si256(_mm256_loadu_si256(blk0.add(2) as *const __m256i), bias_80_256);
        let w1 = _mm256_xor_si256(_mm256_loadu_si256(blk1.add(2) as *const __m256i), bias_80_256);
        for kt in 0..K {
            let ab = act_batch.get_unchecked((t_base + kt) * nblk + b);
            let a256 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
            let dp0 = _mm256_dpbusd_epi32(zero_256, w0, a256);
            let t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(dp0), _mm256_set1_ps(d0 * ab.d));
            acc0[kt] = _mm512_add_ps(acc0[kt], _mm512_castps256_ps512(t0));
            bias0[kt] = d0.mul_add(ab.neg128_sum_d, bias0[kt]);

            let dp1 = _mm256_dpbusd_epi32(zero_256, w1, a256);
            let t1 = _mm256_mul_ps(_mm256_cvtepi32_ps(dp1), _mm256_set1_ps(d1 * ab.d));
            acc1[kt] = _mm512_add_ps(acc1[kt], _mm512_castps256_ps512(t1));
            bias1[kt] = d1.mul_add(ab.neg128_sum_d, bias1[kt]);
        }
    }

    for kt in 0..K {
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r0) =
            _mm512_reduce_add_ps(acc0[kt]) + bias0[kt];
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r0 + 1) =
            _mm512_reduce_add_ps(acc1[kt]) + bias1[kt];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q8_0_1row_k_tile<const K: usize>(
    r_base: *const u8,
    nblk: usize,
    rows: usize,
    r: usize,
    act_batch: &[QuantActBlockQ8_32],
    t_base: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let bias_80_512 = _mm512_set1_epi8(0x80u8 as i8);
    let zero_512 = _mm512_setzero_si512();
    let mut acc = [_mm512_setzero_ps(); K];
    let mut bias = [0.0f32; K];

    let n_pairs = nblk / 2;
    for p in 0..n_pairs {
        let b0 = p * 2;
        let off = b0 * GGML_Q8_0_BYTES;
        let (d0, d1, w) = q8_0_load_pair_u8(r_base.add(off), r_base.add(off + GGML_Q8_0_BYTES), bias_80_512);
        let wd = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0)), _mm256_set1_ps(d1), 1);
        for kt in 0..K {
            let ab0 = act_batch.get_unchecked((t_base + kt) * nblk + b0);
            let ab1 = act_batch.get_unchecked((t_base + kt) * nblk + b0 + 1);
            let a0 = _mm256_loadu_si256(ab0.qs.as_ptr() as *const __m256i);
            let a1 = _mm256_loadu_si256(ab1.qs.as_ptr() as *const __m256i);
            let a512 = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
            let ad = _mm512_insertf32x8(
                _mm512_castps256_ps512(_mm256_set1_ps(ab0.d)),
                _mm256_set1_ps(ab1.d),
                1,
            );
            let dp = _mm512_dpbusd_epi32(zero_512, w, a512);
            acc[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(wd, ad), acc[kt]);
            bias[kt] = d0.mul_add(ab0.neg128_sum_d, d1.mul_add(ab1.neg128_sum_d, bias[kt]));
        }
    }
    if (nblk & 1) != 0 {
        let b = nblk - 1;
        let off = b * GGML_Q8_0_BYTES;
        let blk = r_base.add(off);
        let d = read_f16_le_hw(blk);
        let w = _mm256_xor_si256(
            _mm256_loadu_si256(blk.add(2) as *const __m256i),
            _mm256_set1_epi8(0x80u8 as i8),
        );
        let zero_256 = _mm256_setzero_si256();
        for kt in 0..K {
            let ab = act_batch.get_unchecked((t_base + kt) * nblk + b);
            let a256 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
            let dp = _mm256_dpbusd_epi32(zero_256, w, a256);
            let tps = _mm256_mul_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(d * ab.d));
            acc[kt] = _mm512_add_ps(acc[kt], _mm512_castps256_ps512(tps));
            bias[kt] = d.mul_add(ab.neg128_sum_d, bias[kt]);
        }
    }
    for kt in 0..K {
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r) =
            _mm512_reduce_add_ps(acc[kt]) + bias[kt];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn q8_0_4rows_k_tile<const K: usize>(
    r0_base: *const u8,
    row_bytes: usize,
    nblk: usize,
    rows: usize,
    r0: usize,
    act_batch: &[QuantActBlockQ8_32],
    t_base: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let bias_80_512 = _mm512_set1_epi8(0x80u8 as i8);
    let zero_512 = _mm512_setzero_si512();
    let r1_base = r0_base.add(row_bytes);
    let r2_base = r1_base.add(row_bytes);
    let r3_base = r2_base.add(row_bytes);

    let mut acc0 = [_mm512_setzero_ps(); K];
    let mut acc1 = [_mm512_setzero_ps(); K];
    let mut acc2 = [_mm512_setzero_ps(); K];
    let mut acc3 = [_mm512_setzero_ps(); K];
    let mut bias0 = [0.0f32; K];
    let mut bias1 = [0.0f32; K];
    let mut bias2 = [0.0f32; K];
    let mut bias3 = [0.0f32; K];

    let n_pairs = nblk / 2;
    for p in 0..n_pairs {
        let b0 = p * 2;
        let off = b0 * GGML_Q8_0_BYTES;
        if p + 4 < n_pairs {
            let poff = (p + 4) * 2 * GGML_Q8_0_BYTES;
            _mm_prefetch(r0_base.add(poff) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add(poff) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r2_base.add(poff) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r3_base.add(poff) as *const i8, _MM_HINT_T0);
        }

        // Hoist activation assembly ONCE across all 4 rows
        let mut a512 = [zero_512; K];
        let mut ad = [_mm512_setzero_ps(); K];
        let mut nb0 = [0.0f32; K];
        let mut nb1 = [0.0f32; K];
        for kt in 0..K {
            let ab0 = act_batch.get_unchecked((t_base + kt) * nblk + b0);
            let ab1 = act_batch.get_unchecked((t_base + kt) * nblk + b0 + 1);
            let a0 = _mm256_loadu_si256(ab0.qs.as_ptr() as *const __m256i);
            let a1 = _mm256_loadu_si256(ab1.qs.as_ptr() as *const __m256i);
            a512[kt] = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
            ad[kt] = _mm512_insertf32x8(
                _mm512_castps256_ps512(_mm256_set1_ps(ab0.d)),
                _mm256_set1_ps(ab1.d),
                1,
            );
            nb0[kt] = ab0.neg128_sum_d;
            nb1[kt] = ab1.neg128_sum_d;
        }

        let (d00, d01, w0) = q8_0_load_pair_u8(r0_base.add(off), r0_base.add(off + GGML_Q8_0_BYTES), bias_80_512);
        let wd0 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d00)), _mm256_set1_ps(d01), 1);
        for kt in 0..K {
            let dp = _mm512_dpbusd_epi32(zero_512, w0, a512[kt]);
            acc0[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(wd0, ad[kt]), acc0[kt]);
            bias0[kt] = d00.mul_add(nb0[kt], d01.mul_add(nb1[kt], bias0[kt]));
        }

        let (d10, d11, w1) = q8_0_load_pair_u8(r1_base.add(off), r1_base.add(off + GGML_Q8_0_BYTES), bias_80_512);
        let wd1 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d10)), _mm256_set1_ps(d11), 1);
        for kt in 0..K {
            let dp = _mm512_dpbusd_epi32(zero_512, w1, a512[kt]);
            acc1[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(wd1, ad[kt]), acc1[kt]);
            bias1[kt] = d10.mul_add(nb0[kt], d11.mul_add(nb1[kt], bias1[kt]));
        }

        let (d20, d21, w2) = q8_0_load_pair_u8(r2_base.add(off), r2_base.add(off + GGML_Q8_0_BYTES), bias_80_512);
        let wd2 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d20)), _mm256_set1_ps(d21), 1);
        for kt in 0..K {
            let dp = _mm512_dpbusd_epi32(zero_512, w2, a512[kt]);
            acc2[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(wd2, ad[kt]), acc2[kt]);
            bias2[kt] = d20.mul_add(nb0[kt], d21.mul_add(nb1[kt], bias2[kt]));
        }

        let (d30, d31, w3) = q8_0_load_pair_u8(r3_base.add(off), r3_base.add(off + GGML_Q8_0_BYTES), bias_80_512);
        let wd3 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d30)), _mm256_set1_ps(d31), 1);
        for kt in 0..K {
            let dp = _mm512_dpbusd_epi32(zero_512, w3, a512[kt]);
            acc3[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(wd3, ad[kt]), acc3[kt]);
            bias3[kt] = d30.mul_add(nb0[kt], d31.mul_add(nb1[kt], bias3[kt]));
        }
    }

    if (nblk & 1) != 0 {
        let b = nblk - 1;
        let off = b * GGML_Q8_0_BYTES;
        let bias_80_256 = _mm256_set1_epi8(0x80u8 as i8);
        let zero_256 = _mm256_setzero_si256();
        let bases = [r0_base, r1_base, r2_base, r3_base];
        let mut d_tail = [0.0f32; 4];
        let mut w_tail = [zero_256; 4];
        for i in 0..4 {
            let blk = bases[i].add(off);
            d_tail[i] = read_f16_le_hw(blk);
            w_tail[i] = _mm256_xor_si256(_mm256_loadu_si256(blk.add(2) as *const __m256i), bias_80_256);
        }
        for kt in 0..K {
            let ab = act_batch.get_unchecked((t_base + kt) * nblk + b);
            let a256 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
            let t0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero_256, w_tail[0], a256)), _mm256_set1_ps(d_tail[0] * ab.d));
            let t1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero_256, w_tail[1], a256)), _mm256_set1_ps(d_tail[1] * ab.d));
            let t2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero_256, w_tail[2], a256)), _mm256_set1_ps(d_tail[2] * ab.d));
            let t3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero_256, w_tail[3], a256)), _mm256_set1_ps(d_tail[3] * ab.d));
            acc0[kt] = _mm512_add_ps(acc0[kt], _mm512_castps256_ps512(t0));
            acc1[kt] = _mm512_add_ps(acc1[kt], _mm512_castps256_ps512(t1));
            acc2[kt] = _mm512_add_ps(acc2[kt], _mm512_castps256_ps512(t2));
            acc3[kt] = _mm512_add_ps(acc3[kt], _mm512_castps256_ps512(t3));
            bias0[kt] = d_tail[0].mul_add(ab.neg128_sum_d, bias0[kt]);
            bias1[kt] = d_tail[1].mul_add(ab.neg128_sum_d, bias1[kt]);
            bias2[kt] = d_tail[2].mul_add(ab.neg128_sum_d, bias2[kt]);
            bias3[kt] = d_tail[3].mul_add(ab.neg128_sum_d, bias3[kt]);
        }
    }

    for kt in 0..K {
        let base = (t_base + kt) * rows + r0;
        *y_batch.get_unchecked_mut(base) = _mm512_reduce_add_ps(acc0[kt]) + bias0[kt];
        *y_batch.get_unchecked_mut(base + 1) = _mm512_reduce_add_ps(acc1[kt]) + bias1[kt];
        *y_batch.get_unchecked_mut(base + 2) = _mm512_reduce_add_ps(acc2[kt]) + bias2[kt];
        *y_batch.get_unchecked_mut(base + 3) = _mm512_reduce_add_ps(acc3[kt]) + bias3[kt];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
#[allow(clippy::too_many_arguments)]
unsafe fn ggml_q8_0_rows_avx512_vnni(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    rows: usize,
    nblk: usize,
    act_batch: &[QuantActBlockQ8_32],
    batch_size: usize,
    y_batch: &mut [f32],
    pre_ptr: Option<(
        *const std::arch::x86_64::__m512,
        *const std::arch::x86_64::__m128,
    )>,
) {
    let row_bytes = nblk * GGML_Q8_0_BYTES;
    if batch_size == 1 {
        let mut r = r_start;
        while r + 4 <= r_end {
            q8_0_4rows_gemv(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, r, act_batch, y_batch);
            r += 4;
        }
        while r + 2 <= r_end {
            q8_0_2rows_k_tile::<1>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, 0, y_batch);
            r += 2;
        }
        if r < r_end {
            q8_0_1row_k_tile::<1>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, 0, y_batch);
        }
        return;
    }

    let n_pairs = nblk / 2;
    let tok_stride = n_pairs * 2;
    let row_blk = if batch_size <= 4 {
        r_end.saturating_sub(r_start).max(1)
    } else {
        64usize
    };
    let mut r_blk = r_start;
    while r_blk < r_end {
        let blk_end = (r_blk + row_blk).min(r_end);
        let mut t_base = 0usize;
        while t_base < batch_size {
            let k_tile = (batch_size - t_base).min(4);
            let t_group = t_base / 4;
            let mut r = r_blk;
            match k_tile {
                4 => {
                    if let Some((pre_ad, pre_nb)) = pre_ptr {
                        while r + 4 <= blk_end {
                            q8_0_4rows_k_pre::<4>(
                                raw_bytes.as_ptr().add(r * row_bytes),
                                row_bytes,
                                n_pairs,
                                rows,
                                r,
                                pre_ad.add(t_base * tok_stride),
                                pre_nb.add(t_group * tok_stride),
                                tok_stride,
                                t_base,
                                y_batch,
                            );
                            r += 4;
                        }
                    }
                    while r + 4 <= blk_end {
                        q8_0_4rows_k_tile::<4>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 4;
                    }
                    while r + 2 <= blk_end {
                        q8_0_2rows_k_tile::<4>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 2;
                    }
                    if r < blk_end {
                        q8_0_1row_k_tile::<4>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                    }
                }
                3 => {
                    if let Some((pre_ad, pre_nb)) = pre_ptr {
                        while r + 4 <= blk_end {
                            q8_0_4rows_k_pre::<3>(
                                raw_bytes.as_ptr().add(r * row_bytes),
                                row_bytes,
                                n_pairs,
                                rows,
                                r,
                                pre_ad.add(t_base * tok_stride),
                                pre_nb.add(t_group * tok_stride),
                                tok_stride,
                                t_base,
                                y_batch,
                            );
                            r += 4;
                        }
                    }
                    while r + 4 <= blk_end {
                        q8_0_4rows_k_tile::<3>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 4;
                    }
                    while r + 2 <= blk_end {
                        q8_0_2rows_k_tile::<3>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 2;
                    }
                    if r < blk_end {
                        q8_0_1row_k_tile::<3>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                    }
                }
                2 => {
                    if let Some((pre_ad, pre_nb)) = pre_ptr {
                        while r + 4 <= blk_end {
                            q8_0_4rows_k_pre::<2>(
                                raw_bytes.as_ptr().add(r * row_bytes),
                                row_bytes,
                                n_pairs,
                                rows,
                                r,
                                pre_ad.add(t_base * tok_stride),
                                pre_nb.add(t_group * tok_stride),
                                tok_stride,
                                t_base,
                                y_batch,
                            );
                            r += 4;
                        }
                    }
                    while r + 4 <= blk_end {
                        q8_0_4rows_k_tile::<2>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 4;
                    }
                    while r + 2 <= blk_end {
                        q8_0_2rows_k_tile::<2>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 2;
                    }
                    if r < blk_end {
                        q8_0_1row_k_tile::<2>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                    }
                }
                _ => {
                    while r + 4 <= blk_end {
                        q8_0_4rows_k_tile::<1>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 4;
                    }
                    while r + 2 <= blk_end {
                        q8_0_2rows_k_tile::<1>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 2;
                    }
                    if r < blk_end {
                        q8_0_1row_k_tile::<1>(raw_bytes.as_ptr().add(r * row_bytes), nblk, rows, r, act_batch, t_base, y_batch);
                    }
                }
            }
            t_base += k_tile;
        }
        r_blk = blk_end;
    }
}

// ---------------------------------------------------------------------------
// IQ4_NL Batched GEMM
// ---------------------------------------------------------------------------

pub fn ggml_iq4_nl_batched_gemm_st(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    act_batch: &[QuantActBlockQ8_32],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    if rows == 0 || batch_size == 0 {
        return;
    }
    assert_eq!(cols % GGML_QK4_NL, 0, "IQ4_NL cols must be multiple of 32");
    let nblk = cols / GGML_QK4_NL;
    let row_bytes = nblk * GGML_IQ4_NL_BYTES;
    assert!(raw_bytes.len() >= rows * row_bytes);
    assert!(act_batch.len() >= batch_size * nblk);
    assert!(y_batch.len() >= batch_size * rows);

    if has_avx512_vnni_vl() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            ggml_iq4_nl_rows_avx512_vnni(raw_bytes, 0, rows, rows, nblk, act_batch, batch_size, y_batch);
            return;
        }
    }
    ggml_iq4_nl_rows_scalar(raw_bytes, 0, rows, rows, nblk, act_batch, batch_size, y_batch);
}

pub fn ggml_iq4_nl_batched_gemm(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    act_batch: &[QuantActBlockQ8_32],
    batch_size: usize,
    y_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    if rows == 0 || batch_size == 0 {
        return;
    }
    assert_eq!(cols % GGML_QK4_NL, 0, "IQ4_NL cols must be multiple of 32");
    let nblk = cols / GGML_QK4_NL;
    let row_bytes = nblk * GGML_IQ4_NL_BYTES;
    assert!(raw_bytes.len() >= rows * row_bytes);
    assert!(act_batch.len() >= batch_size * nblk);
    assert!(y_batch.len() >= batch_size * rows);

    if pool.num_threads() <= 1 || rows * cols * batch_size < 65_536 {
        ggml_iq4_nl_batched_gemm_st(raw_bytes, rows, cols, act_batch, batch_size, y_batch);
        return;
    }

    let raw_addr = raw_bytes.as_ptr() as usize;
    let raw_len = raw_bytes.len();
    let act_addr = act_batch.as_ptr() as usize;
    let act_len = act_batch.len();
    let y_addr = y_batch.as_mut_ptr() as usize;
    let use_avx = has_avx512_vnni_vl();

    let chunk_mult = if rows <= 1024 { 4 } else { 8 };
    let target_chunks = pool.num_threads().max(1) * chunk_mult;
    let chunk_rows = (((rows + target_chunks - 1) / target_chunks).max(4) + 3) & !3;
    pool.ensure_caller_pinned();
    pool.parallel_for_dynamic(rows, chunk_rows, move |r_start, r_end| {
        let raw = unsafe { std::slice::from_raw_parts(raw_addr as *const u8, raw_len) };
        let act = unsafe { std::slice::from_raw_parts(act_addr as *const QuantActBlockQ8_32, act_len) };
        dispatch_disjoint_strided_rows(
            raw,
            row_bytes,
            rows,
            r_start,
            r_end,
            batch_size,
            y_addr,
            |sub_raw, n_r, y_tile| {
                if use_avx {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        ggml_iq4_nl_rows_avx512_vnni(sub_raw, 0, n_r, n_r, nblk, act, batch_size, y_tile);
                        return;
                    }
                }
                ggml_iq4_nl_rows_scalar(sub_raw, 0, n_r, n_r, nblk, act, batch_size, y_tile);
            },
        );
    });
}

fn ggml_iq4_nl_rows_scalar(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    rows: usize,
    nblk: usize,
    act_batch: &[QuantActBlockQ8_32],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    let row_bytes = nblk * GGML_IQ4_NL_BYTES;
    for r in r_start..r_end {
        let r_ptr = &raw_bytes[r * row_bytes..(r + 1) * row_bytes];
        let mut t0 = 0usize;
        while t0 < batch_size {
            let tc = (batch_size - t0).min(BATCH_TILE);
            let mut acc = [0.0f32; BATCH_TILE];
            for b in 0..nblk {
                let blk = &r_ptr[b * GGML_IQ4_NL_BYTES..(b + 1) * GGML_IQ4_NL_BYTES];
                let d = read_f16_le(blk, 0);
                let qs = &blk[2..18];
                let mut w = [0i32; 32];
                for j in 0..16 {
                    w[j] = KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as i32;
                    w[j + 16] = KVALUES_IQ4NL[(qs[j] >> 4) as usize] as i32;
                }
                for ti in 0..tc {
                    let ab = &act_batch[(t0 + ti) * nblk + b];
                    let mut dot = 0i32;
                    for i in 0..32 {
                        dot += w[i] * (ab.qs[i] as i32);
                    }
                    acc[ti] += d * ab.d * (dot as f32);
                }
            }
            for ti in 0..tc {
                y_batch[(t0 + ti) * rows + r] = acc[ti];
            }
            t0 += tc;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn iq4_nl_load_pair_u8(
    blk0_ptr: *const u8,
    blk1_ptr: *const u8,
    lut64: std::arch::x86_64::__m512i,
    mask_lo: std::arch::x86_64::__m512i,
) -> (f32, f32, std::arch::x86_64::__m512i) {
    use std::arch::x86_64::*;
    let d0 = read_f16_le_hw(blk0_ptr);
    let d1 = read_f16_le_hw(blk1_ptr);
    let q0 = _mm_loadu_si128(blk0_ptr.add(2) as *const __m128i);
    let q1 = _mm_loadu_si128(blk1_ptr.add(2) as *const __m128i);
    let q256_lo = _mm256_set_m128i(q1, q0);
    let lo_idx = _mm256_and_si256(q256_lo, _mm256_set1_epi8(0x0F));
    let hi_idx = _mm256_and_si256(_mm256_srli_epi16(q256_lo, 4), _mm256_set1_epi8(0x0F));
    let idx0 = _mm256_permute2x128_si256(lo_idx, hi_idx, 0x20); // [b0_lo, b0_hi]
    let idx1 = _mm256_permute2x128_si256(lo_idx, hi_idx, 0x31); // [b1_lo, b1_hi]
    let idx64 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(idx0), idx1, 1), mask_lo);
    let w_u8 = _mm512_permutexvar_epi8(idx64, lut64);
    (d0, d1, w_u8)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn iq4_nl_4rows_gemv(
    r0_base: *const u8,
    row_bytes: usize,
    nblk: usize,
    r0: usize,
    act_batch: &[QuantActBlockQ8_32],
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let lut64 = _mm512_load_si512(KVALUES_IQ4NL_U8_64.0.as_ptr() as *const __m512i);
    let mask_lo = _mm512_set1_epi8(0x0F);
    let zero_512 = _mm512_setzero_si512();
    let r1_base = r0_base.add(row_bytes);
    let r2_base = r1_base.add(row_bytes);
    let r3_base = r2_base.add(row_bytes);

    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut bias0 = 0.0f32;
    let mut bias1 = 0.0f32;
    let mut bias2 = 0.0f32;
    let mut bias3 = 0.0f32;

    let n_pairs = nblk / 2;
    for p in 0..n_pairs {
        let b0 = p * 2;
        let off = b0 * GGML_IQ4_NL_BYTES;
        if p + 4 < n_pairs {
            let poff = (p + 4) * 2 * GGML_IQ4_NL_BYTES;
            _mm_prefetch(r0_base.add(poff) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add(poff) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r2_base.add(poff) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r3_base.add(poff) as *const i8, _MM_HINT_T0);
        }
        let ab0 = act_batch.get_unchecked(b0);
        let ab1 = act_batch.get_unchecked(b0 + 1);
        let a0 = _mm256_loadu_si256(ab0.qs.as_ptr() as *const __m256i);
        let a1 = _mm256_loadu_si256(ab1.qs.as_ptr() as *const __m256i);
        let a512 = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
        let ad = _mm512_insertf32x8(
            _mm512_castps256_ps512(_mm256_set1_ps(ab0.d)),
            _mm256_set1_ps(ab1.d),
            1,
        );
        let nb0 = ab0.neg128_sum_d;
        let nb1 = ab1.neg128_sum_d;

        macro_rules! eval_row {
            ($rb:expr, $acc:expr, $bias:expr) => {{
                let (d0, d1, w) = iq4_nl_load_pair_u8($rb.add(off), $rb.add(off + GGML_IQ4_NL_BYTES), lut64, mask_lo);
                let sc = _mm512_mul_ps(
                    ad,
                    _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0)), _mm256_set1_ps(d1), 1),
                );
                $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero_512, w, a512)), sc, $acc);
                $bias = d0.mul_add(nb0, d1.mul_add(nb1, $bias));
            }};
        }
        eval_row!(r0_base, acc0, bias0);
        eval_row!(r1_base, acc1, bias1);
        eval_row!(r2_base, acc2, bias2);
        eval_row!(r3_base, acc3, bias3);
    }

    if (nblk & 1) != 0 {
        let b = nblk - 1;
        let off = b * GGML_IQ4_NL_BYTES;
        let lut16 = _mm_loadu_si128(KVALUES_IQ4NL_U8.as_ptr() as *const __m128i);
        let mlo16 = _mm_set1_epi8(0x0F);
        let zero_256 = _mm256_setzero_si256();
        let ab = act_batch.get_unchecked(b);
        let a256 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let bases = [r0_base, r1_base, r2_base, r3_base];
        let accs = [&mut acc0, &mut acc1, &mut acc2, &mut acc3];
        let biases = [&mut bias0, &mut bias1, &mut bias2, &mut bias3];
        for i in 0..4 {
            let blk_ptr = bases[i].add(off);
            let d = read_f16_le_hw(blk_ptr);
            let qs = _mm_loadu_si128(blk_ptr.add(2) as *const __m128i);
            let w_u8 = _mm256_set_m128i(
                _mm_shuffle_epi8(lut16, _mm_and_si128(_mm_srli_epi16(qs, 4), mlo16)),
                _mm_shuffle_epi8(lut16, _mm_and_si128(qs, mlo16)),
            );
            let dp = _mm256_dpbusd_epi32(zero_256, w_u8, a256);
            let tps = _mm256_mul_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(d * ab.d));
            *accs[i] = _mm512_add_ps(*accs[i], _mm512_castps256_ps512(tps));
            *biases[i] = d.mul_add(ab.neg128_sum_d, *biases[i]);
        }
    }

    let sum4 = _mm_add_ps(
        crate::simd_ops::hsum4_avx512(acc0, acc1, acc2, acc3),
        _mm_set_ps(bias3, bias2, bias1, bias0),
    );
    _mm_storeu_ps(y_batch.as_mut_ptr().add(r0), sum4);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn iq4_nl_2rows_k_tile<const K: usize>(
    r0_base: *const u8,
    row_bytes: usize,
    nblk: usize,
    rows: usize,
    r0: usize,
    act_batch: &[QuantActBlockQ8_32],
    t_base: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let lut64 = _mm512_load_si512(KVALUES_IQ4NL_U8_64.0.as_ptr() as *const __m512i);
    let mask_lo = _mm512_set1_epi8(0x0F);
    let zero_512 = _mm512_setzero_si512();
    let r1_base = r0_base.add(row_bytes);

    let mut acc0 = [_mm512_setzero_ps(); K];
    let mut acc1 = [_mm512_setzero_ps(); K];
    let mut bias0 = [0.0f32; K];
    let mut bias1 = [0.0f32; K];

    let n_pairs = nblk / 2;
    for p in 0..n_pairs {
        let b0 = p * 2;
        let off = b0 * GGML_IQ4_NL_BYTES;
        if p + 4 < n_pairs {
            let poff = (p + 4) * 2 * GGML_IQ4_NL_BYTES;
            _mm_prefetch(r0_base.add(poff) as *const i8, _MM_HINT_T0);
            _mm_prefetch(r1_base.add(poff) as *const i8, _MM_HINT_T0);
        }
        let (d00, d01, w0) = iq4_nl_load_pair_u8(r0_base.add(off), r0_base.add(off + GGML_IQ4_NL_BYTES), lut64, mask_lo);
        let (d10, d11, w1) = iq4_nl_load_pair_u8(r1_base.add(off), r1_base.add(off + GGML_IQ4_NL_BYTES), lut64, mask_lo);
        let wd0 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d00)), _mm256_set1_ps(d01), 1);
        let wd1 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d10)), _mm256_set1_ps(d11), 1);

        for kt in 0..K {
            let ab0 = act_batch.get_unchecked((t_base + kt) * nblk + b0);
            let ab1 = act_batch.get_unchecked((t_base + kt) * nblk + b0 + 1);
            let a0 = _mm256_loadu_si256(ab0.qs.as_ptr() as *const __m256i);
            let a1 = _mm256_loadu_si256(ab1.qs.as_ptr() as *const __m256i);
            let a512 = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
            let ad = _mm512_insertf32x8(
                _mm512_castps256_ps512(_mm256_set1_ps(ab0.d)),
                _mm256_set1_ps(ab1.d),
                1,
            );
            let nb0 = ab0.neg128_sum_d;
            let nb1 = ab1.neg128_sum_d;

            let dp0 = _mm512_dpbusd_epi32(zero_512, w0, a512);
            acc0[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), _mm512_mul_ps(wd0, ad), acc0[kt]);
            bias0[kt] = d00.mul_add(nb0, d01.mul_add(nb1, bias0[kt]));

            let dp1 = _mm512_dpbusd_epi32(zero_512, w1, a512);
            acc1[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), _mm512_mul_ps(wd1, ad), acc1[kt]);
            bias1[kt] = d10.mul_add(nb0, d11.mul_add(nb1, bias1[kt]));
        }
    }

    if (nblk & 1) != 0 {
        let b = nblk - 1;
        let off = b * GGML_IQ4_NL_BYTES;
        let lut16 = _mm_loadu_si128(KVALUES_IQ4NL_U8.as_ptr() as *const __m128i);
        let mlo16 = _mm_set1_epi8(0x0F);
        let zero_256 = _mm256_setzero_si256();
        let blk0 = r0_base.add(off);
        let blk1 = r1_base.add(off);
        let d0 = read_f16_le_hw(blk0);
        let d1 = read_f16_le_hw(blk1);
        let q0 = _mm_loadu_si128(blk0.add(2) as *const __m128i);
        let q1 = _mm_loadu_si128(blk1.add(2) as *const __m128i);
        let w0 = _mm256_set_m128i(
            _mm_shuffle_epi8(lut16, _mm_and_si128(_mm_srli_epi16(q0, 4), mlo16)),
            _mm_shuffle_epi8(lut16, _mm_and_si128(q0, mlo16)),
        );
        let w1 = _mm256_set_m128i(
            _mm_shuffle_epi8(lut16, _mm_and_si128(_mm_srli_epi16(q1, 4), mlo16)),
            _mm_shuffle_epi8(lut16, _mm_and_si128(q1, mlo16)),
        );
        for kt in 0..K {
            let ab = act_batch.get_unchecked((t_base + kt) * nblk + b);
            let a256 = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
            let dp0 = _mm256_dpbusd_epi32(zero_256, w0, a256);
            let dp1 = _mm256_dpbusd_epi32(zero_256, w1, a256);
            acc0[kt] = _mm512_add_ps(
                acc0[kt],
                _mm512_castps256_ps512(_mm256_mul_ps(_mm256_cvtepi32_ps(dp0), _mm256_set1_ps(d0 * ab.d))),
            );
            acc1[kt] = _mm512_add_ps(
                acc1[kt],
                _mm512_castps256_ps512(_mm256_mul_ps(_mm256_cvtepi32_ps(dp1), _mm256_set1_ps(d1 * ab.d))),
            );
            bias0[kt] = d0.mul_add(ab.neg128_sum_d, bias0[kt]);
            bias1[kt] = d1.mul_add(ab.neg128_sum_d, bias1[kt]);
        }
    }

    for kt in 0..K {
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r0) =
            _mm512_reduce_add_ps(acc0[kt]) + bias0[kt];
        *y_batch.get_unchecked_mut((t_base + kt) * rows + r0 + 1) =
            _mm512_reduce_add_ps(acc1[kt]) + bias1[kt];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn ggml_iq4_nl_rows_avx512_vnni(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    rows: usize,
    nblk: usize,
    act_batch: &[QuantActBlockQ8_32],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;

    let row_bytes = nblk * GGML_IQ4_NL_BYTES;
    if batch_size == 1 {
        let mut r = r_start;
        while r + 4 <= r_end {
            iq4_nl_4rows_gemv(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, r, act_batch, y_batch);
            r += 4;
        }
        while r + 2 <= r_end {
            iq4_nl_2rows_k_tile::<1>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, 0, y_batch);
            r += 2;
        }
        if r < r_end {
            let lut16 = _mm_loadu_si128(KVALUES_IQ4NL_U8.as_ptr() as *const __m128i);
            let mask_lo = _mm_set1_epi8(0x0F);
            let zero = _mm256_setzero_si256();
            let r_base = raw_bytes.as_ptr().add(r * row_bytes);
            let mut acc = 0.0f32;
            for b in 0..nblk {
                let blk_ptr = r_base.add(b * GGML_IQ4_NL_BYTES);
                let d = read_f16_le_hw(blk_ptr);
                let qs = _mm_loadu_si128(blk_ptr.add(2) as *const __m128i);
                let w_u8 = _mm256_set_m128i(
                    _mm_shuffle_epi8(lut16, _mm_and_si128(_mm_srli_epi16(qs, 4), mask_lo)),
                    _mm_shuffle_epi8(lut16, _mm_and_si128(qs, mask_lo)),
                );
                let ab = act_batch.get_unchecked(b);
                let p = _mm256_dpbusd_epi32(zero, w_u8, _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i));
                acc += d * ab.d * ((hsum_m256i_epi32(p) - 128 * ab.sum) as f32);
            }
            *y_batch.get_unchecked_mut(r) = acc;
        }
        return;
    }

    const ROW_BLK: usize = 64;
    let mut r_blk = r_start;
    while r_blk < r_end {
        let blk_end = (r_blk + ROW_BLK).min(r_end);
        let mut t_base = 0usize;
        while t_base < batch_size {
            let k_tile = (batch_size - t_base).min(4);
            let mut r = r_blk;
            match k_tile {
                4 => {
                    while r + 2 <= blk_end {
                        iq4_nl_2rows_k_tile::<4>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 2;
                    }
                    if r < blk_end {
                        iq4_nl_2rows_scalar_tail(raw_bytes, r, rows, nblk, act_batch, t_base, 4, y_batch);
                    }
                }
                3 => {
                    while r + 2 <= blk_end {
                        iq4_nl_2rows_k_tile::<3>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 2;
                    }
                    if r < blk_end {
                        iq4_nl_2rows_scalar_tail(raw_bytes, r, rows, nblk, act_batch, t_base, 3, y_batch);
                    }
                }
                2 => {
                    while r + 2 <= blk_end {
                        iq4_nl_2rows_k_tile::<2>(raw_bytes.as_ptr().add(r * row_bytes), row_bytes, nblk, rows, r, act_batch, t_base, y_batch);
                        r += 2;
                    }
                    if r < blk_end {
                        iq4_nl_2rows_scalar_tail(raw_bytes, r, rows, nblk, act_batch, t_base, 2, y_batch);
                    }
                }
                _ => {
                    while r + 4 <= blk_end {
                        iq4_nl_4rows_gemv(
                            raw_bytes.as_ptr().add(r * row_bytes),
                            row_bytes,
                            nblk,
                            r,
                            &act_batch[t_base * nblk..],
                            &mut y_batch[t_base * rows..],
                        );
                        r += 4;
                    }
                    while r < blk_end {
                        iq4_nl_2rows_scalar_tail(raw_bytes, r, rows, nblk, act_batch, t_base, 1, y_batch);
                        r += 1;
                    }
                }
            }
            t_base += k_tile;
        }
        r_blk = blk_end;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c,avx512dq")]
unsafe fn iq4_nl_2rows_scalar_tail(
    raw_bytes: &[u8],
    r: usize,
    rows: usize,
    nblk: usize,
    act_batch: &[QuantActBlockQ8_32],
    t_base: usize,
    tc: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;
    let lut = _mm_loadu_si128(KVALUES_IQ4NL_U8.as_ptr() as *const __m128i);
    let mask_lo = _mm_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let row_bytes = nblk * GGML_IQ4_NL_BYTES;
    let r_base = raw_bytes.as_ptr().add(r * row_bytes);
    let mut acc = [0.0f32; 4];
    for b in 0..nblk {
        let blk_ptr = r_base.add(b * GGML_IQ4_NL_BYTES);
        let d = read_f16_le_hw(blk_ptr);
        let qs = _mm_loadu_si128(blk_ptr.add(2) as *const __m128i);
        let w_u8 = _mm256_set_m128i(
            _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask_lo)),
            _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask_lo)),
        );
        for ti in 0..tc {
            let ab = act_batch.get_unchecked((t_base + ti) * nblk + b);
            let p = _mm256_dpbusd_epi32(zero, w_u8, _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i));
            acc[ti] += d * ab.d * ((hsum_m256i_epi32(p) - 128 * ab.sum) as f32);
        }
    }
    for ti in 0..tc {
        *y_batch.get_unchecked_mut((t_base + ti) * rows + r) = acc[ti];
    }
}

// ---------------------------------------------------------------------------
// F32 Batched GEMM (router, ssm_conv1d, etc.)
// ---------------------------------------------------------------------------

pub fn ggml_f32_batched_gemm_st(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    x_f32_batch: &[f32],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    if rows == 0 || batch_size == 0 {
        return;
    }
    assert!(raw_bytes.len() >= rows * cols * 4);
    assert!(x_f32_batch.len() >= batch_size * cols);
    assert!(y_batch.len() >= batch_size * rows);

    if has_avx512_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            ggml_f32_rows_avx512(raw_bytes, 0, rows, rows, cols, x_f32_batch, batch_size, y_batch);
            return;
        }
    }
    ggml_f32_rows_scalar(raw_bytes, 0, rows, rows, cols, x_f32_batch, batch_size, y_batch);
}

pub fn ggml_f32_batched_gemm(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    x_f32_batch: &[f32],
    batch_size: usize,
    y_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    if rows == 0 || batch_size == 0 {
        return;
    }
    assert!(raw_bytes.len() >= rows * cols * 4);
    assert!(x_f32_batch.len() >= batch_size * cols);
    assert!(y_batch.len() >= batch_size * rows);

    if pool.num_threads() <= 1 || rows * cols * batch_size < 65_536 {
        ggml_f32_batched_gemm_st(raw_bytes, rows, cols, x_f32_batch, batch_size, y_batch);
        return;
    }

    let raw_addr = raw_bytes.as_ptr() as usize;
    let raw_len = raw_bytes.len();
    let x_addr = x_f32_batch.as_ptr() as usize;
    let x_len = x_f32_batch.len();
    let y_addr = y_batch.as_mut_ptr() as usize;
    let num_tiles = (rows + 3) / 4;
    let use_avx = has_avx512_fma();
    let row_bytes = cols * 4;

    let chunk_mult = if rows <= 1024 { 4 } else { 8 };
    let target_chunks = pool.num_threads().max(1) * chunk_mult;
    let chunk_tiles = ((num_tiles + target_chunks - 1) / target_chunks).max(1);
    pool.ensure_caller_pinned();
    pool.parallel_for_dynamic(num_tiles, chunk_tiles, move |t_start, t_end| {
        let r_start = t_start * 4;
        let r_end = (t_end * 4).min(rows);
        let raw = unsafe { std::slice::from_raw_parts(raw_addr as *const u8, raw_len) };
        let x = unsafe { std::slice::from_raw_parts(x_addr as *const f32, x_len) };
        dispatch_disjoint_strided_rows(
            raw,
            row_bytes,
            rows,
            r_start,
            r_end,
            batch_size,
            y_addr,
            |sub_raw, n_r, y_tile| {
                if use_avx {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        ggml_f32_rows_avx512(sub_raw, 0, n_r, n_r, cols, x, batch_size, y_tile);
                        return;
                    }
                }
                ggml_f32_rows_scalar(sub_raw, 0, n_r, n_r, cols, x, batch_size, y_tile);
            },
        );
    });
}

fn ggml_f32_rows_scalar(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    rows: usize,
    cols: usize,
    x_f32_batch: &[f32],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    let row_bytes = cols * 4;
    for r in r_start..r_end {
        let rb = &raw_bytes[r * row_bytes..(r + 1) * row_bytes];
        for t in 0..batch_size {
            let x = &x_f32_batch[t * cols..(t + 1) * cols];
            let mut sum = 0.0f32;
            for c in 0..cols {
                sum = read_f32_le(rb, c * 4).mul_add(x[c], sum);
            }
            y_batch[t * rows + r] = sum;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma,avx512dq")]
unsafe fn ggml_f32_rows_avx512(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    rows: usize,
    cols: usize,
    x_f32_batch: &[f32],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    use std::arch::x86_64::*;

    let row_bytes = cols * 4;
    let base_ptr = raw_bytes.as_ptr();
    let mut r = r_start;
    while r + 4 <= r_end {
        let r0 = base_ptr.add(r * row_bytes);
        let r1 = r0.add(row_bytes);
        let r2 = r1.add(row_bytes);
        let r3 = r2.add(row_bytes);
        for t in 0..batch_size {
            let xp = x_f32_batch.as_ptr().add(t * cols);
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut c = 0usize;
            while c + 16 <= cols {
                let xv = _mm512_loadu_ps(xp.add(c));
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(c * 4) as *const f32), xv, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(c * 4) as *const f32), xv, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(c * 4) as *const f32), xv, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3.add(c * 4) as *const f32), xv, a3);
                c += 16;
            }
            let mut s0 = _mm512_reduce_add_ps(a0);
            let mut s1 = _mm512_reduce_add_ps(a1);
            let mut s2 = _mm512_reduce_add_ps(a2);
            let mut s3 = _mm512_reduce_add_ps(a3);
            while c < cols {
                let xv = *xp.add(c);
                let off = c * 4;
                s0 = read_f32_le(std::slice::from_raw_parts(r0, row_bytes), off).mul_add(xv, s0);
                s1 = read_f32_le(std::slice::from_raw_parts(r1, row_bytes), off).mul_add(xv, s1);
                s2 = read_f32_le(std::slice::from_raw_parts(r2, row_bytes), off).mul_add(xv, s2);
                s3 = read_f32_le(std::slice::from_raw_parts(r3, row_bytes), off).mul_add(xv, s3);
                c += 1;
            }
            let yp = y_batch.as_mut_ptr().add(t * rows + r);
            *yp = s0;
            *yp.add(1) = s1;
            *yp.add(2) = s2;
            *yp.add(3) = s3;
        }
        r += 4;
    }
    while r < r_end {
        let r0 = base_ptr.add(r * row_bytes);
        for t in 0..batch_size {
            let xp = x_f32_batch.as_ptr().add(t * cols);
            let mut a0 = _mm512_setzero_ps();
            let mut c = 0usize;
            while c + 16 <= cols {
                let xv = _mm512_loadu_ps(xp.add(c));
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(c * 4) as *const f32), xv, a0);
                c += 16;
            }
            let mut s0 = _mm512_reduce_add_ps(a0);
            while c < cols {
                let xv = *xp.add(c);
                s0 = read_f32_le(std::slice::from_raw_parts(r0, row_bytes), c * 4).mul_add(xv, s0);
                c += 1;
            }
            *y_batch.get_unchecked_mut(t * rows + r) = s0;
        }
        r += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn next_f32(&mut self) -> f32 {
            let u = (self.next_u32() as f64) / (u32::MAX as f64);
            (u * 2.0 - 1.0) as f32
        }
        fn next_bytes(&mut self, buf: &mut [u8]) {
            for b in buf.iter_mut() {
                *b = (self.next_u32() & 0xFF) as u8;
            }
        }
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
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
        if na == 0.0 || nb == 0.0 {
            1.0
        } else {
            dot / (na.sqrt() * nb.sqrt())
        }
    }

    fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn ref_matmul_f32(w: &[f32], rows: usize, cols: usize, x: &[f32], batch_size: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; batch_size * rows];
        for t in 0..batch_size {
            for r in 0..rows {
                let mut s = 0.0f64;
                for c in 0..cols {
                    s += (w[r * cols + c] as f64) * (x[t * cols + c] as f64);
                }
                y[t * rows + r] = s as f32;
            }
        }
        y
    }

    fn make_k_quant_raw(rng: &mut Lcg, rows: usize, nblk: usize, blk_bytes: usize, d_offsets: &[usize]) -> Vec<u8> {
        let mut raw = vec![0u8; rows * nblk * blk_bytes];
        for r in 0..rows {
            for b in 0..nblk {
                let off = (r * nblk + b) * blk_bytes;
                let blk = &mut raw[off..off + blk_bytes];
                rng.next_bytes(blk);
                for &doff in d_offsets {
                    let d = 0.005 + (rng.next_u32() as f32 / u32::MAX as f32) * 0.04;
                    let bits = f32_to_f16(d).to_le_bytes();
                    blk[doff] = bits[0];
                    blk[doff + 1] = bits[1];
                }
            }
        }
        raw
    }

    #[test]
    fn test_f16_roundtrip_and_edge_cases() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert_eq!(f16_to_f32(0x0400), 2.0f32.powi(-14));
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00) > 0.0);
        assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00) < 0.0);
        assert!(f16_to_f32(0x7E00).is_nan());

        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-1.0), 0xBC00);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        assert_eq!(f32_to_f16(-100000.0), 0xFC00);
        assert_eq!(f32_to_f16(2.0f32.powi(-14)), 0x0400);
        assert_eq!(f32_to_f16(2.0f32.powi(-24)), 0x0001);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn test_dequant_split_nibble_layouts() {
        // IQ4_NL: low nibbles -> 0..16, high nibbles -> 16..32
        let mut iq4 = vec![0u8; GGML_IQ4_NL_BYTES];
        iq4[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        for j in 0..16 {
            let lo = j as u8;
            let hi = (15 - j) as u8;
            iq4[2 + j] = lo | (hi << 4);
        }
        let mut out32 = [0.0f32; 32];
        dequant_row_iq4_nl_to_f32(&iq4, &mut out32);
        for j in 0..16 {
            assert_eq!(out32[j], KVALUES_IQ4NL[j] as f32);
            assert_eq!(out32[j + 16], KVALUES_IQ4NL[15 - j] as f32);
        }
        let mut out32_bf16 = [0u16; 32];
        dequant_row_iq4_nl_to_bf16(&iq4, &mut out32_bf16);
        assert_eq!(out32_bf16[0], f32_to_bf16(-127.0));
        assert_eq!(out32_bf16[16], f32_to_bf16(113.0));

        // Q5_1: split low/high nibbles + qh bit j and j+16
        let mut q5_1 = vec![0u8; GGML_Q5_1_BYTES];
        q5_1[0..2].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());
        q5_1[2..4].copy_from_slice(&f32_to_f16(-1.0).to_le_bytes());
        let qh: u32 = 0x0001_0002; // bit 1 (elem 1) and bit 16 (elem 16)
        q5_1[4..8].copy_from_slice(&qh.to_le_bytes());
        q5_1[8] = 0x3A; // elem 0 = 10, elem 16 = 3 + 16 = 19
        q5_1[9] = 0x54; // elem 1 = 4 + 16 = 20, elem 17 = 5
        dequant_row_q5_1_to_f32(&q5_1, &mut out32);
        assert_eq!(out32[0], 10.0 * 2.0 - 1.0);
        assert_eq!(out32[1], 20.0 * 2.0 - 1.0);
        assert_eq!(out32[16], 19.0 * 2.0 - 1.0);
        assert_eq!(out32[17], 5.0 * 2.0 - 1.0);

        // AVX-512 vs scalar parity for row decoders (len=128 PLE rows and len=2048 embed rows)
        for &n in &[128usize, 2048usize] {
            let f16_raw: Vec<u8> = (0..n)
                .flat_map(|i| f32_to_f16((((i * 23 + 7) % 113) as f32 - 56.0) * 0.03).to_le_bytes())
                .collect();
            let mut f16_out = vec![0.0f32; n];
            dequant_row_f16_to_f32(&f16_raw, &mut f16_out);
            for i in 0..n {
                let ref_v = read_f16_le(&f16_raw, i * 2);
                assert!((f16_out[i] - ref_v).abs() < 1e-6, "f16 mismatch at {i}: {} vs {ref_v}", f16_out[i]);
            }

            let nblk_q8 = n / GGML_QK8_0;
            let mut q8_raw = vec![0u8; nblk_q8 * GGML_Q8_0_BYTES];
            for b in 0..nblk_q8 {
                let blk = &mut q8_raw[b * GGML_Q8_0_BYTES..(b + 1) * GGML_Q8_0_BYTES];
                blk[0..2].copy_from_slice(&f32_to_f16(0.025 * (1.0 + (b % 7) as f32)).to_le_bytes());
                for j in 0..32 {
                    blk[2 + j] = (((b * 17 + j * 13) % 251) as i32 - 125) as i8 as u8;
                }
            }
            let mut q8_out = vec![0.0f32; n];
            dequant_row_q8_0_to_f32(&q8_raw, &mut q8_out);
            for b in 0..nblk_q8 {
                let blk = &q8_raw[b * GGML_Q8_0_BYTES..(b + 1) * GGML_Q8_0_BYTES];
                let d = read_f16_le(blk, 0);
                for j in 0..32 {
                    let ref_v = d * (blk[2 + j] as i8 as f32);
                    assert!((q8_out[b * 32 + j] - ref_v).abs() < 1e-5, "q8 mismatch");
                }
            }

            let nblk_iq4 = n / GGML_QK4_NL;
            let mut iq4_raw = vec![0u8; nblk_iq4 * GGML_IQ4_NL_BYTES];
            for b in 0..nblk_iq4 {
                let blk = &mut iq4_raw[b * GGML_IQ4_NL_BYTES..(b + 1) * GGML_IQ4_NL_BYTES];
                blk[0..2].copy_from_slice(&f32_to_f16(0.015 * (1.0 + (b % 5) as f32)).to_le_bytes());
                for j in 0..16 {
                    let lo = ((b * 3 + j) & 15) as u8;
                    let hi = ((b * 7 + 15 - j) & 15) as u8;
                    blk[2 + j] = lo | (hi << 4);
                }
            }
            let mut iq4_out = vec![0.0f32; n];
            dequant_row_iq4_nl_to_f32(&iq4_raw, &mut iq4_out);
            for b in 0..nblk_iq4 {
                let blk = &iq4_raw[b * GGML_IQ4_NL_BYTES..(b + 1) * GGML_IQ4_NL_BYTES];
                let d = read_f16_le(blk, 0);
                let qs = &blk[2..18];
                for j in 0..16 {
                    let r0 = d * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32);
                    let r1 = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
                    assert!((iq4_out[b * 32 + j] - r0).abs() < 1e-5, "iq4 lo mismatch");
                    assert!((iq4_out[b * 32 + j + 16] - r1).abs() < 1e-5, "iq4 hi mismatch");
                }
            }
        }

        // Q8_0: d=0.5, signed i8
        let mut q8 = vec![0u8; GGML_Q8_0_BYTES];
        q8[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q8[2] = (-10i8) as u8;
        q8[33] = 25i8 as u8;
        dequant_row_q8_0_to_f32(&q8, &mut out32);
        assert_eq!(out32[0], -5.0);
        assert_eq!(out32[31], 12.5);

        // Q4_K: verify both j<4 and j>=4 get_scale_min_k4 branches + split nibble layout
        let mut q4k = vec![0u8; GGML_Q4_K_BYTES];
        q4k[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        q4k[2..4].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        // scales[0..12]: set j=0..3 and high bits for j=4..7
        q4k[4] = 0xC2; // j=0: sc=2, hi2=3 -> j=4 sc high=48
        q4k[5] = 0x43; // j=1: sc=3, hi2=1 -> j=5 sc high=16
        q4k[8] = 0x84; // j=0: m=4,  hi2=2 -> j=4 m  high=32
        q4k[9] = 0x05; // j=1: m=5
        q4k[12] = 0x71; // j=4: sc_lo=1 -> sc=49, m_lo=7 -> m=39
        q4k[13] = 0x26; // j=5: sc_lo=6 -> sc=22, m_lo=2 -> m=2
        q4k[16] = 0xB7; // chunk 0 l=0: elem 0 = 7, elem 32 = 11
        q4k[16 + 64] = 0x93; // chunk 2 l=0: elem 128 = 3, elem 160 = 9
        let mut out256 = [0.0f32; 256];
        dequant_row_q4_k_to_f32(&q4k, &mut out256);
        assert_eq!(out256[0], 2.0 * 7.0 - 0.5 * 4.0);
        assert_eq!(out256[32], 3.0 * 11.0 - 0.5 * 5.0);
        assert_eq!(out256[128], 49.0 * 3.0 - 0.5 * 39.0);
        assert_eq!(out256[160], 22.0 * 9.0 - 0.5 * 2.0);

        // Q5_K: verify qh bits across all 4 chunks (8 sub-blocks)
        let mut q5k = vec![0u8; GGML_Q5_K_BYTES];
        q5k[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        q5k[2..4].copy_from_slice(&f32_to_f16(0.0).to_le_bytes());
        for i in 0..4 {
            q5k[4 + i] = 1;
        }
        for i in 0..4 {
            q5k[12 + i] = 0x11;
        }
        q5k[16] = 0b1010_0101; // l=0 high bits set for sub-blocks 0, 2, 5, 7
        for c in 0..4 {
            q5k[48 + c * 32] = 0x23; // lo=3, hi=2
        }
        dequant_row_q5_k_to_f32(&q5k, &mut out256);
        assert_eq!(out256[0], 19.0);   // sub 0: 3 + 16
        assert_eq!(out256[32], 2.0);   // sub 1: 2
        assert_eq!(out256[64], 19.0);  // sub 2: 3 + 16
        assert_eq!(out256[96], 2.0);   // sub 3: 2
        assert_eq!(out256[128], 3.0);  // sub 4: 3
        assert_eq!(out256[160], 18.0); // sub 5: 2 + 16
        assert_eq!(out256[192], 3.0);  // sub 6: 3
        assert_eq!(out256[224], 18.0); // sub 7: 2 + 16

        // Q6_K: verify both halves, all 4 quarters, signed scales, -32 bias
        let mut q6k = vec![0u8; GGML_Q6_K_BYTES];
        q6k[208..210].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        q6k[192] = 3; // half 0 sc[0]
        q6k[194] = (-2i8) as u8; // half 0 sc[2]
        q6k[196] = 4; // half 0 sc[4]
        q6k[198] = (-5i8) as u8; // half 0 sc[6]
        q6k[200] = 2; // half 1 sc[0]
        q6k[0] = 0x5A; // q1 lo=10, q3 lo=5
        q6k[32] = 0xC1; // q2 lo=1, q4 lo=12
        q6k[128] = 0b11_10_01_00; // q1+=0, q2+=16, q3+=32, q4+=48
        q6k[64] = 0x07; // half 1 q1 lo=7
        q6k[160] = 0x02; // half 1 q1 += 32 -> 39 - 32 = 7
        dequant_row_q6_k_to_f32(&q6k, &mut out256);
        assert_eq!(out256[0], 0.25 * 3.0 * (10.0 - 32.0));
        assert_eq!(out256[32], 0.25 * (-2.0) * (17.0 - 32.0));
        assert_eq!(out256[64], 0.25 * 4.0 * (37.0 - 32.0));
        assert_eq!(out256[96], 0.25 * (-5.0) * (60.0 - 32.0));
        assert_eq!(out256[128], 0.25 * 2.0 * (39.0 - 32.0));
    }

    #[test]
    fn test_quantize_q8_k256_and_q8_32_parity() {
        let mut rng = Lcg(0xDEADBEEF_12345678);
        let x: Vec<f32> = (0..2048).map(|_| rng.next_f32() * 3.7).collect();
        let mut k_sc = vec![QuantActBlockK256::default(); 8];
        let mut k_av = vec![QuantActBlockK256::default(); 8];
        quantize_row_q8_k256_scalar(&x, &mut k_sc);
        quantize_row_q8_k256(&x, &mut k_av);
        for b in 0..8 {
            assert!((k_sc[b].d - k_av[b].d).abs() < 1e-6);
            assert_eq!(k_sc[b].qs, k_av[b].qs);
            assert_eq!(k_sc[b].bsums, k_av[b].bsums);
        }

        let mut q_sc = vec![QuantActBlockQ8_32::default(); 64];
        let mut q_av = vec![QuantActBlockQ8_32::default(); 64];
        quantize_row_q8_32_scalar(&x, &mut q_sc);
        quantize_row_q8_32(&x, &mut q_av);
        for b in 0..64 {
            assert!((q_sc[b].d - q_av[b].d).abs() < 1e-6);
            assert_eq!(q_sc[b].qs, q_av[b].qs);
            assert_eq!(q_sc[b].sum, q_av[b].sum);
        }
    }

    #[test]
    fn test_all_k_quant_gemms_parity_and_accuracy() {
        let pool = Zen5SpinPool::new(4, false);
        let shapes = [(1, 256), (2, 256), (3, 256), (4, 256), (5, 256), (65, 256), (130, 512)];
        let batches = [1, 2, 3, 4, 7, 17, 65];

        for (si, &(rows, cols)) in shapes.iter().enumerate() {
            let nblk = cols / GGML_QK_K;
            let mut rng = Lcg(0x1234_5678_9ABC_DEF0 ^ (si as u64 * 997));

            let q4_raw = make_k_quant_raw(&mut rng, rows, nblk, GGML_Q4_K_BYTES, &[0, 2]);
            let q5_raw = make_k_quant_raw(&mut rng, rows, nblk, GGML_Q5_K_BYTES, &[0, 2]);
            let q6_raw = make_k_quant_raw(&mut rng, rows, nblk, GGML_Q6_K_BYTES, &[208]);

            let mut w4 = vec![0.0f32; rows * cols];
            let mut w5 = vec![0.0f32; rows * cols];
            let mut w6 = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dequant_row_q4_k_to_f32(&q4_raw[r * nblk * GGML_Q4_K_BYTES..(r + 1) * nblk * GGML_Q4_K_BYTES], &mut w4[r * cols..(r + 1) * cols]);
                dequant_row_q5_k_to_f32(&q5_raw[r * nblk * GGML_Q5_K_BYTES..(r + 1) * nblk * GGML_Q5_K_BYTES], &mut w5[r * cols..(r + 1) * cols]);
                dequant_row_q6_k_to_f32(&q6_raw[r * nblk * GGML_Q6_K_BYTES..(r + 1) * nblk * GGML_Q6_K_BYTES], &mut w6[r * cols..(r + 1) * cols]);
            }

            let max_b = *batches.last().unwrap();
            let x_all: Vec<f32> = (0..max_b * cols).map(|_| rng.next_f32()).collect();
            let mut act_all = vec![QuantActBlockK256::default(); max_b * nblk];
            quantize_activations_q8_k256(&x_all, max_b, cols, &mut act_all);

            for &batch in &batches {
                let x = &x_all[..batch * cols];
                let act = &act_all[..batch * nblk];
                let mut y_sc = vec![0.0f32; batch * rows];
                let mut y_st = vec![0.0f32; batch * rows];
                let mut y_mt = vec![0.0f32; batch * rows];

                let min_cos = if batch * rows < 16 { 0.9995 } else { 0.9999 };
                // Q4_K
                ggml_q4_k_rows_scalar(&q4_raw, 0, rows, rows, nblk, act, batch, &mut y_sc);
                ggml_q4_k_batched_gemm_st(&q4_raw, rows, cols, act, batch, &mut y_st);
                ggml_q4_k_batched_gemm(&q4_raw, rows, cols, act, batch, &mut y_mt, &pool);
                let y_ref = ref_matmul_f32(&w4, rows, cols, x, batch);
                let e_q4 = max_abs_err(&y_sc, &y_st);
                assert!(e_q4 < 1e-3, "Q4_K st parity fail err={e_q4} ({rows}x{cols}, b={batch}) sc={:?} st={:?}", &y_sc[..y_sc.len().min(4)], &y_st[..y_st.len().min(4)]);
                assert!(max_abs_err(&y_st, &y_mt) < 1e-5, "Q4_K mt parity fail ({rows}x{cols}, b={batch})");
                assert!(cosine_sim(&y_ref, &y_st) >= min_cos, "Q4_K cos={} ({rows}x{cols}, b={batch})", cosine_sim(&y_ref, &y_st));

                // Q5_K
                ggml_q5_k_rows_scalar(&q5_raw, 0, rows, rows, nblk, act, batch, &mut y_sc);
                ggml_q5_k_batched_gemm_st(&q5_raw, rows, cols, act, batch, &mut y_st);
                ggml_q5_k_batched_gemm(&q5_raw, rows, cols, act, batch, &mut y_mt, &pool);
                let y_ref = ref_matmul_f32(&w5, rows, cols, x, batch);
                let e_q5 = max_abs_err(&y_sc, &y_st);
                assert!(e_q5 < 1e-3, "Q5_K st parity fail err={e_q5} ({rows}x{cols}, b={batch}) sc={:?} st={:?}", &y_sc[..y_sc.len().min(4)], &y_st[..y_st.len().min(4)]);
                assert!(max_abs_err(&y_st, &y_mt) < 1e-5, "Q5_K mt parity fail ({rows}x{cols}, b={batch})");
                assert!(cosine_sim(&y_ref, &y_st) >= min_cos, "Q5_K cos={} ({rows}x{cols}, b={batch})", cosine_sim(&y_ref, &y_st));

                // Q6_K
                ggml_q6_k_rows_scalar(&q6_raw, 0, rows, rows, nblk, act, batch, &mut y_sc);
                ggml_q6_k_batched_gemm_st(&q6_raw, rows, cols, act, batch, &mut y_st);
                ggml_q6_k_batched_gemm(&q6_raw, rows, cols, act, batch, &mut y_mt, &pool);
                let y_ref = ref_matmul_f32(&w6, rows, cols, x, batch);
                let e_q6 = max_abs_err(&y_sc, &y_st);
                assert!(e_q6 < 1e-3, "Q6_K st parity fail err={e_q6} ({rows}x{cols}, b={batch}) sc={:?} st={:?}", &y_sc[..y_sc.len().min(4)], &y_st[..y_st.len().min(4)]);
                assert!(max_abs_err(&y_st, &y_mt) < 1e-5, "Q6_K mt parity fail ({rows}x{cols}, b={batch})");
                assert!(cosine_sim(&y_ref, &y_st) >= min_cos, "Q6_K cos={} ({rows}x{cols}, b={batch})", cosine_sim(&y_ref, &y_st));
            }
        }
    }

    #[test]
    fn test_q8_0_iq4_nl_f32_gemms_parity_and_accuracy() {
        let pool = Zen5SpinPool::new(4, false);
        let shapes = [(1, 256), (2, 256), (3, 256), (4, 256), (5, 256), (65, 256), (130, 512), (33, 96)];
        let batches = [1, 2, 3, 4, 7, 17, 65];

        for (si, &(rows, cols)) in shapes.iter().enumerate() {
            let nblk = cols / GGML_QK8_0;
            let mut rng = Lcg(0xCAFE_BABE_0000_0001 ^ (si as u64 * 131));

            let q8_raw = make_k_quant_raw(&mut rng, rows, nblk, GGML_Q8_0_BYTES, &[0]);
            let iq4_raw = make_k_quant_raw(&mut rng, rows, nblk, GGML_IQ4_NL_BYTES, &[0]);
            let mut f32_raw = vec![0u8; rows * cols * 4];
            let mut wf = vec![0.0f32; rows * cols];
            for i in 0..wf.len() {
                let v = rng.next_f32();
                wf[i] = v;
                f32_raw[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }

            let mut w8 = vec![0.0f32; rows * cols];
            let mut w4 = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dequant_row_q8_0_to_f32(&q8_raw[r * nblk * GGML_Q8_0_BYTES..(r + 1) * nblk * GGML_Q8_0_BYTES], &mut w8[r * cols..(r + 1) * cols]);
                dequant_row_iq4_nl_to_f32(&iq4_raw[r * nblk * GGML_IQ4_NL_BYTES..(r + 1) * nblk * GGML_IQ4_NL_BYTES], &mut w4[r * cols..(r + 1) * cols]);
            }

            let max_b = *batches.last().unwrap();
            let x_all: Vec<f32> = (0..max_b * cols).map(|_| rng.next_f32()).collect();
            let mut act_all = vec![QuantActBlockQ8_32::default(); max_b * nblk];
            quantize_activations_q8_32(&x_all, max_b, cols, &mut act_all);

            for &batch in &batches {
                let x = &x_all[..batch * cols];
                let act = &act_all[..batch * nblk];
                let mut y_sc = vec![0.0f32; batch * rows];
                let mut y_st = vec![0.0f32; batch * rows];
                let mut y_mt = vec![0.0f32; batch * rows];

                // Q8_0
                ggml_q8_0_rows_scalar(&q8_raw, 0, rows, rows, nblk, act, batch, &mut y_sc);
                ggml_q8_0_batched_gemm_st(&q8_raw, rows, cols, act, batch, &mut y_st);
                ggml_q8_0_batched_gemm(&q8_raw, rows, cols, act, batch, &mut y_mt, &pool);
                let y_ref = ref_matmul_f32(&w8, rows, cols, x, batch);
                assert!(max_abs_err(&y_sc, &y_st) < 1e-4, "Q8_0 st parity fail ({rows}x{cols}, b={batch})");
                assert!(max_abs_err(&y_st, &y_mt) < 1e-5, "Q8_0 mt parity fail ({rows}x{cols}, b={batch})");
                assert!(cosine_sim(&y_ref, &y_st) >= 0.9999, "Q8_0 cos={} ({rows}x{cols}, b={batch})", cosine_sim(&y_ref, &y_st));

                // IQ4_NL
                ggml_iq4_nl_rows_scalar(&iq4_raw, 0, rows, rows, nblk, act, batch, &mut y_sc);
                ggml_iq4_nl_batched_gemm_st(&iq4_raw, rows, cols, act, batch, &mut y_st);
                ggml_iq4_nl_batched_gemm(&iq4_raw, rows, cols, act, batch, &mut y_mt, &pool);
                let y_ref = ref_matmul_f32(&w4, rows, cols, x, batch);
                assert!(max_abs_err(&y_sc, &y_st) < 1e-4, "IQ4_NL st parity fail ({rows}x{cols}, b={batch})");
                assert!(max_abs_err(&y_st, &y_mt) < 1e-5, "IQ4_NL mt parity fail ({rows}x{cols}, b={batch})");
                assert!(cosine_sim(&y_ref, &y_st) >= 0.9999, "IQ4_NL cos={} ({rows}x{cols}, b={batch})", cosine_sim(&y_ref, &y_st));

                // F32
                ggml_f32_rows_scalar(&f32_raw, 0, rows, rows, cols, x, batch, &mut y_sc);
                ggml_f32_batched_gemm_st(&f32_raw, rows, cols, x, batch, &mut y_st);
                ggml_f32_batched_gemm(&f32_raw, rows, cols, x, batch, &mut y_mt, &pool);
                let y_ref = ref_matmul_f32(&wf, rows, cols, x, batch);
                assert!(max_abs_err(&y_sc, &y_st) < 1e-4, "F32 st parity fail ({rows}x{cols}, b={batch})");
                assert!(max_abs_err(&y_st, &y_mt) < 1e-5, "F32 mt parity fail ({rows}x{cols}, b={batch})");
                assert!(cosine_sim(&y_ref, &y_st) >= 0.999999, "F32 cos={} ({rows}x{cols}, b={batch})", cosine_sim(&y_ref, &y_st));
            }
        }
    }

    #[test]
    fn test_q8_0_prepacked_k4_tile_bit_identical() {
        if !has_avx512_vnni_vl() {
            return;
        }
        let (rows, cols) = (8usize, 512usize);
        let nblk = cols / GGML_QK8_0;
        let mut rng = Lcg(0x5EED_0000_0000_0042);
        let raw = make_k_quant_raw(&mut rng, rows, nblk, GGML_Q8_0_BYTES, &[0]);
        let row_bytes = nblk * GGML_Q8_0_BYTES;
        let pool = Zen5SpinPool::new(4, false);

        for &batch in &[2usize, 3, 4] {
            let x: Vec<f32> = (0..batch * cols).map(|_| rng.next_f32()).collect();
            let mut act = vec![QuantActBlockQ8_32::default(); batch * nblk];
            quantize_activations_q8_32(&x, batch, cols, &mut act);
            let mut y_ref = vec![0.0f32; batch * rows];
            let mut y_pre = vec![0.0f32; batch * rows];
            unsafe {
                let n_pairs = nblk / 2;
                let mut pre_ad = vec![std::arch::x86_64::_mm512_setzero_ps(); batch * n_pairs * 2];
                let mut pre_nb = vec![std::arch::x86_64::_mm_setzero_ps(); n_pairs * 2];
                q8_0_prepack_act_pairs(&act, batch, nblk, &mut pre_ad, &mut pre_nb);
                for r in (0..rows).step_by(4) {
                    let rp = raw.as_ptr().add(r * row_bytes);
                    match batch {
                        2 => {
                            q8_0_4rows_k_tile::<2>(rp, row_bytes, nblk, rows, r, &act, 0, &mut y_ref);
                            q8_0_4rows_k_pre::<2>(rp, row_bytes, n_pairs, rows, r, pre_ad.as_ptr(), pre_nb.as_ptr(), n_pairs * 2, 0, &mut y_pre);
                        }
                        3 => {
                            q8_0_4rows_k_tile::<3>(rp, row_bytes, nblk, rows, r, &act, 0, &mut y_ref);
                            q8_0_4rows_k_pre::<3>(rp, row_bytes, n_pairs, rows, r, pre_ad.as_ptr(), pre_nb.as_ptr(), n_pairs * 2, 0, &mut y_pre);
                        }
                        _ => {
                            q8_0_4rows_k_tile::<4>(rp, row_bytes, nblk, rows, r, &act, 0, &mut y_ref);
                            q8_0_4rows_k_pre::<4>(rp, row_bytes, n_pairs, rows, r, pre_ad.as_ptr(), pre_nb.as_ptr(), n_pairs * 2, 0, &mut y_pre);
                        }
                    }
                }
            }
            for (i, (a, b)) in y_ref.iter().zip(&y_pre).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "K={batch} idx={i} prepacked tile must be bit-identical");
            }
        }

        // Full batched GEMM parity (prepacked hoisted path vs direct k_tile) across batch=2,3,4,7
        let (rows_f, cols_f) = (32usize, 512usize);
        let nblk_f = cols_f / GGML_QK8_0;
        let raw_f = make_k_quant_raw(&mut rng, rows_f, nblk_f, GGML_Q8_0_BYTES, &[0]);
        for &batch in &[2usize, 3, 4, 7] {
            let x: Vec<f32> = (0..batch * cols_f).map(|_| rng.next_f32()).collect();
            let mut act = vec![QuantActBlockQ8_32::default(); batch * nblk_f];
            quantize_activations_q8_32(&x, batch, cols_f, &mut act);
            let mut y_ref = vec![0.0f32; batch * rows_f];
            let mut y_mt = vec![0.0f32; batch * rows_f];
            let mut y_st = vec![0.0f32; batch * rows_f];
            unsafe {
                ggml_q8_0_rows_avx512_vnni(&raw_f, 0, rows_f, rows_f, nblk_f, &act, batch, &mut y_ref, None);
            }
            ggml_q8_0_batched_gemm_st(&raw_f, rows_f, cols_f, &act, batch, &mut y_st);
            ggml_q8_0_batched_gemm(&raw_f, rows_f, cols_f, &act, batch, &mut y_mt, &pool);
            for (i, (a, b)) in y_ref.iter().zip(&y_st).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "batch={batch} st idx={i}");
            }
            for (i, (a, b)) in y_ref.iter().zip(&y_mt).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "batch={batch} mt idx={i}");
            }
        }
    }

    #[test]
    fn test_ggml_q8_0_lm_head_topk_matches_full_gemm() {
        let pool = Zen5SpinPool::new(4, false);
        let rows = 131usize;
        let cols = 128usize;
        let nblk = cols / GGML_QK8_0;
        let mut rng = Lcg(0xBEEF_CAFE_1234_5678);
        let raw = make_k_quant_raw(&mut rng, rows, nblk, GGML_Q8_0_BYTES, &[0]);

        for &batch in &[1usize, 3usize, 5usize] {
            let x: Vec<f32> = (0..batch * cols).map(|_| rng.next_f32()).collect();
            let mut act = vec![QuantActBlockQ8_32::default(); batch * nblk];
            quantize_activations_q8_32(&x, batch, cols, &mut act);
            let mut full_y = vec![0.0f32; batch * rows];
            ggml_q8_0_batched_gemm(&raw, rows, cols, &act, batch, &mut full_y, &pool);

            let top_k = 6usize;
            let row_offset = 17usize;
            let mut seen_bits = vec![0u64; 8];
            seen_bits[0] = 0b0010_1010_0000_0000_0000;
            let pen = LmHeadPenaltySpec {
                seen_bits: &seen_bits,
                extra_draft: &[],
                extra_base_len: 0,
                penalty: 1.25,
            };
            let mut scratch = vec![(usize::MAX, f32::NEG_INFINITY); pool.num_threads() * batch * top_k];
            let mut out_topk = vec![(usize::MAX, f32::NEG_INFINITY); batch * top_k];
            let mut out_counts = vec![0usize; batch];
            ggml_q8_0_lm_head_topk_par(
                &raw,
                rows,
                cols,
                row_offset,
                &act,
                batch,
                top_k,
                Some(pen),
                &pool,
                &mut scratch,
                &mut out_topk,
                &mut out_counts,
            );
            for t in 0..batch {
                assert_eq!(out_counts[t], top_k);
                let mut ref_items: Vec<(usize, f32)> = (0..rows)
                    .map(|r| {
                        let gid = row_offset + r;
                        (gid, full_y[t * rows + r] - pen.penalty_for_token(gid, t))
                    })
                    .collect();
                ref_items.sort_unstable_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                for i in 0..top_k {
                    let (gid, gv) = out_topk[t * top_k + i];
                    let (eid, ev) = ref_items[i];
                    assert_eq!(gid, eid, "batch={batch} t={t} rank={i}: got {gid} vs {eid}");
                    assert!((gv - ev).abs() < 1e-4, "batch={batch} t={t} rank={i}: {gv} vs {ev}");
                }
            }
        }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Align64Bytes([u8; 64]);

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Align16Bytes([u8; 16]);

#[inline]
fn trim_q8_pre_tls(ad_buf: &mut Vec<Align64Bytes>, nb_buf: &mut Vec<Align16Bytes>) {
    const MAX_RETAINED_AD: usize = 32_768; // 2 MiB max retained per thread
    const MAX_RETAINED_NB: usize = 16_384;
    if ad_buf.capacity() > MAX_RETAINED_AD {
        ad_buf.truncate(MAX_RETAINED_AD);
        ad_buf.shrink_to_fit();
    }
    if nb_buf.capacity() > MAX_RETAINED_NB {
        nb_buf.truncate(MAX_RETAINED_NB);
        nb_buf.shrink_to_fit();
    }
}

/// Dispatches row range `[r_start..r_end]` into disjoint output memory without ever creating
/// overlapping `&mut [f32]` slices across worker threads (eliminates Rust/LLVM `noalias` UB).
#[inline]
fn dispatch_disjoint_strided_rows<F>(
    raw: &[u8],
    row_bytes: usize,
    total_rows: usize,
    r_start: usize,
    r_end: usize,
    batch_size: usize,
    y_base_addr: usize,
    mut compute_sub: F,
) where
    F: FnMut(&[u8], usize, &mut [f32]),
{
    let sub_rows = r_end.saturating_sub(r_start);
    if sub_rows == 0 || batch_size == 0 {
        return;
    }
    let y_base = y_base_addr as *mut f32;
    if batch_size == 1 {
        let sub_raw = &raw[r_start * row_bytes..r_end * row_bytes];
        let disjoint_y = unsafe { std::slice::from_raw_parts_mut(y_base.add(r_start), sub_rows) };
        compute_sub(sub_raw, sub_rows, disjoint_y);
        return;
    }
    const TILE_ROWS: usize = 128;
    std::thread_local! {
        static STRIDED_Y_TLS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    STRIDED_Y_TLS.with(|cell| {
        let mut tls_buf = cell.borrow_mut();
        let need = batch_size * TILE_ROWS.min(sub_rows);
        if tls_buf.len() < need {
            tls_buf.resize(need, 0.0f32);
        }
        let mut r0 = r_start;
        while r0 < r_end {
            let n_r = (r_end - r0).min(TILE_ROWS);
            let sub_raw = &raw[r0 * row_bytes..(r0 + n_r) * row_bytes];
            let tile_sl = &mut tls_buf[..batch_size * n_r];
            compute_sub(sub_raw, n_r, tile_sl);
            unsafe {
                for t in 0..batch_size {
                    std::ptr::copy_nonoverlapping(
                        tile_sl.as_ptr().add(t * n_r),
                        y_base.add(t * total_rows + r0),
                        n_r,
                    );
                }
            }
            r0 += n_r;
        }
    });
}

// ---------------------------------------------------------------------------
// Row-range ST entrypoints (for B=1 heterogeneous tile splitting) & Q8_0 Top-K
// ---------------------------------------------------------------------------

#[inline]
pub fn ggml_q4_k_rows_range_st(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    cols: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_sub: &mut [f32],
) {
    let sub_rows = r_end.saturating_sub(r_start);
    let rb = (cols / GGML_QK_K) * GGML_Q4_K_BYTES;
    ggml_q4_k_batched_gemm_st(&raw_bytes[r_start * rb..r_end * rb], sub_rows, cols, act_batch, batch_size, y_sub);
}

#[inline]
pub fn ggml_q5_k_rows_range_st(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    cols: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_sub: &mut [f32],
) {
    let sub_rows = r_end.saturating_sub(r_start);
    let rb = (cols / GGML_QK_K) * GGML_Q5_K_BYTES;
    ggml_q5_k_batched_gemm_st(&raw_bytes[r_start * rb..r_end * rb], sub_rows, cols, act_batch, batch_size, y_sub);
}

#[inline]
pub fn ggml_q6_k_rows_range_st(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    cols: usize,
    act_batch: &[QuantActBlockK256],
    batch_size: usize,
    y_sub: &mut [f32],
) {
    let sub_rows = r_end.saturating_sub(r_start);
    let rb = (cols / GGML_QK_K) * GGML_Q6_K_BYTES;
    ggml_q6_k_batched_gemm_st(&raw_bytes[r_start * rb..r_end * rb], sub_rows, cols, act_batch, batch_size, y_sub);
}

#[inline]
pub fn ggml_q8_0_rows_range_st(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    cols: usize,
    act_batch: &[QuantActBlockQ8_32],
    batch_size: usize,
    y_sub: &mut [f32],
) {
    let sub_rows = r_end.saturating_sub(r_start);
    let rb = (cols / GGML_QK8_0) * GGML_Q8_0_BYTES;
    ggml_q8_0_batched_gemm_st(&raw_bytes[r_start * rb..r_end * rb], sub_rows, cols, act_batch, batch_size, y_sub);
}

#[inline]
pub fn ggml_iq4_nl_rows_range_st(
    raw_bytes: &[u8],
    r_start: usize,
    r_end: usize,
    cols: usize,
    act_batch: &[QuantActBlockQ8_32],
    batch_size: usize,
    y_sub: &mut [f32],
) {
    let sub_rows = r_end.saturating_sub(r_start);
    let rb = (cols / GGML_QK4_NL) * GGML_IQ4_NL_BYTES;
    ggml_iq4_nl_batched_gemm_st(&raw_bytes[r_start * rb..r_end * rb], sub_rows, cols, act_batch, batch_size, y_sub);
}

/// Fused parallel GGML `Q8_0` `lm_head` + presence penalty + Top-K selection (`0` logits DRAM write).
#[allow(clippy::too_many_arguments)]
pub fn ggml_q8_0_lm_head_topk_par(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    row_offset: usize,
    act_batch: &[QuantActBlockQ8_32],
    batch_size: usize,
    top_k: usize,
    penalty: Option<LmHeadPenaltySpec<'_>>,
    pool: &Zen5SpinPool,
    scratch_worker_topk: &mut [(usize, f32)],
    out_topk: &mut [(usize, f32)],
    out_counts: &mut [usize],
) {
    let single_pen = [penalty.filter(|p| p.penalty > 0.0)];
    let slice: &[Option<LmHeadPenaltySpec<'_>>] = if single_pen[0].is_some() {
        &single_pen
    } else {
        &[]
    };
    ggml_q8_0_lm_head_topk_par_per_slot(
        raw_bytes,
        rows,
        cols,
        row_offset,
        act_batch,
        batch_size,
        top_k,
        slice,
        pool,
        scratch_worker_topk,
        out_topk,
        out_counts,
    );
}

/// Per-slot fused parallel GGML `Q8_0` `lm_head` + presence penalty + Top-K selection (`0` logits DRAM write).
#[allow(clippy::too_many_arguments)]
pub fn ggml_q8_0_lm_head_topk_par_per_slot(
    raw_bytes: &[u8],
    rows: usize,
    cols: usize,
    row_offset: usize,
    act_batch: &[QuantActBlockQ8_32],
    batch_size: usize,
    top_k: usize,
    per_slot_penalties: &[Option<LmHeadPenaltySpec<'_>>],
    pool: &Zen5SpinPool,
    scratch_worker_topk: &mut [(usize, f32)],
    out_topk: &mut [(usize, f32)],
    out_counts: &mut [usize],
) {
    if batch_size == 0 || rows == 0 || top_k == 0 {
        for c in out_counts.iter_mut().take(batch_size) {
            *c = 0;
        }
        return;
    }
    assert_eq!(cols % GGML_QK8_0, 0, "Q8_0 cols must be multiple of 32");
    let nblk = cols / GGML_QK8_0;
    let row_bytes = nblk * GGML_Q8_0_BYTES;
    assert!(raw_bytes.len() >= rows * row_bytes);
    let k = top_k.min(64).min(rows);
    let num_threads = pool.num_threads().max(1);
    assert!(act_batch.len() >= batch_size * nblk);
    assert!(scratch_worker_topk.len() >= num_threads * batch_size * k);
    assert!(out_topk.len() >= batch_size * k);
    assert!(out_counts.len() >= batch_size);
    assert!(
        per_slot_penalties.len() <= 1 || per_slot_penalties.len() >= batch_size,
        "per_slot_penalties must be empty, len 1, or >= batch_size"
    );

    const MAX_BATCH_STACK: usize = 16;
    if batch_size > MAX_BATCH_STACK {
        let mut t_off = 0usize;
        while t_off < batch_size {
            let t_len = (batch_size - t_off).min(MAX_BATCH_STACK);
            let sub_pen_buf: [Option<LmHeadPenaltySpec<'_>>; 1];
            let sub_pen: &[Option<LmHeadPenaltySpec<'_>>] = if per_slot_penalties.is_empty() {
                &[]
            } else if per_slot_penalties.len() == 1 {
                sub_pen_buf = [per_slot_penalties[0].map(|p| LmHeadPenaltySpec {
                    seen_bits: p.seen_bits,
                    extra_draft: p.extra_draft,
                    extra_base_len: p.extra_base_len + t_off,
                    penalty: p.penalty,
                })];
                &sub_pen_buf
            } else {
                &per_slot_penalties[t_off..t_off + t_len]
            };
            ggml_q8_0_lm_head_topk_par_per_slot(
                raw_bytes,
                rows,
                cols,
                row_offset,
                &act_batch[t_off * nblk..(t_off + t_len) * nblk],
                t_len,
                k,
                sub_pen,
                pool,
                scratch_worker_topk,
                &mut out_topk[t_off * k..(t_off + t_len) * k],
                &mut out_counts[t_off..t_off + t_len],
            );
            t_off += t_len;
        }
        return;
    }

    let use_avx = has_avx512_vnni_vl();
    let chunk_mult = if rows <= 1024 { 4 } else { 8 };
    let target_chunks = num_threads * chunk_mult;
    let chunk_rows = (((rows + target_chunks - 1) / target_chunks).max(16) + 3) & !3;
    let cursor = std::sync::atomic::AtomicUsize::new(0);
    let raw_addr = raw_bytes.as_ptr() as usize;
    let raw_len = raw_bytes.len();
    let act_addr = act_batch.as_ptr() as usize;
    let act_len = act_batch.len();
    let scratch_addr = scratch_worker_topk.as_mut_ptr() as usize;

    pool.ensure_caller_pinned();
    let run_workers = |pre_top_opt: Option<(usize, usize)>| {
        let _ = pre_top_opt;
        pool.parallel_for_workers(|worker_idx, _nt| {
            let raw = unsafe { std::slice::from_raw_parts(raw_addr as *const u8, raw_len) };
            let act = unsafe {
                std::slice::from_raw_parts(act_addr as *const QuantActBlockQ8_32, act_len)
            };
            let mut trackers = [LocalTopK::new(k); MAX_BATCH_STACK];
            let mut tile_y = [0.0f32; MAX_BATCH_STACK * 64];
            loop {
                let r_start = cursor.fetch_add(chunk_rows, std::sync::atomic::Ordering::Relaxed);
                if r_start >= rows {
                    break;
                }
                let r_end = (r_start + chunk_rows).min(rows);
                let mut r0 = r_start;
                while r0 < r_end {
                    let n_r = (r_end - r0).min(64);
                    let sub_raw = &raw[r0 * row_bytes..(r0 + n_r) * row_bytes];
                    let y_sl = &mut tile_y[..batch_size * n_r];
                    if use_avx {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            let pre_p = pre_top_opt.map(|(ad, nb)| {
                                (
                                    ad as *const std::arch::x86_64::__m512,
                                    nb as *const std::arch::x86_64::__m128,
                                )
                            });
                            ggml_q8_0_rows_avx512_vnni(
                                sub_raw, 0, n_r, n_r, nblk, act, batch_size, y_sl, pre_p,
                            );
                        }
                    } else {
                        ggml_q8_0_rows_scalar(sub_raw, 0, n_r, n_r, nblk, act, batch_size, y_sl);
                    }
                    for t in 0..batch_size {
                        let row_off = t * n_r;
                        let tr = &mut trackers[t];
                        for ri in 0..n_r {
                            let raw_v = y_sl[row_off + ri];
                            if tr.len < tr.k || raw_v >= tr.min_val {
                                let gid = row_offset + r0 + ri;
                                let v = raw_v - eval_per_slot_penalty(per_slot_penalties, gid, t);
                                tr.push(gid, v);
                            }
                        }
                    }
                    r0 += n_r;
                }
            }
            let base = (worker_idx * batch_size) * k;
            unsafe {
                let dst_base = (scratch_addr as *mut (usize, f32)).add(base);
                for t in 0..batch_size {
                    let dst = std::slice::from_raw_parts_mut(dst_base.add(t * k), k);
                    trackers[t].write_into(dst);
                }
            }
        });
    };

    #[cfg(target_arch = "x86_64")]
    {
        let use_pre = use_avx && batch_size >= 2 && nblk % 2 == 0 && nblk >= 2;
        if use_pre {
            let n_pairs = nblk / 2;
            let n_groups = (batch_size + 3) / 4;
            let need_ad = batch_size * n_pairs * 2;
            let need_nb = n_groups * n_pairs * 2;
            thread_local! {
                static Q8_PRE_TOPK: std::cell::RefCell<(Vec<Align64Bytes>, Vec<Align16Bytes>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
            }
            Q8_PRE_TOPK.with(|c| {
                {
                    let mut bufs = c.borrow_mut();
                    let (ref mut ad_buf, ref mut nb_buf) = *bufs;
                    if ad_buf.len() < need_ad {
                        ad_buf.resize(need_ad, Align64Bytes([0u8; 64]));
                    }
                    if nb_buf.len() < need_nb {
                        nb_buf.resize(need_nb, Align16Bytes([0u8; 16]));
                    }
                    unsafe {
                        let ad_m512 = std::slice::from_raw_parts_mut(
                            ad_buf.as_mut_ptr() as *mut std::arch::x86_64::__m512,
                            need_ad,
                        );
                        let nb_m128 = std::slice::from_raw_parts_mut(
                            nb_buf.as_mut_ptr() as *mut std::arch::x86_64::__m128,
                            need_nb,
                        );
                        q8_0_prepack_act_pairs(act_batch, batch_size, nblk, ad_m512, nb_m128);
                    }
                }
                {
                    let pre_borrow = c.borrow();
                    run_workers(Some((
                        pre_borrow.0.as_ptr() as usize,
                        pre_borrow.1.as_ptr() as usize,
                    )));
                }
                let mut bufs = c.borrow_mut();
                let (ref mut ad_buf, ref mut nb_buf) = *bufs;
                trim_q8_pre_tls(ad_buf, nb_buf);
            });
        } else {
            run_workers(None);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        run_workers(None);
    }

    for t in 0..batch_size {
        let mut merged = LocalTopK::new(k);
        for w in 0..num_threads {
            let base = (w * batch_size + t) * k;
            for i in 0..k {
                let (rid, val) = scratch_worker_topk[base + i];
                if rid != usize::MAX {
                    merged.push(rid, val);
                }
            }
        }
        let n_valid = merged.len;
        let out_sl = &mut out_topk[t * k..t * k + n_valid];
        out_sl.copy_from_slice(&merged.items[..n_valid]);
        out_sl.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        out_counts[t] = n_valid;
    }
}
