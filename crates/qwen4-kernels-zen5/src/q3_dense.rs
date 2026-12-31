//! AVX-512 VBMI+VNNI 3-bit (`Q3_2p1` / `NF3_opt`, `3.25 bpw`) 4-row-tiled 面板矩阵乘内核。
//!
//! 权重格式（每 `64` 个权重 / 行占 `24 B` + 每行 `2 B` BF16 缩放，合计 `26 B / 64 = 3.25 bpw`，较 `Q4_0` `34 B` 省 **`-23.5%`**）：
//! - `lo2[0..16]`：每字节压缩 4 个 `even/odd` 重排后的 2-bit 低位索引：
//!   `lo2[i] = (idx[i] & 3) | ((idx[16+i] & 3) << 2) | ((idx[32+i] & 3) << 4) | ((idx[48+i] & 3) << 6)`
//! - `hi_mask[16..24]`：小端 `u64` 位图，第 `j` 位存放 `idx[j] >> 2`（`0..64` 严格对齐 `QuantActBlock64` 的奇偶布局）。
//! - AVX-512 解包仅需 5 条单周期指令：
//!   `broadcast_i32x4 -> srlv_epi32 -> and 0x03 -> mask_add_epi8(+4, hi_mask) -> permutexvar_epi8(lut8)`。

use crate::nf4::{Nf4QuantStateView, QuantActBlock64, K_NF4_CODEBOOK};
use crate::q8_dense::{bf16_to_f32, f32_to_bf16};

/// 8-level RMS-Refit `NF3_opt` 量化码本（范围 `[-127, 127]`）。
pub const K_NF3_I8_LUT8: [i8; 8] = [-127, -75, -36, -8, 12, 42, 79, 127];

/// `K_NF3_I8_LUT8` 整体 `+128` 偏移后的 `u8` 码本，精确匹配 `QuantActBlock64.neg128_sum_scale`。
#[repr(align(64))]
struct AlignedLut64([u8; 64]);

const K_NF3_U8_LUT64: AlignedLut64 = AlignedLut64([
    1, 53, 92, 120, 140, 170, 207, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0,
]);

/// 4-row-tiled 3-bit (`Q3_2p1`) 只读面板矩阵视图。
#[derive(Clone, Copy)]
pub struct CompactQ3MatrixView<'a> {
    pub rows: usize,
    pub cols: usize,
    pub panel_bytes: usize,
    pub scales_bytes: usize,
    pub panel_data: &'a [u8],
}

impl<'a> CompactQ3MatrixView<'a> {
    #[inline]
    pub fn layout_for(rows: usize, cols: usize) -> (usize, usize, usize) {
        let nblk = cols / 64;
        let scales_bytes = nblk * 8;
        let panel_bytes = scales_bytes + nblk * 96; // 4 rows * 24 bytes (16B lo2 + 8B hi_mask)
        let num_panels = (rows + 3) / 4;
        (panel_bytes, scales_bytes, num_panels * panel_bytes)
    }

    #[inline]
    pub fn row_range_view(&self, r_start: usize, r_end: usize) -> Option<CompactQ3MatrixView<'a>> {
        if r_start >= r_end || r_end > self.rows || r_start % 4 != 0 {
            return None;
        }
        let p_start = r_start / 4;
        let num_panels = (r_end - r_start + 3) / 4;
        let byte_start = p_start * self.panel_bytes;
        let byte_end = byte_start + num_panels * self.panel_bytes;
        if byte_end > self.panel_data.len() {
            return None;
        }
        Some(CompactQ3MatrixView {
            rows: r_end - r_start,
            cols: self.cols,
            panel_bytes: self.panel_bytes,
            scales_bytes: self.scales_bytes,
            panel_data: &self.panel_data[byte_start..byte_end],
        })
    }
}

/// 将 bitsandbytes NF4 双重量化视图通过 3 轮 RMS-Refit 量化重排进 4-row-tiled 3-bit (`NF3_opt`) 面板。
pub fn pack_nf4_view_into_q3_panels(view: &Nf4QuantStateView<'_>, dst: &mut [u8]) {
    assert_eq!(
        view.blocksize, 64,
        "pack_nf4_view_into_q3_panels requires blocksize=64"
    );
    assert_eq!(
        view.in_cols % 64,
        0,
        "pack_nf4_view_into_q3_panels requires in_cols divisible by 64"
    );
    let (_, _, total_bytes) = CompactQ3MatrixView::layout_for(view.out_rows, view.in_cols);
    assert_eq!(
        dst.len(),
        total_bytes,
        "pack_nf4_view_into_q3_panels dst len mismatch"
    );

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512vbmi")
    {
        unsafe {
            pack_nf4_view_into_q3_panels_avx512(view, dst);
        }
        return;
    }
    pack_nf4_view_into_q3_panels_scalar(view, dst);
}

#[inline]
fn pack_nf4_q3_block_scalar(
    packed_weights: &[u8],
    src_off: usize,
    absmax: f32,
    cb: &[f32; 8],
    mids: &[f32; 7],
    inv_127: f32,
    dst: &mut [u8],
    sc_off: usize,
    row_off: usize,
) {
    let mut w_eo = [0.0f32; 64];
    let mut sq_sum = 0.0f32;
    for i in 0..32usize {
        let byte = packed_weights[src_off + i];
        let we = K_NF4_CODEBOOK[(byte >> 4) as usize] * absmax;
        let wo = K_NF4_CODEBOOK[(byte & 0x0f) as usize] * absmax;
        w_eo[i] = we;
        w_eo[32 + i] = wo;
        sq_sum = we.mul_add(we, wo.mul_add(wo, sq_sum));
    }

    let rms = (sq_sum * (1.0f32 / 64.0f32) + 1e-12f32).sqrt();
    let mut sc = (rms * 2.5f32).max(1e-12f32);
    let mut idx_eo = [0u8; 64];

    for _ in 0..3 {
        let inv_sc = 1.0f32 / sc;
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for j in 0..64usize {
            let wn = w_eo[j] * inv_sc;
            let mut q = 0usize;
            if wn > mids[3] {
                q = 4;
                if wn > mids[5] {
                    q = if wn > mids[6] { 7 } else { 6 };
                } else if wn > mids[4] {
                    q = 5;
                }
            } else if wn > mids[1] {
                q = if wn > mids[2] { 3 } else { 2 };
            } else if wn > mids[0] {
                q = 1;
            }
            idx_eo[j] = q as u8;
            let c = cb[q];
            num = w_eo[j].mul_add(c, num);
            den = c.mul_add(c, den);
        }
        if den > 1e-12f32 {
            sc = (num / den).max(1e-12f32);
        }
    }

    let sc_bf16 = f32_to_bf16(sc * inv_127).to_le_bytes();
    dst[sc_off] = sc_bf16[0];
    dst[sc_off + 1] = sc_bf16[1];

    for i in 0..16usize {
        dst[row_off + i] = (idx_eo[i] & 3)
            | ((idx_eo[16 + i] & 3) << 2)
            | ((idx_eo[32 + i] & 3) << 4)
            | ((idx_eo[48 + i] & 3) << 6);
    }
    let mut hi_mask = 0u64;
    for j in 0..64usize {
        hi_mask |= (((idx_eo[j] >> 2) & 1) as u64) << j;
    }
    dst[row_off + 16..row_off + 24].copy_from_slice(&hi_mask.to_le_bytes());
}

fn pack_nf4_view_into_q3_panels_scalar(view: &Nf4QuantStateView<'_>, dst: &mut [u8]) {
    let (panel_bytes, scales_bytes, _) =
        CompactQ3MatrixView::layout_for(view.out_rows, view.in_cols);
    dst.fill(0);

    let mut cb = [0.0f32; 8];
    let mut mids = [0.0f32; 7];
    let inv_127 = 1.0f32 / 127.0f32;
    for i in 0..8 {
        cb[i] = (K_NF3_I8_LUT8[i] as f32) * inv_127;
    }
    for i in 0..7 {
        mids[i] = 0.5f32 * (cb[i] + cb[i + 1]);
    }

    let nblk = view.in_cols / 64;
    let num_panels = (view.out_rows + 3) / 4;
    let nested_pow2 = view.nested_blocksize.is_power_of_two();
    let nested_shift = view.nested_blocksize.trailing_zeros();

    for p_idx in 0..num_panels {
        let panel_off = p_idx * panel_bytes;
        let pk_base = panel_off + scales_bytes;
        for r_in in 0..4usize {
            let row = p_idx * 4 + r_in;
            if row >= view.out_rows {
                continue; // padded rows stay zeroed
            }
            for b in 0..nblk {
                let blk_idx = row * nblk + b;
                let absmax = if let Some(qa) = view.q_absmax_u8 {
                    let ni = if nested_pow2 {
                        blk_idx >> nested_shift
                    } else {
                        blk_idx / view.nested_blocksize
                    };
                    view.nested_code[qa[blk_idx] as usize]
                        .mul_add(view.nested_absmax[ni], view.nested_offset)
                } else if let Some(ra) = view.raw_absmax_f32 {
                    ra[blk_idx]
                } else {
                    1.0
                };
                pack_nf4_q3_block_scalar(
                    view.packed_weights,
                    blk_idx * 32,
                    absmax,
                    &cb,
                    &mids,
                    inv_127,
                    dst,
                    panel_off + b * 8 + r_in * 2,
                    pk_base + b * 96 + r_in * 24,
                );
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512dq")]
unsafe fn pack_nf4_view_into_q3_panels_avx512(view: &Nf4QuantStateView<'_>, dst: &mut [u8]) {
    use std::arch::x86_64::*;

    let (panel_bytes, scales_bytes, _) =
        CompactQ3MatrixView::layout_for(view.out_rows, view.in_cols);

    let mut cb = [0.0f32; 8];
    let mut mids = [0.0f32; 7];
    let inv_127 = 1.0f32 / 127.0f32;
    for i in 0..8 {
        cb[i] = (K_NF3_I8_LUT8[i] as f32) * inv_127;
    }
    for i in 0..7 {
        mids[i] = 0.5f32 * (cb[i] + cb[i + 1]);
    }

    let mut cb_pad = [0.0f32; 16];
    cb_pad[..8].copy_from_slice(&cb);
    let u_vec = _mm512_loadu_ps(K_NF4_CODEBOOK.as_ptr());
    let u_sq_vec = _mm512_mul_ps(u_vec, u_vec);
    let cb_vec = _mm512_loadu_ps(cb_pad.as_ptr());
    let mid_vecs: [__m512; 7] = [
        _mm512_set1_ps(mids[0]),
        _mm512_set1_ps(mids[1]),
        _mm512_set1_ps(mids[2]),
        _mm512_set1_ps(mids[3]),
        _mm512_set1_ps(mids[4]),
        _mm512_set1_ps(mids[5]),
        _mm512_set1_ps(mids[6]),
    ];
    let ones_i32 = _mm512_set1_epi32(1);
    let mask0f_256 = _mm256_set1_epi8(0x0f);
    let three_512 = _mm512_set1_epi8(3);

    let nblk = view.in_cols / 64;
    let num_panels = (view.out_rows + 3) / 4;
    let nested_pow2 = view.nested_blocksize.is_power_of_two();
    let nested_shift = view.nested_blocksize.trailing_zeros();
    let src_base = view.packed_weights.as_ptr();
    let dst_base = dst.as_mut_ptr();

    for p_idx in 0..num_panels {
        let panel_off = p_idx * panel_bytes;
        let pk_base = panel_off + scales_bytes;
        for r_in in 0..4usize {
            let row = p_idx * 4 + r_in;
            if row >= view.out_rows {
                for b in 0..nblk {
                    let sc_off = panel_off + b * 8 + r_in * 2;
                    let row_off = pk_base + b * 96 + r_in * 24;
                    std::ptr::write_bytes(dst_base.add(sc_off), 0, 2);
                    std::ptr::write_bytes(dst_base.add(row_off), 0, 24);
                }
                continue;
            }
            for b in 0..nblk {
                let blk_idx = row * nblk + b;
                let absmax = if let Some(qa) = view.q_absmax_u8 {
                    let ni = if nested_pow2 {
                        blk_idx >> nested_shift
                    } else {
                        blk_idx / view.nested_blocksize
                    };
                    view.nested_code[qa[blk_idx] as usize]
                        .mul_add(view.nested_absmax[ni], view.nested_offset)
                } else if let Some(ra) = view.raw_absmax_f32 {
                    ra[blk_idx]
                } else {
                    1.0
                };
                let sc_off = panel_off + b * 8 + r_in * 2;
                let row_off = pk_base + b * 96 + r_in * 24;
                let src_off = blk_idx * 32;

                if absmax <= 1e-12f32 {
                    pack_nf4_q3_block_scalar(
                        view.packed_weights,
                        src_off,
                        absmax,
                        &cb,
                        &mids,
                        inv_127,
                        dst,
                        sc_off,
                        row_off,
                    );
                    continue;
                }

                let src_ptr = src_base.add(src_off);
                let v_raw = _mm256_loadu_si256(src_ptr as *const __m256i);
                let hi32 = _mm256_and_si256(_mm256_srli_epi16(v_raw, 4), mask0f_256);
                let lo32 = _mm256_and_si256(v_raw, mask0f_256);
                let nib64 = _mm512_inserti64x4(_mm512_castsi256_si512(hi32), lo32, 1);

                let mut h0 = [0i32; 16];
                let mut h1 = [0i32; 16];
                for i in 0..32usize {
                    let byte = *src_ptr.add(i) as usize;
                    h0[byte >> 4] += 1;
                    h1[byte & 0x0f] += 1;
                }
                let hist_i32 = _mm512_add_epi32(
                    _mm512_loadu_si512(h0.as_ptr() as *const __m512i),
                    _mm512_loadu_si512(h1.as_ptr() as *const __m512i),
                );
                let hist_f32 = _mm512_cvtepi32_ps(hist_i32);
                let hist_u = _mm512_mul_ps(hist_f32, u_vec);

                let sq_sum_u = _mm512_reduce_add_ps(_mm512_mul_ps(hist_f32, u_sq_vec));
                let inv_abs = 1.0f32 / absmax;
                let eps_u = 1e-12f32 * (inv_abs * inv_abs);
                let min_sc_u = 1e-12f32 * inv_abs;
                let rms_u = (sq_sum_u * (1.0f32 / 64.0f32) + eps_u).sqrt();
                let mut sc_u = (rms_u * 2.5f32).max(min_sc_u);

                let mut q_vec = _mm512_setzero_si512();
                for _ in 0..3 {
                    let wn = _mm512_mul_ps(u_vec, _mm512_set1_ps(1.0f32 / sc_u));
                    q_vec = _mm512_setzero_si512();
                    q_vec = _mm512_mask_add_epi32(
                        q_vec,
                        _mm512_cmp_ps_mask(wn, mid_vecs[0], _CMP_GT_OQ),
                        q_vec,
                        ones_i32,
                    );
                    q_vec = _mm512_mask_add_epi32(
                        q_vec,
                        _mm512_cmp_ps_mask(wn, mid_vecs[1], _CMP_GT_OQ),
                        q_vec,
                        ones_i32,
                    );
                    q_vec = _mm512_mask_add_epi32(
                        q_vec,
                        _mm512_cmp_ps_mask(wn, mid_vecs[2], _CMP_GT_OQ),
                        q_vec,
                        ones_i32,
                    );
                    q_vec = _mm512_mask_add_epi32(
                        q_vec,
                        _mm512_cmp_ps_mask(wn, mid_vecs[3], _CMP_GT_OQ),
                        q_vec,
                        ones_i32,
                    );
                    q_vec = _mm512_mask_add_epi32(
                        q_vec,
                        _mm512_cmp_ps_mask(wn, mid_vecs[4], _CMP_GT_OQ),
                        q_vec,
                        ones_i32,
                    );
                    q_vec = _mm512_mask_add_epi32(
                        q_vec,
                        _mm512_cmp_ps_mask(wn, mid_vecs[5], _CMP_GT_OQ),
                        q_vec,
                        ones_i32,
                    );
                    q_vec = _mm512_mask_add_epi32(
                        q_vec,
                        _mm512_cmp_ps_mask(wn, mid_vecs[6], _CMP_GT_OQ),
                        q_vec,
                        ones_i32,
                    );
                    let c_vec = _mm512_permutexvar_ps(q_vec, cb_vec);
                    let num = _mm512_reduce_add_ps(_mm512_mul_ps(hist_u, c_vec));
                    let den =
                        _mm512_reduce_add_ps(_mm512_mul_ps(hist_f32, _mm512_mul_ps(c_vec, c_vec)));
                    if den > 1e-12f32 {
                        sc_u = (num / den).max(min_sc_u);
                    }
                }

                let sc_bf16 = f32_to_bf16((sc_u * absmax).max(1e-12f32) * inv_127).to_le_bytes();
                *dst_base.add(sc_off) = sc_bf16[0];
                *dst_base.add(sc_off + 1) = sc_bf16[1];

                let map16_xmm = _mm512_cvtepi32_epi8(q_vec);
                let map16_zmm = _mm512_castsi128_si512(map16_xmm);
                let idx64 = _mm512_permutexvar_epi8(nib64, map16_zmm);
                let hi_mask: u64 = _mm512_cmpgt_epu8_mask(idx64, three_512);
                let lo_all = _mm512_and_si512(idx64, three_512);
                let l0 = _mm512_extracti32x4_epi32(lo_all, 0);
                let l1 = _mm_slli_epi16(_mm512_extracti32x4_epi32(lo_all, 1), 2);
                let l2 = _mm_slli_epi16(_mm512_extracti32x4_epi32(lo_all, 2), 4);
                let l3 = _mm_slli_epi16(_mm512_extracti32x4_epi32(lo_all, 3), 6);
                let packed16 = _mm_or_si128(_mm_or_si128(l0, l1), _mm_or_si128(l2, l3));
                _mm_storeu_si128(dst_base.add(row_off) as *mut __m128i, packed16);
                std::ptr::copy_nonoverlapping(
                    hi_mask.to_le_bytes().as_ptr(),
                    dst_base.add(row_off + 16),
                    8,
                );
            }
        }
    }
}

/// 单线程无屏障 4-row-tiled 3-bit (`NF3_opt`) 面板矩阵乘。
pub fn nf3_panel_batched_gemm_view_st(
    mat: CompactQ3MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    if batch_size == 0 || mat.rows == 0 {
        return;
    }
    let nblk = mat.cols / 64;
    debug_assert!(qx_batch.len() >= batch_size * nblk);
    debug_assert!(y_batch.len() >= batch_size * mat.rows);

    #[cfg(target_arch = "x86_64")]
    let use_vbmi_vnni = std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512vbmi")
        && std::is_x86_feature_detected!("avx512vnni");
    #[cfg(not(target_arch = "x86_64"))]
    let use_vbmi_vnni = false;

    let num_panels = (mat.rows + 3) / 4;
    let y_ptr = y_batch.as_mut_ptr();
    if use_vbmi_vnni {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            if batch_size == 1 {
                q3_rows_gemv_4x_vbmi_vnni(mat, qx_batch, 0, num_panels, y_ptr);
            } else if batch_size == 2 {
                q3_rows_gemm_2x_vbmi_vnni(mat, qx_batch, 0, num_panels, y_ptr);
            } else {
                q3_rows_batched_vbmi_vnni(mat, qx_batch, batch_size, 0, num_panels, y_ptr);
            }
        }
    } else {
        q3_rows_batched_scalar(mat, qx_batch, batch_size, 0, mat.rows, y_ptr);
    }
}

fn q3_rows_batched_scalar(
    mat: CompactQ3MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    r_start: usize,
    r_end: usize,
    y_ptr: *mut f32,
) {
    let nblk = mat.cols / 64;
    let lut = &K_NF3_I8_LUT8;
    for row in r_start..r_end {
        let p_idx = row >> 2;
        let r_in = row & 3;
        let panel_off = p_idx * mat.panel_bytes;
        let pk_base = panel_off + mat.scales_bytes;
        for t in 0..batch_size {
            unsafe { *y_ptr.add(t * mat.rows + row) = 0.0 };
        }
        for b in 0..nblk {
            let sc_off = panel_off + b * 8 + r_in * 2;
            let ws = bf16_to_f32(u16::from_le_bytes([
                mat.panel_data[sc_off],
                mat.panel_data[sc_off + 1],
            ]));
            let row_off = pk_base + b * 96 + r_in * 24;
            let lo2 = &mat.panel_data[row_off..row_off + 16];
            let hi_mask = u64::from_le_bytes([
                mat.panel_data[row_off + 16],
                mat.panel_data[row_off + 17],
                mat.panel_data[row_off + 18],
                mat.panel_data[row_off + 19],
                mat.panel_data[row_off + 20],
                mat.panel_data[row_off + 21],
                mat.panel_data[row_off + 22],
                mat.panel_data[row_off + 23],
            ]);
            let mut w_i8 = [0i8; 64];
            for g in 0..4usize {
                let shift = g * 2;
                for i in 0..16usize {
                    let j = g * 16 + i;
                    let idx = ((lo2[i] >> shift) & 3) | ((((hi_mask >> j) & 1) as u8) << 2);
                    w_i8[j] = lut[idx as usize];
                }
            }
            for t in 0..batch_size {
                let ab = &qx_batch[t * nblk + b];
                let mut dot = 0i32;
                for j in 0..64usize {
                    dot += (ab.q_i8[j] as i32) * (w_i8[j] as i32);
                }
                unsafe {
                    *y_ptr.add(t * mat.rows + row) += (dot as f32) * (ws * ab.scale);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,fma,avx512dq")]
unsafe fn q3_rows_gemv_4x_vbmi_vnni(
    mat: CompactQ3MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    p_start: usize,
    p_end: usize,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let lut8 = _mm512_load_si512(K_NF3_U8_LUT64.0.as_ptr() as *const __m512i);
    let mask03 = _mm512_set1_epi8(0x03);
    let four_v = _mm512_set1_epi8(4);
    let shift_vec = _mm512_set_epi32(6, 6, 6, 6, 4, 4, 4, 4, 2, 2, 2, 2, 0, 0, 0, 0);
    let zero_i32 = _mm512_setzero_si512();
    let nblk = mat.cols / 64;

    for p_idx in p_start..p_end {
        let panel = mat.panel_data.as_ptr().add(p_idx * mat.panel_bytes);
        let sp = panel as *const u16;
        let pp = panel.add(mat.scales_bytes);

        if p_idx + 1 < p_end {
            let np = panel.add(mat.panel_bytes);
            _mm_prefetch(np as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(128) as *const i8, _MM_HINT_T0);
        }

        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut bias0 = 0.0f32;
        let mut bias1 = 0.0f32;
        let mut bias2 = 0.0f32;
        let mut bias3 = 0.0f32;

        for b in 0..nblk {
            if b + 4 < nblk {
                let po = (b + 4) * 96;
                _mm_prefetch(pp.add(po) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pp.add(po + 64) as *const i8, _MM_HINT_T0);
            }
            let ab = qx_batch.get_unchecked(b);
            let x_i8 = _mm512_loadu_si512(ab.q_i8.as_ptr() as *const __m512i);
            let act_sc = ab.scale;
            let act_bias = ab.neg128_sum_scale;
            let sb = sp.add(b * 4);
            let pb = pp.add(b * 96);

            macro_rules! eval_row_q3 {
                ($r_in:expr, $acc:expr, $bias:expr) => {{
                    let row_p = pb.add($r_in * 24);
                    let raw16 = _mm_loadu_si128(row_p as *const __m128i);
                    let raw64 = _mm512_broadcast_i32x4(raw16);
                    let idx_lo = _mm512_and_si512(_mm512_srlv_epi32(raw64, shift_vec), mask03);
                    let hi_mask = (row_p.add(16) as *const u64).read_unaligned();
                    let idx3 = _mm512_mask_add_epi8(idx_lo, hi_mask, idx_lo, four_v);
                    let w_u8 = _mm512_permutexvar_epi8(idx3, lut8);
                    let dp = _mm512_dpbusd_epi32(zero_i32, w_u8, x_i8);
                    let ws = bf16_to_f32(*sb.add($r_in));
                    let cs = _mm512_set1_ps(ws * act_sc);
                    $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), cs, $acc);
                    $bias = ws.mul_add(act_bias, $bias);
                }};
            }

            eval_row_q3!(0, acc0, bias0);
            eval_row_q3!(1, acc1, bias1);
            eval_row_q3!(2, acc2, bias2);
            eval_row_q3!(3, acc3, bias3);
        }

        let row = p_idx * 4;
        let sum4 = _mm_add_ps(
            crate::simd_ops::hsum4_avx512(acc0, acc1, acc2, acc3),
            _mm_set_ps(bias3, bias2, bias1, bias0),
        );
        if row + 4 <= mat.rows {
            _mm_storeu_ps(y_ptr.add(row), sum4);
        } else {
            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(tmp.as_mut_ptr(), sum4);
            let dst = y_ptr.add(row);
            for r_in in 0..(mat.rows - row) {
                *dst.add(r_in) = tmp[r_in];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,fma,avx512dq")]
unsafe fn q3_rows_gemm_2x_vbmi_vnni(
    mat: CompactQ3MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    p_start: usize,
    p_end: usize,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let lut8 = _mm512_load_si512(K_NF3_U8_LUT64.0.as_ptr() as *const __m512i);
    let mask03 = _mm512_set1_epi8(0x03);
    let four_v = _mm512_set1_epi8(4);
    let shift_vec = _mm512_set_epi32(6, 6, 6, 6, 4, 4, 4, 4, 2, 2, 2, 2, 0, 0, 0, 0);
    let zero_i32 = _mm512_setzero_si512();
    let nblk = mat.cols / 64;

    for p_idx in p_start..p_end {
        let panel = mat.panel_data.as_ptr().add(p_idx * mat.panel_bytes);
        let sp = panel as *const u16;
        let pp = panel.add(mat.scales_bytes);

        if p_idx + 1 < p_end {
            let np = panel.add(mat.panel_bytes);
            _mm_prefetch(np as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add(128) as *const i8, _MM_HINT_T0);
        }

        let mut acc0_0 = _mm512_setzero_ps();
        let mut acc0_1 = _mm512_setzero_ps();
        let mut acc1_0 = _mm512_setzero_ps();
        let mut acc1_1 = _mm512_setzero_ps();
        let mut acc2_0 = _mm512_setzero_ps();
        let mut acc2_1 = _mm512_setzero_ps();
        let mut acc3_0 = _mm512_setzero_ps();
        let mut acc3_1 = _mm512_setzero_ps();
        let mut bias0_0 = 0.0f32;
        let mut bias0_1 = 0.0f32;
        let mut bias1_0 = 0.0f32;
        let mut bias1_1 = 0.0f32;
        let mut bias2_0 = 0.0f32;
        let mut bias2_1 = 0.0f32;
        let mut bias3_0 = 0.0f32;
        let mut bias3_1 = 0.0f32;

        for b in 0..nblk {
            if b + 4 < nblk {
                let po = (b + 4) * 96;
                _mm_prefetch(pp.add(po) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pp.add(po + 64) as *const i8, _MM_HINT_T0);
            }
            let ab0 = qx_batch.get_unchecked(b);
            let x0 = _mm512_loadu_si512(ab0.q_i8.as_ptr() as *const __m512i);
            let x0_sc = ab0.scale;
            let x0_bias = ab0.neg128_sum_scale;

            let ab1 = qx_batch.get_unchecked(nblk + b);
            let x1 = _mm512_loadu_si512(ab1.q_i8.as_ptr() as *const __m512i);
            let x1_sc = ab1.scale;
            let x1_bias = ab1.neg128_sum_scale;

            let sb = sp.add(b * 4);
            let pb = pp.add(b * 96);

            macro_rules! eval_row_q3_2x {
                ($r_in:expr, $a0:expr, $b0:expr, $a1:expr, $b1:expr) => {{
                    let row_p = pb.add($r_in * 24);
                    let raw16 = _mm_loadu_si128(row_p as *const __m128i);
                    let raw64 = _mm512_broadcast_i32x4(raw16);
                    let idx_lo = _mm512_and_si512(_mm512_srlv_epi32(raw64, shift_vec), mask03);
                    let hi_mask = (row_p.add(16) as *const u64).read_unaligned();
                    let idx3 = _mm512_mask_add_epi8(idx_lo, hi_mask, idx_lo, four_v);
                    let w_u8 = _mm512_permutexvar_epi8(idx3, lut8);
                    let ws = bf16_to_f32(*sb.add($r_in));

                    let dp0 = _mm512_dpbusd_epi32(zero_i32, w_u8, x0);
                    let cs0 = _mm512_set1_ps(ws * x0_sc);
                    $a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), cs0, $a0);
                    $b0 = ws.mul_add(x0_bias, $b0);

                    let dp1 = _mm512_dpbusd_epi32(zero_i32, w_u8, x1);
                    let cs1 = _mm512_set1_ps(ws * x1_sc);
                    $a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), cs1, $a1);
                    $b1 = ws.mul_add(x1_bias, $b1);
                }};
            }

            eval_row_q3_2x!(0, acc0_0, bias0_0, acc0_1, bias0_1);
            eval_row_q3_2x!(1, acc1_0, bias1_0, acc1_1, bias1_1);
            eval_row_q3_2x!(2, acc2_0, bias2_0, acc2_1, bias2_1);
            eval_row_q3_2x!(3, acc3_0, bias3_0, acc3_1, bias3_1);
        }

        let row = p_idx * 4;
        let sum4_0 = _mm_add_ps(
            crate::simd_ops::hsum4_avx512(acc0_0, acc1_0, acc2_0, acc3_0),
            _mm_set_ps(bias3_0, bias2_0, bias1_0, bias0_0),
        );
        let sum4_1 = _mm_add_ps(
            crate::simd_ops::hsum4_avx512(acc0_1, acc1_1, acc2_1, acc3_1),
            _mm_set_ps(bias3_1, bias2_1, bias1_1, bias0_1),
        );
        if row + 4 <= mat.rows {
            _mm_storeu_ps(y_ptr.add(row), sum4_0);
            _mm_storeu_ps(y_ptr.add(mat.rows + row), sum4_1);
        } else {
            let rem = mat.rows - row;
            let mut tmp0 = [0.0f32; 4];
            let mut tmp1 = [0.0f32; 4];
            _mm_storeu_ps(tmp0.as_mut_ptr(), sum4_0);
            _mm_storeu_ps(tmp1.as_mut_ptr(), sum4_1);
            let dst0 = y_ptr.add(row);
            let dst1 = y_ptr.add(mat.rows + row);
            for r_in in 0..rem {
                *dst0.add(r_in) = tmp0[r_in];
                *dst1.add(r_in) = tmp1[r_in];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,fma,avx512dq")]
#[inline]
unsafe fn q3_4rows_k_tile<const K: usize>(
    mat: CompactQ3MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    t_base: usize,
    p_idx: usize,
    p_end: usize,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let lut8 = _mm512_load_si512(K_NF3_U8_LUT64.0.as_ptr() as *const __m512i);
    let mask03 = _mm512_set1_epi8(0x03);
    let four_v = _mm512_set1_epi8(4);
    let shift_vec = _mm512_set_epi32(6, 6, 6, 6, 4, 4, 4, 4, 2, 2, 2, 2, 0, 0, 0, 0);
    let zero_i32 = _mm512_setzero_si512();
    let nblk = mat.cols / 64;

    let panel = mat.panel_data.as_ptr().add(p_idx * mat.panel_bytes);
    let sp = panel as *const u16;
    let pp = panel.add(mat.scales_bytes);

    if p_idx + 1 < p_end {
        let np = panel.add(mat.panel_bytes);
        _mm_prefetch(np as *const i8, _MM_HINT_T0);
        _mm_prefetch(np.add(64) as *const i8, _MM_HINT_T0);
        _mm_prefetch(np.add(128) as *const i8, _MM_HINT_T0);
    }

    let mut acc0 = [_mm512_setzero_ps(); K];
    let mut acc1 = [_mm512_setzero_ps(); K];
    let mut acc2 = [_mm512_setzero_ps(); K];
    let mut acc3 = [_mm512_setzero_ps(); K];
    let mut bias0 = [0.0f32; K];
    let mut bias1 = [0.0f32; K];
    let mut bias2 = [0.0f32; K];
    let mut bias3 = [0.0f32; K];

    for b in 0..nblk {
        if b + 4 < nblk {
            let po = (b + 4) * 96;
            _mm_prefetch(pp.add(po) as *const i8, _MM_HINT_T0);
            _mm_prefetch(pp.add(po + 64) as *const i8, _MM_HINT_T0);
        }

        let mut x_i8 = [_mm512_setzero_si512(); K];
        let mut x_sc = [0.0f32; K];
        let mut x_bias = [0.0f32; K];
        for kt in 0..K {
            let ab = qx_batch.get_unchecked((t_base + kt) * nblk + b);
            x_i8[kt] = _mm512_loadu_si512(ab.q_i8.as_ptr() as *const __m512i);
            x_sc[kt] = ab.scale;
            x_bias[kt] = ab.neg128_sum_scale;
        }

        let sb = sp.add(b * 4);
        let pb = pp.add(b * 96);

        macro_rules! eval_panel_row_q3 {
            ($r_in:expr, $acc:expr, $bias:expr) => {{
                let row_p = pb.add($r_in * 24);
                let raw16 = _mm_loadu_si128(row_p as *const __m128i);
                let raw64 = _mm512_broadcast_i32x4(raw16);
                let idx_lo = _mm512_and_si512(_mm512_srlv_epi32(raw64, shift_vec), mask03);
                let hi_mask = (row_p.add(16) as *const u64).read_unaligned();
                let idx3 = _mm512_mask_add_epi8(idx_lo, hi_mask, idx_lo, four_v);
                let w_u8 = _mm512_permutexvar_epi8(idx3, lut8);
                let ws = bf16_to_f32(*sb.add($r_in));
                for kt in 0..K {
                    let dp = _mm512_dpbusd_epi32(zero_i32, w_u8, x_i8[kt]);
                    let cs = _mm512_set1_ps(ws * x_sc[kt]);
                    $acc[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), cs, $acc[kt]);
                    $bias[kt] = ws.mul_add(x_bias[kt], $bias[kt]);
                }
            }};
        }

        eval_panel_row_q3!(0, acc0, bias0);
        eval_panel_row_q3!(1, acc1, bias1);
        eval_panel_row_q3!(2, acc2, bias2);
        eval_panel_row_q3!(3, acc3, bias3);
    }

    let row = p_idx * 4;
    if row + 4 <= mat.rows {
        for kt in 0..K {
            let sum4 = _mm_add_ps(
                crate::simd_ops::hsum4_avx512(acc0[kt], acc1[kt], acc2[kt], acc3[kt]),
                _mm_set_ps(bias3[kt], bias2[kt], bias1[kt], bias0[kt]),
            );
            _mm_storeu_ps(y_ptr.add((t_base + kt) * mat.rows + row), sum4);
        }
    } else {
        let rem = mat.rows - row;
        for kt in 0..K {
            let sum4 = _mm_add_ps(
                crate::simd_ops::hsum4_avx512(acc0[kt], acc1[kt], acc2[kt], acc3[kt]),
                _mm_set_ps(bias3[kt], bias2[kt], bias1[kt], bias0[kt]),
            );
            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(tmp.as_mut_ptr(), sum4);
            let dst = y_ptr.add((t_base + kt) * mat.rows + row);
            for r_in in 0..rem {
                *dst.add(r_in) = tmp[r_in];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,fma,avx512dq")]
unsafe fn q3_rows_batched_vbmi_vnni(
    mat: CompactQ3MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    p_start: usize,
    p_end: usize,
    y_ptr: *mut f32,
) {
    const PANEL_BLK: usize = 32;
    let mut pb_start = p_start;
    while pb_start < p_end {
        let pb_end = (pb_start + PANEL_BLK).min(p_end);
        let mut t_base = 0usize;
        while t_base < batch_size {
            let k_tile = (batch_size - t_base).min(4);
            match k_tile {
                1 => {
                    for p_idx in pb_start..pb_end {
                        q3_4rows_k_tile::<1>(mat, qx_batch, t_base, p_idx, pb_end, y_ptr);
                    }
                }
                2 => {
                    for p_idx in pb_start..pb_end {
                        q3_4rows_k_tile::<2>(mat, qx_batch, t_base, p_idx, pb_end, y_ptr);
                    }
                }
                3 => {
                    for p_idx in pb_start..pb_end {
                        q3_4rows_k_tile::<3>(mat, qx_batch, t_base, p_idx, pb_end, y_ptr);
                    }
                }
                _ => {
                    for p_idx in pb_start..pb_end {
                        q3_4rows_k_tile::<4>(mat, qx_batch, t_base, p_idx, pb_end, y_ptr);
                    }
                }
            }
            t_base += k_tile;
        }
        pb_start = pb_end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nf4::quantize_activations_even_odd_w4a8;

    fn cosine_sim(a: &[f32], b: &[f32]) -> (f32, f32) {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_err = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
            let e = (x - y).abs();
            if e > max_err {
                max_err = e;
            }
        }
        let cos = if na > 0.0 && nb > 0.0 {
            (dot / (na.sqrt() * nb.sqrt())) as f32
        } else {
            0.0
        };
        (cos, max_err)
    }

    #[test]
    fn test_q3_panel_b1_b2_b4_matches_scalar() {
        let rows = 131usize; // non-multiple of 4
        let cols = 256usize;
        let nblk = cols / 64;
        let (panel_bytes, scales_bytes, total_bytes) = CompactQ3MatrixView::layout_for(rows, cols);
        let num_panels = (rows + 3) / 4;
        let mut data = vec![0u8; total_bytes];

        for p_idx in 0..num_panels {
            let p_off = p_idx * panel_bytes;
            for b in 0..nblk {
                for r_in in 0..4usize {
                    let row = p_idx * 4 + r_in;
                    let sc = if row < rows {
                        f32_to_bf16(0.015 + ((row * 7 + b * 5) % 23) as f32 * 0.004)
                    } else {
                        0
                    };
                    let so = p_off + b * 8 + r_in * 2;
                    let sc_le = sc.to_le_bytes();
                    data[so] = sc_le[0];
                    data[so + 1] = sc_le[1];
                    let ro = p_off + scales_bytes + b * 96 + r_in * 24;
                    let mut idx_eo = [0u8; 64];
                    for j in 0..64usize {
                        idx_eo[j] = ((row * 11 + b * 13 + j * 7) % 8) as u8;
                    }
                    for i in 0..16usize {
                        data[ro + i] = (idx_eo[i] & 3)
                            | ((idx_eo[16 + i] & 3) << 2)
                            | ((idx_eo[32 + i] & 3) << 4)
                            | ((idx_eo[48 + i] & 3) << 6);
                    }
                    let mut hi_mask = 0u64;
                    for j in 0..64usize {
                        hi_mask |= (((idx_eo[j] >> 2) & 1) as u64) << j;
                    }
                    data[ro + 16..ro + 24].copy_from_slice(&hi_mask.to_le_bytes());
                }
            }
        }

        let mat = CompactQ3MatrixView {
            rows,
            cols,
            panel_bytes,
            scales_bytes,
            panel_data: &data,
        };

        for &batch in &[1usize, 2usize, 4usize] {
            let mut qx = vec![QuantActBlock64::default(); batch * nblk];
            for t in 0..batch {
                let x: Vec<f32> = (0..cols)
                    .map(|c| (((t * 37 + c * 19) % 89) as f32 - 44.0) * 0.03)
                    .collect();
                quantize_activations_even_odd_w4a8(&x, &mut qx[t * nblk..(t + 1) * nblk]);
            }
            let mut y_ref = vec![0.0f32; batch * rows];
            q3_rows_batched_scalar(mat, &qx, batch, 0, rows, y_ref.as_mut_ptr());
            let mut y_simd = vec![0.0f32; batch * rows];
            nf3_panel_batched_gemm_view_st(mat, &qx, batch, &mut y_simd);
            let max_err = y_ref
                .iter()
                .zip(&y_simd)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-3, "q3 batch={batch} max_err={max_err}");
        }
    }

    #[test]
    fn test_pack_nf4_into_q3_panels_cosine_and_row_range_view() {
        let rows = 128usize;
        let cols = 256usize;
        let nblk_row = cols / 64;
        let total_blks = rows * nblk_row;
        let nested_bs = 64usize;

        let mut packed = vec![0u8; rows * cols / 2];
        for (i, b) in packed.iter_mut().enumerate() {
            let hi = ((i * 7 + 3) % 16) as u8;
            let lo = ((i * 11 + 5) % 16) as u8;
            *b = (hi << 4) | lo;
        }
        let q_abs: Vec<u8> = (0..total_blks).map(|i| ((i * 13 + 7) % 256) as u8).collect();
        let mut nested_code = [0.0f32; 256];
        for i in 0..256 {
            nested_code[i] = ((i as f32) - 127.5) / 128.0;
        }
        let nested_abs: Vec<f32> = (0..(total_blks + nested_bs - 1) / nested_bs)
            .map(|i| 0.12 + (i as f32) * 0.03)
            .collect();
        let nf4_view = Nf4QuantStateView {
            packed_weights: &packed,
            q_absmax_u8: Some(&q_abs),
            raw_absmax_f32: None,
            nested_code: &nested_code,
            nested_absmax: &nested_abs,
            nested_offset: 0.25,
            blocksize: 64,
            nested_blocksize: nested_bs,
            out_rows: rows,
            in_cols: cols,
        };

        let (panel_bytes, scales_bytes, total_bytes) = CompactQ3MatrixView::layout_for(rows, cols);
        let mut buf = vec![0u8; total_bytes];
        pack_nf4_view_into_q3_panels(&nf4_view, &mut buf);
        let mat_view = CompactQ3MatrixView {
            rows,
            cols,
            panel_bytes,
            scales_bytes,
            panel_data: &buf,
        };
        let v0 = mat_view.row_range_view(0, 64).unwrap();
        let v1 = mat_view.row_range_view(64, 128).unwrap();

        for &batch in &[1usize, 2usize, 4usize] {
            let mut qx = vec![QuantActBlock64::default(); batch * nblk_row];
            for t in 0..batch {
                let x: Vec<f32> = (0..cols)
                    .map(|c| (((t * 43 + c * 17) % 97) as f32 - 48.0) * 0.025)
                    .collect();
                quantize_activations_even_odd_w4a8(&x, &mut qx[t * nblk_row..(t + 1) * nblk_row]);
            }
            let mut y_ref = vec![0.0f32; batch * rows];
            crate::nf4::nf4_w4a8_batched_gemm_st(&nf4_view, &qx, batch, &mut y_ref);

            let mut y_full = vec![0.0f32; batch * rows];
            nf3_panel_batched_gemm_view_st(mat_view, &qx, batch, &mut y_full);
            let (cos, _err) = cosine_sim(&y_full, &y_ref);
            assert!(cos > 0.98, "nf3 panel batch={batch}: cos={cos}");

            let mut y0 = vec![0.0f32; batch * 64];
            let mut y1 = vec![0.0f32; batch * 64];
            nf3_panel_batched_gemm_view_st(v0, &qx, batch, &mut y0);
            nf3_panel_batched_gemm_view_st(v1, &qx, batch, &mut y1);
            for t in 0..batch {
                assert_eq!(&y0[t * 64..(t + 1) * 64], &y_full[t * rows..t * rows + 64]);
                assert_eq!(
                    &y1[t * 64..(t + 1) * 64],
                    &y_full[t * rows + 64..(t + 1) * rows]
                );
            }
        }
    }

    #[test]
    fn test_pack_nf4_q3_avx512_matches_scalar() {
        let rows = 130usize; // non-multiple of 4 to exercise padded tail rows
        let cols = 256usize;
        let nblk_row = cols / 64;
        let total_blks = rows * nblk_row;

        let mut packed = vec![0u8; rows * cols / 2];
        for (i, b) in packed.iter_mut().enumerate() {
            let hi = ((i * 7 + 3) % 16) as u8;
            let lo = ((i * 11 + 5) % 16) as u8;
            *b = (hi << 4) | lo;
        }
        let mut raw_abs = Vec::with_capacity(total_blks);
        for blk in 0..total_blks {
            if blk == 0 || blk == 17 {
                raw_abs.push(0.0);
            } else if blk == 3 || blk == 41 {
                raw_abs.push(1e-7);
            } else {
                raw_abs.push(0.02 + ((blk * 19) % 53) as f32 * 0.015);
            }
        }
        let nested_code = [0.0f32; 256];
        let nf4_view = Nf4QuantStateView {
            packed_weights: &packed,
            q_absmax_u8: None,
            raw_absmax_f32: Some(&raw_abs),
            nested_code: &nested_code,
            nested_absmax: &[],
            nested_offset: 0.0,
            blocksize: 64,
            nested_blocksize: 64,
            out_rows: rows,
            in_cols: cols,
        };

        let (panel_bytes, scales_bytes, total_bytes) = CompactQ3MatrixView::layout_for(rows, cols);
        let mut buf_scalar = vec![0xAAu8; total_bytes];
        let mut buf_fast = vec![0x55u8; total_bytes];
        pack_nf4_view_into_q3_panels_scalar(&nf4_view, &mut buf_scalar);
        pack_nf4_view_into_q3_panels(&nf4_view, &mut buf_fast);

        // Padded rows (130, 131) in the last panel must be byte-exact zero.
        let last_panel_off = (rows / 4) * panel_bytes;
        for r_in in (rows % 4)..4 {
            for b in 0..nblk_row {
                let sc_off = last_panel_off + b * 8 + r_in * 2;
                let row_off = last_panel_off + scales_bytes + b * 96 + r_in * 24;
                assert_eq!(&buf_fast[sc_off..sc_off + 2], &[0u8; 2]);
                assert_eq!(&buf_fast[row_off..row_off + 24], &[0u8; 24]);
            }
        }

        let v_scalar = CompactQ3MatrixView {
            rows,
            cols,
            panel_bytes,
            scales_bytes,
            panel_data: &buf_scalar,
        };
        let v_fast = CompactQ3MatrixView {
            rows,
            cols,
            panel_bytes,
            scales_bytes,
            panel_data: &buf_fast,
        };
        let mut qx = vec![QuantActBlock64::default(); 2 * nblk_row];
        for t in 0..2 {
            let x: Vec<f32> = (0..cols)
                .map(|c| (((t * 31 + c * 23) % 83) as f32 - 41.0) * 0.03)
                .collect();
            quantize_activations_even_odd_w4a8(&x, &mut qx[t * nblk_row..(t + 1) * nblk_row]);
        }
        let mut y_scalar = vec![0.0f32; 2 * rows];
        let mut y_fast = vec![0.0f32; 2 * rows];
        nf3_panel_batched_gemm_view_st(v_scalar, &qx, 2, &mut y_scalar);
        nf3_panel_batched_gemm_view_st(v_fast, &qx, 2, &mut y_fast);
        let (cos, max_err) = cosine_sim(&y_fast, &y_scalar);
        assert!(
            cos > 0.999999 && max_err < 1e-4,
            "avx512 pack parity failed: cos={cos} max_err={max_err}"
        );
    }
}
