//! HyperEngine v2.0 `W8A8` `AVX-512 VNNI` (`_mm512_dpbusd_epi32`) 稠密层批量算子。
//!
//! 升级特性：
//! - 加载期将 `CompactQ8Matrix` 按 64 列块预先重排为 `[偶32列, 奇32列]`，直接复用与 NF4 完全相同的 `QuantActBlock64` 激活，
//!   使得每层注意力与 MoE 仅需量化 1 次激活即可同时喂给 `W8A8` 稠密矩阵与 `W4A8` NF4 专家栈！
//! - 支持 `batch_size = 1..32` 寄存器级权重复用（Prefill 与推测解码验证零额外权重读取）。

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::nf4::{quantize_activations_even_odd_w4a8, AlignedU8Lut64, QuantActBlock64};
use crate::spinpool::Zen5SpinPool;

#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return 0x7fc0;
    }
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

#[inline(always)]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b >> 7) & 1) as u32;
    let exp = ((b >> 3) & 0x0f) as u32;
    let mant = (b & 0x07) as u32;

    let mag = if exp == 0 {
        (mant as f32) * (1.0 / 512.0)
    } else if exp == 0x0f && mant == 0x07 {
        f32::NAN
    } else {
        f32::from_bits(((exp + 120) << 23) | (mant << 20))
    };
    if sign != 0 { -mag } else { mag }
}

/// 64 元素分块、奇偶对齐的 `W8A8` 稠密矩阵（无缝对接 `QuantActBlock64` + `AVX-512 VNNI vpdpbusd`）
pub struct CompactQ8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub scales64: Vec<f32>,
    /// 按 `[row, blk64]` 存储，每块前 32 字节为偶数列 `u8 (i8 + 128)`，后 32 字节为奇数列 `u8 (i8 + 128)`
    pub quants_eo64: Vec<u8>,
}

impl CompactQ8Matrix {
    pub fn from_bf16_le_bytes(raw_bytes: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % 64, 0, "CompactQ8Matrix v2 cols must be divisible by 64");
        assert_eq!(raw_bytes.len(), rows * cols * 2);

        let nblk = cols / 64;
        let total_blocks = rows * nblk;
        let mut scales64 = vec![0.0f32; total_blocks];
        let mut quants_eo64 = vec![128u8; rows * cols];

        quantize_q8_row_range(raw_bytes, rows, cols, 0, rows, &mut scales64, &mut quants_eo64);

        Self {
            rows,
            cols,
            scales64,
            quants_eo64,
        }
    }

    pub fn from_bf16_le_bytes_par(
        raw_bytes: &[u8],
        rows: usize,
        cols: usize,
        pool: &Zen5SpinPool,
    ) -> Self {
        assert_eq!(cols % 64, 0, "CompactQ8Matrix v2 cols must be divisible by 64");
        assert_eq!(raw_bytes.len(), rows * cols * 2);

        let nblk = cols / 64;
        let mut scales64 = vec![0.0f32; rows * nblk];
        let mut quants_eo64 = vec![128u8; rows * cols];

        let raw_addr = raw_bytes.as_ptr() as usize;
        let raw_len = raw_bytes.len();
        let sc_addr = scales64.as_mut_ptr() as usize;
        let sc_len = scales64.len();
        let q_addr = quants_eo64.as_mut_ptr() as usize;
        let q_len = quants_eo64.len();

        pool.parallel_for(rows, move |r_start, r_end| {
            let raw = unsafe { std::slice::from_raw_parts(raw_addr as *const u8, raw_len) };
            let sc = unsafe { std::slice::from_raw_parts_mut(sc_addr as *mut f32, sc_len) };
            let q = unsafe { std::slice::from_raw_parts_mut(q_addr as *mut u8, q_len) };
            quantize_q8_row_range(raw, rows, cols, r_start, r_end, sc, q);
        });

        Self {
            rows,
            cols,
            scales64,
            quants_eo64,
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.scales64.len() * 4 + self.quants_eo64.len()
    }

    pub fn raw_memory_ranges(&self) -> [(*const u8, usize); 2] {
        [
            (
                self.scales64.as_ptr() as *const u8,
                self.scales64.len() * std::mem::size_of::<f32>(),
            ),
            (self.quants_eo64.as_ptr(), self.quants_eo64.len()),
        ]
    }
}

fn quantize_q8_row_range(
    raw_bytes: &[u8],
    _rows: usize,
    cols: usize,
    r_start: usize,
    r_end: usize,
    scales64: &mut [f32],
    quants_eo64: &mut [u8],
) {
    let nblk = cols / 64;
    for r in r_start..r_end {
        let blk_off = r * nblk;
        for b in 0..nblk {
            let blk = blk_off + b;
            let byte_base = blk * 128;
            let mut vals = [0.0f32; 64];
            let mut amax = 0.0f32;
            for i in 0..64 {
                let lo = raw_bytes[byte_base + i * 2] as u16;
                let hi = raw_bytes[byte_base + i * 2 + 1] as u16;
                let v = bf16_to_f32(lo | (hi << 8));
                vals[i] = v;
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            scales64[blk] = d;
            let q_base = blk * 64;
            for i in 0..32 {
                quants_eo64[q_base + i] =
                    ((vals[2 * i] * id).round().clamp(-127.0, 127.0) as i32 + 128) as u8;
                quants_eo64[q_base + 32 + i] =
                    ((vals[2 * i + 1] * id).round().clamp(-127.0, 127.0) as i32 + 128) as u8;
            }
        }
    }
}

#[repr(align(64))]
pub struct AlignedQ4Lut64(pub [i8; 64]);

pub const K_Q4_I8_LUT64: AlignedQ4Lut64 = AlignedQ4Lut64([
    -126, -108, -90, -72, -54, -36, -18, 0, 18, 36, 54, 72, 90, 108, 126, 0,
    -126, -108, -90, -72, -54, -36, -18, 0, 18, 36, 54, 72, 90, 108, 126, 0,
    -126, -108, -90, -72, -54, -36, -18, 0, 18, 36, 54, 72, 90, 108, 126, 0,
    -126, -108, -90, -72, -54, -36, -18, 0, 18, 36, 54, 72, 90, 108, 126, 0,
]);

pub(crate) const K_Q4_U8_LUT64: AlignedU8Lut64 = AlignedU8Lut64([
    2, 20, 38, 56, 74, 92, 110, 128, 146, 164, 182, 200, 218, 236, 254, 128,
    2, 20, 38, 56, 74, 92, 110, 128, 146, 164, 182, 200, 218, 236, 254, 128,
    2, 20, 38, 56, 74, 92, 110, 128, 146, 164, 182, 200, 218, 236, 254, 128,
    2, 20, 38, 56, 74, 92, 110, 128, 146, 164, 182, 200, 218, 236, 254, 128,
]);

/// 零拷贝只读视图，指向 4-row-tiled `CompactQ4Matrix` 字节流（支持从 mmap 缓存直接执行 GEMM，0 私有堆）。
#[derive(Clone, Copy)]
pub struct CompactQ4MatrixView<'a> {
    pub rows: usize,
    pub cols: usize,
    pub panel_bytes: usize,
    pub scales_bytes: usize,
    pub panel_data: &'a [u8],
}

/// Group-64 对称有符号 4-bit 4-row-tiled 单流稠密矩阵（BF16 缩放 + 单流连续访存，零拷贝对接 `QuantActBlock64` + AVX-512 VBMI+VNNI）
pub struct CompactQ4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub panel_bytes: usize,
    pub scales_bytes: usize,
    /// 按 4 行一个 panel 连续存放（`num_panels = (rows + 3) / 4`）：
    /// - `[0 .. scales_bytes)`: `scales_bf16`（`u16` LE，按 `b * 4 + r_in` 存放，`scales_bytes = (nblk * 8 + 63) & !63`）
    /// - `[scales_bytes .. panel_bytes)`: `packed_4x32`（按 `b * 128 + r_in * 32 .. +32` 存放，同一块 4 行占连续 2 条 64B 缓存行）
    /// 末尾不足 4 行的 padding 行缩放为 `0u16`、nibble 填 `0x77`（权重 0）。
    pub panel_data: Vec<u8>,
}

impl CompactQ4Matrix {
    pub fn from_bf16_le_bytes_par(
        raw_bytes: &[u8],
        rows: usize,
        cols: usize,
        pool: &Zen5SpinPool,
    ) -> Self {
        Self::from_bf16_le_bytes_concat_par(&[(raw_bytes, rows)], cols, pool)
    }

    pub fn from_bf16_le_bytes_concat_par(
        raw_parts: &[(&[u8], usize)],
        cols: usize,
        pool: &Zen5SpinPool,
    ) -> Self {
        assert_eq!(cols % 64, 0, "CompactQ4Matrix cols must be divisible by 64");
        let mut total_rows = 0usize;
        let mut parts: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(raw_parts.len());
        for &(bytes, r) in raw_parts {
            assert_eq!(bytes.len(), r * cols * 2);
            parts.push((total_rows, total_rows + r, bytes.as_ptr() as usize, bytes.len()));
            total_rows += r;
        }
        let nblk = cols / 64;
        let num_panels = (total_rows + 3) / 4;
        let scales_bytes = (nblk * 8 + 63) & !63;
        let panel_bytes = scales_bytes + nblk * 128;
        let mut panel_data = vec![0u8; num_panels * panel_bytes];

        let pd_addr = panel_data.as_mut_ptr() as usize;
        let parts_ref = &parts;

        pool.parallel_for(num_panels, move |p_start, p_end| {
            let pd_base = pd_addr as *mut u8;
            for p_idx in p_start..p_end {
                let panel_off = p_idx * panel_bytes;
                let pk_base = panel_off + scales_bytes;
                for r_in in 0..4usize {
                    let global_r = p_idx * 4 + r_in;
                    if global_r >= total_rows {
                        for b in 0..nblk {
                            let dst_off = pk_base + b * 128 + r_in * 32;
                            unsafe {
                                std::ptr::write_bytes(pd_base.add(dst_off), 0x77, 32);
                            }
                        }
                        continue;
                    }
                    let (part_start, _, raw_addr, raw_len) = parts_ref
                        .iter()
                        .copied()
                        .find(|&(s, e, _, _)| global_r >= s && global_r < e)
                        .expect("row in raw_parts");
                    let local_r = global_r - part_start;
                    let raw = unsafe { std::slice::from_raw_parts(raw_addr as *const u8, raw_len) };
                    for b in 0..nblk {
                        let byte_base = (local_r * nblk + b) * 128;
                        let mut vals = [0.0f32; 64];
                        let mut amax = 0.0f32;
                        for i in 0..64 {
                            let lo = raw[byte_base + i * 2] as u16;
                            let hi = raw[byte_base + i * 2 + 1] as u16;
                            let v = bf16_to_f32(lo | (hi << 8));
                            vals[i] = v;
                            let av = v.abs();
                            if av > amax {
                                amax = av;
                            }
                        }
                        let d_step = amax / 7.0;
                        let id = if d_step != 0.0 { 1.0 / d_step } else { 0.0 };
                        let sc_bf16 = f32_to_bf16(d_step * (1.0 / 18.0)).to_le_bytes();
                        let sc_off = panel_off + b * 8 + r_in * 2;
                        unsafe {
                            *pd_base.add(sc_off) = sc_bf16[0];
                            *pd_base.add(sc_off + 1) = sc_bf16[1];
                        }
                        let dst_off = pk_base + b * 128 + r_in * 32;
                        for i in 0..32 {
                            let qe = ((vals[2 * i] * id).round().clamp(-7.0, 7.0) as i32 + 7) as u8;
                            let qo =
                                ((vals[2 * i + 1] * id).round().clamp(-7.0, 7.0) as i32 + 7) as u8;
                            unsafe {
                                *pd_base.add(dst_off + i) = ((qe & 0x0f) << 4) | (qo & 0x0f);
                            }
                        }
                    }
                }
            }
        });

        Self {
            rows: total_rows,
            cols,
            panel_bytes,
            scales_bytes,
            panel_data,
        }
    }

    #[inline]
    pub fn layout_for(rows: usize, cols: usize) -> (usize, usize, usize) {
        assert_eq!(cols % 64, 0, "CompactQ4Matrix cols must be divisible by 64");
        let nblk = cols / 64;
        let num_panels = (rows + 3) / 4;
        let scales_bytes = (nblk * 8 + 63) & !63;
        let panel_bytes = scales_bytes + nblk * 128;
        (panel_bytes, scales_bytes, num_panels * panel_bytes)
    }

    #[inline]
    pub fn as_view(&self) -> CompactQ4MatrixView<'_> {
        CompactQ4MatrixView {
            rows: self.rows,
            cols: self.cols,
            panel_bytes: self.panel_bytes,
            scales_bytes: self.scales_bytes,
            panel_data: &self.panel_data,
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.panel_data.len()
    }

    pub fn raw_memory_ranges(&self) -> [(*const u8, usize); 2] {
        [
            (self.panel_data.as_ptr(), self.panel_data.len()),
            (std::ptr::null(), 0),
        ]
    }
}

pub fn q4_0_batched_gemm(
    mat: &CompactQ4Matrix,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    y_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    q4_0_batched_gemm_view(mat.as_view(), qx_batch, batch_size, y_batch, pool);
}

pub fn q4_0_batched_gemm_view(
    mat: CompactQ4MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    y_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    if batch_size == 0 || mat.rows == 0 {
        return;
    }
    let nblk = mat.cols / 64;
    debug_assert!(qx_batch.len() >= batch_size * nblk);
    debug_assert!(y_batch.len() >= batch_size * mat.rows);

    #[cfg(target_arch = "x86_64")]
    let use_vbmi_vnni = std::is_x86_feature_detected!("avx512vbmi")
        && std::is_x86_feature_detected!("avx512vnni")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl");
    #[cfg(not(target_arch = "x86_64"))]
    let use_vbmi_vnni = false;

    if mat.rows * mat.cols <= 64 * 2048 && batch_size <= 4 {
        q4_0_batched_gemm_view_st(mat, qx_batch, batch_size, y_batch);
        return;
    }

    let num_panels = (mat.rows + 3) / 4;
    let y_addr = y_batch.as_mut_ptr() as usize;
    let chunk_panels = ((65536 / mat.panel_bytes.max(1)).max(4) + 3) & !3;
    if num_panels >= chunk_panels * 2 && pool.num_threads() > 1 {
        let next_panel = AtomicUsize::new(0);
        pool.parallel_for_workers(|_, _| {
            let y_ptr = y_addr as *mut f32;
            loop {
                let p_start = next_panel.fetch_add(chunk_panels, Ordering::Relaxed);
                if p_start >= num_panels {
                    break;
                }
                let p_end = (p_start + chunk_panels).min(num_panels);
                if use_vbmi_vnni {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        if batch_size == 1 {
                            q4_rows_gemv_4x_vbmi_vnni(mat, qx_batch, p_start, p_end, y_ptr);
                        } else {
                            q4_rows_batched_vbmi_vnni(mat, qx_batch, batch_size, p_start, p_end, y_ptr);
                        }
                    }
                } else {
                    let r_start = p_start * 4;
                    let r_end = (p_end * 4).min(mat.rows);
                    q4_rows_batched_scalar(mat, qx_batch, batch_size, r_start, r_end, y_ptr);
                }
            }
        });
    } else {
        pool.parallel_for(num_panels, move |p_start, p_end| {
            let y_ptr = y_addr as *mut f32;
            if use_vbmi_vnni {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    if batch_size == 1 {
                        q4_rows_gemv_4x_vbmi_vnni(mat, qx_batch, p_start, p_end, y_ptr);
                    } else {
                        q4_rows_batched_vbmi_vnni(mat, qx_batch, batch_size, p_start, p_end, y_ptr);
                    }
                }
            } else {
                let r_start = p_start * 4;
                let r_end = (p_end * 4).min(mat.rows);
                q4_rows_batched_scalar(mat, qx_batch, batch_size, r_start, r_end, y_ptr);
            }
        });
    }
}

/// 单线程无屏障 Q4 批量矩阵乘（供微小矩阵旁路及专家融合路径调用）
pub fn q4_0_batched_gemm_st(
    mat: &CompactQ4Matrix,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    q4_0_batched_gemm_view_st(mat.as_view(), qx_batch, batch_size, y_batch);
}

pub fn q4_0_batched_gemm_view_st(
    mat: CompactQ4MatrixView<'_>,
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
    let use_vbmi_vnni = std::is_x86_feature_detected!("avx512vbmi")
        && std::is_x86_feature_detected!("avx512vnni")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl");
    #[cfg(not(target_arch = "x86_64"))]
    let use_vbmi_vnni = false;

    let num_panels = (mat.rows + 3) / 4;
    let y_ptr = y_batch.as_mut_ptr();
    if use_vbmi_vnni {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            if batch_size == 1 {
                q4_rows_gemv_4x_vbmi_vnni(mat, qx_batch, 0, num_panels, y_ptr);
            } else {
                q4_rows_batched_vbmi_vnni(mat, qx_batch, batch_size, 0, num_panels, y_ptr);
            }
        }
    } else {
        q4_rows_batched_scalar(mat, qx_batch, batch_size, 0, mat.rows, y_ptr);
    }
}

fn q4_rows_batched_scalar(
    mat: CompactQ4MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    r_start: usize,
    r_end: usize,
    y_ptr: *mut f32,
) {
    let nblk = mat.cols / 64;
    let lut = &K_Q4_I8_LUT64.0;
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
            let pb = &mat.panel_data[pk_base + b * 128 + r_in * 32..pk_base + b * 128 + r_in * 32 + 32];
            let mut we = [0i8; 32];
            let mut wo = [0i8; 32];
            for i in 0..32 {
                we[i] = lut[(pb[i] >> 4) as usize];
                wo[i] = lut[(pb[i] & 0x0f) as usize];
            }
            for t in 0..batch_size {
                let ab = &qx_batch[t * nblk + b];
                let mut dot = 0i32;
                for i in 0..32 {
                    dot += (ab.q_i8[i] as i32) * (we[i] as i32)
                        + (ab.q_i8[32 + i] as i32) * (wo[i] as i32);
                }
                unsafe {
                    *y_ptr.add(t * mat.rows + row) += (dot as f32) * (ws * ab.scale);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,fma")]
unsafe fn q4_4rows_k_tile<const K: usize>(
    mat: CompactQ4MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    t_base: usize,
    p_idx: usize,
    p_end: usize,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let lut = _mm512_load_si512(K_Q4_U8_LUT64.0.as_ptr() as *const __m512i);
    let mask0f = _mm256_set1_epi8(0x0f);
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
        _mm_prefetch(np.add(192) as *const i8, _MM_HINT_T0);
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
            let po = (b + 4) * 128;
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
        let pb = pp.add(b * 128);

        macro_rules! eval_panel_row {
            ($r_in:expr, $acc:expr, $bias:expr) => {{
                let raw32 = _mm256_loadu_si256(pb.add($r_in * 32) as *const __m256i);
                let idx64 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask0f)),
                    _mm256_and_si256(raw32, mask0f),
                    1,
                );
                let w_u8 = _mm512_permutexvar_epi8(idx64, lut);
                let ws = bf16_to_f32(*sb.add($r_in));
                for kt in 0..K {
                    let dp = _mm512_dpbusd_epi32(zero_i32, w_u8, x_i8[kt]);
                    let cs = _mm512_set1_ps(ws * x_sc[kt]);
                    $acc[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), cs, $acc[kt]);
                    $bias[kt] = ws.mul_add(x_bias[kt], $bias[kt]);
                }
            }};
        }

        eval_panel_row!(0, acc0, bias0);
        eval_panel_row!(1, acc1, bias1);
        eval_panel_row!(2, acc2, bias2);
        eval_panel_row!(3, acc3, bias3);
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,fma")]
unsafe fn q4_rows_batched_vbmi_vnni(
    mat: CompactQ4MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    p_start: usize,
    p_end: usize,
    y_ptr: *mut f32,
) {
    // 外层按 L2 常驻面板块分块（32 panels = 128 行 ≈ 136-272 KiB），内层扫全 batch（杜绝 8x 权重重读）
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
                        q4_4rows_k_tile::<1>(mat, qx_batch, t_base, p_idx, pb_end, y_ptr);
                    }
                }
                2 => {
                    for p_idx in pb_start..pb_end {
                        q4_4rows_k_tile::<2>(mat, qx_batch, t_base, p_idx, pb_end, y_ptr);
                    }
                }
                3 => {
                    for p_idx in pb_start..pb_end {
                        q4_4rows_k_tile::<3>(mat, qx_batch, t_base, p_idx, pb_end, y_ptr);
                    }
                }
                _ => {
                    for p_idx in pb_start..pb_end {
                        q4_4rows_k_tile::<4>(mat, qx_batch, t_base, p_idx, pb_end, y_ptr);
                    }
                }
            }
            t_base += k_tile;
        }
        pb_start = pb_end;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,fma")]
unsafe fn q4_rows_gemv_4x_vbmi_vnni(
    mat: CompactQ4MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    p_start: usize,
    p_end: usize,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let lut = _mm512_load_si512(K_Q4_U8_LUT64.0.as_ptr() as *const __m512i);
    let mask0f = _mm256_set1_epi8(0x0f);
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
            _mm_prefetch(np.add(192) as *const i8, _MM_HINT_T0);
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
                let po = (b + 4) * 128;
                _mm_prefetch(pp.add(po) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pp.add(po + 64) as *const i8, _MM_HINT_T0);
            }

            let ab = qx_batch.get_unchecked(b);
            let x_i8 = _mm512_loadu_si512(ab.q_i8.as_ptr() as *const __m512i);
            let act_sc = ab.scale;
            let act_bias = ab.neg128_sum_scale;
            let sb = sp.add(b * 4);
            let pb = pp.add(b * 128);

            macro_rules! eval_row_q4 {
                ($r_in:expr, $acc:expr, $bias:expr) => {{
                    let raw32 = _mm256_loadu_si256(pb.add($r_in * 32) as *const __m256i);
                    let hi_even32 = _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask0f);
                    let lo_odd32 = _mm256_and_si256(raw32, mask0f);
                    let idx64 =
                        _mm512_inserti64x4(_mm512_castsi256_si512(hi_even32), lo_odd32, 1);
                    let w_u8 = _mm512_permutexvar_epi8(idx64, lut);
                    let dp = _mm512_dpbusd_epi32(zero_i32, w_u8, x_i8);
                    let ws = bf16_to_f32(*sb.add($r_in));
                    let cs = _mm512_set1_ps(ws * act_sc);
                    $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), cs, $acc);
                    $bias = ws.mul_add(act_bias, $bias);
                }};
            }

            eval_row_q4!(0, acc0, bias0);
            eval_row_q4!(1, acc1, bias1);
            eval_row_q4!(2, acc2, bias2);
            eval_row_q4!(3, acc3, bias3);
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

pub fn q8_0_batched_gemm(
    mat: &CompactQ8Matrix,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    y_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    if batch_size == 0 || mat.rows == 0 {
        return;
    }
    let nblk = mat.cols / 64;
    debug_assert!(qx_batch.len() >= batch_size * nblk);
    debug_assert!(y_batch.len() >= batch_size * mat.rows);

    if mat.rows * mat.cols <= 64 * 2048 && batch_size <= 4 {
        q8_0_batched_gemm_st(mat, qx_batch, batch_size, y_batch);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_vnni = std::is_x86_feature_detected!("avx512vnni")
        && std::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    let use_vnni = false;

    let y_addr = y_batch.as_mut_ptr() as usize;
    let row_bytes = mat.cols.max(1);
    let chunk_rows = ((65536 / row_bytes).max(16) + 15) & !15;
    if mat.rows >= chunk_rows * 2 && pool.num_threads() > 1 {
        let next_row = AtomicUsize::new(0);
        pool.parallel_for_workers(|_, _| {
            let y_ptr = y_addr as *mut f32;
            loop {
                let r_start = next_row.fetch_add(chunk_rows, Ordering::Relaxed);
                if r_start >= mat.rows {
                    break;
                }
                let r_end = (r_start + chunk_rows).min(mat.rows);
                if use_vnni {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        if batch_size == 1 {
                            q8_rows_gemv_4x_vnni(mat, qx_batch, r_start, r_end, y_ptr);
                        } else {
                            q8_rows_batched_vnni(mat, qx_batch, batch_size, r_start, r_end, y_ptr);
                        }
                    }
                } else {
                    q8_rows_batched_scalar(mat, qx_batch, batch_size, r_start, r_end, y_ptr);
                }
            }
        });
    } else {
        pool.parallel_for(mat.rows, move |r_start, r_end| {
            let y_ptr = y_addr as *mut f32;
            if use_vnni {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    if batch_size == 1 {
                        q8_rows_gemv_4x_vnni(mat, qx_batch, r_start, r_end, y_ptr);
                    } else {
                        q8_rows_batched_vnni(mat, qx_batch, batch_size, r_start, r_end, y_ptr);
                    }
                }
            } else {
                q8_rows_batched_scalar(mat, qx_batch, batch_size, r_start, r_end, y_ptr);
            }
        });
    }
}

/// 单线程无屏障 Q8 批量矩阵乘（用于 `in_proj_a/b [32,2048]` 等小投影，零线程池同步开销）
pub fn q8_0_batched_gemm_st(
    mat: &CompactQ8Matrix,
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
    let use_vnni = std::is_x86_feature_detected!("avx512vnni")
        && std::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    let use_vnni = false;

    let y_ptr = y_batch.as_mut_ptr();
    if use_vnni {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            if batch_size == 1 {
                q8_rows_gemv_4x_vnni(mat, qx_batch, 0, mat.rows, y_ptr);
            } else {
                q8_rows_batched_vnni(mat, qx_batch, batch_size, 0, mat.rows, y_ptr);
            }
        }
    } else {
        q8_rows_batched_scalar(mat, qx_batch, batch_size, 0, mat.rows, y_ptr);
    }
}

pub fn q8_0_gemv(mat: &CompactQ8Matrix, x: &[f32], y: &mut [f32], pool: &Zen5SpinPool) {
    let nblk = mat.cols / 64;
    if nblk <= 64 {
        let mut stack_qx = [QuantActBlock64::default(); 64];
        quantize_activations_even_odd_w4a8(x, &mut stack_qx[..nblk]);
        q8_0_batched_gemm(mat, &stack_qx[..nblk], 1, y, pool);
    } else {
        let mut heap_qx = vec![QuantActBlock64::default(); nblk];
        quantize_activations_even_odd_w4a8(x, &mut heap_qx);
        q8_0_batched_gemm(mat, &heap_qx, 1, y, pool);
    }
}

fn q8_rows_batched_scalar(
    mat: &CompactQ8Matrix,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    r_start: usize,
    r_end: usize,
    y_ptr: *mut f32,
) {
    let nblk = mat.cols / 64;
    for row in r_start..r_end {
        for t in 0..batch_size {
            unsafe { *y_ptr.add(t * mat.rows + row) = 0.0 };
        }
        for b in 0..nblk {
            let ws = mat.scales64[row * nblk + b];
            let qw = &mat.quants_eo64[(row * nblk + b) * 64..(row * nblk + b + 1) * 64];
            for t in 0..batch_size {
                let ab = &qx_batch[t * nblk + b];
                let mut dot = 0i32;
                for i in 0..64 {
                    let qw_i8 = (qw[i] as i32) - 128;
                    dot += (ab.q_i8[i] as i32) * qw_i8;
                }
                unsafe {
                    *y_ptr.add(t * mat.rows + row) += (dot as f32) * (ws * ab.scale);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,fma")]
unsafe fn q8_2rows_k_tile<const K: usize>(
    mat: &CompactQ8Matrix,
    qx_batch: &[QuantActBlock64],
    t_base: usize,
    r0: usize,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let zero_i32 = _mm512_setzero_si512();
    let nblk = mat.cols / 64;

    let s0 = mat.scales64.as_ptr().add(r0 * nblk);
    let s1 = s0.add(nblk);
    let q0 = mat.quants_eo64.as_ptr().add(r0 * mat.cols);
    let q1 = q0.add(mat.cols);

    if r0 + 4 <= mat.rows {
        let nq0 = q0.add(2 * mat.cols);
        let nq1 = nq0.add(mat.cols);
        let pref_end = mat.cols.min(256);
        let mut off = 0usize;
        while off < pref_end {
            _mm_prefetch(nq0.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(nq1.add(off) as *const i8, _MM_HINT_T0);
            off += 64;
        }
        _mm_prefetch(s0.add(2 * nblk) as *const i8, _MM_HINT_T0);
    }

    let mut acc0 = [_mm512_setzero_ps(); K];
    let mut acc1 = [_mm512_setzero_ps(); K];
    let mut bias0 = [0.0f32; K];
    let mut bias1 = [0.0f32; K];

    for b in 0..nblk {
        if b + 4 < nblk {
            let off = (b + 4) * 64;
            _mm_prefetch(q0.add(off) as *const i8, _MM_HINT_T0);
            _mm_prefetch(q1.add(off) as *const i8, _MM_HINT_T0);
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

        let w0 = _mm512_loadu_si512(q0.add(b * 64) as *const __m512i);
        let ws0 = *s0.add(b);
        for kt in 0..K {
            let dp = _mm512_dpbusd_epi32(zero_i32, w0, x_i8[kt]);
            let cs = _mm512_set1_ps(ws0 * x_sc[kt]);
            acc0[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), cs, acc0[kt]);
            bias0[kt] = ws0.mul_add(x_bias[kt], bias0[kt]);
        }

        let w1 = _mm512_loadu_si512(q1.add(b * 64) as *const __m512i);
        let ws1 = *s1.add(b);
        for kt in 0..K {
            let dp = _mm512_dpbusd_epi32(zero_i32, w1, x_i8[kt]);
            let cs = _mm512_set1_ps(ws1 * x_sc[kt]);
            acc1[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), cs, acc1[kt]);
            bias1[kt] = ws1.mul_add(x_bias[kt], bias1[kt]);
        }
    }

    for kt in 0..K {
        *y_ptr.add((t_base + kt) * mat.rows + r0) = _mm512_reduce_add_ps(acc0[kt]) + bias0[kt];
        *y_ptr.add((t_base + kt) * mat.rows + r0 + 1) = _mm512_reduce_add_ps(acc1[kt]) + bias1[kt];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,fma")]
unsafe fn q8_rows_batched_vnni(
    mat: &CompactQ8Matrix,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    r_start: usize,
    r_end: usize,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let zero_i32 = _mm512_setzero_si512();
    let nblk = mat.cols / 64;

    const ROW_BLK: usize = 64;
    let mut r_blk = r_start;
    while r_blk < r_end {
        let blk_end = (r_blk + ROW_BLK).min(r_end);
        let mut t_base = 0usize;
        while t_base < batch_size {
            let k_tile = (batch_size - t_base).min(4);
            let mut row = r_blk;
            match k_tile {
                2 => {
                    while row + 2 <= blk_end {
                        q8_2rows_k_tile::<2>(mat, qx_batch, t_base, row, y_ptr);
                        row += 2;
                    }
                }
                3 => {
                    while row + 2 <= blk_end {
                        q8_2rows_k_tile::<3>(mat, qx_batch, t_base, row, y_ptr);
                        row += 2;
                    }
                }
                4 => {
                    while row + 2 <= blk_end {
                        q8_2rows_k_tile::<4>(mat, qx_batch, t_base, row, y_ptr);
                        row += 2;
                    }
                }
                _ => {}
            }

            while row < blk_end {
                let s_row = mat.scales64.as_ptr().add(row * nblk);
                let q_row = mat.quants_eo64.as_ptr().add(row * mat.cols);
                let mut v_acc = [_mm512_setzero_ps(); 4];
                let mut v_bias = [0.0f32; 4];

                for b in 0..nblk {
                    if b + 4 < nblk {
                        _mm_prefetch(q_row.add((b + 4) * 64) as *const i8, _MM_HINT_T0);
                    }
                    let w_u8 = _mm512_loadu_si512(q_row.add(b * 64) as *const __m512i);
                    let ws = *s_row.add(b);

                    for kt in 0..k_tile {
                        let ab = qx_batch.get_unchecked((t_base + kt) * nblk + b);
                        let x_i8 = _mm512_loadu_si512(ab.q_i8.as_ptr() as *const __m512i);
                        let dp = _mm512_dpbusd_epi32(zero_i32, w_u8, x_i8);
                        let cs = _mm512_set1_ps(ws * ab.scale);
                        v_acc[kt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), cs, v_acc[kt]);
                        v_bias[kt] = ws.mul_add(ab.neg128_sum_scale, v_bias[kt]);
                    }
                }

                for kt in 0..k_tile {
                    *y_ptr.add((t_base + kt) * mat.rows + row) =
                        _mm512_reduce_add_ps(v_acc[kt]) + v_bias[kt];
                }
                row += 1;
            }
            t_base += k_tile;
        }
        r_blk = blk_end;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,fma")]
unsafe fn q8_rows_gemv_4x_vnni(
    mat: &CompactQ8Matrix,
    qx_batch: &[QuantActBlock64],
    r_start: usize,
    r_end: usize,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let zero_i32 = _mm512_setzero_si512();
    let nblk = mat.cols / 64;

    let pref_end = mat.cols.min(256);
    let mut row = r_start;
    while row + 4 <= r_end {
        let s0 = mat.scales64.as_ptr().add(row * nblk);
        let s1 = s0.add(nblk);
        let s2 = s1.add(nblk);
        let s3 = s2.add(nblk);

        let q0 = mat.quants_eo64.as_ptr().add(row * mat.cols);
        let q1 = q0.add(mat.cols);
        let q2 = q1.add(mat.cols);
        let q3 = q2.add(mat.cols);

        if row + 8 <= r_end {
            let nq0 = q0.add(4 * mat.cols);
            let nq1 = nq0.add(mat.cols);
            let nq2 = nq1.add(mat.cols);
            let nq3 = nq2.add(mat.cols);
            let mut off = 0usize;
            while off < pref_end {
                _mm_prefetch(nq0.add(off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(nq1.add(off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(nq2.add(off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(nq3.add(off) as *const i8, _MM_HINT_T0);
                off += 64;
            }
            _mm_prefetch(s0.add(4 * nblk) as *const i8, _MM_HINT_T0);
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
                let off = (b + 4) * 64;
                _mm_prefetch(q0.add(off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(q1.add(off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(q2.add(off) as *const i8, _MM_HINT_T0);
                _mm_prefetch(q3.add(off) as *const i8, _MM_HINT_T0);
            }

            let ab = qx_batch.get_unchecked(b);
            let x_i8 = _mm512_loadu_si512(ab.q_i8.as_ptr() as *const __m512i);
            let act_sc = ab.scale;
            let act_bias = ab.neg128_sum_scale;

            macro_rules! eval_row_q8 {
                ($q:expr, $s:expr, $acc:expr, $bias:expr) => {{
                    let w_u8 = _mm512_loadu_si512($q.add(b * 64) as *const __m512i);
                    let dp = _mm512_dpbusd_epi32(zero_i32, w_u8, x_i8);
                    let ws = *$s.add(b);
                    let cs = _mm512_set1_ps(ws * act_sc);
                    $acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), cs, $acc);
                    $bias = ws.mul_add(act_bias, $bias);
                }};
            }

            eval_row_q8!(q0, s0, acc0, bias0);
            eval_row_q8!(q1, s1, acc1, bias1);
            eval_row_q8!(q2, s2, acc2, bias2);
            eval_row_q8!(q3, s3, acc3, bias3);
        }

        let sum4 = _mm_add_ps(
            crate::simd_ops::hsum4_avx512(acc0, acc1, acc2, acc3),
            _mm_set_ps(bias3, bias2, bias1, bias0),
        );
        _mm_storeu_ps(y_ptr.add(row), sum4);
        row += 4;
    }

    if row < r_end {
        q8_rows_batched_vnni(mat, qx_batch, 1, row, r_end, y_ptr);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine_sim(a: &[f32], b: &[f32]) -> (f64, f32) {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_err = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
            max_err = max_err.max((x - y).abs());
        }
        (dot / (na.sqrt() * nb.sqrt()), max_err)
    }

    #[test]
    fn test_compact_q4_batched_gemm_accuracy() {
        let rows = 32usize;
        let cols = 128usize;
        let pool = Zen5SpinPool::new(4, false);
        let mut raw_bf16 = Vec::with_capacity(rows * cols * 2);
        let mut w_ref = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 17 + c * 13) % 97) as f32 - 48.0) * 0.02;
                let bits = f32_to_bf16(v);
                w_ref[r * cols + c] = bf16_to_f32(bits);
                raw_bf16.extend_from_slice(&bits.to_le_bytes());
            }
        }

        let q4 = CompactQ4Matrix::from_bf16_le_bytes_par(&raw_bf16, rows, cols, &pool);
        let expected_panels = (rows + 3) / 4;
        let expected_sc_bytes = ((cols / 64) * 8 + 63) & !63;
        let expected_panel_bytes = expected_sc_bytes + (cols / 64) * 128;
        assert_eq!(q4.resident_bytes(), expected_panels * expected_panel_bytes);

        for &batch in &[1usize, 2usize, 3usize, 4usize, 5usize, 8usize] {
            let nblk = cols / 64;
            let mut x_f32 = vec![0.0f32; batch * cols];
            let mut qx = vec![QuantActBlock64::default(); batch * nblk];
            for t in 0..batch {
                for c in 0..cols {
                    x_f32[t * cols + c] = (((t * 31 + c * 7) % 61) as f32 - 30.0) * 0.03;
                }
                quantize_activations_even_odd_w4a8(
                    &x_f32[t * cols..(t + 1) * cols],
                    &mut qx[t * nblk..(t + 1) * nblk],
                );
            }

            let mut y_q4 = vec![0.0f32; batch * rows];
            q4_0_batched_gemm(&q4, &qx, batch, &mut y_q4, &pool);

            let mut y_scalar = vec![0.0f32; batch * rows];
            q4_rows_batched_scalar(q4.as_view(), &qx, batch, 0, rows, y_scalar.as_mut_ptr());
            let (cos_simd, max_err_simd) = cosine_sim(&y_q4, &y_scalar);
            assert!(
                cos_simd > 0.99999 && max_err_simd < 1e-3,
                "batch={batch} simd/scalar drift: cos={cos_simd}, max_err={max_err_simd}"
            );

            let mut y_ref = vec![0.0f32; batch * rows];
            for t in 0..batch {
                for r in 0..rows {
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += w_ref[r * cols + c] * x_f32[t * cols + c];
                    }
                    y_ref[t * rows + r] = acc;
                }
            }
            let (cos_ref, _) = cosine_sim(&y_q4, &y_ref);
            assert!(cos_ref > 0.980, "batch={batch} uniform q4 cosine={cos_ref}");
        }

        // Structured bell-shaped weights representative of real BF16 projections -> cosine > 0.995
        let mut raw_bell = Vec::with_capacity(rows * cols * 2);
        let mut w_bell = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let u1 = (((r * 19 + c * 23) % 101) as f32 - 50.0) * 0.01;
                let u2 = (((r * 7 + c * 41) % 89) as f32 - 44.0) * 0.01;
                let v = (u1 + u2) * 0.5;
                let bits = f32_to_bf16(v);
                w_bell[r * cols + c] = bf16_to_f32(bits);
                raw_bell.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let q4_bell = CompactQ4Matrix::from_bf16_le_bytes_par(&raw_bell, rows, cols, &pool);
        let nblk = cols / 64;
        let x1: Vec<f32> = (0..cols).map(|c| (((c * 13) % 53) as f32 - 26.0) * 0.04).collect();
        let mut qx1 = vec![QuantActBlock64::default(); nblk];
        quantize_activations_even_odd_w4a8(&x1, &mut qx1);
        let mut y_b = vec![0.0f32; rows];
        q4_0_batched_gemm(&q4_bell, &qx1, 1, &mut y_b, &pool);
        let mut y_bref = vec![0.0f32; rows];
        for r in 0..rows {
            for c in 0..cols {
                y_bref[r] += w_bell[r * cols + c] * x1[c];
            }
        }
        let (cos_bell, _) = cosine_sim(&y_b, &y_bref);
        assert!(cos_bell > 0.995, "bell q4 cosine={cos_bell}");

        // 非 4 倍数行数 (17 行) 与单线程 _st 内核 + Q8 4x 核一致性验证
        let rows_odd = 17usize;
        let mut raw_odd = Vec::with_capacity(rows_odd * cols * 2);
        for r in 0..rows_odd {
            for c in 0..cols {
                let bits = f32_to_bf16((((r * 29 + c * 11) % 73) as f32 - 36.0) * 0.02);
                raw_odd.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let q4_odd = CompactQ4Matrix::from_bf16_le_bytes_par(&raw_odd, rows_odd, cols, &pool);
        let q8_odd = CompactQ8Matrix::from_bf16_le_bytes_par(&raw_odd, rows_odd, cols, &pool);
        for &b_sz in &[1usize, 2usize, 3usize, 4usize] {
            let mut x_b = vec![0.0f32; b_sz * cols];
            let mut qx_b = vec![QuantActBlock64::default(); b_sz * nblk];
            for t in 0..b_sz {
                for c in 0..cols {
                    x_b[t * cols + c] = (((t * 17 + c * 13) % 53) as f32 - 26.0) * 0.04;
                }
                quantize_activations_even_odd_w4a8(
                    &x_b[t * cols..(t + 1) * cols],
                    &mut qx_b[t * nblk..(t + 1) * nblk],
                );
            }
            let mut y_q4_mt = vec![0.0f32; b_sz * rows_odd];
            let mut y_q4_sc = vec![0.0f32; b_sz * rows_odd];
            q4_0_batched_gemm(&q4_odd, &qx_b, b_sz, &mut y_q4_mt, &pool);
            q4_rows_batched_scalar(q4_odd.as_view(), &qx_b, b_sz, 0, rows_odd, y_q4_sc.as_mut_ptr());
            let (c1, e1) = cosine_sim(&y_q4_mt, &y_q4_sc);
            assert!(c1 > 0.99999 && e1 < 1e-3, "q4 odd batch={b_sz}");

            let mut y_q8_mt = vec![0.0f32; b_sz * rows_odd];
            let mut y_q8_sc = vec![0.0f32; b_sz * rows_odd];
            q8_0_batched_gemm(&q8_odd, &qx_b, b_sz, &mut y_q8_mt, &pool);
            q8_rows_batched_scalar(&q8_odd, &qx_b, b_sz, 0, rows_odd, y_q8_sc.as_mut_ptr());
            let (c3, e3) = cosine_sim(&y_q8_mt, &y_q8_sc);
            assert!(c3 > 0.99999 && e3 < 1e-3, "q8 odd batch={b_sz}");

            if b_sz == 1 {
                let mut y_q4_st = vec![0.0f32; rows_odd];
                let mut y_q8_st = vec![0.0f32; rows_odd];
                q4_0_batched_gemm_st(&q4_odd, &qx_b, 1, &mut y_q4_st);
                q8_0_batched_gemm_st(&q8_odd, &qx_b, 1, &mut y_q8_st);
                let (c2, e2) = cosine_sim(&y_q4_st, &y_q4_sc);
                let (c4, e4) = cosine_sim(&y_q8_st, &y_q8_sc);
                assert!(c2 > 0.99999 && e2 < 1e-3 && c4 > 0.99999 && e4 < 1e-3);
            }
        }
    }

    #[test]
    fn test_q4_q8_dynamic_steal_large_rows_parity() {
        let rows = 1024usize;
        let cols = 512usize;
        let nblk = cols / 64;
        let pool = Zen5SpinPool::new(4, false);
        let mut raw_bf16 = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 13 + c * 17) % 101) as f32 - 50.0) * 0.015;
                raw_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        let q4 = CompactQ4Matrix::from_bf16_le_bytes_par(&raw_bf16, rows, cols, &pool);
        let q8 = CompactQ8Matrix::from_bf16_le_bytes_par(&raw_bf16, rows, cols, &pool);

        for &batch in &[1usize, 2usize, 4usize] {
            let mut x = vec![0.0f32; batch * cols];
            let mut qx = vec![QuantActBlock64::default(); batch * nblk];
            for t in 0..batch {
                for c in 0..cols {
                    x[t * cols + c] = (((t * 23 + c * 11) % 79) as f32 - 39.0) * 0.03;
                }
                quantize_activations_even_odd_w4a8(
                    &x[t * cols..(t + 1) * cols],
                    &mut qx[t * nblk..(t + 1) * nblk],
                );
            }
            let mut y_q4 = vec![0.0f32; batch * rows];
            let mut y_q4_ref = vec![0.0f32; batch * rows];
            q4_0_batched_gemm(&q4, &qx, batch, &mut y_q4, &pool);
            q4_rows_batched_scalar(q4.as_view(), &qx, batch, 0, rows, y_q4_ref.as_mut_ptr());
            let (c4, e4) = cosine_sim(&y_q4, &y_q4_ref);
            assert!(c4 > 0.99999 && e4 < 1e-3, "q4 steal batch={batch}: cos={c4} err={e4}");

            let mut y_q8 = vec![0.0f32; batch * rows];
            let mut y_q8_ref = vec![0.0f32; batch * rows];
            q8_0_batched_gemm(&q8, &qx, batch, &mut y_q8, &pool);
            q8_rows_batched_scalar(&q8, &qx, batch, 0, rows, y_q8_ref.as_mut_ptr());
            let (c8, e8) = cosine_sim(&y_q8, &y_q8_ref);
            assert!(c8 > 0.99999 && e8 < 1e-3, "q8 steal batch={batch}: cos={c8} err={e8}");
        }
    }

    #[test]
    fn test_compact_q4_view_matches_owned_gemm() {
        let rows = 19usize;
        let cols = 256usize;
        let nblk = cols / 64;
        let pool = Zen5SpinPool::new(4, false);
        let mut raw_bf16 = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 17 + c * 29) % 97) as f32 - 48.0) * 0.02;
                raw_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        let q4 = CompactQ4Matrix::from_bf16_le_bytes_par(&raw_bf16, rows, cols, &pool);
        let (pb, sb, tb) = CompactQ4Matrix::layout_for(rows, cols);
        assert_eq!(pb, q4.panel_bytes);
        assert_eq!(sb, q4.scales_bytes);
        assert_eq!(tb, q4.panel_data.len());
        let view = q4.as_view();

        for &batch in &[1usize, 3usize] {
            let mut x = vec![0.0f32; batch * cols];
            let mut qx = vec![QuantActBlock64::default(); batch * nblk];
            for t in 0..batch {
                for c in 0..cols {
                    x[t * cols + c] = (((t * 31 + c * 7) % 83) as f32 - 41.0) * 0.025;
                }
                quantize_activations_even_odd_w4a8(
                    &x[t * cols..(t + 1) * cols],
                    &mut qx[t * nblk..(t + 1) * nblk],
                );
            }
            let mut y_owned = vec![0.0f32; batch * rows];
            let mut y_view = vec![0.0f32; batch * rows];
            q4_0_batched_gemm(&q4, &qx, batch, &mut y_owned, &pool);
            q4_0_batched_gemm_view(view, &qx, batch, &mut y_view, &pool);
            assert_eq!(y_owned, y_view);

            let mut y_st_owned = vec![0.0f32; batch * rows];
            let mut y_st_view = vec![0.0f32; batch * rows];
            q4_0_batched_gemm_st(&q4, &qx, batch, &mut y_st_owned);
            q4_0_batched_gemm_view_st(view, &qx, batch, &mut y_st_view);
            assert_eq!(y_st_owned, y_st_view);
        }
    }
}
