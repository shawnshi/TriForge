//! HyperEngine v2.0 `W8A8` `AVX-512 VNNI` (`_mm512_dpbusd_epi32`) 稠密层批量算子。
//!
//! 升级特性：
//! - 加载期将 `CompactQ8Matrix` 按 64 列块预先重排为 `[偶32列, 奇32列]`，直接复用与 NF4 完全相同的 `QuantActBlock64` 激活，
//!   使得每层注意力与 MoE 仅需量化 1 次激活即可同时喂给 `W8A8` 稠密矩阵与 `W4A8` NF4 专家栈！
//! - 支持 `batch_size = 1..32` 寄存器级权重复用（Prefill 与推测解码验证零额外权重读取）。

use crate::nf4::{
    quantize_activations_even_odd_w4a8, AlignedU8Lut64, Nf4QuantStateView, QuantActBlock64,
    K_NF4_I8_LUT64, K_NF4_U8_LUT64,
};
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

pub struct CompactBf16Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data_bf16: Vec<u16>,
}

impl CompactBf16Matrix {
    pub fn from_bf16_le_bytes(raw_bytes: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(raw_bytes.len(), rows * cols * 2);
        let mut data_bf16 = Vec::with_capacity(rows * cols);
        for ch in raw_bytes.chunks_exact(2) {
            data_bf16.push(u16::from_le_bytes([ch[0], ch[1]]));
        }
        Self {
            rows,
            cols,
            data_bf16,
        }
    }

    pub fn from_bf16_le_bytes_par(
        raw_bytes: &[u8],
        rows: usize,
        cols: usize,
        pool: &Zen5SpinPool,
    ) -> Self {
        assert_eq!(raw_bytes.len(), rows * cols * 2);
        let total = rows * cols;
        if pool.num_threads() <= 1 || total < 65_536 {
            return Self::from_bf16_le_bytes(raw_bytes, rows, cols);
        }
        let mut data_bf16 = vec![0u16; total];
        let raw_addr = raw_bytes.as_ptr() as usize;
        let dst_addr = data_bf16.as_mut_ptr() as usize;
        pool.parallel_for(rows, move |r_start, r_end| {
            let start = r_start * cols;
            let end = r_end * cols;
            unsafe {
                let src = (raw_addr as *const u8).add(start * 2);
                let dst = (dst_addr as *mut u16).add(start);
                std::ptr::copy_nonoverlapping(src, dst as *mut u8, (end - start) * 2);
            }
        });
        Self {
            rows,
            cols,
            data_bf16,
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.data_bf16.len() * 2
    }

    pub fn raw_memory_ranges(&self) -> [(*const u8, usize); 2] {
        [
            (
                self.data_bf16.as_ptr() as *const u8,
                self.data_bf16.len() * std::mem::size_of::<u16>(),
            ),
            (std::ptr::null(), 0),
        ]
    }
}

pub fn bf16_batched_gemm_st(
    mat: &CompactBf16Matrix,
    x_f32_batch: &[f32],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    let rows = mat.rows;
    let cols = mat.cols;
    if batch_size == 0 || rows == 0 {
        return;
    }
    debug_assert!(x_f32_batch.len() >= batch_size * cols);
    debug_assert!(y_batch.len() >= batch_size * rows);

    let full_tiles = rows / 4;
    for tile in 0..full_tiles {
        let r = tile * 4;
        let w4 = &mat.data_bf16[r * cols..(r + 4) * cols];
        for t in 0..batch_size {
            let x = &x_f32_batch[t * cols..(t + 1) * cols];
            let dots = crate::simd_ops::dot4_rows_bf16_zen5(x, w4, cols);
            let y_base = t * rows + r;
            y_batch[y_base] = dots[0];
            y_batch[y_base + 1] = dots[1];
            y_batch[y_base + 2] = dots[2];
            y_batch[y_base + 3] = dots[3];
        }
    }
    for r in (full_tiles * 4)..rows {
        let w_row = &mat.data_bf16[r * cols..(r + 1) * cols];
        for t in 0..batch_size {
            let x = &x_f32_batch[t * cols..(t + 1) * cols];
            y_batch[t * rows + r] = crate::simd_ops::dot_bf16_f32_zen5(x, w_row);
        }
    }
}

pub fn bf16_batched_gemm(
    mat: &CompactBf16Matrix,
    x_f32_batch: &[f32],
    batch_size: usize,
    y_batch: &mut [f32],
    pool: &Zen5SpinPool,
) {
    let rows = mat.rows;
    let cols = mat.cols;
    if batch_size == 0 || rows == 0 {
        return;
    }
    debug_assert!(x_f32_batch.len() >= batch_size * cols);
    debug_assert!(y_batch.len() >= batch_size * rows);

    if pool.num_threads() <= 1 || rows * cols * batch_size < 65_536 {
        bf16_batched_gemm_st(mat, x_f32_batch, batch_size, y_batch);
        return;
    }

    let num_tiles = (rows + 3) / 4;
    let w_addr = mat.data_bf16.as_ptr() as usize;
    let x_addr = x_f32_batch.as_ptr() as usize;
    let y_addr = y_batch.as_mut_ptr() as usize;
    let w_len = mat.data_bf16.len();
    let x_len = x_f32_batch.len();

    let target_chunks = pool.num_threads().max(1) * 4;
    let chunk_tiles = ((num_tiles + target_chunks - 1) / target_chunks).max(2);
    pool.ensure_caller_pinned();
    pool.parallel_for_dynamic(num_tiles, chunk_tiles, move |tile_start, tile_end| {
        let w_all = unsafe { std::slice::from_raw_parts(w_addr as *const u16, w_len) };
        let x_all = unsafe { std::slice::from_raw_parts(x_addr as *const f32, x_len) };
        let y_ptr = y_addr as *mut f32;

        for tile in tile_start..tile_end {
            let r = tile * 4;
            if r + 4 <= rows {
                let w4 = &w_all[r * cols..(r + 4) * cols];
                for t in 0..batch_size {
                    let x = &x_all[t * cols..(t + 1) * cols];
                    let dots = crate::simd_ops::dot4_rows_bf16_zen5(x, w4, cols);
                    unsafe {
                        let yp = y_ptr.add(t * rows + r);
                        *yp = dots[0];
                        *yp.add(1) = dots[1];
                        *yp.add(2) = dots[2];
                        *yp.add(3) = dots[3];
                    }
                }
            } else {
                for rr in r..rows {
                    let w_row = &w_all[rr * cols..(rr + 1) * cols];
                    for t in 0..batch_size {
                        let x = &x_all[t * cols..(t + 1) * cols];
                        let d = crate::simd_ops::dot_bf16_f32_zen5(x, w_row);
                        unsafe {
                            *y_ptr.add(t * rows + rr) = d;
                        }
                    }
                }
            }
        }
    });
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
        let sc_addr = scales64.as_mut_ptr() as usize;
        let q_addr = quants_eo64.as_mut_ptr() as usize;

        pool.parallel_for(rows, move |r_start, r_end| {
            let sub_rows = r_end.saturating_sub(r_start);
            if sub_rows == 0 {
                return;
            }
            let raw_sub = unsafe {
                std::slice::from_raw_parts(
                    (raw_addr as *const u8).add(r_start * cols * 2),
                    sub_rows * cols * 2,
                )
            };
            let sc_sub = unsafe {
                std::slice::from_raw_parts_mut(
                    (sc_addr as *mut f32).add(r_start * nblk),
                    sub_rows * nblk,
                )
            };
            let q_sub = unsafe {
                std::slice::from_raw_parts_mut(
                    (q_addr as *mut u8).add(r_start * cols),
                    sub_rows * cols,
                )
            };
            quantize_q8_row_range(raw_sub, sub_rows, cols, 0, sub_rows, sc_sub, q_sub);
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

impl<'a> CompactQ4MatrixView<'a> {
    #[inline]
    pub fn row_range_view(
        &self,
        start_row: usize,
        end_row: usize,
    ) -> Option<CompactQ4MatrixView<'a>> {
        if start_row % 4 != 0 || start_row >= end_row || end_row > self.rows {
            return None;
        }
        let p_start = start_row / 4;
        let p_end = (end_row + 3) / 4;
        let byte_start = p_start * self.panel_bytes;
        let byte_end = p_end * self.panel_bytes;
        if byte_end > self.panel_data.len() {
            return None;
        }
        Some(CompactQ4MatrixView {
            rows: end_row - start_row,
            cols: self.cols,
            panel_bytes: self.panel_bytes,
            scales_bytes: self.scales_bytes,
            panel_data: &self.panel_data[byte_start..byte_end],
        })
    }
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

#[inline]
pub fn fill_q4_panel_pad_row(dst_panel: &mut [u8], scales_bytes: usize, r_in: usize, cols: usize) {
    let nblk = cols / 64;
    for b in 0..nblk {
        let sc_off = b * 8 + r_in * 2;
        dst_panel[sc_off] = 0;
        dst_panel[sc_off + 1] = 0;
        let dst_off = scales_bytes + b * 128 + r_in * 32;
        dst_panel[dst_off..dst_off + 32].fill(0x77);
    }
}

#[inline]
pub fn pack_f32_row_into_q4_panel(
    dst_panel: &mut [u8],
    scales_bytes: usize,
    r_in: usize,
    cols: usize,
    row_f32: &[f32],
) {
    assert_eq!(cols % 64, 0, "pack_f32_row_into_q4_panel cols must be divisible by 64");
    debug_assert!(row_f32.len() >= cols);
    let nblk = cols / 64;
    for b in 0..nblk {
        let vals = &row_f32[b * 64..(b + 1) * 64];
        let mut amax = 0.0f32;
        for &v in vals {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d_step = amax / 7.0;
        let id = if d_step != 0.0 { 1.0 / d_step } else { 0.0 };
        let sc_bf16 = f32_to_bf16(d_step * (1.0 / 18.0)).to_le_bytes();
        let sc_off = b * 8 + r_in * 2;
        dst_panel[sc_off] = sc_bf16[0];
        dst_panel[sc_off + 1] = sc_bf16[1];
        let dst_off = scales_bytes + b * 128 + r_in * 32;
        for i in 0..32 {
            let qe = ((vals[2 * i] * id).round().clamp(-7.0, 7.0) as i32 + 7) as u8;
            let qo = ((vals[2 * i + 1] * id).round().clamp(-7.0, 7.0) as i32 + 7) as u8;
            dst_panel[dst_off + i] = ((qe & 0x0f) << 4) | (qo & 0x0f);
        }
    }
}

impl CompactQ4Matrix {
    pub fn from_row_provider_par<F>(
        rows: usize,
        cols: usize,
        pool: &Zen5SpinPool,
        fill_row: F,
    ) -> Self
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        assert_eq!(cols % 64, 0, "CompactQ4Matrix cols must be divisible by 64");
        let (panel_bytes, scales_bytes, total_bytes) = Self::layout_for(rows, cols);
        let num_panels = (rows + 3) / 4;
        let mut panel_data = vec![0u8; total_bytes];
        let pd_addr = panel_data.as_mut_ptr() as usize;
        let chunk = (num_panels / (pool.num_threads().max(1) * 4)).clamp(1, 32);
        pool.parallel_for_dynamic(num_panels, chunk, |p_start, p_end| {
            let mut row_buf = vec![0.0f32; cols];
            for p_idx in p_start..p_end {
                let panel = unsafe {
                    std::slice::from_raw_parts_mut(
                        (pd_addr as *mut u8).add(p_idx * panel_bytes),
                        panel_bytes,
                    )
                };
                for r_in in 0..4usize {
                    let global_r = p_idx * 4 + r_in;
                    if global_r >= rows {
                        fill_q4_panel_pad_row(panel, scales_bytes, r_in, cols);
                    } else {
                        fill_row(global_r, &mut row_buf);
                        pack_f32_row_into_q4_panel(panel, scales_bytes, r_in, cols, &row_buf);
                    }
                }
            }
        });
        Self {
            rows,
            cols,
            panel_bytes,
            scales_bytes,
            panel_data,
        }
    }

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

    #[inline]
    pub fn row_range_view(
        &self,
        start_row: usize,
        end_row: usize,
    ) -> Option<CompactQ4MatrixView<'_>> {
        if start_row % 4 != 0 || start_row >= end_row || end_row > self.rows {
            return None;
        }
        let p_start = start_row / 4;
        let p_end = (end_row + 3) / 4;
        let byte_start = p_start * self.panel_bytes;
        let byte_end = p_end * self.panel_bytes;
        if byte_end > self.panel_data.len() {
            return None;
        }
        Some(CompactQ4MatrixView {
            rows: end_row - start_row,
            cols: self.cols,
            panel_bytes: self.panel_bytes,
            scales_bytes: self.scales_bytes,
            panel_data: &self.panel_data[byte_start..byte_end],
        })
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
    let use_vbmi_vnni = crate::has_avx512_vbmi_vnni_dq();
    #[cfg(not(target_arch = "x86_64"))]
    let use_vbmi_vnni = false;

    if mat.rows * mat.cols <= 64 * 2048 && batch_size <= 4 {
        q4_0_batched_gemm_view_st(mat, qx_batch, batch_size, y_batch);
        return;
    }

    let num_panels = (mat.rows + 3) / 4;
    let y_addr = y_batch.as_mut_ptr() as usize;
    let chunk_mult = if num_panels <= 256 { 4 } else { 8 };
    let target_chunks = pool.num_threads().max(1) * chunk_mult;
    let chunk_panels = ((num_panels + target_chunks - 1) / target_chunks).max(1);
    pool.ensure_caller_pinned();
    pool.parallel_for_dynamic(num_panels, chunk_panels, move |p_start, p_end| {
        let y_ptr = y_addr as *mut f32;
        if use_vbmi_vnni {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                if batch_size == 1 {
                    q4_rows_gemv_4x_vbmi_vnni::<false>(mat, qx_batch, p_start, p_end, y_ptr);
                } else if batch_size == 2 {
                    q4_rows_gemm_2x_vbmi_vnni::<false>(mat, qx_batch, p_start, p_end, y_ptr);
                } else {
                    q4_rows_batched_vbmi_vnni::<false>(
                        mat, qx_batch, batch_size, p_start, p_end, y_ptr,
                    );
                }
            }
        } else {
            let r_start = p_start * 4;
            let r_end = (p_end * 4).min(mat.rows);
            q4_rows_batched_scalar::<false>(mat, qx_batch, batch_size, r_start, r_end, y_ptr);
        }
    });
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
    q4_or_nf4_panel_batched_gemm_view_st::<false>(mat, qx_batch, batch_size, y_batch);
}

/// 单线程无屏障 4-row-tiled NF4 面板矩阵乘（零重排、零重量化误差，复用 `K_NF4_U8_LUT64`）
pub fn nf4_panel_batched_gemm_view_st(
    mat: CompactQ4MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    y_batch: &mut [f32],
) {
    q4_or_nf4_panel_batched_gemm_view_st::<true>(mat, qx_batch, batch_size, y_batch);
}

fn q4_or_nf4_panel_batched_gemm_view_st<const NF4_LUT: bool>(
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
    let use_vbmi_vnni = crate::has_avx512_vbmi_vnni_dq();
    #[cfg(not(target_arch = "x86_64"))]
    let use_vbmi_vnni = false;

    let num_panels = (mat.rows + 3) / 4;
    let y_ptr = y_batch.as_mut_ptr();
    if use_vbmi_vnni {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            if batch_size == 1 {
                q4_rows_gemv_4x_vbmi_vnni::<NF4_LUT>(mat, qx_batch, 0, num_panels, y_ptr);
            } else if batch_size == 2 {
                q4_rows_gemm_2x_vbmi_vnni::<NF4_LUT>(mat, qx_batch, 0, num_panels, y_ptr);
            } else {
                q4_rows_batched_vbmi_vnni::<NF4_LUT>(
                    mat, qx_batch, batch_size, 0, num_panels, y_ptr,
                );
            }
        }
    } else {
        q4_rows_batched_scalar::<NF4_LUT>(mat, qx_batch, batch_size, 0, mat.rows, y_ptr);
    }
}

/// 将 bitsandbytes NF4 双重量化视图无损重排进 4-row-tiled 单流面板（原样保留 NF4 nibble，预解码 `bf16(absmax / 127)`）
pub fn pack_nf4_view_into_panels(view: &Nf4QuantStateView<'_>, dst: &mut [u8]) {
    assert_eq!(view.blocksize, 64, "pack_nf4_view_into_panels requires blocksize=64");
    assert_eq!(
        view.in_cols % 64,
        0,
        "pack_nf4_view_into_panels requires in_cols divisible by 64"
    );
    let (panel_bytes, scales_bytes, total_bytes) =
        CompactQ4Matrix::layout_for(view.out_rows, view.in_cols);
    assert_eq!(
        dst.len(),
        total_bytes,
        "pack_nf4_view_into_panels dst len mismatch"
    );
    dst.fill(0);

    let nblk = view.in_cols / 64;
    let num_panels = (view.out_rows + 3) / 4;
    let inv_127 = 1.0f32 / 127.0f32;
    let nested_pow2 = view.nested_blocksize.is_power_of_two();
    let nested_shift = view.nested_blocksize.trailing_zeros();

    for p_idx in 0..num_panels {
        let panel_off = p_idx * panel_bytes;
        let pk_base = panel_off + scales_bytes;
        for r_in in 0..4usize {
            let row = p_idx * 4 + r_in;
            if row >= view.out_rows {
                for b in 0..nblk {
                    let dst_off = pk_base + b * 128 + r_in * 32;
                    dst[dst_off..dst_off + 32].fill(0x77);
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
                let sc_bf16 = f32_to_bf16(absmax * inv_127).to_le_bytes();
                let sc_off = panel_off + b * 8 + r_in * 2;
                dst[sc_off] = sc_bf16[0];
                dst[sc_off + 1] = sc_bf16[1];

                let src_off = blk_idx * 32;
                let dst_off = pk_base + b * 128 + r_in * 32;
                dst[dst_off..dst_off + 32]
                    .copy_from_slice(&view.packed_weights[src_off..src_off + 32]);
            }
        }
    }
}

fn q4_rows_batched_scalar<const NF4_LUT: bool>(
    mat: CompactQ4MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    r_start: usize,
    r_end: usize,
    y_ptr: *mut f32,
) {
    let nblk = mat.cols / 64;
    let lut = if NF4_LUT {
        &K_NF4_I8_LUT64.0
    } else {
        &K_Q4_I8_LUT64.0
    };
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,fma,avx512dq")]
#[inline]
unsafe fn q4_panel_dot_kx<const K: usize, const NF4_LUT: bool>(
    mat: CompactQ4MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    t_base: usize,
    p_idx: usize,
    p_end: usize,
    lut: std::arch::x86_64::__m512i,
    mask0f: std::arch::x86_64::__m256i,
    zero_i32: std::arch::x86_64::__m512i,
) -> [std::arch::x86_64::__m128; K] {
    use std::arch::x86_64::*;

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
                let ws = bf16_to_f32(std::ptr::read_unaligned(sb.add($r_in)));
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

    let mut out = [_mm_setzero_ps(); K];
    for kt in 0..K {
        out[kt] = _mm_add_ps(
            crate::simd_ops::hsum4_avx512(acc0[kt], acc1[kt], acc2[kt], acc3[kt]),
            _mm_set_ps(bias3[kt], bias2[kt], bias1[kt], bias0[kt]),
        );
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,fma,avx512dq")]
#[inline]
unsafe fn q4_4rows_k_tile<const K: usize, const NF4_LUT: bool>(
    mat: CompactQ4MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    t_base: usize,
    p_idx: usize,
    p_end: usize,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let lut_ptr = if NF4_LUT {
        K_NF4_U8_LUT64.0.as_ptr()
    } else {
        K_Q4_U8_LUT64.0.as_ptr()
    };
    let lut = _mm512_load_si512(lut_ptr as *const __m512i);
    let mask0f = _mm256_set1_epi8(0x0f);
    let zero_i32 = _mm512_setzero_si512();
    let sums = q4_panel_dot_kx::<K, NF4_LUT>(
        mat, qx_batch, t_base, p_idx, p_end, lut, mask0f, zero_i32,
    );

    let row = p_idx * 4;
    if row + 4 <= mat.rows {
        for kt in 0..K {
            _mm_storeu_ps(y_ptr.add((t_base + kt) * mat.rows + row), sums[kt]);
        }
    } else {
        let rem = mat.rows - row;
        for kt in 0..K {
            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(tmp.as_mut_ptr(), sums[kt]);
            let dst = y_ptr.add((t_base + kt) * mat.rows + row);
            for r_in in 0..rem {
                *dst.add(r_in) = tmp[r_in];
            }
        }
    }
}

/// Presence-penalty specification evaluated inside `q4_0_lm_head_topk_par`.
/// Matches `apply_presence_penalty_inplace`: each token present in `seen_bits`
/// or in `extra_draft[..step_idx]` is penalized at most once.
#[derive(Clone, Copy)]
pub struct LmHeadPenaltySpec<'a> {
    pub seen_bits: &'a [u64],
    pub extra_draft: &'a [u32],
    pub extra_base_len: usize,
    pub penalty: f32,
}

impl<'a> LmHeadPenaltySpec<'a> {
    #[inline(always)]
    pub(crate) fn penalty_for_token(&self, tok_id: usize, step_idx: usize) -> f32 {
        if self.penalty <= 0.0 {
            return 0.0;
        }
        let word = tok_id >> 6;
        if word < self.seen_bits.len() && (self.seen_bits[word] & (1u64 << (tok_id & 63))) != 0 {
            return self.penalty;
        }
        let limit = (self.extra_base_len + step_idx).min(self.extra_draft.len());
        if limit > 0 {
            let tid_u32 = tok_id as u32;
            let mut i = 0usize;
            while i < limit {
                if self.extra_draft[i] == tid_u32 {
                    return self.penalty;
                }
                i += 1;
            }
        }
        0.0
    }
}

#[derive(Clone, Copy)]
pub(crate) struct LocalTopK {
    pub(crate) items: [(usize, f32); 64],
    pub(crate) k: usize,
    pub(crate) len: usize,
    pub(crate) min_idx: usize,
    pub(crate) min_val: f32,
}

impl LocalTopK {
    #[inline(always)]
    pub(crate) fn new(k: usize) -> Self {
        Self {
            items: [(usize::MAX, f32::NEG_INFINITY); 64],
            k,
            len: 0,
            min_idx: 0,
            min_val: f32::INFINITY,
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, row: usize, raw_val: f32) {
        let val = if raw_val.is_nan() {
            f32::NEG_INFINITY
        } else {
            raw_val
        };
        if self.k == 1 {
            if self.len == 0
                || val > self.items[0].1
                || (val == self.items[0].1 && row < self.items[0].0)
            {
                self.items[0] = (row, val);
                self.len = 1;
                self.min_idx = 0;
                self.min_val = val;
            }
            return;
        }
        if self.k == 2 {
            if self.len == 0 {
                self.items[0] = (row, val);
                self.len = 1;
                return;
            }
            if self.len == 1 {
                let (r0, v0) = self.items[0];
                if val > v0 || (val == v0 && row < r0) {
                    self.items[0] = (row, val);
                    self.items[1] = (r0, v0);
                    self.min_val = v0;
                    self.min_idx = 1;
                } else {
                    self.items[1] = (row, val);
                    self.min_val = val;
                    self.min_idx = 1;
                }
                self.len = 2;
                return;
            }
            let (r1, v1) = self.items[1];
            if !(val > v1 || (val == v1 && row < r1)) {
                return;
            }
            let (r0, v0) = self.items[0];
            if val > v0 || (val == v0 && row < r0) {
                self.items[1] = (r0, v0);
                self.items[0] = (row, val);
            } else {
                self.items[1] = (row, val);
            }
            self.min_val = self.items[1].1;
            self.min_idx = 1;
            return;
        }
        if self.len < self.k {
            let idx = self.len;
            self.items[idx] = (row, val);
            self.len += 1;
            if idx == 0 || val < self.min_val || (val == self.min_val && row > self.items[self.min_idx].0)
            {
                self.min_val = val;
                self.min_idx = idx;
            }
            return;
        }
        if val < self.min_val || (val == self.min_val && row >= self.items[self.min_idx].0) {
            return;
        }
        self.items[self.min_idx] = (row, val);
        let mut mi = 0usize;
        let mut mv = self.items[0].1;
        let mut mr = self.items[0].0;
        for j in 1..self.k {
            let (rj, vj) = self.items[j];
            if vj < mv || (vj == mv && rj > mr) {
                mi = j;
                mv = vj;
                mr = rj;
            }
        }
        self.min_idx = mi;
        self.min_val = mv;
    }

    #[inline(always)]
    pub(crate) fn write_into(&self, dst: &mut [(usize, f32)]) {
        for i in 0..self.len {
            dst[i] = self.items[i];
        }
        for i in self.len..self.k {
            dst[i] = (usize::MAX, f32::NEG_INFINITY);
        }
    }
}

/// Fused parallel Q4 `lm_head` projection + presence penalty + stack Top-K selection.
/// Writes zero logits to DRAM and performs zero heap allocations.
///
/// - `row_offset`: global vocabulary row index corresponding to local row 0 of `mat`.
/// - `top_k`: `1..=64` (pass `2` for greedy + margin).
/// - `scratch_worker_topk`: length `>= pool.num_threads().max(1) * batch_size * top_k`.
/// - `out_topk`: length `>= batch_size * top_k`, filled sorted desc by score then asc by token ID.
/// - `out_counts`: length `>= batch_size`, number of valid candidates per token (up to `top_k`).
#[allow(clippy::too_many_arguments)]
pub fn q4_0_lm_head_topk_par(
    mat: CompactQ4MatrixView<'_>,
    row_offset: usize,
    qx_batch: &[QuantActBlock64],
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
    q4_0_lm_head_topk_par_per_slot(
        mat,
        row_offset,
        qx_batch,
        batch_size,
        top_k,
        slice,
        pool,
        scratch_worker_topk,
        out_topk,
        out_counts,
    );
}

/// Fused Q4 `lm_head` + per-slot presence penalty + Top-K selection (`0` logits DRAM write).
/// `per_slot_penalties`:
/// - len `0`: no penalty
/// - len `1`: shared spec for all tokens (with `step_idx = t`, used by speculative verify)
/// - len `batch_size`: independent `seen_bits` / `penalty` per slot (with `step_idx = 0`, used by continuous batching)
#[allow(clippy::too_many_arguments)]
pub fn q4_0_lm_head_topk_par_per_slot(
    mat: CompactQ4MatrixView<'_>,
    row_offset: usize,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    top_k: usize,
    per_slot_penalties: &[Option<LmHeadPenaltySpec<'_>>],
    pool: &Zen5SpinPool,
    scratch_worker_topk: &mut [(usize, f32)],
    out_topk: &mut [(usize, f32)],
    out_counts: &mut [usize],
) {
    if batch_size == 0 || mat.rows == 0 || top_k == 0 {
        for c in out_counts.iter_mut().take(batch_size) {
            *c = 0;
        }
        return;
    }
    let k = top_k.min(64).min(mat.rows);
    let nblk = mat.cols / 64;
    let num_threads = pool.num_threads().max(1);
    debug_assert!(qx_batch.len() >= batch_size * nblk);
    debug_assert!(scratch_worker_topk.len() >= num_threads * batch_size * k);
    debug_assert!(out_topk.len() >= batch_size * k);
    debug_assert!(out_counts.len() >= batch_size);

    #[cfg(target_arch = "x86_64")]
    let use_vbmi_vnni = crate::has_avx512_vbmi_vnni_dq();
    #[cfg(not(target_arch = "x86_64"))]
    let use_vbmi_vnni = false;

    let num_panels = (mat.rows + 3) / 4;
    let chunk_mult = if num_panels <= 256 { 4 } else { 8 };
    let target_chunks = num_threads * chunk_mult;
    let chunk_panels = ((num_panels + target_chunks - 1) / target_chunks).max(1);
    let cursor = std::sync::atomic::AtomicUsize::new(0);
    let scratch_addr = scratch_worker_topk.as_mut_ptr() as usize;

    const MAX_BATCH_STACK: usize = 16;
    if batch_size <= MAX_BATCH_STACK {
        pool.ensure_caller_pinned();
        pool.parallel_for_workers(|worker_idx, _nt| {
            let mut trackers = [LocalTopK::new(k); MAX_BATCH_STACK];
            loop {
                let p_start = cursor.fetch_add(chunk_panels, std::sync::atomic::Ordering::Relaxed);
                if p_start >= num_panels {
                    break;
                }
                let p_end = (p_start + chunk_panels).min(num_panels);
                if use_vbmi_vnni {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        q4_topk_range_vbmi_vnni(
                            mat,
                            row_offset,
                            qx_batch,
                            batch_size,
                            p_start,
                            p_end,
                            per_slot_penalties,
                            &mut trackers[..batch_size],
                        );
                    }
                } else {
                    q4_topk_range_scalar(
                        mat,
                        row_offset,
                        qx_batch,
                        batch_size,
                        p_start,
                        p_end,
                        per_slot_penalties,
                        &mut trackers[..batch_size],
                    );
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
    } else {
        // Chunk >16 batches cleanly with zero heap allocation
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
            q4_0_lm_head_topk_par_per_slot(
                mat,
                row_offset,
                &qx_batch[t_off * nblk..(t_off + t_len) * nblk],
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

    // Merge worker Top-K lists per token (descending score, ascending token ID tie-break)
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

#[inline(always)]
pub(crate) fn eval_per_slot_penalty(
    per_slot_penalties: &[Option<LmHeadPenaltySpec<'_>>],
    gid: usize,
    step_idx: usize,
) -> f32 {
    if per_slot_penalties.is_empty() {
        0.0
    } else if per_slot_penalties.len() == 1 {
        per_slot_penalties[0]
            .map(|p| p.penalty_for_token(gid, step_idx))
            .unwrap_or(0.0)
    } else {
        per_slot_penalties[step_idx]
            .map(|p| p.penalty_for_token(gid, 0))
            .unwrap_or(0.0)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,fma,avx512dq")]
unsafe fn q4_topk_range_vbmi_vnni(
    mat: CompactQ4MatrixView<'_>,
    row_offset: usize,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    p_start: usize,
    p_end: usize,
    per_slot_penalties: &[Option<LmHeadPenaltySpec<'_>>],
    trackers: &mut [LocalTopK],
) {
    use std::arch::x86_64::*;

    let lut = _mm512_load_si512(K_Q4_U8_LUT64.0.as_ptr() as *const __m512i);
    let mask0f = _mm256_set1_epi8(0x0f);
    let zero_i32 = _mm512_setzero_si512();

    const PANEL_BLK: usize = 32;
    let mut pb_start = p_start;
    while pb_start < p_end {
        let pb_end = (pb_start + PANEL_BLK).min(p_end);
        let mut t_base = 0usize;
        while t_base < batch_size {
            let k_tile = (batch_size - t_base).min(4);
            macro_rules! push_tile {
                ($KT:expr) => {{
                    for p_idx in pb_start..pb_end {
                        let sums = q4_panel_dot_kx::<$KT, false>(
                            mat, qx_batch, t_base, p_idx, pb_end, lut, mask0f, zero_i32,
                        );
                        let row = p_idx * 4;
                        let rem = (mat.rows - row).min(4);
                        for kt in 0..$KT {
                            let mut vals = [0.0f32; 4];
                            _mm_storeu_ps(vals.as_mut_ptr(), sums[kt]);
                            let step_idx = t_base + kt;
                            let tr = &mut trackers[step_idx];
                            for r_in in 0..rem {
                                let gid = row_offset + row + r_in;
                                let raw = vals[r_in];
                                // Penalties are non-negative; skip bitset lookup when raw score already cannot enter Top-K
                                if tr.len == tr.k && raw < tr.min_val {
                                    continue;
                                }
                                let v = raw
                                    - eval_per_slot_penalty(per_slot_penalties, gid, step_idx);
                                tr.push(gid, v);
                            }
                        }
                    }
                }};
            }
            match k_tile {
                1 => push_tile!(1),
                2 => push_tile!(2),
                3 => push_tile!(3),
                _ => push_tile!(4),
            }
            t_base += k_tile;
        }
        pb_start = pb_end;
    }
}

fn q4_topk_range_scalar(
    mat: CompactQ4MatrixView<'_>,
    row_offset: usize,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    p_start: usize,
    p_end: usize,
    per_slot_penalties: &[Option<LmHeadPenaltySpec<'_>>],
    trackers: &mut [LocalTopK],
) {
    let nblk = mat.cols / 64;
    let lut = &K_Q4_I8_LUT64.0;
    let r_start = p_start * 4;
    let r_end = (p_end * 4).min(mat.rows);
    let mut vals = [0.0f32; 16];
    for row in r_start..r_end {
        let p_idx = row >> 2;
        let r_in = row & 3;
        let panel_off = p_idx * mat.panel_bytes;
        let pk_base = panel_off + mat.scales_bytes;
        let gid = row_offset + row;
        for v in vals.iter_mut().take(batch_size) {
            *v = 0.0;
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
                vals[t] += (dot as f32) * (ws * ab.scale);
            }
        }
        for t in 0..batch_size {
            let tr = &mut trackers[t];
            let raw = vals[t];
            if tr.len == tr.k && raw < tr.min_val {
                continue;
            }
            let v = raw - eval_per_slot_penalty(per_slot_penalties, gid, t);
            tr.push(gid, v);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,fma,avx512dq")]
unsafe fn q4_rows_gemm_2x_vbmi_vnni<const NF4_LUT: bool>(
    mat: CompactQ4MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    p_start: usize,
    p_end: usize,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let lut_ptr = if NF4_LUT {
        K_NF4_U8_LUT64.0.as_ptr()
    } else {
        K_Q4_U8_LUT64.0.as_ptr()
    };
    let lut = _mm512_load_si512(lut_ptr as *const __m512i);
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
                let po = (b + 4) * 128;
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
            let pb = pp.add(b * 128);

            macro_rules! eval_panel_row_2x {
                ($r_in:expr, $a0:expr, $b0:expr, $a1:expr, $b1:expr) => {{
                    let raw32 = _mm256_loadu_si256(pb.add($r_in * 32) as *const __m256i);
                    let idx64 = _mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_and_si256(
                            _mm256_srli_epi16(raw32, 4),
                            mask0f,
                        )),
                        _mm256_and_si256(raw32, mask0f),
                        1,
                    );
                    let w_u8 = _mm512_permutexvar_epi8(idx64, lut);
                    let ws = bf16_to_f32(std::ptr::read_unaligned(sb.add($r_in)));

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

            eval_panel_row_2x!(0, acc0_0, bias0_0, acc0_1, bias0_1);
            eval_panel_row_2x!(1, acc1_0, bias1_0, acc1_1, bias1_1);
            eval_panel_row_2x!(2, acc2_0, bias2_0, acc2_1, bias2_1);
            eval_panel_row_2x!(3, acc3_0, bias3_0, acc3_1, bias3_1);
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
unsafe fn q4_rows_batched_vbmi_vnni<const NF4_LUT: bool>(
    mat: CompactQ4MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    batch_size: usize,
    p_start: usize,
    p_end: usize,
    y_ptr: *mut f32,
) {
    // 外层按 L2 常驻面板块分块（32 panels = 128 行 ≈ 136-272 KiB），内层扫全 batch（k_tile<=4 零寄存器溢出）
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
                        q4_4rows_k_tile::<1, NF4_LUT>(mat, qx_batch, t_base, p_idx, pb_end, y_ptr);
                    }
                }
                2 => {
                    for p_idx in pb_start..pb_end {
                        q4_4rows_k_tile::<2, NF4_LUT>(mat, qx_batch, t_base, p_idx, pb_end, y_ptr);
                    }
                }
                3 => {
                    for p_idx in pb_start..pb_end {
                        q4_4rows_k_tile::<3, NF4_LUT>(mat, qx_batch, t_base, p_idx, pb_end, y_ptr);
                    }
                }
                _ => {
                    for p_idx in pb_start..pb_end {
                        q4_4rows_k_tile::<4, NF4_LUT>(mat, qx_batch, t_base, p_idx, pb_end, y_ptr);
                    }
                }
            }
            t_base += k_tile;
        }
        pb_start = pb_end;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,fma,avx512dq")]
unsafe fn q4_rows_gemv_4x_vbmi_vnni<const NF4_LUT: bool>(
    mat: CompactQ4MatrixView<'_>,
    qx_batch: &[QuantActBlock64],
    p_start: usize,
    p_end: usize,
    y_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    let lut_ptr = if NF4_LUT {
        K_NF4_U8_LUT64.0.as_ptr()
    } else {
        K_Q4_U8_LUT64.0.as_ptr()
    };
    let lut = _mm512_load_si512(lut_ptr as *const __m512i);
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
                    let ws = bf16_to_f32(std::ptr::read_unaligned(sb.add($r_in)));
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
    let use_vnni = crate::has_avx512_vnni_dq();
    #[cfg(not(target_arch = "x86_64"))]
    let use_vnni = false;

    let y_addr = y_batch.as_mut_ptr() as usize;
    let chunk_mult = if mat.rows <= 1024 { 4 } else { 8 };
    let target_chunks = pool.num_threads().max(1) * chunk_mult;
    let chunk_rows = (((mat.rows + target_chunks - 1) / target_chunks).max(4) + 3) & !3;
    pool.ensure_caller_pinned();
    pool.parallel_for_dynamic(mat.rows, chunk_rows, move |r_start, r_end| {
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
    let use_vnni = crate::has_avx512_vnni_dq();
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
#[target_feature(enable = "avx512f,avx512vnni,fma,avx512dq")]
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
#[target_feature(enable = "avx512f,avx512vnni,fma,avx512dq")]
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
                1 => {
                    if row + 4 <= blk_end {
                        let aligned_end = row + ((blk_end - row) & !3);
                        q8_rows_gemv_4x_vnni(
                            mat,
                            &qx_batch[t_base * nblk..],
                            row,
                            aligned_end,
                            y_ptr.add(t_base * mat.rows),
                        );
                        row = aligned_end;
                    }
                }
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
#[target_feature(enable = "avx512f,avx512vnni,fma,avx512dq")]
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
            q4_rows_batched_scalar::<false>(q4.as_view(), &qx, batch, 0, rows, y_scalar.as_mut_ptr());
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
            q4_rows_batched_scalar::<false>(q4_odd.as_view(), &qx_b, b_sz, 0, rows_odd, y_q4_sc.as_mut_ptr());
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
            q4_rows_batched_scalar::<false>(q4.as_view(), &qx, batch, 0, rows, y_q4_ref.as_mut_ptr());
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

    #[test]
    fn test_compact_q4_row_range_view_matches_full() {
        let rows = 68usize;
        let cols = 128usize;
        let nblk = cols / 64;
        let pool = Zen5SpinPool::new(4, false);
        let mut raw_bf16 = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 13 + c * 23) % 89) as f32 - 44.0) * 0.02;
                raw_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        let q4 = CompactQ4Matrix::from_bf16_le_bytes_par(&raw_bf16, rows, cols, &pool);
        assert!(q4.row_range_view(2, 16).is_none());
        assert!(q4.row_range_view(32, 32).is_none());
        assert!(q4.row_range_view(0, 72).is_none());

        let v0 = q4.row_range_view(0, 32).unwrap();
        let v1 = q4.row_range_view(32, 68).unwrap();

        for &batch in &[1usize, 2usize] {
            let mut x = vec![0.0f32; batch * cols];
            let mut qx = vec![QuantActBlock64::default(); batch * nblk];
            for t in 0..batch {
                for c in 0..cols {
                    x[t * cols + c] = (((t * 19 + c * 11) % 79) as f32 - 39.0) * 0.025;
                }
                quantize_activations_even_odd_w4a8(
                    &x[t * cols..(t + 1) * cols],
                    &mut qx[t * nblk..(t + 1) * nblk],
                );
            }
            let mut y_full = vec![0.0f32; batch * rows];
            q4_0_batched_gemm(&q4, &qx, batch, &mut y_full, &pool);

            let mut y0 = vec![0.0f32; batch * 32];
            let mut y1 = vec![0.0f32; batch * 36];
            q4_0_batched_gemm_view(v0, &qx, batch, &mut y0, &pool);
            q4_0_batched_gemm_view(v1, &qx, batch, &mut y1, &pool);

            for t in 0..batch {
                assert_eq!(&y0[t * 32..(t + 1) * 32], &y_full[t * rows..t * rows + 32]);
                assert_eq!(&y1[t * 36..(t + 1) * 36], &y_full[t * rows + 32..(t + 1) * rows]);
            }
        }
    }

    #[test]
    fn test_nf4_panel_pack_and_gemm_matches_nf4_reference() {
        let rows = 128usize;
        let cols = 256usize;
        let nblk_row = cols / 64;
        let total_blks = rows * nblk_row;
        let nested_bs = 256usize;

        let packed: Vec<u8> = (0..(rows * cols) / 2)
            .map(|i| ((((i * 7 + 3) & 0x0f) << 4) | ((i * 11 + 5) & 0x0f)) as u8)
            .collect();
        let q_abs: Vec<u8> = (0..total_blks).map(|i| ((i * 13 + 9) & 0xff) as u8).collect();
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

        let (panel_bytes, scales_bytes, total_bytes) = CompactQ4Matrix::layout_for(rows, cols);
        let mut buf = vec![0u8; total_bytes];
        pack_nf4_view_into_panels(&nf4_view, &mut buf);
        let mat_view = CompactQ4MatrixView {
            rows,
            cols,
            panel_bytes,
            scales_bytes,
            panel_data: &buf,
        };
        let v0 = mat_view.row_range_view(0, 64).unwrap();
        let v1 = mat_view.row_range_view(64, 128).unwrap();

        for &batch in &[1usize, 2usize] {
            let mut qx = vec![QuantActBlock64::default(); batch * nblk_row];
            for t in 0..batch {
                let x: Vec<f32> = (0..cols)
                    .map(|c| (((t * 37 + c * 17) % 97) as f32 - 48.0) * 0.025)
                    .collect();
                quantize_activations_even_odd_w4a8(&x, &mut qx[t * nblk_row..(t + 1) * nblk_row]);
            }
            let mut y_ref = vec![0.0f32; batch * rows];
            crate::nf4::nf4_w4a8_batched_gemm_st(&nf4_view, &qx, batch, &mut y_ref);

            let mut y_full = vec![0.0f32; batch * rows];
            nf4_panel_batched_gemm_view_st(mat_view, &qx, batch, &mut y_full);
            let (cos, err) = cosine_sim(&y_full, &y_ref);
            assert!(
                cos > 0.99995 && err < 0.02,
                "nf4 panel full batch={batch}: cos={cos} err={err}"
            );

            let mut y0 = vec![0.0f32; batch * 64];
            let mut y1 = vec![0.0f32; batch * 64];
            nf4_panel_batched_gemm_view_st(v0, &qx, batch, &mut y0);
            nf4_panel_batched_gemm_view_st(v1, &qx, batch, &mut y1);
            for t in 0..batch {
                assert_eq!(&y0[t * 64..(t + 1) * 64], &y_full[t * rows..t * rows + 64]);
                assert_eq!(&y1[t * 64..(t + 1) * 64], &y_full[t * rows + 64..(t + 1) * rows]);
            }
        }
    }

    #[test]
    fn test_q4_and_nf4_gemm_b2_matches_scalar() {
        let rows = 131usize; // non-multiple of 4 to exercise tail handling
        let cols = 256usize;
        let nblk_row = cols / 64;
        let batch = 2usize;
        let (panel_bytes, scales_bytes, total_bytes) = CompactQ4Matrix::layout_for(rows, cols);
        let num_panels = (rows + 3) / 4;

        let mut panel_data = vec![0u8; total_bytes];
        for p_idx in 0..num_panels {
            let p_off = p_idx * panel_bytes;
            for b in 0..nblk_row {
                for r_in in 0..4usize {
                    let row = p_idx * 4 + r_in;
                    let sc = if row < rows {
                        f32_to_bf16(0.02 + ((row * 7 + b * 3) % 19) as f32 * 0.005)
                    } else {
                        0
                    };
                    let sc_le = sc.to_le_bytes();
                    let so = p_off + b * 8 + r_in * 2;
                    panel_data[so] = sc_le[0];
                    panel_data[so + 1] = sc_le[1];
                    let po = p_off + scales_bytes + b * 128 + r_in * 32;
                    for i in 0..32usize {
                        let hi = ((row * 5 + b * 11 + i * 3) % 16) as u8;
                        let lo = ((row * 13 + b * 7 + i * 5) % 16) as u8;
                        panel_data[po + i] = (hi << 4) | lo;
                    }
                }
            }
        }
        let mat_view = CompactQ4MatrixView {
            rows,
            cols,
            panel_bytes,
            scales_bytes,
            panel_data: &panel_data,
        };

        let mut qx = vec![QuantActBlock64::default(); batch * nblk_row];
        for t in 0..batch {
            let x: Vec<f32> = (0..cols)
                .map(|c| (((t * 41 + c * 19) % 89) as f32 - 44.0) * 0.03)
                .collect();
            quantize_activations_even_odd_w4a8(&x, &mut qx[t * nblk_row..(t + 1) * nblk_row]);
        }

        let pool = Zen5SpinPool::new(4, false);

        // Q4_0 LUT (NF4_LUT = false) via parallel q4_0_batched_gemm_view
        let mut y_q4_ref = vec![0.0f32; batch * rows];
        q4_rows_batched_scalar::<false>(mat_view, &qx, batch, 0, rows, y_q4_ref.as_mut_ptr());
        let mut y_q4_simd = vec![0.0f32; batch * rows];
        q4_0_batched_gemm_view(mat_view, &qx, batch, &mut y_q4_simd, &pool);
        let max_q4_err = y_q4_ref
            .iter()
            .zip(&y_q4_simd)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_q4_err < 1e-3, "q4 B=2 max_err={max_q4_err}");

        // NF4 LUT (NF4_LUT = true) via nf4_panel_batched_gemm_view_st
        let mut y_nf4_ref = vec![0.0f32; batch * rows];
        q4_rows_batched_scalar::<true>(mat_view, &qx, batch, 0, rows, y_nf4_ref.as_mut_ptr());
        let mut y_nf4_simd = vec![0.0f32; batch * rows];
        nf4_panel_batched_gemm_view_st(mat_view, &qx, batch, &mut y_nf4_simd);
        let max_nf4_err = y_nf4_ref
            .iter()
            .zip(&y_nf4_simd)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_nf4_err < 1e-3, "nf4 B=2 max_err={max_nf4_err}");
    }

    #[test]
    fn test_q4_lm_head_topk_matches_full_gemm_with_penalty() {
        let rows = 131usize; // non-multiple of 4
        let cols = 128usize;
        let nblk = cols / 64;
        let pool = Zen5SpinPool::new(4, false);
        let mut raw_bf16 = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 19 + c * 23) % 101) as f32 - 50.0) * 0.025;
                raw_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        let q4 = CompactQ4Matrix::from_bf16_le_bytes_par(&raw_bf16, rows, cols, &pool);
        let row_offset = 4096usize;
        let mut seen_bits = vec![0u64; (row_offset + rows + 64) / 64];
        for tid in [row_offset + 1, row_offset + 7, row_offset + 42, row_offset + 100] {
            seen_bits[tid >> 6] |= 1u64 << (tid & 63);
        }
        // Include a duplicate of seen_bits (row_offset + 7) and repeated draft token (row_offset + 12)
        let extra_draft = [
            (row_offset + 7) as u32,
            (row_offset + 12) as u32,
            (row_offset + 12) as u32,
            (row_offset + 55) as u32,
            (row_offset + 88) as u32,
        ];
        let pen_val = 2.5f32;
        let pen = LmHeadPenaltySpec {
            seen_bits: &seen_bits,
            extra_draft: &extra_draft,
            extra_base_len: 0,
            penalty: pen_val,
        };

        for &batch in &[1usize, 2usize, 3usize, 4usize, 6usize] {
            let mut qx = vec![QuantActBlock64::default(); batch * nblk];
            for t in 0..batch {
                let x: Vec<f32> = (0..cols)
                    .map(|c| (((t * 37 + c * 13) % 83) as f32 - 41.0) * 0.04)
                    .collect();
                quantize_activations_even_odd_w4a8(&x, &mut qx[t * nblk..(t + 1) * nblk]);
            }

            let mut full_y = vec![0.0f32; batch * rows];
            q4_0_batched_gemm_view(q4.as_view(), &qx, batch, &mut full_y, &pool);

            for &top_k in &[1usize, 2usize, 20usize] {
                let mut scratch = vec![(usize::MAX, f32::NEG_INFINITY); pool.num_threads() * batch * top_k];
                let mut out_topk = vec![(usize::MAX, f32::NEG_INFINITY); batch * top_k];
                let mut out_counts = vec![0usize; batch];
                q4_0_lm_head_topk_par(
                    q4.as_view(),
                    row_offset,
                    &qx,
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
                            let mut v = full_y[t * rows + r];
                            let in_seen = (seen_bits[gid >> 6] & (1u64 << (gid & 63))) != 0;
                            let in_draft = extra_draft[..t.min(extra_draft.len())]
                                .contains(&(gid as u32));
                            if in_seen || in_draft {
                                v -= pen_val;
                            }
                            (gid, v)
                        })
                        .collect();
                    ref_items.sort_unstable_by(|a, b| {
                        b.1.partial_cmp(&a.1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    for i in 0..top_k {
                        let (got_id, got_v) = out_topk[t * top_k + i];
                        let (exp_id, exp_v) = ref_items[i];
                        assert_eq!(
                            got_id, exp_id,
                            "batch={batch} top_k={top_k} t={t} rank={i}: got ({got_id},{got_v}) vs exp ({exp_id},{exp_v})"
                        );
                        assert!(
                            (got_v - exp_v).abs() < 1e-4,
                            "batch={batch} top_k={top_k} t={t} rank={i}: value diff {} vs {}",
                            got_v,
                            exp_v
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_q4_lm_head_topk_per_slot_independent_penalties() {
        let rows = 131usize;
        let cols = 128usize;
        let batch = 4usize;
        let top_k = 8usize;
        let row_offset = 64usize;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.037).sin() * 0.5)
            .collect();
        let w_bf16: Vec<u8> = w_f32
            .iter()
            .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
            .collect();
        let pool = Zen5SpinPool::new(4, false);
        let q4 = CompactQ4Matrix::from_bf16_le_bytes_par(&w_bf16, rows, cols, &pool);
        let nblk = cols / 64;
        let mut qx = vec![QuantActBlock64::default(); batch * nblk];
        for t in 0..batch {
            let x: Vec<f32> = (0..cols)
                .map(|i| (((t * 19 + i) as f32) * 0.053).cos() * 0.7)
                .collect();
            quantize_activations_even_odd_w4a8(&x, &mut qx[t * nblk..(t + 1) * nblk]);
        }
        let mut full_y = vec![0.0f32; batch * rows];
        q4_0_batched_gemm_view(q4.as_view(), &qx, batch, &mut full_y, &pool);

        // 4 independent slots with distinct seen_bits and distinct penalties
        let mut seen_vecs: Vec<Vec<u64>> = vec![vec![0u64; 8]; batch];
        let pens = [0.0f32, 0.7f32, 1.5f32, 2.2f32];
        for s in 0..batch {
            for k in 0..10 {
                let tok = row_offset + ((s * 29 + k * 7) % rows);
                seen_vecs[s][tok >> 6] |= 1u64 << (tok & 63);
            }
        }
        let specs: Vec<Option<LmHeadPenaltySpec<'_>>> = (0..batch)
            .map(|s| {
                if pens[s] > 0.0 {
                    Some(LmHeadPenaltySpec {
                        seen_bits: &seen_vecs[s],
                        extra_draft: &[],
                        extra_base_len: 0,
                        penalty: pens[s],
                    })
                } else {
                    None
                }
            })
            .collect();

        let mut scratch = vec![(usize::MAX, f32::NEG_INFINITY); pool.num_threads() * batch * top_k];
        let mut out_topk = vec![(usize::MAX, f32::NEG_INFINITY); batch * top_k];
        let mut out_counts = vec![0usize; batch];
        q4_0_lm_head_topk_par_per_slot(
            q4.as_view(),
            row_offset,
            &qx,
            batch,
            top_k,
            &specs,
            &pool,
            &mut scratch,
            &mut out_topk,
            &mut out_counts,
        );

        for s in 0..batch {
            assert_eq!(out_counts[s], top_k);
            let mut ref_items: Vec<(usize, f32)> = (0..rows)
                .map(|r| {
                    let gid = row_offset + r;
                    let mut v = full_y[s * rows + r];
                    if pens[s] > 0.0 && (seen_vecs[s][gid >> 6] & (1u64 << (gid & 63))) != 0 {
                        v -= pens[s];
                    }
                    (gid, v)
                })
                .collect();
            ref_items.sort_unstable_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            for i in 0..top_k {
                let (got_id, got_v) = out_topk[s * top_k + i];
                let (exp_id, exp_v) = ref_items[i];
                assert_eq!(got_id, exp_id, "slot={s} rank={i}");
                assert!((got_v - exp_v).abs() < 1e-4, "slot={s} rank={i} diff");
            }
        }
    }

    #[test]
    fn test_q4_and_q8_batched_k8_matches_scalar() {
        let rows = 130usize; // non-multiple of 4 to cover panel tail
        let cols = 256usize;
        let pool = Zen5SpinPool::new(4, false);
        let w_bf16: Vec<u8> = (0..rows * cols)
            .flat_map(|i| f32_to_bf16(((i as f32) * 0.031).sin() * 0.6).to_le_bytes())
            .collect();
        let q4 = CompactQ4Matrix::from_bf16_le_bytes_par(&w_bf16, rows, cols, &pool);
        let q8 = CompactQ8Matrix::from_bf16_le_bytes_par(&w_bf16, rows, cols, &pool);
        let nblk = cols / 64;

        for &batch in &[8usize, 9, 15, 16, 32] {
            let mut qx = vec![QuantActBlock64::default(); batch * nblk];
            for t in 0..batch {
                let x: Vec<f32> = (0..cols)
                    .map(|i| (((t * 17 + i) as f32) * 0.047).cos() * 0.8)
                    .collect();
                quantize_activations_even_odd_w4a8(&x, &mut qx[t * nblk..(t + 1) * nblk]);
            }

            let mut y_q4 = vec![0.0f32; batch * rows];
            q4_0_batched_gemm_view(q4.as_view(), &qx, batch, &mut y_q4, &pool);
            let mut y_q4_ref = vec![0.0f32; batch * rows];
            q4_rows_batched_scalar::<false>(q4.as_view(), &qx, batch, 0, rows, y_q4_ref.as_mut_ptr());
            let err_q4 = y_q4
                .iter()
                .zip(&y_q4_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_q4 < 1e-3, "q4 k8 batch={batch} err={err_q4}");

            let mut y_nf4 = vec![0.0f32; batch * rows];
            nf4_panel_batched_gemm_view_st(q4.as_view(), &qx, batch, &mut y_nf4);
            let mut y_nf4_ref = vec![0.0f32; batch * rows];
            q4_rows_batched_scalar::<true>(q4.as_view(), &qx, batch, 0, rows, y_nf4_ref.as_mut_ptr());
            let err_nf4 = y_nf4
                .iter()
                .zip(&y_nf4_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_nf4 < 1e-3, "nf4 panel k8 batch={batch} err={err_nf4}");

            let mut y_q8 = vec![0.0f32; batch * rows];
            q8_0_batched_gemm(&q8, &qx, batch, &mut y_q8, &pool);
            let mut y_q8_ref = vec![0.0f32; batch * rows];
            q8_rows_batched_scalar(&q8, &qx, batch, 0, rows, y_q8_ref.as_mut_ptr());
            let err_q8 = y_q8
                .iter()
                .zip(&y_q8_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_q8 < 1e-3, "q8 k8 batch={batch} err={err_q8}");
        }
    }

    #[test]
    fn test_bf16_batched_gemm_matches_scalar() {
        let pool = Zen5SpinPool::new(4, false);
        for &(rows, cols, batch) in &[(33usize, 256usize, 1usize), (33, 256, 7), (256, 2048, 4), (640, 2048, 1)] {
            let raw: Vec<u8> = (0..rows * cols)
                .flat_map(|i| f32_to_bf16(((i as f32) * 0.017).sin() * 0.5).to_le_bytes())
                .collect();
            let mat = CompactBf16Matrix::from_bf16_le_bytes_par(&raw, rows, cols, &pool);
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.029).cos() * 0.9)
                .collect();
            let mut y_par = vec![0.0f32; batch * rows];
            let mut y_st = vec![0.0f32; batch * rows];
            bf16_batched_gemm(&mat, &x, batch, &mut y_par, &pool);
            bf16_batched_gemm_st(&mat, &x, batch, &mut y_st);

            let mut max_err_par = 0.0f32;
            let mut max_err_st = 0.0f32;
            for t in 0..batch {
                for r in 0..rows {
                    let mut ref_acc = 0.0f32;
                    for c in 0..cols {
                        ref_acc = x[t * cols + c]
                            .mul_add(bf16_to_f32(mat.data_bf16[r * cols + c]), ref_acc);
                    }
                    max_err_par = max_err_par.max((y_par[t * rows + r] - ref_acc).abs());
                    max_err_st = max_err_st.max((y_st[t * rows + r] - ref_acc).abs());
                }
            }
            assert!(max_err_par < 1e-4, "bf16 par ({rows}x{cols}, b={batch}) err={max_err_par}");
            assert!(max_err_st < 1e-4, "bf16 st ({rows}x{cols}, b={batch}) err={max_err_st}");
        }
    }
}
