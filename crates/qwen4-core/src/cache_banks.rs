//! Persistent mmap-backed hot expert and MTP Q4 cache banks (`TFMTPQ41`, `TFHMOE01`, `TFHMG001`).
use super::*;

pub(super) struct TempFileCleanup(pub(super) Option<PathBuf>);

impl Drop for TempFileCleanup {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

pub(super) struct MtpQ4ExpertBankMmap {
    pub(super) mmap: Arc<ReadOnlyMmap>,
    pub(super) num_experts: usize,
    pub(super) gu_rows: usize,
    pub(super) gu_cols: usize,
    pub(super) gu_panel_bytes: usize,
    pub(super) gu_scales_bytes: usize,
    pub(super) gu_expert_bytes: usize,
    pub(super) dn_rows: usize,
    pub(super) dn_cols: usize,
    pub(super) dn_panel_bytes: usize,
    pub(super) dn_scales_bytes: usize,
    pub(super) dn_expert_bytes: usize,
    pub(super) expert_stride_bytes: usize,
}

impl MtpQ4ExpertBankMmap {
    pub(super) fn default_cache_path() -> Option<PathBuf> {
        if let Some(v) = std::env::var_os("TRIFORGE_MTP_Q4_CACHE") {
            let s = v.to_string_lossy();
            let trimmed = s.trim();
            if trimmed.eq_ignore_ascii_case("0")
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off")
            {
                return None;
            }
            if !trimmed.is_empty() {
                return Some(PathBuf::from(v));
            }
        }
        let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
        Some(
            PathBuf::from(home)
                .join(".qwen4_foundry")
                .join("cache")
                .join("mtp_experts_q4_v1.bin"),
        )
    }

    pub(super) fn compute_source_fingerprint(gu_raw: &[u8], dn_raw: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&(gu_raw.len() as u64).to_le_bytes());
        mix(&(dn_raw.len() as u64).to_le_bytes());
        for src in [gu_raw, dn_raw] {
            if src.is_empty() {
                continue;
            }
            let take = src.len().min(64);
            mix(&src[..take]);
            let mid = src.len() / 2;
            let mid_start = mid.saturating_sub(take / 2);
            mix(&src[mid_start..(mid_start + take).min(src.len())]);
            let tail_start = src.len().saturating_sub(take);
            mix(&src[tail_start..]);
        }
        h
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_open_validated(
        path: &Path,
        num_experts: usize,
        gu_rows: usize,
        gu_cols: usize,
        dn_rows: usize,
        dn_cols: usize,
        gu_src_len: usize,
        dn_src_len: usize,
        fingerprint: u64,
    ) -> Option<Self> {
        if gu_cols % 64 != 0 || dn_cols % 64 != 0 || num_experts == 0 {
            return None;
        }
        let (gu_panel_bytes, gu_scales_bytes, gu_expert_bytes) =
            CompactQ4Matrix::layout_for(gu_rows, gu_cols);
        let (dn_panel_bytes, dn_scales_bytes, dn_expert_bytes) =
            CompactQ4Matrix::layout_for(dn_rows, dn_cols);
        let expert_stride_bytes = gu_expert_bytes.checked_add(dn_expert_bytes)?;
        let expected_len = MTP_Q4_CACHE_HEADER_BYTES
            .checked_add(num_experts.checked_mul(expert_stride_bytes)?)?;

        let mmap = ReadOnlyMmap::open(path).ok()?;
        let data = mmap.as_slice();
        if data.len() != expected_len || data.len() < MTP_Q4_CACHE_HEADER_BYTES {
            return None;
        }
        if &data[0..8] != MTP_Q4_CACHE_MAGIC {
            return None;
        }
        let read_u64 = |off: usize| -> Option<u64> {
            Some(u64::from_le_bytes(data[off..off + 8].try_into().ok()?))
        };
        if read_u64(8)? as usize != num_experts
            || read_u64(16)? as usize != gu_rows
            || read_u64(24)? as usize != gu_cols
            || read_u64(32)? as usize != dn_rows
            || read_u64(40)? as usize != dn_cols
            || read_u64(48)? as usize != gu_panel_bytes
            || read_u64(56)? as usize != gu_scales_bytes
            || read_u64(64)? as usize != gu_expert_bytes
            || read_u64(72)? as usize != dn_panel_bytes
            || read_u64(80)? as usize != dn_scales_bytes
            || read_u64(88)? as usize != dn_expert_bytes
            || read_u64(96)? as usize != gu_src_len
            || read_u64(104)? as usize != dn_src_len
            || read_u64(112)? != fingerprint
        {
            return None;
        }
        Some(Self {
            mmap: Arc::new(mmap),
            num_experts,
            gu_rows,
            gu_cols,
            gu_panel_bytes,
            gu_scales_bytes,
            gu_expert_bytes,
            dn_rows,
            dn_cols,
            dn_panel_bytes,
            dn_scales_bytes,
            dn_expert_bytes,
            expert_stride_bytes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_and_open(
        path: &Path,
        gu_raw: &[u8],
        dn_raw: &[u8],
        num_experts: usize,
        gu_rows: usize,
        gu_cols: usize,
        dn_rows: usize,
        dn_cols: usize,
        pool: &Zen5SpinPool,
    ) -> Result<Self, String> {
        use std::io::Write;

        let gu_bf16_bytes = gu_rows
            .checked_mul(gu_cols)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "MTP gate_up shape overflow".to_string())?;
        let dn_bf16_bytes = dn_rows
            .checked_mul(dn_cols)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "MTP down shape overflow".to_string())?;
        if num_experts * gu_bf16_bytes > gu_raw.len() || num_experts * dn_bf16_bytes > dn_raw.len()
        {
            return Err("MTP BF16 tensor shorter than expected expert count".to_string());
        }
        if gu_cols % 64 != 0 || dn_cols % 64 != 0 {
            return Err("MTP cols must be divisible by 64".to_string());
        }

        let (gu_panel_bytes, gu_scales_bytes, gu_expert_bytes) =
            CompactQ4Matrix::layout_for(gu_rows, gu_cols);
        let (dn_panel_bytes, dn_scales_bytes, dn_expert_bytes) =
            CompactQ4Matrix::layout_for(dn_rows, dn_cols);
        let fingerprint = Self::compute_source_fingerprint(gu_raw, dn_raw);

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create MTP Q4 cache dir failed: {e}"))?;
            }
        }
        let tmp_path = crate::arena::unique_temp_path(path);
        let mut tmp_guard = TempFileCleanup(Some(tmp_path.clone()));
        let file = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("create MTP Q4 cache tmp failed: {e}"))?;
        let mut writer = std::io::BufWriter::with_capacity(4 * 1024 * 1024, file);

        let mut hdr = [0u8; MTP_Q4_CACHE_HEADER_BYTES];
        hdr[0..8].copy_from_slice(MTP_Q4_CACHE_MAGIC);
        hdr[8..16].copy_from_slice(&(num_experts as u64).to_le_bytes());
        hdr[16..24].copy_from_slice(&(gu_rows as u64).to_le_bytes());
        hdr[24..32].copy_from_slice(&(gu_cols as u64).to_le_bytes());
        hdr[32..40].copy_from_slice(&(dn_rows as u64).to_le_bytes());
        hdr[40..48].copy_from_slice(&(dn_cols as u64).to_le_bytes());
        hdr[48..56].copy_from_slice(&(gu_panel_bytes as u64).to_le_bytes());
        hdr[56..64].copy_from_slice(&(gu_scales_bytes as u64).to_le_bytes());
        hdr[64..72].copy_from_slice(&(gu_expert_bytes as u64).to_le_bytes());
        hdr[72..80].copy_from_slice(&(dn_panel_bytes as u64).to_le_bytes());
        hdr[80..88].copy_from_slice(&(dn_scales_bytes as u64).to_le_bytes());
        hdr[88..96].copy_from_slice(&(dn_expert_bytes as u64).to_le_bytes());
        hdr[96..104].copy_from_slice(&(gu_raw.len() as u64).to_le_bytes());
        hdr[104..112].copy_from_slice(&(dn_raw.len() as u64).to_le_bytes());
        hdr[112..120].copy_from_slice(&fingerprint.to_le_bytes());
        writer
            .write_all(&hdr)
            .map_err(|e| format!("write MTP Q4 cache header failed: {e}"))?;

        for exp_id in 0..num_experts {
            let gu_slice = &gu_raw[exp_id * gu_bf16_bytes..(exp_id + 1) * gu_bf16_bytes];
            let dn_slice = &dn_raw[exp_id * dn_bf16_bytes..(exp_id + 1) * dn_bf16_bytes];
            let gu_q4 = CompactQ4Matrix::from_bf16_le_bytes_par(gu_slice, gu_rows, gu_cols, pool);
            let dn_q4 = CompactQ4Matrix::from_bf16_le_bytes_par(dn_slice, dn_rows, dn_cols, pool);
            writer
                .write_all(&gu_q4.panel_data)
                .map_err(|e| format!("write MTP Q4 gate_up expert {exp_id} failed: {e}"))?;
            writer
                .write_all(&dn_q4.panel_data)
                .map_err(|e| format!("write MTP Q4 down expert {exp_id} failed: {e}"))?;
        }
        writer
            .flush()
            .map_err(|e| format!("flush MTP Q4 cache failed: {e}"))?;
        drop(writer);

        if std::fs::rename(&tmp_path, path).is_err() {
            let _ = std::fs::remove_file(path);
            if std::fs::rename(&tmp_path, path).is_err() {
                std::fs::copy(&tmp_path, path)
                    .map_err(|e| format!("copy MTP Q4 cache into place failed: {e}"))?;
                let _ = std::fs::remove_file(&tmp_path);
            }
        }
        tmp_guard.0 = None;

        Self::try_open_validated(
            path,
            num_experts,
            gu_rows,
            gu_cols,
            dn_rows,
            dn_cols,
            gu_raw.len(),
            dn_raw.len(),
            fingerprint,
        )
        .ok_or_else(|| "failed to reopen newly built MTP Q4 cache".to_string())
    }

    #[inline]
    pub(super) fn gu_view(&self, exp_id: usize) -> CompactQ4MatrixView<'_> {
        let base = MTP_Q4_CACHE_HEADER_BYTES + exp_id * self.expert_stride_bytes;
        CompactQ4MatrixView {
            rows: self.gu_rows,
            cols: self.gu_cols,
            panel_bytes: self.gu_panel_bytes,
            scales_bytes: self.gu_scales_bytes,
            panel_data: &self.mmap.as_slice()[base..base + self.gu_expert_bytes],
        }
    }

    #[inline]
    pub(super) fn dn_view(&self, exp_id: usize) -> CompactQ4MatrixView<'_> {
        let base =
            MTP_Q4_CACHE_HEADER_BYTES + exp_id * self.expert_stride_bytes + self.gu_expert_bytes;
        CompactQ4MatrixView {
            rows: self.dn_rows,
            cols: self.dn_cols,
            panel_bytes: self.dn_panel_bytes,
            scales_bytes: self.dn_scales_bytes,
            panel_data: &self.mmap.as_slice()[base..base + self.dn_expert_bytes],
        }
    }

    #[inline]
    pub(super) fn body_raw_range(&self) -> (usize, usize) {
        (
            self.mmap.as_slice().as_ptr() as usize + MTP_Q4_CACHE_HEADER_BYTES,
            self.num_experts * self.expert_stride_bytes,
        )
    }
}

pub(super) const HOT_MOE_CACHE_MAGIC: &[u8; 8] = b"TFHMOE01";
pub(super) const HOT_MOE_Q3_CACHE_MAGIC: &[u8; 8] = b"TFHMOE03";
pub(super) const HOT_MOE_CACHE_HEADER_BYTES: usize = 128;

pub(super) fn resolve_hot_moe_bits() -> usize {
    if let Ok(v) = std::env::var("TRIFORGE_HOT_MOE_BITS") {
        if v.trim() == "4" {
            return 4;
        }
        if v.trim() == "3" {
            return 3;
        }
    }
    4
}

pub(super) fn resolve_hot_moe_k(num_experts: usize, is_q3: bool) -> usize {
    if let Ok(v) = std::env::var("TRIFORGE_HOT_MOE_K") {
        if let Ok(k) = v.trim().parse::<usize>() {
            return k.min(num_experts);
        }
    }
    let default_k = if is_q3 { 160usize } else { 256usize };
    default_k.min(num_experts)
}

#[derive(Clone, Copy)]
pub(super) enum RoutedExpertPair<'a> {
    Nf4(Nf4QuantStateView<'a>, Nf4QuantStateView<'a>),
    CompactNf4(CompactQ4MatrixView<'a>, CompactQ4MatrixView<'a>),
    CompactNf3(CompactQ3MatrixView<'a>, CompactQ3MatrixView<'a>),
}

/// 主模型 40 层热专家 4-row-tiled NF4 (4-bit) / NF3_opt (3.25 bpw) 面板只读 mmap 银行（0 MiB 私有堆）。
pub(super) struct HotMoeNf4BankMmap {
    pub(super) mmap: Arc<ReadOnlyMmap>,
    pub(super) is_q3: bool,
    pub(super) num_layers: usize,
    pub(super) num_experts: usize,
    pub(super) hot_k: usize,
    pub(super) gu_rows: usize,
    pub(super) gu_cols: usize,
    pub(super) gu_panel_bytes: usize,
    pub(super) gu_scales_bytes: usize,
    pub(super) gu_expert_bytes: usize,
    pub(super) dn_rows: usize,
    pub(super) dn_cols: usize,
    pub(super) dn_panel_bytes: usize,
    pub(super) dn_scales_bytes: usize,
    pub(super) dn_expert_bytes: usize,
    pub(super) expert_stride_bytes: usize,
    pub(super) layer_stride_bytes: usize,
    pub(super) body_offset: usize,
    pub(super) hot_ids: Vec<Vec<u16>>,
    pub(super) slot_lookup: Vec<[u16; 256]>,
}

impl HotMoeNf4BankMmap {
    pub(super) fn default_cache_path_for(is_q3: bool) -> Option<PathBuf> {
        if let Some(v) = std::env::var_os("TRIFORGE_HOT_MOE_CACHE") {
            if !v.is_empty() {
                return Some(PathBuf::from(v));
            }
        }
        let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
        let fname = if is_q3 {
            "hot_moe_nf3_panels_v1.bin"
        } else {
            "hot_moe_nf4_panels_v1.bin"
        };
        Some(PathBuf::from(home).join(".qwen4_foundry").join("cache").join(fname))
    }

    pub(super) fn compute_weight_fingerprint(
        st: &MultiShardSafetensors,
        bw: &BoundModelWeights,
    ) -> Option<u64> {
        if bw.layers.is_empty() {
            return None;
        }
        fn mix(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        fn mix_sample(h: &mut u64, slice: &[u8]) {
            mix(h, &(slice.len() as u64).to_le_bytes());
            if slice.is_empty() {
                return;
            }
            let take = slice.len().min(64);
            mix(h, &slice[..take]);
            let mid = slice.len() / 2;
            let mid_start = mid.saturating_sub(take / 2);
            mix(h, &slice[mid_start..(mid_start + take).min(slice.len())]);
            let tail_start = slice.len().saturating_sub(take);
            mix(h, &slice[tail_start..]);
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        mix(&mut h, &(bw.layers.len() as u64).to_le_bytes());
        let first_idx = 0usize;
        let last_idx = bw.layers.len() - 1;
        for &li in &[first_idx, last_idx] {
            let layer = &bw.layers[li];
            let gu_rb = layer.routed_gate_up.as_ref()?.resolve_bank(st)?;
            let dn_rb = layer.routed_down.as_ref()?.resolve_bank(st)?;
            let (gp, _, ga, _, gn) = gu_rb.raw_bank_layout();
            let (dp, _, da, _, dn) = dn_rb.raw_bank_layout();
            let gv = gu_rb.slice_expert(0);
            let dv = dn_rb.slice_expert(0);
            mix(&mut h, &(gn as u64).to_le_bytes());
            mix(&mut h, &(dn as u64).to_le_bytes());
            mix(&mut h, &[u8::from(gp == 0)]);
            mix(&mut h, &[u8::from(dp == 0)]);
            mix(&mut h, &[u8::from(ga == 0)]);
            mix(&mut h, &[u8::from(da == 0)]);
            mix_sample(&mut h, gv.packed_weights);
            if let Some(qa) = gv.q_absmax_u8 {
                mix_sample(&mut h, qa);
            }
            mix_sample(&mut h, dv.packed_weights);
            if let Some(qa) = dv.q_absmax_u8 {
                mix_sample(&mut h, qa);
            }
            if li == last_idx && first_idx == last_idx {
                break;
            }
        }
        Some(h)
    }

    pub(super) fn extract_layer_shapes(
        st: &MultiShardSafetensors,
        bw: &BoundModelWeights,
        default_num_experts: usize,
    ) -> Option<(usize, usize, usize, usize, usize, usize)> {
        if bw.layers.is_empty() || default_num_experts == 0 || default_num_experts > 256 {
            return None;
        }
        let l0 = &bw.layers[0];
        let gu0 = l0.routed_gate_up.as_ref()?.resolve_bank(st)?;
        let dn0 = l0.routed_down.as_ref()?.resolve_bank(st)?;
        let gu_v = gu0.slice_expert(0);
        let dn_v = dn0.slice_expert(0);
        if gu_v.blocksize != 64
            || dn_v.blocksize != 64
            || gu_v.in_cols % 64 != 0
            || dn_v.in_cols % 64 != 0
        {
            return None;
        }
        let num_experts = gu0.bank.num_experts.min(dn0.bank.num_experts).min(default_num_experts);
        if num_experts == 0 {
            return None;
        }
        let gu_rows = gu_v.out_rows;
        let gu_cols = gu_v.in_cols;
        let dn_rows = dn_v.out_rows;
        let dn_cols = dn_v.in_cols;
        for layer in &bw.layers[1..] {
            let gu = layer.routed_gate_up.as_ref()?.resolve_bank(st)?;
            let dn = layer.routed_down.as_ref()?.resolve_bank(st)?;
            if gu.bank.num_experts < num_experts
                || dn.bank.num_experts < num_experts
                || gu.bank.expert_out_rows != gu_rows
                || gu.bank.expert_in_cols != gu_cols
                || dn.bank.expert_out_rows != dn_rows
                || dn.bank.expert_in_cols != dn_cols
            {
                return None;
            }
        }
        Some((bw.layers.len(), num_experts, gu_rows, gu_cols, dn_rows, dn_cols))
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_open_validated(
        path: &Path,
        num_layers: usize,
        num_experts: usize,
        hot_k: usize,
        gu_rows: usize,
        gu_cols: usize,
        dn_rows: usize,
        dn_cols: usize,
        fingerprint: u64,
    ) -> Option<Self> {
        Self::try_open_validated_fmt(
            path,
            false,
            num_layers,
            num_experts,
            hot_k,
            gu_rows,
            gu_cols,
            dn_rows,
            dn_cols,
            fingerprint,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_open_validated_fmt(
        path: &Path,
        is_q3: bool,
        num_layers: usize,
        num_experts: usize,
        hot_k: usize,
        gu_rows: usize,
        gu_cols: usize,
        dn_rows: usize,
        dn_cols: usize,
        fingerprint: u64,
    ) -> Option<Self> {
        if hot_k == 0
            || hot_k > num_experts
            || num_experts > 256
            || gu_cols % 64 != 0
            || dn_cols % 64 != 0
        {
            return None;
        }
        let (gu_panel_bytes, gu_scales_bytes, gu_expert_bytes) = if is_q3 {
            CompactQ3MatrixView::layout_for(gu_rows, gu_cols)
        } else {
            CompactQ4Matrix::layout_for(gu_rows, gu_cols)
        };
        let (dn_panel_bytes, dn_scales_bytes, dn_expert_bytes) = if is_q3 {
            CompactQ3MatrixView::layout_for(dn_rows, dn_cols)
        } else {
            CompactQ4Matrix::layout_for(dn_rows, dn_cols)
        };
        let expert_stride_bytes = gu_expert_bytes.checked_add(dn_expert_bytes)?;
        let layer_stride_bytes = hot_k.checked_mul(expert_stride_bytes)?;
        let ids_bytes = num_layers.checked_mul(hot_k)?.checked_mul(2)?;
        let body_offset = (HOT_MOE_CACHE_HEADER_BYTES.checked_add(ids_bytes)? + 4095) & !4095;
        let expected_len =
            body_offset.checked_add(num_layers.checked_mul(layer_stride_bytes)?)?;

        let mmap = ReadOnlyMmap::open(path).ok()?;
        let data = mmap.as_slice();
        if data.len() != expected_len || data.len() < body_offset {
            return None;
        }
        let expected_magic = if is_q3 {
            HOT_MOE_Q3_CACHE_MAGIC
        } else {
            HOT_MOE_CACHE_MAGIC
        };
        if &data[0..8] != expected_magic {
            return None;
        }
        let read_u64 = |off: usize| -> Option<u64> {
            Some(u64::from_le_bytes(data[off..off + 8].try_into().ok()?))
        };
        if read_u64(8)? as usize != num_layers
            || read_u64(16)? as usize != num_experts
            || read_u64(24)? as usize != hot_k
            || read_u64(32)? as usize != gu_rows
            || read_u64(40)? as usize != gu_cols
            || read_u64(48)? as usize != dn_rows
            || read_u64(56)? as usize != dn_cols
            || read_u64(64)? as usize != gu_panel_bytes
            || read_u64(72)? as usize != gu_scales_bytes
            || read_u64(80)? as usize != gu_expert_bytes
            || read_u64(88)? as usize != dn_panel_bytes
            || read_u64(96)? as usize != dn_scales_bytes
            || read_u64(104)? as usize != dn_expert_bytes
            || read_u64(112)? as usize != body_offset
            || read_u64(120)? != fingerprint
        {
            return None;
        }

        let mut hot_ids = Vec::with_capacity(num_layers);
        let mut slot_lookup = Vec::with_capacity(num_layers);
        let mut off = HOT_MOE_CACHE_HEADER_BYTES;
        for _ in 0..num_layers {
            let mut ids = Vec::with_capacity(hot_k);
            let mut lut = [u16::MAX; 256];
            for s in 0..hot_k {
                let eid = u16::from_le_bytes([data[off], data[off + 1]]) as usize;
                off += 2;
                if eid >= num_experts || lut[eid] != u16::MAX {
                    return None;
                }
                lut[eid] = s as u16;
                ids.push(eid as u16);
            }
            hot_ids.push(ids);
            slot_lookup.push(lut);
        }

        Some(Self {
            mmap: Arc::new(mmap),
            is_q3,
            num_layers,
            num_experts,
            hot_k,
            gu_rows,
            gu_cols,
            gu_panel_bytes,
            gu_scales_bytes,
            gu_expert_bytes,
            dn_rows,
            dn_cols,
            dn_panel_bytes,
            dn_scales_bytes,
            dn_expert_bytes,
            expert_stride_bytes,
            layer_stride_bytes,
            body_offset,
            hot_ids,
            slot_lookup,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_and_open(
        path: &Path,
        is_q3: bool,
        st: &MultiShardSafetensors,
        bw: &BoundModelWeights,
        default_num_experts: usize,
        hot_counts: &[[u32; 256]],
        hot_k: usize,
        pool: &Zen5SpinPool,
    ) -> Result<Self, String> {
        use std::io::Write;

        let (num_layers, num_experts, gu_rows, gu_cols, dn_rows, dn_cols) =
            Self::extract_layer_shapes(st, bw, default_num_experts)
                .ok_or_else(|| "HotMoE shape validation failed".to_string())?;
        if hot_counts.len() < num_layers {
            return Err("HotMoE hot_counts shorter than layer count".to_string());
        }
        let hot_k = hot_k.min(num_experts);
        if hot_k == 0 {
            return Err("HotMoE hot_k must be > 0".to_string());
        }
        let fingerprint = Self::compute_weight_fingerprint(st, bw)
            .ok_or_else(|| "HotMoE weight fingerprint failed".to_string())?;

        let (gu_panel_bytes, gu_scales_bytes, gu_expert_bytes) = if is_q3 {
            CompactQ3MatrixView::layout_for(gu_rows, gu_cols)
        } else {
            CompactQ4Matrix::layout_for(gu_rows, gu_cols)
        };
        let (dn_panel_bytes, dn_scales_bytes, dn_expert_bytes) = if is_q3 {
            CompactQ3MatrixView::layout_for(dn_rows, dn_cols)
        } else {
            CompactQ4Matrix::layout_for(dn_rows, dn_cols)
        };
        let expert_stride_bytes = gu_expert_bytes
            .checked_add(dn_expert_bytes)
            .ok_or_else(|| "HotMoE stride overflow".to_string())?;
        let layer_stride_bytes = hot_k
            .checked_mul(expert_stride_bytes)
            .ok_or_else(|| "HotMoE layer stride overflow".to_string())?;
        let ids_bytes = num_layers
            .checked_mul(hot_k)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "HotMoE ids size overflow".to_string())?;
        let body_offset = (HOT_MOE_CACHE_HEADER_BYTES + ids_bytes + 4095) & !4095;

        let mut hot_ids: Vec<Vec<u16>> = Vec::with_capacity(num_layers);
        for l_idx in 0..num_layers {
            let mut order: Vec<usize> = (0..num_experts).collect();
            let lc = &hot_counts[l_idx];
            order.sort_unstable_by(|&a, &b| lc[b].cmp(&lc[a]).then_with(|| a.cmp(&b)));
            hot_ids.push(order.into_iter().take(hot_k).map(|e| e as u16).collect());
        }

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create HotMoE cache dir failed: {e}"))?;
            }
        }
        let tmp_path = crate::arena::unique_temp_path(path);
        let mut tmp_guard = TempFileCleanup(Some(tmp_path.clone()));
        let file = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("create HotMoE cache tmp failed: {e}"))?;
        let mut writer = std::io::BufWriter::with_capacity(4 * 1024 * 1024, file);

        let magic = if is_q3 {
            HOT_MOE_Q3_CACHE_MAGIC
        } else {
            HOT_MOE_CACHE_MAGIC
        };
        let mut hdr = [0u8; HOT_MOE_CACHE_HEADER_BYTES];
        hdr[0..8].copy_from_slice(magic);
        hdr[8..16].copy_from_slice(&(num_layers as u64).to_le_bytes());
        hdr[16..24].copy_from_slice(&(num_experts as u64).to_le_bytes());
        hdr[24..32].copy_from_slice(&(hot_k as u64).to_le_bytes());
        hdr[32..40].copy_from_slice(&(gu_rows as u64).to_le_bytes());
        hdr[40..48].copy_from_slice(&(gu_cols as u64).to_le_bytes());
        hdr[48..56].copy_from_slice(&(dn_rows as u64).to_le_bytes());
        hdr[56..64].copy_from_slice(&(dn_cols as u64).to_le_bytes());
        hdr[64..72].copy_from_slice(&(gu_panel_bytes as u64).to_le_bytes());
        hdr[72..80].copy_from_slice(&(gu_scales_bytes as u64).to_le_bytes());
        hdr[80..88].copy_from_slice(&(gu_expert_bytes as u64).to_le_bytes());
        hdr[88..96].copy_from_slice(&(dn_panel_bytes as u64).to_le_bytes());
        hdr[96..104].copy_from_slice(&(dn_scales_bytes as u64).to_le_bytes());
        hdr[104..112].copy_from_slice(&(dn_expert_bytes as u64).to_le_bytes());
        hdr[112..120].copy_from_slice(&(body_offset as u64).to_le_bytes());
        hdr[120..128].copy_from_slice(&fingerprint.to_le_bytes());
        writer
            .write_all(&hdr)
            .map_err(|e| format!("write HotMoE header failed: {e}"))?;
        for ids in &hot_ids {
            for &eid in ids {
                writer
                    .write_all(&eid.to_le_bytes())
                    .map_err(|e| format!("write HotMoE id failed: {e}"))?;
            }
        }
        let pad_len = body_offset - (HOT_MOE_CACHE_HEADER_BYTES + ids_bytes);
        if pad_len > 0 {
            let zeros = vec![0u8; pad_len];
            writer
                .write_all(&zeros)
                .map_err(|e| format!("write HotMoE padding failed: {e}"))?;
        }

        let mut layer_buf = vec![0u8; layer_stride_bytes];
        for l_idx in 0..num_layers {
            let layer = &bw.layers[l_idx];
            let gu_rb = layer
                .routed_gate_up
                .as_ref()
                .and_then(|b| b.resolve_bank(st))
                .ok_or_else(|| format!("HotMoE missing gate_up bank at layer {l_idx}"))?;
            let dn_rb = layer
                .routed_down
                .as_ref()
                .and_then(|b| b.resolve_bank(st))
                .ok_or_else(|| format!("HotMoE missing down bank at layer {l_idx}"))?;
            let ids_ref = &hot_ids[l_idx];
            let buf_addr = layer_buf.as_mut_ptr() as usize;
            pool.parallel_for(hot_k, |s_start, s_end| {
                for s in s_start..s_end {
                    let eid = ids_ref[s] as usize;
                    let gu_v = gu_rb.slice_expert(eid);
                    let dn_v = dn_rb.slice_expert(eid);
                    let slot_base = s * expert_stride_bytes;
                    let gu_dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (buf_addr + slot_base) as *mut u8,
                            gu_expert_bytes,
                        )
                    };
                    let dn_dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (buf_addr + slot_base + gu_expert_bytes) as *mut u8,
                            dn_expert_bytes,
                        )
                    };
                    if is_q3 {
                        pack_nf4_view_into_q3_panels(&gu_v, gu_dst);
                        pack_nf4_view_into_q3_panels(&dn_v, dn_dst);
                    } else {
                        pack_nf4_view_into_panels(&gu_v, gu_dst);
                        pack_nf4_view_into_panels(&dn_v, dn_dst);
                    }
                }
            });
            writer
                .write_all(&layer_buf)
                .map_err(|e| format!("write HotMoE layer {l_idx} failed: {e}"))?;
        }
        drop(layer_buf);
        writer
            .flush()
            .map_err(|e| format!("flush HotMoE cache failed: {e}"))?;
        drop(writer);

        if std::fs::rename(&tmp_path, path).is_err() {
            let _ = std::fs::remove_file(path);
            if std::fs::rename(&tmp_path, path).is_err() {
                std::fs::copy(&tmp_path, path)
                    .map_err(|e| format!("copy HotMoE cache into place failed: {e}"))?;
                let _ = std::fs::remove_file(&tmp_path);
            }
        }
        tmp_guard.0 = None;
        let _ = trim_process_working_set();

        Self::try_open_validated_fmt(
            path,
            is_q3,
            num_layers,
            num_experts,
            hot_k,
            gu_rows,
            gu_cols,
            dn_rows,
            dn_cols,
            fingerprint,
        )
        .ok_or_else(|| "failed to reopen newly built HotMoE panel cache".to_string())
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn expert_views(
        &self,
        layer_idx: usize,
        exp_id: usize,
    ) -> Option<(CompactQ4MatrixView<'_>, CompactQ4MatrixView<'_>)> {
        if self.is_q3 {
            return None;
        }
        match self.routed_pair(layer_idx, exp_id)? {
            RoutedExpertPair::CompactNf4(g, d) => Some((g, d)),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn routed_pair(&self, layer_idx: usize, exp_id: usize) -> Option<RoutedExpertPair<'_>> {
        if layer_idx >= self.num_layers || exp_id >= self.num_experts {
            return None;
        }
        let slot = self.slot_lookup[layer_idx][exp_id];
        if slot == u16::MAX {
            return None;
        }
        let base = self.body_offset
            + layer_idx * self.layer_stride_bytes
            + (slot as usize) * self.expert_stride_bytes;
        let dn_base = base + self.gu_expert_bytes;
        let data = self.mmap.as_slice();
        if self.is_q3 {
            let gu_v = CompactQ3MatrixView {
                rows: self.gu_rows,
                cols: self.gu_cols,
                panel_bytes: self.gu_panel_bytes,
                scales_bytes: self.gu_scales_bytes,
                panel_data: &data[base..base + self.gu_expert_bytes],
            };
            let dn_v = CompactQ3MatrixView {
                rows: self.dn_rows,
                cols: self.dn_cols,
                panel_bytes: self.dn_panel_bytes,
                scales_bytes: self.dn_scales_bytes,
                panel_data: &data[dn_base..dn_base + self.dn_expert_bytes],
            };
            Some(RoutedExpertPair::CompactNf3(gu_v, dn_v))
        } else {
            let gu_v = CompactQ4MatrixView {
                rows: self.gu_rows,
                cols: self.gu_cols,
                panel_bytes: self.gu_panel_bytes,
                scales_bytes: self.gu_scales_bytes,
                panel_data: &data[base..base + self.gu_expert_bytes],
            };
            let dn_v = CompactQ4MatrixView {
                rows: self.dn_rows,
                cols: self.dn_cols,
                panel_bytes: self.dn_panel_bytes,
                scales_bytes: self.dn_scales_bytes,
                panel_data: &data[dn_base..dn_base + self.dn_expert_bytes],
            };
            Some(RoutedExpertPair::CompactNf4(gu_v, dn_v))
        }
    }

    #[inline]
    pub(super) fn body_raw_range(&self) -> (usize, usize) {
        (
            self.mmap.as_slice().as_ptr() as usize + self.body_offset,
            self.num_layers * self.layer_stride_bytes,
        )
    }

    pub(super) fn prefetch_all(&self) {
        let (base, total_bytes) = self.body_raw_range();
        if total_bytes == 0 {
            return;
        }
        const CHUNK: usize = 64 * 1024 * 1024;
        let mut ranges: [(*const u8, usize); 16] = [(std::ptr::null(), 0); 16];
        let mut n = 0usize;
        let mut off = 0usize;
        while off < total_bytes {
            let len = (total_bytes - off).min(CHUNK);
            ranges[n] = ((base + off) as *const u8, len);
            n += 1;
            off += len;
            if n == ranges.len() {
                prefetch_memory_ranges(&ranges[..n]);
                n = 0;
            }
        }
        if n > 0 {
            prefetch_memory_ranges(&ranges[..n]);
        }
    }
}

#[inline]
pub(super) fn align_up_usize(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

pub(super) fn resolve_hot_moe_gguf_k(num_experts: usize) -> usize {
    if let Ok(v) = std::env::var("TRIFORGE_HOT_MOE_GGUF_K") {
        if let Ok(k) = v.trim().parse::<usize>() {
            return k.min(num_experts).min(256);
        }
    }
    48usize.min(num_experts).min(256)
}

#[derive(Clone, Copy)]
pub(super) struct GgufHotLayerMeta {
    gate_stride: usize,
    up_stride: usize,
    down_stride: usize,
    slot_stride: usize,
    layer_body_offset: usize,
}

/// Lossless contiguous cache for hot GGUF MoE experts (`[gate || up || down || pad64]`).
/// Eliminates scattered page faults across 3 separate 3D expert tensors during decode & prefill.
pub(super) struct HotMoeGgufBankMmap {
    pub(super) mmap: Arc<ReadOnlyMmap>,
    pub(super) num_layers: usize,
    pub(super) layer_meta: Vec<GgufHotLayerMeta>,
    pub(super) hot_ids: Vec<Vec<u16>>,
    pub(super) slot_lookup: Vec<[u16; 256]>,
}

impl HotMoeGgufBankMmap {
    pub(super) const MAGIC: &'static [u8; 8] = b"TFHMG001";
    pub(super) const VERSION: u32 = 1;

    pub(super) fn default_cache_path() -> Option<PathBuf> {
        if let Ok(v) = std::env::var("TRIFORGE_HOT_MOE_GGUF_CACHE") {
            let trimmed = v.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("0")
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("false")
            {
                return None;
            }
            return Some(PathBuf::from(trimmed));
        }
        let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
        Some(
            PathBuf::from(home)
                .join(".qwen4_foundry")
                .join("cache")
                .join("hot_moe_gguf_v1.bin"),
        )
    }

    pub(super) fn fnv1a_mix(h: &mut u64, bytes: &[u8]) {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    pub(super) fn fnv1a_sample(h: &mut u64, slice: &[u8]) {
        Self::fnv1a_mix(h, &(slice.len() as u64).to_le_bytes());
        if slice.is_empty() {
            return;
        }
        let take = slice.len().min(64);
        Self::fnv1a_mix(h, &slice[..take]);
        let mid = slice.len() / 2;
        let ms = mid.saturating_sub(take / 2);
        Self::fnv1a_mix(h, &slice[ms..(ms + take).min(slice.len())]);
        let ts = slice.len().saturating_sub(take);
        Self::fnv1a_mix(h, &slice[ts..]);
    }

    pub(super) fn compute_weight_fingerprint(bw: &BoundModelWeights) -> Option<u64> {
        if bw.layers.is_empty() {
            return None;
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        Self::fnv1a_mix(&mut h, &(bw.layers.len() as u64).to_le_bytes());
        let first_idx = 0usize;
        let last_idx = bw.layers.len() - 1;
        for &li in &[first_idx, last_idx] {
            let gb = bw.layers[li].routed_gguf.as_ref()?;
            Self::fnv1a_mix(&mut h, &(gb.num_experts as u64).to_le_bytes());
            for t in [&gb.gate, &gb.up, &gb.down] {
                Self::fnv1a_mix(&mut h, t.ggml_type.as_str().as_bytes());
                Self::fnv1a_mix(&mut h, &(t.rows as u64).to_le_bytes());
                Self::fnv1a_mix(&mut h, &(t.cols as u64).to_le_bytes());
                Self::fnv1a_mix(&mut h, &(t.expert_stride as u64).to_le_bytes());
            }
            let (g0, u0, d0) = gb.slice_expert(0);
            Self::fnv1a_sample(&mut h, g0);
            Self::fnv1a_sample(&mut h, u0);
            Self::fnv1a_sample(&mut h, d0);
            if li == last_idx && first_idx == last_idx {
                break;
            }
        }
        Some(h)
    }

    pub(super) fn compute_hot_ids_fingerprint(hot_ids: &[Vec<u16>]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        Self::fnv1a_mix(&mut h, &(hot_ids.len() as u64).to_le_bytes());
        for layer in hot_ids {
            Self::fnv1a_mix(&mut h, &(layer.len() as u64).to_le_bytes());
            for &id in layer {
                Self::fnv1a_mix(&mut h, &id.to_le_bytes());
            }
        }
        h
    }

    pub(super) fn select_hot_ids(
        bw: &BoundModelWeights,
        hot_k: usize,
        hot_counts: Option<&[[u32; 256]]>,
    ) -> Vec<Vec<u16>> {
        let mut out = Vec::with_capacity(bw.layers.len());
        for (l_idx, layer) in bw.layers.iter().enumerate() {
            let n_exp = layer
                .routed_gguf
                .as_ref()
                .map(|g| g.num_experts.min(256))
                .unwrap_or(0);
            let k = hot_k.min(n_exp);
            if k >= n_exp {
                // Full-coverage banks keep canonical ordering so `hot_ids_fp` stays stable across restarts.
                out.push((0..n_exp).map(|eid| eid as u16).collect());
                continue;
            }
            let mut order: Vec<(u32, usize)> = (0..n_exp)
                .map(|eid| {
                    let cnt = hot_counts
                        .and_then(|c| c.get(l_idx))
                        .and_then(|r| r.get(eid))
                        .copied()
                        .unwrap_or(0);
                    (cnt, eid)
                })
                .collect();
            order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            out.push(order.into_iter().take(k).map(|(_, eid)| eid as u16).collect());
        }
        out
    }

    pub(super) fn build_to_path(
        path: &Path,
        bw: &BoundModelWeights,
        hot_ids: &[Vec<u16>],
        weight_fp: u64,
        hot_ids_fp: u64,
    ) -> Result<(), String> {
        use std::io::{BufWriter, Write};

        let num_layers = bw.layers.len();
        if num_layers == 0 || hot_ids.len() != num_layers {
            return Err("HotMoeGgufBankMmap: layer count mismatch".into());
        }
        let hot_k = hot_ids.iter().map(|v| v.len()).max().unwrap_or(0);
        let num_experts = bw
            .layers
            .iter()
            .filter_map(|l| l.routed_gguf.as_ref().map(|g| g.num_experts))
            .min()
            .unwrap_or(0);
        if hot_k == 0 || num_experts == 0 {
            return Err("HotMoeGgufBankMmap: empty GGUF experts".into());
        }

        let header_size = 8 + 4 * 4 + 3 * 8; // 48 bytes
        let table_entry_size = 5 * 8 + hot_k * 2;
        let body_offset = align_up_usize(header_size + num_layers * table_entry_size, 4096);

        let mut metas = Vec::with_capacity(num_layers);
        let mut cursor = body_offset;
        for (l_idx, layer) in bw.layers.iter().enumerate() {
            let gb = layer
                .routed_gguf
                .as_ref()
                .ok_or_else(|| format!("layer {l_idx} missing routed_gguf"))?;
            let gs = gb.gate.expert_stride;
            let us = gb.up.expert_stride;
            let ds = gb.down.expert_stride;
            let slot_stride = align_up_usize(gs + us + ds, 64);
            let k_len = hot_ids[l_idx].len();
            metas.push(GgufHotLayerMeta {
                gate_stride: gs,
                up_stride: us,
                down_stride: ds,
                slot_stride,
                layer_body_offset: cursor,
            });
            cursor = cursor.saturating_add(k_len.saturating_mul(slot_stride));
        }

        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp_path = crate::arena::unique_temp_path(path);
        let mut tmp_guard = TempFileCleanup(Some(tmp_path.clone()));
        let file = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);

        // Header
        w.write_all(Self::MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&Self::VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(num_layers as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(num_experts as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(hot_k as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&weight_fp.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&hot_ids_fp.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(body_offset as u64).to_le_bytes()).map_err(|e| e.to_string())?;

        // Layer table
        for l_idx in 0..num_layers {
            let m = &metas[l_idx];
            w.write_all(&(m.gate_stride as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&(m.up_stride as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&(m.down_stride as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&(m.slot_stride as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&(m.layer_body_offset as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            let ids = &hot_ids[l_idx];
            for s in 0..hot_k {
                let id = ids.get(s).copied().unwrap_or(u16::MAX);
                w.write_all(&id.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }

        // Pad to 4 KiB body_offset
        let written = header_size + num_layers * table_entry_size;
        if body_offset > written {
            let pad = vec![0u8; body_offset - written];
            w.write_all(&pad).map_err(|e| e.to_string())?;
        }

        // Verbatim hot expert payloads
        let zeros = [0u8; 64];
        for (l_idx, layer) in bw.layers.iter().enumerate() {
            let gb = layer.routed_gguf.as_ref().unwrap();
            let m = &metas[l_idx];
            let pad_len = m.slot_stride - (m.gate_stride + m.up_stride + m.down_stride);
            for &eid_u16 in &hot_ids[l_idx] {
                let eid = eid_u16 as usize;
                let (g, u, d) = gb.slice_expert(eid);
                w.write_all(g).map_err(|e| e.to_string())?;
                w.write_all(u).map_err(|e| e.to_string())?;
                w.write_all(d).map_err(|e| e.to_string())?;
                if pad_len > 0 {
                    w.write_all(&zeros[..pad_len]).map_err(|e| e.to_string())?;
                }
            }
        }
        w.flush().map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            e.to_string()
        })?;
        drop(w);

        if std::fs::rename(&tmp_path, path).is_err() {
            let _ = std::fs::remove_file(path);
            std::fs::rename(&tmp_path, path).map_err(|e| {
                format!("rename {} -> {}: {e}", tmp_path.display(), path.display())
            })?;
        }
        tmp_guard.0 = None;
        Ok(())
    }

    pub(super) fn try_open_validated(
        path: &Path,
        bw: &BoundModelWeights,
        hot_k: usize,
        weight_fp: u64,
        hot_ids_fp: u64,
    ) -> Option<Self> {
        let mmap = ReadOnlyMmap::open(path).ok()?;
        let data = mmap.as_slice();
        let header_size = 48usize;
        if data.len() < header_size {
            return None;
        }
        if &data[0..8] != Self::MAGIC {
            return None;
        }
        let read_u32 = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
        let read_u64 = |o: usize| {
            u64::from_le_bytes([
                data[o], data[o + 1], data[o + 2], data[o + 3],
                data[o + 4], data[o + 5], data[o + 6], data[o + 7],
            ])
        };
        let version = read_u32(8);
        let num_layers = read_u32(12) as usize;
        let _num_experts = read_u32(16) as usize;
        let file_hot_k = read_u32(20) as usize;
        let file_wfp = read_u64(24);
        let file_hfp = read_u64(32);
        let body_offset = read_u64(40) as usize;

        if version != Self::VERSION
            || num_layers != bw.layers.len()
            || file_hot_k != hot_k
            || file_wfp != weight_fp
            || file_hfp != hot_ids_fp
        {
            return None;
        }
        let table_entry_size = file_hot_k
            .checked_mul(2)
            .and_then(|n| n.checked_add(5 * 8))?;
        let table_end = num_layers
            .checked_mul(table_entry_size)
            .and_then(|n| header_size.checked_add(n))?;
        if data.len() < table_end || body_offset < table_end || body_offset > data.len() {
            return None;
        }

        let mut layer_meta = Vec::with_capacity(num_layers);
        let mut hot_ids = Vec::with_capacity(num_layers);
        let mut slot_lookup = Vec::with_capacity(num_layers);
        let mut off = header_size;
        for l_idx in 0..num_layers {
            let gb = bw.layers[l_idx].routed_gguf.as_ref()?;
            let gs = read_u64(off) as usize;
            let us = read_u64(off + 8) as usize;
            let ds = read_u64(off + 16) as usize;
            let slot_stride = read_u64(off + 24) as usize;
            let layer_body_offset = read_u64(off + 32) as usize;
            off += 40;
            let min_stride = gs.checked_add(us).and_then(|n| n.checked_add(ds))?;
            if gs != gb.gate.expert_stride
                || us != gb.up.expert_stride
                || ds != gb.down.expert_stride
                || slot_stride < min_stride
                || layer_body_offset < body_offset
            {
                return None;
            }
            let mut ids = Vec::with_capacity(file_hot_k);
            let mut lut = [u16::MAX; 256];
            let mut seen_sentinel = false;
            for s in 0..file_hot_k {
                let id = u16::from_le_bytes([data[off], data[off + 1]]);
                off += 2;
                if id == u16::MAX {
                    seen_sentinel = true;
                } else {
                    if seen_sentinel
                        || (id as usize) >= gb.num_experts
                        || (id as usize) >= 256
                        || lut[id as usize] != u16::MAX
                    {
                        return None;
                    }
                    lut[id as usize] = s as u16;
                    ids.push(id);
                }
            }
            let end = layer_body_offset.checked_add(ids.len().checked_mul(slot_stride)?)?;
            if end > data.len() {
                return None;
            }
            layer_meta.push(GgufHotLayerMeta {
                gate_stride: gs,
                up_stride: us,
                down_stride: ds,
                slot_stride,
                layer_body_offset,
            });
            hot_ids.push(ids);
            slot_lookup.push(lut);
        }

        Some(Self {
            mmap: Arc::new(mmap),
            num_layers,
            layer_meta,
            hot_ids,
            slot_lookup,
        })
    }

    pub(super) fn try_open_or_build_hot_moe_gguf_mmap(
        bw: &BoundModelWeights,
        default_num_experts: usize,
    ) -> Option<Self> {
        if bw.layers.len() <= 4 || default_num_experts <= 16 {
            return None;
        }
        if !bw.layers.iter().all(|l| l.routed_gguf.is_some()) {
            return None;
        }
        let hot_k = resolve_hot_moe_gguf_k(default_num_experts);
        if hot_k == 0 {
            return None;
        }
        let path = Self::default_cache_path()?;
        let weight_fp = Self::compute_weight_fingerprint(bw)?;
        let hot_counts = ExpertWorkingSetTracker::default_hot_cache_path()
            .and_then(|p| ExpertWorkingSetTracker::load_hot_counts(&p, bw.layers.len()));
        let hot_ids = Self::select_hot_ids(bw, hot_k, hot_counts.as_deref());
        let hot_ids_fp = Self::compute_hot_ids_fingerprint(&hot_ids);

        // If a valid cache already exists on disk, allow mmap reuse with >= 1.5 GiB OS headroom
        // before applying the stricter build-from-scratch memory guard.
        let force_raw = std::env::var("TRIFORGE_HOT_MOE_GGUF_FORCE").ok().as_deref() == Some("1");
        if path.exists() {
            let avail_ok = force_raw
                || query_memory_telemetry()
                    .map(|m| m.available_gib() >= 1.5)
                    .unwrap_or(true);
            if avail_ok {
                if let Some(existing) =
                    Self::try_open_validated(&path, bw, hot_k, weight_fp, hot_ids_fp)
                {
                    return Some(existing);
                }
            }
        }

        // Memory guard: avoid double-mmap thrashing on 28-32 GB UMA hosts when free headroom < 4.5 GiB.
        if !force_raw {
            let est_bytes: u64 = bw
                .layers
                .iter()
                .filter_map(|l| l.routed_gguf.as_ref())
                .map(|g| {
                    let s = (g.gate.expert_stride + g.up.expert_stride + g.down.expert_stride) as u64;
                    s.saturating_mul(hot_k as u64)
                })
                .sum();
            let guard_free = (4.5f64 * 1024.0 * 1024.0 * 1024.0) as u64;
            if let Ok(mem) = query_memory_telemetry() {
                if mem.available_ram_bytes < est_bytes.saturating_add(guard_free) {
                    eprintln!(
                        "[hot-moe-gguf] skip raw mmap ({:.2} GiB) to preserve >= 4.5 GiB headroom (avail {:.2} GiB)",
                        est_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        mem.available_gib()
                    );
                    return None;
                }
            }
        }

        if let Some(existing) = Self::try_open_validated(&path, bw, hot_k, weight_fp, hot_ids_fp) {
            return Some(existing);
        }
        Self::build_to_path(&path, bw, &hot_ids, weight_fp, hot_ids_fp).ok()?;
        Self::try_open_validated(&path, bw, hot_k, weight_fp, hot_ids_fp)
    }

    #[inline]
    pub(super) fn slice_expert(&self, layer_idx: usize, exp_id: usize) -> Option<(&[u8], &[u8], &[u8])> {
        if layer_idx >= self.num_layers || exp_id >= 256 {
            return None;
        }
        let slot = self.slot_lookup[layer_idx][exp_id];
        if slot == u16::MAX {
            return None;
        }
        let m = &self.layer_meta[layer_idx];
        let base = m
            .layer_body_offset
            .checked_add((slot as usize).checked_mul(m.slot_stride)?)?;
        let data = self.mmap.as_slice();
        if base.checked_add(m.slot_stride)? > data.len() {
            return None;
        }
        let g = &data[base..base + m.gate_stride];
        let u = &data[base + m.gate_stride..base + m.gate_stride + m.up_stride];
        let d_off = base + m.gate_stride + m.up_stride;
        let d = &data[d_off..d_off + m.down_stride];
        Some((g, u, d))
    }

    #[inline]
    pub(super) fn slot_raw_range(&self, layer_idx: usize, exp_id: usize) -> Option<(*const u8, usize)> {
        if layer_idx >= self.num_layers || exp_id >= 256 {
            return None;
        }
        let slot = self.slot_lookup[layer_idx][exp_id];
        if slot == u16::MAX {
            return None;
        }
        let m = &self.layer_meta[layer_idx];
        let base = m
            .layer_body_offset
            .checked_add((slot as usize).checked_mul(m.slot_stride)?)?;
        let data = self.mmap.as_slice();
        if base.checked_add(m.slot_stride)? > data.len() {
            return None;
        }
        let ptr = unsafe { data.as_ptr().add(base) };
        Some((ptr, m.slot_stride))
    }

    #[inline]
    pub(super) fn layer_body_raw_ptr(&self, layer_idx: usize) -> Option<(*const u8, usize)> {
        let m = self.layer_meta.get(layer_idx)?;
        let ptr = unsafe { self.mmap.as_slice().as_ptr().add(m.layer_body_offset) };
        Some((ptr, m.slot_stride))
    }

    pub(super) fn prefetch_top_slots(&self, max_slots: usize) {
        if max_slots == 0 || self.num_layers == 0 {
            return;
        }
        let mut ranges: Vec<(*const u8, usize)> = Vec::with_capacity(self.num_layers);
        for l_idx in 0..self.num_layers {
            let n = self.hot_ids[l_idx].len().min(max_slots);
            if n == 0 {
                continue;
            }
            if let Some((ptr, slot_stride)) = self.layer_body_raw_ptr(l_idx) {
                ranges.push((ptr, n.saturating_mul(slot_stride)));
            }
        }
        if !ranges.is_empty() {
            let _ = prefetch_memory_ranges(&ranges);
        }
    }
}

