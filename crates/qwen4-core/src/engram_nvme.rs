//! 第 2 层 20.5 GB FP8 N-gram 嵌入表 (`engram` / PLE) 的 **Layer-0 -> Layer-2 异步超前 NVMe IOCP 直读引擎**。
//!
//! 物理延迟隐藏机制：
//! Qwen4-35B-A3B 仅在第 2 层 (`ple_layer_ids = [2]`) 为当前 Token 检索 16 条 N-gram 向量
//! （8 个 bigram 头 + 8 个 trigram 头，每行 128 个 `F8_E4M3` 字节 = 总计仅 **2,048 字节**）。
//! 1. **热行无锁驻留缓存 (`HotRowClockCache`, 默认 256 MB = 200 万条高频二/三元组)**：命中延迟 `< 150 ns`。
//! 2. **零文件缓存污染 (`DirectNvmeIocpReader`)**：未命中行在 **Layer 0 词嵌入刚拿到的瞬间** 立即向 NVMe 投递
//!    4 KiB 扇区对齐的 IOCP 散列读；在 CPU/GPU 计算 Layer 0 与 Layer 1（耗时 ~1.2 ms）期间，
//!    PCIe 4.0 NVMe（~30 µs）早已在后台完成 DMA，到达 Layer 2 时实现 **零 I/O 停顿（Zero-Stall Lookahead）**。

use std::path::Path;

use qwen4_hal_win32::{Aligned4KBuffer, DirectNvmeIocpReader, IocpScatterWorkspace};
use qwen4_kernels_zen5::{
    bf16_to_f32, dequant_row_f16_to_f32, dequant_row_iq4_nl_to_f32, dequant_row_q5_1_to_f32,
    dequant_row_q8_0_to_f32, f32_to_bf16, fp8_e4m3_to_f32, Zen5SpinPool, GGML_IQ4_NL_BYTES,
    GGML_Q5_1_BYTES, GGML_Q8_0_BYTES,
};

use crate::gguf::{categorize_gguf_tensor, GgmlType, MultiShardGguf};
use crate::safetensors::{MultiShardSafetensors, TensorDtype};
use crate::tokenizer::QWEN4_EOS_TOKEN_ID;

const PLE_ROW_DIM: usize = 128;
pub const ENGRAM_MAX_BATCH: usize = 128;
const SECTOR_DEDUP_CAP: usize = 16384; // power-of-2; holds up to 2x ENGRAM_MAX_BATCH(128) * 16 * 2 sectors at <=25% load
const ENGRAM_CACHE_WAYS: usize = 4;
const ENGRAM_IOCP_WAVE_MAX: usize = 256;

#[inline]
fn floor_pow2(n: usize) -> usize {
    if n <= 1 {
        1
    } else {
        1usize << (usize::BITS - 1 - n.leading_zeros())
    }
}

#[inline]
fn compute_engram_num_sets(hot_cache_megabytes: usize) -> usize {
    let bytes_per_slot = std::mem::size_of::<CacheSlot>();
    let target_slots = ((hot_cache_megabytes.max(16)) * 1024 * 1024) / bytes_per_slot;
    floor_pow2((target_slots / ENGRAM_CACHE_WAYS).max(32)).max(32)
}

#[derive(Clone, Copy)]
enum EngramRowFormat {
    Fp8E4M3,
    Bf16,
    GgufIq4Nl,
    GgufQ5_1,
    GgufQ8_0,
    GgufF16,
    GgufF32,
}

#[derive(Clone, Copy)]
struct EngramShardDescriptor {
    nvme_file_idx: usize,
    base_byte_offset: u64,
    start_global_row: usize,
    num_rows: usize,
    format: EngramRowFormat,
    row_bytes: usize,
}

#[derive(Clone)]
struct CacheSlot {
    key: u64, // (head_id << 48) | row_idx, u64::MAX = empty
    values_bf16: [u16; PLE_ROW_DIM],
}

/// 单条未命中缓存的 PLE 扇区映射记录
struct PendingPleMiss {
    token_idx: usize,
    head: usize,
    cache_key: u64,
    slot_idx: usize,
    shard_id: usize,
    in_sector_off: usize,
    req_slot: usize,
    /// 跨 4 KiB 扇区边界时保存高半扇区的去重槽位；单扇区内为 `usize::MAX`
    req_slot_hi: usize,
}

/// Layer-0 投递、Layer-2 收割的两阶段异步 NVMe 预取句柄（零堆分配）
pub struct PendingEngramPrefetch {
    pending_iocp: u32,
}

pub struct AsyncNvmeEngramEngine {
    reader: DirectNvmeIocpReader,
    shards: Vec<EngramShardDescriptor>,
    total_heads: usize,
    rows_per_shard: usize,
    weight_scale: f32,
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
    layer_multipliers: Vec<u64>,
    eos_token_id: u32,
    cache_mask: usize,
    cache: Vec<CacheSlot>,
    cache_victims: Vec<u8>,
    scratch_4k: Aligned4KBuffer,
    iocp_ws: IocpScatterWorkspace,
    in_flight_iocp: u32,
    scratch_misses: Vec<PendingPleMiss>,
    scratch_sector_reqs: Vec<(usize, u64)>,
    scratch_staged: Vec<(usize, u64, [u16; PLE_ROW_DIM])>,
    dedup_keys: Vec<u64>,
    dedup_vals: Vec<u32>,
    dedup_gens: Vec<u32>,
    dedup_gen: u32,
    pub cache_hits: u64,
    pub nvme_fetches: u64,
    pub dedup_saved_reads: u64,
}

impl AsyncNvmeEngramEngine {
    /// 返回当前已挂载 Engram 查表的量化/存储格式标签
    pub fn format_label(&self) -> &'static str {
        match self.shards.first().map(|s| s.format) {
            Some(EngramRowFormat::Fp8E4M3) => "FP8_E4M3",
            Some(EngramRowFormat::Bf16) => "BF16",
            Some(EngramRowFormat::GgufIq4Nl) => "IQ4_NL",
            Some(EngramRowFormat::GgufQ5_1) => "Q5_1",
            Some(EngramRowFormat::GgufQ8_0) => "Q8_0",
            Some(EngramRowFormat::GgufF16) => "F16",
            Some(EngramRowFormat::GgufF32) => "F32",
            None => "none",
        }
    }

    /// 从已打开的 `MultiShardSafetensors` 自动定位全部 `ngram_embedding` 分片并建立无缓冲 IOCP 通道
    pub fn from_safetensors(
        st: &MultiShardSafetensors,
        total_heads: usize,
        hot_cache_megabytes: usize,
    ) -> Result<Option<Self>, String> {
        let mut engram_keys: Vec<String> = st
            .tensor_names()
            .filter(|k| k.contains("ngram_embedding.shard_") && k.ends_with(".weight"))
            .cloned()
            .collect();
        if engram_keys.is_empty() {
            return Ok(None);
        }
        engram_keys.sort_by(|a, b| {
            let idx_a = extract_engram_shard_index(a).unwrap_or(usize::MAX);
            let idx_b = extract_engram_shard_index(b).unwrap_or(usize::MAX);
            idx_a.cmp(&idx_b).then_with(|| a.cmp(b))
        });

        // 读取真实 weight_scale (BF16 [1]) 与每头偏移/素数表长/乘子
        let mut weight_scale = 1.0f32;
        if let Some(ws_key) = st
            .tensor_names()
            .find(|k| k.ends_with("ngram_embedding.weight_scale"))
        {
            if let Some(raw) = st.tensor_bytes(ws_key) {
                if raw.len() >= 2 {
                    let s = bf16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
                    if s.is_finite() && s > 0.0 {
                        weight_scale = s;
                    }
                }
            }
        }
        let read_i64_vec = |suffix: &str| -> Vec<u64> {
            if let Some(k) = st.tensor_names().find(|k| k.ends_with(suffix)) {
                if let Some(raw) = st.tensor_bytes(k) {
                    return raw
                        .chunks_exact(8)
                        .map(|c| i64::from_le_bytes(c.try_into().unwrap()).max(0) as u64)
                        .collect();
                }
            }
            Vec::new()
        };
        let head_offsets = read_i64_vec("ngram_heads_offsets");
        let head_vocab_sizes = read_i64_vec("ngram_heads_vocab_sizes");
        let layer_multipliers = read_i64_vec("layer_multipliers");

        let shard_paths_ref: Vec<&Path> = st.shard_paths().iter().map(|p| p.as_path()).collect();
        let reader = DirectNvmeIocpReader::open_shards(&shard_paths_ref)
            .map_err(|e| format!("初始化 NVMe IOCP 直读器失败: {e}"))?;

        let mut descriptors = Vec::with_capacity(engram_keys.len());
        let mut rows_per_shard = 1usize;
        let mut running_rows = 0usize;
        for key in &engram_keys {
            let entry = st.get_entry(key).unwrap();
            let (format, row_bytes) = match entry.dtype {
                TensorDtype::F8E4M3 | TensorDtype::U8 => (EngramRowFormat::Fp8E4M3, PLE_ROW_DIM),
                _ => (EngramRowFormat::Bf16, PLE_ROW_DIM * 2),
            };
            let num_rows = entry.byte_len / row_bytes;
            if num_rows == 0 {
                continue;
            }
            rows_per_shard = rows_per_shard.max(num_rows);
            descriptors.push(EngramShardDescriptor {
                nvme_file_idx: entry.shard_idx,
                base_byte_offset: entry.file_byte_offset,
                start_global_row: running_rows,
                num_rows,
                format,
                row_bytes,
            });
            running_rows += num_rows;
        }
        if descriptors.is_empty() {
            return Ok(None);
        }

        // 构建 4 路组相联热行缓存（向下取整到 2 的幂次，消除 next_power_of_two() 的 2x 内存超配）
        let num_sets = compute_engram_num_sets(hot_cache_megabytes);
        let cap = num_sets * ENGRAM_CACHE_WAYS;
        let cache = vec![
            CacheSlot {
                key: u64::MAX,
                values_bf16: [0; PLE_ROW_DIM],
            };
            cap
        ];

        // 预分配足以容纳整批 ENGRAM_MAX_BATCH * total_heads * 2 个 4 KiB 扇区的 DMA 对齐缓冲与零分配工作区
        let max_sector_reqs = ENGRAM_MAX_BATCH * total_heads * 2;
        let scratch_4k = Aligned4KBuffer::new(max_sector_reqs * 4096)
            .map_err(|e| format!("分配 4K DMA 缓冲失败: {e}"))?;

        Ok(Some(Self {
            reader,
            shards: descriptors,
            total_heads,
            rows_per_shard,
            weight_scale,
            head_offsets,
            head_vocab_sizes,
            layer_multipliers,
            eos_token_id: QWEN4_EOS_TOKEN_ID,
            cache_mask: num_sets - 1,
            cache,
            cache_victims: vec![0u8; num_sets],
            scratch_4k,
            iocp_ws: IocpScatterWorkspace::new(max_sector_reqs),
            in_flight_iocp: 0,
            scratch_misses: Vec::with_capacity(ENGRAM_MAX_BATCH * total_heads),
            scratch_sector_reqs: Vec::with_capacity(max_sector_reqs),
            scratch_staged: Vec::with_capacity(ENGRAM_MAX_BATCH * total_heads),
            dedup_keys: vec![0u64; SECTOR_DEDUP_CAP],
            dedup_vals: vec![0u32; SECTOR_DEDUP_CAP],
            dedup_gens: vec![0u32; SECTOR_DEDUP_CAP],
            dedup_gen: 0,
            cache_hits: 0,
            nvme_fetches: 0,
            dedup_saved_reads: 0,
        }))
    }

    /// 从 GGUF (`per_layer_token_embd.weight`) 直接建立独立分片的无缓冲 NVMe IOCP 直读引擎
    pub fn from_gguf(
        gguf: &MultiShardGguf,
        total_heads: usize,
        hot_cache_megabytes: usize,
    ) -> Result<Option<Self>, String> {
        let Some(tensor) = gguf
            .get_tensor("per_layer_token_embd.weight")
            .or_else(|| gguf.tensors.iter().find(|t| categorize_gguf_tensor(&t.name) == "engram"))
        else {
            return Ok(None);
        };
        if tensor.dims.len() < 2 || tensor.dims[0] as usize != PLE_ROW_DIM {
            return Err(format!(
                "GGUF Engram 张量 `{}` 维度不符合预期 ({:?}, 期望 dims[0]=={PLE_ROW_DIM})",
                tensor.name, tensor.dims
            ));
        }
        let blocks_per_row_32 = PLE_ROW_DIM / 32;
        let (format, row_bytes) = match tensor.ggml_type {
            GgmlType::Iq4Nl => (EngramRowFormat::GgufIq4Nl, blocks_per_row_32 * GGML_IQ4_NL_BYTES),
            GgmlType::Q5_1 => (EngramRowFormat::GgufQ5_1, blocks_per_row_32 * GGML_Q5_1_BYTES),
            GgmlType::Q8_0 => (EngramRowFormat::GgufQ8_0, blocks_per_row_32 * GGML_Q8_0_BYTES),
            GgmlType::Bf16 => (EngramRowFormat::Bf16, PLE_ROW_DIM * 2),
            GgmlType::F16 => (EngramRowFormat::GgufF16, PLE_ROW_DIM * 2),
            GgmlType::F32 => (EngramRowFormat::GgufF32, PLE_ROW_DIM * 4),
            other => {
                return Err(format!(
                    "不支持的 GGUF Engram 量化类型: {} ({})",
                    other.as_str(),
                    tensor.name
                ));
            }
        };
        let num_rows = tensor.dims[1] as usize;
        if num_rows == 0 {
            return Ok(None);
        }

        let arch = gguf.architecture();
        let head_offsets = gguf
            .metadata_u64_vec(&format!("{arch}.ple.head_offsets"))
            .unwrap_or_default();
        let head_vocab_sizes = gguf
            .metadata_u64_vec(&format!("{arch}.ple.head_vocab_sizes"))
            .unwrap_or_default();
        let layer_multipliers = gguf
            .metadata_u64_vec(&format!("{arch}.ple.layer_multipliers"))
            .unwrap_or_default();
        let eos_token_id = gguf
            .metadata_u64(&format!("{arch}.ple.eos_token_id"))
            .map(|v| v as u32)
            .unwrap_or(QWEN4_EOS_TOKEN_ID);

        let reader = DirectNvmeIocpReader::open_shards(&[tensor.shard_path.as_path()])
            .map_err(|e| format!("初始化 GGUF Engram NVMe IOCP 直读器失败: {e}"))?;

        let num_sets = compute_engram_num_sets(hot_cache_megabytes);
        let cap = num_sets * ENGRAM_CACHE_WAYS;
        let cache = vec![
            CacheSlot {
                key: u64::MAX,
                values_bf16: [0; PLE_ROW_DIM],
            };
            cap
        ];

        let max_sector_reqs = ENGRAM_MAX_BATCH * total_heads * 2;
        let scratch_4k = Aligned4KBuffer::new(max_sector_reqs * 4096)
            .map_err(|e| format!("分配 4K DMA 缓冲失败: {e}"))?;

        Ok(Some(Self {
            reader,
            shards: vec![EngramShardDescriptor {
                nvme_file_idx: 0,
                base_byte_offset: tensor.file_byte_offset,
                start_global_row: 0,
                num_rows,
                format,
                row_bytes,
            }],
            total_heads,
            rows_per_shard: num_rows,
            weight_scale: 1.0,
            head_offsets,
            head_vocab_sizes,
            layer_multipliers,
            eos_token_id,
            cache_mask: num_sets - 1,
            cache,
            cache_victims: vec![0u8; num_sets],
            scratch_4k,
            iocp_ws: IocpScatterWorkspace::new(max_sector_reqs),
            in_flight_iocp: 0,
            scratch_misses: Vec::with_capacity(ENGRAM_MAX_BATCH * total_heads),
            scratch_sector_reqs: Vec::with_capacity(max_sector_reqs),
            scratch_staged: Vec::with_capacity(ENGRAM_MAX_BATCH * total_heads),
            dedup_keys: vec![0u64; SECTOR_DEDUP_CAP],
            dedup_vals: vec![0u32; SECTOR_DEDUP_CAP],
            dedup_gens: vec![0u32; SECTOR_DEDUP_CAP],
            dedup_gen: 0,
            cache_hits: 0,
            nvme_fetches: 0,
            dedup_saved_reads: 0,
        }))
    }

    #[inline]
    fn reset_sector_dedup(&mut self) {
        self.dedup_gen = self.dedup_gen.wrapping_add(1);
        if self.dedup_gen == 0 {
            self.dedup_gens.fill(0);
            self.dedup_gen = 1;
        }
    }

    /// 批内扇区去重：相同 `(file_idx, aligned_4k_off)` 在同一预取批次内仅提交一次 NVMe `ReadFile`
    #[inline]
    fn intern_sector(&mut self, file_idx: usize, aligned_4k_off: u64) -> usize {
        let key = ((file_idx as u64) << 48) | (aligned_4k_off >> 12);
        let mask = SECTOR_DEDUP_CAP - 1;
        let mut idx = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize) & mask;
        let cur_gen = self.dedup_gen;
        for _ in 0..SECTOR_DEDUP_CAP {
            if self.dedup_gens[idx] != cur_gen {
                let slot = self.scratch_sector_reqs.len();
                self.scratch_sector_reqs.push((file_idx, aligned_4k_off));
                self.dedup_gens[idx] = cur_gen;
                self.dedup_keys[idx] = key;
                self.dedup_vals[idx] = slot as u32;
                return slot;
            }
            if self.dedup_keys[idx] == key {
                self.dedup_saved_reads += 1;
                return self.dedup_vals[idx] as usize;
            }
            idx = (idx + 1) & mask;
        }
        let slot = self.scratch_sector_reqs.len();
        self.scratch_sector_reqs.push((file_idx, aligned_4k_off));
        slot
    }

    #[inline]
    fn enqueue_token_heads(
        &mut self,
        token_idx: usize,
        recent: &[u32],
        total_rows: usize,
        out_tok: &mut [f32],
    ) {
        let half_heads = self.total_heads / 2;
        let (t2, t1, t0) = extract_trigram_ignore_eos(recent, self.eos_token_id);
        for head in 0..self.total_heads {
            let ngram_hash = if !self.layer_multipliers.is_empty() {
                let m0 = self.layer_multipliers.get(0).copied().unwrap_or(1);
                let m1 = self.layer_multipliers.get(1).copied().unwrap_or(1);
                let m2 = self.layer_multipliers.get(2).copied().unwrap_or(1);
                if head < half_heads {
                    t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1)
                } else {
                    t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1) ^ t2.wrapping_mul(m2)
                }
            } else if head < half_heads {
                mix_ngram_hash(t1, t0, 0, head as u64)
            } else {
                mix_ngram_hash(t2, t1, t0, head as u64)
            };
            let global_row = if let (Some(&off), Some(&vsz)) = (
                self.head_offsets.get(head),
                self.head_vocab_sizes.get(head),
            ) {
                if vsz > 0 {
                    ((off + (ngram_hash % vsz)) as usize) % total_rows
                } else {
                    (ngram_hash as usize) % total_rows
                }
            } else {
                (ngram_hash as usize) % total_rows
            };
            let cache_key = ((head as u64) << 48) | (global_row as u64);
            let set_idx = ((global_row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((head as u64) << 16)) as usize
                & self.cache_mask;
            let set_base = set_idx * ENGRAM_CACHE_WAYS;
            let mut hit_slot = None;
            for w in 0..ENGRAM_CACHE_WAYS {
                if self.cache[set_base + w].key == cache_key {
                    hit_slot = Some(set_base + w);
                    break;
                }
            }

            if let Some(slot_idx) = hit_slot {
                self.cache_hits += 1;
                let dst = &mut out_tok[head * PLE_ROW_DIM..(head + 1) * PLE_ROW_DIM];
                let src_bf16 = &self.cache[slot_idx].values_bf16;
                for i in 0..PLE_ROW_DIM {
                    dst[i] = bf16_to_f32(src_bf16[i]);
                }
            } else {
                let slot_idx = set_base;
                let _ = self.rows_per_shard;
                let shard_id = match self
                    .shards
                    .binary_search_by_key(&global_row, |s| s.start_global_row)
                {
                    Ok(idx) => idx,
                    Err(ins) => ins.saturating_sub(1),
                }
                .min(self.shards.len() - 1);
                let desc = self.shards[shard_id];
                let local_row = global_row
                    .saturating_sub(desc.start_global_row)
                    .min(desc.num_rows.saturating_sub(1));
                let exact_byte_off =
                    desc.base_byte_offset + (local_row * desc.row_bytes) as u64;
                let aligned_4k_off = exact_byte_off & !4095u64;
                let in_sector_off = (exact_byte_off - aligned_4k_off) as usize;
                let req_slot = self.intern_sector(desc.nvme_file_idx, aligned_4k_off);
                let req_slot_hi = if in_sector_off + desc.row_bytes > 4096 {
                    self.intern_sector(desc.nvme_file_idx, aligned_4k_off + 4096)
                } else {
                    usize::MAX
                };
                self.scratch_misses.push(PendingPleMiss {
                    token_idx,
                    head,
                    cache_key,
                    slot_idx,
                    shard_id,
                    in_sector_off,
                    req_slot,
                    req_slot_hi,
                });
            }
        }
    }

    #[inline]
    fn insert_cache_4way(&mut self, set_base: usize, cache_key: u64, packed_bf16: [u16; PLE_ROW_DIM]) {
        let mut target = None;
        for w in 0..ENGRAM_CACHE_WAYS {
            let k = self.cache[set_base + w].key;
            if k == cache_key || k == u64::MAX {
                target = Some(set_base + w);
                break;
            }
        }
        let slot = target.unwrap_or_else(|| {
            let set_idx = set_base / ENGRAM_CACHE_WAYS;
            let v = self.cache_victims[set_idx] as usize % ENGRAM_CACHE_WAYS;
            self.cache_victims[set_idx] = ((v + 1) % ENGRAM_CACHE_WAYS) as u8;
            set_base + v
        });
        self.cache[slot] = CacheSlot {
            key: cache_key,
            values_bf16: packed_bf16,
        };
    }

    fn sort_queued_sectors_and_remap(&mut self) {
        let n = self.scratch_sector_reqs.len();
        if n <= 1 {
            return;
        }
        let mut order: Vec<usize> = (0..n).collect();
        let reqs = &self.scratch_sector_reqs;
        order.sort_unstable_by_key(|&i| reqs[i]);
        let mut inv = vec![0usize; n];
        let mut sorted = Vec::with_capacity(n);
        for (new_i, &old_i) in order.iter().enumerate() {
            inv[old_i] = new_i;
            sorted.push(reqs[old_i]);
        }
        self.scratch_sector_reqs = sorted;
        for m in &mut self.scratch_misses {
            m.req_slot = inv[m.req_slot];
            if m.req_slot_hi != usize::MAX {
                m.req_slot_hi = inv[m.req_slot_hi];
            }
        }
    }

    fn harvest_all_waves(&mut self, first_pending: u32) -> Result<(), String> {
        self.in_flight_iocp = 0;
        let total_reqs = self.scratch_sector_reqs.len();
        if first_pending > 0 {
            self.reader
                .harvest_scatter_read_with_ws_into(
                    first_pending,
                    &mut self.iocp_ws,
                    Some(&mut self.scratch_4k),
                )
                .map_err(|e| format!("收割 NVMe IOCP Engram 读失败: {e}"))?;
        }
        let first_len = first_pending as usize;
        if total_reqs > first_len {
            let mut offset = first_len;
            while offset < total_reqs {
                let end = (offset + ENGRAM_IOCP_WAVE_MAX).min(total_reqs);
                let wave = &self.scratch_sector_reqs[offset..end];
                let wave_bytes = wave.len() * 4096;
                let mut wave_buf = Aligned4KBuffer::new(wave_bytes)
                    .map_err(|e| format!("分配波次 4K DMA 缓冲失败: {e}"))?;
                let submitted = self
                    .reader
                    .submit_scatter_read_4k_sectors_with_ws(wave, &mut wave_buf, &mut self.iocp_ws)
                    .map_err(|e| format!("投递波次 NVMe IOCP Engram 读失败: {e}"))?;
                self.reader
                    .harvest_scatter_read_with_ws_into(
                        submitted,
                        &mut self.iocp_ws,
                        Some(&mut wave_buf),
                    )
                    .map_err(|e| format!("收割波次 NVMe IOCP Engram 读失败: {e}"))?;
                self.scratch_4k.as_mut_slice()[offset * 4096..end * 4096]
                    .copy_from_slice(&wave_buf.as_slice()[..wave_bytes]);
                offset = end;
            }
        }
        Ok(())
    }

    fn submit_queued_sectors(&mut self) -> Result<PendingEngramPrefetch, String> {
        if self.in_flight_iocp > 0 {
            let orphan = self.in_flight_iocp;
            self.in_flight_iocp = 0;
            self.reader.abort_scatter_read_with_ws(
                orphan,
                &mut self.iocp_ws,
                Some(&mut self.scratch_4k),
            );
        }
        let pending_iocp = if !self.scratch_sector_reqs.is_empty() {
            let needed_bytes = self.scratch_sector_reqs.len() * 4096;
            if self.scratch_4k.len() < needed_bytes {
                self.scratch_4k = Aligned4KBuffer::new(needed_bytes)
                    .map_err(|e| format!("扩容 4K DMA 缓冲失败: {e}"))?;
            }
            if self.scratch_sector_reqs.len() > ENGRAM_IOCP_WAVE_MAX {
                self.sort_queued_sectors_and_remap();
            }
            let first_wave = self.scratch_sector_reqs.len().min(ENGRAM_IOCP_WAVE_MAX);
            self.nvme_fetches += self.scratch_sector_reqs.len() as u64;
            let submitted = self
                .reader
                .submit_scatter_read_4k_sectors_with_ws(
                    &self.scratch_sector_reqs[..first_wave],
                    &mut self.scratch_4k,
                    &mut self.iocp_ws,
                )
                .map_err(|e| format!("异步投递 NVMe IOCP Engram 读失败: {e}"))?;
            self.in_flight_iocp = submitted;
            submitted
        } else {
            0
        };
        Ok(PendingEngramPrefetch { pending_iocp })
    }

    /// 异步阶段 1（Layer-0 词嵌入后立刻调用）：
    /// 命中热缓存的行直接写入 `out_ple_batch`，未命中行经批内去重后合并为单批次零分配 IOCP 散列读并立即返回，
    /// 使 NVMe DMA 与 Layer-0 / Layer-1 的计算完全流水重叠。
    pub fn begin_prefetch_batch(
        &mut self,
        full_history_prefix: &[u32],
        batch: usize,
        out_ple_batch: &mut [f32],
    ) -> Result<PendingEngramPrefetch, String> {
        self.begin_prefetch_batch_with_alt(full_history_prefix, batch, None, out_ple_batch)
    }

    /// Variant of `begin_prefetch_batch` supporting a slot-0 sibling alt token at `alt_slot0_idx`.
    /// For `t == alt_idx`, the trigram is `[history[base_pos - 1], history[base_pos], span[alt_idx]]`.
    pub fn begin_prefetch_batch_with_alt(
        &mut self,
        full_history_prefix: &[u32],
        batch: usize,
        alt_slot0_idx: Option<usize>,
        out_ple_batch: &mut [f32],
    ) -> Result<PendingEngramPrefetch, String> {
        let h_dim = self.total_heads * PLE_ROW_DIM;
        debug_assert!(out_ple_batch.len() >= batch * h_dim);
        self.scratch_misses.clear();
        self.scratch_sector_reqs.clear();
        let total_rows: usize = self.shards.iter().map(|s| s.num_rows).sum();
        if total_rows == 0 || batch == 0 {
            out_ple_batch[..batch * h_dim].fill(0.0);
            return Ok(PendingEngramPrefetch { pending_iocp: 0 });
        }

        let base_pos = full_history_prefix.len() - batch;
        self.reset_sector_dedup();
        for t in 0..batch {
            let out_tok = &mut out_ple_batch[t * h_dim..(t + 1) * h_dim];
            if alt_slot0_idx == Some(t) && t >= 2 {
                let mut alt_recent = [0u32; 3];
                let mut len = 0usize;
                if base_pos >= 1 {
                    alt_recent[len] = full_history_prefix[base_pos - 1];
                    len += 1;
                }
                alt_recent[len] = full_history_prefix[base_pos];
                len += 1;
                alt_recent[len] = full_history_prefix[base_pos + t];
                len += 1;
                self.enqueue_token_heads(t, &alt_recent[..len], total_rows, out_tok);
            } else {
                let hist_end = base_pos + t + 1;
                let tail_start = hist_end.saturating_sub(3);
                let recent = &full_history_prefix[tail_start..hist_end];
                self.enqueue_token_heads(t, recent, total_rows, out_tok);
            }
        }
        self.submit_queued_sectors()
    }

    /// Cross-slot deduplicated Layer-0 IOCP prefetch for continuous batching (`multi_slot`).
    pub fn begin_prefetch_multi_slot(
        &mut self,
        slot_histories: &[&[u32]],
        out_ple_batch: &mut [f32],
    ) -> Result<PendingEngramPrefetch, String> {
        let batch = slot_histories.len();
        let h_dim = self.total_heads * PLE_ROW_DIM;
        debug_assert!(out_ple_batch.len() >= batch * h_dim);
        self.scratch_misses.clear();
        self.scratch_sector_reqs.clear();
        let total_rows: usize = self.shards.iter().map(|s| s.num_rows).sum();
        if total_rows == 0 || batch == 0 {
            out_ple_batch[..batch * h_dim].fill(0.0);
            return Ok(PendingEngramPrefetch { pending_iocp: 0 });
        }

        self.reset_sector_dedup();
        for (s, hist) in slot_histories.iter().enumerate() {
            let tail_start = hist.len().saturating_sub(3);
            let recent = &hist[tail_start..];
            let out_tok = &mut out_ple_batch[s * h_dim..(s + 1) * h_dim];
            self.enqueue_token_heads(s, recent, total_rows, out_tok);
        }
        self.submit_queued_sectors()
    }

    /// Parallelized variant of `finish_prefetch_batch`:
    /// decodes misses across `pool` when `misses.len() >= 128`, writing disjoint output rows and
    /// committing `self.cache` slots sequentially afterward to avoid races.
    pub fn finish_prefetch_batch_par(
        &mut self,
        pending: PendingEngramPrefetch,
        out_ple_batch: &mut [f32],
        pool: &Zen5SpinPool,
    ) -> Result<(), String> {
        if pending.pending_iocp == 0 {
            self.scratch_misses.clear();
            return Ok(());
        }
        if self.scratch_misses.len() < 128 || pool.num_threads() <= 1 {
            return self.finish_prefetch_batch(pending, out_ple_batch);
        }
        if let Err(e) = self.harvest_all_waves(pending.pending_iocp) {
            self.scratch_misses.clear();
            return Err(e);
        }

        let n_miss = self.scratch_misses.len();
        let h_dim = self.total_heads * PLE_ROW_DIM;
        let dma_buf = self.scratch_4k.as_slice();
        let misses_ref = &self.scratch_misses;
        let shards_ref = &self.shards;
        let scale = self.weight_scale;
        let out_addr = out_ple_batch.as_mut_ptr() as usize;
        if self.scratch_staged.len() < n_miss {
            self.scratch_staged
                .resize(n_miss, (0usize, 0u64, [0u16; PLE_ROW_DIM]));
        }
        let staged_addr = self.scratch_staged.as_mut_ptr() as usize;

        pool.parallel_for_dynamic(n_miss, 16, |m0, m1| {
            let mut cross_buf = [0u8; PLE_ROW_DIM * 4];
            for idx in m0..m1 {
                let m = &misses_ref[idx];
                let desc = shards_ref[m.shard_id];
                let raw_row: &[u8] = if m.req_slot_hi == usize::MAX {
                    let raw_start = m.req_slot * 4096 + m.in_sector_off;
                    &dma_buf[raw_start..raw_start + desc.row_bytes]
                } else {
                    let first_len = 4096 - m.in_sector_off;
                    let second_len = desc.row_bytes - first_len;
                    let src0 = m.req_slot * 4096 + m.in_sector_off;
                    let src1 = m.req_slot_hi * 4096;
                    cross_buf[..first_len].copy_from_slice(&dma_buf[src0..src0 + first_len]);
                    cross_buf[first_len..desc.row_bytes]
                        .copy_from_slice(&dma_buf[src1..src1 + second_len]);
                    &cross_buf[..desc.row_bytes]
                };
                let mut decoded = [0.0f32; PLE_ROW_DIM];
                match desc.format {
                    EngramRowFormat::Fp8E4M3 => {
                        for i in 0..PLE_ROW_DIM {
                            decoded[i] = fp8_e4m3_to_f32(raw_row[i]) * scale;
                        }
                    }
                    EngramRowFormat::Bf16 => {
                        for i in 0..PLE_ROW_DIM {
                            let lo = raw_row[i * 2] as u16;
                            let hi = raw_row[i * 2 + 1] as u16;
                            decoded[i] = f32::from_bits(((lo | (hi << 8)) as u32) << 16) * scale;
                        }
                    }
                    EngramRowFormat::GgufIq4Nl => dequant_row_iq4_nl_to_f32(raw_row, &mut decoded),
                    EngramRowFormat::GgufQ5_1 => dequant_row_q5_1_to_f32(raw_row, &mut decoded),
                    EngramRowFormat::GgufQ8_0 => dequant_row_q8_0_to_f32(raw_row, &mut decoded),
                    EngramRowFormat::GgufF16 => dequant_row_f16_to_f32(raw_row, &mut decoded),
                    EngramRowFormat::GgufF32 => {
                        for i in 0..PLE_ROW_DIM {
                            decoded[i] = f32::from_le_bytes([
                                raw_row[i * 4],
                                raw_row[i * 4 + 1],
                                raw_row[i * 4 + 2],
                                raw_row[i * 4 + 3],
                            ]);
                        }
                    }
                }
                let mut packed_bf16 = [0u16; PLE_ROW_DIM];
                for i in 0..PLE_ROW_DIM {
                    packed_bf16[i] = f32_to_bf16(decoded[i]);
                    decoded[i] = bf16_to_f32(packed_bf16[i]);
                }
                unsafe {
                    let dst = std::slice::from_raw_parts_mut(
                        (out_addr as *mut f32).add(m.token_idx * h_dim + m.head * PLE_ROW_DIM),
                        PLE_ROW_DIM,
                    );
                    dst.copy_from_slice(&decoded);
                    *(staged_addr as *mut (usize, u64, [u16; PLE_ROW_DIM])).add(idx) =
                        (m.slot_idx, m.cache_key, packed_bf16);
                }
            }
        });
        let staged_taken = std::mem::take(&mut self.scratch_staged);
        for &(set_base, cache_key, packed_bf16) in &staged_taken[..n_miss] {
            self.insert_cache_4way(set_base, cache_key, packed_bf16);
        }
        self.scratch_staged = staged_taken;
        self.scratch_misses.clear();
        Ok(())
    }

    /// 异步阶段 2（到达 Layer-2 消费点之前调用）：
    /// 收割已完成的 IOCP DMA 扇区，解码 FP8/BF16（兼容跨 4K 扇区去重拼接）并回填 `out_ple_batch` 与热行缓存。
    pub fn finish_prefetch_batch(
        &mut self,
        pending: PendingEngramPrefetch,
        out_ple_batch: &mut [f32],
    ) -> Result<(), String> {
        if pending.pending_iocp == 0 {
            self.scratch_misses.clear();
            return Ok(());
        }
        if let Err(e) = self.harvest_all_waves(pending.pending_iocp) {
            self.scratch_misses.clear();
            return Err(e);
        }

        let h_dim = self.total_heads * PLE_ROW_DIM;
        let scale = self.weight_scale;
        let mut cross_buf = [0u8; PLE_ROW_DIM * 4];

        for idx in 0..self.scratch_misses.len() {
            let (shard_id, req_slot, req_slot_hi, in_sector_off, token_idx, head, set_base, cache_key) = {
                let m = &self.scratch_misses[idx];
                (
                    m.shard_id,
                    m.req_slot,
                    m.req_slot_hi,
                    m.in_sector_off,
                    m.token_idx,
                    m.head,
                    m.slot_idx,
                    m.cache_key,
                )
            };
            let desc = self.shards[shard_id];
            let mut decoded = [0.0f32; PLE_ROW_DIM];
            {
                let dma_buf = self.scratch_4k.as_slice();
                let raw_row: &[u8] = if req_slot_hi == usize::MAX {
                    let raw_start = req_slot * 4096 + in_sector_off;
                    &dma_buf[raw_start..raw_start + desc.row_bytes]
                } else {
                    let first_len = 4096 - in_sector_off;
                    let second_len = desc.row_bytes - first_len;
                    let src0 = req_slot * 4096 + in_sector_off;
                    let src1 = req_slot_hi * 4096;
                    cross_buf[..first_len].copy_from_slice(&dma_buf[src0..src0 + first_len]);
                    cross_buf[first_len..desc.row_bytes]
                        .copy_from_slice(&dma_buf[src1..src1 + second_len]);
                    &cross_buf[..desc.row_bytes]
                };

                match desc.format {
                    EngramRowFormat::Fp8E4M3 => {
                        for i in 0..PLE_ROW_DIM {
                            decoded[i] = fp8_e4m3_to_f32(raw_row[i]) * scale;
                        }
                    }
                    EngramRowFormat::Bf16 => {
                        for i in 0..PLE_ROW_DIM {
                            let lo = raw_row[i * 2] as u16;
                            let hi = raw_row[i * 2 + 1] as u16;
                            decoded[i] = f32::from_bits(((lo | (hi << 8)) as u32) << 16) * scale;
                        }
                    }
                    EngramRowFormat::GgufIq4Nl => {
                        dequant_row_iq4_nl_to_f32(raw_row, &mut decoded);
                    }
                    EngramRowFormat::GgufQ5_1 => {
                        dequant_row_q5_1_to_f32(raw_row, &mut decoded);
                    }
                    EngramRowFormat::GgufQ8_0 => {
                        dequant_row_q8_0_to_f32(raw_row, &mut decoded);
                    }
                    EngramRowFormat::GgufF16 => {
                        dequant_row_f16_to_f32(raw_row, &mut decoded);
                    }
                    EngramRowFormat::GgufF32 => {
                        for i in 0..PLE_ROW_DIM {
                            decoded[i] = f32::from_le_bytes([
                                raw_row[i * 4],
                                raw_row[i * 4 + 1],
                                raw_row[i * 4 + 2],
                                raw_row[i * 4 + 3],
                            ]);
                        }
                    }
                }
            }

            // 读写严格使用同一个 slot_idx，且冷读与热缓存统一经 BF16 舍入输出，保证冷/热逐 bit 一致
            let mut packed_bf16 = [0u16; PLE_ROW_DIM];
            for i in 0..PLE_ROW_DIM {
                packed_bf16[i] = f32_to_bf16(decoded[i]);
                decoded[i] = bf16_to_f32(packed_bf16[i]);
            }
            let out_tok = &mut out_ple_batch[token_idx * h_dim..(token_idx + 1) * h_dim];
            let dst = &mut out_tok[head * PLE_ROW_DIM..(head + 1) * PLE_ROW_DIM];
            dst.copy_from_slice(&decoded);
            self.insert_cache_4way(set_base, cache_key, packed_bf16);
        }
        self.scratch_misses.clear();
        Ok(())
    }

    /// 单 Token 便捷同步接口（内部复用两阶段异步原语）
    pub fn lookup_ple_embedding(
        &mut self,
        recent_tokens: &[u32],
        out_2048: &mut [f32],
    ) -> Result<(), String> {
        let pending = self.begin_prefetch_batch(recent_tokens, 1, out_2048)?;
        self.finish_prefetch_batch(pending, out_2048)
    }
}

impl Drop for AsyncNvmeEngramEngine {
    fn drop(&mut self) {
        if self.in_flight_iocp > 0 {
            let orphan = self.in_flight_iocp;
            self.in_flight_iocp = 0;
            self.reader.abort_scatter_read_with_ws(
                orphan,
                &mut self.iocp_ws,
                Some(&mut self.scratch_4k),
            );
        }
    }
}

#[inline]
fn extract_engram_shard_index(key: &str) -> Option<usize> {
    let pos = key.find("ngram_embedding.shard_")?;
    let rest = &key[pos + "ngram_embedding.shard_".len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<usize>().ok()
}

/// Strict match for `Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos`:
/// pad before sequence start or across any `eos_token_id` boundary with `eos_token_id`.
#[inline(always)]
fn extract_trigram_ignore_eos(recent_tokens: &[u32], eos_token_id: u32) -> (u64, u64, u64) {
    let eos = eos_token_id as u64;
    let len = recent_tokens.len();
    if len == 0 {
        return (eos, eos, eos);
    }
    let t0 = recent_tokens[len - 1] as u64;
    let t1 = if len >= 2 && recent_tokens[len - 2] != eos_token_id {
        recent_tokens[len - 2] as u64
    } else {
        eos
    };
    let t2 = if len >= 3
        && recent_tokens[len - 2] != eos_token_id
        && recent_tokens[len - 3] != eos_token_id
    {
        recent_tokens[len - 3] as u64
    } else {
        eos
    };
    (t2, t1, t0)
}

/// 确定性 N-gram SplitMix64 哈希（契约说明：当前 `Qwen4-35B-A3B` 公开配置仅给出
/// `ngram_vocab_size_base=10_000_000`, `heads_per_ngram=8`, `ngram_size=3`，待官方
/// `modeling_qwen4.py` 开源具体哈希多项式常数后可直接替换本函数，不影响 IOCP 异步框架）。
#[inline(always)]
fn mix_ngram_hash(a: u64, b: u64, c: u64, head_salt: u64) -> u64 {
    let mut z = a
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(b.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(c.wrapping_mul(0x94D0_49BB_1331_11EB))
        .wrapping_add(head_salt.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ngram_hash_deterministic_and_head_distinct() {
        let h0 = mix_ngram_hash(100, 200, 300, 0);
        let h1 = mix_ngram_hash(100, 200, 300, 1);
        assert_eq!(h0, mix_ngram_hash(100, 200, 300, 0));
        assert_ne!(h0, h1);
    }

    #[test]
    fn test_extract_trigram_ignore_eos_boundaries() {
        let eos = QWEN4_EOS_TOKEN_ID;
        assert_eq!(extract_trigram_ignore_eos(&[42], eos), (eos as u64, eos as u64, 42));
        assert_eq!(extract_trigram_ignore_eos(&[10, 42], eos), (eos as u64, 10, 42));
        assert_eq!(extract_trigram_ignore_eos(&[7, 10, 42], eos), (7, 10, 42));
        assert_eq!(extract_trigram_ignore_eos(&[7, eos, 42], eos), (eos as u64, eos as u64, 42));
        assert_eq!(extract_trigram_ignore_eos(&[eos, 10, 42], eos), (eos as u64, 10, 42));
    }

    #[test]
    fn test_iocp_two_phase_async_read_roundtrip() {
        let tmp = std::env::temp_dir().join("triforge_test_iocp_4k.bin");
        let mut payload = vec![0u8; 8192];
        for i in 0..8192 {
            payload[i] = ((i * 31 + 7) & 0xff) as u8;
        }
        std::fs::write(&tmp, &payload).expect("write temp 8k file");

        let reader = DirectNvmeIocpReader::open_shards(&[tmp.as_path()]).expect("open iocp");
        let mut scratch = Aligned4KBuffer::new(8192).expect("alloc 4k");
        let reqs = [(0usize, 4096u64), (0usize, 0u64)];
        let pending = reader
            .submit_scatter_read_4k_sectors(&reqs, &mut scratch)
            .expect("submit async read");
        reader.harvest_scatter_read(pending).expect("harvest async read");

        let got = scratch.as_slice();
        assert_eq!(&got[0..4096], &payload[4096..8192]);
        assert_eq!(&got[4096..8192], &payload[0..4096]);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_iocp_workspace_reuse_and_roundtrip() {
        let tmp = std::env::temp_dir().join("triforge_test_iocp_ws_4k.bin");
        let mut payload = vec![0u8; 8192];
        for i in 0..8192 {
            payload[i] = ((i * 17 + 13) & 0xff) as u8;
        }
        std::fs::write(&tmp, &payload).expect("write temp 8k file");

        let reader = DirectNvmeIocpReader::open_shards(&[tmp.as_path()]).expect("open iocp");
        let mut scratch = Aligned4KBuffer::new(8192).expect("alloc 4k");
        let mut ws = IocpScatterWorkspace::new(4);

        for reqs in [&[(0usize, 4096u64), (0usize, 0u64)][..], &[(0usize, 0u64), (0usize, 4096u64)][..]] {
            let pending = reader
                .submit_scatter_read_4k_sectors_with_ws(reqs, &mut scratch, &mut ws)
                .expect("submit ws read");
            reader
                .harvest_scatter_read_with_ws(pending, &mut ws)
                .expect("harvest ws read");
            let got = scratch.as_slice();
            for (slot, &(_, off)) in reqs.iter().enumerate() {
                let off_u = off as usize;
                assert_eq!(&got[slot * 4096..(slot + 1) * 4096], &payload[off_u..off_u + 4096]);
            }
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_engram_intrabatch_dedup_and_cross_sector_decode() {
        let tmp = std::env::temp_dir().join("triforge_test_engram_dedup_cross.bin");
        let mut payload = vec![0u8; 8192];
        // Row at base offset 4032 (spans 64 bytes in sector 0 and 64 bytes in sector 1)
        let base_off = 4032usize;
        for i in 0..PLE_ROW_DIM {
            // FP8 E4M3FN byte for 1.0 is 0x38, 0.5 is 0x30
            payload[base_off + i] = if i < 64 { 0x38 } else { 0x30 };
        }
        std::fs::write(&tmp, &payload).expect("write temp engram cross-sector");

        let reader = DirectNvmeIocpReader::open_shards(&[tmp.as_path()]).expect("open iocp");
        let mut eng = AsyncNvmeEngramEngine {
            reader,
            shards: vec![EngramShardDescriptor {
                nvme_file_idx: 0,
                base_byte_offset: base_off as u64,
                start_global_row: 0,
                num_rows: 1,
                format: EngramRowFormat::Fp8E4M3,
                row_bytes: PLE_ROW_DIM,
            }],
            total_heads: 2,
            rows_per_shard: 1,
            weight_scale: 1.0,
            head_offsets: vec![],
            head_vocab_sizes: vec![],
            layer_multipliers: vec![],
            eos_token_id: QWEN4_EOS_TOKEN_ID,
            cache_mask: 255,
            cache: vec![
                CacheSlot {
                    key: u64::MAX,
                    values_bf16: [0; PLE_ROW_DIM],
                };
                1024
            ],
            cache_victims: vec![0u8; 256],
            scratch_4k: Aligned4KBuffer::new(16 * 4096).expect("alloc 4k"),
            iocp_ws: IocpScatterWorkspace::new(16),
            in_flight_iocp: 0,
            scratch_misses: Vec::with_capacity(8),
            scratch_sector_reqs: Vec::with_capacity(16),
            scratch_staged: Vec::with_capacity(8),
            dedup_keys: vec![0u64; SECTOR_DEDUP_CAP],
            dedup_vals: vec![0u32; SECTOR_DEDUP_CAP],
            dedup_gens: vec![0u32; SECTOR_DEDUP_CAP],
            dedup_gen: 0,
            cache_hits: 0,
            nvme_fetches: 0,
            dedup_saved_reads: 0,
        };

        // 2 tokens x 2 heads = 4 misses, all pointing to the same cross-sector row (only 2 unique 4K sectors)
        let mut out = vec![0.0f32; 2 * 2 * PLE_ROW_DIM];
        let pend = eng
            .begin_prefetch_batch(&[10, 10], 2, &mut out)
            .expect("begin prefetch");
        assert_eq!(pend.pending_iocp, 2);
        assert_eq!(eng.nvme_fetches, 2);
        assert_eq!(eng.dedup_saved_reads, 6);
        eng.finish_prefetch_batch(pend, &mut out)
            .expect("finish prefetch");

        for t in 0..2 {
            for h in 0..2 {
                let sl = &out[(t * 2 + h) * PLE_ROW_DIM..(t * 2 + h + 1) * PLE_ROW_DIM];
                for i in 0..64 {
                    assert!((sl[i] - 1.0).abs() < 1e-6);
                }
                for i in 64..PLE_ROW_DIM {
                    assert!((sl[i] - 0.5).abs() < 1e-6);
                }
            }
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_engram_shard_sorting_and_weight_scale_exclusion() {
        let mut keys = vec![
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale".to_string(),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_10.weight".to_string(),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_2.weight".to_string(),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight".to_string(),
        ];
        keys.retain(|k| k.contains("ngram_embedding.shard_") && k.ends_with(".weight"));
        keys.sort_by(|a, b| {
            let idx_a = extract_engram_shard_index(a).unwrap_or(usize::MAX);
            let idx_b = extract_engram_shard_index(b).unwrap_or(usize::MAX);
            idx_a.cmp(&idx_b).then_with(|| a.cmp(b))
        });
        assert_eq!(keys.len(), 3);
        assert_eq!(extract_engram_shard_index(&keys[0]), Some(0));
        assert_eq!(extract_engram_shard_index(&keys[1]), Some(2));
        assert_eq!(extract_engram_shard_index(&keys[2]), Some(10));
    }

    #[test]
    fn test_engram_cold_miss_equals_warm_cache_hit_bit_exact() {
        let tmp = std::env::temp_dir().join(format!(
            "triforge_engram_bf16_parity_{}.bin",
            std::process::id()
        ));
        let num_rows = 8usize;
        let mut raw = vec![0u8; num_rows * PLE_ROW_DIM];
        // Choose non-BF16-exact FP8 values so cold FP32 vs BF16 roundtrip would differ without fix
        for (i, b) in raw.iter_mut().enumerate() {
            *b = match i % 5 {
                0 => 0x3b,
                1 => 0x41,
                2 => 0xbf,
                3 => 0x2d,
                _ => 0x55,
            };
        }
        std::fs::write(&tmp, &raw).expect("write temp shard");
        let desc = EngramShardDescriptor {
            nvme_file_idx: 0,
            base_byte_offset: 0,
            start_global_row: 0,
            num_rows,
            format: EngramRowFormat::Fp8E4M3,
            row_bytes: PLE_ROW_DIM,
        };
        let reader = DirectNvmeIocpReader::open_shards(&[&tmp]).expect("open iocp");
        let iocp_ws = IocpScatterWorkspace::new(64);
        let scratch_4k = Aligned4KBuffer::new(64 * 4096).expect("alloc 4k");
        let mut eng = AsyncNvmeEngramEngine {
            reader,
            shards: vec![desc],
            rows_per_shard: num_rows,
            total_heads: 2,
            head_offsets: vec![0, 0],
            head_vocab_sizes: vec![num_rows as u64, num_rows as u64],
            layer_multipliers: vec![],
            eos_token_id: QWEN4_EOS_TOKEN_ID,
            weight_scale: 1.0 / 3.0,
            cache: vec![CacheSlot { key: u64::MAX, values_bf16: [0; PLE_ROW_DIM] }; 128],
            cache_mask: 31,
            cache_victims: vec![0u8; 32],
            scratch_4k,
            iocp_ws,
            in_flight_iocp: 0,
            scratch_misses: Vec::with_capacity(8),
            scratch_sector_reqs: Vec::with_capacity(16),
            scratch_staged: Vec::with_capacity(8),
            dedup_keys: vec![0u64; SECTOR_DEDUP_CAP],
            dedup_vals: vec![0u32; SECTOR_DEDUP_CAP],
            dedup_gens: vec![0u32; SECTOR_DEDUP_CAP],
            dedup_gen: 0,
            cache_hits: 0,
            nvme_fetches: 0,
            dedup_saved_reads: 0,
        };
        let hist = [10u32, 20, 30];
        let mut out_cold = vec![0.0f32; 2 * PLE_ROW_DIM];
        let pend1 = eng.begin_prefetch_batch(&hist, 1, &mut out_cold).unwrap();
        assert_eq!(eng.cache_hits, 0);
        eng.finish_prefetch_batch(pend1, &mut out_cold).unwrap();

        let mut out_warm = vec![0.0f32; 2 * PLE_ROW_DIM];
        let pend2 = eng.begin_prefetch_batch(&hist, 1, &mut out_warm).unwrap();
        assert_eq!(eng.cache_hits, 2);
        eng.finish_prefetch_batch(pend2, &mut out_warm).unwrap();

        for (i, (&c, &w)) in out_cold.iter().zip(&out_warm).enumerate() {
            assert_eq!(
                c.to_bits(),
                w.to_bits(),
                "PLE mismatch at idx={i}: cold={c} warm={w}"
            );
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_engram_gguf_iq4_nl_cross_sector_iocp_roundtrip() {
        use qwen4_kernels_zen5::{dequant_row_iq4_nl_to_bf16, f32_to_f16};
        let tmp = std::env::temp_dir().join(format!(
            "triforge_engram_gguf_iq4nl_{}.gguf",
            std::process::id()
        ));
        let num_rows = 100usize;
        let row_bytes = (PLE_ROW_DIM / 32) * GGML_IQ4_NL_BYTES; // 72 bytes/row -> crosses 4096B sector at row 56!
        let mut payload = vec![0u8; num_rows * row_bytes];
        for r in 0..num_rows {
            for b in 0..(PLE_ROW_DIM / 32) {
                let off = r * row_bytes + b * GGML_IQ4_NL_BYTES;
                let d = 0.01 + ((r + b) as f32) * 0.002;
                payload[off..off + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                for j in 0..16 {
                    payload[off + 2 + j] = (((r * 3 + j) & 0x0F) as u8)
                        | ((((b * 5 + j * 3) & 0x0F) as u8) << 4);
                }
            }
        }

        let mut buf = Vec::new();
        let push_s = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf.extend_from_slice(&3u64.to_le_bytes()); // 3 KVs

        push_s(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_s(&mut buf, "qwen4exp");

        push_s(&mut buf, "qwen4exp.ple.head_offsets");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&10u32.to_le_bytes()); // u64 array
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&50u64.to_le_bytes());

        push_s(&mut buf, "qwen4exp.ple.head_vocab_sizes");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&10u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&50u64.to_le_bytes());
        buf.extend_from_slice(&50u64.to_le_bytes());

        push_s(&mut buf, "per_layer_token_embd.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&(PLE_ROW_DIM as u64).to_le_bytes());
        buf.extend_from_slice(&(num_rows as u64).to_le_bytes());
        buf.extend_from_slice(&20u32.to_le_bytes()); // IQ4_NL
        buf.extend_from_slice(&0u64.to_le_bytes());

        let align = 32usize;
        let pad = (align - (buf.len() % align)) % align;
        buf.resize(buf.len() + pad, 0);
        buf.extend_from_slice(&payload);
        // Pad to 4096-aligned end? DirectNvmeIocpReader handles trailing bytes gracefully; test exact file.
        std::fs::write(&tmp, &buf).unwrap();

        let gguf = MultiShardGguf::open_mmap(&[tmp.clone()], false).unwrap();
        let mut eng = AsyncNvmeEngramEngine::from_gguf(&gguf, 2, 16)
            .unwrap()
            .expect("engram must exist");
        assert_eq!(eng.shards.len(), 1);
        assert_eq!(eng.shards[0].row_bytes, 72);

        // Pick a history that yields row 56 (cross-sector boundary) or check exact decoded rows against reference
        let hist = [10u32, 20, 30];
        let mut out_cold = vec![0.0f32; 2 * PLE_ROW_DIM];
        let p1 = eng.begin_prefetch_batch(&hist, 1, &mut out_cold).unwrap();
        assert_eq!(eng.cache_hits, 0);
        eng.finish_prefetch_batch(p1, &mut out_cold).unwrap();

        let mut out_warm = vec![0.0f32; 2 * PLE_ROW_DIM];
        let p2 = eng.begin_prefetch_batch(&hist, 1, &mut out_warm).unwrap();
        assert_eq!(eng.cache_hits, 2);
        eng.finish_prefetch_batch(p2, &mut out_warm).unwrap();
        assert_eq!(out_cold, out_warm);

        // Verify reference match directly for every fetched row
        let mut ref_bf16 = [0u16; PLE_ROW_DIM];
        for h in 0..2 {
            let hash = mix_ngram_hash(if h == 0 { 20 } else { 10 }, if h == 0 { 30 } else { 20 }, if h == 0 { 0 } else { 30 }, h as u64);
            let global_row = (eng.head_offsets[h] + (hash % eng.head_vocab_sizes[h])) as usize;
            dequant_row_iq4_nl_to_bf16(&payload[global_row * row_bytes..(global_row + 1) * row_bytes], &mut ref_bf16);
            for i in 0..PLE_ROW_DIM {
                assert_eq!(out_cold[h * PLE_ROW_DIM + i].to_bits(), bf16_to_f32(ref_bf16[i]).to_bits());
            }
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_engram_multi_slot_and_par_finish_parity() {
        let tmp = std::env::temp_dir().join(format!(
            "triforge_engram_ms_par_{}.bin",
            std::process::id()
        ));
        let num_rows = 64usize;
        let mut raw = vec![0u8; num_rows * PLE_ROW_DIM];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = (((i * 37 + 13) % 63) + 1) as u8;
        }
        std::fs::write(&tmp, &raw).expect("write temp shard");
        let desc = EngramShardDescriptor {
            nvme_file_idx: 0,
            base_byte_offset: 0,
            start_global_row: 0,
            num_rows,
            format: EngramRowFormat::Fp8E4M3,
            row_bytes: PLE_ROW_DIM,
        };
        let make_eng = || -> AsyncNvmeEngramEngine {
            let reader = DirectNvmeIocpReader::open_shards(&[&tmp]).expect("open iocp");
            AsyncNvmeEngramEngine {
                reader,
                shards: vec![desc],
                rows_per_shard: num_rows,
                total_heads: 16,
                head_offsets: vec![0; 16],
                head_vocab_sizes: vec![num_rows as u64; 16],
                layer_multipliers: vec![],
                eos_token_id: QWEN4_EOS_TOKEN_ID,
                weight_scale: 0.25,
                cache: vec![CacheSlot { key: u64::MAX, values_bf16: [0; PLE_ROW_DIM] }; 128],
                cache_mask: 31,
                cache_victims: vec![0u8; 32],
                scratch_4k: Aligned4KBuffer::new(64 * 4096).expect("alloc 4k"),
                iocp_ws: IocpScatterWorkspace::new(64),
                in_flight_iocp: 0,
                scratch_misses: Vec::with_capacity(256),
                scratch_sector_reqs: Vec::with_capacity(64),
                scratch_staged: Vec::with_capacity(256),
                dedup_keys: vec![0u64; SECTOR_DEDUP_CAP],
                dedup_vals: vec![0u32; SECTOR_DEDUP_CAP],
                dedup_gens: vec![0u32; SECTOR_DEDUP_CAP],
                dedup_gen: 0,
                cache_hits: 0,
                nvme_fetches: 0,
                dedup_saved_reads: 0,
            }
        };
        let h_dim = 16 * PLE_ROW_DIM;
        let h0 = [1u32, 2, 3];
        let h1 = [4u32, 5, 6];
        let h2 = [1u32, 2, 3]; // duplicate of h0 to verify cross-slot dedup
        let h3 = [7u32, 8, 9];
        let h4 = [10u32, 11, 12];
        let h5 = [13u32, 14, 15];
        let h6 = [16u32, 17, 18];
        let h7 = [19u32, 20, 21];
        let h8 = [22u32, 23, 24];
        let slot_hists: Vec<&[u32]> = vec![&h0, &h1, &h2, &h3, &h4, &h5, &h6, &h7, &h8]; // 9*16 = 144 misses >= 128

        let mut eng_seq = make_eng();
        let mut out_seq = vec![0.0f32; slot_hists.len() * h_dim];
        for (s, &h) in slot_hists.iter().enumerate() {
            eng_seq
                .lookup_ple_embedding(h, &mut out_seq[s * h_dim..(s + 1) * h_dim])
                .expect("seq lookup");
        }

        let pool = Zen5SpinPool::new(4, false);
        let mut eng_ms = make_eng();
        let mut out_ms = vec![0.0f32; slot_hists.len() * h_dim];
        let pend = eng_ms
            .begin_prefetch_multi_slot(&slot_hists, &mut out_ms)
            .expect("begin_prefetch_multi_slot");
        eng_ms
            .finish_prefetch_batch_par(pend, &mut out_ms, &pool)
            .expect("finish_prefetch_batch_par");

        assert_eq!(out_seq.len(), out_ms.len());
        for (i, (&a, &b)) in out_seq.iter().zip(&out_ms).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch at elem {i}: {a} vs {b}");
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_engram_unequal_shard_row_lookup_exact() {
        let tmp0 = std::env::temp_dir().join(format!("triforge_eng_sh0_{}.bin", std::process::id()));
        let tmp1 = std::env::temp_dir().join(format!("triforge_eng_sh1_{}.bin", std::process::id()));
        // Shard 0: 5 rows filled with FP8 1.0 (0x38); Shard 1: 2 rows filled with FP8 0.5 (0x30) and 2.0 (0x40)
        std::fs::write(&tmp0, vec![0x38u8; 5 * PLE_ROW_DIM]).unwrap();
        let mut s1 = vec![0x30u8; 2 * PLE_ROW_DIM];
        s1[PLE_ROW_DIM..2 * PLE_ROW_DIM].fill(0x40u8);
        std::fs::write(&tmp1, &s1).unwrap();

        let reader = DirectNvmeIocpReader::open_shards(&[tmp0.as_path(), tmp1.as_path()]).unwrap();
        let mut eng = AsyncNvmeEngramEngine {
            reader,
            shards: vec![
                EngramShardDescriptor {
                    nvme_file_idx: 0,
                    base_byte_offset: 0,
                    start_global_row: 0,
                    num_rows: 5,
                    format: EngramRowFormat::Fp8E4M3,
                    row_bytes: PLE_ROW_DIM,
                },
                EngramShardDescriptor {
                    nvme_file_idx: 1,
                    base_byte_offset: 0,
                    start_global_row: 5,
                    num_rows: 2,
                    format: EngramRowFormat::Fp8E4M3,
                    row_bytes: PLE_ROW_DIM,
                },
            ],
            total_heads: 2,
            rows_per_shard: 5,
            weight_scale: 1.0,
            // Force head 0 -> global_row 5 (shard 1 local_row 0 -> 0.5) and head 1 -> global_row 6 (shard 1 local_row 1 -> 2.0)
            head_offsets: vec![5, 6],
            head_vocab_sizes: vec![1, 1],
            layer_multipliers: vec![],
            eos_token_id: QWEN4_EOS_TOKEN_ID,
            cache_mask: 31,
            cache: vec![
                CacheSlot {
                    key: u64::MAX,
                    values_bf16: [0; PLE_ROW_DIM],
                };
                128
            ],
            cache_victims: vec![0u8; 32],
            scratch_4k: Aligned4KBuffer::new(8 * 4096).unwrap(),
            iocp_ws: IocpScatterWorkspace::new(8),
            in_flight_iocp: 0,
            scratch_misses: Vec::with_capacity(8),
            scratch_sector_reqs: Vec::with_capacity(8),
            scratch_staged: Vec::with_capacity(8),
            dedup_keys: vec![0u64; SECTOR_DEDUP_CAP],
            dedup_vals: vec![0u32; SECTOR_DEDUP_CAP],
            dedup_gens: vec![0u32; SECTOR_DEDUP_CAP],
            dedup_gen: 0,
            cache_hits: 0,
            nvme_fetches: 0,
            dedup_saved_reads: 0,
        };
        let mut out = vec![0.0f32; 2 * PLE_ROW_DIM];
        eng.lookup_ple_embedding(&[1, 2, 3], &mut out).unwrap();
        assert!((out[0] - 0.5).abs() < 1e-6, "head 0 global_row 5 must map to shard 1 row 0");
        assert!((out[PLE_ROW_DIM] - 2.0).abs() < 1e-6, "head 1 global_row 6 must map to shard 1 row 1");

        let _ = std::fs::remove_file(&tmp0);
        let _ = std::fs::remove_file(&tmp1);
    }

    #[test]
    fn test_engram_4way_cache_and_multi_wave_qd_sort() {
        let tmp = std::env::temp_dir().join(format!("triforge_eng_qd_{}.bin", std::process::id()));
        // 300 distinct 4 KiB-separated sectors so `scratch_sector_reqs.len() > ENGRAM_IOCP_WAVE_MAX (256)`
        let n_sectors = 300usize;
        let mut raw = vec![0u8; n_sectors * 4096];
        for s in 0..n_sectors {
            let val = if (s & 1) == 0 { 0x38u8 } else { 0x40u8 }; // 1.0 or 2.0
            raw[s * 4096..s * 4096 + PLE_ROW_DIM].fill(val);
        }
        std::fs::write(&tmp, &raw).unwrap();

        let reader = DirectNvmeIocpReader::open_shards(&[tmp.as_path()]).unwrap();
        let mut eng = AsyncNvmeEngramEngine {
            reader,
            shards: vec![EngramShardDescriptor {
                nvme_file_idx: 0,
                base_byte_offset: 0,
                start_global_row: 0,
                num_rows: n_sectors,
                format: EngramRowFormat::Fp8E4M3,
                row_bytes: 4096,
            }],
            total_heads: 1,
            rows_per_shard: n_sectors,
            weight_scale: 1.0,
            head_offsets: vec![],
            head_vocab_sizes: vec![],
            layer_multipliers: vec![],
            eos_token_id: QWEN4_EOS_TOKEN_ID,
            cache_mask: 31,
            cache: vec![CacheSlot { key: u64::MAX, values_bf16: [0; PLE_ROW_DIM] }; 128],
            cache_victims: vec![0u8; 32],
            scratch_4k: Aligned4KBuffer::new(4 * 4096).unwrap(),
            iocp_ws: IocpScatterWorkspace::new(16),
            in_flight_iocp: 0,
            scratch_misses: Vec::with_capacity(n_sectors),
            scratch_sector_reqs: Vec::with_capacity(n_sectors),
            scratch_staged: Vec::with_capacity(n_sectors),
            dedup_keys: vec![0u64; SECTOR_DEDUP_CAP],
            dedup_vals: vec![0u32; SECTOR_DEDUP_CAP],
            dedup_gens: vec![0u32; SECTOR_DEDUP_CAP],
            dedup_gen: 0,
            cache_hits: 0,
            nvme_fetches: 0,
            dedup_saved_reads: 0,
        };
        // Queue all 300 sectors in reverse order to exercise sorting, remapping & 2-wave QD bounding
        eng.reset_sector_dedup();
        for i in 0..n_sectors {
            let s = n_sectors - 1 - i;
            let req_slot = eng.intern_sector(0, (s * 4096) as u64);
            eng.scratch_misses.push(PendingPleMiss {
                token_idx: i,
                head: 0,
                cache_key: s as u64,
                slot_idx: (s & 31) * ENGRAM_CACHE_WAYS,
                shard_id: 0,
                in_sector_off: 0,
                req_slot,
                req_slot_hi: usize::MAX,
            });
        }
        let mut out = vec![0.0f32; n_sectors * PLE_ROW_DIM];
        let pending = eng.submit_queued_sectors().unwrap();
        assert_eq!(pending.pending_iocp as usize, ENGRAM_IOCP_WAVE_MAX);
        eng.finish_prefetch_batch(pending, &mut out).unwrap();
        for i in 0..n_sectors {
            let s = n_sectors - 1 - i;
            let expect = if (s & 1) == 0 { 1.0f32 } else { 2.0f32 };
            assert!((out[i * PLE_ROW_DIM] - expect).abs() < 1e-6, "wave mismatch at idx={i} sector={s}");
        }
        // Verify 4-way set-associative cache holds 4 colliding keys in the same set simultaneously
        let set0 = 0usize;
        for k in 1..=4u64 {
            eng.insert_cache_4way(set0, 1000 + k, [0x3f80u16; PLE_ROW_DIM]);
        }
        for k in 1..=4u64 {
            assert!(
                (0..4).any(|w| eng.cache[set0 + w].key == 1000 + k),
                "4-way cache must retain colliding key {}", 1000 + k
            );
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
