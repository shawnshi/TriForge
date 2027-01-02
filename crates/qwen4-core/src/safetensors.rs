//! 零拷贝多片 `.safetensors` 映射与 Unsloth `bitsandbytes` NF4 (`quant_state.bitsandbytes__nf4`) 元数据解析器。
//!
//! 解决原生 Transformers 报错的核心原因：
//! Unsloth 预量化的 `Qwen4-35B-A3B-unsloth-bnb-4bit` 将每层 256 个专家的 `mlp.experts.gate_up_proj` 与 `down_proj`
//! 打包为扁平 `U8` 字节流，并在伴生张量 `.absmax`、`.quant_map`、`.nested_absmax`、`.nested_quant_map` 及
//! `.quant_state.bitsandbytes__nf4`（JSON 字节串张量）中记录真实三维形状 `[256, 2048, 1024]` / `[256, 512, 2048]` 与 `offset`。
//! 本加载器直接从 mmap 页零拷贝重建该三维专家栈，并自动排除 20.5 GB `ple.ple_embedding.ngram_embedding.shard_*`
//! 的全量内存驻留，将其转交 `AsyncNvmeEngramEngine` 走无缓冲 NVMe IOCP 直读。

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use qwen4_hal_win32::ReadOnlyMmap;
use qwen4_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDtype {
    BF16,
    F16,
    F32,
    F8E4M3,
    U8,
    I64,
    Other,
}

impl TensorDtype {
    pub fn parse(s: &str) -> Self {
        match s {
            "BF16" => Self::BF16,
            "F16" => Self::F16,
            "F32" => Self::F32,
            "F8_E4M3" => Self::F8E4M3,
            "U8" => Self::U8,
            "I64" => Self::I64,
            _ => Self::Other,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub shard_idx: usize,
    pub shard_file_path: PathBuf,
    /// 该张量原始数据在分片文件内的绝对字节偏移（8 + header_len + data_offsets[0]）
    pub file_byte_offset: u64,
    pub byte_len: usize,
    pub dtype: TensorDtype,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct BnbNf4Metadata {
    pub blocksize: usize,
    pub shape: Vec<usize>,
    pub nested_blocksize: usize,
    pub nested_offset: f32,
    pub quant_type: String,
}

impl BnbNf4Metadata {
    pub fn from_json(v: &Value) -> Self {
        let shape = v
            .get("shape")
            .and_then(|x| x.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| item.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();
        Self {
            blocksize: v.get_usize("blocksize", 64),
            shape,
            nested_blocksize: v.get_usize("nested_blocksize", 256),
            nested_offset: v.get_f32("nested_offset", 0.0),
            quant_type: v.get_string("quant_type", "nf4"),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ShardCompletenessReport {
    pub total_shards: usize,
    pub present_shards: usize,
    pub missing_shards: Vec<String>,
    pub present_files: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct VisionMountReport {
    pub mounted: bool,
    pub already_mounted: bool,
    pub layers_detected: usize,
    pub tensors_prefetched: usize,
    pub mapped_bytes: usize,
}

pub struct MultiShardSafetensors {
    shards: Vec<Arc<ReadOnlyMmap>>,
    shard_paths: Vec<PathBuf>,
    tensors: HashMap<String, TensorEntry>,
    vision_prefetched: bool,
}

impl MultiShardSafetensors {
    fn validate_relative_shard_name(rel: &str) -> Result<(), String> {
        let p = Path::new(rel);
        if p.is_absolute() || rel.starts_with('\\') || rel.starts_with('/') {
            return Err(format!("非法 Safetensors 分片路径（禁止绝对或 UNC 路径）: {rel}"));
        }
        for comp in p.components() {
            if !matches!(comp, std::path::Component::Normal(_)) {
                return Err(format!("非法 Safetensors 分片相对路径（含路径穿越）: {rel}"));
            }
        }
        Ok(())
    }

    fn list_expected_shards(model_dir: &Path) -> Result<Vec<String>, String> {
        let index_path = model_dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let txt = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("读取索引文件失败: {e}"))?;
            let idx_val =
                qwen4_json::parse_str(&txt).map_err(|e| format!("解析索引 JSON 失败: {e}"))?;
            let mut unique: Vec<String> = idx_val
                .get("weight_map")
                .and_then(|v| v.as_object())
                .map(|m| {
                    m.values()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            unique.sort();
            unique.dedup();
            for rel in &unique {
                Self::validate_relative_shard_name(rel)?;
            }
            Ok(unique)
        } else {
            Ok(vec!["model.safetensors".to_string()])
        }
    }

    /// 检查本地 Safetensors 分片完整性（识别未下载完成的缺失分片）
    pub fn inspect_dir_completeness(model_dir: &Path) -> Result<ShardCompletenessReport, String> {
        let expected = Self::list_expected_shards(model_dir)?;
        let mut present_files = Vec::new();
        let mut missing_shards = Vec::new();
        for rel in &expected {
            if model_dir.join(rel).is_file() {
                present_files.push(rel.clone());
            } else {
                missing_shards.push(rel.clone());
            }
        }
        Ok(ShardCompletenessReport {
            total_shards: expected.len(),
            present_shards: present_files.len(),
            missing_shards,
            present_files,
        })
    }

    /// 打开模型目录（要求全部分片齐备；支持多片 `model.safetensors.index.json` 或单片 `model.safetensors`）。
    /// `skip_vision`: 若设为 true，自动跳过 `visual.*` / `model.visual.*` 分片的页面预取，再省 ~0.9 GB RAM。
    pub fn open_dir(model_dir: &Path, skip_vision: bool) -> Result<Self, String> {
        let report = Self::inspect_dir_completeness(model_dir)?;
        if !report.missing_shards.is_empty() {
            let first = report.missing_shards.first().cloned().unwrap_or_default();
            let last = report.missing_shards.last().cloned().unwrap_or_default();
            return Err(format!(
                "Safetensors 权重分片不完整：仅存在 {}/{} 个分片，缺失 {} 个分片 ({} .. {})；请执行 `hf download unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit --local-dir \"{}\"` 补全后重试。",
                report.present_shards,
                report.total_shards,
                report.missing_shards.len(),
                first,
                last,
                model_dir.display()
            ));
        }
        Self::open_shard_list(model_dir, &report.present_files, skip_vision)
    }

    /// 映射磁盘上当前已就绪的 Safetensors 分片并同步返回分片完整性报告（用于部分分片下的 ViT / Engram 实机核验）
    pub fn open_dir_available_shards(
        model_dir: &Path,
        skip_vision: bool,
    ) -> Result<(Self, ShardCompletenessReport), String> {
        let report = Self::inspect_dir_completeness(model_dir)?;
        if report.present_files.is_empty() {
            return Err(format!("目录 {} 下未找到任何 .safetensors 分片", model_dir.display()));
        }
        let st = Self::open_shard_list(model_dir, &report.present_files, skip_vision)?;
        Ok((st, report))
    }

    fn open_shard_list(
        model_dir: &Path,
        shard_rel_names: &[String],
        skip_vision: bool,
    ) -> Result<Self, String> {

        let mut shards = Vec::with_capacity(shard_rel_names.len());
        let mut shard_paths = Vec::with_capacity(shard_rel_names.len());
        let mut tensors = HashMap::new();

        for (s_idx, rel_name) in shard_rel_names.iter().enumerate() {
            let full_path = model_dir.join(rel_name);
            let mmap = ReadOnlyMmap::open(&full_path)
                .map_err(|e| format!("映射分片 {} 失败: {e}", full_path.display()))?;
            let bytes = mmap.as_slice();
            if bytes.len() < 8 {
                return Err(format!("分片 {} 长度非法 (<8B)", full_path.display()));
            }
            let raw_hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let header_len = usize::try_from(raw_hdr_len)
                .map_err(|_| format!("分片 {} header 长度溢出", full_path.display()))?;
            let data_base = 8usize
                .checked_add(header_len)
                .filter(|&end| end <= bytes.len())
                .ok_or_else(|| format!("分片 {} header 越界", full_path.display()))?;
            let header_json = qwen4_json::parse_slice(&bytes[8..data_base])
                .map_err(|e| format!("解析分片 {} header JSON 失败: {e}", rel_name))?;

            if let Some(obj) = header_json.as_object() {
                for (t_name, meta) in obj {
                    if t_name == "__metadata__" {
                        continue;
                    }
                    let dtype_str = meta.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
                    let shape: Vec<usize> = meta
                        .get("shape")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.as_u64().and_then(|n| usize::try_from(n).ok()))
                                .collect()
                        })
                        .unwrap_or_default();
                    let offsets = meta.get("data_offsets").and_then(|v| v.as_array());
                    if let Some(offs) = offsets {
                        if offs.len() == 2 {
                            let start_u64 = offs[0]
                                .as_u64()
                                .ok_or_else(|| format!("张量 `{t_name}` start offset 非法"))?;
                            let end_u64 = offs[1]
                                .as_u64()
                                .ok_or_else(|| format!("张量 `{t_name}` end offset 非法"))?;
                            let start = usize::try_from(start_u64)
                                .map_err(|_| format!("张量 `{t_name}` start offset 溢出"))?;
                            let end = usize::try_from(end_u64)
                                .map_err(|_| format!("张量 `{t_name}` end offset 溢出"))?;
                            if end < start {
                                return Err(format!(
                                    "张量 `{t_name}` data_offsets 反转 ({start} > {end})"
                                ));
                            }
                            let abs_start = data_base
                                .checked_add(start)
                                .ok_or_else(|| format!("张量 `{t_name}` 文件偏移溢出"))?;
                            let abs_end = data_base
                                .checked_add(end)
                                .filter(|&e| e <= bytes.len())
                                .ok_or_else(|| {
                                    format!("张量 `{t_name}` data_offsets 超出分片文件边界")
                                })?;
                            let abs_offset = abs_start as u64;
                            let len = abs_end - abs_start;

                            // 关键内存纪律：绝不对 19.1 GB ngram_embedding、17.0 GB 路由专家及大型 BF16 稠密矩阵做启动全量预读；
                            // 仅预读轻量级元数据/缩放向量 (<= 4 MiB)，由后续按需映射与 WorkingSet 修剪稳住 32 GB 物理水位。
                            let is_engram = t_name.contains("ngram_embedding");
                            let is_expert = t_name.contains("experts.");
                            let is_vision = t_name.contains("visual");
                            if !is_engram
                                && !is_expert
                                && !(skip_vision && is_vision)
                                && len <= 4 * 1024 * 1024
                            {
                                mmap.prefetch_range(abs_start, len);
                            }

                            tensors.insert(
                                t_name.clone(),
                                TensorEntry {
                                    shard_idx: s_idx,
                                    shard_file_path: full_path.clone(),
                                    file_byte_offset: abs_offset,
                                    byte_len: len,
                                    dtype: TensorDtype::parse(dtype_str),
                                    shape,
                                },
                            );
                        }
                    }
                }
            }
            shard_paths.push(full_path);
            shards.push(Arc::new(mmap));
        }

        let has_vision_tensors = tensors.keys().any(|k| k.contains("visual"));
        Ok(Self {
            shards,
            shard_paths,
            tensors,
            vision_prefetched: !skip_vision && has_vision_tensors,
        })
    }

    pub fn is_vision_mounted(&self) -> bool {
        self.vision_prefetched
    }

    /// 在 `--no-vision` 默认省内存模式下，当图像请求到达时按需流式映射 27 层 ViT 编码器权重
    pub fn mount_vision_on_demand(&mut self) -> VisionMountReport {
        let mut vision_items: Vec<(&String, &TensorEntry)> = self
            .tensors
            .iter()
            .filter(|(name, _)| name.contains("visual"))
            .collect();
        if vision_items.is_empty() {
            return VisionMountReport::default();
        }
        vision_items.sort_by(|a, b| a.0.cmp(b.0));

        let mut layer_ids = std::collections::BTreeSet::new();
        let mut total_bytes = 0usize;
        for (name, entry) in &vision_items {
            total_bytes += entry.byte_len;
            if let Some(idx) = extract_vit_layer_index(name) {
                layer_ids.insert(idx);
            }
            if !self.vision_prefetched {
                self.shards[entry.shard_idx]
                    .prefetch_range(entry.file_byte_offset as usize, entry.byte_len);
            }
        }
        let already = self.vision_prefetched;
        self.vision_prefetched = true;
        VisionMountReport {
            mounted: true,
            already_mounted: already,
            layers_detected: layer_ids.len(),
            tensors_prefetched: vision_items.len(),
            mapped_bytes: total_bytes,
        }
    }

    #[inline]
    pub fn get_entry(&self, name: &str) -> Option<&TensorEntry> {
        self.tensors.get(name)
    }

    #[inline]
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let entry = self.tensors.get(name)?;
        let shard = self.shards.get(entry.shard_idx)?.as_slice();
        let start = usize::try_from(entry.file_byte_offset).ok()?;
        let end = start.checked_add(entry.byte_len)?;
        shard.get(start..end)
    }

    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    pub fn shard_mmaps(&self) -> &[Arc<ReadOnlyMmap>] {
        &self.shards
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    /// 解析 Unsloth `bitsandbytes` NF4 伴生 `.quant_state.bitsandbytes__nf4` JSON 张量
    pub fn parse_bnb_nf4_metadata(&self, base_tensor_name: &str) -> Result<BnbNf4Metadata, String> {
        let meta_key = format!("{base_tensor_name}.quant_state.bitsandbytes__nf4");
        let raw_u8 = self
            .tensor_bytes(&meta_key)
            .ok_or_else(|| format!("缺少 NF4 quant_state 张量: {meta_key}"))?;
        let val = qwen4_json::parse_slice(raw_u8)
            .map_err(|e| format!("解析 {meta_key} JSON 失败: {e}"))?;
        Ok(BnbNf4Metadata::from_json(&val))
    }
}

fn extract_vit_layer_index(name: &str) -> Option<usize> {
    for marker in ["blocks.", "layers."] {
        if let Some(pos) = name.find(marker) {
            let rest = &name[pos + marker.len()..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(idx) = digits.parse::<usize>() {
                return Some(idx);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_on_demand_vit_mount_from_synthetic_safetensors() {
        let dir = std::env::temp_dir().join(format!("triforge_vit_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 构造包含 1 个文本张量 + 27 层 ViT 张量的真实最小 Safetensors 文件
        let mut header_entries = Vec::new();
        let mut offset = 0usize;
        let tensor_bytes = 64usize;
        header_entries.push(format!(
            "\"model.embed_tokens.weight\":{{\"dtype\":\"BF16\",\"shape\":[32],\"data_offsets\":[{},{}]}}",
            offset,
            offset + tensor_bytes
        ));
        offset += tensor_bytes;
        for l in 0..27 {
            header_entries.push(format!(
                "\"model.visual.blocks.{l}.attn.qkv.weight\":{{\"dtype\":\"BF16\",\"shape\":[32],\"data_offsets\":[{},{}]}}",
                offset,
                offset + tensor_bytes
            ));
            offset += tensor_bytes;
        }
        let header_str = format!("{{{}}}", header_entries.join(","));
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(header_str.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(header_str.as_bytes());
        file_bytes.resize(8 + header_str.len() + offset, 0u8);
        std::fs::write(dir.join("model.safetensors"), &file_bytes).unwrap();

        let mut st = MultiShardSafetensors::open_dir(&dir, true).unwrap();
        assert!(!st.is_vision_mounted());

        let rep = st.mount_vision_on_demand();
        assert!(rep.mounted);
        assert!(!rep.already_mounted);
        assert_eq!(rep.layers_detected, 27);
        assert_eq!(rep.tensors_prefetched, 27);
        assert_eq!(rep.mapped_bytes, 27 * tensor_bytes);
        assert!(st.is_vision_mounted());

        let rep2 = st.mount_vision_on_demand();
        assert!(rep2.already_mounted);

        drop(st);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_safetensors_rejects_inverted_or_oob_offsets_and_path_traversal() {
        let dir = std::env::temp_dir().join(format!("triforge_st_sec_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Out-of-bounds tensor data_offsets must return Err rather than panicking
        let bad_hdr = "{\"t\":{\"dtype\":\"BF16\",\"shape\":[16],\"data_offsets\":[0,999999]}}";
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(bad_hdr.len() as u64).to_le_bytes());
        bytes.extend_from_slice(bad_hdr.as_bytes());
        bytes.resize(8 + bad_hdr.len() + 32, 0u8);
        std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
        assert!(MultiShardSafetensors::open_dir(&dir, true).is_err());

        // 2. Path traversal in model.safetensors.index.json weight_map must be rejected
        let _ = std::fs::remove_file(dir.join("model.safetensors"));
        let bad_idx = "{\"weight_map\":{\"a\":\"../outside.safetensors\"}}";
        std::fs::write(dir.join("model.safetensors.index.json"), bad_idx).unwrap();
        assert!(MultiShardSafetensors::open_dir(&dir, true).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
