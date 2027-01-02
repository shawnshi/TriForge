//! 纯 Rust 零依赖 GGUF v2/v3 解析器、多分片自动发现与张量勘测器。
//!
//! 设计要点：
//! 1. **零外部依赖**：仅用标准库 `BufReader` + `qwen4_hal_win32::ReadOnlyMmap` + `qwen4_json`。
//! 2. **流式头部解析**：仅读取 header 字节（兼容数 MB 的 `--header-only` HTTP Range 探测包与完整 25 GB 分片）。
//! 3. **大数组快跳**：`load_large_arrays = false` 时对 `len > 1024` 的元数据数组（如 248K 词表）仅记录 `ArraySummary`，避免无意义分配。
//! 4. **Engram 隔离**：`open_mmap` 映射时跳过 `per_layer_token_embd` / `engram` 分片预取，交由后续 IOCP 无缓冲直读。

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use qwen4_hal_win32::ReadOnlyMmap;
use qwen4_json::{json, ToJson, Value};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
const LARGE_ARRAY_THRESHOLD: u64 = 1024;
const MAX_STRING_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
    Tq1_0,
    Tq2_0,
    Mxfp4,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            34 => Self::Tq1_0,
            35 => Self::Tq2_0,
            39 => Self::Mxfp4,
            other => Self::Unknown(other),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq1S => "IQ1_S",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq3S => "IQ3_S",
            Self::Iq2S => "IQ2_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::Iq1M => "IQ1_M",
            Self::Bf16 => "BF16",
            Self::Tq1_0 => "TQ1_0",
            Self::Tq2_0 => "TQ2_0",
            Self::Mxfp4 => "MXFP4",
            Self::Unknown(_) => "UNKNOWN",
        }
    }

    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 | Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::F64 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 | Self::Iq4Nl | Self::Mxfp4 => 32,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq3Xxs
            | Self::Iq1S
            | Self::Iq3S
            | Self::Iq2S
            | Self::Iq4Xs
            | Self::Iq1M
            | Self::Tq1_0
            | Self::Tq2_0 => 256,
            Self::Unknown(_) => 0,
        }
    }

    pub fn type_size(&self) -> usize {
        match self {
            Self::I8 => 1,
            Self::F16 | Self::Bf16 | Self::I16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 | Self::F64 => 8,
            Self::Mxfp4 => 17,
            Self::Q4_0 | Self::Iq4Nl => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Iq1S => 50,
            Self::Tq1_0 => 54,
            Self::Iq1M => 56,
            Self::Iq2Xxs | Self::Tq2_0 => 66,
            Self::Iq2Xs => 74,
            Self::Iq2S => 82,
            Self::Q2K => 84,
            Self::Iq3Xxs => 98,
            Self::Q3K | Self::Iq3S => 110,
            Self::Iq4Xs => 136,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::Unknown(_) => 0,
        }
    }

    pub fn tensor_byte_len(&self, dims: &[u64]) -> Option<u64> {
        let bs = self.block_size() as u64;
        let ts = self.type_size() as u64;
        if bs == 0 || ts == 0 {
            return None;
        }
        if dims.is_empty() {
            return Some(0);
        }
        if dims[0] % bs != 0 {
            return None;
        }
        let mut n_elems = 1u64;
        for &d in dims {
            n_elems = n_elems.checked_mul(d)?;
        }
        (n_elems / bs).checked_mul(ts)
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    ArraySummary { elem_type: u32, len: u64 },
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(*v as u64),
            Self::I8(v) if *v >= 0 => Some(*v as u64),
            Self::U16(v) => Some(*v as u64),
            Self::I16(v) if *v >= 0 => Some(*v as u64),
            Self::U32(v) => Some(*v as u64),
            Self::I32(v) if *v >= 0 => Some(*v as u64),
            Self::U64(v) => Some(*v),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            Self::U32(v) => Some(*v as f32),
            Self::I32(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn to_summary_string(&self) -> String {
        match self {
            Self::U8(v) => v.to_string(),
            Self::I8(v) => v.to_string(),
            Self::U16(v) => v.to_string(),
            Self::I16(v) => v.to_string(),
            Self::U32(v) => v.to_string(),
            Self::I32(v) => v.to_string(),
            Self::F32(v) => format!("{v}"),
            Self::Bool(v) => v.to_string(),
            Self::String(s) => s.clone(),
            Self::Array(items) => {
                if items.len() <= 16 {
                    let parts: Vec<String> = items.iter().map(|i| i.to_summary_string()).collect();
                    format!("[{}]", parts.join(", "))
                } else {
                    format!("[len={}]", items.len())
                }
            }
            Self::ArraySummary { elem_type, len } => {
                format!("[type={elem_type}, len={len}]")
            }
            Self::U64(v) => v.to_string(),
            Self::I64(v) => v.to_string(),
            Self::F64(v) => format!("{v}"),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GgufMetadata {
    pub kv: BTreeMap<String, GgufValue>,
}

impl GgufMetadata {
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.kv.get(key).and_then(|v| v.as_str())
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.kv.get(key).and_then(|v| v.as_u64())
    }

    pub fn get_usize(&self, key: &str) -> Option<usize> {
        self.get_u64(key).map(|v| v as usize)
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.kv.get(key).and_then(|v| v.as_f32())
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.kv.get(key).and_then(|v| v.as_bool())
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub relative_offset: u64,
    pub file_byte_offset: u64,
    pub byte_len: u64,
    pub shard_idx: usize,
    pub shard_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct GgufShardInfo {
    pub path: PathBuf,
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub file_size_bytes: u64,
    pub metadata: GgufMetadata,
}

pub struct MultiShardGguf {
    pub shards: Vec<GgufShardInfo>,
    pub tensors: Vec<GgufTensorInfo>,
    tensor_index: BTreeMap<String, usize>,
    mmaps: Vec<Option<Arc<ReadOnlyMmap>>>,
}

#[derive(Debug, Clone, Default)]
pub struct CategoryStats {
    pub tensor_count: usize,
    pub total_bytes: u64,
    pub sample_names: Vec<String>,
    pub by_type: BTreeMap<String, u64>,
}

impl ToJson for CategoryStats {
    fn to_json(&self) -> Value {
        let mut type_map = qwen4_json::Map::new();
        for (k, &v) in &self.by_type {
            type_map.insert(k.clone(), Value::UInt(v));
        }
        json!({
            "tensor_count": self.tensor_count,
            "total_bytes": self.total_bytes,
            "total_gib": ((self.total_bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 1000.0).round() / 1000.0,
            "sample_names": self.sample_names,
            "by_type": Value::Object(type_map),
        })
    }
}

#[derive(Debug, Clone)]
pub struct GgufInspectionReport {
    pub shard_files: Vec<String>,
    pub gguf_version: u32,
    pub total_tensors: usize,
    pub total_payload_bytes: u64,
    pub architecture: String,
    pub model_name: String,
    pub arch_metadata: BTreeMap<String, String>,
    pub categories: BTreeMap<String, CategoryStats>,
    pub by_type: BTreeMap<String, (usize, u64)>,
    pub layer_type_summary: BTreeMap<usize, BTreeMap<String, u64>>,
}

impl ToJson for GgufInspectionReport {
    fn to_json(&self) -> Value {
        let mut arch_map = qwen4_json::Map::new();
        for (k, v) in &self.arch_metadata {
            arch_map.insert(k.clone(), Value::String(v.clone()));
        }
        let mut cat_map = qwen4_json::Map::new();
        for (k, v) in &self.categories {
            cat_map.insert(k.clone(), v.to_json());
        }
        let mut type_map = qwen4_json::Map::new();
        for (k, &(cnt, bytes)) in &self.by_type {
            type_map.insert(
                k.clone(),
                json!({
                    "tensor_count": cnt,
                    "total_bytes": bytes,
                    "total_gib": ((bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 1000.0).round() / 1000.0,
                }),
            );
        }
        let mut layer_map = qwen4_json::Map::new();
        for (layer_idx, tm) in &self.layer_type_summary {
            let mut inner = qwen4_json::Map::new();
            for (tk, &bytes) in tm {
                inner.insert(tk.clone(), Value::UInt(bytes));
            }
            layer_map.insert(format!("blk.{layer_idx}"), Value::Object(inner));
        }
        json!({
            "shard_files": self.shard_files,
            "gguf_version": self.gguf_version,
            "total_tensors": self.total_tensors,
            "total_payload_bytes": self.total_payload_bytes,
            "total_payload_gib": ((self.total_payload_bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 1000.0).round() / 1000.0,
            "architecture": self.architecture,
            "model_name": self.model_name,
            "arch_metadata": Value::Object(arch_map),
            "categories": Value::Object(cat_map),
            "by_type": Value::Object(type_map),
            "layer_type_summary": Value::Object(layer_map),
        })
    }
}

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_i8<R: Read>(r: &mut R) -> io::Result<i8> {
    Ok(read_u8(r)? as i8)
}

fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_i16<R: Read>(r: &mut R) -> io::Result<i16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(i16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_i64<R: Read>(r: &mut R) -> io::Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64<R: Read>(r: &mut R) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u64(r).map_err(|e| format!("读取 GGUF 字符串长度失败: {e}"))?;
    if len > MAX_STRING_BYTES {
        return Err(format!("GGUF 字符串长度异常过大: {len}"));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)
        .map_err(|e| format!("读取 GGUF 字符串内容失败 (len={len}): {e}"))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

const MAX_GGUF_ARRAY_DEPTH: usize = 8;
const MAX_GGUF_METADATA_KV: u64 = 1_000_000;
const MAX_GGUF_TENSORS: u64 = 2_000_000;

fn seek_forward_checked<R: Seek>(r: &mut R, bytes: u64, ctx: &str) -> Result<(), String> {
    let delta = i64::try_from(bytes).map_err(|_| format!("{ctx} 偏移超出 i64 上限 ({bytes})"))?;
    r.seek(SeekFrom::Current(delta))
        .map(|_| ())
        .map_err(|e| format!("{ctx} 失败 (bytes={bytes}): {e}"))
}

fn skip_gguf_scalar_array<R: Read + Seek>(
    r: &mut R,
    elem_type: u32,
    len: u64,
    depth: usize,
) -> Result<(), String> {
    if depth >= MAX_GGUF_ARRAY_DEPTH {
        return Err(format!("GGUF 嵌套数组深度超出上限 ({MAX_GGUF_ARRAY_DEPTH})"));
    }
    let fixed_size: Option<u64> = match elem_type {
        0 | 1 | 7 => Some(1), // U8, I8, Bool
        2 | 3 => Some(2),     // U16, I16
        4 | 5 | 6 => Some(4), // U32, I32, F32
        10 | 11 | 12 => Some(8), // U64, I64, F64
        _ => None,
    };
    if let Some(sz) = fixed_size {
        let bytes = len
            .checked_mul(sz)
            .ok_or_else(|| "GGUF 数组字节长度溢出".to_string())?;
        return seek_forward_checked(r, bytes, "跳过 GGUF 定长数组");
    }
    if elem_type == 8 {
        if len > 16_777_216 {
            return Err(format!("GGUF 字符串数组元素数异常过大: {len}"));
        }
        for _ in 0..len {
            let slen = read_u64(r).map_err(|e| format!("跳过 GGUF 字符串数组长度失败: {e}"))?;
            if slen > MAX_STRING_BYTES {
                return Err(format!("GGUF 数组内字符串长度异常: {slen}"));
            }
            seek_forward_checked(r, slen, "跳过 GGUF 数组内字符串")?;
        }
        return Ok(());
    }
    if len > 1_000_000 {
        return Err(format!("GGUF 嵌套数组长度过大: {len}"));
    }
    for _ in 0..len {
        let _ = read_gguf_value_depth(r, elem_type, false, depth + 1)?;
    }
    Ok(())
}

fn read_gguf_value<R: Read + Seek>(
    r: &mut R,
    vtype: u32,
    load_large_arrays: bool,
) -> Result<GgufValue, String> {
    read_gguf_value_depth(r, vtype, load_large_arrays, 0)
}

fn read_gguf_value_depth<R: Read + Seek>(
    r: &mut R,
    vtype: u32,
    load_large_arrays: bool,
    depth: usize,
) -> Result<GgufValue, String> {
    if depth >= MAX_GGUF_ARRAY_DEPTH {
        return Err(format!("GGUF 嵌套数组深度超出上限 ({MAX_GGUF_ARRAY_DEPTH})"));
    }
    match vtype {
        0 => Ok(GgufValue::U8(read_u8(r).map_err(|e| e.to_string())?)),
        1 => Ok(GgufValue::I8(read_i8(r).map_err(|e| e.to_string())?)),
        2 => Ok(GgufValue::U16(read_u16(r).map_err(|e| e.to_string())?)),
        3 => Ok(GgufValue::I16(read_i16(r).map_err(|e| e.to_string())?)),
        4 => Ok(GgufValue::U32(read_u32(r).map_err(|e| e.to_string())?)),
        5 => Ok(GgufValue::I32(read_i32(r).map_err(|e| e.to_string())?)),
        6 => Ok(GgufValue::F32(read_f32(r).map_err(|e| e.to_string())?)),
        7 => Ok(GgufValue::Bool(read_u8(r).map_err(|e| e.to_string())? != 0)),
        8 => Ok(GgufValue::String(read_gguf_string(r)?)),
        9 => {
            let elem_type = read_u32(r).map_err(|e| format!("读取 GGUF 数组元素类型失败: {e}"))?;
            let len = read_u64(r).map_err(|e| format!("读取 GGUF 数组长度失败: {e}"))?;
            if !load_large_arrays && len > LARGE_ARRAY_THRESHOLD {
                skip_gguf_scalar_array(r, elem_type, len, depth + 1)?;
                Ok(GgufValue::ArraySummary { elem_type, len })
            } else {
                if len > 16_777_216 {
                    return Err(format!("GGUF 数组长度超出加载上限: {len}"));
                }
                let mut items = Vec::with_capacity(len.min(65_536) as usize);
                for _ in 0..len {
                    items.push(read_gguf_value_depth(r, elem_type, load_large_arrays, depth + 1)?);
                }
                Ok(GgufValue::Array(items))
            }
        }
        10 => Ok(GgufValue::U64(read_u64(r).map_err(|e| e.to_string())?)),
        11 => Ok(GgufValue::I64(read_i64(r).map_err(|e| e.to_string())?)),
        12 => Ok(GgufValue::F64(read_f64(r).map_err(|e| e.to_string())?)),
        other => Err(format!("不支持的 GGUF 元数据类型 ID: {other}")),
    }
}

#[inline]
fn align_up_checked(offset: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        return Some(offset);
    }
    let rem = offset % align;
    if rem == 0 {
        Some(offset)
    } else {
        offset.checked_add(align - rem)
    }
}

fn parse_single_header(
    path: &Path,
    shard_idx: usize,
    load_large_arrays: bool,
) -> Result<(GgufShardInfo, Vec<GgufTensorInfo>), String> {
    let file = File::open(path)
        .map_err(|e| format!("打开 GGUF 文件 {} 失败: {e}", path.display()))?;
    let file_size_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut r = BufReader::with_capacity(256 * 1024, file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)
        .map_err(|e| format!("读取 {} Magic 失败: {e}", path.display()))?;
    if &magic != GGUF_MAGIC {
        return Err(format!(
            "文件 {} 不是合法 GGUF (magic={:?})",
            path.display(),
            magic
        ));
    }

    let version = read_u32(&mut r).map_err(|e| format!("读取 GGUF version 失败: {e}"))?;
    if version != 2 && version != 3 {
        return Err(format!(
            "不支持的 GGUF 版本 {version} (仅支持 v2/v3): {}",
            path.display()
        ));
    }

    let tensor_count = read_u64(&mut r).map_err(|e| format!("读取 tensor_count 失败: {e}"))?;
    let metadata_kv_count =
        read_u64(&mut r).map_err(|e| format!("读取 metadata_kv_count 失败: {e}"))?;
    if tensor_count > MAX_GGUF_TENSORS || metadata_kv_count > MAX_GGUF_METADATA_KV {
        return Err(format!(
            "GGUF 头部计数超出安全上限 (tensors={tensor_count}, kv={metadata_kv_count}): {}",
            path.display()
        ));
    }

    let mut metadata = GgufMetadata::default();
    for i in 0..metadata_kv_count {
        let key = read_gguf_string(&mut r)
            .map_err(|e| format!("读取第 {i} 个元数据键失败 ({}): {e}", path.display()))?;
        let vtype = read_u32(&mut r)
            .map_err(|e| format!("读取元数据 `{key}` 类型失败 ({}): {e}", path.display()))?;
        let val = read_gguf_value(&mut r, vtype, load_large_arrays)
            .map_err(|e| format!("读取元数据 `{key}` 值失败 ({}): {e}", path.display()))?;
        metadata.kv.insert(key, val);
    }

    let alignment = match metadata.get_u64("general.alignment") {
        Some(a) if a >= 1 && a <= (1 << 20) && a.is_power_of_two() => a,
        Some(bad) => {
            return Err(format!(
                "GGUF general.alignment 非法 ({bad}，须为 <=1MiB 的 2 的幂): {}",
                path.display()
            ));
        }
        None => GGUF_DEFAULT_ALIGNMENT,
    };

    let mut raw_tensors = Vec::with_capacity(tensor_count.min(65_536) as usize);
    for i in 0..tensor_count {
        let name = read_gguf_string(&mut r)
            .map_err(|e| format!("读取第 {i} 个张量名失败 ({}): {e}", path.display()))?;
        let n_dims = read_u32(&mut r)
            .map_err(|e| format!("读取张量 `{name}` 维度数失败: {e}"))? as usize;
        if n_dims > 8 {
            return Err(format!("张量 `{name}` 维度数异常: {n_dims}"));
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(read_u64(&mut r).map_err(|e| format!("读取张量 `{name}` 维度失败: {e}"))?);
        }
        let type_id =
            read_u32(&mut r).map_err(|e| format!("读取张量 `{name}` 量化类型失败: {e}"))?;
        let relative_offset =
            read_u64(&mut r).map_err(|e| format!("读取张量 `{name}` 偏移失败: {e}"))?;
        let ggml_type = GgmlType::from_u32(type_id);
        let byte_len = ggml_type.tensor_byte_len(&dims).ok_or_else(|| {
            format!(
                "GGUF 张量 `{name}` 量化类型不支持或尺寸溢出 (type_id={type_id}, dims={dims:?})"
            )
        })?;
        raw_tensors.push((name, dims, ggml_type, relative_offset, byte_len));
    }

    let header_end = r
        .stream_position()
        .map_err(|e| format!("获取 GGUF header 结束偏移失败: {e}"))?;
    let data_offset = align_up_checked(header_end, alignment)
        .ok_or_else(|| "GGUF data_offset 对齐溢出".to_string())?;

    let mut tensors = Vec::with_capacity(raw_tensors.len());
    for (name, dims, ggml_type, relative_offset, byte_len) in raw_tensors {
        let file_byte_offset = data_offset
            .checked_add(relative_offset)
            .ok_or_else(|| format!("GGUF 张量 `{name}` 文件偏移溢出"))?;
        tensors.push(GgufTensorInfo {
            name,
            dims,
            ggml_type,
            relative_offset,
            file_byte_offset,
            byte_len,
            shard_idx,
            shard_path: path.to_path_buf(),
        });
    }

    let shard_info = GgufShardInfo {
        path: path.to_path_buf(),
        version,
        alignment,
        data_offset,
        tensor_count,
        metadata_kv_count,
        file_size_bytes,
        metadata,
    };

    Ok((shard_info, tensors))
}

fn is_gguf_file_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".gguf") || lower.ends_with(".gguf_file")
}

/// 自动发现单文件/多片 split (`*-00001-of-0000N.gguf`) 或目录内的 GGUF 分片，并附加可选 `--ple` Sidecar。
pub fn discover_gguf_shards(
    input: &Path,
    ple_override: Option<&Path>,
) -> Result<Vec<PathBuf>, String> {
    let mut paths: Vec<PathBuf> = Vec::new();
    if input.is_dir() {
        let rd = std::fs::read_dir(input)
            .map_err(|e| format!("读取目录 {} 失败: {e}", input.display()))?;
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_file() {
                if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                    if is_gguf_file_name(fname) {
                        paths.push(p);
                    }
                }
            }
        }
        paths.sort();
        if paths.is_empty() {
            return Err(format!("目录 {} 下未找到任何 .gguf/.gguf_file 文件", input.display()));
        }
    } else if input.is_file() {
        let fname = input
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        // 检测 split GGUF 命名: `<prefix>-00001-of-00002.gguf`
        if let Some(of_pos) = fname.rfind("-of-") {
            let ext_pos = fname[of_pos + 4..]
                .find('.')
                .map(|rel| of_pos + 4 + rel)
                .unwrap_or(fname.len());
            let total_str = &fname[of_pos + 4..ext_pos];
            let ext = &fname[ext_pos..];
            let before_of = &fname[..of_pos];
            if let (Ok(total), Some(dash_pos)) = (total_str.parse::<usize>(), before_of.rfind('-'))
            {
                let idx_str = &before_of[dash_pos + 1..];
                if idx_str.chars().all(|c| c.is_ascii_digit()) && !idx_str.is_empty() && total >= 1 {
                    let prefix = &before_of[..dash_pos];
                    let width = idx_str.len().max(total_str.len());
                    let parent = input.parent().unwrap_or_else(|| Path::new("."));
                    for i in 1..=total {
                        let cand = parent.join(format!(
                            "{prefix}-{i:0width$}-of-{total:0width$}{ext}"
                        ));
                        if cand.is_file() {
                            paths.push(cand);
                        }
                    }
                }
            }
        }
        if paths.is_empty() {
            paths.push(input.to_path_buf());
        }
    } else {
        return Err(format!("目标路径不存在: {}", input.display()));
    }

    if let Some(ple) = ple_override {
        if !ple.is_file() {
            return Err(format!("指定的 --ple 文件不存在: {}", ple.display()));
        }
        let ple_buf = ple.to_path_buf();
        if !paths.iter().any(|p| p == &ple_buf) {
            paths.push(ple_buf);
        }
    }

    Ok(paths)
}

/// 发现可选的多模态视觉投影器 `mmproj-*.gguf` 文件（默认优先 `mmproj-bf16.gguf` > `f16` > `f32`）。
pub fn discover_mmproj_gguf(
    model_path: &Path,
    explicit_mmproj: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = explicit_mmproj {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    if let Ok(env_p) = std::env::var("TRIFORGE_MMPROJ_PATH") {
        let trimmed = env_p.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let base_dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent()?
    };
    let mut search_dirs: Vec<&Path> = vec![base_dir];
    if let Some(parent) = base_dir.parent() {
        search_dirs.push(parent);
    }

    let mut candidates: Vec<(u8, PathBuf)> = Vec::new();
    for dir in search_dirs {
        let Ok(rd) = std::fs::read_dir(dir) else {
            continue;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if !p.is_file() {
                continue;
            }
            let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let lower = fname.to_ascii_lowercase();
            if !lower.starts_with("mmproj") || !is_gguf_file_name(&lower) {
                continue;
            }
            if p.components()
                .any(|c| c.as_os_str().to_string_lossy().eq_ignore_ascii_case("_headers"))
            {
                continue;
            }
            let prio = if lower.contains("bf16") {
                0
            } else if lower.contains("f16") {
                1
            } else if lower.contains("f32") {
                2
            } else {
                3
            };
            candidates.push((prio, p));
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    candidates.into_iter().next().map(|(_, p)| p)
}

pub fn categorize_gguf_tensor(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase();
    if lower.contains("per_layer_token_embd")
        || lower.contains("ngram_embedding")
        || lower.contains("engram")
    {
        "engram"
    } else if lower.starts_with("mtp.") || lower.contains(".mtp.") || lower.contains("nextn") {
        "mtp"
    } else if lower.starts_with("v.") || lower.contains("vision") || lower.contains("visual") || lower.contains("mmproj") {
        "vision"
    } else if lower.contains("ffn_gate_up_exps") || lower.contains("gate_up_proj") {
        "experts_fused"
    } else if lower.contains("ffn_gate_exps") {
        "experts_gate"
    } else if lower.contains("ffn_up_exps") {
        "experts_up"
    } else if lower.contains("ffn_down_exps") {
        "experts_down"
    } else if lower.starts_with("blk.")
        || lower.starts_with("token_embd.")
        || lower.starts_with("output")
    {
        "dense_backbone"
    } else {
        "other"
    }
}

fn extract_blk_layer_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse::<usize>().ok()
}

impl MultiShardGguf {
    pub fn open_headers(paths: &[PathBuf], load_large_arrays: bool) -> Result<Self, String> {
        if paths.is_empty() {
            return Err("GGUF 分片列表为空".into());
        }
        let mut shards = Vec::with_capacity(paths.len());
        let mut tensors = Vec::new();
        let mut tensor_index = BTreeMap::new();
        let mut mmaps = Vec::with_capacity(paths.len());

        for (idx, p) in paths.iter().enumerate() {
            let (s_info, s_tensors) = parse_single_header(p, idx, load_large_arrays)?;
            shards.push(s_info);
            mmaps.push(None);
            for t in s_tensors {
                let pos = tensors.len();
                tensor_index.insert(t.name.clone(), pos);
                tensors.push(t);
            }
        }

        Ok(Self {
            shards,
            tensors,
            tensor_index,
            mmaps,
        })
    }

    pub fn open_mmap(paths: &[PathBuf], load_large_arrays: bool) -> Result<Self, String> {
        let mut gguf = Self::open_headers(paths, load_large_arrays)?;
        // 检查哪些分片为纯 Engram（跳过 mmap 以避免页缓存污染）
        let mut shard_has_non_engram = vec![false; gguf.shards.len()];
        for t in &gguf.tensors {
            if categorize_gguf_tensor(&t.name) != "engram" {
                shard_has_non_engram[t.shard_idx] = true;
            }
        }
        for (idx, shard) in gguf.shards.iter().enumerate() {
            if !shard_has_non_engram[idx] {
                continue;
            }
            let mmap = ReadOnlyMmap::open(&shard.path)
                .map_err(|e| format!("映射 GGUF 分片 {} 失败: {e}", shard.path.display()))?;
            gguf.mmaps[idx] = Some(Arc::new(mmap));
        }
        Ok(gguf)
    }

    pub fn shard_mmap(&self, shard_idx: usize) -> Option<Arc<ReadOnlyMmap>> {
        self.mmaps.get(shard_idx)?.as_ref().map(Arc::clone)
    }

    pub fn tensor_mmap_slice(
        &self,
        name: &str,
    ) -> Option<(Arc<ReadOnlyMmap>, usize, usize, &GgufTensorInfo)> {
        let info = self.get_tensor(name)?;
        let mmap = self.mmaps.get(info.shard_idx)?.as_ref()?;
        let start = info.file_byte_offset as usize;
        let len = info.byte_len as usize;
        let end = start.checked_add(len)?;
        if end > mmap.as_slice().len() {
            return None;
        }
        Some((Arc::clone(mmap), start, len, info))
    }

    pub fn architecture(&self) -> &str {
        self.metadata_str("general.architecture").unwrap_or("qwen4exp")
    }

    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        for s in &self.shards {
            if let Some(v) = s.metadata.get_str(key) {
                return Some(v);
            }
        }
        None
    }

    pub fn metadata_u64(&self, key: &str) -> Option<u64> {
        for s in &self.shards {
            if let Some(v) = s.metadata.get_u64(key) {
                return Some(v);
            }
        }
        None
    }

    pub fn metadata_usize(&self, key: &str) -> Option<usize> {
        self.metadata_u64(key).map(|v| v as usize)
    }

    pub fn metadata_f32(&self, key: &str) -> Option<f32> {
        for s in &self.shards {
            if let Some(v) = s.metadata.get_f32(key) {
                return Some(v);
            }
        }
        None
    }

    pub fn metadata_u64_vec(&self, key: &str) -> Option<Vec<u64>> {
        for s in &self.shards {
            if let Some(GgufValue::Array(items)) = s.metadata.kv.get(key) {
                let out: Vec<u64> = items.iter().filter_map(|x| x.as_u64()).collect();
                if !out.is_empty() {
                    return Some(out);
                }
            }
        }
        None
    }

    pub fn metadata_usize_vec(&self, key: &str) -> Option<Vec<usize>> {
        self.metadata_u64_vec(key)
            .map(|v| v.into_iter().map(|x| x as usize).collect())
    }

    pub fn metadata_bool_vec(&self, key: &str) -> Option<Vec<bool>> {
        for s in &self.shards {
            if let Some(GgufValue::Array(items)) = s.metadata.kv.get(key) {
                let out: Vec<bool> = items.iter().filter_map(|x| x.as_bool()).collect();
                if !out.is_empty() {
                    return Some(out);
                }
            }
        }
        None
    }

    pub fn is_gguf_model_path(path: &Path) -> bool {
        if path.is_file() {
            return path
                .file_name()
                .and_then(|s| s.to_str())
                .map(is_gguf_file_name)
                .unwrap_or(false);
        }
        if path.is_dir() {
            if path.join("model.safetensors.index.json").is_file()
                || path.join("model.safetensors").is_file()
            {
                return false;
            }
            if let Ok(rd) = std::fs::read_dir(path) {
                for ent in rd.flatten() {
                    if ent.path().is_file() {
                        if let Some(fname) = ent.file_name().to_str() {
                            if is_gguf_file_name(fname) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    /// 仅流式读取主分片 header 中的 `tokenizer.ggml.tokens` 与 `tokenizer.ggml.token_type`，
    /// 跳过 `tokenizer.ggml.merges` 等大数组，零额外内存浪费。
    pub fn load_tokenizer_vocab(&self) -> Result<(Vec<String>, Vec<i32>), String> {
        let primary = self
            .shards
            .first()
            .ok_or_else(|| "GGUF 分片列表为空".to_string())?;
        let file = File::open(&primary.path)
            .map_err(|e| format!("打开 GGUF 文件 {} 失败: {e}", primary.path.display()))?;
        let mut r = BufReader::with_capacity(256 * 1024, file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)
            .map_err(|e| format!("读取 GGUF magic 失败: {e}"))?;
        if &magic != GGUF_MAGIC {
            return Err(format!("文件 {} 不是合法 GGUF", primary.path.display()));
        }
        let version = read_u32(&mut r).map_err(|e| e.to_string())?;
        if version != 2 && version != 3 {
            return Err(format!("不支持的 GGUF 版本: {version}"));
        }
        let _tensor_count = read_u64(&mut r).map_err(|e| e.to_string())?;
        let kv_count = read_u64(&mut r).map_err(|e| e.to_string())?;

        let mut tokens: Option<Vec<String>> = None;
        let mut token_types: Option<Vec<i32>> = None;

        for _ in 0..kv_count {
            let key = read_gguf_string(&mut r)?;
            let vtype = read_u32(&mut r).map_err(|e| e.to_string())?;
            if key == "tokenizer.ggml.tokens" && vtype == 9 {
                let elem_type = read_u32(&mut r).map_err(|e| e.to_string())?;
                let len = read_u64(&mut r).map_err(|e| e.to_string())?;
                if elem_type == 8 {
                    let mut out = Vec::with_capacity(len.min(500_000) as usize);
                    for _ in 0..len {
                        out.push(read_gguf_string(&mut r)?);
                    }
                    tokens = Some(out);
                } else {
                    skip_gguf_scalar_array(&mut r, elem_type, len, 0)?;
                }
            } else if key == "tokenizer.ggml.token_type" && vtype == 9 {
                let elem_type = read_u32(&mut r).map_err(|e| e.to_string())?;
                let len = read_u64(&mut r).map_err(|e| e.to_string())?;
                if elem_type == 5 {
                    let mut out = Vec::with_capacity(len.min(500_000) as usize);
                    for _ in 0..len {
                        out.push(read_i32(&mut r).map_err(|e| e.to_string())?);
                    }
                    token_types = Some(out);
                } else {
                    skip_gguf_scalar_array(&mut r, elem_type, len, 0)?;
                }
            } else if vtype == 9 {
                let elem_type = read_u32(&mut r).map_err(|e| e.to_string())?;
                let len = read_u64(&mut r).map_err(|e| e.to_string())?;
                skip_gguf_scalar_array(&mut r, elem_type, len, 0)?;
            } else {
                let _ = read_gguf_value(&mut r, vtype, false)?;
            }
            if tokens.is_some() && token_types.is_some() {
                break;
            }
        }

        let tokens = tokens.ok_or_else(|| "GGUF header 缺少 tokenizer.ggml.tokens".to_string())?;
        let token_types = token_types.unwrap_or_else(|| vec![1i32; tokens.len()]);
        Ok((tokens, token_types))
    }

    pub fn get_tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let info = self.get_tensor(name)?;
        let mmap = self.mmaps.get(info.shard_idx)?.as_ref()?;
        let start = info.file_byte_offset as usize;
        let end = start.checked_add(info.byte_len as usize)?;
        mmap.as_slice().get(start..end)
    }

    pub fn primary_metadata(&self) -> Option<&GgufMetadata> {
        self.shards.first().map(|s| &s.metadata)
    }

    pub fn build_inspection_report(&self) -> GgufInspectionReport {
        let primary = self.primary_metadata();
        let architecture = primary
            .and_then(|m| m.get_str("general.architecture"))
            .unwrap_or("unknown")
            .to_string();
        let model_name = primary
            .and_then(|m| m.get_str("general.name"))
            .unwrap_or("unknown")
            .to_string();
        let gguf_version = self.shards.first().map(|s| s.version).unwrap_or(0);

        let mut arch_metadata = BTreeMap::new();
        for s in &self.shards {
            for (k, v) in &s.metadata.kv {
                let kl = k.to_ascii_lowercase();
                if kl.starts_with("general.")
                    || kl.starts_with(&architecture)
                    || kl.contains("ple")
                    || kl.contains("engram")
                    || kl.contains("mtp")
                    || kl.contains("hc")
                    || kl.contains("tokenizer.ggml.eos")
                    || kl.contains("tokenizer.ggml.model")
                    || kl.contains("tokenizer.ggml.pre")
                {
                    if !kl.contains("tokenizer.ggml.tokens")
                        && !kl.contains("tokenizer.ggml.merges")
                        && !kl.contains("tokenizer.ggml.token_type")
                        && !kl.contains("tokenizer.ggml.scores")
                    {
                        arch_metadata.insert(k.clone(), v.to_summary_string());
                    }
                }
            }
        }

        let mut categories: BTreeMap<String, CategoryStats> = BTreeMap::new();
        let mut by_type: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        let mut layer_type_summary: BTreeMap<usize, BTreeMap<String, u64>> = BTreeMap::new();
        let mut total_payload_bytes = 0u64;

        for t in &self.tensors {
            total_payload_bytes = total_payload_bytes.saturating_add(t.byte_len);
            let cat = categorize_gguf_tensor(&t.name).to_string();
            let tname = t.ggml_type.as_str().to_string();

            let cs = categories.entry(cat).or_default();
            cs.tensor_count += 1;
            cs.total_bytes = cs.total_bytes.saturating_add(t.byte_len);
            if cs.sample_names.len() < 4 {
                cs.sample_names.push(format!(
                    "{} [{}:{}]",
                    t.name,
                    tname,
                    t.dims
                        .iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join("x")
                ));
            }
            *cs.by_type.entry(tname.clone()).or_insert(0) += t.byte_len;

            let bt = by_type.entry(tname.clone()).or_insert((0, 0));
            bt.0 += 1;
            bt.1 = bt.1.saturating_add(t.byte_len);

            if let Some(lidx) = extract_blk_layer_index(&t.name) {
                let lm = layer_type_summary.entry(lidx).or_default();
                *lm.entry(tname).or_insert(0) += t.byte_len;
            }
        }

        GgufInspectionReport {
            shard_files: self
                .shards
                .iter()
                .map(|s| {
                    s.path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or_default()
                        .to_string()
                })
                .collect(),
            gguf_version,
            total_tensors: self.tensors.len(),
            total_payload_bytes,
            architecture,
            model_name,
            arch_metadata,
            categories,
            by_type,
            layer_type_summary,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_synthetic_gguf(
        kvs: &[(&str, u32, Vec<u8>)],
        tensors: &[(&str, &[u64], u32, u64)],
        alignment: u64,
        append_dummy_payload_bytes: usize,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let mut kv_count = kvs.len() as u64;
        if alignment != 32 {
            kv_count += 1;
        }
        buf.extend_from_slice(&kv_count.to_le_bytes());

        if alignment != 32 {
            push_str(&mut buf, "general.alignment");
            buf.extend_from_slice(&4u32.to_le_bytes()); // U32
            buf.extend_from_slice(&(alignment as u32).to_le_bytes());
        }
        for (k, vtype, raw) in kvs {
            push_str(&mut buf, k);
            buf.extend_from_slice(&vtype.to_le_bytes());
            buf.extend_from_slice(raw);
        }
        for (name, dims, tid, rel_off) in tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in *dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&tid.to_le_bytes());
            buf.extend_from_slice(&rel_off.to_le_bytes());
        }
        let aligned = if alignment.is_power_of_two() {
            ((buf.len() as u64 + alignment - 1) & !(alignment - 1)) as usize
        } else {
            buf.len()
        };
        buf.resize(aligned + append_dummy_payload_bytes, 0xAB);
        buf
    }

    #[test]
    fn test_gguf_rejects_non_power_of_two_alignment_and_deep_arrays() {
        let dir = std::env::temp_dir().join(format!("triforge_gguf_sec_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Non-power-of-two alignment (e.g. 0 or 33) must be rejected cleanly
        let bad_align_file = dir.join("bad_align.gguf");
        let raw_bad_align = build_synthetic_gguf(&[], &[], 33, 64);
        std::fs::write(&bad_align_file, &raw_bad_align).unwrap();
        assert!(MultiShardGguf::open_mmap(&[bad_align_file], false).is_err());

        // Deeply nested GGUF metadata array (> MAX_GGUF_ARRAY_DEPTH) must be rejected without stack overflow
        let mut nested_raw = Vec::new();
        for _ in 0..10 {
            nested_raw.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
            nested_raw.extend_from_slice(&1u64.to_le_bytes()); // len = 1
        }
        nested_raw.extend_from_slice(&4u32.to_le_bytes()); // leaf U32
        nested_raw.extend_from_slice(&1u64.to_le_bytes());
        nested_raw.extend_from_slice(&42u32.to_le_bytes());
        let bad_depth_file = dir.join("bad_depth.gguf");
        let raw_bad_depth = build_synthetic_gguf(&[("bad.nested", 9, nested_raw)], &[], 32, 64);
        std::fs::write(&bad_depth_file, &raw_bad_depth).unwrap();
        assert!(MultiShardGguf::open_mmap(&[bad_depth_file], false).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ggml_type_byte_lens() {
        assert_eq!(GgmlType::Q4K.tensor_byte_len(&[2048, 512]), Some(2048 / 256 * 144 * 512));
        assert_eq!(GgmlType::Q5K.tensor_byte_len(&[2048, 512]), Some(2048 / 256 * 176 * 512));
        assert_eq!(GgmlType::Q6K.tensor_byte_len(&[2048, 512]), Some(2048 / 256 * 210 * 512));
        assert_eq!(GgmlType::Iq4Nl.tensor_byte_len(&[128, 16]), Some(128 / 32 * 18 * 16));
        assert_eq!(GgmlType::Iq4Xs.tensor_byte_len(&[256, 4]), Some(136 * 4));
        assert_eq!(GgmlType::F32.tensor_byte_len(&[2048, 256]), Some(2048 * 256 * 4));
        assert_eq!(GgmlType::Bf16.tensor_byte_len(&[2048]), Some(2048 * 2));
        assert_eq!(GgmlType::Q4K.tensor_byte_len(&[100]), None);
    }

    #[test]
    fn test_parse_synthetic_multishard_gguf_and_report() {
        let dir = std::env::temp_dir().join(format!("triforge_gguf_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut arch_raw = Vec::new();
        push_str(&mut arch_raw, "qwen4moe");
        let mut name_raw = Vec::new();
        push_str(&mut name_raw, "Qwen4-35B-A3B-Test");
        // Large string array (> 1024) to test fast ArraySummary skip
        let mut big_arr = Vec::new();
        big_arr.extend_from_slice(&8u32.to_le_bytes()); // String elem
        big_arr.extend_from_slice(&1200u64.to_le_bytes());
        for _ in 0..1200 {
            push_str(&mut big_arr, "tok");
        }

        let shard1_bytes = build_synthetic_gguf(
            &[
                ("general.architecture", 8, arch_raw),
                ("general.name", 8, name_raw),
                ("qwen4moe.block_count", 4, 40u32.to_le_bytes().to_vec()),
                ("tokenizer.ggml.tokens", 9, big_arr),
            ],
            &[
                ("blk.0.ffn_gate_exps.weight", &[2048, 512, 4], 12, 0), // Q4_K
                ("blk.10.ffn_down_exps.weight", &[512, 2048, 4], 13, 0), // Q5_K
                ("blk.0.ffn_gate_inp.weight", &[2048, 256], 0, 0), // F32
                ("mtp.norm.weight", &[2048], 30, 0), // BF16
            ],
            64,
            0, // header-only truncated file!
        );
        let shard2_bytes = build_synthetic_gguf(
            &[],
            &[("per_layer_token_embd.weight", &[128, 32], 20, 0)], // IQ4_NL
            32,
            0,
        );

        let p1 = dir.join("Test-00001-of-00002.gguf");
        let p2 = dir.join("Test-00002-of-00002.gguf");
        std::fs::write(&p1, &shard1_bytes).unwrap();
        std::fs::write(&p2, &shard2_bytes).unwrap();

        let discovered = discover_gguf_shards(&p1, None).expect("discover split shards");
        assert_eq!(discovered, vec![p1.clone(), p2.clone()]);

        let gguf = MultiShardGguf::open_headers(&discovered, false).expect("open headers");
        assert_eq!(gguf.shards.len(), 2);
        assert_eq!(gguf.shards[0].alignment, 64);
        assert_eq!(gguf.shards[0].data_offset % 64, 0);
        assert!(matches!(
            gguf.shards[0].metadata.kv.get("tokenizer.ggml.tokens"),
            Some(GgufValue::ArraySummary { elem_type: 8, len: 1200 })
        ));

        let rep = gguf.build_inspection_report();
        assert_eq!(rep.architecture, "qwen4moe");
        assert_eq!(rep.total_tensors, 5);
        assert!(rep.categories.contains_key("experts_gate"));
        assert!(rep.categories.contains_key("experts_down"));
        assert!(rep.categories.contains_key("engram"));
        assert!(rep.categories.contains_key("mtp"));
        assert!(rep.categories.contains_key("dense_backbone"));
        assert_eq!(rep.by_type.get("IQ4_NL").unwrap().1, 128 / 32 * 18 * 32);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
