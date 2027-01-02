//! 对标 Microsoft Foundry Local CLI (`foundry model / server / cache / config / run / chat / complete / transcribe / status`)
//! 的完整命令行语法树、本地持久化控制面 (`%USERPROFILE%\.qwen4_foundry\`) 与 Windows 11 后台守护进程管理器。
//!
//! 设计要点：
//! 1. **零第三方 C/Tokio 依赖**：仅使用标准库 `TcpStream` / `Command` + `qwen4_json` 完成 CLI 与后台守护进程的双向管理通信。
//! 2. **动态端口 (`--port 0`) 与空闲自动休眠 (`--idle-timeout <minutes>`)**：严格对齐 Foundry Local CLI `server start` 语义。
//! 3. **32.0 GB 统一内存双红线准入**：`model load` 与 Web 控制台共享同一套 `27.8 GiB` Windows 可用池与 `13.9 GiB` NPU 50% 共享墙核算。

use qwen4_json::{json, ToJson, Value};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use qwen4_core::{
    discover_gguf_shards, EnginePrecisionConfig, GdnStatePrecision, MultiShardGguf,
    NpuRoutingPolicy, QsaKvPrecision,
};
use qwen4_hal_npu::{
    probe_xdna2_environment, FlmSidecarConfig, FlmSidecarSupervisor, NpuPowerMode,
    Q4nxMemoryAdmissionGuard, DEFAULT_FLM_PORT,
};
use qwen4_hal_rocm::RocmDriverContext;
use qwen4_hal_win32::{query_memory_telemetry, query_power_supply_telemetry};
use qwen4_kernels_zen5::CpuIsaCapabilities;

use crate::cli_ux::{
    flag_val_any, has_flag_any, print_subcommand_help, suggest_closest, CliContext, SpinnerGuard,
};

/// 持久化运行时配置文件 (`%USERPROFILE%\.qwen4_foundry\config.json`)
#[derive(Debug, Clone)]
pub struct FoundryRuntimeConfig {
    pub host: String,
    /// `0` 表示由操作系统动态分配空闲 TCP 端口
    pub port: u16,
    pub flm_port: u16,
    /// `0` 表示永不因空闲自动停止守护进程；`>0` 表示无请求超过指定分钟数后优雅退出释放内存
    pub idle_timeout_minutes: u64,
    pub cache_location: String,
    pub primary_model_dir: Option<String>,
    pub ple_sidecar_path: Option<String>,
    pub mmproj_path: Option<String>,
    pub npu_policy: String,
    pub npu_model: String,
    pub npu_pmode: String,
    pub fast_npu_model: Option<String>,
    pub npu_idle_timeout_minutes: u64,
    pub npu_ctx_len: usize,
    pub npu_text_only: bool,
    pub mtp_draft_depth: usize,
    pub threads: usize,
    pub skip_vision: bool,
    pub loaded_models: Vec<String>,
    pub cached_models: Vec<String>,
}

impl Default for FoundryRuntimeConfig {
    fn default() -> Self {
        let base_dir = state_root_dir();
        let default_cache = base_dir.join("models").to_string_lossy().into_owned();
        Self {
            host: "127.0.0.1".to_string(),
            port: 8000,
            flm_port: DEFAULT_FLM_PORT,
            idle_timeout_minutes: 0,
            cache_location: default_cache,
            primary_model_dir: None,
            ple_sidecar_path: None,
            mmproj_path: None,
            npu_policy: "auto".to_string(),
            npu_model: "lfm3:1.7b".to_string(),
            npu_pmode: "auto".to_string(),
            fast_npu_model: None,
            npu_idle_timeout_minutes: 5,
            npu_ctx_len: 4096,
            npu_text_only: false,
            mtp_draft_depth: 6,
            threads: 10,
            skip_vision: true,
            loaded_models: vec![
                "unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit".to_string(),
            ],
            cached_models: vec![
                "unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit".to_string(),
                "lfm3:1.7b".to_string(),
            ],
        }
    }
}

impl FoundryRuntimeConfig {
    pub fn from_json(v: &Value) -> Self {
        let d = Self::default();
        Self {
            host: v.get_string("host", &d.host),
            port: v.get_u16("port", d.port),
            flm_port: v.get_u16("flm_port", d.flm_port),
            idle_timeout_minutes: v.get_u64("idle_timeout_minutes", d.idle_timeout_minutes),
            cache_location: v.get_string("cache_location", &d.cache_location),
            primary_model_dir: v.get_opt_string("primary_model_dir"),
            ple_sidecar_path: v.get_opt_string("ple_sidecar_path"),
            mmproj_path: v.get_opt_string("mmproj_path"),
            npu_policy: v.get_string("npu_policy", &d.npu_policy),
            npu_model: v.get_string("npu_model", &d.npu_model),
            npu_pmode: v.get_string("npu_pmode", &d.npu_pmode),
            fast_npu_model: v.get_opt_string("fast_npu_model"),
            npu_idle_timeout_minutes: v.get_u64("npu_idle_timeout_minutes", d.npu_idle_timeout_minutes),
            npu_ctx_len: v.get_usize("npu_ctx_len", d.npu_ctx_len),
            npu_text_only: v.get_bool("npu_text_only", d.npu_text_only),
            mtp_draft_depth: v.get_usize("mtp_draft_depth", d.mtp_draft_depth),
            threads: v.get_usize("threads", d.threads),
            skip_vision: v.get_bool("skip_vision", d.skip_vision),
            loaded_models: v.get_string_vec("loaded_models").unwrap_or(d.loaded_models),
            cached_models: v.get_string_vec("cached_models").unwrap_or(d.cached_models),
        }
    }
}

impl ToJson for FoundryRuntimeConfig {
    fn to_json(&self) -> Value {
        json!({
            "host": self.host,
            "port": self.port,
            "flm_port": self.flm_port,
            "idle_timeout_minutes": self.idle_timeout_minutes,
            "cache_location": self.cache_location,
            "primary_model_dir": self.primary_model_dir,
            "ple_sidecar_path": self.ple_sidecar_path,
            "mmproj_path": self.mmproj_path,
            "npu_policy": self.npu_policy,
            "npu_model": self.npu_model,
            "npu_pmode": self.npu_pmode,
            "fast_npu_model": self.fast_npu_model,
            "npu_idle_timeout_minutes": self.npu_idle_timeout_minutes,
            "npu_ctx_len": self.npu_ctx_len,
            "npu_text_only": self.npu_text_only,
            "mtp_draft_depth": self.mtp_draft_depth,
            "threads": self.threads,
            "skip_vision": self.skip_vision,
            "loaded_models": self.loaded_models,
            "cached_models": self.cached_models,
        })
    }
}

/// 正在运行的守护进程状态快照 (`%USERPROFILE%\.qwen4_foundry\daemon_state.json`)
#[derive(Debug, Clone)]
pub struct DaemonStateRecord {
    pub running: bool,
    pub pid: u32,
    pub host: String,
    pub bound_port: u16,
    pub started_unix_sec: u64,
    pub idle_timeout_minutes: u64,
    pub log_file: String,
    pub admin_token: String,
}

impl DaemonStateRecord {
    pub fn from_json(v: &Value) -> Option<Self> {
        let obj = v.as_object()?;
        if !obj.contains_key("bound_port") {
            return None;
        }
        Some(Self {
            running: v.get_bool("running", false),
            pid: v.get_u32("pid", 0),
            host: v.get_string("host", "127.0.0.1"),
            bound_port: v.get_u16("bound_port", 0),
            started_unix_sec: v.get_u64("started_unix_sec", 0),
            idle_timeout_minutes: v.get_u64("idle_timeout_minutes", 0),
            log_file: v.get_string("log_file", ""),
            admin_token: v.get_string("admin_token", ""),
        })
    }
}

impl ToJson for DaemonStateRecord {
    fn to_json(&self) -> Value {
        json!({
            "running": self.running,
            "pid": self.pid,
            "host": self.host,
            "bound_port": self.bound_port,
            "started_unix_sec": self.started_unix_sec,
            "idle_timeout_minutes": self.idle_timeout_minutes,
            "log_file": self.log_file,
            "admin_token": self.admin_token,
        })
    }
}

pub fn generate_admin_token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let hash_one = |salt: u64| -> u64 {
        let s = RandomState::new();
        let mut h = s.build_hasher();
        h.write_u64(salt ^ (std::process::id() as u64));
        h.write_u64(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0),
        );
        h.finish()
    };
    format!(
        "{:016x}{:016x}",
        hash_one(0x517C_C1B7_2722_0A95),
        hash_one(0x9E37_79B9_7F4A_7C15)
    )
}

/// 三硅异构内置模型目录条目（对齐 Foundry Local `foundry model list` 别名与硬件变体模型库）
#[derive(Debug, Clone)]
pub struct CatalogModelSpec {
    pub alias: &'static str,
    pub id: &'static str,
    pub device: &'static str, // "gpu" | "npu" | "cpu"
    pub task: &'static str,   // "chat" | "speech" | "embedding"
    pub engine_label: &'static str,
    pub format: &'static str,
    pub disk_gib: f64,
    pub active_ram_gib: f64,
    pub context_len: &'static str,
    pub license: &'static str,
    pub notes: &'static str,
}

pub const BUILTIN_CATALOG: &[CatalogModelSpec] = &[
    CatalogModelSpec {
        alias: "qwen4-35b-bnb4",
        id: "unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit",
        device: "gpu",
        task: "chat",
        engine_label: "Zen 5 AVX-512 (W4A8) + Radeon 880M (gfx1150)",
        format: "Safetensors · NF4 + FP8 IOCP Engram",
        disk_gib: 45.40,
        active_ram_gib: 10.05,
        context_len: "1,048,576",
        license: "Apache-2.0",
        notes: "主力 35B-A3B 推理模型：20.5GB Engram 走 Win32 IOCP 无缓冲直读，35% Zipf 热专家物理常驻 ~10.05 GiB",
    },
    CatalogModelSpec {
        alias: "qwen4-35b-gguf",
        id: "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL",
        device: "gpu",
        task: "chat",
        engine_label: "Zen 5 AVX-512 (GGUF K-Quant) + NVMe IOCP Engram",
        format: "GGUF · UD-Q4_K_XL (25.1GB) + IQ4_NL Engram (11.5GB)",
        disk_gib: 36.62,
        active_ram_gib: 13.50,
        context_len: "1,048,576",
        license: "Apache-2.0",
        notes: "长期换代目标底座：Dynamic v3.5 imatrix 校准 + 非对称位宽 + 独立 11.52GB IQ4_NL Engram Sidecar",
    },
    CatalogModelSpec {
        alias: "qwen3.5-0.8b-npu",
        id: "qwen3.5:0.8b",
        device: "npu",
        task: "chat",
        engine_label: "AMD XDNA 2 NPU (超轻量极速级联)",
        format: "Q4NX (W4A16 · 8-bit KV)",
        disk_gib: 0.72,
        active_ram_gib: 1.15,
        context_len: "32,768",
        license: "Apache-2.0",
        notes: "0.8B 极速级联首层模型：体积仅为 4B 的 1/5，适合简单问答、分类与格式改写",
    },
    CatalogModelSpec {
        alias: "lfm3-1.7b-npu",
        id: "lfm3:1.7b",
        device: "npu",
        task: "chat",
        engine_label: "AMD XDNA 2 NPU (FastFlowLM Q4NX)",
        format: "Q4NX (W4A16 · 8-bit KV)",
        disk_gib: 1.05,
        active_ram_gib: 1.56,
        context_len: "32,768",
        license: "LFM-Open-1.0",
        notes: "XDNA 2 极速 40.7 tok/s (<2W)，适合 NPU 级联草稿与即时问答分流",
    },
    CatalogModelSpec {
        alias: "lfm3-1.7b-dspark",
        id: "lfm3-dspark:1.7b",
        device: "npu",
        task: "chat",
        engine_label: "AMD XDNA 2 NPU (DSpark + verify.xclbin)",
        format: "Q4NX + DSpark (硬件推测验证)",
        disk_gib: 1.30,
        active_ram_gib: 1.85,
        context_len: "32,768",
        license: "LFM-Open-1.0",
        notes: "1.7B 基座叠加 DSpark 241MB 推测头，轻量级高吞吐级联主力",
    },
    CatalogModelSpec {
        alias: "qwen3-vl-4b-npu",
        id: "qwen3-vl:4b",
        device: "npu",
        task: "chat",
        engine_label: "AMD XDNA 2 NPU (FastFlowLM Q4NX)",
        format: "Q4NX Multimodal (W4A16)",
        disk_gib: 2.65,
        active_ram_gib: 3.35,
        context_len: "32,768",
        license: "Apache-2.0",
        notes: "多模态视觉理解 NPU 旁路模型 (20.5 tok/s)，零核显带宽占用",
    },
    CatalogModelSpec {
        alias: "qwen3.5-9b-npu",
        id: "qwen3.5:9b",
        device: "npu",
        task: "chat",
        engine_label: "AMD XDNA 2 NPU (FastFlowLM Q4NX)",
        format: "Q4NX (W4A16 · 8-bit KV)",
        disk_gib: 5.40,
        active_ram_gib: 6.59,
        context_len: "32,768",
        license: "Apache-2.0",
        notes: "离电续航中型主力 (9.5 tok/s)，可在 35B 热工作集模式或卸载 35B 后安全装入",
    },
    CatalogModelSpec {
        alias: "r2t2-1.7b-npu",
        id: "r2t2:1.7b",
        device: "npu",
        task: "speech",
        engine_label: "AMD XDNA 2 NPU (FastFlowLM Audio)",
        format: "Q4NX Speech ASR",
        disk_gib: 1.12,
        active_ram_gib: 1.62,
        context_len: "8,192",
        license: "Apache-2.0",
        notes: "本地低延迟语音转写旁路模型，服务 `triforge transcribe` 与 `/v1/audio/transcriptions`",
    },
    CatalogModelSpec {
        alias: "bge-m3-npu",
        id: "bge-m3:embed-npu",
        device: "npu",
        task: "embedding",
        engine_label: "AMD XDNA 2 NPU (FastFlowLM Embed)",
        format: "Q4NX Embedding",
        disk_gib: 0.68,
        active_ram_gib: 1.18,
        context_len: "8,192",
        license: "MIT",
        notes: "100% NPU 卸载 `/v1/embeddings` 本地 RAG 向量化",
    },
    CatalogModelSpec {
        alias: "qwen4-35b-npu",
        id: "qwen3.6-moe-core:35b-a3b",
        device: "npu",
        task: "chat",
        engine_label: "AMD XDNA 2 NPU (需 >=64GB 主机内存)",
        format: "Q4NX MoE (28 GiB NPU 需求)",
        disk_gib: 24.50,
        active_ram_gib: 28.00,
        context_len: "32,768",
        license: "Apache-2.0",
        notes: "超出 32GB Windows 11 默认 50% NPU 共享上限 (13.9 GiB)，在 32GB 机型上由准入守卫自动拦截",
    },
];

pub fn state_root_dir() -> PathBuf {
    if let Ok(custom) = env::var("QWEN4_FOUNDRY_HOME") {
        return PathBuf::from(custom);
    }
    let home = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .unwrap_or_else(|_| ".".into());
    Path::new(&home).join(".qwen4_foundry")
}

pub fn config_file_path() -> PathBuf {
    state_root_dir().join("config.json")
}

pub fn daemon_state_path() -> PathBuf {
    state_root_dir().join("daemon_state.json")
}

pub fn daemon_log_path() -> PathBuf {
    state_root_dir().join("logs").join("server.log")
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn atomic_write_bytes(path: &Path, data: &[u8]) -> io::Result<()> {
    static CONFIG_WRITE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = CONFIG_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let uniq = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("state");
    let tmp_path = path.with_file_name(format!(
        ".{file_name}.{}.{uniq:x}.tmp",
        std::process::id()
    ));
    {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(data)?;
        f.sync_all()?;
    }
    if fs::rename(&tmp_path, path).is_err() {
        let _ = fs::remove_file(path);
        if let Err(e) = fs::rename(&tmp_path, path) {
            let copy_res = fs::copy(&tmp_path, path);
            let _ = fs::remove_file(&tmp_path);
            copy_res.map(|_| ()).map_err(|_| e)?;
        }
    }
    Ok(())
}

pub fn load_config() -> FoundryRuntimeConfig {
    let p = config_file_path();
    if let Ok(raw) = fs::read_to_string(&p) {
        if let Ok(val) = qwen4_json::parse_str(&raw) {
            return FoundryRuntimeConfig::from_json(&val);
        }
        // Preserve corrupt config for user inspection instead of silently wiping it.
        let backup = p.with_extension("json.corrupt");
        let _ = fs::copy(&p, &backup);
        return FoundryRuntimeConfig::default();
    }
    let cfg = FoundryRuntimeConfig::default();
    let _ = save_config(&cfg);
    cfg
}

pub fn save_config(cfg: &FoundryRuntimeConfig) -> io::Result<()> {
    let root = state_root_dir();
    fs::create_dir_all(&root)?;
    let _ = fs::create_dir_all(&cfg.cache_location);
    let json = qwen4_json::to_string_pretty(cfg);
    atomic_write_bytes(&config_file_path(), json.as_bytes())
}

pub fn load_daemon_state() -> Option<DaemonStateRecord> {
    let raw = fs::read_to_string(daemon_state_path()).ok()?;
    qwen4_json::parse_str(&raw).ok().and_then(|v| DaemonStateRecord::from_json(&v))
}

pub fn write_daemon_state(rec: &DaemonStateRecord) -> io::Result<()> {
    fs::create_dir_all(state_root_dir())?;
    let json = qwen4_json::to_string_pretty(rec);
    atomic_write_bytes(&daemon_state_path(), json.as_bytes())
}

pub fn clear_daemon_state() {
    let _ = fs::remove_file(daemon_state_path());
}

pub fn append_daemon_log(level: &str, component: &str, msg: &str) {
    const MAX_LOG_FILE_BYTES: u64 = 10 * 1024 * 1024;
    static LOG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let log_p = daemon_log_path();
    if let Some(parent) = log_p.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(meta) = fs::metadata(&log_p) {
        if meta.len() >= MAX_LOG_FILE_BYTES {
            let rotated = log_p.with_extension("log.1");
            let _ = fs::remove_file(&rotated);
            let _ = fs::rename(&log_p, &rotated);
        }
    }
    let clean_msg: String = msg
        .chars()
        .map(|c| match c {
            '\r' | '\n' => ' ',
            c if c.is_control() && c != '\t' => '?',
            other => other,
        })
        .collect();
    let ts = now_unix_secs();
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_p) {
        let _ = writeln!(f, "[ts={ts}] {level:<5} {component}: {clean_msg}");
    }
}

pub fn read_last_log_lines(limit: usize) -> Vec<String> {
    use std::io::{Seek, SeekFrom};
    if limit == 0 {
        return Vec::new();
    }
    let log_p = daemon_log_path();
    let Ok(mut f) = fs::File::open(&log_p) else {
        return Vec::new();
    };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    const TAIL_WINDOW: u64 = 128 * 1024;
    let seek_off = len.saturating_sub(TAIL_WINDOW);
    let _ = f.seek(SeekFrom::Start(seek_off));
    let mut buf = Vec::with_capacity(len.min(TAIL_WINDOW) as usize);
    if f.read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let raw = String::from_utf8_lossy(&buf);
    let mut iter = raw.lines();
    if seek_off > 0 {
        // Discard partial first line when seeking into the middle of the file.
        let _ = iter.next();
    }
    let all: Vec<String> = iter.map(|s| s.to_string()).collect();
    let start = all.len().saturating_sub(limit);
    all[start..].to_vec()
}

pub fn resolve_catalog_model(query: &str) -> Option<&'static CatalogModelSpec> {
    let q = query.trim().to_ascii_lowercase();
    let stripped = q.strip_prefix("npu/").unwrap_or(&q);
    BUILTIN_CATALOG.iter().find(|m| {
        m.alias.eq_ignore_ascii_case(&q)
            || m.id.eq_ignore_ascii_case(&q)
            || m.id.eq_ignore_ascii_case(stripped)
    })
}

/// 合并配置中的缓存记录与本机 `%USERPROFILE%\.flm\models` / `cache_location` 真实扫描结果

/// 自动探测本地是否存在完整的 Q4NX 模型目录（含 `model.q4nx`，如 `D:\projects\TriForge\models\lfm3-1.7b-npu`）
pub fn resolve_local_npu_model_dir(
    cfg: &FoundryRuntimeConfig,
    tag_or_alias: &str,
) -> Option<PathBuf> {
    let trimmed = tag_or_alias.trim();
    if qwen4_hal_npu::is_speculative_flm_tag(trimmed) {
        let direct = Path::new(trimmed);
        if direct.is_dir()
            && (direct.join("dflash_weight.q4nx").is_file()
                || direct.join("dspark_weight.q4nx").is_file())
        {
            return Some(direct.to_path_buf());
        }
        return None;
    }

    if !trimmed.is_empty() {
        let direct = Path::new(trimmed);
        if qwen4_hal_npu::inspect_local_q4nx_dir(direct).is_some() {
            return Some(direct.to_path_buf());
        }
    }

    let mut lower = trimmed.to_ascii_lowercase();
    if let Some(stripped) = lower.strip_suffix(":local") {
        lower = stripped.to_string();
    }

    let size_mismatch = |folder_lower: &str, target_lower: &str| -> bool {
        for sz in ["0.8b", "2b", "4b", "9b", "1.7b", "1.2b"] {
            if target_lower.contains(sz) && !folder_lower.contains(sz) {
                return true;
            }
        }
        false
    };

    if let Some(ref explicit) = cfg.primary_model_dir {
        let p = PathBuf::from(explicit);
        if let Some(pkg) = qwen4_hal_npu::inspect_local_q4nx_dir(&p) {
            let folder_lower = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let matches_tag = (lower.is_empty()
                || pkg.served_model_id.eq_ignore_ascii_case(trimmed)
                || folder_lower == lower
                || (lower.contains("qwen3.5") && pkg.family == "qwen3.5")
                || (lower.contains("lfm") && pkg.family == "lfm2"))
                && !size_mismatch(&folder_lower, &lower);
            if matches_tag {
                return Some(p);
            }
        }
    }

    let mut folder_hints: Vec<String> = Vec::new();
    if let Some(spec) = resolve_catalog_model(tag_or_alias) {
        folder_hints.push(spec.alias.to_string());
        folder_hints.push(spec.id.replace(':', "-"));
    }
    if !lower.is_empty() {
        folder_hints.push(lower.clone());
        folder_hints.push(lower.replace(':', "-"));
    }

    let mut roots = vec![PathBuf::from(&cfg.cache_location)];
    if let Ok(cwd) = env::current_dir() {
        roots.push(cwd.join("models"));
    }

    for root in &roots {
        if qwen4_hal_npu::inspect_local_q4nx_dir(root).is_some() {
            return Some(root.clone());
        }
        for hint in &folder_hints {
            let cand = root.join(hint);
            if qwen4_hal_npu::inspect_local_q4nx_dir(&cand).is_some() {
                return Some(cand);
            }
        }
        // 兜底：若用户仅放了一个同尺寸本地 Q4NX 子目录在 cache_location 下，自动匹配
        if let Ok(entries) = fs::read_dir(root) {
            for e in entries.flatten() {
                let p = e.path();
                if qwen4_hal_npu::inspect_local_q4nx_dir(&p).is_some() {
                    let name = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if (lower.is_empty()
                        || name.contains("qwen3.5") && lower.contains("qwen3.5")
                        || name.contains("lfm") && lower.contains("lfm"))
                        && !size_mismatch(&name, &lower)
                    {
                        return Some(p);
                    }
                }
            }
        }
    }
    None
}

pub const PRIMARY_BNB4_MODEL_ID: &str = "unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit";
pub const PRIMARY_GGUF_MODEL_ID: &str = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL";

/// 判断路径是否为**完整且未截断**的 GGUF 模型（拒收 `_headers/` 探测文件或未下载完分片）
/// 基于各分片文件的 `(len, modified_unix_ns)` 聚合签名做内存缓存，既在分片内容/长度变化时立即失效，
/// 又避免 `/foundry/admin/state` 轮询反复打开并解析多片 GGUF Header。
pub fn is_complete_gguf_path(path: &Path) -> bool {
    static GGUF_COMPLETE_CACHE: std::sync::Mutex<
        Option<std::collections::HashMap<PathBuf, (u64, bool)>>,
    > = std::sync::Mutex::new(None);

    if !MultiShardGguf::is_gguf_model_path(path) {
        return false;
    }
    let Ok(shards) = discover_gguf_shards(path, None) else {
        return false;
    };
    if shards.is_empty() {
        return false;
    }
    let mut sig_hash: u64 = 0xcbf2_9ce4_8422_2325;
    for sp in &shards {
        let Ok(m) = std::fs::metadata(sp) else {
            return false;
        };
        let mtime_ns = m
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        for b in sp.to_string_lossy().as_bytes() {
            sig_hash ^= *b as u64;
            sig_hash = sig_hash.wrapping_mul(0x0100_0000_01b3);
        }
        sig_hash ^= m.len();
        sig_hash = sig_hash.wrapping_mul(0x0100_0000_01b3);
        sig_hash ^= mtime_ns;
        sig_hash = sig_hash.wrapping_mul(0x0100_0000_01b3);
    }

    if let Ok(guard) = GGUF_COMPLETE_CACHE.lock() {
        if let Some(ref map) = *guard {
            if let Some(&(csig, res)) = map.get(path) {
                if csig == sig_hash {
                    return res;
                }
            }
        }
    }

    let computed = (|| -> bool {
        let Ok(gguf) = MultiShardGguf::open_headers(&shards, false) else {
            return false;
        };
        if gguf.tensors.is_empty() || gguf.shards.iter().any(|s| s.file_size_bytes == 0) {
            return false;
        }
        gguf.tensors.iter().all(|t| {
            let Some(shard) = gguf.shards.get(t.shard_idx) else {
                return false;
            };
            let Some(end) = t.file_byte_offset.checked_add(t.byte_len) else {
                return false;
            };
            end <= shard.file_size_bytes
        })
    })();

    if let Ok(mut guard) = GGUF_COMPLETE_CACHE.lock() {
        let map = guard.get_or_insert_with(std::collections::HashMap::new);
        if map.len() >= 256 {
            map.clear();
        }
        map.insert(path.to_path_buf(), (sig_hash, computed));
    }
    computed
}

fn is_safetensors_dir(path: &Path) -> bool {
    path.join("model.safetensors.index.json").exists() || path.join("model.safetensors").exists()
}

fn default_gguf_candidates(cache_root: &Path) -> [PathBuf; 4] {
    [
        cache_root.join("Qwen4-35B-A3B-GGUF").join("UD-Q4_K_XL"),
        cache_root.join("Qwen4-35B-A3B-GGUF"),
        PathBuf::from(r"D:\Models\Qwen4-35B-A3B-GGUF\UD-Q4_K_XL"),
        PathBuf::from(r"C:\Models\Qwen4-35B-A3B-GGUF\UD-Q4_K_XL"),
    ]
}

/// 自动探测本地是否存在可用的主引擎权重（优先完整 GGUF，其次 Safetensors `bnb-4bit`）
pub fn resolve_effective_primary_model_dir(cfg: &FoundryRuntimeConfig) -> Option<PathBuf> {
    if let Some(ref explicit) = cfg.primary_model_dir {
        let p = PathBuf::from(explicit);
        if is_safetensors_dir(&p) || is_complete_gguf_path(&p) {
            return Some(p);
        }
    }
    let cache_root = Path::new(&cfg.cache_location);
    for c in default_gguf_candidates(cache_root) {
        if is_complete_gguf_path(&c) {
            return Some(c);
        }
    }
    let candidates = [
        cache_root.join("qwen4-35b-bnb4"),
        cache_root.join("Qwen4-35B-A3B-unsloth-bnb-4bit"),
        PathBuf::from(r"D:\Models\Qwen4-35B-A3B-unsloth-bnb-4bit"),
        PathBuf::from(r"C:\Models\Qwen4-35B-A3B-unsloth-bnb-4bit"),
    ];
    for c in candidates {
        if is_safetensors_dir(&c) {
            return Some(c);
        }
    }
    None
}

pub fn effective_cached_set(cfg: &FoundryRuntimeConfig) -> Vec<String> {
    let mut set: Vec<String> = cfg.cached_models.clone();
    // 仅扫描本地目录（<1ms），避免在 /foundry/admin/state 热路径中调用 PowerShell CIM 驱动探测（约 4~5s）
    for m in qwen4_hal_npu::list_local_flm_models_fast() {
        if !set.iter().any(|x| x.eq_ignore_ascii_case(&m)) {
            set.push(m);
        }
    }
    if let Ok(entries) = fs::read_dir(&cfg.cache_location) {
        for e in entries.flatten() {
            let p = e.path();
            if let Some(pkg) = qwen4_hal_npu::inspect_local_q4nx_dir(&p) {
                if !set
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(&pkg.served_model_id))
                {
                    set.push(pkg.served_model_id);
                }
            }
        }
    }
    if default_gguf_candidates(Path::new(&cfg.cache_location))
        .iter()
        .any(|c| is_complete_gguf_path(c))
        && !set
            .iter()
            .any(|x| x.eq_ignore_ascii_case(PRIMARY_GGUF_MODEL_ID))
    {
        set.push(PRIMARY_GGUF_MODEL_ID.to_string());
    }
    if let Some(ref dir) = cfg.primary_model_dir {
        let p = Path::new(dir);
        if is_complete_gguf_path(p) {
            if !set
                .iter()
                .any(|x| x.eq_ignore_ascii_case(PRIMARY_GGUF_MODEL_ID))
            {
                set.push(PRIMARY_GGUF_MODEL_ID.to_string());
            }
        } else if is_safetensors_dir(p) {
            if !set
                .iter()
                .any(|x| x.eq_ignore_ascii_case(PRIMARY_BNB4_MODEL_ID))
            {
                set.push(PRIMARY_BNB4_MODEL_ID.to_string());
            }
        } else if let Some(pkg) = qwen4_hal_npu::inspect_local_q4nx_dir(p) {
            if !set
                .iter()
                .any(|x| x.eq_ignore_ascii_case(&pkg.served_model_id))
            {
                set.push(pkg.served_model_id);
            }
        }
    }
    set
}

/// 计算当前已加载模型占用的主内存与 NPU 共享内存 (GiB)
pub fn compute_loaded_memory(loaded_ids: &[String]) -> (f64, f64) {
    let mut main_gib = 0.0;
    let mut npu_gib = 0.0;
    for id in loaded_ids {
        if let Some(spec) = resolve_catalog_model(id) {
            if spec.device == "npu" {
                npu_gib += spec.active_ram_gib;
            } else {
                main_gib += spec.active_ram_gib;
            }
        }
    }
    (main_gib, npu_gib)
}

/// 统一核算某个目录模型能否装入当前 32.0 GB (27.8 GB Windows 可用) 统一内存池
pub fn check_catalog_admission(
    spec: &CatalogModelSpec,
    current_loaded: &[String],
    usable_ram_gib: f64,
) -> (bool, String) {
    if current_loaded
        .iter()
        .any(|x| x.eq_ignore_ascii_case(spec.id) || x.eq_ignore_ascii_case(spec.alias))
    {
        return (true, "已加载驻留".to_string());
    }
    let (main_gib, npu_gib) = compute_loaded_memory(current_loaded);
    let os_floor = 4.20;
    let npu_cap = (usable_ram_gib * 0.50 * 100.0).round() / 100.0;

    if spec.device == "npu" {
        if npu_gib + spec.active_ram_gib > npu_cap {
            return (
                false,
                format!(
                    "超出 Win11 50% NPU 共享墙 (需 {:.2} GiB > 上限 {:.2} GiB)",
                    npu_gib + spec.active_ram_gib,
                    npu_cap
                ),
            );
        }
        let verdict = Q4nxMemoryAdmissionGuard::evaluate(
            spec.id,
            8192,
            8,
            main_gib,
            usable_ram_gib,
            32.0,
        );
        if !verdict.admitted {
            return (false, verdict.reason);
        }
    }

    let remaining = (usable_ram_gib - os_floor - main_gib - npu_gib).max(0.0);
    if spec.active_ram_gib > remaining {
        return (
            false,
            format!(
                "统一可用内存不足 (余 {:.2} GiB < 需 {:.2} GiB，请先卸载其他模型)",
                remaining, spec.active_ram_gib
            ),
        );
    }
    (
        true,
        format!(
            "准入通过 (需 {:.2} GiB，加载后余 {:.2} GiB)",
            spec.active_ram_gib,
            remaining - spec.active_ram_gib
        ),
    )
}

/// 探测守护进程是否真正存活并响应 TriForge `/health`（校验 runtime 身份防止端口被无关进程复用）
pub fn probe_live_daemon() -> Option<DaemonStateRecord> {
    let rec = load_daemon_state()?;
    if !rec.running || rec.bound_port == 0 {
        return None;
    }
    let raw = raw_http_request(&rec.host, rec.bound_port, "GET", "/health", None, 450).ok()?;
    let val = qwen4_json::parse_str(&raw).ok()?;
    let rt = val.get("runtime").and_then(|v| v.as_str()).unwrap_or("");
    if !rt.is_empty() && !rt.contains("triforge") && !rt.contains("qwen4") {
        return None;
    }
    Some(rec)
}

pub fn raw_http_request(
    host: &str,
    port: u16,
    method: &str,
    path: &str,
    json_body: Option<&str>,
    timeout_ms: u64,
) -> Result<String, String> {
    let connect_host = if host == "0.0.0.0" { "127.0.0.1" } else { host };
    let addr: SocketAddr = format!("{connect_host}:{port}")
        .parse()
        .map_err(|e| format!("地址解析失败 {connect_host}:{port}: {e}"))?;
    let connect_timeout = Duration::from_millis(timeout_ms.clamp(150, 2000));
    let mut sock = TcpStream::connect_timeout(&addr, connect_timeout)
        .map_err(|e| format!("连接 {addr} 失败: {e}"))?;
    let _ = sock.set_nodelay(true);
    let _ = sock.set_read_timeout(Some(Duration::from_millis(timeout_ms.max(200))));
    let _ = sock.set_write_timeout(Some(Duration::from_millis(timeout_ms.clamp(500, 15_000))));

    let token_hdr = if path.starts_with("/foundry/admin/") {
        load_daemon_state()
            .map(|r| r.admin_token)
            .filter(|t| !t.is_empty())
            .map(|t| format!("X-TriForge-Token: {t}\r\n"))
            .unwrap_or_default()
    } else {
        String::new()
    };

    let body_bytes = json_body.unwrap_or("").as_bytes();
    let req = if json_body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {connect_host}:{port}\r\n{token_hdr}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body_bytes.len()
        )
    } else {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {connect_host}:{port}\r\n{token_hdr}Connection: close\r\n\r\n"
        )
    };
    sock.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    if !body_bytes.is_empty() {
        sock.write_all(body_bytes).map_err(|e| e.to_string())?;
    }
    sock.flush().map_err(|e| e.to_string())?;

    let mut reader = BufReader::new(sock);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| e.to_string())?;
    let mut content_len: Option<usize> = None;
    let mut is_chunked = false;
    loop {
        let mut hdr = String::new();
        let n = reader.read_line(&mut hdr).map_err(|e| e.to_string())?;
        if n == 0 || hdr == "\r\n" || hdr == "\n" {
            break;
        }
        if let Some((k, v)) = hdr.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().ok();
            } else if k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
    }

    const MAX_CLI_HTTP_BODY: usize = 64 * 1024 * 1024;
    let resp_body = if is_chunked {
        let mut out = Vec::new();
        loop {
            let mut size_ln = String::new();
            if reader.read_line(&mut size_ln).map_err(|e| e.to_string())? == 0 {
                return Err("chunked 响应意外 EOF".into());
            }
            let hex_part = size_ln.trim().split(';').next().unwrap_or("");
            let chunk_len = usize::from_str_radix(hex_part, 16)
                .map_err(|_| format!("非法 HTTP chunk 长度 `{hex_part}`"))?;
            if chunk_len == 0 {
                break;
            }
            let next_len = out
                .len()
                .checked_add(chunk_len)
                .filter(|&n| n <= MAX_CLI_HTTP_BODY)
                .ok_or_else(|| "chunked 响应体超出 64 MiB 上限".to_string())?;
            let cur = out.len();
            out.resize(next_len, 0);
            reader.read_exact(&mut out[cur..next_len]).map_err(|e| e.to_string())?;
            let mut crlf = [0u8; 2];
            reader.read_exact(&mut crlf).map_err(|e| e.to_string())?;
        }
        String::from_utf8_lossy(&out).into_owned()
    } else if let Some(n) = content_len {
        if n > MAX_CLI_HTTP_BODY {
            return Err(format!("HTTP Content-Length 超出 64 MiB 上限 ({n})"));
        }
        let mut buf = Vec::with_capacity(n.min(65_536));
        reader.take(n as u64).read_to_end(&mut buf).map_err(|e| e.to_string())?;
        if buf.len() != n {
            return Err(format!("HTTP 响应体短读 ({}/{n})", buf.len()));
        }
        String::from_utf8_lossy(&buf).into_owned()
    } else {
        let mut buf = Vec::new();
        reader
            .take((MAX_CLI_HTTP_BODY + 1) as u64)
            .read_to_end(&mut buf)
            .map_err(|e| e.to_string())?;
        if buf.len() > MAX_CLI_HTTP_BODY {
            return Err("HTTP 响应体超出 64 MiB 上限".into());
        }
        String::from_utf8_lossy(&buf).into_owned()
    };

    if status_line.split_whitespace().nth(1) == Some("200") {
        Ok(resp_body)
    } else {
        Err(format!("HTTP {}: {}", status_line.trim(), resp_body))
    }
}

/// 流式 HTTP POST SSE 消费器（支持原样 `text/event-stream` 与 `Transfer-Encoding: chunked`），
/// 返回响应头中的 `X-Silicon-Route`。
pub fn raw_http_sse_stream<F>(
    host: &str,
    port: u16,
    path: &str,
    json_body: &str,
    timeout_ms: u64,
    mut on_data: F,
) -> Result<Option<String>, String>
where
    F: FnMut(&str) -> Result<(), String>,
{
    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .map_err(|e| format!("地址解析失败 {host}:{port}: {e}"))?;
    let connect_timeout = Duration::from_millis(timeout_ms.min(2000).max(200));
    let mut sock = TcpStream::connect_timeout(&addr, connect_timeout)
        .map_err(|e| format!("连接 {addr} 失败: {e}"))?;
    let _ = sock.set_nodelay(true);
    let _ = sock.set_read_timeout(Some(Duration::from_millis(timeout_ms.max(10_000))));

    let body_bytes = json_body.as_bytes();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    );
    sock.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    sock.write_all(body_bytes).map_err(|e| e.to_string())?;
    sock.flush().map_err(|e| e.to_string())?;

    let mut reader = BufReader::new(sock);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| e.to_string())?;

    let mut content_len: Option<usize> = None;
    let mut is_chunked = false;
    let mut silicon_route: Option<String> = None;
    loop {
        let mut hdr = String::new();
        let n = reader.read_line(&mut hdr).map_err(|e| e.to_string())?;
        if n == 0 || hdr == "\r\n" || hdr == "\n" {
            break;
        }
        if let Some((k, v)) = hdr.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().ok();
            } else if k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if k.trim().eq_ignore_ascii_case("x-silicon-route") {
                silicon_route = Some(v.trim().to_string());
            }
        }
    }

    if status_line.split_whitespace().nth(1) != Some("200") {
        let mut err_body = String::new();
        let _ = reader.take(65_536).read_to_string(&mut err_body);
        return Err(format!("HTTP {}: {}", status_line.trim(), err_body));
    }

    if is_chunked {
        let mut line_bytes: Vec<u8> = Vec::with_capacity(512);
        let mut chunk_buf: Vec<u8> = Vec::with_capacity(1024);
        loop {
            let mut size_ln = String::new();
            let n = reader.read_line(&mut size_ln).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("SSE chunked 流意外 EOF".into());
            }
            let hex_part = size_ln.trim().split(';').next().unwrap_or("");
            let chunk_len = usize::from_str_radix(hex_part, 16)
                .map_err(|_| format!("非法 SSE chunk 长度 `{hex_part}`"))?;
            if chunk_len == 0 {
                break;
            }
            if chunk_len > 16 * 1024 * 1024 {
                return Err(format!("SSE chunk 长度超限 ({chunk_len})"));
            }
            chunk_buf.resize(chunk_len, 0);
            reader.read_exact(&mut chunk_buf).map_err(|e| e.to_string())?;
            let mut crlf = [0u8; 2];
            reader.read_exact(&mut crlf).map_err(|e| e.to_string())?;
            for &b in &chunk_buf {
                if b == b'\n' {
                    let line = String::from_utf8_lossy(&line_bytes);
                    let trimmed_line = line.trim();
                    if let Some(payload) = trimmed_line.strip_prefix("data:") {
                        let trimmed = payload.trim();
                        if trimmed == "[DONE]" {
                            return Ok(silicon_route);
                        }
                        on_data(trimmed)?;
                    }
                    line_bytes.clear();
                } else if b != b'\r' {
                    if line_bytes.len() > 16 * 1024 * 1024 {
                        return Err("SSE 单行长度超出 16 MiB 上限".into());
                    }
                    line_bytes.push(b);
                }
            }
        }
    } else if let Some(len) = content_len {
        if len > 64 * 1024 * 1024 {
            return Err(format!("SSE Content-Length 超限 ({len})"));
        }
        let mut buf = Vec::with_capacity(len.min(65_536));
        reader.take(len as u64).read_to_end(&mut buf).map_err(|e| e.to_string())?;
        let text = String::from_utf8_lossy(&buf);
        for line in text.lines() {
            if let Some(payload) = line.trim().strip_prefix("data:") {
                let trimmed = payload.trim();
                if trimmed == "[DONE]" {
                    return Ok(silicon_route);
                }
                on_data(trimmed)?;
            }
        }
    } else {
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            let trimmed_line = line.trim();
            if let Some(payload) = trimmed_line.strip_prefix("data:") {
                let trimmed = payload.trim();
                if trimmed == "[DONE]" {
                    break;
                }
                on_data(trimmed)?;
            }
        }
    }
    Ok(silicon_route)
}

/// 探测实机真实驻留状态（优先读取运行中守护进程 `/foundry/admin/state`，回退快速探测 FLM 端口）
pub fn query_live_loaded_snapshot(cfg: &FoundryRuntimeConfig) -> (Option<DaemonStateRecord>, Vec<String>, bool, bool) {
    if let Some(rec) = probe_live_daemon() {
        if let Ok(raw) = raw_http_request(&rec.host, rec.bound_port, "GET", "/foundry/admin/state", None, 450) {
            if let Ok(v) = qwen4_json::parse_str(&raw) {
                let loaded = v.get_string_vec("loaded_models").unwrap_or_default();
                let flm_live = v.get_bool("flm_sidecar_live", false);
                let flm_starting = v.get_bool("flm_sidecar_starting", false);
                return (Some(rec), loaded, flm_live, flm_starting);
            }
        }
        return (Some(rec), cfg.loaded_models.clone(), false, false);
    }
    let flm_live = qwen4_hal_npu::FlmNpuClient::new("127.0.0.1", cfg.flm_port).is_server_alive();
    let mut loaded: Vec<String> = cfg
        .loaded_models
        .iter()
        .filter(|id| {
            let is_npu = resolve_catalog_model(id)
                .map(|m| m.device == "npu")
                .unwrap_or_else(|| id.to_ascii_lowercase().ends_with(":local"));
            !is_npu || flm_live
        })
        .cloned()
        .collect();
    if flm_live
        && !loaded.iter().any(|id| {
            resolve_catalog_model(id)
                .map(|m| m.device == "npu")
                .unwrap_or(false)
        })
    {
        loaded.push(cfg.npu_model.clone());
    }
    (None, loaded, flm_live, false)
}

pub fn open_browser_url(url: &str) {
    #[cfg(target_os = "windows")]
    {
        let _ = Command::new("cmd")
            .args(["/C", "start", "", url])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = Command::new("xdg-open")
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
}

/// 在后台独立拉起守护进程（Windows 下使用 `DETACHED_PROCESS | CREATE_NO_WINDOW` 脱离控制台）
pub fn spawn_detached_daemon(
    host: &str,
    port: u16,
    idle_timeout_minutes: u64,
) -> Result<DaemonStateRecord, String> {
    spawn_detached_daemon_with_opts(host, port, idle_timeout_minutes, false)
}

pub fn resolve_compact_dense_q8(args: &[String]) -> bool {
    if has_flag_any(args, "--high-precision") || has_flag_any(args, "--dense-q8") {
        return true;
    }
    if has_flag_any(args, "--dense-q4") {
        return false;
    }
    env::var("TRIFORGE_HIGH_PRECISION").ok().as_deref() == Some("1")
        || env::var("TRIFORGE_DENSE_Q8").ok().as_deref() == Some("1")
        || env::var("TRIFORGE_DENSE_Q4").ok().as_deref() == Some("0")
}

pub fn resolve_engine_precision(args: &[String]) -> EnginePrecisionConfig {
    let mut cfg = if has_flag_any(args, "--high-precision") {
        EnginePrecisionConfig::high_precision()
    } else if has_flag_any(args, "--dense-q8") {
        EnginePrecisionConfig::from_compact_dense_q8(true)
    } else if has_flag_any(args, "--dense-q4") {
        EnginePrecisionConfig::from_compact_dense_q8(false)
    } else if env::var("TRIFORGE_HIGH_PRECISION").ok().as_deref() == Some("1") {
        EnginePrecisionConfig::high_precision()
    } else {
        EnginePrecisionConfig::from_compact_dense_q8(resolve_compact_dense_q8(args))
    };

    match env::var("TRIFORGE_SENSITIVE_BF16").ok().as_deref() {
        Some("1") | Some("true") | Some("on") => cfg.sensitive_bf16 = true,
        Some("0") | Some("false") | Some("off") => cfg.sensitive_bf16 = false,
        _ => {}
    }
    match env::var("TRIFORGE_KV_PRECISION")
        .ok()
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("bf16") => cfg.qsa_kv_precision = QsaKvPrecision::Bf16,
        Some("int4") => cfg.qsa_kv_precision = QsaKvPrecision::Int4,
        _ => {}
    }
    match env::var("TRIFORGE_GDN_STATE")
        .ok()
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("fp32") | Some("f32") => cfg.gdn_state_precision = GdnStatePrecision::Fp32,
        Some("bf16") => cfg.gdn_state_precision = GdnStatePrecision::Bf16,
        _ => {}
    }
    cfg
}

pub fn spawn_detached_daemon_with_opts(
    host: &str,
    port: u16,
    idle_timeout_minutes: u64,
    auto_load_npu: bool,
) -> Result<DaemonStateRecord, String> {
    let precision = resolve_engine_precision(&[]);
    let ple_owned = load_config().ple_sidecar_path;
    spawn_detached_daemon_full(
        host,
        port,
        idle_timeout_minutes,
        auto_load_npu,
        precision,
        ple_owned.as_deref().map(Path::new),
    )
}

pub fn spawn_detached_daemon_full(
    host: &str,
    port: u16,
    idle_timeout_minutes: u64,
    auto_load_npu: bool,
    precision: EnginePrecisionConfig,
    ple_sidecar_path: Option<&Path>,
) -> Result<DaemonStateRecord, String> {
    let exe = env::current_exe().map_err(|e| format!("无法定位当前可执行文件: {e}"))?;
    let mut cmd = Command::new(&exe);
    cmd.args([
        "--daemon-child",
        "--host",
        host,
        "--port",
        &port.to_string(),
        "--idle-timeout",
        &idle_timeout_minutes.to_string(),
    ]);
    if auto_load_npu {
        cmd.arg("--auto-load-npu");
    }
    if let Some(ple) = ple_sidecar_path {
        let s = ple.to_string_lossy();
        if !s.is_empty() {
            cmd.args(["--ple", s.as_ref()]);
        }
    }
    if let Some(mm) = load_config().mmproj_path {
        if !mm.is_empty() {
            cmd.args(["--mmproj", &mm]);
        }
    }
    if precision.is_high_precision() {
        cmd.arg("--high-precision");
    } else if precision.compact_dense_q8 {
        cmd.arg("--dense-q8");
    } else {
        cmd.arg("--dense-q4");
    }
    if !precision.is_high_precision() {
        if precision.sensitive_bf16 {
            cmd.env("TRIFORGE_SENSITIVE_BF16", "1");
        }
        if precision.qsa_kv_precision == QsaKvPrecision::Int4 {
            cmd.env("TRIFORGE_KV_PRECISION", "int4");
        }
        if precision.gdn_state_precision == GdnStatePrecision::Fp32 {
            cmd.env("TRIFORGE_GDN_STATE", "fp32");
        }
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(DETACHED_PROCESS | CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("后台拉起守护进程失败: {e}"))?;
    let spawned_pid = child.id();

    let deadline = Instant::now() + Duration::from_secs(35);
    while Instant::now() < deadline {
        if let Some(rec) = probe_live_daemon() {
            if rec.pid == spawned_pid {
                return Ok(rec);
            }
        }
        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!(
                "本地守护进程提前退出 (status={status})，请执行 `triforge server logs` 查看原因"
            ));
        }
        thread::sleep(Duration::from_millis(120));
    }
    let _ = child.kill();
    let _ = child.wait();
    Err("等待本地守护进程监听端口就绪超时 (35s)，已清理挂起子进程；请执行 `triforge server logs` 查看原因".into())
}

// ============================================================================
// Foundry Local CLI 顶层子命令实现
// ============================================================================

fn catalog_alias_candidates() -> Vec<&'static str> {
    BUILTIN_CATALOG.iter().map(|m| m.alias).collect()
}

pub fn handle_model_command(ctx: &CliContext, args: &[String]) -> i32 {
    if has_flag_any(args, "--help") || has_flag_any(args, "-h") {
        print_subcommand_help(ctx, "model");
        return 0;
    }
    let verb = first_positional_arg(args).unwrap_or_else(|| "list".to_string());
    let verb = verb.as_str();
    let mut cfg = load_config();
    let usable_gib = query_memory_telemetry()
        .map(|m| m.total_usable_gib())
        .unwrap_or(27.80);

    match verb {
        "list" | "ls" | "ps" => {
            let dev_filter = flag_val(args, "--device");
            let type_filter = flag_val(args, "--type");
            let search_q = flag_val(args, "--search").map(|s| s.to_ascii_lowercase());
            let only_cached = has_flag(args, "--cached");
            let only_loaded = has_flag(args, "--loaded") || verb == "ps";
            let verbose = has_flag(args, "-v") || has_flag(args, "--verbose");
            let limit: usize = flag_val(args, "--limit")
                .and_then(|s| s.parse().ok())
                .unwrap_or(50);

            let cached_set = effective_cached_set(&cfg);
            let (_, live_loaded, flm_live, flm_starting) = query_live_loaded_snapshot(&cfg);

            let mut json_rows: Vec<Value> = Vec::new();
            let mut table_rows: Vec<Vec<String>> = Vec::new();

            for m in BUILTIN_CATALOG {
                if let Some(ref d) = dev_filter {
                    if !m.device.eq_ignore_ascii_case(d) {
                        continue;
                    }
                }
                if let Some(ref t) = type_filter {
                    if !m.task.eq_ignore_ascii_case(t) {
                        continue;
                    }
                }
                if let Some(ref q) = search_q {
                    if !m.alias.to_ascii_lowercase().contains(q)
                        && !m.id.to_ascii_lowercase().contains(q)
                        && !m.format.to_ascii_lowercase().contains(q)
                    {
                        continue;
                    }
                }
                let is_cached = cached_set
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(m.id) || x.eq_ignore_ascii_case(m.alias));
                let is_loaded = live_loaded
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(m.id) || x.eq_ignore_ascii_case(m.alias));
                if only_cached && !is_cached {
                    continue;
                }
                if only_loaded && !is_loaded {
                    continue;
                }

                let (adm_ok, adm_note) =
                    check_catalog_admission(m, &live_loaded, usable_gib);
                let state_plain = if is_loaded {
                    "LIVE"
                } else if m.device == "npu" && flm_starting && cfg.npu_model.eq_ignore_ascii_case(m.id) {
                    "LOADING"
                } else if !adm_ok {
                    "BLOCKED"
                } else if is_cached {
                    "CACHED"
                } else {
                    "REMOTE"
                };

                if ctx.json {
                    json_rows.push(json!({
                        "alias": m.alias,
                        "id": m.id,
                        "device": m.device,
                        "task": m.task,
                        "disk_gb": m.disk_gib,
                        "active_ram_gib": m.active_ram_gib,
                        "state": state_plain,
                        "loaded": is_loaded,
                        "cached": is_cached,
                        "admitted": adm_ok,
                        "admission_note": adm_note,
                    }));
                } else {
                    let badge = match state_plain {
                        "LIVE" => ctx.badge_live("LIVE"),
                        "LOADING" => ctx.amber("◐ LOADING"),
                        "BLOCKED" => ctx.badge_blocked("BLOCKED"),
                        "CACHED" => ctx.badge_cached("CACHED"),
                        _ => ctx.badge_remote("REMOTE"),
                    };
                    let dev_col = if m.device == "npu" {
                        ctx.magenta("XDNA2")
                    } else {
                        ctx.cyan("Zen5+iGPU")
                    };
                    let tail = if verbose || !adm_ok {
                        format!("{} {}", m.id, ctx.dim(&format!("[{adm_note}]")))
                    } else {
                        m.id.to_string()
                    };
                    table_rows.push(vec![
                        ctx.bold(m.alias),
                        dev_col,
                        m.task.to_string(),
                        format!("{:.2}G", m.disk_gib),
                        format!("{:.2}G", m.active_ram_gib),
                        badge,
                        tail,
                    ]);
                }
                if table_rows.len().max(json_rows.len()) >= limit {
                    break;
                }
            }

            let (main_g, npu_g) = compute_loaded_memory(&live_loaded);
            if ctx.json {
                let out = json!({
                    "models": json_rows,
                    "flm_sidecar_live": flm_live,
                    "memory": {
                        "usable_gib": (usable_gib * 100.0).round() / 100.0,
                        "npu_shared_cap_gib": (usable_gib * 0.50 * 100.0).round() / 100.0,
                        "main_gib": main_g,
                        "npu_gib": npu_g,
                    }
                });
                println!("{}", qwen4_json::to_string_pretty(&out));
                return 0;
            }

            let title = if only_loaded {
                "TriForge 实时驻留模型 (ps)"
            } else {
                "TriForge 三硅模型目录"
            };
            ctx.print_section(
                title,
                Some(&format!("FLM={}", if flm_live { "live" } else { "standby" })),
            );
            if table_rows.is_empty() {
                println!("{}", ctx.dim("  （当前筛选条件下无匹配模型；执行 `triforge npu load lfm3-1.7b-npu` 可立即加载 NPU 模型）"));
            } else {
                let tbl = ctx.render_table(
                    &["ALIAS", "SILICON", "TASK", "DISK", "WORKSET", "STATE", "MODEL ID"],
                    &table_rows,
                    &[false, false, false, true, true, false, false],
                );
                print!("{tbl}");
            }
            println!(
                "\n内存配额  {}",
                ctx.render_memory_bar(4.20, main_g, npu_g, usable_gib, 24)
            );
            0
        }
        "info" => {
            let sub_args = args.get(1..).unwrap_or(&[]);
            let Some(target) = first_positional_arg(sub_args) else {
                ctx.print_error(
                    "缺少模型名称参数",
                    Some(&format!("用法: {} model info <alias|id>", ctx.bin_name)),
                );
                return 2;
            };
            let Some(m) = resolve_catalog_model(&target) else {
                let hint = suggest_closest(&target, &catalog_alias_candidates(), 4)
                    .map(|c| format!("你是不是想输入 `{c}`？运行 `{} ls` 查看全部模型。", ctx.bin_name))
                    .unwrap_or_else(|| format!("运行 `{} ls` 查看可用别名与 ID。", ctx.bin_name));
                ctx.print_error(&format!("未找到模型 `{target}`"), Some(&hint));
                return 2;
            };
            let (_, live_loaded, _, _) = query_live_loaded_snapshot(&cfg);
            let (adm_ok, adm_note) = check_catalog_admission(m, &live_loaded, usable_gib);
            let is_loaded = live_loaded
                .iter()
                .any(|x| x.eq_ignore_ascii_case(m.id) || x.eq_ignore_ascii_case(m.alias));
            let info = json!({
                "alias": m.alias,
                "id": m.id,
                "device": m.device,
                "task": m.task,
                "engine": m.engine_label,
                "format": m.format,
                "disk_size_gb": m.disk_gib,
                "active_working_set_gib": m.active_ram_gib,
                "context_length": m.context_len,
                "license": m.license,
                "live_loaded": is_loaded,
                "admission_32gb_ok": adm_ok,
                "admission_verdict": adm_note,
                "notes": m.notes,
            });
            println!("{}", qwen4_json::to_string_pretty(&info));
            0
        }
        "download" | "pull" => {
            let sub_args = args.get(1..).unwrap_or(&[]);
            let Some(target) = first_positional_arg(sub_args) else {
                ctx.print_error(
                    "缺少模型名称参数",
                    Some(&format!("用法: {} model download <alias|id> [--modelscope]", ctx.bin_name)),
                );
                return 2;
            };
            let Some(m) = resolve_catalog_model(&target) else {
                let hint = suggest_closest(&target, &catalog_alias_candidates(), 4)
                    .map(|c| format!("你是不是想输入 `{c}`？"))
                    .unwrap_or_else(|| format!("运行 `{} ls` 查看可用模型。", ctx.bin_name));
                ctx.print_error(&format!("未在三硅目录中找到 `{target}`"), Some(&hint));
                return 2;
            };
            let use_ms = has_flag(sub_args, "--modelscope");
            if m.device == "npu" {
                println!(
                    "[XDNA 2 NPU] 正在检查本地 FastFlowLM Q4NX 仓库并拉取 `{}` ...",
                    m.id
                );
                let sup = FlmSidecarSupervisor::new(FlmSidecarConfig {
                    use_modelscope: use_ms,
                    port: cfg.flm_port,
                    ..FlmSidecarConfig::default()
                });
                if let Err(err) = sup.pull_model(m.id) {
                    ctx.print_warn(&format!("拉取 NPU Q4NX 包提示 ({err})；已登记元数据。"));
                }
            } else {
                let dest = Path::new(&cfg.cache_location).join(m.alias);
                let _ = fs::create_dir_all(&dest);
                println!(
                    "[主引擎缓存] 已准备目录: {}\n  -> 补齐分片命令: hf download {} --local-dir \"{}\"",
                    dest.display(),
                    m.id,
                    dest.display()
                );
            }
            if !cfg
                .cached_models
                .iter()
                .any(|x| x.eq_ignore_ascii_case(m.id))
            {
                cfg.cached_models.push(m.id.to_string());
                let _ = save_config(&cfg);
            }
            notify_running_daemon(
                &cfg,
                "/foundry/admin/models",
                &json!({"action": "download", "model": m.id}).to_string(),
            );
            ctx.print_ok(&format!("模型 `{}` ({}) 已标记为 CACHED。", m.alias, m.id));
            0
        }
        "load" => {
            let sub_args = args.get(1..).unwrap_or(&[]);
            let positional = first_positional_arg(sub_args);
            let explicit_dir = flag_val(sub_args, "--model-dir");
            let target_opt = positional.as_deref().or(explicit_dir.as_deref());
            let Some(target) = target_opt else {
                ctx.print_error(
                    "缺少要加载的模型名称或本地 Q4NX 目录",
                    Some(&format!(
                        "用法: {} model load <alias|id|local_q4nx_dir> [--model-dir=<path>] [--start]",
                        ctx.bin_name
                    )),
                );
                return 2;
            };
            let auto_start = has_flag(sub_args, "--start");
            let is_known = resolve_catalog_model(target).is_some()
                || qwen4_hal_npu::inspect_local_q4nx_dir(Path::new(target)).is_some()
                || explicit_dir
                    .as_deref()
                    .map(|d| {
                        let p = Path::new(d);
                        qwen4_hal_npu::inspect_local_q4nx_dir(p).is_some()
                            || p.join("model.safetensors.index.json").exists()
                            || p.join("model.safetensors").exists()
                    })
                    .unwrap_or(false);
            if !is_known {
                let hint = suggest_closest(target, &catalog_alias_candidates(), 4)
                    .map(|c| format!("你是不是想输入 `{c}`？运行 `{} ls` 查看可用模型，或传入含 `model.q4nx` 的本地目录。", ctx.bin_name))
                    .unwrap_or_else(|| format!("运行 `{} ls` 查看可用模型，或传入含 `model.q4nx` 的本地目录。", ctx.bin_name));
                ctx.print_error(&format!("未知模型或无效本地模型目录 `{target}`"), Some(&hint));
                return 2;
            }
            if let Some(m) = resolve_catalog_model(target) {
                let (_, live_loaded, _, _) = query_live_loaded_snapshot(&cfg);
                let (adm_ok, adm_note) = check_catalog_admission(m, &live_loaded, usable_gib);
                if !adm_ok {
                    ctx.print_error(
                        &format!("[32GB 准入守卫拦截] 无法加载 `{}`: {}", m.alias, adm_note),
                        Some(&format!("可先执行 `{} model unload --all` 释放内存后再试。", ctx.bin_name)),
                    );
                    return 1;
                }
            }
            let daemon = match ensure_live_daemon_for_cli(ctx, &cfg, auto_start) {
                Ok(d) => d,
                Err(msg) => {
                    ctx.print_error(
                        &msg,
                        Some(&format!("先运行 `{} server start --port 8000 --ui` 或追加 `--start`。", ctx.bin_name)),
                    );
                    return 1;
                }
            };
            let mut body_obj = json!({"action": "load", "model": target});
            if let Some(ref md) = explicit_dir {
                body_obj["model_dir"] = Value::String(md.clone());
            } else if qwen4_hal_npu::inspect_local_q4nx_dir(Path::new(target)).is_some() {
                body_obj["model_dir"] = Value::String(target.to_string());
            }

            let spin = SpinnerGuard::start(ctx, &format!("正在加载 `{target}` 到目标硅单元..."));
            match call_daemon_json(&daemon, "/foundry/admin/models", &body_obj.to_string(), 75_000) {
                Ok(v) => {
                    let note = v.get_string("note", "已加载");
                    let model_id = v.get_string("model", target);
                    let served_id = v.get_opt_string("served_model_id");
                    let flm_live = v.get_bool("flm_sidecar_live", false);
                    if ctx.json {
                        println!("{}", qwen4_json::to_string_pretty(&v));
                    } else {
                        spin.finish_ok(&format!(
                            "已加载 `{}` | flm_sidecar_live={} | served_id={:?}",
                            model_id, flm_live, served_id
                        ));
                        println!("  说明: {note}");
                    }
                    0
                }
                Err(e) => {
                    spin.finish_err(&e);
                    ctx.print_error(
                        &format!("加载模型 `{target}` 失败: {e}"),
                        Some(&format!("可执行 `{} logs -n 40` 或检查模型目录后重试。", ctx.bin_name)),
                    );
                    1
                }
            }
        }
        "unload" => {
            let sub_args = args.get(1..).unwrap_or(&[]);
            let unload_all = has_flag(sub_args, "--all") || first_positional_arg(sub_args).is_none();
            if let Some(daemon) = probe_live_daemon() {
                let payload = if unload_all {
                    r#"{"action":"unload_all"}"#.to_string()
                } else {
                    let target = first_positional_arg(sub_args).unwrap_or_default();
                    let target_id = resolve_catalog_model(&target)
                        .map(|m| m.id.to_string())
                        .unwrap_or(target);
                    json!({"action": "unload", "model": target_id}).to_string()
                };
                match call_daemon_json(&daemon, "/foundry/admin/models", &payload, 10_000) {
                    Ok(v) => {
                        if ctx.json {
                            println!("{}", qwen4_json::to_string_pretty(&v));
                        } else {
                            let note = v.get_string(
                                "note",
                                if unload_all {
                                    "已卸载全部常驻模型，统一内存已释放回 OS 基线。"
                                } else {
                                    "已从统一内存中卸载目标模型。"
                                },
                            );
                            ctx.print_ok(&note);
                        }
                        return 0;
                    }
                    Err(e) => {
                        ctx.print_error(&format!("卸载请求失败: {e}"), None);
                        return 1;
                    }
                }
            }
            if unload_all {
                cfg.loaded_models.clear();
                let _ = save_config(&cfg);
                if ctx.json {
                    println!(r#"{{"ok":true,"unloaded":"all"}}"#);
                } else {
                    ctx.print_ok("已卸载全部常驻模型，统一内存已释放回 OS 基线。");
                }
                return 0;
            }
            let target = first_positional_arg(sub_args).unwrap_or_default();
            let target_id = resolve_catalog_model(&target)
                .map(|m| m.id.to_string())
                .unwrap_or_else(|| target.clone());
            let before = cfg.loaded_models.len();
            cfg.loaded_models.retain(|x| {
                !x.eq_ignore_ascii_case(&target_id) && !x.eq_ignore_ascii_case(&target)
            });
            let _ = save_config(&cfg);
            if ctx.json {
                println!(
                    "{}",
                    json!({"ok": true, "unloaded": target_id, "changed": cfg.loaded_models.len() < before})
                );
            } else if cfg.loaded_models.len() < before {
                ctx.print_ok(&format!("已从配置中卸载 `{target}`。"));
            } else {
                ctx.print_warn(&format!("模型 `{target}` 当前未处于已加载状态。"));
            }
            0
        }
        _ => {
            let candidates = ["list", "ls", "info", "download", "pull", "load", "unload"];
            let hint = suggest_closest(verb, &candidates, 2)
                .map(|c| format!("你是不是想输入 `{} model {c}`？", ctx.bin_name))
                .unwrap_or_else(|| "可选子命令: list | info | download | load | unload".to_string());
            ctx.print_error(&format!("未知 model 子命令 `{verb}`"), Some(&hint));
            2
        }
    }
}

pub fn handle_server_command(
    ctx: &CliContext,
    args: &[String],
) -> Result<Option<ServerForegroundLaunch>, i32> {
    if has_flag_any(args, "--help") || has_flag_any(args, "-h") {
        print_subcommand_help(ctx, "server");
        return Ok(None);
    }
    let verb = first_positional_arg(args).unwrap_or_else(|| "status".to_string());
    let verb = verb.as_str();
    let mut cfg = load_config();

    match verb {
        "start" => {
            if let Some(h) = flag_val(args, "--host") {
                cfg.host = h;
            }
            if let Some(p) = flag_val(args, "--port").and_then(|s| s.parse::<u16>().ok()) {
                cfg.port = p;
            }
            if let Some(idle) =
                flag_val(args, "--idle-timeout").and_then(|s| s.parse::<u64>().ok())
            {
                cfg.idle_timeout_minutes = idle;
            }
            if let Some(md) = flag_val(args, "--model-dir") {
                cfg.primary_model_dir = Some(md);
            }
            if let Some(ple) = flag_val(args, "--ple") {
                cfg.ple_sidecar_path = if ple.is_empty() { None } else { Some(ple) };
            }
            if let Some(mm) = flag_val(args, "--mmproj") {
                cfg.mmproj_path = if mm.is_empty() { None } else { Some(mm) };
            }
            let _ = save_config(&cfg);

            let open_ui = has_flag(args, "--ui");
            let foreground = has_flag(args, "--foreground");
            let auto_load_npu = has_flag(args, "--spawn-flm") || has_flag(args, "--auto-load-npu");

            if let Some(live) = probe_live_daemon() {
                if cfg.port == 0 || live.bound_port == cfg.port {
                    let ui_url = format!("http://{}:{}/ui", live.host, live.bound_port);
                    if ctx.json {
                        println!(
                            "{}",
                            json!({
                                "ok": true,
                                "already_running": true,
                                "pid": live.pid,
                                "openai_url": format!("http://{}:{}/v1", live.host, live.bound_port),
                                "ui_url": ui_url,
                            })
                        );
                    } else {
                        ctx.print_ok(&format!(
                            "服务已在运行中 (PID={}) | API: http://{}:{}/v1 | Web UI: {}",
                            live.pid, live.host, live.bound_port, ui_url
                        ));
                    }
                    if open_ui {
                        open_browser_url(&ui_url);
                    }
                    return Ok(None);
                }
                let _ = stop_running_daemon();
            }

            if foreground {
                return Ok(Some(ServerForegroundLaunch {
                    host: cfg.host,
                    port: cfg.port,
                    idle_timeout_minutes: cfg.idle_timeout_minutes,
                    open_ui,
                    auto_load_npu,
                }));
            }

            let precision = resolve_engine_precision(args);
            let spin = SpinnerGuard::start(ctx, &format!("正在后台启动 TriForge 守护进程 ({}:{}, {})...", cfg.host, cfg.port, precision.profile_label()));
            match spawn_detached_daemon_full(
                &cfg.host,
                cfg.port,
                cfg.idle_timeout_minutes,
                auto_load_npu,
                precision,
                cfg.ple_sidecar_path.as_deref().map(Path::new),
            ) {
                Ok(rec) => {
                    let ui_url = format!("http://{}:{}/ui", rec.host, rec.bound_port);
                    if ctx.json {
                        println!(
                            "{}",
                            json!({
                                "ok": true,
                                "already_running": false,
                                "pid": rec.pid,
                                "openai_url": format!("http://{}:{}/v1", rec.host, rec.bound_port),
                                "ui_url": ui_url,
                                "idle_timeout_minutes": rec.idle_timeout_minutes,
                                "precision_profile": precision.profile_label(),
                            })
                        );
                    } else {
                        spin.finish_ok(&format!("TriForge 后台守护进程已就绪 (PID={})", rec.pid));
                        println!("  OpenAI 兼容端点 : http://{}:{}/v1", rec.host, rec.bound_port);
                        println!("  可视化管理控制台 : {ui_url}");
                        println!("  数值精度档位     : {} (dense={}, sensitive_bf16={}, kv={}, gdn={})",
                            precision.profile_label(),
                            if precision.compact_dense_q8 { "q8" } else { "q4" },
                            precision.sensitive_bf16,
                            precision.qsa_kv_precision.as_str(),
                            precision.gdn_state_precision.as_str(),
                        );
                        println!(
                            "  空闲超时策略     : {}",
                            if rec.idle_timeout_minutes == 0 {
                                "0m (永不自动休眠)".to_string()
                            } else {
                                format!("{} 分钟无请求自动释放内存", rec.idle_timeout_minutes)
                            }
                        );
                        println!(
                            "  {}",
                            ctx.dim(&format!(
                                "下一步: 执行 `{} model load lfm3-1.7b-npu` 或在控制台顶部点击『加载 NPU』",
                                ctx.bin_name
                            ))
                        );
                    }
                    if open_ui {
                        open_browser_url(&ui_url);
                    }
                    Ok(None)
                }
                Err(e) => {
                    spin.finish_err(&e);
                    ctx.print_error(
                        &format!("启动服务失败: {e}"),
                        Some(&format!("请执行 `{} server logs` 查看失败原因，或换用 `--port=0`。", ctx.bin_name)),
                    );
                    Err(1)
                }
            }
        }
        "stop" => match stop_running_daemon() {
            Ok(Some(rec)) => {
                if ctx.json {
                    println!(
                        "{}",
                        json!({"ok": true, "stopped": true, "pid": rec.pid, "port": rec.bound_port})
                    );
                } else {
                    ctx.print_ok(&format!(
                        "已优雅停止本地服务 (PID={}, 原端口 {}:{})",
                        rec.pid, rec.host, rec.bound_port
                    ));
                }
                Ok(None)
            }
            Ok(None) => {
                if ctx.json {
                    println!(r#"{{"ok":true,"stopped":false,"note":"already stopped"}}"#);
                } else {
                    ctx.print_warn("本地服务当前未运行。");
                }
                Ok(None)
            }
            Err(e) => {
                ctx.print_error(&format!("停止服务出错: {e}"), None);
                Err(1)
            }
        },
        "restart" => {
            let _ = stop_running_daemon();
            let mut forwarded = vec!["start".to_string()];
            forwarded.extend(args.iter().skip(1).cloned());
            handle_server_command(ctx, &forwarded)
        }
        "status" => {
            if ctx.json {
                let (live, live_loaded, flm_live, flm_starting) = query_live_loaded_snapshot(&cfg);
                let out = json!({
                    "running": live.is_some(),
                    "pid": live.as_ref().map(|r| r.pid).unwrap_or(0),
                    "host": live.as_ref().map(|r| r.host.as_str()).unwrap_or(&cfg.host),
                    "port": live.as_ref().map(|r| r.bound_port).unwrap_or(cfg.port),
                    "uptime_sec": live.as_ref().map(|r| now_unix_secs().saturating_sub(r.started_unix_sec)).unwrap_or(0),
                    "flm_sidecar_live": flm_live,
                    "flm_sidecar_starting": flm_starting,
                    "npu_policy": cfg.npu_policy,
                    "flm_port": cfg.flm_port,
                    "loaded_models": live_loaded,
                });
                println!("{}", qwen4_json::to_string_pretty(&out));
            } else {
                print_server_status(ctx, &cfg);
            }
            Ok(None)
        }
        "logs" => {
            let lines: usize = flag_val(args, "-n")
                .or_else(|| flag_val(args, "--lines"))
                .and_then(|s| s.parse().ok())
                .unwrap_or(50);
            let follow = has_flag(args, "-f") || has_flag(args, "--follow");
            let log_p = daemon_log_path();
            ctx.print_section(&format!("守护进程日志 ({})", log_p.display()), None);
            for ln in read_last_log_lines(lines) {
                println!("{ln}");
            }
            if follow {
                let mut last_len = fs::metadata(&log_p).map(|m| m.len()).unwrap_or(0);
                loop {
                    thread::sleep(Duration::from_millis(500));
                    if let Ok(mut f) = fs::File::open(&log_p) {
                        if let Ok(meta) = f.metadata() {
                            if meta.len() > last_len {
                                use std::io::{Seek, SeekFrom};
                                let _ = f.seek(SeekFrom::Start(last_len));
                                let mut chunk = String::new();
                                if f.read_to_string(&mut chunk).is_ok() {
                                    print!("{chunk}");
                                    let _ = io::stdout().flush();
                                }
                                last_len = meta.len();
                            }
                        }
                    }
                }
            }
            Ok(None)
        }
        "ui" => {
            if let Some(live) = probe_live_daemon() {
                let url = format!("http://{}:{}/ui", live.host, live.bound_port);
                ctx.print_ok(&format!("正在浏览器中打开可视化管理控制台: {url}"));
                open_browser_url(&url);
                Ok(None)
            } else {
                handle_server_command(ctx, &["start".to_string(), "--ui".to_string()])
            }
        }
        _ => {
            let candidates = ["start", "stop", "restart", "status", "logs", "ui"];
            let hint = suggest_closest(verb, &candidates, 2)
                .map(|c| format!("你是不是想输入 `{} server {c}`？", ctx.bin_name))
                .unwrap_or_else(|| "可选子命令: start | stop | restart | status | logs | ui".to_string());
            ctx.print_error(&format!("未知 server 子命令 `{verb}`"), Some(&hint));
            Err(2)
        }
    }
}

pub struct ServerForegroundLaunch {
    pub host: String,
    pub port: u16,
    pub idle_timeout_minutes: u64,
    pub open_ui: bool,
    pub auto_load_npu: bool,
}

#[cfg(target_os = "windows")]
fn is_triforge_process_pid(pid: u32) -> bool {
    use std::ffi::c_void;
    if pid == 0 || pid == std::process::id() {
        return false;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(desired_access: u32, inherit_handle: i32, process_id: u32) -> *mut c_void;
        fn QueryFullProcessImageNameW(
            h_process: *mut c_void,
            flags: u32,
            exe_name: *mut u16,
            size: *mut u32,
        ) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return false;
        }
        let mut buf = [0u16; 1024];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(h, 0, buf.as_mut_ptr(), &mut len);
        let _ = CloseHandle(h);
        if ok == 0 || len == 0 {
            return false;
        }
        let img = String::from_utf16_lossy(&buf[..len as usize]).to_ascii_lowercase();
        img.ends_with("triforge.exe")
            || img.ends_with("qwen4.exe")
            || img.ends_with("qwen4-baremetal.exe")
            || img.contains("triforge")
    }
}

pub fn stop_running_daemon() -> Result<Option<DaemonStateRecord>, String> {
    let Some(rec) = probe_live_daemon().or_else(load_daemon_state) else {
        clear_daemon_state();
        return Ok(None);
    };
    let _ = raw_http_request(
        &rec.host,
        rec.bound_port,
        "POST",
        "/foundry/admin/service",
        Some(r#"{"action":"stop"}"#),
        800,
    );
    let deadline = Instant::now() + Duration::from_millis(2500);
    while Instant::now() < deadline {
        if probe_live_daemon().is_none() {
            clear_daemon_state();
            return Ok(Some(rec));
        }
        thread::sleep(Duration::from_millis(100));
    }
    #[cfg(target_os = "windows")]
    if is_triforge_process_pid(rec.pid) {
        let _ = Command::new("taskkill")
            .args(["/PID", &rec.pid.to_string(), "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    clear_daemon_state();
    Ok(Some(rec))
}

pub fn print_server_status(ctx: &CliContext, cfg: &FoundryRuntimeConfig) {
    let (live, live_loaded, flm_live, flm_starting) = query_live_loaded_snapshot(cfg);
    if let Some(rec) = live {
        let uptime = now_unix_secs().saturating_sub(rec.started_unix_sec);
        println!(
            "服务状态         : {} (PID {}, Uptime {}s)",
            ctx.badge_live("RUNNING"),
            rec.pid,
            uptime
        );
        println!(
            "OpenAI 接口      : http://{}:{}/v1",
            rec.host, rec.bound_port
        );
        println!(
            "Web 控制台       : http://{}:{}/ui",
            rec.host, rec.bound_port
        );
        println!(
            "空闲超时         : {}",
            if rec.idle_timeout_minutes == 0 {
                "0m (常驻)".to_string()
            } else {
                format!("{} minutes", rec.idle_timeout_minutes)
            }
        );
    } else {
        println!(
            "服务状态         : {} (配置端口 {}:{})",
            ctx.badge_remote("STOPPED"),
            cfg.host,
            if cfg.port == 0 {
                "dynamic".to_string()
            } else {
                cfg.port.to_string()
            }
        );
    }
    println!(
        "XDNA 2 NPU       : {} (FLM :{} · policy={})",
        if flm_live {
            ctx.badge_live("LIVE")
        } else if flm_starting {
            ctx.amber("◐ STARTING")
        } else {
            ctx.badge_cached("STANDBY")
        },
        cfg.flm_port,
        cfg.npu_policy
    );
    println!(
        "实机驻留模型     : {}",
        if live_loaded.is_empty() {
            "无（待命）".to_string()
        } else {
            live_loaded.join(", ")
        }
    );
}

pub fn handle_cache_command(ctx: &CliContext, args: &[String]) -> i32 {
    if has_flag_any(args, "--help") || has_flag_any(args, "-h") {
        print_subcommand_help(ctx, "cache");
        return 0;
    }
    let verb = first_positional_arg(args).unwrap_or_else(|| "location".to_string());
    let verb = verb.as_str();
    let mut cfg = load_config();

    match verb {
        "location" | "dir" => {
            if ctx.json {
                println!("{}", json!({"cache_location": cfg.cache_location}));
            } else {
                println!("{}", cfg.cache_location);
            }
            0
        }
        "list" | "ls" => {
            let cached = effective_cached_set(&cfg);
            let mut json_items = Vec::new();
            let mut rows = Vec::new();
            let mut total_gb = 0.0;
            for id in &cached {
                if let Some(m) = resolve_catalog_model(id) {
                    total_gb += m.disk_gib;
                    json_items.push(json!({"alias": m.alias, "disk_gb": m.disk_gib, "id": m.id}));
                    rows.push(vec![
                        ctx.bold(m.alias),
                        format!("{:.2} GB", m.disk_gib),
                        m.id.to_string(),
                    ]);
                } else {
                    json_items.push(json!({"alias": "custom-local", "disk_gb": null, "id": id}));
                    rows.push(vec!["custom-local".into(), "n/a".into(), id.clone()]);
                }
            }
            if ctx.json {
                println!(
                    "{}",
                    json!({"cache_location": cfg.cache_location, "total_gb": total_gb, "models": json_items})
                );
            } else {
                ctx.print_section("TriForge 本地模型缓存", Some(&cfg.cache_location));
                let tbl = ctx.render_table(&["ALIAS", "DISK", "MODEL ID"], &rows, &[false, true, false]);
                print!("{tbl}");
                println!("\n已缓存模型总数: {} | 估算总体积: {:.2} GB", cached.len(), total_gb);
            }
            0
        }
        "cd" => {
            let sub_args = args.get(1..).unwrap_or(&[]);
            let Some(new_dir) = first_positional_arg(sub_args) else {
                ctx.print_error(
                    "缺少新缓存目录路径",
                    Some(&format!("用法: {} cache cd <NEW_CACHE_DIRECTORY>", ctx.bin_name)),
                );
                return 2;
            };
            if let Err(e) = fs::create_dir_all(&new_dir) {
                ctx.print_error(&format!("无法创建目标缓存目录 `{new_dir}`: {e}"), None);
                return 1;
            }
            cfg.cache_location = new_dir.clone();
            let _ = save_config(&cfg);
            notify_running_daemon(
                &cfg,
                "/foundry/admin/cache",
                &json!({"action": "cd", "path": new_dir}).to_string(),
            );
            ctx.print_ok(&format!("已将本地模型缓存目录切换至: {}", cfg.cache_location));
            0
        }
        "remove" | "rm" => {
            let sub_args = args.get(1..).unwrap_or(&[]);
            let force = has_flag(sub_args, "--force") || has_flag(sub_args, "-f");
            let remove_all = has_flag(sub_args, "--all");
            if remove_all {
                if !force {
                    ctx.print_error(
                        "清理全部缓存需要安全确认参数 `--force`",
                        Some(&format!("示例: {} cache remove --all --force", ctx.bin_name)),
                    );
                    return 2;
                }
                cfg.loaded_models.clear();
                cfg.cached_models.clear();
                let _ = save_config(&cfg);
                notify_running_daemon(&cfg, "/foundry/admin/cache", r#"{"action":"clear"}"#);
                ctx.print_ok("已清空全部已注册模型缓存记录。");
                return 0;
            }
            let Some(target) = first_positional_arg(sub_args) else {
                ctx.print_error(
                    "缺少要移除的模型标识",
                    Some(&format!("用法: {} cache remove <alias|id> [--force]", ctx.bin_name)),
                );
                return 2;
            };
            let target_id = resolve_catalog_model(&target)
                .map(|m| m.id.to_string())
                .unwrap_or_else(|| target.clone());
            let is_loaded = cfg
                .loaded_models
                .iter()
                .any(|x| x.eq_ignore_ascii_case(&target_id));
            if is_loaded && !force {
                ctx.print_error(
                    &format!("模型 `{target}` 当前处于 LOADED 状态"),
                    Some(&format!("请先 `{0} model unload {target}` 或附加 `--force`。", ctx.bin_name)),
                );
                return 1;
            }
            cfg.loaded_models
                .retain(|x| !x.eq_ignore_ascii_case(&target_id));
            cfg.cached_models
                .retain(|x| !x.eq_ignore_ascii_case(&target_id));
            let _ = save_config(&cfg);
            notify_running_daemon(
                &cfg,
                "/foundry/admin/models",
                &json!({"action": "remove_cache", "model": target_id}).to_string(),
            );
            ctx.print_ok(&format!("已移除模型 `{target}` 的本地缓存索引。"));
            0
        }
        _ => {
            let hint = suggest_closest(verb, &["location", "list", "cd", "remove"], 2)
                .map(|c| format!("你是不是想输入 `{} cache {c}`？", ctx.bin_name))
                .unwrap_or_else(|| "可选: location | list | cd | remove".to_string());
            ctx.print_error(&format!("未知 cache 子命令 `{verb}`"), Some(&hint));
            2
        }
    }
}

pub fn handle_config_command(ctx: &CliContext, args: &[String]) -> i32 {
    if has_flag_any(args, "--help") || has_flag_any(args, "-h") {
        print_subcommand_help(ctx, "config");
        return 0;
    }
    let verb = first_positional_arg(args).unwrap_or_else(|| "show".to_string());
    let verb = verb.as_str();
    let mut cfg = load_config();
    match verb {
        "show" | "list" => {
            println!("{}", qwen4_json::to_string_pretty(&cfg));
            0
        }
        "set" => {
            let mut changed = false;
            if let Some(h) = flag_val(args, "--host") {
                cfg.host = h;
                changed = true;
            }
            if let Some(p) = flag_val(args, "--port").and_then(|v| v.parse::<u16>().ok()) {
                cfg.port = p;
                changed = true;
            }
            if let Some(fp) = flag_val(args, "--flm-port").and_then(|v| v.parse::<u16>().ok()) {
                cfg.flm_port = fp;
                changed = true;
            }
            if let Some(idle) =
                flag_val(args, "--idle-timeout").and_then(|v| v.parse::<u64>().ok())
            {
                cfg.idle_timeout_minutes = idle;
                changed = true;
            }
            if let Some(pol) = flag_val(args, "--npu-policy") {
                match NpuRoutingPolicy::parse(&pol) {
                    Ok(p) => {
                        cfg.npu_policy = p.as_str().to_string();
                        changed = true;
                    }
                    Err(e) => {
                        ctx.print_error(&e, Some("可选值: auto | battery-first | prepass | explicit | off"));
                        return 2;
                    }
                }
            }
            if let Some(nm) = flag_val(args, "--npu-model") {
                cfg.npu_model = nm;
                changed = true;
            }
            if let Some(fnm) = flag_val(args, "--fast-npu-model") {
                cfg.fast_npu_model = if fnm.is_empty() || fnm == "none" {
                    None
                } else {
                    Some(fnm)
                };
                changed = true;
            }
            if let Some(ni) =
                flag_val(args, "--npu-idle-timeout").and_then(|v| v.parse::<u64>().ok())
            {
                cfg.npu_idle_timeout_minutes = ni;
                changed = true;
            }
            if let Some(nc) = flag_val(args, "--npu-ctx-len").and_then(|v| v.parse::<usize>().ok())
            {
                cfg.npu_ctx_len = nc.clamp(512, 32768);
                changed = true;
            }
            if let Some(nt) = flag_val(args, "--npu-text-only") {
                cfg.npu_text_only = matches!(nt.to_ascii_lowercase().as_str(), "1" | "true" | "on");
                changed = true;
            }
            if let Some(pm) = flag_val(args, "--npu-pmode") {
                if pm != "auto" && NpuPowerMode::parse(&pm).is_err() {
                    ctx.print_error(
                        &format!("无效的 --npu-pmode: {pm}"),
                        Some("可选值: auto | powersaver | balanced | performance | turbo"),
                    );
                    return 2;
                }
                cfg.npu_pmode = pm;
                changed = true;
            }
            if let Some(mtp) = flag_val(args, "--mtp-draft").and_then(|v| v.parse::<usize>().ok()) {
                cfg.mtp_draft_depth = mtp.clamp(0, 8);
                changed = true;
            }
            if let Some(cd) = flag_val(args, "--cache-dir") {
                let _ = fs::create_dir_all(&cd);
                cfg.cache_location = cd;
                changed = true;
            }
            if let Some(md) = flag_val(args, "--model-dir") {
                cfg.primary_model_dir = if md.is_empty() { None } else { Some(md) };
                changed = true;
            }
            if let Some(ple) = flag_val(args, "--ple") {
                cfg.ple_sidecar_path = if ple.is_empty() { None } else { Some(ple) };
                changed = true;
            }
            if let Some(mm) = flag_val(args, "--mmproj") {
                cfg.mmproj_path = if mm.is_empty() { None } else { Some(mm) };
                changed = true;
            }
            if !changed {
                ctx.print_error(
                    "未检测到任何配置参数",
                    Some("可用标志: --host --port --flm-port --idle-timeout --npu-policy --npu-model --fast-npu-model --npu-idle-timeout --npu-ctx-len --npu-text-only --npu-pmode --mtp-draft --cache-dir --model-dir --ple --mmproj"),
                );
                return 2;
            }
            if let Err(e) = save_config(&cfg) {
                ctx.print_error(&format!("写入配置文件失败: {e}"), None);
                return 1;
            }
            notify_running_daemon(
                &cfg,
                "/foundry/admin/service",
                &json!({
                    "action": "configure",
                    "host": cfg.host,
                    "port": cfg.port,
                    "flm_port": cfg.flm_port,
                    "idle_timeout_minutes": cfg.idle_timeout_minutes,
                    "npu_policy": cfg.npu_policy,
                    "npu_idle_timeout_minutes": cfg.npu_idle_timeout_minutes,
                    "npu_ctx_len": cfg.npu_ctx_len,
                    "npu_text_only": cfg.npu_text_only,
                    "fast_npu_model": cfg.fast_npu_model,
                    "mtp_draft_depth": cfg.mtp_draft_depth,
                    "ple_sidecar_path": cfg.ple_sidecar_path,
                    "mmproj_path": cfg.mmproj_path,
                })
                .to_string(),
            );
            if ctx.json {
                println!("{}", qwen4_json::to_string_pretty(&cfg));
            } else {
                ctx.print_ok(&format!("已持久化更新配置 ({})", config_file_path().display()));
                println!("{}", qwen4_json::to_string_pretty(&cfg));
            }
            0
        }
        _ => {
            ctx.print_error(&format!("未知 config 子命令 `{verb}`"), Some("可选: show | set"));
            2
        }
    }
}

/// `triforge status` / `triforge report` 全栈综合状态与实时 `--watch` 仪表盘
pub fn handle_status_or_report(ctx: &CliContext, force_json: bool, args: &[String]) -> i32 {
    if has_flag_any(args, "--help") || has_flag_any(args, "-h") {
        print_subcommand_help(ctx, "status");
        return 0;
    }
    let as_json = force_json || ctx.json;
    let watch = !as_json && (has_flag_any(args, "--watch") || has_flag_any(args, "-w"));
    let once = has_flag_any(args, "--once");

    loop {
        let cfg = load_config();
        let mem = query_memory_telemetry().ok();
        let usable_gib = mem.map(|m| m.total_usable_gib()).unwrap_or(27.80);
        let avail_gib = mem.map(|m| m.available_gib()).unwrap_or(18.00);
        let pwr = query_power_supply_telemetry();
        let isa = CpuIsaCapabilities::detect();
        let rocm_info = RocmDriverContext::try_initialize(0)
            .ok()
            .map(|c| format!("{} ({}, {} CUs, {})", c.identity.name, c.identity.gcn_arch_name, c.identity.compute_units, c.identity.dll_loaded));
        let npu_rep = probe_xdna2_environment(cfg.flm_port);
        let (daemon, live_loaded, flm_live, _) = query_live_loaded_snapshot(&cfg);
        let (main_gib, npu_gib) = compute_loaded_memory(&live_loaded);

        if as_json {
            let rep = json!({
                "version": "2.2.1",
                "config_path": config_file_path().to_string_lossy().into_owned(),
                "daemon": daemon,
                "live_loaded_models": live_loaded,
                "flm_sidecar_live": flm_live,
                "memory": {
                    "installed_physical_gib": 32.0,
                    "windows_usable_gib": (usable_gib * 100.0).round() / 100.0,
                    "windows_available_gib": (avail_gib * 100.0).round() / 100.0,
                    "npu_shared_wall_gib": (usable_gib * 0.50 * 100.0).round() / 100.0,
                    "loaded_main_engine_gib": main_gib,
                    "loaded_npu_engine_gib": npu_gib,
                },
                "power": {
                    "on_battery": pwr.on_battery,
                    "battery_percent": pwr.battery_percent,
                },
                "zen5_isa": {
                    "avx512f": isa.avx512f,
                    "avx512vbmi": isa.avx512vbmi,
                    "avx512vnni": isa.avx512vnni,
                    "avx512bf16": isa.avx512bf16,
                },
                "radeon_880m_rocm": rocm_info,
                "xdna2_npu": npu_rep,
                "config": cfg,
            });
            println!("{}", qwen4_json::to_string_pretty(&rep));
            return 0;
        }

        if watch && ctx.stdout_tty && !once {
            print!("\x1b[2J\x1b[H");
        }
        ctx.print_section(
            "TriForge HyperEngine v2.2.1 · 三硅实时控制面",
            Some(if watch { "WATCH 1.0s (Ctrl+C 退出)" } else { "Foundry Local CLI" }),
        );
        print_server_status(ctx, &cfg);
        println!(
            "32 GB 统一内存   : {}",
            ctx.render_memory_bar(4.20, main_gib, npu_gib, usable_gib, 22)
        );
        println!(
            "实机空闲 / 供电  : {:.2} GiB Available | {} ({}%)",
            avail_gib,
            if pwr.on_battery { ctx.amber("电池供电") } else { ctx.green("AC 外接供电") },
            pwr.battery_percent
        );
        println!(
            "Zen 5 CPU        : VBMI={} · VNNI={} · BF16={}",
            isa.avx512vbmi, isa.avx512vnni, isa.avx512bf16
        );
        println!(
            "Radeon 880M iGPU : {}",
            rocm_info.unwrap_or_else(|| "未检出 amdhip64*.dll (Zen 5 AVX-512 运行)".into())
        );
        println!(
            "XDNA 2 NPU       : {} | 驱动 {} | {}",
            npu_rep.npu_device_name,
            npu_rep.driver_version.as_deref().unwrap_or("未检出"),
            npu_rep.flm_binary_path.as_deref().unwrap_or("未检出 flm.exe")
        );
        println!("缓存根目录       : {}", cfg.cache_location);

        if !watch || once {
            break;
        }
        thread::sleep(Duration::from_secs(1));
    }
    0
}

/// `triforge run` / `triforge chat` / `triforge complete`：支持流式 SSE、真多轮上下文、管道 stdin 与 REPL 斜杠指令
pub fn handle_run_or_chat(ctx: &CliContext, verb: &str, args: &[String]) -> i32 {
    if has_flag_any(args, "--help") || has_flag_any(args, "-h") {
        print_subcommand_help(ctx, verb);
        return 0;
    }

    let cfg = load_config();
    let (_, live_loaded, flm_live, _) = query_live_loaded_snapshot(&cfg);
    let has_primary_dir = resolve_effective_primary_model_dir(&cfg).is_some();
    let default_model = if has_primary_dir {
        "qwen4-35b-bnb4"
    } else if flm_live
        || !live_loaded.is_empty()
        || resolve_local_npu_model_dir(&cfg, &cfg.npu_model).is_some()
    {
        "lfm3-1.7b-npu"
    } else {
        "qwen4-35b-bnb4"
    };

    let (mut current_model, prompt_arg) = collect_model_and_prompt(args, default_model);
    let mut effort_str = flag_val(args, "--effort").unwrap_or_else(|| "auto".to_string());
    let no_think = has_flag_any(args, "--no-think");
    if no_think {
        effort_str = "off".to_string();
    }
    let max_tokens: usize = flag_val(args, "--max-tokens")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024);

    let daemon = match probe_live_daemon() {
        Some(d) => d,
        None => {
            let spin = SpinnerGuard::start(ctx, "正在自动拉起 TriForge 本地三硅服务...");
            match spawn_detached_daemon(&cfg.host, cfg.port, cfg.idle_timeout_minutes) {
                Ok(d) => {
                    spin.finish_ok(&format!("守护进程已就绪 (http://{}:{}/v1)", d.host, d.bound_port));
                    d
                }
                Err(e) => {
                    spin.finish_err(&e);
                    ctx.print_error(&format!("无法自动启动本地服务: {e}"), None);
                    return 1;
                }
            }
        }
    };

    if let Err(e) = ensure_model_ready_if_npu(ctx, &daemon, &cfg, &current_model) {
        ctx.print_warn(&e);
    }

    // 管道 stdin 单次执行（`echo "..." | triforge run` 或 `cat x | triforge complete model "prompt"`）
    if !ctx.stdin_tty && verb != "chat" {
        let mut piped = String::new();
        let _ = io::stdin().read_to_string(&mut piped);
        let piped_trim = piped.trim();
        let combined = match (prompt_arg.as_deref(), piped_trim.is_empty()) {
            (Some(p), false) => format!("{p}\n\n{piped_trim}"),
            (Some(p), true) => p.to_string(),
            (None, false) => piped_trim.to_string(),
            (None, true) => {
                ctx.print_error("标准输入为空且未提供提示词", Some(&format!("用法: {} {verb} <model> \"<prompt>\"", ctx.bin_name)));
                return 2;
            }
        };
        let mut history = vec![json!({"role": "user", "content": combined})];
        let model_id = resolve_catalog_model(&current_model)
            .map(|m| m.id.to_string())
            .unwrap_or(current_model);
        return execute_chat_turn(
            ctx,
            &daemon,
            &model_id,
            &mut history,
            &effort_str,
            no_think,
            max_tokens,
        );
    }

    // 命令行单次参数补全（`triforge complete ...` 或 `triforge run <model> "<prompt>"`）
    if verb == "complete" || prompt_arg.is_some() {
        let Some(prompt) = prompt_arg else {
            ctx.print_error(
                "缺少提示词参数",
                Some(&format!("用法: {} complete <model> \"<prompt>\" [--effort=auto|off|low|high|xhigh]", ctx.bin_name)),
            );
            return 2;
        };
        let mut history = vec![json!({"role": "user", "content": prompt})];
        let model_id = resolve_catalog_model(&current_model)
            .map(|m| m.id.to_string())
            .unwrap_or(current_model);
        return execute_chat_turn(
            ctx,
            &daemon,
            &model_id,
            &mut history,
            &effort_str,
            no_think,
            max_tokens,
        );
    }

    // 多轮对话 REPL（支持管道多行及交互终端）
    let mut history: Vec<Value> = Vec::new();
    let show_prompts = ctx.stdin_tty && !ctx.json && !ctx.quiet;
    if show_prompts {
        ctx.print_section(
            "TriForge 多轮流式对话 (REPL)",
            Some(&format!("http://{}:{}/v1", daemon.host, daemon.bound_port)),
        );
        println!(
            "  模型={} | 思考={} | 输入 `/help` 查看交互命令，`/exit` 退出",
            ctx.bold(&current_model),
            ctx.cyan(&effort_str)
        );
    }

    let stdin = io::stdin();
    loop {
        if show_prompts {
            print!("\n{} ", ctx.bold(&ctx.cyan("you>")));
            let _ = io::stdout().flush();
        }
        let mut line = String::new();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim().trim_start_matches('\u{feff}').trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('/') {
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            match parts[0] {
                "/exit" | "/quit" => break,
                "/help" => {
                    println!("  /model <alias>     切换模型（如 lfm3-1.7b-npu / qwen4-35b-bnb4）");
                    println!("  /effort <mode>     切换思考强度（auto | off | low | high | xhigh）");
                    println!("  /clear             清空多轮对话历史");
                    println!("  /history           查看当前对话轮数与摘要");
                    println!("  /status            查看实时服务与 NPU 状态");
                    println!("  /npu load | stop   快捷加载或卸载 XDNA 2 NPU");
                    println!("  /exit              退出对话");
                }
                "/clear" => {
                    history.clear();
                    ctx.print_ok("已清空多轮上下文历史。");
                }
                "/history" => {
                    println!("当前多轮上下文共 {} 条消息（{} 轮）:", history.len(), history.len() / 2);
                    for (i, msg) in history.iter().enumerate() {
                        let role = msg.get_string("role", "?");
                        let txt = msg.get_string("content", "");
                        let preview: String = txt.chars().take(64).collect();
                        println!("  [{}] {}: {}", i + 1, role, preview.replace('\n', " "));
                    }
                }
                "/model" => {
                    if let Some(m_arg) = parts.get(1) {
                        current_model = (*m_arg).to_string();
                        if let Err(e) = ensure_model_ready_if_npu(ctx, &daemon, &cfg, &current_model) {
                            ctx.print_warn(&e);
                        }
                        ctx.print_ok(&format!("已切换对话模型为 `{current_model}`"));
                    } else {
                        println!("当前模型: `{current_model}`");
                    }
                }
                "/effort" => {
                    if let Some(ef) = parts.get(1) {
                        effort_str = (*ef).to_string();
                        ctx.print_ok(&format!("思考强度已设置为 `{effort_str}`"));
                    } else {
                        println!("当前思考强度: `{effort_str}`");
                    }
                }
                "/status" => print_server_status(ctx, &cfg),
                "/npu" => {
                    let sub = parts.get(1).copied().unwrap_or("status");
                    let owned: Vec<String> = parts.iter().skip(2).map(|s| (*s).to_string()).collect();
                    let _ = handle_npu_lifecycle(ctx, sub, &owned);
                }
                other => ctx.print_warn(&format!("未知斜杠指令 `{other}`，输入 `/help` 查看列表")),
            }
            continue;
        }
        if trimmed == "exit" {
            break;
        }

        history.push(json!({"role": "user", "content": trimmed}));
        let model_id = resolve_catalog_model(&current_model)
            .map(|m| m.id.to_string())
            .unwrap_or_else(|| current_model.clone());
        let rc = execute_chat_turn(
            ctx,
            &daemon,
            &model_id,
            &mut history,
            &effort_str,
            no_think,
            max_tokens,
        );
        if rc != 0 {
            history.pop();
        }
    }
    0
}

fn ensure_model_ready_if_npu(
    ctx: &CliContext,
    daemon: &DaemonStateRecord,
    cfg: &FoundryRuntimeConfig,
    model_arg: &str,
) -> Result<(), String> {
    let target_is_npu = resolve_catalog_model(model_arg)
        .map(|m| m.device == "npu")
        .unwrap_or(false)
        || qwen4_hal_npu::inspect_local_q4nx_dir(Path::new(model_arg)).is_some();
    if target_is_npu && !probe_xdna2_environment(cfg.flm_port).sidecar_server_live {
        let mut load_payload = json!({"action": "load", "model": model_arg});
        if qwen4_hal_npu::inspect_local_q4nx_dir(Path::new(model_arg)).is_some() {
            load_payload["model_dir"] = Value::String(model_arg.to_string());
        }
        let spin = SpinnerGuard::start(ctx, &format!("按需加载 XDNA 2 NPU 模型 `{model_arg}`..."));
        match call_daemon_json(
            daemon,
            "/foundry/admin/models",
            &load_payload.to_string(),
            75_000,
        ) {
            Ok(v) => {
                let sid = v.get_string("served_model_id", model_arg);
                spin.finish_ok(&format!("NPU 模型 `{sid}` 已就绪"));
            }
            Err(e) => {
                spin.finish_err(&e);
                return Err(format!("按需加载 XDNA 2 NPU 失败: {e}"));
            }
        }
    }
    Ok(())
}

fn collect_model_and_prompt(args: &[String], default_model: &str) -> (String, Option<String>) {
    let mut positionals: Vec<String> = Vec::new();
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if matches!(a.as_str(), "--effort" | "--max-tokens" | "--model-dir" | "--hsaco" | "--flm-port") {
            skip_next = true;
            continue;
        }
        if a.starts_with('-') {
            continue;
        }
        positionals.push(a.clone());
    }
    match positionals.len() {
        0 => (default_model.to_string(), None),
        1 => {
            let first = &positionals[0];
            if resolve_catalog_model(first).is_some()
                || qwen4_hal_npu::inspect_local_q4nx_dir(Path::new(first)).is_some()
            {
                (first.clone(), None)
            } else {
                (default_model.to_string(), Some(first.clone()))
            }
        }
        _ => (positionals[0].clone(), Some(positionals[1..].join(" "))),
    }
}

fn execute_chat_turn(
    ctx: &CliContext,
    daemon: &DaemonStateRecord,
    model_id: &str,
    history: &mut Vec<Value>,
    effort: &str,
    no_think: bool,
    max_tokens: usize,
) -> i32 {
    if ctx.json {
        let mut req_val = json!({
            "model": model_id,
            "messages": history.clone(),
            "max_tokens": max_tokens,
            "stream": false
        });
        if !effort.eq_ignore_ascii_case("auto") {
            req_val["reasoning_effort"] = Value::String(effort.to_string());
        }
        match raw_http_request(
            &daemon.host,
            daemon.bound_port,
            "POST",
            "/v1/chat/completions",
            Some(&req_val.to_string()),
            90_000,
        ) {
            Ok(resp) => {
                if let Ok(v) = qwen4_json::parse_str(&resp) {
                    if let Some(txt) = v.pointer("/choices/0/message/content").and_then(|s| s.as_str()) {
                        history.push(json!({"role": "assistant", "content": txt}));
                    }
                }
                println!("{resp}");
                0
            }
            Err(e) => {
                ctx.print_error(&format!("调用推理端点失败: {e}"), None);
                1
            }
        }
    } else {
        let mut req_val = json!({
            "model": model_id,
            "messages": history.clone(),
            "max_tokens": max_tokens,
            "stream": true
        });
        if !effort.eq_ignore_ascii_case("auto") {
            req_val["reasoning_effort"] = Value::String(effort.to_string());
        }
        let t0 = Instant::now();
        let mut first_tok_s: Option<f64> = None;
        let mut in_thinking = false;
        let mut printed_answer_hdr = false;
        let mut content_acc = String::new();
        let mut token_chunks = 0usize;
        let mut tps_reported: Option<f64> = None;
        let mut comp_tokens_reported: Option<u64> = None;

        let stream_res = raw_http_sse_stream(
            &daemon.host,
            daemon.bound_port,
            "/v1/chat/completions",
            &req_val.to_string(),
            90_000,
            |data_line| {
                let Ok(v) = qwen4_json::parse_str(data_line) else {
                    return Ok(());
                };
                if let Some(usage) = v.get("usage") {
                    if let Some(ct) = usage.get("completion_tokens").and_then(|n| n.as_u64()) {
                        comp_tokens_reported = Some(ct);
                    }
                    if let Some(tps) = usage
                        .get("decoding_speed_tps")
                        .or_else(|| usage.get("estimated_tok_per_sec"))
                        .and_then(|n| n.as_f64())
                    {
                        tps_reported = Some(tps);
                    }
                }
                let delta = v.pointer("/choices/0/delta");
                if let Some(r) = delta
                    .and_then(|d| d.get("reasoning_content"))
                    .and_then(|s| s.as_str())
                {
                    if !r.is_empty() && !no_think {
                        if first_tok_s.is_none() {
                            first_tok_s = Some(t0.elapsed().as_secs_f64());
                        }
                        if !in_thinking {
                            in_thinking = true;
                            println!("{}", ctx.dim("┌─ thinking ──────────────────────────"));
                        }
                        print!("{}", ctx.dim(r));
                        let _ = io::stdout().flush();
                    }
                }
                if let Some(c) = delta
                    .and_then(|d| d.get("content"))
                    .and_then(|s| s.as_str())
                {
                    if !c.is_empty() {
                        if first_tok_s.is_none() {
                            first_tok_s = Some(t0.elapsed().as_secs_f64());
                        }
                        if in_thinking {
                            in_thinking = false;
                            println!("\n{}", ctx.dim("└─────────────────────────────────────"));
                        }
                        if !printed_answer_hdr && ctx.stdin_tty && !ctx.quiet {
                            print!("{} ", ctx.bold(&ctx.green("ai>")));
                            printed_answer_hdr = true;
                        }
                        print!("{c}");
                        let _ = io::stdout().flush();
                        content_acc.push_str(c);
                        token_chunks += 1;
                    }
                }
                Ok(())
            },
        );

        if in_thinking {
            println!("\n{}", ctx.dim("└─────────────────────────────────────"));
        }
        match stream_res {
            Ok(route_opt) => {
                if !content_acc.is_empty() {
                    println!();
                    history.push(json!({"role": "assistant", "content": content_acc}));
                }
                if !ctx.quiet {
                    let elapsed = t0.elapsed().as_secs_f64().max(0.001);
                    let ttft = first_tok_s.unwrap_or(elapsed);
                    let toks = comp_tokens_reported.unwrap_or(token_chunks as u64);
                    let tps = tps_reported.unwrap_or_else(|| {
                        let dec_s = (elapsed - ttft).max(0.05);
                        (toks as f64) / dec_s
                    });
                    let route = route_opt.unwrap_or_else(|| "tri-silicon".to_string());
                    let msg = ctx.dim(&format!(
                        "  [{route} · TTFT {ttft:.2}s · {tps:.1} tok/s · {toks} toks]"
                    ));
                    if ctx.stdout_tty {
                        println!("{msg}");
                    } else {
                        eprintln!("{msg}");
                    }
                }
                0
            }
            Err(e) => {
                ctx.print_error(&format!("调用本地推理端点失败: {e}"), None);
                1
            }
        }
    }
}

pub fn handle_transcribe_command(ctx: &CliContext, args: &[String]) -> i32 {
    if has_flag_any(args, "--help") || has_flag_any(args, "-h") {
        println!("用法: {} transcribe <audio_file.wav> [--model=r2t2-1.7b-npu]", ctx.bin_name);
        return 0;
    }
    let Some(audio_path) = first_positional_arg(args) else {
        ctx.print_error(
            "缺少音频文件路径",
            Some(&format!("用法: {} transcribe <audio_file.wav> [--model=r2t2-1.7b-npu]", ctx.bin_name)),
        );
        return 2;
    };
    let model = flag_val(args, "--model").unwrap_or_else(|| "r2t2:1.7b".into());
    let path = Path::new(&audio_path);
    if !path.exists() {
        ctx.print_error(&format!("未找到音频文件: {}", path.display()), None);
        return 1;
    }
    let cfg = load_config();
    let rep = probe_xdna2_environment(cfg.flm_port);
    if ctx.json {
        println!(
            "{}",
            json!({"file": path.display().to_string(), "model": model, "flm_port": cfg.flm_port, "flm_live": rep.sidecar_server_live})
        );
        return 0;
    }
    println!(
        "[XDNA 2 NPU 语音转写旁路] 文件={} | 模型={} | FastFlowLM 端口 127.0.0.1:{}",
        path.display(),
        model,
        cfg.flm_port
    );
    if !rep.sidecar_server_live {
        ctx.print_warn(&format!(
            "FastFlowLM NPU 旁路尚未启动；请先执行 `{} npu load r2t2-1.7b-npu --start`。",
            ctx.bin_name
        ));
    }
    0
}

fn notify_running_daemon(_cfg: &FoundryRuntimeConfig, path: &str, body: &str) {
    if let Some(live) = probe_live_daemon() {
        let _ = raw_http_request(&live.host, live.bound_port, "POST", path, Some(body), 1200);
    }
}

fn ensure_live_daemon_for_cli(
    ctx: &CliContext,
    cfg: &FoundryRuntimeConfig,
    auto_start: bool,
) -> Result<DaemonStateRecord, String> {
    if let Some(live) = probe_live_daemon() {
        return Ok(live);
    }
    if auto_start {
        let spin = SpinnerGuard::start(ctx, "正在后台启动 TriForge 守护进程...");
        match spawn_detached_daemon(&cfg.host, cfg.port, cfg.idle_timeout_minutes) {
            Ok(d) => {
                spin.finish_ok(&format!("守护进程已就绪 (PID={})", d.pid));
                return Ok(d);
            }
            Err(e) => {
                spin.finish_err(&e);
                return Err(e);
            }
        }
    }
    Err("本地守护进程未运行".to_string())
}

pub fn call_daemon_json(
    daemon: &DaemonStateRecord,
    path: &str,
    body: &str,
    timeout_ms: u64,
) -> Result<Value, String> {
    let raw = raw_http_request(&daemon.host, daemon.bound_port, "POST", path, Some(body), timeout_ms)?;
    let parsed = qwen4_json::parse_str(&raw)
        .map_err(|e| format!("守护进程返回非 JSON 响应: {e} | 原始内容: {raw}"))?;
    if !parsed.get_bool("ok", true) {
        let err = parsed
            .get_opt_string("error")
            .unwrap_or_else(|| raw.clone());
        return Err(err);
    }
    Ok(parsed)
}

/// CLI `triforge npu load|start|stop` 生命周期控制
pub fn handle_npu_lifecycle(ctx: &CliContext, verb: &str, args: &[String]) -> i32 {
    let mut cfg = load_config();
    match verb {
        "load" | "start" => {
            if let Some(pm) = flag_val(args, "--pmode") {
                if pm != "auto" && NpuPowerMode::parse(&pm).is_err() {
                    ctx.print_error(
                        &format!("无效的 --pmode: {pm}"),
                        Some("可选值: auto | powersaver | balanced | performance | turbo"),
                    );
                    return 2;
                }
                cfg.npu_pmode = pm;
                let _ = save_config(&cfg);
            }
            let explicit_dir = flag_val(args, "--model-dir");
            let positional = first_positional_arg(args);
            let default_target = if cfg.npu_model.trim().is_empty() {
                "lfm3:1.7b".to_string()
            } else {
                cfg.npu_model.clone()
            };
            let target = positional
                .as_deref()
                .or(explicit_dir.as_deref())
                .unwrap_or(&default_target);
            let auto_start = has_flag(args, "--start");

            let daemon = match ensure_live_daemon_for_cli(ctx, &cfg, auto_start) {
                Ok(d) => d,
                Err(msg) => {
                    ctx.print_error(
                        &msg,
                        Some(&format!("请先运行 `{} server start --port 8000 --ui` 或追加 `--start`。", ctx.bin_name)),
                    );
                    return 1;
                }
            };
            let mut body_obj = json!({"action": "load", "model": target});
            if let Some(ref md) = explicit_dir {
                body_obj["model_dir"] = Value::String(md.clone());
            } else if qwen4_hal_npu::inspect_local_q4nx_dir(Path::new(target)).is_some() {
                body_obj["model_dir"] = Value::String(target.to_string());
            }

            let spin = SpinnerGuard::start(ctx, &format!("正在加载 XDNA 2 NPU 模型 `{target}`..."));
            match call_daemon_json(&daemon, "/foundry/admin/models", &body_obj.to_string(), 75_000) {
                Ok(v) => {
                    let note = v.get_string("note", "NPU 旁路已加载");
                    let served_id = v.get_opt_string("served_model_id").unwrap_or_else(|| target.to_string());
                    let flm_live = v.get_bool("flm_sidecar_live", false);
                    if ctx.json {
                        println!("{}", qwen4_json::to_string_pretty(&v));
                    } else {
                        spin.finish_ok(&format!(
                            "XDNA 2 NPU 已就绪: served_id={served_id} | flm_sidecar_live={flm_live}"
                        ));
                        println!("  说明: {note}");
                    }
                    0
                }
                Err(e) => {
                    spin.finish_err(&e);
                    ctx.print_error(&format!("XDNA 2 NPU 加载失败: {e}"), None);
                    1
                }
            }
        }
        "stop" | "unload" => {
            if let Some(daemon) = probe_live_daemon() {
                match call_daemon_json(
                    &daemon,
                    "/foundry/admin/models",
                    r#"{"action":"unload_npu"}"#,
                    10_000,
                ) {
                    Ok(v) => {
                        if ctx.json {
                            println!("{}", qwen4_json::to_string_pretty(&v));
                        } else {
                            let note = v.get_string("note", "已卸载 XDNA 2 NPU 模型并停止 flm.exe 旁路进程");
                            ctx.print_ok(&note);
                        }
                        0
                    }
                    Err(e) => {
                        ctx.print_error(&format!("停止 XDNA 2 NPU 旁路失败: {e}"), None);
                        1
                    }
                }
            } else {
                cfg.loaded_models.retain(|x| {
                    resolve_catalog_model(x)
                        .map(|m| m.device != "npu")
                        .unwrap_or(!x.to_ascii_lowercase().ends_with(":local"))
                });
                let _ = save_config(&cfg);
                if ctx.json {
                    println!(r#"{{"ok":true,"flm_sidecar_live":false}}"#);
                } else {
                    ctx.print_ok("本地守护进程未运行，已清理配置中的 NPU 驻留状态。");
                }
                0
            }
        }
        _ => {
            ctx.print_error(&format!("未知 npu 生命周期指令 `{verb}`"), Some("可选: load | start | stop | unload"));
            2
        }
    }
}

fn first_positional_arg(args: &[String]) -> Option<String> {
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if matches!(
            a.as_str(),
            "--model-dir"
                | "--ple"
                | "--mmproj"
                | "--pmode"
                | "--device"
                | "--type"
                | "--search"
                | "--limit"
                | "--host"
                | "--port"
                | "--flm-port"
                | "--idle-timeout"
                | "--npu-policy"
                | "--npu-model"
                | "--npu-pmode"
                | "--mtp-draft"
                | "--cache-dir"
                | "--effort"
                | "--max-tokens"
                | "-n"
                | "--lines"
                | "--hsaco"
        ) {
            skip_next = true;
            continue;
        }
        if a.starts_with('-') {
            continue;
        }
        return Some(a.clone());
    }
    None
}

pub fn has_flag(args: &[String], flag: &str) -> bool {
    has_flag_any(args, flag)
}

pub fn flag_val(args: &[String], flag: &str) -> Option<String> {
    flag_val_any(args, flag)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_local_npu_dir_never_hijacks_dflash2_or_08b() {
        let cfg = FoundryRuntimeConfig::default();
        assert!(resolve_local_npu_model_dir(&cfg, "lfm3-dspark:1.7b").is_none());
        assert!(resolve_local_npu_model_dir(&cfg, "qwen3.5:0.8b").is_none());
        assert!(resolve_catalog_model("qwen3.5:4b").is_none());
        assert!(resolve_catalog_model("qwen3.5-4b-npu").is_none());
        assert!(resolve_catalog_model("qwen3.5-dflash2:4b").is_none());
        assert!(resolve_catalog_model("qwen3.5-0.8b-npu").is_some());
        assert!(resolve_catalog_model("lfm3-1.7b-dspark").is_some());
    }

    fn write_minimal_synthetic_gguf(path: &Path, payload_len: usize, declared_data_len: usize) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&1u64.to_le_bytes()); // kv_count

        // KV: general.architecture = "qwen4exp"
        let key = b"general.architecture";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        let val = b"qwen4exp";
        buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
        buf.extend_from_slice(val);

        // Tensor: token_embd.weight F32 [declared_data_len / 4]
        let tname = b"token_embd.weight";
        buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        buf.extend_from_slice(tname);
        buf.extend_from_slice(&1u32.to_le_bytes()); // n_dims
        buf.extend_from_slice(&((declared_data_len / 4) as u64).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset

        // Align data section to 32 bytes
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.resize(buf.len() + payload_len, 0);
        fs::write(path, &buf).unwrap();
    }

    #[test]
    fn test_is_complete_gguf_rejects_truncated_and_prefers_complete_gguf() {
        let base = env::temp_dir().join(format!(
            "triforge_phase4_gguf_detect_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let cache = base.join("cache");
        let st_dir = cache.join("Qwen4-35B-A3B-unsloth-bnb-4bit");
        let gguf_dir = cache.join("Qwen4-35B-A3B-GGUF").join("UD-Q4_K_XL");
        fs::create_dir_all(&st_dir).unwrap();
        fs::create_dir_all(&gguf_dir).unwrap();
        fs::write(st_dir.join("model.safetensors.index.json"), "{}").unwrap();

        // Truncated GGUF (declares 64 bytes of F32, only 16 bytes present) must be rejected.
        let trunc_file = gguf_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00001.gguf");
        write_minimal_synthetic_gguf(&trunc_file, 16, 64);
        assert!(!is_complete_gguf_path(&gguf_dir));

        let mut cfg = FoundryRuntimeConfig::default();
        cfg.cache_location = cache.to_string_lossy().into_owned();
        cfg.primary_model_dir = None;
        assert_eq!(resolve_effective_primary_model_dir(&cfg), Some(st_dir.clone()));

        // Complete GGUF must be accepted and preferred over Safetensors.
        write_minimal_synthetic_gguf(&trunc_file, 64, 64);
        assert!(is_complete_gguf_path(&gguf_dir));
        assert_eq!(resolve_effective_primary_model_dir(&cfg), Some(gguf_dir.clone()));
        let cached = effective_cached_set(&cfg);
        assert!(cached.iter().any(|x| x.eq_ignore_ascii_case(PRIMARY_GGUF_MODEL_ID)));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn test_foundry_config_ple_sidecar_roundtrip() {
        let mut cfg = FoundryRuntimeConfig::default();
        assert_eq!(cfg.ple_sidecar_path, None);
        cfg.ple_sidecar_path = Some(r"D:\Models\ple-iq4_nl.gguf".to_string());
        let encoded = cfg.to_json();
        let decoded = FoundryRuntimeConfig::from_json(&encoded);
        assert_eq!(
            decoded.ple_sidecar_path.as_deref(),
            Some(r"D:\Models\ple-iq4_nl.gguf")
        );
    }
}
