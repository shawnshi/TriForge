//! 统一端口三硅异构 OpenAI HTTP/1.1 + SSE 服务端 + 内嵌可视化管理控制台 (`/ui` & `/foundry/admin/*`)：
//! - `GET /` 与 `GET /ui`：零外部构建依赖直接吐出单文件嵌入式 Web 控制台 (`include_str!("../ui/console.html")`)；
//! - `GET /foundry/admin/state` 与 `POST /foundry/admin/{models,service,cache}`：实时同步 32.0 GB 统一内存准入、加载/卸载模型、热切换 API 端口与空闲自动休眠；
//! - `POST /v1/chat/completions`：由 `TriSiliconScheduler` 自动在 **XDNA 2 NPU (`FastFlowLM Q4NX`)** 与
//!   **Zen 5 + Radeon 880M (`Qwen4-35B-A3B-unsloth-bnb-4bit`)** 之间零拷贝分流或执行 NPU 预处理级联；
//! - `POST /v1/embeddings`：100% 旁路卸载至 XDNA 2 NPU，零主内存带宽干扰；
//! - `GET /v1/models`：动态聚合已加载主模型与 FastFlowLM NPU `npu/<tag>` 模型列表。

use qwen4_json::{json, ToJson, Value};
use std::collections::VecDeque;
use std::io::{BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use qwen4_core::tokenizer::{is_qwen4_stop_token, ChatTurn};
use qwen4_core::{
    NpuRoutingPolicy, Qwen4BareMetalEngine, Qwen4ChatFormatter, Qwen4ThinkingParser,
    ReasoningEffort, SequenceSlotState, SiliconTarget, TriSiliconScheduler,
};
use qwen4_hal_npu::NpuPowerMode;
use qwen4_hal_win32::{query_memory_telemetry, query_power_supply_telemetry};

use std::path::{Path, PathBuf};

use crate::foundry_cli::{
    append_daemon_log, check_catalog_admission, clear_daemon_state, compute_loaded_memory,
    daemon_log_path, effective_cached_set, generate_admin_token, load_config, now_unix_secs,
    open_browser_url, read_last_log_lines, resolve_catalog_model,
    resolve_effective_primary_model_dir, resolve_local_npu_model_dir, save_config,
    spawn_detached_daemon, write_daemon_state, DaemonStateRecord, BUILTIN_CATALOG,
    PRIMARY_BNB4_MODEL_ID, PRIMARY_GGUF_MODEL_ID,
};

const EMBEDDED_CONSOLE_HTML: &str = include_str!("../ui/console.html");
const EMBEDDED_LOGO_JPEG: &[u8] = include_bytes!("../ui/triforge-logo.jpg");
const MAX_CONCURRENT_HTTP_CONNS: usize = 64;
const MAX_HTTP_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HTTP_HEADERS_COUNT: usize = 64;
const MAX_HTTP_HEADERS_TOTAL_BYTES: usize = 32 * 1024;
const MAX_ADMIN_BODY_BYTES: usize = 256 * 1024;
const MAX_API_BODY_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone)]
struct EngineTelemetrySnapshot {
    bound_mounted: bool,
    safetensors_loaded: bool,
    gguf_loaded: bool,
    vision_mounted: bool,
    weight_backend: &'static str,
    gguf_arch: String,
    gguf_shards: usize,
    gguf_tensors: usize,
    engram_format: &'static str,
    rocm_active: bool,
    rocm_dispatches: u64,
    silicon_route: &'static str,
    avx512_bf16: bool,
    moe_warm: usize,
    moe_total: usize,
    moe_done: bool,
    precision_profile: &'static str,
    qsa_kv_precision: &'static str,
    gdn_state_precision: &'static str,
    sensitive_bf16: bool,
    mtp_draft_depth: usize,
    estimated_resident_gib: f64,
    cached_bpe: Option<Arc<qwen4_core::SimpleTiktokenBpe>>,
}

impl EngineTelemetrySnapshot {
    fn from_engine(g: &Qwen4BareMetalEngine) -> Self {
        let (moe_warm, moe_total, moe_done) = g.bg_moe_prefetch_stats();
        let (gguf_arch, gguf_shards, gguf_tensors) = g
            .gguf_summary()
            .map(|(a, s, n)| (a.to_string(), s, n))
            .unwrap_or_default();
        let cached_bpe = g.cached_bpe.clone().or_else(|| {
            g.safetensors
                .as_ref()
                .and_then(|st| st.shard_paths().first())
                .and_then(|p| p.parent())
                .and_then(|d| qwen4_core::SimpleTiktokenBpe::load_from_model_dir(d).ok())
                .map(Arc::new)
        });
        Self {
            bound_mounted: g.bound.is_some(),
            safetensors_loaded: g.safetensors.is_some(),
            gguf_loaded: g.gguf.is_some(),
            vision_mounted: g.is_vision_mounted(),
            weight_backend: g.weight_backend_label(),
            gguf_arch,
            gguf_shards,
            gguf_tensors,
            engram_format: g.engram_format_label(),
            rocm_active: g.rocm_prefill_active,
            rocm_dispatches: g.rocm_kernel_dispatches,
            silicon_route: g.active_silicon_route_label(),
            avx512_bf16: g.isa.avx512bf16,
            moe_warm,
            moe_total,
            moe_done,
            precision_profile: g.precision.profile_label(),
            qsa_kv_precision: g.precision.qsa_kv_precision.as_str(),
            gdn_state_precision: g.precision.gdn_state_precision.as_str(),
            sensitive_bf16: g.precision.sensitive_bf16,
            mtp_draft_depth: g.mtp_draft_depth,
            estimated_resident_gib: g.estimated_resident_gib(),
            cached_bpe,
        }
    }
}

#[derive(Clone)]
struct DaemonControlShared {
    host: String,
    bound_port: u16,
    pid: u32,
    started_unix_sec: u64,
    admin_token: String,
    allow_lan: bool,
    active_connections: Arc<AtomicUsize>,
    idle_timeout_minutes: Arc<AtomicU64>,
    last_activity_unix_sec: Arc<AtomicU64>,
    npu_idle_timeout_minutes: Arc<AtomicU64>,
    last_npu_activity_unix_sec: Arc<AtomicU64>,
    npu_auto_reclaimed: Arc<AtomicBool>,
    shutdown_requested: Arc<AtomicBool>,
    telemetry_snapshot: Arc<RwLock<EngineTelemetrySnapshot>>,
    batch_dispatcher: ContinuousBatchDispatcher,
}

impl DaemonControlShared {
    fn publish_telemetry(&self, g: &Qwen4BareMetalEngine) {
        let snap = EngineTelemetrySnapshot::from_engine(g);
        if let Ok(mut w) = self.telemetry_snapshot.write() {
            *w = snap;
        }
    }

    fn refresh_or_read_telemetry(
        &self,
        engine: &Arc<Mutex<Qwen4BareMetalEngine>>,
    ) -> EngineTelemetrySnapshot {
        if let Ok(g) = engine.try_lock() {
            let snap = EngineTelemetrySnapshot::from_engine(&g);
            if let Ok(mut w) = self.telemetry_snapshot.write() {
                *w = snap.clone();
            }
            return snap;
        }
        self.telemetry_snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

struct ActiveConnectionGuard(Arc<AtomicUsize>);
impl Drop for ActiveConnectionGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

use crate::http_util::{
    constant_time_eq_str, format_sse_data_frame, is_loopback_host_str,
    is_unc_or_forbidden_admin_path, read_bounded_line,
};

enum BatchTokenEvent {
    PrefillDone {
        prompt_tokens: usize,
        prefill_ms: f64,
        prefix_saved: usize,
    },
    Token(u32),
    Done {
        decode_ms: f64,
        generated_tokens: usize,
        prompt_tokens: usize,
        prefill_ms: f64,
        prefix_saved: usize,
    },
    Error(String),
}

struct BatchHttpJob {
    prompt_ids: Vec<u32>,
    sampling: qwen4_core::SamplingParams,
    max_new_tokens: usize,
    in_thinking: bool,
    think_limit: usize,
    close_trigger_token_id: u32,
    close_tokens: Vec<u32>,
    cancelled: Arc<AtomicBool>,
    event_tx: mpsc::Sender<BatchTokenEvent>,
}

struct CancelOnDropGuard(Arc<AtomicBool>);
impl Drop for CancelOnDropGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[derive(Clone)]
struct ContinuousBatchDispatcher {
    tx: mpsc::SyncSender<BatchHttpJob>,
    inflight: Arc<AtomicUsize>,
    coalesce_ms: u64,
    enabled: bool,
    force_always: bool,
}

struct PrefillingBatchEntry {
    slot: SequenceSlotState,
    prompt_ids: Vec<u32>,
    cursor: usize,
    cancelled: Arc<AtomicBool>,
    event_tx: mpsc::Sender<BatchTokenEvent>,
}

struct ActiveBatchEntry {
    slot: SequenceSlotState,
    cancelled: Arc<AtomicBool>,
    event_tx: mpsc::Sender<BatchTokenEvent>,
    decode_start: Instant,
}

struct InflightGuard(Arc<AtomicUsize>);
impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn inject_thinking_close_and_sync_slot(
    eg: &mut Qwen4BareMetalEngine,
    slot: &mut SequenceSlotState,
    event_tx: &mpsc::Sender<BatchTokenEvent>,
) -> Result<bool, String> {
    if !slot.in_thinking
        || slot.generated.len() < slot.think_limit
        || slot.close_tokens.is_empty()
    {
        return Ok(true);
    }
    slot.in_thinking = false;
    let avail = slot.max_new_tokens.saturating_sub(slot.generated.len());
    let n_inj = slot.close_tokens.len().min(avail);
    if n_inj == 0 {
        return Ok(true);
    }
    let mut pushed = 0usize;
    let mut client_alive = true;
    for i in 0..n_inj {
        let ct = slot.close_tokens[i];
        slot.generated.push(ct);
        slot.history.push(ct);
        slot.record_seen(ct);
        pushed += 1;
        if event_tx.send(BatchTokenEvent::Token(ct)).is_err() {
            slot.finished = true;
            client_alive = false;
            break;
        }
    }
    if client_alive && pushed > 0 && slot.generated.len() < slot.max_new_tokens {
        eg.advance_slot_forced_tokens(slot, pushed)?;
    }
    Ok(client_alive)
}

impl ContinuousBatchDispatcher {
    fn spawn(
        engine: Arc<Mutex<Qwen4BareMetalEngine>>,
        shutdown: Arc<AtomicBool>,
        telemetry: Arc<RwLock<EngineTelemetrySnapshot>>,
    ) -> Self {
        let enabled = match std::env::var("TRIFORGE_CONTINUOUS_BATCH") {
            Ok(v) => {
                let lv = v.trim().to_ascii_lowercase();
                !(lv == "0" || lv == "false" || lv == "off" || lv == "no")
            }
            Err(_) => true,
        };
        let force_always = std::env::var("TRIFORGE_CONTINUOUS_BATCH")
            .ok()
            .map(|v| v.trim().eq_ignore_ascii_case("always"))
            .unwrap_or(false);
        let max_slots = std::env::var("TRIFORGE_MAX_BATCH_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(16)
            .clamp(2, 32);
        let max_queue = std::env::var("TRIFORGE_MAX_BATCH_QUEUE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64)
            .clamp(4, 256);
        let prefill_chunk_tokens = std::env::var("TRIFORGE_CB_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(256)
            .clamp(64, 1024);
        let coalesce_ms = if enabled {
            std::env::var("TRIFORGE_BATCH_COALESCE_MS")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(3)
        } else {
            0
        };
        let (tx, rx) = mpsc::sync_channel::<BatchHttpJob>(max_queue);
        let inflight = Arc::new(AtomicUsize::new(0));

        if enabled {
            thread::Builder::new()
                .name("triforge-cb-sched".into())
                .stack_size(16 * 1024 * 1024)
                .spawn(move || {
                    let mut pending: VecDeque<BatchHttpJob> = VecDeque::new();
                    let mut prefilling: VecDeque<PrefillingBatchEntry> = VecDeque::new();
                    let mut active: VecDeque<ActiveBatchEntry> = VecDeque::new();
                    let mut rng_counter: u64 = 0x9E37_79B9_7F4A_7C15;

                    loop {
                        if shutdown.load(Ordering::Acquire)
                            && active.is_empty()
                            && prefilling.is_empty()
                            && pending.is_empty()
                        {
                            break;
                        }
                        if active.is_empty() && prefilling.is_empty() && pending.is_empty() {
                            match rx.recv_timeout(Duration::from_millis(150)) {
                                Ok(job) => pending.push_back(job),
                                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                            }
                        }
                        while let Ok(job) = rx.try_recv() {
                            pending.push_back(job);
                        }

                        // Drop disconnected client jobs before acquiring engine lock
                        pending.retain(|j| !j.cancelled.load(Ordering::Acquire));
                        prefilling.retain(|p| !p.cancelled.load(Ordering::Acquire));
                        active.retain(|a| !a.cancelled.load(Ordering::Acquire));
                        if active.is_empty() && prefilling.is_empty() && pending.is_empty() {
                            continue;
                        }

                        // Hold engine lock strictly for ONE chunked-prefill slice + ONE batched decode step
                        let mut eg = match engine.lock() {
                            Ok(g) => g,
                            Err(_) => break,
                        };

                        // 1. Admission loop with 32 GiB UMA memory guard -> initializes chunked prefill state
                        while active.len() + prefilling.len() < max_slots && !pending.is_empty() {
                            let allow_mem = if active.is_empty() && prefilling.is_empty() {
                                true
                            } else {
                                query_memory_telemetry()
                                    .map(|m| {
                                        (m.available_ram_bytes as f64)
                                            / (1024.0 * 1024.0 * 1024.0)
                                            >= 1.2
                                    })
                                    .unwrap_or(false)
                            };
                            if !allow_mem {
                                break;
                            }
                            let job = pending.pop_front().unwrap();
                            if job.cancelled.load(Ordering::Acquire) {
                                continue;
                            }
                            let nanos = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .map(|d| d.as_nanos() as u64)
                                .unwrap_or(0);
                            rng_counter = rng_counter.wrapping_add(0x517C_C1B7_2722_0A95);
                            let seed = if job.sampling.temperature <= 1e-5 {
                                rng_counter
                            } else {
                                (rng_counter ^ nanos.rotate_left(13)).max(1)
                            };
                            let mut slot = eg.create_sequence_slot(
                                job.sampling,
                                job.max_new_tokens,
                                seed,
                            );
                            slot.in_thinking = job.in_thinking;
                            slot.think_limit = job.think_limit;
                            slot.close_trigger_token_id = job.close_trigger_token_id;
                            slot.close_tokens = job.close_tokens;

                            match eg.begin_chunked_prefill_slot(&mut slot, &job.prompt_ids) {
                                Ok(cursor) => {
                                    prefilling.push_back(PrefillingBatchEntry {
                                        slot,
                                        prompt_ids: job.prompt_ids,
                                        cursor,
                                        cancelled: job.cancelled,
                                        event_tx: job.event_tx,
                                    });
                                }
                                Err(e) => {
                                    let _ = job.event_tx.send(BatchTokenEvent::Error(e));
                                }
                            }
                        }

                        // 2. Chunked Prefill: when active decode slots exist, process at most ONE `prefill_chunk_tokens`
                        // slice so active streams never stall behind multi-thousand-token prompts.
                        if let Some(mut pf) = prefilling.pop_front() {
                            if !pf.cancelled.load(Ordering::Acquire) {
                                let step_cap = if active.is_empty() {
                                    1024
                                } else {
                                    prefill_chunk_tokens
                                };
                                match eg.step_chunked_prefill_slot(
                                    &mut pf.slot,
                                    &pf.prompt_ids,
                                    pf.cursor,
                                    step_cap,
                                ) {
                                    Ok((next_cursor, None)) => {
                                        pf.cursor = next_cursor;
                                        prefilling.push_front(pf);
                                    }
                                    Ok((_, Some(first_tok))) => {
                                        let _ = pf.event_tx.send(BatchTokenEvent::PrefillDone {
                                            prompt_tokens: pf.slot.prompt_tokens,
                                            prefill_ms: pf.slot.prefill_ms,
                                            prefix_saved: pf.slot.prefix_saved,
                                        });
                                        let mut alive = true;
                                        if !is_qwen4_stop_token(first_tok)
                                            && pf.slot.max_new_tokens > 0
                                        {
                                            alive = pf
                                                .event_tx
                                                .send(BatchTokenEvent::Token(first_tok))
                                                .is_ok();
                                            if alive && !pf.slot.finished {
                                                if let Err(e) = inject_thinking_close_and_sync_slot(
                                                    &mut eg,
                                                    &mut pf.slot,
                                                    &pf.event_tx,
                                                ) {
                                                    let _ =
                                                        pf.event_tx.send(BatchTokenEvent::Error(e));
                                                    pf.slot.finished = true;
                                                }
                                                if pf.slot.generated.len() >= pf.slot.max_new_tokens
                                                {
                                                    pf.slot.finished = true;
                                                }
                                            }
                                        }
                                        if !alive || pf.slot.finished {
                                            let _ = pf.event_tx.send(BatchTokenEvent::Done {
                                                decode_ms: 0.0,
                                                generated_tokens: pf.slot.generated.len(),
                                                prompt_tokens: pf.slot.prompt_tokens,
                                                prefill_ms: pf.slot.prefill_ms,
                                                prefix_saved: pf.slot.prefix_saved,
                                            });
                                        } else {
                                            active.push_back(ActiveBatchEntry {
                                                slot: pf.slot,
                                                cancelled: pf.cancelled,
                                                event_tx: pf.event_tx,
                                                decode_start: Instant::now(),
                                            });
                                        }
                                    }
                                    Err(e) => {
                                        let _ = pf.event_tx.send(BatchTokenEvent::Error(e));
                                    }
                                }
                            }
                        }

                        // 3. Batched multi-slot decode step
                        active.retain(|a| !a.cancelled.load(Ordering::Acquire));
                        if !active.is_empty() {
                            let step_res = {
                                let mut slot_refs: Vec<&mut SequenceSlotState> =
                                    active.iter_mut().map(|e| &mut e.slot).collect();
                                eg.step_multi_slot_decode(&mut slot_refs)
                            };
                            match step_res {
                                Ok(next_toks) => {
                                    for (entry, &tok) in active.iter_mut().zip(next_toks.iter()) {
                                        if entry.cancelled.load(Ordering::Acquire) {
                                            entry.slot.finished = true;
                                            continue;
                                        }
                                        if is_qwen4_stop_token(tok)
                                            || entry.slot.generated.len()
                                                >= entry.slot.max_new_tokens
                                        {
                                            entry.slot.finished = true;
                                            let _ = entry.event_tx.send(BatchTokenEvent::Done {
                                                decode_ms: entry
                                                    .decode_start
                                                    .elapsed()
                                                    .as_secs_f64()
                                                    * 1000.0,
                                                generated_tokens: entry.slot.generated.len(),
                                                prompt_tokens: entry.slot.prompt_tokens,
                                                prefill_ms: entry.slot.prefill_ms,
                                                prefix_saved: entry.slot.prefix_saved,
                                            });
                                            continue;
                                        }
                                        entry.slot.generated.push(tok);
                                        entry.slot.history.push(tok);
                                        entry.slot.record_seen(tok);
                                        if entry.slot.in_thinking
                                            && tok == entry.slot.close_trigger_token_id
                                        {
                                            entry.slot.in_thinking = false;
                                        }
                                        if entry.event_tx.send(BatchTokenEvent::Token(tok)).is_err()
                                        {
                                            entry.slot.finished = true;
                                            continue;
                                        }
                                        if let Err(e) = inject_thinking_close_and_sync_slot(
                                            &mut eg,
                                            &mut entry.slot,
                                            &entry.event_tx,
                                        ) {
                                            let _ = entry.event_tx.send(BatchTokenEvent::Error(e));
                                            entry.slot.finished = true;
                                            continue;
                                        }
                                        if entry.slot.generated.len() >= entry.slot.max_new_tokens {
                                            entry.slot.finished = true;
                                            let _ = entry.event_tx.send(BatchTokenEvent::Done {
                                                decode_ms: entry
                                                    .decode_start
                                                    .elapsed()
                                                    .as_secs_f64()
                                                    * 1000.0,
                                                generated_tokens: entry.slot.generated.len(),
                                                prompt_tokens: entry.slot.prompt_tokens,
                                                prefill_ms: entry.slot.prefill_ms,
                                                prefix_saved: entry.slot.prefix_saved,
                                            });
                                        }
                                    }
                                    active.retain(|e| !e.slot.finished);
                                }
                                Err(err) => {
                                    for entry in active.drain(..) {
                                        let _ = entry
                                            .event_tx
                                            .send(BatchTokenEvent::Error(err.clone()));
                                    }
                                }
                            }
                        }
                        if let Ok(mut w) = telemetry.write() {
                            *w = EngineTelemetrySnapshot::from_engine(&eg);
                        }
                        drop(eg);
                    }
                })
                .expect("failed to spawn continuous batch scheduler");
        }

        Self {
            tx,
            inflight,
            coalesce_ms,
            enabled,
            force_always,
        }
    }
}

struct ChatRequestMessage {
    role: String,
    content: Value,
    reasoning_content: Option<String>,
}

#[derive(Default)]
struct ChatTemplateKwargs {
    reasoning_effort: Option<String>,
    preserve_thinking: Option<bool>,
    enable_thinking: Option<bool>,
}

struct OpenAiChatRequest {
    model: Option<String>,
    messages: Vec<ChatRequestMessage>,
    stream: bool,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    reasoning_effort: Option<String>,
    silicon_target: Option<String>,
    chat_template_kwargs: ChatTemplateKwargs,
}

impl OpenAiChatRequest {
    fn from_json(v: &Value) -> Result<Self, String> {
        let msgs_arr = v
            .get("messages")
            .and_then(|x| x.as_array())
            .ok_or_else(|| "missing `messages` array".to_string())?;
        let mut messages = Vec::with_capacity(msgs_arr.len());
        for m in msgs_arr {
            let role = m
                .get("role")
                .and_then(|r| r.as_str())
                .ok_or_else(|| "message missing `role`".to_string())?
                .to_string();
            let content = m.get("content").cloned().unwrap_or(Value::Null);
            let reasoning_content = m.get_opt_string("reasoning_content");
            messages.push(ChatRequestMessage {
                role,
                content,
                reasoning_content,
            });
        }
        let kwargs = if let Some(kw) = v.get("chat_template_kwargs") {
            ChatTemplateKwargs {
                reasoning_effort: kw.get_opt_string("reasoning_effort"),
                preserve_thinking: kw.get("preserve_thinking").and_then(|b| b.as_bool()),
                enable_thinking: kw.get("enable_thinking").and_then(|b| b.as_bool()),
            }
        } else {
            ChatTemplateKwargs::default()
        };
        let max_tokens = v
            .get("max_tokens")
            .or_else(|| v.get("max_completion_tokens"))
            .and_then(|n| n.as_u64())
            .map(|n| n as usize);
        Ok(Self {
            model: v.get_opt_string("model"),
            messages,
            stream: v.get_bool("stream", false),
            max_tokens,
            temperature: v.get("temperature").and_then(|x| x.as_f64()).map(|f| f as f32),
            top_p: v.get("top_p").and_then(|x| x.as_f64()).map(|f| f as f32),
            top_k: v.get("top_k").and_then(|x| x.as_u64()).map(|n| n as usize),
            reasoning_effort: v.get_opt_string("reasoning_effort"),
            silicon_target: v.get_opt_string("silicon_target"),
            chat_template_kwargs: kwargs,
        })
    }
}

struct HealthResponse<'a> {
    status: &'a str,
    runtime: &'a str,
    bound_port: u16,
    primary_model: &'a str,
    weight_backend: &'a str,
    safetensors_loaded: bool,
    gguf_loaded: bool,
    gguf_architecture: &'a str,
    gguf_shards: usize,
    gguf_tensors: usize,
    engram_format: &'a str,
    rocm_gfx1150_active: bool,
    rocm_kernel_dispatches: u64,
    silicon_route: &'a str,
    avx512_bf16: bool,
    xdna2_npu_policy: &'a str,
    xdna2_flm_sidecar_live: bool,
    on_battery: bool,
    usable_ram_gib: f64,
    moe_warm_experts: usize,
    moe_total_experts: usize,
    moe_prefetch_completed: bool,
    precision_profile: &'a str,
    qsa_kv_precision: &'a str,
    gdn_state_precision: &'a str,
    sensitive_bf16: bool,
}

impl<'a> ToJson for HealthResponse<'a> {
    fn to_json(&self) -> Value {
        let mut m = qwen4_json::Map::new();
        m.insert("status".into(), self.status.to_json());
        m.insert("runtime".into(), self.runtime.to_json());
        m.insert("bound_port".into(), self.bound_port.to_json());
        m.insert("primary_model".into(), self.primary_model.to_json());
        m.insert("weight_backend".into(), self.weight_backend.to_json());
        m.insert("safetensors_loaded".into(), self.safetensors_loaded.to_json());
        m.insert("gguf_loaded".into(), self.gguf_loaded.to_json());
        m.insert("gguf_architecture".into(), self.gguf_architecture.to_json());
        m.insert("gguf_shards".into(), self.gguf_shards.to_json());
        m.insert("gguf_tensors".into(), self.gguf_tensors.to_json());
        m.insert("engram_format".into(), self.engram_format.to_json());
        m.insert("rocm_gfx1150_active".into(), self.rocm_gfx1150_active.to_json());
        m.insert("rocm_kernel_dispatches".into(), self.rocm_kernel_dispatches.to_json());
        m.insert("silicon_route".into(), self.silicon_route.to_json());
        m.insert("avx512_bf16".into(), self.avx512_bf16.to_json());
        m.insert("xdna2_npu_policy".into(), self.xdna2_npu_policy.to_json());
        m.insert("xdna2_flm_sidecar_live".into(), self.xdna2_flm_sidecar_live.to_json());
        m.insert("on_battery".into(), self.on_battery.to_json());
        m.insert("usable_ram_gib".into(), self.usable_ram_gib.to_json());
        m.insert("moe_warm_experts".into(), self.moe_warm_experts.to_json());
        m.insert("moe_total_experts".into(), self.moe_total_experts.to_json());
        m.insert("moe_prefetch_completed".into(), self.moe_prefetch_completed.to_json());
        m.insert("precision_profile".into(), self.precision_profile.to_json());
        m.insert("qsa_kv_precision".into(), self.qsa_kv_precision.to_json());
        m.insert("gdn_state_precision".into(), self.gdn_state_precision.to_json());
        m.insert("sensitive_bf16".into(), self.sensitive_bf16.to_json());
        Value::Object(m)
    }
}

pub fn serve_openai_http(
    host: &str,
    port: u16,
    idle_timeout_minutes: u64,
    open_ui_on_ready: bool,
    engine: Arc<Mutex<Qwen4BareMetalEngine>>,
    scheduler: Arc<Mutex<TriSiliconScheduler>>,
    default_effort: ReasoningEffort,
) -> std::io::Result<()> {
    let listener = TcpListener::bind((host, port))?;
    let bound_port = listener.local_addr()?.port();
    listener.set_nonblocking(true)?;

    let pid = std::process::id();
    let started = now_unix_secs();
    let admin_token = generate_admin_token();
    let allow_lan = !is_loopback_host_str(host)
        || std::env::var("TRIFORGE_ALLOW_LAN")
            .ok()
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
            .unwrap_or(false);
    let rec = DaemonStateRecord {
        running: true,
        pid,
        host: host.to_string(),
        bound_port,
        started_unix_sec: started,
        idle_timeout_minutes,
        log_file: daemon_log_path().to_string_lossy().into_owned(),
        admin_token: admin_token.clone(),
    };
    let _ = write_daemon_state(&rec);
    append_daemon_log(
        "INFO",
        "hyperengine::server",
        &format!(
            "监听就绪 http://{host}:{bound_port}/v1 | Web UI: http://{host}:{bound_port}/ui (PID={pid}, idle_timeout={idle_timeout_minutes}m)"
        ),
    );

    let ui_display_host = if host == "0.0.0.0" { "127.0.0.1" } else { host };
    println!(
        "[TriForge 三硅裸金属服务就绪 v2.2.1]\n  OpenAI API : http://{ui_display_host}:{bound_port}/v1\n  Web 控制台 : http://{ui_display_host}:{bound_port}/ui"
    );
    if open_ui_on_ready {
        open_browser_url(&format!("http://{ui_display_host}:{bound_port}/ui"));
    }

    let runtime_cfg = load_config();
    let initial_telemetry = {
        let eg = engine.lock().unwrap();
        Arc::new(RwLock::new(EngineTelemetrySnapshot::from_engine(&eg)))
    };
    let shutdown_requested = Arc::new(AtomicBool::new(false));
    let batch_dispatcher = ContinuousBatchDispatcher::spawn(
        Arc::clone(&engine),
        Arc::clone(&shutdown_requested),
        Arc::clone(&initial_telemetry),
    );
    let ctrl = DaemonControlShared {
        host: host.to_string(),
        bound_port,
        pid,
        started_unix_sec: started,
        admin_token,
        allow_lan,
        active_connections: Arc::new(AtomicUsize::new(0)),
        idle_timeout_minutes: Arc::new(AtomicU64::new(idle_timeout_minutes)),
        last_activity_unix_sec: Arc::new(AtomicU64::new(started)),
        npu_idle_timeout_minutes: Arc::new(AtomicU64::new(runtime_cfg.npu_idle_timeout_minutes)),
        last_npu_activity_unix_sec: Arc::new(AtomicU64::new(started)),
        npu_auto_reclaimed: Arc::new(AtomicBool::new(false)),
        shutdown_requested,
        telemetry_snapshot: initial_telemetry,
        batch_dispatcher,
    };
    let mut last_npu_check_sec = started;
    if let Ok(mut eg) = engine.lock() {
        eg.start_background_moe_prefetch();
        ctrl.publish_telemetry(&eg);
    }

    while !ctrl.shutdown_requested.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((mut stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
                let prev = ctrl.active_connections.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_CONCURRENT_HTTP_CONNS {
                    ctrl.active_connections.fetch_sub(1, Ordering::AcqRel);
                    let _ = write_json(
                        &mut stream,
                        503,
                        r#"{"error":"server at maximum concurrent connection capacity"}"#,
                    );
                    continue;
                }
                let conn_guard = ActiveConnectionGuard(Arc::clone(&ctrl.active_connections));
                ctrl.last_activity_unix_sec
                    .store(now_unix_secs(), Ordering::Relaxed);
                let eng = Arc::clone(&engine);
                let sched = Arc::clone(&scheduler);
                let c_shared = ctrl.clone();
                if thread::Builder::new()
                    .name("triforge-http".into())
                    .stack_size(4 * 1024 * 1024)
                    .spawn(move || {
                        let _cg = conn_guard;
                        let last_act = Arc::clone(&c_shared.last_activity_unix_sec);
                        let _ = handle_connection(stream, eng, sched, c_shared, default_effort);
                        last_act.store(now_unix_secs(), Ordering::Relaxed);
                    })
                    .is_err()
                {
                    // conn_guard drops automatically if thread spawn fails
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                let now_sec = now_unix_secs();
                let idle_limit_min = ctrl.idle_timeout_minutes.load(Ordering::Relaxed);
                if idle_limit_min > 0
                    && ctrl.active_connections.load(Ordering::Acquire) == 0
                {
                    let elapsed =
                        now_sec.saturating_sub(ctrl.last_activity_unix_sec.load(Ordering::Relaxed));
                    if elapsed >= idle_limit_min * 60 {
                        append_daemon_log(
                            "INFO",
                            "hyperengine::watchdog",
                            &format!(
                                "无请求超过 {} 分钟，空闲看门狗自动停止守护进程并释放 32GB 统一内存",
                                idle_limit_min
                            ),
                        );
                        break;
                    }
                }
                if now_sec.saturating_sub(last_npu_check_sec) >= 5 {
                    last_npu_check_sec = now_sec;
                    let npu_limit_min = ctrl.npu_idle_timeout_minutes.load(Ordering::Relaxed);
                    if npu_limit_min > 0
                        && !ctrl.npu_auto_reclaimed.load(Ordering::Relaxed)
                        && ctrl.active_connections.load(Ordering::Acquire) == 0
                    {
                        let npu_elapsed = now_sec
                            .saturating_sub(ctrl.last_npu_activity_unix_sec.load(Ordering::Relaxed));
                        if npu_elapsed >= npu_limit_min * 60 {
                            let mut stopped = false;
                            if let Ok(mut sg) = scheduler.try_lock() {
                                if let Some(sup) = sg.sidecar.as_mut() {
                                    if sup.client.is_server_alive() {
                                        sup.stop_sidecar();
                                        stopped = true;
                                    }
                                }
                            }
                            if stopped {
                                ctrl.npu_auto_reclaimed.store(true, Ordering::Relaxed);
                                let _ = qwen4_hal_win32::trim_process_working_set();
                                append_daemon_log(
                                    "INFO",
                                    "hyperengine::npu_reclaim",
                                    &format!(
                                        "XDNA 2 NPU 连续空闲 {} 分钟，已自动停止 flm.exe 回收统一内存（下次请求时按需秒级重载）",
                                        npu_limit_min
                                    ),
                                );
                            }
                        }
                    }
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                append_daemon_log("WARN", "hyperengine::server", &format!("accept 错误: {e}"));
                thread::sleep(Duration::from_millis(50));
            }
        }
    }

    if let Ok(mut eg) = engine.lock() {
        eg.stop_background_moe_prefetch(true);
    }
    clear_daemon_state();
    append_daemon_log("INFO", "hyperengine::server", "守护进程已完成优雅退出");
    Ok(())
}

fn handle_connection(
    mut stream: TcpStream,
    engine: Arc<Mutex<Qwen4BareMetalEngine>>,
    scheduler: Arc<Mutex<TriSiliconScheduler>>,
    ctrl: DaemonControlShared,
    default_effort: ReasoningEffort,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let request_line = match read_bounded_line(&mut reader, MAX_HTTP_HEADER_LINE_BYTES) {
        Ok(Some(line)) => line,
        Ok(None) => return Ok(()),
        Err(_) => {
            return write_json(&mut stream, 414, r#"{"error":"request line too long or invalid"}"#);
        }
    };
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_json(&mut stream, 400, r#"{"error":"malformed request line"}"#);
    }
    let method = parts[0];
    let raw_path = parts[1];
    let path = raw_path.split('?').next().unwrap_or(raw_path);
    let is_admin_route = path.starts_with("/foundry/admin/");

    let mut content_len: Option<usize> = None;
    let mut is_chunked = false;
    let mut header_silicon_target: Option<String> = None;
    let mut header_host: Option<String> = None;
    let mut header_origin: Option<String> = None;
    let mut header_sec_fetch_site: Option<String> = None;
    let mut header_content_type: Option<String> = None;
    let mut header_admin_token: Option<String> = None;
    let mut header_count = 0usize;
    let mut total_hdr_bytes = request_line.len();

    loop {
        header_count += 1;
        if header_count > MAX_HTTP_HEADERS_COUNT {
            return write_json(&mut stream, 431, r#"{"error":"too many HTTP headers"}"#);
        }
        let hdr = match read_bounded_line(&mut reader, MAX_HTTP_HEADER_LINE_BYTES) {
            Ok(Some(h)) => h,
            Ok(None) => break,
            Err(_) => {
                return write_json(&mut stream, 431, r#"{"error":"HTTP header line too large"}"#);
            }
        };
        total_hdr_bytes += hdr.len();
        if total_hdr_bytes > MAX_HTTP_HEADERS_TOTAL_BYTES {
            return write_json(&mut stream, 431, r#"{"error":"HTTP headers exceed 32 KiB"}"#);
        }
        if hdr == "\r\n" || hdr == "\n" || hdr.is_empty() {
            break;
        }
        if let Some((k, v)) = hdr.split_once(':') {
            let kt = k.trim();
            let vt = v.trim();
            if kt.eq_ignore_ascii_case("content-length") {
                let parsed: usize = match vt.parse() {
                    Ok(n) => n,
                    Err(_) => {
                        return write_json(&mut stream, 400, r#"{"error":"invalid Content-Length"}"#);
                    }
                };
                if let Some(prev) = content_len {
                    if prev != parsed {
                        return write_json(&mut stream, 400, r#"{"error":"conflicting Content-Length"}"#);
                    }
                }
                content_len = Some(parsed);
            } else if kt.eq_ignore_ascii_case("transfer-encoding") {
                if vt.to_ascii_lowercase().contains("chunked") {
                    is_chunked = true;
                }
            } else if kt.eq_ignore_ascii_case("x-silicon-target") {
                header_silicon_target = Some(vt.to_string());
            } else if kt.eq_ignore_ascii_case("host") {
                header_host = Some(vt.to_string());
            } else if kt.eq_ignore_ascii_case("origin") {
                header_origin = Some(vt.to_string());
            } else if kt.eq_ignore_ascii_case("sec-fetch-site") {
                header_sec_fetch_site = Some(vt.to_string());
            } else if kt.eq_ignore_ascii_case("content-type") {
                header_content_type = Some(vt.to_string());
            } else if kt.eq_ignore_ascii_case("x-triforge-token") {
                header_admin_token = Some(vt.to_string());
            } else if kt.eq_ignore_ascii_case("authorization") && header_admin_token.is_none() {
                if let Some(tok) = vt.strip_prefix("Bearer ").or_else(|| vt.strip_prefix("bearer ")) {
                    header_admin_token = Some(tok.trim().to_string());
                }
            }
        }
    }

    // DNS Rebinding protection when bound to loopback
    if is_loopback_host_str(&ctrl.host) {
        if let Some(ref h) = header_host {
            let host_only = if h.starts_with('[') {
                h.split(']').next().map(|s| format!("{s}]")).unwrap_or_default()
            } else {
                h.split(':').next().unwrap_or(h).to_string()
            };
            if !is_loopback_host_str(&host_only) {
                return write_admin_json(&mut stream, 403, r#"{"error":"forbidden Host header (DNS rebinding guard)"}"#);
            }
        }
    }

    if method == "OPTIONS" {
        if is_admin_route {
            return write_admin_json(&mut stream, 403, r#"{"error":"CORS preflight denied on admin control plane"}"#);
        }
        return write_cors_preflight(&mut stream);
    }

    // Strict CSRF / Origin / Token lockdown on `/foundry/admin/*`
    if is_admin_route {
        if let Some(ref sfs) = header_sec_fetch_site {
            if sfs.eq_ignore_ascii_case("cross-site") {
                return write_admin_json(&mut stream, 403, r#"{"ok":false,"error":"cross-site request blocked"}"#);
            }
        }
        if let Some(ref orig) = header_origin {
            let allowed_1 = format!("http://127.0.0.1:{}", ctrl.bound_port);
            let allowed_2 = format!("http://localhost:{}", ctrl.bound_port);
            let allowed_3 = format!("http://{}:{}", ctrl.host, ctrl.bound_port);
            if !orig.eq_ignore_ascii_case(&allowed_1)
                && !orig.eq_ignore_ascii_case(&allowed_2)
                && !orig.eq_ignore_ascii_case(&allowed_3)
            {
                return write_admin_json(&mut stream, 403, r#"{"ok":false,"error":"cross-origin admin request blocked"}"#);
            }
        }
        if method == "POST" {
            let ct_ok = header_content_type
                .as_deref()
                .map(|ct| ct.to_ascii_lowercase().starts_with("application/json"))
                .unwrap_or(false);
            if !ct_ok {
                return write_admin_json(&mut stream, 415, r#"{"ok":false,"error":"Content-Type must be application/json"}"#);
            }
        }
        let tok_ok = header_admin_token
            .as_deref()
            .map(|t| constant_time_eq_str(t, &ctrl.admin_token))
            .unwrap_or(false);
        if !tok_ok {
            return write_admin_json(&mut stream, 401, r#"{"ok":false,"error":"unauthorized admin request (missing or invalid X-TriForge-Token)"}"#);
        }
    }

    let max_body = if is_admin_route {
        MAX_ADMIN_BODY_BYTES
    } else {
        MAX_API_BODY_BYTES
    };
    if is_chunked && content_len.is_some() {
        return write_json(
            &mut stream,
            400,
            r#"{"error":"conflicting Transfer-Encoding and Content-Length headers"}"#,
        );
    }
    let mut body_bytes: Vec<u8> = Vec::new();
    if is_chunked {
        loop {
            let Some(size_ln) = read_bounded_line(&mut reader, 256)? else {
                return write_json(&mut stream, 400, r#"{"error":"unexpected EOF in chunked body"}"#);
            };
            let hex_part = size_ln.trim().split(';').next().unwrap_or("");
            let Ok(chunk_len) = usize::from_str_radix(hex_part, 16) else {
                return write_json(&mut stream, 400, r#"{"error":"invalid chunk size"}"#);
            };
            if chunk_len == 0 {
                let mut trail = [0u8; 2];
                let _ = reader.read_exact(&mut trail);
                break;
            }
            let Some(next_len) = body_bytes.len().checked_add(chunk_len) else {
                return write_json(&mut stream, 413, r#"{"error":"payload size overflow"}"#);
            };
            if next_len > max_body {
                return write_json(&mut stream, 413, r#"{"error":"payload too large"}"#);
            }
            let cur = body_bytes.len();
            body_bytes.resize(next_len, 0);
            reader.read_exact(&mut body_bytes[cur..next_len])?;
            let mut crlf = [0u8; 2];
            reader.read_exact(&mut crlf)?;
        }
    } else if let Some(clen) = content_len {
        if clen > max_body {
            return write_json(&mut stream, 413, r#"{"error":"Content-Length exceeds limit"}"#);
        }
        if clen > 0 {
            body_bytes.reserve(clen.min(65_536));
            reader.by_ref().take(clen as u64).read_to_end(&mut body_bytes)?;
            if body_bytes.len() != clen {
                return write_json(&mut stream, 400, r#"{"error":"incomplete HTTP request body"}"#);
            }
        }
    }

    // Relax read timeout after headers+body are fully received so long inference does not time out
    let _ = stream.set_read_timeout(Some(Duration::from_secs(300)));

    match (method, path) {
        ("GET", "/") | ("GET", "/ui") | ("GET", "/index.html") => {
            let allow_lan_admin = std::env::var("TRIFORGE_ALLOW_LAN_ADMIN")
                .ok()
                .as_deref()
                == Some("1");
            let peer_is_loopback = stream
                .peer_addr()
                .map(|a| a.ip().to_canonical().is_loopback())
                .unwrap_or(false);
            let html = if peer_is_loopback || allow_lan_admin {
                let token_script = format!(
                    "<script>window.__TRIFORGE_ADMIN_TOKEN__=\"{}\";</script></head>",
                    ctrl.admin_token
                );
                EMBEDDED_CONSOLE_HTML.replacen("</head>", &token_script, 1)
            } else {
                EMBEDDED_CONSOLE_HTML.to_string()
            };
            write_html(&mut stream, 200, &html)
        }
        ("GET", "/assets/triforge-logo.jpg") | ("GET", "/favicon.ico") => {
            write_binary(&mut stream, 200, "image/jpeg", EMBEDDED_LOGO_JPEG)
        }
        ("GET", "/foundry/admin/state") => {
            handle_admin_get_state(&mut stream, &engine, &scheduler, &ctrl)
        }
        ("POST", "/foundry/admin/models") => {
            handle_admin_post_models(&mut stream, &body_bytes, &engine, &scheduler, &ctrl)
        }
        ("POST", "/foundry/admin/service") => {
            handle_admin_post_service(&mut stream, &body_bytes, &engine, &scheduler, &ctrl)
        }
        ("POST", "/foundry/admin/cache") => handle_admin_post_cache(&mut stream, &body_bytes),
        ("POST", "/foundry/admin/cli") => {
            handle_admin_post_cli(&mut stream, &body_bytes, &engine, &scheduler, &ctrl)
        }
        ("GET", "/health") | ("GET", "/v1/hardware") => {
            let snap = ctrl.refresh_or_read_telemetry(&engine);
            let (policy_str, flm_client_opt) = match scheduler.try_lock() {
                Ok(s_guard) => (
                    s_guard.cfg.policy.as_str(),
                    s_guard.sidecar.as_ref().map(|s| s.client.clone()),
                ),
                Err(_) => ("auto", None),
            };
            let npu_live = flm_client_opt
                .as_ref()
                .map(|c| c.is_server_alive())
                .unwrap_or(false);
            let pwr = query_power_supply_telemetry();
            let ram_gib = query_memory_telemetry()
                .map(|m| m.total_usable_gib())
                .unwrap_or(27.8);
            let primary_model = if snap.gguf_loaded {
                PRIMARY_GGUF_MODEL_ID
            } else {
                PRIMARY_BNB4_MODEL_ID
            };
            let payload = qwen4_json::to_string(&HealthResponse {
                status: "ok",
                runtime: "triforge-rust-hyperengine-v2.2.1-zero-deps",
                bound_port: ctrl.bound_port,
                primary_model,
                weight_backend: snap.weight_backend,
                safetensors_loaded: snap.safetensors_loaded,
                gguf_loaded: snap.gguf_loaded,
                gguf_architecture: &snap.gguf_arch,
                gguf_shards: snap.gguf_shards,
                gguf_tensors: snap.gguf_tensors,
                engram_format: snap.engram_format,
                rocm_gfx1150_active: snap.rocm_active,
                rocm_kernel_dispatches: snap.rocm_dispatches,
                silicon_route: snap.silicon_route,
                avx512_bf16: snap.avx512_bf16,
                xdna2_npu_policy: policy_str,
                xdna2_flm_sidecar_live: npu_live,
                on_battery: pwr.on_battery,
                usable_ram_gib: (ram_gib * 100.0).round() / 100.0,
                moe_warm_experts: snap.moe_warm,
                moe_total_experts: snap.moe_total,
                moe_prefetch_completed: snap.moe_done,
                precision_profile: snap.precision_profile,
                qsa_kv_precision: snap.qsa_kv_precision,
                gdn_state_precision: snap.gdn_state_precision,
                sensitive_bf16: snap.sensitive_bf16,
            });
            write_json(&mut stream, 200, &payload)
        }
        ("GET", "/v1/models") => {
            let cfg = load_config();
            let snap = ctrl.refresh_or_read_telemetry(&engine);
            let main_owner = snap.silicon_route;
            let mut models: Vec<Value> = cfg
                .loaded_models
                .iter()
                .map(|id| {
                    let is_npu = resolve_catalog_model(id)
                        .map(|m| m.device == "npu")
                        .unwrap_or(false);
                    let owner = if is_npu {
                        "amd-xdna2-fastflowlm-q4nx"
                    } else {
                        main_owner
                    };
                    let display_id = if !is_npu
                        && snap.gguf_loaded
                        && id.eq_ignore_ascii_case(PRIMARY_BNB4_MODEL_ID)
                    {
                        PRIMARY_GGUF_MODEL_ID
                    } else if !is_npu
                        && snap.safetensors_loaded
                        && id.eq_ignore_ascii_case(PRIMARY_GGUF_MODEL_ID)
                    {
                        PRIMARY_BNB4_MODEL_ID
                    } else {
                        id.as_str()
                    };
                    json!({
                        "id": display_id,
                        "object": "model",
                        "owned_by": owner,
                    })
                })
                .collect();
            let npu_client = {
                let s_guard = scheduler.lock().unwrap();
                s_guard.sidecar.as_ref().map(|s| s.client.clone())
            };
            if let Some(cli) = npu_client {
                if let Ok(flm_list) = cli.list_installed_models() {
                    for m in flm_list {
                        let npu_id = format!("npu/{m}");
                        if !models
                            .iter()
                            .any(|v| v.get("id").and_then(|s| s.as_str()) == Some(&npu_id))
                        {
                            models.push(json!({
                                "id": npu_id,
                                "object": "model",
                                "owned_by": "amd-xdna2-fastflowlm-q4nx",
                            }));
                        }
                    }
                }
            }
            let out = json!({"object": "list", "data": models}).to_string();
            write_json(&mut stream, 200, &out)
        }
        ("POST", "/v1/embeddings") => {
            let npu_client = {
                let s_guard = scheduler.lock().unwrap();
                s_guard.sidecar.as_ref().map(|s| s.client.clone())
            };
            if let Some(cli) = npu_client {
                match cli.forward_embeddings(&body_bytes) {
                    Ok(resp) => write_json(&mut stream, 200, &resp),
                    Err(e) => {
                        let msg = json!({"error": e}).to_string();
                        write_json(&mut stream, 502, &msg)
                    }
                }
            } else {
                write_json(
                    &mut stream,
                    503,
                    r#"{"error":"XDNA 2 NPU FastFlowLM sidecar is not configured"}"#,
                )
            }
        }
        ("POST", "/v1/eval/logprobs") => handle_eval_logprobs(&mut stream, &body_bytes, engine),
        ("POST", "/v1/chat/completions") => {
            let raw_json_val: Value = match qwen4_json::parse_slice(&body_bytes) {
                Ok(v) => v,
                Err(e) => {
                    let msg =
                        json!({"error": format!("invalid json: {e}")}).to_string();
                    return write_json(&mut stream, 400, &msg);
                }
            };
            let req: OpenAiChatRequest = match OpenAiChatRequest::from_json(&raw_json_val) {
                Ok(r) => r,
                Err(e) => {
                    let msg = json!({"error": format!("invalid chat schema: {e}")})
                        .to_string();
                    return write_json(&mut stream, 400, &msg);
                }
            };
            handle_chat_completion(
                &mut stream,
                engine,
                scheduler,
                &ctrl,
                raw_json_val,
                req,
                header_silicon_target.as_deref(),
                default_effort,
            )
        }
        _ => write_json(&mut stream, 404, r#"{"error":"not found"}"#),
    }
}

fn handle_admin_get_state(
    stream: &mut TcpStream,
    engine: &Arc<Mutex<Qwen4BareMetalEngine>>,
    scheduler: &Arc<Mutex<TriSiliconScheduler>>,
    ctrl: &DaemonControlShared,
) -> std::io::Result<()> {
    let cfg = load_config();
    let pwr = query_power_supply_telemetry();
    let mem = query_memory_telemetry().ok();
    let usable_gib = mem.map(|m| m.total_usable_gib()).unwrap_or(27.80);
    let avail_gib = mem.map(|m| m.available_gib()).unwrap_or(18.00);
    let snap = ctrl.refresh_or_read_telemetry(engine);
    let mtp_depth = snap.mtp_draft_depth;
    let safetensors_mounted = snap.bound_mounted;
    let vision_mounted = snap.vision_mounted;
    let weight_backend = snap.weight_backend;
    let gguf_loaded = snap.gguf_loaded;
    let gguf_arch = snap.gguf_arch;
    let gguf_shards = snap.gguf_shards;
    let gguf_tensors = snap.gguf_tensors;
    let engram_format = snap.engram_format;
    let precision_profile = snap.precision_profile;
    let (policy_str, flm_port, flm_client_opt, flm_bin_ok, flm_child_running, active_npu_model) = {
        let mut sg = scheduler.lock().unwrap();
        let fp = sg
            .sidecar
            .as_ref()
            .map(|s| s.cfg.port)
            .unwrap_or(cfg.flm_port);
        let cli = sg.sidecar.as_ref().map(|s| s.client.clone());
        let bin_ok = sg
            .sidecar
            .as_ref()
            .map(|s| s.has_flm_binary())
            .unwrap_or(false);
        let child_run = sg
            .sidecar
            .as_mut()
            .map(|s| s.is_child_running())
            .unwrap_or(false);
        let active_npu = sg
            .sidecar
            .as_ref()
            .map(|s| s.effective_served_model_id())
            .unwrap_or_else(|| cfg.npu_model.clone());
        (
            sg.cfg.policy.as_str().to_string(),
            fp,
            cli,
            bin_ok,
            child_run,
            active_npu,
        )
    };
    let flm_live = flm_client_opt
        .as_ref()
        .map(|c| c.is_server_alive())
        .unwrap_or(false);
    let flm_starting = !flm_live && flm_child_running;
    let pmode = match cfg.npu_pmode.as_str() {
        "auto" => NpuPowerMode::auto_from_power_supply().as_flm_flag(),
        other => NpuPowerMode::parse(other)
            .unwrap_or_else(|_| NpuPowerMode::auto_from_power_supply())
            .as_flm_flag(),
    };
    let cached = effective_cached_set(&cfg);
    let logs = read_last_log_lines(60);
    let effective_model_dir = resolve_effective_primary_model_dir(&cfg)
        .map(|p| p.to_string_lossy().into_owned())
        .or_else(|| cfg.primary_model_dir.clone());
    let mut effective_loaded_models: Vec<String> = cfg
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
        && !effective_loaded_models.iter().any(|id| {
            resolve_catalog_model(id)
                .map(|m| m.device == "npu")
                .unwrap_or(false)
        })
    {
        effective_loaded_models.push(cfg.npu_model.clone());
    }

    let mut state_map = qwen4_json::Map::new();
    state_map.insert("running".into(), true.to_json());
    state_map.insert("pid".into(), ctrl.pid.to_json());
    state_map.insert("host".into(), ctrl.host.to_json());
    state_map.insert("port".into(), ctrl.bound_port.to_json());
    state_map.insert(
        "uptime_sec".into(),
        now_unix_secs().saturating_sub(ctrl.started_unix_sec).to_json(),
    );
    state_map.insert(
        "idle_timeout_minutes".into(),
        ctrl.idle_timeout_minutes.load(Ordering::Relaxed).to_json(),
    );
    state_map.insert("flm_port".into(), flm_port.to_json());
    state_map.insert("flm_sidecar_live".into(), flm_live.to_json());
    state_map.insert("flm_sidecar_starting".into(), flm_starting.to_json());
    state_map.insert("active_npu_model".into(), active_npu_model.to_json());
    state_map.insert("fast_npu_model".into(), cfg.fast_npu_model.to_json());
    state_map.insert(
        "npu_speculative_active".into(),
        qwen4_hal_npu::is_speculative_flm_tag(&active_npu_model).to_json(),
    );
    state_map.insert("flm_binary_detected".into(), flm_bin_ok.to_json());
    state_map.insert("safetensors_mounted".into(), safetensors_mounted.to_json());
    state_map.insert("weight_backend".into(), weight_backend.to_json());
    state_map.insert("gguf_loaded".into(), gguf_loaded.to_json());
    state_map.insert("gguf_architecture".into(), gguf_arch.to_json());
    state_map.insert("gguf_shards".into(), gguf_shards.to_json());
    state_map.insert("gguf_tensors".into(), gguf_tensors.to_json());
    state_map.insert("engram_format".into(), engram_format.to_json());
    state_map.insert("precision_profile".into(), precision_profile.to_json());
    state_map.insert("ple_sidecar_path".into(), cfg.ple_sidecar_path.to_json());
    state_map.insert("mmproj_path".into(), cfg.mmproj_path.to_json());
    state_map.insert("vision_encoder_mounted".into(), vision_mounted.to_json());
    state_map.insert("primary_model_dir".into(), effective_model_dir.to_json());
    state_map.insert("npu_policy".into(), policy_str.to_json());
    state_map.insert("npu_pmode".into(), pmode.to_json());
    state_map.insert("mtp_draft_depth".into(), mtp_depth.to_json());
    state_map.insert("on_battery".into(), pwr.on_battery.to_json());
    state_map.insert("battery_percent".into(), pwr.battery_percent.to_json());
    state_map.insert(
        "usable_ram_gib".into(),
        ((usable_gib * 100.0).round() / 100.0).to_json(),
    );
    state_map.insert(
        "available_ram_gib".into(),
        ((avail_gib * 100.0).round() / 100.0).to_json(),
    );
    state_map.insert("cache_location".into(), cfg.cache_location.to_json());
    state_map.insert("loaded_models".into(), effective_loaded_models.to_json());
    state_map.insert("cached_models".into(), cached.to_json());
    state_map.insert("recent_logs".into(), logs.to_json());
    let state_json = Value::Object(state_map);
    write_admin_json(stream, 200, &state_json.to_string())
}

fn execute_model_load(
    model_q: &str,
    explicit_model_dir: Option<&str>,
    engine: &Arc<Mutex<Qwen4BareMetalEngine>>,
    scheduler: &Arc<Mutex<TriSiliconScheduler>>,
    ctrl: &DaemonControlShared,
) -> Result<Value, (u16, String)> {
    let mut cfg = load_config();
    let usable_gib = query_memory_telemetry()
        .map(|m| m.total_usable_gib())
        .unwrap_or(27.80);

    let explicit_clean = explicit_model_dir.map(str::trim).filter(|s| !s.is_empty());
    if let Some(dir_str) = explicit_clean {
        if is_unc_or_forbidden_admin_path(dir_str) {
            return Err((400, "禁止挂载远程 UNC/网络共享模型路径".to_string()));
        }
    }
    if is_unc_or_forbidden_admin_path(model_q.trim()) {
        return Err((400, "禁止挂载远程 UNC/网络共享模型路径".to_string()));
    }
    let mut resolved_local_q4nx: Option<(PathBuf, qwen4_hal_npu::LocalQ4nxPackage)> = None;
    if let Some(dir_str) = explicit_clean {
        let p = PathBuf::from(dir_str);
        if let Some(pkg) = qwen4_hal_npu::inspect_local_q4nx_dir(&p) {
            resolved_local_q4nx = Some((p, pkg));
        }
    } else if !model_q.trim().is_empty() {
        let p = PathBuf::from(model_q.trim());
        if let Some(pkg) = qwen4_hal_npu::inspect_local_q4nx_dir(&p) {
            resolved_local_q4nx = Some((p, pkg));
        }
    }

    let spec_opt = resolve_catalog_model(model_q).or_else(|| {
        resolved_local_q4nx.as_ref().and_then(|(_, pkg)| {
            if pkg.family == "qwen3.5" {
                let low = pkg.served_model_id.to_ascii_lowercase();
                if low.contains("0.8b") {
                    resolve_catalog_model("qwen3.5:0.8b")
                } else if low.contains("9b") {
                    resolve_catalog_model("qwen3.5:9b")
                } else {
                    None
                }
            } else if pkg.family == "lfm2" {
                resolve_catalog_model("lfm3:1.7b")
            } else {
                None
            }
        })
    });

    if let Some(spec) = spec_opt {
        let (ok, mut reason) = check_catalog_admission(spec, &cfg.loaded_models, usable_gib);
        if !ok {
            append_daemon_log("ERROR", "hyperengine::guard", &reason);
            return Err((400, reason));
        }

        if let Some(dir_str) = explicit_clean {
            if is_unc_or_forbidden_admin_path(dir_str) {
                return Err((400, "禁止挂载远程 UNC/网络共享模型路径".to_string()));
            }
        }

        if spec.id.eq_ignore_ascii_case(PRIMARY_BNB4_MODEL_ID)
            || spec.id.eq_ignore_ascii_case(PRIMARY_GGUF_MODEL_ID)
        {
            if let Some(dir) = explicit_clean
                .map(PathBuf::from)
                .or_else(|| resolve_effective_primary_model_dir(&cfg))
            {
                let skip_v = cfg.skip_vision;
                let ple_opt = cfg
                    .ple_sidecar_path
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(Path::new);
                let mut g = engine
                    .lock()
                    .map_err(|_| (500, "主引擎互斥锁异常".to_string()))?;
                match g.reload_model_dir_with_ple(&dir, ple_opt, skip_v) {
                    Ok(n_tensors) => {
                        g.start_background_moe_prefetch();
                        ctrl.publish_telemetry(&g);
                        cfg.primary_model_dir = Some(dir.to_string_lossy().into_owned());
                        reason = format!(
                            "已热挂载 {} [backend={}, {} 个张量, engram={}]",
                            dir.display(),
                            g.weight_backend_label(),
                            n_tensors,
                            g.engram_format_label()
                        );
                    }
                    Err(e) => {
                        let msg = format!("挂载主权重目录 {} 失败: {e}", dir.display());
                        append_daemon_log("ERROR", "hyperengine::model", &msg);
                        return Err((400, msg));
                    }
                }
            } else {
                reason = "主引擎准入通过 (当前尚未绑定本地权重目录，可在『服务与集成』中填入 --model-dir 热挂载)".to_string();
            }
            if !cfg
                .cached_models
                .iter()
                .any(|x| x.eq_ignore_ascii_case(spec.id))
            {
                cfg.cached_models.push(spec.id.to_string());
            }
            if !cfg
                .loaded_models
                .iter()
                .any(|x| x.eq_ignore_ascii_case(spec.id))
            {
                cfg.loaded_models.push(spec.id.to_string());
            }
            let _ = save_config(&cfg);
            append_daemon_log(
                "INFO",
                "hyperengine::model",
                &format!("加载模型 {} ({}) -> {}", spec.alias, spec.id, reason),
            );
            return Ok(json!({
                "ok": true,
                "model": spec.id,
                "served_model_id": spec.id,
                "flm_sidecar_live": false,
                "note": reason
            }));
        }

        // XDNA 2 NPU 模型加载路径（优先目录参数，其次本地 cache_location/./models 自动探测，最后走 FLM tag）
        let local_dir = resolved_local_q4nx
            .as_ref()
            .map(|(p, _)| p.clone())
            .or_else(|| resolve_local_npu_model_dir(&cfg, spec.id));
        cfg.npu_model = spec.id.to_string();

        let desired_pmode = match cfg.npu_pmode.as_str() {
            "auto" => NpuPowerMode::auto_from_power_supply(),
            other => NpuPowerMode::parse(other)
                .unwrap_or_else(|_| NpuPowerMode::auto_from_power_supply()),
        };
        let main_res = ctrl
            .refresh_or_read_telemetry(engine)
            .estimated_resident_gib;

        let mut pending_npu: Option<(qwen4_hal_npu::FlmNpuClient, String, String)> = None;
        if let Ok(mut sg) = scheduler.lock() {
            sg.cfg.default_npu_model = spec.id.to_string();
            if let Some(sup) = sg.sidecar.as_mut() {
                if !sup.has_flm_binary() {
                    return Err((
                        503,
                        "本机尚未安装 FastFlowLM (未检出 flm.exe)，请安装 flm-setup.msi 后点击加载".to_string(),
                    ));
                }
                sup.cfg.pmode = desired_pmode;
                match sup.switch_model_async(spec.id, local_dir.clone(), main_res) {
                    Ok((v, client)) => {
                        let served_id = sup.effective_served_model_id();
                        pending_npu = Some((client, v.reason, served_id));
                    }
                    Err(e) => return Err((502, format!("拉起 XDNA 2 FLM 旁路失败: {e}"))),
                }
            } else {
                return Err((503, "TriSiliconScheduler 未配置 FLM NPU 旁路".to_string()));
            }
        }

        let mut flm_live = false;
        let mut served_id = spec.id.to_string();
        if let Some((client, v_reason, sid)) = pending_npu {
            served_id = sid;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
            while std::time::Instant::now() < deadline {
                if client.is_server_alive() {
                    flm_live = true;
                    break;
                }
                if let Ok(mut sg) = scheduler.lock() {
                    if let Some(sup) = sg.sidecar.as_mut() {
                        if let Some(exit_err) = sup.poll_child_early_exit() {
                            append_daemon_log("ERROR", "hyperengine::npu", &exit_err);
                            return Err((502, exit_err));
                        }
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
            if flm_live {
                reason = format!(
                    "XDNA 2 NPU 已就绪 ({}) -> {} | {}",
                    served_id,
                    local_dir
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| spec.id.to_string()),
                    v_reason
                );
            } else {
                reason = format!("{v_reason} (FLM 正在后台加载 4GB Q4NX 权重，请稍候数秒)");
            }
        }

        if !cfg
            .cached_models
            .iter()
            .any(|x| x.eq_ignore_ascii_case(spec.id))
        {
            cfg.cached_models.push(spec.id.to_string());
        }
        if !cfg
            .loaded_models
            .iter()
            .any(|x| x.eq_ignore_ascii_case(spec.id))
        {
            cfg.loaded_models.push(spec.id.to_string());
        }
        ctrl.last_npu_activity_unix_sec
            .store(now_unix_secs(), Ordering::Relaxed);
        ctrl.npu_auto_reclaimed.store(false, Ordering::Relaxed);
        let _ = save_config(&cfg);
        append_daemon_log(
            "INFO",
            "hyperengine::model",
            &format!("加载模型 {} ({}) -> {}", spec.alias, served_id, reason),
        );
        return Ok(json!({
            "ok": true,
            "model": spec.id,
            "served_model_id": served_id,
            "flm_sidecar_live": flm_live,
            "note": reason
        }));
    }

    // 兜底：目录模型未映射内置目录项，直接按本地 Q4NX 包挂载
    if let Some((dir, pkg)) = resolved_local_q4nx {
        let desired_pmode = match cfg.npu_pmode.as_str() {
            "auto" => NpuPowerMode::auto_from_power_supply(),
            other => NpuPowerMode::parse(other)
                .unwrap_or_else(|_| NpuPowerMode::auto_from_power_supply()),
        };
        let main_res = ctrl
            .refresh_or_read_telemetry(engine)
            .estimated_resident_gib;
        cfg.npu_model = pkg.served_model_id.clone();

        let (client, v_reason, served_id) = {
            let mut sg = scheduler.lock().unwrap();
            let Some(sup) = sg.sidecar.as_mut() else {
                return Err((503, "TriSiliconScheduler 未配置 FLM NPU 旁路".to_string()));
            };
            if !sup.has_flm_binary() {
                return Err((503, "本机未检出 flm.exe，请先安装 FastFlowLM".to_string()));
            }
            sup.cfg.pmode = desired_pmode;
            match sup.switch_model_async(&pkg.served_model_id, Some(dir.clone()), main_res) {
                Ok((v, c)) => (c, v.reason, sup.effective_served_model_id()),
                Err(e) => return Err((502, e)),
            }
        };

        let mut flm_live = false;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while std::time::Instant::now() < deadline {
            if client.is_server_alive() {
                flm_live = true;
                break;
            }
            if let Ok(mut sg) = scheduler.lock() {
                if let Some(sup) = sg.sidecar.as_mut() {
                    if let Some(exit_err) = sup.poll_child_early_exit() {
                        append_daemon_log("ERROR", "hyperengine::npu", &exit_err);
                        return Err((502, exit_err));
                    }
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        let reason = if flm_live {
            format!("已加载本地 Q4NX 模型 {} ({}) -> {}", served_id, dir.display(), v_reason)
        } else {
            format!("已拉起本地 Q4NX 模型 {} ({})，权重加载中", served_id, dir.display())
        };
        if !cfg
            .loaded_models
            .iter()
            .any(|x| x.eq_ignore_ascii_case(&served_id))
        {
            cfg.loaded_models.push(served_id.clone());
        }
        ctrl.last_npu_activity_unix_sec
            .store(now_unix_secs(), Ordering::Relaxed);
        ctrl.npu_auto_reclaimed.store(false, Ordering::Relaxed);
        let _ = save_config(&cfg);
        append_daemon_log("INFO", "hyperengine::npu", &reason);
        return Ok(json!({
            "ok": true,
            "model": served_id,
            "served_model_id": served_id,
            "flm_sidecar_live": flm_live,
            "note": reason
        }));
    }

    Err((404, format!("未知模型或无效模型目录: `{model_q}`")))
}

fn execute_model_unload(
    action: &str,
    model_q: &str,
    engine: &Arc<Mutex<Qwen4BareMetalEngine>>,
    scheduler: &Arc<Mutex<TriSiliconScheduler>>,
    ctrl: &DaemonControlShared,
) -> Value {
    let mut cfg = load_config();
    match action {
        "unload_all" => {
            cfg.loaded_models.clear();
            let _ = save_config(&cfg);
            if let Ok(mut g) = engine.lock() {
                g.unload_weights();
                ctrl.publish_telemetry(&g);
            }
            if let Ok(mut sg) = scheduler.lock() {
                if let Some(sup) = sg.sidecar.as_mut() {
                    sup.stop_sidecar();
                }
            }
            append_daemon_log("INFO", "hyperengine::model", "已卸载全部驻留模型并停止 NPU 子进程");
            json!({
                "ok": true,
                "flm_sidecar_live": false,
                "note": "已卸载全部常驻模型并停止 flm.exe 旁路进程，统一内存已释放。"
            })
        }
        "unload_npu" => {
            cfg.loaded_models.retain(|x| {
                resolve_catalog_model(x)
                    .map(|m| m.device != "npu")
                    .unwrap_or(!x.to_ascii_lowercase().ends_with(":local"))
            });
            let _ = save_config(&cfg);
            if let Ok(mut sg) = scheduler.lock() {
                if let Some(sup) = sg.sidecar.as_mut() {
                    sup.stop_sidecar();
                }
            }
            append_daemon_log("INFO", "hyperengine::npu", "已卸载 XDNA 2 NPU 模型并停止 flm.exe 旁路进程");
            json!({
                "ok": true,
                "flm_sidecar_live": false,
                "note": "已卸载 XDNA 2 NPU 模型并停止 flm.exe 旁路进程。"
            })
        }
        _ => {
            let target_id = resolve_catalog_model(model_q)
                .map(|m| m.id.to_string())
                .unwrap_or_else(|| model_q.to_string());
            cfg.loaded_models.retain(|x| {
                !x.eq_ignore_ascii_case(&target_id) && !x.eq_ignore_ascii_case(model_q)
            });
            let _ = save_config(&cfg);
            if target_id.eq_ignore_ascii_case(PRIMARY_BNB4_MODEL_ID)
                || target_id.eq_ignore_ascii_case(PRIMARY_GGUF_MODEL_ID)
            {
                if let Ok(mut g) = engine.lock() {
                    g.unload_weights();
                    ctrl.publish_telemetry(&g);
                }
            } else if resolve_catalog_model(&target_id)
                .map(|m| m.device == "npu")
                .unwrap_or_else(|| target_id.to_ascii_lowercase().ends_with(":local"))
            {
                let any_npu_left = cfg.loaded_models.iter().any(|x| {
                    resolve_catalog_model(x)
                        .map(|m| m.device == "npu")
                        .unwrap_or_else(|| x.to_ascii_lowercase().ends_with(":local"))
                });
                if !any_npu_left {
                    if let Ok(mut sg) = scheduler.lock() {
                        if let Some(sup) = sg.sidecar.as_mut() {
                            sup.stop_sidecar();
                        }
                    }
                }
            }
            append_daemon_log(
                "INFO",
                "hyperengine::model",
                &format!("已卸载模型 {target_id} 并释放统一内存工作集"),
            );
            json!({
                "ok": true,
                "flm_sidecar_live": scheduler
                    .lock()
                    .ok()
                    .and_then(|sg| sg.sidecar.as_ref().map(|s| s.client.is_server_alive()))
                    .unwrap_or(false),
                "note": format!("已卸载模型 {target_id} 并释放统一内存工作集")
            })
        }
    }
}

fn handle_admin_post_models(
    stream: &mut TcpStream,
    body_bytes: &[u8],
    engine: &Arc<Mutex<Qwen4BareMetalEngine>>,
    scheduler: &Arc<Mutex<TriSiliconScheduler>>,
    ctrl: &DaemonControlShared,
) -> std::io::Result<()> {
    let payload: Value =
        qwen4_json::parse_slice(body_bytes).unwrap_or_else(|_| json!({}));
    let action = payload
        .get("action")
        .and_then(|s| s.as_str())
        .unwrap_or("");
    let model_q = payload
        .get("model")
        .and_then(|s| s.as_str())
        .unwrap_or("");
    let model_dir_q = payload.get("model_dir").and_then(|s| s.as_str());
    let mut cfg = load_config();

    match action {
        "load" => match execute_model_load(model_q, model_dir_q, engine, scheduler, ctrl) {
            Ok(out) => write_admin_json(stream, 200, &out.to_string()),
            Err((code, err)) => {
                let msg = json!({"ok": false, "error": err}).to_string();
                write_admin_json(stream, code, &msg)
            }
        },
        "unload" | "unload_all" | "unload_npu" => {
            let out = execute_model_unload(action, model_q, engine, scheduler, ctrl);
            write_admin_json(stream, 200, &out.to_string())
        }
        "download" => {
            if let Some(spec) = resolve_catalog_model(model_q) {
                if !cfg
                    .cached_models
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(spec.id))
                {
                    cfg.cached_models.push(spec.id.to_string());
                    let _ = save_config(&cfg);
                }
                append_daemon_log(
                    "INFO",
                    "hyperengine::cache",
                    &format!("已注册缓存 {} ({:.2} GB)", spec.id, spec.disk_gib),
                );
            }
            write_admin_json(stream, 200, r#"{"ok":true}"#)
        }
        "remove_cache" => {
            let target_id = resolve_catalog_model(model_q)
                .map(|m| m.id.to_string())
                .unwrap_or_else(|| model_q.to_string());
            cfg.loaded_models
                .retain(|x| !x.eq_ignore_ascii_case(&target_id));
            cfg.cached_models
                .retain(|x| !x.eq_ignore_ascii_case(&target_id));
            let _ = save_config(&cfg);
            append_daemon_log(
                "WARN",
                "hyperengine::cache",
                &format!("已清理模型缓存记录: {target_id}"),
            );
            write_admin_json(stream, 200, r#"{"ok":true}"#)
        }
        _ => write_admin_json(stream, 400, r#"{"ok":false,"error":"unknown model action"}"#),
    }
}

fn handle_admin_post_service(
    stream: &mut TcpStream,
    body_bytes: &[u8],
    engine: &Arc<Mutex<Qwen4BareMetalEngine>>,
    scheduler: &Arc<Mutex<TriSiliconScheduler>>,
    ctrl: &DaemonControlShared,
) -> std::io::Result<()> {
    let payload: Value =
        qwen4_json::parse_slice(body_bytes).unwrap_or_else(|_| json!({}));
    let action = payload
        .get("action")
        .and_then(|s| s.as_str())
        .unwrap_or("");

    match action {
        "stop" => {
            append_daemon_log("WARN", "hyperengine::server", "收到管理面停止服务指令");
            ctrl.shutdown_requested.store(true, Ordering::Relaxed);
            write_admin_json(stream, 200, r#"{"ok":true,"status":"stopping"}"#)
        }
        "configure" => {
            let mut cfg = load_config();
            if let Some(h) = payload.get("host").and_then(|s| s.as_str()) {
                let ht = h.trim();
                if !is_loopback_host_str(ht) && !ctrl.allow_lan {
                    return write_admin_json(
                        stream,
                        403,
                        r#"{"ok":false,"error":"在线切换非回环监听地址已被拒绝；请在命令行显式设置 TRIFORGE_ALLOW_LAN=1 或使用 CLI --host 启动"}"#,
                    );
                }
                cfg.host = ht.to_string();
            }
            if let Some(p_val) = payload.get("port") {
                let Some(p) = p_val.as_u64().and_then(|n| u16::try_from(n).ok()) else {
                    return write_admin_json(stream, 400, r#"{"ok":false,"error":"invalid port (0..=65535)"}"#);
                };
                cfg.port = p;
            }
            if let Some(fp_val) = payload.get("flm_port") {
                let Some(fp) = fp_val.as_u64().and_then(|n| u16::try_from(n).ok()).filter(|&n| n >= 1024 && n != ctrl.bound_port) else {
                    return write_admin_json(stream, 400, r#"{"ok":false,"error":"invalid flm_port (must be 1024..=65535 and != bound_port)"}"#);
                };
                cfg.flm_port = fp;
            }
            if let Some(idle) = payload
                .get("idle_timeout_minutes")
                .and_then(|n| n.as_u64())
            {
                cfg.idle_timeout_minutes = idle;
                ctrl.idle_timeout_minutes.store(idle, Ordering::Relaxed);
            }
            if let Some(npu_idle) = payload
                .get("npu_idle_timeout_minutes")
                .and_then(|n| n.as_u64())
            {
                cfg.npu_idle_timeout_minutes = npu_idle;
                ctrl.npu_idle_timeout_minutes
                    .store(npu_idle, Ordering::Relaxed);
            }
            if let Some(nc) = payload.get("npu_ctx_len").and_then(|n| n.as_u64()) {
                cfg.npu_ctx_len = (nc as usize).clamp(512, 32768);
                if let Ok(mut sg) = scheduler.lock() {
                    if let Some(sup) = sg.sidecar.as_mut() {
                        sup.cfg.ctx_len = cfg.npu_ctx_len;
                    }
                }
            }
            if let Some(nt) = payload.get("npu_text_only").and_then(|b| b.as_bool()) {
                cfg.npu_text_only = nt;
                if let Ok(mut sg) = scheduler.lock() {
                    if let Some(sup) = sg.sidecar.as_mut() {
                        sup.cfg.text_only_mode = nt;
                    }
                }
            }
            if let Some(pol_str) = payload.get("npu_policy").and_then(|s| s.as_str()) {
                if let Ok(pol) = NpuRoutingPolicy::parse(pol_str) {
                    cfg.npu_policy = pol.as_str().to_string();
                    if let Ok(mut sg) = scheduler.lock() {
                        sg.cfg.policy = pol;
                    }
                }
            }
            if let Some(mtp) = payload.get("mtp_draft_depth").and_then(|n| n.as_u64()) {
                let clamped = (mtp as usize).clamp(0, 8);
                cfg.mtp_draft_depth = clamped;
                if let Ok(mut eg) = engine.lock() {
                    eg.mtp_draft_depth = clamped;
                    ctrl.publish_telemetry(&eg);
                }
            }
            if let Some(fnm_raw) = payload.get("fast_npu_model").and_then(|s| s.as_str()) {
                let fnm = fnm_raw.trim();
                let next_fast = if fnm.is_empty() || fnm.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(fnm.to_string())
                };
                cfg.fast_npu_model = next_fast.clone();
                if let Ok(mut sg) = scheduler.lock() {
                    sg.cfg.fast_npu_model = next_fast;
                }
            }

            if let Some(ple_raw) = payload.get("ple_sidecar_path").and_then(|s| s.as_str()) {
                let ple_trim = ple_raw.trim();
                if is_unc_or_forbidden_admin_path(ple_trim) {
                    return write_admin_json(stream, 400, r#"{"ok":false,"error":"UNC path not allowed"}"#);
                }
                cfg.ple_sidecar_path = if ple_trim.is_empty() {
                    None
                } else {
                    Some(ple_trim.to_string())
                };
            }
            if let Some(mm_raw) = payload.get("mmproj_path").and_then(|s| s.as_str()) {
                let mm_trim = mm_raw.trim();
                if is_unc_or_forbidden_admin_path(mm_trim) {
                    return write_admin_json(stream, 400, r#"{"ok":false,"error":"UNC path not allowed"}"#);
                }
                cfg.mmproj_path = if mm_trim.is_empty() {
                    None
                } else {
                    Some(mm_trim.to_string())
                };
                if let Ok(mut eg) = engine.lock() {
                    eg.set_mmproj_path(cfg.mmproj_path.as_ref().map(PathBuf::from));
                }
            }
            let mut mount_msg: Option<String> = None;
            if let Some(md_raw) = payload.get("primary_model_dir").and_then(|s| s.as_str()) {
                let md = md_raw.trim();
                if is_unc_or_forbidden_admin_path(md) {
                    return write_admin_json(stream, 400, r#"{"ok":false,"error":"UNC model directory path not allowed"}"#);
                }
                if md.is_empty() {
                    cfg.primary_model_dir = None;
                } else {
                    let prev_primary_model_dir = cfg.primary_model_dir.clone();
                    let path = PathBuf::from(md);
                    if let Some(q4nx_pkg) = qwen4_hal_npu::inspect_local_q4nx_dir(&path) {
                        let target_tag = if q4nx_pkg.family == "qwen3.5" {
                            let low = q4nx_pkg.served_model_id.to_ascii_lowercase();
                            if low.contains("0.8b") {
                                "qwen3.5:0.8b"
                            } else if low.contains("9b") {
                                "qwen3.5:9b"
                            } else {
                                cfg.npu_model.as_str()
                            }
                        } else {
                            cfg.npu_model.as_str()
                        }
                        .to_string();
                        cfg.npu_model = target_tag.clone();
                        if !cfg
                            .loaded_models
                            .iter()
                            .any(|x| x.eq_ignore_ascii_case(&target_tag))
                        {
                            cfg.loaded_models.push(target_tag.clone());
                        }
                        let main_res = ctrl
                            .refresh_or_read_telemetry(engine)
                            .estimated_resident_gib;
                        let mut pending_npu_wait: Option<(qwen4_hal_npu::FlmNpuClient, String)> = None;
                        if let Ok(mut sg) = scheduler.lock() {
                            sg.cfg.default_npu_model = target_tag.clone();
                            if let Some(sup) = sg.sidecar.as_mut() {
                                match sup.switch_model_async(
                                    &target_tag,
                                    Some(path.clone()),
                                    main_res,
                                ) {
                                    Ok((v, client)) => {
                                        pending_npu_wait = Some((client, v.reason));
                                    }
                                    Err(e) => {
                                        mount_msg = Some(format!(
                                            "识别到本地 Q4NX 模型目录，但拉起 FLM 失败: {e}"
                                        ));
                                    }
                                }
                            }
                        }
                        if let Some((client, v_reason)) = pending_npu_wait {
                            ctrl.last_npu_activity_unix_sec
                                .store(now_unix_secs(), Ordering::Relaxed);
                            ctrl.npu_auto_reclaimed.store(false, Ordering::Relaxed);
                            if client.wait_until_ready(std::time::Duration::from_secs(25)) {
                                mount_msg = Some(format!(
                                    "成功单独热挂载本地 XDNA 2 NPU Q4NX 模型 {} ({}) -> {}",
                                    path.display(),
                                    q4nx_pkg.served_model_id,
                                    v_reason
                                ));
                            } else {
                                mount_msg = Some(format!(
                                    "已启动本地 XDNA 2 NPU Q4NX 模型 {} ({})，权重正在后台加载中，请稍候数秒查看 /health",
                                    path.display(),
                                    q4nx_pkg.served_model_id
                                ));
                            }
                        }
                        append_daemon_log(
                            "INFO",
                            "hyperengine::npu",
                            mount_msg.as_deref().unwrap_or(""),
                        );
                    } else {
                        let skip_v = cfg.skip_vision;
                        let ple_opt = cfg
                            .ple_sidecar_path
                            .as_deref()
                            .filter(|s| !s.is_empty())
                            .map(Path::new);
                        if let Ok(mut eg) = engine.lock() {
                            match eg.reload_model_dir_with_ple(&path, ple_opt, skip_v) {
                                Ok(n) => {
                                    cfg.primary_model_dir = Some(md.to_string());
                                    eg.start_background_moe_prefetch();
                                    ctrl.publish_telemetry(&eg);
                                    let model_id = if eg.gguf.is_some() {
                                        PRIMARY_GGUF_MODEL_ID
                                    } else {
                                        PRIMARY_BNB4_MODEL_ID
                                    };
                                    if !cfg
                                        .loaded_models
                                        .iter()
                                        .any(|x| x.eq_ignore_ascii_case(model_id))
                                    {
                                        cfg.loaded_models.push(model_id.to_string());
                                    }
                                    mount_msg = Some(format!(
                                        "成功热挂载 35B 权重 ({}, {n} 个张量, engram={})",
                                        eg.weight_backend_label(),
                                        eg.engram_format_label()
                                    ));
                                    append_daemon_log(
                                        "INFO",
                                        "hyperengine::weights",
                                        mount_msg.as_deref().unwrap_or(""),
                                    );
                                }
                                Err(e) => {
                                    cfg.primary_model_dir = prev_primary_model_dir;
                                    let err_msg = format!("权重目录热挂载失败: {e}");
                                    append_daemon_log("ERROR", "hyperengine::weights", &err_msg);
                                    let err_json = json!({"ok": false, "error": err_msg}).to_string();
                                    return write_admin_json(stream, 400, &err_json);
                                }
                            }
                        }
                    }
                }
            }
            // 若用户请求切换到新的端口（含 0 动态分配），先拉起新监听进程确认成功后才落盘配置
            if cfg.port != ctrl.bound_port || cfg.host != ctrl.host {
                match spawn_detached_daemon(&cfg.host, cfg.port, cfg.idle_timeout_minutes) {
                    Ok(new_rec) => {
                        let _ = save_config(&cfg);
                        let ui_host = if new_rec.host == "0.0.0.0" {
                            "127.0.0.1"
                        } else {
                            new_rec.host.as_str()
                        };
                        let new_url = format!("http://{ui_host}:{}/ui", new_rec.bound_port);
                        append_daemon_log(
                            "INFO",
                            "hyperengine::server",
                            &format!(
                                "API 端口热切换完成 -> http://{ui_host}:{}/v1 (PID={})",
                                new_rec.bound_port, new_rec.pid
                            ),
                        );
                        let resp = json!({
                            "ok": true,
                            "restarted": true,
                            "bound_port": new_rec.bound_port,
                            "new_url": new_url,
                            "mount_note": mount_msg,
                        });
                        let res = write_admin_json(stream, 200, &resp.to_string());
                        ctrl.shutdown_requested.store(true, Ordering::Relaxed);
                        return res;
                    }
                    Err(e) => {
                        let err = json!({"ok": false, "error": e}).to_string();
                        return write_admin_json(stream, 500, &err);
                    }
                }
            }
            let _ = save_config(&cfg);

            append_daemon_log(
                "INFO",
                "hyperengine::config",
                &format!(
                    "在线热更新运行参数: policy={}, mtp={}, idle={}m",
                    cfg.npu_policy, cfg.mtp_draft_depth, cfg.idle_timeout_minutes
                ),
            );
            let resp = json!({
                "ok": true,
                "restarted": false,
                "bound_port": ctrl.bound_port,
                "mount_note": mount_msg,
            });
            write_admin_json(stream, 200, &resp.to_string())
        }
        _ => write_admin_json(stream, 400, r#"{"ok":false,"error":"unknown service action"}"#),
    }
}

fn handle_admin_post_cache(stream: &mut TcpStream, body_bytes: &[u8]) -> std::io::Result<()> {
    let payload: Value =
        qwen4_json::parse_slice(body_bytes).unwrap_or_else(|_| json!({}));
    let action = payload
        .get("action")
        .and_then(|s| s.as_str())
        .unwrap_or("");
    let mut cfg = load_config();

    match action {
        "cd" => {
            if let Some(p) = payload.get("path").and_then(|s| s.as_str()) {
                let pt = p.trim();
                if pt.is_empty() || is_unc_or_forbidden_admin_path(pt) {
                    return write_admin_json(stream, 400, r#"{"ok":false,"error":"invalid or UNC cache path"}"#);
                }
                if let Err(e) = std::fs::create_dir_all(pt) {
                    let msg = json!({"ok": false, "error": format!("创建缓存目录失败: {e}")}).to_string();
                    return write_admin_json(stream, 400, &msg);
                }
                cfg.cache_location = pt.to_string();
                let _ = save_config(&cfg);
                append_daemon_log(
                    "INFO",
                    "hyperengine::cache",
                    &format!("缓存目录已更新为: {pt}"),
                );
                return write_admin_json(stream, 200, r#"{"ok":true}"#);
            }
            write_admin_json(stream, 400, r#"{"ok":false,"error":"missing path"}"#)
        }
        "clear" => {
            cfg.loaded_models.clear();
            cfg.cached_models.clear();
            let _ = save_config(&cfg);
            append_daemon_log("WARN", "hyperengine::cache", "已清空缓存目录注册表");
            write_admin_json(stream, 200, r#"{"ok":true}"#)
        }
        _ => write_admin_json(stream, 400, r#"{"ok":false,"error":"unknown cache action"}"#),
    }
}

/// 供内嵌 Web 控制台左栏 CLI 终端直接执行实机硬件诊断、压测与状态查询
fn handle_admin_post_cli(
    stream: &mut TcpStream,
    body_bytes: &[u8],
    engine: &Arc<Mutex<Qwen4BareMetalEngine>>,
    scheduler: &Arc<Mutex<TriSiliconScheduler>>,
    ctrl: &DaemonControlShared,
) -> std::io::Result<()> {
    let payload: Value = qwen4_json::parse_slice(body_bytes).unwrap_or_else(|_| json!({}));
    let raw_cmd = payload
        .get("cmd")
        .and_then(|s| s.as_str())
        .unwrap_or("")
        .trim();
    let mut tokens: Vec<&str> = raw_cmd.split_whitespace().collect();
    if let Some(&first) = tokens.first() {
        if first.eq_ignore_ascii_case("triforge")
            || first.eq_ignore_ascii_case("triforge.exe")
            || first.eq_ignore_ascii_case("foundry")
        {
            tokens.remove(0);
        }
    }
    let cfg = load_config();
    let mem = query_memory_telemetry().ok();
    let usable_gib = mem.map(|m| m.total_usable_gib()).unwrap_or(27.80);
    let avail_gib = mem.map(|m| m.available_gib()).unwrap_or(18.00);
    let pwr = query_power_supply_telemetry();

    let head = tokens.first().copied().unwrap_or("status");
    let sub = tokens.get(1).copied().unwrap_or("");

    let out_txt = match (head, sub) {
        ("bench-10x", _) => {
            let mut eg = engine.lock().unwrap();
            let rep = eg.run_10x_comparison_benchmark(16);
            format!(
                "[TriForge HyperEngine v2.2.1 实机硅片压测 — PID {}]
{}",
                ctrl.pid,
                qwen4_json::to_string_pretty(&rep)
            )
        }
        ("server", "status") | ("service", "status") => {
            let (flm_live, flm_port, policy) = {
                let sg = scheduler.lock().unwrap();
                let live = sg
                    .sidecar
                    .as_ref()
                    .map(|s| s.client.is_server_alive())
                    .unwrap_or(false);
                let fp = sg
                    .sidecar
                    .as_ref()
                    .map(|s| s.cfg.port)
                    .unwrap_or(cfg.flm_port);
                (live, fp, sg.cfg.policy.as_str().to_string())
            };
            let st_mounted = ctrl.refresh_or_read_telemetry(engine).bound_mounted;
            format!(
                "State        : RUNNING (Native Win32 Daemon)
PID          : {}
Uptime       : {}s
OpenAI URL   : http://{}:{}/v1
Console UI   : http://{}:{}/ui
35B Weights  : {}
FLM NPU URL  : http://127.0.0.1:{}/v1 (live={}, policy={})
Idle Timeout : {} minutes",
                ctrl.pid,
                now_unix_secs().saturating_sub(ctrl.started_unix_sec),
                ctrl.host,
                ctrl.bound_port,
                ctrl.host,
                ctrl.bound_port,
                if st_mounted { "MOUNTED (Zero-Copy Safetensors Active)" } else { "UNMOUNTED (Dry-Run / Waiting for --model-dir)" },
                flm_port,
                flm_live,
                policy,
                ctrl.idle_timeout_minutes.load(Ordering::Relaxed)
            )
        }
        ("model", "list") => {
            let (flm_live, flm_starting) = {
                let mut sg = scheduler.lock().unwrap();
                let live = sg
                    .sidecar
                    .as_ref()
                    .map(|s| s.client.is_server_alive())
                    .unwrap_or(false);
                let starting = !live
                    && sg
                        .sidecar
                        .as_mut()
                        .map(|s| s.is_child_running())
                        .unwrap_or(false);
                (live, starting)
            };
            let cached = effective_cached_set(&cfg);
            let mut lines = vec![format!(
                "{:<18} {:<6} {:<10} {:>8} {:>9} {:<8} {}",
                "ALIAS", "DEV", "TASK", "DISK", "WORKSET", "STATE", "ID"
            )];
            for m in BUILTIN_CATALOG {
                let in_cfg = cfg
                    .loaded_models
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(m.id) || x.eq_ignore_ascii_case(m.alias));
                let is_loaded = if m.device == "npu" {
                    flm_live && (in_cfg || cfg.npu_model.eq_ignore_ascii_case(m.id))
                } else {
                    in_cfg
                };
                let is_cached = cached
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(m.id) || x.eq_ignore_ascii_case(m.alias));
                let st = if is_loaded {
                    "LOADED"
                } else if m.device == "npu" && flm_starting && cfg.npu_model.eq_ignore_ascii_case(m.id) {
                    "LOADING"
                } else if is_cached {
                    "CACHED"
                } else {
                    "REMOTE"
                };
                lines.push(format!(
                    "{:<18} {:<6} {:<10} {:>5.2} GB {:>5.2} GiB {:<8} {}",
                    m.alias, m.device, m.task, m.disk_gib, m.active_ram_gib, st, m.id
                ));
            }
            lines.join("
")
        }
        ("model", "load") => {
            let model_dir_flag = tokens
                .windows(2)
                .find(|w| w[0] == "--model-dir")
                .map(|w| w[1]);
            let positional_target = {
                let mut found: Option<&str> = None;
                let mut skip_next = false;
                for &tok in tokens.iter().skip(2) {
                    if skip_next {
                        skip_next = false;
                        continue;
                    }
                    if tok == "--model-dir" {
                        skip_next = true;
                        continue;
                    }
                    if tok.starts_with('-') {
                        continue;
                    }
                    found = Some(tok);
                    break;
                }
                found
            };
            let target = positional_target
                .or(model_dir_flag)
                .unwrap_or("lfm3-1.7b-npu");
            match execute_model_load(target, model_dir_flag, engine, scheduler, ctrl) {
                Ok(v) => format!(
                    "[OK] 已加载 `{}` | flm_sidecar_live={} | {}",
                    v.get_string("served_model_id", target),
                    v.get_bool("flm_sidecar_live", false),
                    v.get_string("note", "就绪")
                ),
                Err((_, e)) => format!("[ERROR] 加载失败: {e}"),
            }
        }
        ("model", "unload") => {
            let unload_all = tokens.iter().any(|&t| t == "--all");
            let positional = tokens
                .iter()
                .skip(2)
                .copied()
                .find(|t| !t.starts_with('-'));
            let v = if unload_all || positional.is_none() {
                execute_model_unload("unload_all", "", engine, scheduler, ctrl)
            } else {
                execute_model_unload("unload", positional.unwrap_or(""), engine, scheduler, ctrl)
            };
            format!("[OK] {}", v.get_string("note", "已卸载"))
        }
        ("npu", "load") | ("npu", "start") => {
            let model_dir_flag = tokens
                .windows(2)
                .find(|w| w[0] == "--model-dir")
                .map(|w| w[1]);
            let positional_target = {
                let mut found: Option<&str> = None;
                let mut skip_next = false;
                for &tok in tokens.iter().skip(2) {
                    if skip_next {
                        skip_next = false;
                        continue;
                    }
                    if tok == "--model-dir" || tok == "--pmode" {
                        skip_next = true;
                        continue;
                    }
                    if tok.starts_with('-') {
                        continue;
                    }
                    found = Some(tok);
                    break;
                }
                found
            };
            let fallback_npu = if cfg.npu_model.trim().is_empty() {
                "lfm3:1.7b"
            } else {
                cfg.npu_model.as_str()
            };
            let target = positional_target.or(model_dir_flag).unwrap_or(fallback_npu);
            match execute_model_load(target, model_dir_flag, engine, scheduler, ctrl) {
                Ok(v) => format!(
                    "[OK] XDNA 2 NPU 已加载 `{}` | flm_sidecar_live={} | {}",
                    v.get_string("served_model_id", target),
                    v.get_bool("flm_sidecar_live", false),
                    v.get_string("note", "就绪")
                ),
                Err((_, e)) => format!("[ERROR] XDNA 2 NPU 加载失败: {e}"),
            }
        }
        ("npu", "stop") | ("npu", "unload") => {
            let v = execute_model_unload("unload_npu", "", engine, scheduler, ctrl);
            format!("[OK] {}", v.get_string("note", "已停止 XDNA 2 NPU 旁路"))
        }
        ("npu", "status") | ("npu", "") => {
            let (flm_live, flm_starting, flm_port, flm_bin, active_id, local_dir_opt) = {
                let mut sg = scheduler.lock().unwrap();
                let live = sg
                    .sidecar
                    .as_ref()
                    .map(|s| s.client.is_server_alive())
                    .unwrap_or(false);
                let starting = !live
                    && sg
                        .sidecar
                        .as_mut()
                        .map(|s| s.is_child_running())
                        .unwrap_or(false);
                let fp = sg
                    .sidecar
                    .as_ref()
                    .map(|s| s.cfg.port)
                    .unwrap_or(cfg.flm_port);
                let bin = sg
                    .sidecar
                    .as_ref()
                    .map(|s| s.has_flm_binary())
                    .unwrap_or(false);
                let aid = sg
                    .sidecar
                    .as_ref()
                    .map(|s| s.effective_served_model_id())
                    .unwrap_or_else(|| cfg.npu_model.clone());
                let ldir = sg
                    .sidecar
                    .as_ref()
                    .and_then(|s| s.cfg.local_model_dir.clone())
                    .or_else(|| resolve_local_npu_model_dir(&cfg, &cfg.npu_model));
                (live, starting, fp, bin, aid, ldir)
            };
            format!(
                "[XDNA 2 NPU 旁路状态]\nFLM Binary    : {}\nFLM HTTP      : 127.0.0.1:{} (live={}, starting={})\nActive Model  : {}\nPower Mode    : {}\nLocal Q4NX    : {}",
                flm_bin,
                flm_port,
                flm_live,
                flm_starting,
                active_id,
                cfg.npu_pmode,
                local_dir_opt
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "未检出本地 Q4NX 目录".into())
            )
        }
        ("status", _) | ("doctor", _) => {
            let (isa_str, rocm_str, st_mounted) = {
                let eg = engine.lock().unwrap();
                let isa = format!(
                    "AVX512F={} VBMI={} VNNI={} BF16={}",
                    eg.isa.avx512f, eg.isa.avx512vbmi, eg.isa.avx512vnni, eg.isa.avx512bf16
                );
                let rocm = eg
                    .rocm
                    .as_ref()
                    .map(|r| format!("{} ({}, {} CUs)", r.identity.name, r.identity.gcn_arch_name, r.identity.compute_units))
                    .unwrap_or_else(|| "Lazy standby (Zen 5 AVX-512 active; run `triforge verify-silicon` for gfx1150)".into());
                (isa, rocm, eg.bound.is_some())
            };
            let (main_g, npu_g) = compute_loaded_memory(&cfg.loaded_models);
            format!(
                "[TriForge v2.2.1 Live Silicon Telemetry · PID {}]
Win32 Memory : {:.2} GiB Usable | {:.2} GiB Available | Battery={} ({}%)
Active Budget: Main={:.2} GiB (Safetensors Mounted={}) + NPU={:.2} GiB / {:.2} GiB Cap
Zen 5 CPUID  : {}
Radeon iGPU  : {}
Cache Dir    : {}",
                ctrl.pid,
                usable_gib,
                avail_gib,
                pwr.on_battery,
                pwr.battery_percent,
                main_g,
                st_mounted,
                npu_g,
                usable_gib * 0.50,
                isa_str,
                rocm_str,
                cfg.cache_location
            )
        }
        ("cache", "location") => cfg.cache_location,
        ("config", _) => qwen4_json::to_string_pretty(&cfg),
        _ => format!(
            "未识别的控制台命令: `{raw_cmd}`\n可用命令:\n  triforge status | doctor\n  triforge server status\n  triforge model list | load <alias|dir> | unload [<alias>|--all]\n  triforge npu status | load [alias|dir] | stop\n  triforge bench-10x | cache location | config"
        ),
    };

    let resp = json!({"ok": true, "output": out_txt});
    write_admin_json(stream, 200, &resp.to_string())
}

fn handle_eval_logprobs(
    stream: &mut TcpStream,
    body_bytes: &[u8],
    engine: Arc<Mutex<Qwen4BareMetalEngine>>,
) -> std::io::Result<()> {
    let raw_json_val: Value = match qwen4_json::parse_slice(body_bytes) {
        Ok(v) => v,
        Err(e) => {
            let msg = json!({"error": format!("invalid json: {e}")}).to_string();
            return write_json(stream, 400, &msg);
        }
    };

    let top_k = raw_json_val.get_usize("top_k", 64).clamp(1, 256);
    let chunk_size = raw_json_val.get_usize("chunk_size", 64).clamp(1, 64);
    let max_tokens = raw_json_val.get_usize("max_tokens", 0);
    let eval_offset = raw_json_val.get_usize("eval_offset", 0);
    let return_positions = raw_json_val
        .get("return_positions")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let parsed_token_ids: Option<Vec<u32>> = match raw_json_val.get("token_ids") {
        Some(Value::Array(arr)) => {
            let mut ids = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(n) = item.as_u64() else {
                    return write_json(
                        stream,
                        400,
                        r#"{"error":"token_ids entries must be non-negative integers"}"#,
                    );
                };
                if n > u32::MAX as u64 {
                    return write_json(stream, 400, r#"{"error":"token_id exceeds u32::MAX"}"#);
                }
                ids.push(n as u32);
            }
            Some(ids)
        }
        Some(Value::Null) | None => None,
        _ => {
            return write_json(
                stream,
                400,
                r#"{"error":"token_ids must be an array of integers"}"#,
            );
        }
    };

    let text_opt = raw_json_val.get("text").and_then(|v| v.as_str());
    let has_probe_ids = matches!(raw_json_val.get("probe_ids"), Some(Value::Array(_)));
    let probe_ids: Option<Vec<Vec<u32>>> = match raw_json_val.get("probe_ids") {
        Some(Value::Array(outer)) => {
            let mut out = Vec::with_capacity(outer.len());
            for row in outer {
                let Some(arr) = row.as_array() else {
                    return write_json(
                        stream,
                        400,
                        r#"{"error":"probe_ids must be an array of integer arrays"}"#,
                    );
                };
                let mut rids = Vec::with_capacity(arr.len());
                for item in arr {
                    let Some(n) = item.as_u64() else {
                        return write_json(
                            stream,
                            400,
                            r#"{"error":"probe_ids entries must be non-negative integers"}"#,
                        );
                    };
                    if n > u32::MAX as u64 {
                        return write_json(stream, 400, r#"{"error":"probe_id exceeds u32::MAX"}"#);
                    }
                    rids.push(n as u32);
                }
                out.push(rids);
            }
            Some(out)
        }
        Some(Value::Null) | None => None,
        _ => {
            return write_json(
                stream,
                400,
                r#"{"error":"probe_ids must be an array of integer arrays"}"#,
            );
        }
    };

    let mut guard = engine.lock().unwrap();
    if guard.bound.is_none() {
        return write_json(stream, 503, r#"{"error":"primary model weights are not loaded"}"#);
    }

    let mut token_ids = if let Some(ids) = parsed_token_ids {
        ids
    } else if let Some(text) = text_opt {
        let bpe_opt = guard.cached_bpe.clone().or_else(|| {
            if let Some(g) = guard.gguf.as_ref() {
                if let Ok(bpe) = qwen4_core::SimpleTiktokenBpe::load_from_gguf(g) {
                    return Some(Arc::new(bpe));
                }
            }
            guard
                .safetensors
                .as_ref()
                .and_then(|st| st.shard_paths().first())
                .and_then(|p| p.parent())
                .and_then(|d| qwen4_core::SimpleTiktokenBpe::load_from_model_dir(d).ok())
                .map(Arc::new)
        });
        let Some(bpe) = bpe_opt else {
            return write_json(stream, 503, r#"{"error":"BPE tokenizer unavailable for text input"}"#);
        };
        bpe.encode_with_special(text, false)
    } else {
        return write_json(stream, 400, r#"{"error":"provide either token_ids or text"}"#);
    };

    if max_tokens >= 2 && token_ids.len() > max_tokens {
        token_ids.truncate(max_tokens);
    }
    if token_ids.len() < 2 {
        return write_json(stream, 400, r#"{"error":"need at least 2 tokens to evaluate logprobs"}"#);
    }
    let total_positions = token_ids.len() - 1;
    if eval_offset >= total_positions {
        let msg = json!({
            "error": format!(
                "eval_offset ({eval_offset}) must be < total_tokens - 1 ({total_positions})"
            )
        })
        .to_string();
        return write_json(stream, 400, &msg);
    }
    let eval_expected = total_positions - eval_offset;
    if let Some(ref probes) = probe_ids {
        if probes.len() != eval_expected {
            let msg = json!({
                "error": format!(
                    "probe_ids length mismatch: expected {eval_expected}, got {}",
                    probes.len()
                )
            })
            .to_string();
            return write_json(stream, 400, &msg);
        }
    }

    let report = match guard.evaluate_logprobs_bound(
        &token_ids,
        top_k,
        chunk_size,
        eval_offset,
        probe_ids.as_deref(),
    ) {
        Ok(r) => r,
        Err(e) => {
            let msg = json!({"error": e}).to_string();
            return write_json(stream, 500, &msg);
        }
    };

    let precision_profile = guard.precision.profile_label();
    let qsa_kv_precision = guard.precision.qsa_kv_precision.as_str();
    let gdn_state_precision = guard.precision.gdn_state_precision.as_str();
    let sensitive_bf16 = guard.precision.sensitive_bf16;
    let weight_backend = guard.weight_backend_label();
    let silicon_route = guard.active_silicon_route_label();

    let eval_tok_per_sec = if report.eval_ms > 0.0 {
        (report.eval_tokens as f64) / (report.eval_ms / 1000.0)
    } else {
        0.0
    };

    let mut root = qwen4_json::Map::new();
    root.insert("object".into(), Value::String("eval.logprobs".into()));
    root.insert(
        "precision_profile".into(),
        Value::String(precision_profile.into()),
    );
    root.insert(
        "qsa_kv_precision".into(),
        Value::String(qsa_kv_precision.into()),
    );
    root.insert(
        "gdn_state_precision".into(),
        Value::String(gdn_state_precision.into()),
    );
    root.insert("sensitive_bf16".into(), Value::Bool(sensitive_bf16));
    root.insert(
        "weight_backend".into(),
        Value::String(weight_backend.into()),
    );
    root.insert("silicon_route".into(), Value::String(silicon_route.into()));
    root.insert("vocab_size".into(), Value::UInt(report.vocab_size as u64));
    root.insert(
        "total_tokens".into(),
        Value::UInt(report.total_tokens as u64),
    );
    root.insert("eval_offset".into(), Value::UInt(report.eval_offset as u64));
    root.insert("eval_tokens".into(), Value::UInt(report.eval_tokens as u64));
    root.insert("mean_nll".into(), Value::Float(report.mean_nll));
    root.insert("ppl".into(), Value::Float(report.ppl));
    root.insert("mean_entropy".into(), Value::Float(report.mean_entropy));
    root.insert("prefix_ms".into(), Value::Float(report.prefix_ms));
    root.insert("eval_ms".into(), Value::Float(report.eval_ms));
    root.insert("eval_tok_per_sec".into(), Value::Float(eval_tok_per_sec));
    root.insert(
        "rocm_kernel_dispatches".into(),
        Value::UInt(report.rocm_kernel_dispatches),
    );
    root.insert(
        "token_ids".into(),
        Value::Array(token_ids.iter().map(|&id| Value::UInt(id as u64)).collect()),
    );

    if return_positions {
        let pos_vals: Vec<Value> = report
            .positions
            .into_iter()
            .map(|p| {
                let mut m = qwen4_json::Map::new();
                m.insert("pos".into(), Value::UInt(p.pos as u64));
                m.insert("target_id".into(), Value::UInt(p.target_id as u64));
                m.insert("target_logp".into(), Value::Float(p.target_logp));
                m.insert("entropy".into(), Value::Float(p.entropy));
                m.insert(
                    "top_ids".into(),
                    Value::Array(p.top_ids.into_iter().map(|id| Value::UInt(id as u64)).collect()),
                );
                m.insert(
                    "top_logps".into(),
                    Value::Array(p.top_logps.into_iter().map(Value::Float).collect()),
                );
                m.insert("tail_prob".into(), Value::Float(p.tail_prob));
                if has_probe_ids {
                    m.insert(
                        "probe_logps".into(),
                        Value::Array(p.probe_logps.into_iter().map(Value::Float).collect()),
                    );
                    m.insert("probe_tail_prob".into(), Value::Float(p.probe_tail_prob));
                }
                Value::Object(m)
            })
            .collect();
        root.insert("positions".into(), Value::Array(pos_vals));
    }

    write_json(stream, 200, &Value::Object(root).to_string())
}

fn handle_chat_completion(
    stream: &mut TcpStream,
    engine: Arc<Mutex<Qwen4BareMetalEngine>>,
    scheduler: Arc<Mutex<TriSiliconScheduler>>,
    ctrl: &DaemonControlShared,
    raw_json_val: Value,
    req: OpenAiChatRequest,
    header_silicon_target: Option<&str>,
    default_effort: ReasoningEffort,
) -> std::io::Result<()> {
    let mut has_images = false;
    let mut turns: Vec<ChatTurn> = req
        .messages
        .iter()
        .map(|m| {
            let text = match &m.content {
                Value::String(s) => s.clone(),
                Value::Array(arr) => {
                    for p in arr {
                        if p.get("type").and_then(|t| t.as_str()) == Some("image_url") {
                            has_images = true;
                        }
                    }
                    arr.iter()
                        .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                        .collect::<Vec<_>>()
                        .join("\n")
                }
                other => other.to_string(),
            };
            ChatTurn {
                role: m.role.clone(),
                content: text,
                reasoning_content: m.reasoning_content.clone(),
            }
        })
        .collect();

    let combined_user_text = turns
        .iter()
        .rev()
        .find(|t| t.role == "user")
        .map(|t| t.content.as_str())
        .unwrap_or("");

    let explicit_think_false = req.chat_template_kwargs.enable_thinking == Some(false)
        || raw_json_val.get("think").and_then(|v| v.as_bool()) == Some(false);
    let explicit_think_true = req.chat_template_kwargs.enable_thinking == Some(true)
        || raw_json_val.get("think").and_then(|v| v.as_bool()) == Some(true);
    let explicit_effort_str = req
        .reasoning_effort
        .as_deref()
        .or(req.chat_template_kwargs.reasoning_effort.as_deref());
    let effort = resolve_request_effort(
        default_effort,
        explicit_think_true,
        explicit_think_false,
        explicit_effort_str,
        combined_user_text,
        has_images,
    );
    let preserve_thinking = req.chat_template_kwargs.preserve_thinking.unwrap_or(true);

    let explicit_target = header_silicon_target.or(req.silicon_target.as_deref());
    let mut pre_snap = ctrl.refresh_or_read_telemetry(&engine);
    let primary_mounted = if has_images && pre_snap.bound_mounted && !pre_snap.vision_mounted {
        engine
            .lock()
            .map(|mut g| {
                let mounted = g.bound.is_some();
                if mounted && !g.is_vision_mounted() {
                    if let Ok(rep) = g.ensure_vision_encoder_mounted() {
                        if rep.mounted {
                            append_daemon_log(
                                "INFO",
                                "hyperengine::vision",
                                &format!(
                                    "检测到图像请求，已按需流式挂载 {} 层 ViT 编码器 ({} 个张量, {:.1} MiB)",
                                    rep.layers_detected,
                                    rep.tensors_prefetched,
                                    (rep.mapped_bytes as f64) / (1024.0 * 1024.0)
                                ),
                            );
                        }
                    }
                }
                ctrl.publish_telemetry(&g);
                pre_snap = EngineTelemetrySnapshot::from_engine(&g);
                mounted
            })
            .unwrap_or(false)
    } else {
        pre_snap.bound_mounted
    };
    let (mut decision, flm_client_opt, served_npu_model_id) = {
        let s_guard = scheduler.lock().unwrap();
        let dec = s_guard.decide_route(
            req.model.as_deref(),
            explicit_target,
            combined_user_text,
            effort,
            has_images,
        );
        let cli = s_guard.sidecar.as_ref().map(|s| s.client.clone());
        let served_id = s_guard
            .sidecar
            .as_ref()
            .map(|s| s.effective_served_model_id())
            .unwrap_or_else(|| s_guard.cfg.default_npu_model.clone());
        (dec, cli, served_id)
    };

    // 当 35B 主引擎未挂载且用户未显式强制 main 时，自动将所有请求路由至已单独加载的 XDNA 2 NPU 模型
    if !primary_mounted
        && explicit_target != Some("main")
        && flm_client_opt.is_some()
        && !matches!(decision.target, SiliconTarget::Xdna2NpuSidecar { .. })
    {
        decision.target = SiliconTarget::Xdna2NpuSidecar {
            flm_model_tag: served_npu_model_id.clone(),
        };
        decision.rationale = format!(
            "35B 主引擎未挂载，自动单模路由至 XDNA 2 NPU ({})",
            served_npu_model_id
        );
    }

    append_daemon_log(
        "INFO",
        "hyperengine::router",
        &format!(
            "chat score={} target={:?} ({})",
            decision.complexity_score, decision.target, decision.rationale
        ),
    );

    // 分支 A: 100% 旁路卸载至 AMD XDNA 2 NPU (FastFlowLM Q4NX 引擎)
    let mut npu_unavailable_reason: Option<String> = None;
    if let SiliconTarget::Xdna2NpuSidecar { ref flm_model_tag } = decision.target {
        ctrl.last_npu_activity_unix_sec
            .store(now_unix_secs(), Ordering::Relaxed);
        let mut effective_model_for_flm = served_npu_model_id.clone();
        let (mut flm_alive, flm_bin_ok) = {
            let sg = scheduler.lock().unwrap();
            if let Some(sup) = sg.sidecar.as_ref() {
                effective_model_for_flm = sup.effective_served_model_id();
                (sup.client.is_server_alive(), sup.has_flm_binary())
            } else {
                (false, false)
            }
        };
        if !flm_alive && flm_bin_ok && ctrl.npu_auto_reclaimed.swap(false, Ordering::Relaxed) {
            let main_res = if primary_mounted {
                pre_snap.estimated_resident_gib
            } else {
                0.0
            };
            if let Ok(mut sg) = scheduler.lock() {
                if let Some(sup) = sg.sidecar.as_mut() {
                    if sup.ensure_running(main_res).is_ok() {
                        flm_alive = sup.client.is_server_alive();
                        effective_model_for_flm = sup.effective_served_model_id();
                    }
                }
            }
        }
        if !flm_alive {
            npu_unavailable_reason = Some(if !flm_bin_ok {
                format!(
                    "本机尚未安装 FastFlowLM (未检出 flm.exe)，无法在 XDNA 2 NPU 上加载 `{flm_model_tag}`；请安装 flm-setup.msi 后在 Web 控制台或 CLI 加载。"
                )
            } else {
                format!(
                    "XDNA 2 NPU 模型 `{flm_model_tag}` 尚未加载（FastFlowLM 处于待命状态）。请在 Web 控制台顶部点击『加载 NPU』，或执行 CLI：`triforge model load lfm3-1.7b-npu` / `triforge npu load`。"
                )
            });
        }

        // 路径 A 提效：当显式关闭思考，或轻量简单查询（complexity_score < 35）未显式指定思考模式时，
        // 透传 `think: false` 与 `chat_template_kwargs.enable_thinking: false` 避免简单问答浪费 70%+ 思考 Token；
        // 反之显式启用思考（或高复杂度未禁用思考）时，同步开启 `think: true`，确保 FLM v1.0.16 按需输出推理链。
        let mut npu_req_val = raw_json_val.clone();
        let explicit_think_false =
            npu_req_val.get("think").and_then(|v| v.as_bool()) == Some(false);
        let explicit_think = req.chat_template_kwargs.enable_thinking.is_some()
            || req.reasoning_effort.is_some()
            || req.chat_template_kwargs.reasoning_effort.is_some()
            || npu_req_val.get("think").is_some();
        let disable_npu_thinking = should_disable_npu_thinking(
            effort,
            explicit_think,
            explicit_think_false,
            combined_user_text,
            has_images,
        );
        if npu_req_val
            .get("reasoning_effort")
            .and_then(|v| v.as_str())
            .map(|s| s.eq_ignore_ascii_case("off"))
            .unwrap_or(false)
        {
            npu_req_val["reasoning_effort"] = Value::String("none".to_string());
        }
        if disable_npu_thinking {
            npu_req_val["reasoning_effort"] = Value::String("none".to_string());
            npu_req_val["think"] = Value::Bool(false);
            npu_req_val["chat_template_kwargs"] = json!({"enable_thinking": false});
        } else {
            npu_req_val["think"] = Value::Bool(true);
            npu_req_val["chat_template_kwargs"] = json!({"enable_thinking": true});
        }

        if let Some(ref flm_cli) = flm_client_opt {
            if flm_cli.is_server_alive() {
                if !req.stream {
                    match flm_cli.proxy_chat_completions(
                        npu_req_val,
                        Some(&effective_model_for_flm),
                        false,
                        |_| Ok(()),
                    ) {
                        Ok(Some(npu_body)) => {
                            let out_body = if disable_npu_thinking {
                                normalize_flm_non_thinking_response(&npu_body)
                            } else {
                                npu_body
                            };
                            return write_json_with_route(
                                stream,
                                200,
                                &out_body,
                                "xdna2-npu-q4nx",
                                &decision.rationale,
                            );
                        }
                        Err(e) => {
                            npu_unavailable_reason = Some(format!("FastFlowLM NPU 推理返回错误: {e}"));
                        }
                        _ => {}
                    }
                } else {
                    let mut sse_hdr_sent = false;
                    let proxy_res = flm_cli.proxy_chat_completions(
                        npu_req_val,
                        Some(&effective_model_for_flm),
                        true,
                        |sse_data| {
                            if !sse_hdr_sent {
                                stream
                                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-cache\r\nX-Silicon-Route: xdna2-npu-q4nx\r\nConnection: close\r\n\r\n")
                                    .map_err(|e| e.to_string())?;
                                sse_hdr_sent = true;
                            }
                            let out_data = if disable_npu_thinking {
                                normalize_flm_non_thinking_sse_line(sse_data)
                            } else {
                                sse_data.to_string()
                            };
                            let mut frame = String::with_capacity(out_data.len() + 10);
                            frame.push_str("data: ");
                            frame.push_str(&out_data);
                            frame.push_str("\n\n");
                            stream.write_all(frame.as_bytes()).map_err(|e| e.to_string())?;
                            stream.flush().map_err(|e| e.to_string())
                        },
                    );
                    if proxy_res.is_ok() {
                        return Ok(());
                    }
                    if sse_hdr_sent {
                        let _ = stream.write_all(b"data: [DONE]\n\n");
                        let _ = stream.flush();
                        return Ok(());
                    }
                }
            }
        }
    }

    // 分支 B: NPU 辅助上下文压缩预处理 -> 35B 主引擎深度推演
    if let SiliconTarget::NpuPrepassThenMain35B { ref flm_model_tag } = decision.target {
        ctrl.last_npu_activity_unix_sec
            .store(now_unix_secs(), Ordering::Relaxed);
        let prepass_model = if !served_npu_model_id.is_empty() {
            served_npu_model_id.as_str()
        } else {
            flm_model_tag.as_str()
        };
        if let Some(ref flm_cli) = flm_client_opt {
            let prepass_req = json!({
                "model": prepass_model,
                "messages": [
                    {"role": "system", "content": "提炼以下用户输入的核心约束、关键数字与待解目标，不超过150字。"},
                    {"role": "user", "content": combined_user_text}
                ],
                "max_tokens": 220,
                "temperature": 0.2
            });
            if let Ok(Some(pre_resp)) =
                flm_cli.proxy_chat_completions(prepass_req, Some(prepass_model), false, |_| Ok(()))
            {
                if let Ok(v) = qwen4_json::parse_str(&pre_resp) {
                    if let Some(summary) =
                        v.pointer("/choices/0/message/content").and_then(|s| s.as_str())
                    {
                        turns.insert(
                            0,
                            ChatTurn {
                                role: "system".into(),
                                content: format!("[XDNA 2 NPU 预处理摘要]\n{summary}"),
                                reasoning_content: None,
                            },
                        );
                    }
                }
            }
        }
    }

    // 分支 C: 主引擎 Zen 5 AVX-512 + Radeon 880M gfx1150 (`unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit`)
    let prompt_segments =
        Qwen4ChatFormatter::encode_segments(&turns, effort, preserve_thinking);
    let formatted_prompt: String = prompt_segments.iter().map(|s| s.text.as_str()).collect();
    let model_name = req
        .model
        .unwrap_or_else(|| "unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit".to_string());

    let max_gen_tokens = req.max_tokens.unwrap_or(2048).clamp(1, 8192);
    let _inflight_guard = InflightGuard(Arc::clone(&ctrl.batch_dispatcher.inflight));
    let prev_inflight = ctrl
        .batch_dispatcher
        .inflight
        .fetch_add(1, Ordering::AcqRel);
    if ctrl.batch_dispatcher.enabled && prev_inflight == 0 && ctrl.batch_dispatcher.coalesce_ms > 0
    {
        thread::sleep(Duration::from_millis(ctrl.batch_dispatcher.coalesce_ms));
    }
    let use_continuous_batch = ctrl.batch_dispatcher.enabled
        && (ctrl.batch_dispatcher.force_always
            || ctrl.batch_dispatcher.inflight.load(Ordering::Acquire) >= 2);

    let (raw_output, prompt_tok_actual, comp_tok_actual, est_tps, tel_opt, active_silicon_route) =
        if use_continuous_batch {
            let cb_snap = ctrl.refresh_or_read_telemetry(&engine);
            let (has_bound, bpe_opt, active_route, rocm_active) = (
                cb_snap.bound_mounted,
                cb_snap.cached_bpe,
                cb_snap.silicon_route,
                cb_snap.rocm_active,
            );
            if has_bound {
                let prompt_ids: Vec<u32> = if let Some(bpe) = &bpe_opt {
                    bpe.encode_segments(&prompt_segments)
                } else {
                    formatted_prompt.bytes().map(|b| b as u32).collect()
                };
                let mut sampling = qwen4_core::SamplingParams::for_effort(effort);
                if let Some(t) = req.temperature {
                    sampling.temperature = t.clamp(0.0, 2.0);
                }
                if let Some(p) = req.top_p {
                    sampling.top_p = p.clamp(0.01, 1.0);
                }
                if let Some(k) = req.top_k {
                    sampling.top_k = k.clamp(1, 2048);
                }
                let mut in_thinking = false;
                let mut think_limit = 0usize;
                let mut close_trigger_token_id = 0u32;
                let mut close_tokens = Vec::new();
                if let Some(lim) = qwen4_core::compute_thinking_budget_limit(
                    max_gen_tokens,
                    effort != ReasoningEffort::Off,
                ) {
                    if let Some(bpe) = &bpe_opt {
                        if let Some(close_id) = bpe.special_token_id("</think>") {
                            let ctoks = bpe.encode_with_special("</think>\n", true);
                            if ctoks.first() == Some(&close_id) && ctoks.len() <= 4 {
                                in_thinking = true;
                                think_limit = lim;
                                close_trigger_token_id = close_id;
                                close_tokens = ctoks;
                            }
                        }
                    }
                }
                let cancelled = Arc::new(AtomicBool::new(false));
                let _cancel_guard = CancelOnDropGuard(Arc::clone(&cancelled));
                let (event_tx, event_rx) = mpsc::channel::<BatchTokenEvent>();
                let job = BatchHttpJob {
                    prompt_ids: prompt_ids.clone(),
                    sampling,
                    max_new_tokens: max_gen_tokens,
                    in_thinking,
                    think_limit,
                    close_trigger_token_id,
                    close_tokens,
                    cancelled,
                    event_tx,
                };
                match ctrl.batch_dispatcher.tx.try_send(job) {
                    Ok(()) => {}
                    Err(mpsc::TrySendError::Full(_)) => {
                        return write_json(
                            stream,
                            429,
                            r#"{"error":"continuous batch queue is full; please retry shortly"}"#,
                        );
                    }
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        return write_json(
                            stream,
                            503,
                            r#"{"error":"continuous batch scheduler is unavailable"}"#,
                        );
                    }
                }

                if req.stream {
                    let created_ts = now_unix_secs();
                    let stream_id = format!("chatcmpl-cb-{created_ts}");
                    let sse_hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-cache\r\nX-Silicon-Route: {active_route}-cb\r\nConnection: close\r\n\r\n"
                    );
                    stream.write_all(sse_hdr.as_bytes())?;
                    stream.flush()?;

                    let mut parser = Qwen4ThinkingParser::new(effort);
                    let mut pending_utf8: Vec<u8> = Vec::with_capacity(64);
                    let mut stream_broken = false;
                    let mut p_tok = prompt_ids.len();
                    let mut c_tok = 0usize;
                    let mut prefill_ms = 0.0f64;
                    let mut decode_ms = 1.0f64;

                    let emit_delta = |st: &mut TcpStream, r_part: &str, c_part: &str| -> bool {
                        if r_part.is_empty() && c_part.is_empty() {
                            return true;
                        }
                        let mut delta_map = qwen4_json::Map::new();
                        if !r_part.is_empty() {
                            delta_map.insert(
                                "reasoning_content".into(),
                                Value::String(r_part.to_string()),
                            );
                        }
                        if !c_part.is_empty() {
                            delta_map.insert("content".into(), Value::String(c_part.to_string()));
                        }
                        let chunk = json!({
                            "id": stream_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": Value::Object(delta_map), "finish_reason": null}]
                        });
                        let frame = format_sse_data_frame(&chunk.to_string());
                        st.write_all(frame.as_bytes()).is_ok() && st.flush().is_ok()
                    };

                    for ev in event_rx {
                        match ev {
                            BatchTokenEvent::PrefillDone {
                                prompt_tokens,
                                prefill_ms: pm,
                                ..
                            } => {
                                p_tok = prompt_tokens;
                                prefill_ms = pm;
                            }
                            BatchTokenEvent::Token(tid) => {
                                c_tok += 1;
                                if let Some(bpe) = &bpe_opt {
                                    bpe.decode_bytes_into(&[tid], &mut pending_utf8);
                                } else {
                                    pending_utf8.push((tid & 0xff) as u8);
                                }
                                let piece = qwen4_core::drain_valid_utf8_prefix(&mut pending_utf8);
                                if !piece.is_empty() {
                                    let (rp, cp) = parser.feed(&piece);
                                    if !emit_delta(stream, &rp, &cp) {
                                        stream_broken = true;
                                        break;
                                    }
                                }
                            }
                            BatchTokenEvent::Done {
                                decode_ms: dm,
                                generated_tokens,
                                prompt_tokens,
                                prefill_ms: pm,
                                ..
                            } => {
                                decode_ms = dm.max(1e-3);
                                c_tok = generated_tokens;
                                p_tok = prompt_tokens;
                                prefill_ms = pm;
                                break;
                            }
                            BatchTokenEvent::Error(err) => {
                                append_daemon_log("ERROR", "hyperengine::cb", &err);
                                break;
                            }
                        }
                    }

                    if !stream_broken {
                        if !pending_utf8.is_empty() {
                            let tail_str = String::from_utf8_lossy(&pending_utf8);
                            let (rp, cp) = parser.feed(&tail_str);
                            if !emit_delta(stream, &rp, &cp) {
                                return Ok(());
                            }
                        }
                        let (r_tail, c_tail) = parser.flush();
                        if !emit_delta(stream, &r_tail, &c_tail) {
                            return Ok(());
                        }
                        let finish_reason = if c_tok >= max_gen_tokens {
                            "length"
                        } else {
                            "stop"
                        };
                        let prefill_sec = (prefill_ms / 1000.0 * 1000.0).round() / 1000.0;
                        let tps = (c_tok as f64) / (decode_ms / 1000.0).max(1e-6);
                        let tps_r2 = (tps * 100.0).round() / 100.0;
                        let chunk_end = json!({
                            "id": stream_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            "usage": {
                                "prompt_tokens": p_tok,
                                "completion_tokens": c_tok,
                                "total_tokens": p_tok + c_tok,
                                "prefill_duration_ttft": prefill_sec,
                                "decoding_speed_tps": tps_r2,
                                "estimated_tok_per_sec": tps_r2
                            }
                        });
                        let _ = write!(stream, "data: {chunk_end}\n\ndata: [DONE]\n\n");
                        let _ = stream.flush();
                    }
                    return Ok(());
                }

                let mut gen_ids = Vec::with_capacity(max_gen_tokens);
                let mut p_tok = prompt_ids.len();
                let mut prefill_ms = 0.0f64;
                let mut decode_ms = 1.0f64;
                let mut prefix_saved = 0usize;
                for ev in event_rx {
                    match ev {
                        BatchTokenEvent::PrefillDone {
                            prompt_tokens,
                            prefill_ms: pm,
                            prefix_saved: ps,
                        } => {
                            p_tok = prompt_tokens;
                            prefill_ms = pm;
                            prefix_saved = ps;
                        }
                        BatchTokenEvent::Token(tid) => gen_ids.push(tid),
                        BatchTokenEvent::Done {
                            decode_ms: dm,
                            prompt_tokens,
                            prefill_ms: pm,
                            prefix_saved: ps,
                            ..
                        } => {
                            decode_ms = dm.max(1e-3);
                            p_tok = prompt_tokens;
                            prefill_ms = pm;
                            prefix_saved = ps;
                            break;
                        }
                        BatchTokenEvent::Error(err) => {
                            append_daemon_log("ERROR", "hyperengine::cb", &err);
                            break;
                        }
                    }
                }
                let c_tok = gen_ids.len();
                let d_tps = (c_tok as f64) / (decode_ms / 1000.0).max(1e-6);
                let p_tps = (p_tok as f64) / (prefill_ms / 1000.0).max(1e-6);
                let decoded = if let Some(bpe) = &bpe_opt {
                    bpe.decode(&gen_ids)
                } else {
                    String::from_utf8_lossy(
                        &gen_ids.iter().map(|&x| (x & 0xff) as u8).collect::<Vec<u8>>(),
                    )
                    .into_owned()
                };
                let tel = qwen4_core::DecodeTelemetry {
                    prompt_tokens: p_tok,
                    generated_tokens: c_tok,
                    prefill_ms,
                    decode_ms,
                    prefill_tok_per_sec: p_tps,
                    decode_tok_per_sec: d_tps,
                    mtp_accepted_drafts: 0,
                    prefix_cache_saved_tokens: prefix_saved,
                    engram_cache_hits: 0,
                    engram_nvme_reads: 0,
                    engram_delta_cache_hits: 0,
                    engram_delta_nvme_reads: 0,
                    decode_main_layers_ms: decode_ms,
                    decode_main_lm_head_ms: 0.0,
                    decode_mtp_layers_ms: 0.0,
                    decode_mtp_lm_head_ms: 0.0,
                    decode_sample_ms: 0.0,
                    decode_verify_snap_ms: 0.0,
                    decode_turns: c_tok,
                    decode_draft_proposed: 0,
                    decode_gdn_ms: 0.0,
                    decode_gdn_proj_ms: 0.0,
                    decode_gdn_conv_ms: 0.0,
                    decode_gdn_core_ms: 0.0,
                    decode_qsa_ms: 0.0,
                    decode_mhc_ms: 0.0,
                    decode_moe_ms: 0.0,
                    decode_ple_ms: 0.0,
                    rocm_prefill_active: rocm_active,
                    rocm_kernel_dispatches: 0,
                };
                (decoded, p_tok, c_tok, d_tps, Some(tel), active_route)
            } else {
                let est_p = formatted_prompt.len() / 4;
                (
                    "[本地权重待挂载]".to_string(),
                    est_p,
                    0,
                    0.0,
                    None,
                    active_route,
                )
            }
        } else {
        let mut guard = engine.lock().unwrap();
        let active_route = guard.active_silicon_route_label();
        if guard.bound.is_some() {
            let bpe_opt = guard.cached_bpe.clone().or_else(|| {
                guard
                    .safetensors
                    .as_ref()
                    .and_then(|st| st.shard_paths().first())
                    .and_then(|p| p.parent())
                    .and_then(|d| qwen4_core::SimpleTiktokenBpe::load_from_model_dir(d).ok())
                    .map(Arc::new)
            });

            let prompt_ids: Vec<u32> = if let Some(bpe) = &bpe_opt {
                bpe.encode_segments(&prompt_segments)
            } else {
                formatted_prompt.bytes().map(|b| b as u32).collect()
            };

            let mut sampling = qwen4_core::SamplingParams::for_effort(effort);
            if let Some(t) = req.temperature {
                sampling.temperature = t.clamp(0.0, 2.0);
            }
            if let Some(p) = req.top_p {
                sampling.top_p = p.clamp(0.01, 1.0);
            }
            if let Some(k) = req.top_k {
                sampling.top_k = k.clamp(1, 2048);
            }
            let close_tokens_vec: Vec<u32>;
            let mut budget_guard: Option<qwen4_core::ThinkingBudgetGuard<'_>> = None;
            if let Some(think_limit) =
                qwen4_core::compute_thinking_budget_limit(max_gen_tokens, effort != ReasoningEffort::Off)
            {
                if let Some(bpe) = &bpe_opt {
                    if let Some(close_id) = bpe.special_token_id("</think>") {
                        close_tokens_vec = bpe.encode_with_special("</think>\n", true);
                        if close_tokens_vec.first() == Some(&close_id)
                            && close_tokens_vec.len() <= 4
                        {
                            budget_guard = Some(qwen4_core::ThinkingBudgetGuard {
                                think_limit,
                                close_trigger_token_id: close_id,
                                close_tokens: &close_tokens_vec,
                            });
                        }
                    }
                }
            }
            if req.stream {
                let created_ts = now_unix_secs();
                let stream_id = format!("chatcmpl-bm-{created_ts}");
                let sse_hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-cache\r\nX-Silicon-Route: {active_route}\r\nConnection: close\r\n\r\n"
                );
                stream.write_all(sse_hdr.as_bytes())?;
                stream.flush()?;

                // Decouple TCP socket writes from `engine.lock()` via a bounded writer thread so a
                // stalled slow client never freezes the global inference mutex.
                let mut writer_stream = stream.try_clone()?;
                let _ = writer_stream.set_write_timeout(Some(Duration::from_secs(15)));
                let (frame_tx, frame_rx) = mpsc::sync_channel::<String>(64);
                let writer_alive = Arc::new(AtomicBool::new(true));
                let writer_alive_bg = Arc::clone(&writer_alive);
                let writer_handle = thread::spawn(move || {
                    for frame in frame_rx {
                        if writer_stream.write_all(frame.as_bytes()).is_err()
                            || writer_stream.flush().is_err()
                        {
                            writer_alive_bg.store(false, Ordering::Release);
                            break;
                        }
                    }
                });

                let mut parser = Qwen4ThinkingParser::new(effort);
                let mut pending_utf8: Vec<u8> = Vec::with_capacity(64);
                let mut stream_broken = false;
                let enqueue_delta = |r_part: &str, c_part: &str| -> bool {
                    if r_part.is_empty() && c_part.is_empty() {
                        return true;
                    }
                    if !writer_alive.load(Ordering::Acquire) {
                        return false;
                    }
                    let mut delta_map = qwen4_json::Map::new();
                    if !r_part.is_empty() {
                        delta_map.insert("reasoning_content".into(), Value::String(r_part.to_string()));
                    }
                    if !c_part.is_empty() {
                        delta_map.insert("content".into(), Value::String(c_part.to_string()));
                    }
                    let chunk = json!({
                        "id": stream_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": Value::Object(delta_map), "finish_reason": null}]
                    });
                    let mut frame = String::with_capacity(192);
                    frame.push_str("data: ");
                    frame.push_str(&chunk.to_string());
                    frame.push_str("\n\n");
                    frame_tx.try_send(frame).is_ok()
                };

                let (gen_ids, tel) = guard
                    .generate_hyper_bound_stream(
                        &prompt_ids,
                        max_gen_tokens,
                        sampling,
                        budget_guard,
                        |new_ids| {
                            if let Some(bpe) = &bpe_opt {
                                bpe.decode_bytes_into(new_ids, &mut pending_utf8);
                            } else {
                                for &id in new_ids {
                                    pending_utf8.push((id & 0xff) as u8);
                                }
                            }
                            let piece = qwen4_core::drain_valid_utf8_prefix(&mut pending_utf8);
                            if !piece.is_empty() {
                                let (rp, cp) = parser.feed(&piece);
                                if !enqueue_delta(&rp, &cp) {
                                    stream_broken = true;
                                    return false;
                                }
                            }
                            true
                        },
                    )
                    .unwrap_or_else(|_| {
                        (
                            Vec::new(),
                            qwen4_core::DecodeTelemetry {
                                prompt_tokens: prompt_ids.len(),
                                generated_tokens: 0,
                                prefill_ms: 0.0,
                                decode_ms: 1.0,
                                prefill_tok_per_sec: 0.0,
                                decode_tok_per_sec: 0.0,
                                mtp_accepted_drafts: 0,
                                prefix_cache_saved_tokens: 0,
                                engram_cache_hits: 0,
                                engram_nvme_reads: 0,
                                engram_delta_cache_hits: 0,
                                engram_delta_nvme_reads: 0,
                                decode_main_layers_ms: 0.0,
                                decode_main_lm_head_ms: 0.0,
                                decode_mtp_layers_ms: 0.0,
                                decode_mtp_lm_head_ms: 0.0,
                                decode_sample_ms: 0.0,
                                decode_verify_snap_ms: 0.0,
                                decode_turns: 0,
                                decode_draft_proposed: 0,
                                decode_gdn_ms: 0.0,
                                decode_gdn_proj_ms: 0.0,
                                decode_gdn_conv_ms: 0.0,
                                decode_gdn_core_ms: 0.0,
                                decode_qsa_ms: 0.0,
                                decode_mhc_ms: 0.0,
                                decode_moe_ms: 0.0,
                                decode_ple_ms: 0.0,
                                rocm_prefill_active: guard.rocm_prefill_active,
                                rocm_kernel_dispatches: 0,
                            },
                        )
                    });
                drop(guard);

                if !stream_broken {
                    if !pending_utf8.is_empty() {
                        let tail_str = String::from_utf8_lossy(&pending_utf8);
                        let (rp, cp) = parser.feed(&tail_str);
                        if !enqueue_delta(&rp, &cp) {
                            stream_broken = true;
                        }
                    }
                    if !stream_broken {
                        let (r_tail, c_tail) = parser.flush();
                        if !enqueue_delta(&r_tail, &c_tail) {
                            stream_broken = true;
                        }
                    }
                }
                if !stream_broken && writer_alive.load(Ordering::Acquire) {
                    let p_tok = tel.prompt_tokens;
                    let c_tok = gen_ids.len();
                    let finish_reason = if c_tok >= max_gen_tokens {
                        "length"
                    } else {
                        "stop"
                    };
                    let prefill_sec = (tel.prefill_ms / 1000.0 * 1000.0).round() / 1000.0;
                    let tps_r2 = (tel.decode_tok_per_sec * 100.0).round() / 100.0;
                    let chunk_end = json!({
                        "id": stream_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": p_tok,
                            "completion_tokens": c_tok,
                            "total_tokens": p_tok + c_tok,
                            "prefill_duration_ttft": prefill_sec,
                            "decoding_speed_tps": tps_r2,
                            "estimated_tok_per_sec": tps_r2
                        }
                    });
                    let mut end_frame = String::with_capacity(256);
                    end_frame.push_str("data: ");
                    end_frame.push_str(&chunk_end.to_string());
                    end_frame.push_str("\n\ndata: [DONE]\n\n");
                    let _ = frame_tx.send(end_frame);
                }
                drop(frame_tx);
                let _ = writer_handle.join();
                return Ok(());
            }
            let (gen_ids, tel) = guard
                .generate_hyper_bound_with_budget(
                    &prompt_ids,
                    max_gen_tokens,
                    sampling,
                    budget_guard,
                )
                .unwrap_or_else(|_| {
                    (
                        Vec::new(),
                        qwen4_core::DecodeTelemetry {
                            prompt_tokens: prompt_ids.len(),
                            generated_tokens: 0,
                            prefill_ms: 0.0,
                            decode_ms: 1.0,
                            prefill_tok_per_sec: 0.0,
                            decode_tok_per_sec: 0.0,
                            mtp_accepted_drafts: 0,
                            prefix_cache_saved_tokens: 0,
                            engram_cache_hits: 0,
                            engram_nvme_reads: 0,
                            engram_delta_cache_hits: 0,
                            engram_delta_nvme_reads: 0,
                            decode_main_layers_ms: 0.0,
                            decode_main_lm_head_ms: 0.0,
                            decode_mtp_layers_ms: 0.0,
                            decode_mtp_lm_head_ms: 0.0,
                            decode_sample_ms: 0.0,
                            decode_verify_snap_ms: 0.0,
                            decode_turns: 0,
                            decode_draft_proposed: 0,
                            decode_gdn_ms: 0.0,
                            decode_gdn_proj_ms: 0.0,
                            decode_gdn_conv_ms: 0.0,
                            decode_gdn_core_ms: 0.0,
                            decode_qsa_ms: 0.0,
                            decode_mhc_ms: 0.0,
                            decode_moe_ms: 0.0,
                            decode_ple_ms: 0.0,
                            rocm_prefill_active: guard.rocm_prefill_active,
                            rocm_kernel_dispatches: 0,
                        },
                    )
                });
            let tps = tel.decode_tok_per_sec;
            let p_tok = tel.prompt_tokens;
            let c_tok = gen_ids.len();
            let decoded = if let Some(bpe) = &bpe_opt {
                bpe.decode(&gen_ids)
            } else {
                String::from_utf8_lossy(
                    &gen_ids.iter().map(|&x| (x & 0xff) as u8).collect::<Vec<u8>>(),
                )
                .into_owned()
            };
            (decoded, p_tok, c_tok, tps, Some(tel), active_route)
        } else {
            let tel = guard.run_hardware_microbenchmark(4);
            let diag_detail = if let Some(ref npu_err) = npu_unavailable_reason {
                format!(
                    "[本地模型未就绪诊断 · PID {}]\n1. XDNA 2 NPU 路径: {}\n2. 35B 主引擎路径: 当前尚未绑定本地 Safetensors 权重目录（实测 Zen 5 AVX-512 算子基准吞吐 {:.2} tok/s）。请在上方『服务与 API 端口配置』页填入 `Qwen4-35B-A3B-unsloth-bnb-4bit` 本地路径并点击应用，即可开始真实回答您的提问。",
                    std::process::id(),
                    npu_err,
                    tel.decode_tok_per_sec
                )
            } else {
                format!(
                    "[本地权重待挂载 · PID {}]\n当前服务与 AVX-512 算子池运行正常（实测硬件基准吞吐 {:.2} tok/s），但主模型与 NPU 均处于待命状态。请在 Web 控制台顶部点击『加载 NPU』、执行 `triforge model load lfm3-1.7b-npu` / `triforge npu load`，或在『服务与集成』页绑定 35B Safetensors 目录。",
                    std::process::id(),
                    tel.decode_tok_per_sec
                )
            };
            let msg = if effort == ReasoningEffort::Off {
                diag_detail
            } else {
                format!(
                    "三硅实机路由：{} | 守护进程 PID={}</think>\n{}",
                    decision.rationale,
                    std::process::id(),
                    diag_detail
                )
            };
            let est_p = formatted_prompt.len() / 4;
            (msg, est_p, 32, tel.decode_tok_per_sec, None, active_route)
        }
    };

    let now_ts = now_unix_secs();

    let mut parser = Qwen4ThinkingParser::new(effort);
    let (r_part, c_part) = parser.feed(&raw_output);
    let (r_tail, c_tail) = parser.flush();
    let full_reasoning = format!("{r_part}{r_tail}");
    let full_content = format!("{c_part}{c_tail}");
    let finish_reason = if comp_tok_actual >= max_gen_tokens {
        "length"
    } else {
        "stop"
    };
    let tel_json = tel_opt.as_ref().map(|t| {
        let r2 = |v: f64| Value::Float((v * 100.0).round() / 100.0);
        let mut m = qwen4_json::Map::new();
        m.insert("prefill_ms".into(), r2(t.prefill_ms));
        m.insert("decode_ms".into(), r2(t.decode_ms));
        m.insert("prefill_tok_per_sec".into(), r2(t.prefill_tok_per_sec));
        m.insert("decode_tok_per_sec".into(), r2(t.decode_tok_per_sec));
        m.insert("mtp_accepted_drafts".into(), Value::Int(t.mtp_accepted_drafts as i64));
        m.insert("prefix_cache_saved_tokens".into(), Value::Int(t.prefix_cache_saved_tokens as i64));
        m.insert("engram_cache_hits".into(), Value::Int(t.engram_cache_hits as i64));
        m.insert("engram_nvme_reads".into(), Value::Int(t.engram_nvme_reads as i64));
        m.insert("engram_delta_cache_hits".into(), Value::Int(t.engram_delta_cache_hits as i64));
        m.insert("engram_delta_nvme_reads".into(), Value::Int(t.engram_delta_nvme_reads as i64));
        m.insert("decode_main_layers_ms".into(), r2(t.decode_main_layers_ms));
        m.insert("decode_main_lm_head_ms".into(), r2(t.decode_main_lm_head_ms));
        m.insert("decode_mtp_layers_ms".into(), r2(t.decode_mtp_layers_ms));
        m.insert("decode_mtp_lm_head_ms".into(), r2(t.decode_mtp_lm_head_ms));
        m.insert("decode_sample_ms".into(), r2(t.decode_sample_ms));
        m.insert("decode_verify_snap_ms".into(), r2(t.decode_verify_snap_ms));
        m.insert("decode_turns".into(), Value::Int(t.decode_turns as i64));
        m.insert("decode_draft_proposed".into(), Value::Int(t.decode_draft_proposed as i64));
        m.insert("decode_gdn_ms".into(), r2(t.decode_gdn_ms));
        m.insert("decode_gdn_proj_ms".into(), r2(t.decode_gdn_proj_ms));
        m.insert("decode_gdn_conv_ms".into(), r2(t.decode_gdn_conv_ms));
        m.insert("decode_gdn_core_ms".into(), r2(t.decode_gdn_core_ms));
        m.insert("decode_qsa_ms".into(), r2(t.decode_qsa_ms));
        m.insert("decode_mhc_ms".into(), r2(t.decode_mhc_ms));
        m.insert("decode_moe_ms".into(), r2(t.decode_moe_ms));
        m.insert("decode_ple_ms".into(), r2(t.decode_ple_ms));
        m.insert("rocm_prefill_active".into(), Value::Bool(t.rocm_prefill_active));
        m.insert("rocm_kernel_dispatches".into(), Value::Int(t.rocm_kernel_dispatches as i64));
        Value::Object(m)
    });

    let tps_r2 = (est_tps * 100.0).round() / 100.0;
    let prefill_sec = tel_opt
        .as_ref()
        .map(|t| (t.prefill_ms / 1000.0 * 1000.0).round() / 1000.0)
        .unwrap_or(0.0);
    if !req.stream {
        let mut resp = json!({
            "id": format!("chatcmpl-bm-{now_ts}"),
            "object": "chat.completion",
            "created": now_ts,
            "model": model_name,
            "silicon_route": active_silicon_route,
            "route_rationale": decision.rationale,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "reasoning_content": if full_reasoning.is_empty() { Value::Null } else { Value::String(full_reasoning) },
                    "content": full_content,
                },
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": prompt_tok_actual,
                "completion_tokens": comp_tok_actual,
                "total_tokens": prompt_tok_actual + comp_tok_actual,
                "prefill_duration_ttft": prefill_sec,
                "decoding_speed_tps": tps_r2,
                "estimated_tok_per_sec": tps_r2
            }
        });
        if let Some(tj) = tel_json {
            resp["hyperengine_telemetry"] = tj;
        }
        return write_json_with_route(
            stream,
            200,
            &resp.to_string(),
            active_silicon_route,
            &decision.rationale,
        );
    }

    let sse_hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-cache\r\nX-Silicon-Route: {active_silicon_route}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(sse_hdr.as_bytes())?;
    if !full_reasoning.is_empty() {
        let chunk_r = json!({
            "id": format!("chatcmpl-bm-{now_ts}"),
            "object": "chat.completion.chunk",
            "created": now_ts,
            "model": model_name,
            "choices": [{"index": 0, "delta": {"reasoning_content": full_reasoning}, "finish_reason": null}]
        });
        write!(stream, "data: {chunk_r}\n\n")?;
        stream.flush()?;
    }
    let chunk_c = json!({
        "id": format!("chatcmpl-bm-{now_ts}"),
        "object": "chat.completion.chunk",
        "created": now_ts,
        "model": model_name,
        "choices": [{"index": 0, "delta": {"content": full_content}, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tok_actual,
            "completion_tokens": comp_tok_actual,
            "total_tokens": prompt_tok_actual + comp_tok_actual,
            "prefill_duration_ttft": prefill_sec,
            "decoding_speed_tps": tps_r2,
            "estimated_tok_per_sec": tps_r2
        }
    });
    write!(stream, "data: {chunk_c}\n\ndata: [DONE]\n\n")?;
    stream.flush()
}

fn write_html(stream: &mut TcpStream, status: u16, html: &str) -> std::io::Result<()> {
    let bytes = html.as_bytes();
    let hdr = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nX-Frame-Options: DENY\r\nContent-Security-Policy: frame-ancestors 'none'\r\nX-Content-Type-Options: nosniff\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(bytes)?;
    stream.flush()
}

fn write_binary(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    bytes: &[u8],
) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: {content_type}\r\nCache-Control: public, max-age=86400\r\nX-Content-Type-Options: nosniff\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(bytes)?;
    stream.flush()
}

fn write_cors_preflight(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(
        b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, X-Silicon-Target\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    )?;
    stream.flush()
}

fn http_status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        414 => "URI Too Long",
        415 => "Unsupported Media Type",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

/// Admin control-plane JSON response: strictly NO `Access-Control-Allow-Origin: *`.
fn write_admin_json(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    let reason = http_status_reason(status);
    let bytes = body.as_bytes();
    let mut pkt = Vec::with_capacity(bytes.len() + 192);
    let _ = write!(
        pkt,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nCache-Control: no-store\r\nX-Frame-Options: DENY\r\nX-Content-Type-Options: nosniff\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    pkt.extend_from_slice(bytes);
    stream.write_all(&pkt)?;
    stream.flush()
}

fn write_json(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    write_json_with_route(stream, status, body, "none", "")
}

fn write_json_with_route(
    stream: &mut TcpStream,
    status: u16,
    body: &str,
    silicon_route: &str,
    _rationale: &str,
) -> std::io::Result<()> {
    let reason = http_status_reason(status);
    let bytes = body.as_bytes();
    let mut pkt = Vec::with_capacity(bytes.len() + 224);
    let _ = write!(
        pkt,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nX-Silicon-Route: {silicon_route}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    pkt.extend_from_slice(bytes);
    stream.write_all(&pkt)?;
    stream.flush()
}

/// 判定 XDNA 2 NPU 旁路请求是否关闭思考链：
/// - 显式关闭（`reasoning_effort="off"` / `enable_thinking=false` / `think=false`）-> 强制关闭；
/// - 显式开启 -> 保留思考链；
/// - 未显式指定时，独立以 `ReasoningEffort::Low` 为基线评估纯内容复杂度（避免被全局默认 `High=55` 掩盖），
///   仅当出现多类代码/推理关键词、长上下文或图像时自动开启思考链，简单问答默认直出提速。
fn resolve_request_effort(
    default_effort: ReasoningEffort,
    explicit_think_true: bool,
    explicit_think_false: bool,
    explicit_effort_str: Option<&str>,
    prompt_text: &str,
    has_images: bool,
) -> ReasoningEffort {
    if explicit_think_false {
        ReasoningEffort::Off
    } else if let Some(s) = explicit_effort_str {
        if s.eq_ignore_ascii_case("auto") {
            resolve_auto_effort_for_main(prompt_text, has_images)
        } else {
            ReasoningEffort::parse(s).unwrap_or(default_effort)
        }
    } else if explicit_think_true {
        if default_effort == ReasoningEffort::Off {
            ReasoningEffort::High
        } else {
            default_effort
        }
    } else if default_effort == ReasoningEffort::Off {
        ReasoningEffort::Off
    } else {
        resolve_auto_effort_for_main(prompt_text, has_images)
    }
}

fn resolve_auto_effort_for_main(prompt_text: &str, has_images: bool) -> ReasoningEffort {
    let content_score = qwen4_core::npu_router::compute_prompt_complexity_score(
        prompt_text,
        ReasoningEffort::Low,
        has_images,
    );
    if content_score < 30 {
        ReasoningEffort::Off
    } else if content_score < 45 {
        ReasoningEffort::Low
    } else {
        ReasoningEffort::High
    }
}

fn should_disable_npu_thinking(
    effort: ReasoningEffort,
    explicit_think: bool,
    explicit_think_false: bool,
    prompt_text: &str,
    has_images: bool,
) -> bool {
    if effort == ReasoningEffort::Off || explicit_think_false {
        return true;
    }
    if explicit_think {
        return false;
    }
    let content_score = qwen4_core::npu_router::compute_prompt_complexity_score(
        prompt_text,
        ReasoningEffort::Low,
        has_images,
    );
    content_score < 35
}

/// FLM v1.0.16 在关闭思考模式时会把直出正文误放入 `reasoning_content` 并留空 `content`，
/// 此归一化函数将其恢复至标准 OpenAI `choices[i].message.content` 并置空 `reasoning_content`。
fn normalize_flm_non_thinking_response(raw_json: &str) -> String {
    let Ok(mut val) = qwen4_json::parse_str(raw_json) else {
        return raw_json.to_string();
    };
    if let Value::Object(ref mut root) = val {
        if let Some(Value::Array(ref mut choices)) = root.get_mut("choices") {
            for choice in choices.iter_mut() {
                if let Value::Object(ref mut choice_map) = choice {
                    if let Some(Value::Object(ref mut msg_map)) = choice_map.get_mut("message") {
                        let content_empty = match msg_map.get("content") {
                            None | Some(Value::Null) => true,
                            Some(Value::String(s)) => s.is_empty(),
                            _ => false,
                        };
                        if content_empty {
                            if let Some(Value::String(reasoning)) = msg_map.get("reasoning_content")
                            {
                                if !reasoning.is_empty() {
                                    let moved = reasoning.clone();
                                    msg_map.insert("content".to_string(), Value::String(moved));
                                    msg_map.insert("reasoning_content".to_string(), Value::Null);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    val.to_string()
}

/// 流式 SSE 归一化：将关闭思考模式时被 FLM 放在 `delta.reasoning_content` 的直出文本块提升为 `delta.content`。
fn normalize_flm_non_thinking_sse_line(sse_data: &str) -> String {
    if sse_data == "[DONE]" {
        return "[DONE]".to_string();
    }
    let Ok(mut val) = qwen4_json::parse_str(sse_data) else {
        return sse_data.to_string();
    };
    if let Value::Object(ref mut root) = val {
        if let Some(Value::Array(ref mut choices)) = root.get_mut("choices") {
            for choice in choices.iter_mut() {
                if let Value::Object(ref mut choice_map) = choice {
                    if let Some(Value::Object(ref mut delta_map)) = choice_map.get_mut("delta") {
                        let content_empty = match delta_map.get("content") {
                            None | Some(Value::Null) => true,
                            Some(Value::String(s)) => s.is_empty(),
                            _ => false,
                        };
                        if content_empty {
                            if let Some(Value::String(reasoning)) =
                                delta_map.get("reasoning_content")
                            {
                                if !reasoning.is_empty() {
                                    let moved = reasoning.clone();
                                    delta_map.insert("content".to_string(), Value::String(moved));
                                    delta_map.remove("reasoning_content");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    val.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_flm_non_thinking_response_moves_empty_content() {
        let misrouted = r#"{"id":"chatcmpl-1","choices":[{"index":0,"message":{"role":"assistant","reasoning_content":"60","content":""}}]}"#;
        let out = normalize_flm_non_thinking_response(misrouted);
        let parsed = qwen4_json::parse_str(&out).unwrap();
        let msg = parsed.pointer("/choices/0/message").unwrap();
        assert_eq!(msg["content"].as_str(), Some("60"));
        assert!(msg["reasoning_content"].is_null());

        let normal_thinking = r#"{"id":"chatcmpl-2","choices":[{"index":0,"message":{"role":"assistant","reasoning_content":"step 1","content":"60"}}]}"#;
        let out2 = normalize_flm_non_thinking_response(normal_thinking);
        let parsed2 = qwen4_json::parse_str(&out2).unwrap();
        let msg2 = parsed2.pointer("/choices/0/message").unwrap();
        assert_eq!(msg2["content"].as_str(), Some("60"));
        assert_eq!(msg2["reasoning_content"].as_str(), Some("step 1"));
    }

    #[test]
    fn test_normalize_flm_non_thinking_sse_line_promotes_delta() {
        assert_eq!(normalize_flm_non_thinking_sse_line("[DONE]"), "[DONE]");

        let chunk = r#"{"id":"c1","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Hello"},"finish_reason":null}]}"#;
        let out = normalize_flm_non_thinking_sse_line(chunk);
        let parsed = qwen4_json::parse_str(&out).unwrap();
        let delta = parsed.pointer("/choices/0/delta").unwrap();
        assert_eq!(delta["content"].as_str(), Some("Hello"));
        assert!(delta.get("reasoning_content").is_none());

        let with_content = r#"{"id":"c2","choices":[{"index":0,"delta":{"reasoning_content":"thought","content":"ans"}}]}"#;
        let out2 = normalize_flm_non_thinking_sse_line(with_content);
        let parsed2 = qwen4_json::parse_str(&out2).unwrap();
        let delta2 = parsed2.pointer("/choices/0/delta").unwrap();
        assert_eq!(delta2["content"].as_str(), Some("ans"));
        assert_eq!(delta2["reasoning_content"].as_str(), Some("thought"));
    }

    #[test]
    fn test_should_disable_npu_thinking_policy() {
        let simple = "If a train travels 90 km in 1.5 hours, what is its speed in km/h? Give only the final number.";
        assert!(should_disable_npu_thinking(
            ReasoningEffort::High,
            false,
            false,
            simple,
            false
        ));

        let complex = "请推导并重构这段并发算法架构，给出严格 proof。";
        assert!(!should_disable_npu_thinking(
            ReasoningEffort::High,
            false,
            false,
            complex,
            false
        ));

        assert!(!should_disable_npu_thinking(
            ReasoningEffort::High,
            true,
            false,
            simple,
            false
        ));

        assert!(should_disable_npu_thinking(
            ReasoningEffort::Off,
            true,
            false,
            complex,
            true
        ));
        assert!(should_disable_npu_thinking(
            ReasoningEffort::High,
            true,
            true,
            complex,
            true
        ));
    }

    #[test]
    fn test_resolve_auto_effort_for_main_grading() {
        assert_eq!(
            resolve_auto_effort_for_main("你好，你是谁？", false),
            ReasoningEffort::Off
        );
        // Single heavy keyword: base 18 + 12 = 30 -> Low
        assert_eq!(
            resolve_auto_effort_for_main("请解释什么是架构模式？", false),
            ReasoningEffort::Low
        );
        // Multi-keyword: 18 + 12 + 12 + 12 = 54 -> High
        assert_eq!(
            resolve_auto_effort_for_main("请推导并重构这段并发算法架构，给出严格 proof。", false),
            ReasoningEffort::High
        );
        // Image raises score by +30: 18 + 30 = 48 -> High
        assert_eq!(
            resolve_auto_effort_for_main("描述这张图", true),
            ReasoningEffort::High
        );
    }

    #[test]
    fn test_resolve_request_effort_respects_cli_off_and_overrides() {
        let complex = "请推导并重构这段并发算法架构，给出严格 proof。";
        // CLI --effort off must hold for unannotated requests regardless of prompt complexity.
        assert_eq!(
            resolve_request_effort(ReasoningEffort::Off, false, false, None, complex, false),
            ReasoningEffort::Off
        );
        // Explicit enable_thinking=true overrides CLI --effort off to High.
        assert_eq!(
            resolve_request_effort(ReasoningEffort::Off, true, false, None, complex, false),
            ReasoningEffort::High
        );
        // Explicit reasoning_effort="auto" triggers complexity grading even when CLI is off.
        assert_eq!(
            resolve_request_effort(
                ReasoningEffort::Off,
                false,
                false,
                Some("auto"),
                complex,
                false
            ),
            ReasoningEffort::High
        );
        // CLI --effort high preserves auto-grading (simple prompt -> Off).
        assert_eq!(
            resolve_request_effort(ReasoningEffort::High, false, false, None, "你好，你是谁？", false),
            ReasoningEffort::Off
        );
        // Explicit enable_thinking=false always forces Off.
        assert_eq!(
            resolve_request_effort(ReasoningEffort::High, false, true, None, complex, false),
            ReasoningEffort::Off
        );
    }
}
