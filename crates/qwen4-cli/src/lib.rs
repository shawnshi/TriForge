pub mod cli_ux;
pub mod foundry_cli;
pub mod server;

use std::env;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use qwen4_core::{
    NpuRoutingPolicy, Qwen4BareMetalEngine, ReasoningEffort, TriSiliconRouterConfig,
    TriSiliconScheduler,
};
use qwen4_hal_npu::{
    probe_xdna2_environment, FlmSidecarConfig, FlmSidecarSupervisor, NpuPowerMode,
    Q4nxMemoryAdmissionGuard, DEFAULT_FLM_PORT,
};
use qwen4_hal_rocm::RocmDriverContext;
use qwen4_hal_win32::{query_memory_telemetry, query_power_supply_telemetry};
use qwen4_kernels_zen5::CpuIsaCapabilities;

pub fn run_cli_from_env() {
    let args: Vec<String> = env::args().collect();
    let code = run_cli_with_exit_code(&args);
    if code != 0 {
        std::process::exit(code);
    }
}

fn find_subcommand_index(args: &[String]) -> Option<usize> {
    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        if matches!(a, "--daemon-child" | "--help" | "-h" | "--version" | "-V") {
            return Some(i);
        }
        if a.starts_with('-') {
            if !a.contains('=')
                && matches!(
                    a,
                    "--color" | "--hsaco" | "--flm-port" | "--threads" | "--mtp-draft" | "--ple" | "--mmproj"
                )
            {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        return Some(i);
    }
    None
}

fn strip_first_token(args: &[String], remove_idx: usize) -> Vec<String> {
    args.iter()
        .enumerate()
        .filter(|&(i, _)| i != remove_idx)
        .map(|(_, s)| s.clone())
        .collect()
}

pub fn run_cli_with_exit_code(args: &[String]) -> i32 {
    let ctx = cli_ux::CliContext::from_args(args);
    let Some(sub_idx) = find_subcommand_index(args) else {
        cli_ux::print_root_help(&ctx);
        return 0;
    };

    let subcmd = args[sub_idx].as_str();
    let sub_tail = &args[sub_idx + 1..];

    let precision = foundry_cli::resolve_engine_precision(args);
    let hsaco_path = resolve_default_hsaco_path(cli_ux::flag_val_any(args, "--hsaco"));
    let flm_port: u16 = cli_ux::flag_val_any(args, "--flm-port")
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_FLM_PORT);
    let threads: usize = cli_ux::flag_val_any(args, "--threads")
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let mtp_draft: usize = cli_ux::flag_val_any(args, "--mtp-draft")
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let skip_vision = cli_ux::has_flag_any(args, "--no-vision");

    if subcmd != "--daemon-child"
        && subcmd != "help"
        && !matches!(subcmd, "--help" | "-h")
        && sub_tail.iter().any(|a| a == "--help" || a == "-h")
    {
        let help_topic = match subcmd {
            "ls" | "ps" => "model",
            "ui" | "service" => "server",
            "report" => "status",
            other => other,
        };
        if !cli_ux::print_subcommand_help(&ctx, help_topic) {
            cli_ux::print_root_help(&ctx);
        }
        return 0;
    }

    match subcmd {
        "--help" | "-h" => {
            cli_ux::print_root_help(&ctx);
            0
        }
        "help" => {
            if let Some(topic) = sub_tail.iter().find(|a| !a.starts_with('-')) {
                if cli_ux::print_subcommand_help(&ctx, topic) {
                    0
                } else {
                    let known = [
                        "model",
                        "server",
                        "cache",
                        "config",
                        "status",
                        "run",
                        "chat",
                        "complete",
                        "transcribe",
                        "doctor",
                        "verify-silicon",
                        "npu",
                        "completions",
                    ];
                    let hint = cli_ux::suggest_closest(topic, &known, 2)
                        .map(|s| format!("是不是想看 `{}` 的帮助？", s))
                        .unwrap_or_else(|| {
                            format!("运行 `{} --help` 查看全部可用命令", ctx.bin_name)
                        });
                    ctx.print_error(&format!("未找到命令 `{topic}` 的帮助主题"), Some(&hint));
                    2
                }
            } else {
                cli_ux::print_root_help(&ctx);
                0
            }
        }
        "--version" | "-V" | "version" => {
            if ctx.json {
                let mut obj = qwen4_json::Map::new();
                obj.insert("name".into(), qwen4_json::Value::String("triforge".into()));
                obj.insert("version".into(), qwen4_json::Value::String("2.2.0".into()));
                obj.insert(
                    "architecture".into(),
                    qwen4_json::Value::String("HyperEngine 10x+ / Foundry Local CLI".into()),
                );
                println!("{}", qwen4_json::to_string_pretty(&qwen4_json::Value::Object(obj)));
            } else {
                println!(
                    "{} {}",
                    ctx.bold("triforge 2.2.0"),
                    ctx.dim("(HyperEngine 10x+ / Zero-Dependency Foundry Local CLI)")
                );
            }
            0
        }
        "completions" => {
            let Some(shell) = sub_tail.iter().find(|a| !a.starts_with('-')) else {
                ctx.print_error(
                    "请指定目标 Shell 类型",
                    Some(&format!(
                        "用法: {} completions <powershell|bash|zsh>",
                        ctx.bin_name
                    )),
                );
                return 2;
            };
            match cli_ux::print_completions(shell, &ctx.bin_name) {
                Ok(()) => 0,
                Err(e) => {
                    ctx.print_error(&e, Some("支持的值: powershell | bash | zsh"));
                    2
                }
            }
        }
        // Foundry Local CLI 标准命令族与高频快捷方式
        "model" => foundry_cli::handle_model_command(&ctx, sub_tail),
        "ls" => {
            let mut forwarded = Vec::with_capacity(sub_tail.len() + 1);
            forwarded.push("list".to_string());
            forwarded.extend_from_slice(sub_tail);
            foundry_cli::handle_model_command(&ctx, &forwarded)
        }
        "ps" => {
            let mut forwarded = Vec::with_capacity(sub_tail.len() + 1);
            forwarded.push("ps".to_string());
            forwarded.extend_from_slice(sub_tail);
            foundry_cli::handle_model_command(&ctx, &forwarded)
        }
        "server" | "service" => match foundry_cli::handle_server_command(&ctx, sub_tail) {
            Ok(Some(fg)) => {
                run_daemon_loop_from_persisted_config(
                    &fg.host,
                    fg.port,
                    fg.idle_timeout_minutes,
                    fg.open_ui,
                    fg.auto_load_npu,
                    precision,
                    &hsaco_path,
                    None,
                );
                0
            }
            Ok(None) => 0,
            Err(code) => code,
        },
        "ui" => {
            let mut forwarded = Vec::with_capacity(sub_tail.len() + 1);
            forwarded.push("ui".to_string());
            forwarded.extend_from_slice(sub_tail);
            match foundry_cli::handle_server_command(&ctx, &forwarded) {
                Ok(Some(fg)) => {
                    run_daemon_loop_from_persisted_config(
                        &fg.host,
                        fg.port,
                        fg.idle_timeout_minutes,
                        fg.open_ui,
                        fg.auto_load_npu,
                        precision,
                        &hsaco_path,
                        None,
                    );
                    0
                }
                Ok(None) => 0,
                Err(code) => code,
            }
        }
        "cache" => foundry_cli::handle_cache_command(&ctx, sub_tail),
        "config" => foundry_cli::handle_config_command(&ctx, sub_tail),
        "status" => foundry_cli::handle_status_or_report(&ctx, false, sub_tail),
        "report" => foundry_cli::handle_status_or_report(&ctx, true, sub_tail),
        "run" | "chat" | "complete" => foundry_cli::handle_run_or_chat(&ctx, subcmd, sub_tail),
        "transcribe" => foundry_cli::handle_transcribe_command(&ctx, sub_tail),
        "--daemon-child" => {
            let cfg = foundry_cli::load_config();
            let host =
                cli_ux::flag_val_any(args, "--host").unwrap_or_else(|| cfg.host.clone());
            let port: u16 = cli_ux::flag_val_any(args, "--port")
                .and_then(|s| s.parse().ok())
                .unwrap_or(cfg.port);
            let idle: u64 = cli_ux::flag_val_any(args, "--idle-timeout")
                .and_then(|s| s.parse().ok())
                .unwrap_or(cfg.idle_timeout_minutes);
            let auto_load_npu = cli_ux::has_flag_any(args, "--auto-load-npu")
                || cli_ux::has_flag_any(args, "--spawn-flm");
            let ple_override = cli_ux::flag_val_any(args, "--ple")
                .filter(|s| !s.is_empty())
                .map(PathBuf::from);
            if let Some(mm) = cli_ux::flag_val_any(args, "--mmproj").filter(|s| !s.is_empty()) {
                env::set_var("TRIFORGE_MMPROJ_PATH", mm);
            }
            run_daemon_loop_from_persisted_config(
                &host,
                port,
                idle,
                false,
                auto_load_npu,
                precision,
                &hsaco_path,
                ple_override.as_deref(),
            );
            0
        }

        // 原有 HyperEngine 裸金属命令完全向后兼容
        "doctor" => run_doctor(&ctx, &hsaco_path, flm_port),
        "inspect-gguf" => run_inspect_gguf(&ctx, sub_tail),
        "verify-silicon" => {
            let model_dir = cli_ux::flag_val_any(args, "--model-dir")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(r"D:\projects\TriForge\models\Qwen4-35B-A3B-unsloth-bnb-4bit")
                });
            run_verify_silicon(&hsaco_path, &model_dir, flm_port, threads);
            0
        }
        "npu" => run_npu_subcommand(&ctx, sub_tail, flm_port),
        "bench-10x" => {
            let span: usize = cli_ux::flag_val_any(args, "--span")
                .and_then(|v| v.parse().ok())
                .unwrap_or(16);
            match Qwen4BareMetalEngine::initialize_with_precision(
                None,
                Some(&hsaco_path),
                threads,
                precision,
                true,
                6,
            )
            {
                Ok(mut eng) => {
                    let rep = eng.run_10x_comparison_benchmark(span);
                    if !ctx.json {
                        println!(
                            "{}",
                            ctx.bold("=== HyperEngine v2.1 实机 10x+ 速度与资源效率对比报告 ===")
                        );
                    }
                    println!("{}", qwen4_json::to_string_pretty(&rep));
                    0
                }
                Err(e) => {
                    ctx.print_error(&format!("初始化失败: {e}"), None);
                    1
                }
            }
        }
        "bench" => {
            let steps: usize = cli_ux::flag_val_any(args, "--steps")
                .and_then(|v| v.parse().ok())
                .unwrap_or(16);
            match Qwen4BareMetalEngine::initialize_with_precision(
                None,
                Some(&hsaco_path),
                threads,
                precision,
                true,
                mtp_draft,
            ) {
                Ok(mut eng) => {
                    println!(
                        "{} 线程数={} (Zen 5 _mm_pause 自旋池) | AVX-512F={} | AVX-512BF16={} | MTP深度={}",
                        ctx.cyan("[裸金属压测]"),
                        eng.pool.num_threads(),
                        eng.isa.avx512f,
                        eng.isa.avx512bf16,
                        eng.mtp_draft_depth
                    );
                    let tel = eng.run_hardware_microbenchmark(steps);
                    println!(
                        "  -> 完成 {} 步融合算子迭代，耗时 {:.2} ms | 折算 40 层 Qwen4-35B-A3B 持续解码吞吐: {}",
                        tel.generated_tokens,
                        tel.decode_ms,
                        ctx.green(&format!("{:.2} tok/s", tel.decode_tok_per_sec))
                    );
                    0
                }
                Err(e) => {
                    ctx.print_error(&format!("初始化失败: {e}"), None);
                    1
                }
            }
        }
        "serve" => {
            let mut cfg = foundry_cli::load_config();
            let model_dir = cli_ux::flag_val_any(args, "--model-dir")
                .map(PathBuf::from)
                .or_else(|| foundry_cli::resolve_effective_primary_model_dir(&cfg));
            let ple_flag = cli_ux::flag_val_any(args, "--ple");
            let ple_path = ple_flag
                .clone()
                .or_else(|| cfg.ple_sidecar_path.clone())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from);
            let host =
                cli_ux::flag_val_any(args, "--host").unwrap_or_else(|| cfg.host.clone());
            let port: u16 = cli_ux::flag_val_any(args, "--port")
                .and_then(|v| v.parse().ok())
                .unwrap_or(cfg.port);
            let idle_timeout: u64 = cli_ux::flag_val_any(args, "--idle-timeout")
                .and_then(|v| v.parse().ok())
                .unwrap_or(cfg.idle_timeout_minutes);
            let open_ui = cli_ux::has_flag_any(args, "--ui");
            let effort = cli_ux::flag_val_any(args, "--effort")
                .and_then(|s| ReasoningEffort::parse(&s).ok())
                .unwrap_or(ReasoningEffort::High);

            let policy = cli_ux::flag_val_any(args, "--npu-policy")
                .or_else(|| Some(cfg.npu_policy.clone()))
                .and_then(|s| NpuRoutingPolicy::parse(&s).ok())
                .unwrap_or(NpuRoutingPolicy::ComplexityCascade);
            let npu_model =
                cli_ux::flag_val_any(args, "--npu-model").unwrap_or_else(|| cfg.npu_model.clone());
            let pmode = match cli_ux::flag_val_any(args, "--npu-pmode").as_deref() {
                Some("auto") | None => NpuPowerMode::auto_from_power_supply(),
                Some(other) => NpuPowerMode::parse(other).unwrap_or(NpuPowerMode::Performance),
            };
            let use_modelscope = cli_ux::has_flag_any(args, "--modelscope");
            let spawn_flm = cli_ux::has_flag_any(args, "--spawn-flm");

            cfg.host = host.clone();
            cfg.port = port;
            cfg.idle_timeout_minutes = idle_timeout;
            cfg.npu_policy = policy.as_str().to_string();
            cfg.npu_model = npu_model.clone();
            if let Some(ref md) = model_dir {
                cfg.primary_model_dir = Some(md.to_string_lossy().into_owned());
            }
            if let Some(ple) = ple_flag {
                cfg.ple_sidecar_path = if ple.is_empty() { None } else { Some(ple) };
            }
            let mmproj_flag = cli_ux::flag_val_any(args, "--mmproj");
            if let Some(mm) = mmproj_flag {
                cfg.mmproj_path = if mm.is_empty() { None } else { Some(mm) };
            }
            let _ = foundry_cli::save_config(&cfg);

            let mut eng = match Qwen4BareMetalEngine::initialize_with_precision_and_ple(
                model_dir.as_deref(),
                ple_path.as_deref(),
                Some(&hsaco_path),
                threads,
                precision,
                skip_vision,
                mtp_draft,
            ) {
                Ok(e) => e,
                Err(err) => {
                    ctx.print_error(&format!("加载主引擎失败: {err}"), None);
                    return 1;
                }
            };
            if let Some(ref mm) = cfg.mmproj_path {
                if !mm.is_empty() {
                    eng.set_mmproj_path(Some(PathBuf::from(mm)));
                }
            }

            let main_resident_gib = if eng.bound.is_some() {
                if eng.gguf.is_some() {
                    13.50
                } else {
                    10.05
                }
            } else {
                0.0
            };
            let flm_cfg = FlmSidecarConfig {
                flm_bin: "flm".into(),
                model_tag: npu_model.clone(),
                local_model_dir: foundry_cli::resolve_local_npu_model_dir(&cfg, &npu_model),
                model_family: None,
                xclbin_folder: None,
                port: flm_port,
                pmode,
                ctx_len: cfg.npu_ctx_len,
                kv_cache_bits: 8,
                use_modelscope,
                think_override: None,
                prefix_slots: Some(4),
                text_only_mode: cfg.npu_text_only,
            };

            let mut scheduler = TriSiliconScheduler::new(
                TriSiliconRouterConfig {
                    policy,
                    default_npu_model: npu_model,
                    fast_npu_model: cfg.fast_npu_model.clone(),
                    fast_complexity_threshold: 22,
                    npu_max_prompt_tokens: cfg.npu_ctx_len.max(4096),
                    complexity_threshold: 45,
                    ..TriSiliconRouterConfig::default()
                },
                Some(flm_cfg),
            );

            if spawn_flm {
                if let Some(sup) = scheduler.sidecar.as_mut() {
                    match sup.ensure_running(main_resident_gib) {
                        Ok(verdict) => ctx.print_ok(&format!("[XDNA 2 NPU] {}", verdict.reason)),
                        Err(err) => ctx.print_warn(&format!(
                            "[XDNA 2 NPU] 旁路未拉起，将自动回落 35B 主引擎: {err}"
                        )),
                    }
                }
            }

            if let Err(e) = server::serve_openai_http(
                &host,
                port,
                idle_timeout,
                open_ui,
                Arc::new(Mutex::new(eng)),
                Arc::new(Mutex::new(scheduler)),
                effort,
            ) {
                ctx.print_error(&format!("HTTP 服务异常退出: {e}"), None);
                return 1;
            }
            0
        }
        other => {
            const TOP_COMMANDS: &[&str] = &[
                "model",
                "ls",
                "ps",
                "server",
                "service",
                "ui",
                "cache",
                "config",
                "status",
                "report",
                "run",
                "chat",
                "complete",
                "transcribe",
                "doctor",
                "inspect-gguf",
                "verify-silicon",
                "npu",
                "bench-10x",
                "bench",
                "serve",
                "completions",
                "help",
                "version",
            ];
            let hint = match cli_ux::suggest_closest(other, TOP_COMMANDS, 2) {
                Some(s) => format!(
                    "是不是想输入 `{} {s}`？运行 `{} --help` 查看全部命令",
                    ctx.bin_name, ctx.bin_name
                ),
                None => format!("运行 `{} --help` 查看全部可用命令", ctx.bin_name),
            };
            ctx.print_error(&format!("未知命令: '{other}'"), Some(&hint));
            2
        }
    }
}

fn run_daemon_loop_from_persisted_config(
    host: &str,
    port: u16,
    idle_timeout_minutes: u64,
    open_ui: bool,
    auto_load_npu: bool,
    precision: qwen4_core::EnginePrecisionConfig,
    hsaco_path: &Path,
    ple_override: Option<&Path>,
) {
    let mut cfg = foundry_cli::load_config();
    let primary_loaded = cfg.loaded_models.iter().any(|x| {
        x.eq_ignore_ascii_case(foundry_cli::PRIMARY_BNB4_MODEL_ID)
            || x.eq_ignore_ascii_case("qwen4-35b-bnb4")
            || x.eq_ignore_ascii_case(foundry_cli::PRIMARY_GGUF_MODEL_ID)
            || x.eq_ignore_ascii_case("qwen4-35b-gguf")
    });
    let model_dir_opt = if primary_loaded {
        foundry_cli::resolve_effective_primary_model_dir(&cfg)
    } else {
        None
    };
    let ple_path = ple_override.map(Path::to_path_buf).or_else(|| {
        cfg.ple_sidecar_path
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    });

    let mut eng = match Qwen4BareMetalEngine::initialize_with_precision_and_ple(
        model_dir_opt.as_deref(),
        ple_path.as_deref(),
        Some(hsaco_path),
        cfg.threads,
        precision,
        cfg.skip_vision,
        cfg.mtp_draft_depth,
    ) {
        Ok(e) => e,
        Err(err) => {
            foundry_cli::append_daemon_log(
                "ERROR",
                "hyperengine::init",
                &format!("初始化引擎失败: {err}"),
            );
            return;
        }
    };
    if let Some(ref mm) = cfg.mmproj_path {
        if !mm.is_empty() {
            eng.set_mmproj_path(Some(PathBuf::from(mm)));
        }
    }

    let policy =
        NpuRoutingPolicy::parse(&cfg.npu_policy).unwrap_or(NpuRoutingPolicy::ComplexityCascade);
    let pmode = match cfg.npu_pmode.as_str() {
        "auto" => NpuPowerMode::auto_from_power_supply(),
        other => NpuPowerMode::parse(other).unwrap_or(NpuPowerMode::Turbo),
    };
    let npu_loaded_tag = cfg
        .loaded_models
        .iter()
        .find_map(|id| {
            foundry_cli::resolve_catalog_model(id)
                .filter(|m| m.device == "npu" && m.task == "chat")
                .map(|m| m.id.to_string())
        })
        .unwrap_or_else(|| cfg.npu_model.clone());
    let local_npu_dir = foundry_cli::resolve_local_npu_model_dir(&cfg, &npu_loaded_tag);
    let local_pkg = local_npu_dir
        .as_deref()
        .and_then(qwen4_hal_npu::inspect_local_q4nx_dir);
    let flm_cfg = FlmSidecarConfig {
        flm_bin: "flm".into(),
        model_tag: npu_loaded_tag.clone(),
        local_model_dir: local_npu_dir,
        model_family: local_pkg.as_ref().map(|p| p.family.clone()),
        xclbin_folder: local_pkg.and_then(|p| p.xclbin_folder),
        port: cfg.flm_port,
        pmode,
        ctx_len: cfg.npu_ctx_len,
        kv_cache_bits: 8,
        use_modelscope: false,
        think_override: None,
        prefix_slots: Some(4),
        text_only_mode: cfg.npu_text_only,
    };
    let scheduler = TriSiliconScheduler::new(
        TriSiliconRouterConfig {
            policy,
            default_npu_model: npu_loaded_tag,
            fast_npu_model: cfg.fast_npu_model.clone(),
            fast_complexity_threshold: 22,
            npu_max_prompt_tokens: cfg.npu_ctx_len.max(4096),
            complexity_threshold: 45,
            ..TriSiliconRouterConfig::default()
        },
        Some(flm_cfg),
    );
    let main_res = if eng.bound.is_some() {
        if eng.gguf.is_some() {
            13.50
        } else {
            10.05
        }
    } else {
        0.0
    };
    let scheduler = Arc::new(Mutex::new(scheduler));
    let flm_already_live = scheduler
        .lock()
        .ok()
        .and_then(|g| g.sidecar.as_ref().map(|s| s.client.is_server_alive()))
        .unwrap_or(false);

    if auto_load_npu {
        // 仅当显式传入 --auto-load-npu / --spawn-flm 时，启动期后台非阻塞预热 FLM NPU 旁路
        let mut bg_wait_client: Option<(qwen4_hal_npu::FlmNpuClient, String)> = None;
        if let Ok(mut guard) = scheduler.lock() {
            if let Some(sup) = guard.sidecar.as_mut() {
                if sup.has_flm_binary() {
                    match sup.spawn_sidecar_if_needed(main_res) {
                        Ok(v) => {
                            bg_wait_client = Some((sup.client.clone(), v.reason));
                        }
                        Err(e) => {
                            foundry_cli::append_daemon_log(
                                "WARN",
                                "hyperengine::npu",
                                &format!("NPU 旁路待命: {e}"),
                            );
                        }
                    }
                }
            }
        }
        if let Some((client, verdict_reason)) = bg_wait_client {
            std::thread::spawn(move || {
                if client.wait_until_ready(std::time::Duration::from_secs(90)) {
                    foundry_cli::append_daemon_log(
                        "INFO",
                        "hyperengine::npu",
                        &format!("XDNA 2 NPU 旁路已就绪 ({verdict_reason})"),
                    );
                } else {
                    foundry_cli::append_daemon_log(
                        "WARN",
                        "hyperengine::npu",
                        "NPU 旁路待命: 等待 FastFlowLM XDNA 2 NPU 服务端就绪超时 (90s)",
                    );
                }
            });
        }
    } else if !flm_already_live {
        // 默认按需加载：守护进程启动时不自动拉起 flm.exe，并清理配置中遗留的 NPU 驻留状态
        let before_len = cfg.loaded_models.len();
        cfg.loaded_models.retain(|x| {
            foundry_cli::resolve_catalog_model(x)
                .map(|m| m.device != "npu")
                .unwrap_or(!x.to_ascii_lowercase().ends_with(":local"))
        });
        if cfg.loaded_models.len() != before_len {
            let _ = foundry_cli::save_config(&cfg);
        }
        foundry_cli::append_daemon_log(
            "INFO",
            "hyperengine::npu",
            "XDNA 2 NPU 旁路待命（启动不自动加载）；请在 Web 控制台点击『加载 NPU』或执行 triforge model load lfm3-1.7b-npu / triforge npu load 按需加载",
        );
    }

    if let Err(err) = server::serve_openai_http(
        host,
        port,
        idle_timeout_minutes,
        open_ui,
        Arc::new(Mutex::new(eng)),
        scheduler,
        ReasoningEffort::High,
    ) {
        foundry_cli::append_daemon_log(
            "ERROR",
            "hyperengine::server",
            &format!("监听 {host}:{port} 异常退出: {err}"),
        );
    }
}

fn run_inspect_gguf(ctx: &cli_ux::CliContext, args: &[String]) -> i32 {
    let mut positional: Option<String> = None;
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a == "--ple" {
            skip_next = true;
            continue;
        }
        if a.starts_with('-') {
            continue;
        }
        positional = Some(a.clone());
        break;
    }
    let Some(target) = positional else {
        ctx.print_error(
            "请指定 GGUF 文件或目录路径",
            Some(&format!(
                "用法: {} inspect-gguf <path_or_dir> [--ple <engram.gguf>] [--header-only] [--json]",
                ctx.bin_name
            )),
        );
        return 2;
    };

    let ple_path = cli_ux::flag_val_any(args, "--ple").map(PathBuf::from);
    let target_path = PathBuf::from(&target);
    let shards = match qwen4_core::discover_gguf_shards(&target_path, ple_path.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            ctx.print_error(&format!("发现 GGUF 分片失败: {e}"), None);
            return 1;
        }
    };
    let gguf = match qwen4_core::MultiShardGguf::open_headers(&shards, false) {
        Ok(g) => g,
        Err(e) => {
            ctx.print_error(&format!("解析 GGUF header 失败: {e}"), None);
            return 1;
        }
    };
    let rep = gguf.build_inspection_report();
    if ctx.json {
        println!("{}", qwen4_json::to_string_pretty(&rep));
        return 0;
    }

    ctx.print_section(
        &format!("GGUF v{} 张量与量化分布勘测", rep.gguf_version),
        Some(&rep.architecture),
    );
    println!("  模型名称   : {}", rep.model_name);
    println!("  分片列表   : {}", rep.shard_files.join(", "));
    println!(
        "  张量总数   : {} | 总载荷体积: {:.3} GiB ({} bytes)",
        rep.total_tensors,
        (rep.total_payload_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        rep.total_payload_bytes
    );

    println!("\n{}", ctx.bold("关键架构元数据:"));
    for (k, v) in &rep.arch_metadata {
        println!("  {k:<42} = {v}");
    }

    println!("\n{}", ctx.bold("按模块类别分布:"));
    for (cat, st) in &rep.categories {
        let gib = (st.total_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        let types: Vec<String> = st
            .by_type
            .iter()
            .map(|(tk, &b)| format!("{tk}:{:.2}G", (b as f64) / (1024.0 * 1024.0 * 1024.0)))
            .collect();
        println!(
            "  {cat:<16} {:>4} 张量 | {:>7.3} GiB | {}",
            st.tensor_count,
            gib,
            types.join(", ")
        );
        for s in &st.sample_names {
            println!("    · {s}");
        }
    }

    println!("\n{}", ctx.bold("按 GGML 量化类型汇总:"));
    for (tk, &(cnt, bytes)) in &rep.by_type {
        println!(
            "  {tk:<10} {:>5} 张量 | {:>7.3} GiB",
            cnt,
            (bytes as f64) / (1024.0 * 1024.0 * 1024.0)
        );
    }

    if !rep.layer_type_summary.is_empty() {
        println!("\n{}", ctx.bold("按层量化类型抽样 (前4 / 中间 / 末2 层):"));
        let keys: Vec<usize> = rep.layer_type_summary.keys().copied().collect();
        for &l in &keys {
            let show = l < 4 || l + 2 >= keys.len() || l == keys.len() / 2 || l == 10 || l == 20 || l == 29;
            if !show {
                continue;
            }
            let tm = &rep.layer_type_summary[&l];
            let desc: Vec<String> = tm
                .iter()
                .map(|(tk, &b)| format!("{tk}:{:.1}M", (b as f64) / (1024.0 * 1024.0)))
                .collect();
            println!("  blk.{l:<2}  {}", desc.join("  "));
        }
    }
    0
}

fn run_doctor(ctx: &cli_ux::CliContext, hsaco_path: &Path, flm_port: u16) -> i32 {
    let mem_res = query_memory_telemetry();
    let pwr = query_power_supply_telemetry();
    let usable_gib = mem_res.as_ref().map(|m| m.total_usable_gib()).unwrap_or(27.8);
    let isa = CpuIsaCapabilities::detect();
    let rocm_res = RocmDriverContext::try_initialize(0);
    let cfg = foundry_cli::load_config();
    let rep = probe_xdna2_environment(flm_port);

    let mut local_q4nx_dirs: Vec<(String, String)> = Vec::new();
    for root in [
        Some(PathBuf::from(&cfg.cache_location)),
        std::env::current_dir().ok().map(|d| d.join("models")),
    ]
    .into_iter()
    .flatten()
    {
        if let Ok(entries) = std::fs::read_dir(&root) {
            for e in entries.flatten() {
                let p = e.path();
                if let Some(pkg) = qwen4_hal_npu::inspect_local_q4nx_dir(&p) {
                    let key = (pkg.served_model_id.clone(), p.display().to_string());
                    if !local_q4nx_dirs.iter().any(|x| x.0 == key.0 && x.1 == key.1) {
                        local_q4nx_dirs.push(key);
                    }
                }
            }
        }
    }

    let candidates = [
        "lfm3:1.7b",
        "qwen3.5:0.8b",
        "qwen3.5:9b",
        "qwen3.6-moe-core:35b-a3b",
    ];

    if ctx.json {
        let mut root = qwen4_json::Map::new();
        let mut mem_obj = qwen4_json::Map::new();
        match &mem_res {
            Ok(mem) => {
                mem_obj.insert("ok".into(), qwen4_json::Value::Bool(true));
                mem_obj.insert(
                    "total_usable_gib".into(),
                    qwen4_json::Value::Float(mem.total_usable_gib()),
                );
                mem_obj.insert(
                    "available_gib".into(),
                    qwen4_json::Value::Float(mem.available_gib()),
                );
                mem_obj.insert(
                    "pagefile_headroom_gib".into(),
                    qwen4_json::Value::Float(mem.pagefile_headroom_gib()),
                );
            }
            Err(e) => {
                mem_obj.insert("ok".into(), qwen4_json::Value::Bool(false));
                mem_obj.insert("error".into(), qwen4_json::Value::String(e.to_string()));
            }
        }
        mem_obj.insert("on_battery".into(), qwen4_json::Value::Bool(pwr.on_battery));
        mem_obj.insert(
            "battery_percent".into(),
            qwen4_json::Value::Int(pwr.battery_percent as i64),
        );
        root.insert("memory_and_power".into(), qwen4_json::Value::Object(mem_obj));

        let mut cpu_obj = qwen4_json::Map::new();
        cpu_obj.insert("avx2_fma".into(), qwen4_json::Value::Bool(isa.avx2_fma));
        cpu_obj.insert("avx512f".into(), qwen4_json::Value::Bool(isa.avx512f));
        cpu_obj.insert("avx512bw".into(), qwen4_json::Value::Bool(isa.avx512bw));
        cpu_obj.insert("avx512vbmi".into(), qwen4_json::Value::Bool(isa.avx512vbmi));
        cpu_obj.insert("avx512vnni".into(), qwen4_json::Value::Bool(isa.avx512vnni));
        cpu_obj.insert("avx512bf16".into(), qwen4_json::Value::Bool(isa.avx512bf16));
        root.insert("cpu_zen5".into(), qwen4_json::Value::Object(cpu_obj));

        let mut gpu_obj = qwen4_json::Map::new();
        gpu_obj.insert(
            "hsaco_path".into(),
            qwen4_json::Value::String(hsaco_path.display().to_string()),
        );
        gpu_obj.insert("hsaco_exists".into(), qwen4_json::Value::Bool(hsaco_path.exists()));
        match rocm_res {
            Ok(mut rctx) => {
                gpu_obj.insert("connected".into(), qwen4_json::Value::Bool(true));
                gpu_obj.insert(
                    "dll_loaded".into(),
                    qwen4_json::Value::String(rctx.identity.dll_loaded.clone()),
                );
                gpu_obj.insert("name".into(), qwen4_json::Value::String(rctx.identity.name.clone()));
                gpu_obj.insert(
                    "arch".into(),
                    qwen4_json::Value::String(rctx.identity.gcn_arch_name.clone()),
                );
                gpu_obj.insert(
                    "compute_units".into(),
                    qwen4_json::Value::Int(rctx.identity.compute_units as i64),
                );
                gpu_obj.insert(
                    "warp_size".into(),
                    qwen4_json::Value::Int(rctx.identity.warp_size as i64),
                );
                if hsaco_path.exists() {
                    match rctx.load_hsaco_kernels(hsaco_path) {
                        Ok(()) => {
                            gpu_obj.insert("hsaco_loaded".into(), qwen4_json::Value::Bool(true));
                            gpu_obj.insert(
                                "nf4_gemv".into(),
                                qwen4_json::Value::Bool(rctx.is_nf4_kernel_ready()),
                            );
                            gpu_obj.insert(
                                "nf4_batched_lds".into(),
                                qwen4_json::Value::Bool(rctx.is_nf4_batched_kernel_ready()),
                            );
                            gpu_obj.insert(
                                "gdn_step".into(),
                                qwen4_json::Value::Bool(rctx.is_gdn_kernel_ready()),
                            );
                            gpu_obj.insert(
                                "wmma_prefill".into(),
                                qwen4_json::Value::Bool(rctx.is_wmma_prefill_ready()),
                            );
                        }
                        Err(e) => {
                            gpu_obj.insert("hsaco_loaded".into(), qwen4_json::Value::Bool(false));
                            gpu_obj.insert("hsaco_error".into(), qwen4_json::Value::String(e));
                        }
                    }
                }
            }
            Err(e) => {
                gpu_obj.insert("connected".into(), qwen4_json::Value::Bool(false));
                gpu_obj.insert("error".into(), qwen4_json::Value::String(e));
            }
        }
        root.insert("igpu_rocm".into(), qwen4_json::Value::Object(gpu_obj));
        root.insert("npu".into(), build_npu_json(&rep, flm_port, usable_gib, &local_q4nx_dirs, &candidates));
        println!("{}", qwen4_json::to_string_pretty(&qwen4_json::Value::Object(root)));
        return 0;
    }

    ctx.print_section(
        "TriForge 三硅异构裸金属诊断 (Zen 5 + Radeon 880M + XDNA 2)",
        Some("doctor"),
    );
    match &mem_res {
        Ok(mem) => {
            println!(
                "  {} 可见 RAM {:.2} GiB | 可用 {:.2} GiB | Pagefile 余量 {:.2} GiB | 供电: {} ({}%)",
                ctx.bold("[1. 内存与供电]"),
                mem.total_usable_gib(),
                mem.available_gib(),
                mem.pagefile_headroom_gib(),
                if pwr.on_battery { "电池" } else { "AC 电源" },
                pwr.battery_percent
            );
            let used = (mem.total_usable_gib() - mem.available_gib()).max(0.0);
            println!(
                "  {}",
                ctx.render_memory_bar(used, 0.0, 0.0, mem.total_usable_gib(), 40)
            );
        }
        Err(e) => println!("  {} 探测失败: {e}", ctx.amber("[1. 内存与供电]")),
    }

    println!(
        "  {} AVX2+FMA={} | AVX-512F={} | AVX-512BW={} | AVX-512VBMI={} | AVX-512VNNI={} | AVX-512BF16={}",
        ctx.bold("[2. Zen 5 CPU]"),
        isa.avx2_fma,
        isa.avx512f,
        isa.avx512bw,
        isa.avx512vbmi,
        isa.avx512vnni,
        isa.avx512bf16
    );

    match rocm_res {
        Ok(mut rctx) => {
            println!(
                "  {} {} {} -> {} (arch={}, CUs={}, WaveSize={})",
                ctx.bold("[3. Radeon 880M]"),
                ctx.badge_live("CONNECTED"),
                rctx.identity.dll_loaded,
                ctx.cyan(&rctx.identity.name),
                rctx.identity.gcn_arch_name,
                rctx.identity.compute_units,
                rctx.identity.warp_size,
            );
            if hsaco_path.exists() {
                match rctx.load_hsaco_kernels(hsaco_path) {
                    Ok(()) => println!(
                        "      HSACO 已加载 ({}) -> nf4_gemv={}, nf4_batched_lds={}, gdn_step={}, wmma_prefill={}",
                        hsaco_path.display(),
                        rctx.is_nf4_kernel_ready(),
                        rctx.is_nf4_batched_kernel_ready(),
                        rctx.is_gdn_kernel_ready(),
                        rctx.is_wmma_prefill_ready()
                    ),
                    Err(e) => println!("      HSACO 加载失败 ({}): {e}", hsaco_path.display()),
                }
            } else {
                println!(
                    "      HSACO 未找到 ({})；运行 hipcc --genco --offload-arch=gfx1150 编译生成",
                    hsaco_path.display()
                );
            }
        }
        Err(msg) => println!("  {} {}", ctx.amber("[3. Radeon 880M]"), msg),
    }

    render_npu_report_human(ctx, &rep, flm_port, usable_gib, &local_q4nx_dirs, &candidates);
    0
}

fn build_npu_json(
    rep: &qwen4_hal_npu::Xdna2ProbeReport,
    flm_port: u16,
    usable_gib: f64,
    local_q4nx_dirs: &[(String, String)],
    candidates: &[&str],
) -> qwen4_json::Value {
    let mut obj = qwen4_json::Map::new();
    obj.insert("device_detected".into(), qwen4_json::Value::Bool(rep.npu_device_detected));
    obj.insert("device_name".into(), qwen4_json::Value::String(rep.npu_device_name.clone()));
    obj.insert(
        "driver_version".into(),
        rep.driver_version
            .clone()
            .map(qwen4_json::Value::String)
            .unwrap_or(qwen4_json::Value::Null),
    );
    obj.insert(
        "driver_meets_min_32_0_203_311".into(),
        qwen4_json::Value::Bool(rep.driver_meets_min_32_0_203_311),
    );
    obj.insert(
        "xrt_direct_available".into(),
        qwen4_json::Value::Bool(rep.xrt_direct_available),
    );
    obj.insert(
        "xrt_kernel_api_ready".into(),
        qwen4_json::Value::Bool(rep.xrt_kernel_api_ready),
    );
    obj.insert(
        "local_xclbin_count".into(),
        qwen4_json::Value::Int(rep.local_xclbin_count as i64),
    );
    obj.insert(
        "qwen4_xclbins".into(),
        qwen4_json::Value::Array(
            rep.qwen4_xclbins
                .iter()
                .map(|m| qwen4_json::Value::String(m.clone()))
                .collect(),
        ),
    );
    obj.insert(
        "flm_binary_path".into(),
        rep.flm_binary_path
            .clone()
            .map(qwen4_json::Value::String)
            .unwrap_or(qwen4_json::Value::Null),
    );
    obj.insert("flm_port".into(), qwen4_json::Value::Int(flm_port as i64));
    obj.insert("sidecar_live".into(), qwen4_json::Value::Bool(rep.sidecar_server_live));
    obj.insert(
        "recommended_pmode".into(),
        qwen4_json::Value::String(rep.recommended_pmode.clone()),
    );
    obj.insert(
        "flm_models_dir".into(),
        qwen4_json::Value::String(rep.flm_models_dir.clone()),
    );
    obj.insert(
        "installed_q4nx_models".into(),
        qwen4_json::Value::Array(
            rep.installed_q4nx_models
                .iter()
                .map(|m| qwen4_json::Value::String(m.clone()))
                .collect(),
        ),
    );
    obj.insert(
        "local_q4nx_packages".into(),
        qwen4_json::Value::Array(
            local_q4nx_dirs
                .iter()
                .map(|(id, p)| {
                    let mut m = qwen4_json::Map::new();
                    m.insert("model_id".into(), qwen4_json::Value::String(id.clone()));
                    m.insert("path".into(), qwen4_json::Value::String(p.clone()));
                    qwen4_json::Value::Object(m)
                })
                .collect(),
        ),
    );
    let mut matrix = Vec::new();
    for candidate in candidates {
        let v = Q4nxMemoryAdmissionGuard::evaluate(candidate, 8192, 8, 10.05, usable_gib, 32.0);
        let mut m = qwen4_json::Map::new();
        m.insert("model".into(), qwen4_json::Value::String((*candidate).to_string()));
        m.insert("admitted".into(), qwen4_json::Value::Bool(v.admitted));
        m.insert("reason".into(), qwen4_json::Value::String(v.reason));
        matrix.push(qwen4_json::Value::Object(m));
    }
    obj.insert("admission_matrix".into(), qwen4_json::Value::Array(matrix));
    qwen4_json::Value::Object(obj)
}

fn render_npu_report_human(
    ctx: &cli_ux::CliContext,
    rep: &qwen4_hal_npu::Xdna2ProbeReport,
    flm_port: u16,
    usable_gib: f64,
    local_q4nx_dirs: &[(String, String)],
    candidates: &[&str],
) {
    let badge = if rep.sidecar_server_live {
        ctx.badge_live("LIVE")
    } else if rep.flm_binary_path.is_some() {
        ctx.badge_cached("STANDBY")
    } else {
        ctx.badge_blocked("MISSING FLM")
    };
    println!(
        "  {} {} 设备={} ({}) | 驱动={} (>=32.0.203.311: {}) | Direct-XRT={} | 端口 {} 在线={} | 功耗={}",
        ctx.bold("[4. XDNA 2 NPU]"),
        badge,
        rep.npu_device_detected,
        rep.npu_device_name,
        rep.driver_version.as_deref().unwrap_or("未检出"),
        rep.driver_meets_min_32_0_203_311,
        rep.xrt_direct_available,
        flm_port,
        rep.sidecar_server_live,
        rep.recommended_pmode
    );
    println!(
        "      FLM 二进制: {} | 默认模型库 ({}): {:?}",
        rep.flm_binary_path.as_deref().unwrap_or("-"),
        rep.flm_models_dir,
        rep.installed_q4nx_models
    );
    if !local_q4nx_dirs.is_empty() {
        let joined: Vec<String> = local_q4nx_dirs
            .iter()
            .map(|(id, p)| format!("{id} -> {p}"))
            .collect();
        println!("      本地 Q4NX 包: {}", joined.join(" | "));
    }
    println!(
        "\n  {}",
        ctx.dim("32.0 GB 统一内存 (35B 主引擎热工作集 10.05 GiB 时) Q4NX 旁路准入矩阵:")
    );
    let mut rows = Vec::new();
    for candidate in candidates {
        let v = Q4nxMemoryAdmissionGuard::evaluate(candidate, 8192, 8, 10.05, usable_gib, 32.0);
        let status = if v.admitted {
            ctx.badge_live("允许共存")
        } else {
            ctx.badge_blocked("内存拦截")
        };
        rows.push(vec![status, (*candidate).to_string(), v.reason]);
    }
    print!(
        "{}",
        ctx.render_table(&["准入状态", "候选 Q4NX 模型", "评估结论"], &rows, &[false, false, false])
    );
}

fn print_npu_report(ctx: &cli_ux::CliContext, flm_port: u16, usable_gib: f64) {
    let cfg = foundry_cli::load_config();
    let rep = probe_xdna2_environment(flm_port);
    let mut local_q4nx_dirs: Vec<(String, String)> = Vec::new();
    for root in [
        Some(PathBuf::from(&cfg.cache_location)),
        std::env::current_dir().ok().map(|d| d.join("models")),
    ]
    .into_iter()
    .flatten()
    {
        if let Ok(entries) = std::fs::read_dir(&root) {
            for e in entries.flatten() {
                let p = e.path();
                if let Some(pkg) = qwen4_hal_npu::inspect_local_q4nx_dir(&p) {
                    let key = (pkg.served_model_id.clone(), p.display().to_string());
                    if !local_q4nx_dirs.iter().any(|x| x.0 == key.0 && x.1 == key.1) {
                        local_q4nx_dirs.push(key);
                    }
                }
            }
        }
    }
    let candidates = [
        "lfm3:1.7b",
        "qwen3.5:0.8b",
        "qwen3.5:9b",
        "qwen3.6-moe-core:35b-a3b",
    ];
    if ctx.json {
        println!(
            "{}",
            qwen4_json::to_string_pretty(&build_npu_json(
                &rep,
                flm_port,
                usable_gib,
                &local_q4nx_dirs,
                &candidates,
            ))
        );
        return;
    }
    ctx.print_section("AMD XDNA 2 NPU 旁路诊断报告", Some(&format!("port :{flm_port}")));
    render_npu_report_human(ctx, &rep, flm_port, usable_gib, &local_q4nx_dirs, &candidates);
}

fn run_npu_subcommand(ctx: &cli_ux::CliContext, sub_args: &[String], flm_port: u16) -> i32 {
    let Some((verb_idx, verb_str)) = sub_args
        .iter()
        .enumerate()
        .find(|(_, a)| !a.starts_with('-'))
    else {
        cli_ux::print_subcommand_help(ctx, "npu");
        return 0;
    };
    let rest = strip_first_token(sub_args, verb_idx);
    match verb_str.as_str() {
        "status" => {
            let usable = query_memory_telemetry()
                .map(|m| m.total_usable_gib())
                .unwrap_or(27.8);
            print_npu_report(ctx, flm_port, usable);
            0
        }
        "load" | "start" => foundry_cli::handle_npu_lifecycle(ctx, "load", &rest),
        "stop" | "unload" => foundry_cli::handle_npu_lifecycle(ctx, "stop", &rest),
        "pull" => {
            let Some(tag) = rest.iter().find(|a| !a.starts_with('-')).cloned() else {
                ctx.print_error(
                    "请指定要拉取的 Q4NX 模型标签",
                    Some(&format!("例如: {} npu pull lfm3:1.7b", ctx.bin_name)),
                );
                return 2;
            };
            let use_ms = cli_ux::has_flag_any(&rest, "--modelscope");
            let sup = FlmSidecarSupervisor::new(FlmSidecarConfig {
                use_modelscope: use_ms,
                port: flm_port,
                ..FlmSidecarConfig::default()
            });
            let spin = cli_ux::SpinnerGuard::start(ctx, &format!("正在拉取 Q4NX 模型 {tag}..."));
            match sup.pull_model(&tag) {
                Ok(()) => {
                    spin.finish_ok(&format!("已成功拉取 Q4NX 模型: {tag}"));
                    if ctx.json {
                        let mut obj = qwen4_json::Map::new();
                        obj.insert("ok".into(), qwen4_json::Value::Bool(true));
                        obj.insert("tag".into(), qwen4_json::Value::String(tag));
                        println!("{}", qwen4_json::to_string_pretty(&qwen4_json::Value::Object(obj)));
                    }
                    0
                }
                Err(e) => {
                    spin.finish_err(&format!("拉取失败: {e}"));
                    1
                }
            }
        }
        "route-test" => {
            let Some(prompt) = rest.iter().find(|a| !a.starts_with('-')).cloned() else {
                ctx.print_error(
                    "请提供要测试路由决策的提示词",
                    Some(&format!(
                        "用法: {} npu route-test \"你的提示词\" [--effort low|high] [--battery]",
                        ctx.bin_name
                    )),
                );
                return 2;
            };
            let effort = cli_ux::flag_val_any(sub_args, "--effort")
                .and_then(|s| ReasoningEffort::parse(&s).ok())
                .unwrap_or(ReasoningEffort::Low);
            let on_bat = cli_ux::has_flag_any(sub_args, "--battery");
            let sched = TriSiliconScheduler::new(TriSiliconRouterConfig::default(), None);
            let dec = sched.simulate_route_offline(&prompt, effort, on_bat);
            if ctx.json {
                println!("{}", qwen4_json::to_string_pretty(&dec));
            } else {
                ctx.print_section("三硅离线路由预判 (route-test)", None);
                println!("{}", qwen4_json::to_string_pretty(&dec));
            }
            0
        }
        other => {
            const VERBS: &[&str] = &[
                "status",
                "load",
                "start",
                "stop",
                "unload",
                "pull",
                "route-test",
            ];
            let hint = cli_ux::suggest_closest(other, VERBS, 2)
                .map(|s| {
                    format!(
                        "是不是想输入 `{} npu {s}`？运行 `{} npu --help` 查看帮助",
                        ctx.bin_name, ctx.bin_name
                    )
                })
                .unwrap_or_else(|| format!("运行 `{} npu --help` 查看可用子命令", ctx.bin_name));
            ctx.print_error(&format!("未知 `npu` 子命令: '{other}'"), Some(&hint));
            2
        }
    }
}

fn resolve_default_hsaco_path(explicit: Option<String>) -> PathBuf {
    if let Some(p) = explicit {
        return PathBuf::from(p);
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            candidates.push(exe_dir.join("runtime").join("rocm").join("gfx1150_qwen4.hsaco"));
            candidates.push(exe_dir.join("kernels").join("gfx1150_qwen4.hsaco"));
            for anc in exe_dir.ancestors().skip(1).take(4) {
                candidates.push(anc.join("runtime").join("rocm").join("gfx1150_qwen4.hsaco"));
                candidates.push(anc.join("kernels").join("gfx1150_qwen4.hsaco"));
            }
        }
    }
    if let Ok(cwd) = env::current_dir() {
        candidates.push(cwd.join("runtime").join("rocm").join("gfx1150_qwen4.hsaco"));
        candidates.push(cwd.join("kernels").join("gfx1150_qwen4.hsaco"));
    }
    for cand in candidates {
        if cand.is_file() {
            return cand;
        }
    }
    PathBuf::from("kernels/gfx1150_qwen4.hsaco")
}

fn cosine_and_max_err(a: &[f32], b: &[f32]) -> (f64, f32) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_err = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        let d = (x - y).abs();
        if d > max_err {
            max_err = d;
        }
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    (cos, max_err)
}

fn run_verify_silicon(hsaco_path: &Path, model_dir: &Path, flm_port: u16, threads: usize) {
    use qwen4_core::model::GdnRecurrentState;
    use qwen4_core::{
        spawn_npu_draft_feeder, AsyncNvmeEngramEngine, CrossSiliconDraftRingBuffer,
        MultiShardSafetensors, SimpleTiktokenBpe,
    };
    use qwen4_hal_npu::FlmNpuClient;
    use qwen4_kernels_zen5::{
        nf4_double_dequant_gemv, nf4_w4a8_batched_gemm, q4_0_batched_gemm,
        quantize_activations_even_odd_w4a8, CompactQ4Matrix, Nf4QuantStateView, QuantActBlock64,
        Zen5SpinPool,
    };
    use std::time::{Duration, Instant};

    println!("=== TriForge 三硅实机联合核验 (Radeon 880M HSACO + 35B ViT/Engram + XDNA 2 SPSC 草稿环) ===");

    // -------------------------------------------------------------------------
    // A. Radeon 880M (gfx1150) .hsaco 实机计算与数值精度核验
    // -------------------------------------------------------------------------
    println!("\n[A. Radeon 880M (gfx1150) .hsaco GPU 算子实测]");
    match RocmDriverContext::try_initialize(0) {
        Ok(mut ctx) => {
            println!(
                "  设备: {} | DLL={} | arch={} | CUs={} | WaveSize={}",
                ctx.identity.name,
                ctx.identity.dll_loaded,
                ctx.identity.gcn_arch_name,
                ctx.identity.compute_units,
                ctx.identity.warp_size
            );
            match ctx.load_hsaco_kernels(hsaco_path) {
                Ok(()) => {
                    println!(
                        "  HSACO 已绑定 ({}) -> nf4_gemv={}, nf4_batched_lds={}, gdn_step={}, wmma_prefill={}",
                        hsaco_path.display(),
                        ctx.is_nf4_kernel_ready(),
                        ctx.is_nf4_batched_kernel_ready(),
                        ctx.is_gdn_kernel_ready(),
                        ctx.is_wmma_prefill_ready()
                    );
                    let out_rows = 1024usize;
                    let in_cols = 2048usize;
                    let nested_bs = 256usize;
                    let nblk = (out_rows * in_cols) / 64;
                    let mut packed_nf4 = vec![0u8; (out_rows * in_cols) / 2];
                    for (i, b) in packed_nf4.iter_mut().enumerate() {
                        *b = ((((i * 7 + 3) & 0x0f) << 4) | ((i * 11 + 5) & 0x0f)) as u8;
                    }
                    let mut q_abs = vec![0u8; nblk];
                    for (i, q) in q_abs.iter_mut().enumerate() {
                        *q = ((i * 13 + 9) & 0xff) as u8;
                    }
                    let mut nested_code = [0.0f32; 256];
                    for i in 0..256 {
                        nested_code[i] = ((i as f32) - 127.5) / 128.0;
                    }
                    let nested_abs = vec![0.18f32; (nblk + nested_bs - 1) / nested_bs];
                    let nested_off = 0.25f32;

                    let view = Nf4QuantStateView {
                        packed_weights: &packed_nf4,
                        q_absmax_u8: Some(&q_abs),
                        raw_absmax_f32: None,
                        nested_code: &nested_code,
                        nested_absmax: &nested_abs,
                        nested_offset: nested_off,
                        blocksize: 64,
                        nested_blocksize: nested_bs,
                        out_rows,
                        in_cols,
                    };

                    let pool = Zen5SpinPool::new(threads, true);
                    let mut staging = ctx
                        .alloc_nf4_staging(2 * 1024 * 1024, 4096)
                        .expect("alloc UMA staging");

                    // 1) 单专家 NF4 GEMV (Wave32)
                    let mut x1 = vec![0.0f32; in_cols];
                    for (i, v) in x1.iter_mut().enumerate() {
                        *v = ((i % 97) as f32 - 48.0) * 0.025;
                    }
                    let mut y_cpu1 = vec![0.0f32; out_rows];
                    let t_c1 = Instant::now();
                    nf4_double_dequant_gemv(&view, &x1, &mut y_cpu1, &pool);
                    let cpu1_ms = t_c1.elapsed().as_secs_f64() * 1000.0;

                    let mut y_gpu1 = vec![0.0f32; out_rows];
                    // 先预热 1 次消除 HIP 首次 dispatch 编译/页锁定抖动
                    let _ = ctx.execute_nf4_gemv_f32(
                        &mut staging,
                        &packed_nf4,
                        &q_abs,
                        &nested_code,
                        &nested_abs,
                        nested_off,
                        &x1,
                        &mut y_gpu1,
                        out_rows,
                        in_cols,
                        nested_bs,
                    );
                    let t_g1 = Instant::now();
                    let g1_res = ctx.execute_nf4_gemv_f32(
                        &mut staging,
                        &packed_nf4,
                        &q_abs,
                        &nested_code,
                        &nested_abs,
                        nested_off,
                        &x1,
                        &mut y_gpu1,
                        out_rows,
                        in_cols,
                        nested_bs,
                    );
                    let gpu1_ms = t_g1.elapsed().as_secs_f64() * 1000.0;
                    match g1_res {
                        Ok(()) => {
                            let (cos1, err1) = cosine_and_max_err(&y_gpu1, &y_cpu1);
                            println!(
                                "  1) nf4_gemv_wave32 [{}x{}]: cosine={:.6}, max_abs_err={:.4}, GPU={:.3} ms vs Zen5={:.3} ms",
                                out_rows, in_cols, cos1, err1, gpu1_ms, cpu1_ms
                            );
                        }
                        Err(e) => println!("  1) nf4_gemv_wave32 执行失败: {e}"),
                    }

                    // 2) 32-Token LDS 批量 W4A8 sdot4 GEMM (batch=1, 8, 16, 32)
                    let h_blks = in_cols / 64;
                    for &batch in &[1usize, 8, 16, 32] {
                        let mut x_batch = vec![0.0f32; batch * in_cols];
                        for t in 0..batch {
                            for i in 0..in_cols {
                                x_batch[t * in_cols + i] =
                                    (((i + t * 17) % 113) as f32 - 56.0) * 0.02;
                            }
                        }
                        let mut qx = vec![QuantActBlock64::default(); batch * h_blks];
                        for t in 0..batch {
                            quantize_activations_even_odd_w4a8(
                                &x_batch[t * in_cols..(t + 1) * in_cols],
                                &mut qx[t * h_blks..(t + 1) * h_blks],
                            );
                        }
                        let mut y_cpu_b = vec![0.0f32; batch * out_rows];
                        let t_cb = Instant::now();
                        nf4_w4a8_batched_gemm(&view, &qx, batch, &mut y_cpu_b, &pool);
                        let cpu_b_ms = t_cb.elapsed().as_secs_f64() * 1000.0;

                        let mut y_gpu_b = vec![0.0f32; batch * out_rows];
                        if batch == 1 {
                            let _ = ctx.execute_nf4_batched_gemm_f32(
                                &mut staging,
                                &packed_nf4,
                                &q_abs,
                                &nested_code,
                                &nested_abs,
                                nested_off,
                                &x_batch,
                                &mut y_gpu_b,
                                batch,
                                out_rows,
                                in_cols,
                                nested_bs,
                            );
                        }
                        let t_gb = Instant::now();
                        let gb_res = ctx.execute_nf4_batched_gemm_f32(
                            &mut staging,
                            &packed_nf4,
                            &q_abs,
                            &nested_code,
                            &nested_abs,
                            nested_off,
                            &x_batch,
                            &mut y_gpu_b,
                            batch,
                            out_rows,
                            in_cols,
                            nested_bs,
                        );
                        let gpu_b_ms = t_gb.elapsed().as_secs_f64() * 1000.0;
                        match gb_res {
                            Ok(()) => {
                                let (cos_b, err_b) = cosine_and_max_err(&y_gpu_b, &y_cpu_b);
                                println!(
                                    "  2) nf4_batched_gemm_lds (batch={:>2}): cosine={:.6}, max_abs_err={:.4}, GPU={:.3} ms vs Zen5={:.3} ms",
                                    batch, cos_b, err_b, gpu_b_ms, cpu_b_ms
                                );
                            }
                            Err(e) => println!("  2) nf4_batched_gemm_lds (batch={batch}) 执行失败: {e}"),
                        }
                    }

                    // 3) Gated DeltaNet 循环核 (32 V-heads x 128 x 128, 2 步非零态校验修复后的 alpha * sk_dot!)
                    let mut gdn_cpu = GdnRecurrentState::new(32, 128);
                    let mut gdn_gpu_state = vec![0u16; 32 * 128 * 128];
                    let q_f32: Vec<f32> = (0..16 * 128).map(|i| ((i % 41) as f32 - 20.0) * 0.03).collect();
                    let k_f32: Vec<f32> = (0..16 * 128).map(|i| ((i % 37) as f32 - 18.0) * 0.03).collect();
                    let v_f32: Vec<f32> = (0..32 * 128).map(|i| ((i % 53) as f32 - 26.0) * 0.03).collect();
                    let alpha_f32 = vec![0.92f32; 32];
                    let beta_f32 = vec![0.08f32; 32];
                    let gate_f32: Vec<f32> = (0..32 * 128).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();

                    let mut out_cpu = vec![0.0f32; 32 * 128];
                    gdn_cpu.step_zen5(&q_f32, &k_f32, &v_f32, &alpha_f32, &beta_f32, &gate_f32, None, 1e-6, false, false, &mut out_cpu, &pool);
                    let t_gc = Instant::now();
                    gdn_cpu.step_zen5(&q_f32, &k_f32, &v_f32, &alpha_f32, &beta_f32, &gate_f32, None, 1e-6, false, false, &mut out_cpu, &pool);
                    let gdn_cpu_ms = t_gc.elapsed().as_secs_f64() * 1000.0;

                    let mut out_gpu = vec![0.0f32; 32 * 128];
                    let _ = ctx.execute_gdn_recurrent_step_f32(
                        &mut gdn_gpu_state, &q_f32, &k_f32, &v_f32, &alpha_f32, &beta_f32, &gate_f32, &mut out_gpu,
                    );
                    let t_gg = Instant::now();
                    let gg_res = ctx.execute_gdn_recurrent_step_f32(
                        &mut gdn_gpu_state, &q_f32, &k_f32, &v_f32, &alpha_f32, &beta_f32, &gate_f32, &mut out_gpu,
                    );
                    let gdn_gpu_ms = t_gg.elapsed().as_secs_f64() * 1000.0;
                    match gg_res {
                        Ok(()) => {
                            let (cos_g, err_g) = cosine_and_max_err(&out_gpu, &out_cpu);
                            println!(
                                "  3) gdn_recurrent_step [32x128x128, 2-step nonzero BF16]: cosine={:.6}, max_abs_err={:.4}, GPU={:.3} ms vs Zen5={:.3} ms",
                                cos_g, err_g, gdn_gpu_ms, gdn_cpu_ms
                            );
                        }
                        Err(e) => println!("  3) gdn_recurrent_step 执行失败: {e}"),
                    }

                    // 4) 原生 RDNA 3.5 v_wmma_i32_16x16x16_iu8 + hipHostRegister 零拷贝长 Prefill (B=16, 32, 64, 128)
                    if ctx.is_wmma_prefill_ready() {
                        println!("\n  [4. RDNA 3.5 WMMA INT8 Prefill + hipHostRegister 零拷贝实测]");
                        let mut p_arena = ctx.alloc_prefill_arena(128, 2048, 8 * 1024 * 1024).expect("alloc prefill arena");
                        let zc_pk = ctx.register_zero_copy_view(&packed_nf4);
                        let zc_qa = ctx.register_zero_copy_view(&q_abs);
                        let zc_nc = ctx.register_zero_copy_view(unsafe {
                            std::slice::from_raw_parts(nested_code.as_ptr() as *const u8, 256 * 4)
                        });
                        let zc_na = ctx.register_zero_copy_view(unsafe {
                            std::slice::from_raw_parts(nested_abs.as_ptr() as *const u8, nested_abs.len() * 4)
                        });
                        match (zc_pk, zc_qa, zc_nc, zc_na) {
                            (Ok(dpk), Ok(dqa), Ok(dnc), Ok(dna)) => {
                                println!("    hipHostRegister(NF4) 成功: 零权重拷贝!");
                                for &batch in &[16usize, 32, 64, 128] {
                                    let x_b: Vec<f32> = (0..batch * in_cols).map(|i| (((i * 7 + 3) % 113) as f32 - 56.0) * 0.02).collect();
                                    let mut qx = vec![QuantActBlock64::default(); batch * h_blks];
                                    for t in 0..batch {
                                        quantize_activations_even_odd_w4a8(&x_b[t * in_cols..(t + 1) * in_cols], &mut qx[t * h_blks..(t + 1) * h_blks]);
                                    }
                                    let mut y_cpu = vec![0.0f32; batch * out_rows];
                                    nf4_w4a8_batched_gemm(&view, &qx, batch, &mut y_cpu, &pool);
                                    let tc = Instant::now();
                                    nf4_w4a8_batched_gemm(&view, &qx, batch, &mut y_cpu, &pool);
                                    let cpu_ms = tc.elapsed().as_secs_f64() * 1000.0;

                                    let mut y_gpu = vec![0.0f32; batch * out_rows];
                                    let _ = ctx.stage_wmma_activations(&mut p_arena, &x_b, batch, in_cols);
                                    unsafe {
                                        let _ = ctx.launch_nf4_wmma_prefill_async(
                                            dpk.dev_ptr, dqa.dev_ptr, dnc.dev_ptr, dna.dev_ptr, nested_off,
                                            &p_arena, 0, out_rows as u32, in_cols as u32, nested_bs.trailing_zeros(), batch as u32,
                                        );
                                    }
                                    let _ = ctx.synchronize();
                                    let tg = Instant::now();
                                    let _ = ctx.stage_wmma_activations(&mut p_arena, &x_b, batch, in_cols);
                                    unsafe {
                                        let _ = ctx.launch_nf4_wmma_prefill_async(
                                            dpk.dev_ptr, dqa.dev_ptr, dnc.dev_ptr, dna.dev_ptr, nested_off,
                                            &p_arena, 0, out_rows as u32, in_cols as u32, nested_bs.trailing_zeros(), batch as u32,
                                        );
                                    }
                                    let _ = ctx.synchronize();
                                    let _ = p_arena.read_y_slot(0, &mut y_gpu);
                                    let gpu_ms = tg.elapsed().as_secs_f64() * 1000.0;
                                    let (cos_w, err_w) = cosine_and_max_err(&y_gpu, &y_cpu);
                                    println!(
                                        "    4A) nf4_wmma_prefill [1024x2048, B={batch:>2}]: cosine={cos_w:.6}, max_err={err_w:.4}, GPU={gpu_ms:.3} ms vs Zen5={cpu_ms:.3} ms ({:.2}x)",
                                        cpu_ms / gpu_ms.max(1e-6)
                                    );
                                }
                            }
                            (r0, r1, r2, r3) => println!(
                                "    hipHostRegister(NF4) 失败: {:?}/{:?}/{:?}/{:?}",
                                r0.err(), r1.err(), r2.err(), r3.err()
                            ),
                        }

                        // 4B) CompactQ4Matrix WMMA [8192x2048] & [12288x2048] zero-copy vs Zen 5
                        for &(q_rows, label) in &[(8192usize, "QSA q_proj"), (12288usize, "GDN qkv_z")] {
                            let mut raw_bf16 = vec![0u8; q_rows * in_cols * 2];
                            for i in 0..(q_rows * in_cols) {
                                let v = (((i * 13 + 7) % 97) as f32 - 48.0) * 0.015;
                                let b = (v.to_bits() >> 16) as u16;
                                raw_bf16[i * 2] = (b & 0xff) as u8;
                                raw_bf16[i * 2 + 1] = (b >> 8) as u8;
                            }
                            let q4 = CompactQ4Matrix::from_bf16_le_bytes_par(&raw_bf16, q_rows, in_cols, &pool);
                            let zc_q4 = ctx.register_zero_copy_view(&q4.panel_data);
                            let pers_q4 = if zc_q4.is_err() {
                                ctx.alloc_zero_copy_buffer(q4.panel_data.len()).ok().map(|(hp, dp)| {
                                    unsafe { std::ptr::copy_nonoverlapping(q4.panel_data.as_ptr(), hp, q4.panel_data.len()); }
                                    (hp, dp)
                                })
                            } else {
                                None
                            };
                            let dev_panel_opt = zc_q4.as_ref().ok().map(|v| v.dev_ptr).or_else(|| pers_q4.as_ref().map(|x| x.1));
                            let mode = if zc_q4.is_ok() { "hipHostRegister" } else { "hipHostMalloc" };
                            if let Some(dev_panel) = dev_panel_opt {
                                for &batch in &[16usize, 32, 64, 128] {
                                    let x_b: Vec<f32> = (0..batch * in_cols).map(|i| (((i * 11 + 5) % 89) as f32 - 44.0) * 0.02).collect();
                                    let mut qx = vec![QuantActBlock64::default(); batch * h_blks];
                                    for t in 0..batch {
                                        quantize_activations_even_odd_w4a8(&x_b[t * in_cols..(t + 1) * in_cols], &mut qx[t * h_blks..(t + 1) * h_blks]);
                                    }
                                    let mut y_cpu = vec![0.0f32; batch * q_rows];
                                    q4_0_batched_gemm(&q4, &qx, batch, &mut y_cpu, &pool);
                                    let tc = Instant::now();
                                    q4_0_batched_gemm(&q4, &qx, batch, &mut y_cpu, &pool);
                                    let cpu_ms = tc.elapsed().as_secs_f64() * 1000.0;

                                    let mut y_gpu = vec![0.0f32; batch * q_rows];
                                    let _ = ctx.stage_wmma_activations(&mut p_arena, &x_b, batch, in_cols);
                                    unsafe {
                                        let _ = ctx.launch_q4_dense_wmma_prefill_async(
                                            dev_panel, &p_arena, 0, q_rows as u32, in_cols as u32,
                                            q4.panel_bytes as u32, q4.scales_bytes as u32, batch as u32,
                                        );
                                    }
                                    let _ = ctx.synchronize();
                                    let tg_e2e = Instant::now();
                                    let _ = ctx.stage_wmma_activations(&mut p_arena, &x_b, batch, in_cols);
                                    let tg_kern = Instant::now();
                                    unsafe {
                                        let _ = ctx.launch_q4_dense_wmma_prefill_async(
                                            dev_panel, &p_arena, 0, q_rows as u32, in_cols as u32,
                                            q4.panel_bytes as u32, q4.scales_bytes as u32, batch as u32,
                                        );
                                    }
                                    let _ = ctx.synchronize();
                                    let kern_ms = tg_kern.elapsed().as_secs_f64() * 1000.0;
                                    let _ = p_arena.read_y_slot(0, &mut y_gpu);
                                    let gpu_ms = tg_e2e.elapsed().as_secs_f64() * 1000.0;
                                    let (cos_w, err_w) = cosine_and_max_err(&y_gpu, &y_cpu);
                                    println!(
                                        "    4B) q4_wmma [{label} {q_rows}x{in_cols}, B={batch:>2}, {mode}]: cosine={cos_w:.6}, max_err={err_w:.4}, GPU_kern={kern_ms:.3} ms, GPU_e2e={gpu_ms:.3} ms vs Zen5={cpu_ms:.3} ms (kern {:.2}x / e2e {:.2}x)",
                                        cpu_ms / kern_ms.max(1e-6),
                                        cpu_ms / gpu_ms.max(1e-6)
                                    );
                                    if q_rows == 8192 && batch == 64 && p_arena.y_cap >= 4 * batch * q_rows * 4 {
                                        let slot_b = batch * q_rows * 4;
                                        let ta = Instant::now();
                                        for k in 0..4usize {
                                            unsafe {
                                                let _ = ctx.launch_q4_dense_wmma_prefill_async(
                                                    dev_panel, &p_arena, k * slot_b, q_rows as u32, in_cols as u32,
                                                    q4.panel_bytes as u32, q4.scales_bytes as u32, batch as u32,
                                                );
                                            }
                                        }
                                        let _ = ctx.synchronize();
                                        let ms4 = ta.elapsed().as_secs_f64() * 1000.0;
                                        println!(
                                            "    4B+) q4_wmma_async_4x [8192x2048, B=64, 4-launch/1-sync]: total={ms4:.3} ms ({:.3} ms/launch)",
                                            ms4 / 4.0
                                        );
                                    }
                                }
                            }
                            if let Some((hp, _)) = pers_q4 {
                                ctx.free_zero_copy_buffer(hp);
                            }
                        }

                        // 4C) 异步多发射单同步测试 (4x launch into distinct y_slots, 1 hipStreamSynchronize)
                        if let (Ok(dpk), Ok(dqa), Ok(dnc), Ok(dna)) = (
                            ctx.register_zero_copy_view(&packed_nf4),
                            ctx.register_zero_copy_view(&q_abs),
                            ctx.register_zero_copy_view(unsafe { std::slice::from_raw_parts(nested_code.as_ptr() as *const u8, 256 * 4) }),
                            ctx.register_zero_copy_view(unsafe { std::slice::from_raw_parts(nested_abs.as_ptr() as *const u8, nested_abs.len() * 4) }),
                        ) {
                            let batch = 32usize;
                            let x_b: Vec<f32> = (0..batch * in_cols).map(|i| (((i * 7 + 3) % 113) as f32 - 56.0) * 0.02).collect();
                            let _ = ctx.stage_wmma_activations(&mut p_arena, &x_b, batch, in_cols);
                            let slot_bytes = batch * out_rows * 4;
                            let tg = Instant::now();
                            for k in 0..4usize {
                                unsafe {
                                    let _ = ctx.launch_nf4_wmma_prefill_async(
                                        dpk.dev_ptr, dqa.dev_ptr, dnc.dev_ptr, dna.dev_ptr, nested_off,
                                        &p_arena, k * slot_bytes, out_rows as u32, in_cols as u32, nested_bs.trailing_zeros(), batch as u32,
                                    );
                                }
                            }
                            let _ = ctx.synchronize();
                            let total_ms = tg.elapsed().as_secs_f64() * 1000.0;
                            println!("    4C) wmma_async_multi_slot (B=32, 4-launch/1-sync): total={total_ms:.3} ms ({:.3} ms/launch)", total_ms / 4.0);
                        }

                        // 4D) 统一内存 CPU / GPU 独立与并发聚合读带宽探针
                        println!("\n    4D) 统一内存 CPU / GPU 独立与并发聚合读带宽探针:");
                        let bw_rows = 32_768usize;
                        let bw_cols = 2048usize;
                        let bw_h_blks = bw_cols / 64;
                        let mut raw_bw = vec![0u8; bw_rows * bw_cols * 2];
                        for (i, chunk) in raw_bw.chunks_exact_mut(2).enumerate() {
                            let v = (((i * 13 + 7) % 97) as f32 - 48.0) * 0.015;
                            let b = (v.to_bits() >> 16) as u16;
                            chunk[0] = (b & 0xff) as u8;
                            chunk[1] = (b >> 8) as u8;
                        }
                        let mat_cpu = CompactQ4Matrix::from_bf16_le_bytes_par(&raw_bw, bw_rows, bw_cols, &pool);
                        drop(raw_bw);
                        let mat_gpu = CompactQ4Matrix {
                            rows: mat_cpu.rows,
                            cols: mat_cpu.cols,
                            panel_bytes: mat_cpu.panel_bytes,
                            scales_bytes: mat_cpu.scales_bytes,
                            panel_data: mat_cpu.panel_data.clone(),
                        };
                        let mat_bytes = mat_cpu.panel_data.len();

                        // Raw CPU streaming read (128 MiB)
                        let raw_words = (128 * 1024 * 1024) / 8;
                        let raw_stream: Vec<u64> = (0..raw_words).map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();
                        let mut raw_samples = [0.0f64; 5];
                        for iter in 0..6usize {
                            let t0 = Instant::now();
                            let acc = std::sync::atomic::AtomicU64::new(0);
                            let raw_ptr = raw_stream.as_ptr() as usize;
                            pool.parallel_for(raw_words, |s, e| {
                                let p = raw_ptr as *const u64;
                                let mut local = 0u64;
                                for i in s..e {
                                    unsafe { local = local.wrapping_add(*p.add(i)); }
                                }
                                acc.fetch_add(std::hint::black_box(local), std::sync::atomic::Ordering::Relaxed);
                            });
                            std::hint::black_box(acc.load(std::sync::atomic::Ordering::Relaxed));
                            let ms = t0.elapsed().as_secs_f64() * 1000.0;
                            if iter > 0 { raw_samples[iter - 1] = ms; }
                        }
                        raw_samples.sort_by(|a, b| a.total_cmp(b));
                        let cpu_raw_ms = raw_samples[2];
                        let cpu_raw_gbps = (128.0 * 1024.0 * 1024.0 / 1e9) / (cpu_raw_ms / 1000.0);
                        drop(raw_stream);

                        let zc_bw = ctx.register_zero_copy_view(&mat_gpu.panel_data);
                        match zc_bw {
                            Ok(dev_bw) => {
                                let x_cpu: Vec<f32> = (0..bw_cols).map(|i| ((i % 89) as f32 - 44.0) * 0.02).collect();
                                let mut qx_cpu = vec![QuantActBlock64::default(); bw_h_blks];
                                quantize_activations_even_odd_w4a8(&x_cpu, &mut qx_cpu);
                                let mut y_cpu = vec![0.0f32; bw_rows];

                                let batch_gpu = 16usize;
                                let x_gpu: Vec<f32> = (0..batch_gpu * bw_cols).map(|i| (((i * 7 + 3) % 89) as f32 - 44.0) * 0.02).collect();
                                let _ = ctx.stage_wmma_activations(&mut p_arena, &x_gpu, batch_gpu, bw_cols);

                                const CPU_PASSES: usize = 4;
                                const GPU_LAUNCHES: usize = 2;
                                let cpu_bytes = (CPU_PASSES * mat_bytes) as f64;
                                let gpu_bytes = (GPU_LAUNCHES * mat_bytes) as f64;

                                let mut cpu_q4_samples = [0.0f64; 5];
                                let mut gpu_q4_samples = [0.0f64; 5];
                                let mut conc_samples = [0.0f64; 5];
                                for iter in 0..6usize {
                                    let tc = Instant::now();
                                    for _ in 0..CPU_PASSES {
                                        q4_0_batched_gemm(&mat_cpu, &qx_cpu, 1, &mut y_cpu, &pool);
                                    }
                                    let cm = tc.elapsed().as_secs_f64() * 1000.0;

                                    let tg = Instant::now();
                                    for k in 0..GPU_LAUNCHES {
                                        let slot_off = k * batch_gpu * bw_rows * 4;
                                        unsafe {
                                            let _ = ctx.launch_q4_dense_wmma_prefill_async(
                                                dev_bw.dev_ptr, &p_arena, slot_off,
                                                bw_rows as u32, bw_cols as u32,
                                                mat_gpu.panel_bytes as u32, mat_gpu.scales_bytes as u32,
                                                batch_gpu as u32,
                                            );
                                        }
                                    }
                                    let _ = ctx.synchronize();
                                    let gm = tg.elapsed().as_secs_f64() * 1000.0;

                                    let tboth = Instant::now();
                                    for k in 0..GPU_LAUNCHES {
                                        let slot_off = k * batch_gpu * bw_rows * 4;
                                        unsafe {
                                            let _ = ctx.launch_q4_dense_wmma_prefill_async(
                                                dev_bw.dev_ptr, &p_arena, slot_off,
                                                bw_rows as u32, bw_cols as u32,
                                                mat_gpu.panel_bytes as u32, mat_gpu.scales_bytes as u32,
                                                batch_gpu as u32,
                                            );
                                        }
                                    }
                                    ctx.flush_stream();
                                    for _ in 0..CPU_PASSES {
                                        q4_0_batched_gemm(&mat_cpu, &qx_cpu, 1, &mut y_cpu, &pool);
                                    }
                                    let _ = ctx.synchronize();
                                    let bm = tboth.elapsed().as_secs_f64() * 1000.0;

                                    if iter > 0 {
                                        cpu_q4_samples[iter - 1] = cm;
                                        gpu_q4_samples[iter - 1] = gm;
                                        conc_samples[iter - 1] = bm;
                                    }
                                }
                                cpu_q4_samples.sort_by(|a, b| a.total_cmp(b));
                                gpu_q4_samples.sort_by(|a, b| a.total_cmp(b));
                                conc_samples.sort_by(|a, b| a.total_cmp(b));

                                let cpu_q4_ms = cpu_q4_samples[2];
                                let gpu_q4_ms = gpu_q4_samples[2];
                                let conc_ms = conc_samples[2];
                                let seq_sum_ms = cpu_q4_ms + gpu_q4_ms;
                                let cpu_q4_gbps = (cpu_bytes / 1e9) / (cpu_q4_ms / 1000.0);
                                let gpu_q4_gbps = (gpu_bytes / 1e9) / (gpu_q4_ms / 1000.0);
                                let agg_gbps = ((cpu_bytes + gpu_bytes) / 1e9) / (conc_ms / 1000.0);
                                let overlap_x = seq_sum_ms / conc_ms.max(1e-6);
                                println!(
                                    "      matrix=32768x2048 ({:.2} MiB x 2 disjoint, median of 5)",
                                    (mat_bytes as f64) / (1024.0 * 1024.0)
                                );
                                println!("      CPU raw streaming (128 MiB)     : {cpu_raw_ms:.3} ms  ({cpu_raw_gbps:.2} GB/s)");
                                println!("      CPU Q4 GEMV (4x, B=1)           : {cpu_q4_ms:.3} ms  ({cpu_q4_gbps:.2} GB/s)");
                                println!("      GPU Q4 WMMA (2x async, B=16)    : {gpu_q4_ms:.3} ms  ({gpu_q4_gbps:.2} GB/s)");
                                println!("      CPU+GPU Concurrent              : {conc_ms:.3} ms  ({agg_gbps:.2} GB/s agg, overlap {overlap_x:.2}x vs seq {seq_sum_ms:.3} ms)");
                                println!("      Aggregate vs CPU-only ratio     : {:.2}x", agg_gbps / cpu_q4_gbps.max(1e-6));
                            }
                            Err(e) => println!("      hipHostRegister(32768x2048) 失败: {e}"),
                        }
                    }
                }
                Err(e) => println!("  HSACO 加载失败: {e}"),
            }
        }
        Err(e) => println!("  ROCm 初始化失败: {e}"),
    }

    // -------------------------------------------------------------------------
    // B. 真实 35B Safetensors 分片、27 层 ViT 按需流式挂载 & Win32 NVMe IOCP Engram
    // -------------------------------------------------------------------------
    println!("\n[B. 真实 35B Safetensors 挂载、27 层 ViT 流式激活与 NVMe IOCP Engram 实测]");
    println!("  目标目录: {}", model_dir.display());
    match MultiShardSafetensors::open_dir_available_shards(model_dir, true) {
        Ok((mut st, report)) => {
            let tensor_count = st.tensor_names().count();
            println!(
                "  分片完整性: {}/{} 已就绪 (缺失 {} 片: {}) | 已索引实机张量: {}",
                report.present_shards,
                report.total_shards,
                report.missing_shards.len(),
                if report.missing_shards.is_empty() {
                    "无".to_string()
                } else {
                    format!(
                        "{} .. {}",
                        report.missing_shards.first().map(|s| s.as_str()).unwrap_or(""),
                        report.missing_shards.last().map(|s| s.as_str()).unwrap_or("")
                    )
                },
                tensor_count
            );
            println!("  挂载前 (--no-vision) is_vision_mounted() = {}", st.is_vision_mounted());
            let t_vit = Instant::now();
            let vit_rep = st.mount_vision_on_demand();
            let vit_ms = t_vit.elapsed().as_secs_f64() * 1000.0;
            let vit_rep2 = st.mount_vision_on_demand();
            println!(
                "  按需触发 ViT: mounted={}, layers_detected={}, tensors_prefetched={}, mapped_mib={:.2} MiB, elapsed={:.2} ms | after is_vision_mounted()={} | 幂等复用 already_mounted={}",
                vit_rep.mounted,
                vit_rep.layers_detected,
                vit_rep.tensors_prefetched,
                (vit_rep.mapped_bytes as f64) / (1024.0 * 1024.0),
                vit_ms,
                st.is_vision_mounted(),
                vit_rep2.already_mounted
            );

            match AsyncNvmeEngramEngine::from_safetensors(&st, 16, 64) {
                Ok(Some(mut eng)) => {
                    let mut ple_out = vec![0.0f32; 2048];
                    let t_io = Instant::now();
                    let pend = eng.begin_prefetch_batch(&[100, 200, 300], 1, &mut ple_out);
                    match pend.and_then(|p| eng.finish_prefetch_batch(p, &mut ple_out)) {
                        Ok(()) => {
                            let io_ms = t_io.elapsed().as_secs_f64() * 1000.0;
                            let norm_sq: f64 = ple_out.iter().map(|&v| (v as f64) * (v as f64)).sum();
                            let fetches_1 = eng.nvme_fetches;
                            let mut ple_out2 = vec![0.0f32; 2048];
                            let _ = eng.lookup_ple_embedding(&[100, 200, 300], &mut ple_out2);
                            println!(
                                "  Win32 NVMe IOCP Engram: 首次直读 nvme_fetches={}, vec_l2={:.4}, elapsed={:.3} ms | 二次热缓存命中 cache_hits={}",
                                fetches_1,
                                norm_sq.sqrt(),
                                io_ms,
                                eng.cache_hits
                            );
                        }
                        Err(e) => println!("  Win32 NVMe IOCP Engram 读失败: {e}"),
                    }
                }
                Ok(None) => println!("  当前已就绪分片中未包含 Engram 分片"),
                Err(e) => println!("  初始化 AsyncNvmeEngramEngine 失败: {e}"),
            }
        }
        Err(e) => println!("  打开本地 35B Safetensors 失败: {e}"),
    }

    // -------------------------------------------------------------------------
    // C. 实机 XDNA 2 NPU (FLM) -> 真实 tiktoken.model -> SPSC 跨硅草稿环联动验证
    // -------------------------------------------------------------------------
    println!("\n[C. 实机 XDNA 2 NPU -> 真实 tiktoken.model -> CrossSiliconDraftRingBuffer SPSC 联动验证]");
    let client = FlmNpuClient::new("127.0.0.1", flm_port);
    if !client.is_server_alive() {
        println!(
            "  XDNA 2 NPU (127.0.0.1:{flm_port}) 当前未运行；请先执行 `triforge npu load lfm3-1.7b-npu` 后重测跨硅草稿环。"
        );
        return;
    }
    match SimpleTiktokenBpe::load_from_model_dir(model_dir) {
        Ok(tok) => {
            println!("  已加载真实 Qwen4 tiktoken.model (vocab_size={})", tok.vocab_size());
            let cfg = foundry_cli::load_config();
            let served_model = foundry_cli::resolve_local_npu_model_dir(&cfg, &cfg.npu_model)
                .and_then(|d| qwen4_hal_npu::inspect_local_q4nx_dir(&d))
                .map(|p| p.served_model_id)
                .unwrap_or_else(|| cfg.npu_model.clone());
            let ring = Arc::new(CrossSiliconDraftRingBuffer::new());
            let tok_arc = Arc::new(tok);
            let t_ring = Instant::now();
            let guard = spawn_npu_draft_feeder(
                client,
                served_model.clone(),
                "Count from 1 to 10 separated by commas.".to_string(),
                24,
                Arc::clone(&ring),
                Arc::clone(&tok_arc),
            );
            let mut drafted = Vec::new();
            let deadline = Instant::now() + Duration::from_secs(12);
            while Instant::now() < deadline && drafted.len() < 8 {
                let mut tmp = Vec::new();
                ring.pop_batch(8, &mut tmp);
                if !tmp.is_empty() {
                    drafted.extend_from_slice(&tmp);
                } else {
                    std::thread::sleep(Duration::from_millis(25));
                }
            }
            let wait_ms = t_ring.elapsed().as_secs_f64() * 1000.0;
            let stats_mid = ring.snapshot_stats();
            let decoded = tok_arc.decode(&drafted);
            drop(guard);
            let stats_end = ring.snapshot_stats();
            println!(
                "  NPU 模型={served_model} | 收到草稿={} toks ({wait_ms:.1} ms) | stats(pushed={}, popped={}, epoch_after_drop={}, flushed={})",
                drafted.len(),
                stats_mid.pushed,
                stats_mid.popped,
                stats_end.epoch,
                stats_end.flushed
            );
            println!("  实机解码草稿预览: {:?}", decoded);
        }
        Err(e) => println!("  加载真实 tiktoken.model 失败: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::foundry_cli::{resolve_compact_dense_q8, resolve_engine_precision};
    use qwen4_core::{GdnStatePrecision, QsaKvPrecision};

    #[test]
    fn test_resolve_compact_dense_q8_flag_precedence() {
        let default_args: Vec<String> = vec!["triforge".into(), "server".into()];
        let q8_args: Vec<String> = vec!["triforge".into(), "--dense-q8".into()];
        let q4_args: Vec<String> = vec!["triforge".into(), "--dense-q4".into()];
        let both_args: Vec<String> = vec!["triforge".into(), "--dense-q4".into(), "--dense-q8".into()];
        assert!(resolve_compact_dense_q8(&q8_args));
        assert!(!resolve_compact_dense_q8(&q4_args));
        assert!(resolve_compact_dense_q8(&both_args));
        // When neither env override TRIFORGE_DENSE_Q8=1 nor TRIFORGE_DENSE_Q4=0 is set, Q4 is default.
        if std::env::var("TRIFORGE_DENSE_Q8").ok().as_deref() != Some("1")
            && std::env::var("TRIFORGE_DENSE_Q4").ok().as_deref() != Some("0")
            && std::env::var("TRIFORGE_HIGH_PRECISION").ok().as_deref() != Some("1")
        {
            assert!(!resolve_compact_dense_q8(&default_args));
        }
    }

    #[test]
    fn test_resolve_engine_precision_flag_precedence() {
        let hp_args: Vec<String> = vec!["triforge".into(), "--dense-q4".into(), "--high-precision".into()];
        let hp = resolve_engine_precision(&hp_args);
        assert!(hp.is_high_precision());
        assert!(hp.compact_dense_q8);
        assert!(hp.sensitive_bf16);
        assert_eq!(hp.qsa_kv_precision, QsaKvPrecision::Bf16);
        assert_eq!(hp.gdn_state_precision, GdnStatePrecision::Fp32);
        assert_eq!(hp.profile_label(), "high-precision");

        let q8_args: Vec<String> = vec!["triforge".into(), "--dense-q8".into()];
        let q8 = resolve_engine_precision(&q8_args);
        assert!(q8.compact_dense_q8);
        assert!(!q8.sensitive_bf16);
        assert_eq!(q8.qsa_kv_precision, QsaKvPrecision::Bf16);
        assert_eq!(q8.gdn_state_precision, GdnStatePrecision::Bf16);
        assert_eq!(q8.profile_label(), "dense-q8");

        let default_args: Vec<String> = vec!["triforge".into(), "server".into()];
        if std::env::var("TRIFORGE_HIGH_PRECISION").ok().as_deref() != Some("1")
            && std::env::var("TRIFORGE_DENSE_Q8").ok().as_deref() != Some("1")
            && std::env::var("TRIFORGE_DENSE_Q4").ok().as_deref() != Some("0")
            && std::env::var("TRIFORGE_KV_PRECISION").is_err()
        {
            let d = resolve_engine_precision(&default_args);
            assert!(!d.compact_dense_q8);
            assert!(!d.sensitive_bf16);
            assert_eq!(d.qsa_kv_precision, QsaKvPrecision::Bf16);
            assert_eq!(d.gdn_state_precision, GdnStatePrecision::Bf16);
            assert_eq!(d.profile_label(), "dense-q4");
        }

        let mut int4_override = q8;
        int4_override.qsa_kv_precision = QsaKvPrecision::Int4;
        assert_eq!(int4_override.profile_label(), "custom-precision");
    }
}
