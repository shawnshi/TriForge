//! TriForge CLI 终端交互与视觉引擎（零第三方依赖）
//! 提供 ANSI 语义色彩、TTY/管道自适应、中日韩宽字符表格对齐、32 GB 统一内存条、
//! 异步耗时 Spinner、Damerau-Levenshtein 拼写纠错、`--flag=value` 解析、分页帮助与 Shell 自动补全。

use std::env;
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use qwen4_hal_win32::{init_console_capabilities, ConsoleCapabilities};

#[derive(Debug, Clone)]
pub struct CliContext {
    pub bin_name: String,
    pub json: bool,
    pub quiet: bool,
    pub color: bool,
    pub stdin_tty: bool,
    pub stdout_tty: bool,
    pub stderr_tty: bool,
    pub cols: u16,
}

impl CliContext {
    pub fn from_args(args: &[String]) -> Self {
        let caps: ConsoleCapabilities = init_console_capabilities();
        let bin_name = args
            .first()
            .and_then(|p| Path::new(p).file_stem())
            .and_then(|s| s.to_str())
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "triforge".to_string());

        let json = has_flag_any(args, "--json");
        let quiet = has_flag_any(args, "--quiet") || has_flag_any(args, "-q");
        let force_no_color = has_flag_any(args, "--no-color")
            || env::var_os("NO_COLOR").is_some();
        let force_color = env::var("CLICOLOR_FORCE")
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false);

        let color = if json || force_no_color {
            false
        } else if force_color {
            true
        } else {
            caps.stdout_tty && caps.vt_enabled
        };

        Self {
            bin_name,
            json,
            quiet,
            color,
            stdin_tty: caps.stdin_tty,
            stdout_tty: caps.stdout_tty,
            stderr_tty: caps.stderr_tty,
            cols: caps.cols,
        }
    }

    pub fn wrap(&self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    pub fn bold(&self, text: &str) -> String {
        self.wrap("1", text)
    }

    pub fn dim(&self, text: &str) -> String {
        self.wrap("2", text)
    }

    pub fn cyan(&self, text: &str) -> String {
        self.wrap("36", text)
    }

    pub fn green(&self, text: &str) -> String {
        self.wrap("32", text)
    }

    pub fn amber(&self, text: &str) -> String {
        self.wrap("33", text)
    }

    pub fn red(&self, text: &str) -> String {
        self.wrap("31", text)
    }

    pub fn magenta(&self, text: &str) -> String {
        self.wrap("35", text)
    }

    pub fn badge_live(&self, label: &str) -> String {
        if self.color {
            format!("\x1b[1;32m● {label}\x1b[0m")
        } else {
            format!("● {label}")
        }
    }

    pub fn badge_cached(&self, label: &str) -> String {
        if self.color {
            format!("\x1b[36m◐ {label}\x1b[0m")
        } else {
            format!("◐ {label}")
        }
    }

    pub fn badge_remote(&self, label: &str) -> String {
        if self.color {
            format!("\x1b[2m○ {label}\x1b[0m")
        } else {
            format!("○ {label}")
        }
    }

    pub fn badge_blocked(&self, label: &str) -> String {
        if self.color {
            format!("\x1b[31m✕ {label}\x1b[0m")
        } else {
            format!("✕ {label}")
        }
    }

    pub fn print_section(&self, title: &str, right: Option<&str>) {
        if self.json || self.quiet {
            return;
        }
        let width = (self.cols as usize).clamp(64, 96);
        let right_txt = right.unwrap_or("");
        let left_w = display_width(title);
        let right_w = display_width(right_txt);
        let gap = width.saturating_sub(left_w + right_w);
        println!(
            "{}{}{}",
            self.bold(&self.cyan(title)),
            " ".repeat(gap),
            self.dim(right_txt)
        );
        println!("{}", self.dim(&"─".repeat(width)));
    }

    pub fn print_ok(&self, msg: &str) {
        if self.json || self.quiet {
            return;
        }
        println!("{} {}", self.green("✓"), msg);
    }

    pub fn print_warn(&self, msg: &str) {
        if self.json || self.quiet {
            return;
        }
        eprintln!("{} {}", self.amber("▲"), msg);
    }

    pub fn print_error(&self, msg: &str, hint: Option<&str>) {
        let err_tag = if self.stderr_tty && !self.json {
            "\x1b[1;31merror:\x1b[0m"
        } else {
            "error:"
        };
        eprintln!("{err_tag} {msg}");
        if let Some(h) = hint {
            let hint_tag = if self.stderr_tty && !self.json {
                "\x1b[36mhint:\x1b[0m"
            } else {
                "hint:"
            };
            eprintln!("  {hint_tag} {h}");
        }
    }

    /// 32 GB 统一内存分段可视化占用条 (`OS 基线 + 35B 主引擎 + XDNA 2 NPU / 可用池`)
    pub fn render_memory_bar(
        &self,
        os_gib: f64,
        main_gib: f64,
        npu_gib: f64,
        usable_gib: f64,
        bar_width: usize,
    ) -> String {
        let cap = usable_gib.max(1.0);
        let w = bar_width.max(12);
        let seg_os = ((os_gib / cap) * w as f64).round() as usize;
        let seg_main = ((main_gib / cap) * w as f64).round() as usize;
        let seg_npu = ((npu_gib / cap) * w as f64).round() as usize;

        let used_cells = (seg_os + seg_main + seg_npu).min(w);
        let c_os = seg_os.min(w);
        let c_main = seg_main.min(w.saturating_sub(c_os));
        let c_npu = seg_npu.min(w.saturating_sub(c_os + c_main));
        let c_free = w.saturating_sub(used_cells.min(c_os + c_main + c_npu));

        let bar = if self.color {
            format!(
                "[\x1b[2m{}\x1b[0m\x1b[34m{}\x1b[0m\x1b[35m{}\x1b[0m\x1b[2m{}\x1b[0m]",
                "█".repeat(c_os),
                "█".repeat(c_main),
                "█".repeat(c_npu),
                "░".repeat(c_free),
            )
        } else {
            format!(
                "[{}{}{}{}]",
                "#".repeat(c_os),
                "=".repeat(c_main),
                "+".repeat(c_npu),
                ".".repeat(c_free),
            )
        };
        let used_total = (os_gib + main_gib + npu_gib).min(cap);
        format!(
            "{} {:.2}/{:.2} GiB (OS {:.1}G · Main {:.2}G · NPU {:.2}G/{:.1}G)",
            bar,
            used_total,
            usable_gib,
            os_gib,
            main_gib,
            npu_gib,
            usable_gib * 0.50
        )
    }

    pub fn render_table(
        &self,
        headers: &[&str],
        rows: &[Vec<String>],
        right_align: &[bool],
    ) -> String {
        let ncols = headers.len();
        let mut widths: Vec<usize> = headers.iter().map(|h| display_width(h)).collect();
        for r in rows {
            for (i, cell) in r.iter().enumerate().take(ncols) {
                widths[i] = widths[i].max(display_width(cell));
            }
        }

        let mut out = String::new();
        let mut hdr_parts = Vec::with_capacity(ncols);
        for (i, h) in headers.iter().enumerate() {
            let aligned = if *right_align.get(i).unwrap_or(&false) {
                pad_left(h, widths[i])
            } else {
                pad_right(h, widths[i])
            };
            hdr_parts.push(self.bold(&aligned));
        }
        out.push_str(&hdr_parts.join("  "));
        out.push('\n');

        let sep_len: usize = widths.iter().sum::<usize>() + ncols.saturating_sub(1) * 2;
        out.push_str(&self.dim(&"─".repeat(sep_len)));
        out.push('\n');

        for r in rows {
            let mut cols_fmt = Vec::with_capacity(ncols);
            for (i, w) in widths.iter().enumerate().take(ncols) {
                let cell = r.get(i).map(|s| s.as_str()).unwrap_or("");
                let aligned = if *right_align.get(i).unwrap_or(&false) {
                    pad_left(cell, *w)
                } else {
                    pad_right(cell, *w)
                };
                cols_fmt.push(aligned);
            }
            out.push_str(&cols_fmt.join("  "));
            out.push('\n');
        }
        out
    }
}

/// 剥离 ANSI 转义序列后计算终端显示宽度（CJK 全角字符计宽 2）
pub fn display_width(s: &str) -> usize {
    let mut w = 0usize;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for n in chars.by_ref() {
                if ('@'..='~').contains(&n) {
                    break;
                }
            }
            continue;
        }
        w += char_display_width(c);
    }
    w
}

#[inline]
fn char_display_width(c: char) -> usize {
    let cp = c as u32;
    if cp < 0x20 || (0x7f..=0x9f).contains(&cp) {
        return 0;
    }
    if (0x1100..=0x115f).contains(&cp)
        || (0x2e80..=0x9fff).contains(&cp)
        || (0xac00..=0xd7a3).contains(&cp)
        || (0xf900..=0xfaff).contains(&cp)
        || (0xfe10..=0xfe6f).contains(&cp)
        || (0xff01..=0xff60).contains(&cp)
        || (0xffe0..=0xffe6).contains(&cp)
        || (0x20000..=0x2fffd).contains(&cp)
        || (0x30000..=0x3fffd).contains(&cp)
    {
        2
    } else {
        1
    }
}

pub fn pad_right(s: &str, target_width: usize) -> String {
    let w = display_width(s);
    if w >= target_width {
        s.to_string()
    } else {
        format!("{s}{}", " ".repeat(target_width - w))
    }
}

pub fn pad_left(s: &str, target_width: usize) -> String {
    let w = display_width(s);
    if w >= target_width {
        s.to_string()
    } else {
        format!("{}{s}", " ".repeat(target_width - w))
    }
}

/// 动画耗时 Spinner（仅在交互式 TTY 且非 `--json`/`--quiet` 时激活，Drop 时自动清理行）
pub struct SpinnerGuard {
    active: bool,
    color: bool,
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    started: Instant,
    label: String,
}

impl SpinnerGuard {
    pub fn start(ctx: &CliContext, label: &str) -> Self {
        let active = ctx.stdout_tty && !ctx.json && !ctx.quiet;
        let stop_flag = Arc::new(AtomicBool::new(false));
        let started = Instant::now();
        let handle = if active {
            let sf = Arc::clone(&stop_flag);
            let msg = label.to_string();
            let use_color = ctx.color;
            Some(thread::spawn(move || {
                const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
                let mut i = 0usize;
                while !sf.load(Ordering::Acquire) {
                    let secs = started.elapsed().as_secs_f64();
                    let glyph = FRAMES[i % FRAMES.len()];
                    if use_color {
                        print!("\r\x1b[2K\x1b[36m{glyph}\x1b[0m {msg} \x1b[2m({secs:.1}s)\x1b[0m");
                    } else {
                        print!("\r{glyph} {msg} ({secs:.1}s)   ");
                    }
                    let _ = io::stdout().flush();
                    i += 1;
                    thread::sleep(Duration::from_millis(90));
                }
            }))
        } else {
            None
        };

        Self {
            active,
            color: ctx.color,
            stop_flag,
            handle,
            started,
            label: label.to_string(),
        }
    }

    fn stop_thread(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if self.active {
            print!("\r\x1b[2K");
            let _ = io::stdout().flush();
        }
    }

    pub fn finish_ok(mut self, summary: &str) {
        let secs = self.started.elapsed().as_secs_f64();
        self.stop_thread();
        if self.active {
            if self.color {
                println!("\x1b[32m✓\x1b[0m {summary} \x1b[2m({secs:.2}s)\x1b[0m");
            } else {
                println!("✓ {summary} ({secs:.2}s)");
            }
        }
        self.active = false;
    }

    pub fn finish_err(mut self, err: &str) {
        let secs = self.started.elapsed().as_secs_f64();
        self.stop_thread();
        if self.active {
            if self.color {
                eprintln!("\x1b[31m✕\x1b[0m {} — {err} \x1b[2m({secs:.2}s)\x1b[0m", self.label);
            } else {
                eprintln!("✕ {} — {err} ({secs:.2}s)", self.label);
            }
        }
        self.active = false;
    }
}

impl Drop for SpinnerGuard {
    fn drop(&mut self) {
        if self.handle.is_some() {
            self.stop_thread();
        }
    }
}

/// Damerau-Levenshtein 编辑距离（支持相邻字符对调如 `modle -> model`）
pub fn damerau_levenshtein(a: &str, b: &str) -> usize {
    let av: Vec<char> = a.chars().collect();
    let bv: Vec<char> = b.chars().collect();
    let n = av.len();
    let m = bv.len();
    let mut d = vec![vec![0usize; m + 1]; n + 1];
    for (i, row) in d.iter_mut().enumerate().take(n + 1) {
        row[0] = i;
    }
    for j in 0..=m {
        d[0][j] = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let cost = usize::from(av[i - 1] != bv[j - 1]);
            let mut best = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && av[i - 1] == bv[j - 2] && av[i - 2] == bv[j - 1] {
                best = best.min(d[i - 2][j - 2] + 1);
            }
            d[i][j] = best;
        }
    }
    d[n][m]
}

pub fn suggest_closest<'a>(
    query: &str,
    candidates: &[&'a str],
    max_dist: usize,
) -> Option<&'a str> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return None;
    }
    let mut best: Option<(usize, &'a str)> = None;
    for &cand in candidates {
        let cl = cand.to_ascii_lowercase();
        let dist = if cl.starts_with(&q) && cl.len().saturating_sub(q.len()) <= 4 {
            1
        } else {
            damerau_levenshtein(&q, &cl)
        };
        if dist <= max_dist && best.map(|(bd, _)| dist < bd).unwrap_or(true) {
            best = Some((dist, cand));
        }
    }
    best.map(|(_, c)| c)
}

/// 同时支持 `--flag=value` 与 `--flag value` 的统一参数读取
pub fn flag_val_any(args: &[String], flag: &str) -> Option<String> {
    let eq_prefix = format!("{flag}=");
    for i in 0..args.len() {
        if let Some(rest) = args[i].strip_prefix(&eq_prefix) {
            return Some(rest.to_string());
        }
        if args[i] == flag {
            if let Some(next) = args.get(i + 1) {
                return Some(next.clone());
            }
        }
    }
    None
}

pub fn has_flag_any(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

pub fn print_root_help(ctx: &CliContext) {
    let bin = &ctx.bin_name;
    println!(
        "{}  {}",
        ctx.bold(&ctx.cyan(&format!("TriForge HyperEngine v2.2.0 ({bin})"))),
        ctx.dim("Zero-Dependency Tri-Silicon Inference CLI")
    );
    println!(
        "{}\n",
        ctx.dim("Ryzen AI 9 H 365 · Zen 5 AVX-512 + Radeon 880M gfx1150 + XDNA 2 NPU (32 GiB UMA)")
    );

    println!("{}", ctx.bold("核心快捷命令:"));
    println!("  {bin} status [-w|--watch] [--json]       全栈三硅状态、内存分布条与服务总览");
    println!("  {bin} ls / ps [--device npu|gpu]         查看全部模型 / 仅查看实时驻留模型");
    println!("  {bin} run [<model>] [<prompt>]           单次流式生成（支持管道输入）或进入多轮对话");
    println!("  {bin} chat [<model>] [--effort=auto]     交互式多轮流式对话（支持 /model /effort /clear）");
    println!("  {bin} ui                                 一键拉起服务并在浏览器打开可视化控制台\n");

    println!("{}", ctx.bold("分类命令树（输入 `<cmd> --help` 查看详细用法）:"));
    println!("  {}  list | info | download | load <alias|dir> | unload [<alias>|--all]", pad_right(&ctx.cyan("model"), 14));
    println!("  {}  start | stop | restart | status | logs [-f] | ui", pad_right(&ctx.cyan("server"), 14));
    println!("  {}  status | load [alias|dir] | start | stop | pull | route-test", pad_right(&ctx.cyan("npu"), 14));
    println!("  {}  location | list | cd <dir> | remove <alias>", pad_right(&ctx.cyan("cache"), 14));
    println!("  {}  show | set --port=8000 --npu-policy=auto --model-dir=<dir> [--ple=<engram.gguf>]", pad_right(&ctx.cyan("config"), 14));
    println!("  {}  doctor | inspect-gguf <path> [--ple=<engram.gguf>] | verify-silicon | bench | bench-10x | report", pad_right(&ctx.cyan("diag"), 14));
    println!("  {}  powershell | bash | zsh", pad_right(&ctx.cyan("completions"), 14));

    println!("\n{}", ctx.bold("全局选项:"));
    println!("  --high-precision   高保真精度档位（dense-q8 + 敏感层 BF16 + QSA KV BF16 + GDN 状态 FP32）");
    println!("  --dense-q8         将稠密投影切换为 8-bit 量化（默认 --dense-q4）");
    println!("  --json             纯 JSON 机器可读输出（禁用彩色与动画）");
    println!("  --no-color         禁用 ANSI 颜色输出（亦遵守 NO_COLOR）");
    println!("  -q, --quiet        精简输出，仅保留关键结果");
    println!("  -h, --help         显示帮助信息");

    println!("\n{}", ctx.bold("快速上手示例:"));
    println!("  {bin} server start --port=8000 --ui");
    println!("  {bin} model load lfm3-1.7b-npu");
    println!("  {bin} chat lfm3-1.7b-npu --effort=auto");
    println!("  echo \"1+1=?\" | {bin} run lfm3-1.7b-npu --effort=off");
}

pub fn print_subcommand_help(ctx: &CliContext, sub: &str) -> bool {
    let bin = &ctx.bin_name;
    match sub {
        "model" => {
            println!("{}", ctx.bold(&ctx.cyan(&format!("{bin} model — 三硅模型发现、准入校验与加载卸载"))));
            println!("\n用法:");
            println!("  {bin} model list [--device=npu|gpu] [--type=chat|speech|embedding] [--search=<q>] [--cached] [--loaded] [-v] [--json]");
            println!("  {bin} model info <alias|id> [--json]");
            println!("  {bin} model download <alias|id> [--modelscope]");
            println!("  {bin} model load <alias|id|local_q4nx_dir> [--model-dir=<dir>] [--start] [--json]");
            println!("  {bin} model unload [<alias|id>] [--all] [--json]");
            true
        }
        "server" | "service" => {
            println!("{}", ctx.bold(&ctx.cyan(&format!("{bin} server — OpenAI 兼容守护进程与 Web 控制台管理"))));
            println!("\n用法:");
            println!("  {bin} server start [--host=127.0.0.1] [--port=8000|0] [--idle-timeout=0] [--model-dir=<dir>] [--ple=<engram.gguf>] [--mmproj=<mmproj.gguf>] [--high-precision|--dense-q8|--dense-q4] [--ui] [--foreground] [--auto-load-npu] [--json]");
            println!("  {bin} server stop");
            println!("  {bin} server restart [--port=8000] [--ui]");
            println!("  {bin} server status [--json]");
            println!("  {bin} server logs [-n=50] [-f|--follow]");
            println!("  {bin} server ui");
            true
        }
        "npu" => {
            println!("{}", ctx.bold(&ctx.cyan(&format!("{bin} npu — AMD XDNA 2 NPU (FastFlowLM Q4NX) 旁路管理"))));
            println!("\n用法:");
            println!("  {bin} npu status [--flm-port=52625] [--json]");
            println!("  {bin} npu load [alias|local_dir] [--model-dir=<dir>] [--pmode=auto|turbo|performance|balanced|powersaver] [--start] [--json]");
            println!("  {bin} npu start [alias|local_dir] [--start] [--json]");
            println!("  {bin} npu stop [--json]");
            println!("  {bin} npu pull <Q4NX_TAG> [--modelscope]");
            println!("  {bin} npu route-test \"<PROMPT>\" [--effort=low|high] [--battery]");
            true
        }
        "run" | "chat" | "complete" => {
            println!("{}", ctx.bold(&ctx.cyan(&format!("{bin} {sub} — 实时流式多轮对话与管道单次补全"))));
            println!("\n用法:");
            println!("  {bin} chat [<alias|id>] [--effort=auto|off|low|high|xhigh] [--no-think] [--max-tokens=512]");
            println!("  {bin} run [<alias|id>] [\"<prompt>\"] [--effort=...] [--json]");
            println!("  {bin} complete [<alias|id>] \"<prompt>\" [--effort=...] [--json]");
            println!("\nREPL 交互指令:");
            println!("  /help | /model <alias> | /effort <auto|off|low|high|xhigh> | /clear | /history | /status | /npu load|stop | /exit");
            println!("\n管道示例:");
            println!("  Get-Content error.log | {bin} run lfm3-1.7b-npu \"总结以上错误原因\" --effort=off");
            true
        }
        "cache" => {
            println!("{}", ctx.bold(&ctx.cyan(&format!("{bin} cache — 本地模型缓存目录与注册管理"))));
            println!("\n用法:");
            println!("  {bin} cache location");
            println!("  {bin} cache list [--json]");
            println!("  {bin} cache cd <new_dir>");
            println!("  {bin} cache remove <alias|id> [--force] | --all --force");
            true
        }
        "config" => {
            println!("{}", ctx.bold(&ctx.cyan(&format!("{bin} config — 运行时配置持久化与热更新"))));
            println!("\n用法:");
            println!("  {bin} config show [--json]");
            println!("  {bin} config set [--host=127.0.0.1] [--port=8000] [--flm-port=52625] [--idle-timeout=0] [--npu-policy=auto] [--npu-pmode=auto] [--mtp-draft=6] [--cache-dir=<dir>] [--model-dir=<dir>] [--ple=<engram.gguf>] [--mmproj=<mmproj.gguf>]");
            true
        }
        "status" | "report" | "doctor" | "verify-silicon" => {
            println!("{}", ctx.bold(&ctx.cyan(&format!("{bin} {sub} — 全栈硬件遥测、实时仪表盘与实机算子核验"))));
            println!("\n用法:");
            println!("  {bin} status [-w|--watch] [--once] [--json]");
            println!("  {bin} report");
            println!("  {bin} doctor [--hsaco=<path>] [--flm-port=52625] [--json]");
            println!("  {bin} inspect-gguf <path_or_dir> [--ple=<engram.gguf>] [--header-only] [--json]");
            println!("  {bin} verify-silicon [--hsaco=<path>] [--model-dir=<dir>] [--flm-port=52625]");
            true
        }
        "completions" => {
            println!("{}", ctx.bold(&ctx.cyan(&format!("{bin} completions — 生成 Shell Tab 自动补全脚本"))));
            println!("\n用法:");
            println!("  PowerShell : {bin} completions powershell | Invoke-Expression");
            println!("  Bash       : source <({bin} completions bash)");
            println!("  Zsh        : source <({bin} completions zsh)");
            true
        }
        _ => false,
    }
}

pub fn generate_completions(shell: &str, bin_name: &str) -> Result<String, String> {
    let subcmds = "model server service npu run chat complete status report doctor inspect-gguf verify-silicon cache config bench bench-10x serve transcribe ls ps ui completions help";
    let models = "lfm3-1.7b-npu qwen4-35b-bnb4 qwen4-35b-gguf qwen3.5-0.8b-npu qwen3.5-9b-npu r2t2-1.7b-npu bge-m3-npu";
    match shell.to_ascii_lowercase().as_str() {
        "powershell" | "pwsh" => Ok(format!(
            r#"Register-ArgumentCompleter -Native -CommandName @('triforge','triforge.exe') -ScriptBlock {{
    param($wordToComplete, $commandAst, $cursorPosition)
    $tokens = $commandAst.CommandElements | ForEach-Object {{ $_.Extent.Text }}
    $cmds = @('{subcmds_arr}')
    $models = @('{models_arr}')
    $subMap = @{{
        model = @('list','info','download','load','unload')
        server = @('start','stop','restart','status','logs','ui')
        service = @('start','stop','restart','status','logs','ui')
        npu = @('status','load','start','stop','unload','pull','route-test')
        cache = @('location','list','cd','remove')
        config = @('show','set')
        completions = @('powershell','bash','zsh')
    }}
    $flags = @('--json','--no-color','--quiet','--help','--watch','--effort=','--port=','--model-dir=','--ple=','--mmproj=','--high-precision','--header-only')
    $cand = if ($tokens.Count -le 2 -and $wordToComplete -notmatch '^-') {{
        $cmds
    }} elseif ($wordToComplete -match '^-') {{
        $flags
    }} elseif ($tokens.Count -ge 2 -and $subMap.ContainsKey($tokens[1]) -and $tokens.Count -le 3) {{
        $subMap[$tokens[1]]
    }} else {{
        $models + $flags
    }}
    $cand | Where-Object {{ $_ -like "$wordToComplete*" }} | ForEach-Object {{
        [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_)
    }}
}}"#,
            subcmds_arr = subcmds.split_whitespace().collect::<Vec<_>>().join("','"),
            models_arr = models.split_whitespace().collect::<Vec<_>>().join("','"),
        )),
        "bash" => Ok(format!(
            "_{bin}_completions() {{\n  local cur=\"${{COMP_WORDS[COMP_CWORD]}}\"\n  if [[ $COMP_CWORD -eq 1 ]]; then\n    COMPREPLY=( $(compgen -W \"{subcmds}\" -- \"$cur\") )\n  elif [[ \"$cur\" == -* ]]; then\n    COMPREPLY=( $(compgen -W \"--json --no-color --quiet --help --watch --effort= --port= --model-dir= --ple= --mmproj= --high-precision --header-only\" -- \"$cur\") )\n  else\n    COMPREPLY=( $(compgen -W \"list info load unload start stop status restart {models}\" -- \"$cur\") )\n  fi\n}}\ncomplete -F _{bin}_completions {bin}\n",
            bin = bin_name
        )),
        "zsh" => Ok(format!(
            "#compdef {bin_name}\n_{bin}_comp() {{\n  local -a subcmds\n  subcmds=({subcmds} {models})\n  compadd -- $subcmds\n}}\ncompdef _{bin}_comp {bin_name}\n",
            bin = bin_name
        )),
        other => Err(format!(
            "不支持的 shell `{other}`（可选: powershell | bash | zsh）"
        )),
    }
}

pub fn print_completions(shell: &str, bin_name: &str) -> Result<(), String> {
    let script = generate_completions(shell, bin_name)?;
    print!("{script}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_display_width_strips_ansi_and_counts_cjk() {
        assert_eq!(display_width("abc"), 3);
        assert_eq!(display_width("中文AB"), 6);
        assert_eq!(display_width("\x1b[1;32m● LIVE\x1b[0m"), 6);
        assert_eq!(display_width("\x1b[36m已加载\x1b[0m"), 6);
        let padded = pad_right("\x1b[32m● LIVE\x1b[0m", 10);
        assert_eq!(display_width(&padded), 10);
    }

    #[test]
    fn test_damerau_levenshtein_suggest_closest() {
        let cmds = ["model", "server", "status", "npu", "doctor"];
        assert_eq!(suggest_closest("modle", &cmds, 2), Some("model"));
        assert_eq!(suggest_closest("stats", &cmds, 2), Some("status"));
        assert_eq!(suggest_closest("zzzzzz", &cmds, 2), None);
        let models = ["qwen4-35b-bnb4", "lfm3-1.7b-npu", "qwen3.5-0.8b-npu"];
        assert_eq!(suggest_closest("lfm3-1.7b", &models, 4), Some("lfm3-1.7b-npu"));
    }

    #[test]
    fn test_flag_val_any_supports_equals_and_space() {
        let args: Vec<String> = vec![
            "triforge".into(),
            "run".into(),
            "--effort=off".into(),
            "--port".into(),
            "9000".into(),
        ];
        assert_eq!(flag_val_any(&args, "--effort").as_deref(), Some("off"));
        assert_eq!(flag_val_any(&args, "--port").as_deref(), Some("9000"));
        assert_eq!(flag_val_any(&args, "--host"), None);
    }

    #[test]
    fn test_powershell_completions_script() {
        let s = generate_completions("powershell", "triforge").unwrap();
        assert!(s.contains("Register-ArgumentCompleter"));
        assert!(s.contains("lfm3-1.7b-npu"));
        assert!(s.contains("inspect-gguf"));
        assert!(s.contains("--ple="));
        assert!(s.contains("--high-precision"));
        assert!(s.contains("qwen4-35b-gguf"));
    }
}
