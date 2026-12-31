#!/usr/bin/env python3
"""Anti-noise quality & performance A/B harness for TriForge (stdlib only)."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_MODEL_DIR = r"D:\projects\TriForge\models\Qwen4-35B-A3B-GGUF\UD-Q4_K_XL"
DEFAULT_EXE = r"D:\projects\TriForge\target\release\triforge.exe"

PRECISION_ENV_KEYS = (
    "TRIFORGE_HIGH_PRECISION",
    "TRIFORGE_DENSE_Q8",
    "TRIFORGE_DENSE_Q4",
    "TRIFORGE_LM_HEAD_Q8",
    "TRIFORGE_LM_HEAD_Q4",
    "TRIFORGE_SENSITIVE_BF16",
    "TRIFORGE_GDN_STATE",
    "TRIFORGE_KV_PRECISION",
    "TRIFORGE_GGUF_DENSE_Q4",
    "TRIFORGE_HOT_MOE_GGUF_MODE",
)

# ---- Windows memory helpers (stdlib ctypes) ----


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.wintypes.DWORD),
        ("dwMemoryLoad", ctypes.wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_free_ram_gib() -> float:
    if os.name != "nt":
        return -1.0
    ms = _MemoryStatusEx()
    ms.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        return ms.ullAvailPhys / (1024.0**3)
    return -1.0


def get_pid_ws_gib(pid: int) -> float:
    return get_pid_mem_counters(pid)[0]


def get_pid_mem_counters(pid: int) -> tuple[float, int]:
    """Return (working_set_gib, page_fault_count) for a process (Windows only)."""
    if os.name != "nt":
        return -1.0, 0
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        return -1.0, 0
    try:
        pmc = _ProcessMemoryCounters()
        pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024.0**3), int(pmc.PageFaultCount)
    finally:
        k32.CloseHandle(handle)
    return -1.0, 0


def kill_port_listener(port: int) -> None:
    """Terminate only processes listening on the given benchmark TCP port (never touches port 8000)."""
    if port == 8000:
        return
    if os.name == "nt":
        res = subprocess.run(
            ["netstat", "-ano", "-p", "TCP"],
            capture_output=True,
            text=True,
            check=False,
        )
        pids: set[int] = set()
        needle = f":{port}"
        for line in res.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[0].upper() == "TCP" and parts[3].upper() == "LISTENING":
                if parts[1].endswith(needle):
                    try:
                        pids.add(int(parts[4]))
                    except ValueError:
                        pass
        for pid in pids:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
    else:
        subprocess.run(
            ["fuser", "-k", f"{port}/tcp"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    time.sleep(0.5)


def http_get_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_chat(
    port: int,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
    timeout: float = 180.0,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    data["_wall_s"] = round(time.perf_counter() - t0, 3)
    return data


def max_ngram_repeat(text: str, n: int = 8) -> int:
    # Mix whitespace tokens and CJK bigrams so Chinese repetition loops are caught too.
    words = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text)
    if not words:
        chars = [c for c in text if not c.isspace()]
        if len(chars) < n:
            return 0
        counts = Counter(tuple(chars[i : i + n]) for i in range(len(chars) - n + 1))
        return max(counts.values()) if counts else 0
    if len(words) < n:
        return 0
    counts = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    return max(counts.values()) if counts else 0


def build_t4_needle_prompt(num_lines: int = 24) -> tuple[str, dict[str, str]]:
    expected = {
        "NODE_ALPHA_LATENCY_MS": "47",
        "NODE_BETA_QUEUE_CAP": "312",
        "CLUSTER_RESERVE_GIB": "18",
        "FAILOVER_CODE": "TRIFORGE-7741",
        "SUM": "377",
    }
    if num_lines >= 96:
        fact_pos = (19, 43, 67, 84)
    else:
        fact_pos = (
            max(1, num_lines // 5),
            max(2, (num_lines * 2) // 5),
            max(3, (num_lines * 3) // 4),
            max(4, num_lines - 2),
        )
    lines = ["Below is a structured operations log from a multi-node inference cluster."]
    for i in range(1, num_lines + 1):
        lines.append(
            f"[2026-12-24T12:{i // 60:02d}:{i % 60:02d}Z] shard={i % 8} "
            f"event=heartbeat_ok req_id=rx-{1000 + i} queue_depth={(i * 3) % 19} "
            f"cache_hit_pct={82 + (i % 15)} p99_ms={24 + (i % 11)} "
            f"temp_c={58 + (i % 9)} status=nominal"
        )
        if i == fact_pos[0]:
            lines.append("[CONFIG-FACT] NODE_ALPHA_LATENCY_MS=47 (verified after BIOS tuning)")
        if i == fact_pos[1]:
            lines.append("[CONFIG-FACT] NODE_BETA_QUEUE_CAP=312 (burst window cap)")
        if i == fact_pos[2]:
            lines.append("[CONFIG-FACT] CLUSTER_RESERVE_GIB=18 (UMA safety margin)")
        if i == fact_pos[3]:
            lines.append("[CONFIG-FACT] FAILOVER_CODE=TRIFORGE-7741 (primary cold-standby token)")
    lines.append(
        "\nFrom the log above, extract the 4 CONFIG-FACT values verbatim and compute "
        "NODE_ALPHA_LATENCY_MS + NODE_BETA_QUEUE_CAP + CLUSTER_RESERVE_GIB. "
        "End your response with exactly these 5 lines:\n"
        "NODE_ALPHA_LATENCY_MS=<val>\n"
        "NODE_BETA_QUEUE_CAP=<val>\n"
        "CLUSTER_RESERVE_GIB=<val>\n"
        "FAILOVER_CODE=<val>\n"
        "SUM=<int>"
    )
    return "\n".join(lines), expected


def run_rust_test_gate(content: str, label: str) -> dict[str, Any]:
    matches = re.findall(r"```(?:rust)?\s*(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    if not matches:
        return {"extracted": False, "compiled": False, "passed": False, "detail": "no fenced rust block"}
    code = max(matches, key=len).strip()
    if shutil.which("rustc") is None:
        return {"extracted": True, "compiled": False, "passed": False, "detail": "rustc missing"}
    with tempfile.TemporaryDirectory(prefix=f"triforge_lru_{label}_") as tmp:
        rs_path = Path(tmp) / "lru.rs"
        exe_path = Path(tmp) / ("lru_test.exe" if os.name == "nt" else "lru_test")
        rs_path.write_text(code, encoding="utf-8")
        try:
            comp = subprocess.run(
                ["rustc", "--edition", "2021", "--test", str(rs_path), "-o", str(exe_path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"extracted": True, "compiled": False, "passed": False, "detail": "rustc timeout"}
        if comp.returncode != 0:
            err = (comp.stderr or comp.stdout).strip().splitlines()[:8]
            return {
                "extracted": True,
                "compiled": False,
                "passed": False,
                "detail": " | ".join(err),
            }
        try:
            test_run = subprocess.run(
                [str(exe_path)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"extracted": True, "compiled": True, "passed": False, "detail": "test timeout"}
        out_line = (test_run.stdout + "\n" + test_run.stderr).strip().splitlines()
        summary = " | ".join(out_line[-4:])
        return {
            "extracted": True,
            "compiled": True,
            "passed": test_run.returncode == 0,
            "detail": summary,
        }


def start_server(
    exe: str,
    model_dir: str,
    port: int,
    threads: int,
    bits: int,
    extra_env: dict[str, str] | None = None,
    log_path: Path | None = None,
    clear_env_keys: tuple[str, ...] = (),
) -> tuple[subprocess.Popen[bytes], dict[str, Any], Any]:
    kill_port_listener(port)
    env = os.environ.copy()
    for k in clear_env_keys:
        env.pop(k, None)
    env["TRIFORGE_HOT_MOE_BITS"] = str(bits)
    if extra_env:
        env.update(extra_env)
    active_triforge = {k: v for k, v in sorted(env.items()) if k.startswith("TRIFORGE_")}
    print(f"[env] active TRIFORGE_*: {active_triforge}", flush=True)

    cmd = [
        exe,
        "serve",
        "--model-dir",
        model_dir,
        "--port",
        str(port),
        "--threads",
        str(threads),
        "--npu-policy",
        "off",
        "--effort",
        "off",
    ]
    log_f = open(log_path, "wb") if log_path else subprocess.DEVNULL
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT if log_path else subprocess.DEVNULL,
    )
    deadline = time.time() + 300.0
    health: dict[str, Any] = {}
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"triforge.exe exited early with code {proc.returncode}")
        try:
            health = http_get_json(f"http://127.0.0.1:{port}/health", timeout=2.0)
            if health.get("status") == "ok" and (
                health.get("safetensors_loaded") or health.get("gguf_loaded")
            ):
                break
        except Exception:
            pass
        time.sleep(0.5)
    else:
        proc.terminate()
        raise RuntimeError("timed out waiting for /health ready")

    # Wait up to 15s for background Tier 0.5 warm-up to progress / finish.
    warm_deadline = time.time() + 15.0
    while time.time() < warm_deadline:
        try:
            health = http_get_json(f"http://127.0.0.1:{port}/health", timeout=2.0)
            if health.get("moe_prefetch_completed"):
                break
        except Exception:
            pass
        time.sleep(0.5)
    print(
        f"[health] port={port} bits={bits} backend={health.get('weight_backend')} "
        f"engram={health.get('engram_format')} rocm={health.get('rocm_gfx1150_active')} "
        f"route={health.get('silicon_route')} warm={health.get('moe_warm_experts')}/"
        f"{health.get('moe_total_experts')} done={health.get('moe_prefetch_completed')} "
        f"WS={get_pid_ws_gib(proc.pid):.2f}GiB Free={get_free_ram_gib():.2f}GiB",
        flush=True,
    )
    return proc, health, log_f


def stop_server(proc: subprocess.Popen[bytes] | None, log_f: Any, port: int = 0) -> None:
    if proc is not None and proc.poll() is None:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
        else:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    if log_f not in (None, subprocess.DEVNULL):
        try:
            log_f.close()
        except Exception:
            pass
    if port and port != 8000:
        kill_port_listener(port)


def extract_metrics(resp: dict[str, Any], pid: int) -> dict[str, Any]:
    usage = resp.get("usage", {})
    tel = resp.get("hyperengine_telemetry", {})
    choice = (resp.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content") or ""
    return {
        "pt": usage.get("prompt_tokens", 0),
        "ct": usage.get("completion_tokens", 0),
        "finish": choice.get("finish_reason", ""),
        "ttft_s": usage.get("prefill_duration_ttft", 0.0),
        "p_tps": tel.get("prefill_tok_per_sec", 0.0),
        "d_tps": tel.get("decode_tok_per_sec", usage.get("decoding_speed_tps", 0.0)),
        "turns": tel.get("decode_turns", 0),
        "acc": tel.get("mtp_accepted_drafts", 0),
        "prop": tel.get("decode_draft_proposed", 0),
        "moe_ms": tel.get("decode_moe_ms", 0.0),
        "gdn_ms": tel.get("decode_gdn_ms", 0.0),
        "mhc_ms": tel.get("decode_mhc_ms", 0.0),
        "saved": tel.get("prefix_cache_saved_tokens", 0),
        "disp": tel.get("rocm_kernel_dispatches", 0),
        "ws_gib": round(get_pid_ws_gib(pid), 2),
        "free_gib": round(get_free_ram_gib(), 2),
        "wall_s": resp.get("_wall_s", 0.0),
        "max_8gram": max_ngram_repeat(content, 8),
        "reasoning_len": len(((choice.get("message") or {}).get("reasoning_content") or "")),
        "content": content,
    }


def run_quality_suite(port: int, pid: int, label: str) -> dict[str, Any]:
    results: dict[str, Any] = {}

    # T1: Chinese long-form architecture trade-off
    t1_prompt = (
        "面向三甲医院信息科负责人，撰写一份结构化的技术对比分析："
        "单体 HIS 架构 vs 解耦型 1+X 临床微服务渐进迁移。"
        "必须包含：1) 5 个高概率故障模式与触发条件；2) 数据一致性与双向回退硬约束；"
        "3) 可执行的分阶段验收清单。避免空话，直接给出技术判据。"
    )
    r1 = extract_metrics(
        http_post_chat(port, [{"role": "user", "content": t1_prompt}], max_tokens=700),
        pid,
    )
    print(
        f"[{label}:T1_ZH_ARCH] pt={r1['pt']} ct={r1['ct']} d_tps={r1['d_tps']} "
        f"acc={r1['acc']}/{r1['prop']} turns={r1['turns']} max8g={r1['max_8gram']} "
        f"WS={r1['ws_gib']}GiB Free={r1['free_gib']}GiB",
        flush=True,
    )
    results["T1_ZH_ARCH"] = r1

    # T2: Deterministic math & algorithms
    t2_prompt = (
        "Solve the following 3 problems exactly. Show brief work, then end your reply "
        "with exactly 3 lines:\nANS1=<int>\nANS2=<int>\nANS3=<int>\n\n"
        "1) Theoretical peak memory bandwidth in decimal GB/s of a 128-bit LPDDR5x bus at 7500 MT/s.\n"
        "2) 0/1 knapsack maximum total value for capacity W=15 and items (weight, value): "
        "(3,4), (4,5), (5,7), (6,9), (7,11), (2,3).\n"
        "3) Exact value of (7^13) mod 100."
    )
    r2 = extract_metrics(
        http_post_chat(port, [{"role": "user", "content": t2_prompt}], max_tokens=600),
        pid,
    )
    math_ans = {"ANS1": "120", "ANS2": "23", "ANS3": "7"}
    math_hits = {}
    for k, expected_v in math_ans.items():
        m = re.search(rf"\b{k}\s*=\s*(-?\d+)\b", r2["content"])
        got = m.group(1) if m else None
        math_hits[k] = {"expected": expected_v, "got": got, "ok": got == expected_v}
    r2["math_score"] = sum(1 for v in math_hits.values() if v["ok"])
    r2["math_detail"] = math_hits
    print(
        f"[{label}:T2_MATH] score={r2['math_score']}/3 detail={math_hits} "
        f"ct={r2['ct']} d_tps={r2['d_tps']} max8g={r2['max_8gram']} "
        f"WS={r2['ws_gib']}GiB Free={r2['free_gib']}GiB",
        flush=True,
    )
    results["T2_MATH"] = r2

    # T3: 2-turn Rust codegen + extension + rustc --test
    t3_turn1_prompt = (
        "Write a compact, self-contained, dependency-free Rust file (using only `std`) "
        "implementing `pub struct FixedLru<K, V>` with `K: Eq + Hash + Clone` "
        "(use a simple `Vec<(K, V)>` or `HashMap` + `Vec<K>` for brevity):\n"
        "- `pub fn new(cap: usize) -> Self`\n"
        "- `pub fn get(&mut self, k: &K) -> Option<&V>`\n"
        "- `pub fn put(&mut self, k: K, v: V)`\n"
        "- `pub fn len(&self) -> usize`\n"
        "- `#[cfg(test)] mod tests` with at least 3 unit tests covering insert, update, and LRU eviction.\n"
        "Output only one ```rust ... ``` code block and no extra prose."
    )
    r3_t1 = extract_metrics(
        http_post_chat(port, [{"role": "user", "content": t3_turn1_prompt}], max_tokens=1600),
        pid,
    )
    t3_turn2_prompt = (
        "Extend `FixedLru<K, V>` with `pub fn remove(&mut self, k: &K) -> Option<V>` and add "
        "a new unit test verifying that removing a key frees capacity and preserves LRU eviction order. "
        "Return the complete updated Rust file inside a single ```rust ... ``` code block only."
    )
    r3_t2 = extract_metrics(
        http_post_chat(
            port,
            [
                {"role": "user", "content": t3_turn1_prompt},
                {"role": "assistant", "content": r3_t1["content"]},
                {"role": "user", "content": t3_turn2_prompt},
            ],
            max_tokens=1600,
        ),
        pid,
    )
    rust_gate = run_rust_test_gate(r3_t2["content"], label)
    r3_t2["rust_gate"] = rust_gate
    print(
        f"[{label}:T3_RUST_2T] t1_ct={r3_t1['ct']}({r3_t1['finish']},rlen={r3_t1['reasoning_len']}) t1_tps={r3_t1['d_tps']} "
        f"t2_ct={r3_t2['ct']}({r3_t2['finish']},rlen={r3_t2['reasoning_len']}) t2_tps={r3_t2['d_tps']} max8g={r3_t2['max_8gram']} "
        f"compiled={rust_gate['compiled']} passed={rust_gate['passed']} "
        f"detail={rust_gate['detail']}",
        flush=True,
    )
    results["T3_RUST_T1"] = r3_t1
    results["T3_RUST_T2"] = r3_t2

    # T4: Long-context needle-in-a-haystack + cross-fact arithmetic
    t4_prompt, expected_t4 = build_t4_needle_prompt()
    r4 = extract_metrics(
        http_post_chat(port, [{"role": "user", "content": t4_prompt}], max_tokens=450),
        pid,
    )
    t4_hits = {}
    for k, exp_v in expected_t4.items():
        m = re.search(rf"\b{k}\s*=\s*([A-Za-z0-9\-]+)", r4["content"])
        got = m.group(1) if m else None
        t4_hits[k] = {"expected": exp_v, "got": got, "ok": got == exp_v}
    r4["needle_score"] = sum(1 for v in t4_hits.values() if v["ok"])
    r4["needle_detail"] = t4_hits
    print(
        f"[{label}:T4_NEEDLE] pt={r4['pt']} score={r4['needle_score']}/5 "
        f"p_tps={r4['p_tps']} d_tps={r4['d_tps']} disp={r4['disp']} max8g={r4['max_8gram']} "
        f"detail={t4_hits} WS={r4['ws_gib']}GiB Free={r4['free_gib']}GiB",
        flush=True,
    )
    results["T4_NEEDLE"] = r4

    return results


def score_needle(content: str, expected: dict[str, str]) -> tuple[int, dict[str, Any]]:
    hits = {}
    for k, exp_v in expected.items():
        m = re.search(rf"\b{k}\s*=\s*([A-Za-z0-9\-]+)", content)
        got = m.group(1) if m else None
        hits[k] = {"expected": exp_v, "got": got, "ok": got == exp_v}
    return sum(1 for v in hits.values() if v["ok"]), hits


def run_longctx_stress_suite(port: int, pid: int, label: str) -> tuple[dict[str, Any], list[str]]:
    """Stability gate: verify CLI --effort off (reasoning_len==0) + repeated pt~6500 prefill."""
    results: dict[str, Any] = {}
    failures: list[str] = []

    # 1. Pressurize + verify --effort off on complex 2-turn Rust codegen
    t3_turn1_prompt = (
        "Write a compact, self-contained, dependency-free Rust file (using only `std`) "
        "implementing `pub struct FixedLru<K, V>` with `K: Eq + Hash + Clone` "
        "(use a simple `Vec<(K, V)>` or `HashMap` + `Vec<K>` for brevity):\n"
        "- `pub fn new(cap: usize) -> Self`\n"
        "- `pub fn get(&mut self, k: &K) -> Option<&V>`\n"
        "- `pub fn put(&mut self, k: K, v: V)`\n"
        "- `pub fn len(&self) -> usize`\n"
        "- `#[cfg(test)] mod tests` with at least 3 unit tests covering insert, update, and LRU eviction.\n"
        "Output only one ```rust ... ``` code block and no extra prose."
    )
    r3_t1 = extract_metrics(
        http_post_chat(port, [{"role": "user", "content": t3_turn1_prompt}], max_tokens=1600, timeout=240.0),
        pid,
    )
    t3_turn2_prompt = (
        "Extend `FixedLru<K, V>` with `pub fn remove(&mut self, k: &K) -> Option<V>` and add "
        "a new unit test verifying that removing a key frees capacity and preserves LRU eviction order. "
        "Return the complete updated Rust file inside a single ```rust ... ``` code block only."
    )
    r3_t2 = extract_metrics(
        http_post_chat(
            port,
            [
                {"role": "user", "content": t3_turn1_prompt},
                {"role": "assistant", "content": r3_t1["content"]},
                {"role": "user", "content": t3_turn2_prompt},
            ],
            max_tokens=1600,
            timeout=240.0,
        ),
        pid,
    )
    rust_gate = run_rust_test_gate(r3_t2["content"], f"{label}_stress")
    r3_t2["rust_gate"] = rust_gate
    print(
        f"[{label}:T3_RUST_2T] t1_ct={r3_t1['ct']}({r3_t1['finish']},rlen={r3_t1['reasoning_len']}) t1_tps={r3_t1['d_tps']} "
        f"t2_ct={r3_t2['ct']}({r3_t2['finish']},rlen={r3_t2['reasoning_len']}) t2_tps={r3_t2['d_tps']} "
        f"compiled={rust_gate['compiled']} passed={rust_gate['passed']} "
        f"WS={r3_t2['ws_gib']}GiB Free={r3_t2['free_gib']}GiB detail={rust_gate['detail']}",
        flush=True,
    )
    if r3_t1["reasoning_len"] != 0:
        failures.append(f"T3_RUST_T1 reasoning_len={r3_t1['reasoning_len']} != 0")
    if r3_t2["reasoning_len"] != 0:
        failures.append(f"T3_RUST_T2 reasoning_len={r3_t2['reasoning_len']} != 0")
    results["T3_RUST_T1"] = r3_t1
    results["T3_RUST_T2"] = r3_t2

    # 2. Cold and repeat pt~6500 long-context needle prompts
    p6500, expected = build_t4_needle_prompt(num_lines=96)
    for tag in ("LONGCTX_6500_COLD", "LONGCTX_6500_REPEAT"):
        m = extract_metrics(
            http_post_chat(
                port,
                [{"role": "user", "content": p6500}],
                max_tokens=300,
                timeout=360.0,
            ),
            pid,
        )
        score, detail = score_needle(m["content"], expected)
        m["needle_score"] = score
        m["needle_detail"] = detail
        print(
            f"[{label}:{tag}] pt={m['pt']} ct={m['ct']}({m['finish']},rlen={m['reasoning_len']}) "
            f"ttft={m['ttft_s']}s p_tps={m['p_tps']} d_tps={m['d_tps']} saved={m['saved']} "
            f"disp={m['disp']} score={score}/5 WS={m['ws_gib']}GiB Free={m['free_gib']}GiB",
            flush=True,
        )
        if m["reasoning_len"] != 0:
            failures.append(f"{tag} reasoning_len={m['reasoning_len']} != 0")
        if score != 5:
            failures.append(f"{tag} needle_score={score}/5 detail={detail}")
        if "<think>" in m["content"]:
            failures.append(f"{tag} raw <think> leaked into content")
        results[tag] = m

    # 3. Verify server /health remains responsive after repeated 6500-token prefills
    health = http_get_json(f"http://127.0.0.1:{port}/health", timeout=5.0)
    results["POST_HEALTH_OK"] = bool(health.get("status") == "ok")
    if not results["POST_HEALTH_OK"]:
        failures.append(f"post-stress /health unhealthy: {health}")
    print(f"[{label}:POST_HEALTH] ok={results['POST_HEALTH_OK']} route={health.get('silicon_route')}", flush=True)
    return results, failures


SPEED_CASES = [
    ("DEC_EN", "Explain 5 key design principles for low-latency Rust inference engines in detail.", 192),
    ("DEC_ZH", "详细说明 AMD APU 统一内存架构下 CPU、GPU 与 NPU 的协同工作机制，分五点展开。", 192),
    (
        "DEC_CODE",
        "Write an idiomatic Rust function `fn merge_intervals(v: Vec<(i64, i64)>) -> Vec<(i64, i64)>` "
        "with a short doc comment and 3 unit tests. Output only one ```rust code block.",
        192,
    ),
]


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def run_speed_suite(port: int, pid: int, label: str, repeats: int = 3, cooldown_sec: int = 10) -> dict[str, Any]:
    """Decode speed suite: pass 0 = cold (fresh process), passes 1.. = warm; reports medians."""
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in SPEED_CASES}
    for rep in range(max(1, repeats)):
        if rep > 0 and cooldown_sec > 0:
            time.sleep(cooldown_sec)
        for name, prompt, max_tok in SPEED_CASES:
            _, f0 = get_pid_mem_counters(pid)
            resp = http_post_chat(port, [{"role": "user", "content": prompt}], max_tokens=max_tok, timeout=600.0)
            ws, f1 = get_pid_mem_counters(pid)
            tel = resp.get("hyperengine_telemetry", {})
            usage = resp.get("usage", {})
            turns = max(1, int(tel.get("decode_turns", 0) or 0))
            ct = int(usage.get("completion_tokens", 0) or 0)
            content = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            row = {
                "rep": rep,
                "ct": ct,
                "ttft_s": usage.get("prefill_duration_ttft", 0.0),
                "d_tps": tel.get("decode_tok_per_sec", 0.0),
                "tok_per_turn": round(ct / turns, 3),
                "faults_k": round((f1 - f0) / 1000.0, 1),
                "ws_gib": round(ws, 2),
                "free_gib": round(get_free_ram_gib(), 2),
                "ms_turn": round(float(tel.get("decode_ms", 0.0)) / turns, 2),
                "moe_ms_turn": round(float(tel.get("decode_moe_ms", 0.0)) / turns, 2),
                "gdn_ms_turn": round(float(tel.get("decode_gdn_ms", 0.0)) / turns, 2),
                "mhc_ms_turn": round(float(tel.get("decode_mhc_ms", 0.0)) / turns, 2),
                "qsa_ms_turn": round(float(tel.get("decode_qsa_ms", 0.0)) / turns, 2),
                "lm_ms_turn": round(float(tel.get("decode_main_lm_head_ms", 0.0)) / turns, 2),
                "mtp_ms_turn": round(
                    (float(tel.get("decode_mtp_layers_ms", 0.0)) + float(tel.get("decode_mtp_lm_head_ms", 0.0))) / turns, 2
                ),
                "snap_ms_turn": round(float(tel.get("decode_verify_snap_ms", 0.0)) / turns, 2),
                "max_8gram": max_ngram_repeat(content, 8),
                "content": content,
            }
            rows[name].append(row)
            print(
                f"[{label}:{name}:rep{rep}] d_tps={row['d_tps']} tok/turn={row['tok_per_turn']} ms/turn={row['ms_turn']} "
                f"(moe={row['moe_ms_turn']} gdn={row['gdn_ms_turn']} mhc={row['mhc_ms_turn']} qsa={row['qsa_ms_turn']} "
                f"lm={row['lm_ms_turn']} mtp={row['mtp_ms_turn']} snap={row['snap_ms_turn']}) ttft={row['ttft_s']}s "
                f"faults={row['faults_k']}k WS={row['ws_gib']}GiB Free={row['free_gib']}GiB",
                flush=True,
            )
    out: dict[str, Any] = {}
    for name, rs in rows.items():
        cold = rs[0]
        warm = rs[1:] if len(rs) > 1 else rs
        out[name] = {
            "cold": cold,
            "warm_median": {k: _median([float(r[k]) for r in warm]) for k in cold if k not in ("rep", "content")},
            "warm_parity": all(r["content"] == warm[0]["content"] for r in warm),
        }
        wm = out[name]["warm_median"]
        print(
            f"[{label}:{name}:SUMMARY] cold_d_tps={cold['d_tps']} cold_ttft={cold['ttft_s']}s cold_faults={cold['faults_k']}k | "
            f"warm_median d_tps={wm['d_tps']} tok/turn={wm['tok_per_turn']} ms/turn={wm['ms_turn']} "
            f"(moe={wm['moe_ms_turn']} gdn={wm['gdn_ms_turn']} mhc={wm['mhc_ms_turn']} lm={wm['lm_ms_turn']} mtp={wm['mtp_ms_turn']}) "
            f"faults={wm['faults_k']}k parity={out[name]['warm_parity']}",
            flush=True,
        )
    return out


def run_perf_suite(port: int, pid: int, label: str) -> dict[str, Any]:
    cases = [
        ("R2", "Explain 5 key design principles for low-latency Rust inference engines in concise bullet points.", 80),
        ("ZH", "用五条要点说明 AMD APU 统一内存架构下 CPU、GPU 与 NPU 的协同工作机制。", 80),
        (
            "CODE_PLD_K16",
            "Copy the following struct verbatim and add a doc comment to each field:\n```rust\n"
            "#[derive(Debug, Clone, PartialEq, Eq)]\n"
            "pub struct TriForgeRuntimeConfig {\n"
            "    pub listen_host: String,\n"
            "    pub listen_port: u16,\n"
            "    pub spinpool_threads: usize,\n"
            "    pub hot_moe_panel_k: usize,\n"
            "    pub pld_max_draft_tokens: usize,\n"
            "    pub mtp_draft_steps: usize,\n"
            "    pub enable_rocm_wmma_prefill: bool,\n"
            "    pub rocm_prefill_min_batch: usize,\n"
            "    pub working_set_trim_gib: f64,\n"
            "    pub enable_engram_nvme: bool,\n"
            "}\n```",
            180,
        ),
    ]
    out: dict[str, Any] = {}
    for name, prompt, max_tok in cases:
        m = extract_metrics(
            http_post_chat(port, [{"role": "user", "content": prompt}], max_tokens=max_tok),
            pid,
        )
        print(
            f"[{label}:{name}] pt={m['pt']} ct={m['ct']} ttft={m['ttft_s']}s "
            f"p_tps={m['p_tps']} d_tps={m['d_tps']} moe={m['moe_ms']} gdn={m['gdn_ms']} "
            f"mhc={m['mhc_ms']} acc={m['acc']}/{m['prop']} turns={m['turns']} "
            f"saved={m['saved']} disp={m['disp']} WS={m['ws_gib']}GiB Free={m['free_gib']}GiB",
            flush=True,
        )
        out[name] = m

    # PREFILL_448 cold + warm parity
    p448 = (
        "Summarize the architecture of the following subsystem in 3 crisp lines:\n"
        + " ".join(
            f"Layer {i}: GDN recurrent state with 32 KiB L1d tile, 4-row-tiled packed weights, "
            f"and adaptive speculative drafting step."
            for i in range(1, 23)
        )
    )
    m_cold = extract_metrics(
        http_post_chat(port, [{"role": "user", "content": p448}], max_tokens=48),
        pid,
    )
    m_warm = extract_metrics(
        http_post_chat(port, [{"role": "user", "content": p448}], max_tokens=48),
        pid,
    )
    parity = m_cold["content"] == m_warm["content"]
    print(
        f"[{label}:PREFILL_448_COLD] pt={m_cold['pt']} ct={m_cold['ct']} ttft={m_cold['ttft_s']}s "
        f"p_tps={m_cold['p_tps']} d_tps={m_cold['d_tps']} disp={m_cold['disp']} "
        f"WS={m_cold['ws_gib']}GiB Free={m_cold['free_gib']}GiB",
        flush=True,
    )
    print(
        f"[{label}:PREFILL_448_WARM] pt={m_warm['pt']} ct={m_warm['ct']} ttft={m_warm['ttft_s']}s "
        f"p_tps={m_warm['p_tps']} d_tps={m_warm['d_tps']} saved={m_warm['saved']} "
        f"parity={parity} WS={m_warm['ws_gib']}GiB Free={m_warm['free_gib']}GiB",
        flush=True,
    )
    out["PREFILL_448_COLD"] = m_cold
    out["PREFILL_448_WARM"] = m_warm
    out["PARITY_448_COLD_VS_WARM"] = parity
    return out


def http_post_eval_logprobs(
    port: int,
    *,
    text: str | None = None,
    token_ids: list[int] | None = None,
    top_k: int = 64,
    chunk_size: int = 64,
    max_tokens: int = 0,
    eval_offset: int = 0,
    return_positions: bool = True,
    probe_ids: list[list[int]] | None = None,
    timeout: float = 480.0,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/eval/logprobs"
    payload: dict[str, Any] = {
        "top_k": top_k,
        "chunk_size": chunk_size,
        "return_positions": return_positions,
    }
    if token_ids is not None:
        payload["token_ids"] = token_ids
    elif text is not None:
        payload["text"] = text
    else:
        raise ValueError("http_post_eval_logprobs requires either token_ids or text")
    if max_tokens >= 2:
        payload["max_tokens"] = max_tokens
    if eval_offset > 0:
        payload["eval_offset"] = eval_offset
    if probe_ids is not None:
        payload["probe_ids"] = probe_ids
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    data["_wall_s"] = round(time.perf_counter() - t0, 3)
    return data


BUILTIN_PPL_ZH_TECH = (
    "三级公立医院在推进电子病历系统从四级向六级演进的过程中，核心难点往往不在于单个临床模块的功能缺失，"
    "而在于跨科室数据闭环、医嘱执行时序一致性以及多源异构系统的语义对齐。以住院患者抗菌药物管理为例，"
    "处方开立阶段需要将检验科药敏结果、影像学感染灶评估、既往过敏史与患者当前肾功能肌酐清除率实时关联；"
    "一旦这些字段分散在独立的 LIS、PACS 与护理记录数据库中，且缺乏统一的术语映射和事件总线触发机制，"
    "规则引擎就会在临界剂量判断上产生滞后或假阴性告警。相比一次性推倒重建单体 HIS，渐进式“1+X”解耦方案"
    "允许信息科先围绕患者主索引、医嘱状态机和检验报告回传建立幂等写入通道，通过双写比对与影子流量回放"
    "验证临床关键路径的事务完整性，再逐批次将随访、病历质控、DRG 入组预审与手术排程迁移至独立服务。"
    "在基础设施侧，当本地推理服务部署于 32 GB 统一内存的移动工作站时，量化误差不仅会拉低长文摘要的事实"
    "保真度，还会放大路由门控与稀疏注意力索引器的离散分叉。因此，工程团队需要建立可重复的教师强制"
    "对数概率评估基线：在固定中文技术文档与系统代码语料上同时观测困惑度、平均预测熵、相对高精度参考"
    "分布的 KL 散度以及 top-1 token 一致率，以量化每一吉字节物理内存所换取的真实质量收益。"
)

BUILTIN_PPL_CODE_RUST = (
    "use std::collections::HashMap;\n"
    "use std::hash::Hash;\n"
    "\n"
    "/// Compact fixed-capacity ring buffer with deterministic eviction tracking.\n"
    "#[derive(Debug, Clone)]\n"
    "pub struct SlotTable<K, V> {\n"
    "    entries: Vec<Option<(u64, K, V)>>,\n"
    "    index: HashMap<K, usize>,\n"
    "    clock: u64,\n"
    "    len: usize,\n"
    "}\n"
    "\n"
    "impl<K: Eq + Hash + Clone, V> SlotTable<K, V> {\n"
    "    pub fn with_capacity(cap: usize) -> Self {\n"
    "        assert!(cap > 0, \"capacity must be positive\");\n"
    "        let mut entries = Vec::with_capacity(cap);\n"
    "        entries.resize_with(cap, || None);\n"
    "        Self {\n"
    "            entries,\n"
    "            index: HashMap::with_capacity(cap),\n"
    "            clock: 0,\n"
    "            len: 0,\n"
    "        }\n"
    "    }\n"
    "\n"
    "    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {\n"
    "        let &slot = self.index.get(key)?;\n"
    "        self.clock = self.clock.wrapping_add(1);\n"
    "        let entry = self.entries[slot].as_mut()?;\n"
    "        entry.0 = self.clock;\n"
    "        Some(&mut entry.2)\n"
    "    }\n"
    "\n"
    "    pub fn insert(&mut self, key: K, value: V) -> Option<V> {\n"
    "        self.clock = self.clock.wrapping_add(1);\n"
    "        if let Some(&slot) = self.index.get(&key) {\n"
    "            if let Some(entry) = self.entries[slot].as_mut() {\n"
    "                entry.0 = self.clock;\n"
    "                return Some(std::mem::replace(&mut entry.2, value));\n"
    "            }\n"
    "        }\n"
    "        let slot = if self.len < self.entries.len() {\n"
    "            let pos = self.entries.iter().position(|e| e.is_none()).unwrap();\n"
    "            self.len += 1;\n"
    "            pos\n"
    "        } else {\n"
    "            let (victim, _) = self\n"
    "                .entries\n"
    "                .iter()\n"
    "                .enumerate()\n"
    "                .min_by_key(|(_, e)| e.as_ref().map(|x| x.0).unwrap_or(0))\n"
    "                .expect(\"non-empty table\");\n"
    "            if let Some((_, old_key, _)) = self.entries[victim].take() {\n"
    "                self.index.remove(&old_key);\n"
    "            }\n"
    "            victim\n"
    "        };\n"
    "        self.index.insert(key.clone(), slot);\n"
    "        self.entries[slot] = Some((self.clock, key, value));\n"
    "        None\n"
    "    }\n"
    "\n"
    "    pub fn len(&self) -> usize {\n"
    "        self.len\n"
    "    }\n"
    "\n"
    "    pub fn is_empty(&self) -> bool {\n"
    "        self.len == 0\n"
    "    }\n"
    "}\n"
    "\n"
    "pub fn pack_u4_pair(lo: i8, hi: i8) -> Result<u8, &'static str> {\n"
    "    if !(-8..=7).contains(&lo) || !(-8..=7).contains(&hi) {\n"
    "        return Err(\"quantized nibble out of signed 4-bit range\");\n"
    "    }\n"
    "    Ok(((lo as u8) & 0x0F) | (((hi as u8) & 0x0F) << 4))\n"
    "}\n"
)

DEFAULT_PRECISION_ORDER = ["REF_HP", "BASE_DEFAULT", "LEGACY_KV_INT4", "A_GDN_FP32"]

PRECISION_PRESETS: dict[str, tuple[int, dict[str, str]]] = {
    "REF_HP": (4, {"TRIFORGE_HIGH_PRECISION": "1", "TRIFORGE_LM_HEAD_Q8": "1"}),
    "BASE_DEFAULT": (4, {}),
    "LEGACY_KV_INT4": (4, {"TRIFORGE_KV_PRECISION": "int4"}),
    "A_GDN_FP32": (4, {"TRIFORGE_GDN_STATE": "fp32"}),
    "B_KV_BF16": (4, {"TRIFORGE_KV_PRECISION": "bf16"}),
    "C_LOSSY_Q4": (
        4,
        {
            "TRIFORGE_GGUF_DENSE_Q4": "1",
            "TRIFORGE_HOT_MOE_GGUF_MODE": "q4",
        },
    ),
}


def build_ppl_kl_corpora(corpus_file: str = "") -> list[tuple[str, str]]:
    if corpus_file:
        text = Path(corpus_file).read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError(f"corpus file is empty: {corpus_file}")
        return [("PPL_CUSTOM", text)]
    return [
        ("PPL_ZH_TECH", BUILTIN_PPL_ZH_TECH),
        ("PPL_CODE_RUST", BUILTIN_PPL_CODE_RUST),
    ]


def compute_kl_metrics(ref_entry: dict[str, Any], cand_resp: dict[str, Any]) -> dict[str, Any]:
    ref_ids = ref_entry.get("token_ids", [])
    cand_ids = cand_resp.get("token_ids", [])
    if ref_ids != cand_ids:
        raise ValueError(
            f"token_ids mismatch between reference ({len(ref_ids)}) and candidate ({len(cand_ids)})"
        )
    ref_positions = ref_entry.get("positions", [])
    cand_positions = cand_resp.get("positions", [])
    if len(ref_positions) != len(cand_positions) or not ref_positions:
        raise ValueError(
            f"position count mismatch: ref={len(ref_positions)} cand={len(cand_positions)}"
        )

    kl_vals: list[float] = []
    top1_hits = 0
    top5_hits = 0
    target_err_sum = 0.0
    ref_tail_sum = 0.0

    for rp, cp in zip(ref_positions, cand_positions):
        p_top_ids = rp["top_ids"]
        p_logps = rp["top_logps"]
        p_tail = float(rp.get("tail_prob", 0.0))
        q_logps = cp["probe_logps"]
        q_tail = float(cp.get("probe_tail_prob", 0.0))
        if len(p_logps) != len(q_logps):
            raise ValueError(
                f"probe_logps length mismatch at pos {rp.get('pos')}: "
                f"ref={len(p_logps)} cand={len(q_logps)}"
            )

        kl_i = 0.0
        for lp_p, lp_q in zip(p_logps, q_logps):
            p_val = math.exp(lp_p)
            if p_val > 0.0:
                kl_i += p_val * (lp_p - lp_q)
        if p_tail > 1e-12:
            kl_i += p_tail * math.log(p_tail / max(q_tail, 1e-12))
        if kl_i < 0.0:
            kl_i = 0.0
        kl_vals.append(kl_i)
        ref_tail_sum += p_tail

        c_top_ids = cp["top_ids"]
        if c_top_ids and p_top_ids:
            if c_top_ids[0] == p_top_ids[0]:
                top1_hits += 1
            if c_top_ids[0] in p_top_ids[:5]:
                top5_hits += 1

        target_err_sum += abs(float(cp["target_logp"]) - float(rp["target_logp"]))

    n = len(kl_vals)
    kl_sorted = sorted(kl_vals)
    p95_idx = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
    ref_ppl = float(ref_entry["ppl"])
    cand_ppl = float(cand_resp["ppl"])
    return {
        "kl_mean": sum(kl_vals) / n,
        "kl_p95": kl_sorted[p95_idx],
        "kl_max": kl_sorted[-1],
        "top1_agree": top1_hits / n,
        "top5_agree": top5_hits / n,
        "target_logp_mae": target_err_sum / n,
        "ref_ppl": ref_ppl,
        "delta_ppl": cand_ppl - ref_ppl,
        "ppl_ratio": cand_ppl / ref_ppl if ref_ppl > 0.0 else 0.0,
        "ref_tail_prob_mean": ref_tail_sum / n,
    }


def run_ppl_kl_suite(
    port: int,
    pid: int,
    label: str,
    *,
    top_k: int = 64,
    chunk_size: int = 64,
    corpus_file: str = "",
    max_eval_tokens: int = 0,
    eval_offset: int = 0,
    kl_ref: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    corpora = build_ppl_kl_corpora(corpus_file)
    ref_corpora = kl_ref.get("corpora", {}) if kl_ref else {}

    results: dict[str, Any] = {}
    full_corpora: dict[str, Any] = {}
    last_meta: dict[str, Any] = {}

    total_eval_toks = 0
    weighted_nll = 0.0
    weighted_ent = 0.0
    weighted_kl = 0.0
    weighted_top1 = 0.0
    weighted_top5 = 0.0
    weighted_mae = 0.0
    weighted_ref_nll = 0.0
    max_kl_all = 0.0
    has_kl_all = bool(kl_ref)

    for name, text in corpora:
        ref_entry = ref_corpora.get(name)
        if ref_entry is not None:
            probe_ids = [p["top_ids"] for p in ref_entry["positions"]]
            resp = http_post_eval_logprobs(
                port,
                token_ids=ref_entry["token_ids"],
                top_k=top_k,
                chunk_size=chunk_size,
                eval_offset=int(ref_entry.get("eval_offset", 0)),
                return_positions=True,
                probe_ids=probe_ids,
            )
        else:
            resp = http_post_eval_logprobs(
                port,
                text=text,
                top_k=top_k,
                chunk_size=chunk_size,
                max_tokens=max_eval_tokens,
                eval_offset=eval_offset,
                return_positions=True,
            )

        last_meta = resp
        eval_n = int(resp["eval_tokens"])
        used_offset = int(resp.get("eval_offset", 0))
        prefix_ms = float(resp.get("prefix_ms", 0.0))
        ppl = float(resp["ppl"])
        mean_nll = float(resp["mean_nll"])
        mean_ent = float(resp["mean_entropy"])
        eval_ms = float(resp["eval_ms"])
        eval_tps = float(resp.get("eval_tok_per_sec", 0.0))

        summary: dict[str, Any] = {
            "precision_profile": resp.get("precision_profile", ""),
            "qsa_kv_precision": resp.get("qsa_kv_precision", ""),
            "gdn_state_precision": resp.get("gdn_state_precision", ""),
            "sensitive_bf16": resp.get("sensitive_bf16", False),
            "weight_backend": resp.get("weight_backend", ""),
            "silicon_route": resp.get("silicon_route", ""),
            "total_tokens": int(resp.get("total_tokens", 0)),
            "eval_offset": used_offset,
            "eval_tokens": eval_n,
            "ppl": round(ppl, 6),
            "mean_nll": round(mean_nll, 6),
            "mean_entropy": round(mean_ent, 6),
            "prefix_ms": round(prefix_ms, 2),
            "eval_ms": round(eval_ms, 2),
            "eval_tok_per_sec": round(eval_tps, 2),
            "disp": int(resp.get("rocm_kernel_dispatches", 0)),
            "ws_gib": round(get_pid_ws_gib(pid), 2),
            "free_gib": round(get_free_ram_gib(), 2),
            "wall_s": resp.get("_wall_s", 0.0),
        }

        kl_str = ""
        if ref_entry is not None:
            kl_m = compute_kl_metrics(ref_entry, resp)
            for k, v in kl_m.items():
                summary[k] = round(v, 8) if isinstance(v, float) else v
            weighted_kl += kl_m["kl_mean"] * eval_n
            weighted_top1 += kl_m["top1_agree"] * eval_n
            weighted_top5 += kl_m["top5_agree"] * eval_n
            weighted_mae += kl_m["target_logp_mae"] * eval_n
            weighted_ref_nll += float(ref_entry["mean_nll"]) * eval_n
            max_kl_all = max(max_kl_all, kl_m["kl_max"])
            kl_str = (
                f" kl={kl_m['kl_mean']:.6f} p95={kl_m['kl_p95']:.6f} max={kl_m['kl_max']:.6f}"
                f" top1={kl_m['top1_agree']:.4f} top5={kl_m['top5_agree']:.4f}"
                f" dppl={kl_m['delta_ppl']:+.4f}"
            )
        else:
            has_kl_all = False

        pre_str = f" pre_ms={prefix_ms:.0f}" if prefix_ms > 0.0 else ""
        print(
            f"[{label}:{name}] tok={eval_n} off={used_offset}{pre_str} ppl={ppl:.4f} nll={mean_nll:.4f} "
            f"ent={mean_ent:.4f} tps={eval_tps:.2f} disp={summary['disp']}{kl_str} "
            f"WS={summary['ws_gib']}GiB Free={summary['free_gib']}GiB",
            flush=True,
        )
        results[name] = summary
        full_corpora[name] = {
            "token_ids": resp["token_ids"],
            "eval_offset": used_offset,
            "eval_tokens": eval_n,
            "ppl": ppl,
            "mean_nll": mean_nll,
            "mean_entropy": mean_ent,
            "positions": resp["positions"],
        }
        total_eval_toks += eval_n
        weighted_nll += mean_nll * eval_n
        weighted_ent += mean_ent * eval_n

    if total_eval_toks > 0:
        agg_nll = weighted_nll / total_eval_toks
        agg_ppl = math.exp(min(agg_nll, 100.0))
        agg: dict[str, Any] = {
            "eval_tokens": total_eval_toks,
            "mean_nll": round(agg_nll, 6),
            "ppl": round(agg_ppl, 6),
            "mean_entropy": round(weighted_ent / total_eval_toks, 6),
        }
        if has_kl_all:
            ref_agg_nll = weighted_ref_nll / total_eval_toks
            ref_agg_ppl = math.exp(min(ref_agg_nll, 100.0))
            agg["kl_mean"] = round(weighted_kl / total_eval_toks, 8)
            agg["kl_max"] = round(max_kl_all, 8)
            agg["top1_agree"] = round(weighted_top1 / total_eval_toks, 6)
            agg["top5_agree"] = round(weighted_top5 / total_eval_toks, 6)
            agg["target_logp_mae"] = round(weighted_mae / total_eval_toks, 8)
            agg["ref_ppl"] = round(ref_agg_ppl, 6)
            agg["delta_ppl"] = round(agg_ppl - ref_agg_ppl, 6)
            agg["ppl_ratio"] = round(agg_ppl / ref_agg_ppl if ref_agg_ppl > 0.0 else 0.0, 6)
            kl_agg = (
                f" kl={agg['kl_mean']:.6f} top1={agg['top1_agree']:.4f}"
                f" top5={agg['top5_agree']:.4f} dppl={agg['delta_ppl']:+.4f}"
            )
        else:
            kl_agg = ""
        print(
            f"[{label}:PPL_AGG] tok={total_eval_toks} ppl={agg_ppl:.4f} nll={agg_nll:.4f}"
            f"{kl_agg}",
            flush=True,
        )
        results["AGGREGATE"] = agg

    full_ref_payload = {
        "schema": "triforge-kl-ref-v1",
        "label": label,
        "precision_profile": last_meta.get("precision_profile", ""),
        "qsa_kv_precision": last_meta.get("qsa_kv_precision", ""),
        "gdn_state_precision": last_meta.get("gdn_state_precision", ""),
        "sensitive_bf16": last_meta.get("sensitive_bf16", False),
        "weight_backend": last_meta.get("weight_backend", ""),
        "top_k": top_k,
        "corpora": full_corpora,
    }
    return results, full_ref_payload


def format_report(all_runs: dict[str, Any]) -> str:
    lines = ["=== TriForge Anti-Noise A/B Report ==="]
    for label, data in all_runs.items():
        lines.append(f"\n================ {label} ================")
        for task, m in data.items():
            if not isinstance(m, dict):
                lines.append(f"{task}: {m}")
                continue
            summary = {
                k: v
                for k, v in m.items()
                if k not in ("content", "positions", "token_ids")
            }
            lines.append(f"\n--- {label}:{task} ---")
            lines.append(json.dumps(summary, ensure_ascii=False))
            if "content" in m:
                lines.append(m["content"])
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Anti-noise quality & perf A/B harness for TriForge.")
    ap.add_argument(
        "--mode",
        choices=["quality", "perf", "longctx-stress", "ppl-kl", "speed"],
        default="quality",
    )
    ap.add_argument("--ab-bits", action="store_true", help="Run BITS=4 then BITS=3 with cooldown.")
    ap.add_argument(
        "--ab-precision",
        action="store_true",
        help="Run GGUF precision ablation matrix (REF_HP -> BASE_DEFAULT -> LEGACY_KV_INT4 -> A_GDN_FP32; optional B_KV_BF16/C_LOSSY_Q4 via --presets).",
    )
    ap.add_argument(
        "--presets",
        default="",
        help="Comma-separated subset of precision presets for --ab-precision.",
    )
    ap.add_argument("--bits", type=int, choices=[3, 4], default=4)
    ap.add_argument("--repeats", type=int, default=3, help="Passes for --mode speed (pass 0 = cold).")
    ap.add_argument("--cooldown-sec", type=int, default=20)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--port-base", type=int, default=18270)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--exe", default=DEFAULT_EXE)
    ap.add_argument("--label", default="", help="Optional custom run label for single-run mode.")
    ap.add_argument(
        "--with-ppl-kl",
        action="store_true",
        help="Also run the PPL/KL suite when --mode quality is selected.",
    )
    ap.add_argument("--kl-ref", default="", help="Path to reference logprob JSON for KL divergence.")
    ap.add_argument(
        "--save-kl-ref",
        default="",
        help="Save the first run's full logprob reference JSON to this path.",
    )
    ap.add_argument("--corpus-file", default="", help="Optional UTF-8 corpus file for PPL/KL eval.")
    ap.add_argument(
        "--max-eval-tokens",
        type=int,
        default=0,
        help="Optional token cap per corpus when creating a reference (0 = full passage).",
    )
    ap.add_argument(
        "--eval-offset",
        type=int,
        default=0,
        help="Prefill [0..eval_offset) without lm_head and evaluate PPL/KL on the tail window.",
    )
    ap.add_argument("--top-k", type=int, default=64, help="Top-k vocabulary entries saved per token.")
    ap.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        help="Teacher-forcing forward chunk size for /v1/eval/logprobs (1..=64).",
    )
    ap.add_argument(
        "--extra-env",
        action="append",
        default=[],
        help="Additional KEY=VAL environment variable passed to triforge.exe.",
    )
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    extra_env: dict[str, str] = {}
    for item in args.extra_env:
        if "=" not in item:
            print(f"[error] invalid --extra-env (expected KEY=VAL): {item}", file=sys.stderr)
            return 2
        k, v = item.split("=", 1)
        extra_env[k.strip()] = v

    active_kl_ref: dict[str, Any] | None = None
    if args.kl_ref:
        active_kl_ref = json.loads(Path(args.kl_ref).read_text(encoding="utf-8"))
        print(
            f"[kl-ref] loaded {args.kl_ref} "
            f"(label={active_kl_ref.get('label')}, profile={active_kl_ref.get('precision_profile')})",
            flush=True,
        )

    plan: list[tuple[str, int, int, dict[str, str]]] = []
    if args.ab_precision:
        chosen = (
            [p.strip() for p in args.presets.split(",") if p.strip()]
            if args.presets.strip()
            else list(DEFAULT_PRECISION_ORDER)
        )
        for idx, name in enumerate(chosen):
            if name not in PRECISION_PRESETS:
                print(
                    f"[error] unknown preset '{name}'; valid: {', '.join(PRECISION_PRESETS.keys())}",
                    file=sys.stderr,
                )
                return 2
            p_bits, p_env = PRECISION_PRESETS[name]
            merged = dict(p_env)
            merged.update(extra_env)
            plan.append((name, p_bits, args.port_base + idx, merged))
    elif args.ab_bits:
        plan = [
            ("BITS4", 4, args.port_base, dict(extra_env)),
            ("BITS3", 3, args.port_base + 1, dict(extra_env)),
        ]
    else:
        single_label = args.label.strip() or f"BITS{args.bits}"
        plan = [(single_label, args.bits, args.port_base, dict(extra_env))]

    run_ppl = args.mode == "ppl-kl" or (args.mode == "quality" and args.with_ppl_kl)
    all_runs: dict[str, Any] = {}
    all_failures: list[str] = []
    for idx, (label, bits, port, run_env) in enumerate(plan):
        if idx > 0 and args.cooldown_sec > 0:
            print(f"[cooldown] sleeping {args.cooldown_sec}s to reduce STAPM throttling...", flush=True)
            time.sleep(args.cooldown_sec)
        proc = None
        log_f = None
        try:
            log_file = Path(args.report).with_suffix(f".{label}.server.log") if args.report else None
            proc, _health, log_f = start_server(
                args.exe,
                args.model_dir,
                port,
                args.threads,
                bits,
                extra_env=run_env or None,
                log_path=log_file,
                clear_env_keys=PRECISION_ENV_KEYS if args.ab_precision else (),
            )
            if args.mode == "quality":
                all_runs[label] = run_quality_suite(port, proc.pid, label)
            elif args.mode == "longctx-stress":
                res, fails = run_longctx_stress_suite(port, proc.pid, label)
                all_runs[label] = res
                all_failures.extend(f"{label}: {f}" for f in fails)
            elif args.mode == "speed":
                all_runs[label] = run_speed_suite(
                    port, proc.pid, label, repeats=args.repeats, cooldown_sec=args.cooldown_sec
                )
            elif args.mode == "ppl-kl":
                ppl_res, ref_payload = run_ppl_kl_suite(
                    port,
                    proc.pid,
                    label,
                    top_k=args.top_k,
                    chunk_size=args.chunk_size,
                    corpus_file=args.corpus_file,
                    max_eval_tokens=args.max_eval_tokens,
                    eval_offset=args.eval_offset,
                    kl_ref=active_kl_ref,
                )
                all_runs[label] = ppl_res
                if idx == 0 and args.save_kl_ref:
                    ref_path = Path(args.save_kl_ref)
                    ref_path.parent.mkdir(parents=True, exist_ok=True)
                    ref_path.write_text(json.dumps(ref_payload, ensure_ascii=False), encoding="utf-8")
                    print(f"[kl-ref] saved to {ref_path}", flush=True)
                if idx == 0 and active_kl_ref is None and (args.ab_precision or args.ab_bits):
                    active_kl_ref = ref_payload
                    print(f"[kl-ref] using in-memory '{label}' as KL reference for subsequent runs", flush=True)
            else:
                perf_res = run_perf_suite(port, proc.pid, label)
                all_runs[label] = perf_res
                for case_name, m in perf_res.items():
                    if isinstance(m, dict) and "ct" in m and "content" in m:
                        ct = m.get("ct", 0)
                        content = m.get("content", "")
                        uniq = len({c for c in content if not c.isspace()})
                        if ct >= 16 and uniq <= 2:
                            all_failures.append(
                                f"{label}:{case_name} degenerate output collapse "
                                f"(ct={ct}, unique_chars={uniq})"
                            )
                if perf_res.get("PARITY_448_COLD_VS_WARM") is False:
                    all_failures.append(f"{label}: PARITY_448_COLD_VS_WARM is False")

            if run_ppl and args.mode == "quality":
                ppl_res, ref_payload = run_ppl_kl_suite(
                    port,
                    proc.pid,
                    label,
                    top_k=args.top_k,
                    chunk_size=args.chunk_size,
                    corpus_file=args.corpus_file,
                    max_eval_tokens=args.max_eval_tokens,
                    eval_offset=args.eval_offset,
                    kl_ref=active_kl_ref,
                )
                for k, v in ppl_res.items():
                    all_runs[label][f"PPLKL_{k}"] = v
                if idx == 0 and args.save_kl_ref:
                    ref_path = Path(args.save_kl_ref)
                    ref_path.parent.mkdir(parents=True, exist_ok=True)
                    ref_path.write_text(json.dumps(ref_payload, ensure_ascii=False), encoding="utf-8")
                    print(f"[kl-ref] saved to {ref_path}", flush=True)
                if idx == 0 and active_kl_ref is None and (args.ab_precision or args.ab_bits):
                    active_kl_ref = ref_payload
                    print(f"[kl-ref] using in-memory '{label}' as KL reference for subsequent runs", flush=True)

            if args.report:
                rp = Path(args.report)
                rp.parent.mkdir(parents=True, exist_ok=True)
                rp.write_text(format_report(all_runs), encoding="utf-8")
        finally:
            stop_server(proc, log_f, port)

    if args.report:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(format_report(all_runs), encoding="utf-8")
        print(f"[report] saved to {rp}", flush=True)

    if all_failures:
        print(f"[gate] FAILED ({len(all_failures)} issues):", flush=True)
        for msg in all_failures:
            print(f"  - {msg}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
