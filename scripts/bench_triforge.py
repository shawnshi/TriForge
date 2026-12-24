#!/usr/bin/env python3
"""Anti-noise quality & performance A/B harness for TriForge (stdlib only)."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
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

DEFAULT_MODEL_DIR = r"D:\projects\TriForge\models\Qwen4-35B-A3B-unsloth-bnb-4bit"
DEFAULT_EXE = r"D:\projects\TriForge\target\release\triforge.exe"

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
    if os.name != "nt":
        return -1.0
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        return -1.0
    try:
        pmc = _ProcessMemoryCounters()
        pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024.0**3)
    finally:
        k32.CloseHandle(handle)
    return -1.0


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
) -> tuple[subprocess.Popen[bytes], dict[str, Any], Any]:
    kill_port_listener(port)
    env = os.environ.copy()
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
    deadline = time.time() + 180.0
    health: dict[str, Any] = {}
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"triforge.exe exited early with code {proc.returncode}")
        try:
            health = http_get_json(f"http://127.0.0.1:{port}/health", timeout=2.0)
            if health.get("status") == "ok" and health.get("safetensors_loaded"):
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
        f"[health] port={port} bits={bits} rocm={health.get('rocm_gfx1150_active')} "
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
        http_post_chat(port, [{"role": "user", "content": t3_turn1_prompt}], max_tokens=1200),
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
            max_tokens=1200,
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
                if k not in ("content",)
            }
            lines.append(f"\n--- {label}:{task} ---")
            lines.append(json.dumps(summary, ensure_ascii=False))
            if "content" in m:
                lines.append(m["content"])
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Anti-noise quality & perf A/B harness for TriForge.")
    ap.add_argument("--mode", choices=["quality", "perf", "longctx-stress"], default="quality")
    ap.add_argument("--ab-bits", action="store_true", help="Run BITS=4 then BITS=3 with cooldown.")
    ap.add_argument("--bits", type=int, choices=[3, 4], default=3)
    ap.add_argument("--cooldown-sec", type=int, default=20)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--port-base", type=int, default=18270)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--exe", default=DEFAULT_EXE)
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    plan = [("BITS4", 4, args.port_base), ("BITS3", 3, args.port_base + 1)] if args.ab_bits else [
        (f"BITS{args.bits}", args.bits, args.port_base)
    ]

    all_runs: dict[str, Any] = {}
    all_failures: list[str] = []
    for idx, (label, bits, port) in enumerate(plan):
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
                log_path=log_file,
            )
            if args.mode == "quality":
                all_runs[label] = run_quality_suite(port, proc.pid, label)
            elif args.mode == "longctx-stress":
                res, fails = run_longctx_stress_suite(port, proc.pid, label)
                all_runs[label] = res
                all_failures.extend(f"{label}: {f}" for f in fails)
            else:
                all_runs[label] = run_perf_suite(port, proc.pid, label)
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
