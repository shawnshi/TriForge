#!/usr/bin/env python3
"""High-speed, resumable, SHA256-verified downloader for unsloth/Qwen4-35B-A3B-GGUF (UD-Q4_K_XL) from ModelScope."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import requests
from requests.adapters import HTTPAdapter

BASE_URL = "https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/master"
DEFAULT_DEST_DIR = Path(r"D:\projects\TriForge\models\Qwen4-35B-A3B-GGUF\UD-Q4_K_XL")
DEFAULT_LOG_PATH = Path(r"D:\projects\TriForge\models\Qwen4-35B-A3B-GGUF\pull_modelscope.log")
TRIFORGE_EXE = Path(r"D:\projects\TriForge\target\release\triforge.exe")

CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB
HASH_BUF_SIZE = 16 * 1024 * 1024  # 16 MiB
DEFAULT_WORKERS = 12
MAX_RETRIES = 12
REDIRECT_CACHE_TTL = 300.0  # seconds
PROGRESS_INTERVAL = 10.0  # seconds
STATE_SAVE_EVERY_CHUNKS = 8
STATE_SAVE_INTERVAL = 5.0  # seconds
USER_AGENT = "curl/8.0"
REQ_TIMEOUT = (10, 60)
GIB = 1024 ** 3
MIB = 1024 ** 2


@dataclass(frozen=True)
class ShardSpec:
    rel_path: str
    filename: str
    total_size: int
    sha256: str


# Download smaller Shard 2 first for faster end-to-end verification, then Shard 1.
SHARDS: list[ShardSpec] = [
    ShardSpec(
        rel_path="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
        filename="Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
        total_size=11520258240,
        sha256="419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    ),
    ShardSpec(
        rel_path="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        filename="Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        total_size=25096552544,
        sha256="a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce",
    ),
]


class Logger:
    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp: TextIO = log_path.open("a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()

    def log(self, msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        with self._lock:
            print(line, flush=True)
            self._fp.write(line + "\n")
            self._fp.flush()

    def close(self) -> None:
        with self._lock:
            self._fp.close()


class RedirectResolver:
    """Short-TTL cache for ModelScope 302 redirect target (signed OSS URL)."""

    def __init__(self, resolve_url: str, session: requests.Session, logger: Logger) -> None:
        self._resolve_url = resolve_url
        self._session = session
        self._logger = logger
        self._lock = threading.Lock()
        self._cached_url: str | None = None
        self._cached_at: float = 0.0

    def get_url(self, force_refresh: bool = False) -> str:
        now = time.monotonic()
        with self._lock:
            if (
                not force_refresh
                and self._cached_url is not None
                and (now - self._cached_at) < REDIRECT_CACHE_TTL
            ):
                return self._cached_url
            try:
                resp = self._session.head(
                    self._resolve_url,
                    headers={"User-Agent": USER_AGENT},
                    allow_redirects=False,
                    timeout=REQ_TIMEOUT,
                )
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("Location")
                    if loc:
                        self._cached_url = loc
                        self._cached_at = now
                        return loc
                # Fall back to resolve URL itself so requests follows redirects directly.
                self._cached_url = self._resolve_url
                self._cached_at = now
                return self._resolve_url
            except Exception as exc:
                self._logger.log(f"WARN redirect probe failed, falling back to resolve URL: {exc}")
                return self._resolve_url

    def invalidate(self, bad_url: str) -> None:
        with self._lock:
            if self._cached_url == bad_url:
                self._cached_url = None
                self._cached_at = 0.0


def format_duration(seconds: float) -> str:
    if seconds < 0 or seconds != seconds or seconds == float("inf"):
        return "--:--:--"
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def compute_sha256(path: Path, total_size: int, logger: Logger, label: str) -> str:
    logger.log(f"Hashing {label} ({total_size / GIB:.3f} GiB) ...")
    t0 = time.monotonic()
    h = hashlib.sha256()
    read_bytes = 0
    last_log = t0
    with path.open("rb") as f:
        while True:
            buf = f.read(HASH_BUF_SIZE)
            if not buf:
                break
            h.update(buf)
            read_bytes += len(buf)
            now = time.monotonic()
            if now - last_log >= PROGRESS_INTERVAL:
                pct = (read_bytes / total_size * 100.0) if total_size else 100.0
                rate = read_bytes / MIB / max(now - t0, 1e-6)
                logger.log(f"  SHA256 {label}: {read_bytes / GIB:.2f}/{total_size / GIB:.2f} GiB ({pct:.1f}%) @ {rate:.1f} MiB/s")
                last_log = now
    dt = max(time.monotonic() - t0, 1e-6)
    digest = h.hexdigest()
    logger.log(f"SHA256 {label} done in {dt:.1f}s ({read_bytes / MIB / dt:.1f} MiB/s): {digest}")
    return digest


def load_state(state_path: Path, spec: ShardSpec) -> set[int]:
    if not state_path.exists():
        return set()
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            data.get("total_size") == spec.total_size
            and data.get("chunk_size") == CHUNK_SIZE
            and data.get("sha256") == spec.sha256
            and isinstance(data.get("done"), list)
        ):
            return {int(x) for x in data["done"]}
    except Exception:
        pass
    return set()


def save_state(state_path: Path, spec: ShardSpec, done_indices: set[int]) -> None:
    payload = {
        "total_size": spec.total_size,
        "chunk_size": CHUNK_SIZE,
        "sha256": spec.sha256,
        "done": sorted(done_indices),
    }
    tmp_path = state_path.with_suffix(state_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_path, state_path)


def chunk_bounds(idx: int, total_size: int) -> tuple[int, int, int]:
    start = idx * CHUNK_SIZE
    end = min(start + CHUNK_SIZE - 1, total_size - 1)
    return start, end, (end - start + 1)


def create_session(workers: int) -> requests.Session:
    session = requests.Session()
    pool_size = max(workers * 2, 16)
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=0)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def download_shard(spec: ShardSpec, dest_dir: Path, workers: int, logger: Logger) -> None:
    final_path = dest_dir / spec.filename
    part_path = dest_dir / f"{spec.filename}.part"
    state_path = dest_dir / f"{spec.filename}.state.json"
    resolve_url = f"{BASE_URL}/{spec.rel_path}"

    # Entry check: existing completed file.
    if final_path.exists():
        actual_size = final_path.stat().st_size
        if actual_size == spec.total_size:
            logger.log(f"{spec.filename} already exists with exact size ({actual_size} bytes). Verifying SHA256 ...")
            digest = compute_sha256(final_path, spec.total_size, logger, spec.filename)
            if digest.lower() == spec.sha256.lower():
                logger.log(f"SKIP {spec.filename}: SHA256 verified OK.")
                return
            logger.log(f"ERROR: Existing {spec.filename} SHA256 mismatch! expected={spec.sha256} actual={digest}")
            raise RuntimeError(f"Existing file SHA256 mismatch for {spec.filename}")
        logger.log(
            f"WARN: Existing {spec.filename} has wrong size ({actual_size} != {spec.total_size}); will re-download via .part."
        )

    total_chunks = (spec.total_size + CHUNK_SIZE - 1) // CHUNK_SIZE

    # Prepare preallocated .part file and resume state.
    if not part_path.exists() or part_path.stat().st_size != spec.total_size:
        logger.log(f"Preallocating {part_path.name} ({spec.total_size / GIB:.3f} GiB, {total_chunks} chunks of {CHUNK_SIZE // MIB} MiB) ...")
        with part_path.open("wb") as f:
            f.truncate(spec.total_size)
        done: set[int] = set()
        save_state(state_path, spec, done)
    else:
        done = {i for i in load_state(state_path, spec) if 0 <= i < total_chunks}
        logger.log(f"Resuming {spec.filename}: {len(done)}/{total_chunks} chunks already recorded as done.")

    pending = [i for i in range(total_chunks) if i not in done]
    already_bytes = sum(chunk_bounds(i, spec.total_size)[2] for i in done)

    logger.log(
        f"START {spec.filename}: {spec.total_size / GIB:.3f} GiB | "
        f"done={len(done)}/{total_chunks} ({already_bytes / GIB:.3f} GiB) | "
        f"pending={len(pending)} | workers={workers}"
    )

    if pending:
        session = create_session(workers)
        resolver = RedirectResolver(resolve_url, session, logger)
        # Warm redirect cache once so initial workers don't stampede HEAD.
        resolver.get_url(force_refresh=True)

        file_lock = threading.Lock()
        state_lock = threading.Lock()
        stop_event = threading.Event()

        completed_since_save = 0
        last_save_time = time.monotonic()
        session_bytes = 0
        last_report_bytes = 0
        start_time = time.monotonic()
        last_report_time = start_time

        fp = part_path.open("r+b")

        def progress_loop() -> None:
            nonlocal last_report_bytes, last_report_time
            while not stop_event.wait(PROGRESS_INTERVAL):
                now = time.monotonic()
                with state_lock:
                    cur_session_bytes = session_bytes
                    cur_done_chunks = len(done)
                cur_total_bytes = already_bytes + cur_session_bytes
                dt_interval = max(now - last_report_time, 1e-6)
                dt_total = max(now - start_time, 1e-6)
                interval_rate = (cur_session_bytes - last_report_bytes) / MIB / dt_interval
                avg_rate = cur_session_bytes / MIB / dt_total
                remaining_bytes = max(spec.total_size - cur_total_bytes, 0)
                eta = remaining_bytes / (avg_rate * MIB) if avg_rate > 0.01 else float("inf")
                pct = cur_total_bytes / spec.total_size * 100.0
                logger.log(
                    f"PROGRESS {spec.filename}: {cur_total_bytes / GIB:.3f}/{spec.total_size / GIB:.3f} GiB "
                    f"({pct:.2f}%, {cur_done_chunks}/{total_chunks} chunks) | "
                    f"cur={interval_rate:.2f} MiB/s | avg={avg_rate:.2f} MiB/s | ETA={format_duration(eta)}"
                )
                last_report_bytes = cur_session_bytes
                last_report_time = now

        def fetch_chunk(idx: int) -> None:
            nonlocal completed_since_save, last_save_time, session_bytes
            start, end, expected_len = chunk_bounds(idx, spec.total_size)
            last_err: str | None = None
            for attempt in range(1, MAX_RETRIES + 1):
                if stop_event.is_set():
                    raise RuntimeError("Cancelled")
                url = resolver.get_url(force_refresh=False)
                headers = {
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": USER_AGENT,
                }
                try:
                    resp = session.get(url, headers=headers, timeout=REQ_TIMEOUT, allow_redirects=True)
                    if resp.status_code in (401, 403, 410):
                        last_err = f"HTTP {resp.status_code}"
                        resolver.invalidate(url)
                        # Also retry directly against resolve URL if redirected target rejected.
                        if url != resolve_url:
                            resolver.get_url(force_refresh=True)
                        delay = min(1.5 * (1.7 ** (attempt - 1)), 30.0)
                        if attempt >= 2:
                            logger.log(f"WARN chunk {idx} attempt {attempt}/{MAX_RETRIES}: {last_err}, retry in {delay:.1f}s")
                        time.sleep(delay)
                        continue
                    if resp.status_code == 429 or resp.status_code >= 500:
                        last_err = f"HTTP {resp.status_code}"
                        delay = min(2.0 * (1.8 ** (attempt - 1)), 45.0)
                        logger.log(f"WARN chunk {idx} attempt {attempt}/{MAX_RETRIES}: {last_err}, retry in {delay:.1f}s")
                        time.sleep(delay)
                        continue
                    if resp.status_code != 206:
                        last_err = f"unexpected HTTP {resp.status_code}"
                        delay = min(1.5 * (1.6 ** (attempt - 1)), 20.0)
                        logger.log(f"WARN chunk {idx} attempt {attempt}/{MAX_RETRIES}: {last_err}, retry in {delay:.1f}s")
                        time.sleep(delay)
                        continue
                    data = resp.content
                    if len(data) != expected_len:
                        last_err = f"short read {len(data)} != {expected_len}"
                        delay = min(1.0 * (1.5 ** (attempt - 1)), 15.0)
                        logger.log(f"WARN chunk {idx} attempt {attempt}/{MAX_RETRIES}: {last_err}, retry in {delay:.1f}s")
                        time.sleep(delay)
                        continue

                    with file_lock:
                        fp.seek(start)
                        fp.write(data)

                    with state_lock:
                        done.add(idx)
                        session_bytes += expected_len
                        completed_since_save += 1
                        now = time.monotonic()
                        if completed_since_save >= STATE_SAVE_EVERY_CHUNKS or (now - last_save_time) >= STATE_SAVE_INTERVAL:
                            with file_lock:
                                fp.flush()
                            save_state(state_path, spec, done)
                            completed_since_save = 0
                            last_save_time = now
                    return
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    delay = min(1.0 * (1.6 ** (attempt - 1)), 30.0)
                    if attempt >= 2 or "Connection" not in last_err:
                        logger.log(f"WARN chunk {idx} attempt {attempt}/{MAX_RETRIES}: {last_err}, retry in {delay:.1f}s")
                    time.sleep(delay)

            raise RuntimeError(f"Chunk {idx} ({start}-{end}) failed after {MAX_RETRIES} retries: {last_err}")

        reporter = threading.Thread(target=progress_loop, daemon=True)
        reporter.start()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futures = [ex.submit(fetch_chunk, idx) for idx in pending]
                for fut in concurrent.futures.as_completed(futures):
                    fut.result()
        except Exception:
            stop_event.set()
            raise
        finally:
            stop_event.set()
            reporter.join(timeout=2.0)
            with file_lock:
                fp.flush()
                os.fsync(fp.fileno())
            with state_lock:
                save_state(state_path, spec, done)
            fp.close()
            session.close()

        elapsed = max(time.monotonic() - start_time, 1e-6)
        logger.log(
            f"DOWNLOADED {spec.filename}: {len(done)}/{total_chunks} chunks | "
            f"session={session_bytes / GIB:.3f} GiB in {format_duration(elapsed)} "
            f"(avg={session_bytes / MIB / elapsed:.2f} MiB/s)"
        )

    if len(done) != total_chunks:
        raise RuntimeError(f"Incomplete chunk count for {spec.filename}: {len(done)} != {total_chunks}")

    # Full SHA256 verification on .part before atomic promote.
    digest = compute_sha256(part_path, spec.total_size, logger, part_path.name)
    if digest.lower() != spec.sha256.lower():
        logger.log(
            f"ERROR SHA256 MISMATCH for {spec.filename}! expected={spec.sha256} actual={digest}. "
            f"Keeping {part_path} and {state_path} for inspection."
        )
        raise RuntimeError(f"SHA256 mismatch for {spec.filename}")

    os.replace(part_path, final_path)
    if state_path.exists():
        state_path.unlink()
    logger.log(f"COMPLETE {spec.filename}: promoted to {final_path} ({spec.total_size} bytes, SHA256 OK)")


def run_inspect(dest_dir: Path, logger: Logger) -> int:
    if not TRIFORGE_EXE.exists():
        logger.log(f"SKIP inspect-gguf: {TRIFORGE_EXE} not found.")
        return 0
    cmd = [str(TRIFORGE_EXE), "inspect-gguf", str(dest_dir)]
    logger.log(f"RUN inspect-gguf: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.stdout:
        for line in proc.stdout.splitlines():
            logger.log(f"  [inspect] {line}")
    if proc.stderr:
        for line in proc.stderr.splitlines():
            logger.log(f"  [inspect:err] {line}")
    logger.log(f"inspect-gguf exit code: {proc.returncode}")
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Qwen4-35B-A3B UD-Q4_K_XL from ModelScope")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Concurrent chunk download workers")
    parser.add_argument("--dest-dir", type=Path, default=DEFAULT_DEST_DIR, help="Target directory for .gguf shards")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH, help="Log file path")
    args = parser.parse_args()

    if args.workers < 1 or args.workers > 64:
        print(f"Invalid --workers: {args.workers} (must be 1..64)", file=sys.stderr)
        return 2

    args.dest_dir.mkdir(parents=True, exist_ok=True)
    logger = Logger(args.log)
    try:
        logger.log(
            f"=== ModelScope UD-Q4_K_XL Pull Started | workers={args.workers} | "
            f"chunk={CHUNK_SIZE // MIB} MiB | dest={args.dest_dir} ==="
        )
        for spec in SHARDS:
            download_shard(spec, args.dest_dir, args.workers, logger)
        logger.log("=== All shards downloaded and SHA256-verified OK ===")
        rc = run_inspect(args.dest_dir, logger)
        if rc != 0:
            logger.log(f"ERROR: triforge.exe inspect-gguf failed with exit={rc}")
            return rc
        logger.log("=== ALL DONE ===")
        return 0
    except Exception as exc:
        logger.log(f"FATAL: {exc}")
        return 1
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
