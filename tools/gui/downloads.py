"""tools/gui/downloads.py - Shared background download manager (stdlib resumable HTTP + optional aria2c RPC).

Provides pause/resume/cancel, disk space checks, optional SHA-256 verification, atomic `.part` -> final rename,
and throttled progress callbacks suitable for SSE streaming to the Almond Desktop GUI.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class DownloadFile:
    url: str
    dest: Path
    size: int = 0
    sha256: str = ""
    label: str = ""
    downloaded: int = 0
    status: str = "pending"  # pending | active | paused | done | error | cancelled
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label or self.dest.name,
            "dest": str(self.dest),
            "size": int(self.size),
            "downloaded": int(self.downloaded),
            "status": self.status,
            "error": self.error,
        }


@dataclass
class DownloadJob:
    id: str
    kind: str  # "model" | "runtime"
    title: str
    dest_dir: Path
    files: list[DownloadFile]
    headers: dict[str, str] = field(default_factory=dict)
    use_aria2: bool = False
    conns: int = 4
    on_complete: Callable[["DownloadJob"], None] | None = None
    on_error: Callable[["DownloadJob", str], None] | None = None
    status: str = "queued"  # queued | running | paused | done | error | cancelled
    error: str = ""
    speed_bps: float = 0.0
    created_at: float = field(default_factory=time.time)
    finished_at: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    cancel_ev: threading.Event = field(default_factory=threading.Event, repr=False)
    pause_ev: threading.Event = field(default_factory=threading.Event, repr=False)
    aria2_proc: subprocess.Popen | None = field(default=None, repr=False)

    def totals(self) -> tuple[int, int, float | None]:
        total = sum(f.size for f in self.files)
        got = sum(f.downloaded for f in self.files)
        eta_s = ((total - got) / self.speed_bps) if (total > got and self.speed_bps > 0) else None
        return got, total, eta_s

    def to_dict(self) -> dict[str, Any]:
        got, total, eta_s = self.totals()
        pct = round((got / total) * 100, 1) if total > 0 else (100.0 if self.status == "done" else 0.0)
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "dest_dir": str(self.dest_dir),
            "status": self.status,
            "error": self.error,
            "downloaded": int(got),
            "total": int(total),
            "percent": pct,
            "speed_bps": round(float(self.speed_bps), 1),
            "eta_s": round(eta_s, 1) if eta_s is not None else None,
            "engine": "aria2c" if self.use_aria2 else "http",
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "meta": dict(self.meta),
            "files": [f.to_dict() for f in self.files],
        }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class DownloadManager:
    """Thread-safe background download manager with throttled progress notifications."""

    def __init__(self, on_update: Callable[[dict[str, Any]], None] | None = None):
        self._lock = threading.Lock()
        self._jobs: dict[str, DownloadJob] = {}
        self._on_update = on_update
        self._last_emit: dict[str, float] = {}

    def has_aria2(self) -> bool:
        return bool(shutil.which("aria2c"))

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_dict() for j in jobs[:40]]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.to_dict() if j else None

    def _emit(self, job: DownloadJob, force: bool = False):
        cb = self._on_update
        if cb is None:
            return
        now = time.monotonic()
        if not force and (now - self._last_emit.get(job.id, 0.0)) < 0.45:
            return
        self._last_emit[job.id] = now
        try:
            cb(job.to_dict())
        except Exception:
            pass

    def start(self, *, kind: str, title: str, dest_dir: Path, files: list[DownloadFile],
              headers: dict[str, str] | None = None, prefer_aria2: bool = True, conns: int = 4,
              meta: dict[str, Any] | None = None,
              on_complete: Callable[[DownloadJob], None] | None = None,
              on_error: Callable[[DownloadJob, str], None] | None = None,
              check_space: bool = True) -> DownloadJob:
        if not files:
            raise ValueError("No files selected for download.")
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        # Pre-seed existing partial/complete byte counts
        need_bytes = 0
        for f in files:
            part = f.dest.with_name(f.dest.name + ".part")
            if f.dest.is_file() and (not f.size or f.dest.stat().st_size == f.size):
                f.downloaded = f.dest.stat().st_size
                f.status = "done"
            elif part.is_file():
                f.downloaded = part.stat().st_size
                need_bytes += max(0, f.size - f.downloaded)
            elif f.dest.is_file():
                f.downloaded = f.dest.stat().st_size
                need_bytes += max(0, f.size - f.downloaded)
            else:
                need_bytes += max(0, f.size)

        if check_space and need_bytes > 0:
            free = shutil.disk_usage(dest_dir).free
            if need_bytes > free:
                raise ValueError(
                    f"Not enough disk space in {dest_dir}: "
                    f"{need_bytes / 2**30:.2f} GiB needed, {free / 2**30:.2f} GiB free."
                )

        use_aria2 = bool(prefer_aria2 and self.has_aria2() and kind == "model"
                         and not any(f.sha256 for f in files))
        job = DownloadJob(
            id=uuid.uuid4().hex[:12],
            kind=kind,
            title=title,
            dest_dir=dest_dir,
            files=files,
            headers=dict(headers or {}),
            use_aria2=use_aria2,
            conns=max(1, min(16, int(conns))),
            meta=dict(meta or {}),
            on_complete=on_complete,
            on_error=on_error,
        )
        with self._lock:
            self._jobs[job.id] = job
        self._emit(job, force=True)
        threading.Thread(target=self._run_job, args=(job,), daemon=True, name=f"almond-dl-{job.id}").start()
        return job

    def pause(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
        if not job or job.status not in ("running", "queued"):
            return False
        job.pause_ev.set()
        job.status = "paused"
        self._terminate_aria2(job)
        self._emit(job, force=True)
        return True

    def resume(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
        if not job or job.status not in ("paused", "error", "cancelled"):
            return False
        job.pause_ev.clear()
        job.cancel_ev.clear()
        job.error = ""
        for f in job.files:
            if f.status in ("paused", "error", "cancelled"):
                f.status = "pending"
                f.error = ""
        job.status = "queued"
        self._emit(job, force=True)
        threading.Thread(target=self._run_job, args=(job,), daemon=True, name=f"almond-dl-{job.id}").start()
        return True

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
        if not job:
            return False
        if job.status in ("done", "cancelled"):
            return True
        job.cancel_ev.set()
        job.status = "cancelled"
        self._terminate_aria2(job)
        for f in job.files:
            if f.status in ("pending", "active", "paused"):
                f.status = "cancelled"
        job.finished_at = time.time()
        self._emit(job, force=True)
        return True

    def shutdown(self):
        with self._lock:
            ids = list(self._jobs.keys())
        for jid in ids:
            job = self._jobs.get(jid)
            if job and job.status in ("running", "queued"):
                job.cancel_ev.set()
                self._terminate_aria2(job)

    @staticmethod
    def _terminate_aria2(job: DownloadJob):
        proc = job.aria2_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        job.aria2_proc = None

    def _run_job(self, job: DownloadJob):
        if job.cancel_ev.is_set() or job.pause_ev.is_set():
            return
        job.status = "running"
        job.speed_bps = 0.0
        self._emit(job, force=True)
        try:
            if job.use_aria2:
                self._run_aria2(job)
            else:
                self._run_http(job)
            if job.cancel_ev.is_set():
                job.status = "cancelled"
                job.speed_bps = 0.0
                job.finished_at = time.time()
                self._emit(job, force=True)
                return
            if job.pause_ev.is_set():
                job.status = "paused"
                job.speed_bps = 0.0
                self._emit(job, force=True)
                return
            # Run optional post-download hook (SHA-256 already checked per file)
            if job.on_complete is not None:
                job.on_complete(job)
            job.status = "done"
            job.speed_bps = 0.0
            job.finished_at = time.time()
            self._emit(job, force=True)
        except Exception as e:
            if job.cancel_ev.is_set():
                job.status = "cancelled"
            elif job.pause_ev.is_set():
                job.status = "paused"
            else:
                job.status = "error"
                job.error = str(e)
                if job.on_error is not None:
                    try:
                        job.on_error(job, str(e))
                    except Exception:
                        pass
            job.speed_bps = 0.0
            job.finished_at = time.time()
            self._emit(job, force=True)

    def _run_http(self, job: DownloadJob):
        t_window = time.monotonic()
        bytes_window = 0

        for f in job.files:
            if job.cancel_ev.is_set() or job.pause_ev.is_set():
                return
            if f.dest.is_file() and (not f.size or f.dest.stat().st_size == f.size):
                if f.sha256:
                    actual = sha256_file(f.dest)
                    if actual.lower() != f.sha256.lower():
                        raise ValueError(f"SHA-256 mismatch for {f.dest.name}: expected {f.sha256}, got {actual}")
                f.downloaded = f.dest.stat().st_size
                f.status = "done"
                self._emit(job, force=True)
                continue

            f.dest.parent.mkdir(parents=True, exist_ok=True)
            part = f.dest.with_name(f.dest.name + ".part")
            offset = part.stat().st_size if part.is_file() else 0
            if f.size and offset > f.size:
                part.unlink(missing_ok=True)
                offset = 0

            req_headers = {"User-Agent": "almond-desktop", **job.headers}
            if offset > 0:
                req_headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(f.url, headers=req_headers)
            f.status = "active"
            f.downloaded = offset
            self._emit(job, force=True)

            try:
                resp = urllib.request.urlopen(req, timeout=60)
            except urllib.error.HTTPError as e:
                if e.code == 416 and offset > 0:
                    # Server says range not satisfiable -> restart cleanly
                    part.unlink(missing_ok=True)
                    offset = 0
                    req_headers.pop("Range", None)
                    resp = urllib.request.urlopen(urllib.request.Request(f.url, headers=req_headers), timeout=60)
                else:
                    f.status = "error"
                    f.error = f"HTTP {e.code}: {e.reason}"
                    raise

            with resp:
                status_code = getattr(resp, "status", 200)
                if offset > 0 and status_code == 200:
                    # Server ignored Range header; overwrite from byte 0
                    offset = 0
                cl = resp.headers.get("Content-Length")
                if not f.size and cl and cl.isdigit():
                    f.size = offset + int(cl)
                mode = "ab" if offset > 0 else "wb"
                with part.open(mode) as out:
                    f.downloaded = offset
                    while True:
                        if job.cancel_ev.is_set() or job.pause_ev.is_set():
                            f.status = "cancelled" if job.cancel_ev.is_set() else "paused"
                            return
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        n = len(chunk)
                        f.downloaded += n
                        bytes_window += n
                        now = time.monotonic()
                        dt = now - t_window
                        if dt >= 0.45:
                            job.speed_bps = bytes_window / dt
                            t_window = now
                            bytes_window = 0
                            self._emit(job)

            if f.size and part.stat().st_size != f.size:
                f.status = "error"
                f.error = f"Size mismatch: got {part.stat().st_size}, expected {f.size}"
                raise ValueError(f"{f.dest.name}: {f.error}")

            if f.sha256:
                actual = sha256_file(part)
                if actual.lower() != f.sha256.lower():
                    part.unlink(missing_ok=True)
                    f.status = "error"
                    f.error = f"SHA-256 mismatch (expected {f.sha256[:12]}…, got {actual[:12]}…)"
                    raise ValueError(f"{f.dest.name}: {f.error}")

            os.replace(part, f.dest)
            f.downloaded = f.dest.stat().st_size
            f.status = "done"
            self._emit(job, force=True)

    def _run_aria2(self, job: DownloadJob):
        pending = [f for f in job.files if f.status != "done"]
        if not pending:
            return
        list_file = job.dest_dir / f".almond-dl-{job.id}.aria2"
        lines: list[str] = []
        for f in pending:
            f.dest.parent.mkdir(parents=True, exist_ok=True)
            lines += [f.url, f"  dir={f.dest.parent}", f"  out={f.dest.name}"]
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        secret = secrets.token_hex(16)
        log_file = job.dest_dir / f".almond-dl-{job.id}.log"

        cmd = [
            "aria2c", "-c", "-x", str(job.conns), "-s", str(job.conns),
            "-j", "1", "-k", "8M", "--file-allocation=none",
            "--auto-file-renaming=false", "-i", str(list_file),
            "--enable-rpc", "--rpc-listen-all=false",
            f"--rpc-listen-port={port}", f"--rpc-secret={secret}",
            "--quiet=true",
        ]
        for k, v in job.headers.items():
            cmd += ["--header", f"{k}: {v}"]

        with log_file.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        job.aria2_proc = proc

        def rpc(method: str, *params):
            body = json.dumps({"jsonrpc": "2.0", "id": "1", "method": method,
                               "params": [f"token:{secret}", *params]}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/jsonrpc", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=2) as r:
                return json.load(r)["result"]

        by_path = {str(f.dest.resolve()): f for f in job.files}
        keys = ["status", "completedLength", "totalLength", "downloadSpeed", "files", "errorMessage"]
        try:
            while True:
                if job.cancel_ev.is_set() or job.pause_ev.is_set():
                    try:
                        rpc("aria2.forceShutdown")
                    except OSError:
                        pass
                    self._terminate_aria2(job)
                    return
                if proc.poll() is not None:
                    # Check if everything finished cleanly
                    missing = [f.dest.name for f in job.files if not f.dest.is_file() or (f.size and f.dest.stat().st_size != f.size)]
                    if missing:
                        raise RuntimeError(f"aria2c exited ({proc.returncode}); incomplete: {', '.join(missing[:3])}")
                    break
                try:
                    tasks = (rpc("aria2.tellActive", keys)
                             + rpc("aria2.tellWaiting", 0, 1000, keys)
                             + rpc("aria2.tellStopped", 0, 1000, keys))
                except OSError:
                    time.sleep(0.3)
                    continue
                speed = 0
                done_cnt = err_cnt = 0
                err_msg = ""
                for t in tasks:
                    p_str = t["files"][0]["path"] if t.get("files") else ""
                    f = by_path.get(str(Path(p_str).resolve())) if p_str else None
                    if f is None:
                        continue
                    c = int(t.get("completedLength") or 0)
                    sp = int(t.get("downloadSpeed") or 0)
                    st = t.get("status")
                    if st == "complete":
                        f.downloaded = f.size or c
                        f.status = "done"
                        done_cnt += 1
                    elif st == "error":
                        f.downloaded = c
                        f.status = "error"
                        f.error = str(t.get("errorMessage") or "download error")
                        err_msg = f.error
                        err_cnt += 1
                    elif st == "active":
                        f.downloaded = c
                        f.status = "active"
                        speed += sp
                    else:
                        f.downloaded = c
                        f.status = "pending"
                job.speed_bps = float(speed)
                self._emit(job)
                if done_cnt + err_cnt == len(pending) and tasks:
                    try:
                        rpc("aria2.shutdown")
                    except OSError:
                        pass
                    if err_cnt:
                        raise RuntimeError(err_msg or f"{err_cnt} file(s) failed")
                    break
                time.sleep(0.5)
        finally:
            self._terminate_aria2(job)
            list_file.unlink(missing_ok=True)
            log_file.unlink(missing_ok=True)
