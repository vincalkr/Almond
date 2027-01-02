"""tools/gui/bridge.py - Local HTTP + SSE bridge connecting the Desktop GUI to tools/cli/.

Binds strictly to 127.0.0.1 with a per-session random bearer token (X-Almond-Token header, or ?token= for SSE/audio).
Reuses almond_cli.Chat, Agent, Orchestrator, doc_index, scheduler, gui_portal and local/chats/ directly.
"""
from __future__ import annotations

import base64
import codecs
import collections
import difflib
import hashlib
import hmac
import http.client
import json
import mimetypes
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid

try:
    import fcntl
    import pty
    import select
    import struct
    import termios
    _HAS_PTY = True
except ImportError:
    _HAS_PTY = False
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
import sys

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    _MEIPASS = Path(sys._MEIPASS)
    WEB_DIR = _MEIPASS / "web"
    ASSETS_DIR = _MEIPASS / "assets"
    VERSION_ROOT = _MEIPASS
    for _p in (str(_MEIPASS / "tools" / "common"), str(_MEIPASS)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import client as _client  # noqa: E402
    ROOT = _client.resolve_root(__file__, parents=2)
    WINDOW_SCRIPT = _MEIPASS / "window.py"
else:
    WEB_DIR = Path(__file__).resolve().parent / "web"
    ASSETS_DIR = Path(__file__).resolve().parent / "assets"
    ROOT = Path(__file__).resolve().parents[2]
    VERSION_ROOT = ROOT
    if str(ROOT / "tools" / "common") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools" / "common"))
    import client as _client  # noqa: E402
    WINDOW_SCRIPT = Path(__file__).resolve().parent / "window.py"
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
from version import version_info as _version_info  # noqa: E402
MAX_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB (images / audio uploads)
_MAX_CLIP_IMAGE_BYTES = 20 * 1024 * 1024
_CLIP_IMAGE_MIMES = (
    ("image/png", "png"),
    ("image/jpeg", "jpg"),
    ("image/webp", "webp"),
    ("image/gif", "gif"),
    ("image/bmp", "bmp"),
)


def _read_clipboard_image() -> dict[str, Any]:
    """Read an image from the OS clipboard (Wayland wl-paste / X11 xclip) for WebKit2GTK fallback."""
    candidates: list[tuple[list[str], list[str]]] = []
    if shutil.which("wl-paste") and os.environ.get("WAYLAND_DISPLAY"):
        candidates.append((["wl-paste", "--list-types"], ["wl-paste", "--no-newline", "--type"]))
    if shutil.which("xclip") and os.environ.get("DISPLAY"):
        candidates.append((
            ["xclip", "-selection", "clipboard", "-t", "TARGETS", "-o"],
            ["xclip", "-selection", "clipboard", "-o", "-t"],
        ))
    for list_cmd, read_prefix in candidates:
        try:
            r = subprocess.run(list_cmd, capture_output=True, text=True, timeout=2, check=False)
            if r.returncode != 0:
                continue
            types = {line.strip() for line in (r.stdout or "").splitlines() if line.strip()}
            for mime, ext in _CLIP_IMAGE_MIMES:
                if mime in types:
                    data = subprocess.run(
                        [*read_prefix, mime],
                        capture_output=True, timeout=4, check=False,
                    )
                    raw = data.stdout or b""
                    if data.returncode == 0 and 0 < len(raw) <= _MAX_CLIP_IMAGE_BYTES:
                        b64 = base64.b64encode(raw).decode("ascii")
                        return {
                            "ok": True,
                            "mime": mime,
                            "name": f"clipboard.{ext}",
                            "data_url": f"data:{mime};base64,{b64}",
                        }
        except (OSError, subprocess.TimeoutExpired):
            continue
    return {"ok": False}

_MIME_EXTRA = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".woff2": "font/woff2",
}


class EventBus:
    """Thread-safe SSE event broadcaster with bounded history and per-client queues."""

    def __init__(self, maxlen: int = 200):
        self._lock = threading.Lock()
        self._subs: list[queue.Queue] = []
        self._seq = 0
        self._history: collections.deque[tuple[int, str, dict]] = collections.deque(maxlen=maxlen)

    def publish(self, event: str, data: dict[str, Any], record: bool = True):
        with self._lock:
            self._seq += 1
            seq = self._seq
            item = (seq, event, data)
            if record:
                self._history.append(item)
            dead = []
            for q in self._subs:
                try:
                    q.put_nowait(item)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                try:
                    self._subs.remove(q)
                except ValueError:
                    pass

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=2048)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue):
        with self._lock:
            try:
                self._subs.remove(q)
            except ValueError:
                pass


def _safe_json_val(v: Any) -> Any:
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, (set, tuple)):
        return list(v)
    return v


def _chat_lock_record(d: Any) -> dict[str, Any] | None:
    if not isinstance(d, dict):
        return None
    lock = d.get("password_lock")
    if isinstance(lock, dict) and lock.get("alg") == "scrypt" and lock.get("salt") and lock.get("hash"):
        return lock
    return None


def _hash_chat_password(password: str) -> dict[str, Any]:
    salt = secrets.token_bytes(16)
    n, r, p = 16384, 8, 1
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    return {"alg": "scrypt", "n": n, "r": r, "p": p, "salt": salt.hex(), "hash": dk.hex()}


def _verify_chat_password(password: str, lock: dict[str, Any] | None) -> bool:
    if not isinstance(lock, dict) or not password:
        return False
    if lock.get("alg") != "scrypt":
        return False
    try:
        salt = bytes.fromhex(str(lock["salt"]))
        expected = bytes.fromhex(str(lock["hash"]))
        n = int(lock.get("n") or 16384)
        r = int(lock.get("r") or 8)
        p = int(lock.get("p") or 1)
        got = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=len(expected))
    except (KeyError, TypeError, ValueError):
        return False
    return hmac.compare_digest(got, expected)


def _fmt_sse(seq: int | None, event: str, data: dict[str, Any]) -> bytes:
    payload = json.dumps(data, ensure_ascii=False, default=_safe_json_val)
    lines = []
    if seq is not None:
        lines.append(f"id: {seq}")
    lines.append(f"event: {event}")
    lines.append(f"data: {payload}")
    return ("\n".join(lines) + "\n\n").encode("utf-8")


def _extract_images_and_text(content: Any) -> tuple[str, list[str]]:
    if isinstance(content, str):
        return content, []
    if isinstance(content, list):
        texts, imgs = [], []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                texts.append(str(part.get("text") or ""))
            elif part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url")
                if url:
                    imgs.append(str(url))
        return "\n".join(texts), imgs
    return str(content or ""), []


def _normalize_message(m: dict, idx: int, cli) -> dict:
    role = m.get("role") or ""
    text, imgs = _extract_images_and_text(m.get("content"))
    out: dict[str, Any] = {
        "id": idx,
        "role": role,
        "text": text,
        "images": imgs,
        "time": m.get("time") or "",
        "model": m.get("model") or "",
        "is_note": bool(role == "user" and cli.is_almond_note(m)),
        "is_compact": bool(role == "_compacted" or (role == "user" and cli.is_compact_notes(m))),
    }
    if m.get("reasoning_content"):
        out["reasoning"] = str(m["reasoning_content"])
    if m.get("tool_calls"):
        tcs = []
        for tc in m["tool_calls"]:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(parsed_args, dict):
                    parsed_args = {"raw": raw_args}
            except ValueError:
                parsed_args = {"raw": raw_args}
            name = str(fn.get("name") or "")
            is_gui = name in cli.GUI_NAMES
            if is_gui:
                label, detail = "computer use", cli.gui_what(name, parsed_args)
            else:
                label, detail = cli.format_tool_call(name, parsed_args)
            tcs.append({
                "id": str(tc.get("id") or ""),
                "name": name,
                "args": parsed_args,
                "label": label,
                "detail": detail,
                "is_gui": is_gui,
            })
        out["tool_calls"] = tcs
    if role == "tool":
        out["tool_call_id"] = str(m.get("tool_call_id") or "")
    if m.get("elapsed") is not None:
        try:
            out["elapsed"] = float(m["elapsed"])
        except (TypeError, ValueError):
            pass
    if m.get("when"):
        out["when"] = str(m["when"])
    return out


def _pick_native_dialog(kind: str, start: str = "", title: str = "") -> str | None:
    """Open a native GTK3 file/folder picker using /usr/bin/python3, falling back to zenity."""
    sys_py = "/usr/bin/python3"
    if os.path.exists(sys_py) and WINDOW_SCRIPT.is_file():
        flag = "--pick-dir" if kind == "dir" else "--pick-file"
        cmd = [sys_py, str(WINDOW_SCRIPT), flag]
        if start:
            cmd.append(start)
        if title:
            cmd.extend(["--title", title])
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if r.returncode == 0:
                val = r.stdout.strip()
                return val or None
            if r.returncode == 1:
                return None
        except (OSError, subprocess.SubprocessError):
            pass
    if shutil.which("zenity"):
        cmd = ["zenity", "--file-selection"]
        if kind == "dir":
            cmd.append("--directory")
        if title:
            cmd.extend(["--title", title])
        if start:
            cmd.extend(["--filename", start.rstrip("/") + "/"])
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if r.returncode == 0:
                return r.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def _compute_diff_payload(chat) -> dict[str, Any]:
    last = chat.agent.ckpt.last() if chat.agent else None
    if not last:
        return {"label": "", "files": []}
    label, saved = last
    files = []
    for fp, old in saved.items():
        fp_str = str(fp)
        if old is False:
            files.append({"path": fp_str, "status": "binary", "diff": "", "additions": 0, "deletions": 0})
            continue
        try:
            cur = fp.read_text(encoding="utf-8") if fp.is_file() else None
        except (OSError, UnicodeDecodeError):
            files.append({"path": fp_str, "status": "unreadable", "diff": "", "additions": 0, "deletions": 0})
            continue
        if old == cur:
            continue
        if old is None:
            status = "added"
        elif cur is None:
            status = "deleted"
        else:
            status = "modified"
        old_lines = [] if old is None else old.splitlines(keepends=True)
        cur_lines = [] if cur is None else cur.splitlines(keepends=True)
        from_name = "/dev/null" if old is None else f"a/{fp_str}"
        to_name = "/dev/null" if cur is None else f"b/{fp_str}"
        udiff = list(difflib.unified_diff(old_lines, cur_lines, fromfile=from_name, tofile=to_name))
        adds = sum(1 for l in udiff if l.startswith("+") and not l.startswith("+++"))
        dels = sum(1 for l in udiff if l.startswith("-") and not l.startswith("---"))
        files.append({
            "path": fp_str,
            "status": status,
            "diff": "".join(udiff),
            "additions": adds,
            "deletions": dels,
        })
    return {"label": str(label), "files": files}


# ---------------------------------------------------------------------------
# Git worktree inspection & Artifacts discovery / secure serving
# ---------------------------------------------------------------------------

_ARTIFACT_KINDS: dict[str, str] = {
    ".html": "html", ".htm": "html",
    ".svg": "svg",
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image",
    ".gif": "image", ".bmp": "image", ".ico": "image",
    ".md": "markdown", ".markdown": "markdown",
    ".pdf": "pdf",
    ".json": "code", ".css": "code", ".js": "code", ".mjs": "code",
    ".ts": "code", ".tsx": "code", ".jsx": "code", ".py": "code",
    ".sh": "code", ".yaml": "code", ".yml": "code", ".toml": "code",
    ".xml": "code", ".sql": "code", ".csv": "code",
    ".txt": "text", ".log": "text",
}

_SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__",
    "models", "third_party", "dist", "target", ".next", ".cache",
}
_MENTION_SKIP_PREFIXES = ("build-hip", "build-llama", "build-vision", "build-gpu")
_MENTION_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
_MENTION_MAX_TEXT_CHARS = 120_000
_MENTION_MAX_IMAGE_BYTES = 8 * 1024 * 1024


def list_workspace_files(chat, query: str = "", limit: int = 20, max_scan: int = 15_000) -> dict[str, Any]:
    """List files inside the active workspace matching `query` (case-insensitive substring/basename rank)."""
    cwd = _workspace_root(chat)
    q = str(query or "").strip().lower().replace("\\", "/").lstrip("./")
    limit = max(1, min(int(limit or 20), 60))
    matches: list[tuple[tuple[int, int, str], dict[str, Any]]] = []
    scanned = 0
    for root, dirs, files in os.walk(cwd, topdown=True):
        dirs[:] = sorted(
            d for d in dirs
            if d not in _SKIP_DIRS
            and not d.startswith(_MENTION_SKIP_PREFIXES)
            and d != "build"
        )
        root_p = Path(root)
        for fname in files:
            scanned += 1
            if scanned > max_scan:
                break
            full = root_p / fname
            try:
                rel = full.relative_to(cwd).as_posix()
            except ValueError:
                continue
            rel_l = rel.lower()
            name_l = fname.lower()
            if q and q not in rel_l:
                continue
            if not q:
                score = 0
            elif name_l == q:
                score = 0
            elif name_l.startswith(q):
                score = 1
            elif rel_l.startswith(q):
                score = 2
            elif q in name_l:
                score = 3
            else:
                score = 4
            try:
                size = int(full.stat().st_size)
            except OSError:
                continue
            ext = full.suffix.lower()
            matches.append(((score, len(rel), rel_l), {
                "path": rel,
                "name": fname,
                "size": size,
                "is_image": ext in _MENTION_IMAGE_EXTS,
            }))
        if scanned > max_scan:
            break
    matches.sort(key=lambda item: item[0])
    return {
        "root": str(cwd),
        "files": [m[1] for m in matches[:limit]],
        "truncated": scanned > max_scan,
    }


def read_workspace_file_attachment(chat, rel_path: str) -> tuple[int, dict[str, Any]]:
    """Read a workspace file safely for `@path` inclusion as a composer attachment."""
    raw = str(rel_path or "").strip()
    if not raw or raw.startswith("/") or raw.startswith("\\"):
        return 403, {"error": "forbidden"}
    rel_p = Path(raw)
    if ".." in rel_p.parts:
        return 403, {"error": "forbidden"}
    cwd = _workspace_root(chat)
    try:
        target = (cwd / rel_p).resolve()
    except OSError:
        return 403, {"error": "forbidden"}
    if not (target == cwd or cwd in target.parents):
        return 403, {"error": "forbidden"}
    if not target.is_file():
        return 404, {"error": "file not found"}
    try:
        st_info = target.stat()
        rel = target.relative_to(cwd).as_posix()
    except (OSError, ValueError) as e:
        return 500, {"error": str(e)}
    ext = target.suffix.lower()
    if ext in _MENTION_IMAGE_EXTS:
        if st_info.st_size > _MENTION_MAX_IMAGE_BYTES:
            return 413, {"error": f"image too large ({st_info.st_size} bytes; max {_MENTION_MAX_IMAGE_BYTES})"}
        try:
            data = target.read_bytes()
        except OSError as e:
            return 500, {"error": str(e)}
        mime = _guess_mime(target)
        b64 = base64.b64encode(data).decode("ascii")
        return 200, {
            "kind": "image",
            "name": rel,
            "path": rel,
            "size": int(st_info.st_size),
            "dataUrl": f"data:{mime};base64,{b64}",
        }
    try:
        raw_bytes = target.read_bytes()[: _MENTION_MAX_TEXT_CHARS * 4 + 1]
    except OSError as e:
        return 500, {"error": str(e)}
    if b"\0" in raw_bytes[:4096]:
        return 415, {"error": "binary file cannot be attached as text"}
    text = raw_bytes.decode("utf-8", errors="replace")
    truncated = st_info.st_size > _MENTION_MAX_TEXT_CHARS * 4 or len(text) > _MENTION_MAX_TEXT_CHARS
    if len(text) > _MENTION_MAX_TEXT_CHARS:
        text = text[:_MENTION_MAX_TEXT_CHARS]
    if truncated:
        text += f"\n\n... [truncated; total size {int(st_info.st_size)} bytes]"
    return 200, {
        "kind": "file",
        "name": rel,
        "path": rel,
        "size": int(st_info.st_size),
        "truncated": truncated,
        "text": text,
    }


def _workspace_root(chat) -> Path:
    return (chat.agent.root if chat.agent else Path.cwd()).resolve()


def _resolve_allowed_artifact(chat, raw_path: str, allow_user_refs: bool = True) -> Path | None:
    if not raw_path:
        return None
    cwd = _workspace_root(chat)
    p = Path(os.path.expanduser(raw_path))
    if not p.is_absolute():
        p = cwd / p
    try:
        resolved = p.resolve()
    except OSError:
        return None
    if not resolved.is_file():
        return None
    if resolved == cwd or cwd in resolved.parents:
        return resolved
    for d in getattr(chat, "allowed_dirs", None) or ():
        try:
            rd = Path(d).resolve()
            if resolved == rd or rd in resolved.parents:
                return resolved
        except OSError:
            continue
    tmp_dir = Path(tempfile.gettempdir()).resolve()
    if (getattr(chat, "allow_tmp", False) or getattr(chat, "yes", False)) and (
        resolved == tmp_dir or tmp_dir in resolved.parents
    ):
        return resolved
    if allow_user_refs and resolved.suffix.lower() in _ARTIFACT_KINDS:
        try:
            msgs = chat.full_history() if hasattr(chat, "full_history") else (getattr(chat, "messages", None) or [])
        except Exception:
            msgs = getattr(chat, "messages", None) or []
        if str(resolved) in _extract_user_ref_paths(msgs, cwd):
            return resolved
    return None


def _run_git(cwd: Path, *args: str, timeout: float = 3.0) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(
            ["git", "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _parse_numstat(output: str) -> dict[str, tuple[int | None, int | None]]:
    stats: dict[str, tuple[int | None, int | None]] = {}
    for line in output.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        a_s, d_s, fp = parts
        adds = None if a_s == "-" else int(a_s) if a_s.isdigit() else 0
        dels = None if d_s == "-" else int(d_s) if d_s.isdigit() else 0
        stats[fp] = (adds, dels)
    return stats


def git_status_payload(chat) -> dict[str, Any]:
    cwd = _workspace_root(chat)
    top = _run_git(cwd, "rev-parse", "--show-toplevel")
    if top is None or top.returncode != 0 or not top.stdout.strip():
        return {"is_repo": False, "cwd": str(cwd)}
    root = Path(top.stdout.strip()).resolve()
    st = _run_git(root, "status", "--porcelain=v1", "-b")
    if st is None or st.returncode != 0:
        return {"is_repo": False, "cwd": str(cwd)}
    unstaged_stats = _parse_numstat((_run_git(root, "diff", "--numstat") or subprocess.CompletedProcess([], 0, "")).stdout)
    staged_stats = _parse_numstat((_run_git(root, "diff", "--cached", "--numstat") or subprocess.CompletedProcess([], 0, "")).stdout)

    branch = ""
    ahead = 0
    behind = 0
    staged: list[dict[str, Any]] = []
    unstaged: list[dict[str, Any]] = []
    untracked: list[dict[str, Any]] = []

    for line in st.stdout.splitlines():
        if line.startswith("## "):
            hdr = line[3:]
            m_ab = re.search(r"\[([^\]]+)\]", hdr)
            if m_ab:
                ab_txt = m_ab.group(1)
                ma = re.search(r"ahead (\d+)", ab_txt)
                mb = re.search(r"behind (\d+)", ab_txt)
                ahead = int(ma.group(1)) if ma else 0
                behind = int(mb.group(1)) if mb else 0
            branch = hdr.split("...", 1)[0].split(" [", 1)[0].strip()
            continue
        if len(line) < 4:
            continue
        xy = line[:2]
        raw_path = line[3:]
        if " -> " in raw_path:
            raw_path = raw_path.split(" -> ", 1)[1]
        raw_path = raw_path.strip('"')
        abs_p = (root / raw_path).resolve()
        ext = abs_p.suffix.lower()
        previewable = ext in _ARTIFACT_KINDS and abs_p.is_file()
        x, y = xy[0], xy[1]
        if xy == "??":
            untracked.append({
                "path": raw_path,
                "status": "?",
                "additions": None,
                "deletions": None,
                "previewable": previewable,
                "abs_path": str(abs_p) if previewable else "",
            })
            continue
        if x not in (" ", "?"):
            adds, dels = staged_stats.get(raw_path, (0, 0))
            staged.append({
                "path": raw_path,
                "status": x,
                "additions": adds,
                "deletions": dels,
                "previewable": previewable,
                "abs_path": str(abs_p) if previewable else "",
            })
        if y not in (" ", "?"):
            adds, dels = unstaged_stats.get(raw_path, (0, 0))
            unstaged.append({
                "path": raw_path,
                "status": y,
                "additions": adds,
                "deletions": dels,
                "previewable": previewable,
                "abs_path": str(abs_p) if previewable else "",
            })

    log_r = _run_git(root, "log", "-n", "5", "--format=%h%x09%s")
    commits = []
    if log_r and log_r.returncode == 0:
        for line in log_r.stdout.splitlines():
            if "\t" in line:
                h, msg = line.split("\t", 1)
                commits.append({"hash": h, "subject": msg})

    return {
        "is_repo": True,
        "root": str(root),
        "cwd": str(cwd),
        "branch": branch or "HEAD",
        "ahead": ahead,
        "behind": behind,
        "staged": staged,
        "unstaged": unstaged,
        "untracked": untracked,
        "recent_commits": commits,
    }


def git_file_diff_payload(chat, rel_path: str, scope: str = "unstaged") -> tuple[int, dict[str, Any]]:
    cwd = _workspace_root(chat)
    top = _run_git(cwd, "rev-parse", "--show-toplevel")
    if top is None or top.returncode != 0 or not top.stdout.strip():
        return 400, {"error": "not a git repository"}
    root = Path(top.stdout.strip()).resolve()
    if not rel_path or rel_path.startswith("/") or ".." in Path(rel_path).parts:
        return 403, {"error": "forbidden path"}
    try:
        target = (root / rel_path).resolve()
    except OSError:
        return 403, {"error": "forbidden path"}
    if not (target == root or root in target.parents):
        return 403, {"error": "forbidden path"}

    scope = scope if scope in ("staged", "unstaged", "untracked") else "unstaged"
    diff_text = ""
    is_binary = False
    if scope == "untracked":
        if not target.is_file():
            return 404, {"error": "file not found"}
        try:
            raw = target.read_bytes()
        except OSError as e:
            return 500, {"error": str(e)}
        if b"\0" in raw[:8192]:
            is_binary = True
        else:
            txt = raw[:65536].decode("utf-8", errors="replace")
            lines = txt.splitlines()
            body = "".join(f"+{ln}\n" for ln in lines)
            diff_text = f"--- /dev/null\n+++ b/{rel_path}\n@@ -0,0 +1,{len(lines)} @@\n{body}"
            if len(raw) > 65536:
                diff_text += "\n... (truncated at 64 KB)\n"
    else:
        cmd = ["diff", "--cached", "--", rel_path] if scope == "staged" else ["diff", "--", rel_path]
        r = _run_git(root, *cmd)
        if r is not None and r.returncode == 0:
            diff_text = r.stdout
            if "Binary files " in diff_text and "@@" not in diff_text:
                is_binary = True
    if len(diff_text) > 120_000:
        diff_text = diff_text[:120_000] + "\n... (truncated at 120 KB)\n"
    return 200, {"path": rel_path, "scope": scope, "binary": is_binary, "diff": diff_text}


_CMD_WRITE_OUT_RE = re.compile(
    r"(?:^|\n)\s*(?:written|wrote|saved(?:\s+to)?|created|generated|output)\s*[:=]\s*['\"`]?([^\n'\"`|]+?\.[A-Za-z0-9]+)['\"`]?(?:\s|$)",
    re.IGNORECASE,
)
_CMD_REDIRECT_RE = re.compile(
    r"(?<![0-9&<>])>>?\s*['\"]?([~/A-Za-z0-9_.\-][A-Za-z0-9_./\-]*\.[A-Za-z0-9]+)['\"]?"
)
_CMD_PY_WRITE_RE = re.compile(
    r"""(?:open\(\s*['"]([^'"]+\.[A-Za-z0-9]+)['"]\s*,\s*['"][wa]|Path\(\s*['"]([^'"]+\.[A-Za-z0-9]+)['"]\s*\)\.write_(?:text|bytes))"""
)


_USER_REF_TAG_RE = re.compile(
    r'\[Reference artifact(?:\s+from session "([^"]*)")?:\s*`?([^\n`]+?)`?'
    r'(?:\s+\(\d+(?:[.,]\d+)?\s*(?:B|KB|MB|GB|KiB|MiB|GiB)\))?\s+—\s+[^\n]+\]'
)
_USER_BACKTICK_PATH_RE = re.compile(r'`((?:/|~/|[A-Za-z]:[\\/])[^`\n]+\.[A-Za-z0-9]{1,12})`')


def _extract_user_ref_info(msgs: list[dict[str, Any]], cwd: Path) -> dict[str, str]:
    """Return canonical path -> source_chat (empty string when unspecified)."""
    out: dict[str, str] = {}
    for m in msgs:
        if m.get("role") != "user":
            continue
        text, _ = _extract_images_and_text(m.get("content"))
        if not text or text.lstrip().startswith("[Almond, not the user]"):
            continue
        cands: list[tuple[str, str]] = []
        for rm in _USER_REF_TAG_RE.finditer(text):
            cands.append((rm.group(2).strip(), (rm.group(1) or "").strip()))
        for bm in _USER_BACKTICK_PATH_RE.finditer(text):
            cands.append((bm.group(1).strip(), ""))
        for p_str, src in cands:
            if not p_str:
                continue
            p = Path(os.path.expanduser(p_str))
            if not p.is_absolute():
                p = cwd / p
            try:
                rp = p.resolve()
            except OSError:
                continue
            if rp.is_file() and rp.suffix.lower() in _ARTIFACT_KINDS:
                key = str(rp)
                if key not in out or (src and not out[key]):
                    out[key] = src
    return out


def _extract_user_ref_paths(msgs: list[dict[str, Any]], cwd: Path) -> set[str]:
    return set(_extract_user_ref_info(msgs, cwd).keys())


def _find_source_chats_for_refs(chat, needed: set[str], cur_name: str) -> dict[str, str]:
    found: dict[str, str] = {}
    if not needed:
        return found
    home = str(Path.home())
    spellings: dict[str, list[str]] = {}
    for rp in needed:
        sp = [rp]
        if rp.startswith(home + os.sep):
            sp.append("~" + rp[len(home):])
        spellings[rp] = sp
    try:
        saved = chat.saved() if hasattr(chat, "saved") else []
    except Exception:
        saved = []
    cwd_default = _workspace_root(chat)
    for f, d in saved:
        stem = f.stem
        if cur_name and stem == cur_name:
            continue
        if not isinstance(d, dict) or _chat_lock_record(d) is not None:
            continue
        msgs = d.get("messages") or []
        raw_cwd = d.get("cwd") or d.get("root") or ""
        try:
            sess_cwd = Path(os.path.expanduser(str(raw_cwd))).resolve() if raw_cwd else cwd_default
        except OSError:
            sess_cwd = cwd_default
        created = _extract_artifact_paths_from_messages(msgs, sess_cwd)
        for rp in needed:
            if rp in created and rp not in found:
                found[rp] = stem
        if len(found) == len(needed):
            return found
        blob = "\n".join(
            _extract_images_and_text(m.get("content"))[0]
            for m in msgs
            if isinstance(m, dict)
        )
        for rp in needed:
            if rp not in found and any(s in blob for s in spellings[rp]):
                found[rp] = stem
        if len(found) == len(needed):
            return found
    return found


def _extract_artifact_paths_from_messages(msgs: list[dict[str, Any]], cwd: Path) -> set[str]:
    paths: set[str] = set()
    tool_names = {"write_file", "edit_file", "edit_files", "apply_patch"}
    tool_results: dict[str, str] = {}
    for m in msgs:
        if m.get("role") == "tool" and m.get("tool_call_id"):
            tool_results[str(m["tool_call_id"])] = str(m.get("content") or "")
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            tc_id = str(tc.get("id") or "")
            res_txt = tool_results.get(tc_id, "") if tc_id else ""
            res_low = res_txt.lstrip().lower()
            if res_low.startswith("denied") or res_low.startswith("error:"):
                continue
            if name == "run_command":
                # Skip failed shell commands (explicit non-zero exit code)
                m_exit = re.search(r"\[exit code\s+(-?\d+)\]\s*$", res_txt.strip())
                if m_exit and int(m_exit.group(1)) != 0:
                    continue
                for om in _CMD_WRITE_OUT_RE.finditer(res_txt):
                    cand = om.group(1).strip()
                    if cand:
                        paths.add(cand)
                raw_args = fn.get("arguments")
                try:
                    cargs = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except ValueError:
                    cargs = None
                cmd = str(cargs.get("command") or "") if isinstance(cargs, dict) else ""
                if cmd:
                    for rm in _CMD_REDIRECT_RE.finditer(cmd):
                        cand = rm.group(1).strip()
                        if cand and not cand.startswith("/dev/"):
                            paths.add(cand)
                    for pm in _CMD_PY_WRITE_RE.finditer(cmd):
                        cand = (pm.group(1) or pm.group(2) or "").strip()
                        if cand:
                            paths.add(cand)
                continue
            if name not in tool_names:
                continue
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except ValueError:
                    continue
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                continue
            if not isinstance(args, dict):
                continue
            if name == "apply_patch":
                for fp_match in re.findall(r"^\*\*\* (?:Add|Update) File:\s*(.+)$", str(args.get("patch") or ""), flags=re.M):
                    fp_clean = fp_match.strip()
                    if fp_clean:
                        paths.add(fp_clean)
                continue
            p_val = args.get("path")
            if isinstance(p_val, str) and p_val.strip():
                paths.add(p_val.strip())
            if isinstance(args.get("edits"), list):
                for ed in args["edits"]:
                    if isinstance(ed, dict) and isinstance(ed.get("path"), str):
                        paths.add(ed["path"].strip())
    out: set[str] = set()
    for p_str in paths:
        p = Path(os.path.expanduser(p_str))
        if not p.is_absolute():
            p = cwd / p
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp.is_file() and rp.suffix.lower() in _ARTIFACT_KINDS:
            out.add(str(rp))
    out.update(_extract_user_ref_paths(msgs, cwd))
    return out


def _extract_chat_artifact_paths(chat) -> set[str]:
    cwd = _workspace_root(chat)
    try:
        msgs = chat.full_history() if hasattr(chat, "full_history") else (getattr(chat, "messages", None) or [])
    except Exception:
        msgs = getattr(chat, "messages", None) or []
    return _extract_artifact_paths_from_messages(msgs, cwd)


def all_artifacts_payload(chat, include_current: bool = False) -> dict[str, Any]:
    """List artifacts created across saved chats that are accessible from the current session."""
    cwd = _workspace_root(chat)
    cur_name = getattr(chat, "name", "") or ""
    seen: dict[str, dict[str, Any]] = {}
    try:
        saved = chat.saved() if hasattr(chat, "saved") else []
    except Exception:
        saved = []
    for f, d in saved:
        stem = f.stem
        is_current = bool(cur_name and stem == cur_name)
        if is_current and not include_current:
            continue
        if not isinstance(d, dict) or (not is_current and _chat_lock_record(d) is not None):
            continue
        msgs = d.get("messages") or []
        raw_cwd = d.get("cwd") or d.get("root") or ""
        try:
            sess_cwd = Path(os.path.expanduser(str(raw_cwd))).resolve() if raw_cwd else cwd
        except OSError:
            sess_cwd = cwd
        for fp_str in _extract_artifact_paths_from_messages(msgs, sess_cwd):
            resolved = _resolve_allowed_artifact(chat, fp_str, allow_user_refs=False)
            if resolved is None:
                continue
            try:
                rp = resolved.resolve()
                if not rp.is_file():
                    continue
                ext = rp.suffix.lower()
                kind = _ARTIFACT_KINDS.get(ext)
                if not kind:
                    continue
                key = str(rp)
                if key in seen:
                    continue
                st = rp.stat()
                in_cwd = rp == cwd or cwd in rp.parents
                rel = str(rp.relative_to(cwd)) if in_cwd else str(rp)
                seen[key] = {
                    "path": key,
                    "rel": rel,
                    "name": rp.name,
                    "kind": kind,
                    "ext": ext,
                    "size": int(st.st_size),
                    "mtime": int(st.st_mtime),
                    "in_cwd": in_cwd,
                    "source_chat": stem,
                    "source_model": str(d.get("model") or ""),
                    "source_mtime": int(f.stat().st_mtime),
                    "is_current": is_current,
                }
            except OSError:
                continue
    items = sorted(seen.values(), key=lambda x: (-x["source_mtime"], -x["mtime"], x["name"]))
    return {"cwd": str(cwd), "items": items}


def artifacts_payload(chat) -> dict[str, Any]:
    cwd = _workspace_root(chat)
    cur_name = getattr(chat, "name", "") or ""
    try:
        msgs = chat.full_history() if hasattr(chat, "full_history") else (getattr(chat, "messages", None) or [])
    except Exception:
        msgs = getattr(chat, "messages", None) or []
    user_ref_map = _extract_user_ref_info(msgs, cwd)
    missing_src = {k for k, v in user_ref_map.items() if not v}
    if missing_src:
        inferred = _find_source_chats_for_refs(chat, missing_src, cur_name)
        for k, src in inferred.items():
            user_ref_map[k] = src
    from_chat_set = _extract_artifact_paths_from_messages(msgs, cwd)
    seen: dict[str, dict[str, Any]] = {}

    for fp_str in from_chat_set:
        resolved = _resolve_allowed_artifact(chat, fp_str)
        if resolved is None:
            continue
        try:
            rp = resolved.resolve()
            if not rp.is_file():
                continue
            ext = rp.suffix.lower()
            kind = _ARTIFACT_KINDS.get(ext)
            if not kind:
                continue
            key = str(rp)
            if key in seen:
                continue
            st = rp.stat()
            in_cwd = rp == cwd or cwd in rp.parents
            rel = str(rp.relative_to(cwd)) if in_cwd else str(rp)
            seen[key] = {
                "path": key,
                "rel": rel,
                "name": rp.name,
                "kind": kind,
                "ext": ext,
                "size": int(st.st_size),
                "mtime": int(st.st_mtime),
                "from_chat": True,
                "is_ref": key in user_ref_map,
                "source_chat": user_ref_map.get(key, ""),
                "in_cwd": in_cwd,
            }
        except OSError:
            continue

    items = sorted(seen.values(), key=lambda x: (-x["mtime"], x["rel"]))
    return {"cwd": str(cwd), "items": items}


def _guess_mime(p: Path) -> str:
    return _MIME_EXTRA.get(p.suffix.lower()) or mimetypes.guess_type(str(p))[0] or "application/octet-stream"


_UI_LANGS = {"it", "en", "fr", "de", "es"}
_UI_THEMES = {"dark", "light", "midnight", "tokyo", "catppuccin", "nord", "gruvbox", "paper"}
_UI_TABS = {"monitor", "agent", "orch", "diff", "git", "artifacts", "tasks"}
DEFAULT_GUI_THINK_LINES = 12


def _ui_prefs_path() -> Path:
    return _client.default_state_dir() / "gui-prefs.json"


def _sanitize_ui_prefs(raw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if raw.get("theme") in _UI_THEMES:
        out["theme"] = str(raw["theme"])
    if raw.get("lang") in _UI_LANGS:
        out["lang"] = str(raw["lang"])
    if "font_size" in raw:
        try:
            fs = int(round(float(raw["font_size"])))
            out["font_size"] = max(11, min(20, fs))
        except (TypeError, ValueError):
            pass
    for key, lo, hi in (("sidebar_w", 200, 520), ("inspector_w", 300, 720)):
        if key in raw:
            val = raw[key]
            if val is None:
                out[key] = None
            else:
                try:
                    n = int(round(float(val)))
                    out[key] = max(lo, min(hi, n))
                except (TypeError, ValueError):
                    pass
    for key in ("sidebar_open", "inspector_open", "show_thinking", "auto_start_router"):
        if isinstance(raw.get(key), bool):
            out[key] = raw[key]
    if "think_lines" in raw:
        val = raw["think_lines"]
        if val is None:
            out["think_lines"] = None
        else:
            try:
                n = int(round(float(val)))
                out["think_lines"] = max(0, min(100, n))
            except (TypeError, ValueError):
                pass
    if raw.get("inspector_tab") in _UI_TABS:
        out["inspector_tab"] = str(raw["inspector_tab"])
    if raw.get("server_mode") in ("bundled", "repo", "remote"):
        out["server_mode"] = str(raw["server_mode"])
    for key in ("data_dir", "models_dir"):
        if key in raw:
            val = raw[key]
            if val is None or str(val).strip() == "":
                out[key] = None
            else:
                out[key] = str(val).strip()
    return out


def load_ui_prefs() -> dict[str, Any]:
    p = _ui_prefs_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            cleaned = _sanitize_ui_prefs(data)
            return {k: v for k, v in cleaned.items() if v is not None}
    except (OSError, ValueError):
        pass
    return {}


def save_ui_prefs(patch: dict[str, Any]) -> dict[str, Any]:
    cur = load_ui_prefs()
    san = _sanitize_ui_prefs(patch if isinstance(patch, dict) else {})
    for k, v in san.items():
        if v is None:
            cur.pop(k, None)
        else:
            cur[k] = v
    p = _ui_prefs_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cur, indent=2), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass
    return cur


DEFAULT_SERVER_URL = "http://127.0.0.1:8150"


def _server_cfg_path() -> Path:
    return _client.default_state_dir() / "gui-server.json"


def parse_server_url(raw_url: str, raw_port: Any = None) -> dict[str, Any]:
    """Validate and normalize a server URL + optional port into {url, scheme, host, port, base_path}."""
    from urllib.parse import urlsplit
    text = str(raw_url or "").strip()
    if not text:
        raise ValueError("Server URL is required.")
    if any(ch.isspace() for ch in text):
        raise ValueError("Server URL must not contain spaces.")
    if "://" not in text:
        text = "http://" + text
    u = urlsplit(text)
    scheme = (u.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError("Only http:// and https:// URLs are supported.")
    host = (u.hostname or "").strip()
    if not host:
        raise ValueError("Server hostname or IP address is required.")
    port: int | None = None
    if raw_port is not None and str(raw_port).strip() != "":
        try:
            port = int(str(raw_port).strip())
        except ValueError:
            raise ValueError("Port must be a number between 1 and 65535.")
        if port < 1 or port > 65535:
            raise ValueError("Port must be between 1 and 65535.")
    else:
        try:
            port = u.port
        except ValueError:
            raise ValueError("Port must be a number between 1 and 65535.")
    if port is None:
        port = 443 if scheme == "https" else 8150
    base_path = (u.path or "").rstrip("/")
    if base_path.endswith("/v1"):
        base_path = base_path[:-3].rstrip("/")
    host_fmt = f"[{host}]" if ":" in host else host
    default_port = (scheme == "https" and port == 443) or (scheme == "http" and port == 80)
    port_part = "" if default_port else f":{port}"
    url = f"{scheme}://{host_fmt}{port_part}{base_path}"
    return {"url": url, "scheme": scheme, "host": host, "port": port, "base_path": base_path}


def load_server_config() -> dict[str, Any]:
    p = _server_cfg_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("url"):
            parsed = parse_server_url(str(data["url"]))
            key = str(data.get("api_key") or "").strip()
            return {**parsed, "api_key": key}
    except (OSError, ValueError):
        pass
    return {}


def load_hf_token() -> str:
    p = _server_cfg_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return str(data.get("hf_token") or "").strip() if isinstance(data, dict) else ""
    except (OSError, ValueError):
        return ""


def save_hf_token(token: str) -> None:
    p = _server_cfg_path()
    try:
        cur = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(cur, dict):
            cur = {}
    except (OSError, ValueError):
        cur = {}
    tok = str(token or "").strip()
    if tok:
        cur["hf_token"] = tok
    else:
        cur.pop("hf_token", None)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(cur, indent=2))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)


def save_server_config(url: str, api_key: str = "") -> dict[str, Any]:
    parsed = parse_server_url(url)
    existing_hf = load_hf_token()
    payload: dict[str, Any] = {"url": parsed["url"], "api_key": str(api_key or "").strip()}
    if existing_hf:
        payload["hf_token"] = existing_hf
    p = _server_cfg_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)
    return {**parsed, "api_key": payload["api_key"]}


def clear_server_config() -> None:
    try:
        _server_cfg_path().unlink(missing_ok=True)
    except OSError:
        pass


class TerminalManager:
    """Interactive PTY shell manager bound to a GuiSession's SSE EventBus (POSIX)."""

    def __init__(self, bus: EventBus):
        self.bus = bus
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._master_fd: int | None = None
        self._id: str | None = None
        self._cwd: str = ""
        self._shell: str = ""
        self._stop_evt = threading.Event()
        self._reader: threading.Thread | None = None

    @staticmethod
    def _default_shell() -> str:
        sh = os.environ.get("SHELL") or ""
        if sh and os.path.isfile(sh) and os.access(sh, os.X_OK):
            return sh
        for cand in ("/bin/bash", "/bin/zsh", "/bin/sh"):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
        return "/bin/sh"

    @staticmethod
    def _set_winsize(fd: int, rows: int, cols: int):
        if not _HAS_PTY:
            return
        rows = max(4, min(200, int(rows)))
        cols = max(10, min(500, int(cols)))
        try:
            fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        except OSError:
            pass

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None and self._master_fd is not None
            return {
                "supported": _HAS_PTY,
                "running": running,
                "id": self._id if running else None,
                "cwd": self._cwd if running else "",
                "shell": self._shell if running else self._default_shell(),
            }

    def start(self, cwd: str | Path, cols: int = 100, rows: int = 24, restart: bool = False) -> dict[str, Any]:
        if not _HAS_PTY:
            return {"ok": False, "error": "Integrated PTY terminal is not supported on this platform yet."}
        with self._lock:
            already = self._proc is not None and self._proc.poll() is None and self._master_fd is not None
            if already and not restart:
                if self._master_fd is not None:
                    self._set_winsize(self._master_fd, rows, cols)
                return {
                    "ok": True,
                    "reused": True,
                    "id": self._id,
                    "cwd": self._cwd,
                    "shell": self._shell,
                }
        if restart:
            self.stop()

        target_cwd = Path(os.path.expanduser(str(cwd or ""))).resolve()
        if not target_cwd.is_dir():
            target_cwd = Path.home()
        shell = self._default_shell()
        master_fd, slave_fd = pty.openpty()
        self._set_winsize(slave_fd, rows, cols)

        env = dict(os.environ)
        env["TERM"] = "xterm-256color"
        env["COLORTERM"] = "truecolor"

        def _setup_ctty():
            os.setsid()
            try:
                fcntl.ioctl(slave_fd, termios.TIOCSCTTY, 0)
            except OSError:
                pass

        try:
            proc = subprocess.Popen(
                [shell, "-i"],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                cwd=str(target_cwd),
                env=env,
                preexec_fn=_setup_ctty,
                close_fds=True,
            )
        except OSError as e:
            os.close(master_fd)
            os.close(slave_fd)
            return {"ok": False, "error": str(e)}
        os.close(slave_fd)

        tid = uuid.uuid4().hex[:12]
        stop_evt = threading.Event()
        with self._lock:
            self._proc = proc
            self._master_fd = master_fd
            self._id = tid
            self._cwd = str(target_cwd)
            self._shell = shell
            self._stop_evt = stop_evt
            self._reader = threading.Thread(
                target=self._read_loop,
                args=(tid, master_fd, proc, stop_evt),
                daemon=True,
                name=f"almond-pty-{tid}",
            )
            self._reader.start()
        return {"ok": True, "reused": False, "id": tid, "cwd": str(target_cwd), "shell": shell}

    def _read_loop(self, tid: str, fd: int, proc: subprocess.Popen, stop_evt: threading.Event):
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        exit_code: int | None = None
        try:
            while not stop_evt.is_set():
                try:
                    ready, _, _ = select.select([fd], [], [], 0.15)
                except (OSError, ValueError):
                    break
                if ready:
                    try:
                        chunk = os.read(fd, 8192)
                    except OSError:
                        break
                    if not chunk:
                        break
                    text = decoder.decode(chunk, final=False)
                    if text:
                        self.bus.publish("term_data", {"id": tid, "data": text}, record=False)
                elif proc.poll() is not None:
                    break
            tail = decoder.decode(b"", final=True)
            if tail:
                self.bus.publish("term_data", {"id": tid, "data": tail}, record=False)
        finally:
            exit_code = proc.poll()
            with self._lock:
                if self._id == tid:
                    self._proc = None
                    self._master_fd = None
                    self._id = None
            try:
                os.close(fd)
            except OSError:
                pass
            if not stop_evt.is_set():
                self.bus.publish("term_exit", {"id": tid, "code": exit_code})

    def write(self, tid: str, data: str) -> dict[str, Any]:
        with self._lock:
            if self._master_fd is None or (tid and self._id != tid):
                return {"ok": False, "error": "terminal not running"}
            fd = self._master_fd
        try:
            raw = data.encode("utf-8", errors="replace")
            view = memoryview(raw)
            written = 0
            while written < len(raw):
                n = os.write(fd, view[written:])
                if n <= 0:
                    break
                written += n
            return {"ok": True}
        except OSError as e:
            return {"ok": False, "error": str(e)}

    def resize(self, tid: str, cols: int, rows: int) -> dict[str, Any]:
        with self._lock:
            if self._master_fd is None or (tid and self._id != tid):
                return {"ok": False, "error": "terminal not running"}
            fd = self._master_fd
        self._set_winsize(fd, rows, cols)
        return {"ok": True}

    def stop(self, tid: str | None = None) -> dict[str, Any]:
        with self._lock:
            if tid and self._id != tid:
                return {"ok": True}
            proc = self._proc
            fd = self._master_fd
            stop_evt = self._stop_evt
            self._proc = None
            self._master_fd = None
            self._id = None
        stop_evt.set()
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGHUP)
            except OSError:
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                proc.wait(timeout=0.4)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=0.4)
                except subprocess.TimeoutExpired:
                    pass
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        return {"ok": True}


class _HookProxy:
    """Thread-local UI_HOOK[0] dispatcher so concurrent background chats never cross-talk."""

    def __init__(self, default_hook: "GuiHook"):
        self._default = default_hook
        self._local = threading.local()

    def set_default(self, hook: "GuiHook"):
        self._default = hook

    def bind(self, hook: "GuiHook"):
        self._local.hook = hook

    def unbind(self):
        self._local.hook = None

    def current(self) -> "GuiHook":
        h = getattr(self._local, "hook", None)
        return h if h is not None else self._default

    def __getattr__(self, name: str):
        return getattr(self.current(), name)


class _ChatContext:
    """Independent state container for one conversation (active or running in background)."""

    def __init__(self, ctx_id: str, chat, hook: "GuiHook"):
        self.ctx_id = ctx_id
        self.chat = chat
        self.hook = hook
        self.busy = False
        self.generating = False
        self.busy_label = ""
        self.stop_requested = False
        self.msg_queue: list[dict[str, Any]] = []
        self.worker: threading.Thread | None = None
        self.chat_dirty = False
        self.chat_saved_model = ""
        self.chat_saved_level: str | None = None
        self.recalled_turns: list[int] = []
        self.todos: list[dict[str, Any]] = []
        self.done_unread = False
        self.live_stream: dict[str, Any] | None = None
        self.live_tools: list[dict[str, Any]] = []
        self.notices: list[dict[str, Any]] = []


class GuiHook:
    """Implements the UI_HOOK callback contract expected by almond_cli.py and orchestrator.py."""

    echo_stdout = False

    def __init__(self, bus: EventBus, session: "GuiSession", ctx_id: str = ""):
        self.bus = bus
        self.session = session
        self.ctx_id = ctx_id
        self._gates_lock = threading.Lock()
        self._pending_gates: dict[str, dict[str, Any]] = {}
        self._tool_t0: dict[str, float] = {}
        self._say_local = threading.local()

    def _ctx(self) -> "_ChatContext | None":
        return self.session._get_ctx(self.ctx_id)

    def is_active(self) -> bool:
        return not self.ctx_id or self.session._active_ctx.ctx_id == self.ctx_id

    def begin_say_buffer(self) -> list[str]:
        buf: list[str] = []
        self._say_local.buf = buf
        return buf

    def end_say_buffer(self) -> list[str]:
        buf = getattr(self._say_local, "buf", None)
        self._say_local.buf = None
        return buf if isinstance(buf, list) else []

    def on_say(self, text: str):
        clean = str(text or "").strip("\r")
        if not clean:
            return
        buf = getattr(self._say_local, "buf", None)
        if isinstance(buf, list):
            buf.append(clean)
            return
        # Suppress CLI-only agent hint on session load (top bar Agent pill already reflects state)
        if clean.startswith("an agent conversation: the agent is on"):
            return
        payload = {"text": clean, "time": time.strftime("%H:%M:%S")}
        m_step = re.match(r"^\[the agent stopped after (\d+) steps", clean)
        m_goal = re.match(r"^\[goal not reached after (\d+) rounds", clean)
        if m_step:
            payload.update({
                "persist": True,
                "kind": "step_limit",
                "steps": int(m_step.group(1)),
                "can_long": "/long for more" in clean,
            })
        elif m_goal:
            payload.update({
                "persist": True,
                "kind": "goal_limit",
                "rounds": int(m_goal.group(1)),
            })
        ctx = self._ctx()
        if ctx is not None and (
            payload.get("persist")
            or (len(clean) >= 180 and not clean.lower().startswith("error"))
        ):
            ctx.notices = (ctx.notices + [payload])[-5:]
        if self.is_active():
            self.bus.publish("say", payload)

    def on_tasks_changed(self):
        ctx = self._ctx()
        if ctx is not None and self.is_active():
            ctx.todos = [dict(x) for x in self.session.cli.TODO]
            self.bus.publish("tasks_changed", self.session.tasks_snapshot())

    def on_load_progress(self, model: str, phase: str, elapsed: float, done: bool = False, error: str | None = None):
        payload = {
            "model": model,
            "phase": phase,
            "elapsed": round(float(elapsed), 1),
            "done": bool(done),
            "error": error,
        }
        self.session._load_progress = None if (done and not error) else payload
        self.bus.publish("load_progress", payload)

    def on_compact_start(self, model: str, reason: str = ""):
        ctx = self._ctx()
        payload = {
            "model": model,
            "orch_phase": "compacting",
            "toolNote": reason or "",
            "is_compact": True,
            "time": time.strftime("%Y-%m-%d %H:%M"),
        }
        if ctx is not None:
            ctx.busy_label = "compacting"
            ctx.live_stream = {
                "model": model,
                "orch_phase": "compacting",
                "reasoning": "",
                "content": "",
                "toolNote": reason or "",
                "is_compact": True,
                "startedAt": int(time.time() * 1000),
            }
            ctx.live_tools = []
        if self.is_active():
            self.session.emit_state()
            self.bus.publish("stream_start", payload)
        else:
            self.session.emit_bg_sessions()

    def on_compact_status(self, note: str):
        ctx = self._ctx()
        if ctx is not None and ctx.live_stream is not None:
            ctx.live_stream["toolNote"] = note
        if self.is_active():
            self.bus.publish("stream_note", {"note": note})

    def on_compact_end(self, ok: bool, ctx_used: int = 0, max_context: int | None = None, usage: dict | None = None):
        ctx = self._ctx()
        if ctx is not None:
            ctx.live_stream = None
            if ctx.busy_label == "compacting" and ctx.generating:
                ctx.busy_label = "thinking"
        if not self.is_active():
            self.session.emit_bg_sessions()
            return
        self.bus.publish("stream_end", {
            "message": None,
            "end": {"compact": True, "ok": bool(ok)},
            "ctx_used": ctx_used,
            "max_context": max_context,
            "usage": dict(usage) if isinstance(usage, dict) else None,
        })
        if ok:
            self.session.emit_messages()
        self.session.emit_state()

    def on_stream_start(self, model: str):
        ctx = self._ctx()
        orch = getattr((ctx.chat if ctx else self.session.chat), "orch", None)
        payload = {
            "model": model,
            "orch_phase": orch.phase if orch is not None else "",
            "time": time.strftime("%Y-%m-%d %H:%M"),
        }
        if ctx is not None:
            ctx.live_stream = {
                "model": model,
                "orch_phase": payload["orch_phase"],
                "reasoning": "",
                "content": "",
                "toolNote": "",
                "startedAt": int(time.time() * 1000),
            }
            ctx.live_tools = []
        if self.is_active():
            # Emit current transcript immediately so the submitted user message (and its reference chip)
            # and completed tool steps stay visible while the turn / ask_user gates are still running.
            self.session.emit_messages()
            self.bus.publish("stream_start", payload)
        else:
            self.session.emit_bg_sessions()

    def on_stream_delta(self, kind: str, text: str):
        ctx = self._ctx()
        if ctx is not None and ctx.live_stream is not None:
            if kind == "reasoning":
                ctx.live_stream["reasoning"] += text
            else:
                ctx.live_stream["content"] += text
            ctx.live_stream["toolNote"] = ""
        if self.is_active():
            self.bus.publish("stream_delta", {"kind": kind, "text": text})

    def on_stream_tool_delta(self, name: str, n_bytes: int):
        if self.is_active():
            self.bus.publish("stream_tool_delta", {"name": name, "bytes": int(n_bytes)})

    def on_stream_end(self, msg: dict, end: dict | None, ctx_used: int, max_context: int | None, elapsed: float):
        ctx = self._ctx()
        chat_obj = ctx.chat if ctx is not None else self.session.chat
        if ctx is not None:
            ctx.live_stream = None
        if not self.is_active():
            return
        norm = _normalize_message(msg, len(chat_obj.messages) - 1, self.session.cli)
        self.bus.publish("stream_end", {
            "message": norm,
            "end": end or {},
            "ctx_used": ctx_used,
            "max_context": max_context,
            "elapsed": round(float(elapsed), 2),
            "usage": dict(chat_obj.usage),
        })

    def on_tool_start(self, call_id: str, name: str, args: dict, label: str, detail: str):
        self._tool_t0[call_id] = time.monotonic()
        payload = {
            "id": call_id,
            "name": name,
            "args": args,
            "label": label,
            "detail": detail,
            "is_gui": name in self.session.cli.GUI_NAMES,
        }
        ctx = self._ctx()
        if ctx is not None:
            ctx.live_tools.append({**payload, "output": None, "is_error": False, "done": False})
        if self.is_active():
            self.bus.publish("tool_start", payload)
        else:
            self.session.emit_bg_sessions()

    def on_sub_session_changed(self):
        vs = self.session._viewing_sub
        if vs and vs.get("sub_id") == "live":
            ctx = self._ctx()
            orch = getattr((ctx.chat if ctx else self.session.chat), "orch", None)
            if orch is not None and getattr(orch, "active_sub", None) is None:
                last_id = str(getattr(orch, "last_sub_id", "") or "")
                if last_id and (self.session._sub_dir() / f"{last_id}.json").is_file():
                    self.session._viewing_sub = {**vs, "sub_id": last_id, "live": False, "status": "completed"}
                else:
                    self.session._viewing_sub = None
        if self.is_active():
            self.session.emit_messages()
            self.session.emit_state()
        self.bus.publish("sessions_changed", {})

    def on_tool_end(self, call_id: str, name: str, output: str, is_error: bool):
        t0 = self._tool_t0.pop(call_id, None)
        elapsed = round(max(0.0, time.monotonic() - t0), 2) if t0 is not None else None
        payload = {
            "id": call_id,
            "name": name,
            "output": output,
            "is_error": bool(is_error),
            "elapsed": elapsed,
        }
        ctx = self._ctx()
        if ctx is not None:
            for item in ctx.live_tools:
                if item.get("id") == call_id:
                    item.update({"output": output, "is_error": bool(is_error), "done": True, "elapsed": elapsed})
                    break
        if self.is_active() and self.session._viewing_sub and self.session._viewing_sub.get("sub_id") == "live":
            self.session.emit_messages()
        if self.is_active():
            self.bus.publish("tool_end", payload)

    def on_orch_phase(self, phase: str, detail: str = ""):
        if self.is_active():
            self.bus.publish("orch_phase", {"phase": phase, "detail": detail})
            self.session.emit_state()

    def _open_gate(self, gate_type: str, payload: dict[str, Any], default_result: Any) -> Any:
        gate_id = uuid.uuid4().hex[:12]
        ev = threading.Event()
        info = {"gate_id": gate_id, "gate_type": gate_type, **payload}
        entry = {"info": info, "event": ev, "result": default_result}
        with self._gates_lock:
            self._pending_gates[gate_id] = entry
        if self.is_active():
            self.bus.publish("gate_open", info)
            self.session.emit_state()
        else:
            self.session.emit_bg_sessions()
        try:
            ev.wait()
            return entry["result"]
        finally:
            with self._gates_lock:
                self._pending_gates.pop(gate_id, None)
            if self.is_active():
                self.bus.publish("gate_closed", {"gate_id": gate_id})
                self.session.emit_state()
            else:
                self.session.emit_bg_sessions()

    def pending_gates(self) -> list[dict[str, Any]]:
        with self._gates_lock:
            return [dict(e["info"]) for e in self._pending_gates.values()]

    def resolve_gate(self, gate_id: str, payload: dict[str, Any]) -> bool:
        with self._gates_lock:
            entry = self._pending_gates.get(gate_id)
            if entry is None:
                return False
            gtype = entry["info"]["gate_type"]
            if gtype == "approval":
                entry["result"] = str(payload.get("decision") or "n")
            elif gtype == "ask_user":
                entry["result"] = str(payload.get("answer") or "")
            else:
                entry["result"] = (str(payload.get("decision") or "o"), str(payload.get("note") or ""))
            entry["event"].set()
            return True

    def cancel_all_gates(self):
        with self._gates_lock:
            for entry in list(self._pending_gates.values()):
                gtype = entry["info"]["gate_type"]
                if gtype == "approval":
                    entry["result"] = "n"
                elif gtype == "ask_user":
                    entry["result"] = ""
                else:
                    entry["result"] = ("o", "")
                entry["event"].set()

    def request_approval(self, name: str, what: str, path: str | None = None,
                         outside: bool = False, preview: str | None = None) -> str:
        return self._open_gate(
            "approval",
            {"name": name, "what": what, "path": path, "outside": bool(outside), "preview": preview},
            default_result="n",
        )

    def request_user_input(self, question: str, options: list[str], values: list[str]) -> str:
        return self._open_gate(
            "ask_user",
            {"question": question, "options": list(options or []), "values": list(values or [])},
            default_result="",
        )

    def request_plan_gate(self, kind: str = "plan", **kwargs) -> tuple[str, str]:
        payload = {k: v for k, v in kwargs.items()}
        return self._open_gate(kind, payload, default_result=("o", ""))


class GuiSession:
    """Thread-safe controller supporting one active view and concurrent background chats."""

    def __init__(self, chat, cli, token: str):
        self.cli = cli
        self.token = token
        self.bus = EventBus()
        self.terminal = TerminalManager(self.bus)
        self._lock = threading.Lock()
        self._ctxs_lock = threading.Lock()
        self._bg_ctxs: dict[str, _ChatContext] = {}
        init_id = uuid.uuid4().hex[:8]
        init_hook = GuiHook(self.bus, self, ctx_id=init_id)
        self._active_ctx = _ChatContext(init_id, chat, init_hook)
        self._hook_proxy = _HookProxy(init_hook)
        self._shutdown = threading.Event()
        self._watcher_thread: threading.Thread | None = None
        self._indexing = False
        self._voice_enabled = False
        self._pending_attachments: list[dict[str, Any]] = []
        self._last_jobs_sig = ""
        self._load_progress: dict[str, Any] | None = None
        self._server_source: str = "default"
        self._server_reachable: bool = False
        self._archived_cache: dict[tuple[str, str, bool], dict[str, Any]] = {}
        self._unlocked_chats: dict[str, str] = {}
        self._viewing_sub: dict[str, Any] | None = None

        # Ensure attributes normally set inside Chat.loop() exist in GUI mode
        if not hasattr(chat, "pending"):
            chat.pending = ""
        if not hasattr(chat, "images"):
            chat.images = []
        if not hasattr(chat, "recalled"):
            chat.recalled = []

        # Apply persisted GUI thinking preferences unless overridden by CLI flags.
        # In Agent mode, default show_thinking to OFF until the user opts in.
        prefs = load_ui_prefs()
        if not getattr(getattr(chat, "a", None), "hide_thinking", False):
            if "show_thinking" in prefs:
                chat.show = bool(prefs["show_thinking"])
            elif chat.agent:
                chat.show = False
        if int(getattr(chat, "think_lines", 0) or 0) == 0:
            if "think_lines" in prefs:
                chat.think_lines = int(prefs["think_lines"])
            else:
                chat.think_lines = DEFAULT_GUI_THINK_LINES
        if "allow_tmp" in prefs:
            chat.allow_tmp = bool(prefs["allow_tmp"])
        else:
            chat.allow_tmp = bool(getattr(chat, "allow_tmp", True))
        if chat.agent:
            chat.agent.allow_tmp = chat.allow_tmp

        # Hook into CLI notifications via thread-local proxy
        self.cli.JOBS.notify = self._on_bg_notify
        self.cli.SCHEDULE.notify = self._on_bg_notify
        self.cli.UI_HOOK[0] = self._hook_proxy

        # Shared download, GGUF model, and precompiled runtime managers
        _gui_dir = str(Path(__file__).resolve().parent)
        if _gui_dir not in sys.path:
            sys.path.insert(0, _gui_dir)
        from downloads import DownloadManager
        from models_mgr import ModelManager
        from runtime_mgr import RuntimeManager

        self._try_start_router_fn = None
        self.downloads = DownloadManager(on_update=self._on_download_update)
        self.models_mgr = ModelManager(
            get_root=lambda: self.cli.ROOT,
            get_models_dir=self._effective_models_dir,
            get_hf_token=load_hf_token,
            downloads=self.downloads,
        )
        self.runtime_mgr = RuntimeManager(
            get_root=lambda: self.cli.ROOT,
            downloads=self.downloads,
        )
        self.runtime_mgr.apply_active_env()

    def _on_download_update(self, job: dict):
        self.bus.publish("download_progress", job)
        if job.get("kind") == "runtime" and job.get("status") == "done":
            self.maybe_start_router()

    def _has_engine(self) -> bool:
        env_exe = os.environ.get("ALMOND_ENGINE_BIN", "").strip()
        if env_exe and os.access(env_exe, os.X_OK):
            return True
        nm = "almond-engine.exe" if os.name == "nt" else "almond-engine"
        local_exe = Path(self.cli.ROOT) / "build-hip-fused" / nm
        return local_exe.is_file() and os.access(str(local_exe), os.X_OK)

    def maybe_start_router(self):
        fn = self._try_start_router_fn
        if fn is None or self._server_reachable or not self._has_engine():
            return
        threading.Thread(target=fn, daemon=True, name="almond-autostart-router").start()

    def _effective_models_dir(self) -> Path:
        prefs = load_ui_prefs()
        raw = str(prefs.get("models_dir") or os.environ.get("ALMOND_MODELS_DIR") or "").strip()
        if raw:
            return Path(os.path.expanduser(raw)).resolve()
        return (Path(self.cli.ROOT) / "models").resolve()

    def start_watcher(self):
        if self._watcher_thread is not None:
            return
        self._watcher_thread = threading.Thread(target=self._watch_loop, daemon=True, name="almond-gui-watch")
        self._watcher_thread.start()

    def close(self):
        self._shutdown.set()
        self.stop()
        try:
            self.terminal.stop()
        except Exception:
            pass
        try:
            self.downloads.shutdown()
        except Exception:
            pass
        self.cli.UI_HOOK[0] = None

    def _on_bg_notify(self):
        self.bus.publish("tasks_changed", self.tasks_snapshot())

    def _watch_loop(self):
        while not self._shutdown.wait(1.0):
            try:
                snap = self.tasks_snapshot()
                sig = json.dumps(snap, sort_keys=True, default=str)
                if sig != self._last_jobs_sig:
                    self._last_jobs_sig = sig
                    self.bus.publish("tasks_changed", snap)
                if not self.busy:
                    if self.cli.SCHEDULE.has_due():
                        due = self.cli.SCHEDULE.due()
                        if due:
                            for task in due:
                                tag = f"[scheduled task {task['id']}, {time.strftime('%H:%M')}] "
                                self.enqueue_or_run(tag + task["prompt"])
                                break
                    elif self.cli.JOBS.has_done():
                        notes = self.cli.JOBS.notes()
                        if notes:
                            self.enqueue_or_run(f"[Almond, background job] {notes}")
            except Exception:
                pass

    @property
    def chat(self):
        return self._active_ctx.chat

    @chat.setter
    def chat(self, value):
        self._active_ctx.chat = value

    @property
    def hook(self) -> GuiHook:
        return self._active_ctx.hook

    @property
    def _busy(self) -> bool:
        return self._active_ctx.busy

    @_busy.setter
    def _busy(self, value: bool):
        self._active_ctx.busy = bool(value)

    @property
    def _generating(self) -> bool:
        return self._active_ctx.generating

    @_generating.setter
    def _generating(self, value: bool):
        self._active_ctx.generating = bool(value)

    @property
    def _busy_label(self) -> str:
        return self._active_ctx.busy_label

    @_busy_label.setter
    def _busy_label(self, value: str):
        self._active_ctx.busy_label = str(value)

    @property
    def _stop_requested(self) -> bool:
        return self._active_ctx.stop_requested

    @_stop_requested.setter
    def _stop_requested(self, value: bool):
        self._active_ctx.stop_requested = bool(value)

    @property
    def _msg_queue(self) -> list[dict[str, Any]]:
        return self._active_ctx.msg_queue

    @_msg_queue.setter
    def _msg_queue(self, value: list[dict[str, Any]]):
        self._active_ctx.msg_queue = value

    @property
    def _worker(self) -> threading.Thread | None:
        return self._active_ctx.worker

    @_worker.setter
    def _worker(self, value: threading.Thread | None):
        self._active_ctx.worker = value

    @property
    def _chat_dirty(self) -> bool:
        return self._active_ctx.chat_dirty

    @_chat_dirty.setter
    def _chat_dirty(self, value: bool):
        self._active_ctx.chat_dirty = bool(value)

    @property
    def _chat_saved_model(self) -> str:
        return self._active_ctx.chat_saved_model

    @_chat_saved_model.setter
    def _chat_saved_model(self, value: str):
        self._active_ctx.chat_saved_model = str(value)

    @property
    def _chat_saved_level(self) -> str | None:
        return self._active_ctx.chat_saved_level

    @_chat_saved_level.setter
    def _chat_saved_level(self, value: str | None):
        self._active_ctx.chat_saved_level = value

    @property
    def _recalled_turns(self) -> list[int]:
        return self._active_ctx.recalled_turns

    @_recalled_turns.setter
    def _recalled_turns(self, value: list[int]):
        self._active_ctx.recalled_turns = list(value)

    def _get_ctx(self, ctx_id: str) -> _ChatContext | None:
        if not ctx_id or self._active_ctx.ctx_id == ctx_id:
            return self._active_ctx
        with self._ctxs_lock:
            return self._bg_ctxs.get(ctx_id)

    def _clone_chat(self, src):
        c = self.cli
        src_api = src.api
        if isinstance(src_api, c.Api):
            new_api = c.Api(src_api.url, getattr(src_api, "key", "") or "")
        else:
            new_api = src_api
        new_chat = c.Chat(new_api, src.a)
        new_chat.models = list(src.models or [])
        new_chat.model = dict(src.model) if isinstance(src.model, dict) else src.model
        new_chat.routed = bool(src.routed)
        new_chat.level = src.level
        new_chat.sampling = dict(src.sampling or {})
        new_chat.system = src.system
        new_chat.show = bool(src.show)
        new_chat.think_lines = int(getattr(src, "think_lines", 0) or 0)
        new_chat.web = bool(src.web)
        new_chat.gui = bool(src.gui)
        new_chat.extra = set(src.extra or ())
        new_chat.tools_chosen = bool(getattr(src, "tools_chosen", False))
        new_chat.agents_md = bool(getattr(src, "agents_md", False))
        new_chat.yes = bool(src.yes)
        new_chat.allow_tmp = bool(src.allow_tmp)
        new_chat.allowed_dirs = set(src.allowed_dirs or ())
        new_chat.long = bool(src.long)
        new_chat.plan = False
        new_chat.goal = None
        new_chat.agent = new_chat.new_agent() if src.agent else None
        if new_chat.agent and src.agent:
            new_chat.agent.root = src.agent.root
            new_chat.agent.always = set(src.agent.always or ())
        new_chat.pending = ""
        new_chat.images = []
        new_chat.recalled = []
        new_chat.password_lock = None
        new_chat.date = time.strftime("%Y-%m-%d")
        return new_chat

    def _ctx_title(self, ctx: _ChatContext) -> str:
        if ctx.chat.name:
            return str(ctx.chat.name)
        for m in ctx.chat.messages:
            if m.get("role") == "user" and not self.cli.is_almond_note(m):
                t, _ = _extract_images_and_text(m.get("content"))
                t = " ".join(t.split())
                if t:
                    return t[:42]
        return "New chat"

    def _bg_chats_snapshot(self) -> list[dict[str, Any]]:
        with self._ctxs_lock:
            items = list(self._bg_ctxs.values())
        out = []
        for ctx in items:
            # Hide transient empty chats parked only for non-generation actions (e.g. initial model load)
            if not ctx.chat.messages and not ctx.generating and not ctx.msg_queue and not ctx.hook.pending_gates():
                continue
            out.append({
                "ctx_id": ctx.ctx_id,
                "name": ctx.chat.name or "",
                "title": self._ctx_title(ctx),
                "model": (ctx.chat.model or {}).get("id") or ctx.chat_saved_model or "",
                "busy": bool(ctx.busy),
                "generating": bool(ctx.generating),
                "has_gate": bool(ctx.hook.pending_gates()),
                "done_unread": bool(ctx.done_unread),
                "messages_count": len(ctx.chat.messages),
                "turns": sum(1 for m in ctx.chat.messages if m.get("role") == "user" and not self.cli.is_almond_note(m)),
                "queue_len": len(ctx.msg_queue),
            })
        return out

    def emit_bg_sessions(self):
        self.bus.publish("bg_sessions", {"bg_chats": self._bg_chats_snapshot()})
        self.bus.publish("sessions_changed", {})

    def _park_active_ctx(self):
        old = self._active_ctx
        old.todos = [dict(x) for x in self.cli.TODO]
        if old.busy or (old.chat.messages and (old.chat_dirty or not old.chat.name)):
            with self._ctxs_lock:
                self._bg_ctxs[old.ctx_id] = old
        else:
            if old.chat.name and old.chat_dirty and old.chat.messages:
                try:
                    old.chat.save()
                    old.chat_dirty = False
                except OSError:
                    pass
            if old.chat.name and getattr(old.chat, "password_lock", None):
                self._unlocked_chats.pop(old.chat.name, None)

    def _activate_ctx(self, ctx: _ChatContext):
        with self._ctxs_lock:
            self._bg_ctxs.pop(ctx.ctx_id, None)
        self._active_ctx = ctx
        self._hook_proxy.set_default(ctx.hook)
        ctx.done_unread = False
        self.cli.TODO[:] = [dict(x) for x in ctx.todos]
        self.bus.publish("ctx_switched", {
            "ctx_id": ctx.ctx_id,
            "live_stream": dict(ctx.live_stream) if ctx.live_stream else None,
            "live_tools": [dict(t) for t in ctx.live_tools],
            "notices": [dict(n) for n in ctx.notices],
            "pending_gates": ctx.hook.pending_gates(),
        })
        self.emit_messages()
        self.emit_state()
        self.bus.publish("sessions_changed", {})

    def switch_ctx(self, ctx_id: str) -> dict[str, Any]:
        if ctx_id == self._active_ctx.ctx_id:
            return {"ok": True, "ctx_id": ctx_id}
        with self._ctxs_lock:
            target = self._bg_ctxs.get(ctx_id)
        if target is None:
            return {"ok": False, "error": "background chat not found"}
        self._viewing_sub = None
        self._park_active_ctx()
        self._activate_ctx(target)
        return {"ok": True, "ctx_id": target.ctx_id, "name": target.chat.name or ""}

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._active_ctx.busy

    def _set_busy(self, val: bool, label: str = ""):
        with self._lock:
            self._busy = val
            self._busy_label = label
        self.emit_state()

    def tasks_snapshot(self) -> dict[str, Any]:
        c = self.cli
        todos = [dict(x) for x in c.TODO]
        with c.JOBS.lock:
            job_rows = []
            for j in sorted(c.JOBS.jobs.values(), key=lambda x: x["id"], reverse=True):
                prog = c.JOBS.progress(j)
                job_rows.append({
                    "id": j["id"],
                    "cmd": j["cmd"],
                    "state": c.JOBS.state(j),
                    "running": j["t1"] is None,
                    "stopped": bool(j["stopped"]),
                    "exit_code": None if j["t1"] is None else j["p"].returncode,
                    "elapsed": round((j["t1"] or time.time()) - j["t0"], 1),
                    "progress": prog,
                })
        with c.SCHEDULE.lock:
            sched_rows = []
            for t in sorted(c.SCHEDULE.tasks.values(), key=lambda x: x["at"]):
                sched_rows.append({
                    "id": t["id"],
                    "prompt": t["prompt"],
                    "when": c.SCHEDULE.when(t),
                    "in_s": max(0, int(t["at"] - time.time())),
                    "every": t["every"],
                    "runs": t["runs"],
                })
        return {"todo": todos, "jobs": job_rows, "schedule": sched_rows}

    def queue_snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": q["id"],
                    "text": q["text"],
                    "n_images": len(q.get("images") or []),
                    "n_attachments": len(q.get("attachments") or []),
                }
                for q in self._msg_queue
            ]

    def server_info(self) -> dict[str, Any]:
        api_obj = self.chat.api
        scheme = getattr(api_obj, "scheme", "http")
        host = getattr(api_obj, "host", "127.0.0.1")
        port = int(getattr(api_obj, "port", 8150) or 8150)
        base_path = getattr(api_obj, "base_path", "")
        raw_url = getattr(api_obj, "url", "")
        if not raw_url:
            host_fmt = f"[{host}]" if ":" in str(host) else str(host)
            default_port = (scheme == "https" and port == 443) or (scheme == "http" and port == 80)
            raw_url = f"{scheme}://{host_fmt}{'' if default_port else f':{port}'}{base_path}"
        has_key = bool(getattr(api_obj, "key", ""))
        is_remote = str(host).lower() not in ("127.0.0.1", "localhost", "::1")
        prefs = load_ui_prefs()
        data_dir_override = str(prefs.get("data_dir") or "")
        models_dir_override = str(prefs.get("models_dir") or os.environ.get("ALMOND_MODELS_DIR") or "")
        is_frozen = bool(getattr(sys, "frozen", False))
        srv_mode = str(prefs.get("server_mode") or ("bundled" if is_frozen else "repo"))
        root_p = Path(self.cli.ROOT)
        models_p = Path(os.path.expanduser(models_dir_override)) if models_dir_override else (root_p / "models")
        return {
            "url": raw_url,
            "scheme": scheme,
            "host": host,
            "port": port,
            "base_path": base_path,
            "has_api_key": has_key,
            "is_remote": is_remote,
            "reachable": bool(self._server_reachable),
            "source": self._server_source,
            "server_mode": srv_mode,
            "is_frozen": is_frozen,
            "data_dir": str(self.cli.ROOT),
            "chats_dir": str(self.cli.CHATS),
            "data_dir_override": data_dir_override,
            "default_data_dir": str(_client.default_data_dir()),
            "models_dir": models_dir_override,
            "models_dir_override": models_dir_override,
            "default_models_dir": str((root_p / "models").resolve()),
            "effective_models_dir": str(models_p.resolve()),
            "auto_start_router": bool(prefs.get("auto_start_router", True)),
            "has_local_engine": bool((root_p / "tools" / "cli" / "launch.py").is_file()),
            "runtime_checks": {
                "router_json": bool((root_p / "local" / "router.json").is_file()),
                "engine": bool((root_p / "build-hip-fused" / "almond-engine").is_file()),
                "launch_py": bool((root_p / "tools" / "cli" / "launch.py").is_file()),
                "models_dir": bool(models_p.is_dir()),
            },
        }

    def apply_data_dir(self, raw_dir: str | None) -> Path:
        c = self.cli
        if raw_dir is None or str(raw_dir).strip() == "":
            save_ui_prefs({"data_dir": None})
            new_root = (_client.default_data_dir() if getattr(sys, "frozen", False)
                        else Path(c.__file__).resolve().parents[2])
        else:
            p = Path(os.path.expanduser(str(raw_dir).strip())).resolve()
            if p.exists() and not p.is_dir():
                raise ValueError(f"Data folder is not a directory: {p}")
            p.mkdir(parents=True, exist_ok=True)
            save_ui_prefs({"data_dir": str(p)})
            new_root = p
        c.ROOT = new_root
        c.CHATS = new_root / "local" / "chats"
        if getattr(c, "JOBS", None) is not None:
            c.JOBS.DIR = new_root / "local" / "jobs"
        if getattr(c, "ORCH", None) is not None:
            c.ORCH.CONFIG_PATH = new_root / "local" / "orchestrator.json"
        if getattr(c, "AX", None) is not None and hasattr(c.AX, "_INDEX"):
            c.AX._INDEX = None
        if getattr(c, "WEB", None) is not None and hasattr(c.WEB, "CONFIG_PATH"):
            c.WEB.CONFIG_PATH = new_root / "local" / "web.json"
        self.bus.publish("sessions_changed", {})
        return new_root

    def test_server_connection(self, raw_url: str, raw_port: Any = None,
                               api_key: str | None = None, use_saved_key: bool = False) -> dict[str, Any]:
        parsed = parse_server_url(raw_url, raw_port)
        key = str(api_key or "").strip()
        if not key and use_saved_key:
            key = str(getattr(self.chat.api, "key", "") or load_server_config().get("api_key") or "")
        probe = self.cli.Api(parsed["url"], key)
        t0 = time.monotonic()
        try:
            health = probe.get("/health", timeout=4)
            dt_ms = round((time.monotonic() - t0) * 1000, 1)
            return {
                "ok": True,
                "url": parsed["url"],
                "latency_ms": dt_ms,
                "version": str(health.get("version") or ""),
                "routed": bool(health.get("routed") or health.get("router") or False),
                "status": str(health.get("status") or "ok"),
            }
        except Exception as e:
            return {
                "ok": False,
                "url": parsed["url"],
                "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                "error": str(e),
            }

    def apply_server_config(self, raw_url: str | None = None, raw_port: Any = None,
                            api_key: str | None = None, clear_api_key: bool = False,
                            save: bool = True, reset: bool = False) -> dict[str, Any]:
        if reset:
            parsed = parse_server_url(DEFAULT_SERVER_URL)
            new_key = ""
            if save:
                clear_server_config()
            self._server_source = "default"
        else:
            parsed = parse_server_url(raw_url or "", raw_port)
            if clear_api_key:
                new_key = ""
            elif api_key is not None and str(api_key).strip() != "":
                new_key = str(api_key).strip()
            else:
                new_key = str(getattr(self.chat.api, "key", "") or load_server_config().get("api_key") or "")
            if save:
                save_server_config(parsed["url"], new_key)
                self._server_source = "saved"

        new_api = self.cli.Api(parsed["url"], new_key)
        self.chat.api = new_api
        self.chat.models = []
        self.chat.model = None
        self.chat.routed = False

        reachable = False
        err_msg = None
        try:
            health = new_api.get("/health", timeout=3)
            reachable = isinstance(health, dict) or health is not None
        except Exception as e:
            err_msg = str(e)

        self._server_reachable = reachable
        if reachable:
            try:
                self.chat.refresh()
                loaded = next(
                    (x for x in self.chat.models if (x.get("status") or {}).get("value") == "loaded"),
                    None,
                )
                if loaded is not None:
                    self.chat.model = loaded
                self.sync_server_state(self.chat)
            except Exception as e:
                err_msg = str(e)

        self.emit_state()
        return {
            "ok": True,
            "reachable": reachable,
            "error": err_msg,
            "server": self.server_info(),
            "state": self.state_snapshot(),
        }

    def sync_server_state(self, src_chat=None):
        """Propagate server routing/model list (and loaded model when unset) across active and background contexts."""
        src = src_chat or self.chat
        models_copy = list(getattr(src, "models", []) or [])
        routed = bool(getattr(src, "routed", False))
        loaded = getattr(src, "model", None)
        with self._ctxs_lock:
            ctxs = [self._active_ctx] + list(self._bg_ctxs.values())
        for c in ctxs:
            if c.chat is src:
                continue
            c.chat.routed = routed
            c.chat.models = list(models_copy)
            if loaded is not None and not c.chat.model:
                c.chat.model = loaded

    def state_snapshot(self) -> dict[str, Any]:
        chat = self.chat
        c = self.cli
        ag = chat.agent
        orch = getattr(chat, "orch", None)
        active_sub = self._active_sub_info(chat)
        compacted_meta = self._compacted_meta()
        model_id = (chat.model or {}).get("id") or ""
        max_ctx = (chat.model or {}).get("max_context") or 0
        levels = [
            {"value": lv[0], "label": lv[1] if len(lv) > 1 else lv[0]}
            for lv in ((chat.model or {}).get("reasoning_levels") or [])
        ]
        models_out = []
        for m in chat.models:
            st = (m.get("status") or {}).get("value", "?")
            models_out.append({
                "id": m["id"],
                "status": st,
                "max_context": m.get("max_context") or 0,
                "images": bool(m.get("images") or (m.get("capabilities") or {}).get("images") or
                               any(k in m["id"].lower() for k in ("vision",))),
                "reasoning_levels": [v[0] for v in (m.get("reasoning_levels") or [])],
            })
        try:
            defaults = chat.defaults() if chat.model else {}
        except Exception:
            defaults = {}
        try:
            gui_agent_status = c.GUI_AGENT.status_line() if getattr(c, "GUI_AGENT", None) else ""
        except Exception:
            gui_agent_status = ""
        vinfo = _version_info(VERSION_ROOT)
        return {
            "version": vinfo["version"],
            "version_full": vinfo["full"],
            "ui_prefs": load_ui_prefs(),
            "server_info": self.server_info(),
            "model": model_id,
            "model_info": {
                "id": model_id,
                "max_context": max_ctx,
                "images": bool(chat.takes_images()) if chat.model else False,
                "levels": levels,
                "default_level": (chat.model or {}).get("reasoning_default"),
            },
            "models": models_out,
            "routed": bool(chat.routed),
            "level": chat.level,
            "level_text": chat.level_text() if chat.model else "-",
            "sampling": dict(chat.sampling),
            "defaults": defaults,
            "system": chat.system or "",
            "cwd": str(ag.root if ag else Path.cwd()),
            "name": chat.name or "",
            "ctx_used": chat.ctx_used,
            "max_context": max_ctx,
            "usage": dict(chat.usage),
            "usage_line": chat.usage_line(),
            "busy": self.busy,
            "generating": bool(self._generating),
            "busy_label": self._busy_label,
            "indexing": self._indexing,
            "agent": bool(ag),
            "web": bool(ag.web if ag else chat.web),
            "auto_approve": bool(chat.yes),
            "allow_tmp": bool(chat.allow_tmp),
            "allowed_dirs": sorted(str(d) for d in chat.allowed_dirs),
            "always_tools": sorted(ag.always) if ag else [],
            "extra_tools_available": list(c.AX.EXTRA_NAMES),
            "extra_tools": sorted(ag.on() if ag else chat.extra),
            "mcp_names": sorted(c.MCP["names"]),
            "gui_use": bool(chat.gui),
            "gui_agent_status": gui_agent_status,
            "plan": bool(chat.plan),
            "goal": chat.goal or "",
            "long_task": bool(chat.long),
            "verbose": bool(c.VERBOSE[0]),
            "show_thinking": bool(chat.show),
            "think_lines": int(getattr(chat, "think_lines", 0) or 0),
            "voice": bool(self._voice_enabled),
            "has_whisper": self._has_whisper(),
            "has_tts": self._has_tts(),
            "has_checkpoint": bool(ag and ag.ckpt.last()),
            "recalled_turns": list(self._recalled_turns),
            "chat_locked": bool(_chat_lock_record({"password_lock": getattr(chat, "password_lock", None)})),
            "active_sub": active_sub,
            "sub_view": dict(self._viewing_sub) if self._viewing_sub else None,
            "compacted_count": compacted_meta["count"],
            "compacted_sig": compacted_meta["sig"],
            "pending_bytes": len(chat.pending or ""),
            "chat_saved_model": self._chat_saved_model,
            "model_loaded": bool(chat.model),
            "model_mismatch": bool(
                self._chat_saved_model
                and (not chat.model or self._chat_saved_model != chat.model.get("id"))
            ),
            "orch": {
                "enabled": bool(orch.cfg.enabled) if orch else False,
                "active": bool(orch.active) if orch else False,
                "planner": orch.cfg.planner if orch else "",
                "executor": orch.cfg.executor if orch else "",
                "planner_think": orch.cfg.planner_think if orch else None,
                "executor_think": orch.cfg.executor_think if orch else None,
                "auto": bool(orch.cfg.auto) if orch else False,
                "review": orch.cfg.review if orch else "ask",
                "max_rounds": orch.cfg.max_rounds if orch else 3,
                "phase": orch.phase if orch else "",
                "usage_by_role": {
                    "planner": dict(orch.usage_by_role["planner"]),
                    "executor": dict(orch.usage_by_role["executor"]),
                } if orch else {"planner": {}, "executor": {}},
            },
            "tasks": self.tasks_snapshot(),
            "queue": self.queue_snapshot(),
            "pending_gates": self.hook.pending_gates(),
            "ctx_id": self._active_ctx.ctx_id,
            "bg_chats": self._bg_chats_snapshot(),
            "commands": [
                {"name": n, "args": args, "desc": desc}
                for n, args, desc in c.COMMANDS
            ],
        }

    def _has_whisper(self) -> bool:
        if os.environ.get("ALMOND_WHISPER_CLI", "").strip() and Path(os.environ["ALMOND_WHISPER_CLI"]).is_file():
            return True
        return bool(list((ROOT / "models" / "whisper").glob("ggml-*.bin"))) if (ROOT / "models" / "whisper").is_dir() else False

    def _has_tts(self) -> bool:
        if os.environ.get("ALMOND_PIPER_PYTHON", "").strip() and Path(os.environ["ALMOND_PIPER_PYTHON"]).is_file():
            return True
        if os.environ.get("ALMOND_PIPER_SITE", "").strip() and Path(os.environ["ALMOND_PIPER_SITE"]).is_dir():
            return True
        return (ROOT / "third_party" / "piper-venv").is_dir() or (ROOT / "models" / "piper").is_dir()

    def set_startup_progress(self, model: str, phase: str, elapsed: float = 0.0,
                             done: bool = False, error: str | None = None):
        self.hook.on_load_progress(model, phase, elapsed, done=done, error=error)

    def emit_state(self):
        self.bus.publish("state", self.state_snapshot())

    def emit_messages(self):
        self.bus.publish("messages", {"messages": self.messages_snapshot()})

    def _compacted_meta(self) -> dict[str, Any]:
        name = getattr(self.chat, "name", "") or ""
        if not name:
            return {"count": 0, "sig": "", "files": []}
        try:
            files = self.cli.compacted_of(name)
        except Exception:
            return {"count": 0, "sig": "", "files": []}
        if not files:
            return {"count": 0, "sig": "", "files": []}
        parts = []
        for f in files:
            try:
                st = f.stat()
                parts.append(f"{f.name}:{st.st_size}:{st.st_mtime_ns}")
            except OSError:
                continue
        if not parts:
            return {"count": 0, "sig": "", "files": []}
        return {"count": len(parts), "sig": f"{name}|" + "|".join(parts), "files": files}

    def archived_messages_payload(self, include_images: bool = False) -> dict[str, Any]:
        """Read-only archived messages kept in local/chats/compacted/ before compactions.

        Never touches `self.chat.messages` or model context.
        """
        meta = self._compacted_meta()
        name = getattr(self.chat, "name", "") or ""
        if not meta["count"]:
            return {
                "chat_name": name,
                "sig": "",
                "compacted_count": 0,
                "include_images": bool(include_images),
                "image_count": 0,
                "messages": [],
            }
        key = (name, meta["sig"], bool(include_images))
        cached = self._archived_cache.get(key)
        if cached is not None:
            return cached

        out: list[dict[str, Any]] = []
        omitted_images = 0
        seq = 0
        max_tool_chars = 8000
        for f in meta["files"]:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            ms = d.get("messages") or []
            for m in ms:
                if not isinstance(m, dict):
                    continue
                nm = _normalize_message(m, seq, self.cli)
                nm["archived"] = True
                if not include_images and nm.get("images"):
                    omitted_images += len(nm["images"])
                    nm["archived_image_count"] = len(nm["images"])
                    nm["images"] = []
                if nm.get("role") == "tool" and len(nm.get("text") or "") > max_tool_chars:
                    nm["text"] = nm["text"][:max_tool_chars] + "\n… [truncated in archive view]"
                out.append(nm)
                seq += 1
            st = f.stem[-15:]
            when = f"{st[:4]}-{st[4:6]}-{st[6:8]} {st[9:11]}:{st[11:13]}" if st[8:9] == "-" else ""
            out.append({
                "id": seq,
                "role": "_compacted",
                "text": "",
                "images": [],
                "time": "",
                "model": "",
                "is_note": False,
                "is_compact": True,
                "when": when,
                "archived": True,
            })
            seq += 1

        payload = {
            "chat_name": name,
            "sig": meta["sig"],
            "compacted_count": meta["count"],
            "include_images": bool(include_images),
            "image_count": omitted_images,
            "messages": out,
        }
        # Keep only a small cache so switching chats stays fast without leaking RAM on large image backups.
        if len(self._archived_cache) >= 4:
            self._archived_cache.clear()
        self._archived_cache[key] = payload
        return payload

    def _sub_dir(self) -> Path:
        return self.cli.CHATS / "sub"

    def _sub_files_of(self, parent_name: str) -> list[Path]:
        if not parent_name:
            return []
        sd = self._sub_dir()
        if not sd.is_dir():
            return []
        out = []
        for sf in sorted(sd.glob("*.json")):
            try:
                d = json.loads(sf.read_text(encoding="utf-8"))
                if isinstance(d, dict) and d.get("parent") == parent_name:
                    out.append(sf)
            except (OSError, ValueError):
                continue
        return out

    def _active_sub_info(self, chat_obj=None) -> dict[str, Any] | None:
        ch = chat_obj if chat_obj is not None else self.chat
        orch = getattr(ch, "orch", None)
        sub = getattr(orch, "active_sub", None) if orch is not None else None
        meta = getattr(orch, "active_sub_meta", None) if orch is not None else None
        if sub is None or not isinstance(meta, dict):
            return None
        return {
            "id": "live",
            "parent": str(meta.get("parent") or getattr(ch, "name", "") or ""),
            "title": str(meta.get("title") or f"Exec · {meta.get('model') or '?'}"),
            "model": str(meta.get("model") or ""),
            "sub_role": str(meta.get("sub_role") or "executor"),
            "round": int(meta.get("round") or 1),
            "status": "running",
            "turns": len(getattr(sub, "messages", None) or []),
            "busy": True,
            "live": True,
        }

    def _sub_children_of(self, parent_name: str) -> list[dict[str, Any]]:
        children: list[dict[str, Any]] = []
        live_info = None
        for ctx in [self._active_ctx, *list(self._bg_ctxs.values())]:
            info = self._active_sub_info(ctx.chat)
            if info and info["parent"] == parent_name:
                live_info = info
                break
        if live_info is not None:
            children.append({
                **live_info,
                "active": bool(
                    self._viewing_sub
                    and self._viewing_sub.get("parent") == parent_name
                    and self._viewing_sub.get("sub_id") == "live"
                ),
            })
        for sf in self._sub_files_of(parent_name):
            try:
                d = json.loads(sf.read_text(encoding="utf-8"))
                st = sf.stat()
            except (OSError, ValueError):
                continue
            children.append({
                "id": sf.stem,
                "parent": parent_name,
                "title": str(d.get("title") or sf.stem),
                "model": str(d.get("model") or ""),
                "sub_role": str(d.get("sub_role") or "executor"),
                "round": int(d.get("round") or 1),
                "status": str(d.get("status") or "completed"),
                "turns": len(d.get("messages") or []),
                "mtime": int(st.st_mtime),
                "busy": False,
                "live": False,
                "active": bool(
                    self._viewing_sub
                    and self._viewing_sub.get("parent") == parent_name
                    and self._viewing_sub.get("sub_id") == sf.stem
                ),
            })
        return children

    def _sub_messages_for_view(self) -> list[dict[str, Any]] | None:
        sv = self._viewing_sub
        if not sv:
            return None
        sub_id = str(sv.get("sub_id") or "")
        parent = str(sv.get("parent") or "")
        if sub_id == "live":
            for ctx in [self._active_ctx, *list(self._bg_ctxs.values())]:
                orch = getattr(ctx.chat, "orch", None)
                sub = getattr(orch, "active_sub", None) if orch is not None else None
                meta = getattr(orch, "active_sub_meta", None) if orch is not None else None
                if sub is not None and isinstance(meta, dict):
                    mp = str(meta.get("parent") or getattr(ctx.chat, "name", "") or "")
                    if not parent or mp == parent:
                        return list(getattr(sub, "messages", None) or [])
            return []
        sf = self._sub_dir() / f"{sub_id}.json"
        if not sf.is_file():
            return []
        try:
            d = json.loads(sf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if parent and d.get("parent") != parent:
            return []
        return list(d.get("messages") or [])

    def messages_snapshot(self) -> list[dict]:
        sub_msgs = self._sub_messages_for_view()
        if sub_msgs is not None:
            out = []
            for i, m in enumerate(sub_msgs):
                nm = _normalize_message(m, i, self.cli)
                nm["archived"] = True
                out.append(nm)
            return out
        return [_normalize_message(m, i, self.cli) for i, m in enumerate(self.chat.messages)]

    _BUSY_SAFE_SLASH_CMDS = frozenset({
        "", "stats", "diff", "clear", "ctx", "tokens", "status", "thinking",
        "queue", "todo", "jobs", "help", "sessions", "quit", "exit", "q",
    })
    _INSTANT_SLASH_CMDS = _BUSY_SAFE_SLASH_CMDS | frozenset({
        "cmd", "copy", "models", "hide", "show", "verbose", "voice", "say", "system",
    })
    _BUFFERED_SLASH_CMDS = frozenset({
        "", "help", "models", "sessions", "set", "index", "search",
        "memory", "status", "tokens", "jobs", "history",
    })

    def _split_slash(self, line: str) -> tuple[str, str] | None:
        stripped = str(line or "").lstrip()
        if not stripped.startswith("/"):
            return None
        cmd, _, arg = stripped[1:].partition(" ")
        return cmd.strip().lower(), arg.strip()

    def _is_busy_safe_slash(self, line: str) -> bool:
        parts = self._split_slash(line)
        if parts is None:
            return False
        cmd, arg = parts
        if cmd in self._BUSY_SAFE_SLASH_CMDS:
            return True
        if cmd == "cmd":
            return arg not in ("full", "short")
        if cmd == "history":
            return arg != "drop" and arg.split()[:1] != ["add"]
        if cmd == "set":
            return not arg
        return False

    def _is_instant_slash(self, line: str) -> bool:
        parts = self._split_slash(line)
        if parts is None:
            return False
        cmd, arg = parts
        if cmd in self._INSTANT_SLASH_CMDS:
            return True
        if cmd == "history":
            return arg != "drop" and arg.split()[:1] != ["add"]
        if cmd == "set":
            return not arg
        return False

    def enqueue_or_run(self, text: str, images: list[str] | None = None,
                       attachments: list[dict] | None = None, send_now: bool = False,
                       target_model: str | None = None, keep_current_model: bool = False) -> dict:
        stripped = str(text or "").lstrip()
        with self._lock:
            is_busy_now = self._busy
        if self._is_busy_safe_slash(stripped) or (not is_busy_now and self._is_instant_slash(stripped)):
            item_id = uuid.uuid4().hex[:8]
            try:
                self._run_slash_command(stripped)
                ok = True
            except Exception as e:
                self.hook.on_say(f"error: {e}")
                ok = False
            if not is_busy_now:
                self.bus.publish("turn_done", {
                    "ok": ok,
                    "stopped": False,
                    "is_command": True,
                    "messages_count": len(self.chat.messages),
                    "name": self.chat.name or "",
                })
            return {"status": "command", "id": item_id}
        item = {
            "id": uuid.uuid4().hex[:8],
            "text": text,
            "images": list(images or []),
            "attachments": list(attachments or []),
            "target_model": target_model or "",
            "keep_current_model": bool(keep_current_model),
        }
        with self._lock:
            if self._busy:
                if send_now:
                    self._msg_queue.insert(0, item)
                    should_stop = True
                    start = False
                else:
                    self._msg_queue.append(item)
                    should_stop = False
                    start = False
            else:
                cur_mid = (self.chat.model or {}).get("id") or ""
                self._busy = True
                self._generating = True
                self._busy_label = "loading" if (target_model and target_model != cur_mid) else "thinking"
                self._stop_requested = False
                should_stop = False
                start = True
        if should_stop:
            self.bus.publish("queue_changed", {"queue": self.queue_snapshot()})
            self.stop(clear_queue=False)
            return {"status": "interrupting", "id": item["id"]}
        if start:
            self._spawn_turn(item)
            return {"status": "started", "id": item["id"]}
        self.bus.publish("queue_changed", {"queue": self.queue_snapshot()})
        return {"status": "queued", "id": item["id"]}

    def stop(self, clear_queue: bool = False):
        self._stop_requested = True
        self.hook.cancel_all_gates()
        orch = getattr(self.chat, "orch", None)
        active_sub = getattr(orch, "active_sub", None) if orch is not None else None
        if active_sub is not None:
            try:
                active_sub.cancel()
            except Exception:
                pass
        self.chat.cancel()
        if clear_queue:
            with self._lock:
                self._msg_queue.clear()
            self.bus.publish("queue_changed", {"queue": self.queue_snapshot()})

    def stop_and_wait(self, timeout: float = 5.0) -> bool:
        self.stop(clear_queue=True)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if not self._busy:
                    return True
            time.sleep(0.03)
        with self._lock:
            return not self._busy

    def _spawn_turn(self, item: dict[str, Any]):
        if self._viewing_sub is not None:
            self._viewing_sub = None
            self.emit_messages()
            self.emit_state()
            self.bus.publish("sessions_changed", {})
        ctx = self._active_ctx

        def _run():
            self._hook_proxy.bind(ctx.hook)
            current = item
            try:
                while current is not None:
                    ok = False
                    stopped = False
                    is_command = False
                    skip_emit_msgs = False
                    is_view = (ctx is self._active_ctx)
                    try:
                        if is_view:
                            self.emit_state()
                        text = str(current.get("text") or "")
                        stripped = text.lstrip()
                        images = current.get("images") or None
                        attachments = current.get("attachments") or []
                        is_command = bool(stripped.startswith("/") and not images and not attachments)
                        if is_command:
                            msgs_before = len(ctx.chat.messages)
                            parts = self._split_slash(stripped)
                            cmd_name = parts[0] if parts else ""
                            cmd_arg = parts[1] if parts else ""
                            if ctx is self._active_ctx:
                                res = self._run_slash_command(stripped)
                            else:
                                res = ctx.chat.command(stripped)
                            if res == "cleared":
                                skip_emit_msgs = True
                            if (cmd_name == "retry" or (cmd_name in ("goal", "plan") and cmd_arg not in ("", "on", "off", "clear"))) and len(ctx.chat.messages) > msgs_before:
                                is_command = False
                            ok = True
                        else:
                            tgt = str(current.get("target_model") or "").strip()
                            keep_cur = bool(current.get("keep_current_model"))
                            cur_mid = (ctx.chat.model or {}).get("id") or ""
                            if tgt and tgt != cur_mid:
                                ctx.busy_label = "loading"
                                if ctx is self._active_ctx:
                                    self.emit_state()
                                try:
                                    ctx.chat.pick(tgt)
                                except SystemExit as e:
                                    raise RuntimeError(str(e))
                                ctx.busy_label = "thinking"
                                self.sync_server_state(ctx.chat)
                                if tgt == ctx.chat_saved_model and ctx.chat_saved_level in ctx.chat.values():
                                    ctx.chat.level = ctx.chat_saved_level
                            if not ctx.chat.model:
                                ctx.hook.on_say("error: no model loaded; select a model first")
                                ok = False
                            else:
                                if tgt or keep_cur or ctx.chat_saved_model:
                                    ctx.chat_saved_model = ""
                                    ctx.chat_saved_level = None
                                ctx.chat_dirty = True
                                if ctx is self._active_ctx:
                                    self.emit_state()
                                prefix_parts = []
                                if ctx.chat.pending:
                                    prefix_parts.append(ctx.chat.pending)
                                    ctx.chat.pending = ""
                                    ctx.recalled_turns = []
                                for att in attachments:
                                    aname = att.get("name") or "file"
                                    acontent = att.get("text") or ""
                                    if att.get("is_ref") and acontent:
                                        prefix_parts.append(f"{acontent}\n")
                                    elif acontent:
                                        prefix_parts.append(f"{aname}:\n```\n{acontent}\n```\n")
                                merged_imgs = list(ctx.chat.images) + list(images or [])
                                ctx.chat.images = []
                                full_text = ("\n".join(prefix_parts) + "\n" + text) if prefix_parts else text
                                ok = bool(ctx.chat.ask(full_text, images=merged_imgs or None))
                                stopped = bool(ctx.chat.stopped)
                                if ctx.chat.messages:
                                    try:
                                        ctx.chat.save()
                                        ctx.chat_dirty = False
                                    except OSError:
                                        pass
                    except Exception as e:
                        ctx.hook.on_say(f"error: {e}")
                        ok = False
                    finally:
                        ctx.live_stream = None
                        if ctx is self._active_ctx:
                            self.bus.publish("turn_done", {
                                "ok": ok,
                                "stopped": stopped,
                                "is_command": is_command,
                                "messages_count": len(ctx.chat.messages),
                                "name": ctx.chat.name or "",
                            })
                            if not skip_emit_msgs:
                                self.emit_messages()
                        else:
                            self.emit_bg_sessions()
                    with self._lock:
                        if ctx.msg_queue and not self._shutdown.is_set():
                            current = ctx.msg_queue.pop(0)
                            ctx.stop_requested = False
                            ctx.busy_label = "thinking"
                            next_q = list(ctx.msg_queue)
                        else:
                            current = None
                            ctx.busy = False
                            ctx.generating = False
                            ctx.busy_label = ""
                            next_q = []
                    if current is not None and ctx is self._active_ctx:
                        self.bus.publish("queue_changed", {"queue": [
                            {"id": q["id"], "text": q["text"], "n_images": len(q.get("images") or []),
                             "n_attachments": len(q.get("attachments") or [])}
                            for q in next_q
                        ]})
                if ctx is self._active_ctx:
                    self.emit_state()
                else:
                    ctx.done_unread = True
                    self.bus.publish("bg_done", {
                        "ctx_id": ctx.ctx_id,
                        "name": ctx.chat.name or "",
                        "title": self._ctx_title(ctx),
                        "stopped": stopped,
                    })
                    self.emit_bg_sessions()
            finally:
                self._hook_proxy.unbind()

        ctx.worker = threading.Thread(target=_run, daemon=True, name=f"almond-gui-turn-{ctx.ctx_id}")
        ctx.worker.start()

    def free_gpu(self, cmd: str = "") -> dict:
        if not self.chat.routed:
            self.hook.on_say("error: free GPU requires the router")
            return {"ok": False, "error": "free GPU requires the router"}
        # Also skip locked-chat guard? No, keep normal send flow but always return to parent chat first.
        if self._viewing_sub is not None:
            self._viewing_sub = None
            self.emit_messages()
            self.emit_state()
            self.bus.publish("sessions_changed", {})
        if not self.chat.model:
            self.hook.on_say("error: no model loaded")
            return {"ok": False, "error": "no model loaded"}
        mid = self.chat.model["id"]
        self.chat.api.post("/models/unload", {"model": mid})
        self.hook.on_say(f"Unloaded {mid}. GPUs and RAM are free.")
        if cmd:
            r = subprocess.run(["bash", "-c", cmd], cwd=self.chat.agent.root if self.chat.agent else Path.cwd(),
                               capture_output=True, text=True)
            tail = ((r.stdout or "") + (r.stderr or "")).strip()[-2000:]
            self.hook.on_say(f"$ {cmd}\n{tail}\n[exit code {r.returncode}]")
        self.cli._load_with_progress(self.chat.api, mid, f"reloading {mid}")
        return {"ok": True}

    def _delegate_command(self, cmd: str, norm_line: str):
        if cmd in self._BUFFERED_SLASH_CMDS:
            self.hook.begin_say_buffer()
            try:
                self.chat.command(norm_line)
            finally:
                lines = self.hook.end_say_buffer()
            if lines:
                self.hook.on_say("\n".join(lines))
        else:
            self.chat.command(norm_line)

    def _run_slash_command(self, line: str) -> Any:
        parts = self._split_slash(line)
        if parts is None:
            return False
        cmd, arg = parts
        norm_line = "/" + cmd + (" " + arg if arg else "")
        if cmd in ("quit", "exit", "q"):
            self.hook.on_say("Close the window to exit Almond Desktop.")
            return True
        if cmd == "revert":
            res = self.revert_last()
            self.hook.on_say(res.get("message") or "Reverted.")
            return True
        if cmd == "history":
            if arg == "drop" or arg.split()[:1] == ["add"]:
                self._delegate_command(cmd, norm_line)
                self.emit_state()
            else:
                self.bus.publish("open_tab", {"tab": "diff", "query": arg if (arg and not arg.isdigit()) else ""})
            return True
        if cmd == "system":
            self.chat.command(norm_line)
            self.hook.on_say("System prompt updated." if arg else "System prompt cleared.")
            self.emit_state()
            return True
        if cmd == "stats":
            self.bus.publish("open_tab", {"tab": "monitor"})
            return True
        if cmd == "diff":
            self.bus.publish("open_tab", {"tab": "diff"})
            return True
        if cmd == "new":
            self.new_chat()
            return True
        if cmd == "clear":
            self.bus.publish("clear_view", {})
            return "cleared"
        if cmd == "load":
            words = arg.split()
            if words and words[-1] == "full":
                words = words[:-1]
            target = " ".join(words)
            f = self.chat.saved_one(target)
            if f:
                self.load_session(f)
                self.bus.publish("sessions_changed", {})
            return True
        if cmd == "edit":
            res = self.edit_last()
            if res.get("ok"):
                self.bus.publish("prefill_composer", {"text": res.get("text", ""), "images": res.get("images", [])})
            else:
                self.hook.on_say(res.get("error") or "No user message to edit.")
            return True
        if cmd == "undo":
            res = self.undo_last()
            self.hook.on_say("The last exchange dropped." if res.get("ok") else (res.get("error") or "Nothing to undo."))
            return True
        if cmd == "retry":
            if not self.chat.model:
                self.hook.on_say("error: no model loaded; select a model first")
                return True
            i = self._find_last_user_idx()
            if i is None:
                self.hook.on_say("No user message to retry.")
                return True
            text, imgs = _extract_images_and_text(self.chat.messages[i].get("content"))
            del self.chat.messages[i:]
            self._chat_dirty = True
            self.emit_messages()
            self.chat.ask(text, images=imgs or None)
            if self.chat.messages:
                try:
                    self.chat.save()
                    self._chat_dirty = False
                except OSError:
                    pass
            self.emit_state()
            return True
        if cmd == "model":
            if not arg:
                self.hook.on_say(f"{self.chat.model['id']} (thinking {self.chat.level_text()})" if self.chat.model else "No model loaded.")
            else:
                try:
                    self.chat.pick(arg)
                except SystemExit as e:
                    self.hook.on_say(f"error: {e}")
                    return True
                except RuntimeError as e:
                    self.hook.on_say(f"could not load it: {e}")
                    return True
                self._chat_saved_model = ""
                self._chat_saved_level = None
                self.hook.on_say(f"Loaded {self.chat.model['id']}.")
                self.emit_state()
            return True
        if cmd == "queue":
            if not arg:
                with self._lock:
                    q = list(self._msg_queue)
                if not q:
                    self.hook.on_say("Nothing queued.")
                else:
                    self.hook.on_say("\n".join(f"{i}. {' '.join(x['text'].split())}" for i, x in enumerate(q, 1)))
                return True
            if arg == "clear":
                with self._lock:
                    n = len(self._msg_queue)
                    self._msg_queue.clear()
                self.bus.publish("queue_changed", {"queue": self.queue_snapshot()})
                self.hook.on_say(f"{n} queued message(s) dropped.")
                return True
            if arg.startswith("drop"):
                ids = sorted({int(x) for x in arg[4:].split() if x.isdigit()}, reverse=True)
                gone = []
                with self._lock:
                    for idx in ids:
                        if 0 < idx <= len(self._msg_queue):
                            gone.append(self._msg_queue.pop(idx - 1))
                self.bus.publish("queue_changed", {"queue": self.queue_snapshot()})
                self.hook.on_say(f"Dropped {len(gone)}.")
                return True
            if arg == "edit" or arg.startswith("edit "):
                rest = arg[4:].strip()
                with self._lock:
                    if not self._msg_queue:
                        self.hook.on_say("Nothing queued.")
                        return True
                    idx = int(rest) if rest.isdigit() else len(self._msg_queue)
                    if not (1 <= idx <= len(self._msg_queue)):
                        self.hook.on_say(f"/queue edit [N]: 1-{len(self._msg_queue)}")
                        return True
                    picked = self._msg_queue.pop(idx - 1)
                self.bus.publish("queue_changed", {"queue": self.queue_snapshot()})
                self.bus.publish("prefill_composer", {"text": picked.get("text", ""), "images": picked.get("images") or []})
                return True
            if arg == "now":
                with self._lock:
                    n = len(self._msg_queue)
                    can_drain = bool(n and not self._busy)
                    first = self._msg_queue.pop(0) if can_drain else None
                    if can_drain:
                        self._busy = True
                        self._generating = True
                        self._busy_label = "thinking"
                        self._stop_requested = False
                if first is not None:
                    self.bus.publish("queue_changed", {"queue": self.queue_snapshot()})
                    self._spawn_turn(first)
                else:
                    self.hook.on_say(f"{n} queued message(s) will send next." if n else "Nothing queued.")
                return True
            return True
        if cmd == "free":
            if not self.chat.routed:
                self.hook.on_say("error: free GPU requires the router")
            elif not self.chat.model:
                self.hook.on_say("error: no model loaded")
            elif not arg:
                self.bus.publish("open_modal", {"modal": "free_gpu"})
            else:
                self.free_gpu(arg)
            return True
        if cmd == "thinking":
            last = next((m for m in reversed(self.chat.messages) if m.get("role") == "assistant"
                         and m.get("reasoning_content")), None)
            self.hook.on_say(last["reasoning_content"].strip() if last else "No thinking yet.")
            return True
        if cmd == "cmd":
            if arg in ("full", "short"):
                self._delegate_command(cmd, norm_line)
            else:
                self.hook.on_say(self.cli.LAST_CMD[0] or "No command yet.")
            return True
        if cmd == "copy":
            if any(shutil.which(b) for b in ("wl-copy", "xclip", "xsel")):
                self._delegate_command(cmd, norm_line)
                return True
            text = self._last_assistant_text()
            if not text:
                self.hook.on_say("No assistant answer yet.")
                return True
            if arg.lower() == "code":
                blocks = re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S)
                if not blocks:
                    self.hook.on_say("No fenced code block in the last answer.")
                    return True
                text = blocks[-1].rstrip("\n")
            self.bus.publish("copy_text", {"text": text})
            self.hook.on_say(f"Copied last {'code block' if arg.lower() == 'code' else 'answer'} ({len(text)} chars).")
            return True
        if cmd == "voice":
            self._voice_enabled = arg != "off" if arg in ("on", "off") else not self._voice_enabled
            self.hook.on_say(f"Voice replies {'on' if self._voice_enabled else 'off'}.")
            self.emit_state()
            return True
        if cmd == "say":
            txt = arg or self._last_assistant_text()
            if txt:
                self.bus.publish("play_tts", {"text": txt})
            else:
                self.hook.on_say("No answer to read aloud yet.")
            return True
        if cmd in ("save", "rename", "delete"):
            self._delegate_command(cmd, norm_line)
            if cmd == "delete" and self.chat.name is None:
                self._chat_saved_model = ""
                self._chat_saved_level = None
                self._chat_dirty = False
            self.bus.publish("sessions_changed", {})
            self.emit_messages()
            self.emit_state()
            return True
        if cmd == "index":
            self._delegate_command(cmd, norm_line)
            self.bus.publish("docs_changed", {})
            self.emit_state()
            return True
        if cmd == "schedule":
            self._delegate_command(cmd, norm_line)
            self.bus.publish("tasks_changed", self.tasks_snapshot())
            self.emit_state()
            return True
        if cmd == "todo":
            if arg.lower() == "clear":
                self.cli.TODO.clear()
                self.cli._notify_tasks_changed()
                self.emit_state()
            else:
                self.bus.publish("todo_focus", {})
            return True
        if cmd in ("hide", "show"):
            self._delegate_command(cmd, norm_line)
            save_ui_prefs({
                "show_thinking": bool(self.chat.show),
                "think_lines": int(getattr(self.chat, "think_lines", 0) or 0),
            })
            self.emit_state()
            return True
        # Delegate directly to Chat.command for everything else!
        self._delegate_command(cmd, norm_line)
        if cmd == "agent" and not self.chat.agent:
            self.disable_agent_dependents()
        self.emit_messages()
        self.emit_state()
        return True

    def disable_agent_dependents(self):
        chat = self.chat
        c = self.cli
        if chat.plan:
            chat.set_plan(False)
        if chat.gui:
            chat.gui = False
            c.GUI.close()
            c.GUI_AGENT.close()
        orch = getattr(chat, "orch", None)
        if orch is not None and orch.cfg.enabled:
            orch.cfg.enabled = False
            orch.phase = ""

    def _last_assistant_text(self) -> str:
        for m in reversed(self.chat.messages):
            if m.get("role") == "assistant":
                t, _ = _extract_images_and_text(m.get("content"))
                if t.strip():
                    return t.strip()
        return ""

    def run_bg_action(self, label: str, fn):
        ctx = self._active_ctx
        with self._lock:
            if ctx.busy:
                raise RuntimeError("busy")
            ctx.busy = True
            ctx.busy_label = label
        self.emit_state()

        def _worker():
            self._hook_proxy.bind(ctx.hook)
            skip_emit_msgs = False
            try:
                res = fn()
                if res == "cleared":
                    skip_emit_msgs = True
            except Exception as e:
                ctx.hook.on_say(f"error: {e}")
            finally:
                with self._lock:
                    ctx.busy = False
                    ctx.busy_label = ""
                if ctx is not self._active_ctx:
                    if not ctx.chat.messages and not ctx.msg_queue:
                        with self._ctxs_lock:
                            self._bg_ctxs.pop(ctx.ctx_id, None)
                    self.emit_bg_sessions()
                else:
                    if not skip_emit_msgs:
                        self.emit_messages()
                self.emit_state()
                self._hook_proxy.unbind()

        threading.Thread(target=_worker, daemon=True).start()

    def load_session(self, f: Path, background: bool = False) -> dict:
        """Load a saved conversation immediately WITHOUT switching/reloading the running model.

        If a live background chat already holds `f.stem`, activates it directly so its running
        stream/tools/gates are restored untouched. When `background=True` and the current chat
        is busy, parks the current chat in background instead of stopping it.
        """
        with self._ctxs_lock:
            live_bg = next((c for c in self._bg_ctxs.values() if c.chat.name == f.stem), None)
        if live_bg is not None:
            self._park_active_ctx()
            self._activate_ctx(live_bg)
            return {
                "ok": True,
                "name": f.stem,
                "ctx_id": live_bg.ctx_id,
                "chat_model": live_bg.chat_saved_model or ((live_bg.chat.model or {}).get("id") or ""),
                "current_model": (live_bg.chat.model or {}).get("id") or "",
                "model_mismatch": bool(
                    live_bg.chat_saved_model
                    and (not live_bg.chat.model or live_bg.chat_saved_model != live_bg.chat.model.get("id"))
                ),
            }
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            return {"ok": False, "error": f"could not read session: {e}"}
        if background and self.busy and (self._generating or self._busy_label != "starting"):
            self._park_active_ctx()
            new_id = uuid.uuid4().hex[:8]
            new_hook = GuiHook(self.bus, self, ctx_id=new_id)
            new_chat = self._clone_chat(self._active_ctx.chat)
            new_ctx = _ChatContext(new_id, new_chat, new_hook)
            new_chat.load(f, keep_model=True)
            new_ctx.chat_saved_model = str(d.get("model") or "")
            new_ctx.chat_saved_level = d.get("level")
            new_ctx.todos = [dict(x) for x in self.cli.TODO]
            self._activate_ctx(new_ctx)
            cur_mid = (new_chat.model or {}).get("id") or ""
            mismatch = bool(new_ctx.chat_saved_model and (not cur_mid or new_ctx.chat_saved_model != cur_mid))
            return {
                "ok": True,
                "name": f.stem,
                "ctx_id": new_ctx.ctx_id,
                "backgrounded": True,
                "chat_model": new_ctx.chat_saved_model,
                "current_model": cur_mid,
                "model_mismatch": mismatch,
            }
        if self._chat_dirty and self.chat.messages and self.chat.name != f.stem:
            try:
                self.chat.save()
            except OSError:
                pass
        prev_name = self.chat.name
        prev_locked = bool(getattr(self.chat, "password_lock", None))
        # Prevent Chat.load() from re-saving a clean browsed conversation with the currently active model.
        self._viewing_sub = None
        self.chat.messages = []
        self.chat.load(f, keep_model=True)
        if prev_name and prev_locked and prev_name != f.stem:
            self._unlocked_chats.pop(prev_name, None)
        self._active_ctx.todos = [dict(x) for x in self.cli.TODO]
        self._active_ctx.live_stream = None
        self._active_ctx.live_tools = []
        self._active_ctx.notices = []
        self._chat_saved_model = str(d.get("model") or "")
        self._chat_saved_level = d.get("level")
        self._chat_dirty = False
        self._recalled_turns = []
        self.chat.pending = ""
        cur_mid = (self.chat.model or {}).get("id") or ""
        mismatch = bool(self._chat_saved_model and (not cur_mid or self._chat_saved_model != cur_mid))
        self.bus.publish("ctx_switched", {
            "ctx_id": self._active_ctx.ctx_id,
            "live_stream": None,
            "live_tools": [],
            "notices": [],
            "pending_gates": self.hook.pending_gates(),
        })
        self.emit_messages()
        self.emit_state()
        return {
            "ok": True,
            "name": f.stem,
            "ctx_id": self._active_ctx.ctx_id,
            "chat_model": self._chat_saved_model,
            "current_model": cur_mid,
            "model_mismatch": mismatch,
        }

    def new_chat(self, background: bool = False) -> dict:
        if background and self.busy and (self._generating or self._busy_label != "starting"):
            old_id = self._active_ctx.ctx_id
            self._park_active_ctx()
            new_id = uuid.uuid4().hex[:8]
            new_hook = GuiHook(self.bus, self, ctx_id=new_id)
            new_chat = self._clone_chat(self._active_ctx.chat)
            new_ctx = _ChatContext(new_id, new_chat, new_hook)
            self._activate_ctx(new_ctx)
            return {"saved": None, "backgrounded": True, "bg_ctx_id": old_id, "ctx_id": new_id}
        self._viewing_sub = None
        saved = self.chat.save() if (self._chat_dirty and self.chat.messages) else None
        if self.chat.name and getattr(self.chat, "password_lock", None):
            self._unlocked_chats.pop(self.chat.name, None)
        self.chat.messages = []
        self.chat.ctx_used = 0
        self.chat.name = None
        self.chat.password_lock = None
        self.chat.usage = self.cli.usage_new()
        self.chat.pending = ""
        self.chat.images = []
        self._recalled_turns = []
        self._chat_dirty = False
        self._chat_saved_model = ""
        self._chat_saved_level = None
        self._active_ctx.todos = []
        self._active_ctx.live_stream = None
        self._active_ctx.live_tools = []
        self._active_ctx.notices = []
        self.cli.TODO.clear()
        self.cli._notify_tasks_changed()
        self.chat.date = time.strftime("%Y-%m-%d")
        self.bus.publish("ctx_switched", {
            "ctx_id": self._active_ctx.ctx_id,
            "live_stream": None,
            "live_tools": [],
            "notices": [],
            "pending_gates": [],
        })
        self.emit_messages()
        self.emit_state()
        return {"saved": saved, "ctx_id": self._active_ctx.ctx_id}

    def revert_last(self) -> dict:
        ag = self.chat.agent
        last = ag.ckpt.last() if ag else None
        if not last:
            return {"ok": False, "message": "Nothing to revert: no changes in the kept turns."}
        label, saved = last
        lines = ag.ckpt.revert()
        self.chat.messages.append({
            "role": "user",
            "content": "[Almond, not the user] The user reverted the files you changed in the turn "
                       f"{label!r}: " + ", ".join(map(str, saved))
                       + ". They are as they were before it; read them again before editing.",
        })
        self.chat.messages.append({"role": "assistant", "content": "Understood."})
        self._chat_dirty = True
        try:
            if self.chat.messages:
                self.chat.save()
                self._chat_dirty = False
        except OSError:
            pass
        self.emit_messages()
        self.emit_state()
        return {"ok": True, "label": label, "files": [str(p) for p in saved], "lines": lines,
                "message": f"Reverted {len(saved)} file(s) from {label!r}."}

    def retry_last(self, target_model: str | None = None, keep_current_model: bool = False):
        i = self._find_last_user_idx()
        if i is None:
            return {"ok": False, "error": "No user message to retry."}
        old_rate = self.chat.token_rate() if self.chat.messages else (1 / 3.5)
        text, imgs = _extract_images_and_text(self.chat.messages[i].get("content"))
        del self.chat.messages[i:]
        self._recalc_ctx_after_truncate(old_rate)
        self._chat_dirty = True
        self.emit_messages()
        self.emit_state()
        return self.enqueue_or_run(
            text, images=imgs, target_model=target_model, keep_current_model=keep_current_model,
        )

    def _recalc_ctx_after_truncate(self, old_rate: float):
        if not self.chat.messages:
            self.chat.ctx_used = 0
            return
        try:
            rate = min(float(old_rate or (1 / 3.5)), 0.5)
            est = int(self.chat.est_tokens(self.chat.wire(), rate))
            self.chat.ctx_used = min(int(self.chat.ctx_used or 0), est) if self.chat.ctx_used else est
        except Exception:
            self.chat.ctx_used = 0

    def undo_last(self):
        i = self._find_last_user_idx()
        if i is None:
            return {"ok": False, "error": "No user message to undo."}
        old_rate = self.chat.token_rate() if self.chat.messages else (1 / 3.5)
        del self.chat.messages[i:]
        self._recalc_ctx_after_truncate(old_rate)
        self._chat_dirty = True
        self.emit_messages()
        self.emit_state()
        return {"ok": True}

    def edit_last(self):
        i = self._find_last_user_idx()
        if i is None:
            return {"ok": False, "error": "No user message to edit."}
        return self.edit_at(i)

    def edit_at(self, index: int):
        c = self.cli
        if not isinstance(index, int) or index < 0 or index >= len(self.chat.messages):
            return {"ok": False, "error": "Message index out of range."}
        msg = self.chat.messages[index]
        if msg.get("role") != "user" or c.is_compact_notes(msg) or c.is_almond_note(msg):
            return {"ok": False, "error": "Only user messages can be edited."}
        old_rate = self.chat.token_rate() if self.chat.messages else (1 / 3.5)
        dropped = len(self.chat.messages) - index - 1
        text, imgs = _extract_images_and_text(msg.get("content"))
        del self.chat.messages[index:]
        self._recalc_ctx_after_truncate(old_rate)
        self._chat_dirty = True
        if self.chat.name and self.chat.messages:
            try:
                self.chat.save()
                self._chat_dirty = False
            except OSError:
                pass
        self.emit_messages()
        self.emit_state()
        return {"ok": True, "text": text, "images": imgs, "dropped": dropped}

    def _find_last_user_idx(self) -> int | None:
        c = self.cli
        return next(
            (j for j in range(len(self.chat.messages) - 1, -1, -1)
             if self.chat.messages[j].get("role") == "user"
             and not c.is_compact_notes(self.chat.messages[j])
             and not c.is_almond_note(self.chat.messages[j])),
            None,
        )

    def sessions_list(self) -> list[dict]:
        rows = self.chat.saved()
        with self._ctxs_lock:
            bg_by_name = {c.chat.name: c for c in self._bg_ctxs.values() if c.chat.name}
        out = []
        for f, d in rows:
            n = sum(1 for m in d.get("messages", []) if m.get("role") == "user" and not self.cli.is_almond_note(m))
            bg = bg_by_name.get(f.stem)
            lock = _chat_lock_record(d)
            out.append({
                "name": f.stem,
                "model": d.get("model", "?"),
                "turns": n,
                "ctx_used": d.get("ctx_used", 0),
                "mtime": int(f.stat().st_mtime),
                "active": f.stem == self.chat.name and not self._viewing_sub,
                "locked": lock is not None,
                "unlocked": bool(lock is not None and (f.stem == self.chat.name or self._unlocked_chats.get(f.stem) == lock.get("hash"))),
                "ctx_id": bg.ctx_id if bg is not None else (self._active_ctx.ctx_id if f.stem == self.chat.name else ""),
                "busy": bool(bg.busy) if bg is not None else bool(f.stem == self.chat.name and self.busy),
                "has_gate": bool(bg.hook.pending_gates()) if bg is not None else bool(f.stem == self.chat.name and self.hook.pending_gates()),
                "done_unread": bool(bg.done_unread) if bg is not None else False,
                "children": self._sub_children_of(f.stem),
            })
        return out

    def history_payload(self, query: str = "") -> dict:
        c = self.cli
        msgs = self.chat.full_history()
        turns_raw = c.history_turns(msgs)
        q = query.strip().lower()
        turns = []
        for num, group in turns_raw:
            items = []
            match = not q
            for m in group:
                nm = _normalize_message(m, 0, c)
                if q and (q in nm["text"].lower() or q in (nm.get("reasoning") or "").lower()):
                    match = True
                items.append(nm)
            if not match:
                continue
            first_user = next((it["text"] for it in items if it["role"] == "user" and not it["is_note"]), "")
            first_asst = next((it["text"] for it in items if it["role"] == "assistant" and it["text"]), "")
            n_tools = sum(len(it.get("tool_calls") or []) for it in items)
            is_compacted = any(it["role"] == "_compacted" or it["is_compact"] for it in items)
            when = next((it.get("when") or it.get("time") for it in items if it.get("when") or it.get("time")), "")
            turns.append({
                "num": num,
                "is_compacted": is_compacted,
                "when": when,
                "preview_user": first_user[:240],
                "preview_assistant": first_asst[:300],
                "n_tools": n_tools,
                "recalled": num in self._recalled_turns,
                "items": items,
            })
        return {"turns": turns, "recalled_turns": list(self._recalled_turns)}

    def metrics_payload(self) -> dict:
        c = self.cli
        chat = self.chat
        raw = None
        err = None
        try:
            raw = chat.api.get("/metrics", timeout=2)
        except Exception as e:
            err = str(e)
        s = chat.usage
        last_req = (raw.get("requests") or [None])[0] if isinstance(raw, dict) else None
        totals = raw.get("totals") if isinstance(raw, dict) else None
        orch = getattr(chat, "orch", None)

        def _row(label: str, d: dict | None, prompt_ms_key="prompt_ms", dec_ms_key="decode_ms",
                 out_key="output", cached_key="cached", read_key="read"):
            if not d:
                return None
            n = d.get("requests") or 0
            pt = d.get("prompt_tokens") or 0
            ca = d.get(cached_key)
            rd = d.get(read_key)
            if rd is None and pt and ca is not None:
                rd = max(0, pt - ca)
            wr = d.get(out_key) or 0
            pms = d.get(prompt_ms_key) or 0.0
            dms = d.get(dec_ms_key) or 0.0
            return {
                "label": label,
                "requests": n,
                "prompt_tokens": pt,
                "cached": ca,
                "read": rd,
                "output": wr,
                "cache_pct": round(100 * ca / pt, 1) if pt and ca is not None else None,
                "prompt_tok_s": round(rd / (pms / 1000), 1) if pms and rd else None,
                "decode_tok_s": round(wr / (dms / 1000), 1) if dms and wr else None,
            }

        rows = [_row("Conversation", s)]
        if orch:
            p_u = dict(orch.usage_by_role["planner"])
            e_u = dict(orch.usage_by_role["executor"])
            live_sub = getattr(orch, "active_sub", None)
            if live_sub is not None:
                su = getattr(live_sub, "usage", None) or {}
                for k, v in su.items():
                    if isinstance(v, (int, float)):
                        e_u[k] = (e_u.get(k) or 0) + v
            if p_u.get("requests") or e_u.get("requests"):
                if p_u.get("requests"):
                    rows.append(_row("  planner", p_u))
                if e_u.get("requests"):
                    rows.append(_row("  executor", e_u))
        if last_req:
            pt = last_req.get("prompt_tokens") or 0
            ca = last_req.get("cache_n")
            if ca is None:
                ca = last_req.get("reused")
            rd = max(0, pt - ca) if ca is not None else None
            rows.append({
                "label": "Last request",
                "requests": 1,
                "prompt_tokens": pt,
                "cached": ca,
                "read": rd,
                "output": last_req.get("output_tokens") or 0,
                "cache_pct": round(100 * ca / pt, 1) if pt and ca is not None else None,
                "prompt_tok_s": round(last_req.get("prompt_tok_s"), 1) if last_req.get("prompt_tok_s") else None,
                "decode_tok_s": round(last_req.get("decode_tok_s"), 1) if last_req.get("decode_tok_s") else None,
            })
        if totals:
            rows.append(_row("Server total", totals, out_key="output_tokens", cached_key="reused", read_key=None))
        return {"metrics": raw, "error": err, "tokens_rows": [r for r in rows if r]}


def create_server(session: GuiSession, port: int = 0) -> ThreadingHTTPServer:
    """Create the localhost-only ThreadingHTTPServer serving static assets + JSON/SSE API."""
    token = session.token
    web_root = WEB_DIR.resolve()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass  # keep terminal clean

        def _send_json(self, obj: Any, status: int = 200):
            body = json.dumps(obj, ensure_ascii=False, default=_safe_json_val).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, data: bytes, ctype: str, status: int = 200, cache: str = "no-store"):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(data)

        def _read_body(self) -> bytes:
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                return b""
            if length < 0 or length > MAX_BODY_BYTES:
                raise ValueError("body too large")
            return self.rfile.read(length) if length else b""

        def _read_json(self) -> dict:
            raw = self._read_body()
            if not raw:
                return {}
            obj = json.loads(raw.decode("utf-8"))
            return obj if isinstance(obj, dict) else {}

        def _check_auth(self, query: dict) -> bool:
            hdr = self.headers.get("X-Almond-Token") or ""
            if hdr and hmac.compare_digest(hdr, token):
                return True
            qtok = (query.get("token") or [""])[0]
            if qtok and hmac.compare_digest(qtok, token):
                return True
            return False

        def do_GET(self):
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            query = parse_qs(parsed.query)

            # Authenticated workspace static serving for HTML iframe previews (relative CSS/JS/images work)
            if path.startswith("/api/workspace/"):
                rest = path[len("/api/workspace/"):]
                seg_tok, sep, rel_str = rest.partition("/")
                if not seg_tok or not hmac.compare_digest(seg_tok, token):
                    return self._send_json({"error": "unauthorized"}, 401)
                if not sep or not rel_str or rel_str.startswith("/") or ".." in Path(rel_str).parts:
                    return self._send_json({"error": "forbidden"}, 403)
                cwd = _workspace_root(session.chat)
                try:
                    target = (cwd / rel_str).resolve()
                except OSError:
                    return self._send_json({"error": "forbidden"}, 403)
                if not (target == cwd or cwd in target.parents):
                    return self._send_json({"error": "forbidden"}, 403)
                if not target.is_file():
                    return self._send_json({"error": "not found"}, 404)
                try:
                    data = target.read_bytes()
                except OSError as e:
                    return self._send_json({"error": str(e)}, 500)
                ctype = _guess_mime(target)
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return

            if not path.startswith("/api/"):
                return self._serve_static(path)

            if not self._check_auth(query):
                return self._send_json({"error": "unauthorized"}, 401)

            if path == "/api/events":
                return self._handle_sse()
            if path == "/api/state":
                return self._send_json(session.state_snapshot())
            if path == "/api/messages":
                return self._send_json({"messages": session.messages_snapshot()})
            if path == "/api/chat/archived":
                inc_imgs = (query.get("images") or ["0"])[0] in ("1", "true", "yes")
                return self._send_json(session.archived_messages_payload(include_images=inc_imgs))
            if path == "/api/sessions":
                return self._send_json({"sessions": session.sessions_list()})
            if path == "/api/models":
                try:
                    session.chat.refresh()
                except Exception as e:
                    return self._send_json({"error": str(e)}, 502)
                return self._send_json(session.state_snapshot())
            if path == "/api/ui-prefs":
                return self._send_json(load_ui_prefs())
            if path == "/api/server":
                return self._send_json(session.server_info())
            if path == "/api/models-mgr/local":
                st_out = session.models_mgr.local_status()
                prefs = load_ui_prefs()
                st_out["is_custom_models_dir"] = bool(str(prefs.get("models_dir") or os.environ.get("ALMOND_MODELS_DIR") or "").strip())
                st_out["default_models_dir"] = str((Path(session.cli.ROOT) / "models").resolve())
                return self._send_json(st_out)
            if path == "/api/runtime/status":
                return self._send_json(session.runtime_mgr.status())
            if path == "/api/runtime/catalog":
                force = (query.get("refresh") or [""])[0] in ("1", "true")
                return self._send_json(session.runtime_mgr.fetch_catalog(force=force))
            if path == "/api/diff":
                return self._send_json(_compute_diff_payload(session.chat))
            if path == "/api/git/status":
                return self._send_json(git_status_payload(session.chat))
            if path == "/api/git/diff":
                rel = (query.get("path") or [""])[0]
                scope = (query.get("scope") or ["unstaged"])[0]
                st_code, payload = git_file_diff_payload(session.chat, rel, scope)
                return self._send_json(payload, st_code)
            if path == "/api/artifacts":
                return self._send_json(artifacts_payload(session.chat))
            if path == "/api/artifacts/all":
                inc = (query.get("include_current") or ["0"])[0] in ("1", "true", "yes")
                return self._send_json(all_artifacts_payload(session.chat, include_current=inc))
            if path == "/api/clipboard/image":
                return self._send_json(_read_clipboard_image())
            if path == "/api/term/status":
                return self._send_json(session.terminal.status())
            if path == "/api/artifact/raw":
                raw_p = (query.get("path") or [""])[0]
                target = _resolve_allowed_artifact(session.chat, raw_p)
                if target is None:
                    # Distinguish missing vs forbidden cleanly
                    p_check = Path(os.path.expanduser(raw_p)) if raw_p else None
                    if p_check and not p_check.is_absolute():
                        p_check = _workspace_root(session.chat) / p_check
                    if p_check is not None and not p_check.exists():
                        return self._send_json({"error": "not found"}, 404)
                    return self._send_json({"error": "forbidden"}, 403)
                try:
                    data = target.read_bytes()
                except OSError as e:
                    return self._send_json({"error": str(e)}, 500)
                self.send_response(200)
                self.send_header("Content-Type", _guess_mime(target))
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            if path == "/api/artifact/text":
                raw_p = (query.get("path") or [""])[0]
                target = _resolve_allowed_artifact(session.chat, raw_p)
                if target is None:
                    p_check = Path(os.path.expanduser(raw_p)) if raw_p else None
                    if p_check and not p_check.is_absolute():
                        p_check = _workspace_root(session.chat) / p_check
                    if p_check is not None and not p_check.exists():
                        return self._send_json({"error": "not found"}, 404)
                    return self._send_json({"error": "forbidden"}, 403)
                cwd = _workspace_root(session.chat)
                in_cwd = target == cwd or cwd in target.parents
                rel = str(target.relative_to(cwd)) if in_cwd else str(target)
                ext = target.suffix.lower()
                kind = _ARTIFACT_KINDS.get(ext, "text")
                st_info = target.stat()
                text_out = None
                if kind not in ("image", "pdf"):
                    try:
                        raw_b = target.read_bytes()[:524_288]
                        if b"\0" not in raw_b[:8192]:
                            text_out = raw_b.decode("utf-8", errors="replace")
                    except OSError as e:
                        return self._send_json({"error": str(e)}, 500)
                return self._send_json({
                    "path": str(target),
                    "rel": rel,
                    "name": target.name,
                    "kind": kind,
                    "ext": ext,
                    "size": int(st_info.st_size),
                    "in_cwd": in_cwd,
                    "text": text_out,
                })
            if path == "/api/files/list":
                q = (query.get("q") or [""])[0]
                raw_lim = (query.get("limit") or ["20"])[0]
                try:
                    lim = int(raw_lim)
                except ValueError:
                    lim = 20
                return self._send_json(list_workspace_files(session.chat, q, limit=lim))
            if path == "/api/history":
                q = (query.get("q") or [""])[0]
                return self._send_json(session.history_payload(q))
            if path == "/api/metrics":
                return self._send_json(session.metrics_payload())
            if path == "/api/docs":
                idx = session.cli.AX.doc_index()
                rows = [{"path": p, "passages": n, "vectors": v} for p, n, v in idx.files(None)]
                return self._send_json({
                    "files": rows,
                    "semantic": bool(idx.embedder is not None),
                    "indexing": session._indexing,
                })
            m_job = re.fullmatch(r"/api/jobs/(\d+)/log", path)
            if m_job:
                try:
                    n_lines = int((query.get("lines") or ["80"])[0])
                    n_lines = max(1, min(n_lines, 500))
                    j = session.cli.JOBS.get(m_job.group(1))
                    return self._send_json({
                        "id": j["id"],
                        "cmd": j["cmd"],
                        "state": session.cli.JOBS.state(j),
                        "log": session.cli.JOBS.tail(j, n_lines),
                    })
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 404)
            return self._send_json({"error": "not found"}, 404)

        def do_POST(self):
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            query = parse_qs(parsed.query)
            if not path.startswith("/api/"):
                return self._send_json({"error": "not found"}, 404)
            if not self._check_auth(query):
                return self._send_json({"error": "unauthorized"}, 401)
            try:
                if path == "/api/audio/transcribe":
                    return self._handle_transcribe(query)
                if path == "/api/audio/tts":
                    return self._handle_tts()
                body = self._read_json()
            except ValueError as e:
                return self._send_json({"error": f"bad request: {e}"}, 400)

            return self._dispatch_post(path, body)

        def _dispatch_post(self, path: str, body: dict):
            chat = session.chat
            c = session.cli

            if path == "/api/chat/send":
                text = str(body.get("text") or "")
                images = body.get("images") or []
                attachments = body.get("attachments") or []
                send_now = bool(body.get("send_now"))
                target_model = str(body.get("target_model") or "").strip() or None
                keep_current_model = bool(body.get("keep_current_model"))
                if not text.strip() and not images and not attachments:
                    return self._send_json({"error": "empty message"}, 400)
                return self._send_json(session.enqueue_or_run(
                    text, images=images, attachments=attachments, send_now=send_now,
                    target_model=target_model, keep_current_model=keep_current_model,
                ))

            if path == "/api/chat/stop":
                session.stop(clear_queue=bool(body.get("clear_queue")))
                return self._send_json({"ok": True})

            if path == "/api/chat/command":
                cmd = str(body.get("command") or "").strip()
                if not cmd.startswith("/"):
                    cmd = "/" + cmd
                is_busy_now = session.busy
                if session._is_busy_safe_slash(cmd) or (not is_busy_now and session._is_instant_slash(cmd)):
                    try:
                        session._run_slash_command(cmd)
                        return self._send_json({"ok": True})
                    except Exception as e:
                        return self._send_json({"error": str(e)}, 500)
                if is_busy_now:
                    return self._send_json({"error": "busy"}, 409)
                session.run_bg_action("command", lambda: session._run_slash_command(cmd))
                return self._send_json({"ok": True})

            if path == "/api/chat/retry":
                if session.busy:
                    return self._send_json({"error": "busy"}, 409)
                target_model = str(body.get("target_model") or "").strip() or None
                keep_current_model = bool(body.get("keep_current_model"))
                return self._send_json(session.retry_last(
                    target_model=target_model, keep_current_model=keep_current_model,
                ))

            if path == "/api/chat/undo":
                if session.busy:
                    return self._send_json({"error": "busy"}, 409)
                return self._send_json(session.undo_last())

            if path == "/api/chat/edit":
                if session.busy:
                    return self._send_json({"error": "busy"}, 409)
                raw_idx = body.get("index")
                if raw_idx is None:
                    return self._send_json(session.edit_last())
                try:
                    idx = int(raw_idx)
                except (TypeError, ValueError):
                    return self._send_json({"error": "invalid message index"}, 400)
                return self._send_json(session.edit_at(idx))

            if path == "/api/chat/new":
                force = bool(body.get("force"))
                background = bool(body.get("background", not force))
                if session.busy:
                    if force:
                        if not session.stop_and_wait(timeout=5.0):
                            return self._send_json({"error": "Still stopping the current turn; please wait a moment."}, 409)
                        return self._send_json(session.new_chat(background=False))
                    if not background:
                        return self._send_json({"error": "busy"}, 409)
                return self._send_json(session.new_chat(background=background))

            if path == "/api/chat/clear":
                session.bus.publish("clear_view", {})
                return self._send_json({"ok": True})

            if path == "/api/chat/compact":
                if session.busy:
                    return self._send_json({"error": "busy"}, 409)
                note = str(body.get("note") or "asked by the user")
                def _do_compact():
                    chat.compact(note)
                    session._chat_dirty = True
                session.run_bg_action("compacting", _do_compact)
                return self._send_json({"ok": True})

            if path == "/api/chat/forget":
                try:
                    r = chat.api.post("/conversation-cache/clear", {})
                    return self._send_json({"ok": True, **r})
                except Exception as e:
                    return self._send_json({"error": str(e)}, 502)

            if path == "/api/chat/export":
                md = chat.markdown()
                save_path = str(body.get("path") or "").strip()
                if save_path:
                    fp = Path(os.path.expanduser(save_path))
                    fp.write_text(md, encoding="utf-8")
                    return self._send_json({"ok": True, "path": str(fp.resolve()), "markdown": md})
                return self._send_json({"ok": True, "markdown": md, "filename": f"{chat.name or 'chat'}.md"})

            if path == "/api/gate/respond":
                gid = str(body.get("gate_id") or "")
                ok = session.hook.resolve_gate(gid, body)
                return self._send_json({"ok": ok}, 200 if ok else 404)

            if path == "/api/queue/drop":
                qid = str(body.get("id") or "")
                with session._lock:
                    session._msg_queue = [q for q in session._msg_queue if q["id"] != qid]
                session.bus.publish("queue_changed", {"queue": session.queue_snapshot()})
                return self._send_json({"ok": True, "queue": session.queue_snapshot()})

            if path == "/api/queue/clear":
                with session._lock:
                    session._msg_queue.clear()
                session.bus.publish("queue_changed", {"queue": []})
                return self._send_json({"ok": True})

            if path == "/api/queue/edit":
                qid = str(body.get("id") or "")
                item = None
                with session._lock:
                    for i, q in enumerate(session._msg_queue):
                        if q["id"] == qid:
                            item = session._msg_queue.pop(i)
                            break
                if item is None:
                    return self._send_json({"error": "not found"}, 404)
                session.bus.publish("queue_changed", {"queue": session.queue_snapshot()})
                return self._send_json({"ok": True, "item": item})

            if path == "/api/queue/send-now":
                qid = str(body.get("id") or "")
                item = None
                with session._lock:
                    for i, q in enumerate(session._msg_queue):
                        if q["id"] == qid:
                            item = session._msg_queue.pop(i)
                            break
                if item is None:
                    return self._send_json({"error": "not found"}, 404)
                return self._send_json(session.enqueue_or_run(
                    item["text"], images=item.get("images"), attachments=item.get("attachments"), send_now=True
                ))

            if path == "/api/sessions/open-sub":
                parent = str(body.get("parent") or "").strip()
                sub_id = str(body.get("sub_id") or "").strip()
                pw = str(body.get("password") or "")
                if not sub_id:
                    session._viewing_sub = None
                    session.emit_messages()
                    session.emit_state()
                    session.bus.publish("sessions_changed", {})
                    return self._send_json({"ok": True, "sub_view": None})
                if parent:
                    pf = chat.saved_one(parent)
                    if pf is not None:
                        try:
                            pd = json.loads(pf.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            pd = {}
                        lock = _chat_lock_record(pd)
                        if lock is not None and pf.stem != chat.name and session._unlocked_chats.get(pf.stem) != lock.get("hash"):
                            if not pw:
                                return self._send_json({"error": "password_required", "locked": True, "name": pf.stem}, 423)
                            if not _verify_chat_password(pw, lock):
                                return self._send_json({"error": "invalid_password", "locked": True, "name": pf.stem}, 403)
                            session._unlocked_chats[pf.stem] = str(lock["hash"])
                        parent = pf.stem
                if sub_id == "live":
                    info = None
                    for ctx in [session._active_ctx, *list(session._bg_ctxs.values())]:
                        cand = session._active_sub_info(ctx.chat)
                        if cand and (not parent or cand["parent"] == parent):
                            info = cand
                            break
                    if info is None:
                        return self._send_json({"error": "no active sub-session"}, 404)
                    session._viewing_sub = {
                        "parent": info["parent"],
                        "sub_id": "live",
                        "title": info["title"],
                        "model": info["model"],
                        "status": "running",
                        "live": True,
                    }
                else:
                    sf = session._sub_dir() / f"{sub_id}.json"
                    if not sf.is_file():
                        return self._send_json({"error": f"sub-session {sub_id!r} not found"}, 404)
                    try:
                        sd = json.loads(sf.read_text(encoding="utf-8"))
                    except (OSError, ValueError) as e:
                        return self._send_json({"error": str(e)}, 500)
                    if parent and sd.get("parent") != parent:
                        return self._send_json({"error": "sub-session does not belong to this parent chat"}, 404)
                    session._viewing_sub = {
                        "parent": str(sd.get("parent") or parent),
                        "sub_id": sf.stem,
                        "title": str(sd.get("title") or sf.stem),
                        "model": str(sd.get("model") or ""),
                        "status": str(sd.get("status") or "completed"),
                        "live": False,
                    }
                session.emit_messages()
                session.emit_state()
                session.bus.publish("sessions_changed", {})
                return self._send_json({"ok": True, "sub_view": dict(session._viewing_sub)})

            if path == "/api/sessions/resume-sub":
                if session.busy:
                    return self._send_json({"error": "busy"}, 409)
                parent = str(body.get("parent") or "").strip()
                sub_id = str(body.get("sub_id") or "").strip()
                note = str(body.get("note") or "").strip()
                pw = str(body.get("password") or "")
                if not sub_id:
                    return self._send_json({"error": "missing sub_id"}, 400)
                if parent:
                    pf = chat.saved_one(parent)
                    if pf is not None:
                        try:
                            pd = json.loads(pf.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            pd = {}
                        lock = _chat_lock_record(pd)
                        if lock is not None and pf.stem != chat.name and session._unlocked_chats.get(pf.stem) != lock.get("hash"):
                            if not pw:
                                return self._send_json({"error": "password_required", "locked": True, "name": pf.stem}, 423)
                            if not _verify_chat_password(pw, lock):
                                return self._send_json({"error": "invalid_password", "locked": True, "name": pf.stem}, 403)
                            session._unlocked_chats[pf.stem] = str(lock["hash"])
                        parent = pf.stem
                sf = session._sub_dir() / f"{sub_id}.json"
                if not sf.is_file():
                    return self._send_json({"error": f"sub-session {sub_id!r} not found"}, 404)
                try:
                    sd = json.loads(sf.read_text(encoding="utf-8"))
                except (OSError, ValueError) as e:
                    return self._send_json({"error": str(e)}, 500)
                if parent and sd.get("parent") != parent:
                    return self._send_json({"error": "sub-session does not belong to this parent chat"}, 404)
                parent = str(sd.get("parent") or parent)
                if parent and chat.name != parent:
                    pf = chat.saved_one(parent)
                    if pf is not None:
                        session.load_session(pf, background=False)
                if not chat.agent:
                    return self._send_json({"error": "Enable Agent mode to resume an executor sub-session."}, 400)
                if getattr(chat, "orch", None) is None:
                    chat.orch = c.ORCH.Orchestrator()
                session._viewing_sub = {
                    "parent": parent,
                    "sub_id": "live",
                    "title": str(sd.get("title") or sf.stem),
                    "model": str(sd.get("model") or ""),
                    "status": "running",
                    "live": True,
                }
                origin_ctx = session._active_ctx

                def _do_resume():
                    resumed_ok = False
                    try:
                        origin_ctx.chat.orch.resume_sub_session(origin_ctx.chat, sf, prompt=note)
                        resumed_ok = True
                        if origin_ctx.chat.messages:
                            try:
                                origin_ctx.chat.save()
                                origin_ctx.chat_dirty = False
                            except OSError:
                                pass
                    except Exception as e:
                        if session._viewing_sub and session._viewing_sub.get("sub_id") == "live":
                            session._viewing_sub = {
                                "parent": parent,
                                "sub_id": sf.stem,
                                "title": str(sd.get("title") or sf.stem),
                                "model": str(sd.get("model") or ""),
                                "status": str(sd.get("status") or "error"),
                                "live": False,
                            }
                        origin_ctx.hook.on_say(f"error resuming sub-session: {e}")
                    finally:
                        session._generating = False
                        session.bus.publish("turn_done", {
                            "ok": resumed_ok,
                            "stopped": bool(session._stop_requested),
                            "is_command": False,
                        })
                        session.emit_messages()
                        session.emit_state()
                        session.bus.publish("sessions_changed", {})

                with session._lock:
                    session._generating = True
                    session._stop_requested = False
                session.emit_messages()
                session.emit_state()
                session.run_bg_action("executing", _do_resume)
                return self._send_json({"ok": True, "status": "resumed", "sub_id": sf.stem})

            if path == "/api/sessions/switch-ctx":
                ctx_id = str(body.get("ctx_id") or "").strip()
                pw = str(body.get("password") or "")
                target_ctx = session._get_ctx(ctx_id)
                if target_ctx is not None:
                    lock = _chat_lock_record({"password_lock": getattr(target_ctx.chat, "password_lock", None)})
                    tname = target_ctx.chat.name or ""
                    if lock is not None and tname and session._unlocked_chats.get(tname) != lock.get("hash") and target_ctx is not session._active_ctx:
                        if not pw:
                            return self._send_json({"error": "password_required", "locked": True, "name": tname}, 423)
                        if not _verify_chat_password(pw, lock):
                            return self._send_json({"error": "invalid_password", "locked": True, "name": tname}, 403)
                        session._unlocked_chats[tname] = str(lock["hash"])
                res = session.switch_ctx(ctx_id)
                return self._send_json(res, 200 if res.get("ok") else 404)

            if path == "/api/sessions/load":
                force = bool(body.get("force"))
                background = bool(body.get("background", not force))
                name = str(body.get("name") or "")
                pw = str(body.get("password") or "")
                if session.busy and force:
                    if not session.stop_and_wait(timeout=5.0):
                        return self._send_json({"error": "Still stopping the current turn; please wait a moment."}, 409)
                    background = False
                elif session.busy and not background:
                    return self._send_json({"error": "busy"}, 409)
                with session._ctxs_lock:
                    live_bg = next((c for c in session._bg_ctxs.values() if c.chat.name == name or c.ctx_id == name), None)
                if live_bg is not None:
                    lock = _chat_lock_record({"password_lock": getattr(live_bg.chat, "password_lock", None)})
                    tname = live_bg.chat.name or name
                    if lock is not None and session._unlocked_chats.get(tname) != lock.get("hash"):
                        if not pw:
                            return self._send_json({"error": "password_required", "locked": True, "name": tname}, 423)
                        if not _verify_chat_password(pw, lock):
                            return self._send_json({"error": "invalid_password", "locked": True, "name": tname}, 403)
                        session._unlocked_chats[tname] = str(lock["hash"])
                    session._park_active_ctx()
                    session._activate_ctx(live_bg)
                    return self._send_json({"ok": True, "ctx_id": live_bg.ctx_id, "name": live_bg.chat.name or ""})
                f = chat.saved_one(name)
                if f is None:
                    return self._send_json({"error": f"session {name!r} not found"}, 404)
                try:
                    d_disk = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    d_disk = {}
                lock = _chat_lock_record(d_disk)
                if lock is not None and f.stem != chat.name and session._unlocked_chats.get(f.stem) != lock.get("hash"):
                    if not pw:
                        return self._send_json({"error": "password_required", "locked": True, "name": f.stem}, 423)
                    if not _verify_chat_password(pw, lock):
                        return self._send_json({"error": "invalid_password", "locked": True, "name": f.stem}, 403)
                    session._unlocked_chats[f.stem] = str(lock["hash"])
                res = session.load_session(f, background=background)
                return self._send_json(res, 200 if res.get("ok") else 400)

            if path == "/api/sessions/lock":
                name = str(body.get("name") or "").strip()
                action = str(body.get("action") or "set").strip().lower()
                pw = str(body.get("password") or "")
                cur_pw = str(body.get("current_password") or "")
                lock_now = bool(body.get("lock_now", False))
                if not name and chat.name:
                    name = chat.name
                elif not name and chat.messages:
                    name = chat.save()
                if not name:
                    return self._send_json({"error": "No saved chat selected."}, 400)
                f = chat.saved_one(name)
                if f is None:
                    return self._send_json({"error": f"session {name!r} not found"}, 404)
                try:
                    d_disk = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError) as e:
                    return self._send_json({"error": str(e)}, 500)
                existing = _chat_lock_record(d_disk)
                is_active = f.stem == chat.name
                if action == "lock":
                    if existing is None:
                        return self._send_json({"error": "This chat has no password set."}, 400)
                    session._unlocked_chats.pop(f.stem, None)
                    if is_active:
                        session.new_chat(background=False)
                    session.bus.publish("sessions_changed", {})
                    return self._send_json({"ok": True, "name": f.stem, "locked": True, "closed": is_active})
                if action == "remove":
                    if existing is None:
                        return self._send_json({"ok": True, "name": f.stem, "locked": False})
                    if not _verify_chat_password(cur_pw, existing):
                        return self._send_json({"error": "invalid_password", "locked": True, "name": f.stem}, 403)
                    d_disk.pop("password_lock", None)
                    f.write_text(json.dumps(d_disk, ensure_ascii=False, indent=1), encoding="utf-8")
                    session._unlocked_chats.pop(f.stem, None)
                    if is_active:
                        chat.password_lock = None
                    with session._ctxs_lock:
                        for bg in session._bg_ctxs.values():
                            if bg.chat.name == f.stem:
                                bg.chat.password_lock = None
                    session.emit_state()
                    session.bus.publish("sessions_changed", {})
                    return self._send_json({"ok": True, "name": f.stem, "locked": False})
                if action == "set":
                    if not pw:
                        return self._send_json({"error": "Password cannot be empty."}, 400)
                    if existing is not None and not _verify_chat_password(cur_pw, existing):
                        return self._send_json({"error": "invalid_password", "locked": True, "name": f.stem}, 403)
                    new_lock = _hash_chat_password(pw)
                    d_disk["password_lock"] = new_lock
                    f.write_text(json.dumps(d_disk, ensure_ascii=False, indent=1), encoding="utf-8")
                    if is_active:
                        chat.password_lock = new_lock
                    with session._ctxs_lock:
                        for bg in session._bg_ctxs.values():
                            if bg.chat.name == f.stem:
                                bg.chat.password_lock = new_lock
                    if lock_now:
                        session._unlocked_chats.pop(f.stem, None)
                        if is_active:
                            session.new_chat(background=False)
                    elif is_active:
                        session._unlocked_chats[f.stem] = str(new_lock["hash"])
                    else:
                        session._unlocked_chats.pop(f.stem, None)
                    session.emit_state()
                    session.bus.publish("sessions_changed", {})
                    return self._send_json({"ok": True, "name": f.stem, "locked": True, "closed": bool(lock_now and is_active)})
                return self._send_json({"error": f"Unknown lock action: {action}"}, 400)

            if path == "/api/sessions/rename":
                name = str(body.get("name") or "").strip()
                pw = str(body.get("password") or "")
                if not name:
                    return self._send_json({"error": "empty name"}, 400)
                old = chat.name
                old_lock = _chat_lock_record({"password_lock": getattr(chat, "password_lock", None)})
                if old and old_lock is not None and session._unlocked_chats.get(old) != old_lock.get("hash"):
                    if not pw:
                        return self._send_json({"error": "password_required", "locked": True, "name": old}, 423)
                    if not _verify_chat_password(pw, old_lock):
                        return self._send_json({"error": "invalid_password", "locked": True, "name": old}, 403)
                chat.name = None
                new = chat.save(name)
                session._chat_dirty = False
                if old and old != new:
                    old_f = c.CHATS / f"{old}.json"
                    if old_f.exists():
                        old_f.unlink()
                    for k in c.compacted_of(old):
                        k.rename(k.with_name(new + k.name[len(old):]))
                    for sf in session._sub_files_of(old):
                        try:
                            sd = json.loads(sf.read_text(encoding="utf-8"))
                            sd["parent"] = new
                            sf.write_text(json.dumps(sd, ensure_ascii=False, indent=1), encoding="utf-8")
                            if sf.stem.startswith(old + "-"):
                                sf.rename(sf.with_name(new + sf.name[len(old):]))
                        except (OSError, ValueError):
                            pass
                    if old in session._unlocked_chats:
                        session._unlocked_chats[new] = session._unlocked_chats.pop(old)
                session.emit_state()
                return self._send_json({"ok": True, "name": new})

            if path == "/api/sessions/delete":
                name = str(body.get("name") or "").strip()
                pw = str(body.get("password") or "")
                f = chat.saved_one(name)
                if f is None:
                    return self._send_json({"error": f"session {name!r} not found"}, 404)
                try:
                    d_disk = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    d_disk = {}
                lock = _chat_lock_record(d_disk)
                if lock is not None and f.stem != chat.name and session._unlocked_chats.get(f.stem) != lock.get("hash"):
                    if not pw:
                        return self._send_json({"error": "password_required", "locked": True, "name": f.stem}, 423)
                    if not _verify_chat_password(pw, lock):
                        return self._send_json({"error": "invalid_password", "locked": True, "name": f.stem}, 403)
                kept = c.compacted_of(f.stem)
                sub_kept = session._sub_files_of(f.stem)
                all_trash = [str(f), *map(str, kept), *map(str, sub_kept)]
                if shutil.which("gio"):
                    subprocess.run(["gio", "trash", *all_trash], check=False)
                else:
                    f.unlink(missing_ok=True)
                    for k in [*kept, *sub_kept]:
                        k.unlink(missing_ok=True)
                if session._viewing_sub and session._viewing_sub.get("parent") == f.stem:
                    session._viewing_sub = None
                session._unlocked_chats.pop(f.stem, None)
                if f.stem == chat.name:
                    chat.messages, chat.ctx_used, chat.name = [], 0, None
                    chat.password_lock = None
                    chat.usage = c.usage_new()
                session.emit_messages()
                session.emit_state()
                return self._send_json({"ok": True, "deleted": f.stem})

            if path == "/api/models/pick":
                if session.busy:
                    return self._send_json({"error": "busy"}, 409)
                model = str(body.get("model") or "")
                origin_ctx = session._active_ctx
                def _do_pick():
                    origin_ctx.chat.pick(model)
                    origin_ctx.chat_saved_model = ""
                    origin_ctx.chat_saved_level = None
                    # Sync the loaded model onto whichever chat the user switched to while loading.
                    active_ctx = session._active_ctx
                    if active_ctx is not origin_ctx:
                        active_ctx.chat.models = list(origin_ctx.chat.models or [])
                        active_ctx.chat.model = (
                            dict(origin_ctx.chat.model)
                            if isinstance(origin_ctx.chat.model, dict)
                            else origin_ctx.chat.model
                        )
                        active_ctx.chat.routed = bool(origin_ctx.chat.routed)
                session.run_bg_action(f"loading {model}", _do_pick)
                return self._send_json({"ok": True})

            if path == "/api/models/think":
                lvl = body.get("level")
                if lvl in (None, "", "default"):
                    chat.level = None
                else:
                    if not chat.set_level(str(lvl)):
                        return self._send_json({"error": f"unsupported level {lvl!r}"}, 400)
                session.emit_state()
                return self._send_json({"ok": True, "level": chat.level, "level_text": chat.level_text()})

            if path == "/api/files/read":
                rel = str(body.get("path") or "").strip()
                st_code, payload = read_workspace_file_attachment(session.chat, rel)
                return self._send_json(payload, st_code)

            if path == "/api/models/free":
                if session.busy:
                    return self._send_json({"error": "busy"}, 409)
                if not chat.routed:
                    return self._send_json({"error": "free GPU requires the router"}, 400)
                if not chat.model:
                    return self._send_json({"error": "no model loaded"}, 400)
                cmd = str(body.get("command") or "").strip()
                session.run_bg_action("free GPU", lambda: session.free_gpu(cmd))
                return self._send_json({"ok": True})

            if path == "/api/settings":
                return self._handle_settings(body)

            if path == "/api/orch":
                return self._handle_orch(body)

            if path == "/api/revert":
                if session.busy:
                    return self._send_json({"error": "busy"}, 409)
                return self._send_json(session.revert_last())

            if path == "/api/history/recall":
                if body.get("drop"):
                    session._recalled_turns = []
                    chat.pending = ""
                    session.emit_state()
                    return self._send_json({"ok": True, "recalled_turns": []})
                turns_map = body.get("turns") or {}
                msgs = chat.full_history()
                turns = [(i, t) for i, t in c.history_turns(msgs) if i]
                picks = {}
                for k, mode in turns_map.items():
                    if str(k).isdigit():
                        picks[int(k)] = "full" if mode == "full" else "text"
                if not picks:
                    return self._send_json({"error": "no turns selected"}, 400)
                chat.recall_add(turns, picks)
                session._recalled_turns = sorted(set(session._recalled_turns) | set(picks))
                session.emit_state()
                return self._send_json({"ok": True, "recalled_turns": session._recalled_turns})

            if path == "/api/todo/clear":
                c.TODO.clear()
                c._notify_tasks_changed()
                return self._send_json({"ok": True})

            m_jstop = re.fullmatch(r"/api/jobs/(\d+)/stop", path)
            if m_jstop:
                try:
                    j = c.JOBS.stop(m_jstop.group(1))
                    return self._send_json({"ok": True, "state": c.JOBS.state(j)})
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 404)

            if path == "/api/schedule/add":
                spec = str(body.get("spec") or "").strip()
                if not spec:
                    return self._send_json({"error": "empty schedule"}, 400)
                try:
                    t = c.SCHEDULE.add(spec)
                    return self._send_json({"ok": True, "id": t["id"], "tasks": session.tasks_snapshot()})
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)

            if path == "/api/schedule/stop":
                target = str(body.get("target") or "all").strip()
                gone = c.SCHEDULE.stop(target)
                return self._send_json({"ok": True, "stopped": len(gone), "tasks": session.tasks_snapshot()})

            if path == "/api/docs/index":
                folder = str(body.get("path") or "").strip()
                if not folder:
                    return self._send_json({"error": "missing path"}, 400)
                d = Path(os.path.expanduser(folder)).resolve()
                if not d.is_dir():
                    return self._send_json({"error": f"no folder {d}"}, 400)
                if session._indexing:
                    return self._send_json({"error": "already indexing"}, 409)
                session._indexing = True
                session.emit_state()
                def _idx_work():
                    try:
                        idx = c.AX.doc_index()
                        if idx.embedder is not None and idx.missing_vectors(d):
                            idx.forget_unvectored(d)
                        t0 = time.time()
                        r = idx.add(d, progress=lambda n: session.bus.publish("say", {"text": f"Indexing {d.name}: {n} files..."}))
                        session.hook.on_say(f"Indexed {d}: {r['files']} files ({r['read']} read, {r['unchanged']} unchanged) in {time.time() - t0:.1f} s.")
                        session.bus.publish("docs_changed", {})
                    except Exception as e:
                        session.hook.on_say(f"index error: {e}")
                    finally:
                        session._indexing = False
                        session.emit_state()
                threading.Thread(target=_idx_work, daemon=True).start()
                return self._send_json({"ok": True})

            if path == "/api/docs/drop":
                folder = str(body.get("path") or "").strip()
                idx = c.AX.doc_index()
                n = idx.drop(Path(os.path.expanduser(folder)))
                return self._send_json({"ok": True, "dropped": n})

            if path == "/api/ui-prefs":
                return self._send_json(save_ui_prefs(body))

            if path == "/api/server/test":
                try:
                    res = session.test_server_connection(
                        str(body.get("url") or ""),
                        body.get("port"),
                        api_key=body.get("api_key"),
                        use_saved_key=bool(body.get("use_saved_key", True)),
                    )
                    return self._send_json(res)
                except ValueError as e:
                    return self._send_json({"ok": False, "error": str(e)}, 400)

            if path == "/api/server":
                if session.busy:
                    return self._send_json({"error": "busy"}, 409)
                try:
                    pref_patch: dict[str, Any] = {}
                    if "auto_start_router" in body:
                        pref_patch["auto_start_router"] = bool(body["auto_start_router"])
                    if body.get("server_mode") in ("bundled", "repo", "remote"):
                        pref_patch["server_mode"] = str(body["server_mode"])
                    if "models_dir" in body:
                        mv = str(body.get("models_dir") or "").strip()
                        pref_patch["models_dir"] = mv or None
                        if mv:
                            os.environ["ALMOND_MODELS_DIR"] = str(Path(os.path.expanduser(mv)).resolve())
                        else:
                            os.environ.pop("ALMOND_MODELS_DIR", None)
                    if pref_patch:
                        save_ui_prefs(pref_patch)
                    if "data_dir" in body:
                        session.apply_data_dir(body.get("data_dir"))
                    res = session.apply_server_config(
                        raw_url=body.get("url"),
                        raw_port=body.get("port"),
                        api_key=body.get("api_key"),
                        clear_api_key=bool(body.get("clear_api_key")),
                        save=bool(body.get("save", True)),
                        reset=bool(body.get("reset")),
                    )
                    return self._send_json(res)
                except (ValueError, OSError) as e:
                    return self._send_json({"error": str(e)}, 400)

            if path == "/api/models-mgr/inspect":
                try:
                    res = session.models_mgr.inspect_repo(
                        str(body.get("repo") or ""),
                        rev=str(body.get("rev") or "main"),
                        subdir=body.get("subdir"),
                    )
                    return self._send_json(res)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                except Exception as e:
                    return self._send_json({"error": str(e)}, 502)

            if path == "/api/models-mgr/download":
                try:
                    job = session.models_mgr.start_download(
                        raw_repo=str(body.get("repo") or ""),
                        rev=str(body.get("rev") or "main"),
                        quants=list(body.get("quants") or []),
                        extras=list(body.get("extras") or []),
                        subdir=body.get("subdir"),
                        conns=int(body.get("conns") or 4),
                    )
                    return self._send_json({"ok": True, "job": job})
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)
                except Exception as e:
                    return self._send_json({"error": str(e)}, 502)

            if path in ("/api/models-mgr/pause", "/api/models-mgr/resume", "/api/models-mgr/cancel", "/api/runtime/cancel"):
                jid = str(body.get("job_id") or "").strip()
                if path.endswith("/pause"):
                    ok = session.downloads.pause(jid)
                elif path.endswith("/resume"):
                    ok = session.downloads.resume(jid)
                else:
                    ok = session.downloads.cancel(jid)
                return self._send_json({"ok": ok, "job": session.downloads.get_job(jid)})

            if path == "/api/models-mgr/prepare":
                try:
                    res = session.models_mgr.prepare_model(str(body.get("path") or ""))
                    return self._send_json(res)
                except (ValueError, RuntimeError) as e:
                    return self._send_json({"error": str(e)}, 400)

            if path == "/api/models-mgr/delete":
                try:
                    res = session.models_mgr.delete_model(str(body.get("name") or ""))
                    return self._send_json(res)
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)

            if path == "/api/models-mgr/hf-token":
                tok = "" if body.get("clear") else str(body.get("token") or "")
                save_hf_token(tok)
                return self._send_json({"ok": True, "has_hf_token": bool(tok.strip())})

            if path == "/api/models-mgr/models-dir":
                if body.get("reset"):
                    save_ui_prefs({"models_dir": None})
                    os.environ.pop("ALMOND_MODELS_DIR", None)
                else:
                    raw = str(body.get("path") or "").strip()
                    if not raw:
                        save_ui_prefs({"models_dir": None})
                        os.environ.pop("ALMOND_MODELS_DIR", None)
                    else:
                        d = Path(os.path.expanduser(raw)).resolve()
                        if not d.is_dir():
                            return self._send_json({"error": f"Models folder not found: {d}"}, 400)
                        save_ui_prefs({"models_dir": str(d)})
                        os.environ["ALMOND_MODELS_DIR"] = str(d)
                session.emit_state()
                st_out = session.models_mgr.local_status()
                prefs = load_ui_prefs()
                st_out["is_custom_models_dir"] = bool(str(prefs.get("models_dir") or os.environ.get("ALMOND_MODELS_DIR") or "").strip())
                st_out["default_models_dir"] = str((Path(session.cli.ROOT) / "models").resolve())
                st_out["ok"] = True
                return self._send_json(st_out)

            if path == "/api/runtime/install":
                try:
                    raw_extras = body.get("extras")
                    extras = [str(x) for x in raw_extras] if isinstance(raw_extras, list) else None
                    job = session.runtime_mgr.start_install(
                        release_id=str(body.get("id") or ""),
                        version=str(body.get("version") or ""),
                        include_vision=bool(body.get("include_vision")),
                        extras=extras,
                    )
                    return self._send_json({"ok": True, "job": job})
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)

            if path == "/api/runtime/activate":
                try:
                    st = session.runtime_mgr.activate(str(body.get("id") or ""), str(body.get("version") or ""))
                    session.maybe_start_router()
                    return self._send_json({"ok": True, "status": st})
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)

            if path == "/api/runtime/rollback":
                try:
                    st = session.runtime_mgr.rollback()
                    session.maybe_start_router()
                    return self._send_json({"ok": True, "status": st})
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)

            if path == "/api/runtime/remove":
                try:
                    st = session.runtime_mgr.remove(str(body.get("id") or ""), str(body.get("version") or ""))
                    return self._send_json({"ok": True, "status": st})
                except ValueError as e:
                    return self._send_json({"error": str(e)}, 400)

            if path == "/api/docs/forget":
                fp = str(body.get("path") or "").strip()
                idx = c.AX.doc_index()
                ok = idx.forget(fp)
                return self._send_json({"ok": bool(ok)})

            if path == "/api/artifact/open-external":
                raw_p = str(body.get("path") or "").strip()
                target = _resolve_allowed_artifact(session.chat, raw_p)
                if target is None:
                    return self._send_json({"error": "forbidden or not found"}, 403)
                try:
                    subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return self._send_json({"ok": True})
                except OSError as e:
                    return self._send_json({"error": str(e)}, 500)

            if path == "/api/artifact/delete":
                raw_p = str(body.get("path") or "").strip()
                target = _resolve_allowed_artifact(session.chat, raw_p, allow_user_refs=False)
                if target is None:
                    return self._send_json({"error": "forbidden or not found"}, 403)
                trashed = False
                try:
                    if shutil.which("gio"):
                        r = subprocess.run(
                            ["gio", "trash", str(target)],
                            capture_output=True, text=True, timeout=5, check=False,
                        )
                        if r.returncode == 0 and not target.exists():
                            trashed = True
                    if not trashed and target.exists():
                        target.unlink()
                    return self._send_json({"ok": True, "path": str(target), "trashed": trashed})
                except (OSError, subprocess.SubprocessError) as e:
                    return self._send_json({"error": str(e)}, 500)

            if path == "/api/term/start":
                raw_cwd = str(body.get("cwd") or "").strip()
                cwd = Path(os.path.expanduser(raw_cwd)).resolve() if raw_cwd else _workspace_root(session.chat)
                cols = int(body.get("cols") or 100)
                rows = int(body.get("rows") or 24)
                restart = bool(body.get("restart"))
                return self._send_json(session.terminal.start(cwd, cols=cols, rows=rows, restart=restart))
            if path == "/api/term/input":
                tid = str(body.get("id") or "")
                data = str(body.get("data") or "")
                return self._send_json(session.terminal.write(tid, data))
            if path == "/api/term/resize":
                tid = str(body.get("id") or "")
                cols = int(body.get("cols") or 100)
                rows = int(body.get("rows") or 24)
                return self._send_json(session.terminal.resize(tid, cols=cols, rows=rows))
            if path == "/api/term/stop":
                tid = str(body.get("id") or "") or None
                return self._send_json(session.terminal.stop(tid))
            if path == "/api/attachments/read":
                name = str(body.get("name") or "file").strip()
                b64 = str(body.get("data_b64") or "")
                file_path = str(body.get("path") or "").strip()
                if file_path:
                    p = Path(os.path.expanduser(file_path)).resolve()
                    if not p.is_file():
                        return self._send_json({"error": f"file not found: {p}"}, 404)
                    if p.suffix.lower() in c.AX.DOC_EXT:
                        text = c.AX.read_document(p, None, max_chars=200_000)
                    else:
                        text = p.read_text(encoding="utf-8", errors="replace")[:200_000]
                    return self._send_json({"ok": True, "name": p.name, "text": text, "chars": len(text)})
                if b64:
                    raw = base64.b64decode(b64)
                    suf = Path(name).suffix.lower()
                    if suf in c.AX.DOC_EXT:
                        with tempfile.NamedTemporaryFile(suffix=suf, delete=False) as tf:
                            tf.write(raw)
                            tmp_p = Path(tf.name)
                        try:
                            text = c.AX.read_document(tmp_p, None, max_chars=200_000)
                        finally:
                            tmp_p.unlink(missing_ok=True)
                    else:
                        text = raw.decode("utf-8", errors="replace")[:200_000]
                    return self._send_json({"ok": True, "name": name, "text": text, "chars": len(text)})
                return self._send_json({"error": "missing path or data_b64"}, 400)

            if path == "/api/fs/pick-dir":
                start = str(body.get("start") or (chat.agent.root if chat.agent else Path.cwd()))
                title = str(body.get("title") or "Select Folder")
                chosen = _pick_native_dialog("dir", start=start, title=title)
                return self._send_json({"ok": True, "path": chosen})

            if path == "/api/fs/open-dir":
                target = _workspace_root(session.chat)
                if not target.is_dir():
                    return self._send_json({"error": f"directory not found: {target}"}, 404)
                try:
                    if sys.platform == "win32":
                        os.startfile(str(target))
                    elif sys.platform == "darwin":
                        subprocess.Popen(["open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    else:
                        subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return self._send_json({"ok": True, "path": str(target)})
                except OSError as e:
                    return self._send_json({"error": str(e)}, 500)

            if path == "/api/url/open":
                raw_url = str(body.get("url") or "").strip()
                parsed = urlparse(raw_url)
                if parsed.scheme not in ("http", "https") or not parsed.netloc:
                    return self._send_json({"error": "invalid url"}, 400)
                try:
                    if sys.platform == "darwin":
                        subprocess.Popen(["open", raw_url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    elif sys.platform == "win32":
                        os.startfile(raw_url)
                    else:
                        subprocess.Popen(["xdg-open", raw_url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return self._send_json({"ok": True, "url": raw_url})
                except OSError as e:
                    return self._send_json({"error": str(e)}, 500)

            if path == "/api/fs/pick-file":
                start = str(body.get("start") or (chat.agent.root if chat.agent else Path.cwd()))
                title = str(body.get("title") or "Select File")
                chosen = _pick_native_dialog("file", start=start, title=title)
                return self._send_json({"ok": True, "path": chosen})

            return self._send_json({"error": "not found"}, 404)

        def _handle_settings(self, body: dict):
            chat = session.chat
            c = session.cli
            if "agent" in body:
                want = bool(body["agent"])
                chat.agent = chat.new_agent() if want else None
                if not want:
                    session.disable_agent_dependents()
                elif "show_thinking" not in body and "show_thinking" not in load_ui_prefs() and not getattr(getattr(chat, "a", None), "hide_thinking", False):
                    chat.show = False
            if "web" in body:
                chat.web = bool(body["web"])
                if chat.agent:
                    chat.agent.web = chat.web
            if "auto_approve" in body:
                chat.yes = bool(body["auto_approve"])
                if chat.yes and not chat.agent:
                    chat.agent = chat.new_agent()
                if chat.agent:
                    chat.agent.yes = chat.yes
            if "allow_tmp" in body:
                chat.allow_tmp = bool(body["allow_tmp"])
                save_ui_prefs({"allow_tmp": chat.allow_tmp})
                if chat.agent:
                    chat.agent.allow_tmp = chat.allow_tmp
            if "long_task" in body:
                chat.long = bool(body["long_task"])
            if "verbose" in body:
                c.VERBOSE[0] = bool(body["verbose"])
            if "show_thinking" in body:
                chat.show = bool(body["show_thinking"])
                save_ui_prefs({"show_thinking": chat.show})
            if "think_lines" in body:
                v = body["think_lines"]
                try:
                    n = 0 if v in (None, "") else max(0, min(100, int(round(float(v)))))
                    chat.think_lines = n
                    save_ui_prefs({"think_lines": n})
                except (TypeError, ValueError):
                    pass
            if "plan" in body:
                if body["plan"] and not chat.agent:
                    chat.agent = chat.new_agent()
                chat.set_plan(bool(body["plan"]))
            if "gui_use" in body:
                want = bool(body["gui_use"])
                changed = want != chat.gui
                chat.gui = want
                if want and not chat.agent:
                    chat.agent = chat.new_agent()
                elif chat.agent:
                    chat.agent.gui = want
                if not want:
                    c.GUI.close()
                    c.GUI_AGENT.close()
                elif changed:
                    c.GUI_AGENT.prewarm_async()
            if "voice" in body:
                session._voice_enabled = bool(body["voice"])
            if "goal" in body:
                g = str(body["goal"] or "").strip()
                chat.goal = g or None
            if "extra_tools" in body:
                vals = body["extra_tools"]
                if isinstance(vals, str):
                    chat.extra = c.tools_arg(vals)
                else:
                    chat.extra = {str(x) for x in vals if str(x) in c.AX.EXTRA_NAMES}
                chat.tools_chosen = True
                if chat.agent:
                    chat.agent.extra = set(chat.extra)
            if "system" in body:
                s = str(body["system"] or "")
                chat.system = s if s.strip() else None
            if "sampling" in body and isinstance(body["sampling"], dict):
                allowed = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                           "presence_penalty", "seed", "max_tokens")
                for k, v in body["sampling"].items():
                    if k not in allowed:
                        continue
                    if v is None or v == "":
                        chat.sampling.pop(k, None)
                    elif k in ("top_k", "seed", "max_tokens"):
                        chat.sampling[k] = int(v)
                    else:
                        chat.sampling[k] = float(v)
            if "reset_sampling" in body and body["reset_sampling"]:
                chat.sampling.clear()
            if "cwd" in body and body["cwd"]:
                d = Path(os.path.expanduser(str(body["cwd"]))).resolve()
                if not d.is_dir():
                    return self._send_json({"error": f"no directory {d}"}, 400)
                os.chdir(d)
                if chat.agent:
                    chat.agent.root = d
            if "allow_dir" in body and body["allow_dir"]:
                d = Path(os.path.expanduser(str(body["allow_dir"]))).resolve()
                chat.allowed_dirs.add(d)
                if chat.agent:
                    chat.agent.allowed_dirs.add(d)
            if body.get("clear_allowed_dirs"):
                chat.allowed_dirs.clear()
                chat.allow_tmp = False
                if chat.agent:
                    chat.agent.allowed_dirs.clear()
                    chat.agent.allow_tmp = False
            if "mcp_config" in body and body["mcp_config"]:
                try:
                    msg = c.mcp_start(str(body["mcp_config"]))
                    session.hook.on_say(msg)
                except Exception as e:
                    return self._send_json({"error": str(e)}, 400)
            session.emit_state()
            return self._send_json({"ok": True, "state": session.state_snapshot()})

        def _handle_orch(self, body: dict):
            chat = session.chat
            orch = chat.orch
            cfg = orch.cfg
            if "planner" in body:
                cfg.planner = str(body["planner"] or "")
            if "executor" in body:
                cfg.executor = str(body["executor"] or "")
            if "planner_think" in body:
                v = body["planner_think"]
                cfg.planner_think = None if v in (None, "", "default", "none") else str(v)
            if "executor_think" in body:
                v = body["executor_think"]
                cfg.executor_think = None if v in (None, "", "default", "none") else str(v)
            if "auto" in body:
                cfg.auto = bool(body["auto"])
            if "review" in body and body["review"] in session.cli.ORCH.REVIEW_MODES:
                cfg.review = str(body["review"])
            if "max_rounds" in body:
                try:
                    cfg.max_rounds = max(1, min(10, int(body["max_rounds"])))
                except (TypeError, ValueError):
                    pass
            if "enabled" in body:
                want = bool(body["enabled"])
                if want and not (cfg.planner and cfg.executor):
                    return self._send_json({"error": "Select both Planner and Executor models first."}, 400)
                cfg.enabled = want
                if want and not chat.agent:
                    chat.agent = chat.new_agent()
                if not want:
                    orch.phase = ""
            saved_path = None
            if body.get("save"):
                saved_path = str(session.cli.ORCH.save_config(cfg))
                session.hook.on_say(f"Saved orchestrator defaults to {saved_path}")
            session.emit_state()
            return self._send_json({"ok": True, "saved": saved_path, "state": session.state_snapshot()})

        def _handle_transcribe(self, query: dict):
            raw = self._read_body()
            if not raw:
                return self._send_json({"error": "empty audio"}, 400)
            lang = (query.get("lang") or [""])[0] or None
            ext = (query.get("ext") or [".webm"])[0]
            if not ext.startswith("."):
                ext = "." + ext
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                tf.write(raw)
                tmp_p = Path(tf.name)
            try:
                text = session.cli.transcribe(session.chat.api, tmp_p, lang)
                return self._send_json({"ok": True, "text": text})
            except Exception as e:
                return self._send_json({"error": str(e)}, 500)
            finally:
                tmp_p.unlink(missing_ok=True)

        def _handle_tts(self):
            body = self._read_json()
            text = str(body.get("text") or "").strip()
            if not text:
                return self._send_json({"error": "empty text"}, 400)
            try:
                wav = session.cli.speak(session.chat.api, text, "wav")
                return self._send_bytes(wav, "audio/wav")
            except Exception as e:
                return self._send_json({"error": str(e)}, 500)

        def _handle_sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            q = session.bus.subscribe()
            try:
                self.wfile.write(_fmt_sse(None, "state", session.state_snapshot()))
                self.wfile.write(_fmt_sse(None, "messages", {"messages": session.messages_snapshot()}))
                if session._load_progress is not None:
                    self.wfile.write(_fmt_sse(None, "load_progress", session._load_progress))
                self.wfile.flush()
                while not session._shutdown.is_set():
                    try:
                        seq, event, data = q.get(timeout=15.0)
                        self.wfile.write(_fmt_sse(seq, event, data))
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                session.bus.unsubscribe(q)

        def _serve_static(self, path: str):
            if path in ("/favicon.svg", "/favicon.ico"):
                icon = ASSETS_DIR / "almond.svg"
                if icon.is_file():
                    return self._send_bytes(icon.read_bytes(), "image/svg+xml", 200, cache="public, max-age=86400")
                return self._send_bytes(b"", "image/x-icon", 204)
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            if ".." in Path(rel).parts:
                return self._send_json({"error": "forbidden"}, 403)
            target = (web_root / rel).resolve()
            try:
                target.relative_to(web_root)
            except ValueError:
                return self._send_json({"error": "forbidden"}, 403)
            if not target.is_file():
                return self._send_json({"error": "not found"}, 404)
            ctype = _MIME_EXTRA.get(target.suffix.lower()) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            data = target.read_bytes()
            if rel == "index.html":
                prefs = load_ui_prefs()
                html = data.decode("utf-8")
                th = prefs.get("theme")
                if th in _UI_THEMES and th != "dark":
                    html = html.replace('data-theme="dark"', f'data-theme="{th}"', 1)
                css_vars = []
                if isinstance(prefs.get("font_size"), int):
                    css_vars.append(f"--text-size:{prefs['font_size']}px")
                if isinstance(prefs.get("sidebar_w"), int):
                    css_vars.append(f"--sidebar-w:{prefs['sidebar_w']}px")
                if isinstance(prefs.get("inspector_w"), int):
                    css_vars.append(f"--inspector-w:{prefs['inspector_w']}px")
                tl = prefs.get("think_lines", DEFAULT_GUI_THINK_LINES)
                if isinstance(tl, int):
                    css_vars.append(f"--think-max-h:calc({tl} * 1.5em + 4px)" if tl > 0 else "--think-max-h:none")
                if css_vars:
                    inj = f'<style id="almond-init-prefs">:root{{{";".join(css_vars)}}}</style></head>'
                    html = html.replace("</head>", inj, 1)
                data = html.encode("utf-8")
            self._send_bytes(data, ctype, 200, cache="no-cache")

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def make_token() -> str:
    return secrets.token_urlsafe(32)
