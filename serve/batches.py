"""serve/batches.py - OpenAI's Batch API on one machine: a JSONL file of requests run one after the other when the
server has nothing else to do, the answers in a JSONL file.  Off unless the server starts with --batch-dir DIR (or
"batch_dir" in the config).

    POST /v1/files                 multipart/form-data (purpose=batch, file=...), or the JSONL itself as the body
                                   (Content-Type application/jsonl or application/x-ndjson, ?filename=NAME)
    GET  /v1/files, /v1/files/ID, /v1/files/ID/content
    DELETE /v1/files/ID
    POST /v1/batches               {"input_file_id": ID, "endpoint": "/v1/chat/completions", "completion_window": "24h"}
    GET  /v1/batches, /v1/batches/ID
    POST /v1/batches/ID/cancel

Each input line is {"custom_id": ..., "method": "POST", "url": "/v1/chat/completions" | "/v1/completions" |
"/v1/messages" | "/v1/responses", "body": {...}}.  A line runs only while no other request runs or waits (an
interactive request always goes first; one that comes while a line runs waits for that line).  A line is sent to this
same server over 127.0.0.1, so it is answered exactly as the same request sent by a client ("stream" is forced off).
Everything is kept in DIR (files/, batches/): a batch left in progress when the server stopped goes on at the next
start, from the first line without an answer.  completion_window is accepted and not enforced.
"""
from __future__ import annotations

import email.parser
import email.policy
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path

ENDPOINTS = ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses")
ID_RE = re.compile(r"^(file|batch)-[0-9a-f]{24}$")
MAX_LINES = 50000


class BatchError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def parse_upload(content_type: str, body: bytes, query_name: str | None) -> tuple[str, str, bytes]:
    """-> (filename, purpose, bytes) of an upload: multipart/form-data, or the file as the body."""
    if content_type.startswith("multipart/form-data"):
        msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
            b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body)
        name, purpose, data = None, "batch", None
        for part in msg.iter_parts():
            field = part.get_param("name", header="content-disposition")
            if field == "purpose":
                purpose = (part.get_payload(decode=True) or b"").decode("utf-8", "replace").strip()
            elif field == "file":
                name = part.get_filename() or "upload.jsonl"
                data = part.get_payload(decode=True) or b""
        if data is None:
            raise BatchError(400, "the form has no file field")
        return name, purpose, data
    if content_type.split(";")[0].strip() in ("application/jsonl", "application/x-ndjson", "application/x-jsonlines",
                                              "text/plain", "application/octet-stream"):
        return query_name or "upload.jsonl", "batch", body
    raise BatchError(415, "send multipart/form-data (purpose, file) or the JSONL as application/jsonl")


class Batches:
    """`post(path, body) -> (status, body)`: one request to this server; `idle() -> bool`: nothing runs or waits."""

    def __init__(self, root: str | Path, post, idle, poll_s: float = 1.0):
        self.root = Path(root)
        self.files_dir, self.batches_dir = self.root / "files", self.root / "batches"
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.batches_dir.mkdir(parents=True, exist_ok=True)
        self.post, self.idle, self.poll_s = post, idle, poll_s
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.stopping = False
        for b in self.list_batches():            # left in progress by the last run: they go on
            if b["status"] in ("validating", "in_progress", "cancelling"):
                self.wake.set()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="almond-batches")
        self.thread.start()

    # ---- files
    def _file_meta(self, fid: str) -> Path:
        if not ID_RE.match(fid or "") or not fid.startswith("file-"):
            raise BatchError(404, f"no file {fid}")
        return self.files_dir / (fid + ".json")

    def add_file(self, name: str, purpose: str, data: bytes) -> dict:
        fid = "file-" + uuid.uuid4().hex[:24]
        meta = {"id": fid, "object": "file", "bytes": len(data), "created_at": int(time.time()),
                "filename": os.path.basename(name or "upload.jsonl")[:200], "purpose": purpose or "batch"}
        (self.files_dir / (fid + ".data")).write_bytes(data)
        (self.files_dir / (fid + ".json")).write_text(json.dumps(meta))
        return meta

    def file(self, fid: str) -> dict:
        p = self._file_meta(fid)
        if not p.is_file():
            raise BatchError(404, f"no file {fid}")
        return json.loads(p.read_text())

    def content(self, fid: str) -> bytes:
        self.file(fid)
        return (self.files_dir / (fid + ".data")).read_bytes()

    def delete_file(self, fid: str) -> dict:
        self.file(fid)
        for ext in (".json", ".data"):
            try:
                (self.files_dir / (fid + ext)).unlink()
            except FileNotFoundError:
                pass
        return {"id": fid, "object": "file", "deleted": True}

    def list_files(self) -> list:
        out = []
        for p in sorted(self.files_dir.glob("file-*.json")):
            try:
                out.append(json.loads(p.read_text()))
            except (OSError, ValueError):
                pass
        return sorted(out, key=lambda m: -m["created_at"])

    # ---- batches
    def _path(self, bid: str) -> Path:
        if not ID_RE.match(bid or "") or not bid.startswith("batch-"):
            raise BatchError(404, f"no batch {bid}")
        return self.batches_dir / (bid + ".json")

    def _save(self, b: dict):
        p = self._path(b["id"])
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(b))
        os.replace(tmp, p)

    def batch(self, bid: str) -> dict:
        p = self._path(bid)
        if not p.is_file():
            raise BatchError(404, f"no batch {bid}")
        return json.loads(p.read_text())

    def list_batches(self) -> list:
        out = []
        for p in self.batches_dir.glob("batch-*.json"):
            try:
                out.append(json.loads(p.read_text()))
            except (OSError, ValueError):
                pass
        return sorted(out, key=lambda b: -b["created_at"])

    def create(self, req: dict) -> dict:
        fid, endpoint = req.get("input_file_id"), req.get("endpoint")
        if endpoint not in ENDPOINTS:
            raise BatchError(400, f"endpoint: one of {', '.join(ENDPOINTS)}")
        lines = self._lines(self.content(fid), endpoint)
        b = {"id": "batch-" + uuid.uuid4().hex[:24], "object": "batch", "endpoint": endpoint, "errors": None,
             "input_file_id": fid, "completion_window": req.get("completion_window") or "24h",
             "status": "validating", "output_file_id": None, "error_file_id": None,
             "created_at": int(time.time()), "in_progress_at": None, "expires_at": None, "finalizing_at": None,
             "completed_at": None, "failed_at": None, "expired_at": None, "cancelling_at": None, "cancelled_at": None,
             "request_counts": {"total": len(lines), "completed": 0, "failed": 0},
             "metadata": req.get("metadata") if isinstance(req.get("metadata"), dict) else None}
        with self.lock:
            self._save(b)
        self.wake.set()
        return b

    def cancel(self, bid: str) -> dict:
        with self.lock:
            b = self.batch(bid)
            if b["status"] in ("validating", "in_progress"):
                b.update(status="cancelling", cancelling_at=int(time.time()))
                self._save(b)
        self.wake.set()
        return b

    @staticmethod
    def _lines(data: bytes, endpoint: str) -> list:
        out, seen = [], set()
        for n, raw in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                x = json.loads(raw)
            except ValueError as e:
                raise BatchError(400, f"line {n}: not JSON ({e})")
            if not isinstance(x, dict) or not isinstance(x.get("body"), dict) or not x.get("custom_id"):
                raise BatchError(400, f"line {n}: needs custom_id and body")
            if x.get("url", endpoint) != endpoint:
                raise BatchError(400, f"line {n}: url {x.get('url')} is not the batch's endpoint {endpoint}")
            if x["custom_id"] in seen:
                raise BatchError(400, f"line {n}: custom_id {x['custom_id']!r} is used twice")
            seen.add(x["custom_id"])
            out.append(x)
            if len(out) > MAX_LINES:
                raise BatchError(400, f"more than {MAX_LINES} requests")
        if not out:
            raise BatchError(400, "the file has no requests")
        return out

    # ---- the worker
    def _out_path(self, bid: str, kind: str) -> Path:
        return self.batches_dir / f"{bid}.{kind}.jsonl"

    def _next(self):
        with self.lock:
            for b in sorted(self.list_batches(), key=lambda b: b["created_at"]):
                if b["status"] in ("validating", "in_progress", "cancelling"):
                    return b
        return None

    def _finish(self, b: dict, status: str):
        now = int(time.time())
        b["finalizing_at"] = b["finalizing_at"] or now
        for kind, key in (("output", "output_file_id"), ("error", "error_file_id")):
            p = self._out_path(b["id"], kind)
            if p.is_file() and p.stat().st_size:
                b[key] = self.add_file(f"{b['id']}_{kind}.jsonl", f"batch_{kind}", p.read_bytes())["id"]
        b["status"] = status
        b[{"completed": "completed_at", "cancelled": "cancelled_at", "failed": "failed_at"}[status]] = now
        self._save(b)
        try:
            import almond_notify                # tools/ (ALMOND_NOTIFY: Telegram / desktop)
            c = b["request_counts"]
            almond_notify.send(f"Almond: batch {status}", f"{b['id']}: {c['completed']} of {c['total']} answered, "
                               f"{c['failed']} failed")
        except ImportError:
            pass

    def _loop(self):
        while not self.stopping:
            b = self._next()
            if b is None:
                self.wake.wait(30)
                self.wake.clear()
                continue
            try:
                self._run(b)
            except Exception as e:              # never let the worker die: the batch says why
                with self.lock:
                    b = self.batch(b["id"])
                    b["errors"] = {"object": "list", "data": [{"code": "server_error", "message": str(e)}]}
                    self._finish(b, "failed")

    def _run(self, b: dict):
        try:
            lines = self._lines(self.content(b["input_file_id"]), b["endpoint"])
        except BatchError as e:
            b["errors"] = {"object": "list", "data": [{"code": "invalid_input", "message": str(e)}]}
            self._finish(b, "failed")
            return
        done = set()
        for kind in ("output", "error"):
            p = self._out_path(b["id"], kind)
            if p.is_file():
                for raw in p.read_text().splitlines():
                    try:
                        done.add(json.loads(raw)["custom_id"])
                    except (ValueError, KeyError):
                        pass
        if b["status"] == "validating":
            b.update(status="in_progress", in_progress_at=int(time.time()))
            self._save(b)
        for x in lines:
            if x["custom_id"] in done:
                continue
            while not self.stopping:
                with self.lock:
                    if self.batch(b["id"])["status"] == "cancelling":
                        b = self.batch(b["id"])
                        self._finish(b, "cancelled")
                        return
                if self.idle():
                    break
                time.sleep(self.poll_s)
            if self.stopping:
                return
            body = dict(x["body"], stream=False)
            try:
                status, answer = self.post(b["endpoint"], body)
            except Exception as e:              # the connection itself: the server is going away
                status, answer = 500, {"error": {"message": str(e)}}
            rid = "batch_req_" + uuid.uuid4().hex[:24]
            ok = status == 200
            row = {"id": rid, "custom_id": x["custom_id"],
                   "response": {"status_code": status, "request_id": rid, "body": answer} if ok else None,
                   "error": None if ok else {"code": str(status), "message": (answer.get("error") or {}).get("message")
                                             if isinstance(answer, dict) else str(answer)}}
            with self.lock:
                with self._out_path(b["id"], "output" if ok else "error").open("a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                b = self.batch(b["id"])
                b["request_counts"]["completed" if ok else "failed"] += 1
                self._save(b)
        with self.lock:
            b = self.batch(b["id"])
            self._finish(b, "cancelled" if b["status"] == "cancelling" else "completed")

    def stop(self):
        self.stopping = True
        self.wake.set()
