"""serve/embed.py - text embeddings on the CPU: EmbeddingGemma 2 (Q8_0, models/embedding/) through upstream llama.cpp's
llama-server (build-llama-latest/build/bin/llama-server, --embedding, --device none), started on a free 127.0.0.1 port at the first
use and stopped with the process.  Used by the server's POST /v1/embeddings (opt-in: --embed-model, "embed_model",
./almond serve --embed) and by the chat's document search (tools/cli/doc_index.py).

EmbeddingGemma 2 is trained with task prefixes: a search query is "task: search result | query: ...", a document
"title: ... | text: ..." (title none when it has none); `query()` and `documents()` add them, `raw()` sends the texts
as they are (what /v1/embeddings does unless the request says "almond_task").  Vectors come L2-normalized.

Chosen against Qwen3-Embedding-0.6B on 25 Italian questions over docs/ (319 passages, mostly English; 2026-12-01):
the right passage in the first 5 for 17/25 against 11/25 (BM25: 2/25), indexing 7,900 characters/s against 3,600
with 16 threads, 10 ms a query against 29.
"""
from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "embedding" / "embeddinggemma-2-Q8_0.gguf"
DEFAULT_MMPROJ = ROOT / "models" / "embedding" / "mmproj-embeddinggemma-2-Q8_0.gguf"   # pictures and sound
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp"}           # read by llama-server as they are
AUDIO_EXT = {".wav", ".mp3", ".flac"}
CONVERT_IMAGE = {".webp", ".heic", ".heif", ".tif", ".tiff", ".avif"}       # through ffmpeg to PNG first
CONVERT_AUDIO = {".ogg", ".oga", ".opus", ".m4a", ".aac", ".wma", ".amr", ".webm"}   # through ffmpeg to WAV
MAX_AUDIO_S = 300                           # what fits the model's 8,192 positions is less; longer is cut
DEFAULT_SERVER = ROOT / "build-llama-latest" / "build" / "bin" / "llama-server"
BATCH = 16                                  # texts per request to llama-server
MAX_CHARS = 24000                           # a text longer than this is cut (8,192 tokens is the model's context)


def available(model: Path | None = None) -> bool:
    return Path(model or DEFAULT_MODEL).is_file() and DEFAULT_SERVER.is_file()


class Embedder:
    def __init__(self, model: str | Path | None = None, server: str | Path | None = None, threads: int | None = None,
                 mmproj: str | Path | None = None):
        self.model, self.server = Path(model or DEFAULT_MODEL), Path(server or DEFAULT_SERVER)
        mm = Path(mmproj) if mmproj else DEFAULT_MMPROJ
        self.mmproj = mm if mm.is_file() else None
        self.threads = threads or max(1, min(16, (os.cpu_count() or 4) - 2))
        problems = [f"no file {p}" for p in (self.model, self.server) if not p.is_file()]
        if problems:
            raise ValueError("; ".join(problems))
        self.p, self.port, self.lock = None, None, threading.Lock()
        self.dim = None

    def _start(self):
        if self.p is not None and self.p.poll() is None:
            return
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        log = open(os.devnull, "w")
        mm = ["--mmproj", str(self.mmproj), "--no-mmproj-offload"] if self.mmproj else []
        self.p = subprocess.Popen([str(self.server), "-m", str(self.model), *mm, "--embedding", "--pooling", "mean",
                                   "--device", "none", "-ngl", "0", "-t", str(self.threads), "-c", "8192",
                                   "-b", "8192", "-ub", "8192", "--host", "127.0.0.1", "--port", str(self.port)],
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        for _ in range(240):
            if self.p.poll() is not None:
                raise RuntimeError(f"llama-server ended at its start (exit code {self.p.returncode})")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1)
                return
            except OSError:
                time.sleep(0.25)
        self.stop()
        raise RuntimeError("llama-server did not answer in 60 s")

    def raw(self, texts: list[str]) -> list[list[float]]:
        out, self.last_tokens = [], 0
        for i in range(0, len(texts), BATCH):     # the lock per batch: a query waits for one batch, not a file
            with self.lock:
                self._start()
                body = json.dumps({"input": [t[:MAX_CHARS] or " " for t in texts[i:i + BATCH]]}).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/embeddings", data=body,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    answer = json.loads(r.read())
                data = sorted(answer["data"], key=lambda d: d["index"])
                self.last_tokens += int((answer.get("usage") or {}).get("prompt_tokens") or 0)
                for d in data:
                    v = d["embedding"]
                    n = math.sqrt(sum(x * x for x in v)) or 1.0
                    out.append([x / n for x in v])
        if out:
            self.dim = len(out[0])
        return out

    def media(self, path: str | Path) -> list[float] | None:
        """A picture's or a recording's vector (in the same space as the texts'), None for another kind of file, one
        ffmpeg cannot read, or without the multimodal encoder (models/embedding/mmproj-...)."""
        import base64
        import shutil as sh
        import tempfile
        p = Path(path)
        ext = p.suffix.lower()
        if not self.mmproj or ext not in IMAGE_EXT | AUDIO_EXT | CONVERT_IMAGE | CONVERT_AUDIO:
            return None
        with tempfile.TemporaryDirectory(prefix="almond-embed-") as d:
            src = p
            if ext in CONVERT_IMAGE | CONVERT_AUDIO or ext in AUDIO_EXT:
                ffmpeg = sh.which("ffmpeg")
                if not ffmpeg:
                    return None
                src = Path(d) / ("x.png" if ext in CONVERT_IMAGE else "x.wav")
                args = [] if ext in CONVERT_IMAGE else ["-t", str(MAX_AUDIO_S), "-ar", "16000", "-ac", "1"]
                r = subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(p), *args, "-y", str(src)],
                                   stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
                if r.returncode != 0 or not src.is_file():
                    return None
            b64 = base64.b64encode(src.read_bytes()).decode()
        kind = "image" if ext in IMAGE_EXT | CONVERT_IMAGE else "audio"
        part = ({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}" if src.suffix == ".png"
                                                    else f"data:image/{ext.lstrip('.')};base64,{b64}"}}
                if kind == "image" else {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}})
        with self.lock:
            self._start()
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/embeddings",
                                         data=json.dumps({"input": [{"content": [part]}]}).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    v = json.loads(r.read())["data"][0]["embedding"]
            except (OSError, ValueError, KeyError, IndexError):
                return None                     # a picture or a sound the encoder refuses
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def query(self, texts: list[str]) -> list[list[float]]:
        return self.raw([f"task: search result | query: {t}" for t in texts])

    def documents(self, texts: list[str], titles: list[str] | None = None) -> list[list[float]]:
        titles = titles or ["none"] * len(texts)
        return self.raw([f"title: {ti or 'none'} | text: {t}" for t, ti in zip(texts, titles)])

    def stop(self):
        if self.p is not None and self.p.poll() is None:
            try:
                os.killpg(self.p.pid, 15)
                self.p.wait(10)
            except (OSError, subprocess.TimeoutExpired):
                os.killpg(self.p.pid, 9)
        self.p = None

    def __del__(self):
        try:
            self.stop()
        except Exception:
            pass
