"""serve/embed.py - text embeddings on the CPU: EmbeddingGemma 2 (Q8_0, models/embedding/) through upstream llama.cpp's
llama-server (build-inkling/llama.cpp, --embedding, --device none), started on a free 127.0.0.1 port at the first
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
DEFAULT_SERVER = ROOT / "build-inkling" / "llama.cpp" / "build" / "bin" / "llama-server"
BATCH = 16                                  # texts per request to llama-server
MAX_CHARS = 24000                           # a text longer than this is cut (8,192 tokens is the model's context)


def available(model: Path | None = None) -> bool:
    return Path(model or DEFAULT_MODEL).is_file() and DEFAULT_SERVER.is_file()


class Embedder:
    def __init__(self, model: str | Path | None = None, server: str | Path | None = None, threads: int | None = None):
        self.model, self.server = Path(model or DEFAULT_MODEL), Path(server or DEFAULT_SERVER)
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
        self.p = subprocess.Popen([str(self.server), "-m", str(self.model), "--embedding", "--pooling", "mean",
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
