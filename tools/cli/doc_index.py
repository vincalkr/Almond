"""tools/cli/doc_index.py - a local search over your documents for the agent (its search_docs tool, /index in the chat),
in local/doc-index.sqlite: by meaning with EmbeddingGemma 2 on the CPU (serve/embed.py) when its model is in
models/embedding, else by words (BM25 through SQLite's FTS5).  Standard library and numpy, plus pdftotext for PDFs.

Measured with tools/cli/eval_docsearch.py (28 Italian questions over docs/, 20 mostly English files, 2026-12-06): the
passage that answers in the first 5 for 17/28 by meaning against 7/28 by BM25; in the first 10, 21 against 10.  Merging
BM25 in (reciprocal rank fusion) gave the same 17 and 21 and one first place less, also on the 5 questions that name
a flag or a variable exactly, so the search is by meaning alone.

Each indexed folder's text files (and PDFs) are cut into passages of about CHUNK characters on line ends, with one
passage of overlap at most OVERLAP characters; a folder indexed again reads only the files that changed.  BM25:
accents do not count (citta finds città), and a word of six letters or more also finds the words that start with its
first five ("prenotazioni" finds "prenotazione").
"""
from __future__ import annotations

import os
import re
import struct
import shutil
import sqlite3
import subprocess
import threading
import time
from pathlib import Path

CHUNK = 1500
OVERLAP = 200
MAX_FILE = 4 << 20                       # bytes of text read from one file
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "build", "dist", "target", ".cache", ".tox",
             ".mypy_cache", ".pytest_cache", "models", "third_party"}
SKIP_EXT = {".gguf", ".bin", ".safetensors", ".pt", ".onnx", ".so", ".o", ".a", ".zip", ".gz", ".xz", ".zst", ".tar",
            ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".mp3", ".mp4", ".wav", ".ogg", ".mkv", ".pyc", ".sqlite",
            ".db", ".iso", ".jsonl"}


def _locked(fn):
    def run(self, *a, **kw):
        with self.lock:
            return fn(self, *a, **kw)
    run.__doc__, run.__name__ = fn.__doc__, fn.__name__
    return run


def _pack(v) -> bytes:
    return struct.pack(f"<{len(v)}f", *v)


class Index:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS roots (root TEXT PRIMARY KEY, indexed_at REAL);
            CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, root TEXT, mtime REAL, size INTEGER);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(text, path UNINDEXED, line UNINDEXED,
                tokenize = 'unicode61 remove_diacritics 2');
            CREATE TABLE IF NOT EXISTS vecs (path TEXT, line INTEGER, vec BLOB, PRIMARY KEY (path, line));
        """)
        self.embedder, self._matrix = None, None
        # one connection for every thread (the bot keeps folders up to date while it answers): each database step
        # under this lock; the embedding of a file's passages runs outside it, so a search waits only for a write
        self.lock = threading.RLock()

    # ---- building
    @staticmethod
    def read(f: Path) -> str | None:
        if f.suffix.lower() == ".pdf":
            if not shutil.which("pdftotext"):
                return None
            r = subprocess.run(["pdftotext", "-layout", str(f), "-"], capture_output=True, timeout=120)
            return r.stdout.decode("utf-8", "replace")[:MAX_FILE] if r.returncode == 0 else None
        try:
            with open(f, "rb") as fh:
                raw = fh.read(MAX_FILE)
        except OSError:
            return None
        if b"\0" in raw[:8192]:
            return None
        return raw.decode("utf-8", "replace")

    def media_kind(self, f: Path) -> str | None:
        """'image' or 'audio' for a picture or a recording the embedding model's encoder reads (when it is there)."""
        e = self.embedder
        if e is None or not getattr(e, "mmproj", None):
            return None
        from serve import embed
        ext = f.suffix.lower()
        return ("image" if ext in embed.IMAGE_EXT | embed.CONVERT_IMAGE else
                "audio" if ext in embed.AUDIO_EXT | embed.CONVERT_AUDIO else None)

    @staticmethod
    def chunks(text: str):
        """(first line number, passage) on line ends, about CHUNK characters, the last lines of each again at the
        start of the next (at most OVERLAP characters)."""
        lines = text.splitlines()
        i = 0
        while i < len(lines):
            size, j = 0, i
            while j < len(lines) and (size < CHUNK or j == i):
                size += len(lines[j]) + 1
                j += 1
            part = "\n".join(lines[i:j]).strip()
            if part:
                yield i + 1, part
            if j >= len(lines):
                break
            back, k = 0, j
            while k > i + 1 and back + len(lines[k - 1]) < OVERLAP:
                k -= 1
                back += len(lines[k]) + 1
            i = k

    def add(self, root: Path, progress=None) -> dict:
        root = root.resolve()
        seen, added, kept = set(), 0, 0
        with self.lock:
            known = {p: (m, s) for p, m, s in self.db.execute(
                "SELECT path, mtime, size FROM files WHERE root = ?", (str(root),))}
        for d, dirs, names in os.walk(root):
            dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("."))
            for n in sorted(names):
                f = Path(d) / n
                media = self.media_kind(f)
                if (f.suffix.lower() in SKIP_EXT and not media) or n.startswith("."):
                    continue
                try:
                    st = f.stat()
                except OSError:
                    continue
                key = str(f)
                seen.add(key)
                if known.get(key) == (st.st_mtime, st.st_size):
                    kept += 1
                    continue
                if media:                           # a picture or a recording: one item, its vector from the encoder
                    v = self.embedder.media(f)
                    parts, vs = ([(1, f"[{media}] {f.name}")], [v]) if v else ([], None)
                else:
                    text = self.read(f)
                    parts = list(self.chunks(text)) if text and text.strip() else []
                    vs = self.embedder.documents([c for _, c in parts]) if self.embedder is not None and parts else None
                with self.lock:
                    self.db.execute("DELETE FROM chunks WHERE path = ?", (key,))
                    self.db.execute("DELETE FROM vecs WHERE path = ?", (key,))
                    if not parts:
                        self.db.execute("DELETE FROM files WHERE path = ?", (key,))
                        self.db.commit()
                        continue
                    self.db.executemany("INSERT INTO chunks (text, path, line) VALUES (?, ?, ?)",
                                        [(c, key, ln) for ln, c in parts])
                    if vs is not None:
                        self.db.executemany("INSERT OR REPLACE INTO vecs VALUES (?, ?, ?)",
                                            [(key, ln, _pack(v)) for (ln, _), v in zip(parts, vs)])
                    self.db.execute("INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?)",
                                    (key, str(root), st.st_mtime, st.st_size))
                    self.db.commit()                # each file: a search sees it at once, a stop keeps it
                    self._matrix = None
                added += 1
                if progress and added % 200 == 0:
                    progress(added)
        gone = [p for p in known if p not in seen]
        with self.lock:
            for p in gone:
                self.db.execute("DELETE FROM chunks WHERE path = ?", (p,))
                self.db.execute("DELETE FROM vecs WHERE path = ?", (p,))
                self.db.execute("DELETE FROM files WHERE path = ?", (p,))
            self.db.execute("INSERT OR REPLACE INTO roots VALUES (?, ?)", (str(root), time.time()))
            self.db.commit()
            self._matrix = None
            n = self.db.execute("SELECT COUNT(*) FROM files WHERE root = ?", (str(root),)).fetchone()[0]
        return {"root": str(root), "read": added, "unchanged": kept, "removed": len(gone), "files": n}

    @_locked
    def drop(self, root: Path) -> int:
        root = str(root.resolve())
        paths = [p for (p,) in self.db.execute("SELECT path FROM files WHERE root = ?", (root,))]
        for p in paths:
            self.db.execute("DELETE FROM chunks WHERE path = ?", (p,))
            self.db.execute("DELETE FROM vecs WHERE path = ?", (p,))
        self._matrix = None
        self.db.execute("DELETE FROM files WHERE root = ?", (root,))
        self.db.execute("DELETE FROM roots WHERE root = ?", (root,))
        self.db.commit()
        return len(paths)

    @_locked
    def missing_vectors(self, root: Path) -> int:
        """Passages of a folder without a vector (indexed before the embedding model was there): /index again."""
        root = str(root.resolve()).rstrip("/") + "/%"
        return self.db.execute("SELECT COUNT(*) FROM chunks WHERE path LIKE ? AND NOT EXISTS (SELECT 1 FROM vecs v "
                               "WHERE v.path = chunks.path AND v.line = chunks.line)", (root,)).fetchone()[0]

    @_locked
    def forget_unvectored(self, root: Path):
        """Mark a folder's files without vectors as changed, so the next add() reads them again with the model."""
        root = str(root.resolve())
        self.db.execute("UPDATE files SET mtime = -1 WHERE root = ? AND EXISTS (SELECT 1 FROM chunks c WHERE "
                        "c.path = files.path AND NOT EXISTS (SELECT 1 FROM vecs v WHERE v.path = c.path AND "
                        "v.line = c.line))", (root,))
        self.db.commit()

    @_locked
    def files(self, under: str | None = None) -> list[tuple[str, int, int]]:
        """(path, passages, passages with a vector) of every file in the index, or of those under a folder."""
        where, args = ("WHERE f.path LIKE ?", (str(Path(under).expanduser().resolve()).rstrip("/") + "/%",)) \
            if under else ("", ())
        return [(p, n, v) for p, n, v in self.db.execute(
            "SELECT f.path, (SELECT COUNT(*) FROM chunks c WHERE c.path = f.path), "
            f"(SELECT COUNT(*) FROM vecs v WHERE v.path = f.path) FROM files f {where} ORDER BY f.path", args)]

    @_locked
    def forget(self, path: str) -> bool:
        """One file out of the index (its passages and vectors); the file itself is not touched.  A file still in an
        indexed folder comes back at the folder's next indexing: drop the folder, or move the file, to keep it out."""
        p = str(Path(path).expanduser().resolve())
        if not self.db.execute("SELECT 1 FROM files WHERE path = ?", (p,)).fetchone():
            return False
        for t in ("chunks", "vecs", "files"):
            self.db.execute(f"DELETE FROM {t} WHERE path = ?", (p,))
        self.db.commit()
        self._matrix = None
        return True

    @_locked
    def roots(self) -> list[tuple[str, int, float]]:
        return [(r, self.db.execute("SELECT COUNT(*) FROM files WHERE root = ?", (r,)).fetchone()[0], t)
                for r, t in self.db.execute("SELECT root, indexed_at FROM roots ORDER BY root")]

    # ---- searching
    @staticmethod
    def query(text: str) -> str:
        """Free words -> an FTS5 query: every word may match (OR, ranked by BM25), a long word by its start too."""
        words = [w for w in re.findall(r"\w+", text.lower()) if len(w) > 1]
        terms = []
        for w in dict.fromkeys(words):
            terms.append(f'"{w}"')
            if len(w) >= 6:
                terms.append(f'"{w[:5]}"*')
        return " OR ".join(terms)

    @_locked
    def search(self, text: str, k: int = 8, under: str | None = None) -> list[dict]:
        """By meaning when the model and the folder's vectors are there, else BM25."""
        k = max(1, min(int(k), 30))
        return (self.dense(text, k, under) if self.embedder is not None else []) or self.bm25(text, k, under)

    def dense(self, text: str, k: int, under: str | None = None) -> list[dict]:
        import numpy as np
        if self._matrix is None:
            rows = self.db.execute("SELECT path, line, vec FROM vecs").fetchall()
            if not rows:
                return []
            self._matrix = ([(p, ln) for p, ln, _ in rows],
                            np.stack([np.frombuffer(v, dtype=np.float32) for _, _, v in rows]))
        keys, m = self._matrix
        q = np.asarray(self.embedder.query([text])[0], dtype=np.float32)
        if q.shape[0] != m.shape[1]:
            return []                           # vectors of another model: BM25
        sims = m @ q
        prefix = str(Path(under).resolve()).rstrip("/") + "/" if under else None
        out = []
        for i in np.argsort(-sims):
            p, ln = keys[i]
            if prefix and not p.startswith(prefix):
                continue
            t = self.db.execute("SELECT text FROM chunks WHERE path = ? AND line = ?", (p, ln)).fetchone()
            if t:
                out.append({"path": p, "line": ln, "text": t[0], "score": float(sims[i])})
            if len(out) >= k:
                break
        return out

    def bm25(self, text: str, k: int = 8, under: str | None = None) -> list[dict]:
        q = self.query(text)
        if not q:
            return []
        sql = "SELECT path, line, text, bm25(chunks) FROM chunks WHERE chunks MATCH ?"
        args = [q]
        if under:
            sql += " AND path LIKE ?"
            args.append(str(Path(under).resolve()).rstrip("/") + "/%")
        sql += " ORDER BY bm25(chunks) LIMIT ?"
        args.append(max(1, min(int(k), 30)))
        return [{"path": p, "line": ln, "text": t, "score": -s} for p, ln, t, s in self.db.execute(sql, args)]
