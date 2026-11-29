"""tools/cli/doc_index.py - a local search over your documents for the agent (its search_docs tool, /index in the chat):
BM25 through SQLite's FTS5, in local/doc-index.sqlite.  No model and no GPU: words, not meanings (a query finds the
passages that share its words; "auto" does not find "macchina").  Standard library only, plus pdftotext for PDFs
when it is installed.

Each indexed folder's text files (and PDFs) are cut into passages of about CHUNK characters on line ends, with one
passage of overlap at most OVERLAP characters; a folder indexed again reads only the files that changed.
Accents do not count (citta finds città), and a word of six letters or more also finds the words that start with its
first five (an approximation of stemming that works for Italian and English alike: "prenotazioni" finds
"prenotazione").
"""
from __future__ import annotations

import os
import re
import shutil
import sqlite3
import subprocess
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


class Index:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS roots (root TEXT PRIMARY KEY, indexed_at REAL);
            CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, root TEXT, mtime REAL, size INTEGER);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(text, path UNINDEXED, line UNINDEXED,
                tokenize = 'unicode61 remove_diacritics 2');
        """)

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
        known = {p: (m, s) for p, m, s in self.db.execute(
            "SELECT path, mtime, size FROM files WHERE root = ?", (str(root),))}
        for d, dirs, names in os.walk(root):
            dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("."))
            for n in sorted(names):
                f = Path(d) / n
                if f.suffix.lower() in SKIP_EXT or n.startswith("."):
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
                text = self.read(f)
                self.db.execute("DELETE FROM chunks WHERE path = ?", (key,))
                if text is None or not text.strip():
                    self.db.execute("DELETE FROM files WHERE path = ?", (key,))
                    continue
                self.db.executemany("INSERT INTO chunks (text, path, line) VALUES (?, ?, ?)",
                                    [(c, key, ln) for ln, c in self.chunks(text)])
                self.db.execute("INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?)", (key, str(root), st.st_mtime,
                                                                                    st.st_size))
                added += 1
                if progress and added % 200 == 0:
                    progress(added)
        gone = [p for p in known if p not in seen]
        for p in gone:
            self.db.execute("DELETE FROM chunks WHERE path = ?", (p,))
            self.db.execute("DELETE FROM files WHERE path = ?", (p,))
        self.db.execute("INSERT OR REPLACE INTO roots VALUES (?, ?)", (str(root), time.time()))
        self.db.commit()
        n = self.db.execute("SELECT COUNT(*) FROM files WHERE root = ?", (str(root),)).fetchone()[0]
        return {"root": str(root), "read": added, "unchanged": kept, "removed": len(gone), "files": n}

    def drop(self, root: Path) -> int:
        root = str(root.resolve())
        paths = [p for (p,) in self.db.execute("SELECT path FROM files WHERE root = ?", (root,))]
        for p in paths:
            self.db.execute("DELETE FROM chunks WHERE path = ?", (p,))
        self.db.execute("DELETE FROM files WHERE root = ?", (root,))
        self.db.execute("DELETE FROM roots WHERE root = ?", (root,))
        self.db.commit()
        return len(paths)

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

    def search(self, text: str, k: int = 8, under: str | None = None) -> list[dict]:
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
