"""The agent's optional tools (./almond --agent --tools NAMES, or all): off by default, so the default tool list, the
system prompt and the engine's conversation cache stay what they were.

  grep        a regular expression over the working directory's files (ripgrep when installed), lines numbered
  glob        file names by pattern, newest first
  edit_files  several replacements over one or more files, checked together, written together or not at all
  git         read-only git (status, diff, log, show, blame, branch, ls-files, grep, rev-parse)
  view_image  a picture from the disk shown to the model (a -vision configuration)
  memory      notes kept between conversations, one file per working directory (local/agent-memory/)
  python      a Python interpreter that keeps its variables from call to call
  subagent    a task done in a separate conversation of its own; only its final answer comes back
  search_docs the passages of the folders indexed with /index that share the most words with a query (BM25,
              doc_index.py)

Also here: the files' checkpoints (/revert puts back the files the agent changed in the last turn), and the project
instructions (--agents-md: AGENTS.md or CLAUDE.md from the working directory up to the repository's root, in the
system prompt).  almond_cli.py sets `cli` to itself before using any of it.
"""
import fnmatch
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

cli = None          # almond_cli (say, colors, _tool, diff_text, read_image, TOOL_OUT), set by it

EXTRA_NAMES = ("grep", "glob", "edit_files", "git", "view_image", "memory", "python", "subagent", "search_docs")
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".tox",
             "build", "dist", "target", ".cache"}
GIT_READ = ("status", "diff", "log", "show", "blame", "branch", "ls-files", "grep", "rev-parse", "describe",
            "shortlog", "remote", "tag", "stash")
GIT_REFUSED_FLAGS = ("-d", "-D", "--delete", "-m", "-M", "--move", "-c", "-C", "--copy", "--set-upstream-to",
                     "-u", "--unset-upstream", "--edit-description", "-f", "--force")
AGENT_FILE_ORDER = ("AGENTS.md", "CLAUDE.md", "AGENT.md", "GEMINI.md")
INSTR_MAX = 40000   # characters of project instructions put in the system prompt, at most


def tool_list(names) -> list:
    t = cli._tool
    out = []
    if "grep" in names:
        out.append(t("grep", "Search the files under a directory for a regular expression (ripgrep syntax); the "
                     "matching lines as path:line:text, at most `max`. Skips .git, node_modules, build folders and "
                     "binary files. Use it instead of run_command grep.", pattern={"type": "string"},
                     path={"type": "string", "description": "a directory or a file (.)", "optional": True},
                     glob={"type": "string", "description": "only files whose name matches, e.g. *.py", "optional": True},
                     ignore_case={"type": "boolean", "description": "(false)", "optional": True},
                     context={"type": "integer", "description": "lines shown around each match (0)", "optional": True},
                     max={"type": "integer", "description": "the most matching lines (100)", "optional": True}))
    if "glob" in names:
        out.append(t("glob", "Find files by name pattern (** for any depth, e.g. src/**/*.cpp); newest first, at most "
                     "200.", pattern={"type": "string"},
                     path={"type": "string", "description": "the directory searched (.)", "optional": True}))
    if "edit_files" in names:
        out.append(t("edit_files", "Several replacements at once, in one file or many: each `old` (copied exactly from "
                     "read_file, without the line numbers) must occur once in its file unless all is true. All are "
                     "checked first; if one fails nothing is written. The edits to one file apply in order.",
                     edits={"type": "array", "items": {"type": "object", "properties": {
                         "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"},
                         "all": {"type": "boolean"}}, "required": ["path", "old", "new"]}}))
    if "git" in names:
        out.append(t("git", "Run a read-only git command in the working directory: " + ", ".join(GIT_READ) +
                     ". Pass what follows `git`, e.g. \"diff --stat HEAD~3\" or \"log --oneline -20\". "
                     "Commits, checkouts, resets and pushes go through run_command (the user approves them).",
                     args={"type": "string"}))
    if "view_image" in names:
        out.append(t("view_image", "Look at a picture on the disk (png, jpg, webp, gif, bmp): it comes to you right "
                     "after this call. Only with a model that reads images.", path={"type": "string"}))
    if "memory" in names:
        out.append(t("memory", "Notes kept between conversations for this working directory: the user's preferences, "
                     "facts about the project that took effort to find. read: all of them, numbered; add: one more "
                     "(text); remove: number n. Read them at the start of a task; keep each note short.",
                     action={"type": "string", "enum": ["read", "add", "remove"]},
                     text={"type": "string", "optional": True}, n={"type": "integer", "optional": True}))
    if "python" in names:
        out.append(t("python", "Run Python code in an interpreter that keeps its variables and imports between calls "
                     "(for calculations and data analysis); what it prints, and the value of a last expression. "
                     "The working directory is yours. The user approves each call.",
                     code={"type": "string"},
                     timeout={"type": "integer", "description": "seconds (120, at most 900)", "optional": True}))
    if "subagent" in names:
        out.append(t("subagent", "Give a self-contained task (a search over many files, a question to research) to a "
                     "helper that works in a conversation of its own with the same tools, and get back only its final "
                     "answer: your context keeps the result, not the reading. Write the task with everything it needs "
                     "(it does not see this conversation) and say what the answer must contain.",
                     task={"type": "string"}))
    if "search_docs" in names:
        out.append(t("search_docs", "Search the user's indexed documents (the folders they indexed with /index) for "
                     "the passages that share the most words with the query; each with its file, first line and "
                     "text. It matches words, not meanings: use the words the documents would use, try synonyms "
                     "in another call, and read the file around a passage with read_file before relying on it.",
                     query={"type": "string"},
                     k={"type": "integer", "description": "how many passages (8, at most 30)", "optional": True},
                     under={"type": "string", "description": "only files under this folder", "optional": True}))
    return out


_INDEX = None


def doc_index():
    """local/doc-index.sqlite, opened at its first use."""
    global _INDEX
    if _INDEX is None:
        import doc_index as D
        _INDEX = D.Index(cli.ROOT / "local" / "doc-index.sqlite")
        sys.path.insert(0, str(cli.ROOT))
        from serve import embed               # EmbeddingGemma 2 on the CPU, when its model is there
        if embed.available():
            _INDEX.embedder = embed.Embedder()
    return _INDEX


def search_lines(rows: list, embedder: bool) -> list[str]:
    """One line a passage, for the screen: its similarity (or BM25 score), file, line and the start of its text."""
    out = []
    for i, r in enumerate(rows, 1):
        start = " ".join(r["text"].split())[:90]
        out.append(f"{i:2}. {r['score']:.2f}  {r['path']}:{r['line']}  {start}")
    return out


def search_docs(query: str, k=8, under=None, show=None) -> str:
    idx = doc_index()
    if not idx.roots():
        return "no folder is indexed yet: the user indexes one with /index DIR"
    t0 = time.time()
    rows = idx.search(str(query), k or 8, under)
    if show is not None:                    # what the search found, on the user's screen too
        show([f"{'by meaning (EmbeddingGemma 2)' if idx.embedder else 'by words (BM25)'}, {len(rows)} passages in "
              f"{(time.time() - t0) * 1000:.0f} ms:"] + search_lines(rows, idx.embedder is not None))
    if not rows:
        return f"no passage shares a word with {query!r} (indexed: {', '.join(r for r, _, _ in idx.roots())})"
    out = []
    for i, r in enumerate(rows, 1):
        text = r["text"] if len(r["text"]) <= 1600 else r["text"][:1600] + " [...]"
        out.append(f"[{i}] {r['path']}:{r['line']}" + (f" (similarity {r['score']:.2f})" if idx.embedder else "")
                   + f"\n{text}")
    return "\n\n".join(out)


# ---- grep / glob
def _walk(root: Path, glob_pat: str | None):
    if root.is_file():
        yield root
        return
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("."))
        for n in sorted(names):
            if glob_pat and not fnmatch.fnmatch(n, glob_pat):
                continue
            yield Path(d) / n


def grep(root: Path, base: Path, pattern: str, glob_pat=None, ignore_case=False, context=0, limit=100) -> str:
    limit = max(1, min(int(limit or 100), 1000))
    context = max(0, min(int(context or 0), 10))
    rg = shutil.which("rg")
    if rg:
        cmd = [rg, "-n", "--no-heading", "--color=never", "--max-columns=400", "--max-columns-preview"]
        cmd += ["-i"] if ignore_case else []
        cmd += ["-C", str(context)] if context else []
        cmd += ["-g", glob_pat] if glob_pat else []
        # always a path: without one ripgrep reads its standard input whenever that is not a terminal (a pipe, a
        # bot's service), and waited there until the timeout
        cmd += ["-e", pattern, "--", "." if root == base else
                os.path.relpath(root, base) if base in root.parents else str(root)]
        r = subprocess.run(cmd, cwd=base, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           errors="replace", timeout=120)
        if r.returncode == 2 and not r.stdout:
            return f"error: {r.stderr.strip()}"
        lines = [x[2:] if x.startswith("./") else x for x in r.stdout.splitlines()]
    else:
        try:
            rx = re.compile(pattern, re.I if ignore_case else 0)
        except re.error as e:
            return f"error: {e}"
        lines = []
        for f in _walk(root, glob_pat):
            try:
                raw = f.read_bytes()
            except OSError:
                continue
            if b"\0" in raw[:8192]:
                continue
            text = raw.decode("utf-8", errors="replace").splitlines()
            rel = os.path.relpath(f, base)
            hits = [i for i, x in enumerate(text) if rx.search(x)]
            shown = set()
            for i in hits:
                for j in range(max(0, i - context), min(len(text), i + context + 1)):
                    if j not in shown:
                        shown.add(j)
                        lines.append(f"{rel}{':' if j == i else '-'}{j + 1}{':' if j == i else '-'}{text[j][:400]}")
            if len([x for x in lines]) > limit * (2 * context + 1):
                break
    matches = [x for x in lines if re.match(r"^.*?:\d+:", x)]
    if not lines:
        return "no matches"
    if len(matches) > limit:     # cut after the limit-th match
        n, keep = 0, []
        for x in lines:
            if re.match(r"^.*?:\d+:", x):
                n += 1
                if n > limit:
                    break
            keep.append(x)
        return "\n".join(keep) + f"\n[more than {limit} matching lines: narrow the pattern, the path or the glob]"
    return "\n".join(lines)


def glob_files(root: Path, base: Path, pattern: str) -> str:
    found = []
    for p in root.glob(pattern):
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        try:
            found.append((p.stat().st_mtime, p))
        except OSError:
            pass
    if not found:
        return "no files"
    found.sort(key=lambda x: -x[0])
    out = [os.path.relpath(p, base) + ("/" if p.is_dir() else "") for _, p in found[:200]]
    return "\n".join(out) + (f"\n[{len(found)} found, the 200 newest shown]" if len(found) > 200 else "")


# ---- git
def git(base: Path, args: str) -> str:
    try:
        argv = shlex.split(args or "")
    except ValueError as e:
        return f"error: {e}"
    if argv[:1] == ["git"]:
        argv = argv[1:]
    if not argv or argv[0] not in GIT_READ:
        return f"error: git here runs only {', '.join(GIT_READ)}; anything that changes the repository goes through " \
               "run_command"
    sub = argv[0]
    if sub in ("branch", "tag", "remote", "stash") and (
            any(a in GIT_REFUSED_FLAGS for a in argv[1:])
            or (sub == "remote" and len(argv) > 1 and argv[1] not in ("-v", "show", "get-url"))
            or (sub == "stash" and argv[1:2] not in ([], ["list"], ["show"]))
            or (sub in ("branch", "tag") and any(not a.startswith("-") for a in argv[1:])
                and not any(a in ("-l", "--list", "--contains", "--merged", "--no-merged", "--points-at")
                            for a in argv[1:]))):
        return f"error: git {sub} here only lists; changes go through run_command"
    r = subprocess.run(["git", "--no-pager", "-c", "color.ui=never", "-c", "core.pager=cat", *argv], cwd=base,
                       stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, errors="replace", timeout=120,
                       env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0"))
    return (r.stdout + r.stderr).rstrip() + f"\n[exit code {r.returncode}]"


# ---- memory
def memory_file(base: Path) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(base).strip("/")) or "root"
    return cli.ROOT / "local" / "agent-memory" / (slug[-120:] + ".md")


def memory(base: Path, action: str, text=None, n=None) -> str:
    f = memory_file(base)
    notes = [x[2:] for x in f.read_text(encoding="utf-8").splitlines() if x.startswith("- ")] if f.is_file() else []
    if action == "read":
        return "\n".join(f"{i}. {x}" for i, x in enumerate(notes, 1)) or "(no notes yet)"
    if action == "add":
        t = " ".join(str(text or "").split())
        if not t:
            return "error: add needs text"
        notes.append(t)
    elif action == "remove":
        try:
            notes.pop(int(n) - 1)
        except (TypeError, ValueError, IndexError):
            return f"error: no note {n} (there are {len(notes)})"
    else:
        return "error: action is read, add or remove"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(f"# Notes for {base}\n\n" + "".join(f"- {x}\n" for x in notes), encoding="utf-8")
    cli.say(f"    {cli.DIM}memory: {len(notes)} notes in {f}{cli.RESET}")
    return f"{'added' if action == 'add' else 'removed'}; {len(notes)} notes now"


# ---- python
PY_DRIVER = r'''
import sys, json, io, ast, traceback, contextlib
g = {"__name__": "__main__"}
mark = sys.argv[1]
out = sys.__stdout__
for line in sys.stdin:
    code = json.loads(line)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            tree = ast.parse(code, "<python>", "exec")
            last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            if last is not None:
                tree.body.pop()
            exec(compile(tree, "<python>", "exec"), g)
            if last is not None:
                v = eval(compile(ast.Expression(last.value), "<python>", "eval"), g)
                if v is not None:
                    print(repr(v))
        except SystemExit:
            print("[SystemExit ignored: the interpreter stays]")
        except BaseException:
            traceback.print_exc()
    out.write(json.dumps(buf.getvalue()) + "\n" + mark + "\n")
    out.flush()
'''


class Python:
    def __init__(self):
        self.p = None
        self.mark = f"--almond-{os.getpid()}-{time.time_ns()}--"

    def start(self, cwd: Path):
        self.p = subprocess.Popen([sys.executable, "-u", "-c", PY_DRIVER, self.mark], cwd=cwd, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                  start_new_session=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))

    def run(self, cwd: Path, code: str, timeout: float) -> str:
        fresh = ""
        if self.p is None or self.p.poll() is not None:
            fresh = "[a new interpreter: earlier variables are gone]\n" if self.p is not None else ""
            self.start(cwd)
        self.p.stdin.write(json.dumps(code) + "\n")
        self.p.stdin.flush()
        got, done = [], threading.Event()

        def read():
            for line in self.p.stdout:
                if line.rstrip("\n") == self.mark:
                    break
                got.append(line)
            done.set()
        th = threading.Thread(target=read, daemon=True)
        th.start()
        if not done.wait(timeout):
            self.stop()
            return fresh + f"[timed out after {timeout:.0f} s: the interpreter was stopped, its variables are gone]"
        if self.p.poll() is not None and not got:
            return fresh + "[the interpreter ended]"
        raw = "".join(got).strip()
        try:
            text = json.loads(raw.splitlines()[-1]) if raw else ""
            extra = "\n".join(raw.splitlines()[:-1])        # what bypassed the redirect (a C extension's output)
        except (ValueError, IndexError):
            text, extra = raw, ""
        return fresh + ((extra + "\n") if extra else "") + (text.rstrip() or "(no output)")

    def stop(self):
        if self.p is not None:
            if self.p.poll() is None:
                try:
                    os.killpg(self.p.pid, 9)
                except OSError:
                    pass
            self.p.wait()
            for f in (self.p.stdin, self.p.stdout):
                try:
                    f.close()
                except OSError:
                    pass
        self.p = None


# ---- checkpoints (/revert)
class Checkpoints:
    """The content each file had before the agent first changed it in a turn (None: it did not exist)."""

    def __init__(self):
        self.turns = []              # [(label, {Path: str | None})], oldest first
        self.limit = 20

    def begin(self, label: str):
        self.turns.append((label, {}))
        del self.turns[:-self.limit]

    def note(self, p: Path):
        if not self.turns:
            self.begin("(before the first turn)")
        saved = self.turns[-1][1]
        if p not in saved:
            try:
                saved[p] = p.read_text(encoding="utf-8") if p.is_file() else None
            except (OSError, UnicodeDecodeError):
                saved[p] = None if not p.exists() else False      # False: not text, cannot be put back

    def last(self):
        while self.turns and not self.turns[-1][1]:
            self.turns.pop()
        return self.turns[-1] if self.turns else None

    def revert(self) -> list:
        label, saved = self.turns.pop()
        done = []
        for p, old in saved.items():
            if old is False:
                done.append(f"{p}: not text, left as it is")
            elif old is None:
                if p.is_file():
                    p.unlink()
                done.append(f"{p}: removed (the agent created it)")
            else:
                p.write_text(old, encoding="utf-8")
                done.append(f"{p}: put back")
        return done


# ---- project instructions (--agents-md)
def project_instructions(start: Path) -> list:
    """[(path, text)]: one instruction file per directory from the repository's root (or the home folder, or /) down to
    `start`, AGENTS.md first, then CLAUDE.md, AGENT.md, GEMINI.md."""
    dirs = []
    d = start.resolve()
    home = Path.home().resolve()
    while True:
        dirs.append(d)
        if (d / ".git").exists() or d == home or d.parent == d:
            break
        d = d.parent
    out, size = [], 0
    for d in reversed(dirs):
        for n in AGENT_FILE_ORDER:
            f = d / n
            if f.is_file():
                try:
                    t = f.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if size + len(t) > INSTR_MAX:
                    t = t[:max(0, INSTR_MAX - size)] + "\n[cut: the rest of the file is not here; read_file reads it]"
                out.append((f, t))
                size += len(t)
                break
    return out


def instructions_prompt(files: list) -> str:
    if not files:
        return ""
    parts = ["\nProject instructions (the user's files; follow them where they apply to the work):"]
    for f, t in files:
        parts.append(f"\n--- {f} ---\n{t.strip()}\n--- end of {f.name} ---")
    return "\n".join(parts) + "\n"
