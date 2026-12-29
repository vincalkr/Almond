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
  symbols     a file's outline, where a name is defined, the lines that use it (Python through ast; C/C++/HIP,
              JS/TS, Go, Rust and shell through patterns; no language server)
  apply_patch a unified diff (git diff, diff -u) over one or more files, all of it or nothing; hunks found near
              their line numbers, then ignoring whitespace
  read_document  PDF (pdftotext), Word, Excel, PowerPoint, OpenDocument and EPUB as text, by pages, sheets or slides
  recall      this conversation's messages that /compact replaced by its notes (local/chats/compacted/), searched
              by words or read by number - only this conversation's, never another chat's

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

EXTRA_NAMES = ("grep", "glob", "edit_files", "git", "view_image", "memory", "python", "subagent", "search_docs",
               "symbols", "apply_patch", "read_document", "recall")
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
    if "recall" in names:
        out.append(t("recall", "The messages of THIS conversation that compaction replaced by your notes, kept on disk: "
                     "search them by words (query: the messages that hold all of them, numbered part.message, with "
                     "an excerpt) or read some in full (messages: \"2.15\" or \"2.15-2.20\"). Use it when the notes "
                     "lack a detail you need: exact code, a number, a path, an error's text, why something was decided.",
                     query={"type": "string", "description": "words that must all occur (case does not matter)",
                            "optional": True},
                     messages={"type": "string", "description": "a message or a range to read, e.g. 2.15 or 2.15-2.20",
                               "optional": True}))
    if "symbols" in names:
        out.append(t("symbols", "Code navigation without reading whole files. outline: what a file defines (or every "
                     "file under a folder), with line numbers; find: where `name` is defined; refs: every line that "
                     "uses `name` as a whole word, its definitions marked [def]. Python is parsed; C/C++/HIP, JS/TS, "
                     "Go, Rust and shell are matched by patterns, so a macro-heavy definition can be missed: then grep.",
                     action={"type": "string", "enum": ["outline", "find", "refs"]},
                     name={"type": "string", "description": "the identifier (find, refs); Class::method or "
                           "Class.method narrows it", "optional": True},
                     path={"type": "string", "description": "a file or a folder (.)", "optional": True},
                     max={"type": "integer", "description": "the most results (100)", "optional": True}))
    if "apply_patch" in names:
        out.append(t("apply_patch", "Apply a unified diff (the format of git diff / diff -u: --- a/path, +++ b/path, "
                     "@@ -l,n +l,n @@ hunks with ' ', '-', '+' lines) to one or more files. Better than edit_file "
                     "for many changes. Each hunk is placed near its line number (the numbers may be approximate; "
                     "@@ alone with no numbers works if its lines occur once), then ignoring whitespace. Give 2-3 "
                     "unchanged context lines around each change. --- /dev/null creates a file, +++ /dev/null "
                     "deletes one. Every hunk is checked first; if one does not match, nothing is written.",
                     patch={"type": "string"}))
    if "read_document" in names:
        out.append(t("read_document", "Read a document as text: PDF, Word (.docx), Excel (.xlsx: each sheet's rows, "
                     "row number first, cells tab-separated), PowerPoint (.pptx, with speaker notes), OpenDocument "
                     "(.odt, .ods, .odp) and EPUB. Long ones: ask for some pages (sheets, slides) at a time.",
                     path={"type": "string"},
                     pages={"type": "string", "description": "e.g. 3, 2-5, 1,4,7-9 (all)", "optional": True},
                     max_chars={"type": "integer", "description": f"({DOC_MAX})", "optional": True}))
    return out


_INDEX = None


def doc_index():
    """local/doc-index.sqlite, opened at its first use."""
    global _INDEX
    if _INDEX is None:
        import doc_index as D
        _INDEX = D.Index(cli.ROOT / "local" / "doc-index.sqlite")
        try:
            sys.path.insert(0, str(cli.ROOT))
            from serve import embed               # EmbeddingGemma 2 on the CPU, when its model is there
            if embed.available():
                _INDEX.embedder = embed.Embedder()
        except ImportError:
            pass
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
        if text.startswith(("[image] ", "[audio] ")):  # found by what it shows or says, not by words in it
            text += (" - a picture: view_image shows it to you" if text.startswith("[image]")
                     else " - a recording: the audio tools of the chat (/audio FILE) transcribe it")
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


# ---- recall
RECALL_HITS = 12            # messages a search lists, at most
RECALL_MSG = 6000           # characters of one message a read returns, at most
RECALL_READ = 20000         # characters a read returns in all, at most


def recall_parts(name) -> list:
    """The histories /compact kept of the conversation `name`, oldest first: one list of messages per compaction."""
    parts = []
    for f in cli.compacted_of(name) if name else []:
        try:
            parts.append(json.loads(f.read_text(encoding="utf-8")).get("messages") or [])
        except (OSError, ValueError):
            parts.append([])
    return parts


def recall_text(m: dict) -> str:
    """A kept message as the model would read it again: its text and, for a tool call, the calls' names and
    arguments (the reasoning is left out)."""
    text = cli.text_of(m.get("content"))
    for c in m.get("tool_calls") or []:
        f = c.get("function") or c
        text += f"\n[call {f.get('name')} {f.get('arguments')}]"
    return text.strip()


def recall(name, query=None, messages=None) -> str:
    parts = recall_parts(name)
    if not parts:
        return "nothing to recall: this conversation has not been compacted (or it has no saved history)"
    if messages:
        m = re.fullmatch(r"\s*(\d+)\.(\d+)\s*(?:-\s*(?:(\d+)\.)?(\d+))?\s*", str(messages))
        if not m:
            return "error: messages is PART.N or PART.N-PART.M, e.g. 2.15 or 2.15-2.20"
        k, a = int(m.group(1)), int(m.group(2))
        if m.group(3) and int(m.group(3)) != k:
            return "error: a range stays within one part"
        b = int(m.group(4)) if m.group(4) else a
        if not 1 <= k <= len(parts):
            return f"error: there are {len(parts)} part(s)"
        msgs = parts[k - 1]
        if not (1 <= a <= b <= len(msgs)):
            return f"error: part {k} has messages 1-{len(msgs)}"
        out, used = [], 0
        for i in range(a, b + 1):
            t = recall_text(msgs[i - 1])
            if len(t) > RECALL_MSG:
                t = t[:RECALL_MSG] + f"\n[... {len(t) - RECALL_MSG} more characters]"
            block = f"[{k}.{i} {msgs[i - 1].get('role')}]\n{t}"
            if used + len(block) > RECALL_READ and out:
                out.append(f"[stopped before {k}.{i}: the read is long; ask for {k}.{i}-{k}.{b}]")
                break
            out.append(block)
            used += len(block)
        return "\n\n".join(out)
    words = [w.lower() for w in str(query or "").split()]
    if not words:
        return (f"{len(parts)} part(s) kept: " + ", ".join(f"part {k}: {len(p)} messages" for k, p in enumerate(parts, 1))
                + ". Pass query (words) to search them or messages (e.g. 1.5-1.8) to read them.")
    hits = []
    for k, msgs in enumerate(parts, 1):
        for i, msg in enumerate(msgs, 1):
            t = recall_text(msg)
            low = t.lower()
            if all(w in low for w in words):
                at = low.find(words[0])
                ex = " ".join(t[max(0, at - 150):at + 250].split())
                hits.append(f"{k}.{i} {msg.get('role')}: ...{ex}...")
    if not hits:
        return f"no kept message holds all of: {' '.join(words)}"
    more = len(hits) - RECALL_HITS
    return "\n".join(hits[:RECALL_HITS]) + (f"\n[{more} more: narrow the words]" if more > 0 else "")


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


# ---- symbols: definitions and references, no language server (Python through ast, the rest through patterns)
SYM_EXT = {
    "c": (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx", ".hip", ".cu", ".cuh", ".inl"),
    "py": (".py", ".pyi"),
    "js": (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"),
    "go": (".go",),
    "rs": (".rs",),
    "sh": (".sh", ".bash"),
}
_C_KW = {"if", "for", "while", "switch", "return", "else", "do", "sizeof", "case", "catch", "new", "delete",
         "static_assert", "decltype", "alignof", "defined", "throw", "void", "int", "float", "double", "char",
         "bool", "auto", "const", "unsigned", "long", "short", "signed", "constexpr", "noexcept"}
SYM_RX = {
    "c": [("type", re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?(?:typedef\s+)?(struct|class|union|enum(?:\s+class)?|"
                              r"namespace)\s+(?:__attribute__\(\(.*?\)\)\s*|alignas\(\w+\)\s*)?([A-Za-z_]\w*)\s*"
                              r"(?:[:{]|final\b|$)")),
          ("macro", re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)")),
          ("type", re.compile(r"^\s*using\s+([A-Za-z_]\w*)\s*=")),
          ("type", re.compile(r"^\s*typedef\b.*?\b([A-Za-z_]\w*)\s*;\s*$")),
          ("function", re.compile(r"^(?!\s*(?:#|//|/\*|\*))[\w:<>,\*&\s~\[\]]*?[\w>\*&\s]\s*\**&?"
                                  r"(?<![\w~])((?:[A-Za-z_]\w*::)*~?[A-Za-z_]\w*)\s*\([^;]*$"))],
    "js": [("function", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)")),
           ("class", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)")),
           ("type", re.compile(r"^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$][\w$]*)")),
           ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*"
                                   r"(?:async\s+)?(?:function\b|\([^)]*\)\s*(?::[^=]+)?=>|[A-Za-z_$][\w$]*\s*=>)"))],
    "go": [("function", re.compile(r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)")),
           ("type", re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s"))],
    "rs": [("function", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?"
                                   r"(?:extern\s+\"\w+\"\s+)?fn\s+([A-Za-z_]\w*)")),
           ("type", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(struct|enum|trait|union|mod|type)\s+([A-Za-z_]\w*)")),
           ("impl", re.compile(r"^\s*impl(?:<[^>]*>)?\s+(?:[\w:<>, ]+\s+for\s+)?([A-Za-z_][\w:]*)")),
           ("macro", re.compile(r"^\s*macro_rules!\s*([A-Za-z_]\w*)"))],
    "sh": [("function", re.compile(r"^\s*(?:function\s+)?([A-Za-z_][\w-]*)\s*\(\)\s*\{?")),
           ("function", re.compile(r"^\s*function\s+([A-Za-z_][\w-]*)"))],
}


def _lang(p: Path):
    s = p.suffix.lower()
    return next((k for k, v in SYM_EXT.items() if s in v), None)


def _py_symbols(text: str) -> list:
    import ast
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    out = []

    def visit(body, prefix):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append((n.lineno, "method" if prefix else "function", prefix + n.name))
            elif isinstance(n, ast.ClassDef):
                out.append((n.lineno, "class", prefix + n.name))
                visit(n.body, prefix + n.name + ".")
            elif isinstance(n, (ast.Assign, ast.AnnAssign)) and not prefix:
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    if isinstance(t, ast.Name) and (t.id.isupper() or t.id[:1].isupper()):
                        out.append((n.lineno, "constant", t.id))
    visit(tree.body, "")
    return out


def _c_strip(text: str) -> list:
    """The lines with block comments blanked, so a commented-out signature is not a definition."""
    text = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group()), text, flags=re.S)
    return text.splitlines()


def file_symbols(p: Path, text: str | None = None) -> list:
    """[(line, kind, name)] defined in one file."""
    lang = _lang(p)
    if lang is None:
        return []
    if text is None:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
    if lang == "py":
        return _py_symbols(text)
    lines = _c_strip(text) if lang in ("c", "js", "go", "rs") else text.splitlines()
    out, depth = [], 0
    for i, line in enumerate(lines, 1):
        code = line.split("//")[0] if lang != "sh" else line.split("#")[0]
        if lang == "c":                               # attributes, not names: __launch_bounds__(256), [[nodiscard]]
            code = re.sub(r"\b_*(?:launch_bounds|attribute|declspec)_*\s*\((?:[^()]|\([^()]*\))*\)|\[\[[^\]]*\]\]|"
                          r"\balignas\s*\([^)]*\)", " ", code)
        for kind, rx in SYM_RX[lang]:
            m = rx.match(code)
            if not m:
                continue
            name = m.group(m.lastindex)
            if lang == "c" and kind == "function":
                last = name.split("::")[-1].lstrip("~")
                bare = not code[:m.start(1)].strip()      # no return type before the name
                if last in _C_KW or code.rstrip().endswith((";", ",")) or "=" in code.split("(")[0] \
                        or re.match(r"^\s*(?:return|else|case|goto)\b", code) or depth > 2 \
                        or (bare and depth > 0 and not re.search(r"\)\s*(?:const\s*)?(?::.*)?\{?\s*$", code)):
                    continue      # a call spread over lines, not a definition (a constructor ends its line)
            if lang == "c" and kind == "type" and m.lastindex == 2:
                kind = m.group(1).split()[0]
            out.append((i, kind, name))
            break
        if lang in ("c", "js", "rs", "go"):
            depth = max(0, depth + code.count("{") - code.count("}"))
    return out


def _sym_files(root: Path):
    for f in _walk(root, None):
        if _lang(f) is not None:
            yield f


def symbols(root: Path, base: Path, action: str, name=None, limit=100) -> str:
    """outline: what a file (or each file under a folder) defines; find: where a name is defined; refs: the lines that
    use a name as a whole word, its definitions marked."""
    limit = max(1, min(int(limit or 100), 1000))
    rel = lambda f: os.path.relpath(f, base) if f != base else f.name  # noqa: E731
    if action == "outline":
        files = [root] if root.is_file() else list(_sym_files(root))
        if root.is_file() and _lang(root) is None:
            return f"error: {root.suffix or root.name} is not a language outline reads ({', '.join(SYM_EXT)})"
        out, n = [], 0
        for f in files:
            syms = file_symbols(f)
            if not syms:
                continue
            out.append(rel(f) + ":")
            for line, kind, nm in syms:
                out.append(f"  {line:5}  {kind:8} {nm}")
                n += 1
                if n >= limit * 5:
                    return "\n".join(out) + f"\n[cut at {n} symbols: outline one file or a smaller folder]"
        return "\n".join(out) or "no definitions found"
    if not name or not re.fullmatch(r"[A-Za-z_$~][\w$:.~-]*", str(name)):
        return "error: find and refs need a name (an identifier, optionally Class::name or Class.name)"
    name = str(name)
    short = re.split(r"::|\.", name)[-1]
    defs = []
    for f in ([root] if root.is_file() else _sym_files(root)):
        for line, kind, nm in file_symbols(f):
            if nm == name or re.split(r"::|\.", nm)[-1] == short and (short == name or nm.endswith(name)):
                defs.append((rel(f), line, kind, nm))
    if action == "find":
        if not defs:
            return f"no definition of {name} found (patterns, not a compiler: try refs, or grep)"
        return "\n".join(f"{f}:{line}: {kind} {nm}" for f, line, kind, nm in defs[:limit]) + (
            f"\n[{len(defs)} found, {limit} shown]" if len(defs) > limit else "")
    if action != "refs":
        return "error: action is outline, find or refs"
    word = re.escape(short)
    found = grep(root, base, rf"(^|[^\w$]){word}($|[^\w$])", None, False, 0, limit)
    if found == "no matches":
        return f"no line uses {short}"
    at = {(f, line) for f, line, _, _ in defs}
    out = []
    for x in found.splitlines():
        m = re.match(r"^(.*?):(\d+):", x)
        out.append(("[def] " if m and (m.group(1), int(m.group(2))) in at else "") + x)
    head = f"{len(defs)} definition(s), marked [def]; the lines that use {short}:\n" if defs else ""
    return head + "\n".join(out)


# ---- apply_patch: a unified diff (git diff, diff -u) over one or more files
class PatchError(Exception):
    pass


def parse_patch(text: str) -> list:
    """[(old_path | None, new_path | None, [hunk])], hunk = (old_start | None, [(op, line)]), op ' ', '-', '+'."""
    files, cur, hunk = [], None, None
    lines = text.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    def path(s):
        s = s.split("\t")[0].strip()
        if s == "/dev/null":
            return None
        if s.startswith('"') and s.endswith('"'):
            s = s[1:-1]
        return s[2:] if s[:2] in ("a/", "b/") else s
    i = 0
    while i < len(lines):
        x = lines[i]
        if x.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            cur = [path(x[4:]), path(lines[i + 1][4:]), []]
            files.append(cur)
            hunk = None
            i += 2
            continue
        if x.startswith("@@"):
            if cur is None:
                raise PatchError(f"line {i + 1}: a hunk before any ---/+++ file header")
            m = re.match(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@", x)
            hunk = (int(m.group(1)) if m else None, [])
            cur[2].append(hunk)
        elif hunk is not None and x[:1] in (" ", "-", "+"):
            hunk[1].append((x[0], x[1:]))
        elif hunk is not None and x == "":
            hunk[1].append((" ", ""))          # a blank context line whose space an editor removed
        elif x.startswith("\\"):
            if hunk is not None and hunk[1]:   # "\ No newline at end of file": about the line before
                op, s = hunk[1][-1]
                hunk[1][-1] = (op, s + "\0nonl")
        elif x.startswith(("diff ", "index ", "new file mode", "deleted file mode", "similarity", "old mode",
                           "new mode")):
            hunk = None
        elif x.startswith(("rename ", "copy ")):
            raise PatchError(f"line {i + 1}: renames and copies are not applied here; use run_command (git mv)")
        elif x.strip():
            hunk = None                        # prose around the diff
        i += 1
    if not files:
        raise PatchError("no file in the patch: it needs ---/+++ headers and @@ hunks (a unified diff)")
    for _, _, hunks in files:
        for _, h in hunks:                     # blank context lines picked up after the last real line
            while h and h[-1] == (" ", ""):
                h.pop()
    return files


def _find_block(lines: list, block: list, hint: int, used_to: int):
    """Where `block` starts in `lines`, at or after used_to: the place nearest the hint; exact first, then ignoring
    the ends' whitespace. (start, fuzzy) or None; ambiguous without a hint raises."""
    if not block:
        return (min(max(hint, used_to), len(lines)), False)
    for fuzzy, norm in ((False, lambda s: s), (True, lambda s: " ".join(s.split()))):
        b = [norm(x) for x in block]
        n = len(b)
        hits = [k for k in range(used_to, len(lines) - n + 1)
                if norm(lines[k]) == b[0] and [norm(y) for y in lines[k:k + n]] == b]
        if hits:
            if hint is None and len(hits) > 1:
                raise PatchError(f"its lines occur {len(hits)} times and the hunk has no line number: add context")
            return (min(hits, key=lambda k: abs(k - (hint or 0))), fuzzy)
    return None


def apply_hunks(text: str, hunks: list, name: str) -> tuple:
    """The new text, and notes (fuzz, offsets)."""
    ends_nl = text.endswith("\n") or text == ""
    lines = text.split("\n")
    if ends_nl:
        lines.pop() if lines and lines[-1] == "" else None
    out, at, notes, delta = [], 0, [], 0
    for k, (start, h) in enumerate(hunks, 1):
        old = [s.replace("\0nonl", "") for op, s in h if op in (" ", "-")]
        new = [s.replace("\0nonl", "") for op, s in h if op in (" ", "+")]
        hint = None if start is None else max(0, start - 1 + delta)
        if start == 0 and not old:
            hint = 0
        try:
            got = _find_block(lines, old, hint, at)
        except PatchError as e:
            raise PatchError(f"{name}, hunk {k}: {e}")
        if got is None:
            first = next((s for s in old if s.strip()), "")
            near = [i + 1 for i, x in enumerate(lines) if first and x.strip() == first.strip()][:5]
            raise PatchError(f"{name}, hunk {k}: its context and removed lines are not in the file"
                             + (f" (its first line is at line {', '.join(map(str, near))}: read the file again "
                                "and make the hunk match)" if near else " (read the file again)"))
        pos, fuzzy = got
        if fuzzy:
            notes.append(f"hunk {k} matched ignoring whitespace")
        elif hint is not None and pos != hint and old:
            notes.append(f"hunk {k} at line {pos + 1} (offset {pos - hint:+d})")
        if fuzzy:   # keep the file's own context lines; take the patch's only for added lines
            orig, merged, j = lines[pos:pos + len(old)], [], 0
            for op, s in h:
                s = s.replace("\0nonl", "")
                if op == " ":
                    merged.append(orig[j])
                    j += 1
                elif op == "-":
                    j += 1
                else:
                    merged.append(s)
            new = merged
        out += lines[at:pos] + new
        at = pos + len(old)
        delta += len(new) - len(old)
    out += lines[at:]
    last = [s for op, s in (hunks[-1][1] if hunks else []) if op in (" ", "+")]
    if last and last[-1].endswith("\0nonl") and at >= len(lines):
        ends_nl = False
    elif hunks and any(s.endswith("\0nonl") for op, s in hunks[-1][1] if op == "-") and at >= len(lines):
        ends_nl = True
    return "\n".join(out) + ("\n" if ends_nl and out else ""), notes


def plan_patch(base_path, patch: str) -> list:
    """[(Path, old_text | None, new_text | None, notes)]: every file of the patch worked out, nothing written.
    base_path(str) -> Path resolves a patch path."""
    out = {}
    for old_p, new_p, hunks in parse_patch(patch):
        if old_p is None and new_p is None:
            raise PatchError("a file with /dev/null on both sides")
        p = base_path(new_p if new_p is not None else old_p)
        if old_p is not None and new_p is not None and base_path(old_p) != p:
            raise PatchError(f"{old_p} -> {new_p}: renames are not applied here; use run_command (git mv)")
        if p in out:
            prev = out[p][2]
            if prev is None:
                raise PatchError(f"{p}: changed after the patch deletes it")
        else:
            if old_p is None:
                if p.exists():
                    raise PatchError(f"{p} already exists: a new file's patch (--- /dev/null) cannot overwrite it")
                prev = ""
            else:
                if not p.is_file():
                    raise PatchError(f"no file {p}")
                try:
                    prev = p.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    raise PatchError(f"{p} is not UTF-8 text")
        if new_p is None:
            if hunks:
                after, _ = apply_hunks(prev, hunks, str(p))
                if after.strip():
                    raise PatchError(f"{p}: deleted by the patch but its hunk does not remove all of it")
            out[p] = (p, out[p][1] if p in out else (None if old_p is None else prev), None, ["deleted"])
            continue
        if not hunks and old_p is not None:
            raise PatchError(f"{p}: no hunk")
        after, notes = apply_hunks(prev, hunks, str(p))
        orig = out[p][1] if p in out else (None if old_p is None else prev)
        out[p] = (p, orig, after, (out[p][3] if p in out else []) + notes)
    return list(out.values())


# ---- read_document: PDF (pdftotext), Word, Excel, PowerPoint and OpenDocument (their XML, no library)
DOC_EXT = (".pdf", ".docx", ".docm", ".xlsx", ".xlsm", ".pptx", ".odt", ".ods", ".odp", ".epub")
DOC_MAX = 60000


def _pages_wanted(spec, n: int) -> list:
    """'3', '2-5', '1,4,7-9' -> 0-based indexes within n; None or '' -> all."""
    if spec in (None, "", "all"):
        return list(range(n))
    out = []
    for part in str(spec).replace(" ", "").split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d*))?", part)
        if not m:
            raise ValueError(f"pages {spec!r}: use 3, 2-5 or 1,4,7-9")
        a = int(m.group(1))
        b = a if m.group(2) is None else (int(m.group(2)) if m.group(2) else n)
        out += [i - 1 for i in range(a, b + 1) if 1 <= i <= n]
    return sorted(set(out))


def _xml(z, name):
    import xml.etree.ElementTree as ET
    return ET.fromstring(z.read(name))


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _docx_parts(z) -> list:
    """Word: one part, its paragraphs and tables as text (headings marked with #, tables as | rows)."""
    root = _xml(z, "word/document.xml")
    out = []

    def para(p):
        t = []
        for e in p.iter():
            n = _local(e.tag)
            if n == "t" and e.text:
                t.append(e.text)
            elif n == "tab":
                t.append("\t")
            elif n in ("br", "cr"):
                t.append("\n")
        style = next((e.get(next((k for k in e.attrib if k.endswith("}val")), "")) for e in p.iter()
                      if _local(e.tag) == "pStyle"), "") or ""
        s = "".join(t)
        m = re.match(r"(?i)heading\s*(\d)|titolo\s*(\d)|title", style)
        if m and s.strip():
            s = "#" * int(m.group(1) or m.group(2) or 1) + " " + s
        elif any(_local(e.tag) == "numPr" for e in p.iter()) and s.strip():
            s = "- " + s
        return s

    def walk(el):
        for c in el:
            n = _local(c.tag)
            if n == "p":
                out.append(para(c))
            elif n == "tbl":
                for row in c.iter():
                    if _local(row.tag) == "tr":
                        cells = [" ".join(para(p) for p in cell.iter() if _local(p.tag) == "p").strip()
                                 for cell in row if _local(cell.tag) == "tc"]
                        out.append("| " + " | ".join(x.replace("\n", " ") for x in cells) + " |")
            elif n in ("body", "sdt", "sdtContent"):
                walk(c)
    walk(root)
    return [("document", "\n".join(out))]


def _xlsx_parts(z) -> list:
    """Excel: one part per sheet, its rows as tab-separated cells (shared strings resolved, formulas as their value)."""
    names = set(z.namelist())
    shared = []
    if "xl/sharedStrings.xml" in names:
        for si in _xml(z, "xl/sharedStrings.xml"):
            shared.append("".join(e.text or "" for e in si.iter() if _local(e.tag) == "t"))
    wb = _xml(z, "xl/workbook.xml")
    rels = {}
    if "xl/_rels/workbook.xml.rels" in names:
        for r in _xml(z, "xl/_rels/workbook.xml.rels"):
            t = r.get("Target", "")
            rels[r.get("Id")] = t.lstrip("/") if t.startswith("/") else "xl/" + t
    out = []
    for s in (e for e in wb.iter() if _local(e.tag) == "sheet"):
        rid = next((v for k, v in s.attrib.items() if k.endswith("}id")), None)
        part = rels.get(rid)
        if part not in names:
            continue
        rows = []
        for row in (e for e in _xml(z, part).iter() if _local(e.tag) == "row"):
            cells = {}
            for c in row:
                if _local(c.tag) != "c":
                    continue
                ref = re.match(r"([A-Z]+)", c.get("r", "")) if c.get("r") else None
                col = 0
                for ch in (ref.group(1) if ref else ""):
                    col = col * 26 + ord(ch) - 64
                col = col - 1 if ref else len(cells)
                v = next((e for e in c if _local(e.tag) == "v"), None)
                t = c.get("t")
                if t == "s" and v is not None:
                    val = shared[int(v.text)] if v.text and int(v.text) < len(shared) else ""
                elif t == "inlineStr":
                    val = "".join(e.text or "" for e in c.iter() if _local(e.tag) == "t")
                elif t == "b" and v is not None:
                    val = "TRUE" if v.text == "1" else "FALSE"
                else:
                    val = v.text if v is not None and v.text is not None else ""
                cells[col] = val.replace("\t", " ").replace("\n", " ")
            if cells:
                rows.append(f"{row.get('r', len(rows) + 1)}: " +
                            "\t".join(cells.get(i, "") for i in range(max(cells) + 1)))
        out.append((f"sheet {s.get('name')}", "\n".join(rows) or "(empty)"))
    return out


def _pptx_parts(z) -> list:
    slides = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                    key=lambda n: int(re.search(r"(\d+)", n.rsplit("/", 1)[1]).group(1)))
    out = []
    for i, n in enumerate(slides, 1):
        paras = []
        for p in (e for e in _xml(z, n).iter() if _local(e.tag) == "p"):
            s = "".join(e.text or "" for e in p.iter() if _local(e.tag) == "t")
            if s.strip():
                paras.append(s)
        notes = f"ppt/notesSlides/notesSlide{n.rsplit('slide', 1)[1]}"
        text = "\n".join(paras)
        if notes in z.namelist():
            nt = [("".join(e.text or "" for e in p.iter() if _local(e.tag) == "t"))
                  for p in _xml(z, notes).iter() if _local(p.tag) == "p"]
            nt = [x for x in nt if x.strip() and not x.strip().isdigit()]
            if nt:
                text += "\n[notes] " + " ".join(nt)
        out.append((f"slide {i}", text or "(no text)"))
    return out


def _odf_parts(z) -> list:
    root = _xml(z, "content.xml")
    out = []

    def text(e):
        s = [e.text or ""]
        for c in e:
            n = _local(c.tag)
            s.append("\t" if n == "tab" else "\n" if n == "line-break" else " " if n == "s" else text(c))
            s.append(c.tail or "")
        return "".join(s)
    sheets = [e for e in root.iter() if _local(e.tag) == "table" and e.get(next(
        (k for k in e.attrib if k.endswith("}name")), ""))]
    pages = [e for e in root.iter() if _local(e.tag) == "page"]
    if pages:
        for i, pg in enumerate(pages, 1):
            out.append((f"slide {i}", "\n".join(text(p) for p in pg.iter() if _local(p.tag) in ("p", "h")) or "(no text)"))
        return out
    if sheets and any(_local(e.tag) == "spreadsheet" for e in root.iter()):
        for t in sheets:
            name = next(v for k, v in t.attrib.items() if k.endswith("}name"))
            rows = []
            for r in (e for e in t.iter() if _local(e.tag) == "table-row"):
                cells = ["\n".join(text(p) for p in c if _local(p.tag) == "p")
                         for c in r if _local(c.tag) == "table-cell"]
                if any(x.strip() for x in cells):
                    rows.append("\t".join(x.replace("\n", " ") for x in cells).rstrip("\t"))
            out.append((f"sheet {name}", "\n".join(rows) or "(empty)"))
        return out
    lines = []
    for e in root.iter():
        n = _local(e.tag)
        if n == "h":
            lines.append("#" * int(next((v for k, v in e.attrib.items() if k.endswith("}outline-level")), "1"))
                         + " " + text(e))
        elif n == "p":
            lines.append(text(e))
    return [("document", "\n".join(lines))]


def _epub_parts(z) -> list:
    import html
    docs = sorted(n for n in z.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")))
    out = []
    for i, n in enumerate(docs, 1):
        raw = z.read(n).decode("utf-8", errors="replace")
        raw = re.sub(r"(?is)<(script|style|head)\b.*?</\1>", "", raw)
        raw = re.sub(r"(?i)<(br|/p|/h\d|/li|/div|/tr)\b[^>]*>", "\n", raw)
        t = html.unescape(re.sub(r"<[^>]+>", "", raw))
        t = re.sub(r"\n\s*\n+", "\n\n", t).strip()
        if t:
            out.append((f"part {i} ({n.rsplit('/', 1)[-1]})", t))
    return out


def _pdf_parts(p: Path) -> list:
    if not shutil.which("pdftotext"):
        raise RuntimeError("pdftotext is not installed (poppler-utils)")
    r = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(p), "-"], stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"pdftotext: {r.stderr.decode(errors='replace').strip()}")
    pages = r.stdout.decode("utf-8", errors="replace").split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    return [(f"page {i}", re.sub(r"[ \t]+\n", "\n", t).strip("\n") or "(no text: a scanned page? view_image "
             "reads a picture)") for i, t in enumerate(pages, 1)]


def document_parts(p: Path) -> list:
    """[(label, text)]: a document's pages, sheets or slides."""
    import zipfile
    ext = p.suffix.lower()
    if ext == ".pdf":
        return _pdf_parts(p)
    if ext not in DOC_EXT:
        raise ValueError(f"{ext or p.name}: read_document reads {', '.join(DOC_EXT)} (read_file reads text files)")
    try:
        z = zipfile.ZipFile(p)
    except zipfile.BadZipFile:
        raise ValueError(f"{p} is not a valid {ext} file (an older .doc/.xls/.ppt? convert it with "
                         "libreoffice --headless --convert-to)")
    with z:
        if ext in (".docx", ".docm"):
            return _docx_parts(z)
        if ext in (".xlsx", ".xlsm"):
            return _xlsx_parts(z)
        if ext == ".pptx":
            return _pptx_parts(z)
        if ext == ".epub":
            return _epub_parts(z)
        return _odf_parts(z)


def read_document(p: Path, pages=None, max_chars=None) -> str:
    try:
        parts = document_parts(p)
    except (ValueError, RuntimeError, KeyError, OSError) as e:
        return f"error: {e}"
    except Exception as e:                   # a malformed file's XML
        return f"error: could not read {p.name}: {type(e).__name__}: {e}"
    if not parts:
        return "(no text in the document)"
    try:
        want = _pages_wanted(pages, len(parts))
    except ValueError as e:
        return f"error: {e}"
    if not want:
        return f"error: pages {pages!r} is outside the document's {len(parts)} {parts[0][0].split()[0]}s"
    limit = max(1000, min(int(max_chars or DOC_MAX), 200000))
    kind = parts[0][0].split()[0]
    head = f"{p.name}: {len(parts)} {kind}{'s' if len(parts) != 1 else ''}" + (
        f", {kind}s {pages} shown" if pages not in (None, "", "all") else "")
    out, size = [head], len(head)
    single = len(parts) == 1 and parts[0][0] == "document"
    for k, i in enumerate(want):
        label, text = parts[i]
        block = text if single else f"\n=== {label} ===\n{text}"
        if size + len(block) > limit:
            room = limit - size
            nxt = want[k] + 1                         # 1-based: the part being cut
            if room > 200:
                out.append(block[:room] + " [...]")
                nxt += 1 if k + 1 < len(want) else 0
            out.append(f"\n[cut at {limit} characters: {kind} {nxt} onwards not shown; ask for pages, e.g. "
                       f"pages=\"{nxt}-{min(len(parts), nxt + 4)}\"]" if not single else
                       f"\n[cut at {limit} characters of {len(text)}: raise max_chars, or search it with python]")
            break
        out.append(block)
        size += len(block)
    return "\n".join(out)
