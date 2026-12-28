"""tools/cli/cmd_display.py - shell command summarization, tool call labels, and syntax-colored rendering."""
import json
import re


def cmd_rows(command: str, rows: int, width: int) -> str:
    """The start of a command that fills at most `rows` screen rows of `width` (a long line wraps over several)."""
    out, left = [], rows
    for line in command.splitlines():
        need = max(1, -(-len(line) // width))
        if need > left:
            if left:
                out.append(line[:left * width - 1].rstrip() + "…")
            break
        out.append(line)
        left -= need
    return "\n".join(out)


TOOL_LABELS = {
    "read_file": "Read", "write_file": "Write", "edit_file": "Edit", "edit_files": "Edit",
    "apply_patch": "Patch", "list_dir": "List", "grep": "Search", "glob": "Find",
    "run_command": "Bash", "web_search": "WebSearch", "web_fetch": "Fetch",
    "view_image": "View", "read_document": "ReadDoc", "python": "Python",
    "subagent": "Agent", "git": "Git", "symbols": "Symbols", "search_docs": "SearchDocs",
    "memory": "Memory", "recall": "Recall", "schedule": "Schedule", "schedule_stop": "Schedule",
    "job_output": "Job", "job_stop": "Job", "jobs": "Jobs", "hand_back": "HandBack",
    "todo_write": "Checklist",
}


def _short_arg_val(s: str, limit: int = 80) -> str:
    s = " ".join(s.strip().split())
    return s if len(s) <= limit else s[:max(10, limit - 1)].rstrip() + "…"


def _strip_shell_prefix(part: str) -> list[str]:
    words = part.split()
    while words and (re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0])
                     or words[0] in ("sudo", "env", "nohup", "time", "exec", "(")):
        words = words[1:]
    return words


def cmd_summary(command: str) -> tuple[str, str]:
    """Classify a shell command into a modern CLI (Verb, detail) pair (Claude Code / agy / dsh style).

    Handles `sed -n 50,60p file` as Read (not Edit!), `grep`/`rg` as Search, `find`/`fd` as Find,
    `pytest`/`manage.py test` as Test, `git`/`docker` directly, etc.
    """
    text = (command or "").strip()
    if not text:
        return "Bash", ""
    funcs = dict(re.findall(r"(\w+)\s*\(\)\s*\{(.*?)\}", text, re.S))
    cleaned = re.sub(r"(?:function\s+)?\w+\s*\(\)\s*\{.*?\}\s*;?", ";", text, flags=re.S)
    parts = [p.strip() for p in re.split(r"\s*(?:&&|;|\|\||\n)\s*", cleaned) if p.strip()]
    best: tuple[str, str] | None = None
    fallback: tuple[str, str] | None = None
    for part in parts:
        head_part = re.split(r"\s*\|\s*", part, maxsplit=1)[0].strip()
        words = _strip_shell_prefix(head_part)
        if not words or words[0] in ("cd", "pushd", "set", "export", "source", "."):
            continue
        prog = words[0].rsplit("/", 1)[-1]
        if prog in funcs:
            cand = cmd_summary(funcs[prog])
        elif prog == "cat" and re.search(r"cat\s*>+\s*(\S+)\s*<<", part):
            tgt = re.search(r"cat\s*>+\s*(\S+)", part).group(1).rsplit("/", 1)[-1]
            cand = ("Write", tgt)
        elif prog == "sed":
            flags = [w for w in words[1:] if w.startswith("-")]
            is_inplace = any(w == "--in-place" or w.startswith("-i") or ("i" in w[1:] and not w.startswith("--"))
                             for w in flags)
            non_flags = [w for w in words[1:] if not w.startswith("-")]
            rng = ""
            file_arg = ""
            for w in non_flags:
                m = re.fullmatch(r"(\d+)(?:,(\d+))?p", w.strip("'\""))
                if m and not rng:
                    rng = f"{m.group(1)}-{m.group(2)}" if m.group(2) else m.group(1)
                elif "/" in w or "." in w:
                    file_arg = w.strip("'\"").rsplit("/", 1)[-1]
            if is_inplace:
                cand = ("Edit", file_arg or _short_arg_val(" ".join(words[1:]), 60))
            elif rng or (any(w == "-n" or w.startswith("-n") for w in flags) and file_arg):
                cand = ("Read", f"{file_arg}:{rng}" if (file_arg and rng) else (file_arg or _short_arg_val(head_part, 60)))
            else:
                cand = ("Read", file_arg) if file_arg and not any("s/" in w for w in non_flags) else ("Bash", _short_arg_val(head_part, 64))
        elif prog in ("grep", "rg", "ag"):
            args_ = words[1:]
            pat, target, skip = "", "", False
            for a_ in args_:
                if skip:
                    skip = False
                    continue
                if a_ in ("-e", "-f", "--include", "--exclude", "--glob", "-g", "-t", "-A", "-B", "-C", "-m"):
                    if a_ == "-e" and not pat:
                        continue
                    skip = True
                    continue
                if a_.startswith("-"):
                    continue
                if not pat:
                    pat = a_.strip("'\"")
                elif not target:
                    target = a_.strip("'\"")
            if pat and target:
                cand = ("Search", f'"{pat}" in {target}')
            elif pat:
                cand = ("Search", f'"{pat}"')
            else:
                cand = ("Search", _short_arg_val(" ".join(args_), 60))
        elif prog in ("find", "fd"):
            cand = ("Find", _short_arg_val(" ".join(words[1:]), 64))
        elif prog in ("cat", "head", "tail", "less"):
            non_flags = [w for w in words[1:] if not w.startswith("-") and not w.isdigit()]
            tgt = non_flags[-1].strip("'\"").rsplit("/", 1)[-1] if non_flags else ""
            cand = ("Read", tgt or _short_arg_val(" ".join(words[1:]), 60))
        elif prog in ("ls", "tree"):
            non_flags = [w for w in words[1:] if not w.startswith("-")]
            cand = ("List", non_flags[-1] if non_flags else ".")
        elif prog == "rm":
            cand = ("Delete", _short_arg_val(" ".join(w for w in words[1:] if not w.startswith("-")), 60))
        elif prog == "git":
            cand = ("Git", _short_arg_val(" ".join(words[1:]), 64))
        elif prog in ("pytest", "ctest") or ("manage.py" in part and " test" in part) or ("unittest" in part):
            cand = ("Test", _short_arg_val(head_part, 64))
        elif prog in ("docker", "podman"):
            cand = ("Docker", "querying db (psql)" if "psql" in part else _short_arg_val(" ".join(words[1:]), 64))
        elif prog in ("curl", "wget"):
            cand = ("Fetch", _short_arg_val(" ".join(words[1:]), 64))
        elif prog in ("python", "python3"):
            cand = ("Run", _short_arg_val(" ".join(words), 64))
        elif prog in ("make", "cmake", "ninja", "cargo", "go"):
            cand = ("Build", _short_arg_val(" ".join(words), 64))
        else:
            cand = ("Bash", _short_arg_val(head_part, 64))
        if prog not in ("echo", "printf", "true", ":", "sleep", "printenv", "date"):
            best = cand
            break
        if fallback is None:
            fallback = cand
    return best or fallback or ("Bash", _short_arg_val(text, 64))


def format_tool_call(name: str, args) -> tuple[str, str]:
    """Return a clean modern CLI (Verb, detail) tuple for any tool call."""
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except ValueError:
            return TOOL_LABELS.get(name, name), _short_arg_val(args, 72)
    a = args if isinstance(args, dict) else {}
    if name == "run_command":
        return cmd_summary(str(a.get("command") or ""))
    label = TOOL_LABELS.get(name, name)
    if name == "todo_write":
        items = a.get("items")
        if isinstance(items, list) and items:
            dict_items = [x for x in items if isinstance(x, dict)]
            if dict_items:
                done = sum(1 for x in dict_items if x.get("status") == "completed")
                cur = next((str(x.get("content") or "") for x in dict_items if x.get("status") == "in_progress"), "")
                total = len(dict_items)
                if cur:
                    return label, f"{done}/{total} · {_short_arg_val(cur, 64)}"
                if done == total:
                    return label, f"{done}/{total} completed"
                return label, f"{done}/{total}"
        return label, ""
    if name in ("read_file", "write_file", "edit_file", "view_image", "read_document", "list_dir"):
        p = str(a.get("path") or "")
        return label, p
    if name == "edit_files":
        edits = a.get("edits") or []
        if isinstance(edits, list) and edits:
            first = str(edits[0].get("path") or "")
            return label, f"{first} (+{len(edits) - 1} more)" if len(edits) > 1 else first
    if name == "grep":
        pat, p = str(a.get("pattern") or ""), str(a.get("path") or "")
        return label, f'"{pat}" in {p}' if (pat and p) else (f'"{pat}"' if pat else p)
    if name == "glob":
        return label, str(a.get("pattern") or a.get("path") or "")
    if name == "web_search":
        q = a.get("query") or ""
        if not q and isinstance(a.get("queries"), list) and a["queries"]:
            qs = a["queries"]
            q = f'{qs[0]}' + (f" (+{len(qs) - 1} more)" if len(qs) > 1 else "")
        extra = f" [top {a['fetch_top']}]" if a.get("fetch_top") else ""
        return label, f'"{q}"{extra}'
    if name == "web_fetch":
        u = _short_arg_val(str(a.get("url") or ""), 64)
        q = a.get("query")
        return label, f'{u} · "{_short_arg_val(str(q), 28)}"' if q else u
    if name == "subagent":
        return label, _short_arg_val(str(a.get("task") or ""), 72)
    if name == "hand_back":
        return label, _short_arg_val(str(a.get("reason") or ""), 72)
    if name == "git":
        return label, _short_arg_val(str(a.get("args") or ""), 72)
    if name == "symbols":
        return label, _short_arg_val(str(a.get("name") or a.get("path") or a.get("action") or ""), 72)
    for k in ("query", "url", "id", "pattern", "args", "task", "code", "action", "path"):
        if a.get(k) not in (None, ""):
            return label, _short_arg_val(str(a[k]), 72)
    return label, ""


def cmd_what(command: str) -> str:
    """What a shell command does, in a few words (kept for compatibility)."""
    verb, det = cmd_summary(command)
    return f"{verb} {det}".strip() if det else verb


SHELL_TOKEN = re.compile(r"""(?P<str>'[^']*'?|"(?:\\.|[^"\\])*"?)|(?P<var>\$\{[^}]*\}?|\$\(|\$[A-Za-z_0-9?#@*!]+)"""
                         r"""|(?P<op>&&|\|\||[0-9]?>>?&?[0-9]?|<<-?|<|\||;|\(|\)|\n)|(?P<flag>(?<![^\s])--?[A-Za-z0-9][\w-]*=?)"""
                         r"""|(?P<sp>[ \t]+)|(?P<word>[^\s'"$|;&<>()]+|.)""")
SHELL_STYLE = {"str": "\x1b[32m", "var": "\x1b[35m", "op": "\x1b[1m\x1b[33m", "flag": "\x1b[36m", "prog": "\x1b[1m\x1b[34m",
               "word": "", "sp": ""}


def shell_write(r, command: str):
    """A shell command through a Render (md off) with its parts coloured: the programs, options, strings, variables
    and the operators between commands."""
    base, at_cmd = r.base, True
    for m in SHELL_TOKEN.finditer(command):
        kind, tok = m.lastgroup, m.group()
        if kind == "word" and at_cmd and not re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tok):
            kind, at_cmd = "prog", tok in ("sudo", "env", "time", "nohup", "exec", "then", "do", "else", "if",
                                           "while", "until", "!")
        elif kind == "op":
            at_cmd = tok in ("&&", "||", "|", ";", "(", "\n") or tok == "$("
        elif kind == "var" and tok == "$(":
            at_cmd = True
        elif kind not in ("sp",):
            at_cmd = at_cmd and kind == "word" and "=" in tok
        r.base = SHELL_STYLE[kind] or base         # the coloured parts at full strength, the rest dim
        r.write(tok)
    r.base = base
