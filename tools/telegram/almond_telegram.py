#!/usr/bin/env python3
"""Almond on Telegram: a bot that chats with the models behind the router, from the phone.

  ./almond telegram                 (the router must answer, or it is started as ./almond does)

Setup: a bot from @BotFather (its token), then local/telegram.json (kept out of git):

  {"token": "123456:ABC...", "allowed_users": [111222333]}

With "allowed_users" empty the bot answers anyone with their Telegram id and nothing else, so you can read yours and
add it; with ids in it, everyone else is ignored (logged only).  Optional keys: "model" (the one to start with, as
-m), "agent" (true: the agent's tools on from the start), "cwd" (the agent's directory, default the home), "web"
(true: web_search / web_fetch for the agent), "index_sent_files" (true: every file sent to
the bot goes into the document search, local/doc-index.sqlite), "index_dirs" (folders kept in it, read again every
"index_every_min" minutes, 30, only the files that changed; either key lets the model search the documents, also with
the agent off), "tools" (the CLI's optional tools for the agent, as --tools: "all" or
"grep,glob,search_docs"; search_docs searches what /index indexed in the chat), "voice_replies" (true: a voice message is answered with a voice
note too, spoken by Piper (local/fetch.sh tts) or by Voxtral on the card when chosen (local/fetch.sh voxtral)), "mcp_config" (a file of MCP servers, Claude Desktop's format: their
tools for the agent, each call asking with buttons), "url" (the router, default http://127.0.0.1:8150), "api_key".

Nothing is exposed: the bot asks Telegram for updates (long polling) and talks to the router on 127.0.0.1.

In a chat:
  text                  a message (an answer streams by editing one message); a photo: with its caption, to a
                        -vision model; a file: saved in the agent's directory (telegram-files/), its path to the
                        model (a text file's content too, an image as a picture); the agent's send_file sends a
                        file back (images as photos)
  a voice message, an audio file or a round video: transcribed by whisper.cpp (local/fetch.sh whisper), the
                        transcript shown, then sent to the model as the message
  /index [DIR|drop DIR|files|forget FILE]
                        the document search: a folder in it (by meaning with EmbeddingGemma 2), out of it, the list
                        of folders or of files, one file out (kept on the disk between sessions)
  /voice [on|auto|off]  spoken answers: every one, the ones to a voice message ("voice_replies": true starts here), none
  /search QUESTION      the passages the document search finds, with their similarity
  /memory [rm N|clear]  the agent's notes (its memory tool), one or all deleted
  /new                  a new conversation (the current one stays in local/chats/)
  /model [NAME]         the models, or switch (the router loads it)
  /agent [on|off]       the agent's tools: files and commands in "cwd", each write, edit and command asks with
                        buttons (Yes / No / Always); off, the model only has schedule (reminders) and its answers
  /schedule [WHEN PROMPT | stop N|all]   as the CLI's: 30m, at 9:00, at 9:00 tomorrow, every 2h; alone, the list
  /compact [NOTE]       summarize the earlier conversation, keep the recent part (it also happens by itself at
                        85% of the context, or when a tool result would not fit, as in the CLI)
  /stop                 stop the answer
  /status               model, agent, context, scheduled tasks
Messages sent while it answers wait their turn.  Each chat is kept in local/chats/telegram-<chat id>.json, which
`./almond -c telegram-<chat id>` resumes on the terminal too.
"""
import base64
import json
import os
import queue
import sys
import threading
import tempfile
import time
import traceback
from types import SimpleNamespace
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cli"))
import almond_cli as A  # noqa: E402

ROOT = A.ROOT
CONF = Path(os.environ.get("ALMOND_TELEGRAM_CONF") or ROOT / "local" / "telegram.json")
LIMIT = 4000                                    # Telegram's 4096 per message, with room
EDIT_EVERY = 1.2                                # seconds between the edits of a streaming answer (Telegram's limits)

CHAT_PROMPT = """You are a helpful assistant the user reaches through Telegram, from the phone. Answer in the \
user's language, briefly; simple Markdown is shown formatted (bold, italic, `code`, lists, links), no tables. \
Date: {date}.
When the user asks for something later or repeatedly ("remind me in 30 minutes", "every morning at 8 tell me ..."), \
use the schedule tool: the prompt comes back to you as a turn marked [scheduled task N] and your answer reaches the \
user's phone; a reminder: tell the user plainly. Stop a repeating one with schedule_stop when asked. Your tools now: \
schedule and schedule_stop only (/agent on gives you files and commands)."""

SEND_FILE = A._tool(
    "send_file", "Send a file from this machine to the user's Telegram chat: an image (png, jpg, webp) arrives as a "
    "photo, anything else as a document (at most 50 MB). Use it when the user asks for a file, a chart, a log or "
    "something you generated; the caption is a short line about it.", path={"type": "string"},
    caption={"type": "string", "description": "a short line shown under the file", "optional": True})
TEXT_INLINE = 200_000                           # a sent text file up to this size goes into the message itself
TG_NOTE = """
You are reached through Telegram: the user reads you on the phone. Keep answers short; simple Markdown is shown \
formatted (bold, italic, `code`, code blocks, lists, links), no tables; the user \
approves each write, edit and command with buttons. Files the user sends are saved in the working directory \
(telegram-files/) and their path comes with the message; send_file sends one back to the phone.
Never run anything that asks for a password (sudo, pkexec, su, a polkit or keyring prompt): it waits on the \
computer's screen, which the user cannot reach from the phone, and the command hangs. When a step needs root, do \
the rest, then give the user the exact root commands in a code block to run at the computer."""


COMMANDS = [("new", "a new conversation"), ("model", "the models, or switch: /model NAME"),
            ("agent", "the agent's tools: /agent on|off"), ("schedule", "reminders and tasks: /schedule 30m PROMPT"),
            ("compact", "summarize the earlier conversation"), ("stop", "stop the answer"),
            ("index", "the document search: /index DIR | drop DIR | files | forget FILE"),
            ("search", "what the document search finds: /search QUESTION"),
            ("voice", "spoken answers: /voice on | auto (to voice messages) | off"),
            ("memory", "the agent's notes: /memory, /memory rm N, /memory clear"),
            ("status", "model, agent, context, scheduled tasks"), ("help", "the commands")]
DOCS_NOTE = ("\nThe user's own documents (the files they sent here and the folders they keep indexed) are searchable "
             "with search_docs: when a question may be answered by them (their contracts, bills, notes, manuals), "
             "search first and answer from the passages found, naming the file.")
COMMANDS_NOTE = ("\nThe user's own commands in this chat (typed by the user, not tools of yours): "
                 + ", ".join(f"/{c} ({w})" for c, w in COMMANDS) + ".")


def md_html(text: str) -> str:
    """The model's Markdown as Telegram's HTML: code blocks, `code`, **bold**, *italic* / _italic_, [links](url),
    # headings (bold), - bullets (•); the rest escaped.  A table's rows become bullets (Telegram has no tables)."""
    import html
    import re
    out, pos = [], 0
    for m in re.finditer(r"```[^\n]*\n(.*?)```", text, re.S):     # fenced blocks first: nothing inside is touched
        out.append(_md_inline(text[pos:m.start()]))
        out.append("<pre>" + html.escape(m.group(1).rstrip("\n")) + "</pre>")
        pos = m.end()
    out.append(_md_inline(text[pos:]))
    return "".join(out)


def _md_inline(t: str) -> str:
    import html
    import re
    codes = []

    def keep(m):
        codes.append("<code>" + html.escape(m.group(1)) + "</code>")
        return f"\x00{len(codes) - 1}\x00"
    t = re.sub(r"`([^`\n]+)`", keep, t)
    def fmt(line):
        line = html.escape(line, quote=False)
        line = re.sub(r"^#{1,6}\s+(.+)$", r"<b>\1</b>", line)
        line = re.sub(r"^(\s*)[-*]\s+", r"\1• ", line)
        line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
        line = re.sub(r"__(.+?)__", r"<b>\1</b>", line)
        line = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", line)
        line = re.sub(r"(?<![\w_])_(?!\s)(.+?)(?<!\s)_(?![\w_])", r"<i>\1</i>", line)
        line = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>', line)
        return line

    # a table (Telegram has none): its header and |---| rows go, each other row becomes a bullet, the first cell
    # in bold and the others after it separated by dashes, so it reads on a phone's width
    row = re.compile(r"^\s*\|.*\|\s*$")
    sep = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
    src = t.split("\n")
    lines = []
    i = 0
    while i < len(src):
        line = src[i]
        if row.match(line):
            j = i
            while j < len(src) and row.match(src[j]):
                j += 1
            block = src[i:j]
            if len(block) > 1 and sep.match(block[1]):
                block = block[2:]                              # the header and its rule
            for r in block:
                if sep.match(r):
                    continue
                cells = [c.strip() for c in r.strip().strip("|").split("|")]
                cells = [c for c in cells if c]
                if not cells:
                    continue
                first = re.sub(r"^\*\*(.+)\*\*$", r"\1", cells[0])
                lines.append("• <b>" + fmt(first) + "</b>" + "".join(" — " + fmt(c) for c in cells[1:]))
            i = j
            continue
        lines.append(fmt(line))
        i += 1
    t = "\n".join(lines)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], t)


def tool_html(name: str, brief: str, state: str | None, out: str = "", secs: float = 0.0) -> str:
    """A tool's message: its name, the command or path in monospace, then the state while it runs, or ✅ / ❌ with
    the time and the output's last lines in an expandable quote."""
    import html
    import re
    if state is None:
        code = re.search(r"\[exit code (-?\d+)\]\s*$", out or "")
        bad = (code and code.group(1) != "0") or (out or "").startswith(("error", "denied")) or "[timed out" in (out or "")
        state = f"{'❌' if bad else '✅'} {secs:.1f} s" + (f" · exit {code.group(1)}" if code and code.group(1) != "0" else "")
        body = re.sub(r"\n?\[exit code -?\d+\]\s*$", "", out or "").strip()
        lines = body.splitlines()
        tail = "\n".join(lines[-15:])
        if len(lines) > 15:
            tail = f"… ({len(lines) - 15} lines before)\n" + tail
        quote = f"\n<blockquote expandable>{html.escape(tail[-3000:])}</blockquote>" if tail else ""
    else:
        quote = ""
    blines = brief.splitlines()
    if len(blines) > 6:                         # a long script: its start, the whole in an expandable quote
        cmd = (f"\n<pre>{html.escape(chr(10).join(blines[:4]))}</pre><i>+{len(blines) - 4} lines</i>"
               f"\n<blockquote expandable><code>{html.escape(brief[:2500])}</code></blockquote>")
    else:
        cmd = f"\n<pre>{html.escape(brief[:1500])}</pre>" if brief else ""
    return f"⚙ <b>{html.escape(name)}</b> {state}{cmd}{quote}"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Bot:
    """The Bot API over HTTPS (stdlib only); ALMOND_TELEGRAM_API points it elsewhere (tests)."""

    def __init__(self, token: str):
        base = os.environ.get("ALMOND_TELEGRAM_API", "https://api.telegram.org")
        self.url, self.file_url = f"{base}/bot{token}/", f"{base}/file/bot{token}/"

    def call(self, method: str, http_timeout=30, **params):
        """One Bot API call; a dropped connection or a Telegram 5xx is tried again (4 times, 1-8 s apart), a 429
        waits the retry_after Telegram gives (at most 60 s); anything else raises RuntimeError."""
        data = json.dumps({k: v for k, v in params.items() if v is not None}).encode()
        for attempt in range(5):
            req = urllib.request.Request(self.url + method, data=data, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=http_timeout) as r:
                    out = json.loads(r.read())
            except urllib.error.HTTPError as e:
                try:
                    out = json.loads(e.read())
                except ValueError:
                    out = {"ok": False, "error_code": e.code, "description": f"HTTP {e.code}"}
            except (urllib.error.URLError, OSError, ValueError) as e:   # reset, timeout, a cut answer
                if attempt == 4 or method == "getUpdates":
                    raise RuntimeError(f"{method}: {e}")
                log(f"{method}: {e}; again in {2 ** attempt} s")
                time.sleep(2 ** attempt)
                continue
            if out.get("ok"):
                return out.get("result")
            code = out.get("error_code") or 0
            if code == 429 and attempt < 4:
                wait = min(60, int((out.get("parameters") or {}).get("retry_after") or 3))
                log(f"{method}: too many requests, waiting {wait} s")
                time.sleep(wait)
                continue
            if code >= 500 and attempt < 4:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"{method}: {out.get('description')}")
        raise RuntimeError(f"{method}: no answer from Telegram")

    def send(self, chat, text: str, buttons=None, quiet=False, md=False) -> int | None:
        """text in as many messages as it takes; the last one's id (the buttons go on it).  md: the model's Markdown
        shown formatted (Telegram's HTML; plain text again if Telegram refuses it)."""
        mid = None
        parts = split(text or "…")
        for i, p in enumerate(parts):
            markup = {"inline_keyboard": buttons} if buttons and i == len(parts) - 1 else None
            kw = dict(chat_id=chat, reply_markup=markup, disable_notification=quiet or None,
                      link_preview_options={"is_disabled": True})
            try:
                mid = self.call("sendMessage", text=md_html(p) if md else p, parse_mode="HTML" if md else None,
                                **kw)["message_id"]
            except RuntimeError:
                if not md:
                    raise
                mid = self.call("sendMessage", text=p, **kw)["message_id"]
        return mid

    def edit(self, chat, mid, text: str, buttons=None, md=False):
        kw = dict(chat_id=chat, message_id=mid, link_preview_options={"is_disabled": True},
                  reply_markup={"inline_keyboard": buttons} if buttons is not None else None)
        for formatted in ((True, False) if md else (False,)):
            try:
                self.call("editMessageText", text=(md_html(text) if formatted else text)[:LIMIT] or "…",
                          parse_mode="HTML" if formatted else None, **kw)
                return
            except RuntimeError as e:
                if "not modified" in str(e):
                    return
                if not formatted:
                    raise

    def send_html(self, chat, text: str, quiet=False) -> int | None:
        """Our own HTML (tool lines); plain text if Telegram refuses it."""
        try:
            return self.call("sendMessage", chat_id=chat, text=text[:LIMIT], parse_mode="HTML",
                             disable_notification=quiet or None, link_preview_options={"is_disabled": True})["message_id"]
        except RuntimeError:
            import re
            return self.send(chat, re.sub(r"<[^>]+>", "", text), quiet=quiet)

    def edit_html(self, chat, mid, text: str):
        try:
            self.call("editMessageText", chat_id=chat, message_id=mid, text=text[:LIMIT], parse_mode="HTML",
                      link_preview_options={"is_disabled": True})
        except RuntimeError as e:
            if "not modified" not in str(e):
                import re
                try:
                    self.edit(chat, mid, re.sub(r"<[^>]+>", "", text))
                except RuntimeError:
                    pass

    def upload(self, chat, path: Path, caption: str = "") -> None:
        """A file to the chat: an image as a photo (Telegram's 10 MB), anything else as a document (50 MB)."""
        data = path.read_bytes()
        photo = path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") and len(data) <= 10 * 2**20
        method, field = ("sendPhoto", "photo") if photo else ("sendDocument", "document")
        boundary = "almond" + os.urandom(12).hex()
        parts = []
        for k, v in (("chat_id", str(chat)), ("caption", caption[:1000])):
            if v:
                parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        name = path.name.replace('"', "")
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{name}"\r\n'
                     f"Content-Type: application/octet-stream\r\n\r\n".encode() + data + b"\r\n")
        body = b"".join(parts) + f"--{boundary}--\r\n".encode()
        req = urllib.request.Request(self.url + method, data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            out = json.loads(e.read() or b"{}")
        if not out.get("ok"):
            raise RuntimeError(f"{method}: {out.get('description')}")

    def send_voice(self, chat, data: bytes) -> None:
        """An OGG/Opus voice message (Telegram's voice notes)."""
        boundary = "almond" + os.urandom(12).hex()
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="chat_id"\r\n\r\n{chat}\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="voice"; filename="answer.ogg"\r\n'
                f"Content-Type: audio/ogg\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(self.url + "sendVoice", data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            out = json.loads(e.read() or b"{}")
        if not out.get("ok"):
            raise RuntimeError(f"sendVoice: {out.get('description')}")

    def download(self, file_id: str) -> bytes:
        path = self.call("getFile", file_id=file_id)["file_path"]
        with urllib.request.urlopen(self.file_url + path, timeout=60) as r:
            return r.read()


def split(text: str) -> list:
    """Telegram's message size: at paragraph or line ends where it can."""
    out = []
    while len(text) > LIMIT:
        cut = max(text.rfind("\n\n", 0, LIMIT), text.rfind("\n", 0, LIMIT))
        cut = cut if cut > LIMIT // 2 else LIMIT
        out.append(text[:cut])
        text = text[cut:].lstrip("\n")
    return out + [text]


def docs_on(conf: dict) -> bool:
    """The search in the user's documents: "index_sent_files" or "index_dirs" in local/telegram.json."""
    return bool(conf.get("index_sent_files") or conf.get("index_dirs"))


def index_in_background(folders: list, note=None):
    """Index (again) each folder in the shared local/doc-index.sqlite on a thread of its own: only the files that
    changed are read, and each one is searchable as soon as it is written."""
    def go():
        idx = A.AX.doc_index()
        for d in folders:
            d = Path(os.path.expanduser(str(d))).resolve()
            if not d.is_dir():
                log(f"index: no folder {d}")
                continue
            t0 = time.time()
            try:
                if idx.embedder is not None and idx.missing_vectors(d):
                    idx.forget_unvectored(d)
                r = idx.add(d)
            except Exception as e:              # one folder's trouble must not stop the bot
                log(f"index {d}: {e}")
                continue
            if r["read"] or r["removed"]:
                log(f"index {d}: {r['files']} files ({r['read']} read, {r['removed']} gone) in {time.time() - t0:.0f} s")
            if note:
                note(d, r, time.time() - t0)
    threading.Thread(target=go, daemon=True, name="almond-index").start()


class TgAgent(A.Agent):
    """The CLI's agent with the asking on Telegram: buttons for y / n / always, the questions as messages, the
    task list and the schedule per chat."""

    def __init__(self, chat, yes=False, web=False, extra=()):
        super().__init__(yes, web, extra)
        self.chat = chat

    def allow(self, name: str, what: str, outside: bool = False) -> bool:
        if not outside and (self.yes or name in self.always):
            return True
        opts = [("Yes", "y"), ("No", "n")] + ([] if outside else [("Always", "a")])
        a = self.chat.ask_buttons(f"{what} - allow?" + (f" (outside {self.root})" if outside else ""), opts)
        if a == "a":
            self.always.add(name)
        return a in ("y", "a")

    def ask_free(self) -> bool:
        return False                            # (free_gpu: the CLI's; the bot never unloads the model)

    def t_ask_user(self, question, options=None):
        opts = [str(o) for o in (options or []) if str(o).strip()][:9]
        a = self.chat.ask_buttons("? " + question, [(o[:60], f"o{i}") for i, o in enumerate(opts)], free_text=True)
        if a and a.startswith("o") and a[1:].isdigit() and int(a[1:]) < len(opts):
            a = opts[int(a[1:])]
        return f"the user answered: {a}" if a else "the user gave no answer"

    def t_todo_write(self, items):
        out = super().t_todo_write(items)
        self.chat.bot.send(self.chat.id, A.todo_text(A.TODO, color=False), quiet=True)
        return out

    def tools(self) -> list:
        return super().tools() + [SEND_FILE]

    def t_send_file(self, path, caption=""):
        p = self.path(path)
        if not self.inside(p) and not self.allow("send_file", f"send {p} (outside {self.root})", True):
            return "denied by the user"
        if not p.is_file():
            return f"error: {p} is not a file"
        if p.stat().st_size > 50 * 2**20:
            return f"error: {p.stat().st_size} bytes, over Telegram's 50 MB for a bot"
        self.chat.bot.upload(self.chat.id, p, caption or "")
        return f"sent {p.name} ({p.stat().st_size} bytes) to the user's chat"

    def t_schedule(self, when, prompt):
        return self.chat.schedule_tool(when, prompt)

    def t_schedule_stop(self, id=""):
        return self.chat.schedule_stop_tool(id)


class Chat:
    """One Telegram chat: its conversation, model, agent, scheduled tasks, and a worker that takes its messages one
    at a time."""
    # the CLI's context arithmetic, as it is (they read messages, model, ctx_used and wire())
    est_tokens, token_rate = A.Chat.est_tokens, A.Chat.token_rate
    _chars = staticmethod(A.Chat._chars)
    should_compact, tail_start = A.Chat.should_compact, A.Chat.tail_start

    def __init__(self, bot: Bot, cid: int, conf: dict, models: list):
        self.bot, self.id, self.conf = bot, cid, conf
        self.api = A.Api(conf.get("url", "http://127.0.0.1:8150"), conf.get("api_key", ""))
        self.messages, self.ctx_used, self.date = [], 0, time.strftime("%Y-%m-%d")
        self.model = pick(models, conf.get("model"))
        self.agent = None
        self.sched = A.Schedule()
        self.sched.notify = lambda: self.inbox.put(("tick", None))
        self.inbox = queue.Queue()
        self.waiting = None                     # (Event, answer box, message id, free_text) while a question waits
        self.stopped = False
        # spoken answers: "auto" a voice message gets a voice note back, "on" every answer, "off" none (/voice)
        self.voice_mode = "auto" if conf.get("voice_replies") else "off"
        self.file = A.CHATS / f"telegram-{cid}.json"
        self.load()
        if conf.get("agent") and self.agent is None:
            self.set_agent(True)
        threading.Thread(target=self.work, daemon=True).start()

    # ---- state on disk (the CLI's format: ./almond -c telegram-<id> resumes it)
    def load(self):
        try:
            d = json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.messages, self.ctx_used = d.get("messages") or [], d.get("ctx_used") or 0
        self.date = d.get("date") or self.date
        if d.get("agent"):
            self.set_agent(True, d.get("cwd"))

    def save(self):
        if not self.messages:
            return
        A.CHATS.mkdir(parents=True, exist_ok=True)
        data = {"model": self.model["id"], "level": None, "sampling": {}, "system": None,
                "cwd": str(self.agent.root if self.agent else self.cwd()), "ctx_used": self.ctx_used,
                "agent": bool(self.agent), "web": bool(self.agent and self.agent.web), "date": self.date,
                "messages": self.messages}
        self.file.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    def cwd(self) -> Path:
        return Path(os.path.expanduser(self.conf.get("cwd") or "~")).resolve()

    def set_agent(self, on: bool, cwd: str | None = None):
        if on:
            self.agent = TgAgent(self, yes=bool(self.conf.get("yes")), web=bool(self.conf.get("web")),
                                 extra=A.tools_arg(self.conf.get("tools"))
                                 | ({"search_docs"} if docs_on(self.conf) else set()))
            self.agent.root = Path(cwd).resolve() if cwd and Path(cwd).is_dir() else self.cwd()
        else:
            self.agent = None

    # ---- the worker
    def work(self):
        while True:
            kind, v = self.inbox.get()
            try:
                if kind == "tick":
                    for t in self.sched.due():
                        rep = f", every {A.fmt_secs(t['every'])}" if t["every"] else ""
                        self.bot.send(self.id, f"⏰ scheduled task {t['id']}{rep}", quiet=True)
                        self.turn(f"[scheduled task {t['id']}{rep}, {time.strftime('%H:%M')}] {t['prompt']}")
                elif kind == "text":
                    if v.startswith("/"):
                        self.command(v)
                    else:
                        n = len(self.messages)
                        self.turn(v)
                        if getattr(self, "voice_mode", "off") == "on":
                            self.speak_answer(n)
                elif kind == "photo":
                    self.keep_sent("photo.jpg", base64.b64decode(v[1].split(",", 1)[1]))
                    self.turn(v[0], images=[v[1]])
                elif kind == "document":
                    self.document(*v)
                elif kind == "voice":
                    self.voice(*v)
            except Exception as e:              # one bad turn must not end the chat's worker
                log(f"chat {self.id}: {e}\n{traceback.format_exc()}")
                try:
                    self.bot.send(self.id, f"error: {e}")
                except Exception:
                    pass

    def ask_buttons(self, text: str, options: list, free_text=False) -> str | None:
        """A question with buttons; the worker waits (an hour at most) for a tap, or a typed answer if free_text."""
        ev, box = threading.Event(), {}
        mid = self.bot.send(self.id, text, buttons=[[{"text": t, "callback_data": d} for t, d in options]]
                            if options else None)
        self.waiting = (ev, box, mid, free_text)
        try:
            ev.wait(3600)
        finally:
            self.waiting = None
        a = box.get("a")
        label = next((t for t, d in options if d == a), a)
        try:
            self.bot.edit(self.id, mid, f"{text}\n→ {label if label else 'no answer'}", buttons=[])
        except RuntimeError:
            pass
        return a

    def answer(self, a: str) -> bool:
        """A tap or a typed answer for the question that waits; False when none waits."""
        w = self.waiting
        if not w:
            return False
        w[1]["a"] = a
        w[0].set()
        return True

    def hear(self, media: dict) -> str | None:
        """A voice message's transcript (shown in the chat), None when there is none."""
        if (media.get("file_size") or 0) > 20 * 2**20:
            self.bot.send(self.id, "over 20 MB, the most a bot can download from Telegram")
            return None
        data = self.bot.download(media["file_id"])
        with tempfile.TemporaryDirectory(prefix="almond-tg-") as d:
            f = Path(d) / (Path(media.get("file_name") or "voice.ogg").name)
            f.write_bytes(data)
            try:
                text, _ = A.transcribe(self.api, f)
            except Exception as e:
                self.bot.send(self.id, f"the audio could not be transcribed: {e} (local/fetch.sh whisper, ./build.sh)")
                return None
        if not text.strip():
            self.bot.send(self.id, "🎤 (no speech heard)", quiet=True)
            return None
        self.bot.send(self.id, f"🎤 {text}", quiet=True)
        return text

    def voice_answer(self, media: dict):
        """A voice message while a question waits: its transcript is the answer (it would wait behind the question)."""
        text = self.hear(media)
        if text and self.waiting:
            self.answer(text)

    def keep_sent(self, name: str, data: bytes):
        """"index_sent_files": a photo or a voice message kept in telegram-files/ and put into the document search
        (found by meaning with the embedding model's encoder), as a document is."""
        if not self.conf.get("index_sent_files"):
            return
        d = (self.agent.root if self.agent else self.cwd()) / "telegram-files"
        d.mkdir(parents=True, exist_ok=True)
        dest = d / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
        dest.write_bytes(data)
        index_in_background([d])

    def voice(self, media: dict, caption: str):
        """A voice message, an audio file or a round video: transcribed by whisper.cpp (A.transcribe: here on the CPU,
        else the server's /v1/audio/transcriptions), the transcript shown, then a turn with it."""
        if (media.get("file_size") or 0) > 20 * 2**20:
            self.bot.send(self.id, "over 20 MB, the most a bot can download from Telegram")
            return
        data = self.bot.download(media["file_id"])
        self.keep_sent(Path(media.get("file_name") or "voice.ogg").name, data)
        with tempfile.TemporaryDirectory(prefix="almond-tg-") as d:
            f = Path(d) / (Path(media.get("file_name") or "voice.ogg").name)
            f.write_bytes(data)
            try:
                text, _ = A.transcribe(self.api, f)
            except Exception as e:              # no whisper here nor on the server, audio ffmpeg cannot read
                self.bot.send(self.id, f"the audio could not be transcribed: {e} (local/fetch.sh whisper, ./build.sh)")
                return
        if not text.strip():
            self.bot.send(self.id, "🎤 (no speech heard)", quiet=True)
            return
        self.bot.send(self.id, f"🎤 {text}", quiet=True)
        n = len(self.messages)
        self.turn((caption + "\n" if caption else "") + f"[voice message, transcribed]\n{text}")
        if getattr(self, "voice_mode", "off") in ("auto", "on"):
            self.speak_answer(n)

    def speak_answer(self, n: int):
        """The answer written since message n, as a voice note after the text (the voice of its language)."""
        answer = next((A.text_of(m.get("content")) for m in reversed(self.messages[n:])
                       if m.get("role") == "assistant" and A.text_of(m.get("content")).strip()), "")
        if answer:
            try:
                self.bot.send_voice(self.id, A.speak(self.api, answer, "opus"))
            except Exception as e:              # no Piper here nor on the server, or nothing to say: the text stays
                log(f"chat {self.id}: voice reply: {e}")

    def document(self, doc: dict, caption: str):
        """A file sent to the chat: saved in the working directory's telegram-files/, then a turn with its path; a
        text file's content goes in the message too, an image goes to the model as a picture."""
        name = Path(doc.get("file_name") or f"file-{doc.get('file_unique_id', 'x')}").name
        if (doc.get("file_size") or 0) > 20 * 2**20:
            self.bot.send(self.id, f"{name}: over 20 MB, the most a bot can download from Telegram")
            return
        data = self.bot.download(doc["file_id"])
        d = (self.agent.root if self.agent else self.cwd()) / "telegram-files"
        d.mkdir(parents=True, exist_ok=True)
        dest = d / name
        if dest.exists():
            dest = d / f"{dest.stem}-{time.strftime('%Y%m%d-%H%M%S')}{dest.suffix}"
        dest.write_bytes(data)
        if self.conf.get("index_sent_files"):   # in the document search from now on (its own thread)
            index_in_background([d], note=lambda _d, r, t: self.bot.send(
                self.id, f"📚 {dest.name}: in the document search ({r['files']} files in {d.name}/, {t:.0f} s)",
                quiet=True) if r["read"] else None)
        mime = doc.get("mime_type") or ""
        note = f"[The user sent a file, saved as {dest} ({len(data)} bytes{', ' + mime if mime else ''})]"
        images = []
        if mime.startswith("image/") or dest.suffix.lower() in A.IMAGE_TYPES:
            images = ["data:" + (mime or A.IMAGE_TYPES.get(dest.suffix.lower(), "image/png")) + ";base64,"
                      + base64.b64encode(data).decode()]
        elif len(data) <= TEXT_INLINE:
            try:
                note += f"\n[Its content]\n{data.decode('utf-8')}\n[End of the file]"
            except UnicodeDecodeError:
                pass
        if not self.agent and not images and "[Its content]" not in note:
            note += " (the agent is off: /agent on lets the model open it)"
        self.turn((caption + "\n" if caption else "") + note, images=images or None)

    # ---- a turn
    def tools(self) -> list:
        if self.agent:
            return self.agent.tools()
        return ([t for t in A.TOOLS if t["function"]["name"] in ("schedule", "schedule_stop")]
                + (A.AX.tool_list({"search_docs"}) if docs_on(self.conf) else []))

    def wire(self) -> list:
        if self.agent:
            text = (A.AGENT_PROMPT.format(os=A.agent_os(), cwd=self.agent.root, date=self.date)
                    + (A.AGENT_WEB_PROMPT if self.agent.web else "") + TG_NOTE + COMMANDS_NOTE)
        else:
            text = CHAT_PROMPT.format(date=self.date) + COMMANDS_NOTE
        if docs_on(self.conf):
            text += DOCS_NOTE
        return [{"role": "system", "content": text}] + [dict(m) for m in self.messages]

    def turn(self, text: str, images=None):
        content = [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": u}} for u in images] \
            if images else text
        if self.messages and self.should_compact(self.est_tokens([{"role": "user", "content": content}])):
            self.compact("the conversation fills the context, before a new user turn")
        self.messages.append({"role": "user", "content": content})
        # no agent: a bare one only for schedule / schedule_stop, and search_docs when the documents are on
        tools = self.agent or TgAgent(self, extra={"search_docs"} if docs_on(self.conf) else ())
        for _ in range(A.AGENT_STEPS):
            calls = self.reply()
            if calls is None:                   # (a user message with no answer goes; tool results stay)
                if self.messages and self.messages[-1].get("role") == "user":
                    self.messages.pop()
                self.save()
                return
            if not calls or self.stopped:
                break
            results = []
            for c in calls:
                try:
                    args = json.loads(c["arguments"] or "{}")
                except ValueError:
                    args = {}
                brief = str(args.get("command") or args.get("path") or args.get("query") or args.get("url")
                            or args.get("when") or args.get("id") or "")
                shown = c["name"] not in ("todo_write", "ask_user", "schedule")   # (they show themselves)
                tmid, t0 = None, time.time()
                if shown:
                    tmid = self.bot.send_html(self.id, tool_html(c["name"], brief, "⏳ running…"), quiet=True)
                if not self.agent and c["name"] not in ("schedule", "schedule_stop") and not (
                        c["name"] == "search_docs" and docs_on(self.conf)):
                    out = f"error: no tool {c['name']} (the agent is off: /agent on)"
                else:
                    out = tools.run(c)
                if tmid:
                    self.bot.edit_html(self.id, tmid, tool_html(c["name"], brief, None, out, time.time() - t0))
                results.append({"role": "tool", "tool_call_id": c["id"], "content": out})
            if self.should_compact(self.est_tokens(results), hard=True):
                self.compact("a tool result does not leave room for the answer")
            self.messages += results
        self.save()

    def reply(self):
        """One answer streamed into one message (edited as it grows); its tool calls, None on an error."""
        body = {"model": self.model["id"], "stream": True, "messages": self.wire(), "tools": self.tools()}
        content, reasoning, calls, end = [], [], {}, None
        mid, last, shown, self.stopped, t0 = None, 0.0, "", False, time.time()
        try:
            self.bot.call("sendChatAction", chat_id=self.id, action="typing")
        except RuntimeError:
            pass
        try:
            for kind, v in self.api.stream(body):
                if self.stopped:
                    try:
                        self.api.live.close()
                    except Exception:
                        pass
                    break
                if kind == "content":
                    content.append(v)
                elif kind == "reasoning":
                    reasoning.append(v)
                elif kind == "tool":
                    c = calls.setdefault(v.get("index", len(calls)), {"id": None, "name": "", "arguments": ""})
                    fn = v.get("function") or {}
                    c["id"] = v.get("id") or c["id"]
                    c["name"] += fn.get("name") or ""
                    c["arguments"] += fn.get("arguments") or ""
                elif kind == "end":
                    end = v
                now = time.time()
                text = "".join(content).strip()
                # the answer: its text with a ▍ while it grows; only thinking so far: how long, every few seconds
                if now - last >= (EDIT_EVERY if text else 3.0):
                    view = text[-LIMIT:] + " ▍" if text else (f"💭 thinking… {now - t0:.0f} s" if reasoning else "")
                    if view.strip(" ▍") and view != shown:
                        try:                    # a live edit that fails is skipped: the final one shows it all
                            if mid is None:
                                mid = self.bot.send(self.id, view)
                            else:
                                self.bot.edit(self.id, mid, view)
                        except RuntimeError as e:
                            log(f"chat {self.id}: live edit: {e}")
                        shown, last = view, now
        except (RuntimeError, OSError, A.http.client.HTTPException) as e:
            self.bot.send(self.id, f"error: {e}")
            return None
        text = "".join(content).strip() + (" [stopped]" if self.stopped else "")
        if text:
            parts = split(text)
            if mid is None:
                self.bot.send(self.id, text, md=True)
            else:
                self.bot.edit(self.id, mid, parts[0], md=True)
                for p in parts[1:]:
                    self.bot.send(self.id, p, md=True)
        elif mid is not None:                   # only thinking, then a tool call: the placeholder goes
            try:
                self.bot.call("deleteMessage", chat_id=self.id, message_id=mid)
            except RuntimeError:
                self.bot.edit(self.id, mid, "…")
        msg = {"role": "assistant", "content": "".join(content)}
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        calls = [dict(c, id=c["id"] or f"call_{i}") for i, c in sorted(calls.items())] if not self.stopped else []
        if calls:
            msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
        self.messages.append(msg)
        if end and end.get("usage"):
            u = end["usage"]
            self.ctx_used = (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)
        return calls

    def compact(self, reason: str = "") -> bool:
        """As the CLI's /compact: the model's summary of the conversation, then the summary plus the recent tail; the
        full history kept in local/chats/compacted/.  The phone gets a line before and after."""
        if len(self.messages) < 2:
            self.bot.send(self.id, "nothing to compact")
            return False
        before, used, tail = len(self.messages), self.ctx_used, self.tail_start()
        mid = self.bot.send(self.id, f"🗜 compacting the conversation ({reason}) …", quiet=True)
        hist = self.wire()
        if hist and hist[-1].get("tool_calls"):   # a call still waiting for its results: in the tail, not summarized
            hist = hist[:-1]
        body = {"model": self.model["id"], "stream": True, "tools": self.tools(), "max_tokens": A.COMPACT_SUMMARY_MAX,
                "messages": hist + [{"role": "user", "content": A.COMPACT_PROMPT + (f"\n\nWhy now: {reason}" if reason else "")}]}
        summary, t0 = [], time.time()
        try:
            for kind, v in self.api.stream(body):
                if kind == "content":
                    summary.append(v)
                elif kind == "tool":
                    break
        except (RuntimeError, OSError, A.http.client.HTTPException) as e:
            self.bot.edit(self.id, mid, f"🗜 compaction failed: {e}; the conversation is as it was")
            return False
        text = "".join(summary).strip()
        if not text:
            self.bot.edit(self.id, mid, "🗜 compaction: the summary was empty; the conversation is as it was")
            return False
        rate = self.token_rate()
        self.save()
        keep = A.CHATS / "compacted"
        keep.mkdir(parents=True, exist_ok=True)
        if self.file.exists():
            (keep / f"{self.file.stem}-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(
                self.file.read_text(encoding="utf-8"), encoding="utf-8")
        extra = ("\n[Your task list so far:\n" + A.todo_text(A.TODO, color=False) + "]") if A.TODO and self.agent else ""
        self.messages = [{"role": "user", "content": A.COMPACT_HEAD + text + A.COMPACT_TAIL + extra}] + self.messages[tail:]
        self.ctx_used = self.est_tokens(self.wire(), rate)
        self.save()
        self.bot.edit(self.id, mid, f"🗜 compacted in {time.time() - t0:.0f} s: {before} messages, ~{used} tokens → "
                                    f"the summary + {before - tail} recent messages, ~{self.ctx_used} tokens")
        return True

    # ---- schedule (the tools and /schedule)
    def schedule_tool(self, when, prompt):
        try:
            t = self.sched.add_when(when, prompt)
        except ValueError as e:
            return f"error: {e}; nothing scheduled"
        self.bot.send(self.id, sched_line(self.sched, t), quiet=True)
        return (f"scheduled task {t['id']}: first at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t['at']))}"
                + (f", then every {A.fmt_secs(t['every'])}" if t["every"] else "") + "\n" + self.sched.plain())

    def schedule_stop_tool(self, id=""):
        gone = self.sched.stop(str(id).strip()) if str(id).strip() else []
        return (f"stopped: {', '.join(str(x['id']) for x in gone) or 'none'}\n" if str(id).strip() else "") \
            + self.sched.plain()

    # ---- commands
    def command(self, line: str):
        cmd, _, arg = line[1:].partition(" ")
        cmd, arg = cmd.split("@")[0].lower(), arg.strip()
        send = lambda t: self.bot.send(self.id, t)
        if cmd in ("start", "help"):
            send(__doc__.split("In a chat:")[1].split("Messages sent")[0].strip("\n"))
        elif cmd in ("new", "clear"):
            self.save()
            old = self.file
            if old.exists():
                old.rename(old.with_name(f"telegram-{self.id}-{time.strftime('%Y%m%d-%H%M%S')}.json"))
            self.messages, self.ctx_used, self.date = [], 0, time.strftime("%Y-%m-%d")
            A.TODO.clear()
            send("a new conversation")
        elif cmd == "model":
            models = self.api.get("/v1/models").get("data") or []
            if not arg:
                send("\n".join(("● " if m["id"] == self.model["id"] else "  ") + m["id"]
                               + f" ({(m.get('status') or {}).get('value', '?')})" for m in models))
                return
            m = pick(models, arg, strict=True)
            if not m:
                send(f"no model {arg}")
                return
            send(f"loading {m['id']} …")
            t0 = time.time()
            self.api.post("/models/load", {"model": m["id"]})
            self.model = m
            send(f"{m['id']} loaded in {time.time() - t0:.0f} s")
        elif cmd == "agent":
            if arg in ("on", "off"):
                self.set_agent(arg == "on", str(self.agent.root) if self.agent else None)
            send(f"agent {'on in ' + str(self.agent.root) + ' (each write, edit and command asks)' if self.agent else 'off'}")
        elif cmd == "schedule":
            if not arg:
                send(self.sched.plain())
            elif arg.split()[0] == "stop":
                gone = self.sched.stop(arg[4:].strip())
                send(f"stopped: {', '.join(str(x['id']) for x in gone) or 'none'}")
            else:
                try:
                    send(sched_line(self.sched, self.sched.add(arg)))
                except ValueError as e:
                    send(f"{e}\n/schedule 30m PROMPT · at 9:00 PROMPT · at 9:00 tomorrow PROMPT · every 2h PROMPT")
        elif cmd == "compact":
            self.compact(arg or "asked by the user")
        elif cmd == "stop":
            send("nothing to stop")             # (a running answer is stopped from the poller: see Bridge)
        elif cmd == "index":
            idx = A.AX.doc_index()
            words = arg.split(maxsplit=1)
            if words[:1] == ["drop"] and len(words) == 2:
                send(f"{words[1]}: {idx.drop(Path(os.path.expanduser(words[1])))} files left out of the search")
            elif words[:1] == ["files"]:
                rows = idx.files(words[1] if len(words) == 2 else None)
                send("\n".join(f"{Path(p).name} ({n} passages) {p}" for p, n, _ in rows[:80])
                     + (f"\n… {len(rows) - 80} more" if len(rows) > 80 else "") if rows else "no files")
            elif words[:1] == ["forget"] and len(words) == 2:
                send(f"{words[1]}: " + ("out of the search (the file itself is not touched)" if idx.forget(words[1])
                                        else "not in the search"))
            elif arg:
                d = Path(os.path.expanduser(arg)).resolve()
                if not d.is_dir():
                    send(f"no folder {d}")
                    return
                send(f"indexing {d} … ({'by meaning' if idx.embedder else 'by words: local/fetch.sh embedding adds meaning'})")
                index_in_background([d], note=lambda d, r, t: send(
                    f"📚 {d}: {r['files']} files ({r['read']} read, {r['unchanged']} unchanged, {r['removed']} gone) "
                    f"in {t:.0f} s" + ("" if docs_on(self.conf) else
                                       "\n(the model searches it once \"index_sent_files\" or \"index_dirs\" is in "
                                       "local/telegram.json)")))
            else:
                roots = idx.roots()
                send("\n".join(f"{r} ({n} files, {time.strftime('%Y-%m-%d %H:%M', time.localtime(t))})"
                               for r, n, t in roots) or "nothing indexed: /index DIR")
        elif cmd == "voice":
            if arg in ("on", "off", "auto"):
                self.voice_mode = arg
            send({"on": "🔊 every answer comes as a voice note too", "auto": "🔊 a voice message is answered with a "
                  "voice note too", "off": "🔇 answers in writing only"}[getattr(self, "voice_mode", "off")]
                 + " (/voice on | auto | off)")
        elif cmd == "search":
            if not arg:
                send("/search QUESTION: the passages the document search finds")
                return
            A.AX.search_docs(arg, 5, None, show=lambda lines: send("\n".join(lines)))
        elif cmd == "memory":
            root = self.agent.root if self.agent else self.cwd()
            if arg.startswith(("rm ", "del ")):
                for n in sorted((int(x) for x in arg.split()[1:] if x.isdigit()), reverse=True):
                    A.AX.memory(root, "remove", n=n)
            elif arg == "clear" and A.AX.memory_file(root).is_file():
                A.AX.memory_file(root).unlink()
            send(A.AX.memory(root, "read") + "\n(/memory rm N, /memory clear)")
        elif cmd == "status":
            n = sum(1 for m in self.messages if m.get("role") == "user")
            send(f"model {self.model['id']}\nagent {'on in ' + str(self.agent.root) if self.agent else 'off'}\n"
                 f"{n} turns, context {self.ctx_used} / {self.model.get('max_context') or '?'}\n{self.sched.plain()}")
        else:
            send(f"no command /{cmd} (/help)")


def sched_line(s, t) -> str:
    rep = f" · every {A.fmt_secs(t['every'])}" if t["every"] else ""
    return f"{'↻' if t['every'] else '◷'} task {t['id']} · {s.when(t)} (in {A.fmt_in(t['at'] - time.time())}){rep}"


def pick(models: list, name: str | None, strict=False):
    """A model by the CLI's names (qwen27, glm, deepseek, ... : almond_cli's Chat.find), else by its id's start."""
    if name:
        m = A.Chat.find(SimpleNamespace(models=models), name)
        if m:
            return m
        n = name.lower()
        hits = [m for m in models if m["id"].lower() == n] or [m for m in models if m["id"].lower().startswith(n)] \
            or [m for m in models if n in m["id"].lower()]
        if len(hits) >= 1 and (len(hits) == 1 or not strict):
            return hits[0]
        if strict:
            return None
    return next((m for m in models if (m.get("status") or {}).get("value") == "loaded"), None) \
        or next((m for m in models if m.get("default")), None) or models[0]


class Bridge:
    def __init__(self, conf: dict):
        self.conf, self.bot = conf, Bot(conf["token"])
        self.allowed = {int(x) for x in conf.get("allowed_users") or []}
        self.chats: dict[int, Chat] = {}
        self.api = A.Api(conf.get("url", "http://127.0.0.1:8150"), conf.get("api_key", ""))

    def chat(self, cid: int) -> Chat:
        if cid not in self.chats:
            self.chats[cid] = Chat(self.bot, cid, self.conf, self.api.get("/v1/models").get("data") or [])
        return self.chats[cid]

    def run(self):
        me = self.bot.call("getMe")
        try:                                    # the / menu in the chat
            self.bot.call("setMyCommands", commands=[{"command": c, "description": w} for c, w in COMMANDS])
        except RuntimeError as e:
            log(f"setMyCommands: {e}")
        log(f"@{me.get('username')} ready; allowed users: {sorted(self.allowed) or 'none yet (answers with the id)'}")
        dirs = self.conf.get("index_dirs") or []
        if dirs:                                # kept up to date: now, then every index_every_min minutes
            every = max(5.0, float(self.conf.get("index_every_min") or 30)) * 60

            def keep():
                while True:
                    index_in_background(dirs)
                    time.sleep(every)
            threading.Thread(target=keep, daemon=True, name="almond-index-every").start()
            log(f"document search: {', '.join(map(str, dirs))}, again every {every / 60:.0f} min")
        offset = None
        while True:
            try:
                ups = self.bot.call("getUpdates", http_timeout=70, timeout=50, offset=offset,
                                    allowed_updates=["message", "callback_query"])
            except (RuntimeError, OSError) as e:
                log(f"getUpdates: {e}")
                time.sleep(5)
                continue
            for u in ups or []:
                offset = u["update_id"] + 1
                try:
                    self.update(u)
                except Exception as e:
                    log(f"update {u.get('update_id')}: {e}\n{traceback.format_exc()}")

    def update(self, u: dict):
        if "callback_query" in u:
            q = u["callback_query"]
            uid, cid = q["from"]["id"], q["message"]["chat"]["id"]
            try:
                self.bot.call("answerCallbackQuery", callback_query_id=q["id"])
            except RuntimeError:
                pass
            if uid in self.allowed and cid in self.chats:
                self.chats[cid].answer(q.get("data") or "")
            return
        m = u.get("message") or {}
        uid, cid = (m.get("from") or {}).get("id"), (m.get("chat") or {}).get("id")
        if uid is None or cid is None:
            return
        if uid not in self.allowed:
            log(f"ignored a message from {uid} ({(m.get('from') or {}).get('username')})")
            if not self.allowed:                # setup: tell them their id, nothing else
                self.bot.send(cid, f"Your Telegram id is {uid}: add it to \"allowed_users\" in local/telegram.json "
                                   "and start the bot again.")
            return
        c = self.chat(cid)
        text = m.get("text") or m.get("caption") or ""
        if text.split("@")[0].strip() == "/stop":
            c.stopped = True                    # the worker's stream sees it at its next piece
            if c.waiting:
                c.answer("n")
            return
        if c.waiting and c.waiting[3] and text and not text.startswith("/"):
            c.answer(text)                      # a typed answer to ask_user
            return
        media = m.get("voice") or m.get("audio") or m.get("video_note")
        if media and c.waiting and c.waiting[3]:
            threading.Thread(target=c.voice_answer, args=(media,), daemon=True).start()   # spoken answer to ask_user
            return
        if media:
            c.inbox.put(("voice", (media, text)))
        elif m.get("document") and (m["document"].get("mime_type") or "").startswith("audio/"):
            c.inbox.put(("voice", (m["document"], text)))
        elif m.get("document"):
            c.inbox.put(("document", (m["document"], text)))
        elif m.get("photo"):
            data = self.bot.download(m["photo"][-1]["file_id"])
            url = "data:image/jpeg;base64," + base64.b64encode(data).decode()
            c.inbox.put(("photo", (text or "What is in this image?", url)))
        elif text:
            if c.waiting and not c.waiting[3]:
                self.bot.send(cid, "(waiting for the buttons above: your message comes after)", quiet=True)
            c.inbox.put(("text", text))


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="./almond telegram", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", help="the model to start with (over local/telegram.json's \"model\")")
    ap.add_argument("--agent", action="store_true", help="the agent's tools on from the start")
    ap.add_argument("--yes", action="store_true",
                    help="with --agent: no buttons before a write, an edit or a command (a path outside cwd still asks)")
    ap.add_argument("--cwd", help="the agent's directory (default: \"cwd\" in the file, else the home)")
    ap.add_argument("--web", action="store_true", help="web_search / web_fetch for the agent")
    a = ap.parse_args()
    try:
        conf = json.loads(CONF.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"almond telegram: {CONF}: {e}\n\n{__doc__}", file=sys.stderr)
        return 1
    for k, v in (("model", a.model), ("cwd", a.cwd)):
        if v:
            conf[k] = v
    for k in ("agent", "yes", "web"):
        if getattr(a, k):
            conf[k] = True
    try:
        A.tools_arg(conf.get("tools"))          # a wrong name stops the start, not the first /agent on
    except ValueError as e:
        print(f"almond telegram: \"tools\": {e}", file=sys.stderr)
        return 1
    if not conf.get("token"):
        print(f"almond telegram: no \"token\" in {CONF}", file=sys.stderr)
        return 1
    if conf.get("mcp_config"):                  # the MCP servers' tools for the agent (each call asks with buttons)
        try:
            print(f"almond telegram: {A.mcp_start(conf['mcp_config'])}", flush=True)
        except RuntimeError as e:
            print(f"almond telegram: mcp_config: {e}", file=sys.stderr)
            return 1
    api = A.Api(conf.get("url", "http://127.0.0.1:8150"), conf.get("api_key", ""))
    if not api.up():
        if conf.get("url", "").split(":")[-1].split("/")[0] not in ("", "8150") and conf.get("url"):
            print(f"almond telegram: nothing answers at {conf['url']}", file=sys.stderr)
            return 1
        A.start_router(api, api.port)
    if conf.get("model"):                       # the chosen model loaded now, not at the first message
        models = api.get("/v1/models").get("data") or []
        m = pick(models, conf["model"], strict=True)
        if not m:
            print(f"almond telegram: no model {conf['model']!r}; there are: " + ", ".join(x["id"] for x in models),
                  file=sys.stderr)
            return 1
        conf["model"] = m["id"]
        if (m.get("status") or {}).get("value") != "loaded":
            log(f"loading {m['id']} ...")
            try:
                api.post("/models/load", {"model": m["id"]})
            except RuntimeError as e:
                print(f"almond telegram: {m['id']} did not load: {e} (local/router.log)", file=sys.stderr)
                return 1
            log(f"{m['id']} loaded")
    A.JOBS.enabled = False                      # background jobs need the terminal's chat: they run in the foreground
    try:
        Bridge(conf).run()
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
