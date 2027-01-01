#!/usr/bin/env python3
"""Almond's API server (serve/server.py) in front of Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
on native almond-engine (build-hip-fused/almond-engine --mistral).

Translates Mistral InstructTokenizerV15 wire format to Almond's OutputParser conventions:
- Stop token: </s> (id 2).
- Reasoning effort: low, high (default), max -> [MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS].
- Thinking: [THINK]...[/THINK] -> <think>...</think>.
- Tool calls: [TOOL_CALLS]NAME[ARGS]{...} -> <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>.
- Images: [IMG] (id 10) expanded into N image tokens (+ [IMG_BREAK] / [IMG_END] if Pixtral 2D grid).
"""
import base64
import contextlib
import hashlib
import io
import json
import os
import re
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

ALMOND = Path(os.environ.get("ALMOND_HOME") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(ALMOND))
sys.path.insert(0, str(ALMOND / "tools" / "common"))

from serve import frontend as F  # noqa: E402
from serve import server as S  # noqa: E402

EOS_ID = 2               # </s>
INST_ID = 3              # [INST] (prompt-only user delimiter)
TOOL_RESULTS_ID = 7      # [TOOL_RESULTS] (prompt-only tool result start)
TOOL_RESULTS_END_ID = 8  # [/TOOL_RESULTS] (prompt-only tool result end)
IMG_ID = 10              # [IMG]
IMG_BREAK_ID = 12        # [IMG_BREAK]
IMG_END_ID = 13          # [IMG_END]

THINK_OPEN = "[THINK]"
THINK_CLOSE = "[/THINK]"
TOOL_CALLS = "[TOOL_CALLS]"
ARGS_TAG = "[ARGS]"
EOS_STR = "</s>"

S.IM_END = EOS_STR
S.REASONING_CLOSE = "\n" + THINK_CLOSE + "\n\n"
S.REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n" + THINK_CLOSE + "\n\n"
_svc_init = S.Service.__init__


def _svc_init_mistral(self, *a, **k):
    _svc_init(self, *a, **k)
    # Stop if the model emits EOS or any prompt-only turn/tool-result control delimiter (as server.py does for
    # <|user|> / <|observation|>), preventing hallucinated [TOOL_RESULTS] or [INST] turns from leaking into output.
    self.stop_ids = {EOS_ID, INST_ID, TOOL_RESULTS_ID, TOOL_RESULTS_END_ID}
    self.effort_end = False


S.Service.__init__ = _svc_init_mistral

# ---- reasoning effort: Mistral v15 supports low / high / max
LEVELS = ("low", "high", "max")
ALIASES = {
    "none": "low", "off": "low", "disabled": "low", "false": "low", "no_think": "low",
    "minimal": "low", "medium": "high", "auto": "high", "default": "high",
    "xhigh": "max", "maximum": "max",
}


def effort_kwargs(value) -> dict:
    if value is None or value == "":
        return {}
    if value is False:
        return {"reasoning_effort": "low"}
    key = ALIASES.get(str(value).strip().lower(), str(value).strip().lower())
    if key not in LEVELS:
        raise ValueError(f"unknown reasoning effort {value!r}: use {', '.join(LEVELS)}")
    return {"reasoning_effort": key}


def budget_effort(tokens) -> dict:
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n < 2048 else "high" if n < 16384 else "max"}


for mod in (F, S):
    if hasattr(mod, "effort_kwargs"):
        mod.effort_kwargs = effort_kwargs
    if hasattr(mod, "budget_effort"):
        mod.budget_effort = budget_effort

S.REASONING_LEVELS = [
    ["low", "Low", "concise thinking"],
    ["high", "High", "thorough thinking (default)"],
    ["max", "Max", "maximum reasoning depth"],
]
S.REASONING_DEFAULT = "high"

_render = F.ChatTemplate.render


def _render_mistral(self, messages, tools=None, add_generation_prompt=True, **kwargs):
    off = kwargs.pop("enable_thinking", True) is False
    level = kwargs.pop("reasoning_effort", None)
    if off:
        level = "low"
    elif level is None:
        level = "high"
    else:
        level = ALIASES.get(str(level).strip().lower(), str(level).strip().lower())
        if level not in LEVELS:
            level = "high"
    kwargs["reasoning_effort"] = level
    if tools:
        norm_tools = []
        for t in tools:
            if isinstance(t, dict) and isinstance(t.get("function"), dict):
                fn = t["function"]
                norm_tools.append({
                    "type": "function",
                    "function": {
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters") or fn.get("input_schema") or {},
                    },
                })
            elif isinstance(t, dict):
                norm_tools.append({
                    "type": "function",
                    "function": {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters") or t.get("input_schema") or {},
                    },
                })
        tools = norm_tools
    msgs = []
    for m in messages:
        m = dict(m)
        c = m.get("content")
        if m.get("role") == "assistant" and isinstance(c, str) and "<think>" in c and "</think>" in c:
            a, _, rest = c.partition("<think>")
            think, _, after = rest.partition("</think>")
            m["reasoning_content"] = think.strip()
            m["content"] = (a + after).strip()
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                tc.setdefault("id", "")
                calls.append(tc)
            m["tool_calls"] = calls
        if m.get("role") == "tool":
            m.setdefault("tool_call_id", "")
        msgs.append(m)
    return _render(self, msgs, tools, add_generation_prompt, **kwargs)


F.ChatTemplate.render = _render_mistral


# ---- images: native MMI1 (almond-engine --mistral --mmproj) or SVE1 fallback
_MMI1_MAX_SIZE = 1540
_MMI1_FACTOR = 28  # patch 14 * spatial merge 2


def _mmi1_target_grid(h: int, w: int) -> tuple[int, int]:
    ratio = max(h / _MMI1_MAX_SIZE, w / _MMI1_MAX_SIZE)
    if ratio > 1.0:
        w = max(round(w / ratio), 1)
        h = max(round(h / ratio), 1)
    return (w - 1) // _MMI1_FACTOR + 1, (h - 1) // _MMI1_FACTOR + 1


def _read_image_bytes(src: str) -> bytes:
    if src.startswith("data:"):
        _, _, b64 = src.partition(",")
        return base64.b64decode(b64)
    return Path(src).read_bytes()


class MistralMMI1Vision:
    """Lightweight server-side MMI1 picture packer for almond-engine --mistral (--mmproj)."""

    def __init__(self, vcfg: dict, **_kw):
        self.dir = Path(tempfile.mkdtemp(prefix="almond-mmi1-"))
        self.on_demand = False
        self.max_tokens = int(vcfg.get("max_tokens") or 3080)
        self._meta: dict[str, tuple[int, int, int, int]] = {}  # path -> (w, h, nx, ny)
        self._starts: list[int] = []
        # Eagerly import PIL and register all image plugins so PyInstaller onefile builds never lazy-load them later.
        from PIL import Image as _Image, ImageOps as _ImageOps  # noqa: F401
        _Image.init()

    def active(self):
        return contextlib.nullcontext(self)

    def encode(self, src: str) -> tuple[str, int]:
        from PIL import Image, ImageOps
        raw = _read_image_bytes(src)
        digest = hashlib.sha256(raw).hexdigest()[:32]
        out_path = self.dir / f"{digest}.mmi1raw"
        if str(out_path) in self._meta and out_path.is_file():
            w, h, nx, ny = self._meta[str(out_path)]
            return str(out_path), ny * (nx + 1)
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                if im.mode != "RGBA":
                    im = im.convert("RGBA")
                bg = Image.new("RGBA", im.size, "WHITE")
                bg.paste(im, (0, 0), im)
                im = bg.convert("RGB")
            w, h = im.size
            rgb = im.tobytes()
        nx, ny = _mmi1_target_grid(h, w)
        out_path.write_bytes(rgb)
        self._meta[str(out_path)] = (w, h, nx, ny)
        return str(out_path), ny * (nx + 1)

    def close(self):
        pass

    def shutdown(self):
        pass


_orig_vision_cls = S.Vision


def _mistral_vision_factory(vcfg, *a, **k):
    if isinstance(vcfg, dict) and vcfg.get("mode") == "mmi1":
        return MistralMMI1Vision(vcfg)
    return _orig_vision_cls(vcfg, *a, **k)


_mistral_vision_factory.download = _orig_vision_cls.download
S.Vision = _mistral_vision_factory

_orig_engine_args = S.engine_args


def _mistral_engine_args(cfg: dict) -> list[str]:
    if (cfg.get("vision") or {}).get("mode") == "mmi1":
        c2 = dict(cfg)
        c2.pop("vision", None)
        return _orig_engine_args(c2)
    return _orig_engine_args(cfg)


S.engine_args = _mistral_engine_args

_mmi1_tl = threading.local()


def mistral_expand_image_tokens(self, ids, encoded):
    if isinstance(self.vision, MistralMMI1Vision):
        out, starts, k = [], [], 0
        for t in ids:
            if t == IMG_ID:
                if k == len(encoded):
                    raise ValueError("the prompt and its images do not match")
                p = encoded[k][0]
                _, _, nx, ny = self.vision._meta[p]
                starts.append(len(out))
                span = ([IMG_ID] * nx + [IMG_BREAK_ID]) * ny
                span[-1] = IMG_END_ID
                out.extend(span)
                k += 1
            else:
                out.append(t)
        if k != len(encoded):
            raise ValueError("the prompt and its images do not match")
        _mmi1_tl.starts = starts
        _mmi1_tl.vision = self.vision
        return out
    out, k = [], 0
    for t in ids:
        if t == IMG_ID:
            if k == len(encoded):
                raise ValueError("the prompt and its images do not match")
            n_tok = encoded[k][1]
            out += [IMG_ID] * n_tok
            k += 1
        else:
            out.append(t)
    if k != len(encoded):
        raise ValueError("the prompt and its images do not match")
    return out


S.Service.expand_image_tokens = mistral_expand_image_tokens

_orig_write_temporary = S.write_temporary


def _mistral_write_temporary(combined, paths):
    v = getattr(_mmi1_tl, "vision", None)
    starts = getattr(_mmi1_tl, "starts", None)
    if v is not None and starts is not None and paths and str(paths[0]).endswith(".mmi1raw"):
        with open(combined, "wb") as f:
            f.write(struct.pack("<4si", b"MMI1", len(paths)))
            for p, st in zip(paths, starts):
                w, h, _, _ = v._meta[str(p)]
                f.write(struct.pack("<qii", int(st), int(w), int(h)))
                f.write(Path(p).read_bytes())
        return
    return _orig_write_temporary(combined, paths)


S.write_temporary = _mistral_write_temporary


# ---- output rewriter: [THINK]...[/THINK] and [TOOL_CALLS]NAME[ARGS]{...} -> Almond format
def _param(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


_VALID_TOOL_NAME = re.compile(r"^[A-Za-z0-9_.:-]+$")


def _translate_call(name: str, args_text: str) -> str:
    name = name.strip()
    args_text = args_text.strip()
    try:
        obj = json.loads(args_text) if args_text else {}
    except ValueError:
        return f"<tool_call>\n<function={name}>\n<parameter=raw>\n{args_text}\n</parameter>\n</function>\n</tool_call>"
    if not isinstance(obj, dict):
        obj = {"value": obj}
    params = "".join(f"<parameter={k}>\n{_param(v)}\n</parameter>\n" for k, v in obj.items())
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


class MistralRewriter:
    """Rewrites Mistral v15 [THINK]/[/THINK] and [TOOL_CALLS]NAME[ARGS]{json} into Almond OutputParser tags."""

    def __init__(self, parser=None, stream_tools: bool = False):
        self.hold = ""
        self.mode = "text"   # "think", "text", "call_name", "call_args"
        self.call_name = ""
        self.call_args = ""
        self.saw_args = False
        self._in_str = False
        self._esc = False
        self._scall = None
        self._args_started = False
        self.stream_tools = bool(stream_tools)
        self.parser = parser
        self.reasoning = parser is not None and getattr(parser, "state", "content") == "reasoning"
        # Mistral v15 always starts output with [THINK] (or directly text if no thinking)
        self.started = False

    def _reset_call(self):
        self.call_name = ""
        self.call_args = ""
        self.saw_args = False
        self._in_str = False
        self._esc = False
        self._scall = None
        self._args_started = False

    @staticmethod
    def _emit_text(items, s: str):
        if s:
            items.append(("text", s))

    def _append_args(self, text: str, items=None):
        self.call_args += text
        for ch in text:
            if self._in_str:
                if self._esc:
                    self._esc = False
                elif ch == "\\":
                    self._esc = True
                elif ch == '"':
                    self._in_str = False
            elif ch == '"':
                self._in_str = True
        if items is not None and self._scall is not None and text:
            if not self._args_started:
                trimmed = text.lstrip()
                if trimmed:
                    self._args_started = True
                    items.append(("event", F.Event("tool_args", trimmed, call=self._scall)))
            else:
                items.append(("event", F.Event("tool_args", text, call=self._scall)))

    def _leave_reasoning(self, items):
        if self.reasoning:
            self._emit_text(items, "</think>\n\n")
            self.reasoning = False

    def _flush_call(self, items):
        if self._scall is not None:
            args_s = self.call_args.strip()
            try:
                obj = json.loads(args_s) if args_s else {}
            except ValueError:
                # Truncated JSON: leave incomplete without emitting final tool_call (matches server.py #211).
                self._reset_call()
                return
            if not isinstance(obj, dict):
                obj = {"value": obj}
            call = F.ToolCall(name=self._scall.name, arguments=obj, id=self._scall.id)
            items.append(("event", F.Event("tool_call", call=call)))
            self._reset_call()
            return
        name = self.call_name.strip()
        if not name and not self.call_args.strip():
            self._reset_call()
            return
        # Valid Mistral v15 calls always carry [ARGS]; without it, only accept clean tool identifiers so echoed
        # tool outputs or stray "{}" after [TOOL_CALLS] are kept as text instead of becoming bogus tool calls.
        if not self.saw_args and not _VALID_TOOL_NAME.match(name):
            self._emit_text(items, self.call_name)
            self._reset_call()
            return
        self._emit_text(items, _translate_call(self.call_name, self.call_args))
        self._reset_call()

    def feed_items(self, delta: str, final: bool) -> list[tuple[str, object]]:
        buf = self.hold + delta
        self.hold = ""
        items: list[tuple[str, object]] = []

        while buf:
            if not self.started and not buf.startswith("["):
                # Model started directly with answer text (no [THINK])
                self.started = True
                if self.reasoning:
                    self._leave_reasoning(items)

            i = buf.find("[")
            if i < 0:
                if self.mode == "call_name":
                    self.call_name += buf
                elif self.mode == "call_args":
                    self._append_args(buf, items)
                else:
                    self._emit_text(items, buf)
                buf = ""
                break

            if i > 0:
                chunk, buf = buf[:i], buf[i:]
                if self.mode == "call_name":
                    self.call_name += chunk
                elif self.mode == "call_args":
                    self._append_args(chunk, items)
                else:
                    self._emit_text(items, chunk)

            # Inside a JSON string literal in call_args, '[' sequences are literal content, never control tags.
            if self.mode == "call_args" and self._in_str:
                self._append_args("[", items)
                buf = buf[1:]
                continue

            # buf starts with '[' — check if it matches one of our known tags (or could be a prefix)
            matched = None
            for tag in (THINK_OPEN, THINK_CLOSE, TOOL_CALLS, ARGS_TAG):
                if buf.startswith(tag):
                    matched = tag
                    break
            if matched is None:
                if not final and any(tag.startswith(buf) for tag in (THINK_OPEN, THINK_CLOSE, TOOL_CALLS, ARGS_TAG)):
                    self.hold = buf
                    return items
                # Literal '[' not starting a special tag
                if not self.started:
                    self.started = True
                    if self.reasoning:
                        self._leave_reasoning(items)
                if self.mode == "call_name":
                    self.call_name += "["
                elif self.mode == "call_args":
                    self._append_args("[", items)
                else:
                    self._emit_text(items, "[")
                buf = buf[1:]
                continue

            self.started = True
            buf = buf[len(matched):]
            if matched == THINK_OPEN:
                self.mode = "think"
                if not self.reasoning and self.parser is not None:
                    self.parser.state = "reasoning"
                self.reasoning = True
            elif matched == THINK_CLOSE:
                self._leave_reasoning(items)
                self.mode = "text"
            elif matched == TOOL_CALLS:
                self._leave_reasoning(items)
                if self.mode in ("call_name", "call_args"):
                    self._flush_call(items)
                self.mode = "call_name"
                self._reset_call()
            elif matched == ARGS_TAG:
                if self.mode == "call_name":
                    self.mode = "call_args"
                    self.saw_args = True
                    cname = self.call_name.strip()
                    if self.stream_tools and _VALID_TOOL_NAME.match(cname):
                        self._scall = F.ToolCall(name=cname, arguments={})
                        items.append(("event", F.Event("tool_start", call=self._scall)))
                else:
                    self._emit_text(items, ARGS_TAG)

        if final:
            if self.mode in ("call_name", "call_args"):
                self._flush_call(items)
            elif self.mode == "think":
                self._leave_reasoning(items)
            self.mode = "text"
        return items

    def feed(self, delta: str, final: bool) -> str:
        return "".join(v for kind, v in self.feed_items(delta, final) if kind == "text")


_op_init, _op_feed, _op_finish = F.OutputParser.__init__, F.OutputParser.feed, F.OutputParser.finish


def _op_init_mistral(self, *a, **k):
    want_stream = bool(k.get("stream_tools", False))
    _op_init(self, *a, **k)
    self.stream_tools = False
    self.mistral_rw = MistralRewriter(self, stream_tools=want_stream)


def _run_mistral_items(self, items):
    out = []
    for kind, v in items:
        if kind == "text":
            out.extend(_op_feed(self, v))
        else:
            out.append(v)
    return out


def _op_feed_mistral(self, delta: str):
    return _run_mistral_items(self, self.mistral_rw.feed_items(delta, False))


def _op_finish_mistral(self, reason=None):
    return _run_mistral_items(self, self.mistral_rw.feed_items("", True)) + _op_finish(self, reason)


F.OutputParser.__init__ = _op_init_mistral
F.OutputParser.feed = _op_feed_mistral
F.OutputParser.finish = _op_finish_mistral
S.OutputParser = F.OutputParser


# ---- conversations on disk ("conversation_dir" in the configuration): same SAVE / RESTORE pattern as serve/adapters/glimmer.py
# and serve/adapters/hy4.py, plus an LCP fallback so agent turns whose previous <think> block was stripped still restore the
# saved session (MistralEngine saves its recent GDP snapshots inside the session file for lossless rollback).
def _key_list(val) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val if x]
    return [x for x in str(val or "").split(",") if x]


class Disk:
    """Conversations kept in `folder`: <hash>.bin (engine session file) and <hash>.json (prompt ids, img_keys, time)."""

    def __init__(self, folder: Path, budget: int):
        self.folder, self.budget = folder, budget
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.run_lock = threading.Lock()
        self.pid, self.current, self.current_keys = None, [], []

    def entries(self):
        out = []
        for f in self.folder.glob("*.json"):
            try:
                meta = json.loads(f.read_text())
                b = f.with_suffix(".bin")
                out.append((meta.get("at", 0), list(meta["prompt"]), b, f, b.stat().st_size,
                            _key_list(meta.get("img_keys"))))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return out

    @staticmethod
    def starts(ids, prefix):
        return len(prefix) <= len(ids) and ids[:len(prefix)] == prefix

    @staticmethod
    def keys_prefix(new_keys, old_keys):
        return len(old_keys) <= len(new_keys) and new_keys[:len(old_keys)] == old_keys

    @staticmethod
    def lcp(a, b):
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def engine_lcp(self, ids, img_keys=()):
        if not self.current or not self.keys_prefix(list(img_keys), self.current_keys):
            return 0
        return self.lcp(ids, self.current)

    def best(self, ids, img_keys=()):
        ik = list(img_keys)
        es = [e for e in self.entries() if self.keys_prefix(ik, e[5])]
        exact = [e for e in es if len(e[1]) and self.starts(ids, e[1])]
        if exact:
            e = max(exact, key=lambda x: len(x[1]))
            return e, len(e[1])
        # Fallback for agent turns that edited/stripped the tail (e.g. assistant <think> removed): pick the saved
        # session with the longest shared prefix (>= 2048 tokens) that is not vastly longer than the new prompt.
        best_e, best_n = None, 2047
        for e in es:
            if len(e[1]) > len(ids) + 16384:
                continue
            n = self.lcp(ids, e[1])
            if n > best_n:
                best_e, best_n = e, n
        return best_e, (best_n if best_e is not None else 0)

    def drop(self, e):
        for f in (e[2], e[3]):
            try:
                f.unlink()
            except OSError:
                pass

    def note_saved(self, prompt, img_keys=()):
        """Keep up to UNDO_KEEP spaced prefix checkpoints (>= UNDO_GAP tokens apart, each >= UNDO_GAP tokens long)
        matching img_keys so /undo and rewinds restore from disk instead of re-prefilling."""
        undo_keep = int(os.environ.get("ALMOND_DISK_UNDO_KEEP", "3"))
        undo_gap = int(os.environ.get("ALMOND_DISK_UNDO_GAP", "4096"))
        ik = list(img_keys)
        es = self.entries()
        prefixes = sorted((e for e in es if len(e[1]) < len(prompt) and self.starts(prompt, e[1])
                           and self.keys_prefix(ik, e[5])), key=lambda e: len(e[1]))
        kept = []
        for e in prefixes:
            if undo_keep <= 0 or len(e[1]) < undo_gap:
                self.drop(e)
            elif kept and len(e[1]) - len(kept[-1][1]) < undo_gap:
                self.drop(e)
            else:
                kept.append(e)
        while len(kept) > max(0, undo_keep):
            self.drop(kept.pop(0))
        es = sorted(self.entries(), key=lambda e: e[0])
        total = sum(e[4] for e in es)
        while es and total > self.budget:
            e = es.pop(0)
            total -= e[4]
            self.drop(e)


def _engine_pid(svc):
    proc = getattr(svc.engine, "proc", None)
    return getattr(proc, "pid", None)


def _session(svc, action, path):
    with svc.fifo:
        if not svc.loaded():
            return None
        try:
            return svc.engine.session_file(action, str(path))
        except Exception as e:
            print(f"[almond] conversation disk: {action} {path.name}: {e}", file=sys.stderr, flush=True)
            return None


_run_disk_inner = S.Service.run


def _run_disk(self, ids, thinking, tools, max_new, sampling, cancel, force=None):
    disk = getattr(self, "mistral_disk", None)
    if disk is None or getattr(self.engine, "batch", 0):
        yield from _run_disk_inner(self, ids, thinking, tools, max_new, sampling, cancel, force)
        return
    ids = list(ids)
    # Capture image identities BEFORE _run_disk_inner consumes self.embeddings.keys (so vision chats persist too).
    img_keys = _key_list(getattr(self.embeddings, "keys", None))
    # Serialize restore -> generate -> save so a queued second chat can never swap the engine's KV cache
    # before the first chat saves its snapshot (which previously paired a 114K .json with a 10K .bin).
    with disk.run_lock:
        with self.fifo:
            self.ensure_loaded()
        with disk.lock:
            if _engine_pid(self) != disk.pid:
                disk.pid, disk.current, disk.current_keys = _engine_pid(self), [], []
            e, match_n = disk.best(ids, img_keys)
            if e is not None and match_n > disk.engine_lcp(ids, img_keys):
                t0 = time.perf_counter()
                r = _session(self, "restore", e[2])
                if r is not None:
                    if int(r.get("tokens") or 0) < len(e[1]):
                        print(f"[almond] conversation disk: ignoring short snapshot {e[2].name} "
                              f"({r.get('tokens')} < {len(e[1])} tokens)", file=sys.stderr, flush=True)
                        try:
                            e[2].unlink(missing_ok=True)
                            e[3].unlink(missing_ok=True)
                        except OSError:
                            pass
                    else:
                        print(f"[almond] conversation disk: resumed {r['tokens']} tokens ({match_n} matched) from "
                              f"{e[2].name} in {(time.perf_counter() - t0) * 1000:.0f} ms", file=sys.stderr, flush=True)
                        disk.current, disk.current_keys = e[1], e[5]
        done = False
        for item in _run_disk_inner(self, ids, thinking, tools, max_new, sampling, cancel, force):
            if item[0] == "done":
                done = True
            yield item
        with disk.lock:
            disk.current, disk.current_keys = ids, img_keys
            if not done or not ids:
                return
            name = hashlib.sha256(json.dumps([img_keys, ids]).encode()).hexdigest()[:24]
            b = disk.folder / f"{name}.bin"
            b_tmp = disk.folder / f"{name}.bin.tmp"
            t0 = time.perf_counter()
            r = _session(self, "save", b_tmp)
            if r is None:
                try:
                    b_tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                return
            if int(r.get("tokens") or 0) < len(ids):
                print(f"[almond] conversation disk: skip saving short KV ({r.get('tokens')} < {len(ids)} tokens)",
                      file=sys.stderr, flush=True)
                try:
                    b_tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                return
            try:
                os.replace(b_tmp, b)
            except OSError:
                return
            (disk.folder / f"{name}.json").write_text(json.dumps({"prompt": ids, "img_keys": img_keys, "at": time.time()}))
            disk.note_saved(ids, img_keys)
            print(f"[almond] conversation disk: saved {r['tokens']} tokens, {r['bytes'] / 2**20:.0f} MiB in "
                  f"{(time.perf_counter() - t0) * 1000:.0f} ms", file=sys.stderr, flush=True)


S.Service.run = _run_disk


def _config():
    a = sys.argv
    if "--config" in a and a.index("--config") + 1 < len(a):
        try:
            return json.loads(Path(a[a.index("--config") + 1]).read_text())
        except (OSError, ValueError):
            return {}
    return {}


def _conv_fingerprint(args) -> str:
    return "cfg-" + hashlib.sha256("\0".join(str(a) for a in args).encode()).hexdigest()[:12]


_init_prev = S.Service.__init__


def _init_mistral_disk(self, *args, **kw):
    _init_prev(self, *args, **kw)
    cfg = _config()
    d = cfg.get("conversation_dir")
    self.mistral_disk = None
    if d:
        d = Path(d) if os.path.isabs(d) else ALMOND / d
        d = d / _conv_fingerprint(cfg.get("args") or [])
        self.mistral_disk = Disk(d, int(float(cfg.get("conversation_dir_gib", 16)) * 2**30))
        print(f"[almond] conversations on disk: {d}", file=sys.stderr, flush=True)


S.Service.__init__ = _init_mistral_disk

if __name__ == "__main__":
    sys.exit(S.main())
