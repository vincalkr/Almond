#!/usr/bin/env python3
"""Almond's API server (serve/server.py) in front of Muse Glimmer 1.5 on almond-engine (--glimmer).

Translates Muse Glimmer 1.5's message format to Almond's OutputParser conventions:
- Stop tokens: <|eot|> (200008) and <|end_of_text|> (200001).
- Reasoning effort: low (8), medium (32), high (256), xhigh (512, default).
- Generation prompt ends with `<|start|>assistant`; the model emits one or more messages:
    ` to=self<|message|>...<|eom|>`             -> reasoning (<think>...</think>)
    ` to=commentary<|message|>...<|eom|>`       -> visible assistant text
    ` to=user<|message|>...<|eot|>`             -> final assistant text
    ` to=TOOL<|message|><atem:function_calls>...<|eom|>` -> <tool_call><function=...>...</function></tool_call>
- Images: template emits `<|patch|>` (id 200092); packed as native MMI1 RGB records and encoded in-process by
  almond-engine (--glimmer --mmproj).
"""
import base64
import contextlib
import hashlib
import html
import io
import json
import math
import os
import re
import struct
import sys
import tempfile
from pathlib import Path

ALMOND = Path(os.environ.get("ALMOND_HOME") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(ALMOND))
sys.path.insert(0, str(ALMOND / "tools" / "common"))

from serve import frontend as F  # noqa: E402
from serve import server as S  # noqa: E402

EOS_ID = 200001       # <|end_of_text|>
EOM_ID = 200007       # <|eom|>
EOT_ID = 200008       # <|eot|>
IMAGE_TOKEN = 200092  # <|patch|>

START = "<|start|>"
MSG = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
EOS = "<|end_of_text|>"

S.IM_END = EOT
_svc_init = S.Service.__init__


def _svc_init_glimmer(self, *a, **k):
    _svc_init(self, *a, **k)
    self.stop_ids = {EOS_ID, EOT_ID}
    self.effort_end = False


S.Service.__init__ = _svc_init_glimmer

# ---- reasoning effort: Glimmer's reasoning_effort_map = {low: 8, medium: 32, high: 256, xhigh: 512}
LEVELS = ("low", "medium", "high", "xhigh")
ALIASES = {
    "none": "low", "off": "low", "disabled": "low", "false": "low", "no_think": "low",
    "minimal": "low", "auto": "xhigh", "default": "xhigh", "max": "xhigh", "maximum": "xhigh",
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
    return {"reasoning_effort": "low" if n < 1024 else "medium" if n < 4096 else "high" if n < 16384 else "xhigh"}


for mod in (F, S):
    if hasattr(mod, "effort_kwargs"):
        mod.effort_kwargs = effort_kwargs
    if hasattr(mod, "budget_effort"):
        mod.budget_effort = budget_effort

S.REASONING_LEVELS = [
    ["low", "Low", "light reasoning (strength 8)"],
    ["medium", "Medium", "moderate reasoning (strength 32)"],
    ["high", "High", "thorough reasoning (strength 256)"],
    ["xhigh", "XHigh", "maximum reasoning (strength 512, default)"],
]
S.REASONING_DEFAULT = "xhigh"

# Strip {% generation %} / {% endgeneration %} blocks if present (plain Jinja2 doesn't know them)
_tpl_init = F.ChatTemplate.__init__
_GEN_RE = re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")


def _tpl_init_glimmer(self, path):
    import tempfile
    src = Path(path).read_text(encoding="utf-8")
    if not _GEN_RE.search(src):
        return _tpl_init(self, path)
    with tempfile.NamedTemporaryFile("w", suffix=".jinja", delete=False, encoding="utf-8") as f:
        f.write(_GEN_RE.sub("", src))
    try:
        _tpl_init(self, f.name)
    finally:
        os.unlink(f.name)


F.ChatTemplate.__init__ = _tpl_init_glimmer

_render = F.ChatTemplate.render


def _render_glimmer(self, messages, tools=None, add_generation_prompt=True, **kwargs):
    off = kwargs.pop("enable_thinking", True) is False
    level = kwargs.pop("reasoning_effort", None)
    if off:
        level = "low"
    elif level is None:
        level = "xhigh"
    else:
        level = ALIASES.get(str(level).strip().lower(), str(level).strip().lower())
        if level not in LEVELS:
            level = "xhigh"
    kwargs["reasoning_effort"] = level
    msgs = []
    pending_calls = []  # queue of (call_id, fn_name) for tool messages missing name / tool_call_id
    id_to_name = {}
    call_seq = 0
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
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function", {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        parsed = json.loads(fn["arguments"] or "{}")
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except ValueError:
                        fn["arguments"] = {}
                elif not isinstance(fn.get("arguments"), dict):
                    fn["arguments"] = {}
                fn_name = str(fn.get("name") or "")
                cid = tc.get("id")
                if not cid:
                    call_seq += 1
                    cid = f"call_{call_seq}"
                    tc["id"] = cid
                if fn_name:
                    id_to_name[cid] = fn_name
                    pending_calls.append((cid, fn_name))
                calls.append(tc)
            m["tool_calls"] = calls
        elif m.get("role") == "tool":
            tname = m.get("name")
            tcid = m.get("tool_call_id")
            if not tname:
                if tcid and tcid in id_to_name:
                    m["name"] = id_to_name[tcid]
                    pending_calls = [p for p in pending_calls if p[0] != tcid]
                elif pending_calls:
                    pcid, pname = pending_calls.pop(0)
                    m["name"] = pname
                    if not tcid:
                        m["tool_call_id"] = pcid
                else:
                    m["name"] = "tool"
        msgs.append(m)
    return _render(self, msgs, tools, add_generation_prompt, **kwargs)


F.ChatTemplate.render = _render_glimmer


# ---- images: native MMI1 packer (almond-engine --glimmer --mmproj) or SVE1 fallback
_GLIMMER_FACTOR = 28  # patch 14 * spatial merge 2


def _glimmer_resize_dims(w: int, h: int, max_tokens: int = 1024) -> tuple[int, int]:
    """Aspect-preserving resize to multiples of 28 with (w/28)*(h/28) <= max_tokens."""
    f = _GLIMMER_FACTOR
    max_px = max_tokens * f * f
    rw = max(f, int(round(w / f)) * f)
    rh = max(f, int(round(h / f)) * f)
    if rw * rh > max_px:
        scale = math.sqrt(max_px / float(w * h))
        rw = max(f, int(math.floor(w * scale / f)) * f)
        rh = max(f, int(math.floor(h * scale / f)) * f)
    return rw, rh


def _read_image_bytes(src: str) -> bytes:
    if src.startswith("data:"):
        _, _, b64 = src.partition(",")
        return base64.b64decode(b64)
    return Path(src).read_bytes()


class GlimmerMMI1Vision:
    """Lightweight server-side MMI1 picture packer for almond-engine --glimmer --mmproj."""

    def __init__(self, vcfg: dict, **_kw):
        self.dir = Path(tempfile.mkdtemp(prefix="almond-glimmer-mmi1-"))
        self.on_demand = False
        self.max_tokens = int(vcfg.get("max_tokens") or 1024)
        self._meta: dict[str, tuple[int, int, int]] = {}  # path -> (w, h, n_tok)

    def active(self):
        return contextlib.nullcontext(self)

    def encode(self, src: str) -> tuple[str, int]:
        from PIL import Image, ImageOps
        raw = _read_image_bytes(src)
        digest = hashlib.sha256(raw).hexdigest()[:32]
        out_path = self.dir / f"{digest}.mmi1"
        if str(out_path) in self._meta and out_path.is_file():
            return str(out_path), self._meta[str(out_path)][2]
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                if im.mode != "RGBA":
                    im = im.convert("RGBA")
                bg = Image.new("RGBA", im.size, "WHITE")
                bg.paste(im, (0, 0), im)
                im = bg.convert("RGB")
            rw, rh = _glimmer_resize_dims(im.width, im.height, self.max_tokens)
            if (im.width, im.height) != (rw, rh):
                im = im.resize((rw, rh), Image.Resampling.LANCZOS)
            rgb = im.tobytes()
        n_tok = (rw // _GLIMMER_FACTOR) * (rh // _GLIMMER_FACTOR)
        out_path.write_bytes(b"MMI1" + struct.pack("<II", rw, rh) + rgb)
        self._meta[str(out_path)] = (rw, rh, n_tok)
        return str(out_path), n_tok

    def close(self):
        pass

    def shutdown(self):
        pass


_orig_vision_cls = S.Vision


def _glimmer_vision_factory(vcfg, *a, **k):
    if isinstance(vcfg, dict) and vcfg.get("mode") == "mmi1":
        return GlimmerMMI1Vision(vcfg)
    return _orig_vision_cls(vcfg, *a, **k)


S.Vision = _glimmer_vision_factory


def glimmer_expand_image_tokens(self, ids, encoded):
    out, k = [], 0
    for t in ids:
        if t == IMAGE_TOKEN:
            if k == len(encoded):
                raise ValueError("the prompt and its images do not match")
            out += [IMAGE_TOKEN] * encoded[k][1]
            k += 1
        else:
            out.append(t)
    if k != len(encoded):
        raise ValueError("the prompt and its images do not match")
    return out


S.Service.expand_image_tokens = glimmer_expand_image_tokens


# ---- output rewriter: Muse Glimmer 1.5 headers + <atem:function_calls> -> Almond OutputParser format
_ATEM_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"<>]*?)(?:"\s*>|"?\s*<\|message\|>)(.*?)</atem:invoke>',
    re.DOTALL,
)
_ATEM_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"<>]*?)(?:"\s*>|"?\s*<\|message\|>)(.*?)</atem:parameter>',
    re.DOTALL,
)


def translate_atem(default_name: str, body: str) -> str:
    out = []
    for m in _ATEM_INVOKE_RE.finditer(body):
        name = html.unescape(m.group(1)).strip() or default_name.strip()
        inner = m.group(2)
        params = []
        for pm in _ATEM_PARAM_RE.finditer(inner):
            pname = html.unescape(pm.group(1))
            pval = pm.group(2)
            params.append(f"<parameter={pname}>\n{pval}\n</parameter>\n")
        out.append(f"<tool_call>\n<function={name}>\n{''.join(params)}</function>\n</tool_call>")
    if out:
        return "".join(out)
    return body


class GlimmerRewriter:
    """Rewrites Glimmer's `to=<recipient><|message|>...<|eom|>` turns into Almond's <think>/<tool_call> text."""

    def __init__(self, parser=None):
        self.hold = ""
        self.state = "header"   # "header" (awaiting <|message|>), "self", "text", "tool"
        self.recipient = ""
        self.tool_buf = ""
        self.parser = parser
        self.reasoning = parser is None or getattr(parser, "state", "reasoning") == "reasoning"

    def _enter_reasoning(self):
        if not self.reasoning and self.parser is not None:
            self.parser.state = "reasoning"
        self.reasoning = True

    def _leave_reasoning(self, out):
        if self.reasoning:
            out.append("</think>\n\n")
            self.reasoning = False

    def _parse_header(self, hdr: str) -> str:
        # e.g. " to=self", "assistant to=user", "<|start|>assistant to=tool_name"
        h = hdr.replace(START, "").strip()
        idx = h.find("to=")
        if idx >= 0:
            return h[idx + 3:].strip()
        return "user"

    def feed(self, delta: str, final: bool) -> str:
        buf = self.hold + delta
        self.hold = ""
        out = []

        while buf:
            if self.state == "header":
                j = buf.find(MSG)
                if j < 0:
                    # Also handle case where model emitted <|eot|> directly
                    if final:
                        buf = ""
                        break
                    self.hold = buf
                    return "".join(out)
                hdr = buf[:j]
                buf = buf[j + len(MSG):]
                rec = self._parse_header(hdr)
                self.recipient = rec
                if rec == "self":
                    self.state = "self"
                    self._enter_reasoning()
                elif rec in ("user", "commentary"):
                    self.state = "text"
                    self._leave_reasoning(out)
                else:
                    self.state = "tool"
                    self.tool_buf = ""
                    self._leave_reasoning(out)
                continue

            # Inside message body (self, text, or tool): scan for <|...|> control tokens
            i = buf.find("<|")
            if i < 0:
                if not final and buf.endswith("<"):
                    chunk, self.hold = buf[:-1], "<"
                else:
                    chunk, buf = buf, ""
                if chunk:
                    if self.state == "tool":
                        self.tool_buf += chunk
                    else:
                        out.append(chunk)
                if self.hold:
                    return "".join(out)
                break

            if i > 0:
                chunk = buf[:i]
                buf = buf[i:]
                if self.state == "tool":
                    self.tool_buf += chunk
                else:
                    out.append(chunk)

            k = buf.find("|>")
            if k < 0:
                if final:
                    if self.state == "tool":
                        self.tool_buf += buf
                    else:
                        out.append(buf)
                    buf = ""
                    break
                self.hold = buf
                return "".join(out)

            tag = buf[:k + 2]
            buf = buf[k + 2:]
            if tag in (EOM, EOT, EOS):
                if self.state == "self":
                    self._leave_reasoning(out)
                elif self.state == "tool":
                    out.append(translate_atem(self.recipient, self.tool_buf))
                    self.tool_buf = ""
                self.state = "header"
            elif tag == START:
                if self.state == "self":
                    self._leave_reasoning(out)
                elif self.state == "tool":
                    out.append(translate_atem(self.recipient, self.tool_buf))
                    self.tool_buf = ""
                self.state = "header"
            else:
                if self.state == "tool":
                    self.tool_buf += tag
                else:
                    out.append(tag)

        if final:
            if self.state == "tool" and self.tool_buf:
                out.append(translate_atem(self.recipient, self.tool_buf))
                self.tool_buf = ""
            elif self.state == "self":
                self._leave_reasoning(out)
        return "".join(out)


_op_init, _op_feed, _op_finish = F.OutputParser.__init__, F.OutputParser.feed, F.OutputParser.finish


def _op_init_glimmer(self, *a, **k):
    _op_init(self, *a, **k)
    self.stream_tools = False
    self.glimmer_rw = GlimmerRewriter(self)


def _op_feed_glimmer(self, delta: str):
    text = self.glimmer_rw.feed(delta, False)
    return _op_feed(self, text) if text else []


def _op_finish_glimmer(self, reason=None):
    text = self.glimmer_rw.feed("", True)
    return (_op_feed(self, text) if text else []) + _op_finish(self, reason)


F.OutputParser.__init__ = _op_init_glimmer
F.OutputParser.feed = _op_feed_glimmer
F.OutputParser.finish = _op_finish_glimmer
S.OutputParser = F.OutputParser

# ---- conversations on disk ("conversation_dir" in the configuration): the same as serve/adapters/hy4.py's (the engine's
# SAVE / RESTORE after each reply and for a prompt that continues a saved conversation the engine no longer holds).
# Without it the engine's only reuse is its single in-RAM prefix cache (src/glimmer/glimmer.cpp, prompt()): any
# engine restart - a model switch on the router, a server restart - empties it and the next prompt is read from
# token 0.  Copied here because importing serve/adapters/hy4.py would also bring Hy4's sampling.
import hashlib  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402


def _key_list(val) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val if x]
    return [x for x in str(val or "").split(",") if x]


class Disk:
    """The conversations kept in `folder`: <hash>.bin (the engine's session file) and <hash>.json (the prompt's ids,
    img_keys, and when it was written)."""

    def __init__(self, folder: Path, budget: int):
        self.folder, self.budget = folder, budget
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.pid, self.current, self.current_keys = None, [], []  # engine process and prompt/img_keys in its RAM cache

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

    def engine_has(self, ids, n, img_keys=()):
        """The engine's active RAM cache still holds [n - swa, n) and shares at least n tokens with ids.
        Glimmer's SWA/DFlash2 rings (8192/4096, window 2048) overwrite older positions, so rewinding past
        2048 tokens behind `current` must restore the checkpoint from disk instead of trusting RAM."""
        return (len(self.current) >= n and len(self.current) - n <= 2048
                and self.keys_prefix(list(img_keys), self.current_keys)
                and self.starts(ids, self.current[:n]))

    def best(self, ids, img_keys=()):
        """The longest saved prompt ids starts with whose image keys match."""
        ik = list(img_keys)
        hits = [e for e in self.entries() if len(e[1]) and self.starts(ids, e[1]) and self.keys_prefix(ik, e[5])]
        return max(hits, key=lambda e: len(e[1]), default=None)

    def drop(self, e):
        for f in (e[2], e[3]):
            try:
                f.unlink()
            except OSError:
                pass

    def note_saved(self, prompt, img_keys=()):
        """After a SAVE of this prompt: keep up to UNDO_KEEP spaced prefix checkpoints (>= UNDO_GAP tokens apart,
        each >= UNDO_GAP tokens long) matching img_keys so /undo and rewinds restore from disk instead of re-prefilling."""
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
    """SAVE / RESTORE between requests, holding the FIFO; None when it was refused or failed (logged)."""
    with svc.fifo:
        if not svc.loaded():
            return None
        try:
            return svc.engine.session_file(action, str(path))
        except Exception as e:                          # a refusal or a lost engine: the request goes on without it
            print(f"[almond] conversation disk: {action} {path.name}: {e}", file=sys.stderr, flush=True)
            return None


_run_disk_inner = S.Service.run


def _run_disk(self, ids, thinking, tools, max_new, sampling, cancel, force=None):
    disk = getattr(self, "glimmer_disk", None)
    if disk is None or getattr(self.engine, "batch", 0):
        yield from _run_disk_inner(self, ids, thinking, tools, max_new, sampling, cancel, force)
        return
    ids = list(ids)
    # Capture image identities BEFORE _run_disk_inner consumes self.embeddings.keys (so vision chats persist too).
    img_keys = _key_list(getattr(self.embeddings, "keys", None))
    with self.fifo:
        self.ensure_loaded()
    with disk.lock:
        if _engine_pid(self) != disk.pid:
            disk.pid, disk.current, disk.current_keys = _engine_pid(self), [], []
        e = disk.best(ids, img_keys)
        if e is not None and not disk.engine_has(ids, len(e[1]), img_keys):
            t0 = time.perf_counter()
            r = _session(self, "restore", e[2])
            if r is not None:
                print(f"[almond] conversation disk: resumed {r['tokens']} tokens from {e[2].name} in "
                      f"{(time.perf_counter() - t0) * 1000:.0f} ms", file=sys.stderr, flush=True)
                disk.current, disk.current_keys = e[1], e[5]
    done = False
    for item in _run_disk_inner(self, ids, thinking, tools, max_new, sampling, cancel, force):
        if item[0] == "done":
            done = True
        yield item
    with disk.lock:
        disk.current, disk.current_keys = ids, img_keys
        if not done:
            return
        name = hashlib.sha256(json.dumps([img_keys, ids]).encode()).hexdigest()[:24]
        b = disk.folder / f"{name}.bin"
        t0 = time.perf_counter()
        r = _session(self, "save", b)
        if r is None:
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
    """One sub-folder per engine configuration: a session file records the model, KV type, drafter and SWA ring
    (src/glimmer/glimmer.cpp, session()) and the engine refuses a file from another configuration, but keeping
    them apart makes a refused restore - and the full re-read it falls back to - unnecessary."""
    return "cfg-" + hashlib.sha256("\0".join(str(a) for a in args).encode()).hexdigest()[:12]


_init = S.Service.__init__


def _init_glimmer_disk(self, *args, **kw):
    _init(self, *args, **kw)
    cfg = _config()
    d = cfg.get("conversation_dir")
    self.glimmer_disk = None
    if d:
        d = Path(d) if os.path.isabs(d) else ALMOND / d
        d = d / _conv_fingerprint(cfg.get("args") or [])
        self.glimmer_disk = Disk(d, int(float(cfg.get("conversation_dir_gib", 16)) * 2**30))
        print(f"[almond] conversations on disk: {d}", file=sys.stderr, flush=True)


S.Service.__init__ = _init_glimmer_disk

if __name__ == "__main__":
    sys.exit(S.main())
