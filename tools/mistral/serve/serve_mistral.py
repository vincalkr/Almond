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
from pathlib import Path

ALMOND = Path(os.environ.get("ALMOND_HOME") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(ALMOND))
sys.path.insert(0, str(ALMOND / "tools"))

from serve import frontend as F  # noqa: E402
from serve import server as S  # noqa: E402

EOS_ID = 2         # </s>
IMG_ID = 10        # [IMG]
IMG_BREAK_ID = 12  # [IMG_BREAK]
IMG_END_ID = 13    # [IMG_END]

THINK_OPEN = "[THINK]"
THINK_CLOSE = "[/THINK]"
TOOL_CALLS = "[TOOL_CALLS]"
ARGS_TAG = "[ARGS]"
EOS_STR = "</s>"

S.IM_END = EOS_STR
_svc_init = S.Service.__init__


def _svc_init_mistral(self, *a, **k):
    _svc_init(self, *a, **k)
    self.stop_ids = {EOS_ID}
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

_last_mmi1_vision = [None]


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
        self.vision._starts = starts
        _last_mmi1_vision[0] = self.vision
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
    v = _last_mmi1_vision[0]
    if v is not None and paths and str(paths[0]).endswith(".mmi1raw"):
        starts = v._starts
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

    def __init__(self, parser=None):
        self.hold = ""
        self.mode = "text"   # "think", "text", "call_name", "call_args"
        self.call_name = ""
        self.call_args = ""
        self.saw_args = False
        self._in_str = False
        self._esc = False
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

    def _append_args(self, text: str):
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

    def _leave_reasoning(self, out):
        if self.reasoning:
            out.append("</think>\n\n")
            self.reasoning = False

    def _flush_call(self, out):
        name = self.call_name.strip()
        if not name and not self.call_args.strip():
            self._reset_call()
            return
        # Valid Mistral v15 calls always carry [ARGS]; without it, only accept clean tool identifiers so echoed
        # tool outputs or stray "{}" after [TOOL_CALLS] are kept as text instead of becoming bogus tool calls.
        if not self.saw_args and not _VALID_TOOL_NAME.match(name):
            out.append(self.call_name)
            self._reset_call()
            return
        out.append(_translate_call(self.call_name, self.call_args))
        self._reset_call()

    def feed(self, delta: str, final: bool) -> str:
        buf = self.hold + delta
        self.hold = ""
        out = []

        while buf:
            if not self.started and not buf.startswith("["):
                # Model started directly with answer text (no [THINK])
                self.started = True
                if self.reasoning:
                    self._leave_reasoning(out)

            i = buf.find("[")
            if i < 0:
                if self.mode == "call_name":
                    self.call_name += buf
                elif self.mode == "call_args":
                    self._append_args(buf)
                else:
                    out.append(buf)
                buf = ""
                break

            if i > 0:
                chunk, buf = buf[:i], buf[i:]
                if self.mode == "call_name":
                    self.call_name += chunk
                elif self.mode == "call_args":
                    self._append_args(chunk)
                else:
                    out.append(chunk)

            # Inside a JSON string literal in call_args, '[' sequences are literal content, never control tags.
            if self.mode == "call_args" and self._in_str:
                self._append_args("[")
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
                    return "".join(out)
                # Literal '[' not starting a special tag
                if not self.started:
                    self.started = True
                    if self.reasoning:
                        self._leave_reasoning(out)
                if self.mode == "call_name":
                    self.call_name += "["
                elif self.mode == "call_args":
                    self._append_args("[")
                else:
                    out.append("[")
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
                self._leave_reasoning(out)
                self.mode = "text"
            elif matched == TOOL_CALLS:
                self._leave_reasoning(out)
                if self.mode in ("call_name", "call_args"):
                    self._flush_call(out)
                self.mode = "call_name"
                self._reset_call()
            elif matched == ARGS_TAG:
                if self.mode == "call_name":
                    self.mode = "call_args"
                    self.saw_args = True
                else:
                    out.append(ARGS_TAG)

        if final:
            if self.mode in ("call_name", "call_args"):
                self._flush_call(out)
            elif self.mode == "think":
                self._leave_reasoning(out)
            self.mode = "text"
        return "".join(out)


_op_init, _op_feed, _op_finish = F.OutputParser.__init__, F.OutputParser.feed, F.OutputParser.finish


def _op_init_mistral(self, *a, **k):
    _op_init(self, *a, **k)
    self.stream_tools = False
    self.mistral_rw = MistralRewriter(self)


def _op_feed_mistral(self, delta: str):
    text = self.mistral_rw.feed(delta, False)
    return _op_feed(self, text) if text else []


def _op_finish_mistral(self, reason=None):
    text = self.mistral_rw.feed("", True)
    return (_op_feed(self, text) if text else []) + _op_finish(self, reason)


F.OutputParser.__init__ = _op_init_mistral
F.OutputParser.feed = _op_feed_mistral
F.OutputParser.finish = _op_finish_mistral
S.OutputParser = F.OutputParser

if __name__ == "__main__":
    sys.exit(S.main())
