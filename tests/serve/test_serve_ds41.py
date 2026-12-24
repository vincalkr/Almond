#!/usr/bin/env python3
"""Tests for serve/adapters/ds41.py (CPU, seconds).

Run via unittest:
    .venv/bin/python -m unittest tests.serve.test_serve_ds41
Or directly with an optional tokenizer directory (enables tokenizer + HTTP mock tests):
    .venv/bin/python tests/serve/test_serve_ds41.py [TOKENIZER_DIR]
"""
import importlib
import io
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADAPTERS = ROOT / "serve" / "adapters"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ADAPTERS) not in sys.path:
    sys.path.insert(0, str(ADAPTERS))

D = E = F = None

TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}},
                         "required": ["path"]}}}]


def dsml(calls):
    inv = []
    for name, args in calls:
        ps = []
        for k, v in args.items():
            s = isinstance(v, str)
            ps.append(f'<{E.dsml_token}{E.tool_parameter_tag_name} name="{k}" string="{"true" if s else "false"}">'
                      f'{v if s else json.dumps(v)}</{E.dsml_token}{E.tool_parameter_tag_name}>')
        inv.append(f'<{E.dsml_token}{E.tool_call_tag_name} name="{name}">\n' + "\n".join(ps) +
                   f'\n</{E.dsml_token}{E.tool_call_tag_name}>')
    return f"\n\n{D.CALLS_OPEN}\n" + "\n".join(inv) + f"\n{D.CALLS_CLOSE}"


def run_parser(text, thinking, split):
    p = F.OutputParser(thinking=thinking, tools=TOOLS)
    ev = []
    for i in range(0, len(text), split):
        ev += p.feed(text[i:i + split])
    ev += p.finish()
    content = "".join(e.text for e in ev if e.kind == "content")
    reasoning = "".join(e.text for e in ev if e.kind == "reasoning")
    calls = [(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"]
    return reasoning, content, calls


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def _tok_dir() -> Path | None:
    env = os.environ.get("ALMOND_TEST_TOK_DIR", "").strip()
    return Path(env) if env else None


class TestServeDs41(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global D, E, F
        from serve import frontend as _F, server as _S
        cls._saved_s = (
            _S.Service.run, _S.Service.prepare, _S.Service.__init__, _S.Service.expand_image_tokens,
            _S.Service._note, _S.REASONING_LEVELS, _S.REASONING_DEFAULT, _S.ChatTemplate, _S.IM_END,
            _S.REASONING_CLOSE, _S.REASONING_WRAP_UP, _S.OutputParser, _S.Vision,
        )
        cls._saved_f = (_F.ChatTemplate, _F.OutputParser.__init__, _F.OutputParser.feed, _F.OutputParser.finish)
        if str(ROOT / "tools" / "common") not in sys.path:
            sys.path.insert(0, str(ROOT / "tools" / "common"))
        import almond_tokenizer as _ST
        cls._saved_tok = _ST.Tokenizer
        sys.modules.pop("ds41", None)
        D = importlib.import_module("ds41")
        E, F = D.E, D.F

    @classmethod
    def tearDownClass(cls):
        from serve import frontend as _F, server as _S
        import almond_tokenizer as _ST
        (
            _S.Service.run, _S.Service.prepare, _S.Service.__init__, _S.Service.expand_image_tokens,
            _S.Service._note, _S.REASONING_LEVELS, _S.REASONING_DEFAULT, _S.ChatTemplate, _S.IM_END,
            _S.REASONING_CLOSE, _S.REASONING_WRAP_UP, _S.OutputParser, _S.Vision,
        ) = cls._saved_s
        _F.ChatTemplate, _F.OutputParser.__init__, _F.OutputParser.feed, _F.OutputParser.finish = cls._saved_f
        _ST.Tokenizer = cls._saved_tok

    def test_template(self):
        T = D.Ds41Template()
        chats = [
            [{"role": "user", "content": "hi"}],
            [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"},
             {"role": "assistant", "content": "hello", "reasoning_content": "greet"}, {"role": "user", "content": "again"}],
            [{"role": "user", "content": "read a.txt"},
             {"role": "assistant", "content": "", "reasoning_content": "use the tool",
              "tool_calls": [{"id": "c1", "type": "function",
                              "function": {"name": "read_file", "arguments": json.dumps({"path": "a.txt", "lines": 3})}}]},
             {"role": "tool", "tool_call_id": "c1", "content": "AAA"}],
        ]
        for i, msgs in enumerate(chats):
            tools = TOOLS if i == 2 else None
            for mode, kw in (("thinking", {}), ("chat", {"enable_thinking": False})):
                ref_msgs = [dict(m) for m in msgs]
                if tools:
                    ref_msgs.insert(0, {"role": "system", "content": "", "tools": tools})
                ref = E.encode_messages(ref_msgs, thinking_mode=mode)
                got = T.render(msgs, tools=tools, **kw)
                if tools:
                    flat = T.render(msgs, tools=[t["function"] for t in tools], **kw)
                    self.assertEqual(flat, got, f"template chat{i} {mode} flat tools != OpenAI tools")
                self.assertEqual(got, ref, f"template chat{i} {mode} != encode_messages")
                hist = T.render(msgs, tools=tools, add_generation_prompt=False, **kw)
                self.assertTrue(got.startswith(hist) and len(hist) < len(got),
                                f"template chat{i} {mode} no-gen is not a prefix")
        got = T.render([{"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "text", "text": "y"}]}])
        self.assertEqual(got, E.encode_messages([{"role": "user", "content": "xy"}], "thinking"))
        for eff, n in (("max", 100), (30, 30), ("low", 50), ("high", 75), ("xhigh", 75)):
            got = T.render([{"role": "user", "content": "q"}], reasoning_effort=eff)
            self.assertIn(f"Reasoning Effort: {n} ", got, got[:120])
        got = T.render([{"role": "user", "content": "q"}])
        self.assertIn("Reasoning Effort: 75 ", got)

    def test_effort_kwargs(self):
        for v, want in (("high", {"reasoning_effort": 75}), ("max", {"reasoning_effort": 100}),
                        ("25", {"reasoning_effort": 25}), ("none", {"enable_thinking": False}),
                        ("0", {"enable_thinking": False}), (False, {"enable_thinking": False}),
                        ("medium", {"reasoning_effort": 75}), (None, {})):
            self.assertEqual(D.effort_kwargs(v), want, f"effort_kwargs({v!r})")
        with self.assertRaises(ValueError):
            D.effort_kwargs("turbo")

    def test_parser(self):
        calls = [("read_file", {"path": "a b.txt", "lines": 3}),
                 ("read_file", {"path": "x</y>", "lines": [1, 2], "opts": {"k": True}})]
        body = "I'll look." + dsml(calls)
        for thinking in (True, False):
            text = ("checking files" + E.thinking_end_token if thinking else "") + body
            ref = E.parse_message_from_completion_text(text + E.eos_token, "thinking" if thinking else "chat")
            ref_calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in ref["tool_calls"]]
            bad = []
            for split in range(1, 40):
                r, c, k = run_parser(text, thinking, split)
                if k != ref_calls or c.strip() != ref["content"].strip() or (thinking and r != ref["reasoning_content"]):
                    bad.append((split, r, c, k))
            self.assertFalse(bad, f"DSML parse mismatch (thinking={thinking}): {bad[:1]}")
        r, c, k = run_parser("plain answer <｜DSML not a tag", False, 3)
        self.assertEqual(c, "plain answer <｜DSML not a tag")
        self.assertFalse(k)
        esc = "a&lt;" + D.P_CLOSE[1:] + "b"
        self.assertEqual(D.unescape(esc), "a" + D.P_CLOSE + "b")

    def test_images(self):
        from PIL import Image
        DI = D.DI
        T = D.Ds41Template()
        msgs = [{"role": "user", "content": [{"type": "text", "text": "what is this?"}, {"type": "image", "source": "x.png"},
                                             {"type": "text", "text": "and this?"}, {"type": "image", "source": "y.png"}]}]
        p = T.render(msgs, None, True, enable_thinking=False)
        self.assertEqual(p.count(E.IMAGE_PLACEHOLDER), 2)
        self.assertIn("what is this?", p)
        self.assertEqual(
            T.render([{"role": "user", "content": [{"type": "text", "text": "hi"}]}], None, True),
            T.render([{"role": "user", "content": "hi"}], None, True),
        )
        svc = object.__new__(D.S.Service)
        ids = [5, D.IMAGE_TOKEN, 6, D.IMAGE_TOKEN, 7]
        out = D.ds41_expand_image_tokens(svc, ids, [("a", 3), ("b", 2)])
        self.assertEqual(out, [5] + [D.IMAGE_TOKEN] * 3 + [6] + [D.IMAGE_TOKEN] * 2 + [7])
        for bad in ([("a", 3)], [("a", 3), ("b", 2), ("c", 1)]):
            with self.assertRaises(ValueError):
                D.ds41_expand_image_tokens(svc, ids, bad)
        for (w, h), want in {(200, 150): (12, 15, 476, 630), (450, 308): (11, 16, 462, 658),
                             (300, 1200): (29, 8, 1204, 308), (1024, 701): (17, 25, 714, 1036),
                             (2000, 1500): (27, 36, 1134, 1512)}.items():
            got = DI.plan_image_grid(w, h)
            self.assertEqual(got, want)
            self.assertLessEqual(DI.num_image_tokens(got[0], got[1]), 1024)
        buf = io.BytesIO()
        Image.new("RGB", (640, 480), (200, 30, 30)).save(buf, format="PNG")
        with tempfile.TemporaryDirectory() as d:
            enc = D.Ds41ImageInput({})
            enc.dir = Path(d)
            f, n = enc.encode(buf.getvalue())
            raw = Path(f).read_bytes()
            magic, vh, vw, lh, lw, pd, key = struct.unpack("<6iQ", raw[:32])
            self.assertEqual(magic, DI.SVP1)
            self.assertEqual(pd, 588)
            self.assertEqual(n, DI.num_image_tokens(lh, lw))
            self.assertNotEqual(key, 0)
            self.assertEqual(len(raw), 32 + vh * vw * 588 * 4)
            self.assertEqual((lh, lw), ((vh + 2) // 3, (vw + 2) // 3))
            self.assertEqual(enc.encode(buf.getvalue()), (f, n))
        tok_dir = _tok_dir()
        if tok_dir:
            tokens = json.load(open(tok_dir / "vocab.json"))
            tokens = [t for t, _ in sorted(tokens.items(), key=lambda kv: kv[1])]
            tok = D.ST.Tokenizer(tokens, (tok_dir / "merges.txt").read_text(encoding="utf-8").split("\n"),
                                 json.load(open(tok_dir / "token_type.json")))
            ids = tok.encode(p, parse_special=True)
            self.assertEqual(tok.encode(E.IMAGE_PLACEHOLDER, parse_special=True), [D.IMAGE_TOKEN])
            self.assertEqual(ids.count(D.IMAGE_TOKEN), 2)

    def test_tokenizer(self):
        tok_dir = _tok_dir()
        if not tok_dir:
            self.skipTest("ALMOND_TEST_TOK_DIR not set")
        import almond_tokenizer as ST
        tokens = json.load(open(tok_dir / "vocab.json"))
        tokens = [t for t, _ in sorted(tokens.items(), key=lambda kv: kv[1])] if isinstance(tokens, dict) else tokens
        merges = (tok_dir / "merges.txt").read_text(encoding="utf-8").split("\n")
        types = json.load(open(tok_dir / "token_type.json"))
        tok = ST.Tokenizer(tokens, merges, types)
        p = D.Ds41Template().render([{"role": "user", "content": "hi"}])
        ids = tok.encode(p, parse_special=True)
        self.assertEqual(len(tok.encode(E.eos_token, parse_special=True)), 1)
        self.assertEqual(len(tok.encode(E.USER_SP_TOKEN, parse_special=True)), 1)
        self.assertEqual(tok.decode(ids), p)
        import serve.server as S
        svc = S.Service(S.MockEngine(tok, "x"), tok, D.Ds41Template())
        self.assertEqual(svc.stop_ids, set(tok.encode(E.eos_token, parse_special=True)))
        quoted = "the template writes <｜deepseek_image｜> per image, then <｜Assistant｜>; <｜User｜> opens a turn"
        ids = svc.encode_prompt([{"role": "user", "content": "read the file"},
                                 {"role": "assistant", "content": "", "tool_calls": [
                                     {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
                                 {"role": "tool", "tool_call_id": "c1", "content": quoted},
                                 {"role": "user", "content": "and " + quoted}], None, {})
        n = lambda s: ids.count(tok.encode(s, parse_special=True)[0])
        self.assertEqual(n(E.IMAGE_PLACEHOLDER), 0)
        self.assertEqual(n(E.USER_SP_TOKEN), 2)
        self.assertEqual(n(E.ASSISTANT_SP_TOKEN), 2)
        self.assertIn(quoted, tok.decode(ids))
        tools = [{"name": "read", "description": "read a file", "parameters": {"type": "object", "properties": {}}}]
        for thought in ("the model ctx and its metadata", "the model ctx and its metadata;"):
            msgs = [{"role": "user", "content": "what is new?"}]
            prompt = svc.encode_prompt(msgs, tools, {"enable_thinking": True})
            gen = tok.encode(thought)
            extra = tok.encode(S.REASONING_WRAP_UP, parse_special=True)
            snap = svc.continue_prompt(prompt, gen, extra, S.REASONING_WRAP_UP)
            held = snap + tok.encode("Sì: ecco.") + tok.encode(E.eos_token, parse_special=True)
            evs = F.OutputParser(thinking=True, tools=tools, stream_tools=True).feed(
                thought + S.REASONING_WRAP_UP + "Sì: ecco."
            )
            back = msgs + [{"role": "assistant", "reasoning_content": "".join(e.text for e in evs if e.kind == "reasoning"),
                            "content": "".join(e.text for e in evs if e.kind == "content")}, {"role": "user", "content": "e poi?"}]
            ids = svc.encode_prompt(back, tools, {"enable_thinking": True})
            lcp = next((i for i, (x, y) in enumerate(zip(held, ids)) if x != y), min(len(held), len(ids)))
            self.assertGreaterEqual(lcp, len(snap))

    def test_http(self):
        tok_dir = _tok_dir()
        if not tok_dir:
            self.skipTest("ALMOND_TEST_TOK_DIR not set")
        port = _free_port()
        script = "need the file" + E.thinking_end_token + dsml([("read_file", {"path": "a.txt", "lines": 3})])
        py = os.environ.get("ALMOND_TEST_PY") or sys.executable
        proc = subprocess.Popen(
            [py, str(ADAPTERS / "ds41.py"), "--engine", "mock", "--port", str(port),
             "--tokenizer", str(tok_dir), "--script", script, "--script", script,
             "--script", "done" + E.thinking_end_token + "The file says AAA."],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        try:
            for _ in range(120):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                    break
                except Exception:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.5)
            msgs = [{"role": "user", "content": "read a.txt"}]
            r = _post(port, "/v1/chat/completions", {"model": "x", "messages": msgs, "tools": TOOLS})
            ch = r["choices"][0]
            tc = (ch["message"].get("tool_calls") or [{}])[0].get("function", {})
            self.assertEqual(ch.get("finish_reason"), "tool_calls")
            self.assertEqual(tc.get("name"), "read_file")
            self.assertEqual(json.loads(tc.get("arguments", "{}")), {"path": "a.txt", "lines": 3})
            r = _post(port, "/v1/messages", {"model": "x", "max_tokens": 200, "messages": msgs,
                                             "tools": [{"name": "read_file", "description": "Read a file",
                                                        "input_schema": TOOLS[0]["function"]["parameters"]}]})
            tu = [b for b in r.get("content", []) if b.get("type") == "tool_use"]
            self.assertTrue(tu)
            self.assertEqual(tu[0]["name"], "read_file")
            self.assertEqual(tu[0]["input"], {"path": "a.txt", "lines": 3})
            r = _post(port, "/v1/chat/completions", {"model": "x", "messages": msgs})
            self.assertIn("AAA", r["choices"][0]["message"].get("content") or "")
        finally:
            proc.terminate()
            try:
                proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        os.environ["ALMOND_TEST_TOK_DIR"] = sys.argv.pop(1)
    unittest.main()
