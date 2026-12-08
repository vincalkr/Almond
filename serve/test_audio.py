"""serve/test_audio.py - POST /v1/audio/transcriptions and /translations (serve/audio.py): the formats against a stand-in
whisper-cli (no model), and one real transcription when whisper.cpp and its model are there.

    python -m unittest serve.test_audio -v
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import audio  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
JFK = ROOT / "third_party/whisper.cpp/samples/jfk.wav"
MODEL = ROOT / "models/whisper/ggml-large-v3-turbo.bin"
FAKE = r'''#!/usr/bin/env python3
import json, sys
a = sys.argv
out = a[a.index("-of") + 1]
json.dump({"params": {"language": a[a.index("-l") + 1], "translate": "-tr" in a}, "result": {"language": "it"},
           "transcription": [{"offsets": {"from": 0, "to": 1500}, "text": " Ciao"},
                             {"offsets": {"from": 1500, "to": 3723500}, "text": " mondo."}]}, open(out + ".json", "w"))
'''


def form(fields: dict, filename="a.wav", data=b"") -> tuple[bytes, str]:
    b = "AlmondBoundary"
    out = b""
    for k, v in fields.items():
        out += f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    out += (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
            "Content-Type: application/octet-stream\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    return out, f"multipart/form-data; boundary={b}"


def silence_wav() -> bytes:
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * 16000)
    return buf.getvalue()


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not installed")
class Formats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cli = Path(cls.tmp.name) / "whisper-cli"
        cli.write_text(FAKE)
        cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
        model = Path(cls.tmp.name) / "m.bin"
        model.write_bytes(b"x")
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "x", max_context=4096), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.transcriber = audio.Transcriber(model, cli, threads=2)
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.wav = silence_wav()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def post(self, path, fields, data=None, filename="a.wav"):
        body, ctype = form(fields, filename, self.wav if data is None else data)
        r = urllib.request.Request(self.base + path, data=body, headers={"Content-Type": ctype})
        try:
            with urllib.request.urlopen(r, timeout=60) as resp:
                return resp.status, resp.headers.get("Content-Type"), resp.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers.get("Content-Type"), e.read().decode()

    def test_json(self):
        s, ct, body = self.post("/v1/audio/transcriptions", {"model": "whisper-1"})
        self.assertEqual((s, json.loads(body)), (200, {"text": "Ciao mondo."}))

    def test_text_srt_vtt(self):
        self.assertEqual(self.post("/v1/audio/transcriptions", {"response_format": "text"})[2], "Ciao mondo.\n")
        srt = self.post("/v1/audio/transcriptions", {"response_format": "srt"})[2]
        self.assertIn("2\n00:00:01,500 --> 01:02:03,500\nmondo.", srt)
        vtt = self.post("/v1/audio/transcriptions", {"response_format": "vtt"})[2]
        self.assertTrue(vtt.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nCiao"))

    def test_verbose(self):
        b = json.loads(self.post("/v1/audio/translations", {"response_format": "verbose_json"})[2])
        self.assertEqual((b["task"], b["language"], b["duration"], len(b["segments"])), ("translate", "it", 3723.5, 2))

    def test_refused(self):
        self.assertEqual(self.post("/v1/audio/transcriptions", {"response_format": "mp3"})[0], 400)
        self.assertEqual(self.post("/v1/audio/transcriptions", {"language": "../x"})[0], 400)
        self.assertEqual(self.post("/v1/audio/transcriptions", {}, data=b"not audio at all")[0], 400)
        r = urllib.request.Request(self.base + "/v1/audio/transcriptions", data=b"{}",
                                   headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(r, timeout=10)
        self.assertEqual(e.exception.code, 415)


class Seen(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.seen = self.tok.decode(ids)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not installed")
class AudioInChat(unittest.TestCase):
    """input_audio in a chat or Responses request: transcribed into the prompt, or a 400 without --whisper."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cli = Path(cls.tmp.name) / "whisper-cli"
        cli.write_text(FAKE)
        cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
        (Path(cls.tmp.name) / "m.bin").write_bytes(b"x")
        tok = ByteTokenizer()
        cls.engine = Seen(tok, "</think>\n\nok", max_context=8192)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.transcriber = audio.Transcriber(Path(cls.tmp.name) / "m.bin", cli, threads=2)
        import base64
        cls.b64 = base64.b64encode(silence_wav()).decode()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def post(self, path, body):
        r = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=60) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def chat(self):
        return {"model": "m", "max_tokens": 20, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Rispondi a questo:"},
            {"type": "input_audio", "input_audio": {"data": self.b64, "format": "wav"}}]}]}

    def test_transcribed_into_the_prompt(self):
        self.svc.transcriber = self.transcriber
        s, b = self.post("/v1/chat/completions", self.chat())
        self.assertEqual(s, 200, b)
        self.assertIn("[audio, transcribed (it, 3724 s)]\nCiao mondo.", self.engine.seen)
        self.assertIn("Rispondi a questo:", self.engine.seen)

    def test_responses(self):
        self.svc.transcriber = self.transcriber
        s, b = self.post("/v1/responses", {"model": "m", "max_output_tokens": 20, "input": [
            {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": self.b64, "format": "wav"}}]}]})
        self.assertEqual(s, 200, b)
        self.assertIn("Ciao mondo.", self.engine.seen)

    def test_refused_without_whisper(self):
        self.svc.transcriber = None
        s, b = self.post("/v1/chat/completions", self.chat())
        self.assertEqual(s, 400)
        self.assertIn("--whisper", b["error"]["message"])

    def test_bad_audio(self):
        self.svc.transcriber = self.transcriber
        body = self.chat()
        body["messages"][0]["content"][1]["input_audio"] = {"data": "@@@", "format": "wav"}
        self.assertEqual(self.post("/v1/chat/completions", body)[0], 400)
        body["messages"][0]["content"][1]["input_audio"] = {"data": self.b64, "format": "exe"}
        self.assertEqual(self.post("/v1/chat/completions", body)[0], 400)


class Off(unittest.TestCase):
    def test_off(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "x", max_context=4096), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            body, ctype = form({}, data=b"x")
            r = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/audio/transcriptions",
                                       data=body, headers={"Content-Type": ctype})
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(r, timeout=10)
            self.assertEqual(e.exception.code, 501)
        finally:
            httpd.shutdown()
            httpd.server_close()


@unittest.skipUnless(JFK.is_file() and MODEL.is_file() and audio.default_cli(ROOT).is_file() and shutil.which("ffmpeg"),
                     "whisper.cpp, its model or ffmpeg is not there")
class Real(unittest.TestCase):
    def test_jfk(self):
        t = audio.Transcriber(MODEL, audio.default_cli(ROOT))
        ctype, body = t.run({"file": ("jfk.wav", JFK.read_bytes()), "response_format": "verbose_json"})
        b = json.loads(body)
        self.assertEqual(b["language"], "en")
        self.assertIn("ask not what your country can do for you", b["text"])


if __name__ == "__main__":
    unittest.main()
