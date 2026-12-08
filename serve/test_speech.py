"""serve/test_speech.py - POST /v1/audio/speech (serve/speech.py): the text cleaned for speaking, the refusals, and
real speech when Piper's environment and voice are there (spoken, then heard back by whisper when it is there too).

    python -m unittest serve.test_speech -v
"""
from __future__ import annotations

import json
import shutil
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import audio, speech  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VOICE = ROOT / "models/piper/it_IT-paola-medium.onnx"
HAVE = VOICE.is_file() and speech.default_python(ROOT).is_file() and shutil.which("ffmpeg")


class Speakable(unittest.TestCase):
    def test_marks_code_links(self):
        self.assertEqual(speech.speakable("Ecco la **lista**: *a* ~~b~~ snake_case\n```py\nx=1\n```\nfine"),
                         "Ecco la lista: a b snake_case\nfine")
        self.assertEqual(speech.speakable("# Titolo\n- uno\nvedi [qui](http://x.y) e https://z.w"),
                         "Titolo\nuno\nvedi qui e")


def server(speaker):
    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "x", max_context=4096), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
    svc.speaker = speaker
    httpd = serve(svc, port=0)
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def post(base, body):
    r = urllib.request.Request(base + "/v1/audio/speech", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=120) as resp:
            return resp.status, resp.headers.get("Content-Type"), resp.read()
    except urllib.error.HTTPError as e:
        with e:
            return e.code, e.headers.get("Content-Type"), e.read()


class Language(unittest.TestCase):
    def test_guess(self):
        self.assertEqual(speech.guess_language("Il server di Almond adesso parla e ascolta."), "it")
        self.assertEqual(speech.guess_language("The server now speaks and listens to you."), "en")
        self.assertEqual(speech.guess_language("Qwen DeepSeek GLM"), "")


class Off(unittest.TestCase):
    def test_off(self):
        httpd, base = server(None)
        try:
            self.assertEqual(post(base, {"input": "ciao"})[0], 501)
        finally:
            httpd.shutdown()
            httpd.server_close()


@unittest.skipUnless(HAVE, "Piper's environment, its voice or ffmpeg is not there (local/fetch.sh tts)")
class Real(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd, cls.base = server(speech.Speaker(VOICE, speech.default_python(ROOT)))

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def duration(self, data: bytes) -> float:
        import io
        import wave
        with wave.open(io.BytesIO(data)) as w:
            return w.getnframes() / w.getframerate()

    def test_formats(self):
        for fmt, ctype, magic in (("mp3", "audio/mpeg", (b"ID3", b"\xff\xfb", b"\xff\xf3")), ("opus", "audio/ogg", (b"OggS",)),
                                  ("wav", "audio/wav", (b"RIFF",)), ("flac", "audio/flac", (b"fLaC",))):
            s, ct, data = post(self.base, {"model": "tts-1", "input": "Buongiorno.", "voice": "alloy",
                                           "response_format": fmt})
            self.assertEqual((s, ct), (200, ctype), data[:200])
            self.assertTrue(data.startswith(magic), (fmt, data[:8]))

    def test_english_voice_for_english(self):
        sp = speech.Speaker(VOICE, speech.default_python(ROOT))
        if "en_GB-alba-medium" not in sp.voices():
            self.skipTest("no English voice (local/fetch.sh tts)")
        self.assertEqual(sp.pick("alloy", "The meeting is moved to Thursday at three.").name, "en_GB-alba-medium.onnx")
        self.assertEqual(sp.pick(None, "La riunione è spostata a giovedì alle tre.").name, VOICE.name)
        self.assertEqual(sp.pick("it_IT-paola-medium", "The meeting is moved.").name, VOICE.name)   # named: kept

    def test_speed(self):
        normal = self.duration(post(self.base, {"input": "Una frase di prova.", "response_format": "wav"})[2])
        fast = self.duration(post(self.base, {"input": "Una frase di prova.", "response_format": "wav",
                                              "speed": 2})[2])
        self.assertLess(fast, normal * 0.7)

    def test_refused(self):
        for body in ({"input": ""}, {"input": "a", "response_format": "ogg"}, {"input": "a", "speed": 9},
                     {"input": "```\ncode\n```"}):
            self.assertEqual(post(self.base, body)[0], 400, body)

    @unittest.skipUnless((ROOT / "models/whisper/ggml-large-v3-turbo.bin").is_file()
                         and audio.default_cli(ROOT).is_file(), "whisper is not there")
    def test_heard_back(self):
        text = "Domani alle nove compro il pane e trecentoventi grammi di prosciutto."
        data = post(self.base, {"input": text, "response_format": "wav"})[2]
        t = audio.Transcriber(ROOT / "models/whisper/ggml-large-v3-turbo.bin", audio.default_cli(ROOT))
        heard = json.loads(t.run({"file": ("s.wav", data), "language": "it"})[1])["text"].lower()
        for w in ("domani", "pane", "prosciutto"):
            self.assertIn(w, heard)


if __name__ == "__main__":
    unittest.main()
