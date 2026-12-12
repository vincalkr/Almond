"""serve/test_voxtral.py - VoxtralSpeaker (serve/speech.py): the engine lends its memory around the speech and takes it
back, the voice follows the text's language, Piper speaks when the lend or Voxtral fails, and a chat answer (stream or
not) is spoken under the service's FIFO without waiting on itself.  A fake crispasr and a fake Piper: no GPU, no model.

    python -m unittest serve.test_voxtral -v
"""
from __future__ import annotations

import base64
import io
import json
import shutil
import stat
import sys
import tempfile
import threading
import unittest
import urllib.request
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import speech  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# writes a short WAV where --tts-output says, and its arguments next to it; exits 3 when the text says "FAIL"
FAKE = f"""#!{sys.executable}
import json, sys, wave
a = sys.argv[1:]
out = a[a.index("--tts-output") + 1]
open(out + ".args", "w").write(json.dumps(a))
if "FAIL" in a[a.index("--tts") + 1]:
    sys.exit(3)
w = wave.open(out, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
w.writeframes(b"\\x00\\x00" * 2400); w.close()
"""


class FakePiper:
    def __init__(self):
        self.ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
        self.calls = []

    def voices(self):
        return ["it_IT-paola-medium"]

    def describe(self):
        return {"default": "it_IT-paola-medium"}

    def synth(self, req):
        self.calls.append(req)
        return "audio/wav", b"PIPER"


def wav_seconds(data: bytes) -> float:
    w = wave.open(io.BytesIO(data))
    return w.getnframes() / w.getframerate()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.exe = d / "crispasr"
        self.exe.write_text(FAKE)
        self.exe.chmod(self.exe.stat().st_mode | stat.S_IXUSR)
        self.model = d / "voxtral.gguf"
        self.model.write_bytes(b"x")
        self.piper = FakePiper()
        self.log = []
        self.sp = speech.VoxtralSpeaker(self.model, self.exe, self.piper, device=1)
        self.sp.lend = lambda: self.log.append("lend")
        self.sp.reclaim = lambda: self.log.append("reclaim")

    def tearDown(self):
        self.tmp.cleanup()


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not installed")
class Speaks(Base):
    def test_lend_speak_reclaim(self):
        ctype, data = self.sp.synth({"input": "Ciao, come stai? Oggi è una bella giornata.", "response_format": "wav"})
        self.assertEqual((ctype, self.log, self.piper.calls), ("audio/wav", ["lend", "reclaim"], []))
        self.assertAlmostEqual(wav_seconds(data), 0.1, places=2)

    def test_voice_by_language_and_card(self):
        import re
        seen = []
        real = speech.subprocess.run

        def spy(cmd, **kw):
            seen.append(cmd)
            return real(cmd, **kw)
        speech.subprocess.run = spy
        try:
            self.sp.synth({"input": "Il gatto è sul tavolo e non vuole scendere.", "response_format": "wav"})
            self.sp.synth({"input": "The cat is on the table and it does not want to come down.",
                           "response_format": "wav"})
            self.sp.synth({"input": "x y z", "voice": "it_female", "response_format": "wav"})
        finally:
            speech.subprocess.run = real
        vox = [c for c in seen if c[0] == str(self.exe)]
        self.assertEqual([c[c.index("--voice") + 1] for c in vox], ["it_male", "neutral_male", "it_female"])
        self.assertEqual({c[c.index("--device") + 1] for c in vox}, {"1"})
        self.assertFalse(any(re.search("°", c[c.index("--tts") + 1]) for c in vox))

    def test_units_in_words(self):
        seen = []
        real = speech.subprocess.run
        speech.subprocess.run = lambda cmd, **kw: (seen.append(cmd), real(cmd, **kw))[1]
        try:
            self.sp.synth({"input": "Oggi a Roma ci sono 22°C e il cielo è sereno.", "response_format": "wav"})
        finally:
            speech.subprocess.run = real
        text = next(c for c in seen if c[0] == str(self.exe))
        self.assertIn("22 gradi", text[text.index("--tts") + 1])

    def test_speed_and_format(self):
        ctype, data = self.sp.synth({"input": "Ciao, come stai? È una bella giornata.", "response_format": "opus",
                                     "speed": 2})
        self.assertEqual(ctype, "audio/ogg")
        self.assertTrue(data.startswith(b"OggS"))

    def test_piper_voice_by_name(self):
        self.assertEqual(self.sp.synth({"input": "ciao", "voice": "piper:it_IT-paola-medium"})[1], b"PIPER")
        self.assertEqual(self.piper.calls[0]["voice"], "it_IT-paola-medium")
        self.assertEqual(self.log, [])

    def test_refused_before_lending(self):
        with self.assertRaises(speech.SpeechError):
            self.sp.synth({"input": "ciao", "response_format": "ogg"})
        self.assertEqual(self.log, [])


class FallsBack(Base):
    def test_no_lender(self):
        self.sp.lend = None
        self.assertEqual(self.sp.synth({"input": "Ciao, come stai?"})[1], b"PIPER")
        self.assertIn("cannot lend", self.sp.last_note)

    def test_lend_refused(self):
        def no():
            raise ValueError("ERR nothing to lend")
        self.sp.lend = no
        self.assertEqual(self.sp.synth({"input": "Ciao, come stai?"})[1], b"PIPER")
        self.assertEqual(self.log, [])                     # nothing lent: nothing to take back

    def test_voxtral_fails(self):
        self.assertEqual(self.sp.synth({"input": "Ciao FAIL"})[1], b"PIPER")
        self.assertEqual(self.log, ["lend", "reclaim"])    # the memory is back all the same

    def test_reclaim_retried(self):
        tries = []

        def late():
            tries.append(1)
            if len(tries) < 3:
                raise ValueError("ERR the lent memory is not free yet")
        self.sp.reclaim = late
        self.sp.synth({"input": "Ciao, come stai?", "response_format": "wav"})
        self.assertEqual((len(tries), self.sp.owed), (3, False))


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not installed")
class ChatAnswers(Base):
    """A spoken chat answer: the speech takes the FIFO after the answer has let it go (a stream must not wait on
    itself)."""

    def setUp(self):
        super().setUp()
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nCiao, sono il tuo assistente.", max_context=8192), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))
        held = []
        self.sp.lend = lambda: (held.append(self.svc.fifo.locked()), self.log.append("lend"))
        self.held = held
        self.sp.fifo = self.svc.fifo
        self.svc.speaker = self.sp
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        super().tearDown()

    def chat(self, **extra):
        body = {"model": "m", "max_tokens": 100, "messages": [{"role": "user", "content": "ciao"}],
                "modalities": ["text", "audio"], "audio": {"format": "wav"}, **extra}
        r = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        out = {}

        def go():
            with urllib.request.urlopen(r, timeout=60) as resp:
                out["raw"] = resp.read().decode()
        t = threading.Thread(target=go, daemon=True)
        t.start()
        t.join(20)
        self.assertFalse(t.is_alive(), "the spoken answer waited on the FIFO it holds")
        return out["raw"]

    def test_message_audio(self):
        a = json.loads(self.chat())["choices"][0]["message"]["audio"]
        self.assertAlmostEqual(wav_seconds(base64.b64decode(a["data"])), 0.1, places=2)
        self.assertEqual((self.log, self.held), (["lend", "reclaim"], [True]))

    def test_stream(self):
        raw = self.chat(stream=True)
        chunks = [json.loads(x[6:]) for x in raw.splitlines() if x.startswith("data: {")]
        self.assertEqual(sum(1 for c in chunks if c["choices"] and c["choices"][0]["delta"].get("audio")), 1)
        self.assertEqual(self.log, ["lend", "reclaim"])


class Chosen(unittest.TestCase):
    """local/voice.json (local/fetch.sh voxtral) turns Voxtral on in launch.py, its voices reach the server."""

    def test_voice_conf_to_env(self):
        import os
        sys.path.insert(0, str(ROOT / "tools" / "cli"))
        import launch
        from serve import server
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for f in ("voice.json", "v.gguf", "crispasr", "paola.onnx"):
                (d / f).write_text("x")
            (d / "voice.json").write_text(json.dumps({"engine": "voxtral", "voices": {"it": "it_female",
                                                                                     "en": "nobody"}}))
            keep = {k: os.environ.pop(k, None) for k in ("ALMOND_TTS_VOICE", "ALMOND_TTS_VOXTRAL",
                                                         "ALMOND_TTS_VOXTRAL_VOICES")}
            names = ("VOICE_CONF", "VOXTRAL_GGUF", "VOXTRAL_EXE", "PIPER_VOICE")
            old = [getattr(launch, n) for n in names]
            for n, f in zip(names, ("voice.json", "v.gguf", "crispasr", "paola.onnx")):
                setattr(launch, n, d / f)
            try:
                launch.voxtral_env()
                self.assertEqual(os.environ["ALMOND_TTS_VOXTRAL"], str(d / "v.gguf"))
                self.assertEqual(server.voxtral_voices_env(), {"it": "it_female"})     # an unknown voice is dropped
                for k in keep:
                    os.environ.pop(k, None)
                (d / "crispasr").unlink()                                             # not built: Piper as before
                launch.voxtral_env()
                self.assertNotIn("ALMOND_TTS_VOXTRAL", os.environ)
            finally:
                for n, v in zip(names, old):
                    setattr(launch, n, v)
                for k, v in keep.items():
                    os.environ.pop(k, None)
                    if v is not None:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
