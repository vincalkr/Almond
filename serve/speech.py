"""serve/speech.py - OpenAI's POST /v1/audio/speech through Piper (piper-tts 1.8, GPL-3.0, in its own environment
third_party/piper-venv and run as a separate program), on the CPU.  Off unless the server starts with --tts-voice
FILE (or "tts_voice" in the config, or ./almond serve --tts).

    {"input": TEXT, "voice": NAME, "response_format": "mp3" | "opus" | "wav" | "flac" | "aac" | "pcm", "speed": 0.25-4}

"voice": the stem of a Piper voice in the voice's folder (it_IT-paola-medium), or anything else for the default one;
"model" is ignored.  The text is cleaned for speaking (Markdown marks, code blocks and links' addresses left out).
Measured on this machine (2026-11-29, it_IT-paola-medium): an Italian sentence of 4.0 s spoken in 0.40 s, 240 MB of
RAM while it runs; whisper large-v3-turbo transcribed it back word for word.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

FORMATS = {"mp3": ("audio/mpeg", ["-c:a", "libmp3lame", "-q:a", "4", "-f", "mp3"]),
           "opus": ("audio/ogg", ["-c:a", "libopus", "-b:a", "48k", "-f", "ogg"]),
           "wav": ("audio/wav", ["-f", "wav"]),
           "flac": ("audio/flac", ["-f", "flac"]),
           "aac": ("audio/aac", ["-c:a", "aac", "-f", "adts"]),
           "pcm": ("audio/pcm", ["-f", "s16le", "-ar", "24000", "-ac", "1"])}   # OpenAI's pcm: 24 kHz 16-bit mono
MAX_CHARS = 20000


class SpeechError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


# the most frequent short words of each language the voices speak: a text is the language whose words it has most of
COMMON = {
    "it": set("il lo la i gli le un una di da in con su per tra fra e è non che chi come più ma o se anche questo "
              "questa sono hai ho ha del della dei delle nel nella al alla ci si mi ti ne".split()),
    "en": set("the a an of to in on for with and or is are was were be been it this that these those not but you "
              "your i we they he she at by from as have has had do does will would can".split()),
}


def guess_language(text: str) -> str:
    """'it', 'en' or '' (too few common words to tell): which language a text is, to pick a voice that speaks it."""
    words = re.findall(r"[a-zàèéìòù']+", text.lower())
    scores = {lang: sum(w in common for w in words) for lang, common in COMMON.items()}
    best = max(scores, key=scores.get)
    others = max(v for k, v in scores.items() if k != best)
    return best if scores[best] >= 2 and scores[best] > 1.5 * others else ""


# symbols a voice reads wrong (whisper heard "28-30°C" spoken by the Italian voice as "28-30 gradici"), said in words
UNITS = {"it": (("°C", " gradi"), ("°F", " gradi Fahrenheit"), ("°", " gradi"), ("%", " per cento"), ("€", " euro"),
                ("km/h", " chilometri orari"), ("&", " e ")),
         "en": (("°C", " degrees Celsius"), ("°F", " degrees Fahrenheit"), ("°", " degrees"), ("%", " percent"),
                ("€", " euros"), ("km/h", " kilometres an hour"), ("&", " and "))}


def say_units(text: str, lang: str) -> str:
    for sym, words in UNITS.get(lang or "it", ()):
        text = text.replace(sym, words)
    return re.sub(r"[ \t]+", " ", text)


def default_python(root: Path) -> Path:
    env = os.environ.get("ALMOND_PIPER_PYTHON", "").strip()
    if env:
        p = Path(env)
        if p.is_file():
            return p
    if os.environ.get("ALMOND_PIPER_SITE", "").strip():
        sys_py = shutil.which("python3")
        if sys_py:
            return Path(sys_py)
    return root / "third_party" / "piper-venv" / "bin" / "python"


def speakable(text: str) -> str:
    """A model's answer as words to say: no code blocks, Markdown marks, URLs or tables' rules."""
    t = re.sub(r"```.*?```", " ", text, flags=re.S)                  # code is not read aloud
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)                       # images
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)                    # links: their text
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"(?m)^\s*\|?[-:| ]{3,}\|?\s*$", " ", t)               # table rules
    t = re.sub(r"(?m)^\s{0,3}(#{1,6}|>|[-*+]|\d+[.)])\s+", "", t)     # headings, quotes, list marks
    t = re.sub(r"(\*\*|\*|~~)(\S(?:.*?\S)?)\1", r"\2", t)          # bold, italics, strike: their text
    t = re.sub(r"(?<!\w)__(\S(?:.*?\S)?)__(?!\w)", r"\1", t)
    t = re.sub(r"[*~#|]+", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n", t).strip()



def checked(req: dict) -> tuple[str, str, float]:
    """A /v1/audio/speech request's (words to say, format, speed); SpeechError 400 on a bad one."""
    text = req.get("input")
    if not isinstance(text, str) or not text.strip():
        raise SpeechError(400, "input: the text to say")
    if len(text) > MAX_CHARS:
        raise SpeechError(400, f"input: at most {MAX_CHARS} characters")
    fmt = req.get("response_format") or "mp3"
    if fmt not in FORMATS:
        raise SpeechError(400, f"response_format: one of {', '.join(FORMATS)}")
    try:
        speed = float(req.get("speed") or 1.0)
    except (TypeError, ValueError):
        raise SpeechError(400, "speed: a number 0.25-4")
    if not 0.25 <= speed <= 4:
        raise SpeechError(400, "speed: a number 0.25-4")
    words = speakable(text) if req.get("clean", True) is not False else text
    if not words:
        raise SpeechError(400, "input: nothing to say once code and marks are left out")
    return words, fmt, speed


def encode(ffmpeg: str, wav: Path, fmt: str, speed: float = 1.0) -> tuple[str, bytes]:
    """A WAV file as the asked format -> (content type, bytes); `speed` (ffmpeg's atempo) for a voice without its own."""
    ctype, args = FORMATS[fmt]
    if fmt == "wav" and speed == 1.0:
        return ctype, wav.read_bytes()
    tempo = ["-filter:a", ",".join(_atempo(speed))] if speed != 1.0 else []
    r = subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(wav), *tempo, *args, "pipe:1"],
                       capture_output=True, timeout=600)
    if r.returncode != 0:
        raise SpeechError(500, f"ffmpeg: {r.stderr.decode('utf-8', 'replace').strip()[-300:]}")
    return ctype, r.stdout


def _atempo(speed: float) -> list[str]:
    out = []                                            # atempo takes 0.5-2 per filter: chained for 0.25 and 4
    while speed > 2:
        out.append("atempo=2"); speed /= 2
    while speed < 0.5:
        out.append("atempo=0.5"); speed /= 0.5
    return out + [f"atempo={speed:.4f}"]


class Speaker:
    def __init__(self, voice: str | Path, python: str | Path, ffmpeg: str | None = None):
        self.voice, self.python = Path(voice), str(python)
        self.ffmpeg = ffmpeg or shutil.which("ffmpeg")
        self.lock = threading.Lock()
        self.auto_reply = None              # "auto": a chat request that brought audio gets a spoken answer too
        problems = [f"no file {p}" for p in (self.voice, Path(self.python)) if not Path(p).is_file()]
        if not self.ffmpeg:
            problems.append("ffmpeg is not installed")
        if problems:
            raise ValueError("; ".join(problems))

    def voices(self) -> list[str]:
        return sorted(p.stem for p in self.voice.parent.glob("*.onnx") if p.with_suffix(".onnx.json").is_file())

    def language_of(self, path: Path) -> str:
        try:
            return (json.loads(path.with_suffix(".onnx.json").read_text()).get("language") or {}).get("family") or ""
        except (OSError, ValueError):
            return ""

    def pick(self, name, text: str = "") -> Path:
        """The voice the request names; else, with "voice" unset or a name this server does not have (OpenAI's
        "alloy"), the voice of the text's language among those in the folder (guess_language), else the default."""
        if isinstance(name, str) and name in self.voices():
            return self.voice.parent / (name + ".onnx")
        lang = guess_language(text)
        if lang and self.language_of(self.voice) != lang:
            for v in self.voices():
                p = self.voice.parent / (v + ".onnx")
                if self.language_of(p) == lang:
                    return p
        return self.voice

    def synth(self, req: dict) -> tuple[str, bytes]:
        words, fmt, speed = checked(req)
        voice = self.pick(req.get("voice"), words)
        words = say_units(words, self.language_of(voice))
        with tempfile.TemporaryDirectory(prefix="almond-tts-") as d:
            wav = Path(d) / "out.wav"
            run_env = os.environ.copy()
            piper_site = run_env.get("ALMOND_PIPER_SITE", "").strip()
            if piper_site:
                prev_pp = run_env.get("PYTHONPATH", "").strip()
                run_env["PYTHONPATH"] = f"{piper_site}{os.pathsep}{prev_pp}" if prev_pp else piper_site
            with self.lock:                     # one at a time: it uses the CPU
                r = subprocess.run([self.python, "-m", "piper", "-m", str(voice), "-f", str(wav),
                                    "--length-scale", f"{1 / speed:.3f}"],
                                   input=words, capture_output=True, text=True, timeout=600, env=run_env)
            if r.returncode != 0 or not wav.is_file():
                raise SpeechError(500, f"piper failed ({r.returncode}): {(r.stderr or r.stdout).strip()[-400:]}")
            return encode(self.ffmpeg, wav, fmt)

    def describe(self) -> dict:
        try:
            cfg = json.loads(self.voice.with_suffix(".onnx.json").read_text())
        except (OSError, ValueError):
            cfg = {}
        return {"default": self.voice.stem, "voices": self.voices(),
                "language": (cfg.get("language") or {}).get("code")}


VOXTRAL_VOICES = ("casual_female", "casual_male", "cheerful_female", "neutral_female", "neutral_male", "pt_male",
                  "pt_female", "nl_male", "nl_female", "it_male", "it_female", "fr_male", "fr_female", "es_male",
                  "es_female", "de_male", "de_female", "ar_male", "hi_male", "hi_female")   # the GGUF's voice_names
VOXTRAL_NEED_MB = 5632      # card memory it needs: 5.1 GB at most measured (Q8_0, 2026-12-12), plus a margin


class LendingSpeaker:
    """A voice run on the first card of the model's engine, as a separate program, in memory the engine lends it
    between requests: under the service's FIFO the engine frees the tail of its weights (VLEND, as for the on-demand
    image encoder), the program speaks and ends, the engine takes its memory back (VRECLAIM).  Piper (`fallback`)
    speaks when the engine cannot lend (DeepSeek, Hy4, a model on two cards) or the program fails.  A subclass names
    its voices and how to run it (`command`)."""

    kind = ""
    VOICES: tuple = ()
    NEED_MB = 0
    BY_LANG: dict = {}

    def __init__(self, model: str | Path, exe: str | Path, fallback: Speaker, device: int = 0,
                 voices: dict | None = None):
        self.model, self.exe, self.fallback, self.device = Path(model), str(exe), fallback, device
        self.ffmpeg = fallback.ffmpeg
        self.by_lang = {**self.BY_LANG, **(voices or {})}
        self.lend = self.reclaim = None          # callables, wired by the server (None: the engine cannot lend)
        self.fifo = contextlib.nullcontext()     # the service's FIFO: no request runs while the memory is lent
        self.ensure_loaded = None
        self.owed = False                        # the engine's memory is not back yet
        self.auto_reply = None
        self.last_note = ""                      # why the last answer was Piper's (for the log)
        problems = [f"no file {p}" for p in (self.model, Path(self.exe)) if not Path(p).exists()]
        if problems:
            raise ValueError("; ".join(problems))

    def command(self, words: str, voice: str, lang: str, wav: Path) -> tuple[list[str], dict | None]:
        raise NotImplementedError

    def voices(self) -> list[str]:
        return list(self.VOICES) + [f"piper:{v}" for v in self.fallback.voices()]

    def describe(self) -> dict:
        return {"engine": self.kind, "model": self.model.name, "voices_by_language": self.by_lang,
                "lends": self.lend is not None, "fallback": self.fallback.describe()}

    def settle(self) -> bool:
        """The engine takes back what an earlier speech borrowed; the driver frees an ended process's memory within
        moments, so a refusal is retried for up to 10 s."""
        for _ in range(40):
            if not self.owed:
                return True
            try:
                self.reclaim()
                self.owed = False
            except ValueError:
                time.sleep(0.25)
        return not self.owed

    def synth(self, req: dict) -> tuple[str, bytes]:
        name = req.get("voice")
        if isinstance(name, str) and name.startswith("piper:"):
            return self.fallback.synth(dict(req, voice=name[6:]))
        words, fmt, speed = checked(req)
        lang = guess_language(words) or "it"
        voice = name if name in self.VOICES else self.by_lang.get(lang, self.by_lang["it"])
        words = say_units(words, lang)
        if self.lend is None:
            self.last_note = "the engine cannot lend card memory"
            return self.fallback.synth(req)
        with tempfile.TemporaryDirectory(prefix=f"almond-{self.kind}-") as d:
            wav = Path(d) / "out.wav"
            with self.fifo:
                if self.ensure_loaded is not None:
                    self.ensure_loaded()
                if not self.settle():
                    self.last_note = "the memory of an earlier speech is not back yet"
                    return self.fallback.synth(req)
                try:
                    self.lend()
                except ValueError as e:
                    self.last_note = f"the engine did not lend: {e}"
                    return self.fallback.synth(req)
                self.owed = True
                try:
                    cmd, env = self.command(words, voice, lang, wav)
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                                       env=None if env is None else {**os.environ, **env})
                finally:
                    if not self.settle():
                        print("[almond] text to speech: the engine has not taken its memory back yet; it is tried "
                              "again before the next speech", flush=True)
            if r.returncode != 0 or not wav.is_file():
                self.last_note = f"{self.kind} failed ({r.returncode}): {(r.stderr or r.stdout).strip()[-300:]}"
                print(f"[almond] text to speech: {self.last_note}; Piper speaks instead", flush=True)
                return self.fallback.synth(req)
            self.last_note = ""
            return encode(self.ffmpeg, wav, fmt, speed)


class VoxtralSpeaker(LendingSpeaker):
    """Mistral's Voxtral 4B TTS (CC BY-NC 4.0; the Q8_0 GGUF run by CrispASR's crispasr).  Measured (RX 7900 XTX,
    2026-12-12): an Italian text of 12-17 s spoken in 3.4-4.8 s with the model's load, against 31-37 s on 12 CPU
    threads; through the server with the lend 6.4 s for 15.4 s; models/tts-trial/REPORT.md."""

    kind, VOICES, NEED_MB = "voxtral", VOXTRAL_VOICES, VOXTRAL_NEED_MB
    BY_LANG = {"it": "it_male", "en": "neutral_male"}   # local/voice.json (local/fetch.sh voxtral) chooses others

    def command(self, words, voice, lang, wav):
        return [self.exe, "--backend", "voxtral-tts", "-m", str(self.model), "--device", str(self.device),
                "--tts", words, "--voice", voice, "--tts-output", str(wav)], None

