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

import json
import re
import shutil
import subprocess
import tempfile
import threading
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
        voice = self.pick(req.get("voice"), words)
        words = say_units(words, self.language_of(voice))
        with tempfile.TemporaryDirectory(prefix="almond-tts-") as d:
            wav = Path(d) / "out.wav"
            with self.lock:                     # one at a time: it uses the CPU
                r = subprocess.run([self.python, "-m", "piper", "-m", str(voice), "-f", str(wav),
                                    "--length-scale", f"{1 / speed:.3f}"],
                                   input=words, capture_output=True, text=True, timeout=600)
            if r.returncode != 0 or not wav.is_file():
                raise SpeechError(500, f"piper failed ({r.returncode}): {(r.stderr or r.stdout).strip()[-400:]}")
            ctype, args = FORMATS[fmt]
            if fmt == "wav":
                return ctype, wav.read_bytes()
            r = subprocess.run([self.ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(wav), *args, "pipe:1"],
                               capture_output=True, timeout=600)
            if r.returncode != 0:
                raise SpeechError(500, f"ffmpeg: {r.stderr.decode('utf-8', 'replace').strip()[-300:]}")
            return ctype, r.stdout

    def describe(self) -> dict:
        try:
            cfg = json.loads(self.voice.with_suffix(".onnx.json").read_text())
        except (OSError, ValueError):
            cfg = {}
        return {"default": self.voice.stem, "voices": self.voices(),
                "language": (cfg.get("language") or {}).get("code")}
