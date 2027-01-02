"""serve/audio.py - OpenAI's POST /v1/audio/transcriptions and /v1/audio/translations through whisper.cpp's
whisper-cli, on the CPU (the cards hold the chat model).  Off unless the server starts with --whisper-model FILE (or
"whisper_model" in the config).

    multipart/form-data: file (any format ffmpeg reads), model (ignored: the server's), language (ISO-639-1; unset:
    detected), prompt, response_format (json | text | srt | vtt | verbose_json), temperature

The audio goes through ffmpeg to 16 kHz mono WAV in a private temporary folder, then whisper-cli (-oj) runs on it;
one transcription at a time.  Measured on this machine (24 threads, 16 used; large-v3-turbo F16, 2026-11-29): 11 s of
speech in 2.55 s, 110 s in 10.3 s, 1.9 GB of RAM while it runs.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

FORMATS = ("json", "text", "srt", "vtt", "verbose_json")
MAX_SECONDS = 4 * 3600          # whisper-cli's time limit for one file


class AudioError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def default_cli(root: Path) -> Path:
    env = os.environ.get("ALMOND_WHISPER_CLI", "").strip()
    if env:
        p = Path(env)
        if p.is_file():
            return p
    return root / "third_party" / "whisper.cpp" / "build" / "bin" / "whisper-cli"


def parse_form(content_type: str, body: bytes) -> dict:
    """The multipart form's fields: {"file": (filename, bytes), name: text, ...}."""
    import email.parser
    import email.policy
    if not content_type.startswith("multipart/form-data"):
        raise AudioError(415, "send multipart/form-data with a file field")
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body)
    out = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        data = part.get_payload(decode=True) or b""
        if name == "file":
            out["file"] = (part.get_filename() or "audio", data)
        elif name:
            out[name] = data.decode("utf-8", "replace").strip()
    if "file" not in out or not out["file"][1]:
        raise AudioError(400, "the form has no file (or it is empty)")
    return out


def ts(ms: int, sep: str) -> str:
    h, ms = divmod(int(ms), 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def render(result: dict, fmt: str, task: str) -> tuple[str, str]:
    """-> (content type, body) of whisper-cli's JSON in OpenAI's format."""
    segs = [s for s in result.get("transcription") or [] if (s.get("text") or "").strip()]
    text = "".join(s["text"] for s in segs).strip()
    if fmt == "text":
        return "text/plain; charset=utf-8", text + "\n"
    if fmt == "srt":
        return "text/plain; charset=utf-8", "\n".join(
            f"{i}\n{ts(s['offsets']['from'], ',')} --> {ts(s['offsets']['to'], ',')}\n{s['text'].strip()}\n"
            for i, s in enumerate(segs, 1))
    if fmt == "vtt":
        return "text/vtt; charset=utf-8", "WEBVTT\n\n" + "\n".join(
            f"{ts(s['offsets']['from'], '.')} --> {ts(s['offsets']['to'], '.')}\n{s['text'].strip()}\n" for s in segs)
    if fmt == "verbose_json":
        end = segs[-1]["offsets"]["to"] / 1000 if segs else 0.0
        return "application/json", json.dumps({
            "task": task, "language": (result.get("result") or {}).get("language"), "duration": end, "text": text,
            "segments": [{"id": i, "start": s["offsets"]["from"] / 1000, "end": s["offsets"]["to"] / 1000,
                          "text": s["text"].strip()} for i, s in enumerate(segs)]}, ensure_ascii=False)
    return "application/json", json.dumps({"text": text}, ensure_ascii=False)


class Transcriber:
    def __init__(self, model: str, cli: str | Path, threads: int | None = None, ffmpeg: str | None = None):
        self.model, self.cli = str(model), str(cli)
        # words whisper should expect (names it would otherwise mishear), used when a request brings no prompt of
        # its own: ALMOND_WHISPER_PROMPT or "whisper_prompt" in the config.  Off by default: on 5 Italian clips
        # (2026-12-08) "Qwen" came back right with it and nothing came back worse, too little to make it a default
        self.default_prompt = os.environ.get("ALMOND_WHISPER_PROMPT", "")
        self.threads = threads or max(1, min(16, (os.cpu_count() or 4) - 2))
        self.ffmpeg = ffmpeg or shutil.which("ffmpeg")
        self.lock = threading.Lock()
        problems = [f"no file {p}" for p in (self.model, self.cli) if not Path(p).is_file()]
        if not self.ffmpeg:
            problems.append("ffmpeg is not installed")
        if problems:
            raise ValueError("; ".join(problems))

    def run(self, form: dict, task: str = "transcribe") -> tuple[str, str]:
        fmt = form.get("response_format") or "json"
        if fmt not in FORMATS:
            raise AudioError(400, f"response_format: one of {', '.join(FORMATS)}")
        lang = (form.get("language") or "auto").lower()
        if lang != "auto" and not re.fullmatch(r"[a-z]{2,3}", lang):
            raise AudioError(400, "language: an ISO-639-1 code (it, en, ...)")
        try:
            temp = float(form.get("temperature") or 0)
        except ValueError:
            raise AudioError(400, "temperature: a number 0-1")
        if not 0 <= temp <= 1:
            raise AudioError(400, "temperature: a number 0-1")
        name, data = form["file"]
        with tempfile.TemporaryDirectory(prefix="almond-audio-") as d:
            src, wav, out = Path(d) / "in", Path(d) / "in.wav", Path(d) / "out"
            src.write_bytes(data)
            r = subprocess.run([self.ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(src), "-t", str(MAX_SECONDS),
                                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-y", str(wav)],
                               capture_output=True, text=True, timeout=600)
            if r.returncode != 0 or not wav.is_file():
                raise AudioError(400, f"{name}: not audio ffmpeg can read ({r.stderr.strip()[:300]})")
            cmd = [self.cli, "-m", self.model, "-f", str(wav), "-t", str(self.threads), "-np", "-oj", "-of", str(out),
                   "-l", lang, "-tp", str(temp)]
            if task == "translate":
                cmd.append("-tr")
            if form.get("prompt") or self.default_prompt:
                cmd += ["--prompt", form.get("prompt") or self.default_prompt]
            with self.lock:                     # one at a time: it uses most of the CPU
                r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=MAX_SECONDS)
            if r.returncode != 0 or not out.with_suffix(".json").is_file():
                raise AudioError(500, f"whisper-cli failed ({r.returncode}): {(r.stderr or r.stdout).strip()[-500:]}")
            result = json.loads(out.with_suffix(".json").read_text(encoding="utf-8", errors="replace"))
        return render(result, fmt, task)
