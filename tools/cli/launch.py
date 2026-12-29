#!/usr/bin/env python3
"""launch - starts the router or one model's server: what `./almond serve` does.

  ./almond serve                 the router: every model in local/router.json behind one address
                                 (tools/router/almond_router.py), loaded on demand when requested.
                                 The chat (./almond) starts it automatically when nothing answers.
  ./almond serve --router        the same (explicit)
  ./almond serve --host 0.0.0.0 --api-key KEY
                                 expose the router to other PCs on the network (required: --api-key or ALMOND_API_KEY)
  ./almond serve --lan           same as --host 0.0.0.0, reusing or creating local/api-key.txt (chmod 600) if no key is set
  ./almond serve -m ds41         DeepSeek-V4.1-Flash-1214 on cards 0 and 1 (alias: --model deepseek);
                                 --gpu 1 for one card, --gpu 0,1 for two
  ./almond serve -m glm          GLM-5.3-Flash (GSQ-RCO 3.5bit): local/glm-local.json (-vision with its encoder)
  ./almond serve -m qwen         Qwen3.8-Flash-Next (UD-Q4_K_XL): local/qwen-local.json
  ./almond serve -m qwen27       Qwen3.8-27B (dense): local/qwen27-local.json (-vision with its encoder);
                                 --config local/qwen27-q8-local.json for the Q8_0 on two cards
  ./almond serve -m hy4          Hy4.1-flash: local/hy41-local.json (-vision with its encoder)
  ./almond serve -m glimmer      Muse Glimmer 1.5 (30B dense; aliases: muse-glimmer, muse-glimmer-1.5)
  ./almond serve -m mistral      Mistral 5 Nano (aliases: mistral-nano, nemochonk)
  ./almond serve --config FILE   that configuration (the model is inferred from its engine flags if -m is omitted)
  ./almond serve --port PORT     listen on PORT (default: 8150)
  ./almond serve --session-log [DIR]
                                 write every request and answer to DIR/<date>.jsonl (default: local/session-log;
                                 works with the router too via ALMOND_SESSION_LOG)
  ./almond serve --whisper       POST /v1/audio/transcriptions and /translations (whisper.cpp large-v3-turbo on the
                                 CPU, serve/audio.py); with the router for every model; local/fetch.sh whisper
  ./almond serve --embed         POST /v1/embeddings (EmbeddingGemma 2 on the CPU; serve/embed.py); local/fetch.sh
                                 embedding
  ./almond serve --voice-replies --whisper and --tts, and a chat request that brings audio (input_audio) gets the
                                 answer spoken too (message.audio), as OpenAI's "modalities": ["text", "audio"] asks
  ./almond serve --tts           POST /v1/audio/speech (Piper, it_IT-paola-medium, on the CPU; serve/speech.py);
                                 local/fetch.sh tts
  ./almond serve --voxtral       --tts with Voxtral 4B TTS (more natural) on the model's first card, in memory the
                                 engine lends it while it speaks (GLM, Qwen, Qwen3.8-27B; Piper otherwise);
                                 on by itself once chosen in local/fetch.sh voxtral (local/voice.json)
  ./almond serve --ctx 1m        the context window (tokens, or 128k / 256k / 1m), in a copy of the configuration
                                 (ALMOND_CTX the same; the router's models inherit it)

--gpu picks DeepSeek's configuration: local/ds41-local-vision.json for two cards, local/ds41-local-1gpu-vision.json for
one; without the vision encoder in models/vision-1214 (the 1214 pack carries the image routing bias itself)
the text-only ones (local/ds41-local.json, local/ds41-local-1gpu.json).  Passing --gpu alone implies -m ds41.
--config FILE uses that file instead.  ./almond stop stops this folder's servers.  The settings and the measured
numbers: docs/ds4/, docs/MODELS.md.

Standard library only: it runs under any python3 and starts the server with the one that has the server's packages.
"""
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    _mp = Path(sys._MEIPASS)
    for _p in (str(_mp / "tools" / "common"), str(_mp / "tools"), str(_mp)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
else:
    _tc = str(Path(__file__).resolve().parents[1] / "common")
    if _tc not in sys.path:
        sys.path.insert(0, _tc)
import client as _client  # noqa: E402

ROOT = _client.resolve_root(__file__, parents=2)
PT = "/usr/local/sbin/almond-power-tune"
LOGO = r"""
    _    _     __  __  ___  _   _ ____
   / \  | |   |  \/  |/ _ \| \ | |  _ \
  / _ \ | |   | |\/| | | | |  \| | | | |
 / ___ \| |___| |  | | |_| | |\  | |_| |
/_/   \_\_____|_|  |_|\___/|_| \_|____/
"""


def logo():
    """The same header as the chat's, once per start from a terminal: not for the router's children (they inherit
    ALMOND_NO_LOGO from it) nor for --describe."""
    if os.environ.get("ALMOND_NO_LOGO") or not sys.stderr.isatty():
        return
    os.environ["ALMOND_NO_LOGO"] = "1"
    print(f"\x1b[1;36m{LOGO}\x1b[0m", file=sys.stderr, flush=True)


SHIMS = {"ds41": "serve/adapters/ds41.py", "glm": "serve/adapters/glm.py",
         "qwen": "serve/adapters/qwen.py", "qwen27": "serve/adapters/qwen.py",
         "hy4": "serve/adapters/hy4.py",
         "glimmer": "serve/adapters/glimmer.py", "mistral": "serve/adapters/mistral.py"}
SERVERS = (r"(serve/adapters/(ds41|glm|qwen|hy4|glimmer|mistral)|tools/router/almond_router)[.]py")


def say(text: str):
    print(f"almond serve: {text}", file=sys.stderr, flush=True)


def fail(text: str):
    raise SystemExit(f"almond serve: {text}")


def server_python() -> str:
    """The server needs the standard library plus pillow, psutil, regex and jinja2: this repository's own venv, a
    venv/ next to it, or any python3 that has them; ALMOND_PY=/path/to/python forces one."""
    if getattr(sys, "frozen", False):
        return sys.executable
    import shutil
    for cand in (os.environ.get("ALMOND_PY", ""), str(ROOT / ".venv/bin/python"), shutil.which("python3") or "",
                 str(ROOT / "venv/bin/python")):
        if cand and os.access(cand, os.X_OK) and subprocess.run(
                [cand, "-c", "import PIL, psutil, regex, jinja2"], capture_output=True).returncode == 0:
            return cand
    fail("no python with pillow, psutil, regex and jinja2 found.\n"
         "  make one:        python3 -m venv .venv && .venv/bin/pip install pillow psutil regex jinja2\n"
         "  or point at one: ALMOND_PY=/path/to/python ./almond serve")


def _pack_geometry(args: list[str]) -> tuple[int, int] | None:
    """(layers, experts) read from --pack's native_experts.txt, or None."""
    if "--pack" not in args or args.index("--pack") + 1 >= len(args):
        return None
    ne = _resolve_path(args[args.index("--pack") + 1]) / "native_experts.txt"
    if not ne.is_file():
        return None
    import re
    text = ne.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"n_expert\s+(\d+)", text)
    if not match:
        return None
    layers = sum(1 for ln in text.splitlines() if ln and not ln.startswith("#"))
    experts = int(match.group(1))
    return (layers, experts) if layers > 0 and experts > 0 else None


def _seed_expert_profile(prof: Path, model: str, args: list[str]) -> None:
    """Seed a missing expert profile using the shipped file when its STRP geometry matches --pack,
    otherwise generate an expert-major STRP v1 file with the pack's geometry."""
    import shutil
    import struct
    want = _pack_geometry(args) if model == "qwen" else None
    shipped = ROOT / f"tools/models/{model}/data/expert-profile-{model}.bin"
    if shipped.is_file():
        if want is None:
            prof.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(shipped, prof)
            return
        with open(shipped, "rb") as f:
            hdr = f.read(24)
        if len(hdr) == 24 and hdr[:4] == b"STRP":
            _, s_l, s_e, _, _ = struct.unpack("<5I", hdr[4:])
            if (s_l, s_e) == want:
                prof.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(shipped, prof)
                return
    if want is not None:
        n_l, n_e = want
        pairs = [(l, e) for e in range(n_e) for l in range(n_l)]
        rank = [0] * (n_l * n_e)
        for r, (l, e) in enumerate(pairs):
            rank[l * n_e + e] = r
        prof.parent.mkdir(parents=True, exist_ok=True)
        with open(prof, "wb") as f:
            f.write(b"STRP" + struct.pack("<5I", 1, n_l, n_e, len(pairs), len(pairs)))
            for l, e in pairs:
                f.write(struct.pack("<2H", l, e))
            f.write(struct.pack(f"<{len(rank)}i", *rank))


def _models_path(rel: str) -> Path:
    env_m = os.environ.get("ALMOND_MODELS_DIR", "").strip()
    if env_m:
        p = Path(env_m)
        if p.is_dir():
            return p / rel
    return ROOT / "models" / rel


def _resolve_path(p: str) -> Path:
    if os.path.isabs(p):
        return Path(p)
    if p.startswith("models/"):
        return _models_path(p[len("models/"):])
    return ROOT / p


def _ensure_lan_key() -> str:
    p = ROOT / "local" / "api-key.txt"
    if p.is_file():
        key = p.read_text(encoding="utf-8").strip()
        if key:
            return key
    import secrets
    key = secrets.token_urlsafe(24)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(key + "\n")
    return key


def parse(argv: list) -> tuple:
    """-m/--model, --gpu, --config, --ctx, --port, --session-log, --lan and --router are taken out; the rest go to
    the server. When none of --model, --config, --gpu or --router is given, the router starts by default."""
    o = {"gpu": "", "config": "", "model": "ds41", "router": False, "ctx": os.environ.get("ALMOND_CTX", ""),
         "port": "", "lan": False}
    has_model = has_config = has_gpu = False
    rest, i = [], 0
    while i < len(argv):
        a = argv[i]
        key, eq, val = a.partition("=")
        if key == "-m":
            key = "--model"
        if key in ("--gpu", "--config", "--model", "--ctx", "--port"):
            if not eq:
                if i + 1 >= len(argv):
                    fail(f"{a} needs a value")
                i += 1
                val = argv[i]
            o[key[2:]] = val
            if key == "--model":
                has_model = True
            elif key == "--config":
                has_config = True
            elif key == "--gpu":
                has_gpu = True
        elif key == "--session-log":
            if eq:
                log_dir = val
            elif i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                i += 1
                log_dir = argv[i]
            else:
                log_dir = "local/session-log"
            os.environ["ALMOND_SESSION_LOG"] = log_dir
        elif a == "--router":
            o["router"] = True
        elif a == "--lan":
            o["lan"] = True
        elif a == "--embed":        # /v1/embeddings (serve/embed.py): EmbeddingGemma 2 on the CPU
            os.environ["ALMOND_EMBED_MODEL"] = str(_models_path("embedding/embeddinggemma-2-Q8_0.gguf"))
        elif a == "--voice-replies":  # --whisper and --tts, and a chat request that brings audio is answered aloud
            os.environ["ALMOND_WHISPER_MODEL"] = str(_models_path("whisper/ggml-large-v3-turbo.bin"))
            os.environ["ALMOND_TTS_VOICE"] = str(_models_path("piper/it_IT-paola-medium.onnx"))
            os.environ["ALMOND_AUDIO_REPLY"] = "auto"
        elif a == "--tts":          # text to speech (serve/speech.py): Piper's Italian voice, on the CPU
            os.environ["ALMOND_TTS_VOICE"] = str(_models_path("piper/it_IT-paola-medium.onnx"))
        elif a == "--voxtral":      # --tts with Voxtral 4B on the engine's first card, in memory it lends (Piper
            os.environ["ALMOND_TTS_VOICE"] = str(_models_path("piper/it_IT-paola-medium.onnx"))   # backs it)
            os.environ["ALMOND_TTS_VOXTRAL"] = str(_models_path("voxtral/voxtral-4b-tts-q8_0.gguf"))
        elif a == "--whisper":      # speech to text (serve/audio.py): the env reaches the router's children too
            os.environ["ALMOND_WHISPER_MODEL"] = str(_models_path("whisper/ggml-large-v3-turbo.bin"))
        else:
            rest.append(a)
        i += 1
    if o["lan"]:
        if not any(a == "--host" or a.startswith("--host=") for a in rest):
            rest += ["--host", "0.0.0.0"]
        has_key = bool(os.environ.get("ALMOND_API_KEY", "").strip()) or any(
            a == "--api-key" or a.startswith("--api-key=") for a in rest
        )
        if not has_key:
            key = _ensure_lan_key()
            os.environ["ALMOND_API_KEY"] = key
            say("LAN mode: API key loaded from local/api-key.txt")
    if not o["router"] and not has_model and not has_config and not has_gpu:
        o["router"] = True
    if o["gpu"] and not all(c.isdigit() for c in o["gpu"].split(",")):
        fail(f"--gpu takes card numbers: 0, 1 or 0,1 (got '{o['gpu']}')")
    if o["port"] and not o["port"].isdigit():
        fail(f"--port takes a port number (got '{o['port']}')")
    if o["model"] == "deepseek":
        o["model"] = "ds41"
    if o["model"] in ("mistral-nano", "nemochonk"):
        o["model"] = "mistral"
    if o["model"] in ("muse-glimmer", "muse-glimmer-1.5"):
        o["model"] = "glimmer"
    if has_config and not has_model:
        o["model"] = config_model(o["config"], o["model"])
    return o, rest


def config_model(cfg: str, default: str) -> str:
    """The server a configuration needs when --model is not given, from the engine arguments it names (--qwen35,
    --qwen, --glm-pack): --config local/qwen27-q8-local.json alone started DeepSeek's server on the 27B."""
    try:
        c = json.loads(_resolve_path(cfg).read_text())
        args = c.get("args", [])
    except (OSError, ValueError, AttributeError):
        return default
    for flag, model in (("--qwen35", "qwen27"), ("--qwen", "qwen"), ("--glm-pack", "glm"), ("--hy4", "hy4"),
                        ("--glimmer", "glimmer"), ("--mistral", "mistral")):
        if flag in args:
            return model
    return default


def pick_config(o: dict) -> str:
    """The configuration run for --model / --gpu when --config does not name one."""
    m = o["model"]
    if m not in SHIMS:
        fail(f"--model takes ds41 (deepseek), glm, qwen, qwen27, hy4, glimmer (muse-glimmer, muse-glimmer-1.5) or "
             f"mistral (mistral-nano, nemochonk) (got '{m}')")
    default_cfg = {"glimmer": "local/glimmer-local.json",
                   "mistral": "local/mistral-nano-local.json"}.get(m, "")
    cfg_path = _resolve_path(o["config"] or default_cfg) if (o.get("config") or default_cfg) else None
    cfg_exe = (json.loads(cfg_path.read_text()).get("exe") or "") if cfg_path and cfg_path.is_file() else ""
    exe_env_key = "ALMOND_QWEN4_ENGINE_BIN" if "build-qwen4" in cfg_exe else "ALMOND_ENGINE_BIN"
    exe_override = os.environ.get(exe_env_key, "").strip()
    if exe_override:
        if not os.access(exe_override, os.X_OK):
            fail(f"{exe_env_key} is not executable: {exe_override}")
    else:
        if cfg_exe:
            if not os.access(_resolve_path(cfg_exe), os.X_OK):
                fail(f"{cfg_exe} is not built (./build.sh builds it)")
        elif m not in ("ds41", "glimmer", "mistral") and not os.access(ROOT / "build-hip-fused/almond-engine", os.X_OK):
            fail("build-hip-fused/almond-engine is not built (./build.sh builds it)")
    if m not in ("ds41", "qwen27", "hy4", "glimmer", "mistral"):   # the dense 27B has no experts; Hy4 places its experts by layer
        # the expert profile the engine starts its VRAM pools from and saves what it learns into: its shipped one
        # until this machine has its own.  A configuration may name its own file; if its --pack has a different
        # geometry (e.g. Qwen4 40x256 vs Qwen3.8 48x512), seed an expert-major STRP v1 file of that geometry.
        a = json.loads(_resolve_path(o["config"]).read_text()).get("args", []) if o["config"] else []
        if "--expert-profile" in a and a.index("--expert-profile") + 1 < len(a):
            profs = [_resolve_path(a[a.index("--expert-profile") + 1])]
        else:
            profs = [ROOT / f"local/{m}-expert-profile.bin"]
        for prof in profs:
            if not (prof.is_file() and prof.stat().st_size):
                _seed_expert_profile(prof, m, a)
    def _has_vision(env_key: str, fallback: Path) -> bool:
        ev = os.environ.get(env_key, "").strip()
        if ev and os.access(ev, os.X_OK):
            return True
        return fallback.exists()

    if o["config"]:
        twin = str(o["config"])[:-5] + "-vision.json" if str(o["config"]).endswith(".json") else ""
        hy4_vision = _has_vision("ALMOND_VISION_HY4_BIN", ROOT / "build-vision-hy4/bin/almond-vision") and \
            whole(_models_path("hy41-exl3-3.0/mmproj-Hy4.1-flash-BF16.gguf"))
        if m == "hy4" and hy4_vision and twin and not twin.endswith("-vision-vision.json") and whole(twin):
            return twin
        return o["config"]
    vision = _has_vision("ALMOND_VISION_BIN", ROOT / "build-vision/build/bin/almond-vision")
    if m == "glm":
        # with the image encoder (local/fetch.sh glm-vision) and almond-vision built: images on, loaded per picture
        on = vision and whole(_models_path("glm53-vision/mmproj-GLM-5.3-Flash-F16.gguf"))
        return str(ROOT / ("local/glm-local-vision.json" if on else "local/glm-local.json"))
    if m == "hy4":
        # Hy4.1-flash on src/hy4 (--hy4): two cards, EXL3 3.0 bpw + DFly2.1 drafter, Engram from SSD
        # with its encoder (local/fetch.sh hy4-vision) and build-vision-hy4/bin/almond-vision (CPU)
        on = _has_vision("ALMOND_VISION_HY4_BIN", ROOT / "build-vision-hy4/bin/almond-vision") and \
            whole(_models_path("hy41-exl3-3.0/mmproj-Hy4.1-flash-BF16.gguf"))
        return str(ROOT / ("local/hy41-local-vision.json" if on else "local/hy41-local.json"))
    if m == "glimmer":
        return str(ROOT / "local/glimmer-local.json")
    if m == "mistral":
        return str(ROOT / "local/mistral-nano-local.json")
    if m == "qwen27":
        # the dense Qwen3.8-27B on src/qwen35 (--qwen35), one card; with its encoder (the mmproj in
        # models/qwen38-27b) and almond-vision built: images on, read on the CPU
        on = vision and whole(_models_path("qwen38-27b/mmproj-Qwen3.8-27B-BF16.gguf"))
        return str(ROOT / ("local/qwen27-local-vision.json" if on else "local/qwen27-local.json"))
    if m == "qwen":
        # Unsloth's UD-Q4_K_XL on two cards, the only Qwen3.8-Flash configuration since 2026-11-25 (the IQ3_S one
        # removed); its encoder (local/fetch.sh qwen-vision) is named in the configuration
        return str(ROOT / "local/qwen-local.json")
    o["gpu"] = o["gpu"] or "0,1"
    cards = len(o["gpu"].split(","))
    if cards not in (1, 2):
        fail(f"one or two cards (--gpu 0, --gpu 1, --gpu 0,1), not '{o['gpu']}'")
    base = "ds41-local-1gpu" if cards == 1 else "ds41-local"
    # the vision configurations need the 1214 tower (local/fetch.sh deepseek-vision); the 1214 pack carries the image
    # routing bias (exp_probs_b_vl) itself
    if whole(_models_path("vision-1214/DeepSeek-V4.1-Flash-1214-Vision.gguf")) and \
            whole(ROOT / f"local/{base}-vision.json"):
        return str(ROOT / f"local/{base}-vision.json")
    say(f"no vision encoder + vision configuration for {base}: text only")
    return str(ROOT / f"local/{base}.json")


def parse_ctx(text: str) -> int:
    """A number of tokens, or with k / m: 128k = 131072, 256k = 262144, 1m = 1048576 (powers of two, as the
    configurations' 262144)."""
    t = str(text).strip().lower()
    mult = {"k": 1 << 10, "m": 1 << 20}.get(t[-1:], 1)
    num = t[:-1] if mult > 1 else t
    try:
        n = float(num) * mult
    except ValueError:
        n = 0
    if n < 1 or n != int(n):
        raise ValueError(f"--ctx takes a number of tokens, or with k / m (128k, 256k, 1m), got '{text}'")
    return int(n)


def with_ctx(cfg: str, ctx: str) -> str:
    """The context window in a copy of the configuration (DeepSeek/Glimmer/Mistral: --ctx, GLM/Qwen/Qwen27:
    --max-context, Hy4: -c); the configuration itself is not changed."""
    try:
        ctx = str(parse_ctx(ctx))
    except ValueError as e:
        fail(str(e))
    c = json.loads(_resolve_path(cfg).read_text())
    a = c["args"]
    if "--hy4" in a:
        flag = "-c"
    elif "--glm-pack" in a or "--qwen" in a or "--qwen35" in a:
        flag = "--max-context"
    else:
        flag = "--ctx"
    if flag in a:
        a[a.index(flag) + 1] = ctx
    else:
        a += [flag, ctx]
    dst = ROOT / "local" / f".run-ctx-{Path(cfg).name}"
    dst.write_text(json.dumps(c, indent=2) + "\n")
    return str(dst)


def whole(p) -> bool:
    q = _resolve_path(str(p))
    return q.exists() and not (q.is_file() and q.stat().st_size == 0)


def missing(cfg: str) -> list:
    """The model files the configuration names (-m, --engram, the pack, its tokenizer) that are not here."""
    c = json.loads(_resolve_path(cfg).read_text())
    a = c.get("args", [])
    val = lambda f: a[a.index(f) + 1] if f in a else ""
    model, pack = val("-m"), val("--glm-pack")
    qwen = [val(f) for f in ("--pack", "--native", "--ple-gguf", "--mtp") if "--qwen" in a and f in a]
    qwen += [val(f) for f in ("--dflash", "--mmproj") if ("--qwen35" in a or "--glimmer" in a) and f in a]
    qwen += [val(f) for f in ("--mtp", "--mmproj") if "--mistral" in a and f in a]
    engram = val("--engram").split(":") if "--engram" in a else []
    env = c.get("env") or {}
    meta = env.get("DS41_META")               # the geometry overlay a foreign pack reads
    mtp = env.get("ALMOND_GLM_MTP_GGUF")      # GLM's draft block (local/glm-mtp-extract.py makes it)
    need = [p for p in [model, pack, *qwen, *engram, c.get("tokenizer"), meta, mtp] if p]
    # An --engram path this box does not have is not fatal when the pack's own Engram GGUF sits beside the pack: the
    # engine falls back to that and prints that it does (ds41_engram.cpp).  Everything else must be there.
    soft = [p for p in engram if not whole(p)]
    sib = _resolve_path(model).resolve().parent / "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf" if model else None
    fatal = [p for p in need if p not in soft and not whole(p)]
    if soft and not (sib and whole(sib)):
        fatal += soft
    elif soft:
        say(f"{', '.join(soft)} is not here - the engine reads the pack's own Engram table {sib}")
    return fatal


def others_running() -> bool:
    return subprocess.run(["pgrep", "-f", SERVERS], capture_output=True).returncode == 0


VOICE_CONF = ROOT / "local" / "voice.json"
VOXTRAL_GGUF = ROOT / "models" / "voxtral" / "voxtral-4b-tts-q8_0.gguf"
VOXTRAL_EXE = ROOT / "third_party" / "crispasr" / "build-hip" / "bin" / "crispasr"
PIPER_VOICE = ROOT / "models" / "piper" / "it_IT-paola-medium.onnx"


def voxtral_conf() -> dict | None:
    """local/voice.json when Voxtral was chosen at download (local/fetch.sh voxtral) and its files are here."""
    try:
        conf = json.loads(VOICE_CONF.read_text())
    except (OSError, ValueError):
        return None
    ok = conf.get("engine") == "voxtral" and VOXTRAL_GGUF.is_file() and VOXTRAL_EXE.is_file() and PIPER_VOICE.is_file()
    return conf if ok else None


def voxtral_env() -> None:
    """Voxtral chosen: every server and the router's children speak with it (Piper backs it), as --voxtral; the
    voices from local/voice.json."""
    conf = voxtral_conf()
    if conf is None:
        return
    os.environ.setdefault("ALMOND_TTS_VOICE", str(PIPER_VOICE))
    os.environ.setdefault("ALMOND_TTS_VOXTRAL", str(VOXTRAL_GGUF))
    if isinstance(conf.get("voices"), dict):
        os.environ.setdefault("ALMOND_TTS_VOXTRAL_VOICES", json.dumps(conf["voices"]))


def _short_path(p: str) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return p


def power_tune_profile(cfg_path: str) -> tuple[str, str]:
    """Automatically choose the power-tune profile for any current or future model config.

    Returns (profile, reason) where profile is one of:
      - 'full': NVMe APST off + CPU C3 off + performance governor (model reads from SSD during decode)
      - 'cpu':  NVMe APST stays ON (SSD can sleep) + CPU C3 off + performance governor (VRAM+RAM / CPU MoE)
      - 'off':  leave power states untouched (dense model fully resident in VRAM)

    Overrides:
      - env DS41_POWER_TUNE / ALMOND_POWER_TUNE: '0'/'off', 'cpu', '1'/'on'/'full', 'auto'
      - config JSON key "power_tune": 'off' | 'cpu' | 'full' | 'auto'
      - config JSON hints for future models: "ssd_decode": true (-> full), "dense": true (-> off)
    """
    env_raw = (os.environ.get("ALMOND_POWER_TUNE") or os.environ.get("DS41_POWER_TUNE") or "").strip().lower()
    if env_raw in ("0", "off", "none"):
        return "off", "disabled by env"
    if env_raw == "cpu":
        return "cpu", "forced by env"
    if env_raw in ("1", "on", "full"):
        return "full", "forced by env"
    try:
        cfg = json.loads(_resolve_path(cfg_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "full", "config unreadable"
    opt = str(cfg.get("power_tune") or "auto").strip().lower()
    if opt in ("off", "none", "0"):
        return "off", "config power_tune=off"
    if opt == "cpu":
        return "cpu", "config power_tune=cpu"
    if opt in ("full", "on", "1"):
        return "full", "config power_tune=full"
    args = [str(x) for x in cfg.get("args") or []]
    # 1. Streaming reads from SSD during decode -> full (NVMe APST off + CPU perf)
    if cfg.get("ssd_decode") is True:
        return "full", "config ssd_decode=true"
    if "--engram-place" in args and args.index("--engram-place") + 1 < len(args):
        place = args[args.index("--engram-place") + 1].lower()
        if place != "ram":
            return "full", f"--engram-place {place}"
    for flag in ("--engram", "--mmap-experts", "--resident-budget-gib", "--arena-gib"):
        if flag in args:
            return "full", f"SSD decode path ({flag})"
    # 2. Dense models fully resident in VRAM -> off (SSD & CPU can both sleep)
    has_cpu_moe = any(f in args for f in ("--cpu-moe", "--resident-experts", "--host-moe"))
    if (cfg.get("dense") is True or any(f in args for f in ("--qwen35", "--glimmer"))) and not has_cpu_moe:
        return "off", "dense model in VRAM"
    # 3. Hybrid VRAM+RAM / CPU MoE (or unknown future MoE) -> cpu (SSD sleeps, CPU C3 off + performance)
    return "cpu", "VRAM+RAM/CPU MoE (NVMe APST stays on)"


def serve(argv: list) -> int:
    o, rest = parse(argv)
    voxtral_env()
    if "--describe" not in rest:
        logo()
    os.chdir(ROOT)
    # ALMOND_HOME must be this repository: the shim imports serve/, tools/ and almond_tokenizer from it
    os.environ["ALMOND_HOME"] = str(ROOT)
    py = server_python()
    if o["router"]:
        # the router starts each model through this module (power-tune with it), so it needs nothing else here
        if getattr(sys, "frozen", False):
            os.execv(py, [py, "--serve-router",
                          *(["--port", o["port"]] if o["port"] else []), *rest])
        os.execv(py, [py, str(ROOT / "tools/router/almond_router.py"),
                      *(["--port", o["port"]] if o["port"] else []), *rest])
    if "--describe" in rest:        # the router's listing (the name and thinking levels, nothing loaded)
        os.environ["DS41_POWER_TUNE"] = "0"
    cfg = pick_config(o)
    if o["ctx"]:
        cfg = with_ctx(cfg, o["ctx"])
    cards = f", cards {o['gpu']}" if o["gpu"] else ""
    ctx_s = f", ctx {parse_ctx(o['ctx'])}" if o["ctx"] else ""
    if "--describe" not in rest:
        if os.environ.get("ALMOND_ROUTER_CHILD"):
            print(f"  config: {_short_path(cfg)}{cards}{ctx_s}", file=sys.stderr, flush=True)
        else:
            say(f"config {_short_path(cfg)}{cards}{ctx_s}")
    gone = missing(cfg)
    if gone:
        fail(f"missing for {cfg}:\n" + "\n".join("  " + p for p in gone) +
             "\nfetch the model first - see the README, '1. Get the model files'.")
    if getattr(sys, "frozen", False):
        cmd = [py, "--serve-adapter", o["model"], "--engine", "almond", "--port", o["port"] or "8150", "--config", cfg,
               *(["--gpu", o["gpu"]] if o["gpu"] else []), *rest]
    else:
        cmd = [py, str(ROOT / SHIMS[o["model"]]), "--engine", "almond", "--port", o["port"] or "8150", "--config", cfg,
               *(["--gpu", o["gpu"]] if o["gpu"] else []), *rest]

    # local/power-tune.sh chosen automatically per model config (full / cpu / off):
    #   full: NVMe APST off + CPU C3 off + performance (SSD reads during decode)
    #   cpu:  NVMe APST ON (SSD sleeps) + CPU C3 off + performance (VRAM+RAM / CPU MoE)
    #   off:  defaults left alone (dense model in VRAM)
    # Only runs when sudo local/install-power-tune.sh has been run once; DS41_POWER_TUNE / ALMOND_POWER_TUNE overrides.
    profile, reason = power_tune_profile(cfg)
    tuned = False
    if profile == "off":
        if "--describe" not in rest:
            if os.environ.get("ALMOND_ROUTER_CHILD"):
                print(f"  power-tune: off ({reason})", file=sys.stderr, flush=True)
            else:
                say(f"power-tune off ({reason})")
    elif os.access(PT, os.X_OK):
        cmd_pt = "on" if profile == "full" else "cpu"
        rc_pt = subprocess.run(["sudo", "-n", PT, cmd_pt], capture_output=True).returncode
        used = profile
        note = reason
        if rc_pt != 0 and profile == "cpu":
            # Older installed /usr/local/sbin/almond-power-tune (before `cpu` was added): fall back to `on`
            rc_pt = subprocess.run(["sudo", "-n", PT, "on"], capture_output=True).returncode
            used = "full"
            note = f"{reason}; fallback to 'on' - run sudo local/install-power-tune.sh to enable 'cpu'"
        tuned = rc_pt == 0
        if tuned and "--describe" not in rest:
            label = "on (NVMe APST off, CPU C3 off, performance)" if used == "full" else \
                "cpu (NVMe APST on / SSD sleep, CPU C3 off, performance)"
            if os.environ.get("ALMOND_ROUTER_CHILD"):
                print(f"  power-tune: {label} [{note}]", file=sys.stderr, flush=True)
            else:
                say(f"power-tune {label} [{note}]")
    elif "--describe" not in rest:
        say("power-tune not installed (sudo local/install-power-tune.sh switches it on and off with the server)")
    if not tuned:
        os.execv(py, cmd)
    # The server runs in the foreground (Ctrl+C reaches it as before); this process waits and switches power-tune off
    # however the server ends.  No-op handlers keep it alive until then (an ignored signal would be inherited by the
    # server; a handler is reset at exec).
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, lambda *_: None)
    rc = subprocess.call(cmd)
    # Another Almond server may have started meanwhile (a restart, an A/B that stops one and starts the next): it
    # switched power-tune on and still needs it, so it stays on until the last server ends.
    if others_running():
        say("another Almond server is running: power-tune stays on")
    elif subprocess.run(["sudo", "-n", PT, "off"], capture_output=True).returncode == 0:
        say("power-tune off")
    return rc


if __name__ == "__main__":
    sys.exit(serve(sys.argv[1:]))
