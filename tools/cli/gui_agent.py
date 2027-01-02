#!/usr/bin/env python3
"""Specialized small GUI agent (orchestrator -> MAI-UI-2B via llama-server).

Runs a fast, stateless/sliding-window vision loop outside the main model's context so screenshots never bloat the
orchestrator's KV cache.  On dual-GPU machines running a 1-GPU main model (Glimmer Q4, Qwen3.8-27B, Qwen4-35B), the
agent automatically runs on the free second GPU (ROCm1, ~0.5 s cold / ~0.1 s warm per step).  When both GPUs are busy
(2-GPU MoE models), it falls back cleanly to CPU with physical-core threading (Ryzen 9 9900X: 12 cores).

Configuration lives in `local/gui-agent.json` (created by `local/fetch.sh gui-agent`), with optional env overrides:
  ALMOND_GUI_AGENT_DEVICE   auto | gpu0 | gpu1 | cpu
  ALMOND_GUI_AGENT_MODEL    path to GGUF model
  ALMOND_GUI_AGENT_MMPROJ   path to mmproj GGUF
  ALMOND_GUI_AGENT_MAX_PX   longest screenshot side (px)
  ALMOND_GUI_AGENT_THREADS  CPU thread count (0 = auto physical cores, capped at 12)
  ALMOND_GUI_AGENT_PORT     loopback port for the on-demand llama-server (default 8155)
  ALMOND_GUI_AGENT_IDLE_S   seconds of idle before stopping llama-server (default 300; 0 = keep)
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import io
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "local/gui-agent.json"
LLAMA_SERVER = ROOT / "build-llama-latest/build/bin/llama-server"
LOG_FILE = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "almond/gui-agent.log"
STATE_FILE = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "almond/gui-agent.json"
SCALE_FACTOR = 999.0  # MAI-UI's trained coordinate grid [0, 999] (Tongyi-MAI/MAI-UI/src/mai_grounding_agent.py)

DEFAULT_CONFIG = {
    "model": "models/gui-agent/MAI-UI-8B.Q4_K_M.gguf",
    "mmproj": "models/gui-agent/MAI-UI-8B.mmproj-Q8_0.gguf",
    "cpu_model": "models/gui-agent/MAI-UI-2B.Q4_K_M.gguf",
    "cpu_mmproj": "models/gui-agent/MAI-UI-2B.mmproj-Q8_0.gguf",
    "device": "auto",
    "gpu_index": 1,
    "min_vram_mb": 7168,
    "max_px": 1280,
    "cpu_max_px": 1280,
    "threads": 0,
    "port": 8155,
    "idle_s": 300,
    "max_steps": 15,
    "zoom_on_retry": True,
    "think": False,
}

GROUNDING_SYS_FAST = (
    "You are a GUI grounding agent. Locate the requested UI element in the screenshot.\n"
    "Reply ONLY with:\n"
    "<answer>\n"
    '{"coordinate": [x, y]}\n'
    "</answer>\n"
    "where x and y are integers from 0 to 999."
)

GROUNDING_SYS_THINK = (
    "You are a GUI grounding agent.\n"
    "## Task\n"
    "Given a screenshot and the user's grounding instruction. Your task is to accurately locate a UI element based "
    "on the user's instructions.\n"
    "First, carefully examine the screenshot and analyze the user's instructions, translate the instruction into a "
    "brief reasoning process, and then provide the final coordinate.\n"
    "## Output Format\n"
    "Return a reasoning process in <grounding_think></grounding_think> tags and a [x,y] coordinate within "
    "<answer></answer> XML tags:\n"
    "<grounding_think>...</grounding_think>\n"
    "<answer>\n"
    '{"coordinate": [x,y]}\n'
    "</answer>"
)

ACTION_SYS_FAST = (
    "You are a GUI agent. You are given a task and your action history, with a screenshot. "
    "Return the single next action to complete the task.\n\n"
    "## Output Format\n"
    "Reply ONLY with a JSON object inside <tool_call></tool_call> tags:\n"
    "<tool_call>\n"
    '{"name": "mobile_use", "arguments": <args-json-object>}\n'
    "</tool_call>\n\n"
    "## Action Space\n"
    '{"action": "click", "coordinate": [x, y]}\n'
    '{"action": "double_click", "coordinate": [x, y]}\n'
    '{"action": "long_press", "coordinate": [x, y]}\n'
    '{"action": "type", "text": "..."}\n'
    '{"action": "swipe", "direction": "up or down or left or right", "coordinate": [x, y]}\n'
    '{"action": "drag", "start_coordinate": [x1, y1], "end_coordinate": [x2, y2]}\n'
    '{"action": "system_button", "button": "back or home or menu or enter"}\n'
    '{"action": "key", "keys": "ctrl+l"}\n'
    '{"action": "wait"}\n'
    '{"action": "terminate", "status": "success or fail"}\n'
    '{"action": "answer", "text": "..."}\n\n'
    "## Note\n"
    "- Coordinates x and y are integers from 0 to 999 (top-left is 0,0).\n"
    "- For swipe, direction='up' scrolls content down (toward the bottom of a page), 'down' scrolls up.\n"
    "- Output 'terminate' with status='success' as soon as the task is visually complete.\n"
    "- Use only valid JSON inside <tool_call></tool_call>."
)

ACTION_SYS_THINK = (
    "You are a GUI agent. You are given a task and your action history, with a screenshot. "
    "Return a brief plan in <thinking></thinking> and the single next action in <tool_call></tool_call>:\n"
    "<thinking>...</thinking>\n"
    "<tool_call>\n"
    '{"name": "mobile_use", "arguments": <args-json-object>}\n'
    "</tool_call>\n\n"
    "## Action Space\n"
    '{"action": "click", "coordinate": [x, y]}\n'
    '{"action": "double_click", "coordinate": [x, y]}\n'
    '{"action": "long_press", "coordinate": [x, y]}\n'
    '{"action": "type", "text": "..."}\n'
    '{"action": "swipe", "direction": "up or down or left or right", "coordinate": [x, y]}\n'
    '{"action": "drag", "start_coordinate": [x1, y1], "end_coordinate": [x2, y2]}\n'
    '{"action": "system_button", "button": "back or home or menu or enter"}\n'
    '{"action": "key", "keys": "ctrl+l"}\n'
    '{"action": "wait"}\n'
    '{"action": "terminate", "status": "success or fail"}\n'
    '{"action": "answer", "text": "..."}\n\n'
    "- Coordinates x and y are integers from 0 to 999 (top-left is 0,0).\n"
    "- Output 'terminate' with status='success' as soon as the task is visually complete."
)

SYS_BUTTON_KEYS = {
    "enter": "Return",
    "return": "Return",
    "back": "Escape",
    "escape": "Escape",
    "home": "super",
    "menu": "Menu",
}


def load_config(path: Path = CONFIG_PATH) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except (OSError, ValueError):
            pass
    env_map = {
        "ALMOND_GUI_AGENT_DEVICE": ("device", str),
        "ALMOND_GUI_AGENT_MODEL": ("model", str),
        "ALMOND_GUI_AGENT_MMPROJ": ("mmproj", str),
        "ALMOND_GUI_AGENT_MAX_PX": ("max_px", int),
        "ALMOND_GUI_AGENT_CPU_MAX_PX": ("cpu_max_px", int),
        "ALMOND_GUI_AGENT_THREADS": ("threads", int),
        "ALMOND_GUI_AGENT_PORT": ("port", int),
        "ALMOND_GUI_AGENT_IDLE_S": ("idle_s", int),
    }
    for env, (key, cast) in env_map.items():
        val = os.environ.get(env)
        if val not in (None, ""):
            try:
                cfg[key] = cast(val)
            except ValueError:
                pass
    return cfg


def resolve_path(p: str | Path) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    s = path.as_posix()
    env_m = os.environ.get("ALMOND_MODELS_DIR", "").strip()
    if env_m and s.startswith("models/"):
        mroot = Path(env_m)
        if mroot.is_dir():
            return mroot / s[len("models/"):]
    return ROOT / path


def physical_cores(cap: int = 12) -> int:
    """Count physical CPU cores from /proc/cpuinfo (avoids SMT contention on Zen 5)."""
    try:
        pairs = set()
        phys_id = core_id = None
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("physical id"):
                phys_id = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                core_id = line.split(":", 1)[1].strip()
                if phys_id is not None:
                    pairs.add((phys_id, core_id))
        if pairs:
            return max(1, min(len(pairs), cap))
    except OSError:
        pass
    n = os.cpu_count() or 4
    return max(1, min(max(1, n // 2), cap))


def discrete_gpus_vram(drm_root: Path = Path("/sys/class/drm")) -> list[dict]:
    """Return discrete AMD GPUs (>= 16 GiB VRAM) ordered by DRM card number."""
    out = []
    if not drm_root.is_dir():
        return out
    cards = sorted(
        (p for p in drm_root.iterdir() if re.fullmatch(r"card\d+", p.name)),
        key=lambda p: int(p.name[4:]),
    )
    for c in cards:
        used_p = c / "device/mem_info_vram_used"
        tot_p = c / "device/mem_info_vram_total"
        if not (used_p.is_file() and tot_p.is_file()):
            continue
        try:
            used = int(used_p.read_text().strip())
            total = int(tot_p.read_text().strip())
        except (OSError, ValueError):
            continue
        if total < 16 * (1 << 30):  # skip integrated GPU
            continue
        out.append({
            "card": c.name,
            "index": len(out),
            "rocm": f"ROCm{len(out)}",
            "used_mb": used // (1 << 20),
            "total_mb": total // (1 << 20),
            "free_mb": max(0, (total - used) // (1 << 20)),
        })
    return out


def pick_device(cfg: dict, gpus: list[dict] | None = None) -> tuple[str, str | None]:
    """Choose execution target -> ('gpu1', 'ROCm1') | ('gpu0', 'ROCm0') | ('cpu', None)."""
    want = str(cfg.get("device", "auto")).lower().strip()
    if want == "cpu":
        return "cpu", None
    gpus = discrete_gpus_vram() if gpus is None else gpus
    min_mb = int(cfg.get("min_vram_mb", 4096))
    if want.startswith("gpu"):
        try:
            idx = int(want[3:])
        except ValueError:
            idx = int(cfg.get("gpu_index", 1))
        for g in gpus:
            if g["index"] == idx:
                return (f"gpu{idx}", g["rocm"]) if g["free_mb"] >= min_mb else ("cpu", None)
        return "cpu", None
    # auto: prefer configured gpu_index (default 1), then any other free discrete GPU, else CPU
    pref = int(cfg.get("gpu_index", 1))
    ordered = sorted(gpus, key=lambda g: (0 if g["index"] == pref else 1, -g["free_mb"]))
    for g in ordered:
        if g["free_mb"] >= min_mb:
            return f"gpu{g['index']}", g["rocm"]
    return "cpu", None


def clamp_norm(v: float) -> float:
    return max(0.0, min(1000.0, float(v)))


def scale_to_1000(x: float, y: float, scale: float = SCALE_FACTOR) -> tuple[int, int]:
    return int(round(clamp_norm(x / scale * 1000.0))), int(round(clamp_norm(y / scale * 1000.0)))


def parse_grounding(text: str, scale: float = SCALE_FACTOR) -> tuple[int, int] | None:
    """Parse `<answer>{"coordinate": [x, y]}</answer>` (with regex fallback) -> [0, 1000] ints."""
    src = text or ""
    ans = re.search(r"<answer>(.*?)</answer>", src, re.DOTALL | re.IGNORECASE)
    body = ans.group(1).strip() if ans else src
    try:
        obj = json.loads(body)
        coord = obj.get("coordinate") if isinstance(obj, dict) else None
        if isinstance(coord, list) and len(coord) == 2:
            return scale_to_1000(float(coord[0]), float(coord[1]), scale)
    except (ValueError, TypeError):
        pass
    m = re.search(r'"coordinate"\s*:\s*\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)', body)
    if not m:
        m = re.search(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", body)
    if m:
        return scale_to_1000(float(m.group(1)), float(m.group(2)), scale)
    return None


def parse_action(text: str, scale: float = SCALE_FACTOR) -> dict | None:
    """Parse MAI-UI `<tool_call>...</tool_call>` action into a normalized desktop action dict."""
    src = text or ""
    tc = re.search(r"<tool_call>(.*?)</tool_call>", src, re.DOTALL | re.IGNORECASE)
    body = tc.group(1).strip() if tc else src.strip()
    args = None
    try:
        obj = json.loads(body)
        if isinstance(obj, dict):
            args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else obj
    except ValueError:
        # Handle occasional minor suffix glitch inside coordinate list, e.g. [596,972can]
        act_m = re.search(r'"action"\s*:\s*"([a-z_]+)"', body)
        if act_m:
            args = {"action": act_m.group(1)}
            cm = re.search(r'"coordinate"\s*:\s*\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)', body)
            if cm:
                args["coordinate"] = [float(cm.group(1)), float(cm.group(2))]
            tm = re.search(r'"text"\s*:\s*"((?:\\.|[^"\\])*)"', body)
            if tm:
                args["text"] = tm.group(1).encode("utf-8").decode("unicode_escape")
            dm = re.search(r'"direction"\s*:\s*"(up|down|left|right)"', body)
            if dm:
                args["direction"] = dm.group(1)
            bm = re.search(r'"button"\s*:\s*"([a-zA-Z0-9_+]+)"', body)
            if bm:
                args["button"] = bm.group(1)
            km = re.search(r'"keys"\s*:\s*"([^"]+)"', body)
            if km:
                args["keys"] = km.group(1)
            sm = re.search(r'"status"\s*:\s*"(success|fail)"', body)
            if sm:
                args["status"] = sm.group(1)
    if not isinstance(args, dict) or not args.get("action"):
        return None
    act = str(args["action"]).lower().strip()
    out: dict = {"action": act}
    if "coordinate" in args and isinstance(args["coordinate"], (list, tuple)) and len(args["coordinate"]) == 2:
        x, y = scale_to_1000(float(args["coordinate"][0]), float(args["coordinate"][1]), scale)
        out["x"], out["y"] = x, y
    if ("start_coordinate" in args and "end_coordinate" in args
            and isinstance(args["start_coordinate"], (list, tuple)) and len(args["start_coordinate"]) == 2
            and isinstance(args["end_coordinate"], (list, tuple)) and len(args["end_coordinate"]) == 2):
        out["x1"], out["y1"] = scale_to_1000(float(args["start_coordinate"][0]), float(args["start_coordinate"][1]), scale)
        out["x2"], out["y2"] = scale_to_1000(float(args["end_coordinate"][0]), float(args["end_coordinate"][1]), scale)
    for k in ("text", "direction", "button", "keys", "status"):
        if k in args and args[k] is not None:
            out[k] = str(args[k])
    return out


def swipe_to_scroll(direction: str, steps: int = 5) -> tuple[int, int]:
    """Map mobile swipe direction to desktop wheel (dx, dy). 'up' finger swipe scrolls content down (dy > 0)."""
    d = (direction or "up").lower().strip()
    if d == "up":
        return 0, steps
    if d == "down":
        return 0, -steps
    if d == "left":
        return steps, 0
    if d == "right":
        return -steps, 0
    return 0, steps


def zoom_crop_box(x_1000: float, y_1000: float, w: int, h: int, frac: float = 0.4) -> tuple[int, int, int, int]:
    """Compute a clamped crop box (x0, y0, x1, y1) centered around normalized (x_1000, y_1000)."""
    cw = max(64, int(round(w * frac)))
    ch = max(64, int(round(h * frac)))
    cx = int(round(clamp_norm(x_1000) / 1000.0 * w))
    cy = int(round(clamp_norm(y_1000) / 1000.0 * h))
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    return x0, y0, min(w, x0 + cw), min(h, y0 + ch)


def map_crop_to_full(cx_1000: float, cy_1000: float, box: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int]:
    """Map normalized [0, 1000] coordinates inside crop box back to full-image [0, 1000]."""
    x0, y0, x1, y1 = box
    fx = x0 + (clamp_norm(cx_1000) / 1000.0) * (x1 - x0)
    fy = y0 + (clamp_norm(cy_1000) / 1000.0) * (y1 - y0)
    return int(round(clamp_norm(fx / w * 1000.0))), int(round(clamp_norm(fy / h * 1000.0)))


def data_url_to_bytes(url: str) -> bytes:
    if "," in url:
        return base64.b64decode(url.split(",", 1)[1])
    return base64.b64decode(url)


def bytes_to_jpeg_url(raw: bytes, max_px: int, quality: int = 85) -> tuple[str, tuple[int, int]]:
    from PIL import Image
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if max(im.size) > max_px:
        im.thumbnail((max_px, max_px), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=False)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), im.size


def crop_data_url(raw: bytes, x_1000: float, y_1000: float, max_px: int = 960, frac: float = 0.4) -> tuple[str, tuple[int, int, int, int], tuple[int, int]]:
    from PIL import Image
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = im.size
    box = zoom_crop_box(x_1000, y_1000, w, h, frac=frac)
    crop = im.crop(box)
    if max(crop.size) > max_px:
        crop.thumbnail((max_px, max_px), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=85, optimize=False)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), box, (w, h)


def action_sig(act: dict) -> str:
    return json.dumps({k: v for k, v in sorted(act.items())}, ensure_ascii=False)


def same_action_spatial(a: dict, b: dict, tol: int = 12) -> bool:
    """True when two actions are effectively identical, allowing +/-tol px jitter on coordinates."""
    if not a or not b or a.get("action") != b.get("action"):
        return False
    kind = a.get("action", "")
    if kind in ("click", "double_click", "long_press"):
        ax, ay, bx, by = a.get("x"), a.get("y"), b.get("x"), b.get("y")
        if None in (ax, ay, bx, by):
            return action_sig(a) == action_sig(b)
        return abs(int(ax) - int(bx)) <= tol and abs(int(ay) - int(by)) <= tol
    if kind == "drag":
        coords_a = (a.get("x1"), a.get("y1"), a.get("x2"), a.get("y2"))
        coords_b = (b.get("x1"), b.get("y1"), b.get("x2"), b.get("y2"))
        if None in coords_a or None in coords_b:
            return action_sig(a) == action_sig(b)
        return all(abs(int(x) - int(y)) <= tol for x, y in zip(coords_a, coords_b))
    return action_sig(a) == action_sig(b)


def action_desc(act: dict) -> str:
    a = act.get("action", "")
    if a in ("click", "double_click", "long_press"):
        return f"{a} at ({act.get('x')}, {act.get('y')})"
    if a == "type":
        return f"type {json.dumps(act.get('text', '')[:80], ensure_ascii=False)}"
    if a == "swipe":
        return f"swipe {act.get('direction', 'up')}"
    if a == "drag":
        return f"drag ({act.get('x1')},{act.get('y1')})->({act.get('x2')},{act.get('y2')})"
    if a == "system_button":
        return f"system_button {act.get('button', '')}"
    if a == "key":
        return f"key {act.get('keys', '')}"
    if a == "wait":
        return "wait"
    if a == "terminate":
        return f"terminate ({act.get('status', '')})"
    if a == "answer":
        return f"answer {json.dumps(act.get('text', '')[:80], ensure_ascii=False)}"
    return a


def select_model_files(cfg: dict, device: str) -> tuple[Path, Path]:
    """Pick the GPU model (e.g. MAI-UI-8B) on GPU or the fast CPU model (e.g. MAI-UI-2B) on CPU, with fallback."""
    gpu_m = resolve_path(cfg.get("model", DEFAULT_CONFIG["model"]))
    gpu_mm = resolve_path(cfg.get("mmproj", DEFAULT_CONFIG["mmproj"]))
    cpu_m = resolve_path(cfg.get("cpu_model") or cfg.get("model", DEFAULT_CONFIG["model"]))
    cpu_mm = resolve_path(cfg.get("cpu_mmproj") or cfg.get("mmproj", DEFAULT_CONFIG["mmproj"]))
    if device == "cpu":
        if cpu_m.is_file() and cpu_mm.is_file():
            return cpu_m, cpu_mm
        return gpu_m, gpu_mm
    if gpu_m.is_file() and gpu_mm.is_file():
        return gpu_m, gpu_mm
    return cpu_m, cpu_mm


def _resolve_llama_server() -> Path:
    env = os.environ.get("ALMOND_LLAMA_SERVER", "").strip()
    if env:
        p = Path(env)
        if p.is_file():
            return p
    return LLAMA_SERVER


class GuiAgent:
    """Manages an on-demand llama-server for fast GUI grounding and micro-task execution."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = load_config() if cfg is None else dict(cfg)
        self.lock = threading.RLock()
        self.proc: subprocess.Popen | None = None
        self.active_device: str | None = None
        self.active_rocm: str | None = None
        self.active_model: str | None = None
        self.conn: http.client.HTTPConnection | None = None
        self.last_used: float = 0.0
        self._stop_wd = threading.Event()
        self._wd_thread: threading.Thread | None = None

    def available(self) -> tuple[bool, str]:
        cfg = load_config()
        dev, _ = pick_device(cfg)
        model, mmproj = select_model_files(cfg, dev)
        srv_bin = _resolve_llama_server()
        if not srv_bin.is_file():
            return False, f"llama-server missing ({srv_bin}); run LLAMA_TOOLS=1 ./build.sh"
        if not model.is_file():
            return False, f"model missing ({model}); run ./local/fetch.sh gui-agent"
        if not mmproj.is_file():
            return False, f"mmproj missing ({mmproj}); run ./local/fetch.sh gui-agent"
        return True, "ok"

    def status(self) -> dict:
        ok, why = self.available()
        cfg = load_config()
        dev, rocm = pick_device(cfg)
        model, _ = select_model_files(cfg, dev)
        running = self.proc is not None and self.proc.poll() is None
        return {
            "available": ok,
            "reason": why,
            "running": running,
            "active_device": self.active_device if running else None,
            "next_device": dev,
            "next_rocm": rocm,
            "model": self.active_model if running and self.active_model else model.name,
            "port": int(cfg["port"]),
            "max_px": int(cfg["max_px"]),
            "cpu_max_px": int(cfg["cpu_max_px"]),
            "threads": int(cfg["threads"]) or physical_cores(),
            "idle_s": int(cfg["idle_s"]),
        }

    def status_line(self) -> str:
        s = self.status()
        if not s["available"]:
            return f"gui agent: unavailable ({s['reason']})"
        where = f"running on {s['active_device']}" if s["running"] else f"ready (will use {s['next_device']})"
        return f"gui agent: {s['model']} · {where} · px={s['max_px']} · t={s['threads']}"

    def _start_watchdog(self):
        if self._wd_thread is not None and self._wd_thread.is_alive():
            return
        self._stop_wd.clear()

        def loop():
            while not self._stop_wd.wait(10.0):
                idle_s = int(self.cfg.get("idle_s", 300))
                if idle_s <= 0:
                    continue
                with self.lock:
                    if self.proc is not None and self.proc.poll() is None:
                        if time.monotonic() - self.last_used >= idle_s:
                            self._close_locked()

        self._wd_thread = threading.Thread(target=loop, daemon=True, name="gui-agent-idle")
        self._wd_thread.start()

    def _write_state(self, pid: int, device: str, port: int, model_name: str):
        try:
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            STATE_FILE.write_text(
                json.dumps({"pid": pid, "device": device, "port": port, "model": model_name}),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _clear_state(self):
        try:
            if STATE_FILE.is_file():
                d = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                if self.proc is None or d.get("pid") == self.proc.pid:
                    STATE_FILE.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass

    def _close_locked(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except OSError:
                pass
            self.conn = None
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=4)
            except (subprocess.TimeoutExpired, OSError):
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=2)
                except OSError:
                    pass
            self._clear_state()
            self.proc = None
        self.active_device = None
        self.active_rocm = None
        self.active_model = None

    def close(self):
        self._stop_wd.set()
        with self.lock:
            self._close_locked()

    def ensure_started(self) -> tuple[str, int]:
        """Start (or reuse) llama-server on the optimal free device -> (device_label, port)."""
        with self.lock:
            self.cfg = load_config()
            ok, why = self.available()
            if not ok:
                raise RuntimeError(why)
            want_dev, want_rocm = pick_device(self.cfg)
            port = int(self.cfg["port"])
            if self.proc is not None and self.proc.poll() is None:
                # If we were running on GPU and another model filled it, or GPU became unused, stay put unless GPU is low.
                if self.active_device and self.active_device.startswith("gpu"):
                    idx = int(self.active_device[3:])
                    gpus = discrete_gpus_vram()
                    g = next((x for x in gpus if x["index"] == idx), None)
                    # Wait: our own llama-server uses ~2.2 GiB, so only bail out if total free fell under 512 MiB
                    if g is not None and g["free_mb"] < 512:
                        self._close_locked()
                        want_dev, want_rocm = "cpu", None
                    else:
                        self.last_used = time.monotonic()
                        return self.active_device, port
                else:
                    self.last_used = time.monotonic()
                    return self.active_device or "cpu", port

            threads = int(self.cfg.get("threads") or 0) or physical_cores()
            model_p, mmproj_p = select_model_files(self.cfg, want_dev)
            cmd = [
                str(_resolve_llama_server()),
                "-m", str(model_p),
                "--mmproj", str(mmproj_p),
                "--host", "127.0.0.1",
                "--port", str(port),
                "-c", "4096",
                "-b", "2048",
                "-ub", "2048",
                "--flash-attn", "on",
                "-ctk", "q8_0",
                "-ctv", "q8_0",
                "--no-webui",
                "-np", "1",
            ]
            if want_rocm is not None:
                cmd += ["-ngl", "99", "--device", want_rocm]
            else:
                cmd += ["-ngl", "0", "--no-mmproj-offload", "--device", "none", "-t", str(threads), "-tb", str(threads)]

            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            log_fh = open(LOG_FILE, "a", encoding="utf-8")
            try:
                self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log_fh, text=True)
            finally:
                log_fh.close()
            t0 = time.monotonic()
            healthy = False
            while time.monotonic() - t0 < 60.0:
                if self.proc.poll() is not None:
                    break
                try:
                    c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                    c.request("GET", "/health")
                    r = c.getresponse()
                    r.read()
                    c.close()
                    if r.status == 200:
                        healthy = True
                        break
                except OSError:
                    pass
                time.sleep(0.15)
            if not healthy:
                err = ""
                try:
                    if LOG_FILE.is_file():
                        err = LOG_FILE.read_text(encoding="utf-8", errors="ignore")[-400:].strip()
                except OSError:
                    pass
                self._close_locked()
                raise RuntimeError(f"gui agent llama-server failed to start on {want_dev}: {err or 'timeout'}")
            self.active_device = want_dev
            self.active_rocm = want_rocm
            self.active_model = model_p.name
            self._write_state(self.proc.pid, want_dev, port, model_p.name)
            self.last_used = time.monotonic()
            self._start_watchdog()
            return want_dev, port

    def prewarm_async(self):
        """Start llama-server on GPU in the background and warm HIP kernels so the first locate hits ~324 ms."""
        cfg = load_config()
        ok, _ = self.available()
        if not ok:
            return
        dev, _ = pick_device(cfg)
        if dev == "cpu":
            return
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return

        def _warm():
            try:
                self.ensure_started()
                # Tiny 1-token text warmup eliminates first-call HIP kernel compilation jitter (~168 ms)
                _, port = self.ensure_started()
                body = json.dumps({
                    "model": "gui-agent",
                    "messages": [
                        {"role": "system", "content": GROUNDING_SYS_FAST},
                        {"role": "user", "content": "warmup"},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 1,
                    "cache_prompt": True,
                })
                with self.lock:
                    if self.conn is None:
                        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                    self.conn.request("POST", "/v1/chat/completions", body=body,
                                      headers={"Content-Type": "application/json", "Connection": "keep-alive"})
                    r = self.conn.getresponse()
                    r.read()
                    self.last_used = time.monotonic()
            except (OSError, RuntimeError, http.client.HTTPException):
                pass

        threading.Thread(target=_warm, daemon=True, name="gui-agent-prewarm").start()

    def _chat(self, system: str, text: str, image_url: str, max_tokens: int = 96, cache_prompt: bool = False,
              stop: list[str] | None = None) -> tuple[str, dict]:
        """Send one compact single-image request over a reused loopback HTTP connection."""
        dev, port = self.ensure_started()
        req_obj = {
            "model": "gui-agent",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": text},
                ]},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "cache_prompt": cache_prompt,
        }
        if stop:
            req_obj["stop"] = stop
        payload = json.dumps(req_obj)
        last_err = None
        for attempt in range(2):
            try:
                with self.lock:
                    if self.conn is None:
                        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
                    self.conn.request("POST", "/v1/chat/completions", body=payload,
                                      headers={"Content-Type": "application/json", "Connection": "keep-alive"})
                    resp = self.conn.getresponse()
                    raw = resp.read().decode("utf-8", "replace")
                    self.last_used = time.monotonic()
                if resp.status != 200:
                    raise RuntimeError(f"gui agent HTTP {resp.status}: {raw[:200]}")
                d = json.loads(raw)
                content = d["choices"][0]["message"].get("content") or ""
                meta = dict(d.get("timings") or {})
                meta["device"] = dev
                return content, meta
            except (OSError, http.client.HTTPException) as e:
                last_err = e
                with self.lock:
                    if self.conn is not None:
                        try:
                            self.conn.close()
                        except OSError:
                            pass
                        self.conn = None
                if attempt == 1:
                    raise RuntimeError(f"gui agent connection error: {last_err}") from e
        raise RuntimeError(f"gui agent request failed: {last_err}")

    def _effective_max_px(self) -> int:
        dev = self.active_device or pick_device(self.cfg)[0]
        return int(self.cfg.get("cpu_max_px", 1280) if dev == "cpu" else self.cfg.get("max_px", 1280))

    def locate(self, target: str, image_url: str, zoom: bool = False,
               native_crop_fn: Callable[[float, float, float, int], tuple[str, tuple[int, int, int, int], tuple[int, int]]] | None = None) -> dict:
        """Locate a UI element -> {x, y, device, elapsed_ms, zoomed, raw} with coords in [0, 1000]."""
        t0 = time.monotonic()
        use_px = self._effective_max_px()
        # Avoid redundant PNG decode + JPEG re-encode when the caller already sent a fast JPEG from gui_portal.
        raw_bytes = None
        if image_url.startswith("data:image/jpeg;base64,"):
            send_url = image_url
        else:
            raw_bytes = data_url_to_bytes(image_url)
            send_url, _ = bytes_to_jpeg_url(raw_bytes, max_px=use_px)
        think = bool(self.cfg.get("think", False))
        sys_p = GROUNDING_SYS_THINK if think else GROUNDING_SYS_FAST
        max_tok = 192 if think else 48
        stop = ["</answer>"] if think else ["}"]
        reply, meta = self._chat(sys_p, str(target), send_url, max_tokens=max_tok, cache_prompt=True, stop=stop)
        xy = parse_grounding(reply)
        zoomed = False
        if xy is None:
            return {"ok": False, "error": f"could not parse coordinate from: {reply.strip()[:120]}",
                    "device": meta.get("device"), "elapsed_ms": int((time.monotonic() - t0) * 1000)}
        if zoom:
            if native_crop_fn is not None:
                crop_url, box, (w, h) = native_crop_fn(xy[0], xy[1], 0.40, min(960, use_px))
            else:
                if raw_bytes is None:
                    raw_bytes = data_url_to_bytes(image_url)
                crop_url, box, (w, h) = crop_data_url(raw_bytes, xy[0], xy[1], max_px=min(960, use_px), frac=0.40)
            reply2, meta2 = self._chat(sys_p, str(target), crop_url, max_tokens=max_tok, cache_prompt=False, stop=stop)
            xy2 = parse_grounding(reply2)
            if xy2 is not None:
                xy = map_crop_to_full(xy2[0], xy2[1], box, w, h)
                zoomed = True
                meta = meta2
                reply = reply2
        return {
            "ok": True,
            "x": xy[0],
            "y": xy[1],
            "device": meta.get("device"),
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
            "zoomed": zoomed,
            "raw": reply.strip(),
        }

    def run_task(
        self,
        task: str,
        shot_fn: Callable[[int], tuple[str, str]],
        exec_fn: Callable[[dict], str],
        max_steps: int | None = None,
    ) -> dict:
        """Run a compact sliding-window computer-use loop outside the orchestrator's context.

        shot_fn(max_px) -> (data_url, size_label)
        exec_fn(action_dict) -> short outcome string (or 'denied' / 'error: ...')
        """
        t0 = time.monotonic()
        self.cfg = load_config()
        dev, _ = self.ensure_started()
        use_px = self._effective_max_px()
        steps_cap = max(1, min(int(max_steps or self.cfg.get("max_steps", 15)), 40))
        think = bool(self.cfg.get("think", False))
        sys_p = ACTION_SYS_THINK if think else ACTION_SYS_FAST
        max_tok = 192 if think else 96
        history: list[str] = []
        actions_done: list[str] = []
        last_hash = ""
        last_act: dict | None = None
        stuck = 0
        unchanged_streak = 0
        final_url = ""
        status = "max_steps"
        note = ""
        try:
            for step in range(1, steps_cap + 1):
                url, _ = shot_fn(use_px)
                final_url = url
                img_hash = hashlib.sha1(data_url_to_bytes(url)).hexdigest()[:16]
                if last_act is not None:
                    if img_hash == last_hash:
                        unchanged_streak += 1
                    else:
                        unchanged_streak = 0
                        stuck = 0
                hist_txt = "\n".join(history[-5:]) if history else "(none yet)"
                prompt = f"Task: {task}\nRecent actions:\n{hist_txt}\nNext action:"
                reply, _ = self._chat(sys_p, prompt, url, max_tokens=max_tok, cache_prompt=(step > 1),
                                      stop=["</tool_call>"])
                act = parse_action(reply)
                if act is None:
                    note = f"step {step}: unparseable action: {reply.strip()[:120]}"
                    history.append(f"Step {step}: invalid output (retry with valid JSON)")
                    stuck += 1
                    if stuck >= 2:
                        status = "error"
                        break
                    continue
                kind = act["action"]
                if kind == "terminate":
                    status = act.get("status", "success")
                    note = f"terminated ({status}) at step {step}"
                    break
                if kind == "answer":
                    status = "success"
                    note = act.get("text", "")
                    break
                if last_act is not None and img_hash == last_hash and same_action_spatial(act, last_act, tol=12):
                    stuck += 1
                    if stuck >= 1:
                        status = "stuck"
                        note = f"screen unchanged after repeating near-identical {action_desc(act)}"
                        break
                if unchanged_streak >= 3:
                    status = "stuck"
                    note = f"screen unchanged for {unchanged_streak} consecutive steps"
                    break
                res = exec_fn(act)
                desc = action_desc(act)
                actions_done.append(f"{step}. {desc} -> {res}")
                history.append(f"Step {step}: {desc} ({res})")
                if str(res).startswith("denied"):
                    status = "denied"
                    note = f"user denied {desc}"
                    break
                last_act = act
                last_hash = img_hash
        except KeyboardInterrupt:
            status = "interrupted"
            note = "stopped by user"
        # Capture one fresh final screenshot when actions ran so the orchestrator can inspect the end state
        if actions_done:
            try:
                final_url, _ = shot_fn(use_px)
            except (OSError, RuntimeError, KeyboardInterrupt):
                pass
        return {
            "ok": status == "success",
            "status": status,
            "device": dev,
            "steps": len(actions_done),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "actions": actions_done,
            "note": note,
            "final_image_url": final_url,
        }
