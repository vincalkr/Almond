#!/usr/bin/env python3
"""tools/cli/doctor.py - quick read-only environment & installation check (`./almond doctor`)."""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import launch  # noqa: E402

BINARIES = (
    "build-hip-fused/almond-engine",
    "build-qwen4/almond-engine",
    "build-vision/build/bin/almond-vision",
    "build-vision-hy4/bin/almond-vision",
    "build-llama-latest/build/bin/llama-server",
)


def _c(code: str, text: str) -> str:
    return f"\x1b[{code}m{text}\x1b[0m" if sys.stdout.isatty() else text


def _ok(msg: str) -> str:
    return f"  {_c('32', '✓')} {msg}"


def _warn(msg: str) -> str:
    return f"  {_c('33', '!')} {msg}"


def _err(msg: str) -> str:
    return f"  {_c('31', '✗')} {msg}"


def _port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _fmt_gib(b: int) -> str:
    return f"{b / (1 << 30):.1f} GiB"


def _dir_size(p: Path) -> int:
    total = 0
    if not p.exists():
        return 0
    for f in p.rglob("*"):
        if f.is_file() and not f.is_symlink():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def check_system() -> list[str]:
    lines = [_c("1;36", "System")]
    try:
        py = launch.server_python()
        lines.append(_ok(f"python: {py}"))
    except SystemExit as e:
        lines.append(_err(str(e)))
    kfd = Path("/sys/class/kfd/kfd/topology/nodes")
    gpus = []
    if kfd.is_dir():
        for n in sorted(kfd.iterdir()):
            props = n / "properties"
            if props.is_file() and "simd_count" in props.read_text(errors="ignore"):
                txt = props.read_text(errors="ignore")
                if any(l.startswith("simd_count ") and l.split()[1] != "0" for l in txt.splitlines()):
                    gpus.append(n.name)
    lines.append(_ok(f"ROCm GPUs detected: {len(gpus)}") if gpus else _warn("no ROCm GPUs visible in /sys/class/kfd"))
    if os.access(launch.PT, os.X_OK):
        lines.append(_ok(f"power-tune: installed ({launch.PT})"))
    else:
        lines.append(_warn("power-tune: not installed (sudo local/install-power-tune.sh)"))
    for port, role in ((8150, "router / server"), (8160, "router child")):
        if _port_open(port):
            lines.append(_warn(f"port {port} ({role}): in use"))
        else:
            lines.append(_ok(f"port {port} ({role}): free"))
    du = shutil.disk_usage(ROOT)
    lines.append((_ok if du.free > 50 * (1 << 30) else _warn)(
        f"disk free: {_fmt_gib(du.free)} of {_fmt_gib(du.total)}"
    ))
    arch = ROOT / "local" / "archive"
    if arch.is_dir():
        lines.append(_ok(f"local/archive: {_fmt_gib(_dir_size(arch))}"))
    return lines


def check_binaries() -> tuple[list[str], int]:
    lines = [_c("1;36", "Binaries & shared libs")]
    problems = 0
    for rel in BINARIES:
        p = ROOT / rel
        if not p.is_file():
            lines.append(_warn(f"{rel}: missing"))
            continue
        if not os.access(p, os.X_OK):
            lines.append(_err(f"{rel}: not executable"))
            problems += 1
            continue
        r = subprocess.run(["ldd", str(p)], capture_output=True, text=True)
        missing_libs = [l.split("=>")[0].strip() for l in r.stdout.splitlines() if "not found" in l]
        if missing_libs:
            lines.append(_warn(f"{rel}: missing libs ({', '.join(missing_libs)})"))
            problems += 1
        else:
            lines.append(_ok(f"{rel}: ok"))
    return lines, problems


def check_models() -> tuple[list[str], int]:
    lines = [_c("1;36", "Router models (local/router.json)")]
    rpath = ROOT / "local" / "router.json"
    if not rpath.is_file():
        lines.append(_err("local/router.json not found"))
        return lines, 1
    cfg = json.loads(rpath.read_text(encoding="utf-8"))
    default = cfg.get("default")
    ready = missing_n = 0
    for e in cfg.get("models") or []:
        args = ["--model", e.get("model", "ds41")] + (["--config", e["config"]] if e.get("config") else [])
        label = e.get("config") or e.get("model", "ds41")
        try:
            o, _ = launch.parse(args)
            cfile = launch.pick_config(o)
            gone = launch.missing(cfile)
        except (SystemExit, OSError, ValueError) as ex:
            lines.append(_err(f"{label}: {ex}"))
            missing_n += 1
            continue
        rel_cfg = str(Path(cfile).resolve().relative_to(ROOT)) if str(Path(cfile).resolve()).startswith(str(ROOT)) else cfile
        if gone:
            lines.append(_warn(f"{rel_cfg}: missing {', '.join(Path(g).name for g in gone)}"))
            missing_n += 1
        else:
            ready += 1
            try:
                mname = json.loads(Path(cfile).read_text(encoding="utf-8")).get("model_name")
            except (OSError, ValueError):
                mname = ""
            profile, _ = launch.power_tune_profile(cfile)
            tag = _c("33", " [default]") if default in (e.get("model"), e.get("id"), mname) else ""
            pt_tag = _c("2", f" [pt:{profile}]")
            lines.append(_ok(f"{rel_cfg}{pt_tag}{tag}"))
    lines.append(f"  summary: {ready} ready, {missing_n} incomplete (default: {default})")
    return lines, 0


def main() -> int:
    os.chdir(ROOT)
    sys_lines = check_system()
    bin_lines, bin_err = check_binaries()
    mod_lines, mod_err = check_models()
    for block in (sys_lines, bin_lines, mod_lines):
        print("\n".join(block) + "\n")
    return 1 if mod_err else 0 if bin_err == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
