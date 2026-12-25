#!/usr/bin/env python3
"""tools/cli/doctor.py - quick read-only environment & installation check (`./almond doctor`)."""
from __future__ import annotations

import json
import mmap
import os
import shutil
import socket
import subprocess
import sys
import time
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


def check_disk_speed() -> list[str]:
    """Quick 16 MiB O_DIRECT cold-read sample of large model shards (>= 4 GiB) to flag slow SSD cells."""
    lines = [_c("1;36", "SSD cold-read check (16 MiB O_DIRECT sample)")]
    mdir = ROOT / "models"
    if not mdir.is_dir():
        lines.append(_warn("models/ not found"))
        return lines
    block = 16 << 20
    slow = 0
    checked = 0
    seen: set[tuple[int, int]] = set()
    for sub in sorted(mdir.iterdir()):
        if not sub.is_dir():
            continue
        largest: tuple[int, Path] | None = None
        for f in sub.rglob("*"):
            if not f.is_file() or f.is_symlink():
                continue
            try:
                st = f.stat()
            except OSError:
                continue
            if st.st_size < (4 << 30):
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen:
                continue
            if largest is None or st.st_size > largest[0]:
                largest = (st.st_size, f)
        if largest is None:
            continue
        sz, path = largest
        seen.add((path.stat().st_dev, path.stat().st_ino))
        try:
            fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_DIRECT", 0))
        except OSError as e:
            lines.append(_warn(f"{sub.name}/{path.name}: cannot open O_DIRECT ({e})"))
            continue
        try:
            buf = mmap.mmap(-1, block)
            off = ((sz // 2) & ~4095)
            t0 = time.monotonic()
            n = os.preadv(fd, [buf], off)
            dt = max(1e-6, time.monotonic() - t0)
            buf.close()
        except OSError as e:
            lines.append(_warn(f"{sub.name}/{path.name}: read error ({e})"))
            continue
        finally:
            os.close(fd)
        gb_s = (n / 1e9) / dt
        checked += 1
        rel = f"{sub.name}/{path.name}"
        if gb_s < 2.0:
            slow += 1
            lines.append(_warn(f"{rel}: {gb_s:.2f} GB/s (slow — run tools/disk/model_read_check.py rewrite)"))
        else:
            lines.append(_ok(f"{rel}: {gb_s:.2f} GB/s"))
    if checked == 0:
        lines.append(_warn("no model files >= 4 GiB found"))
    elif slow:
        lines.append(_warn(f"{slow} of {checked} sampled shard(s) below 2.0 GB/s (QD1)"))
    return lines


def main(argv: list[str] | None = None) -> int:
    os.chdir(ROOT)
    args = argv if argv is not None else sys.argv[1:]
    sys_lines = check_system()
    bin_lines, bin_err = check_binaries()
    mod_lines, mod_err = check_models()
    blocks = [sys_lines, bin_lines, mod_lines]
    if "--disk" in args:
        blocks.append(check_disk_speed())
    for block in blocks:
        print("\n".join(block) + "\n")
    return 1 if mod_err else 0 if bin_err == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
