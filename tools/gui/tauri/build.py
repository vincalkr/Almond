#!/usr/bin/env python3
"""tools/gui/tauri/build.py - Guided, cross-platform builder for Almond Desktop (Tauri v2).

Works identically on Linux, macOS, and Windows using only Python stdlib:
  python3 tools/gui/tauri/build.py                      # interactive guided wizard
  python3 tools/gui/tauri/build.py --check              # check prerequisites only
  python3 tools/gui/tauri/build.py --mode standalone --yes   # full build with bundled almond-bridge sidecar
  python3 tools/gui/tauri/build.py --mode shell --yes   # lightweight Tauri shell only
  python3 tools/gui/tauri/build.py --mode dev --yes     # live Tauri dev mode
  python3 tools/gui/tauri/build.py --dry-run --mode standalone --yes   # preview commands without running
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

MIN_RUSTC = (1, 97, 0)  # cargo-platform@0.3.5 requires rustc >= 1.97

TAURI_DIR = Path(__file__).resolve().parent
SRC_TAURI = TAURI_DIR / "src-tauri"
BINARIES_DIR = SRC_TAURI / "binaries"
ICONS_DIR = SRC_TAURI / "icons"
REPO_ROOT = TAURI_DIR.parents[2]
GUI_DIR = REPO_ROOT / "tools" / "gui"
SVG_ICON = GUI_DIR / "assets" / "almond.svg"


def detect_os() -> str:
    sys_name = platform.system().lower()
    if sys_name.startswith("darwin"):
        return "macos"
    if sys_name.startswith("win"):
        return "windows"
    return "linux"


def detect_host_triple(os_name: str | None = None) -> str:
    os_name = os_name or detect_os()
    if shutil.which("rustc"):
        try:
            r = subprocess.run(["rustc", "-vV"], capture_output=True, text=True, timeout=10)
            for line in r.stdout.splitlines():
                if line.startswith("host:"):
                    return line.split(":", 1)[1].strip()
        except (OSError, subprocess.SubprocessError):
            pass
    mach = platform.machine().lower()
    arch = "aarch64" if mach in ("arm64", "aarch64") else "x86_64"
    if os_name == "macos":
        return f"{arch}-apple-darwin"
    if os_name == "windows":
        return f"{arch}-pc-windows-msvc"
    return f"{arch}-unknown-linux-gnu"


def read_repo_version(root: Path = REPO_ROOT) -> str:
    vf = root / "VERSION"
    if vf.is_file():
        v = vf.read_text(encoding="utf-8").strip()
        if v:
            return v
    return "0.1.0"


def _cmd_version(cmd: list[str]) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            out = (r.stdout or r.stderr).strip().splitlines()
            return out[0] if out else "ok"
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def parse_rustc_version(ver_line: str | None) -> tuple[int, int, int] | None:
    """Parse 'rustc 1.95.0 (...)' -> (1, 95, 0)."""
    if not ver_line:
        return None
    m = re.search(r"rustc\s+(\d+)\.(\d+)(?:\.(\d+))?", ver_line)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def _fmt_ver(v: tuple[int, int, int]) -> str:
    return f"{v[0]}.{v[1]}.{v[2]}"


def sidecar_is_fresh(out_file: Path) -> bool:
    """Return True if an existing almond-bridge sidecar is newer than its source files."""
    if not out_file.is_file():
        return False
    try:
        bin_mtime = out_file.stat().st_mtime
    except OSError:
        return False
    watch_dirs = (
        (GUI_DIR, (".py",)),
        (GUI_DIR / "web", None),
        (GUI_DIR / "assets", None),
        (REPO_ROOT / "tools" / "cli", (".py",)),
        (REPO_ROOT / "tools" / "common", (".py",)),
        (REPO_ROOT / "tools" / "fetch", (".py",)),
        (REPO_ROOT / "tools" / "models" / "ds41", (".py",)),
        (REPO_ROOT / "tools" / "router", (".py",)),
        (REPO_ROOT / "serve", (".py",)),
    )
    if (REPO_ROOT / "VERSION").is_file():
        try:
            if (REPO_ROOT / "VERSION").stat().st_mtime > bin_mtime:
                return False
        except OSError:
            return False
    for base, exts in watch_dirs:
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if exts is not None and p.suffix.lower() not in exts:
                continue
            try:
                if p.stat().st_mtime > bin_mtime:
                    return False
            except OSError:
                return False
    return True


def _python_has_module(python_exe: str, mod: str) -> bool:
    try:
        r = subprocess.run(
            [python_exe, "-c", f"import {mod}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def choose_python(root: Path = REPO_ROOT) -> str:
    for cand in (
        root / ".venv" / "bin" / "python",
        root / ".venv" / "Scripts" / "python.exe",
    ):
        if cand.is_file():
            return str(cand)
    return sys.executable


def install_hints(os_name: str) -> dict[str, str]:
    if os_name == "linux":
        return {
            "rust": "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh",
            "node": "Install Node.js LTS (>= 20): https://nodejs.org/ or your distro package manager",
            "native": (
                "Ubuntu/Debian: sudo apt install libgtk-3-dev libwebkit2gtk-4.1-dev libsoup-3.0-dev "
                "librsvg2-dev patchelf\n"
                "Fedora:        sudo dnf install gtk3-devel webkit2gtk4.1-devel libsoup3-devel "
                "librsvg2-devel patchelf\n"
                "Arch:          sudo pacman -S gtk3 webkit2gtk-4.1 libsoup3 librsvg patchelf"
            ),
            "pyinstaller": f"{choose_python()} -m pip install pyinstaller",
        }
    if os_name == "macos":
        return {
            "rust": "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh",
            "node": "brew install node",
            "native": "xcode-select --install",
            "pyinstaller": f"{choose_python()} -m pip install pyinstaller",
        }
    return {
        "rust": "winget install Rustlang.Rustup  (or https://rustup.rs)",
        "node": "winget install OpenJS.NodeJS.LTS",
        "native": "Install Visual Studio Build Tools ('Desktop development with C++') + WebView2 Runtime",
        "pyinstaller": f"{choose_python()} -m pip install pyinstaller",
    }


def check_prereqs(os_name: str | None = None, python_exe: str | None = None) -> list[dict[str, Any]]:
    os_name = os_name or detect_os()
    python_exe = python_exe or choose_python()
    hints = install_hints(os_name)
    checks: list[dict[str, Any]] = []

    rustc_v = _cmd_version(["rustc", "--version"])
    cargo_v = _cmd_version(["cargo", "--version"])
    parsed_rustc = parse_rustc_version(rustc_v)
    rustc_old = bool(parsed_rustc and parsed_rustc < MIN_RUSTC)
    rust_ok = bool(rustc_v and cargo_v and not rustc_old)
    rust_detail = rustc_v or "missing"
    if rustc_old:
        rust_detail = f"{rustc_v} (requires >= {_fmt_ver(MIN_RUSTC)}; will update via rustup)"
    checks.append({
        "name": "Rust (rustc/cargo)",
        "ok": rust_ok,
        "detail": rust_detail,
        "required": True,
        "updatable": rustc_old and bool(shutil.which("rustup")),
        "hint": "rustup update stable" if rustc_old else hints["rust"],
    })

    node_v = _cmd_version(["node", "--version"])
    npm_cmd = "npm.cmd" if os_name == "windows" and shutil.which("npm.cmd") else "npm"
    npm_v = _cmd_version([npm_cmd, "--version"])
    checks.append({
        "name": "Node.js & npm",
        "ok": bool(node_v and npm_v),
        "detail": f"node {node_v}, npm {npm_v}" if (node_v and npm_v) else "missing",
        "required": True,
        "hint": hints["node"],
    })

    if os_name == "linux":
        gtk_v = _cmd_version(["pkg-config", "--modversion", "gtk+-3.0"])
        wk_v = _cmd_version(["pkg-config", "--modversion", "webkit2gtk-4.1"])
        soup_v = _cmd_version(["pkg-config", "--modversion", "libsoup-3.0"])
        ok = bool(gtk_v and wk_v and soup_v)
        det = f"gtk3 {gtk_v}, webkit2gtk-4.1 {wk_v}, libsoup-3.0 {soup_v}" if ok else "missing dev headers"
        checks.append({
            "name": "Linux GTK/WebKit2GTK",
            "ok": ok,
            "detail": det,
            "required": True,
            "hint": hints["native"],
        })
    elif os_name == "macos":
        xcode_ok = bool(_cmd_version(["xcode-select", "-p"]))
        checks.append({
            "name": "Xcode Command Line Tools",
            "ok": xcode_ok,
            "detail": "installed" if xcode_ok else "missing",
            "required": True,
            "hint": hints["native"],
        })
    else:
        cl_ok = bool(shutil.which("cl") or shutil.which("link"))
        checks.append({
            "name": "MSVC Build Tools",
            "ok": cl_ok,
            "detail": "found on PATH" if cl_ok else "not detected on PATH (run from Developer Prompt if build fails)",
            "required": False,
            "hint": hints["native"],
        })

    has_pyi = _python_has_module(python_exe, "PyInstaller")
    checks.append({
        "name": "PyInstaller (sidecar)",
        "ok": has_pyi,
        "detail": f"installed ({python_exe})" if has_pyi else f"not installed ({python_exe})",
        "required": False,
        "hint": hints["pyinstaller"],
    })

    tauri_cli = (TAURI_DIR / "node_modules" / ".bin" / ("tauri.cmd" if os_name == "windows" else "tauri")).exists()
    checks.append({
        "name": "@tauri-apps/cli (npm)",
        "ok": tauri_cli,
        "detail": "installed in node_modules" if tauri_cli else "will install via npm install",
        "required": False,
        "hint": "cd tools/gui/tauri && npm install",
    })
    return checks


def sidecar_filename(target_triple: str) -> str:
    suffix = ".exe" if "windows" in target_triple else ""
    return f"almond-bridge-{target_triple}{suffix}"


def pyinstaller_cmd(python_exe: str, os_name: str, dist_dir: Path, work_dir: Path, spec_dir: Path) -> list[str]:
    sep = ";" if os_name == "windows" else ":"
    return [
        python_exe, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--name", "almond-bridge",
        "--distpath", str(dist_dir),
        "--workpath", str(work_dir),
        "--specpath", str(spec_dir),
        "--paths", str(REPO_ROOT / "tools" / "cli"),
        "--paths", str(REPO_ROOT / "tools" / "common"),
        "--paths", str(REPO_ROOT / "tools" / "fetch"),
        "--paths", str(REPO_ROOT / "tools" / "models" / "ds41"),
        "--paths", str(REPO_ROOT / "tools" / "models" / "ds41" / "vision"),
        "--paths", str(REPO_ROOT / "tools" / "router"),
        "--paths", str(REPO_ROOT / "tools" / "gui"),
        "--paths", str(REPO_ROOT / "tools"),
        "--paths", str(REPO_ROOT),
        "--add-data", f"{GUI_DIR / 'web'}{sep}web",
        "--add-data", f"{GUI_DIR / 'assets'}{sep}assets",
        "--add-data", f"{REPO_ROOT / 'tools' / 'fetch' / 'hf_fetch.py'}{sep}tools/fetch",
        "--add-data", f"{REPO_ROOT / 'VERSION'}{sep}.",
        "--hidden-import", "almond_cli",
        "--hidden-import", "almond_tokenizer",
        "--hidden-import", "dsv41_encoding",
        "--hidden-import", "ds41_image",
        "--hidden-import", "bridge",
        "--hidden-import", "downloads",
        "--hidden-import", "models_mgr",
        "--hidden-import", "runtime_mgr",
        "--hidden-import", "hf_fetch",
        "--hidden-import", "version",
        "--hidden-import", "agent_extra",
        "--hidden-import", "orchestrator",
        "--hidden-import", "cmd_display",
        "--hidden-import", "doc_index",
        "--hidden-import", "scheduler",
        "--hidden-import", "gui_portal",
        "--hidden-import", "gui_agent",
        "--hidden-import", "client",
        "--hidden-import", "almond_notify",
        "--hidden-import", "launch",
        "--hidden-import", "almond_router",
        "--hidden-import", "serve",
        "--hidden-import", "serve.server",
        "--hidden-import", "serve.frontend",
        "--hidden-import", "serve.adapters.ds41",
        "--hidden-import", "serve.adapters.glm",
        "--hidden-import", "serve.adapters.qwen",
        "--hidden-import", "serve.adapters.hy4",
        "--hidden-import", "serve.adapters.glimmer",
        "--hidden-import", "serve.adapters.mistral",
        "--hidden-import", "PIL",
        "--hidden-import", "numpy",
        "--hidden-import", "psutil",
        "--hidden-import", "regex",
        "--hidden-import", "jinja2",
        "--hidden-import", "yaml",
        str(GUI_DIR / "app.py"),
    ]


def build_config_override(version: str, with_sidecar: bool) -> dict[str, Any]:
    override: dict[str, Any] = {"version": version}
    if with_sidecar:
        override["bundle"] = {"externalBin": ["binaries/almond-bridge"]}
    return override


def _run(cmd: list[str], cwd: Path | None = None, dry_run: bool = False) -> None:
    printable = " ".join(f'"{c}"' if " " in c else c for c in cmd)
    print(f"  $ {printable}")
    if dry_run:
        return
    r = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def _print_banner(os_name: str, triple: str, version: str) -> None:
    print("============================================================")
    print("  Almond Desktop — Cross-Platform Tauri Builder")
    print("============================================================")
    print(f"  Platform: {os_name} ({platform.machine()})")
    print(f"  Target:   {triple}")
    print(f"  Version:  {version}")
    print(f"  Source:   {TAURI_DIR}")
    print()


def _print_checks(checks: list[dict[str, Any]]) -> bool:
    all_req_ok = True
    print("Prerequisites:")
    for ch in checks:
        mark = "OK  " if ch["ok"] else ("MISS" if ch["required"] else "OPT ")
        print(f"  [{mark}] {ch['name']:<28} {ch['detail']}")
        if not ch["ok"] and ch["required"]:
            all_req_ok = False
    print()
    missing = [ch for ch in checks if not ch["ok"] and ch["required"]]
    if missing:
        print("Missing required tools:")
        for ch in missing:
            print(f"  • {ch['name']}:")
            for line in ch["hint"].splitlines():
                print(f"      {line}")
        print()
    return all_req_ok


def _prompt_choice() -> str:
    print("Select build mode:")
    print("  1) Standalone installer WITH bundled almond-bridge sidecar (Recommended)")
    print("  2) Lightweight Tauri shell only (uses ALMOND_HOME/almond-gui)")
    print("  3) Development mode (live Tauri window)")
    print("  4) Check prerequisites only")
    print("  q) Cancel")
    while True:
        try:
            ans = input("Choice [1]: ").strip().lower()
        except EOFError:
            return "cancel"
        if ans in ("", "1"):
            return "standalone"
        if ans == "2":
            return "shell"
        if ans == "3":
            return "dev"
        if ans == "4":
            return "check"
        if ans in ("q", "quit", "exit"):
            return "cancel"
        print("Please enter 1, 2, 3, 4, or q.")


def _ask_yes_no(prompt: str, default: bool = True) -> bool:
    hint = "Y/n" if default else "y/N"
    try:
        ans = input(f"{prompt} [{hint}]: ").strip().lower()
    except EOFError:
        return default
    if not ans:
        return default
    return ans in ("y", "yes", "s", "si", "sì")


def _find_built_artifacts(os_name: str, target_triple: str | None = None) -> list[Path]:
    bundle_roots = [SRC_TAURI / "target" / "release" / "bundle"]
    if target_triple:
        bundle_roots.insert(0, SRC_TAURI / "target" / target_triple / "release" / "bundle")
    exts = {
        "linux": (".AppImage", ".deb", ".rpm"),
        "macos": (".dmg", ".app"),
        "windows": (".msi", ".exe"),
    }.get(os_name, (".AppImage", ".deb", ".dmg", ".msi", ".exe"))
    found: list[Path] = []
    for root in bundle_roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if any(p.name.endswith(ext) for ext in exts) and (p.is_file() or (p.is_dir() and p.name.endswith(".app"))):
                found.append(p)
    return found


def ensure_rust_version(min_ver: tuple[int, int, int] = MIN_RUSTC, auto_yes: bool = False, dry_run: bool = False) -> bool:
    """Automatically update Rust via rustup when installed rustc is older than min_ver."""
    cur = parse_rustc_version(_cmd_version(["rustc", "--version"]))
    if cur is None or cur >= min_ver:
        return True
    if not shutil.which("rustup"):
        print(
            f"rustc {_fmt_ver(cur)} is older than required {_fmt_ver(min_ver)}, "
            "and rustup was not found on PATH. Please upgrade Rust manually.",
            file=sys.stderr,
        )
        return False
    print(f"\n[rust] rustc {_fmt_ver(cur)} is older than {_fmt_ver(min_ver)}.")
    if dry_run:
        _run(["rustup", "update", "stable"], dry_run=True)
        return True
    do_upd = auto_yes or _ask_yes_no("Run `rustup update stable` now?", default=True)
    if not do_upd:
        print("Skipped rustup update. Upgrade Rust manually and re-run.")
        return False
    _run(["rustup", "update", "stable"])
    new_cur = parse_rustc_version(_cmd_version(["rustc", "--version"]))
    if new_cur is not None and new_cur >= min_ver:
        print(f"  -> Rust updated to {_fmt_ver(new_cur)}.")
        return True
    print(
        f"rustc is now {_fmt_ver(new_cur) if new_cur else 'unknown'}, still below {_fmt_ver(min_ver)}.",
        file=sys.stderr,
    )
    return False


def classify_tauri_failure(output: str) -> str:
    """Classify a failed `tauri build` output into 'rustc', 'linuxdeploy', or 'other'."""
    low = (output or "").lower()
    if "requires rustc" in low or "is not supported by the following package" in low:
        return "rustc"
    if "failed to run linuxdeploy" in low or "linuxdeploy" in low and "appimage" in low:
        return "linuxdeploy"
    return "other"


def _run_capture(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> tuple[int, str]:
    """Run cmd streaming combined output to stdout while capturing it for failure classification."""
    printable = " ".join(f'"{c}"' if " " in c else c for c in cmd)
    print(f"  $ {printable}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    chunks: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        chunks.append(line)
    rc = proc.wait()
    return rc, "".join(chunks)


def build_sidecar(python_exe: str, os_name: str, target_triple: str,
                  dry_run: bool = False, force: bool = False) -> Path:
    BINARIES_DIR.mkdir(parents=True, exist_ok=True)
    out_file = BINARIES_DIR / sidecar_filename(target_triple)
    if not force and sidecar_is_fresh(out_file):
        print(f"\n[1/3] Reusing up-to-date almond-bridge sidecar: {out_file}")
        return out_file
    print("\n[1/3] Building almond-bridge sidecar with PyInstaller…")
    with tempfile.TemporaryDirectory(prefix="almond-pyi-") as tmp:
        td = Path(tmp)
        dist_dir = td / "dist"
        work_dir = td / "work"
        spec_dir = td / "spec"
        cmd = pyinstaller_cmd(python_exe, os_name, dist_dir, work_dir, spec_dir)
        _run(cmd, cwd=REPO_ROOT, dry_run=dry_run)
        if not dry_run:
            built_name = "almond-bridge.exe" if os_name == "windows" else "almond-bridge"
            built_path = dist_dir / built_name
            if not built_path.is_file():
                raise SystemExit(f"PyInstaller did not produce expected binary: {built_path}")
            shutil.copy2(built_path, out_file)
            if os_name != "windows":
                os.chmod(out_file, 0o755)
    print(f"  -> Sidecar ready: {out_file}")
    return out_file


def generate_icons(os_name: str, dry_run: bool = False) -> None:
    if not SVG_ICON.is_file():
        return
    npm_cmd = "npx.cmd" if os_name == "windows" and shutil.which("npx.cmd") else "npx"
    if (TAURI_DIR / "node_modules" / ".bin" / ("tauri.cmd" if os_name == "windows" else "tauri")).exists():
        print("\n[icons] Generating native icons (.png / .icns / .ico) from almond.svg…")
        _run([npm_cmd, "tauri", "icon", str(SVG_ICON), "-o", str(ICONS_DIR)], cwd=TAURI_DIR, dry_run=dry_run)
    else:
        print("\n[icons] Keeping existing PNG icons in src-tauri/icons/ (run after npm install for .icns/.ico).")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="build.py",
        description="Guided cross-platform builder for Almond Desktop (Tauri v2).",
    )
    ap.add_argument("--mode", choices=("standalone", "shell", "dev", "check"), default=None,
                    help="build mode (prompts interactively when omitted)")
    ap.add_argument("--check", action="store_true", help="check prerequisites and exit")
    ap.add_argument("--sidecar", dest="with_sidecar", action="store_true", default=None,
                    help="include PyInstaller almond-bridge sidecar")
    ap.add_argument("--no-sidecar", dest="with_sidecar", action="store_false",
                    help="skip sidecar bundling")
    ap.add_argument("--rebuild-sidecar", action="store_true",
                    help="force rebuilding almond-bridge sidecar even if already up to date")
    ap.add_argument("--target", default=None, help="explicit Rust target triple override")
    ap.add_argument("--skip-npm", action="store_true", help="skip npm install step")
    ap.add_argument("--skip-icons", action="store_true", help="skip icon generation step")
    ap.add_argument("--yes", "-y", action="store_true", help="accept defaults without prompting")
    ap.add_argument("--dry-run", action="store_true", help="print commands without executing them")
    args = ap.parse_args(argv)

    os_name = detect_os()
    triple = args.target or detect_host_triple(os_name)
    python_exe = choose_python()
    version = read_repo_version()

    _print_banner(os_name, triple, version)
    checks = check_prereqs(os_name, python_exe)
    req_ok = _print_checks(checks)

    mode = "check" if args.check else args.mode
    if mode is None:
        if args.yes or not sys.stdin.isatty():
            mode = "standalone" if args.with_sidecar is not False else "shell"
        else:
            mode = _prompt_choice()
    if mode == "cancel":
        print("Cancelled.")
        return 0
    if mode == "check":
        return 0 if req_ok else 1

    # Auto-upgrade outdated Rust toolchain via rustup before checking the rest
    rust_check = next((ch for ch in checks if ch["name"] == "Rust (rustc/cargo)"), None)
    if rust_check and not rust_check["ok"] and rust_check.get("updatable"):
        if ensure_rust_version(MIN_RUSTC, auto_yes=args.yes, dry_run=args.dry_run):
            if not args.dry_run:
                checks = check_prereqs(os_name, python_exe)
                req_ok = all(ch["ok"] for ch in checks if ch["required"])
        else:
            return 1

    if not req_ok and not args.dry_run:
        print("Cannot proceed until required prerequisites above are installed.", file=sys.stderr)
        return 1

    with_sidecar = (mode == "standalone") if args.with_sidecar is None else bool(args.with_sidecar)
    if mode == "dev":
        with_sidecar = False

    npm_cmd = "npm.cmd" if os_name == "windows" and shutil.which("npm.cmd") else "npm"
    npx_cmd = "npx.cmd" if os_name == "windows" and shutil.which("npx.cmd") else "npx"

    # Optional dependency auto-install (PyInstaller)
    if with_sidecar and not _python_has_module(python_exe, "PyInstaller"):
        if args.dry_run:
            print("[setup] Would install PyInstaller:")
            _run([python_exe, "-m", "pip", "install", "pyinstaller"], dry_run=True)
        else:
            do_inst = args.yes or _ask_yes_no(f"Install PyInstaller into {python_exe} now?", default=True)
            if not do_inst:
                print("Skipped PyInstaller install. Re-run with --mode shell or install PyInstaller first.")
                return 1
            _run([python_exe, "-m", "pip", "install", "pyinstaller"])

    # Build sidecar
    if with_sidecar:
        build_sidecar(python_exe, os_name, triple, dry_run=args.dry_run, force=args.rebuild_sidecar)

    # Install @tauri-apps/cli via npm
    if not args.skip_npm:
        has_nm = (TAURI_DIR / "node_modules" / ".bin" / ("tauri.cmd" if os_name == "windows" else "tauri")).exists()
        if not has_nm or args.dry_run:
            print("\n[2/3] Installing @tauri-apps/cli…")
            _run([npm_cmd, "install"], cwd=TAURI_DIR, dry_run=args.dry_run)

    # Icons
    if not args.skip_icons and mode != "dev":
        generate_icons(os_name, dry_run=args.dry_run)

    # Tauri dev / build
    override = build_config_override(version, with_sidecar=with_sidecar)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", prefix="almond-tauri-", delete=False, encoding="utf-8") as tf:
        json.dump(override, tf, indent=2)
        override_path = Path(tf.name)

    try:
        if mode == "dev":
            print("\n[3/3] Starting Tauri dev window…")
            _run([npx_cmd, "tauri", "dev", "--config", str(override_path)], cwd=TAURI_DIR, dry_run=args.dry_run)
        else:
            print("\n[3/3] Building native desktop bundle…")
            cmd = [npx_cmd, "tauri", "build", "--config", str(override_path)]
            if args.target:
                cmd.extend(["--target", args.target])
            if args.dry_run:
                _run(cmd, cwd=TAURI_DIR, dry_run=True)
            else:
                build_env = dict(os.environ)
                if os_name == "linux":
                    # Avoid linuxdeploy bundled-strip crashes on modern glibc (.relr.dyn)
                    build_env.setdefault("NO_STRIP", "true")
                rc, out = _run_capture(cmd, cwd=TAURI_DIR, env=build_env)
                if rc != 0:
                    kind = classify_tauri_failure(out)
                    if kind == "rustc" and shutil.which("rustup"):
                        print("\n[retry] A crate requires a newer rustc; updating via rustup and retrying once…")
                        _run(["rustup", "update", "stable"])
                        rc, out = _run_capture(cmd, cwd=TAURI_DIR, env=build_env)
                        kind = classify_tauri_failure(out) if rc != 0 else ""
                    if rc != 0 and kind == "linuxdeploy" and os_name == "linux":
                        print("\n[warn] AppImage bundling (linuxdeploy) failed; continuing with deb,rpm bundles…")
                        fallback_cmd = [*cmd, "--bundles", "deb,rpm"]
                        rc, _ = _run_capture(fallback_cmd, cwd=TAURI_DIR, env=build_env)
                    if rc != 0:
                        raise SystemExit(rc)
    finally:
        override_path.unlink(missing_ok=True)

    if mode != "dev" and not args.dry_run:
        artifacts = _find_built_artifacts(os_name, args.target)
        print("\n============================================================")
        if artifacts:
            print("  Build complete! Generated installers:")
            for a in artifacts:
                print(f"    • {a}")
        else:
            print("  Build complete! Check tools/gui/tauri/src-tauri/target/release/bundle/")
        print("============================================================")
    elif args.dry_run:
        print("\nDry run finished (no files modified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
