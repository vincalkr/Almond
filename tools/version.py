"""tools/version.py - Single source of truth for Almond's SemVer version (stdlib only)."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    ROOT = Path(sys._MEIPASS)
else:
    ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = ROOT / "VERSION"
SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


def read_version(version_file: Path = VERSION_FILE) -> str:
    try:
        v = version_file.read_text(encoding="utf-8").strip()
        return v or "0.0.0"
    except OSError:
        return "0.0.0"


def git_short_sha(root: Path = ROOT) -> str:
    try:
        r = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=1,
            check=False,
        )
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def version_info(root: Path = ROOT) -> dict[str, str]:
    v = read_version(root / "VERSION")
    sha = git_short_sha(root)
    return {
        "version": v,
        "git_sha": sha,
        "full": f"{v}+{sha}" if sha else v,
    }


def format_version(prog: str = "almond", root: Path = ROOT) -> str:
    info = version_info(root)
    return f"{prog} {info['version']} ({info['git_sha']})" if info["git_sha"] else f"{prog} {info['version']}"


def parse_semver(v: str) -> tuple[int, int, int]:
    s = v.strip()
    if s.startswith("v"):
        s = s[1:]
    m = SEMVER_RE.match(s)
    if not m:
        raise ValueError(f"invalid SemVer version: {v!r} (expected X.Y.Z)")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def bump_semver(current: str, target: str) -> str:
    major, minor, patch = parse_semver(current)
    t = target.strip().lower()
    if t == "patch":
        return f"{major}.{minor}.{patch + 1}"
    if t == "minor":
        return f"{major}.{minor + 1}.0"
    if t == "major":
        return f"{major + 1}.0.0"
    nm, nn, np_ = parse_semver(target)
    return f"{nm}.{nn}.{np_}"
