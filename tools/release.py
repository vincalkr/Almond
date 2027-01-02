#!/usr/bin/env python3
"""tools/release.py - SemVer bump and Git Flow release helper for Almond (never pushes)."""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from version import VERSION_FILE, bump_semver, parse_semver, read_version  # noqa: E402

CHANGELOG_FILE = ROOT / "CHANGELOG.md"
README_FILE = ROOT / "README.md"
VERSION_MARKER_RE = re.compile(r"(<!--\s*version\s*-->)v?[^<]*(<!--\s*/version\s*-->)")


def update_changelog_text(text: str, new_version: str, release_date: str | None = None) -> str:
    parse_semver(new_version)
    if re.search(rf"^##\s+\[{re.escape(new_version)}\](?:\s|$)", text, flags=re.M):
        return text
    today = release_date or dt.date.today().isoformat()
    m = re.search(r"^##\s+\[Unreleased\][ \t]*\n?", text, flags=re.M)
    if not m:
        header = f"## [Unreleased]\n\n## [{new_version}] - {today}\n\n"
        return header + text.lstrip("\n")
    rest = text[m.end():]
    next_sec = re.search(r"^##\s+\[", rest, flags=re.M)
    if next_sec:
        unreleased_body = rest[:next_sec.start()].strip()
        after = rest[next_sec.start():]
    else:
        unreleased_body = rest.strip()
        after = ""
    parts = [text[:m.start()], "## [Unreleased]\n\n", f"## [{new_version}] - {today}\n\n"]
    if unreleased_body:
        parts.append(unreleased_body + "\n\n")
    if after:
        parts.append(after)
    return "".join(parts)


def update_readme_version(text: str, new_version: str) -> str:
    parse_semver(new_version)
    return VERSION_MARKER_RE.sub(rf"\1v{new_version}\2", text)


def _git(*args: str, check: bool = True, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        capture_output=True,
        text=True,
        env=full_env,
        check=check,
    )


def _current_branch() -> str:
    r = _git("rev-parse", "--abbrev-ref", "HEAD", check=False)
    return r.stdout.strip() if r.returncode == 0 else ""


def _latest_tag() -> str:
    r = _git("tag", "-l", "v*", "--sort=-version:refname", check=False)
    if r.returncode != 0:
        return ""
    lines = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    return lines[0] if lines else ""


def _ensure_clean():
    r = _git("status", "--porcelain", check=False)
    if r.stdout.strip():
        raise SystemExit("release: working tree is dirty; commit or stash changes first.")


def _apply_version_files(new_version: str, dry_run: bool = False, update_changelog: bool = True):
    old = read_version(VERSION_FILE)
    if dry_run:
        print(f"[dry-run] VERSION: {old} -> {new_version}")
    else:
        VERSION_FILE.write_text(new_version + "\n", encoding="utf-8")
        print(f"VERSION: {old} -> {new_version}")

    if update_changelog and CHANGELOG_FILE.is_file():
        orig = CHANGELOG_FILE.read_text(encoding="utf-8")
        updated = update_changelog_text(orig, new_version)
        if updated != orig:
            if dry_run:
                print(f"[dry-run] CHANGELOG.md: promote [Unreleased] -> [{new_version}]")
            else:
                CHANGELOG_FILE.write_text(updated, encoding="utf-8")
                print(f"CHANGELOG.md: promoted [Unreleased] -> [{new_version}]")

    if README_FILE.is_file():
        orig = README_FILE.read_text(encoding="utf-8")
        updated = update_readme_version(orig, new_version)
        if updated != orig:
            if dry_run:
                print(f"[dry-run] README.md: version marker -> v{new_version}")
            else:
                README_FILE.write_text(updated, encoding="utf-8")
                print(f"README.md: updated version marker -> v{new_version}")


def _cmd_show(_args: argparse.Namespace) -> int:
    cur = read_version(VERSION_FILE)
    branch = _current_branch() or "(unknown)"
    tag = _latest_tag() or "(none)"
    print(f"version : {cur}")
    print(f"branch  : {branch}")
    print(f"tag     : {tag}")
    try:
        print(f"next    : patch={bump_semver(cur, 'patch')}  minor={bump_semver(cur, 'minor')}  major={bump_semver(cur, 'major')}")
    except ValueError:
        pass
    return 0


def _cmd_bump(args: argparse.Namespace) -> int:
    new_v = bump_semver(read_version(VERSION_FILE), args.target)
    _apply_version_files(new_v, dry_run=args.dry_run, update_changelog=not args.no_changelog)
    return 0


def _cmd_start(args: argparse.Namespace) -> int:
    kind = "hotfix" if args.hotfix else "release"
    new_v = bump_semver(read_version(VERSION_FILE), args.target)
    if args.dry_run:
        print(f"[dry-run] git flow {kind} start {new_v}")
        _apply_version_files(new_v, dry_run=True, update_changelog=True)
        print(f"[dry-run] git commit -m 'Bump version to {new_v}'")
        return 0
    _ensure_clean()
    r = _git("flow", kind, "start", new_v, check=False)
    if r.returncode != 0:
        raise SystemExit(r.stderr.strip() or r.stdout.strip() or f"git flow {kind} start failed")
    _apply_version_files(new_v, dry_run=False, update_changelog=True)
    files = ["VERSION"]
    if CHANGELOG_FILE.is_file():
        files.append("CHANGELOG.md")
    if README_FILE.is_file():
        files.append("README.md")
    _git("add", *files)
    st = _git("status", "--porcelain", check=False)
    if st.stdout.strip():
        _git("commit", "-m", f"Bump version to {new_v}")
    print(f"Started {kind}/{new_v}. Finish with: ./tools/release.py finish {new_v}{' --hotfix' if args.hotfix else ''}")
    return 0


def _detect_branch_version(hotfix: bool) -> tuple[str, bool]:
    br = _current_branch()
    if br.startswith("release/"):
        return br[len("release/"):], False
    if br.startswith("hotfix/"):
        return br[len("hotfix/"):], True
    raise SystemExit("release: specify X.Y.Z or run from a release/* or hotfix/* branch.")


def _cmd_finish(args: argparse.Namespace) -> int:
    if args.version:
        ver = args.version.lstrip("v")
        parse_semver(ver)
        is_hotfix = bool(args.hotfix)
    else:
        ver, is_hotfix = _detect_branch_version(args.hotfix)
        if args.hotfix:
            is_hotfix = True
    kind = "hotfix" if is_hotfix else "release"
    if args.dry_run:
        print(f"[dry-run] GIT_MERGE_AUTOEDIT=no git flow {kind} finish -m 'Release v{ver}' {ver}")
        return 0
    _ensure_clean()
    r = _git("flow", kind, "finish", "-m", f"Release v{ver}", ver, check=False, env={"GIT_MERGE_AUTOEDIT": "no"})
    if r.returncode != 0:
        raise SystemExit(r.stderr.strip() or r.stdout.strip() or f"git flow {kind} finish failed")
    print(r.stdout.strip())
    print(f"Finished {kind} v{ver} locally (not pushed).")
    return 0


def _cmd_release(args: argparse.Namespace) -> int:
    new_v = bump_semver(read_version(VERSION_FILE), args.target)
    rc = _cmd_start(args)
    if rc != 0:
        return rc
    fin = argparse.Namespace(version=new_v, hotfix=args.hotfix, dry_run=args.dry_run)
    return _cmd_finish(fin)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="./tools/release.py", description="SemVer & Git Flow release helper for Almond (never pushes).")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("show", help="show current version, branch, latest tag, and next bumps")

    pb = sub.add_parser("bump", help="update VERSION, CHANGELOG.md, and README.md without touching git")
    pb.add_argument("target", help="patch, minor, major, or explicit X.Y.Z")
    pb.add_argument("--dry-run", action="store_true")
    pb.add_argument("--no-changelog", action="store_true")

    ps = sub.add_parser("start", help="start a Git Flow release/hotfix branch and bump version files")
    ps.add_argument("target", help="patch, minor, major, or explicit X.Y.Z")
    ps.add_argument("--hotfix", action="store_true")
    ps.add_argument("--dry-run", action="store_true")

    pf = sub.add_parser("finish", help="finish a Git Flow release/hotfix branch and create local tag vX.Y.Z")
    pf.add_argument("version", nargs="?", help="version X.Y.Z (default: detect from current branch)")
    pf.add_argument("--hotfix", action="store_true")
    pf.add_argument("--dry-run", action="store_true")

    pr = sub.add_parser("cut", aliases=["release"], help="run start and finish locally (never pushes)")
    pr.add_argument("target", help="patch, minor, major, or explicit X.Y.Z")
    pr.add_argument("--hotfix", action="store_true")
    pr.add_argument("--dry-run", action="store_true")

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Allow shorthand: `./almond release minor [--dry-run]` -> `./almond release cut minor [--dry-run]`
    first_pos = next((a for a in raw_argv if not a.startswith("-")), None)
    if first_pos is not None:
        is_shorthand = first_pos.lower() in ("patch", "minor", "major")
        if not is_shorthand:
            try:
                parse_semver(first_pos)
                is_shorthand = True
            except ValueError:
                is_shorthand = False
        if is_shorthand:
            raw_argv = ["cut", *raw_argv]

    args = ap.parse_args(raw_argv)
    if args.cmd in (None, "show"):
        return _cmd_show(args)
    if args.cmd == "bump":
        return _cmd_bump(args)
    if args.cmd == "start":
        return _cmd_start(args)
    if args.cmd == "finish":
        return _cmd_finish(args)
    if args.cmd in ("cut", "release"):
        return _cmd_release(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
