#!/usr/bin/env python3
"""tools/gui/pack_runtime.py - Package compiled almond-engine, vision encoders, and config templates.

Produces release assets compatible with Almond Desktop's RuntimeManager (tools/gui/runtime_mgr.py):
  python3 tools/gui/pack_runtime.py \
      --engine build-hip-fused/almond-engine \
      --vision build-vision/build/bin/almond-vision \
      --vision-hy4 build-vision-hy4/bin/almond-vision \
      --configs-from . \
      --id rocm7-gfx1100 \
      --version 0.1.0 \
      --label "ROCm 7.x · RX 7900 XTX (gfx1100)" \
      --base-url https://github.com/vincalkr/Almond/releases/download/runtime-0.1.0 \
      --out-dir dist/runtime
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tarfile
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _detect_os() -> str:
    s = platform.system().lower()
    if s.startswith("darwin"):
        return "macos"
    if s.startswith("win"):
        return "windows"
    return "linux"


def _detect_arch() -> str:
    m = platform.machine().lower()
    return "arm64" if m in ("aarch64", "arm64") else "x86_64"


def _pack_tar(src_files: list[tuple[Path, str]], out_tar: Path) -> dict[str, Any]:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        for src, arcname in src_files:
            info = tf.gettarinfo(str(src), arcname=arcname)
            if os.name != "nt":
                info.mode = 0o755 if src.stat().st_mode & 0o111 else 0o644
            info.uid = 0
            info.gid = 0
            info.uname = "root"
            info.gname = "root"
            with src.open("rb") as fh:
                tf.addfile(info, fh)
    return {
        "name": out_tar.name,
        "size": int(out_tar.stat().st_size),
        "sha256": sha256_file(out_tar),
    }


def collect_config_files(repo_root: Path) -> list[tuple[Path, str]]:
    """Allowlist static model configs, router template, wrapper script, and tiny metadata/tuning files.

    Never includes secrets (api-key.txt, gui-*.json, telegram.json), chats, logs, slots, caches, or expert profiles.
    """
    local_dir = repo_root / "local"
    if not local_dir.is_dir():
        return []
    out: list[tuple[Path, str]] = []
    seen: set[str] = set()

    def _add(p: Path):
        if not p.is_file():
            return
        rel = p.relative_to(local_dir).as_posix()
        if rel not in seen:
            seen.add(rel)
            out.append((p, rel))

    _add(local_dir / "router.json")
    _add(local_dir / "ds41-engine-local.sh")
    _add(local_dir / "rank-1214.bin")
    _add(local_dir / "unsloth-1214-ud-iq2xxs-meta" / "meta.gguf")
    for p in sorted(local_dir.glob("*-local*.json")):
        if "expert-map" in p.name or p.name.startswith("gui-"):
            continue
        _add(p)
    hip_dir = local_dir / "hipblaslt"
    if hip_dir.is_dir():
        for p in sorted(hip_dir.glob("*.txt")):
            _add(p)
    return out


def package_runtime(
    *,
    engine: Path,
    release_id: str,
    version: str,
    label: str,
    out_dir: Path,
    base_url: str,
    os_name: str | None = None,
    arch: str | None = None,
    gpu_arch: str = "",
    vision: Path | None = None,
    vision_hy4: Path | None = None,
    configs_from: Path | None = None,
    manifest_name: str = "runtime-manifest.json",
    merge_manifest: bool = True,
) -> dict[str, Any]:
    engine = engine.resolve()
    if not engine.is_file():
        raise FileNotFoundError(f"Engine binary not found: {engine}")
    if not release_id or any(c in release_id for c in ("/", "\\", "..")):
        raise ValueError(f"Invalid runtime id: {release_id!r}")
    if not version or any(c in version for c in ("/", "\\", "..")):
        raise ValueError(f"Invalid runtime version: {version!r}")

    os_name = os_name or _detect_os()
    arch = arch or _detect_arch()
    base_url = base_url.rstrip("/")
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    exe_suffix = ".exe" if os_name == "windows" else ""

    exe_arc = f"{release_id}-{version}/almond-engine{exe_suffix}"
    main_tar = out_dir / f"almond-engine-{release_id}-{version}.tar.gz"
    main_info = _pack_tar([(engine, exe_arc)], main_tar)
    assets: list[dict[str, Any]] = [
        {
            "name": main_info["name"],
            "kind": "engine",
            "url": f"{base_url}/{main_info['name']}",
            "size": main_info["size"],
            "sha256": main_info["sha256"],
            "optional": False,
        }
    ]

    vis_files: list[tuple[Path, str]] = []
    if vision is not None:
        vision = vision.resolve()
        if not vision.is_file():
            raise FileNotFoundError(f"Vision binary not found: {vision}")
        vis_files.append((vision, f"almond-vision{exe_suffix}"))
    if vision_hy4 is not None:
        vision_hy4 = vision_hy4.resolve()
        if not vision_hy4.is_file():
            raise FileNotFoundError(f"Hy4 vision binary not found: {vision_hy4}")
        vis_files.append((vision_hy4, f"almond-vision-hy4{exe_suffix}"))
    if vis_files:
        vis_tar = out_dir / f"almond-vision-{release_id}-{version}.tar.gz"
        vis_info = _pack_tar(vis_files, vis_tar)
        assets.append({
            "name": vis_info["name"],
            "kind": "vision",
            "url": f"{base_url}/{vis_info['name']}",
            "size": vis_info["size"],
            "sha256": vis_info["sha256"],
            "optional": True,
        })

    if configs_from is not None:
        cfg_files = collect_config_files(configs_from.resolve())
        if cfg_files:
            cfg_tar = out_dir / f"almond-configs-{release_id}-{version}.tar.gz"
            cfg_info = _pack_tar(cfg_files, cfg_tar)
            assets.append({
                "name": cfg_info["name"],
                "kind": "configs",
                "url": f"{base_url}/{cfg_info['name']}",
                "size": cfg_info["size"],
                "sha256": cfg_info["sha256"],
                "optional": False,
                "files": len(cfg_files),
            })

    entry: dict[str, Any] = {
        "id": release_id,
        "engine_version": version,
        "label": label,
        "os": os_name,
        "arch": arch,
        "assets": assets,
    }
    if gpu_arch:
        entry["gpu_arch"] = gpu_arch

    manifest_path = out_dir / manifest_name
    releases: list[dict[str, Any]] = []
    if merge_manifest and manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            releases = [
                r for r in (existing.get("releases") or [])
                if not (r.get("id") == release_id and r.get("engine_version") == version)
            ]
        except (OSError, ValueError):
            releases = []
    releases.append(entry)
    manifest = {"schema": 1, "releases": releases}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"manifest": manifest_path, "entry": entry, "archive": main_tar, "assets": assets}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Package almond-engine + vision + configs + runtime-manifest.json")
    ap.add_argument("--engine", type=Path, required=True, help="Path to compiled almond-engine binary")
    ap.add_argument("--vision", type=Path, default=None, help="Optional standard almond-vision binary (GLM/Qwen)")
    ap.add_argument("--vision-hy4", type=Path, default=None, help="Optional Hy4 almond-vision binary")
    ap.add_argument("--configs-from", type=Path, default=None, help="Repo root to bundle allowlisted local/* configs from")
    ap.add_argument("--id", required=True, help="Runtime ID (e.g. rocm7-gfx1100)")
    ap.add_argument("--version", required=True, help="Engine version (e.g. 0.1.0)")
    ap.add_argument("--label", default="", help="Human-readable label shown in Almond Desktop")
    ap.add_argument("--os", dest="os_name", default=None, choices=("linux", "macos", "windows"))
    ap.add_argument("--arch", default=None, choices=("x86_64", "arm64"))
    ap.add_argument("--gpu-arch", default="", help="Optional GPU target (e.g. gfx1100)")
    ap.add_argument("--base-url", required=True, help="Release download base URL (without trailing filename)")
    ap.add_argument("--out-dir", type=Path, default=Path("dist/runtime"), help="Output directory")
    ap.add_argument("--no-merge", action="store_true", help="Overwrite runtime-manifest.json instead of merging")
    args = ap.parse_args(argv)

    res = package_runtime(
        engine=args.engine,
        release_id=args.id,
        version=args.version,
        label=args.label or f"{args.id} {args.version}",
        out_dir=args.out_dir,
        base_url=args.base_url,
        os_name=args.os_name,
        arch=args.arch,
        gpu_arch=args.gpu_arch,
        vision=args.vision,
        vision_hy4=args.vision_hy4,
        configs_from=args.configs_from,
        merge_manifest=not args.no_merge,
    )
    for a in res["assets"]:
        opt = " (optional)" if a.get("optional") else ""
        print(f"Asset [{a['kind']}]{opt}: {a['name']} ({a['size'] / 1e6:.1f} MB) sha256={a['sha256'][:16]}...")
    print(f"Manifest: {res['manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
