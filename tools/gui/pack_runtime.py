#!/usr/bin/env python3
"""tools/gui/pack_runtime.py - Package almond-engine, vision encoders, configs, and optional extras modules.

Produces release assets compatible with Almond Desktop's RuntimeManager (tools/gui/runtime_mgr.py):
  # Full engine + vision + configs + optional Whisper/Piper/MAI-UI modules:
  python3 tools/gui/pack_runtime.py \
      --engine build-hip-fused/almond-engine \
      --vision build-vision/build/bin/almond-vision \
      --vision-hy4 build-vision-hy4/bin/almond-vision \
      --configs-from . \
      --whisper --piper --gui-agent \
      --id rocm10-gfx1100 \
      --version 0.1.0 \
      --label "ROCm 10.2 · RX 7900 XTX (gfx1100)" \
      --base-url https://github.com/vincalkr/Almond/releases/download/runtime-0.1.0 \
      --out-dir dist/runtime

  # Or publish only Whisper/Piper/MAI-UI without rebuilding almond-engine:
  python3 tools/gui/pack_runtime.py \
      --extras-only --whisper --piper --gui-agent \
      --id extras-linux-x64 --version 0.1.0 \
      --base-url https://github.com/vincalkr/Almond/releases/download/runtime-extras-0.1.0 \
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
            if src.is_symlink():
                link_t = os.readlink(src)
                if os.path.isabs(link_t):
                    continue  # Never pack absolute symlinks (rejected by RuntimeManager)
                info = tarfile.TarInfo(name=arcname)
                info.type = tarfile.SYMTYPE
                info.linkname = link_t
                info.uid = 0
                info.gid = 0
                info.uname = "root"
                info.gname = "root"
                tf.addfile(info)
                continue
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


def collect_whisper_files(repo_root: Path, include_model: bool = False) -> list[tuple[Path, str]]:
    """Collect whisper.cpp binaries + shared libs, and optionally models/whisper/*.bin."""
    out: list[tuple[Path, str]] = []
    bin_dir = repo_root / "third_party" / "whisper.cpp" / "build" / "bin"
    if bin_dir.is_dir():
        for p in sorted(bin_dir.iterdir()):
            if p.name in ("whisper-cli", "whisper-cli.exe", "whisper-server", "whisper-server.exe") or ".so" in p.name or p.suffix.lower() in (".dll", ".dylib"):
                out.append((p, f"bin/{p.name}"))
    if include_model:
        mdir = repo_root / "models" / "whisper"
        if mdir.is_dir():
            for p in sorted(mdir.glob("ggml-*.bin")):
                if p.is_file():
                    out.append((p, f"models/whisper/{p.name}"))
    return out


def collect_piper_files(repo_root: Path, include_models: bool = False) -> list[tuple[Path, str]]:
    """Collect relocatable Piper site-packages (no absolute venv symlinks), plus optional voices."""
    out: list[tuple[Path, str]] = []
    venv_lib = repo_root / "third_party" / "piper-venv" / "lib"
    if venv_lib.is_dir():
        for sp in sorted(venv_lib.glob("python*/site-packages")):
            if not sp.is_dir():
                continue
            for p in sorted(sp.rglob("*")):
                if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                    continue
                if any(part == "pip" or part.startswith("pip-") for part in p.relative_to(sp).parts[:1]):
                    continue
                if p.is_symlink() and os.path.isabs(os.readlink(p)):
                    continue
                if p.is_file() or p.is_symlink():
                    rel = p.relative_to(sp).as_posix()
                    out.append((p, f"site-packages/{rel}"))
            break
    if include_models:
        mdir = repo_root / "models" / "piper"
        if mdir.is_dir():
            for p in sorted(mdir.iterdir()):
                if p.is_file() and (p.name.endswith(".onnx") or p.name.endswith(".onnx.json") or p.name.startswith("MODEL_CARD")):
                    out.append((p, f"models/piper/{p.name}"))
    return out


def collect_gui_agent_files(repo_root: Path, include_models: bool = False) -> list[tuple[Path, str]]:
    """Collect llama-server + runtime libs for MAI-UI, local/gui-agent.json, and optional GGUF weights."""
    out: list[tuple[Path, str]] = []
    bin_dir = repo_root / "build-llama-latest" / "build" / "bin"
    if bin_dir.is_dir():
        for p in sorted(bin_dir.iterdir()):
            nm = p.name
            want = nm in ("llama-server", "llama-server.exe") or (
                (".so" in nm or p.suffix.lower() in (".dll", ".dylib"))
                and nm.startswith(("libllama", "libggml", "libmtmd"))
            )
            if want:
                out.append((p, f"bin/{nm}"))
    cfg = repo_root / "local" / "gui-agent.json"
    if cfg.is_file():
        out.append((cfg, "configs/gui-agent.json"))
    if include_models:
        mdir = repo_root / "models" / "gui-agent"
        if mdir.is_dir():
            for p in sorted(mdir.glob("*.gguf")):
                if p.is_file():
                    out.append((p, f"models/gui-agent/{p.name}"))
    return out


def package_runtime(
    *,
    engine: Path | None,
    release_id: str,
    version: str,
    label: str,
    out_dir: Path,
    base_url: str,
    os_name: str | None = None,
    arch: str | None = None,
    gpu_arch: str = "",
    engine_qwen4: Path | None = None,
    vision: Path | None = None,
    vision_hy4: Path | None = None,
    configs_from: Path | None = None,
    whisper_from: Path | None = None,
    include_whisper_model: bool = False,
    piper_from: Path | None = None,
    include_piper_models: bool = False,
    gui_agent_from: Path | None = None,
    include_gui_agent_models: bool = False,
    manifest_name: str = "runtime-manifest.json",
    merge_manifest: bool = True,
) -> dict[str, Any]:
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

    assets: list[dict[str, Any]] = []
    main_tar: Path | None = None

    if engine is not None:
        engine = engine.resolve()
        if not engine.is_file():
            raise FileNotFoundError(f"Engine binary not found: {engine}")
        eng_files: list[tuple[Path, str]] = [(engine, f"{release_id}-{version}/almond-engine{exe_suffix}")]
        if engine_qwen4 is not None:
            engine_qwen4 = engine_qwen4.resolve()
            if not engine_qwen4.is_file():
                raise FileNotFoundError(f"Qwen4 engine binary not found: {engine_qwen4}")
            eng_files.append((engine_qwen4, f"{release_id}-{version}/almond-engine-qwen4{exe_suffix}"))
        main_tar = out_dir / f"almond-engine-{release_id}-{version}.tar.gz"
        main_info = _pack_tar(eng_files, main_tar)
        assets.append({
            "name": main_info["name"],
            "kind": "engine",
            "url": f"{base_url}/{main_info['name']}",
            "size": main_info["size"],
            "sha256": main_info["sha256"],
            "optional": False,
        })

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

    if whisper_from is not None:
        w_files = collect_whisper_files(whisper_from.resolve(), include_model=include_whisper_model)
        if not w_files:
            raise FileNotFoundError(f"No Whisper binaries found under {whisper_from}")
        w_tar = out_dir / f"almond-whisper-{release_id}-{version}.tar.gz"
        w_info = _pack_tar(w_files, w_tar)
        assets.append({
            "name": w_info["name"],
            "kind": "whisper",
            "url": f"{base_url}/{w_info['name']}",
            "size": w_info["size"],
            "sha256": w_info["sha256"],
            "optional": True,
            "has_models": bool(include_whisper_model),
        })

    if piper_from is not None:
        p_files = collect_piper_files(piper_from.resolve(), include_models=include_piper_models)
        if not p_files:
            raise FileNotFoundError(f"No Piper environment found under {piper_from}")
        p_tar = out_dir / f"almond-piper-{release_id}-{version}.tar.gz"
        p_info = _pack_tar(p_files, p_tar)
        assets.append({
            "name": p_info["name"],
            "kind": "piper",
            "url": f"{base_url}/{p_info['name']}",
            "size": p_info["size"],
            "sha256": p_info["sha256"],
            "optional": True,
            "has_models": bool(include_piper_models),
        })

    if gui_agent_from is not None:
        g_files = collect_gui_agent_files(gui_agent_from.resolve(), include_models=include_gui_agent_models)
        if not g_files:
            raise FileNotFoundError(f"No MAI-UI / llama-server files found under {gui_agent_from}")
        g_tar = out_dir / f"almond-gui-agent-{release_id}-{version}.tar.gz"
        g_info = _pack_tar(g_files, g_tar)
        assets.append({
            "name": g_info["name"],
            "kind": "gui-agent",
            "url": f"{base_url}/{g_info['name']}",
            "size": g_info["size"],
            "sha256": g_info["sha256"],
            "optional": True,
            "has_models": bool(include_gui_agent_models),
        })

    if not assets:
        raise ValueError("No runtime or extras assets selected to package.")

    entry: dict[str, Any] = {
        "id": release_id,
        "engine_version": version,
        "label": label,
        "os": os_name,
        "arch": arch,
        "kind": "runtime" if engine is not None else "extras",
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
    ap = argparse.ArgumentParser(description="Package almond-engine + vision + configs + Whisper/Piper/MAI-UI extras")
    ap.add_argument("--engine", type=Path, default=None, help="Path to compiled almond-engine binary")
    ap.add_argument("--engine-qwen4", type=Path, default=None, help="Optional build-qwen4/almond-engine binary (Qwen4-35B-A3B geometry)")
    ap.add_argument("--extras-only", action="store_true", help="Package only optional extras modules without almond-engine")
    ap.add_argument("--vision", type=Path, default=None, help="Optional standard almond-vision binary (GLM/Qwen)")
    ap.add_argument("--vision-hy4", type=Path, default=None, help="Optional Hy4 almond-vision binary")
    ap.add_argument("--configs-from", type=Path, default=None, help="Repo root to bundle allowlisted local/* configs from")
    ap.add_argument("--whisper", action="store_true", help="Bundle Whisper.cpp CLI + libs as optional module")
    ap.add_argument("--include-whisper-model", action="store_true", help="Include models/whisper/ggml-*.bin inside Whisper module")
    ap.add_argument("--piper", action="store_true", help="Bundle relocatable Piper site-packages as optional module")
    ap.add_argument("--include-piper-models", action="store_true", help="Include models/piper/*.onnx* voices inside Piper module")
    ap.add_argument("--gui-agent", action="store_true", help="Bundle llama-server + libs + gui-agent.json for MAI-UI")
    ap.add_argument("--include-gui-agent-models", action="store_true", help="Include models/gui-agent/MAI-UI-*.gguf weights")
    ap.add_argument("--repo-root", type=Path, default=Path("."), help="Repo root for extras discovery (default: .)")
    ap.add_argument("--id", required=True, help="Runtime/module ID (e.g. rocm10-gfx1100 or extras-linux-x64)")
    ap.add_argument("--version", required=True, help="Version (e.g. 0.1.0)")
    ap.add_argument("--label", default="", help="Human-readable label shown in Almond Desktop")
    ap.add_argument("--os", dest="os_name", default=None, choices=("linux", "macos", "windows"))
    ap.add_argument("--arch", default=None, choices=("x86_64", "arm64"))
    ap.add_argument("--gpu-arch", default="", help="Optional GPU target (e.g. gfx1100)")
    ap.add_argument("--base-url", required=True, help="Release download base URL (without trailing filename)")
    ap.add_argument("--out-dir", type=Path, default=Path("dist/runtime"), help="Output directory")
    ap.add_argument("--no-merge", action="store_true", help="Overwrite runtime-manifest.json instead of merging")
    args = ap.parse_args(argv)

    if not args.extras_only and args.engine is None:
        ap.error("--engine is required unless --extras-only is set.")

    root = args.repo_root.resolve()
    res = package_runtime(
        engine=None if args.extras_only else args.engine,
        release_id=args.id,
        version=args.version,
        label=args.label or f"{args.id} {args.version}",
        out_dir=args.out_dir,
        base_url=args.base_url,
        os_name=args.os_name,
        arch=args.arch,
        gpu_arch=args.gpu_arch,
        engine_qwen4=args.engine_qwen4,
        vision=args.vision,
        vision_hy4=args.vision_hy4,
        configs_from=args.configs_from,
        whisper_from=root if args.whisper else None,
        include_whisper_model=args.include_whisper_model,
        piper_from=root if args.piper else None,
        include_piper_models=args.include_piper_models,
        gui_agent_from=root if args.gui_agent else None,
        include_gui_agent_models=args.include_gui_agent_models,
        merge_manifest=not args.no_merge,
    )
    for a in res["assets"]:
        opt = " (optional)" if a.get("optional") else ""
        print(f"Asset [{a['kind']}]{opt}: {a['name']} ({a['size'] / 1e6:.1f} MB) sha256={a['sha256'][:16]}...")
    print(f"Manifest: {res['manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
