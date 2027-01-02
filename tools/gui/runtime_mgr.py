"""tools/gui/runtime_mgr.py - Precompiled almond-engine runtime manager (GitHub Releases + SHA-256 + rollback)."""
from __future__ import annotations

import ctypes.util
import json
import os
import platform
import shutil
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from downloads import DownloadFile, DownloadManager

DEFAULT_MANIFEST_REPO = "vincalkr/Almond"
DEFAULT_MANIFEST_ASSET = "runtime-manifest.json"
ROCM_LINUX_LIBS = ("libamdhip64.so.7", "librocblas.so.5", "libhipblas.so.3", "libhipblaslt.so.1")


def _detect_os() -> str:
    s = platform.system().lower()
    if s.startswith("darwin"):
        return "macos"
    if s.startswith("win"):
        return "windows"
    return "linux"


def _detect_arch() -> str:
    m = platform.machine().lower()
    if m in ("aarch64", "arm64"):
        return "arm64"
    return "x86_64"


def _check_shared_libs(libs: tuple[str, ...]) -> list[dict[str, Any]]:
    search_dirs: list[Path] = []
    for env_k in ("LD_LIBRARY_PATH",):
        for part in (os.environ.get(env_k) or "").split(os.pathsep):
            if part:
                search_dirs.append(Path(part))
    for p in (Path("/opt/rocm/lib"), *sorted(Path("/opt").glob("rocm-*/lib")),
              Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/local/lib")):
        if p.is_dir():
            search_dirs.append(p)
    out = []
    for name in libs:
        found = any((d / name).exists() for d in search_dirs)
        if not found:
            base = name.split(".so")[0]
            if base.startswith("lib"):
                found = bool(ctypes.util.find_library(base[3:]))
        out.append({"name": name, "ok": found})
    return out


def _detect_amd_gpus() -> list[str]:
    gpus: list[str] = []
    drm = Path("/sys/class/drm")
    if drm.is_dir():
        for card in sorted(drm.glob("card[0-9]*")):
            vendor = card / "device" / "vendor"
            try:
                if vendor.is_file() and vendor.read_text(encoding="utf-8").strip().lower() == "0x1002":
                    gpus.append(card.name)
            except OSError:
                continue
    return gpus


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for m in tf.getmembers():
            target = (dest_resolved / m.name).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError:
                raise ValueError(f"Unsafe archive path rejected: {m.name}")
            if m.issym() or m.islnk():
                link_t = Path(m.linkname)
                if link_t.is_absolute():
                    raise ValueError(f"Unsafe absolute symlink rejected: {m.name} -> {m.linkname}")
                resolved_link = (target.parent / link_t).resolve()
                try:
                    resolved_link.relative_to(dest_resolved)
                except ValueError:
                    raise ValueError(f"Unsafe escaping symlink rejected: {m.name} -> {m.linkname}")
        tf.extractall(dest_resolved)


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        for info in zf.infolist():
            target = (dest_resolved / info.filename).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError:
                raise ValueError(f"Unsafe archive path rejected: {info.filename}")
        zf.extractall(dest_resolved)


def extract_archive(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith((".tar.gz", ".tgz", ".tar.xz", ".tar.bz2", ".tar")):
        _safe_extract_tar(archive, dest)
    elif name.endswith(".zip"):
        _safe_extract_zip(archive, dest)
    else:
        # Raw executable asset
        out = dest / archive.name
        shutil.copy2(archive, out)
        if os.name != "nt":
            os.chmod(out, 0o755)


def _find_named_exe(folder: Path, names: tuple[str, ...]) -> Path | None:
    if not folder.is_dir():
        return None
    for nm in names:
        for p in folder.rglob(nm):
            if p.is_file():
                if os.name != "nt":
                    os.chmod(p, 0o755)
                return p
    return None


def _find_engine_exe(folder: Path) -> Path | None:
    names = ("almond-engine.exe", "almond-engine") if os.name == "nt" else ("almond-engine",)
    return _find_named_exe(folder, names)


def _find_qwen4_engine_exe(folder: Path) -> Path | None:
    names = ("almond-engine-qwen4.exe", "almond-engine-qwen4") if os.name == "nt" else ("almond-engine-qwen4",)
    return _find_named_exe(folder, names)


def _find_vision_exes(ver_dir: Path) -> tuple[Path | None, Path | None]:
    vis_dir = ver_dir / "vision"
    std_names = ("almond-vision.exe", "almond-vision") if os.name == "nt" else ("almond-vision",)
    hy4_names = ("almond-vision-hy4.exe", "almond-vision-hy4") if os.name == "nt" else ("almond-vision-hy4",)
    return _find_named_exe(vis_dir, std_names), _find_named_exe(vis_dir, hy4_names)


def _find_extra_paths(base_dir: Path, kind: str) -> dict[str, Path]:
    """Locate optional Whisper, Piper, or MAI-UI artifacts inside an unpacked module directory."""
    out: dict[str, Path] = {}
    if not base_dir.is_dir():
        return out
    if kind == "whisper":
        w_names = ("whisper-cli.exe", "whisper-cli") if os.name == "nt" else ("whisper-cli",)
        w_cli = _find_named_exe(base_dir / "bin", w_names)
        if w_cli is not None:
            out["whisper_cli"] = w_cli
        w_models = list((base_dir / "models" / "whisper").glob("ggml-*.bin")) if (base_dir / "models" / "whisper").is_dir() else []
        if w_models:
            out["whisper_model"] = sorted(w_models)[0]
    elif kind == "piper":
        p_site = base_dir / "site-packages"
        if p_site.is_dir():
            out["piper_site"] = p_site
        p_models = list((base_dir / "models" / "piper").glob("*.onnx")) if (base_dir / "models" / "piper").is_dir() else []
        if p_models:
            out["tts_voice"] = sorted(p_models)[0]
    elif kind == "gui-agent":
        l_names = ("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server",)
        l_srv = _find_named_exe(base_dir / "bin", l_names)
        if l_srv is not None:
            out["llama_server"] = l_srv
    return out


EXTRA_MODULE_KINDS = ("whisper", "piper", "gui-agent")
EXTRA_ENV_KEYS = (
    "ALMOND_WHISPER_CLI",
    "ALMOND_WHISPER_MODEL",
    "ALMOND_PIPER_SITE",
    "ALMOND_TTS_VOICE",
    "ALMOND_LLAMA_SERVER",
)


def _seed_missing_configs(src_dir: Path, dst_local: Path) -> int:
    """Copy bundled config templates into <data_dir>/local/ without overwriting existing files."""
    if not src_dir.is_dir():
        return 0
    copied = 0
    dst_root = dst_local.resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    for src in src_dir.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(src_dir)
        target = (dst_root / rel).resolve()
        try:
            target.relative_to(dst_root)
        except ValueError:
            continue
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        copied += 1
    return copied


class RuntimeManager:
    """Manages precompiled almond-engine runtimes under <data_dir>/runtime/ with SHA-256 verification."""

    def __init__(self, get_root, downloads: DownloadManager, manifest_url: str | None = None):
        self._get_root = get_root
        self.downloads = downloads
        self._manifest_url = manifest_url
        self._catalog_cache: tuple[float, list[dict[str, Any]], str] | None = None

    def _runtime_dir(self) -> Path:
        return Path(self._get_root()) / "runtime"

    def _active_file(self) -> Path:
        return self._runtime_dir() / "active.json"

    def _load_active(self) -> dict[str, Any]:
        try:
            data = json.loads(self._active_file().read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_active(self, data: dict[str, Any]) -> None:
        p = self._active_file()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, p)

    def _apply_env_exe(self, exe_path: Path | None, ver_dir: Path | None = None) -> None:
        if exe_path is not None and exe_path.is_file():
            os.environ["ALMOND_ENGINE_BIN"] = str(exe_path)
        else:
            os.environ.pop("ALMOND_ENGINE_BIN", None)
        if ver_dir is not None and ver_dir.is_dir():
            q4_exe = _find_qwen4_engine_exe(ver_dir)
            if q4_exe is not None:
                os.environ["ALMOND_QWEN4_ENGINE_BIN"] = str(q4_exe)
            else:
                os.environ.pop("ALMOND_QWEN4_ENGINE_BIN", None)
            vis_exe, vis_hy4_exe = _find_vision_exes(ver_dir)
            if vis_exe is not None:
                os.environ["ALMOND_VISION_BIN"] = str(vis_exe)
            else:
                os.environ.pop("ALMOND_VISION_BIN", None)
            if vis_hy4_exe is not None:
                os.environ["ALMOND_VISION_HY4_BIN"] = str(vis_hy4_exe)
            else:
                os.environ.pop("ALMOND_VISION_HY4_BIN", None)
        else:
            os.environ.pop("ALMOND_QWEN4_ENGINE_BIN", None)
            os.environ.pop("ALMOND_VISION_BIN", None)
            os.environ.pop("ALMOND_VISION_HY4_BIN", None)

    def _apply_extras_env(self) -> None:
        """Apply env vars for any installed standalone extras modules (under <runtime_dir>/extras/)."""
        extras_root = self._runtime_dir() / "extras"
        found: dict[str, Path] = {}
        if extras_root.is_dir():
            for kind in EXTRA_MODULE_KINDS:
                kdir = extras_root / kind
                if not kdir.is_dir():
                    continue
                versions = sorted((p for p in kdir.iterdir() if p.is_dir() and not p.name.startswith(".")), reverse=True)
                for vdir in versions:
                    sub = _find_extra_paths(vdir, kind)
                    for k, v in sub.items():
                        found.setdefault(k, v)
                    if sub:
                        break
        # Also pick up extras bundled inside the currently active engine runtime if not overridden
        active = self._load_active()
        cur = active.get("current") or ""
        if cur and cur != "local-repo":
            rid, _, ver = cur.partition("@")
            if rid and ver:
                for kind in EXTRA_MODULE_KINDS:
                    for k, v in _find_extra_paths(self._runtime_dir() / rid / ver / kind, kind).items():
                        found.setdefault(k, v)
        mapping = {
            "whisper_cli": "ALMOND_WHISPER_CLI",
            "whisper_model": "ALMOND_WHISPER_MODEL",
            "piper_site": "ALMOND_PIPER_SITE",
            "tts_voice": "ALMOND_TTS_VOICE",
            "llama_server": "ALMOND_LLAMA_SERVER",
        }
        for fk, ek in mapping.items():
            if fk in found:
                os.environ[ek] = str(found[fk])
            else:
                os.environ.pop(ek, None)

    def apply_active_env(self) -> None:
        active = self._load_active()
        cur = active.get("current") or ""
        if cur == "local-repo" or not cur:
            self._apply_env_exe(None, None)
        else:
            exe = active.get("exe")
            if exe and Path(exe).is_file():
                rid, _, ver = cur.partition("@")
                ver_dir = (self._runtime_dir() / rid / ver) if (rid and ver) else None
                self._apply_env_exe(Path(exe), ver_dir)
            else:
                self._apply_env_exe(None, None)
        self._apply_extras_env()

    def installed(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        root = Path(self._get_root())
        local_exe = root / "build-hip-fused" / ("almond-engine.exe" if os.name == "nt" else "almond-engine")
        active = self._load_active()
        cur = active.get("current") or ("local-repo" if local_exe.is_file() else "")
        if local_exe.is_file():
            out.append({
                "id": "local-repo",
                "version": "local",
                "key": "local-repo",
                "label": "Local Repo Build (build-hip-fused)",
                "exe": str(local_exe),
                "size": local_exe.stat().st_size,
                "active": cur == "local-repo",
                "removable": False,
            })
        rt_dir = self._runtime_dir()
        if rt_dir.is_dir():
            for id_dir in sorted(rt_dir.iterdir()):
                if not id_dir.is_dir() or id_dir.name.startswith(".") or id_dir.name == "extras":
                    continue
                for ver_dir in sorted(id_dir.iterdir(), reverse=True):
                    if not ver_dir.is_dir() or ver_dir.name.startswith("."):
                        continue
                    exe = _find_engine_exe(ver_dir)
                    if exe is None:
                        continue
                    meta_f = ver_dir / "runtime.json"
                    label = f"{id_dir.name} {ver_dir.name}"
                    if meta_f.is_file():
                        try:
                            label = json.loads(meta_f.read_text(encoding="utf-8")).get("label") or label
                        except (OSError, ValueError):
                            pass
                    key = f"{id_dir.name}@{ver_dir.name}"
                    vis_exe, vis_hy4_exe = _find_vision_exes(ver_dir)
                    out.append({
                        "id": id_dir.name,
                        "version": ver_dir.name,
                        "key": key,
                        "label": label,
                        "exe": str(exe),
                        "size": sum(p.stat().st_size for p in ver_dir.rglob("*") if p.is_file()),
                        "has_vision": vis_exe is not None,
                        "has_vision_hy4": vis_hy4_exe is not None,
                        "has_configs": (ver_dir / "configs").is_dir(),
                        "extras": [k for k in EXTRA_MODULE_KINDS if (ver_dir / k).is_dir()],
                        "active": cur == key,
                        "removable": True,
                    })
        return out

    def installed_extras(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        extras_root = self._runtime_dir() / "extras"
        if not extras_root.is_dir():
            return out
        for kind in EXTRA_MODULE_KINDS:
            kdir = extras_root / kind
            if not kdir.is_dir():
                continue
            for ver_dir in sorted(kdir.iterdir(), reverse=True):
                if not ver_dir.is_dir() or ver_dir.name.startswith("."):
                    continue
                out.append({
                    "kind": kind,
                    "version": ver_dir.name,
                    "key": f"extras:{kind}@{ver_dir.name}",
                    "size": sum(p.stat().st_size for p in ver_dir.rglob("*") if p.is_file()),
                    "removable": True,
                })
        return out

    def status(self) -> dict[str, Any]:
        os_name = _detect_os()
        arch = _detect_arch()
        rt_dir = self._runtime_dir()
        free_base = rt_dir if rt_dir.exists() else Path(self._get_root())
        free_bytes = shutil.disk_usage(free_base).free if free_base.exists() else 0
        active = self._load_active()
        libs = _check_shared_libs(ROCM_LINUX_LIBS) if os_name == "linux" else []
        return {
            "os": os_name,
            "arch": arch,
            "amd_gpus": _detect_amd_gpus() if os_name == "linux" else [],
            "system_libs": libs,
            "runtime_dir": str(rt_dir),
            "free_bytes": int(free_bytes),
            "active": active.get("current") or "",
            "previous": active.get("previous") or "",
            "installed": self.installed(),
            "installed_extras": self.installed_extras(),
            "jobs": [j for j in self.downloads.list_jobs() if j["kind"] == "runtime"],
        }

    def fetch_catalog(self, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        if not force and self._catalog_cache and (now - self._catalog_cache[0]) < 600:
            return {"ok": True, "releases": self._catalog_cache[1], "source": self._catalog_cache[2]}

        os_name = _detect_os()
        arch = _detect_arch()
        installed_keys = {it["key"] for it in self.installed()}

        releases: list[dict[str, Any]] = []
        source = ""
        try:
            if self._manifest_url:
                req = urllib.request.Request(self._manifest_url, headers={"User-Agent": "almond-desktop"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    data = json.load(r)
                releases = list(data.get("releases") or [])
                source = self._manifest_url
            else:
                api_url = f"https://api.github.com/repos/{DEFAULT_MANIFEST_REPO}/releases?per_page=10"
                req = urllib.request.Request(api_url, headers={
                    "User-Agent": "almond-desktop",
                    "Accept": "application/vnd.github+json",
                })
                with urllib.request.urlopen(req, timeout=15) as r:
                    gh_releases = json.load(r)
                for rel in gh_releases:
                    manifest_asset = next(
                        (a for a in (rel.get("assets") or []) if a.get("name") == DEFAULT_MANIFEST_ASSET),
                        None,
                    )
                    if not manifest_asset:
                        continue
                    mreq = urllib.request.Request(
                        manifest_asset["browser_download_url"],
                        headers={"User-Agent": "almond-desktop"},
                    )
                    with urllib.request.urlopen(mreq, timeout=15) as mr:
                        mdata = json.load(mr)
                    releases.extend(mdata.get("releases") or [])
                source = f"github:{DEFAULT_MANIFEST_REPO}"
        except Exception as e:
            return {"ok": False, "releases": [], "error": str(e), "source": source or "offline"}

        norm = []
        for entry in releases:
            if not isinstance(entry, dict) or not entry.get("id") or not entry.get("engine_version"):
                continue
            key = f"{entry['id']}@{entry['engine_version']}"
            compat = (entry.get("os") in (None, os_name)) and (entry.get("arch") in (None, arch))
            norm.append({
                **entry,
                "key": key,
                "compatible": compat,
                "installed": key in installed_keys,
            })
        self._catalog_cache = (now, norm, source)
        return {"ok": True, "releases": norm, "source": source}

    def start_install(self, *, release_id: str, version: str, include_vision: bool = False,
                      extras: list[str] | None = None) -> dict[str, Any]:
        cat = self.fetch_catalog()
        if not cat.get("ok"):
            raise ValueError(f"Could not fetch runtime catalog: {cat.get('error', 'offline')}")
        entry = next(
            (r for r in cat["releases"] if r.get("id") == release_id and r.get("engine_version") == version),
            None,
        )
        if entry is None:
            raise ValueError(f"Runtime {release_id}@{version} not found in catalog.")
        want_extras = set(extras or [])
        all_assets = list(entry.get("assets") or [])
        is_extras_only = (entry.get("kind") == "extras") or not any(
            (a.get("kind") or "engine") == "engine" for a in all_assets
        )
        assets = []
        for a in all_assets:
            akind = str(a.get("kind") or "engine")
            if not a.get("optional"):
                assets.append(a)
            elif akind == "vision" and include_vision:
                assets.append(a)
            elif akind in EXTRA_MODULE_KINDS and akind in want_extras:
                assets.append(a)
        if not assets:
            raise ValueError("Selected runtime has no downloadable assets (pick at least one optional module).")
        for a in assets:
            if not a.get("sha256"):
                raise ValueError(f"Runtime asset {a.get('name')} is missing required SHA-256 checksum.")

        rt_dir = self._runtime_dir()
        staging = rt_dir / f".staging-{release_id}-{version}"
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)
        dl_files = [
            DownloadFile(
                url=a["url"],
                dest=staging / a["name"],
                size=int(a.get("size") or 0),
                sha256=str(a["sha256"]).strip().lower(),
                label=a["name"],
            )
            for a in assets
        ]

        kind_by_name = {a["name"]: str(a.get("kind") or "engine") for a in assets}

        def _on_done(job):
            if is_extras_only:
                # Install each selected extra module into <runtime_dir>/extras/<kind>/<version>/
                for f in job.files:
                    akind = kind_by_name.get(f.dest.name, "")
                    if akind not in EXTRA_MODULE_KINDS:
                        continue
                    unpacked = staging / f"unpacked-{akind}"
                    extract_archive(f.dest, unpacked)
                    target_dir = rt_dir / "extras" / akind / version
                    target_dir.parent.mkdir(parents=True, exist_ok=True)
                    if target_dir.exists():
                        shutil.rmtree(target_dir)
                    os.replace(unpacked, target_dir)
                    _seed_missing_configs(target_dir / "configs", Path(self._get_root()) / "local")
                    _seed_missing_configs(target_dir / "models", Path(self._get_root()) / "models")
                shutil.rmtree(staging, ignore_errors=True)
                self._apply_extras_env()
                return

            extract_dir = staging / "unpacked"
            extract_dir.mkdir(parents=True, exist_ok=True)
            for f in job.files:
                akind = kind_by_name.get(f.dest.name, "engine")
                if akind == "vision":
                    extract_archive(f.dest, extract_dir / "vision")
                elif akind == "configs":
                    extract_archive(f.dest, extract_dir / "configs")
                elif akind in EXTRA_MODULE_KINDS:
                    extract_archive(f.dest, extract_dir / akind)
                else:
                    extract_archive(f.dest, extract_dir)
            exe = _find_engine_exe(extract_dir)
            if exe is None:
                raise RuntimeError("Downloaded archive does not contain an almond-engine binary.")
            final_dir = rt_dir / release_id / version
            final_dir.parent.mkdir(parents=True, exist_ok=True)
            if final_dir.exists():
                shutil.rmtree(final_dir)
            os.replace(extract_dir, final_dir)
            _seed_missing_configs(final_dir / "configs", Path(self._get_root()) / "local")
            for k in EXTRA_MODULE_KINDS:
                if (final_dir / k / "configs").is_dir():
                    _seed_missing_configs(final_dir / k / "configs", Path(self._get_root()) / "local")
                if (final_dir / k / "models").is_dir():
                    _seed_missing_configs(final_dir / k / "models", Path(self._get_root()) / "models")
            (final_dir / "runtime.json").write_text(
                json.dumps({
                    "id": release_id,
                    "version": version,
                    "label": entry.get("label") or f"{release_id} {version}",
                    "installed_at": time.time(),
                }, indent=2),
                encoding="utf-8",
            )
            shutil.rmtree(staging, ignore_errors=True)
            self.activate(release_id, version)

        def _on_err(_job, _msg):
            shutil.rmtree(staging, ignore_errors=True)

        job = self.downloads.start(
            kind="runtime",
            title=entry.get("label") or f"{release_id} {version}",
            dest_dir=staging,
            files=dl_files,
            prefer_aria2=False,  # Always use stdlib HTTP + mandatory SHA-256 verification
            meta={"id": release_id, "version": version, "key": f"{release_id}@{version}"},
            on_complete=_on_done,
            on_error=_on_err,
        )
        return job.to_dict()

    def activate(self, release_id: str, version: str = "") -> dict[str, Any]:
        active = self._load_active()
        prev = active.get("current") or ""
        if release_id == "local-repo":
            root = Path(self._get_root())
            local_exe = root / "build-hip-fused" / ("almond-engine.exe" if os.name == "nt" else "almond-engine")
            if not local_exe.is_file():
                raise ValueError("Local repo build (build-hip-fused/almond-engine) not found.")
            new_cur = "local-repo"
            new_exe = local_exe
        else:
            ver_dir = self._runtime_dir() / release_id / version
            exe = _find_engine_exe(ver_dir) if ver_dir.is_dir() else None
            if exe is None:
                raise ValueError(f"Runtime {release_id}@{version} is not installed.")
            new_cur = f"{release_id}@{version}"
            new_exe = exe
            _seed_missing_configs(ver_dir / "configs", Path(self._get_root()) / "local")
        payload = {
            "current": new_cur,
            "previous": prev if prev and prev != new_cur else active.get("previous", ""),
            "exe": str(new_exe),
        }
        self._save_active(payload)
        if new_cur == "local-repo":
            self._apply_env_exe(None, None)
        else:
            self._apply_env_exe(new_exe, self._runtime_dir() / release_id / version)
        self._apply_extras_env()
        return self.status()

    def rollback(self) -> dict[str, Any]:
        active = self._load_active()
        prev = active.get("previous") or ""
        if not prev:
            raise ValueError("No previous runtime version available for rollback.")
        if prev == "local-repo":
            return self.activate("local-repo")
        rid, _, ver = prev.partition("@")
        return self.activate(rid, ver)

    def remove(self, release_id: str, version: str) -> dict[str, Any]:
        if release_id == "local-repo":
            raise ValueError("Refusing to remove the repository build-hip-fused/ runtime.")
        if release_id.startswith("extras:"):
            kind = release_id.split(":", 1)[1]
            if kind not in EXTRA_MODULE_KINDS or not version or ".." in version or "/" in version:
                raise ValueError("Invalid extra module identifier.")
            rt_dir = self._runtime_dir().resolve()
            target = (rt_dir / "extras" / kind / version).resolve()
            try:
                target.relative_to(rt_dir)
            except ValueError:
                raise ValueError("Refusing to remove outside runtime directory.")
            if not target.is_dir():
                raise ValueError(f"Extra module {kind}@{version} is not installed.")
            shutil.rmtree(target)
            self._apply_extras_env()
            return self.status()
        if not release_id or not version or ".." in (release_id, version) or "/" in release_id or "/" in version:
            raise ValueError("Invalid runtime identifier.")
        rt_dir = self._runtime_dir().resolve()
        target = (rt_dir / release_id / version).resolve()
        try:
            target.relative_to(rt_dir)
        except ValueError:
            raise ValueError("Refusing to remove outside runtime directory.")
        if not target.is_dir():
            raise ValueError(f"Runtime {release_id}@{version} is not installed.")
        shutil.rmtree(target)
        parent = target.parent
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
        active = self._load_active()
        key = f"{release_id}@{version}"
        if active.get("current") == key:
            active["current"] = ""
            active["exe"] = ""
            self._save_active(active)
            self._apply_env_exe(None, None)
        elif active.get("previous") == key:
            active["previous"] = ""
            self._save_active(active)
        self._apply_extras_env()
        return self.status()
