"""tools/gui/models_mgr.py - In-app Hugging Face GGUF model manager reusing tools/fetch/hf_fetch.py."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any

from downloads import DownloadFile, DownloadManager


def _import_hf_fetch(repo_root: Path):
    fetch_dir = str(repo_root / "tools" / "fetch")
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        fetch_dir = str(Path(sys._MEIPASS) / "tools" / "fetch")
    if fetch_dir not in sys.path:
        sys.path.insert(0, fetch_dir)
    import hf_fetch  # noqa: E402
    return hf_fetch


def _dir_size(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _router_referenced_paths(root: Path) -> set[str]:
    refs: set[str] = set()
    rfile = root / "local" / "router.json"
    if not rfile.is_file():
        return refs
    try:
        rdata = json.loads(rfile.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return refs
    for entry in rdata.get("models") or []:
        cfg_rel = entry.get("config")
        if not cfg_rel:
            continue
        cfg_p = Path(cfg_rel)
        if not cfg_p.is_absolute():
            cfg_p = root / cfg_p
        try:
            cfg_txt = cfg_p.read_text(encoding="utf-8")
        except OSError:
            continue
        for token in cfg_txt.split('"'):
            if token.startswith("models/"):
                refs.add(token)
    return refs


class ModelManager:
    """Inspect Hugging Face GGUF repos, download via DownloadManager, manage local models/ folder."""

    def __init__(self, get_root, get_models_dir, get_hf_token, downloads: DownloadManager):
        self._get_root = get_root
        self._get_models_dir = get_models_dir
        self._get_hf_token = get_hf_token
        self.downloads = downloads

    def _hf(self):
        return _import_hf_fetch(self._get_root())

    def _models_dir(self) -> Path:
        d = Path(self._get_models_dir())
        return d.resolve()

    def _headers(self) -> dict[str, str]:
        tok = (self._get_hf_token() or os.environ.get("HF_TOKEN") or "").strip()
        h = {"User-Agent": "almond-desktop-model-mgr"}
        if tok:
            h["Authorization"] = f"Bearer {tok}"
        return h

    def _repo_dest(self, repo: str, subdir: str | None = None) -> Path:
        base = self._models_dir()
        raw_name = (subdir or repo.split("/")[-1]).strip().replace("\\", "/")
        if not raw_name or ".." in Path(raw_name).parts or Path(raw_name).is_absolute():
            raise ValueError(f"Invalid destination folder name: {raw_name!r}")
        dest = (base / raw_name).resolve()
        try:
            dest.relative_to(base)
        except ValueError:
            raise ValueError("Destination must stay inside the Models Folder.")
        return dest

    def local_status(self) -> dict[str, Any]:
        models_dir = self._models_dir()
        root = Path(self._get_root())
        refs = _router_referenced_paths(root)
        items: list[dict[str, Any]] = []
        if models_dir.is_dir():
            for child in sorted(models_dir.iterdir(), key=lambda p: p.name.lower()):
                if child.name.startswith(".") or not child.is_dir():
                    continue
                ggufs = sorted(p for p in child.rglob("*.gguf") if p.is_file())
                st_files = sorted(p for p in child.rglob("*.safetensors") if p.is_file())
                parts = list(child.rglob("*.part"))
                size = _dir_size(child)
                has_mmproj = any("mmproj" in p.name.lower() for p in ggufs)
                has_mtp = any("mtp" in p.name.lower() or "mtp" in str(p.relative_to(child)).lower() for p in ggufs)
                rel_prefix = f"models/{child.name}"
                in_router = any(r == rel_prefix or r.startswith(rel_prefix + "/") for r in refs)
                # Pick first primary GGUF for optional Prepare-for-Almond action
                primary = next((p for p in ggufs if "mmproj" not in p.name.lower() and "imatrix" not in p.name.lower()
                                and not p.name.lower().startswith("mtp")), None)
                items.append({
                    "name": child.name,
                    "path": str(child),
                    "size": size,
                    "gguf_count": len(ggufs),
                    "safetensors_count": len(st_files),
                    "has_partial": bool(parts),
                    "has_mmproj": has_mmproj,
                    "has_mtp": has_mtp,
                    "in_router": in_router,
                    "primary_gguf": str(primary) if primary else "",
                    "preparable": bool(primary and self._prepare_script().is_file()),
                })
        free_bytes = shutil.disk_usage(models_dir).free if models_dir.exists() else (
            shutil.disk_usage(models_dir.parent).free if models_dir.parent.exists() else 0
        )
        return {
            "models_dir": str(models_dir),
            "exists": models_dir.is_dir(),
            "free_bytes": int(free_bytes),
            "aria2_available": self.downloads.has_aria2(),
            "has_hf_token": bool(self._get_hf_token()),
            "items": items,
            "jobs": [j for j in self.downloads.list_jobs() if j["kind"] == "model"],
        }

    def inspect_repo(self, raw_repo: str, rev: str = "main", subdir: str | None = None) -> dict[str, Any]:
        hf = self._hf()
        repo_s = str(raw_repo or "").strip()
        if not repo_s:
            raise ValueError("Repository URL or owner/repo is required.")
        try:
            repo, parsed_rev = hf.parse_repo(repo_s)
        except SystemExit as e:
            raise ValueError(str(e))
        if "/" not in repo or any(ch.isspace() for ch in repo):
            raise ValueError("Expected Hugging Face repository like owner/repo or https://huggingface.co/owner/repo.")
        use_rev = rev if (rev and rev != "main") else parsed_rev

        # Set HF_TOKEN temporarily only for the hf_fetch call if saved token exists
        old_tok = os.environ.get("HF_TOKEN")
        tok = (self._get_hf_token() or "").strip()
        try:
            if tok and not old_tok:
                os.environ["HF_TOKEN"] = tok
            files = hf.list_files(repo, use_rev)
        finally:
            if tok and not old_tok:
                os.environ.pop("HF_TOKEN", None)

        quants, extra = hf.group(files)
        dest = self._repo_dest(repo, subdir)

        def _is_present(f: dict[str, Any]) -> bool:
            p = dest / hf.local_path(f["path"])
            sz = hf.size_of(f)
            return p.is_file() and (not sz or p.stat().st_size == sz)

        quant_rows = []
        for q, fs in quants.items():
            total_sz = sum(hf.size_of(f) for f in fs)
            present = all(_is_present(f) for f in fs)
            quant_rows.append({
                "quant": q,
                "files": len(fs),
                "size": int(total_sz),
                "installed": present,
                "paths": [f["path"] for f in fs],
            })
        extra_rows = [
            {
                "path": f["path"],
                "size": int(hf.size_of(f)),
                "installed": _is_present(f),
            }
            for f in extra
        ]
        return {
            "repo": repo,
            "rev": use_rev,
            "dest_dir": str(dest),
            "dest_name": dest.name,
            "quants": quant_rows,
            "extra": extra_rows,
        }

    def start_download(self, *, raw_repo: str, rev: str = "main", quants: list[str] | None = None,
                       extras: list[str] | None = None, subdir: str | None = None, conns: int = 4) -> dict[str, Any]:
        hf = self._hf()
        repo, parsed_rev = hf.parse_repo(str(raw_repo or "").strip())
        use_rev = rev if (rev and rev != "main") else parsed_rev
        old_tok = os.environ.get("HF_TOKEN")
        tok = (self._get_hf_token() or "").strip()
        try:
            if tok and not old_tok:
                os.environ["HF_TOKEN"] = tok
            files = hf.list_files(repo, use_rev)
        finally:
            if tok and not old_tok:
                os.environ.pop("HF_TOKEN", None)

        q_map, extra_list = hf.group(files)
        selected_q = set(quants or [])
        selected_x = set(extras or [])
        picked = []
        for q in selected_q:
            picked.extend(q_map.get(q) or [])
        for f in extra_list:
            if f["path"] in selected_x:
                picked.append(f)
        if not picked:
            raise ValueError("Select at least one quantization or extra file to download.")

        dest = self._repo_dest(repo, subdir)
        dl_files: list[DownloadFile] = []
        for f in picked:
            p = f["path"]
            url = f"{hf.HF}/{repo}/resolve/{urllib.parse.quote(use_rev, safe='')}/{urllib.parse.quote(p)}"
            out_path = dest / hf.local_path(p)
            dl_files.append(DownloadFile(
                url=url,
                dest=out_path,
                size=int(hf.size_of(f)),
                label=p,
            ))

        label = f"{repo} ({', '.join(sorted(selected_q)) or f'{len(dl_files)} file(s)'})"
        job = self.downloads.start(
            kind="model",
            title=label,
            dest_dir=dest,
            files=dl_files,
            headers=self._headers(),
            prefer_aria2=True,
            conns=conns,
            meta={"repo": repo, "rev": use_rev, "dest_name": dest.name},
        )
        return job.to_dict()

    def delete_model(self, name: str) -> dict[str, Any]:
        base = self._models_dir()
        clean = str(name or "").strip()
        if not clean or "/" in clean or "\\" in clean or clean in (".", ".."):
            raise ValueError(f"Invalid model folder name: {name!r}")
        target = (base / clean).resolve()
        try:
            target.relative_to(base)
        except ValueError:
            raise ValueError("Refusing to delete outside Models Folder.")
        if target == base or not target.is_dir():
            raise ValueError(f"Model folder not found: {clean}")
        shutil.rmtree(target)
        return {"ok": True, "deleted": clean}

    def _prepare_script(self) -> Path:
        root = Path(self._get_root())
        return root / "tools" / "quant" / "almond_target.py"

    def prepare_model(self, gguf_path: str) -> dict[str, Any]:
        """Run almond_target.py checks and prepare pack + local config + router.json entry when supported."""
        script = self._prepare_script()
        if not script.is_file():
            raise ValueError("Prepare for Almond requires the repository checkout (tools/quant/almond_target.py).")
        base = self._models_dir()
        p = Path(os.path.expanduser(str(gguf_path or "").strip())).resolve()
        try:
            p.relative_to(base)
        except ValueError:
            raise ValueError("GGUF file must be inside the Models Folder.")
        if not p.is_file():
            raise ValueError(f"GGUF file not found: {p}")

        root = Path(self._get_root())
        py_exe = next(
            (str(c) for c in (root / ".venv" / "bin" / "python", root / ".venv" / "Scripts" / "python.exe") if c.is_file()),
            shutil.which("python3") or sys.executable,
        )
        r = subprocess.run([py_exe, str(script), str(p)], cwd=str(root), capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout or f"exit {r.returncode}").strip()[:500])
        return {"ok": True, "output": (r.stdout or "").strip()[-2000:]}
