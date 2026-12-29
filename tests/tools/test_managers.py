"""tests/tools/test_managers.py - Unit tests for DownloadManager, ModelManager, and RuntimeManager."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
GUI_DIR = ROOT / "tools" / "gui"
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from downloads import DownloadFile, DownloadManager  # noqa: E402
from models_mgr import ModelManager  # noqa: E402
from runtime_mgr import RuntimeManager, _safe_extract_tar  # noqa: E402


def _make_range_server(payloads: dict[str, bytes]):
    class RangeHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            data = payloads.get(self.path)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start_s, _, end_s = rng[6:].partition("-")
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else len(data) - 1
                chunk = data[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, _fmt, *_args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _wait_job(dm: DownloadManager, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        j = dm.get_job(job_id)
        if j and j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.03)
    raise AssertionError(f"job {job_id} did not finish in {timeout}s")


def _build_runtime_tar(out_path: Path, exe_name: str = "almond-engine", content: bytes = b"#!/bin/sh\necho ok\n") -> str:
    with tarfile.open(out_path, "w:gz") as tf:
        info = tarfile.TarInfo(name=f"pkg/{exe_name}")
        info.size = len(content)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(content))
    return hashlib.sha256(out_path.read_bytes()).hexdigest()


class TestDownloadManager(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="almond-dl-test-"))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_range_resume_and_sha256_pass(self):
        blob = b"0123456789abcdef" * 4096
        digest = hashlib.sha256(blob).hexdigest()
        srv, base = _make_range_server({"/file.bin": blob})
        try:
            dest = self.tmp / "file.bin"
            part = self.tmp / "file.bin.part"
            part.write_bytes(blob[:10000])  # Simulate partial previous download

            updates = []
            dm = DownloadManager(on_update=updates.append)
            job = dm.start(
                kind="runtime",
                title="test-resume",
                dest_dir=self.tmp,
                files=[DownloadFile(url=f"{base}/file.bin", dest=dest, size=len(blob), sha256=digest)],
                prefer_aria2=False,
            )
            fin = _wait_job(dm, job.id)
            self.assertEqual(fin["status"], "done", fin)
            self.assertEqual(dest.read_bytes(), blob)
            self.assertFalse(part.exists())
            self.assertTrue(updates)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_sha256_mismatch_fails_and_deletes_part(self):
        blob = b"hello world" * 100
        srv, base = _make_range_server({"/bad.bin": blob})
        try:
            dest = self.tmp / "bad.bin"
            dm = DownloadManager()
            job = dm.start(
                kind="runtime",
                title="test-bad-sha",
                dest_dir=self.tmp,
                files=[DownloadFile(url=f"{base}/bad.bin", dest=dest, size=len(blob), sha256="0" * 64)],
                prefer_aria2=False,
            )
            fin = _wait_job(dm, job.id)
            self.assertEqual(fin["status"], "error")
            self.assertIn("SHA-256", fin["error"])
            self.assertFalse(dest.exists())
            self.assertFalse((self.tmp / "bad.bin.part").exists())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_size_mismatch_fails(self):
        blob = b"short"
        srv, base = _make_range_server({"/short.bin": blob})
        try:
            dm = DownloadManager()
            job = dm.start(
                kind="model",
                title="test-short",
                dest_dir=self.tmp,
                files=[DownloadFile(url=f"{base}/short.bin", dest=self.tmp / "short.bin", size=100)],
                prefer_aria2=False,
            )
            fin = _wait_job(dm, job.id)
            self.assertEqual(fin["status"], "error")
            self.assertIn("Size mismatch", fin["error"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_disk_space_check_rejects(self):
        dm = DownloadManager()
        huge = 10**18
        with self.assertRaisesRegex(ValueError, "Not enough disk space"):
            dm.start(
                kind="model",
                title="huge",
                dest_dir=self.tmp,
                files=[DownloadFile(url="http://127.0.0.1:1/x", dest=self.tmp / "x.gguf", size=huge)],
                prefer_aria2=False,
            )


class TestModelManager(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="almond-mm-test-"))
        self.models_dir = self.tmp / "models"
        self.models_dir.mkdir(parents=True)
        self.dm = DownloadManager()
        self.mm = ModelManager(
            get_root=lambda: self.tmp,
            get_models_dir=lambda: self.models_dir,
            get_hf_token=lambda: "hf_secret_tok",
            downloads=self.dm,
        )

    def tearDown(self):
        import shutil
        self.dm.shutdown()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_local_status_and_safe_delete(self):
        m = self.models_dir / "my-model"
        m.mkdir()
        (m / "my-model-Q4_K_M.gguf").write_bytes(b"gguf")
        (m / "mmproj-BF16.gguf").write_bytes(b"vis")
        (m / "mtp-Q8_0.gguf").write_bytes(b"mtp")
        (self.tmp / "local").mkdir()
        (self.tmp / "local" / "m.json").write_text('{"model": "models/my-model/my-model-Q4_K_M.gguf"}', encoding="utf-8")
        (self.tmp / "local" / "router.json").write_text(json.dumps({"models": [{"config": "local/m.json"}]}), encoding="utf-8")

        st = self.mm.local_status()
        self.assertEqual(len(st["items"]), 1)
        it = st["items"][0]
        self.assertEqual(it["name"], "my-model")
        self.assertEqual(it["gguf_count"], 3)
        self.assertTrue(it["has_mmproj"])
        self.assertTrue(it["has_mtp"])
        self.assertTrue(it["in_router"])
        self.assertTrue(st["has_hf_token"])
        self.assertNotIn("hf_secret_tok", json.dumps(st))

        # Traversal rejected
        for bad in ("../outside", "a/b", "..", ""):
            with self.assertRaises(ValueError):
                self.mm.delete_model(bad)

        res = self.mm.delete_model("my-model")
        self.assertTrue(res["ok"])
        self.assertFalse(m.exists())

    def test_inspect_repo_and_subdir_traversal(self):
        fake_hf = mock.MagicMock()
        fake_hf.HF = "https://huggingface.co"
        fake_hf.parse_repo.return_value = ("org/demo", "main")
        fake_hf.list_files.return_value = [
            {"path": "demo-Q4_K_M.gguf", "size": 1000},
            {"path": "mmproj-BF16.gguf", "size": 200},
        ]
        fake_hf.group.return_value = (
            {"Q4_K_M": [{"path": "demo-Q4_K_M.gguf", "size": 1000}]},
            [{"path": "mmproj-BF16.gguf", "size": 200}],
        )
        fake_hf.local_path.side_effect = lambda p: p
        fake_hf.size_of.side_effect = lambda f: f["size"]

        with mock.patch.object(self.mm, "_hf", return_value=fake_hf):
            res = self.mm.inspect_repo("org/demo")
            self.assertEqual(res["repo"], "org/demo")
            self.assertEqual(res["quants"][0]["quant"], "Q4_K_M")
            self.assertEqual(res["extra"][0]["path"], "mmproj-BF16.gguf")
            with self.assertRaises(ValueError):
                self.mm.inspect_repo("org/demo", subdir="../escape")


class TestRuntimeManager(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="almond-rt-test-"))
        self.dm = DownloadManager()
        self._orig_env = os.environ.get("ALMOND_ENGINE_BIN")

    def tearDown(self):
        import shutil
        self.dm.shutdown()
        if self._orig_env is None:
            os.environ.pop("ALMOND_ENGINE_BIN", None)
        else:
            os.environ["ALMOND_ENGINE_BIN"] = self._orig_env
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_safe_extract_rejects_traversal_and_symlinks(self):
        dest = self.tmp / "ext"
        # Path traversal
        t_trav = self.tmp / "trav.tar.gz"
        with tarfile.open(t_trav, "w:gz") as tf:
            info = tarfile.TarInfo(name="../evil.txt")
            info.size = 1
            tf.addfile(info, io.BytesIO(b"x"))
        with self.assertRaisesRegex(ValueError, "Unsafe archive path"):
            _safe_extract_tar(t_trav, dest)

        # Absolute symlink
        t_abs = self.tmp / "abs.tar.gz"
        with tarfile.open(t_abs, "w:gz") as tf:
            info = tarfile.TarInfo(name="link")
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tf.addfile(info)
        with self.assertRaisesRegex(ValueError, "absolute symlink"):
            _safe_extract_tar(t_abs, dest)

        # Escaping relative symlink
        t_esc = self.tmp / "esc.tar.gz"
        with tarfile.open(t_esc, "w:gz") as tf:
            info = tarfile.TarInfo(name="sub/link")
            info.type = tarfile.SYMTYPE
            info.linkname = "../../outside"
            tf.addfile(info)
        with self.assertRaisesRegex(ValueError, "escaping symlink"):
            _safe_extract_tar(t_esc, dest)

    def test_install_activate_rollback_and_remove(self):
        # Create local repo build
        local_dir = self.tmp / "build-hip-fused"
        local_dir.mkdir()
        local_exe = local_dir / "almond-engine"
        local_exe.write_bytes(b"#!/bin/sh\necho local\n")
        os.chmod(local_exe, 0o755)

        tar_p = self.tmp / "rt-1.0.tar.gz"
        sha = _build_runtime_tar(tar_p, content=b"#!/bin/sh\necho v1\n")
        tar_bytes = tar_p.read_bytes()

        class ManifestHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/rt-1.0.tar.gz":
                    data = tar_bytes
                elif self.path == "/manifest.json":
                    port = self.server.server_address[1]
                    data = json.dumps({
                        "releases": [
                            {
                                "id": "rocm10-gfx1100",
                                "engine_version": "1.0.0",
                                "label": "ROCm 10.2 Test 1.0.0",
                                "os": "linux",
                                "arch": "x86_64",
                                "assets": [{
                                    "name": "rt-1.0.tar.gz",
                                    "url": f"http://127.0.0.1:{port}/rt-1.0.tar.gz",
                                    "size": len(tar_bytes),
                                    "sha256": sha,
                                }],
                            },
                            {
                                "id": "no-sha",
                                "engine_version": "0.1.0",
                                "label": "Missing SHA",
                                "os": "linux",
                                "arch": "x86_64",
                                "assets": [{
                                    "name": "rt.tar.gz",
                                    "url": f"http://127.0.0.1:{port}/rt-1.0.tar.gz",
                                    "size": len(tar_bytes),
                                }],
                            },
                        ]
                    }).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, _fmt, *_args):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), ManifestHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            murl = f"http://127.0.0.1:{srv.server_address[1]}/manifest.json"

            rm = RuntimeManager(get_root=lambda: self.tmp, downloads=self.dm, manifest_url=murl)
            rm.activate("local-repo")
            self.assertIsNone(os.environ.get("ALMOND_ENGINE_BIN"))

            # Missing SHA-256 rejected
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                rm.start_install(release_id="no-sha", version="0.1.0")

            # Valid install + auto-activate
            job = rm.start_install(release_id="rocm10-gfx1100", version="1.0.0")
            fin = _wait_job(self.dm, job["id"])
            self.assertEqual(fin["status"], "done", fin)
            st = rm.status()
            self.assertEqual(st["active"], "rocm10-gfx1100@1.0.0")
            self.assertEqual(st["previous"], "local-repo")
            self.assertIn("rocm10-gfx1100", os.environ.get("ALMOND_ENGINE_BIN", ""))

            # Rollback returns to local-repo
            st_rb = rm.rollback()
            self.assertEqual(st_rb["active"], "local-repo")
            self.assertIsNone(os.environ.get("ALMOND_ENGINE_BIN"))

            # Refuse removing local-repo
            with self.assertRaisesRegex(ValueError, "Refusing to remove"):
                rm.remove("local-repo", "local")

            # Remove installed runtime cleanly
            st_rm = rm.remove("rocm10-gfx1100", "1.0.0")
            self.assertEqual([x["key"] for x in st_rm["installed"]], ["local-repo"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_pack_runtime_roundtrip(self):
        from pack_runtime import collect_config_files, package_runtime

        src_repo = self.tmp / "src-repo"
        (src_repo / "local" / "unsloth-1214-ud-iq2xxs-meta").mkdir(parents=True)
        (src_repo / "local" / "router.json").write_text('{"models": [{"model": "glm"}]}', encoding="utf-8")
        (src_repo / "local" / "glm-local.json").write_text('{"exe": "build-hip-fused/almond-engine"}', encoding="utf-8")
        (src_repo / "local" / "rank-1214.bin").write_bytes(b"rank")
        (src_repo / "local" / "unsloth-1214-ud-iq2xxs-meta" / "meta.gguf").write_bytes(b"meta")
        # Secrets & user state must NEVER be bundled
        (src_repo / "local" / "api-key.txt").write_text("SECRET", encoding="utf-8")
        (src_repo / "local" / "gui-server.json").write_text('{"api_key": "SECRET"}', encoding="utf-8")
        (src_repo / "local" / "expert-map-glm.json").write_text("{}", encoding="utf-8")

        rels = [rel for _, rel in collect_config_files(src_repo)]
        self.assertIn("router.json", rels)
        self.assertIn("glm-local.json", rels)
        self.assertIn("rank-1214.bin", rels)
        self.assertIn("unsloth-1214-ud-iq2xxs-meta/meta.gguf", rels)
        self.assertNotIn("api-key.txt", rels)
        self.assertNotIn("gui-server.json", rels)
        self.assertNotIn("expert-map-glm.json", rels)

        fake_eng = self.tmp / "almond-engine"
        fake_eng.write_bytes(b"#!/bin/sh\necho packed\n")
        os.chmod(fake_eng, 0o755)
        fake_vis = self.tmp / "almond-vision"
        fake_vis.write_bytes(b"#!/bin/sh\necho vis\n")
        os.chmod(fake_vis, 0o755)
        fake_vis_hy4 = self.tmp / "almond-vision-hy4"
        fake_vis_hy4.write_bytes(b"#!/bin/sh\necho vis-hy4\n")
        os.chmod(fake_vis_hy4, 0o755)

        out_dir = self.tmp / "dist"
        res = package_runtime(
            engine=fake_eng,
            vision=fake_vis,
            vision_hy4=fake_vis_hy4,
            configs_from=src_repo,
            release_id="rocm10-gfx1100",
            version="0.2.0",
            label="ROCm 10.2 Test 0.2.0",
            out_dir=out_dir,
            base_url="http://127.0.0.1:0/dl",
            os_name="linux",
            arch="x86_64",
            gpu_arch="gfx1100",
        )
        mdata = json.loads(res["manifest"].read_text(encoding="utf-8"))
        self.assertEqual(mdata["schema"], 1)
        assets = mdata["releases"][0]["assets"]
        self.assertEqual([a["kind"] for a in assets], ["engine", "vision", "configs"])
        self.assertFalse(assets[0]["optional"])
        self.assertTrue(assets[1]["optional"])
        self.assertFalse(assets[2]["optional"])

        # Seed a user-modified glm-local.json in destination to confirm non-destructive copy
        dst_root = self.tmp / "dst-root"
        (dst_root / "local").mkdir(parents=True)
        (dst_root / "local" / "glm-local.json").write_text('{"user": true}', encoding="utf-8")

        asset_bytes = {a["name"]: (out_dir / a["name"]).read_bytes() for a in assets}

        class PackSrv(BaseHTTPRequestHandler):
            def do_GET(self):
                port = self.server.server_address[1]
                name = self.path.lstrip("/")
                if name in asset_bytes:
                    data = asset_bytes[name]
                elif name == "runtime-manifest.json":
                    m = json.loads(res["manifest"].read_text(encoding="utf-8"))
                    for a in m["releases"][0]["assets"]:
                        a["url"] = f"http://127.0.0.1:{port}/{a['name']}"
                    data = json.dumps(m).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, _fmt, *_args):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), PackSrv)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        orig_v = os.environ.get("ALMOND_VISION_BIN")
        orig_h = os.environ.get("ALMOND_VISION_HY4_BIN")
        try:
            rm = RuntimeManager(
                get_root=lambda: dst_root,
                downloads=self.dm,
                manifest_url=f"http://127.0.0.1:{srv.server_address[1]}/runtime-manifest.json",
            )
            job = rm.start_install(release_id="rocm10-gfx1100", version="0.2.0", include_vision=True)
            fin = _wait_job(self.dm, job["id"])
            self.assertEqual(fin["status"], "done", fin)
            st = rm.status()
            self.assertEqual(st["active"], "rocm10-gfx1100@0.2.0")
            inst = st["installed"][0]
            self.assertTrue(inst["has_vision"])
            self.assertTrue(inst["has_vision_hy4"])
            self.assertTrue(inst["has_configs"])
            self.assertIn("almond-engine", os.environ.get("ALMOND_ENGINE_BIN", ""))
            self.assertIn("almond-vision", os.environ.get("ALMOND_VISION_BIN", ""))
            self.assertIn("almond-vision-hy4", os.environ.get("ALMOND_VISION_HY4_BIN", ""))
            # Non-destructive seeding check
            self.assertEqual((dst_root / "local" / "glm-local.json").read_text(encoding="utf-8"), '{"user": true}')
            self.assertTrue((dst_root / "local" / "router.json").is_file())
            self.assertTrue((dst_root / "local" / "rank-1214.bin").is_file())
            self.assertTrue((dst_root / "local" / "unsloth-1214-ud-iq2xxs-meta" / "meta.gguf").is_file())
            self.assertFalse((dst_root / "local" / "api-key.txt").exists())
            # Removing active runtime clears all 3 env vars
            rm.remove("rocm10-gfx1100", "0.2.0")
            self.assertIsNone(os.environ.get("ALMOND_ENGINE_BIN"))
            self.assertIsNone(os.environ.get("ALMOND_VISION_BIN"))
            self.assertIsNone(os.environ.get("ALMOND_VISION_HY4_BIN"))
        finally:
            if orig_v is None:
                os.environ.pop("ALMOND_VISION_BIN", None)
            else:
                os.environ["ALMOND_VISION_BIN"] = orig_v
            if orig_h is None:
                os.environ.pop("ALMOND_VISION_HY4_BIN", None)
            else:
                os.environ["ALMOND_VISION_HY4_BIN"] = orig_h
            srv.shutdown()
            srv.server_close()

    def test_pack_extras_only_roundtrip(self):
        from pack_runtime import collect_gui_agent_files, collect_piper_files, collect_whisper_files, package_runtime

        src_repo = self.tmp / "extras-repo"
        # Whisper
        w_bin = src_repo / "third_party" / "whisper.cpp" / "build" / "bin"
        w_bin.mkdir(parents=True)
        w_cli = w_bin / "whisper-cli"
        w_cli.write_bytes(b"#!/bin/sh\necho whisper\n")
        os.chmod(w_cli, 0o755)
        (w_bin / "libwhisper.so.1.0").write_bytes(b"libw")
        os.symlink("libwhisper.so.1.0", w_bin / "libwhisper.so.1")
        # Piper (with absolute symlink & pip folder that must be skipped)
        p_sp = src_repo / "third_party" / "piper-venv" / "lib" / "python3.14" / "site-packages"
        (p_sp / "piper").mkdir(parents=True)
        (p_sp / "piper" / "__init__.py").write_text("# piper", encoding="utf-8")
        (p_sp / "pip").mkdir(parents=True)
        (p_sp / "pip" / "__init__.py").write_text("# skip", encoding="utf-8")
        os.symlink("/usr/bin/python3", p_sp / "abs-link")
        # MAI-UI / llama-server (with relative symlink that must be kept)
        g_bin = src_repo / "build-llama-latest" / "build" / "bin"
        g_bin.mkdir(parents=True)
        l_srv = g_bin / "llama-server"
        l_srv.write_bytes(b"#!/bin/sh\necho llama\n")
        os.chmod(l_srv, 0o755)
        (g_bin / "libggml.so.1.3.0").write_bytes(b"libg")
        os.symlink("libggml.so.1.3.0", g_bin / "libggml.so.1")
        (src_repo / "local").mkdir(parents=True)
        (src_repo / "local" / "gui-agent.json").write_text('{"model": "models/gui-agent/MAI-UI-2B.gguf"}', encoding="utf-8")

        self.assertTrue(any(r == "bin/whisper-cli" for _, r in collect_whisper_files(src_repo)))
        p_rels = [r for _, r in collect_piper_files(src_repo)]
        self.assertIn("site-packages/piper/__init__.py", p_rels)
        self.assertNotIn("site-packages/pip/__init__.py", p_rels)
        self.assertNotIn("site-packages/abs-link", p_rels)
        g_rels = [r for _, r in collect_gui_agent_files(src_repo)]
        self.assertIn("bin/llama-server", g_rels)
        self.assertIn("bin/libggml.so.1", g_rels)
        self.assertIn("configs/gui-agent.json", g_rels)

        out_dir = self.tmp / "extras-dist"
        res = package_runtime(
            engine=None,
            release_id="extras-linux-x64",
            version="0.3.0",
            label="Optional Modules (Whisper, Piper, MAI-UI)",
            out_dir=out_dir,
            base_url="http://127.0.0.1:0/dl",
            os_name="linux",
            arch="x86_64",
            whisper_from=src_repo,
            piper_from=src_repo,
            gui_agent_from=src_repo,
        )
        mdata = json.loads(res["manifest"].read_text(encoding="utf-8"))
        self.assertEqual(mdata["releases"][0]["kind"], "extras")
        assets = mdata["releases"][0]["assets"]
        self.assertEqual([a["kind"] for a in assets], ["whisper", "piper", "gui-agent"])

        asset_bytes = {a["name"]: (out_dir / a["name"]).read_bytes() for a in assets}

        class ExtraSrv(BaseHTTPRequestHandler):
            def do_GET(self):
                port = self.server.server_address[1]
                name = self.path.lstrip("/")
                if name in asset_bytes:
                    data = asset_bytes[name]
                elif name == "runtime-manifest.json":
                    m = json.loads(res["manifest"].read_text(encoding="utf-8"))
                    for a in m["releases"][0]["assets"]:
                        a["url"] = f"http://127.0.0.1:{port}/{a['name']}"
                    data = json.dumps(m).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, _fmt, *_args):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), ExtraSrv)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        dst_root = self.tmp / "extras-dst"
        saved_env = {k: os.environ.get(k) for k in ("ALMOND_WHISPER_CLI", "ALMOND_PIPER_SITE", "ALMOND_LLAMA_SERVER")}
        try:
            rm = RuntimeManager(
                get_root=lambda: dst_root,
                downloads=self.dm,
                manifest_url=f"http://127.0.0.1:{srv.server_address[1]}/runtime-manifest.json",
            )
            job = rm.start_install(
                release_id="extras-linux-x64",
                version="0.3.0",
                extras=["whisper", "piper", "gui-agent"],
            )
            fin = _wait_job(self.dm, job["id"])
            self.assertEqual(fin["status"], "done", fin)
            ex_kinds = sorted(x["kind"] for x in rm.status()["installed_extras"])
            self.assertEqual(ex_kinds, ["gui-agent", "piper", "whisper"])
            self.assertIn("whisper-cli", os.environ.get("ALMOND_WHISPER_CLI", ""))
            self.assertIn("site-packages", os.environ.get("ALMOND_PIPER_SITE", ""))
            self.assertIn("llama-server", os.environ.get("ALMOND_LLAMA_SERVER", ""))
            self.assertTrue((dst_root / "local" / "gui-agent.json").is_file())

            # Removing whisper clears only ALMOND_WHISPER_CLI
            rm.remove("extras:whisper", "0.3.0")
            self.assertIsNone(os.environ.get("ALMOND_WHISPER_CLI"))
            self.assertIsNotNone(os.environ.get("ALMOND_PIPER_SITE"))
            self.assertIsNotNone(os.environ.get("ALMOND_LLAMA_SERVER"))
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
