"""tests/tools/test_tauri_builder.py - unit tests for the guided cross-platform Tauri builder and CI workflow."""
import sys
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "gui" / "tauri"))
import build as tb  # noqa: E402


class TauriBuilderTests(unittest.TestCase):
    def test_sidecar_filename_per_platform(self):
        self.assertEqual(
            tb.sidecar_filename("x86_64-unknown-linux-gnu"),
            "almond-bridge-x86_64-unknown-linux-gnu",
        )
        self.assertEqual(
            tb.sidecar_filename("aarch64-apple-darwin"),
            "almond-bridge-aarch64-apple-darwin",
        )
        self.assertEqual(
            tb.sidecar_filename("x86_64-pc-windows-msvc"),
            "almond-bridge-x86_64-pc-windows-msvc.exe",
        )

    def test_pyinstaller_data_separator_by_os(self):
        linux_cmd = tb.pyinstaller_cmd("python3", "linux", Path("/d"), Path("/w"), Path("/s"))
        self.assertTrue(any(arg.endswith(":web") for arg in linux_cmd))
        self.assertTrue(any(arg.endswith(":assets") for arg in linux_cmd))
        self.assertTrue(any(arg.endswith("VERSION:.") for arg in linux_cmd))
        self.assertIn("almond_router", linux_cmd)
        self.assertIn("serve.server", linux_cmd)
        self.assertIn("serve.adapters.mistral", linux_cmd)

        win_cmd = tb.pyinstaller_cmd("python.exe", "windows", Path("/d"), Path("/w"), Path("/s"))
        self.assertTrue(any(arg.endswith(";web") for arg in win_cmd))
        self.assertTrue(any(arg.endswith(";assets") for arg in win_cmd))
        self.assertTrue(any(arg.endswith("VERSION;.") for arg in win_cmd))

    def test_config_override_sidecar_vs_shell(self):
        ov_full = tb.build_config_override("0.2.0", with_sidecar=True)
        self.assertEqual(ov_full["version"], "0.2.0")
        self.assertEqual(ov_full["bundle"]["externalBin"], ["binaries/almond-bridge"])

        ov_shell = tb.build_config_override("0.2.0", with_sidecar=False)
        self.assertEqual(ov_shell["version"], "0.2.0")
        self.assertNotIn("bundle", ov_shell)

    def test_dry_run_standalone_and_shell_and_check(self):
        rc_check = tb.main(["--check"])
        self.assertIn(rc_check, (0, 1))
        self.assertEqual(tb.main(["--dry-run", "--mode", "standalone", "--yes"]), 0)
        self.assertEqual(tb.main(["--dry-run", "--mode", "shell", "--yes"]), 0)
        self.assertEqual(tb.main(["--dry-run", "--mode", "dev", "--yes"]), 0)

    def test_read_repo_version(self):
        ver = tb.read_repo_version(REPO)
        self.assertTrue(len(ver) >= 5 and "." in ver)

    def test_github_workflow_yaml_valid_matrix(self):
        wf = REPO / ".github" / "workflows" / "gui-tauri.yml"
        self.assertTrue(wf.is_file())
        data = yaml.safe_load(wf.read_text(encoding="utf-8"))
        matrix = data["jobs"]["build"]["strategy"]["matrix"]["include"]
        labels = {row["label"] for row in matrix}
        self.assertEqual(labels, {"linux-x64", "macos-arm64", "windows-x64"})

    def test_resolve_root_frozen_and_env_override(self):
        import json
        import os
        import tempfile
        from unittest import mock

        sys.path.insert(0, str(REPO / "tools" / "common"))
        import client

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fake_home = t / "repo-home"
            custom_data = t / "custom-data"
            state_dir = t / "state"
            fake_data = t / "xdg-data"
            env = {
                "XDG_STATE_HOME": str(state_dir),
                "XDG_DATA_HOME": str(fake_data),
                "ALMOND_HOME": "",
            }
            with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(sys, "frozen", True, create=True):
                # Frozen default -> OS persistent data dir (NOT _MEI temp!)
                self.assertEqual(client.resolve_root("/tmp/_MEI123/tools/cli/almond_cli.py"), fake_data / "almond")

                # Saved data_dir in gui-prefs.json overrides frozen default
                prefs = state_dir / "almond" / "gui-prefs.json"
                prefs.parent.mkdir(parents=True, exist_ok=True)
                prefs.write_text(json.dumps({"data_dir": str(custom_data)}), encoding="utf-8")
                self.assertEqual(client.resolve_root("/tmp/_MEI123/tools/cli/almond_cli.py"), custom_data.resolve())

                # ALMOND_HOME env var always wins
                with mock.patch.dict(os.environ, {"ALMOND_HOME": str(fake_home)}, clear=False):
                    self.assertEqual(client.resolve_root("/tmp/_MEI123/tools/cli/almond_cli.py"), fake_home.resolve())

    def test_parse_rustc_version(self):
        self.assertEqual(tb.parse_rustc_version("rustc 1.95.0 (59807616e 2026-04-14)"), (1, 95, 0))
        self.assertEqual(tb.parse_rustc_version("rustc 1.97.1 (abc 2026-06-01)"), (1, 97, 1))
        self.assertEqual(tb.parse_rustc_version("rustc 1.98"), (1, 98, 0))
        self.assertIsNone(tb.parse_rustc_version("not rustc"))
        self.assertLess(tb.parse_rustc_version("rustc 1.95.0"), tb.MIN_RUSTC)

    def test_ensure_rust_version_triggers_rustup_update(self):
        from unittest import mock

        with mock.patch.object(tb, "_cmd_version", side_effect=["rustc 1.95.0 (old)", "rustc 1.97.0 (new)"]), \
             mock.patch.object(tb.shutil, "which", return_value="/usr/bin/rustup"), \
             mock.patch.object(tb, "_run") as run_mock:
            ok = tb.ensure_rust_version((1, 97, 0), auto_yes=True, dry_run=False)
            self.assertTrue(ok)
            run_mock.assert_called_once_with(["rustup", "update", "stable"])

    def test_sidecar_is_fresh_false_when_missing(self):
        self.assertFalse(tb.sidecar_is_fresh(Path("/tmp/does-not-exist-almond-bridge")))

    def test_classify_tauri_failure(self):
        self.assertEqual(
            tb.classify_tauri_failure("error: rustc 1.95.0 is not supported\n  cargo-platform@0.3.5 requires rustc 1.97"),
            "rustc",
        )
        self.assertEqual(
            tb.classify_tauri_failure("failed to bundle project: `failed to run linuxdeploy`"),
            "linuxdeploy",
        )
        self.assertEqual(tb.classify_tauri_failure("some unrelated compile error"), "other")


if __name__ == "__main__":
    unittest.main()
