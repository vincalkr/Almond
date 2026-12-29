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

        win_cmd = tb.pyinstaller_cmd("python.exe", "windows", Path("/d"), Path("/w"), Path("/s"))
        self.assertTrue(any(arg.endswith(";web") for arg in win_cmd))
        self.assertTrue(any(arg.endswith(";assets") for arg in win_cmd))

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


if __name__ == "__main__":
    unittest.main()
