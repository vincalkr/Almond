#!/usr/bin/env python3
"""Unit tests for Almond SemVer versioning, release helper, CLI/GUI flags, and bridge state."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for d in (str(ROOT / "tools"), str(ROOT / "tools" / "cli"), str(ROOT / "tools" / "gui")):
    if d not in sys.path:
        sys.path.insert(0, d)

import release  # noqa: E402
import version  # noqa: E402


class VersionTest(unittest.TestCase):
    def test_read_and_parse_semver(self):
        v = version.read_version()
        self.assertEqual(v, "0.1.0")
        self.assertEqual(version.parse_semver("0.1.0"), (0, 1, 0))
        self.assertEqual(version.parse_semver("v1.2.3"), (1, 2, 3))
        for bad in ("", "1.2", "1.2.3.4", "01.2.3", "1.2.x", "alpha"):
            with self.assertRaises(ValueError):
                version.parse_semver(bad)

    def test_bump_semver(self):
        self.assertEqual(version.bump_semver("0.1.0", "patch"), "0.1.1")
        self.assertEqual(version.bump_semver("0.1.5", "minor"), "0.2.0")
        self.assertEqual(version.bump_semver("0.9.9", "major"), "1.0.0")
        self.assertEqual(version.bump_semver("0.1.0", "1.2.3"), "1.2.3")
        self.assertEqual(version.bump_semver("0.1.0", "v2.0.0"), "2.0.0")
        with self.assertRaises(ValueError):
            version.bump_semver("0.1.0", "invalid")

    def test_version_info_and_format(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "VERSION").write_text("1.4.2\n", encoding="utf-8")
            self.assertEqual(version.read_version(p / "VERSION"), "1.4.2")
            self.assertEqual(version.read_version(p / "MISSING"), "0.0.0")
        info = version.version_info()
        self.assertEqual(info["version"], "0.1.0")
        self.assertTrue(info["full"].startswith("0.1.0"))
        self.assertIn("0.1.0", version.format_version("almond"))

    def test_update_changelog_text(self):
        sample = (
            "# Changelog\n\n"
            "## [Unreleased]\n\n"
            "### Added\n"
            "- New feature X\n\n"
            "## [0.1.0] - 2026-12-28\n\n"
            "### Added\n"
            "- Initial release\n"
        )
        out = release.update_changelog_text(sample, "0.2.0", release_date="2026-12-29")
        self.assertIn("## [Unreleased]\n\n## [0.2.0] - 2026-12-29\n\n### Added\n- New feature X\n\n## [0.1.0] - 2026-12-28", out)
        # Idempotent if version heading already exists
        self.assertEqual(release.update_changelog_text(out, "0.2.0", release_date="2026-12-30"), out)

    def test_update_readme_version(self):
        sample = "Linux - ROCm/HIP - MIT - [<!-- version -->v0.1.0<!-- /version -->](CHANGELOG.md)"
        out = release.update_readme_version(sample, "0.2.1")
        self.assertEqual(out, "Linux - ROCm/HIP - MIT - [<!-- version -->v0.2.1<!-- /version -->](CHANGELOG.md)")

    def test_cli_and_gui_version_flags(self):
        r1 = subprocess.run([str(ROOT / "almond"), "--version"], capture_output=True, text=True, check=False)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertIn("0.1.0", r1.stdout)
        r2 = subprocess.run([str(ROOT / "almond-gui"), "--version"], capture_output=True, text=True, check=False)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("0.1.0", r2.stdout)

    def test_release_shorthand_dry_run(self):
        import io
        from contextlib import redirect_stdout

        for argv, want in (
            (["minor", "--dry-run"], "0.2.0"),
            (["0.2.0", "--dry-run"], "0.2.0"),
            (["--dry-run", "patch"], "0.1.1"),
            (["cut", "major", "--dry-run"], "1.0.0"),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = release.main(argv)
            self.assertEqual(rc, 0)
            self.assertIn(want, buf.getvalue())

        r = subprocess.run([str(ROOT / "almond"), "release", "patch", "--dry-run"], capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("0.1.1", r.stdout)

    def test_gui_bridge_state_includes_version(self):
        import almond_cli as cli
        import bridge
        from types import SimpleNamespace

        class _Api:
            url = "http://127.0.0.1:8150"
            def get(self, *_a, **_k):
                return {"data": []}

        args = SimpleNamespace(
            system=None, hide_thinking=False, think_lines=0,
            temp=None, top_p=None, top_k=None, min_p=None,
            repeat_penalty=None, presence_penalty=None, seed=None, max_tokens=None,
            no_web=False, gui_use=False, tools=None, agents_md=False,
            yes=False, allow_tmp=False, agent=False, long_task=False,
            orch=False, planner=None, executor=None, planner_think=None,
            executor_think=None, orch_auto=False, orch_review=None, orch_rounds=None,
        )
        chat = cli.Chat(_Api(), args)
        sess = bridge.GuiSession(chat, cli, "tok")
        try:
            snap = sess.state_snapshot()
            self.assertEqual(snap["version"], "0.1.0")
            self.assertTrue(snap["version_full"].startswith("0.1.0"))
        finally:
            sess.close()


if __name__ == "__main__":
    unittest.main()
