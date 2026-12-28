#!/usr/bin/env python3
"""Unit tests for modern CLI tool summary formatting (cmd_summary / format_tool_call)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools" / "cli")))
import almond_cli as cli  # noqa: E402


class TestCmdSummary(unittest.TestCase):
    def test_sed_read_vs_edit(self):
        self.assertEqual(cli.cmd_summary("sed -n 50,60p worxbay/models/Availability.py"), ("Read", "Availability.py:50-60"))
        self.assertEqual(cli.cmd_summary("sed -i 's/a/b/g' worxbay/models/Availability.py"), ("Edit", "Availability.py"))

    def test_grep_and_rg(self):
        self.assertEqual(cli.cmd_summary('grep -rn "bulk_create" worxbay/'), ("Search", '"bulk_create" in worxbay/'))
        self.assertEqual(cli.cmd_summary("rg -n foo src/"), ("Search", '"foo" in src/'))

    def test_other_common_verbs(self):
        self.assertEqual(cli.cmd_summary("echo ===; grep -rn foo bar/"), ("Search", '"foo" in bar/'))
        self.assertEqual(cli.cmd_summary("cat worxbay/views/shift.py"), ("Read", "shift.py"))
        self.assertEqual(cli.cmd_summary("docker compose exec app python manage.py test worxbay")[0], "Test")
        self.assertEqual(cli.cmd_summary("git status"), ("Git", "status"))
        self.assertEqual(cli.cmd_summary("python3 /tmp/e2e548.py"), ("Run", "python3 /tmp/e2e548.py"))
        self.assertEqual(cli.cmd_summary("pytest tests/")[0], "Test")
        self.assertEqual(cli.cmd_summary("ls -la templates/"), ("List", "templates/"))

    def test_format_tool_call(self):
        self.assertEqual(cli.format_tool_call("read_file", {"path": "a/b.py"}), ("Read", "a/b.py"))
        self.assertEqual(cli.format_tool_call("edit_file", {"path": "a/b.py"}), ("Edit", "a/b.py"))
        self.assertEqual(cli.format_tool_call("write_file", {"path": "/tmp/x.py"}), ("Write", "/tmp/x.py"))
        self.assertEqual(cli.format_tool_call("grep", {"pattern": "foo", "path": "src/"}), ("Search", '"foo" in src/'))
        self.assertEqual(cli.format_tool_call("run_command", {"command": "sed -n 1,20p foo.py"}), ("Read", "foo.py:1-20"))
        self.assertEqual(
            cli.format_tool_call("todo_write", {"items": [
                {"content": "Read files", "status": "completed"},
                {"content": "Patch view", "status": "in_progress"},
            ]}),
            ("Checklist", "1/2 · Patch view"),
        )
        self.assertEqual(
            cli.format_tool_call("todo_write", {"items": [
                {"content": "Read files", "status": "completed"},
                {"content": "Patch view", "status": "completed"},
            ]}),
            ("Checklist", "2/2 completed"),
        )


if __name__ == "__main__":
    unittest.main()
