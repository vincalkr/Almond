#!/usr/bin/env python3
"""Unit tests for scoped out-of-workspace approvals (/tmp auto-allow and /allow DIR)."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools" / "cli")))
import almond_cli as cli  # noqa: E402


class TestAllowedDirs(unittest.TestCase):
    def test_tmp_requires_allow_tmp_or_yes(self):
        p_tmp = Path("/tmp/almond-test-e2e.py").resolve()
        p_ssh = Path("/root/.ssh/id_rsa").resolve()
        ag = cli.Agent(yes=False, allow_tmp=False)
        self.assertFalse(ag.in_allowed_dir(p_tmp))
        self.assertTrue(ag._will_ask("write_file", p_tmp))
        self.assertFalse(ag.in_allowed_dir(p_ssh))

        ag_yes = cli.Agent(yes=True, allow_tmp=False)
        self.assertTrue(ag_yes.in_allowed_dir(p_tmp))
        self.assertFalse(ag_yes._will_ask("write_file", p_tmp))
        self.assertTrue(ag_yes.allow("write_file", "write /tmp/x", p_tmp))
        # Still blocks non-/tmp outside paths!
        self.assertFalse(ag_yes.in_allowed_dir(p_ssh))
        self.assertTrue(ag_yes._will_ask("write_file", p_ssh))

        ag_tmp = cli.Agent(yes=False, allow_tmp=True)
        self.assertTrue(ag_tmp.in_allowed_dir(p_tmp))
        self.assertTrue(ag_tmp._readable(p_tmp, "read_file", "read"))
        self.assertFalse(ag_tmp.in_allowed_dir(p_ssh))

    def test_explicit_allowed_dir(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td).resolve()
            f = d / "sub" / "script.py"
            ag = cli.Agent(yes=False, allowed_dirs=[d])
            self.assertTrue(ag.in_allowed_dir(f))
            self.assertFalse(ag._will_ask("read_file", f))
            self.assertTrue(ag._readable(f, "read_file", "read"))
            self.assertTrue(ag.allow("write_file", f"write {f}", f))
            # Unrelated path still asks
            other = Path("/etc/hosts").resolve()
            self.assertFalse(ag.in_allowed_dir(other))
            with mock.patch("builtins.input", return_value="n"):
                self.assertFalse(ag.allow("read_file", f"read {other}", other))


if __name__ == "__main__":
    unittest.main()
