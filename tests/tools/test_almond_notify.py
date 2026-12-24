"""tools/test_almond_notify.py - ALMOND_NOTIFY: which channels, that a failing one does not raise, and the chat's
background job sending one when it ends (no network: the channels are replaced).

    .venv/bin/python -m unittest tools/test_almond_notify.py
"""
import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools" / "common")))
sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools" / "cli")))
import almond_notify as N  # noqa: E402


class Channels(unittest.TestCase):
    def test_off_by_default(self):
        with mock.patch.dict(os.environ, {"ALMOND_NOTIFY": ""}), mock.patch.object(N, "_telegram") as t:
            self.assertEqual(N.send("x", wait=True), [])
            t.assert_not_called()

    def test_names(self):
        with mock.patch.dict(os.environ, {"ALMOND_NOTIFY": "Telegram, desktop, mail"}):
            self.assertEqual(N.channels(), ["telegram", "desktop"])

    def test_failure_does_not_raise(self):
        with mock.patch.dict(os.environ, {"ALMOND_NOTIFY": "telegram,desktop"}), \
                mock.patch.object(N, "_telegram", side_effect=RuntimeError("no network")), \
                mock.patch.object(N, "_desktop") as d:
            self.assertEqual(N.send("t", "x", wait=True), ["telegram", "desktop"])
            d.assert_called_once_with("t", "x")


class Job(unittest.TestCase):
    def test_job_end(self):
        import almond_cli as cli
        sent = []
        with mock.patch.dict(os.environ, {"ALMOND_NOTIFY": "desktop"}), \
                mock.patch.object(N, "_desktop", side_effect=lambda t, x: sent.append((t, x))):
            jobs = cli.Jobs()
            jobs.start("exit 3", Path.cwd(), dict(os.environ))
            for _ in range(100):
                if sent:
                    break
                time.sleep(0.05)
        self.assertTrue(sent)
        self.assertIn("exit code 3", sent[0][0])
        self.assertEqual(sent[0][1], "exit 3")


if __name__ == "__main__":
    unittest.main()
