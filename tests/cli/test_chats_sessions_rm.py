"""tests/cli/test_chats_sessions_rm.py - selective deletion for chats and engine sessions (no GPU, temp dirs)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "cli"))
import almond_cli as cli  # noqa: E402


class ChatsAndSessionsRm(unittest.TestCase):
    def test_delete_chats_selected_with_compacted(self):
        with tempfile.TemporaryDirectory() as d:
            chats = Path(d) / "chats"
            comp = chats / "compacted"
            comp.mkdir(parents=True)
            for idx, (name, model) in enumerate([("alpha", "glm-5.3-flash"), ("beta", "qwen4-35b-a3b"), ("gamma", "qwen4-35b-a3b")]):
                f = chats / f"{name}.json"
                f.write_text(json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}]}))
                os.utime(f, (1000 + idx * 10, 1000 + idx * 10))
            cfile = comp / "beta-20261224-120000.json"
            cfile.write_text("{}")

            trashed = []
            with mock.patch.object(cli, "CHATS", chats), \
                 mock.patch.object(cli.subprocess, "run", side_effect=lambda cmd, **kw: trashed.extend(cmd[2:])):
                # Newest first: 1=gamma, 2=beta, 3=alpha; duplicate "2" / "be" only trashes once
                cli.delete_chats(["2", "be"])

            self.assertEqual(
                sorted(Path(p).name for p in trashed),
                ["beta-20261224-120000.json", "beta.json"],
            )

    def test_session_entries_groups_pairs_and_dirs(self):
        with tempfile.TemporaryDirectory() as d:
            sd = Path(d)
            (sd / "aaa111.bin").write_bytes(b"x" * 100)
            (sd / "aaa111.json").write_text("{}")
            os.utime(sd / "aaa111.bin", (2000, 2000))
            os.utime(sd / "aaa111.json", (2000, 2000))
            rec = sd / "rec-42"
            rec.mkdir()
            (rec / "state.bin").write_bytes(b"y" * 50)
            os.utime(rec / "state.bin", (3000, 3000))

            entries = cli.session_entries(sd)
            self.assertEqual([e[0] for e in entries], ["rec-42", "aaa111"])
            self.assertEqual(len(entries[0][1]), 1)
            self.assertEqual(len(entries[1][1]), 2)
            self.assertEqual(entries[0][2], 50)
            self.assertEqual(entries[1][2], 102)

    def test_delete_sessions_selected_only_and_guards_running_engine(self):
        with tempfile.TemporaryDirectory() as d:
            sd = Path(d)
            (sd / "h1.bin").write_bytes(b"1")
            (sd / "h1.json").write_text("{}")
            (sd / "h2.bin").write_bytes(b"2")
            (sd / "h2.json").write_text("{}")
            os.utime(sd / "h1.bin", (100, 100))
            os.utime(sd / "h1.json", (100, 100))
            os.utime(sd / "h2.bin", (200, 200))
            os.utime(sd / "h2.json", (200, 200))

            fake_dirs = [("Qwen", sd), ("Qwen4", sd)]
            trashed = []

            def fake_run(cmd, **kw):
                if cmd[0] == "pgrep":
                    return mock.Mock(returncode=1)
                trashed.extend(cmd[2:])
                return mock.Mock(returncode=0)

            with mock.patch.object(cli, "session_dirs", return_value=fake_dirs), \
                 mock.patch.object(cli.subprocess, "run", side_effect=fake_run):
                cli.delete_sessions("qwen4", ["1"])
            self.assertEqual(sorted(Path(p).name for p in trashed), ["h2.bin", "h2.json"])

            with mock.patch.object(cli, "session_dirs", return_value=fake_dirs), \
                 mock.patch.object(cli.subprocess, "run", return_value=mock.Mock(returncode=0)):
                with self.assertRaises(SystemExit):
                    cli.delete_sessions("qwen4", ["1"])


if __name__ == "__main__":
    unittest.main()
