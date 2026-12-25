"""Unit tests for Tab completion of every slash command in tools/cli/almond_cli.py."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CLI_DIR = Path(__file__).resolve().parents[2] / "tools" / "cli"
if str(CLI_DIR) not in sys.path:
    sys.path.insert(0, str(CLI_DIR))

import almond_cli as cli  # noqa: E402


class _FakeReadline:
    def __init__(self, buf: str, begidx: int | None = None):
        self.buf = buf
        self.begidx = len(buf) if begidx is None else begidx

    def get_line_buffer(self) -> str:
        return self.buf

    def get_begidx(self) -> int:
        return self.begidx


def _make_chat() -> cli.Chat:
    chat = object.__new__(cli.Chat)
    chat.models = [{"id": "qwen4-35b-a3b"}, {"id": "hy4-flash"}]
    chat.model = {"id": "hy4-flash", "reasoning_levels": [["none", "None"], ["high", "High"], ["max", "Max"]]}
    chat.saved = lambda: [(Path("chat-one.json"), None), (Path("chat-two.json"), None)]
    return chat


def _complete(chat: cli.Chat, buf: str, text: str = "") -> list[str]:
    begidx = len(buf) - len(text)
    chat.readline = _FakeReadline(buf, begidx)
    out = []
    state = 0
    while True:
        val = chat.complete(text, state)
        if val is None:
            break
        out.append(val)
        state += 1
    return out


class TestTabComplete(unittest.TestCase):
    def test_all_commands_complete_with_leading_slash(self):
        chat = _make_chat()
        got = {m.strip() for m in _complete(chat, "/", "/")}
        expected = {"/" + n for n, *_ in cli.COMMANDS}
        self.assertEqual(got, expected)

    def test_every_fixed_arg_command(self):
        chat = _make_chat()
        cases = {
            "/show ": ["full "],
            "/cmd ": ["full", "short"],
            "/gui ": ["on", "off"],
            "/voice ": ["on", "off"],
            "/agent ": ["on", "off"],
            "/plan ": ["on", "off"],
            "/long ": ["on", "off"],
            "/auto-approve ": ["on", "off"],
            "/verbose ": ["on", "off"],
            "/yes ": ["on", "off"],
            "/goal ": ["clear "],
            "/todo ": ["clear "],
            "/copy ": ["code "],
            "/memory ": ["rm", "clear"],
            "/think ": ["none", "high", "max"],
            "/model ": ["qwen4-35b-a3b", "hy4-flash"],
            "/load ": ["chat-one", "chat-two"],
            "/load chat-one ": ["full "],
            "/delete ": ["chat-one", "chat-two"],
            "/history ": ["add", "drop"],
            "/history add 2 ": ["full "],
            "/schedule ": ["at", "every", "stop"],
            "/queue ": ["now", "edit", "drop", "clear"],
            "/jobs ": ["log", "stop"],
            "/set ": ["temp", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "seed", "max_tokens"],
        }
        for buf, want in cases.items():
            with self.subTest(buf=buf):
                got = _complete(chat, buf, "")
                self.assertEqual(got, want)

    def test_no_repeat_after_consumed_first_arg(self):
        chat = _make_chat()
        for buf in ("/show full ", "/cmd full ", "/gui on ", "/voice off ", "/todo clear ",
                    "/memory rm ", "/set temp ", "/load chat-one full ", "/jobs log 1 ", "/schedule at "):
            with self.subTest(buf=buf):
                self.assertEqual(_complete(chat, buf, ""), [])

    def test_dynamic_ids_for_jobs_queue_schedule(self):
        chat = _make_chat()
        with mock.patch.object(cli, "JOBS") as jobs, \
             mock.patch.object(cli, "SCHEDULE") as sched, \
             mock.patch.object(cli, "TYPEAHEAD") as q:
            jobs.lock = mock.MagicMock()
            jobs.jobs = {1: {"id": 1}, 2: {"id": 2}}
            sched.lock = mock.MagicMock()
            sched.tasks = {7: {"id": 7, "at": 100}}
            q.lock = mock.MagicMock()
            q.queue = ["a", "b"]
            self.assertEqual(_complete(chat, "/jobs stop ", ""), ["1", "2"])
            self.assertEqual(_complete(chat, "/jobs log ", ""), ["1", "2"])
            self.assertEqual(_complete(chat, "/queue edit ", ""), ["1", "2"])
            self.assertEqual(_complete(chat, "/queue drop ", ""), ["1", "2"])
            self.assertEqual(_complete(chat, "/schedule stop ", ""), ["7", "all"])

    def test_path_and_hybrid_commands(self):
        chat = _make_chat()
        with tempfile.TemporaryDirectory() as td:
            sub = Path(td) / "subdir"
            sub.mkdir()
            f = Path(td) / "note.txt"
            f.write_text("hi", encoding="utf-8")
            old = os.getcwd()
            os.chdir(td)
            try:
                self.assertEqual(_complete(chat, "/cd ", ""), ["subdir/"])
                self.assertEqual(_complete(chat, "/read ", ""), ["note.txt", "subdir/"])
                self.assertEqual(_complete(chat, "/allow ", ""), ["clear", "subdir/"])
                self.assertEqual(_complete(chat, "/index ", ""), ["drop", "files", "forget", "subdir/"])
                self.assertEqual(_complete(chat, "/index drop ", ""), ["subdir/"])
                self.assertEqual(_complete(chat, "/index forget ", ""), ["note.txt", "subdir/"])
                self.assertEqual(_complete(chat, "/audio ", ""), ["note.txt", "subdir/"])
                self.assertEqual(_complete(chat, "/audio lang", "lang"), ["lang=it", "lang=en"])
                self.assertEqual(_complete(chat, "/export ", ""), ["note.txt", "subdir/"])
                self.assertEqual(_complete(chat, "/image ", ""), ["note.txt", "subdir/"])
            finally:
                os.chdir(old)


if __name__ == "__main__":
    unittest.main()
