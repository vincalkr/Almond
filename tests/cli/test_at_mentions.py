"""Unit tests for CLI @ workspace file completion and expansion."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import tools.cli.almond_cli as cli


class TestCliAtMentions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        (self.root / "src").mkdir(parents=True)
        (self.root / "src" / "app.py").write_text("print('ok')\n", encoding="utf-8")
        (self.root / "src" / "blob.bin").write_bytes(b"\x00\x01\x02")
        (self.root / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\nimg")
        (self.root / "node_modules").mkdir()
        (self.root / "node_modules" / "skip.js").write_text("x", encoding="utf-8")
        self.say_patch = mock.patch.object(cli, "say", lambda *a, **k: None)
        self.say_patch.start()

    def tearDown(self):
        self.say_patch.stop()
        self.tmp.cleanup()

    def _make_chat(self, vision: bool = True) -> cli.Chat:
        args = SimpleNamespace(
            system=None, hide_thinking=False, think_lines=0,
            temp=None, top_p=None, top_k=None, min_p=None,
            repeat_penalty=None, presence_penalty=None, seed=None, max_tokens=None,
            no_web=True, gui_use=False, tools=None, agents_md=False,
            yes=False, allow_tmp=True, agent=False, long_task=False,
            orch=False, planner=None, executor=None, planner_think=None,
            executor_think=None, orch_auto=False, orch_review=None, orch_rounds=None,
        )
        c = cli.Chat(mock.MagicMock(), args)
        c.agent = SimpleNamespace(root=self.root)
        c.model = {
            "id": "test-model",
            "architecture": {"input_modalities": ["text", "image"] if vision else ["text"]},
        }
        return c

    def test_mention_matches_ranks_and_skips_ignored_dirs(self):
        chat = self._make_chat()
        matches = chat._mention_matches("app")
        self.assertIn("@src/app.py", matches)
        self.assertEqual(chat._mention_matches("skip"), [])

    def test_expand_mentions_text_image_dedup_and_safety(self):
        chat = self._make_chat(vision=True)
        out, imgs = chat.expand_mentions(
            "Check @src/app.py, again @src/app.py, @shot.png, email me@example.com, "
            "@../escape.txt, @/etc/passwd, @src/blob.bin, and ```\n@src/app.py\n```"
        )
        self.assertEqual(out.count("src/app.py:\n```\nprint('ok')\n\n```"), 1)
        self.assertEqual(len(imgs), 1)
        self.assertTrue(imgs[0].startswith("data:image/png;base64,"))
        self.assertNotIn("root:", out)


if __name__ == "__main__":
    unittest.main()
