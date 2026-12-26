#!/usr/bin/env python3
"""Unit tests for right-aligned context on the CLI status bar."""

import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools" / "cli")))
import almond_cli as cli  # noqa: E402


class _FakeApi:
    def __init__(self, payload: dict):
        self.payload = payload

    def get(self, path: str, timeout: float = 2):
        return self.payload


class TestStatusBarRightContext(unittest.TestCase):
    def test_ctx_label(self):
        self.assertEqual(cli._ctx_label(12345, 262144), "context 12,345 / 262,144")
        self.assertEqual(cli._ctx_label(0, None), "context 0 / -")
        self.assertEqual(cli._ctx_label(None, 65536), "context - / 65,536")

    def test_format_bar_line_right_aligned(self):
        left = "qwen4-35b-a3b  writing run_command: 267 tokens  114.9 tok/s  2.8 s"
        right = "context 12,345 / 262,144"
        out = cli._format_bar_line(left, right, 120)
        self.assertEqual(len(out), 120)
        self.assertTrue(out.startswith(left))
        self.assertTrue(out.endswith(right))
        self.assertIn("  " + right, out)

    def test_format_bar_line_truncates_left_to_keep_right(self):
        left = "x" * 100
        right = "context 12,345 / 262,144"
        out = cli._format_bar_line(left, right, 60)
        self.assertEqual(len(out), 60)
        self.assertTrue(out.endswith("  " + right))
        self.assertTrue(out.startswith("x" * (60 - len(right) - 2)))

    def test_format_bar_line_narrow_and_edge_cases(self):
        right = "context 12,345 / 262,144"
        left = "model  generating: 10 tokens"
        # Too narrow to fit both cleanly: keep left text only
        self.assertEqual(cli._format_bar_line(left, right, 30), left[:30])
        self.assertEqual(cli._format_bar_line(left, "", 10), left[:10])
        self.assertEqual(cli._format_bar_line(left, right, 0), "")

    def test_bar_idle_puts_context_on_right(self):
        captured = []
        bar = cli.Bar(_FakeApi({}))
        bar.on = True
        bar.draw = lambda text=None, right=None: captured.append((text, right))
        chat = SimpleNamespace(
            ctx_used=4567,
            model={"id": "qwen4-35b-a3b", "max_context": 262144},
            agent=SimpleNamespace(plan=True, yes=False),
            goal=False,
            usage_line=lambda: "cache hit 92%, reused 12K",
            level_text=lambda: "high",
        )
        bar.idle(chat)
        self.assertEqual(len(captured), 1)
        text, right = captured[0]
        self.assertNotIn("context", text)
        self.assertEqual(text, "PLAN  cache hit 92%, reused 12K  thinking high  qwen4-35b-a3b")
        self.assertEqual(right, "context 4,567 / 262,144")

    def test_bar_run_updates_live_context_generating(self):
        done = threading.Event()
        captured = []
        bar = cli.Bar(_FakeApi({
            "live": {"state": "generating", "prompt_tokens": 10000, "generated": 250, "tok_s": 90.0},
            "engine": {"max_context": 262144},
        }))
        bar.on = True
        bar.rows = lambda: (40, 120)

        def fake_draw(text=None, right=None):
            captured.append((text, right))
            done.set()

        bar.draw = fake_draw
        bar.run("qwen4-35b-a3b", base=9000, max_ctx=262144)
        self.assertTrue(done.wait(2.0))
        bar.done()
        self.assertEqual(captured[0][1], "context 10,250 / 262,144")
        self.assertIn("qwen4-35b-a3b", captured[0][0])

    def test_bar_run_updates_live_context_reading(self):
        done = threading.Event()
        captured = []
        bar = cli.Bar(_FakeApi({
            "live": {"state": "reading", "prompt_read": 4000, "prompt_total": 12000, "prefill_tok_s_mean": 1000},
            "engine": {"max_context": 262144},
        }))
        bar.on = True
        bar.rows = lambda: (40, 120)

        def fake_draw(text=None, right=None):
            captured.append((text, right))
            done.set()

        bar.draw = fake_draw
        bar.run("qwen4-35b-a3b", base=3000, max_ctx=262144)
        self.assertTrue(done.wait(2.0))
        bar.done()
        self.assertEqual(captured[0][1], "context 12,000 / 262,144")
        # Progress bar respects reduced width so right side stays clear
        self.assertLessEqual(len(captured[0][0]), 120 - len(captured[0][1]) - 2)


if __name__ == "__main__":
    unittest.main()
