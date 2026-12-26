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

    def test_power_tune_badge(self):
        self.assertEqual(cli._power_tune_badge(None), ("", ""))
        self.assertEqual(cli._power_tune_badge({"mode": "off"}), ("", ""))
        for mode in ("full", "cpu", "nvme", "partial"):
            plain, colored = cli._power_tune_badge({"mode": mode})
            self.assertEqual(plain, f"↯ {mode}")
            self.assertEqual(cli.strip_ansi(colored), plain)

    def test_format_bar_rendered_with_power_tune(self):
        pt = cli._power_tune_badge({"mode": "cpu"})
        plain, colored = cli._format_bar_rendered(
            "qwen4-35b-a3b",
            "thinking High (default)",
            "context 56,173 / 262,144",
            100,
            right_pt=pt,
        )
        self.assertEqual(len(plain), 100)
        self.assertTrue(plain.startswith("◆ qwen4-35b-a3b  thinking High (default)"))
        self.assertTrue(plain.endswith("↯ cpu  context 56,173 / 262,144"))
        self.assertEqual(cli.strip_ansi(colored), plain)

    def test_bar_idle_puts_model_left_and_context_right(self):
        captured = []
        bar = cli.Bar(_FakeApi({"hardware": {"power_tune": {"mode": "full"}}}))
        bar.on = True
        bar.draw = lambda text=None, right=None, model=None, right_pt=None: captured.append((text, right, model, right_pt))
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
        text, right, model, right_pt = captured[0]
        self.assertEqual(model, "qwen4-35b-a3b")
        self.assertNotIn("context", text)
        self.assertNotIn("qwen4-35b-a3b", text)
        self.assertEqual(text, "PLAN  cache hit 92%, reused 12K  thinking high")
        self.assertEqual(right, "context 4,567 / 262,144")
        self.assertEqual(right_pt[0], "↯ full")

    def test_format_bar_rendered_highlights_model_left(self):
        plain, colored = cli._format_bar_rendered(
            "qwen4-35b-a3b",
            "cache hit 96%, reused 966K  thinking High (default)",
            "context 56,173 / 262,144",
            120,
        )
        self.assertEqual(len(plain), 120)
        self.assertTrue(plain.startswith("◆ qwen4-35b-a3b  cache hit 96%"))
        self.assertTrue(plain.endswith("context 56,173 / 262,144"))
        self.assertIn("◆ qwen4-35b-a3b", colored)
        # Colored string preserves exact visible layout when ANSI codes are stripped
        self.assertEqual(cli.strip_ansi(colored), plain)

    def test_bar_run_updates_live_context_generating(self):
        done = threading.Event()
        captured = []
        bar = cli.Bar(_FakeApi({
            "live": {"state": "generating", "prompt_tokens": 10000, "generated": 250, "tok_s": 90.0},
            "engine": {"max_context": 262144},
        }))
        bar.on = True
        bar.rows = lambda: (40, 120)

        def fake_draw(text=None, right=None, model=None, right_pt=None):
            captured.append((text, right, model, right_pt))
            done.set()

        bar.draw = fake_draw
        bar.run("qwen4-35b-a3b", base=9000, max_ctx=262144)
        self.assertTrue(done.wait(2.0))
        bar.done()
        self.assertEqual(captured[0][1], "context 10,250 / 262,144")
        self.assertEqual(captured[0][2], "qwen4-35b-a3b")
        self.assertNotIn("qwen4-35b-a3b", captured[0][0])
        self.assertEqual(captured[0][3], ("", ""))

    def test_bar_run_updates_live_context_reading(self):
        done = threading.Event()
        captured = []
        bar = cli.Bar(_FakeApi({
            "live": {"state": "reading", "prompt_read": 4000, "prompt_total": 12000, "prefill_tok_s_mean": 1000},
            "engine": {"max_context": 262144},
            "hardware": {"power_tune": {"mode": "cpu"}},
        }))
        bar.on = True
        bar.rows = lambda: (40, 120)

        def fake_draw(text=None, right=None, model=None, right_pt=None):
            captured.append((text, right, model, right_pt))
            done.set()

        bar.draw = fake_draw
        bar.run("qwen4-35b-a3b", base=3000, max_ctx=262144)
        self.assertTrue(done.wait(2.0))
        bar.done()
        self.assertEqual(captured[0][1], "context 12,000 / 262,144")
        self.assertEqual(captured[0][2], "qwen4-35b-a3b")
        self.assertEqual(captured[0][3][0], "↯ cpu")
        # Full rendered line fits within 119 cols (w - 1) with model left and power-tune + context right
        plain, _ = cli._format_bar_rendered(captured[0][2], captured[0][0], captured[0][1], 119, captured[0][3])
        self.assertEqual(len(plain), 119)
        self.assertTrue(plain.startswith("◆ qwen4-35b-a3b  "))
        self.assertTrue(plain.endswith("↯ cpu  " + captured[0][1]))

    def test_bar_draw_adds_separator_below_jobs(self):
        import io
        from unittest.mock import patch

        orig_todo = list(cli.TODO)
        with cli.JOBS.lock:
            orig_jobs = dict(cli.JOBS.jobs)
            cli.JOBS.jobs.clear()
            cli.JOBS.jobs[3] = {"id": 3, "cmd": "bash local/smoke.sh", "t0": time.time() - 5, "t1": None}
        cli.TODO[:] = [{"content": "Step 1", "status": "in_progress"}]
        buf = io.StringIO()
        try:
            bar = cli.Bar(_FakeApi({}))
            bar.on = True
            bar.rows = lambda: (20, 80)
            with patch.object(cli.sys, "stdout", buf):
                bar.draw("answer: 10 tokens", right="context 1,000 / 262,144", model="qwen4-35b-a3b")
            out = buf.getvalue()
            self.assertEqual(bar.task_row, 3)
            self.assertEqual(bar.sep_row, 1)
            self.assertEqual(bar.gap, 1)
            # Scroll region reserves gap(1) + sep(1) + tasks(3) above bottom bar(20)
            self.assertIn("\x1b[1;14r", out)
            # TODO at row 16, internal sep at 17, job at 18, bottom sep at 19, status at 20
            self.assertIn("\x1b[16;1H\x1b[2K", out)
            self.assertIn("\x1b[17;1H\x1b[2K", out)
            self.assertIn("\x1b[18;1H\x1b[2K", out)
            self.assertIn(f"\x1b[19;1H\x1b[2K{cli.GRAY}{'─' * 79}{cli.RESET}", out)
            self.assertIn("\x1b[20;1H\x1b[2K", out)
            # Clearing active jobs removes the separator as well
            with cli.JOBS.lock:
                cli.JOBS.jobs.clear()
            cli.TODO[:] = []
            buf.truncate(0)
            buf.seek(0)
            with patch.object(cli.sys, "stdout", buf):
                bar.draw("thinking high", right="context 1,000 / 262,144", model="qwen4-35b-a3b")
            self.assertEqual(bar.task_row, 0)
            self.assertEqual(bar.sep_row, 0)
            self.assertEqual(bar.gap, 1)
            self.assertIn("\x1b[1;18r", buf.getvalue())
        finally:
            cli.TODO[:] = orig_todo
            with cli.JOBS.lock:
                cli.JOBS.jobs.clear()
                cli.JOBS.jobs.update(orig_jobs)


if __name__ == "__main__":
    unittest.main()
