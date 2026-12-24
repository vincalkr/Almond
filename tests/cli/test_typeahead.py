#!/usr/bin/env python3
"""Unit tests for TypeAhead.paused() and on_now=None handling during tool execution."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools" / "cli")))
import almond_cli as cli  # noqa: E402


class TestTypeAhead(unittest.TestCase):
    def test_paused_noop_when_off(self):
        ta = cli.TypeAhead()
        events = []
        ta.stop = lambda: events.append("stop")
        ta.start = lambda redraw=None, on_now=None: events.append(("start", redraw, on_now))
        with ta.paused():
            events.append("body")
        self.assertEqual(events, ["body"])

    def test_paused_restores_redraw_on_now_and_buf(self):
        ta = cli.TypeAhead()
        events = []
        redraw = lambda: events.append("redraw")
        on_now = lambda: events.append("now")
        ta.on, ta.redraw, ta.on_now = True, redraw, on_now
        ta.buf = "partial"
        ta.queue.append("queued")

        def fake_stop():
            events.append("stop")
            ta.on = False
            ta.on_now = None

        def fake_start(r=None, o=None):
            events.append(("start", r, o))
            ta.on = True
            ta.redraw = r
            ta.on_now = o

        ta.stop = fake_stop
        ta.start = fake_start

        with ta.paused():
            self.assertFalse(ta.on)
            events.append("body")

        self.assertTrue(ta.on)
        self.assertIs(ta.redraw, redraw)
        self.assertIs(ta.on_now, on_now)
        self.assertEqual(ta.buf, "partial")
        self.assertEqual(ta.queue, ["queued"])
        self.assertEqual(events, ["stop", "body", ("start", redraw, on_now), "redraw"])

    def test_paused_resumes_on_exception(self):
        ta = cli.TypeAhead()
        events = []
        redraw = lambda: events.append("redraw")
        ta.on, ta.redraw, ta.on_now = True, redraw, None
        ta.stop = lambda: (events.append("stop"), setattr(ta, "on", False))
        ta.start = lambda r=None, o=None: (events.append(("start", r, o)), setattr(ta, "on", True))

        with self.assertRaises(RuntimeError):
            with ta.paused():
                raise RuntimeError("boom")

        self.assertTrue(ta.on)
        self.assertEqual(events, ["stop", ("start", redraw, None), "redraw"])

    def test_ctrl_n_and_status_when_on_now_is_none(self):
        ta = cli.TypeAhead()
        ta.on, ta.on_now = True, None
        ta.buf = "il codice"
        ta.cur = len(ta.buf)
        ta.feed("\x0e")
        self.assertEqual(ta.buf, "il codice")
        self.assertEqual(ta.queue, [])
        self.assertFalse(ta.send_now)

        ta.queue.append("first")
        ta.buf = ""
        ta.cur = 0
        plain, _ = ta.status()
        self.assertIn("1 queued", plain)
        self.assertIn("↑ edit", plain)
        self.assertNotIn("^N now", plain)

        ta.on_now = lambda: None
        plain2, _ = ta.status()
        self.assertIn("^N now", plain2)


if __name__ == "__main__":
    unittest.main()
