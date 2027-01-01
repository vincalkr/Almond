#!/usr/bin/env python3
"""Unit tests for incremental Mistral tool-call streaming in serve/adapters/mistral.py."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import frontend as F  # noqa: E402
from serve import server as S  # noqa: E402


class MistralStreamingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_f = (F.OutputParser.__init__, F.OutputParser.feed, F.OutputParser.finish)
        cls._orig_s = S.OutputParser
        cls._orig_rc = (S.REASONING_CLOSE, S.REASONING_WRAP_UP)
        from serve.adapters import mistral as M
        cls.M = M
        # Save patched hooks so we can restore clean OutputParser for any later tests in the same process
        cls._patched_f = (F.OutputParser.__init__, F.OutputParser.feed, F.OutputParser.finish)
        cls._patched_s = S.OutputParser
        cls._patched_rc = (S.REASONING_CLOSE, S.REASONING_WRAP_UP)

    @classmethod
    def tearDownClass(cls):
        F.OutputParser.__init__, F.OutputParser.feed, F.OutputParser.finish = cls._orig_f
        S.OutputParser = cls._orig_s
        S.REASONING_CLOSE, S.REASONING_WRAP_UP = cls._orig_rc

    def setUp(self):
        F.OutputParser.__init__, F.OutputParser.feed, F.OutputParser.finish = self._patched_f
        S.OutputParser = self._patched_s
        S.REASONING_CLOSE, S.REASONING_WRAP_UP = self._patched_rc

    def tearDown(self):
        F.OutputParser.__init__, F.OutputParser.feed, F.OutputParser.finish = self._orig_f
        S.OutputParser = self._orig_s
        S.REASONING_CLOSE, S.REASONING_WRAP_UP = self._orig_rc

    def test_streaming_tool_call_incremental_events(self):
        parser = F.OutputParser(thinking=True, tools=[], stream_tools=True)
        chunks = [
            "[THINK]",
            "plan step 1",
            "[/TH",
            "INK]",
            "[TOOL_CALLS]write_file[AR",
            "GS]  ",
            '{"path":"a.html",',
            '"content":"<h1>Hello</h1>',
            ' [literal]"}',
        ]
        all_events = []
        seen_tool_start_before_end = False
        seen_args_chunks = []
        for idx, ch in enumerate(chunks):
            evs = parser.feed(ch)
            all_events.extend(evs)
            for ev in evs:
                if ev.kind == "tool_start" and idx < len(chunks) - 1:
                    seen_tool_start_before_end = True
                if ev.kind == "tool_args":
                    seen_args_chunks.append(ev.text)
        all_events.extend(parser.finish())

        kinds = [e.kind for e in all_events]
        self.assertIn("reasoning", kinds)
        self.assertIn("tool_start", kinds)
        self.assertIn("tool_call", kinds)
        self.assertTrue(seen_tool_start_before_end, "tool_start must fire on [ARGS] before JSON finishes")
        self.assertLess(kinds.index("reasoning"), kinds.index("tool_start"))
        self.assertGreaterEqual(len(seen_args_chunks), 2)

        parsed_args = json.loads("".join(seen_args_chunks))
        self.assertEqual(parsed_args, {"path": "a.html", "content": "<h1>Hello</h1> [literal]"})

        ts = next(e for e in all_events if e.kind == "tool_start")
        tc = next(e for e in all_events if e.kind == "tool_call")
        self.assertEqual(ts.call.name, "write_file")
        self.assertEqual(tc.call.id, ts.call.id)
        self.assertEqual(tc.call.arguments, parsed_args)

    def test_multiple_sequential_tool_calls(self):
        parser = F.OutputParser(thinking=False, tools=[], stream_tools=True)
        text = '[TOOL_CALLS]read_file[ARGS]{"path":"a.py"}[TOOL_CALLS]read_file[ARGS]{"path":"b.py"}'
        events = []
        for i in range(0, len(text), 7):
            events.extend(parser.feed(text[i:i + 7]))
        events.extend(parser.finish())

        starts = [e for e in events if e.kind == "tool_start"]
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(starts), 2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].call.id, starts[0].call.id)
        self.assertEqual(calls[1].call.id, starts[1].call.id)
        self.assertEqual(calls[0].call.arguments, {"path": "a.py"})
        self.assertEqual(calls[1].call.arguments, {"path": "b.py"})

    def test_truncated_json_emits_no_final_tool_call(self):
        parser = F.OutputParser(thinking=False, tools=[], stream_tools=True)
        events = []
        for ch in ('[TOOL_CALLS]write_file[ARGS]{"path":"big.html",', '"content":"<h1>cut'):
            events.extend(parser.feed(ch))
        events.extend(parser.finish())

        self.assertTrue(any(e.kind == "tool_start" and e.call.name == "write_file" for e in events))
        self.assertTrue(any(e.kind == "tool_args" for e in events))
        self.assertFalse(any(e.kind == "tool_call" for e in events))

    def test_non_streaming_preserves_buffered_behavior(self):
        rw = self.M.MistralRewriter(parser=None, stream_tools=False)
        out1 = rw.feed('[TOOL_CALLS]write_file[ARGS]{"path":"x.txt"}', False)
        self.assertEqual(out1, "")
        out2 = rw.feed("", True)
        self.assertIn("<tool_call>", out2)
        self.assertIn("<function=write_file>", out2)
        self.assertIn("<parameter=path>\nx.txt\n</parameter>", out2)

    def test_reasoning_wrap_up_uses_mistral_think_close(self):
        self.assertIn("[/THINK]", S.REASONING_CLOSE)
        self.assertNotIn("</think>", S.REASONING_CLOSE)
        self.assertIn("[/THINK]", S.REASONING_WRAP_UP)
        self.assertNotIn("</think>", S.REASONING_WRAP_UP)

        parser = F.OutputParser(thinking=True, tools=[], stream_tools=True)
        evs1 = parser.feed("[THINK]internal plan")
        evs2 = parser.feed(S.REASONING_WRAP_UP)
        self.assertEqual(parser.state, "content")
        self.assertFalse(parser.mistral_rw.reasoning)
        self.assertEqual(parser.mistral_rw.mode, "text")
        evs3 = parser.feed("Clean summary text.")
        evs4 = parser.finish("stop")
        all_evs = evs1 + evs2 + evs3 + evs4
        content = "".join(e.text for e in all_evs if e.kind == "content")
        self.assertEqual(content, "Clean summary text.")
        self.assertNotIn("</think>", content)


if __name__ == "__main__":
    unittest.main()
