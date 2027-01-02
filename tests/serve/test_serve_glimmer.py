"""tests/serve/test_serve_glimmer.py - Unit tests for Muse Glimmer 1.5 <atem:function_calls> rewriter."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.adapters import glimmer  # noqa: E402


class TestGlimmerAtemRewriter(unittest.TestCase):
    def test_standard_atem_invoke(self):
        body = (
            '<atem:function_calls>\n'
            '<atem:invoke name="run_command">\n'
            '<atem:parameter name="command">echo hi</atem:parameter>\n'
            '<atem:parameter name="timeout">30</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls>'
        )
        out = glimmer.translate_atem("run_command", body)
        self.assertIn("<tool_call>\n<function=run_command>\n", out)
        self.assertIn("<parameter=command>\necho hi\n</parameter>\n", out)
        self.assertIn("<parameter=timeout>\n30\n</parameter>\n", out)
        self.assertNotIn("atem:", out)

    def test_slipped_message_token_replaces_closing_quote_bracket(self):
        body = (
            '<atem:function_calls>\n'
            '<atem:invoke name="run_command<|message|><atem:parameter name="command">python3 -c "print(1)"</atem:parameter>\n'
            '<atem:parameter name="timeout">120</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls>'
        )
        out = glimmer.translate_atem("fallback", body)
        self.assertIn("<tool_call>\n<function=run_command>\n", out)
        self.assertIn('<parameter=command>\npython3 -c "print(1)"\n</parameter>\n', out)
        self.assertIn("<parameter=timeout>\n120\n</parameter>\n", out)
        self.assertNotIn("<|message|>", out)
        self.assertNotIn("atem:", out)

    def test_slipped_quote_and_param_delimiter(self):
        body = (
            '<atem:invoke name="read_file"<|message|>'
            '<atem:parameter name="path<|message|>/tmp/a.txt</atem:parameter>'
            '</atem:invoke>'
        )
        out = glimmer.translate_atem("fallback", body)
        self.assertIn("<function=read_file>", out)
        self.assertIn("<parameter=path>\n/tmp/a.txt\n</parameter>", out)

    def test_rewriter_streams_slipped_tool_call(self):
        raw = (
            ' to=self<|message|>checking<|eom|>'
            ' to=run_command<|message|><atem:function_calls>\n'
            '<atem:invoke name="run_command<|message|>'
            '<atem:parameter name="command">ls -la</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eom|>'
        )
        rw = glimmer.GlimmerRewriter()
        chunks = [rw.feed(raw[i : i + 7], final=False) for i in range(0, len(raw), 7)]
        chunks.append(rw.feed("", final=True))
        out = "".join(chunks)
        self.assertIn("<function=run_command>", out)
        self.assertIn("<parameter=command>\nls -la\n</parameter>", out)
        self.assertNotIn("atem:", out)


if __name__ == "__main__":
    unittest.main()
