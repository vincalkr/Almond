"""tests/cli/test_edit_file.py - tiered whitespace matching and near_lines diagnostics for edit_file / edit_files."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools" / "cli")))
import almond_cli as cli  # noqa: E402
import agent_extra as AX  # noqa: E402


CSS_SAMPLE = (
    "    .button:hover { transform: translateY(-2px); }\n"
    "\n"
    "    .reveal { opacity: 0; transform: translateY(18px); transition: opacity .65s ease, transform .65s ease; }\n"
    "    .reveal.visible { opacity: 1; transform: translateY(0); }\n"
    "\n"
    "    @media (max-width: 1050px) {\n"
    "      .nav-links { gap: 20px; }\n"
    "    }\n"
)


class EditFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name).resolve()
        self.cwd = os.getcwd()
        os.chdir(self.d)
        self.ag = cli.Agent(yes=True, extra=AX.EXTRA_NAMES)

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def call(self, name, **args):
        return self.ag.run({"name": name, "arguments": json.dumps(args)})

    def test_exact_single_all_and_ambiguous(self):
        f = self.d / "a.txt"
        f.write_text("foo\nbar\nfoo\n", encoding="utf-8")
        # Ambiguous exact match rejected
        err = self.call("edit_file", path="a.txt", old="foo", new="baz")
        self.assertIn("occurs 2 times", err)
        self.assertEqual(f.read_text(encoding="utf-8"), "foo\nbar\nfoo\n")
        # Exact single match
        out = self.call("edit_file", path="a.txt", old="bar", new="BAR")
        self.assertEqual(out, f"edited {f}")
        self.assertEqual(f.read_text(encoding="utf-8"), "foo\nBAR\nfoo\n")
        # all=True boolean
        out = self.call("edit_file", path="a.txt", old="foo", new="baz", all=True)
        self.assertIn("2 places", out)
        self.assertEqual(f.read_text(encoding="utf-8"), "baz\nBAR\nbaz\n")
        # all="true" string
        out = self.call("edit_file", path="a.txt", old="baz", new="qux", all="true")
        self.assertIn("2 places", out)
        self.assertEqual(f.read_text(encoding="utf-8"), "qux\nBAR\nqux\n")

    def test_read_file_line_number_prefixes(self):
        f = self.d / "page.css"
        f.write_text(CSS_SAMPLE, encoding="utf-8")
        old = (
            "     3\t    .reveal { opacity: 0; transform: translateY(18px); transition: opacity .65s ease, transform .65s ease; }\n"
            "     4\t    .reveal.visible { opacity: 1; transform: translateY(0); }"
        )
        new = "    .reveal { opacity: 0; }\n    .reveal.visible { opacity: 1; }"
        out = self.call("edit_file", path="page.css", old=old, new=new)
        self.assertEqual(out, f"edited {f}")
        self.assertIn(".reveal { opacity: 0; }\n    .reveal.visible { opacity: 1; }", f.read_text(encoding="utf-8"))

    def test_trailing_whitespace_and_crlf_preserved(self):
        f = self.d / "win.txt"
        f.write_bytes(b"line1   \r\nline2\t \r\nline3\r\n")
        out = self.call("edit_file", path="win.txt", old="line1\nline2\n", new="ONE\nTWO\n")
        self.assertIn("matched ignoring trailing whitespace", out)
        self.assertEqual(f.read_bytes(), b"ONE\r\nTWO\r\nline3\r\n")

    def test_mistral_css_multiline_inline_whitespace(self):
        f = self.d / "landing.html"
        f.write_text(CSS_SAMPLE, encoding="utf-8")
        old = (
            "    .reveal {opacity: 0; transform: translateY(18px); transition: opacity .65s ease, transform .65s ease; }\n"
            "    .reveal.visible { opacity: 1; transform: translateY(0); }\n"
            "\n"
            "    @media (max-width: 1050px) {"
        )
        new = (
            "    .reveal { opacity: 0; }\n"
            "    .reveal.visible { opacity: 1; }\n"
            "\n"
            "    .extra { display: block; }\n"
            "    @media (max-width: 1050px) {"
        )
        out = self.call("edit_file", path="landing.html", old=old, new=new)
        self.assertIn("matched ignoring inline spacing", out)
        self.assertIn(".extra { display: block; }", f.read_text(encoding="utf-8"))

    def test_mistral_css_single_line_inline_whitespace(self):
        f = self.d / "landing.html"
        f.write_text(CSS_SAMPLE, encoding="utf-8")
        old = "    .reveal.visible {opacity: 1; transform: translateY(0); }"
        new = "    .reveal.visible { opacity: 1; transform: translateY(0); }\n    .added { color: red; }"
        out = self.call("edit_file", path="landing.html", old=old, new=new)
        self.assertIn("matched ignoring inline spacing", out)
        self.assertIn(".added { color: red; }", f.read_text(encoding="utf-8"))

    def test_edit_files_uses_inline_whitespace_atomically(self):
        f1 = self.d / "style.css"
        f2 = self.d / "other.txt"
        f1.write_text(CSS_SAMPLE, encoding="utf-8")
        f2.write_text("hello world\n", encoding="utf-8")
        out = self.call("edit_files", edits=[
            {"path": "style.css", "old": "    .reveal.visible {opacity: 1; transform: translateY(0); }",
             "new": "    .reveal.visible { opacity: 1; }"},
            {"path": "other.txt", "old": "world", "new": "almond"},
        ])
        self.assertIn("2 edits", out)
        self.assertIn(".reveal.visible { opacity: 1; }", f1.read_text(encoding="utf-8"))
        self.assertEqual(f2.read_text(encoding="utf-8"), "hello almond\n")

    def test_single_line_unindented_preserves_leading_indent(self):
        f = self.d / "code.css"
        f.write_text(CSS_SAMPLE, encoding="utf-8")
        out = self.call(
            "edit_file",
            path="code.css",
            old=".reveal.visible {opacity: 1; transform: translateY(0); }",
            new=".reveal.visible { opacity: 1; transform: none; }",
        )
        self.assertIn("matched ignoring inline spacing", out)
        self.assertIn("    .reveal.visible { opacity: 1; transform: none; }\n", f.read_text(encoding="utf-8"))

    def test_safety_guard_leading_indent_mismatch(self):
        f = self.d / "ind.py"
        f.write_text("def f():\n    return 1\n", encoding="utf-8")
        out = self.call("edit_file", path="ind.py", old="  return {x: 1}", new="  return {x: 2}")
        self.assertIn("occurs 0 times", out)
        # Verify Tier 3 itself rejects leading-indent mismatch even when inline spacing differs
        f.write_text("def f():\n    return { x: 1 }\n", encoding="utf-8")
        out2 = self.call("edit_file", path="ind.py", old="  return {x: 1}", new="  return {x: 2}")
        self.assertIn("occurs 0 times", out2)
        self.assertEqual(f.read_text(encoding="utf-8"), "def f():\n    return { x: 1 }\n")

    def test_safety_guard_word_boundary_and_unicode(self):
        f = self.d / "words.txt"
        f.write_text("    return value\n    città bella\n", encoding="utf-8")
        out1 = self.call("edit_file", path="words.txt", old="    returnvalue", new="    return other")
        self.assertIn("occurs 0 times", out1)
        out2 = self.call("edit_file", path="words.txt", old="    cittàbella", new="    città grande")
        self.assertIn("occurs 0 times", out2)
        self.assertEqual(f.read_text(encoding="utf-8"), "    return value\n    città bella\n")

    def test_safety_guard_whitespace_only_formatting_edit(self):
        f = self.d / "fmt.py"
        f.write_text("    x = 1\n    y = 2\n", encoding="utf-8")
        out = self.call("edit_file", path="fmt.py", old="    x=1", new="    x = 1")
        self.assertIn("occurs 0 times", out)
        self.assertEqual(f.read_text(encoding="utf-8"), "    x = 1\n    y = 2\n")

    def test_safety_guard_ambiguous_inline_match(self):
        f = self.d / "dup.css"
        f.write_text("    .item { color: red; }\n    .item {color: red;}\n", encoding="utf-8")
        out = self.call("edit_file", path="dup.css", old="    .item {color:red;}", new="    .item { color: blue; }")
        self.assertIn("occurs 2 times", out)
        self.assertEqual(f.read_text(encoding="utf-8"), "    .item { color: red; }\n    .item {color: red;}\n")

    def test_near_lines_pinpoints_single_line_diff(self):
        hint = cli.near_lines(CSS_SAMPLE, "    .reveal {opacity: 0; transform: translateY(18px); transition: opacity .65s ease, transform .65s ease; }")
        self.assertIn("First difference on line 3 col 14:", hint)
        self.assertIn("old : '    .reveal {opacity: 0;", hint)
        self.assertIn("file: '    .reveal { opacity: 0;", hint)

    def test_near_lines_pinpoints_multiline_diverging_line(self):
        text = "alpha line\nbeta line\ngamma { opacity: 1; }\ndelta line\n"
        old = "alpha line\nbeta line\ngamma {opacity: 1;}\ndelta line"
        hint = cli.near_lines(text, old)
        self.assertIn("First difference on line 3 col 8:", hint)
        self.assertIn("old : 'gamma {opacity: 1;}'", hint)
        self.assertIn("file: 'gamma { opacity: 1; }'", hint)

    def test_near_lines_orders_best_match_first(self):
        text = (
            "    .reveal { opacity: 1; transform: none; }\n"
            "    .reveal { opacity: 0; transform: translateY(18px); transition: opacity .65s ease, transform .65s ease; }\n"
        )
        old = "    .reveal {opacity: 0; transform: translateY(18px); transition: opacity .65s ease, transform .65s ease; }"
        hint = cli.near_lines(text, old)
        first_row = hint.splitlines()[1]
        self.assertTrue(first_row.startswith("     2\t"))
        self.assertIn("First difference on line 2 col 14:", hint)


if __name__ == "__main__":
    unittest.main()
