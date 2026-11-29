"""tools/cli/test_agent_extra.py - the agent's optional tools (--tools), /revert's checkpoints, --agents-md, and
./almond models; no server or model needed.

    .venv/bin/python -m unittest tools/cli/test_agent_extra.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import almond_cli as cli  # noqa: E402
import agent_extra as AX  # noqa: E402


class Tools(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name).resolve()
        (self.d / "sub").mkdir()
        (self.d / "a.txt").write_text("alpha\nbeta 100\ngamma\n")
        (self.d / "sub" / "b.py").write_text("x = 1\n")
        subprocess.run(["git", "init", "-q"], cwd=self.d, check=True)
        self.cwd = os.getcwd()
        os.chdir(self.d)
        self.ag = cli.Agent(yes=True, extra=AX.EXTRA_NAMES)
        self.mem = AX.memory_file(self.d)

    def tearDown(self):
        os.chdir(self.cwd)
        if self.ag.py:
            self.ag.py.stop()
        if self.mem.is_file():
            self.mem.unlink()
        self.tmp.cleanup()

    def call(self, name, **args):
        return self.ag.run({"name": name, "arguments": json.dumps(args)})

    def test_off_by_default(self):
        names = [t["function"]["name"] for t in cli.Agent().tools()]
        self.assertFalse(set(names) & set(AX.EXTRA_NAMES))
        self.assertEqual(cli.Agent().run({"name": "grep", "arguments": '{"pattern": "x"}'}), "error: no tool grep")

    def test_grep_glob(self):
        out = self.call("grep", pattern="beta|x =")
        self.assertIn("a.txt:2:beta 100", out)
        self.assertIn("sub/b.py:1:x = 1", out)
        self.assertNotIn(str(self.d), out)
        self.assertIn("sub/b.py:1:", self.call("grep", pattern="x", path="sub"))
        self.assertEqual(self.call("glob", pattern="**/*.py"), "sub/b.py")

    def test_edit_files_all_or_nothing(self):
        self.ag.ckpt.begin("t")
        self.assertIn("nothing written", self.call("edit_files", edits=[
            {"path": "a.txt", "old": "alpha", "new": "A"}, {"path": "a.txt", "old": "nope", "new": "z"}]))
        self.assertEqual((self.d / "a.txt").read_text().split()[0], "alpha")
        self.call("edit_files", edits=[{"path": "a.txt", "old": "alpha", "new": "A"},
                                       {"path": "sub/b.py", "old": "x = 1", "new": "x = 2"}])
        self.assertEqual((self.d / "sub" / "b.py").read_text(), "x = 2\n")
        self.call("write_file", path="new.txt", content="hi")
        self.ag.ckpt.revert()
        self.assertEqual((self.d / "a.txt").read_text().split()[0], "alpha")
        self.assertEqual((self.d / "sub" / "b.py").read_text(), "x = 1\n")
        self.assertFalse((self.d / "new.txt").exists())

    def test_git_reads_only(self):
        self.assertIn("[exit code 0]", self.call("git", args="status --short"))
        self.assertIn("error", self.call("git", args="commit -m x"))
        self.assertIn("only lists", self.call("git", args="branch -D main"))

    def test_python_keeps_state(self):
        self.assertEqual(self.call("python", code="import math\ny = math.sqrt(16)\ny"), "4.0")
        self.assertEqual(self.call("python", code="y * 2"), "8.0")
        self.assertIn("ZeroDivisionError", self.call("python", code="1/0"))
        self.assertEqual(self.call("python", code="'alive'"), "'alive'")

    def test_memory(self):
        self.call("memory", action="add", text="short answers")
        self.assertEqual(self.call("memory", action="read"), "1. short answers")
        self.call("memory", action="remove", n=1)
        self.assertEqual(self.call("memory", action="read"), "(no notes yet)")

    def test_view_image(self):
        (self.d / "p.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 10)
        self.assertIn("next message", self.call("view_image", path="p.png"))
        self.assertTrue(self.ag.images[0][1].startswith("data:image/png;base64,"))
        self.assertIn("not an image", self.call("view_image", path="a.txt"))

    def test_project_instructions(self):
        (self.d / "AGENTS.md").write_text("rule one\n")
        (self.d / "sub" / "CLAUDE.md").write_text("rule two\n")
        files = AX.project_instructions(self.d / "sub")
        self.assertEqual([f.name for f, _ in files], ["AGENTS.md", "CLAUDE.md"])
        text = AX.instructions_prompt(files)
        self.assertLess(text.index("rule one"), text.index("rule two"))

    def test_tools_arg(self):
        self.assertEqual(cli.tools_arg("all"), set(AX.EXTRA_NAMES))
        self.assertEqual(cli.tools_arg(None), set())
        self.assertEqual(cli.tools_arg("grep, glob"), {"grep", "glob"})
        with self.assertRaises(ValueError):
            cli.tools_arg("grep,nope")


class Mcp(unittest.TestCase):
    def test_fake_server(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "mcp.json"
            f.write_text(json.dumps({"mcpServers": {"fake": {"command": sys.executable,
                                                             "args": [str(root / "serve/mcp_fake_server.py")]}}}))
            try:
                self.assertIn("fake ready (6 tools)", cli.mcp_start(str(f)))
                ag = cli.Agent(yes=True)
                self.assertIn("fake__add", [t["function"]["name"] for t in ag.tools()])
                self.assertEqual(ag.run({"name": "fake__add", "arguments": '{"a": 2, "b": 40}'}), "42")
                self.assertTrue(ag.run({"name": "fake__fail", "arguments": "{}"}).startswith("error:"))
            finally:
                if cli.MCP["hub"]:
                    cli.MCP["hub"].close()
                cli.MCP.update(hub=None, tools=[], names=set())


class Models(unittest.TestCase):
    def test_models_text(self):
        text = cli.models_text(color=False)
        self.assertIn("state", text)
        self.assertIn("models/ on the disk", text)


if __name__ == "__main__":
    unittest.main()
