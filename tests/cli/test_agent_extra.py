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

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools" / "cli")))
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

    def test_every_tool_listed_together(self):
        """--tools all: the whole list builds (symbols has a parameter called name, like _tool's own)."""
        names = [t["function"]["name"] for t in self.ag.tools()]
        self.assertTrue(set(AX.EXTRA_NAMES) - {"view_image"} <= set(names))
        sym = next(t for t in self.ag.tools() if t["function"]["name"] == "symbols")
        self.assertIn("name", sym["function"]["parameters"]["properties"])

    def test_grep_glob(self):
        out = self.call("grep", pattern="beta|x =")
        self.assertIn("a.txt:2:beta 100", out)
        self.assertIn("sub/b.py:1:x = 1", out)
        self.assertNotIn(str(self.d), out)
        self.assertIn("sub/b.py:1:", self.call("grep", pattern="x", path="sub"))
        self.assertEqual(self.call("glob", pattern="**/*.py"), "sub/b.py")

    def sym(self, **args):
        return self.ag.run({"name": "symbols", "arguments": json.dumps(args)})

    def test_symbols(self):
        (self.d / "k.cpp").write_text("// x\nstruct Cfg {\n  int n;\n};\n#define TILE 64\n"
                                     "static int add(int a, int b) {\n  return a + b;\n}\n"
                                     "int Eng::run(const Cfg &c)\n{\n  if (c.n) return add(1, 2);\n  return 0;\n}\n"
                                     "int decl(int);\n/* int fake(int x) { */\n")
        (self.d / "m.py").write_text("LIMIT = 3\nclass A:\n    def go(self):\n        return helper()\n"
                                     "def helper():\n    return 1\n")
        out = self.sym(action="outline", path="k.cpp")
        for x in ("struct   Cfg", "macro    TILE", "function add", "function Eng::run"):
            self.assertIn(x, out)
        self.assertNotIn("decl", out)
        self.assertNotIn("fake", out)
        self.assertNotIn(" if", out)
        self.assertIn("method   A.go", self.sym(action="outline", path="m.py"))
        self.assertEqual(self.sym(action="find", name="helper"), "m.py:5: function helper")
        self.assertIn("k.cpp:9: function Eng::run", self.sym(action="find", name="run"))
        refs = self.sym(action="refs", name="add")
        self.assertIn("[def] k.cpp:6:", refs)
        self.assertIn("k.cpp:11:", refs)
        self.assertIn("error", self.sym(action="find"))

    def test_apply_patch(self):
        self.ag.ckpt.begin("t")
        (self.d / "c.txt").write_text("".join(f"line {i}\n" for i in range(1, 21)))
        patch = ("diff --git a/c.txt b/c.txt\n--- a/c.txt\n+++ b/c.txt\n@@ -3,3 +3,3 @@\n line 3\n-line 4\n+LINE 4\n"
                 " line 5\n@@ -15,3 +15,4 @@\n line 15\n line 16\n+new\n line 17\n"
                 "--- /dev/null\n+++ b/sub/n.txt\n@@ -0,0 +1,2 @@\n+hello\n+world\n"
                 "--- a/sub/b.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n")
        out = self.call("apply_patch", patch=patch)
        self.assertIn("patched", out)
        t = (self.d / "c.txt").read_text().splitlines()
        self.assertEqual(t[3], "LINE 4")
        self.assertEqual(t[16:18], ["new", "line 17"])
        self.assertEqual((self.d / "sub" / "n.txt").read_text(), "hello\nworld\n")
        self.assertFalse((self.d / "sub" / "b.py").exists())
        # wrong numbers: found by its context; a missing context: nothing written
        out = self.call("apply_patch", patch="--- a/c.txt\n+++ b/c.txt\n@@ -1,3 +1,3 @@\n line 9\n-line 10\n+ten\n line 11\n")
        self.assertIn("offset", out)
        self.assertIn("ten", (self.d / "c.txt").read_text())
        before = (self.d / "c.txt").read_text()
        out = self.call("apply_patch", patch="--- a/c.txt\n+++ b/c.txt\n@@ -1 +1 @@\n-line 1\n+one\n"
                        "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-nope\n+z\n")
        self.assertIn("nothing written", out)
        self.assertEqual((self.d / "c.txt").read_text(), before)
        # whitespace: matched, the file's own context kept
        (self.d / "w.py").write_text("def f():\n    a = 1\n    return a\n")
        out = self.call("apply_patch", patch="--- a/w.py\n+++ b/w.py\n@@\n def f():\n-  a = 1\n+    a = 2\n   return a\n")
        self.assertIn("whitespace", out)
        self.assertEqual((self.d / "w.py").read_text(), "def f():\n    a = 2\n    return a\n")
        # /revert puts every file back, the deleted one too
        self.ag.ckpt.revert()
        self.assertEqual((self.d / "sub" / "b.py").read_text(), "x = 1\n")
        self.assertFalse((self.d / "sub" / "n.txt").exists())
        self.assertEqual((self.d / "c.txt").read_text(), "".join(f"line {i}\n" for i in range(1, 21)))

    def test_apply_patch_no_newline(self):
        (self.d / "e.txt").write_text("a\nb")
        out = self.call("apply_patch", patch="--- a/e.txt\n+++ b/e.txt\n@@ -1,2 +1,2 @@\n a\n-b\n"
                        "\\ No newline at end of file\n+c\n\\ No newline at end of file\n")
        self.assertIn("patched", out)
        self.assertEqual((self.d / "e.txt").read_text(), "a\nc")

    def test_read_document(self):
        import zipfile
        w = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
        with zipfile.ZipFile(self.d / "d.docx", "w") as z:
            z.writestr("word/document.xml", f'<w:document {w}><w:body>'
                       '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Title</w:t></w:r></w:p>'
                       '<w:p><w:r><w:t>Hello </w:t></w:r><w:r><w:t>world</w:t></w:r></w:p>'
                       '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>a</w:t></w:r></w:p></w:tc>'
                       '<w:tc><w:p><w:r><w:t>b</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>')
        out = self.call("read_document", path="d.docx")
        self.assertIn("# Title\nHello world\n| a | b |", out)
        s = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
        r = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
        with zipfile.ZipFile(self.d / "x.xlsx", "w") as z:
            z.writestr("xl/workbook.xml", f'<workbook {s} {r}><sheets><sheet name="Data" sheetId="1" r:id="rId1"/>'
                       '</sheets></workbook>')
            z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/'
                       'package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                       '</Relationships>')
            z.writestr("xl/sharedStrings.xml", f'<sst {s}><si><t>name</t></si><si><t>bob</t></si></sst>')
            z.writestr("xl/worksheets/sheet1.xml", f'<worksheet {s}><sheetData>'
                       '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1"><v>7</v></c></row>'
                       '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2"><f>1+1</f><v>2</v></c></row>'
                       '</sheetData></worksheet>')
        out = self.call("read_document", path="x.xlsx")
        self.assertIn("=== sheet Data ===\n1: name\t\t7\n2: bob\t2", out)
        self.assertIn("error", self.call("read_document", path="a.txt"))
        self.assertIn("error", self.call("read_document", path="x.xlsx", pages="5"))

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

    def test_view_image_follows_the_model(self):
        class FakeChat:
            tools_chosen, model = False, {"architecture": {"input_modalities": ["text", "image"]}}
            takes_images = cli.Chat.takes_images
        ag = cli.Agent(yes=True)
        names = lambda: {t["function"]["name"] for t in ag.tools()}  # noqa: E731
        self.assertNotIn("view_image", names())                  # no chat: only --tools
        ag.chat = FakeChat()
        self.assertIn("view_image", names())                     # a model that reads images: on by itself
        FakeChat.model = {"architecture": {"input_modalities": ["text"]}}
        self.assertNotIn("view_image", names())                  # a text-only model: off
        FakeChat.model, FakeChat.tools_chosen = {"architecture": {"input_modalities": ["image"]}}, True
        self.assertNotIn("view_image", names())                  # /tools none (or a list without it) wins
        (self.d / "p.jpg").write_bytes(b"\xff\xd8\xff\x00" + b"0" * 10)
        self.assertIn("turn view_image on (/tools)", ag.t_read_file("p.jpg"))   # off: the user is told how
        self.assertIn("view_image looks at it", self.call("read_file", path="p.jpg"))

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


class DocIndex(unittest.TestCase):
    def test_index_search_update(self):
        import doc_index as D
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "docs").mkdir()
            (d / "docs" / "a.md").write_text("La prenotazione del treno per Milano è il 3 dicembre.\n" * 3)
            (d / "docs" / "b.txt").write_text("Shopping list: bread, milk.\n")
            (d / "docs" / "c.bin").write_bytes(b"\0\1binary")
            idx = D.Index(d / "i.sqlite")
            self.assertEqual(idx.add(d / "docs")["files"], 2)
            r = idx.search("prenotazioni citta milano")
            self.assertTrue(r[0]["path"].endswith("a.md"))
            self.assertEqual(r[0]["line"], 1)
            self.assertEqual(idx.add(d / "docs")["unchanged"], 2)
            (d / "docs" / "b.txt").unlink()
            self.assertEqual(idx.add(d / "docs")["removed"], 1)
            self.assertEqual(idx.search("bread"), [])
            self.assertEqual(idx.drop(d / "docs"), 1)
            self.assertEqual(idx.roots(), [])

    def test_by_meaning(self):
        import doc_index as D
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from serve import embed
        if not embed.available():
            self.skipTest("EmbeddingGemma 2 is not there (local/fetch.sh embedding)")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "docs").mkdir()
            (d / "docs" / "car.md").write_text("The car needs new tyres before the winter.\n")
            (d / "docs" / "bread.md").write_text("Bread is made of flour, water and yeast.\n")
            idx = D.Index(d / "i.sqlite")
            idx.embedder = embed.Embedder(threads=8)
            try:
                idx.add(d / "docs")
                self.assertEqual(idx.missing_vectors(d / "docs"), 0)
                r = idx.search("gomme dell'automobile per l'inverno", 2)   # no word in common
                self.assertTrue(r[0]["path"].endswith("car.md"))
                self.assertEqual(idx.bm25("gomme dell'automobile", 2), [])
            finally:
                idx.embedder.stop()

    def test_pictures_and_recordings(self):
        import doc_index as D
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from serve import embed
        if not (embed.available() and embed.DEFAULT_MMPROJ.is_file()):
            self.skipTest("EmbeddingGemma 2 or its encoder is not there (local/fetch.sh embedding)")
        from PIL import Image, ImageDraw
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "docs").mkdir()
            im = Image.new("RGB", (320, 240), (135, 206, 235))
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 170, 320, 240], fill=(34, 139, 34))
            dr.ellipse([240, 20, 300, 80], fill=(255, 215, 0))
            im.save(d / "docs" / "p1.png")
            (d / "docs" / "notes.txt").write_text("Il canone mensile dell'affitto è di 800 euro.\n")
            idx = D.Index(d / "i.sqlite")
            idx.embedder = embed.Embedder(threads=8)
            try:
                self.assertEqual(idx.add(d / "docs")["files"], 2)
                r = idx.search("una foto di un prato con il sole", 2)
                self.assertTrue(r[0]["path"].endswith("p1.png"))
                self.assertEqual(r[0]["text"], "[image] p1.png")
            finally:
                idx.embedder.stop()

    def test_chunks_overlap(self):
        import doc_index as D
        text = "\n".join(f"line {i} " + "x" * 90 for i in range(100))
        parts = list(D.Index.chunks(text))
        self.assertGreater(len(parts), 5)
        self.assertTrue(all(len(p) <= D.CHUNK + 200 for _, p in parts))
        firsts = [ln for ln, _ in parts]
        self.assertEqual(firsts, sorted(set(firsts)))       # always forward
        self.assertIn("line 99", parts[-1][1])

    def test_query_is_safe(self):
        import doc_index as D
        self.assertEqual(D.Index.query('a" OR x NEAR('), '"or" OR "near"')


class TelegramDocs(unittest.TestCase):
    def test_search_docs_only_when_asked(self):
        sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools") / "telegram"))
        import almond_telegram as T
        c = T.Chat.__new__(T.Chat)
        c.agent, c.date, c.messages = None, "2026-12-08", []
        for conf, want in (({}, False), ({"index_sent_files": True}, True), ({"index_dirs": ["~/x"]}, True)):
            c.conf = conf
            names = [t["function"]["name"] for t in c.tools()]
            self.assertEqual("search_docs" in names, want, conf)
            self.assertEqual(T.DOCS_NOTE in c.wire()[0]["content"], want, conf)
            self.assertIn("schedule", names)


class Models(unittest.TestCase):
    def test_models_text(self):
        text = cli.models_text(color=False)
        self.assertIn("STATE", text)
        self.assertIn("QUANT", text)
        self.assertIn("Disk:", text)
        full = cli.models_text(color=False, full=True)
        self.assertIn("models/ on disk", full)


if __name__ == "__main__":
    unittest.main()


class Recall(unittest.TestCase):
    """recall: only this conversation's compacted histories (local/chats/compacted/NAME-*.json)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.chats = Path(self.tmp.name)
        self.prev = cli.CHATS
        cli.CHATS = self.chats
        keep = self.chats / "compacted"
        keep.mkdir()
        part1 = [{"role": "user", "content": "find issue 508"},
                 {"role": "assistant", "content": "", "tool_calls": [
                     {"function": {"name": "run_command", "arguments": "{\"command\": \"gh issue view 508\"}"}}]},
                 {"role": "tool", "content": "RecursionError at statistics/trend line 88"},
                 {"role": "assistant", "content": "The cause is a recursive save() in trend.py."}]
        part2 = [{"role": "user", "content": cli.COMPACT_HEAD + "notes"},
                 {"role": "assistant", "content": "Fixed with a guard flag, commit abc123."}]
        (keep / "chat-a-20261201-100000.json").write_text(json.dumps({"messages": part1}))
        (keep / "chat-a-20261202-100000.json").write_text(json.dumps({"messages": part2}))
        (keep / "chat-b-20261201-100000.json").write_text(json.dumps({"messages": [
            {"role": "user", "content": "secret of another chat: RecursionError elsewhere"}]}))
        self.ag = cli.Agent(yes=True, extra=["recall"])
        self.ag.chat = type("C", (), {"name": "chat-a"})()

    def tearDown(self):
        cli.CHATS = self.prev
        self.tmp.cleanup()

    def call(self, **args):
        return self.ag.run({"name": "recall", "arguments": json.dumps(args)})

    def test_search_finds_this_conversation_only(self):
        out = self.call(query="recursionerror line 88")
        self.assertIn("1.3 tool", out)
        self.assertNotIn("another chat", out)
        self.assertIn("1.2 assistant", self.call(query="gh issue view"))      # tool calls are searched too
        self.assertIn("no kept message", self.call(query="nothing like this"))

    def test_read_by_number(self):
        out = self.call(messages="1.3-1.4")
        self.assertIn("[1.3 tool]\nRecursionError", out)
        self.assertIn("[1.4 assistant]\nThe cause", out)
        self.assertIn("abc123", self.call(messages="2.2"))
        self.assertIn("error: part 1 has messages 1-4", self.call(messages="1.9"))
        self.assertIn("error", self.call(messages="1.1-2.2"))
        self.assertIn("2 part(s) kept", self.call())

    def test_not_compacted_and_off_by_default(self):
        self.ag.chat.name = "never-compacted"
        self.assertIn("not been compacted", self.call(query="x"))
        self.assertNotIn("recall", [t["function"]["name"] for t in cli.Agent().tools()])
