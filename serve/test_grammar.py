"""Grammar-constrained sampling (serve/grammar.py): JSON Schema -> GBNF, the opt-in, and the GEN keys it adds."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

from serve import grammar
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, grammar_keys, serve
from serve import test_structured as _ts
from serve.test_structured import FORMAT, STORY, STORY_SCHEMA

ROOT = Path(__file__).resolve().parent.parent
CHECK = None
for cand in (ROOT / "build-hip-fused" / "gbnf_check", ROOT / "build-gbnf" / "gbnf_check"):
    if cand.exists():
        CHECK = cand
        break


def build_check():
    """gbnf_check (src/grammar), built with the host compiler when no build has it: the grammar core is plain C++."""
    global CHECK
    if CHECK is not None or shutil.which("g++") is None:
        return CHECK
    out = Path(grammar.tempfile.gettempdir()) / f"almond-gbnf-check-{grammar.os.getuid()}"
    src = [ROOT / "src/grammar/gbnf.cpp", ROOT / "src/grammar/gbnf_check.cpp"]
    if not out.exists() or out.stat().st_mtime < max(p.stat().st_mtime for p in src):
        r = subprocess.run(["g++", "-std=c++17", "-O1", "-I", str(ROOT / "src/grammar"), *map(str, src), "-o", str(out)],
                           capture_output=True)
        if r.returncode:
            return None
    CHECK = out
    return CHECK


def check(schema, texts):
    text, _ = grammar.schema_gbnf(schema)
    r = subprocess.run([str(build_check()), grammar.grammar_file(text)], capture_output=True, text=True,
                       input="".join(json.dumps(t) + "\n" for t in texts), timeout=60)
    return r.stdout.split()


@unittest.skipIf(build_check() is None, "no C++ compiler for gbnf_check")
class SchemaGrammar(unittest.TestCase):
    def test_story_schema(self):
        story = json.dumps(STORY)
        self.assertEqual(check(STORY_SCHEMA, [story, json.dumps(STORY, indent=2), "\n\n" + story + "\n",
                                              story[:-1], '{"title": 1}', '```json\n' + story]),
                         ["ok", "ok", "ok", "partial", "no", "no"])

    def test_types_enums_arrays_refs(self):
        schema = {"type": "object", "required": ["a"], "$defs": {"n": {"type": "object", "properties": {"k": {"type": "boolean"}}}},
                  "properties": {"a": {"type": "string", "enum": ["x", "y"]}, "b": {"type": "integer", "minimum": 0},
                                 "c": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 3},
                                 "d": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/n"}]}}}
        got = check(schema, ['{"a":"x"}', '{"a":"z"}', '{"a":"y","b":3,"c":[1.5,2e3],"d":{"k":true}}',
                             '{"a":"y","c":[1]}', '{"a":"y","c":[1,2,3,4]}', '{"a":"y","d":null}', '{"b":1}',
                             '{"a":"x","b":-1}'])
        self.assertEqual(got, ["ok", "no", "ok", "no", "no", "ok", "no", "no"])

    def test_all_optional_and_strings(self):
        schema = {"type": "object", "properties": {"p": {"type": "string", "maxLength": 3}, "q": {"const": 7}}}
        self.assertEqual(check(schema, ['{}', '{"q":7}', '{"p":"ab","q":7}', '{"p":"abcd"}', '{"q":8}',
                                        '{"p":"\\u00e9\\n"}']),
                         ["ok", "ok", "ok", "no", "no", "ok"])

    def test_json_object(self):
        self.assertEqual(check({"type": "object"}, ['{}', '{"q":[1,{"r":"s"}],"t":null}', '[1]', '"x"']),
                         ["ok", "ok", "no", "no"])

    def test_superset_flag(self):
        self.assertTrue(grammar.schema_gbnf({"type": "object", "properties": {"a": {"type": "string"}}})[1])
        self.assertFalse(grammar.schema_gbnf({"type": "object", "properties": {"a": {"type": "string",
                                                                                      "pattern": "^x"}}})[1])


class OptIn(unittest.TestCase):
    def test_wants_grammar(self):
        strict = {"type": "json_schema", "json_schema": {"name": "n", "strict": True, "schema": {"type": "object"}}}
        loose = {"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object"}}}
        self.assertEqual(grammar.wants_grammar(strict, {}), "strict")
        self.assertIsNone(grammar.wants_grammar(strict, {"almond_grammar": False}))
        self.assertIsNone(grammar.wants_grammar(loose, {}))
        self.assertEqual(grammar.wants_grammar(loose, {"almond_grammar": True}), "asked")
        self.assertEqual(grammar.wants_grammar({"type": "json_object"}, {"almond_grammar": True}), "asked")
        self.assertIsNone(grammar.wants_grammar(None, {}))
        with self.assertRaises(ValueError):
            grammar.wants_grammar(None, {"almond_grammar": True})
        with self.assertRaises(ValueError):
            grammar.wants_grammar(loose, {"almond_grammar": "yes"})

    def test_grammar_after_only_while_thinking_is_open(self):
        s = {"_grammar": "/tmp/g.gbnf", "_grammar_think": (5, 6)}
        self.assertEqual(grammar_keys(dict(s), [1, 5]), " grammar=/tmp/g.gbnf grammar_after=6")
        self.assertEqual(grammar_keys(dict(s), [1, 5, 2, 6, 3]), " grammar=/tmp/g.gbnf")
        self.assertEqual(grammar_keys({}, [1, 5]), "")

    def test_a_continued_answer_is_fed_to_the_grammar(self):
        s = {"_grammar": "/tmp/g.gbnf", "_grammar_think": (5, 6)}
        self.assertEqual(grammar_keys(s, [1, 2]), " grammar=/tmp/g.gbnf")            # the answer starts at 2
        self.assertEqual(grammar_keys(s, [1, 2, 7, 8]), " grammar=/tmp/g.gbnf grammar_feed=2")
        t = {"_grammar": "/tmp/g.gbnf", "_grammar_think": (5, 6)}
        self.assertEqual(grammar_keys(t, [1, 5]), " grammar=/tmp/g.gbnf grammar_after=6")
        self.assertEqual(grammar_keys(t, [1, 5, 9, 6, 7]), " grammar=/tmp/g.gbnf grammar_feed=4")


class Http(unittest.TestCase):
    """The chat route: strict / almond_grammar arm the request where the engine says it takes grammars."""
    setUp, tearDown, request, chat = (_ts.Structured.setUp, _ts.Structured.tearDown,
                                         _ts.Structured.request, _ts.Structured.chat)

    def chat_keys(self, can, **kwargs):
        self.engine = self.svc.engine = MockEngine(self.tok, json.dumps(STORY), max_context=16384)
        self.engine.can_grammar = can
        code, reply = self.chat(**kwargs)
        return code, reply, self.engine.last_grammar_keys

    def test_strict_uses_the_grammar_where_the_engine_has_one(self):
        code, reply, keys = self.chat_keys(True)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(reply["choices"][0]["message"]["content"]), STORY)
        self.assertRegex(keys, r"^ grammar=\S+\.gbnf$")
        self.assertIn('duration_ms', Path(keys.split("=", 1)[1]).read_text())

    def test_without_opt_in_nothing_changes(self):
        loose = {"type": "json_schema", "json_schema": {"name": "n", "schema": STORY_SCHEMA}}
        self.assertEqual(self.chat_keys(True, response_format=loose)[2], "")
        self.assertEqual(self.chat_keys(True, response_format=FORMAT, almond_grammar=False)[2], "")
        self.assertEqual(self.chat_keys(True, response_format={"type": "text"})[2], "")

    def test_engine_without_grammar(self):
        code, _, keys = self.chat_keys(False)            # strict: the validator alone, as before
        self.assertEqual((code, keys), (200, ""))
        code, reply, _ = self.chat_keys(False, almond_grammar=True)
        self.assertEqual(code, 400)
        self.assertIn("almond_grammar", reply["error"]["message"])

    def test_client_cannot_set_the_internal_keys(self):
        loose = {"type": "json_schema", "json_schema": {"name": "n", "schema": STORY_SCHEMA}}
        self.assertEqual(self.chat_keys(True, response_format=loose, _grammar="/etc/passwd")[2], "")


if __name__ == "__main__":
    unittest.main()
