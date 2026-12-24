"""Grammar-constrained sampling (serve/grammar.py): JSON Schema -> GBNF, the opt-in, and the GEN keys it adds."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

from serve import grammar
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, grammar_keys, serve
from tests.serve import test_structured as _ts
from tests.serve.test_structured import FORMAT, STORY, STORY_SCHEMA

ROOT = Path(__file__).resolve().parents[2]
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


TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "required": ["city"], "properties": {
             "city": {"type": "string"}, "days": {"type": "integer"}, "unit": {"enum": ["c", "f"]}}}},
         {"name": "write_file", "parameters": {"type": "object", "required": ["path", "content"], "properties": {
             "path": {"type": "string"}, "content": {"type": "string"}}}}]
CALL1 = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=days>\n3\n"
         "</parameter>\n</function>\n</tool_call>")
CALL2 = ("<tool_call>\n<function=write_file>\n<parameter=path>\na.html\n</parameter>\n<parameter=content>\n"
         "<div></div>\n</p> x\n</parameter>\n</function>\n</tool_call>")


def check_text(text, texts):
    r = subprocess.run([str(build_check()), grammar.grammar_file(text)], capture_output=True, text=True,
                       input="".join(json.dumps(t) + "\n" for t in texts), timeout=60)
    return r.stdout.split()


@unittest.skipIf(build_check() is None, "no C++ compiler for gbnf_check")
class ToolGrammar(unittest.TestCase):
    def test_auto(self):
        g, _ = grammar.tools_gbnf(TOOLS)
        self.assertEqual(check_text(g, ["Hello there.", "Let me check.\n\n" + CALL1, CALL1, CALL1 + "\n" + CALL2,
                                        CALL1.replace("Rome", "Ro</parameter>me"), CALL1.replace("3", "three"),
                                        CALL1.replace("get_weather", "get_wether"),
                                        "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
                                        CALL1.replace("<parameter=city>\nRome\n</parameter>\n", "")]),
                         ["ok", "ok", "ok", "ok", "no", "no", "no", "no", "no"])

    def test_forced(self):
        g, _ = grammar.tools_gbnf(TOOLS, forced="write_file")
        self.assertEqual(check_text(g, [CALL2, CALL1, "hi"]), ["ok", "no", "no"])
        g, _ = grammar.tools_gbnf(TOOLS, forced="required")
        self.assertEqual(check_text(g, [CALL2, CALL1, "hi"]), ["ok", "ok", "no"])

    def test_with_a_response_schema(self):
        g, _ = grammar.tools_gbnf(TOOLS, schema={"type": "object", "required": ["a"],
                                                  "properties": {"a": {"type": "integer"}}})
        self.assertEqual(check_text(g, ['{"a":1}', "Checking.\n" + CALL1, "plain text", '{"a":"x"}']),
                         ["ok", "ok", "partial", "partial"])   # text (even a wrong JSON) only before a call

    def test_strict_flag(self):
        self.assertTrue(grammar.tools_strict([{"type": "function", "function": {"name": "f", "strict": True}}]))
        self.assertTrue(grammar.tools_strict([{"name": "f", "input_schema": {}, "strict": True}]))
        self.assertFalse(grammar.tools_strict([{"type": "function", "function": {"name": "f"}}]))


class ToolHttp(unittest.TestCase):
    setUp, tearDown, request = _ts.Structured.setUp, _ts.Structured.tearDown, _ts.Structured.request

    def call(self, can=True, path="/v1/chat/completions", **kwargs):
        self.engine = self.svc.engine = MockEngine(self.tok, CALL1, max_context=16384)
        self.engine.can_grammar = can
        if path == "/v1/messages":
            tools = [{"name": "get_weather", "input_schema": TOOLS[0]["parameters"]}]
            body = {"messages": [{"role": "user", "content": "Weather in Rome?"}], "max_tokens": 200, "tools": tools}
        else:
            tools = [{"type": "function", "function": {"name": "get_weather", "parameters": TOOLS[0]["parameters"]}}]
            body = {"messages": [{"role": "user", "content": "Weather in Rome?"}], "tools": tools,
                    "reasoning_effort": "none"}
        for k, v in kwargs.items():
            if k == "strict":
                for t in body["tools"]:
                    (t.get("function") or t)["strict"] = v
            else:
                body[k] = v
        code, reply = self.request(path, body)
        keys = self.engine.last_grammar_keys
        return code, reply, keys, Path(keys.split("grammar=", 1)[1].split()[0]).read_text() if "grammar=" in keys else ""

    def test_strict_tools_get_the_call_grammar(self):
        code, reply, keys, g = self.call(strict=True)
        self.assertEqual(code, 200)
        self.assertEqual(reply["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertIn("<function=get_weather>", g)

    def test_no_opt_in_no_grammar(self):
        self.assertEqual(self.call()[2], "")
        self.assertEqual(self.call(strict=True, almond_grammar=False)[2], "")
        self.assertEqual(self.call(can=False, strict=True)[0], 200)
        self.assertEqual(self.call(can=False, almond_grammar=True)[0], 400)

    def test_forced_call_without_thinking_feeds_its_opening(self):
        _, _, keys, g = self.call(almond_grammar=True,
                                  tool_choice={"type": "function", "function": {"name": "get_weather"}})
        self.assertRegex(keys, r"grammar_feed=\d+")
        self.assertTrue(g.startswith("root ::= [ \\t\\n]{0,4} calls"))

    def test_anthropic_route(self):
        code, reply, keys, g = self.call(path="/v1/messages", strict=True)
        self.assertEqual(code, 200)
        self.assertIn("<function=get_weather>", g)
        self.assertEqual(self.call(path="/v1/messages")[2], "")

    def test_responses_route(self):
        self.engine = self.svc.engine = MockEngine(self.tok, CALL1, max_context=16384)
        self.engine.can_grammar = True
        tool = {"type": "function", "name": "get_weather", "parameters": TOOLS[0]["parameters"], "strict": True}
        code, reply = self.request("/v1/responses", {"input": "Weather in Rome?", "tools": [tool],
                                                     "reasoning": {"effort": "none"}})
        self.assertEqual(code, 200)
        self.assertEqual([o["type"] for o in reply["output"]][-1], "function_call")
        self.assertIn("grammar=", self.engine.last_grammar_keys)
        fmt = {"format": {"type": "json_schema", "name": "n", "strict": True,
                          "schema": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}}
        self.request("/v1/responses", {"input": "x", "tools": [{**tool, "strict": False}], "text": fmt,
                                       "reasoning": {"effort": "none"}})
        g = Path(self.engine.last_grammar_keys.split("grammar=", 1)[1].split()[0]).read_text()
        self.assertIn("answer ::=", g)       # the JSON answer, or calls
        self.assertIn("<function=get_weather>", g)


class AnthropicOutputFormat(unittest.TestCase):
    """/v1/messages with Anthropic's structured outputs: validated JSON, a grammar where the engine has one."""
    setUp, tearDown, request = _ts.Structured.setUp, _ts.Structured.tearDown, _ts.Structured.request
    SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "n": {"type": "integer"}},
              "required": ["city", "n"], "additionalProperties": False}

    def ask(self, script, can=True, stream=False, **kwargs):
        self.engine = self.svc.engine = MockEngine(self.tok, script, max_context=16384)
        self.engine.can_grammar = can
        body = {"messages": [{"role": "user", "content": "A city and a number."}], "max_tokens": 200,
                "output_format": {"type": "json_schema", "schema": self.SCHEMA}, "stream": stream,
                "thinking": {"type": "disabled"}, **kwargs}
        body = {k: v for k, v in body.items() if v is not None}
        return self.request("/v1/messages", body)

    def test_valid_answer_and_grammar(self):
        code, reply = self.ask('{"city": "Rome", "n": 3}')
        self.assertEqual(code, 200)
        self.assertEqual([b["type"] for b in reply["content"]], ["text"])
        self.assertEqual(json.loads(reply["content"][0]["text"]), {"city": "Rome", "n": 3})
        self.assertIn("grammar=", self.engine.last_grammar_keys)
        self.assertIn("OUTPUT FORMAT REQUIREMENT", self.tok.decode(self.engine.last_prompt))

    def test_output_config_format_and_stream(self):
        code, raw = self.ask('{"city":"Oslo","n":1}', stream=True, output_format=None,
                             output_config={"format": {"type": "json_schema", "schema": self.SCHEMA}})
        self.assertEqual(code, 200)
        text = "".join(json.loads(l[6:])["delta"].get("text", "") for l in raw.splitlines()
                       if l.startswith("data: ") and '"content_block_delta"' in l)
        self.assertEqual(json.loads(text), {"city": "Oslo", "n": 1})
        self.assertIn("message_stop", raw)

    @unittest.skipUnless(_ts.HAVE_JSONSCHEMA, "jsonschema is not installed")
    def test_invalid_answer(self):
        code, reply = self.ask('{"city": "Rome"}', can=False)
        self.assertEqual(code, 502)
        _, raw = self.ask("not json", stream=True)
        self.assertIn("event: error", raw)
        self.assertNotIn("text_delta", raw)

    def test_bad_format_is_400(self):
        self.assertEqual(self.ask("{}", output_format={"type": "json_schema"})[0], 400)
