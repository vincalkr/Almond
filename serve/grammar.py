"""Grammar-constrained sampling (opt-in): a JSON Schema made into a GBNF grammar the engine samples under.

The grammar accepts a superset of what the schema accepts: every schema-valid JSON value (in the token order the model
writes it: the properties in the schema's order) is allowed, and what the grammar cannot say exactly (`pattern`,
`format`, numeric bounds other than small integer ranges, `allOf`, `not`, `uniqueItems`, ...) is left to the validator
that still checks the answer after generation (serve/structured.py).  So the grammar never refuses a valid answer, and
the validator stays the judge.

The engine (src/grammar, today the dense qwen35 engine) reads the grammar from a file: GEN grammar=FILE, and with
thinking on grammar_after=<the </think> token> so the thinking itself is free.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

SPACE = 'space ::= | " " | "\\n"{1,2} [ \\t]{0,20}'
PRIMITIVES = {
    "char": r'char ::= [^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt/] | "u" [0-9a-fA-F]{4})',
    "string": 'string ::= "\\"" char* "\\"" space',
    "integral-part": 'integral-part ::= [0] | [1-9] [0-9]{0,15}',
    "decimal-part": 'decimal-part ::= [0-9]{1,16}',
    "integer": 'integer ::= ("-"? integral-part) space',
    "number": 'number ::= ("-"? integral-part) ("." decimal-part)? ([eE] [-+]? integral-part)? space',
    "boolean": 'boolean ::= ("true" | "false") space',
    "null": 'null ::= "null" space',
    "value": 'value ::= object | array | string | number | boolean | null',
    "object": 'object ::= "{" space ( string ":" space value ("," space string ":" space value)* )? "}" space',
    "array": 'array ::= "[" space ( value ("," space value)* )? "]" space',
}
DEPS = {"string": ["char"], "integer": ["integral-part"], "number": ["integral-part", "decimal-part"],
        "value": ["object", "array", "string", "number", "boolean", "null"], "object": ["string", "value"],
        "array": ["value"]}


def _lit(text: str) -> str:
    """A GBNF string literal for `text`."""
    out = []
    for ch in text:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\x{ord(ch):02X}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _json_lit(value) -> str:
    return _lit(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


class SchemaGrammar:
    """JSON Schema -> GBNF.  `exact` says whether the grammar is the schema's own language (False: a superset)."""

    def __init__(self, schema: dict):
        self.root_schema = schema
        self.rules: dict[str, str] = {}
        self.exact = True
        self.refs: dict[str, str] = {}

    def _prim(self, name: str) -> str:
        if name not in self.rules:
            self.rules[name] = PRIMITIVES[name].split("::=", 1)[1].strip()
            for d in DEPS.get(name, []):
                self._prim(d)
        return name

    def _add(self, base: str, body: str) -> str:
        base = re.sub(r"[^a-zA-Z0-9-]+", "-", base).strip("-") or "r"
        name, i = base, 1
        while name in self.rules and self.rules[name] != body:
            i += 1
            name = f"{base}-{i}"
        self.rules[name] = body
        return name

    def _resolve(self, ref: str):
        node = self.root_schema
        for part in ref.lstrip("#").split("/"):
            if not part:
                continue
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(node, list):
                node = node[int(part)]
            else:
                node = node[part]
        return node

    def visit(self, s, name: str) -> str:
        if s is True or s == {}:
            return self._prim("value")
        if s is False or not isinstance(s, dict):
            self.exact = False
            return self._prim("value")
        if "$ref" in s:
            ref = s["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#"):
                self.exact = False
                return self._prim("value")
            if ref not in self.refs:
                rule = self._add("ref-" + ref.rsplit("/", 1)[-1], "value")   # placeholder: a recursive schema
                self.refs[ref] = rule
                self._prim("value")
                self.rules[rule] = self.visit(self._resolve(ref), rule + "-def")
            if len(s) > 1:
                self.exact = False
            return self.refs[ref]
        known = {"type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems", "enum",
                 "const", "anyOf", "oneOf", "minLength", "maxLength", "minimum", "maximum", "description", "title",
                 "default", "examples", "$schema", "$id", "$defs", "definitions", "$comment", "nullable", "strict"}
        if any(k not in known for k in s):
            self.exact = False   # pattern, format, allOf, not, ...: the validator checks them
        if "const" in s:
            return self._add(name, _json_lit(s["const"]) + " space")
        if "enum" in s and isinstance(s["enum"], list) and s["enum"]:
            return self._add(name, "(" + " | ".join(_json_lit(v) for v in s["enum"]) + ") space")
        for key in ("anyOf", "oneOf"):
            if isinstance(s.get(key), list) and s[key]:
                alts = [self.visit(b, f"{name}-{i}") for i, b in enumerate(s[key])]
                if key == "oneOf":
                    self.exact = False   # "exactly one" is the validator's
                return self._add(name, " | ".join(alts))
        t = s.get("type")
        if isinstance(t, list):
            alts = [self.visit({**s, "type": x}, f"{name}-{x}") for x in t]
            return self._add(name, " | ".join(alts))
        if s.get("nullable") is True and t:
            return self._add(name, self.visit({k: v for k, v in s.items() if k != "nullable"}, name + "-v") + " | null")
        if t is None:
            if "properties" in s:
                t = "object"
            elif "items" in s:
                t = "array"
            else:
                return self._prim("value")
        if t == "object":
            return self._object(s, name)
        if t == "array":
            return self._array(s, name)
        if t == "string":
            lo, hi = s.get("minLength"), s.get("maxLength")
            if lo is None and hi is None:
                return self._prim("string")
            self._prim("char")
            lo = int(lo or 0)
            rep = f"{{{lo},{int(hi)}}}" if hi is not None else f"{{{lo},}}"
            return self._add(name, f'"\\"" char{rep} "\\"" space')
        if t == "integer":
            lo, hi = s.get("minimum"), s.get("maximum")
            if isinstance(lo, int) and isinstance(hi, int) and 0 <= hi - lo <= 256:
                return self._add(name, "(" + " | ".join(_lit(str(v)) for v in range(lo, hi + 1)) + ") space")
            if lo is not None or hi is not None or "exclusiveMinimum" in s or "exclusiveMaximum" in s:
                self.exact = False
            if isinstance(lo, (int, float)) and lo >= 0:   # no sign
                self._prim("integral-part")
                return self._add(name, "integral-part space")
            return self._prim("integer")
        if t == "number":
            if "minimum" in s or "maximum" in s:
                self.exact = False
            return self._prim("number")
        if t == "boolean":
            return self._prim("boolean")
        if t == "null":
            return self._prim("null")
        self.exact = False
        return self._prim("value")

    def _object(self, s: dict, name: str) -> str:
        props = s.get("properties") if isinstance(s.get("properties"), dict) else {}
        required = [k for k in props if k in (s.get("required") or [])]
        if any(k not in props for k in s.get("required") or []):
            self.exact = False
        if not props:
            extra = s.get("additionalProperties")
            if isinstance(extra, dict) and extra:
                self._prim("string")
                v = self.visit(extra, name + "-additional")
                kv = f'string ":" space {v}'
                return self._add(name, f'"{{" space ( {kv} ("," space {kv})* )? "}}" space')
            if extra is False:
                return self._add(name, '"{" space "}" space')
            return self._prim("object")
        if s.get("additionalProperties") not in (None, False):
            self.exact = False   # other keys are allowed: the grammar writes only the named ones
        kv = {}
        for k, v in props.items():
            kv[k] = self._add(f"{name}-{k}-kv", f'{_json_lit(k)} space ":" space {self.visit(v, f"{name}-{k}")}')
        optional = [k for k in props if k not in required]
        # the required keys in the schema's order, then each optional one (in order) or not
        if required:
            body = ' "," space '.join(kv[k] for k in required)
            for k in optional:
                body += f' ("," space {kv[k]})?'
            return self._add(name, f'"{{" space {body} "}}" space')
        # all optional: none, or a first one followed by any of the later ones
        tails = {}
        for i in range(len(optional) - 1, -1, -1):
            rest = " ".join(f'("," space {kv[k]})?' for k in optional[i + 1:])
            tails[i] = f"{kv[optional[i]]} {rest}".strip()
        body = " | ".join(f"( {tails[i]} )" for i in range(len(optional)))
        return self._add(name, f'"{{" space ( {body} )? "}}" space')

    def _array(self, s: dict, name: str) -> str:
        items = s.get("items", True)
        if "prefixItems" in s or isinstance(items, list):
            self.exact = False
            return self._prim("array")
        item = self.visit(items, name + "-item")
        lo = int(s.get("minItems") or 0)
        hi = s.get("maxItems")
        if hi is not None and int(hi) == 0:
            return self._add(name, '"[" space "]" space')
        if hi is None and lo <= 1:
            inner = f'{item} ("," space {item})*'
            return self._add(name, f'"[" space {inner} "]" space' if lo == 1 else f'"[" space ( {inner} )? "]" space')
        more_lo = max(0, lo - 1)
        rep = f"{{{more_lo},{int(hi) - 1}}}" if hi is not None else f"{{{more_lo},}}"
        inner = f'{item} ("," space {item}){rep}'
        return self._add(name, f'"[" space {inner} "]" space' if lo >= 1 else f'"[" space ( {inner} )? "]" space')

    def gbnf(self) -> str:
        top = self.visit(self.root_schema, "answer")
        # leading / trailing blank lines are allowed (the model writes them after </think>), not without end
        lines = [f'root ::= [ \\t\\n]{{0,4}} {top} [\\n]{{0,2}}', SPACE]
        lines += [f"{k} ::= {v}" for k, v in self.rules.items()]
        return "\n".join(lines) + "\n"


def schema_gbnf(schema: dict) -> tuple[str, bool]:
    """-> (GBNF text, exact)."""
    g = SchemaGrammar(schema)
    text = g.gbnf()
    return text, g.exact


def grammar_file(text: str) -> str:
    """The grammar in a file the engine reads (one per distinct grammar, kept: they are small)."""
    d = Path(tempfile.gettempdir()) / f"almond-grammar-{os.getuid()}"
    d.mkdir(mode=0o700, exist_ok=True)
    path = d / (hashlib.sha256(text.encode()).hexdigest()[:32] + ".gbnf")
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(text)
        os.replace(tmp, path)
    return str(path)


def wants_grammar(response_format, req: dict) -> str | None:
    """None: no grammar; "strict": json_schema with strict: true (a grammar where the engine supports one, the
    validator alone elsewhere, as before); "asked": almond_grammar: true (a 400 where the engine cannot)."""
    asked = req.get("almond_grammar")
    if asked is not None and not isinstance(asked, bool):
        raise ValueError("almond_grammar must be boolean")
    if not isinstance(response_format, dict) or response_format.get("type") not in ("json_object", "json_schema"):
        if asked:
            raise ValueError("almond_grammar needs a response_format of type json_object or json_schema")
        return None
    if asked:
        return "asked"
    if asked is False:
        return None
    spec = response_format.get("json_schema")
    if response_format.get("type") == "json_schema" and isinstance(spec, dict) and spec.get("strict") is True:
        return "strict"
    return None


def format_schema(response_format) -> dict:
    if response_format.get("type") == "json_object":
        return {"type": "object"}
    return response_format["json_schema"]["schema"]
