"""serve/test_raw_api.py - /tokenize, /detokenize, /apply-template, /v1/completions and the Batch API (/v1/files,
/v1/batches; serve/batches.py), against the mock engine (no GPU, no pack).

    python -m unittest serve.test_raw_api -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANSWER = "hello world"


class Base(unittest.TestCase):
    batch_dir = None

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, ANSWER, max_context=4096)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        if cls.batch_dir is not None:
            cls.tmp = tempfile.TemporaryDirectory()
            cls.svc.batch_dir = cls.tmp.name
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        if cls.svc.batches is not None:
            cls.svc.batches.stop()
        cls.httpd.shutdown()
        cls.httpd.server_close()
        if cls.batch_dir is not None:
            cls.tmp.cleanup()

    def req(self, method, path, body=None, raw=None, ctype="application/json"):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        r = urllib.request.Request(self.base + path, data=data, method=method,
                                   headers={"Content-Type": ctype} if data is not None else {})
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                text = resp.read()
                return resp.status, (json.loads(text) if resp.headers.get("Content-Type") == "application/json"
                                     else text)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())


class Tokenizer(Base):
    def test_round_trip(self):
        s, b = self.req("POST", "/tokenize", {"content": "abc"})
        self.assertEqual((s, b["tokens"]), (200, self.tok.encode("abc")))
        s, b = self.req("POST", "/detokenize", {"tokens": b["tokens"]})
        self.assertEqual((s, b["content"]), (200, "abc"))

    def test_pieces(self):
        s, b = self.req("POST", "/tokenize", {"content": "ab", "with_pieces": True})
        self.assertEqual([x["piece"] for x in b["tokens"]], ["a", "b"])

    def test_bad_input(self):
        self.assertEqual(self.req("POST", "/tokenize", {"content": 5})[0], 400)
        self.assertEqual(self.req("POST", "/detokenize", {"tokens": ["x"]})[0], 400)

    def test_apply_template(self):
        s, b = self.req("POST", "/apply-template", {"messages": [{"role": "user", "content": "hi"}], "tokens": True})
        self.assertEqual(s, 200)
        self.assertIn("hi", b["prompt"])
        self.assertEqual(b["tokens"], self.tok.encode(b["prompt"], parse_special=True))


class Completions(Base):
    def test_text(self):
        s, b = self.req("POST", "/v1/completions", {"prompt": "once upon", "max_tokens": 100})
        self.assertEqual(s, 200, b)
        self.assertEqual(b["object"], "text_completion")
        self.assertEqual(b["choices"][0]["text"], ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertEqual(b["usage"]["prompt_tokens"], len(self.tok.encode("once upon")))

    def test_token_prompt_and_length(self):
        s, b = self.req("POST", "/v1/completions", {"prompt": self.tok.encode("x"), "max_tokens": 3})
        self.assertEqual((s, b["choices"][0]["text"], b["choices"][0]["finish_reason"]), (200, ANSWER[:3], "length"))

    def test_stream(self):
        r = urllib.request.Request(self.base + "/v1/completions", data=json.dumps(
            {"prompt": "x", "max_tokens": 100, "stream": True}).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=30) as resp:
            events = [line[6:] for line in resp.read().decode().splitlines() if line.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(e) for e in events[:-1]]
        self.assertEqual("".join(c["choices"][0]["text"] for c in chunks), ANSWER)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_refused(self):
        for body in ({"prompt": ["a", "b"]}, {"prompt": "a", "n": 2}, {"prompt": "a", "logprobs": 3},
                     {"prompt": "a", "echo": True}, {"prompt": ""}, {"prompt": "a", "max_tokens": 10 ** 6}):
            self.assertEqual(self.req("POST", "/v1/completions", body)[0], 400, body)


class Logprobs(Base):
    """An engine that reports logprobs (qwen35's LP lines; the mock: -0.25 per token, top N below it)."""

    def setUp(self):
        self.engine.can_logprobs = True

    def tearDown(self):
        self.engine.can_logprobs = False

    def test_chat(self):
        s, b = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                         "logprobs": True, "top_logprobs": 3, "max_tokens": 100})
        self.assertEqual(s, 200, b)
        c = b["choices"][0]["logprobs"]["content"]
        self.assertEqual("".join(x["token"] for x in c if x["token"] != "\x00")[:len(ANSWER)], ANSWER)
        self.assertTrue(all(x["logprob"] == -0.25 and len(x["top_logprobs"]) == 3 for x in c))
        self.assertEqual(c[0]["top_logprobs"][0]["logprob"], -0.25)
        self.assertEqual(bytes(c[0]["bytes"]).decode(), c[0]["token"])

    def test_chat_stream(self):
        r = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(
            {"messages": [{"role": "user", "content": "hi"}], "logprobs": True, "stream": True}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=30) as resp:
            events = [line[6:] for line in resp.read().decode().splitlines() if line.startswith("data: ")]
        chunks = [json.loads(e) for e in events[:-1]]
        lp = [x for c in chunks for x in (c["choices"][0].get("logprobs") or {}).get("content", [])]
        n = len(self.tok.encode(ANSWER)) + 1                 # the answer and the end-of-turn token
        self.assertEqual(len(lp), n)
        self.assertTrue(all(x["top_logprobs"] == [] for x in lp))

    def test_completions(self):
        s, b = self.req("POST", "/v1/completions", {"prompt": "x", "logprobs": 2, "max_tokens": 5})
        self.assertEqual(s, 200, b)
        lp = b["choices"][0]["logprobs"]
        self.assertEqual("".join(lp["tokens"]), ANSWER[:5])
        self.assertEqual(lp["token_logprobs"], [-0.25] * 5)
        self.assertEqual(lp["text_offset"], [0, 1, 2, 3, 4])
        self.assertTrue(all(len(t) <= 2 for t in lp["top_logprobs"]))

    def test_without_is_unchanged(self):
        s, b = self.req("POST", "/v1/completions", {"prompt": "x", "max_tokens": 5})
        self.assertIsNone(b["choices"][0]["logprobs"])
        s, b = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertNotIn("logprobs", b["choices"][0])

    def test_bad(self):
        for path, body in (("/v1/completions", {"prompt": "x", "logprobs": 21}),
                           ("/v1/completions", {"prompt": "x", "logprobs": True}),
                           ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                     "top_logprobs": 2}),
                           ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                     "logprobs": True, "top_logprobs": 21})):
            self.assertEqual(self.req("POST", path, body)[0], 400, body)

    def test_refused_without_engine_support(self):
        self.engine.can_logprobs = False
        s, b = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                         "logprobs": True})
        self.assertEqual(s, 400)
        self.assertIn("qwen35", b["error"]["message"])

    def test_engine_key(self):
        from serve.server import AlmondEngine, parse_lp_line
        self.assertEqual(AlmondEngine.sampling_keys({"_lp_sink": [], "_lp_n": 4}), " logprobs=4")
        self.assertEqual(AlmondEngine.sampling_keys({"logprobs": True}), "")   # a client's key alone sends nothing
        self.assertEqual(parse_lp_line("LP -0.5 12:-0.5 7:-1.25"), (-0.5, [(12, -0.5), (7, -1.25)]))


class BatchesOff(Base):
    def test_off(self):
        self.assertEqual(self.req("GET", "/v1/batches")[0], 501)
        self.assertEqual(self.req("POST", "/v1/files", raw=b"{}", ctype="application/jsonl")[0], 501)


class Batches(Base):
    batch_dir = True

    def upload(self, lines):
        data = "".join(json.dumps(x) + "\n" for x in lines).encode()
        boundary = "XyZ123"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n"
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"in.jsonl\"\r\n"
                f"Content-Type: application/jsonl\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
        s, meta = self.req("POST", "/v1/files", raw=body, ctype=f"multipart/form-data; boundary={boundary}")
        self.assertEqual(s, 200, meta)
        self.assertEqual((meta["filename"], meta["bytes"]), ("in.jsonl", len(data)))
        return meta["id"]

    def wait(self, bid):
        for _ in range(200):
            s, b = self.req("GET", f"/v1/batches/{bid}")
            if b["status"] in ("completed", "failed", "cancelled"):
                return b
            time.sleep(0.05)
        self.fail(f"batch {bid} did not end: {b}")

    def test_chat_batch(self):
        lines = [{"custom_id": f"r{i}", "method": "POST", "url": "/v1/chat/completions",
                  "body": {"model": "m", "messages": [{"role": "user", "content": f"q{i}"}], "max_tokens": 100}}
                 for i in range(3)]
        lines.append({"custom_id": "bad", "method": "POST", "url": "/v1/chat/completions",
                      "body": {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 10 ** 6}})
        fid = self.upload(lines)
        s, b = self.req("POST", "/v1/batches", {"input_file_id": fid, "endpoint": "/v1/chat/completions",
                                                "completion_window": "24h"})
        self.assertEqual((s, b["status"]), (200, "validating"))
        b = self.wait(b["id"])
        self.assertEqual(b["status"], "completed")
        self.assertEqual(b["request_counts"], {"total": 4, "completed": 3, "failed": 1})
        s, out = self.req("GET", f"/v1/files/{b['output_file_id']}/content")
        rows = [json.loads(x) for x in out.decode().splitlines()]
        self.assertEqual(sorted(r["custom_id"] for r in rows), ["r0", "r1", "r2"])
        self.assertTrue(all(r["response"]["status_code"] == 200 for r in rows))
        msg = rows[0]["response"]["body"]["choices"][0]["message"]   # (the mock never closes the thinking)
        self.assertIn(ANSWER, (msg.get("content") or "") + (msg.get("reasoning_content") or ""))
        s, err = self.req("GET", f"/v1/files/{b['error_file_id']}/content")
        e = json.loads(err.decode().splitlines()[0])
        self.assertEqual((e["custom_id"], e["error"]["code"]), ("bad", "400"))
        ids = [x["id"] for x in self.req("GET", "/v1/batches")[1]["data"]]
        self.assertIn(b["id"], ids)

    def test_invalid_file(self):
        s, meta = self.req("POST", "/v1/files?filename=x.jsonl", raw=b"not json\n", ctype="application/jsonl")
        self.assertEqual(s, 200)
        s, b = self.req("POST", "/v1/batches", {"input_file_id": meta["id"], "endpoint": "/v1/chat/completions"})
        self.assertEqual(s, 400)
        self.assertIn("line 1", b["error"]["message"])
        self.assertEqual(self.req("POST", "/v1/batches", {"input_file_id": meta["id"], "endpoint": "/nope"})[0], 400)
        self.assertEqual(self.req("GET", "/v1/batches/batch-000000000000000000000000")[0], 404)
        self.assertEqual(self.req("GET", "/v1/files/../../etc")[0], 404)

    def test_delete_file(self):
        s, meta = self.req("POST", "/v1/files", raw=b'{"custom_id":"a","body":{}}\n', ctype="application/jsonl")
        self.assertEqual(self.req("DELETE", f"/v1/files/{meta['id']}")[1]["deleted"], True)
        self.assertEqual(self.req("GET", f"/v1/files/{meta['id']}")[0], 404)


if __name__ == "__main__":
    unittest.main()
