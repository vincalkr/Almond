"""serve/test_embed.py - POST /v1/embeddings (serve/embed.py): off by default, the refusals, and real vectors when
EmbeddingGemma 2 and llama-server are there (sizes, normalization, Matryoshka cut, base64, a query nearer its answer).

    python -m unittest serve.test_embed -v
"""
from __future__ import annotations

import base64
import json
import math
import struct
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import embed  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def server(embedder):
    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "x", max_context=4096), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
    svc.embedder = embedder
    httpd = serve(svc, port=0)
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def post(base, body):
    r = urllib.request.Request(base + "/v1/embeddings", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=300) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read())


class Off(unittest.TestCase):
    def test_off(self):
        httpd, base = server(None)
        try:
            self.assertEqual(post(base, {"input": "ciao"})[0], 501)
        finally:
            httpd.shutdown()
            httpd.server_close()


@unittest.skipUnless(embed.available(), "EmbeddingGemma 2 or llama-server is not there (local/fetch.sh embedding)")
class Real(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.emb = embed.Embedder(threads=8)
        cls.httpd, cls.base = server(cls.emb)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.emb.stop()

    def test_vectors(self):
        s, b = post(self.base, {"model": "text-embedding-3-small", "input": ["uno", "due"]})
        self.assertEqual(s, 200, b)
        self.assertEqual([d["index"] for d in b["data"]], [0, 1])
        v = b["data"][0]["embedding"]
        self.assertEqual(len(v), 768)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in v)), 1.0, places=4)
        self.assertGreater(b["usage"]["prompt_tokens"], 0)

    def test_dimensions_and_base64(self):
        s, b = post(self.base, {"input": "ciao", "dimensions": 256, "encoding_format": "base64"})
        raw = base64.b64decode(b["data"][0]["embedding"])
        v = struct.unpack(f"<{len(raw) // 4}f", raw)
        self.assertEqual(len(v), 256)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in v)), 1.0, places=4)

    def test_query_nearer_its_answer(self):
        q = post(self.base, {"input": "quanta memoria ha la scheda video?", "almond_task": "query"})[1]
        d = post(self.base, {"input": ["The RX 7900 XTX has 24 GB of VRAM.", "Bread is made of flour and water."],
                             "almond_task": "document"})[1]
        qv = q["data"][0]["embedding"]
        sims = [sum(a * b for a, b in zip(qv, x["embedding"])) for x in d["data"]]
        self.assertGreater(sims[0], sims[1])

    def test_refused(self):
        for body in ({"input": []}, {"input": [1, 2]}, {"input": "a", "dimensions": 300},
                     {"input": "a", "almond_task": "x"}, {"input": "a", "encoding_format": "hex"}):
            self.assertEqual(post(self.base, body)[0], 400, body)


if __name__ == "__main__":
    unittest.main()
