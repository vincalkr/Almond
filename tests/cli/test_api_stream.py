#!/usr/bin/env python3
"""Unit tests for SSE error handling in almond_cli.Api.stream."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools" / "cli")))
import almond_cli as cli  # noqa: E402


class _FakeResponse:
    def __init__(self, lines: list[bytes], status: int = 200):
        self._lines = lines
        self.status = status

    def __iter__(self):
        return iter(self._lines)

    def read(self):
        return b""


class _FakeConn:
    def __init__(self, resp: _FakeResponse):
        self._resp = resp

    def request(self, *args, **kwargs):
        pass

    def getresponse(self):
        return self._resp


class TestApiStreamErrors(unittest.TestCase):
    def test_stream_raises_on_sse_error_event(self):
        err_ev = {"error": {"type": "server_error", "message": "expert cache not back yet"}}
        resp = _FakeResponse([
            b"data: " + json.dumps(err_ev).encode() + b"\n\n",
            b"data: [DONE]\n\n",
        ])
        api = cli.Api("http://127.0.0.1:8150", "")
        with patch.object(api, "_conn", return_value=_FakeConn(resp)):
            with self.assertRaises(RuntimeError) as ctx:
                list(api.stream({"model": "x"}))
        self.assertIn("expert cache not back yet", str(ctx.exception))

    def test_stream_raises_on_empty_stream(self):
        resp = _FakeResponse([b"data: [DONE]\n\n"])
        api = cli.Api("http://127.0.0.1:8150", "")
        with patch.object(api, "_conn", return_value=_FakeConn(resp)):
            with self.assertRaises(RuntimeError) as ctx:
                list(api.stream({"model": "x"}))
        self.assertIn("empty response", str(ctx.exception))

    def test_stream_yields_normal_chunks(self):
        ev1 = {"choices": [{"delta": {"content": "hello"}, "finish_reason": None}]}
        ev2 = {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}
        resp = _FakeResponse([
            b"data: " + json.dumps(ev1).encode() + b"\n\n",
            b"data: " + json.dumps(ev2).encode() + b"\n\n",
            b"data: [DONE]\n\n",
        ])
        api = cli.Api("http://127.0.0.1:8150", "")
        with patch.object(api, "_conn", return_value=_FakeConn(resp)):
            out = list(api.stream({"model": "x"}))
        self.assertEqual(out[0], ("content", "hello"))
        self.assertEqual(out[1][0], "end")
        self.assertEqual(out[1][1]["finish"], "stop")


if __name__ == "__main__":
    unittest.main()
