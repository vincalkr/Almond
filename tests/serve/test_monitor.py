"""Request inspection through HTTP; no native model or GPU is required."""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, MockEngine, Service, serve


class ReloadableEngine(MockEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.running, self.unloaded = True, False

    def alive(self):
        return self.running

    def unload(self):
        self.running, self.unloaded = False, True

    def restart(self):
        self.running, self.unloaded = True, False


class MonitorOff(unittest.TestCase):
    """#332 is opt-in: by default no prompt or answer is kept, and the monitor's endpoints do not exist."""

    def test_off_by_default(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "Hello.", max_context=4096), tok,
                      ChatTemplate((Path(__file__).resolve().parents[2] / "serve" / "chat_template.jinja")))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"messages": [{"role": "user", "content": "secret"}]}).encode())
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(r.status, 200)
            self.assertEqual(len(svc.api_requests), 0)
            for path in ("/api/requests", "/api-monitor"):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(base + path, timeout=10)
                self.assertEqual(e.exception.code, 404, path)
                e.exception.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


class Monitor(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = ReloadableEngine(self.tok, "Thought.</think>\nHello <script>alert(1)</script>.", max_context=16384)
        self.svc = Service(self.engine, self.tok, ChatTemplate((Path(__file__).resolve().parents[2] / "serve" / "chat_template.jinja")))
        self.svc.api_monitor = True                       # opt-in ("api_monitor": true / --api-monitor)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read().decode()
            return response.status, json.loads(raw) if "application/json" in response.headers.get("Content-Type", "") else raw

    def chat(self, api="openai", **kwargs):
        # Anthropic thinks only when asked (#278): "thinking" there, reasoning_effort for OpenAI
        think = {"thinking": {"type": "enabled", "budget_tokens": 1024}} if api == "anthropic" else             {"reasoning_effort": "low"}
        return self.request("/v1/messages" if api == "anthropic" else "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "Say hello."}],
                             "max_tokens": 256, **think, **kwargs})

    def latest(self):
        summary = self.request("/api/requests")[1]["requests"][0]
        return self.request("/api/requests?id=" + summary["id"])[1]

    def test_output_and_reasoning_for_both_dialects_and_stream_modes(self):
        for api in ("openai", "anthropic"):
            for stream in (False, True):
                with self.subTest(api=api, stream=stream):
                    code, reply = self.chat(api, stream=stream)
                    self.assertEqual(code, 200)
                    record = self.latest()
                    self.assertEqual(record["state"], "completed")
                    self.assertEqual(record["http_status"], 200)
                    self.assertIn("Say hello.", record["input"])
                    self.assertIn("<script>alert(1)</script>", record["output"])
                    self.assertIn("Thought.", record["reasoning"])
                    self.assertGreater(record["usage"].get("completion_tokens", record["usage"].get("output_tokens", 0)), 0)
                    self.assertGreaterEqual(record["wallclock_s"], record["first_token_s"])
                    self.assertNotIn("_clock", record)
                    if not stream:
                        self.assertEqual(json.loads(record["response"]), reply)
                    else:
                        self.assertNotIn("response", record)

    def test_error_and_engine_death_are_not_successes(self):
        self.assertEqual(self.chat(max_tokens=20000)[0], 400)
        self.assertEqual(self.latest()["state"], "error")
        for api in ("openai", "anthropic"):
            for stream in (False, True):
                with self.subTest(api=api, stream=stream), mock.patch.object(self.engine, "generate", side_effect=EngineDied("stopped")):
                    self.chat(api, stream=stream)
                    record = self.latest()
                    self.assertEqual(record["state"], "error")
                    self.assertIn("stopped", record["error"]["message"])
                    self.assertEqual(record["output"], "")
                    self.assertNotIn("timings", record)

    def test_history_is_authorized_and_does_not_capture_headers(self):
        self.svc.api_key = "secret"
        auth = {"Authorization": "Bearer secret"}
        self.assertEqual(self.request("/api/requests")[0], 401)
        self.assertEqual(self.request("/api/requests?id=missing")[0], 401)
        self.assertEqual(len(self.svc.api_requests), 0)
        self.assertEqual(self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, auth)[0], 200)
        summary = self.request("/api/requests", headers=auth)[1]["requests"][0]
        self.assertNotIn("input", summary)
        self.assertNotIn("output", summary)
        self.assertEqual(self.request("/api/requests?id=" + summary["id"])[0], 401)
        detail = self.request("/api/requests?id=" + summary["id"], headers=auth)[1]
        self.assertNotIn("secret", json.dumps(detail))

    def test_capture_is_bounded_and_eviction_returns_404(self):
        huge = "x" * 262200
        first = self.svc.begin_request("/v1/chat/completions", {"messages": [{"content": huge}]})
        self.assertEqual(len(first["input"]), 262144)
        self.assertTrue(first["input_truncated"])
        for _ in range(100):
            self.svc.begin_request("/v1/chat/completions", {"messages": []})
        self.assertEqual(len(self.request("/api/requests")[1]["requests"]), 100)
        self.assertEqual(self.request("/api/requests?id=" + first["id"])[0], 404)
        # Exercise output capture without making a mock engine emit 262K tokens.
        handler = object.__new__(self.httpd.RequestHandlerClass)
        handler.record = self.svc.api_requests[-1]
        chunk = {"choices": [{"delta": {"content": huge, "reasoning_content": huge}}]}
        list(handler._capture((item for item in [chunk]), "openai"))
        for field in ("output", "reasoning"):
            self.assertEqual(len(handler.record[field]), 262144)
            self.assertTrue(handler.record[field + "_truncated"])

    def test_queue_wait_and_loading_are_attributed_separately(self):
        self.engine.unload()
        entered, release = threading.Event(), threading.Event()
        original = self.engine.restart
        def restart():
            entered.set()
            self.assertTrue(release.wait(5))
            original()
        with mock.patch.object(self.engine, "restart", side_effect=restart), ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.chat)
            self.assertTrue(entered.wait(5))
            second = pool.submit(self.chat)
            deadline = time.monotonic() + 5
            while len(self.svc.api_requests) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(self.svc.api_requests), 2)
            history = self.request("/api/requests")[1]
            self.assertEqual({r["state"] for r in history["requests"]}, {"queued", "loading"})
            self.assertFalse(history["loaded"])
            self.assertTrue(history["auto_load"])
            time.sleep(0.03)
            release.set()
            self.assertEqual(first.result()[0], 200)
            self.assertEqual(second.result()[0], 200)
        records = list(self.svc.api_requests)
        self.assertGreater(records[0]["load_s"], 0.02)
        self.assertGreater(records[1]["queue_s"], 0.02)
        self.assertLess(records[1]["load_s"], records[0]["load_s"])
        self.assertTrue(all(r["state"] == "completed" for r in records))

    def test_no_web_page(self):
        for path in ("/api-monitor", "/web/monitor.js", "/fonts/x.woff2"):
            self.assertEqual(self.request(path)[0], 404, path)


class ConversationTokens(unittest.TestCase):
    """./almond's own counts: what this conversation asked, what the conversation cache gave back, what it wrote
    (the status bar's item and /tokens).  The CLI module, loaded as the /stats test above does."""

    def cli(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("almond_cli", Path(__file__).parents[2] / "tools/cli/almond_cli.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        return cli

    def test_the_running_counts(self):
        cli = self.cli()
        c = cli.Chat.__new__(cli.Chat)
        c.usage, c.ctx_used = cli.usage_new(), 191204
        c.model = {"id": "m", "max_context": 262144}
        self.assertEqual(c.usage_line(), "")             # nothing asked yet: the bar shows no item
        c.count({"prompt_tokens": 6_000_100, "completion_tokens": 270_010},
                {"cache_n": 5_900_000, "prompt_ms": 2000.0, "predicted_ms": 12_000.0})
        c.count({"prompt_tokens": 100, "completion_tokens": 10}, {})     # a server that says nothing about the cache
        self.assertEqual(c.usage["requests"], 2)
        self.assertEqual((c.usage["cached"], c.usage["read"]), (5_900_000, 100_200))
        self.assertEqual(c.usage["output"], 270_020)
        self.assertEqual(c.usage_line(), "cache hit 98%, reused 5.9M")

    def test_tokens_text(self):
        cli = self.cli()
        c = cli.Chat.__new__(cli.Chat)
        c.usage, c.ctx_used, c.messages = cli.usage_new(), 191204, [{"role": "user", "content": "c"}]
        c.model = {"id": "m", "max_context": 262144}
        c.count({"prompt_tokens": 6_000_100, "completion_tokens": 270_010},
                {"cache_n": 5_900_000, "prompt_ms": 2000.0, "predicted_ms": 12_000.0})
        class Api:
            def get(self, path, timeout=None):
                return {"totals": {"requests": 3, "prompt_tokens": 30_000, "reused": 27_000,
                                   "output_tokens": 1_500, "decode_ms": 75_000},
                        "requests": [{"prompt_tokens": 97_356, "reused": 95_473, "output_tokens": 423,
                                      "decode_tok_s": 74.4}]}
        c.api = Api()
        text = c.tokens_text()
        self.assertEqual(c.usage_line(), "cache hit 98%, reused 5.9M")   # the bar: only these two
        for want in ("requests", "prompt", "from the cache", "written",           # the table's header
                     "this conversation", "5,900,000 (98%)", "270,010",
                     "the last request", "97,356", "95,473 (98%)", "74.4",
                     "the server", "27,000 (90%)", "20.0",
                     "191,204 of 262,144 tokens in use (73%)"):
            self.assertIn(want, text)

        class Down:                                                  # the server not answering: the conversation only
            def get(self, path, timeout=None):
                raise OSError("no server")
        c.api = Down()
        self.assertNotIn("since it started", c.tokens_text())


class ConversationCacheCard(unittest.TestCase):
    """#596: /metrics' "conversation_cache": the parked conversations from the engine's log lines, the budget and
    slots from its INFO line, and how much of the prompts the cache gave back."""

    PARK = ("almond serve: conversation cache: parked 5000 tokens in 12.0 ms; parked=1 bytes=104857600 evictions=0 "
            "snapshot_bytes=104857600 reused_kv_bytes=0\n")
    RESTORE = "almond serve: conversation cache: restored 4000 tokens (exact) in 30.0 ms; parked=2 bytes=209715200\n"

    def test_the_log(self):
        from serve.server import ConvCacheLog
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "almond.log"
            log.write_text("an earlier run\n" + self.PARK, encoding="utf-8")
            start = log.stat().st_size                 # this run starts here: the earlier run's park is not counted
            c = ConvCacheLog()
            self.assertEqual(c.poll(str(log), start)["parked"], 0)
            with open(log, "a", encoding="utf-8") as f:
                f.write("almond serve: something else\n" + self.PARK + self.RESTORE + "almond serve: conversation ca")
            st = c.poll(str(log), start)
            self.assertEqual((st["parked"], st["bytes"], st["parks"], st["restores"]), (2, 209715200, 1, 1))
            self.assertEqual((st["last_event"], st["last_tokens"]), ("restored", 4000))
            with open(log, "a", encoding="utf-8") as f:   # the cut line is read once it is whole
                f.write("che: dropped 1 superseded copy of this conversation; parked=1\n")
            self.assertEqual(c.poll(str(log), start)["parked"], 1)
            self.assertEqual(c.poll(str(log), log.stat().st_size)["parked"], 0)   # the engine started again
            self.assertEqual(c.poll(None, None)["parked"], 0)

    def test_metrics(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Thought.</think>\nHello.", max_context=4096)
        engine.info = {"conversation_cache_mib": 8192, "conversation_cache_slots": 4}
        svc = Service(engine, tok, ChatTemplate((Path(__file__).resolve().parents[2] / "serve" / "chat_template.jinja")))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                c = json.loads(r.read())["conversation_cache"]
            self.assertEqual((c["enabled"], c["budget_mib"], c["slots"], c["parked"], c["requests"]),
                             (True, 8192, 4, 0, 0))
            req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode())
            with urllib.request.urlopen(req, timeout=10) as r:
                r.read()
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                c = json.loads(r.read())["conversation_cache"]
            self.assertEqual(c["requests"], 1)
            self.assertGreater(c["last_prompt"], 0)
            engine.info = {}
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                self.assertFalse(json.loads(r.read())["conversation_cache"]["enabled"])   # off: the reuse lines only
        finally:
            httpd.shutdown()
            httpd.server_close()

    DISK_SAVE = ("almond serve: conversation disk: saved 30000 tokens in 4.2 ms; records=2 bytes=120000000 "
                 "budget=34359738368 dir=/data/conv cache\n")

    def test_the_disk_and_clear_lines(self):
        from serve.server import ConvCacheLog
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "almond.log"
            log.write_text("", encoding="utf-8")
            c = ConvCacheLog()
            self.assertFalse(c.poll(str(log), 0)["disk"]["enabled"])
            with open(log, "a", encoding="utf-8") as f:
                f.write("almond serve: conversation disk: loaded 0 tokens in 0.0 ms; records=1 bytes=60000000 "
                        "budget=34359738368 dir=/data/conv cache\n" + self.PARK + self.DISK_SAVE +
                        "almond serve: conversation disk: restored 30000 tokens in 812.5 ms; records=2 bytes=120000000 "
                        "budget=34359738368 dir=/data/conv cache\n")
            st = c.poll(str(log), 0)
            dk = st["disk"]
            self.assertEqual((dk["enabled"], dk["records"], dk["bytes"], dk["budget"], dk["dir"]),
                             (True, 2, 120000000, 34359738368, "/data/conv cache"))    # a folder name with a space
            self.assertEqual((dk["saves"], dk["restores"], dk["last_event"], dk["last_tokens"]), (1, 1, "restored", 30000))
            with open(log, "a", encoding="utf-8") as f:
                f.write("almond serve: conversation cache: cleared 3 tokens; parked=0 bytes=0 evictions=0\n"
                        "almond serve: conversation disk: cleared 2 tokens in 3.0 ms; records=0 bytes=0 "
                        "budget=34359738368 dir=/data/conv cache\n")
            st = c.poll(str(log), 0)
            self.assertEqual((st["parked"], st["bytes"], st["last_event"]), (0, 0, "cleared"))
            self.assertEqual((st["disk"]["records"], st["disk"]["bytes"], st["disk"]["last_event"]), (0, 0, "cleared"))

    def test_restores_reach_the_server_window(self):
        import contextlib
        import io
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "almond.log"
            log.write_text(self.PARK +
                           "almond serve: conversation disk: restored 25700 tokens in 51.1 ms; records=1 bytes=1 "
                           "budget=2 dir=/x\n"
                           "almond serve: conversation cache: restored 230 tokens (pool, partial) in 1.9 ms; parked=3 "
                           "bytes=25139404\n", encoding="utf-8")
            tok = ByteTokenizer()
            engine = MockEngine(tok, "Hello.", max_context=4096)
            engine.log_path, engine.log_start = str(log), 0
            svc = Service(engine, tok, ChatTemplate((Path(__file__).resolve().parents[2] / "serve" / "chat_template.jinja")))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                svc.report_restores("high")
                svc.report_restores("high")            # shown once
            self.assertEqual(out.getvalue().splitlines(), [
                "[high] conversation restored from disk: 25,700 tokens in 51 ms",
                "[high] conversation restored from RAM pool: 230 tokens (partial) in 2 ms"])

    def test_clear_with_the_engine_not_loaded(self):
        # the engine is not running: the server deletes the saved conversations itself (only the rec-* folders)
        import tempfile
        from serve.server import clear_conversation_disk, conversation_disk_dir
        with tempfile.TemporaryDirectory() as d:
            for name in ("rec-1-1", "rec-2-2"):
                (Path(d) / name).mkdir()
                (Path(d) / name / "meta.txt").write_text("x")
            (Path(d) / "notes.txt").write_text("keep")
            self.assertEqual(conversation_disk_dir(["-m", "x", "--conversation-disk", "conv"], d), str(Path(d) / "conv"))
            self.assertIsNone(conversation_disk_dir(["-m", "x"], d))
            self.assertEqual(clear_conversation_disk(d), 2)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["notes.txt"])
            self.assertEqual(clear_conversation_disk(str(Path(d) / "missing")), 0)

    def test_the_clear_endpoint(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Hello.", max_context=4096)
        svc = Service(engine, tok, ChatTemplate((Path(__file__).resolve().parents[2] / "serve" / "chat_template.jinja")))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            req = urllib.request.Request(base + "/conversation-cache/clear", data=b"{}", method="POST",
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(json.loads(r.read())["status"], "cleared")
            form = urllib.request.Request(base + "/conversation-cache/clear", data=b"x=1", method="POST",
                                          headers={"Content-Type": "application/x-www-form-urlencoded"})
            with self.assertRaises(urllib.error.HTTPError) as cm:   # a plain form from another site cannot clear
                urllib.request.urlopen(form, timeout=10)
            self.assertEqual(cm.exception.code, 415)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_the_cli_shows_it(self):
        # no web page: ./almond's /stats and --monitor draw /metrics, the conversation cache among it
        import importlib.util
        spec = importlib.util.spec_from_file_location("almond_cli", Path(__file__).parents[2] / "tools/cli/almond_cli.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        m = {"live": {"state": "idle"}, "engine": {"model": "m", "max_context": 4096, "expert_slots": 12},
             "hardware": {"gpus": [{"index": 0, "util": 50, "mem_used": 2e9, "temp": 40}], "cpu": 10, "ram_used": 1e9,
                          "ram_total": 2e9},
             "conversation_cache": {"requests": 3, "requests_reused": 2, "reused_tokens": 900, "enabled": True,
                                    "parked": 1, "slots": 4},
             "requests": [{"time": 0, "finish": "stop", "prompt_tokens": 10, "reused": 5, "output_tokens": 7,
                           "decode_tok_s": 20.0, "hit_rate": 0.5, "duration_s": 1.0}],
             "totals": {"requests": 3, "prompt_tokens": 30, "reused": 5, "output_tokens": 21, "decode_ms": 1000}}
        text = cli.monitor_text(m)
        for want in ("2 of 3 requests reused", "1 / 4 parked", "GPU 0", "12 in VRAM", "50%", "20.0"):
            self.assertIn(want, text)


if __name__ == "__main__":
    unittest.main()
