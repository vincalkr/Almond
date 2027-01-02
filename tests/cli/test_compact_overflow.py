"""Unit tests for compaction overflow recovery in tools/cli/almond_cli.py."""
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import tools.cli.almond_cli as cli


class _FakeApi:
    """Fake streaming API that enforces a strict max_context budget on compaction and replies."""

    def __init__(self, max_tokens: int, img_tokens: int = 2000, chars_per_tok: float = 3.0):
        self.max_tokens = max_tokens
        self.img_tokens = img_tokens
        self.chars_per_tok = chars_per_tok
        self.calls: list[dict] = []
        self.live = mock.MagicMock()

    def _count(self, body: dict) -> int:
        n = 0
        for m in body.get("messages") or []:
            c = m.get("content")
            if isinstance(c, list):
                for p in c:
                    if isinstance(p, dict) and p.get("type") == "image_url":
                        n += self.img_tokens
                    elif isinstance(p, dict):
                        n += int(len(str(p.get("text") or "")) / self.chars_per_tok) + 1
            else:
                n += int(len(str(c or "")) / self.chars_per_tok) + 1
        return n

    def stream(self, body: dict):
        self.calls.append(body)
        prompt_tok = self._count(body)
        if prompt_tok >= self.max_tokens:
            raise RuntimeError(
                f"400 invalid request: prompt ({prompt_tok} tokens) leaves no room to answer "
                f"in the context ({self.max_tokens}); requests are never truncated"
            )
        yield "content", "Summary of prior conversation."
        yield "end", {
            "finish": "stop",
            "usage": {"prompt_tokens": prompt_tok, "completion_tokens": 12},
            "timings": {},
        }


class TestCompactOverflowRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.chats_patch = mock.patch.object(cli, "CHATS", Path(self.tmp.name))
        self.chats_patch.start()
        self.say_patch = mock.patch.object(cli, "say", lambda *a, **k: None)
        self.say_patch.start()

    def tearDown(self):
        self.say_patch.stop()
        self.chats_patch.stop()
        self.tmp.cleanup()

    def _make_chat(self, api: _FakeApi, max_ctx: int) -> cli.Chat:
        args = SimpleNamespace(
            system=None, hide_thinking=False, think_lines=0,
            temp=None, top_p=None, top_k=None, min_p=None,
            repeat_penalty=None, presence_penalty=None, seed=None, max_tokens=None,
            no_web=True, gui_use=False, tools=None, agents_md=False,
            yes=False, allow_tmp=True, agent=False, long_task=False,
            orch=False, planner=None, executor=None, planner_think=None,
            executor_think=None, orch_auto=False, orch_review=None, orch_rounds=None,
        )
        c = cli.Chat(api, args)
        c.agent = None
        c.model = {"id": "mistral-5-flash", "max_context": max_ctx}
        c.bar = mock.MagicMock()
        c.bar.on = False
        return c

    def test_proactive_image_strip_recovers_overflowed_chat(self):
        """A chat at 100% context with screenshots compacts by omitting images from the summary input."""
        api = _FakeApi(max_tokens=16000, img_tokens=2000, chars_per_tok=3.0)
        chat = self._make_chat(api, max_ctx=16000)
        for i in range(6):
            chat.messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Check screenshot {i} " + ("x" * 1500)},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                ],
            })
            chat.messages.append({"role": "assistant", "content": f"Checked screenshot {i}."})
        chat.ctx_used = 15990  # simulates 262126/262144 full-context deadlock

        ok = chat.compact("context full")
        self.assertTrue(ok)
        self.assertEqual(len(api.calls), 1)
        # Images must have been stripped from the compaction request payload
        sent_msgs = api.calls[0]["messages"]
        self.assertTrue(all(not isinstance(m.get("content"), list) for m in sent_msgs))
        # Summary replaced old turns and original full history was backed up
        self.assertTrue(cli.is_compact_notes(chat.messages[0]))
        self.assertTrue(list((Path(self.tmp.name) / "compacted").glob("*.json")))

    def test_retry_shrink_on_400_overflow_with_tool_and_text_history(self):
        """Even if ctx_used was stale/underestimated and the first /compact hits 400, it shrinks and succeeds."""
        api = _FakeApi(max_tokens=8000, img_tokens=2000, chars_per_tok=3.0)
        chat = self._make_chat(api, max_ctx=8000)
        for i in range(12):
            chat.messages.append({"role": "user", "content": f"Step {i}: " + ("alpha " * 300)})
            chat.messages.append({
                "role": "assistant",
                "content": f"Running step {i}",
                "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
            })
            chat.messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": "output " * 500})
            chat.messages.append({"role": "assistant", "content": f"Done step {i}."})
        # Deliberately stale low ctx_used so proactive check doesn't shrink enough before server rejects
        chat.ctx_used = 100

        ok = chat.compact("asked by the user")
        self.assertTrue(ok)
        self.assertGreaterEqual(len(api.calls), 2)
        # Ensure no orphaned tool message at the start of any compaction request
        for call in api.calls:
            non_sys = [m for m in call["messages"] if m.get("role") != "system"]
            self.assertNotEqual(non_sys[0].get("role"), "tool")
        self.assertTrue(cli.is_compact_notes(chat.messages[0]))

    def test_ask_once_recovers_from_unexpected_400_overflow(self):
        """If reply() hits 400 context overflow directly, ask_once() compacts and retries once."""
        api = _FakeApi(max_tokens=6000, img_tokens=2000, chars_per_tok=3.0)
        chat = self._make_chat(api, max_ctx=6000)
        for i in range(10):
            chat.messages.append({"role": "user", "content": f"Turn {i}: " + ("hello " * 350)})
            chat.messages.append({"role": "assistant", "content": f"Reply {i}: " + ("world " * 350)})
        chat.ctx_used = 0  # bypass pre-turn should_compact()

        ok = chat.ask_once("continue work", out=io.StringIO())
        self.assertTrue(ok)
        self.assertTrue(cli.is_compact_notes(chat.messages[0]))
        self.assertEqual(chat.messages[-1]["role"], "assistant")

    def test_overflow_error_helpers(self):
        err = RuntimeError("400 invalid request: prompt (262441 tokens) leaves no room to answer in the context (262144)")
        self.assertTrue(cli._is_ctx_overflow_error(err))
        self.assertEqual(cli._parse_overflow_tokens(str(err)), (262441, 262144))
        self.assertFalse(cli._is_ctx_overflow_error(RuntimeError("500 internal server error")))

    def test_hard_compact_counts_pending_view_image_tokens(self):
        """A pending view_image screenshot near max_context triggers hard compaction before appending."""
        api = _FakeApi(max_tokens=262144)
        chat = self._make_chat(api, max_ctx=262144)
        chat.ctx_used = 257000  # 5144 free: without image estimate, hard=True (<=4096) would stay False
        self.assertFalse(chat.should_compact(50, hard=True))
        # Adding 1 pending image (~2200+ tokens) pushes remaining room below 4096 -> triggers hard compact
        img_est = max(2200, int(cli.IMAGE_CHARS * chat.token_rate() + 1))
        self.assertTrue(chat.should_compact(50 + img_est, hard=True))

    def test_compact_gui_hook_skips_stdout_render(self):
        """Under a non-TTY GUI hook (echo_stdout=False), compact() must not write to sys.stdout."""
        api = _FakeApi(max_tokens=16000)
        chat = self._make_chat(api, max_ctx=16000)
        chat.messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "World"},
        ]
        chat.bar.write.side_effect = BrokenPipeError("stdout pipe closed in Tauri bridge")
        hook = mock.MagicMock()
        hook.echo_stdout = False
        prev_hook = cli.UI_HOOK[0]
        cli.UI_HOOK[0] = hook
        try:
            ok = chat.compact("gui compact")
        finally:
            cli.UI_HOOK[0] = prev_hook
        self.assertTrue(ok)
        chat.bar.write.assert_not_called()
        hook.on_compact_start.assert_called_once()
        hook.on_stream_delta.assert_any_call("content", "Summary of prior conversation.")
        hook.on_compact_end.assert_called_once()
        self.assertTrue(hook.on_compact_end.call_args.args[0])

    def test_compact_closes_live_socket_on_stream_error(self):
        """If streaming fails mid-compaction, compact() closes api.live so the server cancels generation."""
        api = _FakeApi(max_tokens=16000)

        def _broken_stream(_body):
            yield "reasoning", "thinking..."
            raise OSError("connection dropped")

        api.stream = _broken_stream
        chat = self._make_chat(api, max_ctx=16000)
        chat.messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
        ok = chat.compact("err test")
        self.assertFalse(ok)
        api.live.close.assert_called_once()

    def test_compact_omits_tools_when_history_was_shrunk(self):
        """When shrink_stage > 0 (KV prefix already broken), compact() omits tools to avoid spurious tool calls."""
        api = _FakeApi(max_tokens=16000, img_tokens=2000, chars_per_tok=3.0)
        chat = self._make_chat(api, max_ctx=16000)
        fake_agent = mock.MagicMock()
        fake_agent.tools.return_value = [{"type": "function", "function": {"name": "todo_write"}}]
        fake_agent.on.return_value = set()
        fake_agent.extra = set()
        fake_agent.root = Path(self.tmp.name)
        fake_agent.web = False
        fake_agent.gui = False
        chat.agent = fake_agent
        for i in range(6):
            chat.messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Shot {i} " + ("x" * 1500)},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                ],
            })
            chat.messages.append({"role": "assistant", "content": f"Checked {i}."})
        chat.ctx_used = 15990
        ok = chat.compact("context full")
        self.assertTrue(ok)
        self.assertNotIn("tools", api.calls[0])

    def test_ask_once_does_not_duplicate_compact_on_hard_failure(self):
        """If pre-turn compact() fails while context is at hard limit, ask_once() returns False without retrying."""
        api = _FakeApi(max_tokens=16000)
        chat = self._make_chat(api, max_ctx=16000)
        chat.messages = [
            {"role": "user", "content": "Old turn"},
            {"role": "assistant", "content": "Old reply"},
        ]
        chat.ctx_used = 15990
        with mock.patch.object(chat, "compact", return_value=False) as m_compact:
            ok = chat.ask_once("continue", out=io.StringIO())
        self.assertFalse(ok)
        m_compact.assert_called_once()
        self.assertEqual(len(api.calls), 0)
        self.assertEqual(len(chat.messages), 2)


if __name__ == "__main__":
    unittest.main()
