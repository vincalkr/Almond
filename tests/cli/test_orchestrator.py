#!/usr/bin/env python3
"""Unit tests for the sequential CLI Orchestrator (tools/cli/orchestrator.py)."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

CLI_DIR = Path(__file__).resolve().parents[2] / "tools" / "cli"
if str(CLI_DIR) not in sys.path:
    sys.path.insert(0, str(CLI_DIR))

import almond_cli as cli  # noqa: E402
import cmd_display as cd  # noqa: E402
import orchestrator as orch_mod  # noqa: E402


MODELS_LIST = [
    {
        "id": "glm-5.3-flash",
        "max_context": 262144,
        "status": {"value": "loaded"},
        "reasoning_levels": [["low", "Low"], ["high", "High"], ["max", "Max"]],
        "reasoning_default": "max",
        "architecture": {"input_modalities": ["text", "image"]},
    },
    {
        "id": "qwen4-35b-a3b",
        "max_context": 262144,
        "status": {"value": "unloaded"},
        "reasoning_levels": [["off", "Off"], ["low", "Low"], ["medium", "Medium"], ["xhigh", "XHigh"]],
        "reasoning_default": "xhigh",
        "architecture": {"input_modalities": ["text"]},
    },
]


class _FakeApi:
    """Stub router API recording model loads and streaming scripted responses."""

    def __init__(self, script: list[dict], routed: bool = True):
        self.script = list(script)
        self.routed = routed
        self.loaded = "glm-5.3-flash"
        self.load_calls: list[str] = []
        self.requests: list[dict] = []
        self.live = None
        self.host = "127.0.0.1"
        self.port = 8150
        self.url = "http://127.0.0.1:8150"

    def get(self, path: str, timeout: float = 2):
        if path == "/v1/models":
            if not self.routed:
                return {"data": [{"id": "glm-5.3-flash", "max_context": 262144, "status": {"value": "loaded"}}]}
            data = []
            for m in MODELS_LIST:
                entry = dict(m)
                entry["status"] = {"value": "loaded" if m["id"] == self.loaded else "unloaded"}
                data.append(entry)
            return {"data": data}
        if path == "/health":
            return {
                "loaded": True,
                "max_context": 262144,
                "reasoning_levels": [["low", "Low"], ["high", "High"], ["max", "Max"]],
                "reasoning_default": "max",
            }
        if path == "/metrics":
            return {"totals": {}, "requests": []}
        return {}

    def post(self, path: str, body: dict, timeout: float = 30):
        if path == "/models/load":
            mid = body["model"]
            self.load_calls.append(mid)
            self.loaded = mid
            return {"success": True}
        return {}

    def stream(self, body: dict):
        self.requests.append(json.loads(json.dumps(body)))
        if not self.script:
            raise AssertionError(f"Unexpected API request #{len(self.requests)} to model {body.get('model')}")
        step = self.script.pop(0)
        if "assert" in step:
            step["assert"](body)
        if step.get("content"):
            yield ("content", step["content"])
        for idx, tc in enumerate(step.get("tool_calls") or []):
            yield ("tool", {
                "index": idx,
                "id": tc.get("id", f"call_{idx}"),
                "function": {"name": tc["name"], "arguments": json.dumps(tc.get("arguments", {}))},
            })
        u = step.get("usage") or {"prompt_tokens": 100, "completion_tokens": 20}
        t = step.get("timings") or {"cache_n": 0, "prompt_ms": 50.0, "predicted_ms": 100.0}
        yield ("end", {"usage": u, "timings": t, "finish": "tool_calls" if step.get("tool_calls") else "stop"})


class _FakeReadline:
    def __init__(self, buf: str, begidx: int | None = None):
        self.buf = buf
        self.begidx = len(buf) if begidx is None else begidx

    def get_line_buffer(self) -> str:
        return self.buf

    def get_begidx(self) -> int:
        return self.begidx


def _make_args(**overrides):
    defaults = dict(
        system=None,
        agent=True,
        gui_use=False,
        no_web=True,
        tools=None,
        agents_md=False,
        yes=True,
        allow_tmp=False,
        long_task=False,
        hide_thinking=True,
        think_lines=0,
        temp=None,
        top_p=None,
        top_k=None,
        min_p=None,
        repeat_penalty=None,
        presence_penalty=None,
        seed=None,
        max_tokens=None,
        url="http://127.0.0.1:8150",
        api_key="",
        orch=False,
        planner=None,
        executor=None,
        planner_think=None,
        executor_think=None,
        orch_auto=False,
        orch_review=None,
        orch_rounds=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_chat(api: _FakeApi, root: Path, **arg_overrides) -> cli.Chat:
    with mock.patch.object(orch_mod, "CONFIG_PATH", root / ".no-orch-config.json"):
        chat = cli.Chat(api, _make_args(**arg_overrides))
    chat.bar.on = False
    chat.pick("glm-5.3-flash")
    if chat.agent is not None:
        chat.agent.root = root
    return chat


class TestOrchestratorConfigAndMarkers(unittest.TestCase):
    def test_config_round_trip_and_cli_merge(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "local" / "orchestrator.json"
            cfg = orch_mod.OrchConfig(
                enabled=True,
                planner="glm-5.3-flash",
                executor="qwen4-35b-a3b",
                planner_think="max",
                executor_think="low",
                auto=False,
                review="never",
                max_rounds=4,
            )
            saved_path = orch_mod.save_config(cfg, cfg_path)
            self.assertEqual(saved_path, cfg_path)
            loaded = orch_mod.load_config(cfg_path)
            self.assertEqual(loaded["planner"], "glm-5.3-flash")
            self.assertEqual(loaded["executor"], "qwen4-35b-a3b")
            self.assertEqual(loaded["review"], "never")
            self.assertEqual(loaded["max_rounds"], 4)

            # CLI overrides + --orch-auto without explicit --orch-review -> review="always"
            args = _make_args(
                orch=True,
                executor="glimmer",
                executor_think="off",
                orch_auto=True,
                orch_review=None,
                orch_rounds=2,
            )
            merged = orch_mod.Orchestrator.from_args(args, config_path=cfg_path)
            self.assertTrue(merged.active)
            self.assertEqual(merged.cfg.planner, "glm-5.3-flash")
            self.assertEqual(merged.cfg.executor, "glimmer")
            self.assertEqual(merged.cfg.planner_think, "max")
            self.assertEqual(merged.cfg.executor_think, "off")
            self.assertTrue(merged.cfg.auto)
            self.assertEqual(merged.cfg.review, "always")
            self.assertEqual(merged.cfg.max_rounds, 2)

            # Missing/manual mode defaults review to "ask"
            empty_path = Path(td) / "missing.json"
            manual = orch_mod.Orchestrator.from_args(
                _make_args(planner="glm", executor="qwen4"), config_path=empty_path
            )
            self.assertEqual(manual.cfg.review, "ask")
            self.assertFalse(manual.cfg.auto)
            self.assertEqual(manual.cfg.max_rounds, 3)

            # Malformed JSON returns {}
            bad = Path(td) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            self.assertEqual(orch_mod.load_config(bad), {})

    def test_parse_and_strip_markers(self):
        self.assertEqual(orch_mod.parse_marker("Simple answer.\nORCH: DIRECT"), "direct")
        self.assertEqual(orch_mod.parse_marker("All done.\n\n**ORCH: DONE**"), "done")
        self.assertEqual(orch_mod.parse_marker("Fix step 2.\n`ORCH:REPLAN`"), "replan")
        self.assertIsNone(orch_mod.parse_marker("No marker here."))
        self.assertIsNone(orch_mod.parse_marker("ORCH: DONE\n1\n2\n3\n4"))

        self.assertEqual(orch_mod.strip_marker("Plan text.\n\n**ORCH: REPLAN**\n"), "Plan text.")
        self.assertEqual(orch_mod.strip_marker("Just text."), "Just text.")

    def test_cmd_display_hand_back(self):
        self.assertEqual(cd.TOOL_LABELS["hand_back"], "HandBack")
        verb, detail = cd.format_tool_call("hand_back", {"reason": "symbol missing in file"})
        self.assertEqual(verb, "HandBack")
        self.assertEqual(detail, "symbol missing in file")


class TestOrchestratorFlows(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name).resolve()
        self.orig_cwd = Path.cwd()
        os.chdir(self.root)
        self.old_tty = cli.TTY
        cli.TTY = True

    def tearDown(self):
        cli.TTY = self.old_tty
        os.chdir(self.orig_cwd)
        self.td.cleanup()

    def _check_alternation(self, messages: list[dict]):
        prev = None
        for m in messages:
            role = m.get("role")
            if role in ("user", "assistant"):
                self.assertNotEqual(
                    role, prev,
                    f"Consecutive {role!r} messages found: {[x.get('role') for x in messages]}"
                )
            prev = role

    def test_direct_answer_skips_executor(self):
        api = _FakeApi([
            {"content": "2 + 2 = 4.\nORCH: DIRECT", "usage": {"prompt_tokens": 50, "completion_tokens": 10}},
        ])
        chat = _make_chat(api, self.root, planner="glm", executor="qwen4")
        ok = chat.ask("what is 2 + 2?", out=io.StringIO())
        self.assertTrue(ok)
        self.assertEqual(api.load_calls, [])
        self.assertEqual(len(api.requests), 1)
        self.assertEqual(api.requests[0]["model"], "glm-5.3-flash")
        self.assertEqual(chat.orch.phase, "")
        self.assertEqual(chat.orch.usage_by_role["planner"]["requests"], 1)
        self.assertEqual(chat.orch.usage_by_role["executor"]["requests"], 0)

    def test_manual_approve_execute_clean_context_and_revert(self):
        target = self.root / "hello.txt"

        def assert_plan_mode(body):
            self.assertEqual(body["model"], "glm-5.3-flash")
            self.assertIn("ORCH: DIRECT", body["messages"][-1]["content"])

        def assert_clean_exec(body):
            self.assertEqual(body["model"], "qwen4-35b-a3b")
            # Must not contain Planner's exploration/read tool output from phase 1
            joined = json.dumps(body["messages"])
            self.assertNotIn("ORCH_SECRET_EXPLORATION", joined)
            tool_names = {t["function"]["name"] for t in body.get("tools") or []}
            self.assertIn("hand_back", tool_names)

        api = _FakeApi([
            # Planner reads (or tries a write which must be refused in plan mode)
            {
                "assert": assert_plan_mode,
                "tool_calls": [{"id": "p1", "name": "write_file", "arguments": {"path": "bad.txt", "content": "x"}}],
                "content": "ORCH_SECRET_EXPLORATION",
            },
            # Planner final plan
            {
                "content": "Plan:\n1. Create hello.txt with 'ciao mondo'.\nHand back if: unexpected error.",
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
            },
            # Executor writes hello.txt
            {
                "assert": assert_clean_exec,
                "tool_calls": [{"id": "e1", "name": "write_file", "arguments": {"path": "hello.txt", "content": "ciao mondo"}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 25},
            },
            # Executor summary
            {
                "content": "Created hello.txt with 'ciao mondo'.",
                "usage": {"prompt_tokens": 100, "completion_tokens": 15},
            },
        ])
        chat = _make_chat(api, self.root, planner="glm", executor="qwen4", planner_think="high", executor_think="low")
        with mock.patch("builtins.input", side_effect=["y", "n"]):
            ok = chat.ask("create hello.txt", out=io.StringIO())
        self.assertTrue(ok)
        self.assertFalse((self.root / "bad.txt").exists())  # refused during plan mode
        self.assertEqual(target.read_text(encoding="utf-8"), "ciao mondo")
        self.assertEqual(api.load_calls, ["qwen4-35b-a3b"])
        self.assertEqual(chat.orch.phase, "")
        self.assertFalse(chat.agent.plan)
        self._check_alternation(chat.messages)

        # /revert must undo the Executor's file creation
        reverted = chat.agent.ckpt.revert()
        self.assertTrue(any("hello.txt" in x for x in reverted))
        self.assertFalse(target.exists())

        # Token breakdown by role
        self.assertEqual(chat.orch.usage_by_role["planner"]["requests"], 2)
        self.assertEqual(chat.orch.usage_by_role["executor"]["requests"], 2)
        tok_txt = chat.tokens_text()
        self.assertIn("  planner", tok_txt)
        self.assertIn("  executor", tok_txt)

    def test_manual_notes_then_same_model(self):
        api = _FakeApi([
            {"content": "Initial plan: do X."},
            {"content": "Revised plan: do Y."},
            {"content": "Done Y directly on planner."},
        ])
        chat = _make_chat(api, self.root, planner="glm", executor="qwen4")
        with mock.patch("builtins.input", side_effect=["n", "use Y instead", "s"]):
            ok = chat.ask("do something", out=io.StringIO())
        self.assertTrue(ok)
        self.assertEqual(api.load_calls, [])  # executor never loaded
        self.assertEqual(chat.orch.phase, "")
        self.assertEqual(chat.orch.usage_by_role["planner"]["requests"], 3)
        self.assertEqual(chat.orch.usage_by_role["executor"]["requests"], 0)
        self.assertIn("use Y instead", api.requests[1]["messages"][-1]["content"])

    def test_auto_hand_back_replan_and_done(self):
        target = self.root / "out.txt"
        api = _FakeApi([
            # Round 1 Planner plan
            {"content": "Plan round 1: edit out.txt."},
            # Round 1 Executor calls hand_back + a sibling tool call that must be skipped!
            {
                "tool_calls": [
                    {"id": "hb1", "name": "hand_back", "arguments": {"reason": "symbol renamed", "completed": "inspected", "remaining": "write out.txt"}},
                    {"id": "skip1", "name": "write_file", "arguments": {"path": "should_not_exist.txt", "content": "nope"}},
                ],
                "content": "Cannot proceed.",
            },
            # Round 1 Planner review -> REPLAN (must see hand_back reason)
            {
                "assert": lambda b: self.assertIn("symbol renamed", b["messages"][-1]["content"]),
                "content": "Plan round 2: write out.txt directly.\nORCH: REPLAN",
            },
            # Round 2 Executor writes file
            {
                "tool_calls": [{"id": "e2", "name": "write_file", "arguments": {"path": "out.txt", "content": "fixed"}}],
            },
            # Round 2 Executor summary
            {"content": "Wrote out.txt with 'fixed'."},
            # Round 2 Planner review -> DONE
            {
                "assert": lambda b: self.assertIn("out.txt (created)", b["messages"][-1]["content"]),
                "content": "Verified out.txt.\nORCH: DONE",
            },
        ])
        chat = _make_chat(api, self.root, planner="glm", executor="qwen4", orch_auto=True, orch_rounds=3)
        ok = chat.ask("update out.txt", out=io.StringIO())
        self.assertTrue(ok)
        self.assertEqual(target.read_text(encoding="utf-8"), "fixed")
        self.assertFalse((self.root / "should_not_exist.txt").exists())
        # Hand-back must stop executor immediately (no extra executor request in round 1)
        self.assertEqual(len(api.requests), 6)
        self.assertEqual(api.load_calls, ["qwen4-35b-a3b", "glm-5.3-flash", "qwen4-35b-a3b", "glm-5.3-flash"])
        self.assertEqual(chat.orch.phase, "")
        self._check_alternation(chat.messages)

    def test_auto_max_rounds_cap(self):
        api = _FakeApi([
            # Plan
            {"content": "Plan 1."},
            # Round 1 exec -> hand_back
            {"tool_calls": [{"id": "hb1", "name": "hand_back", "arguments": {"reason": "r1"}}]},
            # Round 1 review -> REPLAN
            {"content": "Plan 2.\nORCH: REPLAN"},
            # Round 2 exec -> hand_back (round_num == max_rounds == 2 -> stop cleanly!)
            {"tool_calls": [{"id": "hb2", "name": "hand_back", "arguments": {"reason": "r2"}}]},
        ])
        chat = _make_chat(api, self.root, planner="glm", executor="qwen4", orch_auto=True, orch_rounds=2)
        ok = chat.ask("looping task", out=io.StringIO())
        self.assertTrue(ok)
        self.assertEqual(len(api.requests), 4)
        self.assertEqual(chat.orch.phase, "")
        self._check_alternation(chat.messages)

    def test_regular_plan_handoff_to_executor(self):
        api = _FakeApi([
            {"content": "Plan: create via_plan.txt."},
            {"tool_calls": [{"id": "ep1", "name": "write_file", "arguments": {"path": "via_plan.txt", "content": "ok"}}]},
            {"content": "Done creating via_plan.txt."},
        ])
        chat = _make_chat(api, self.root)
        chat.orch.cfg.executor = "qwen4-35b-a3b"
        chat.set_plan(True)
        with mock.patch("builtins.input", return_value="e"):
            ok = chat.ask("make via_plan.txt", out=io.StringIO())
        self.assertTrue(ok)
        self.assertEqual((self.root / "via_plan.txt").read_text(encoding="utf-8"), "ok")
        self.assertEqual(api.load_calls, ["qwen4-35b-a3b"])
        self.assertEqual(chat.orch.phase, "")
        self._check_alternation(chat.messages)

    def test_non_routed_server_fails_cleanly(self):
        api = _FakeApi([], routed=False)
        chat = _make_chat(api, self.root, planner="glm", executor="qwen4")
        buf = io.StringIO()
        with mock.patch.object(cli, "say", side_effect=lambda s="": buf.write(str(s) + "\n")):
            ok = chat.ask("do something", out=io.StringIO())
        self.assertFalse(ok)
        self.assertIn("router", buf.getvalue().lower())
        self.assertEqual(chat.orch.phase, "")

    def test_slash_commands_and_tab_complete(self):
        api = _FakeApi([])
        chat = _make_chat(api, self.root)
        out = io.StringIO()
        with mock.patch.object(cli, "say", side_effect=lambda s="": out.write(str(s) + "\n")):
            chat.command("/orch glm qwen4")
            self.assertTrue(chat.orch.active)
            self.assertEqual(chat.orch.cfg.planner, "glm-5.3-flash")
            self.assertEqual(chat.orch.cfg.executor, "qwen4-35b-a3b")

            chat.command("/orch auto on")
            self.assertTrue(chat.orch.cfg.auto)
            chat.command("/orch review always")
            self.assertEqual(chat.orch.cfg.review, "always")
            chat.command("/orch rounds 5")
            self.assertEqual(chat.orch.cfg.max_rounds, 5)
            chat.command("/orch think planner max")
            self.assertEqual(chat.orch.cfg.planner_think, "max")
            chat.command("/orch think executor default")
            self.assertIsNone(chat.orch.cfg.executor_think)
            chat.command("/orch off")
            self.assertFalse(chat.orch.active)
            chat.command("/orch on")
            self.assertTrue(chat.orch.active)
            chat.command("/orch")
        self.assertIn("orchestrator: on", out.getvalue())

        # Tab completion
        def comp(buf: str, text: str = "") -> list[str]:
            chat.readline = _FakeReadline(buf, len(buf) - len(text))
            res, st = [], 0
            while True:
                v = chat.complete(text, st)
                if v is None:
                    break
                res.append(v.strip())
                st += 1
            return res

        self.assertIn("auto", comp("/orch "))
        self.assertIn("glm-5.3-flash", comp("/orch "))
        self.assertEqual(comp("/orch auto "), ["on", "off"])
        self.assertEqual(comp("/orch review "), ["ask", "always", "never"])
        self.assertEqual(comp("/orch think "), ["planner", "executor"])
        self.assertIn("max", comp("/orch think planner "))
        self.assertIn("qwen4-35b-a3b", comp("/orch glm "))

    def test_status_bar_orch_badges_and_legacy_namespace(self):
        captured = []
        bar = cli.Bar(_FakeApi([]))
        bar.on = True
        bar.draw = lambda text=None, right=None, model=None, right_pt=None: captured.append(text)

        # Legacy SimpleNamespace without .orch (as in test_status_bar.py)
        legacy = SimpleNamespace(
            ctx_used=100,
            model={"id": "glm-5.3-flash", "max_context": 262144},
            agent=SimpleNamespace(plan=True, yes=False),
            goal=False,
            usage_line=lambda: "",
            level_text=lambda: "max",
        )
        bar.idle(legacy)
        self.assertTrue(captured[-1].startswith("PLAN  "))

        orch = orch_mod.Orchestrator(orch_mod.OrchConfig(enabled=True, planner="glm", executor="qwen4"))
        c = SimpleNamespace(
            ctx_used=100,
            model={"id": "glm-5.3-flash", "max_context": 262144},
            agent=SimpleNamespace(plan=True, yes=False),
            goal=False,
            orch=orch,
            usage_line=lambda: "",
            level_text=lambda: "max",
        )
        bar.idle(c)
        self.assertTrue(captured[-1].startswith("ORCH PLAN  "))

        orch.phase = "PLAN"
        bar.idle(c)
        self.assertTrue(captured[-1].startswith("ORCH:PLAN  "))
        self.assertNotIn("ORCH:PLAN PLAN", captured[-1])

        c.agent.plan = False
        orch.phase = "EXEC"
        bar.idle(c)
        self.assertTrue(captured[-1].startswith("ORCH:EXEC  "))

        orch.phase = "REVIEW"
        bar.idle(c)
        self.assertTrue(captured[-1].startswith("ORCH:REVIEW  "))


if __name__ == "__main__":
    unittest.main()
