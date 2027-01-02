#!/usr/bin/env python3
"""Unit tests for the Almond Desktop GUI bridge (tools/gui/bridge.py) and opt-in UI hooks."""
from __future__ import annotations

import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
for d in (str(ROOT / "tools" / "cli"), str(ROOT / "tools" / "gui")):
    if d not in sys.path:
        sys.path.insert(0, d)

import almond_cli as cli  # noqa: E402
import bridge  # noqa: E402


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


class _CloseableLive:
    def __init__(self, ev: threading.Event):
        self.ev = ev
        self.closed = False

    def close(self):
        self.closed = True
        self.ev.set()


class _FakeApi:
    def __init__(self, script: list[dict] | None = None):
        self.script = list(script or [])
        self.loaded = "glm-5.3-flash"
        self.host = "127.0.0.1"
        self.port = 8150
        self.url = "http://127.0.0.1:8150"
        self.live = None
        self.load_calls: list[str] = []
        self.requests: list[dict] = []

    def get(self, path: str, timeout: float = 2):
        if path == "/v1/models":
            data = []
            for m in MODELS_LIST:
                entry = dict(m)
                entry["status"] = {"value": "loaded" if m["id"] == self.loaded else "unloaded"}
                data.append(entry)
            return {"data": data}
        if path == "/health":
            return {"loaded": True, "max_context": 262144, "reasoning_levels": [["low", "Low"], ["max", "Max"]], "reasoning_default": "max"}
        if path == "/metrics":
            return {
                "live": {"state": "idle", "tok_s": 42.5, "generated": 0},
                "engine": {"model": self.loaded, "max_context": 262144, "expert_slots": 1200},
                "gpus": [{"name": "RX 7900 XTX", "busy_pct": 12, "vram_used_mib": 18000, "vram_total_mib": 24576, "temp_c": 48, "power_w": 55}],
                "system": {"cpu_pct": 15, "ram_used": 30_000_000_000, "ram_total": 128_000_000_000},
                "totals": {"requests": 3, "prompt_tokens": 500, "reused": 200, "output_tokens": 120, "decode_ms": 3000.0},
                "requests": [{"prompt_tokens": 100, "cache_n": 50, "output_tokens": 20, "prompt_tok_s": 900.0, "decode_tok_s": 45.0}],
            }
        return {}

    def post(self, path: str, body: dict, timeout: float = 30):
        if path == "/models/load":
            self.load_calls.append(body["model"])
            self.loaded = body["model"]
            return {"success": True}
        if path == "/conversation-cache/clear":
            return {"pool": 2, "disk": 1}
        return {}

    def stream(self, body: dict):
        self.requests.append(json.loads(json.dumps(body)))
        if not self.script:
            yield ("content", "ok")
            yield ("end", {"usage": {"prompt_tokens": 10, "completion_tokens": 2}, "timings": {}, "finish": "stop"})
            return
        step = self.script.pop(0)
        if step.get("wait_event") is not None:
            ev = step["wait_event"]
            self.live = _CloseableLive(ev)
            ev.wait(timeout=5)
            return
        if step.get("delay"):
            time.sleep(step["delay"])
        if step.get("reasoning"):
            yield ("reasoning", step["reasoning"])
        if step.get("content"):
            yield ("content", step["content"])
        for idx, tc in enumerate(step.get("tool_calls") or []):
            yield ("tool", {
                "index": idx,
                "id": tc.get("id", f"call_{idx}"),
                "function": {"name": tc["name"], "arguments": json.dumps(tc.get("arguments", {}))},
            })
        yield ("end", {
            "usage": {"prompt_tokens": 80, "completion_tokens": 15},
            "timings": {"cache_n": 20, "prompt_ms": 40.0, "predicted_ms": 150.0},
            "finish": "tool_calls" if step.get("tool_calls") else "stop",
        })


def _make_args(**overrides):
    defaults = dict(
        system=None, hide_thinking=False, think_lines=0,
        temp=None, top_p=None, top_k=None, min_p=None,
        repeat_penalty=None, presence_penalty=None, seed=None, max_tokens=None,
        no_web=False, gui_use=False, tools=None, agents_md=False,
        yes=False, allow_tmp=False, agent=True, long_task=False,
        orch=False, planner=None, executor=None, planner_think=None,
        executor_think=None, orch_auto=False, orch_review=None, orch_rounds=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class GuiBridgeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.chats_dir = self.tmp_dir / "chats"
        self.work_dir = self.tmp_dir / "work"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._orig_cwd = os.getcwd()
        os.chdir(self.work_dir)
        self._orig_chats = cli.CHATS
        cli.CHATS = self.chats_dir
        self._orig_xdg_state = os.environ.get("XDG_STATE_HOME")
        os.environ["XDG_STATE_HOME"] = str(self.tmp_dir / "state")
        cli.TODO.clear()
        cli.SCHEDULE.stop("all")

        self.api = _FakeApi()
        self.chat = cli.Chat(self.api, _make_args())
        self.chat.pick("glm-5.3-flash")
        self.token = "test-secret-token-123"
        self.session = bridge.GuiSession(self.chat, cli, self.token)
        self.server = bridge.create_server(self.session, port=0)
        self.port = self.server.server_address[1]
        self._srv_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._srv_thread.start()

    def tearDown(self):
        self.session.close()
        self.server.shutdown()
        self.server.server_close()
        cli.CHATS = self._orig_chats
        if self._orig_xdg_state is None:
            os.environ.pop("XDG_STATE_HOME", None)
        else:
            os.environ["XDG_STATE_HOME"] = self._orig_xdg_state
        os.chdir(self._orig_cwd)
        self._tmp.cleanup()

    def _req(self, method: str, path: str, body=None, token: str | None = "AUTO"):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {}
        if token == "AUTO":
            headers["X-Almond-Token"] = self.token
        elif token is not None:
            headers["X-Almond-Token"] = token
        payload = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            payload = json.dumps(body).encode("utf-8")
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        ct = resp.getheader("Content-Type") or ""
        data = json.loads(raw.decode("utf-8")) if "application/json" in ct else raw.decode("utf-8", "replace")
        conn.close()
        return resp.status, data

    def _wait_idle(self, timeout: float = 5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not self.session.busy:
                return True
            time.sleep(0.02)
        return False

    def _wait_gate(self, gate_type: str | None = None, timeout: float = 5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            gates = self.session.hook.pending_gates()
            for g in gates:
                if gate_type is None or g["gate_type"] == gate_type:
                    return g
            time.sleep(0.02)
        raise AssertionError(f"Timed out waiting for gate {gate_type!r}")

    def test_auth_and_path_traversal(self):
        st, _ = self._req("GET", "/api/state", token=None)
        self.assertEqual(st, 401)
        st, _ = self._req("GET", "/api/state", token="wrong")
        self.assertEqual(st, 401)
        st, data = self._req("GET", "/api/state")
        self.assertEqual(st, 200)
        self.assertEqual(data["model"], "glm-5.3-flash")
        self.assertTrue(data["agent"])
        st, _ = self._req("GET", "/../../etc/passwd", token=None)
        self.assertIn(st, (403, 404))
        st, html = self._req("GET", "/", token=None)
        self.assertEqual(st, 200)
        self.assertIn("Almond", html)

    def test_initial_messages_and_sessions(self):
        st, m = self._req("GET", "/api/messages")
        self.assertEqual(st, 200)
        self.assertEqual(m["messages"], [])
        st, s = self._req("GET", "/api/sessions")
        self.assertEqual(st, 200)
        self.assertEqual(s["sessions"], [])

    def test_streaming_turn_and_autosave(self):
        q = self.session.bus.subscribe()
        self.api.script = [{"reasoning": "hmm let me think", "content": "Hello from Almond!"}]
        st, res = self._req("POST", "/api/chat/send", {"text": "Hi"})
        self.assertEqual(st, 200)
        self.assertEqual(res["status"], "started")
        self.assertTrue(self._wait_idle())

        events = []
        while not q.empty():
            _, ev, data = q.get_nowait()
            events.append((ev, data))
        names = [e for e, _ in events]
        self.assertIn("stream_start", names)
        self.assertIn("stream_delta", names)
        self.assertIn("stream_end", names)
        self.assertIn("turn_done", names)
        self.session.bus.unsubscribe(q)

        # Auto-saved to temp chats dir
        saved_files = list(self.chats_dir.glob("*.json"))
        self.assertEqual(len(saved_files), 1)
        st, msgs = self._req("GET", "/api/messages")
        self.assertEqual(st, 200)
        self.assertEqual(msgs["messages"][-1]["text"], "Hello from Almond!")
        self.assertEqual(msgs["messages"][-1]["reasoning"], "hmm let me think")

    def test_cancel_active_stream(self):
        ev = threading.Event()
        self.api.script = [{"wait_event": ev}]
        st, _ = self._req("POST", "/api/chat/send", {"text": "Wait forever"})
        self.assertEqual(st, 200)
        time.sleep(0.1)
        st, _ = self._req("POST", "/api/chat/stop", {})
        self.assertEqual(st, 200)
        self.assertTrue(self._wait_idle())
        self.assertTrue(self.chat.stopped)

    def test_approval_gate_diff_and_revert(self):
        target = self.work_dir / "note.txt"
        target.write_text("line1\nline2\n", encoding="utf-8")
        self.api.script = [
            {"tool_calls": [{"id": "c1", "name": "edit_file", "arguments": {"path": "note.txt", "old": "line2", "new": "lineTWO"}}]},
            {"content": "Updated note.txt."},
        ]
        self._req("POST", "/api/chat/send", {"text": "Edit note.txt"})
        gate = self._wait_gate("approval")
        self.assertIn("-line2", gate["preview"])
        self.assertIn("+lineTWO", gate["preview"])
        st, _ = self._req("POST", "/api/gate/respond", {"gate_id": gate["gate_id"], "decision": "y"})
        self.assertEqual(st, 200)
        self.assertTrue(self._wait_idle())
        self.assertEqual(target.read_text(encoding="utf-8"), "line1\nlineTWO\n")

        # Check diff endpoint
        st, diff = self._req("GET", "/api/diff")
        self.assertEqual(st, 200)
        self.assertEqual(len(diff["files"]), 1)
        self.assertEqual(diff["files"][0]["additions"], 1)
        self.assertEqual(diff["files"][0]["deletions"], 1)

        # Revert
        st, rev = self._req("POST", "/api/revert", {})
        self.assertEqual(st, 200)
        self.assertTrue(rev["ok"])
        self.assertEqual(target.read_text(encoding="utf-8"), "line1\nline2\n")

    def test_ask_user_gate(self):
        self.api.script = [
            {"tool_calls": [{"id": "q1", "name": "ask_user", "arguments": {"question": "Pick one?", "options": ["Alpha", "Beta"]}}]},
            {"content": "You chose Beta."},
        ]
        self._req("POST", "/api/chat/send", {"text": "Ask me"})
        gate = self._wait_gate("ask_user")
        self.assertEqual(gate["options"], ["Alpha", "Beta"])
        self._req("POST", "/api/gate/respond", {"gate_id": gate["gate_id"], "answer": "Beta"})
        self.assertTrue(self._wait_idle())
        tool_msg = next(m for m in self.chat.messages if m.get("role") == "tool")
        self.assertIn("Beta", tool_msg["content"])

    def test_plan_mode_gate(self):
        self._req("POST", "/api/settings", {"plan": True})
        self.api.script = [
            {"content": "Plan: step 1 edit a.py"},
            {"content": "Plan executed!"},
        ]
        self._req("POST", "/api/chat/send", {"text": "Change a.py"})
        gate = self._wait_gate("plan")
        self._req("POST", "/api/gate/respond", {"gate_id": gate["gate_id"], "decision": "y"})
        self.assertTrue(self._wait_idle())
        self.assertFalse(self.chat.plan)
        self.assertEqual(self.chat.messages[-1]["content"], "Plan executed!")

    def test_orchestrator_full_flow_with_handback(self):
        st, _ = self._req("POST", "/api/orch", {
            "planner": "glm-5.3-flash",
            "executor": "qwen4-35b-a3b",
            "enabled": True,
            "auto": False,
            "review": "ask",
        })
        self.assertEqual(st, 200)
        self.api.script = [
            {"content": "Plan:\n1. Modify foo.py"},
            {"tool_calls": [{"id": "hb1", "name": "hand_back", "arguments": {"reason": "missing foo.py", "completed": "none", "remaining": "create foo.py"}}]},
            {"content": "All good after review.\nORCH: DONE"},
        ]
        self._req("POST", "/api/chat/send", {"text": "Fix foo.py"})
        g1 = self._wait_gate("orch_approve")
        self.assertEqual(g1["executor_id"], "qwen4-35b-a3b")
        self._req("POST", "/api/gate/respond", {"gate_id": g1["gate_id"], "decision": "y"})

        g2 = self._wait_gate("orch_handback")
        self.assertIn("missing foo.py", g2["reason"])
        self._req("POST", "/api/gate/respond", {"gate_id": g2["gate_id"], "decision": "y"})

        self.assertTrue(self._wait_idle())
        self.assertEqual(self.api.load_calls, ["qwen4-35b-a3b", "glm-5.3-flash"])
        self.assertIn("ORCH: DONE", self.chat.messages[-1]["content"])

    def test_queue_while_busy(self):
        self.api.script = [
            {"delay": 0.2, "content": "First reply"},
            {"content": "Second reply"},
        ]
        st1, r1 = self._req("POST", "/api/chat/send", {"text": "Msg 1"})
        self.assertEqual(st1, 200)
        self.assertEqual(r1["status"], "started")

        st2, r2 = self._req("POST", "/api/chat/send", {"text": "Msg drop"})
        self.assertEqual(r2["status"], "queued")
        st3, r3 = self._req("POST", "/api/chat/send", {"text": "Msg 2"})
        self.assertEqual(r3["status"], "queued")

        st, dq = self._req("POST", "/api/queue/drop", {"id": r2["id"]})
        self.assertEqual(st, 200)
        self.assertEqual(len(dq["queue"]), 1)

        self.assertTrue(self._wait_idle())
        texts = [m["content"] for m in self.chat.messages if m.get("role") == "assistant"]
        self.assertEqual(texts, ["First reply", "Second reply"])

    def test_settings_schedule_todo_history_metrics(self):
        st, _ = self._req("POST", "/api/settings", {
            "sampling": {"temperature": 0.25, "max_tokens": 512},
            "system": "Be concise.",
            "long_task": True,
            "extra_tools": ["grep", "glob"],
        })
        self.assertEqual(st, 200)
        self.assertEqual(self.chat.sampling["temperature"], 0.25)
        self.assertEqual(self.chat.system, "Be concise.")
        self.assertTrue(self.chat.long)
        self.assertEqual(sorted(self.chat.extra), ["glob", "grep"])

        cli.TODO.append({"content": "test item", "status": "in_progress"})
        st, _ = self._req("POST", "/api/todo/clear", {})
        self.assertEqual(st, 200)
        self.assertEqual(cli.TODO, [])

        st, sch = self._req("POST", "/api/schedule/add", {"spec": "30m Ping"})
        self.assertEqual(st, 200)
        self.assertEqual(len(sch["tasks"]["schedule"]), 1)
        st, _ = self._req("POST", "/api/schedule/stop", {"target": "all"})
        self.assertEqual(st, 200)

        # History & recall
        self.chat.messages.append({"role": "user", "content": "alpha question"})
        self.chat.messages.append({"role": "assistant", "content": "alpha answer"})
        st, hist = self._req("GET", "/api/history?q=alpha")
        self.assertEqual(st, 200)
        self.assertEqual(len(hist["turns"]), 1)
        st, _ = self._req("POST", "/api/history/recall", {"turns": {"1": "text"}})
        self.assertEqual(st, 200)
        self.assertIn("alpha question", self.chat.pending)

        # Metrics proxy
        st, met = self._req("GET", "/api/metrics")
        self.assertEqual(st, 200)
        self.assertEqual(met["metrics"]["live"]["tok_s"], 42.5)
        self.assertTrue(len(met["tokens_rows"]) >= 2)

    def test_session_switch_does_not_autoload_and_switches_on_send(self):
        self.chats_dir.mkdir(parents=True, exist_ok=True)
        qwen_chat = self.chats_dir / "qwen-chat.json"
        other_chat = self.chats_dir / "other-chat.json"
        qwen_chat.write_text(json.dumps({
            "model": "qwen4-35b-a3b",
            "level": "low",
            "messages": [{"role": "user", "content": "hi qwen"}, {"role": "assistant", "content": "hello", "model": "qwen4-35b-a3b"}],
            "ctx_used": 25,
            "agent": True,
        }), encoding="utf-8")
        other_chat.write_text(json.dumps({
            "model": "glm-5.3-flash",
            "messages": [{"role": "user", "content": "hi glm"}, {"role": "assistant", "content": "hey", "model": "glm-5.3-flash"}],
            "ctx_used": 20,
            "agent": True,
        }), encoding="utf-8")

        # 1. Switch to qwen-chat while glm-5.3-flash is loaded -> NO model load!
        st, res = self._req("POST", "/api/sessions/load", {"name": "qwen-chat"})
        self.assertEqual(st, 200)
        self.assertTrue(res["model_mismatch"])
        self.assertEqual(res["chat_model"], "qwen4-35b-a3b")
        self.assertEqual(res["current_model"], "glm-5.3-flash")
        self.assertEqual(self.api.load_calls, [])

        _, state = self._req("GET", "/api/state")
        self.assertEqual(state["model"], "glm-5.3-flash")
        self.assertEqual(state["chat_saved_model"], "qwen4-35b-a3b")
        self.assertTrue(state["model_mismatch"])

        # 2. Switch away without sending -> qwen-chat JSON must NOT have its model overwritten!
        st, res2 = self._req("POST", "/api/sessions/load", {"name": "other-chat"})
        self.assertEqual(st, 200)
        self.assertFalse(res2["model_mismatch"])
        self.assertEqual(json.loads(qwen_chat.read_text(encoding="utf-8"))["model"], "qwen4-35b-a3b")

        # 3. Reload qwen-chat and send keeping current model -> zero loads, mismatch clears
        self._req("POST", "/api/sessions/load", {"name": "qwen-chat"})
        self.api.script = [{"content": "continuing on glm"}]
        self._req("POST", "/api/chat/send", {"text": "keep glm", "keep_current_model": True})
        self.assertTrue(self._wait_idle())
        self.assertEqual(self.api.load_calls, [])
        _, state = self._req("GET", "/api/state")
        self.assertFalse(state["model_mismatch"])

        # 4. Write fresh qwen-chat and send with target_model -> switches & loads qwen4-35b-a3b
        qwen_chat.write_text(json.dumps({
            "model": "qwen4-35b-a3b",
            "level": "low",
            "messages": [{"role": "user", "content": "hi"}],
            "ctx_used": 10,
            "agent": True,
        }), encoding="utf-8")
        self._req("POST", "/api/sessions/load", {"name": "qwen-chat"})
        self.assertEqual(self.api.load_calls, [])
        self.api.script = [{"content": "now on qwen"}]
        self._req("POST", "/api/chat/send", {"text": "use qwen", "target_model": "qwen4-35b-a3b"})
        self.assertTrue(self._wait_idle())
        self.assertEqual(self.api.load_calls, ["qwen4-35b-a3b"])
        self.assertEqual(self.chat.model["id"], "qwen4-35b-a3b")
        _, state = self._req("GET", "/api/state")
        self.assertFalse(state["model_mismatch"])

    def test_install_and_uninstall_scripts(self):
        import subprocess
        fake_home = self.tmp_dir / "home"
        fake_home.mkdir()
        env = dict(os.environ, HOME=str(fake_home), XDG_DATA_HOME=str(fake_home / ".local" / "share"),
                   XDG_STATE_HOME=str(fake_home / ".local" / "state"), ALMOND_ALLOW_ROOT_USER_INSTALL="1")
        install_sh = ROOT / "tools" / "gui" / "install.sh"
        uninstall_sh = ROOT / "tools" / "gui" / "uninstall.sh"

        # Seed a legacy almond.desktop and saved window state
        apps_dir = fake_home / ".local" / "share" / "applications"
        apps_dir.mkdir(parents=True)
        legacy = apps_dir / "almond.desktop"
        legacy.write_text("[Desktop Entry]\nExec=/x/almond-gui\n", encoding="utf-8")
        state_file = fake_home / ".local" / "state" / "almond" / "gui-window.json"
        state_file.parent.mkdir(parents=True)
        state_file.write_text("{}", encoding="utf-8")

        r = subprocess.run([str(install_sh), "--no-build"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

        app_dir = fake_home / ".local" / "share" / "almond-desktop"
        tauri_bin = app_dir / "almond-desktop"
        bin_link = fake_home / ".local" / "bin" / "almond-gui"
        icon_file = fake_home / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps" / "almond-gui.svg"
        png_file = fake_home / ".local" / "share" / "icons" / "hicolor" / "256x256" / "apps" / "almond-gui.png"
        desktop_file = apps_dir / "almond-gui.desktop"
        self.assertTrue(tauri_bin.is_file())
        self.assertTrue(bin_link.is_symlink() or bin_link.is_file())
        self.assertTrue(icon_file.is_file())
        self.assertTrue(desktop_file.is_file())
        self.assertFalse(legacy.exists())
        dt = desktop_file.read_text(encoding="utf-8")
        self.assertIn(f"Icon={icon_file}", dt)
        self.assertIn("StartupWMClass=almond-desktop", dt)

        # Uninstall without --purge-state keeps window geometry
        ru = subprocess.run([str(uninstall_sh)], env=env, capture_output=True, text=True)
        self.assertEqual(ru.returncode, 0, ru.stderr)
        self.assertFalse(app_dir.exists())
        self.assertFalse(bin_link.exists())
        self.assertFalse(bin_link.is_symlink())
        self.assertFalse(icon_file.exists())
        self.assertFalse(png_file.exists())
        self.assertFalse(desktop_file.exists())
        self.assertTrue(state_file.exists())

        # Re-install legacy launcher and verify symlink + --purge-state
        subprocess.run([str(install_sh), "--legacy"], env=env, check=True, capture_output=True)
        self.assertTrue(bin_link.is_symlink())
        self.assertEqual(bin_link.resolve(), (ROOT / "almond-gui").resolve())
        hr = subprocess.run([str(bin_link), "--help"], cwd="/tmp", capture_output=True, text=True)
        self.assertEqual(hr.returncode, 0, hr.stderr)
        self.assertIn("Almond Desktop GUI", hr.stdout)
        ru2 = subprocess.run([str(uninstall_sh), "--purge-state"], env=env, capture_output=True, text=True)
        self.assertEqual(ru2.returncode, 0, ru2.stderr)
        self.assertFalse(state_file.exists())

        # --purge-runtime removes downloaded runtimes while keeping chats and models intact
        data_root = fake_home / ".local" / "share" / "almond"
        rt_dir = data_root / "runtime"
        chats_dir = data_root / "local" / "chats"
        models_dir = data_root / "models"
        rt_dir.mkdir(parents=True)
        (rt_dir / "active.json").write_text("{}", encoding="utf-8")
        chats_dir.mkdir(parents=True)
        (chats_dir / "saved.json").write_text("{}", encoding="utf-8")
        models_dir.mkdir(parents=True)
        (models_dir / "demo.gguf").write_bytes(b"x")
        ru3 = subprocess.run([str(uninstall_sh), "--purge-runtime"], env=env, capture_output=True, text=True)
        self.assertEqual(ru3.returncode, 0, ru3.stderr)
        self.assertFalse(rt_dir.exists())
        self.assertTrue((chats_dir / "saved.json").is_file())
        self.assertTrue((models_dir / "demo.gguf").is_file())

    def test_artifacts_from_run_command(self):
        html_p = self.work_dir / "claude-code-sessioni.html"
        html_p.write_text("<h1>Sessions</h1>", encoding="utf-8")
        md_p = self.work_dir / "report.md"
        md_p.write_text("# Report", encoding="utf-8")
        svg_p = self.work_dir / "chart.svg"
        svg_p.write_text("<svg></svg>", encoding="utf-8")
        fail_p = self.work_dir / "failed.html"
        fail_p.write_text("<h1>Fail</h1>", encoding="utf-8")

        self.chat.messages.extend([
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "r1", "function": {"name": "run_command", "arguments": json.dumps({"command": "python3 gen.py"})}},
                    {"id": "r2", "function": {"name": "run_command", "arguments": json.dumps({"command": f"python3 -c \"open('{md_p}', 'w').write('x')\""})}},
                    {"id": "r3", "function": {"name": "run_command", "arguments": json.dumps({"command": "echo '<svg/>' > chart.svg"})}},
                    {"id": "r4", "function": {"name": "run_command", "arguments": json.dumps({"command": "python3 bad.py"})}},
                ],
            },
            {"role": "tool", "tool_call_id": "r1", "name": "run_command", "content": f"written: {html_p}\n[exit code 0]"},
            {"role": "tool", "tool_call_id": "r2", "name": "run_command", "content": "[exit code 0]"},
            {"role": "tool", "tool_call_id": "r3", "name": "run_command", "content": "[exit code 0]"},
            {"role": "tool", "tool_call_id": "r4", "name": "run_command", "content": f"written: {fail_p}\n[exit code 1]"},
        ])
        found = bridge._extract_chat_artifact_paths(self.chat)
        self.assertIn(str(html_p.resolve()), found)
        self.assertIn(str(md_p.resolve()), found)
        self.assertIn(str(svg_p.resolve()), found)
        self.assertNotIn(str(fail_p.resolve()), found)

    def test_preinit_state_and_sse_load_progress_replay(self):
        # Simulate pre-init state before background startup finishes picking a model
        self.chat.model = None
        st, snap = self._req("GET", "/api/state")
        self.assertEqual(st, 200)
        self.assertEqual(snap["model"], "")

        self.session.set_startup_progress("router", "starting router…", 0.5, done=False)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        conn.request("GET", f"/api/events?token={self.token}")
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        chunk = b""
        deadline = time.time() + 2.0
        while time.time() < deadline and b"event: load_progress" not in chunk:
            chunk += resp.read1(4096)
        conn.close()
        text = chunk.decode("utf-8", "replace")
        self.assertIn("event: load_progress", text)
        self.assertIn("starting router", text)

        self.session.set_startup_progress("router", "", 1.2, done=True)
        self.assertIsNone(self.session._load_progress)

    def test_no_model_loaded_session_switch_and_send(self):
        self.chats_dir.mkdir(parents=True, exist_ok=True)
        qwen_chat = self.chats_dir / "qwen-lazy.json"
        qwen_chat.write_text(json.dumps({
            "model": "qwen4-35b-a3b",
            "level": "low",
            "messages": [{"role": "user", "content": "hi"}],
            "ctx_used": 10,
            "agent": True,
        }), encoding="utf-8")

        # No model loaded yet (lazy GUI startup)
        self.chat.model = None
        self.api.load_calls.clear()

        st, res = self._req("POST", "/api/sessions/load", {"name": "qwen-lazy"})
        self.assertEqual(st, 200)
        self.assertEqual(self.api.load_calls, [])
        self.assertTrue(res["model_mismatch"])
        self.assertEqual(res["current_model"], "")

        _, state = self._req("GET", "/api/state")
        self.assertEqual(state["model"], "")
        self.assertFalse(state["model_loaded"])
        self.assertTrue(state["model_mismatch"])

        # Sending with explicit target_model loads qwen4-35b-a3b on demand
        self.api.script = [{"content": "hello from lazy load"}]
        self._req("POST", "/api/chat/send", {"text": "go", "target_model": "qwen4-35b-a3b"})
        self.assertTrue(self._wait_idle())
        self.assertEqual(self.api.load_calls, ["qwen4-35b-a3b"])
        self.assertEqual(self.chat.model["id"], "qwen4-35b-a3b")
        _, state = self._req("GET", "/api/state")
        self.assertTrue(state["model_loaded"])
        self.assertFalse(state["model_mismatch"])

    def test_generating_flag_distinguished_from_busy(self):
        # During non-turn background activity (startup / model load), busy=True and generating=False
        self.session._set_busy(True, "loading model")
        _, state = self._req("GET", "/api/state")
        self.assertTrue(state["busy"])
        self.assertFalse(state["generating"])
        self.session._set_busy(False, "")

        # During an active chat generation, both busy=True and generating=True
        ev = threading.Event()
        self.api.script = [{"wait_event": ev}]
        self._req("POST", "/api/chat/send", {"text": "Wait"})
        time.sleep(0.08)
        _, state = self._req("GET", "/api/state")
        self.assertTrue(state["busy"])
        self.assertTrue(state["generating"])
        self._req("POST", "/api/chat/stop", {})
        self.assertTrue(self._wait_idle())
        _, state = self._req("GET", "/api/state")
        self.assertFalse(state["busy"])
        self.assertFalse(state["generating"])

    def test_slash_commands_gui_parity(self):
        q = self.session.bus.subscribe()

        def drain():
            out = []
            while not q.empty():
                _, ev, data = q.get_nowait()
                out.append((ev, data))
            return out

        try:
            # Seed a conversation with thinking and a last command
            self.chat.messages = [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first answer", "reasoning_content": "step-by-step thought"},
            ]
            cli.LAST_CMD[0] = "echo hello"
            drain()

            # /thinking and /cmd emit via say()
            self._req("POST", "/api/chat/send", {"text": "/thinking"})
            self.assertTrue(self._wait_idle())
            evs = drain()
            self.assertTrue(any(e == "say" and "step-by-step thought" in str(d.get("text", "")) for e, d in evs))
            self.assertTrue(any(e == "turn_done" and d.get("is_command") is True for e, d in evs))

            self._req("POST", "/api/chat/send", {"text": "/cmd"})
            self.assertTrue(self._wait_idle())
            evs = drain()
            self.assertTrue(any(e == "say" and "echo hello" in str(d.get("text", "")) for e, d in evs))

            # /clear emits clear_view and does NOT re-emit messages
            self._req("POST", "/api/chat/send", {"text": "/clear"})
            self.assertTrue(self._wait_idle())
            evs = drain()
            self.assertTrue(any(e == "clear_view" for e, _ in evs))
            self.assertFalse(any(e == "messages" for e, _ in evs))

            # /free without arg opens modal (when routed and model loaded)
            self.chat.routed = True
            self._req("POST", "/api/chat/send", {"text": "/free"})
            self.assertTrue(self._wait_idle())
            evs = drain()
            self.assertTrue(any(e == "open_modal" and d.get("modal") == "free_gpu" for e, d in evs))

            # /edit pops last exchange and emits prefill_composer
            self._req("POST", "/api/chat/send", {"text": "/edit"})
            self.assertTrue(self._wait_idle())
            evs = drain()
            self.assertTrue(any(e == "prefill_composer" and d.get("text") == "first question" for e, d in evs))
            self.assertEqual(self.chat.messages, [])

            # /queue operates on GuiSession._msg_queue
            with self.session._lock:
                self.session._msg_queue = [
                    {"id": "q1", "text": "alpha queued", "images": [], "attachments": []},
                    {"id": "q2", "text": "beta queued", "images": [], "attachments": []},
                ]
            self.session._run_slash_command("/queue")
            evs = drain()
            self.assertTrue(any(e == "say" and "alpha queued" in str(d.get("text", "")) for e, d in evs))

            self.session._run_slash_command("/queue edit 1")
            evs = drain()
            self.assertTrue(any(e == "prefill_composer" and d.get("text") == "alpha queued" for e, d in evs))
            self.assertEqual(len(self.session._msg_queue), 1)

            self.session._run_slash_command("/queue drop 1")
            self.assertEqual(self.session._msg_queue, [])

            self.session._msg_queue.append({"id": "q3", "text": "gamma", "images": [], "attachments": []})
            self.session._run_slash_command("/queue clear")
            self.assertEqual(self.session._msg_queue, [])

            # /image attaches image that is merged into the next chat turn
            drain()
            with mock.patch.object(cli, "read_image", return_value=("data:image/png;base64,AAAA", "test.png")):
                self._req("POST", "/api/chat/send", {"text": "/image test.png"})
                self.assertTrue(self._wait_idle())
            self.assertEqual(self.chat.images, ["data:image/png;base64,AAAA"])
            self.api.script = [{"content": "saw image"}]
            self._req("POST", "/api/chat/send", {"text": "describe"})
            self.assertTrue(self._wait_idle())
            self.assertEqual(self.chat.images, [])
            user_content = self.api.requests[-1]["messages"][-1]["content"]
            self.assertIsInstance(user_content, list)
            self.assertTrue(any(p.get("type") == "image_url" for p in user_content))

            # /load switches saved session without auto-loading the saved model
            self.chats_dir.mkdir(parents=True, exist_ok=True)
            (self.chats_dir / "saved-qwen.json").write_text(json.dumps({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "from disk"}],
                "ctx_used": 10,
                "agent": True,
            }), encoding="utf-8")
            self.api.load_calls.clear()
            self._req("POST", "/api/chat/send", {"text": "/load saved-qwen full"})
            self.assertTrue(self._wait_idle())
            self.assertEqual(self.api.load_calls, [])
            self.assertEqual(self.session._chat_saved_model, "qwen4-35b-a3b")
        finally:
            self.session.bus.unsubscribe(q)

    def test_slash_commands_safe_when_no_model_loaded(self):
        self.chat.model = None
        self.chat.routed = True
        self.chat.messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        for cmd in ("/model", "/status", "/ctx", "/think high", "/nothink", "/set", "/save", "/compact", "/free", "/retry"):
            self._req("POST", "/api/chat/send", {"text": cmd})
            self.assertTrue(self._wait_idle(), f"Timed out after {cmd}")
        st, data = self._req("POST", "/api/models/free", {})
        self.assertEqual(st, 400)
        self.assertIn("no model", data.get("error", "").lower())

    def test_disabling_agent_turns_off_dependent_modes(self):
        # Enable plan, gui_use, and orch
        self._req("POST", "/api/settings", {"agent": True, "plan": True, "gui_use": True})
        self._req("POST", "/api/orch", {
            "planner": "glm-5.3-flash",
            "executor": "qwen4-35b-a3b",
            "enabled": True,
        })
        _, st = self._req("GET", "/api/state")
        self.assertTrue(st["agent"])
        self.assertTrue(st["plan"])
        self.assertTrue(st["gui_use"])
        self.assertTrue(st["orch"]["enabled"])

        # Disabling agent via settings turns off plan, gui_use, and orch
        self._req("POST", "/api/settings", {"agent": False})
        _, st = self._req("GET", "/api/state")
        self.assertFalse(st["agent"])
        self.assertFalse(st["plan"])
        self.assertFalse(st["gui_use"])
        self.assertFalse(st["orch"]["enabled"])

        # Enabling auto_approve when agent is off auto-enables agent
        self._req("POST", "/api/settings", {"auto_approve": True})
        _, st = self._req("GET", "/api/state")
        self.assertTrue(st["agent"])
        self.assertTrue(st["auto_approve"])

        # Also verify /agent off slash command turns off dependents
        self._req("POST", "/api/settings", {"plan": True, "gui_use": True})
        self._req("POST", "/api/orch", {"enabled": True})
        self._req("POST", "/api/chat/send", {"text": "/agent off"})
        self.assertTrue(self._wait_idle())
        _, st = self._req("GET", "/api/state")
        self.assertFalse(st["agent"])
        self.assertFalse(st["plan"])
        self.assertFalse(st["gui_use"])
        self.assertFalse(st["orch"]["enabled"])

    def test_instant_slash_commands_bypass_queue_and_buffer(self):
        q = self.session.bus.subscribe()

        def drain():
            out = []
            while not q.empty():
                _, ev, data = q.get_nowait()
                out.append((ev, data))
            return out

        try:
            # 1) /stats with attachments or leading space runs immediately as command, never hits the LLM
            self.api.requests.clear()
            drain()
            code, res = self._req("POST", "/api/chat/send", {
                "text": "  /STATS",
                "attachments": [{"name": "a.txt", "text": "hello"}],
            })
            self.assertEqual(code, 200)
            self.assertEqual(res.get("status"), "command")
            self.assertEqual(self.api.requests, [])
            evs = drain()
            self.assertTrue(any(e == "open_tab" and d.get("tab") == "monitor" for e, d in evs))

            # 2) While generating/busy, /stats executes immediately without queueing or interrupting
            with self.session._lock:
                self.session._busy = True
                self.session._generating = True
            try:
                drain()
                code, res = self._req("POST", "/api/chat/send", {"text": "/stats"})
                self.assertEqual(code, 200)
                self.assertEqual(res.get("status"), "command")
                self.assertEqual(self.session._msg_queue, [])
                evs = drain()
                self.assertTrue(any(e == "open_tab" and d.get("tab") == "monitor" for e, d in evs))
                self.assertFalse(any(e == "turn_done" for e, _ in evs))

                code, _ = self._req("POST", "/api/chat/command", {"command": "/stats"})
                self.assertEqual(code, 200)
                code, err = self._req("POST", "/api/chat/command", {"command": "/models"})
                self.assertEqual(code, 409)
                self.assertEqual(err.get("error"), "busy")
                code, err = self._req("POST", "/api/chat/command", {"command": "/compact"})
                self.assertEqual(code, 409)
                self.assertEqual(err.get("error"), "busy")
            finally:
                with self.session._lock:
                    self.session._busy = False
                    self.session._generating = False

            # 3) "/" alone buffers all commands into a single say() event instead of 50+ toasts
            drain()
            self._req("POST", "/api/chat/command", {"command": "/"})
            say_evs = [d.get("text", "") for e, d in drain() if e == "say"]
            self.assertEqual(len(say_evs), 1)
            self.assertIn("/stats", say_evs[0])
            self.assertIn("/help", say_evs[0])

            # 4) Uppercase /HELP succeeds (normalized to lowercase before delegating)
            drain()
            self._req("POST", "/api/chat/command", {"command": "/HELP"})
            say_evs = [d.get("text", "") for e, d in drain() if e == "say"]
            self.assertEqual(len(say_evs), 1)
            self.assertNotIn("unknown command", say_evs[0].lower())

            # 5) /system emits confirmation notice
            drain()
            self._req("POST", "/api/chat/command", {"command": "/system Be concise"})
            say_evs = [d.get("text", "") for e, d in drain() if e == "say"]
            self.assertTrue(any("updated" in s.lower() for s in say_evs))
            self.assertEqual(self.chat.system, "Be concise")
        finally:
            self.session.bus.unsubscribe(q)

    def test_new_chat_while_generating_keeps_background_running(self):
        # Start a slow turn in chat 1
        gate = threading.Event()
        entered = threading.Event()

        def slow_ask(text, images=None):
            entered.set()
            gate.wait(timeout=5.0)
            self.session._get_ctx(ctx1_id).chat.messages.append({"role": "user", "content": text})
            self.session._get_ctx(ctx1_id).chat.messages.append({"role": "assistant", "content": "bg reply"})
            return True

        ctx1_id = self.session._active_ctx.ctx_id
        self.chat.ask = slow_ask
        code, res = self._req("POST", "/api/chat/send", {"text": "long task"})
        self.assertEqual(code, 200)
        self.assertTrue(entered.wait(timeout=2.0))

        # Creating a new chat while chat 1 is running MUST NOT stop chat 1
        code, new_res = self._req("POST", "/api/chat/new", {"background": True})
        self.assertEqual(code, 200)
        self.assertTrue(new_res.get("backgrounded"))
        bg_id = new_res.get("bg_ctx_id")
        self.assertEqual(bg_id, ctx1_id)
        self.assertFalse(self.session.busy)
        self.assertEqual(self.session.chat.messages, [])

        # Chat 1 is visible in bg_chats as busy
        _, st = self._req("GET", "/api/state")
        bg_list = st.get("bg_chats") or []
        self.assertEqual(len(bg_list), 1)
        self.assertEqual(bg_list[0]["ctx_id"], ctx1_id)
        self.assertTrue(bg_list[0]["busy"])

        # Allow chat 1 to finish while we are still viewing chat 2
        gate.set()
        bg_ctx = self.session._get_ctx(ctx1_id)
        self.assertIsNotNone(bg_ctx)
        bg_ctx.worker.join(timeout=3.0)
        self.assertFalse(bg_ctx.busy)
        self.assertTrue(bg_ctx.done_unread)
        self.assertEqual(self.session.chat.messages, [])

        # Switch back into chat 1 and confirm its completed reply is intact
        code, sw = self._req("POST", "/api/sessions/switch-ctx", {"ctx_id": ctx1_id})
        self.assertEqual(code, 200)
        self.assertTrue(sw.get("ok"))
        self.assertTrue(any(m.get("content") == "bg reply" for m in self.session.chat.messages))

    def test_edit_at_truncates_later_history(self):
        self.chat.messages = [
            {"role": "user", "content": "msg 1"},
            {"role": "assistant", "content": "ans 1"},
            {"role": "user", "content": "msg 2"},
            {"role": "assistant", "content": "ans 2"},
            {"role": "user", "content": "msg 3"},
            {"role": "assistant", "content": "ans 3"},
        ]
        self.chat.ctx_used = 236600
        # Reject assistant message index
        code, res = self._req("POST", "/api/chat/edit", {"index": 1})
        self.assertEqual(code, 200)
        self.assertFalse(res.get("ok"))
        # Edit earlier user message (index 2: "msg 2")
        code, res = self._req("POST", "/api/chat/edit", {"index": 2})
        self.assertEqual(code, 200)
        self.assertTrue(res.get("ok"))
        self.assertEqual(res.get("text"), "msg 2")
        self.assertEqual(res.get("dropped"), 3)
        self.assertEqual(
            [m["content"] for m in self.chat.messages],
            ["msg 1", "ans 1"],
        )
        # ctx_used must shrink so should_compact() is NOT falsely triggered on the next send
        self.assertLess(self.chat.ctx_used, 20000)

    def test_switch_session_while_model_loading_syncs_loaded_model(self):
        self.chats_dir.mkdir(parents=True, exist_ok=True)
        (self.chats_dir / "saved-while-load.json").write_text(json.dumps({
            "model": "mistral-5-flash",
            "messages": [{"role": "user", "content": "hi from saved"}],
            "ctx_used": 10,
            "agent": True,
        }), encoding="utf-8")
        gate = threading.Event()
        entered = threading.Event()

        def slow_pick(model):
            entered.set()
            gate.wait(timeout=5.0)
            origin.chat.model = {"id": model, "max_context": 262144}
            origin.chat.models = [{"id": model, "status": {"value": "loaded"}}]

        origin = self.session._active_ctx
        origin.chat.pick = slow_pick
        code, _ = self._req("POST", "/api/models/pick", {"model": "mistral-5-flash"})
        self.assertEqual(code, 200)
        self.assertTrue(entered.wait(timeout=2.0))

        # Switching to a saved chat while model is loading must succeed immediately
        code, res = self._req("POST", "/api/sessions/load", {"name": "saved-while-load", "background": True})
        self.assertEqual(code, 200)
        self.assertTrue(res.get("ok"))
        self.assertEqual(self.session.chat.name, "saved-while-load")
        self.assertFalse(self.session.busy)
        # Empty loading chat parked in background must not appear as a ghost "New chat" in sidebar
        self.assertEqual(self.session._bg_chats_snapshot(), [])

        # When model loading finishes, the active chat receives the loaded model and no ghost bg ctx remains
        gate.set()
        deadline = time.monotonic() + 3.0
        while origin.busy and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(origin.busy)
        self.assertEqual((self.session.chat.model or {}).get("id"), "mistral-5-flash")
        self.assertEqual(self.session._bg_chats_snapshot(), [])

    def test_run_command_approval_has_preview_and_no_say_leak(self):
        long_cmd = (
            "python3 - <<'PY'\n"
            "from pathlib import Path\n"
            "p = Path('index.html')\n"
            "text = p.read_text(encoding='utf-8')\n"
            "print('length:', len(text))\n"
            "assert len(text) > 0, 'empty file'\n"
            "# extra lines to ensure length > 250 chars so old code would leak to notices\n"
            "print('validation complete - no issues found in html structure')\n"
            "PY\n"
            "node --check /tmp/inline.js"
        )
        self.assertGreater(len(long_cmd), 250)
        q = self.session.bus.subscribe()
        try:
            self.api.script = [
                {"tool_calls": [{"id": "rc1", "name": "run_command", "arguments": {"command": long_cmd}}]},
                {"content": "Skipped."},
            ]
            self._req("POST", "/api/chat/send", {"text": "Run validation"})
            gate = self._wait_gate("approval")
            self.assertEqual(gate["name"], "run_command")
            self.assertNotEqual(gate["what"], "run it")
            self.assertIn(str(self.work_dir), gate["what"])
            self.assertTrue(gate["preview"].startswith("$ python3"))
            self.assertIn("node --check /tmp/inline.js", gate["preview"])

            events = []
            while not q.empty():
                _, ev, data = q.get_nowait()
                events.append((ev, data))
            self.assertFalse(
                any(ev == "say" and "$ python3" in str(data.get("text", "")) for ev, data in events),
                "run_command leaked raw command into say() notice",
            )
            self._req("POST", "/api/gate/respond", {"gate_id": gate["gate_id"], "decision": "n"})
            self.assertTrue(self._wait_idle())
        finally:
            self.session.bus.unsubscribe(q)

    def test_git_status_and_diff_endpoints(self):
        import subprocess
        # Initially not a git repo
        st, data = self._req("GET", "/api/git/status")
        self.assertEqual(st, 200)
        self.assertFalse(data["is_repo"])

        # Init temp repo
        subprocess.run(["git", "-C", str(self.work_dir), "init", "-b", "main"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.work_dir), "config", "user.email", "t@example.com"], check=True)
        subprocess.run(["git", "-C", str(self.work_dir), "config", "user.name", "Tester"], check=True)
        a_file = self.work_dir / "a.txt"
        a_file.write_text("one\ntwo\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(self.work_dir), "add", "a.txt"], check=True)
        subprocess.run(["git", "-C", str(self.work_dir), "commit", "-m", "init"], check=True, capture_output=True)

        # Unstaged modification, staged addition, untracked html
        a_file.write_text("one\ntwo modified\n", encoding="utf-8")
        s_file = self.work_dir / "staged.txt"
        s_file.write_text("staged line\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(self.work_dir), "add", "staged.txt"], check=True)
        (self.work_dir / "new.html").write_text("<h1>Hi</h1>\n", encoding="utf-8")

        st, gs = self._req("GET", "/api/git/status")
        self.assertEqual(st, 200)
        self.assertTrue(gs["is_repo"])
        self.assertEqual(gs["branch"], "main")
        self.assertEqual([x["path"] for x in gs["staged"]], ["staged.txt"])
        self.assertEqual([x["path"] for x in gs["unstaged"]], ["a.txt"])
        self.assertEqual(gs["unstaged"][0]["additions"], 1)
        self.assertEqual(gs["unstaged"][0]["deletions"], 1)
        self.assertEqual([x["path"] for x in gs["untracked"]], ["new.html"])
        self.assertTrue(gs["untracked"][0]["previewable"])
        self.assertEqual(len(gs["recent_commits"]), 1)

        # Diffs for all 3 scopes + traversal rejection
        st, d1 = self._req("GET", "/api/git/diff?path=a.txt&scope=unstaged")
        self.assertEqual(st, 200)
        self.assertIn("+two modified", d1["diff"])
        st, d2 = self._req("GET", "/api/git/diff?path=staged.txt&scope=staged")
        self.assertEqual(st, 200)
        self.assertIn("+staged line", d2["diff"])
        st, d3 = self._req("GET", "/api/git/diff?path=new.html&scope=untracked")
        self.assertEqual(st, 200)
        self.assertIn("+<h1>Hi</h1>", d3["diff"])
        st, _ = self._req("GET", "/api/git/diff?path=../secret.txt&scope=unstaged")
        self.assertEqual(st, 403)

    def test_artifacts_discovery_and_secure_serving(self):
        # 1x1 PNG
        png_bytes = bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
            "0000000a49444154789c63000100000500010d0a2db40000000049454e44ae426082"
        )
        html_file = self.work_dir / "landing.html"
        html_file.write_text("<!doctype html><html><body><h1>Hello Artifact</h1></body></html>", encoding="utf-8")
        img_file = self.work_dir / "logo.png"
        img_file.write_bytes(png_bytes)
        md_file = self.work_dir / "notes.md"
        md_file.write_text("# Notes\n\nSome text.", encoding="utf-8")

        denied_file = self.work_dir / "denied.html"
        denied_file.write_text("<h1>Denied</h1>", encoding="utf-8")

        # Mark landing.html as created (succeeded) and denied.html as denied in current chat
        self.chat.messages.extend([
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "tc1", "function": {"name": "write_file", "arguments": json.dumps({"path": "landing.html", "content": "..."})}},
                    {"id": "tc2", "function": {"name": "write_file", "arguments": json.dumps({"path": "denied.html", "content": "..."})}},
                ],
            },
            {"role": "tool", "tool_call_id": "tc1", "name": "write_file", "content": "wrote landing.html"},
            {"role": "tool", "tool_call_id": "tc2", "name": "write_file", "content": "denied by the user"},
        ])

        st, arts = self._req("GET", "/api/artifacts")
        self.assertEqual(st, 200)
        names = [x["name"] for x in arts["items"]]
        self.assertEqual(names, ["landing.html"])
        self.assertTrue(arts["items"][0]["from_chat"])
        self.assertEqual(arts["items"][0]["kind"], "html")
        self.assertNotIn("logo.png", names)
        self.assertNotIn("notes.md", names)
        self.assertNotIn("denied.html", names)

        # Authenticated workspace iframe route + security checks
        st, body = self._req("GET", f"/api/workspace/{self.token}/landing.html", token=None)
        self.assertEqual(st, 200)
        self.assertIn("Hello Artifact", body)
        st, _ = self._req("GET", "/api/workspace/wrong-tok/landing.html", token=None)
        self.assertEqual(st, 401)
        st, _ = self._req("GET", f"/api/workspace/{self.token}/../etc/passwd", token=None)
        self.assertEqual(st, 403)

        # Raw & text endpoints + outside-workspace rejection
        st, txt_data = self._req("GET", f"/api/artifact/text?path={html_file}")
        self.assertEqual(st, 200)
        self.assertEqual(txt_data["kind"], "html")
        self.assertIn("Hello Artifact", txt_data["text"])

        st, raw_data = self._req("GET", f"/api/artifact/raw?path={img_file}")
        self.assertEqual(st, 200)

        st, _ = self._req("GET", "/api/artifact/text?path=/etc/passwd")
        self.assertEqual(st, 403)
        st, _ = self._req("GET", "/api/artifact/raw?path=/etc/passwd")
        self.assertEqual(st, 403)

    def test_ui_prefs_persist_across_restarts(self):
        # Save prefs via API
        st, saved = self._req("POST", "/api/ui-prefs", {
            "theme": "light",
            "lang": "fr",
            "sidebar_w": 340,
            "inspector_w": 460,
            "inspector_open": True,
            "inspector_tab": "git",
        })
        self.assertEqual(st, 200)
        self.assertEqual(saved["theme"], "light")
        self.assertEqual(saved["lang"], "fr")
        self.assertEqual(saved["sidebar_w"], 340)
        self.assertEqual(saved["inspector_w"], 460)
        self.assertTrue(saved["inspector_open"])
        self.assertEqual(saved["inspector_tab"], "git")

        # GET /api/ui-prefs and GET /api/state reflect saved prefs
        st, got = self._req("GET", "/api/ui-prefs")
        self.assertEqual(st, 200)
        self.assertEqual(got, saved)
        st, state = self._req("GET", "/api/state")
        self.assertEqual(state["ui_prefs"], saved)

        # Served index.html gets theme and saved column widths baked in (zero flash)
        st, html = self._req("GET", "/", token=None)
        self.assertEqual(st, 200)
        self.assertIn('data-theme="light"', html)
        self.assertIn("--sidebar-w:340px", html)
        self.assertIn("--inspector-w:460px", html)

        # Simulate a brand-new server launch on a different ephemeral port
        srv2 = bridge.create_server(self.session, port=0)
        port2 = srv2.server_address[1]
        self.assertNotEqual(port2, self.port)
        threading.Thread(target=srv2.serve_forever, daemon=True).start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port2, timeout=5)
            conn.request("GET", "/api/state", headers={"X-Almond-Token": self.token})
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            conn.close()
            self.assertEqual(resp.status, 200)
            self.assertEqual(data["ui_prefs"], saved)
        finally:
            srv2.shutdown()
            srv2.server_close()

        # Reset & clamping
        st, upd = self._req("POST", "/api/ui-prefs", {"sidebar_w": None, "inspector_w": 9999})
        self.assertEqual(st, 200)
        self.assertNotIn("sidebar_w", upd)
        self.assertEqual(upd["inspector_w"], 720)

    def test_todo_suppresses_say_and_handles_slash_todo(self):
        q = self.session.bus.subscribe()

        def drain():
            out = []
            while not q.empty():
                _, ev, data = q.get_nowait()
                out.append((ev, data))
            return out

        try:
            drain()
            res = self.chat.agent.t_todo_write([
                {"content": "Step one", "status": "completed"},
                {"content": "Step two", "status": "in_progress"},
            ])
            self.assertIn("1 of 2 completed", res)
            evs = drain()
            self.assertFalse(any(e == "say" for e, _ in evs))
            self.assertTrue(any(e == "tasks_changed" and len(d.get("todo", [])) == 2 for e, d in evs))

            self.session._run_slash_command("/todo")
            evs = drain()
            self.assertFalse(any(e == "say" for e, _ in evs))
            self.assertTrue(any(e == "todo_focus" for e, _ in evs))

            self.session._run_slash_command("/todo clear")
            evs = drain()
            self.assertFalse(any(e == "say" for e, _ in evs))
            self.assertEqual(cli.TODO, [])
            self.assertTrue(any(e == "tasks_changed" and d.get("todo") == [] for e, d in evs))
        finally:
            self.session.bus.unsubscribe(q)

    def test_thinking_settings_persist_and_inject_css(self):
        st, _ = self._req("POST", "/api/settings", {"show_thinking": False, "think_lines": 6})
        self.assertEqual(st, 200)
        st, state = self._req("GET", "/api/state")
        self.assertEqual(st, 200)
        self.assertFalse(state["show_thinking"])
        self.assertEqual(state["think_lines"], 6)
        self.assertFalse(state["ui_prefs"]["show_thinking"])
        self.assertEqual(state["ui_prefs"]["think_lines"], 6)

        st, html = self._req("GET", "/", token=None)
        self.assertEqual(st, 200)
        self.assertIn("--think-max-h:calc(6 * 1.5em + 4px)", html)

        # Clamping upper bound
        self._req("POST", "/api/settings", {"think_lines": 250})
        _, state = self._req("GET", "/api/state")
        self.assertEqual(state["think_lines"], 100)

        # 0 = all lines (no max-height)
        self._req("POST", "/api/settings", {"show_thinking": True, "think_lines": 0})
        _, html = self._req("GET", "/", token=None)
        self.assertIn("--think-max-h:none", html)

    def test_server_url_parsing_and_api_https_base_path(self):
        p1 = bridge.parse_server_url("192.168.1.50", 9000)
        self.assertEqual(p1["url"], "http://192.168.1.50:9000")
        self.assertEqual(p1["host"], "192.168.1.50")
        self.assertEqual(p1["port"], 9000)

        p2 = bridge.parse_server_url("https://gpu.example.com/almond/v1")
        self.assertEqual(p2["url"], "https://gpu.example.com/almond")
        self.assertEqual(p2["port"], 443)
        self.assertEqual(p2["base_path"], "/almond")

        api_https = cli.Api("https://gpu.example.com/almond/v1", "secret")
        self.assertEqual(api_https.scheme, "https")
        self.assertEqual(api_https.port, 443)
        self.assertEqual(api_https.base_path, "/almond")
        self.assertEqual(api_https._full_path("/health"), "/almond/health")

        for bad_url, bad_port in (("", None), ("ftp://host", None), ("http://host name", None), ("http://host", 70000), ("http://host", "abc")):
            with self.assertRaises(ValueError):
                bridge.parse_server_url(bad_url, bad_port)

    def test_server_settings_test_save_keep_clear_and_reset(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        seen_auth = []

        class _MockRemote(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                seen_auth.append(self.headers.get("Authorization") or "")
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "version": "9.9.9", "routed": True}).encode("utf-8")
                elif self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "remote-model", "status": {"value": "loaded"}, "max_context": 32768}]}).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        remote = HTTPServer(("127.0.0.1", 0), _MockRemote)
        rport = remote.server_address[1]
        rt = threading.Thread(target=remote.serve_forever, daemon=True)
        rt.start()
        try:
            # Test connection without saving
            st, tr = self._req("POST", "/api/server/test", {
                "url": "http://127.0.0.1",
                "port": rport,
                "api_key": "my-lan-key",
            })
            self.assertEqual(st, 200)
            self.assertTrue(tr["ok"])
            self.assertEqual(tr["version"], "9.9.9")
            self.assertTrue(tr["routed"])
            self.assertEqual(seen_auth[-1], "Bearer my-lan-key")

            # Reject invalid port cleanly
            st, _ = self._req("POST", "/api/server", {"url": "http://127.0.0.1", "port": 99999})
            self.assertEqual(st, 400)

            # Save & hot-swap to remote server
            st, sr = self._req("POST", "/api/server", {
                "url": "http://127.0.0.1",
                "port": rport,
                "api_key": "my-lan-key",
                "save": True,
            })
            self.assertEqual(st, 200)
            self.assertTrue(sr["reachable"])
            self.assertEqual(sr["server"]["port"], rport)
            self.assertTrue(sr["server"]["has_api_key"])
            self.assertNotIn("my-lan-key", json.dumps(sr))

            # Verify file exists with 0600 permissions
            cfg_path = bridge._server_cfg_path()
            self.assertTrue(cfg_path.is_file())
            self.assertEqual(oct(cfg_path.stat().st_mode & 0o777), "0o600")

            # Re-saving without api_key preserves saved key
            st, sr2 = self._req("POST", "/api/server", {"url": "http://127.0.0.1", "port": rport, "save": True})
            self.assertEqual(st, 200)
            self.assertTrue(sr2["server"]["has_api_key"])
            self.assertEqual(seen_auth[-1], "Bearer my-lan-key")

            # GET /api/server and /api/state never expose raw secret
            st, g = self._req("GET", "/api/server")
            self.assertEqual(st, 200)
            self.assertTrue(g["has_api_key"])
            self.assertNotIn("my-lan-key", json.dumps(g))

            # Clear API key explicitly
            st, sr3 = self._req("POST", "/api/server", {"url": "http://127.0.0.1", "port": rport, "clear_api_key": True})
            self.assertEqual(st, 200)
            self.assertFalse(sr3["server"]["has_api_key"])

            # Reset to default removes saved config file
            st, rr = self._req("POST", "/api/server", {"reset": True, "save": True})
            self.assertEqual(st, 200)
            self.assertEqual(rr["server"]["url"], "http://127.0.0.1:8150")
            self.assertEqual(rr["server"]["source"], "default")
            self.assertFalse(cfg_path.exists())

            # Updating data_dir persists in gui-prefs.json and updates cli.ROOT / cli.CHATS
            orig_root, orig_chats = cli.ROOT, cli.CHATS
            try:
                custom_root = self.tmp_dir / "custom-almond"
                st, dr = self._req("POST", "/api/server", {
                    "url": "http://127.0.0.1:8150",
                    "data_dir": str(custom_root),
                    "models_dir": str(self.tmp_dir / "models"),
                    "server_mode": "bundled",
                    "auto_start_router": False,
                    "save": True,
                })
                self.assertEqual(st, 200)
                self.assertEqual(Path(dr["server"]["data_dir"]), custom_root.resolve())
                self.assertEqual(Path(dr["server"]["chats_dir"]), (custom_root / "local" / "chats").resolve())
                self.assertEqual(cli.CHATS, (custom_root / "local" / "chats").resolve())
                self.assertEqual(bridge.load_ui_prefs().get("data_dir"), str(custom_root.resolve()))
                self.assertEqual(dr["server"]["server_mode"], "bundled")
                self.assertEqual(dr["server"]["models_dir"], str(self.tmp_dir / "models"))
                self.assertIn("router_json", dr["server"]["runtime_checks"])
                self.assertFalse(dr["server"]["auto_start_router"])
                self.assertFalse(bridge.load_ui_prefs().get("auto_start_router"))
            finally:
                cli.ROOT, cli.CHATS = orig_root, orig_chats
        finally:
            remote.shutdown()
            remote.server_close()

    def test_models_and_runtime_manager_endpoints(self):
        # Local models list & HF token storage (never returned raw, 0600 mode)
        st, d = self._req("GET", "/api/models-mgr/local")
        self.assertEqual(st, 200)
        self.assertIn("models_dir", d)
        self.assertIn("free_bytes", d)

        st, tr = self._req("POST", "/api/models-mgr/hf-token", {"token": "hf_super_secret"})
        self.assertEqual(st, 200)
        self.assertTrue(tr["has_hf_token"])
        self.assertNotIn("hf_super_secret", json.dumps(tr))
        cfg_path = bridge._server_cfg_path()
        self.assertEqual(oct(cfg_path.stat().st_mode & 0o777), "0o600")

        st, d2 = self._req("GET", "/api/models-mgr/local")
        self.assertEqual(st, 200)
        self.assertTrue(d2["has_hf_token"])
        self.assertNotIn("hf_super_secret", json.dumps(d2))

        st, tc = self._req("POST", "/api/models-mgr/hf-token", {"clear": True})
        self.assertEqual(st, 200)
        self.assertFalse(tc["has_hf_token"])

        # Runtime status & safe removal guard
        st, rs = self._req("GET", "/api/runtime/status")
        self.assertEqual(st, 200)
        self.assertIn("os", rs)
        self.assertIn("installed", rs)
        st, rm_err = self._req("POST", "/api/runtime/remove", {"id": "local-repo", "version": "local"})
        self.assertEqual(st, 400)
        self.assertIn("refusing", rm_err.get("error", "").lower())

        # Catalog endpoint returns structured response even offline
        with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
            st, cat = self._req("GET", "/api/runtime/catalog?refresh=1")
            self.assertEqual(st, 200)
            self.assertFalse(cat["ok"])
            self.assertEqual(cat["releases"], [])

        # Set custom models dir, reject nonexistent dir, and reset to default
        alt_models = self.tmp_dir / "alt-models"
        alt_models.mkdir(parents=True)
        orig_mdir = os.environ.get("ALMOND_MODELS_DIR")
        try:
            st, bad = self._req("POST", "/api/models-mgr/models-dir", {"path": str(self.tmp_dir / "missing")})
            self.assertEqual(st, 400)
            st, ms = self._req("POST", "/api/models-mgr/models-dir", {"path": str(alt_models)})
            self.assertEqual(st, 200)
            self.assertTrue(ms["is_custom_models_dir"])
            self.assertEqual(Path(ms["models_dir"]), alt_models.resolve())
            self.assertEqual(Path(os.environ["ALMOND_MODELS_DIR"]), alt_models.resolve())
            st, mr = self._req("POST", "/api/models-mgr/models-dir", {"reset": True})
            self.assertEqual(st, 200)
            self.assertFalse(mr["is_custom_models_dir"])
            self.assertEqual(Path(mr["models_dir"]), Path(mr["default_models_dir"]))
            self.assertIsNone(os.environ.get("ALMOND_MODELS_DIR"))
        finally:
            if orig_mdir is None:
                os.environ.pop("ALMOND_MODELS_DIR", None)
            else:
                os.environ["ALMOND_MODELS_DIR"] = orig_mdir

        # _has_engine() and auto-start trigger on runtime download completion
        orig_exe = os.environ.get("ALMOND_ENGINE_BIN")
        ev = threading.Event()
        with mock.patch.object(cli, "ROOT", self.tmp_dir):
            try:
                os.environ.pop("ALMOND_ENGINE_BIN", None)
                self.assertFalse(self.session._has_engine())
                fake_eng = self.tmp_dir / "almond-engine"
                fake_eng.write_bytes(b"#!/bin/sh\necho ok\n")
                os.chmod(fake_eng, 0o755)
                os.environ["ALMOND_ENGINE_BIN"] = str(fake_eng)
                self.assertTrue(self.session._has_engine())

                self.session._server_reachable = False
                self.session._try_start_router_fn = ev.set
                self.session._on_download_update({"kind": "runtime", "status": "done", "id": "j1"})
                self.assertTrue(ev.wait(timeout=2.0), "expected auto-start router callback on runtime install done")
            finally:
                self.session._try_start_router_fn = None
                self.session._server_reachable = True
                if orig_exe is None:
                    os.environ.pop("ALMOND_ENGINE_BIN", None)
                else:
                    os.environ["ALMOND_ENGINE_BIN"] = orig_exe

    def test_send_with_no_model_clears_busy_without_looping(self):
        """Sending when no model is loaded must emit the error once and clear busy/generating (no infinite loop)."""
        self.session.chat.model = None
        notices: list[str] = []
        orig_on_say = self.session.hook.on_say
        def _capture_say(text: str):
            notices.append(text)
            orig_on_say(text)
        self.session.hook.on_say = _capture_say
        try:
            st, res = self._req("POST", "/api/chat/send", {"text": "hello without model"})
            self.assertEqual(st, 200)
            self.assertEqual(res["status"], "started")
            deadline = time.monotonic() + 3.0
            while self.session.busy and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertFalse(self.session.busy, "worker must exit and clear busy when no model is loaded")
            self.assertFalse(self.session._generating)
            self.assertEqual(
                [n for n in notices if "no model loaded" in n],
                ["error: no model loaded; select a model first"],
            )
        finally:
            self.session.hook.on_say = orig_on_say

    def test_load_session_during_startup_keeps_single_ctx_and_syncs_routed(self):
        """Opening a saved chat while router startup is still running must not park an empty startup ctx."""
        self.chats_dir.mkdir(parents=True, exist_ok=True)
        saved = self.chats_dir / "20270101-1156-saved-chat.json"
        saved.write_text(json.dumps({
            "model": "qwen-test",
            "level": "high",
            "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        }), encoding="utf-8")
        self.session.chat.model = None
        self.session.chat.models = []
        self.session.chat.routed = False
        self.session._set_busy(True, "starting")
        try:
            res = self.session.load_session(saved, background=True)
            self.assertTrue(res["ok"])
            self.assertFalse(res.get("backgrounded"))
            self.assertEqual(len(self.session._bg_ctxs), 0)
            # Startup finishes and refreshes active session + syncs contexts
            self.session.chat.refresh()
            self.session.sync_server_state(self.session.chat)
        finally:
            self.session._set_busy(False, "")
        snap = self.session.state_snapshot()
        self.assertTrue(snap["routed"])
        self.assertGreater(len(snap["models"]), 0)
        self.assertEqual(snap["chat_saved_model"], "qwen-test")
        self.assertTrue(snap["model_mismatch"])

    def test_busy_label_is_loading_while_switching_model_on_send(self):
        """When send triggers a model load via target_model, busy_label must be 'loading' instead of 'thinking'."""
        seen_labels: list[str] = []
        entered = threading.Event()
        release = threading.Event()
        orig_pick = self.session.chat.pick

        def _slow_pick(name: str):
            seen_labels.append(self.session._busy_label)
            entered.set()
            release.wait(timeout=3.0)
            return orig_pick(name)

        self.session.chat.model = None
        self.api.script = [{"content": "Ready and answered."}]
        with mock.patch.object(self.session.chat, "pick", side_effect=_slow_pick):
            st, res = self._req("POST", "/api/chat/send", {"text": "hi", "target_model": "qwen-test"})
            self.assertEqual(st, 200)
            self.assertEqual(res["status"], "started")
            self.assertTrue(entered.wait(timeout=2.0))
            self.assertEqual(self.session.state_snapshot()["busy_label"], "loading")
            release.set()
            self.assertTrue(self._wait_idle())
        self.assertEqual(seen_labels, ["loading"])
        self.assertEqual(self.session.state_snapshot()["busy_label"], "")

    def test_step_limit_and_goal_limit_persist_as_chat_notices(self):
        """Step/goal limit messages must be stored in ctx.notices with persist=True so GUI shows them in chat."""
        q = self.session.bus.subscribe()
        try:
            self.session.hook.on_say("[the agent stopped after 50 steps; /long for more]")
            self.session.hook.on_say("[goal not reached after 20 rounds; send a message to go on, /goal clear to drop it]")
            notices = self.session._active_ctx.notices
            self.assertEqual(len(notices), 2)
            self.assertTrue(notices[0]["persist"])
            self.assertEqual(notices[0]["kind"], "step_limit")
            self.assertEqual(notices[0]["steps"], 50)
            self.assertTrue(notices[0]["can_long"])
            self.assertTrue(notices[1]["persist"])
            self.assertEqual(notices[1]["kind"], "goal_limit")
            self.assertEqual(notices[1]["rounds"], 20)
        finally:
            self.session.bus.unsubscribe(q)

    def test_workspace_files_mention_search_and_attachment_security(self):
        """GET /api/files/list lists/ranks workspace files and POST /api/files/read enforces workspace bounds."""
        sub = self.work_dir / "src"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "app.py").write_text("print('hi')\n", encoding="utf-8")
        (sub / "helper.py").write_text("def f(): return 1\n", encoding="utf-8")
        (sub / "blob.bin").write_bytes(b"\x00\x01\x02\x03")
        skip = self.work_dir / "node_modules"
        skip.mkdir(parents=True, exist_ok=True)
        (skip / "ignored.js").write_text("x", encoding="utf-8")
        (self.work_dir / "pic.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")

        st, res = self._req("GET", "/api/files/list?q=app&limit=10")
        self.assertEqual(st, 200)
        paths = [f["path"] for f in res["files"]]
        self.assertIn("src/app.py", paths)
        self.assertNotIn("node_modules/ignored.js", paths)

        st, all_res = self._req("GET", "/api/files/list?q=&limit=20")
        self.assertEqual(st, 200)
        all_paths = [f["path"] for f in all_res["files"]]
        self.assertNotIn("node_modules/ignored.js", all_paths)
        pic = next(f for f in all_res["files"] if f["path"] == "pic.png")
        self.assertTrue(pic["is_image"])

        st, att = self._req("POST", "/api/files/read", {"path": "src/app.py"})
        self.assertEqual(st, 200)
        self.assertEqual(att["kind"], "file")
        self.assertEqual(att["name"], "src/app.py")
        self.assertEqual(att["text"], "print('hi')\n")

        st, img_att = self._req("POST", "/api/files/read", {"path": "pic.png"})
        self.assertEqual(st, 200)
        self.assertEqual(img_att["kind"], "image")
        self.assertTrue(img_att["dataUrl"].startswith("data:image/png;base64,"))

        st, bin_err = self._req("POST", "/api/files/read", {"path": "src/blob.bin"})
        self.assertEqual(st, 415)

        st, esc = self._req("POST", "/api/files/read", {"path": "../outside.txt"})
        self.assertEqual(st, 403)
        st, abs_esc = self._req("POST", "/api/files/read", {"path": "/etc/passwd"})
        self.assertEqual(st, 403)

    def test_archived_messages_before_compaction(self):
        self.chat.name = "compacted-demo"
        keep = self.chats_dir / "compacted"
        keep.mkdir(parents=True, exist_ok=True)
        (keep / "compacted-demo-20270101-125153.json").write_text(json.dumps({
            "model": "qwen4-35b-a3b",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Old question with screenshot"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": "Old reply",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                    }],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "x" * 9000},
            ],
        }), encoding="utf-8")
        self.chat.messages = [
            {"role": "user", "content": cli.COMPACT_HEAD + "Summary text" + cli.COMPACT_TAIL},
            {"role": "assistant", "content": "Active reply"},
        ]

        st_code, state = self._req("GET", "/api/state")
        self.assertEqual(st_code, 200)
        self.assertEqual(state["compacted_count"], 1)
        self.assertTrue(state["compacted_sig"].startswith("compacted-demo|"))

        # Live /api/messages MUST stay strictly untouched (no archived messages leaked into context).
        st_code, live = self._req("GET", "/api/messages")
        self.assertEqual(st_code, 200)
        self.assertEqual(len(live["messages"]), 2)
        self.assertTrue(all(not m.get("archived") for m in live["messages"]))

        # Archived payload omits base64 images by default and truncates huge tool outputs.
        st_code, arch = self._req("GET", "/api/chat/archived")
        self.assertEqual(st_code, 200)
        self.assertEqual(arch["compacted_count"], 1)
        self.assertFalse(arch["include_images"])
        self.assertEqual(arch["image_count"], 1)
        msgs = arch["messages"]
        self.assertEqual(len(msgs), 4)  # 3 archived messages + 1 _compacted divider
        self.assertTrue(all(m.get("archived") for m in msgs))
        self.assertEqual(msgs[0]["text"], "Old question with screenshot")
        self.assertEqual(msgs[0]["images"], [])
        self.assertEqual(msgs[0]["archived_image_count"], 1)
        self.assertIn("truncated in archive view", msgs[2]["text"])
        self.assertLess(len(msgs[2]["text"]), 8100)
        self.assertEqual(msgs[3]["role"], "_compacted")
        self.assertEqual(msgs[3]["when"], "2027-01-01 12:51")

        # On-demand ?images=1 restores inline images.
        st_code, arch_img = self._req("GET", "/api/chat/archived?images=1")
        self.assertEqual(st_code, 200)
        self.assertTrue(arch_img["include_images"])
        self.assertEqual(arch_img["image_count"], 0)
        self.assertEqual(arch_img["messages"][0]["images"], ["data:image/png;base64,AAAA"])

        # Cache hit check
        cached_a = self.session.archived_messages_payload(include_images=False)
        cached_b = self.session.archived_messages_payload(include_images=False)
        self.assertIs(cached_a, cached_b)

    def test_chat_password_lock(self):
        self.chats_dir.mkdir(parents=True, exist_ok=True)
        secret_file = self.chats_dir / "secret-chat.json"
        secret_file.write_text(json.dumps({
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "user", "content": "top secret note"},
                {"role": "assistant", "content": "wrote notes.md"},
            ],
            "ctx_used": 100,
            "agent": True,
        }), encoding="utf-8")

        # 1) Set password on saved chat
        st_code, res = self._req("POST", "/api/sessions/lock", {
            "name": "secret-chat",
            "action": "set",
            "password": "my secret 123",
        })
        self.assertEqual(st_code, 200)
        self.assertTrue(res["locked"])

        # Never leak salt/hash in /api/sessions
        st_code, sess = self._req("GET", "/api/sessions")
        self.assertEqual(st_code, 200)
        entry = next(s for s in sess["sessions"] if s["name"] == "secret-chat")
        self.assertTrue(entry["locked"])
        self.assertFalse(entry["unlocked"])
        self.assertNotIn("password_lock", entry)
        self.assertNotIn("hash", entry)
        self.assertNotIn("salt", entry)

        # Locked chat is skipped from cross-session artifact listing
        st_code, all_art = self._req("GET", "/api/artifacts/all")
        self.assertEqual(st_code, 200)
        self.assertFalse(any(a["source_chat"] == "secret-chat" for a in all_art["items"]))

        # 2) Loading without password -> 423; wrong password -> 403; correct -> 200
        st_code, err_req = self._req("POST", "/api/sessions/load", {"name": "secret-chat"})
        self.assertEqual(st_code, 423)
        self.assertEqual(err_req["error"], "password_required")
        self.assertNotEqual(self.chat.name, "secret-chat")

        st_code, err_bad = self._req("POST", "/api/sessions/load", {"name": "secret-chat", "password": "wrong"})
        self.assertEqual(st_code, 403)
        self.assertEqual(err_bad["error"], "invalid_password")
        self.assertNotEqual(self.chat.name, "secret-chat")

        st_code, ok_load = self._req("POST", "/api/sessions/load", {"name": "secret-chat", "password": "my secret 123"})
        self.assertEqual(st_code, 200)
        self.assertTrue(ok_load["ok"])
        self.assertEqual(self.chat.name, "secret-chat")

        # 3) Saving unlocked chat preserves password_lock
        self.chat.messages.append({"role": "user", "content": "follow up"})
        self.chat.save()
        saved_disk = json.loads(secret_file.read_text(encoding="utf-8"))
        self.assertIn("password_lock", saved_disk)
        self.assertEqual(saved_disk["password_lock"]["alg"], "scrypt")

        # 4) Explicit lock closes the active chat and re-locks it
        st_code, lock_res = self._req("POST", "/api/sessions/lock", {"name": "secret-chat", "action": "lock"})
        self.assertEqual(st_code, 200)
        self.assertTrue(lock_res["closed"])
        self.assertIsNone(self.chat.name)
        self.assertEqual(self.chat.messages, [])

        # Re-open now requires password again
        st_code, _ = self._req("POST", "/api/sessions/load", {"name": "secret-chat"})
        self.assertEqual(st_code, 423)

        # 5) Delete locked chat requires password
        st_code, _ = self._req("POST", "/api/sessions/delete", {"name": "secret-chat"})
        self.assertEqual(st_code, 423)
        st_code, _ = self._req("POST", "/api/sessions/delete", {"name": "secret-chat", "password": "nope"})
        self.assertEqual(st_code, 403)
        self.assertTrue(secret_file.exists())

        # 6) Change password requires current_password
        st_code, _ = self._req("POST", "/api/sessions/lock", {
            "name": "secret-chat", "action": "set", "password": "newpw", "current_password": "wrong",
        })
        self.assertEqual(st_code, 403)
        st_code, _ = self._req("POST", "/api/sessions/lock", {
            "name": "secret-chat", "action": "set", "password": "newpw", "current_password": "my secret 123",
        })
        self.assertEqual(st_code, 200)
        st_code, _ = self._req("POST", "/api/sessions/load", {"name": "secret-chat", "password": "my secret 123"})
        self.assertEqual(st_code, 403)
        st_code, _ = self._req("POST", "/api/sessions/load", {"name": "secret-chat", "password": "newpw"})
        self.assertEqual(st_code, 200)

        # 7) Switching away via new_chat re-locks it
        self._req("POST", "/api/chat/new", {})
        st_code, _ = self._req("POST", "/api/sessions/load", {"name": "secret-chat"})
        self.assertEqual(st_code, 423)

        # 8) Remove password requires current_password, then opens freely
        st_code, _ = self._req("POST", "/api/sessions/lock", {
            "name": "secret-chat", "action": "remove", "current_password": "wrong",
        })
        self.assertEqual(st_code, 403)
        st_code, rm = self._req("POST", "/api/sessions/lock", {
            "name": "secret-chat", "action": "remove", "current_password": "newpw",
        })
        self.assertEqual(st_code, 200)
        self.assertFalse(rm["locked"])
        st_code, ok_open = self._req("POST", "/api/sessions/load", {"name": "secret-chat"})
        self.assertEqual(st_code, 200)
        self.assertTrue(ok_open["ok"])

    def test_sub_sessions_nested_under_parent(self):
        self.chats_dir.mkdir(parents=True, exist_ok=True)
        parent_f = self.chats_dir / "parent-plan.json"
        parent_f.write_text(json.dumps({
            "model": "mistral-5-flash",
            "messages": [{"role": "user", "content": "Make a plan"}, {"role": "assistant", "content": "Plan ready"}],
            "ctx_used": 100,
            "agent": True,
        }), encoding="utf-8")
        self.chat.load(parent_f, keep_model=True)

        # Saved child executor session (use a model id known to FakeApi so resume succeeds)
        exec_model = self.chat.model["id"]
        sub_dir = self.chats_dir / "sub"
        sub_dir.mkdir(parents=True, exist_ok=True)
        saved_sub_f = sub_dir / "parent-plan-exec-r1-20270102-180000.json"
        saved_sub_f.write_text(json.dumps({
            "parent": "parent-plan",
            "sub_role": "executor",
            "title": f"Exec · {exec_model}",
            "model": exec_model,
            "round": 1,
            "status": "stopped",
            "messages": [
                {"role": "user", "content": "Run step 1"},
                {"role": "assistant", "content": "Done step 1", "tool_calls": [
                    {"id": "tc1", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"a.py"}'}}
                ]},
                {"role": "tool", "tool_call_id": "tc1", "content": "ok"},
            ],
        }), encoding="utf-8")

        # Attach a live running executor sub-chat on orch
        class FakeSub:
            def __init__(self):
                self.messages = [{"role": "user", "content": "Live brief"}, {"role": "assistant", "content": "Working..."}]
                self.usage = {"requests": 3, "prompt_tokens": 5000, "cached": 4000, "read": 1000, "output": 200, "prompt_ms": 500.0, "decode_ms": 2000.0}

        from tools.cli import orchestrator as orch_mod
        orch = orch_mod.Orchestrator()
        orch.active_sub = FakeSub()
        orch.active_sub_meta = {
            "parent": "parent-plan",
            "sub_role": "executor",
            "title": "Exec · live-runner",
            "model": "mistral-5-nano",
            "round": 2,
            "status": "running",
        }
        self.chat.orch = orch
        try:
            st_code, sess = self._req("GET", "/api/sessions")
            self.assertEqual(st_code, 200)
            parent_entry = next(s for s in sess["sessions"] if s["name"] == "parent-plan")
            self.assertEqual(len(parent_entry["children"]), 2)
            self.assertEqual(parent_entry["children"][0]["id"], "live")
            self.assertTrue(parent_entry["children"][0]["busy"])
            self.assertEqual(parent_entry["children"][1]["id"], "parent-plan-exec-r1-20270102-180000")

            # Live metrics include executor usage without mutating orch.usage_by_role
            mp = self.session.metrics_payload()
            labels = [r["label"] for r in mp["tokens_rows"]]
            self.assertIn("  executor", labels)
            self.assertEqual(orch.usage_by_role["executor"]["requests"], 0)

            # Open live sub-session read-only; parent chat.messages stays untouched
            st_code, res = self._req("POST", "/api/sessions/open-sub", {"parent": "parent-plan", "sub_id": "live"})
            self.assertEqual(st_code, 200)
            self.assertTrue(res["sub_view"]["live"])
            st_code, msgs = self._req("GET", "/api/messages")
            self.assertEqual(st_code, 200)
            self.assertEqual([m["text"] for m in msgs["messages"]], ["Live brief", "Working..."])
            self.assertTrue(all(m.get("archived") for m in msgs["messages"]))
            self.assertEqual(len(self.chat.messages), 2)
            self.assertEqual(self.chat.messages[0]["content"], "Make a plan")

            # Open saved sub-session
            st_code, res = self._req("POST", "/api/sessions/open-sub", {
                "parent": "parent-plan", "sub_id": "parent-plan-exec-r1-20270102-180000",
            })
            self.assertEqual(st_code, 200)
            st_code, msgs = self._req("GET", "/api/messages")
            self.assertEqual(len(msgs["messages"]), 3)
            self.assertEqual(msgs["messages"][1]["text"], "Done step 1")

            # stop() cancels the active executor sub-chat as well as the parent chat
            stopped_flag = []
            orch.active_sub.cancel = lambda: stopped_flag.append(True)
            self.session.stop()
            self.assertEqual(stopped_flag, [True])

            # Return to parent
            st_code, _ = self._req("POST", "/api/sessions/open-sub", {"sub_id": ""})
            self.assertEqual(st_code, 200)
            st_code, msgs = self._req("GET", "/api/messages")
            self.assertEqual(msgs["messages"][0]["text"], "Make a plan")
            self.assertFalse(msgs["messages"][0].get("archived"))
        finally:
            orch.active_sub = None
            orch.active_sub_meta = None
            self.chat.orch = None

        # Resume saved sub-session in place (same JSON file)
        self.api.script = [{"content": "Finished remaining steps"}]
        st_code, res = self._req("POST", "/api/sessions/resume-sub", {
            "parent": "parent-plan",
            "sub_id": "parent-plan-exec-r1-20270102-180000",
            "note": "Continue step 2",
        })
        self.assertEqual(st_code, 200)
        self.assertEqual(res["status"], "resumed")
        self.assertTrue(self._wait_idle())
        resumed_disk = json.loads(saved_sub_f.read_text(encoding="utf-8"))
        self.assertEqual(resumed_disk["status"], "completed")
        self.assertTrue(any(m.get("content") == "Finished remaining steps" for m in resumed_disk["messages"]))
        self.assertTrue(any("Continue step 2" in str(m.get("content", "")) for m in resumed_disk["messages"]))
        self.assertEqual(len(list(sub_dir.glob("*.json"))), 1)

        # Password-locked parent blocks opening its child sub-session
        self._req("POST", "/api/sessions/lock", {"name": "parent-plan", "action": "set", "password": "pw", "lock_now": True})
        st_code, _ = self._req("POST", "/api/sessions/open-sub", {
            "parent": "parent-plan", "sub_id": "parent-plan-exec-r1-20270102-180000",
        })
        self.assertEqual(st_code, 423)
        st_code, _ = self._req("POST", "/api/sessions/open-sub", {
            "parent": "parent-plan", "sub_id": "parent-plan-exec-r1-20270102-180000", "password": "wrong",
        })
        self.assertEqual(st_code, 403)
        st_code, _ = self._req("POST", "/api/sessions/open-sub", {
            "parent": "parent-plan", "sub_id": "parent-plan-exec-r1-20270102-180000", "password": "pw",
        })
        self.assertEqual(st_code, 200)

        # Deleting parent removes its child sub-session file too (mock gio absent so /tmp tmpfs unlinks cleanly).
        with mock.patch("shutil.which", return_value=None):
            st_code, _ = self._req("POST", "/api/sessions/delete", {"name": "parent-plan", "password": "pw"})
        self.assertEqual(st_code, 200)
        self.assertFalse(saved_sub_f.exists())


if __name__ == "__main__":
    unittest.main()
