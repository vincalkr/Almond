#!/usr/bin/env python3
"""Unit tests for tools/cli/gui_agent.py (no GPU or model needed)."""

import base64
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools" / "cli")))
import gui_agent as G  # noqa: E402


def _make_png_url(color=(40, 80, 120), size=(640, 360)) -> str:
    im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class TestParsersAndMath(unittest.TestCase):
    def test_parse_grounding_standard(self):
        out = '<grounding_think>look at button</grounding_think>\n<answer>\n{"coordinate": [499, 999]}\n</answer>'
        self.assertEqual(G.parse_grounding(out), (499, 1000))

    def test_parse_grounding_fast_and_clamped(self):
        out = '<answer>{"coordinate": [0, 1200]}</answer>'
        self.assertEqual(G.parse_grounding(out), (0, 1000))

    def test_parse_grounding_regex_fallback(self):
        out = 'Sure: [333, 666]'
        xy = G.parse_grounding(out)
        self.assertEqual(xy, (333, 667))

    def test_parse_action_standard(self):
        txt = '<tool_call>\n{"name":"mobile_use","arguments":{"action":"click","coordinate":[592,974]}}\n</tool_call>'
        self.assertEqual(G.parse_action(txt), {"action": "click", "x": 593, "y": 975})

    def test_parse_action_corrupted_suffix_fallback(self):
        txt = '<tool_call>\n{"name":"mobile_use","arguments":{"action":"click","coordinate":[596,972can}}\n</tool_call>'
        self.assertEqual(G.parse_action(txt), {"action": "click", "x": 597, "y": 973})

    def test_parse_action_drag_and_type(self):
        txt = '<tool_call>{"name":"mobile_use","arguments":{"action":"drag","start_coordinate":[100,200],"end_coordinate":[500,600]}}</tool_call>'
        a = G.parse_action(txt)
        self.assertEqual(a["action"], "drag")
        self.assertEqual((a["x1"], a["y1"], a["x2"], a["y2"]), (100, 200, 501, 601))
        txt2 = '<tool_call>{"name":"mobile_use","arguments":{"action":"type","text":"hello world"}}</tool_call>'
        self.assertEqual(G.parse_action(txt2), {"action": "type", "text": "hello world"})

    def test_swipe_to_scroll_inversion(self):
        self.assertEqual(G.swipe_to_scroll("up", 5), (0, 5))     # finger up -> scroll content down
        self.assertEqual(G.swipe_to_scroll("down", 5), (0, -5))  # finger down -> scroll content up
        self.assertEqual(G.swipe_to_scroll("left", 3), (3, 0))
        self.assertEqual(G.swipe_to_scroll("right", 3), (-3, 0))

    def test_zoom_crop_roundtrip(self):
        w, h = 2000, 1000
        box = G.zoom_crop_box(500, 500, w, h, frac=0.4)
        self.assertEqual(box, (600, 300, 1400, 700))
        self.assertEqual(G.map_crop_to_full(500, 500, box, w, h), (500, 500))
        # Edge clamp
        box_edge = G.zoom_crop_box(0, 0, w, h, frac=0.4)
        self.assertEqual(box_edge, (0, 0, 800, 400))
        self.assertEqual(G.map_crop_to_full(0, 0, box_edge, w, h), (0, 0))


class TestDeviceSelection(unittest.TestCase):
    def test_auto_prefers_gpu1_when_free(self):
        gpus = [
            {"index": 0, "rocm": "ROCm0", "free_mb": 2000, "total_mb": 24560},
            {"index": 1, "rocm": "ROCm1", "free_mb": 24000, "total_mb": 24560},
        ]
        self.assertEqual(G.pick_device({"device": "auto", "gpu_index": 1, "min_vram_mb": 4096}, gpus), ("gpu1", "ROCm1"))

    def test_auto_falls_back_to_cpu_when_both_busy(self):
        gpus = [
            {"index": 0, "rocm": "ROCm0", "free_mb": 500, "total_mb": 24560},
            {"index": 1, "rocm": "ROCm1", "free_mb": 1000, "total_mb": 24560},
        ]
        self.assertEqual(G.pick_device({"device": "auto", "gpu_index": 1, "min_vram_mb": 4096}, gpus), ("cpu", None))

    def test_explicit_cpu_override(self):
        gpus = [{"index": 1, "rocm": "ROCm1", "free_mb": 24000, "total_mb": 24560}]
        self.assertEqual(G.pick_device({"device": "cpu"}, gpus), ("cpu", None))

    def test_load_config_env_override(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            p.write_text(json.dumps({"device": "gpu1", "threads": 4}))
            with mock.patch.dict("os.environ", {"ALMOND_GUI_AGENT_DEVICE": "cpu", "ALMOND_GUI_AGENT_THREADS": "12"}):
                c = G.load_config(p)
            self.assertEqual(c["device"], "cpu")
            self.assertEqual(c["threads"], 12)

    def test_dual_model_selection_and_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            m8, mm8 = d / "8b.gguf", d / "8b-mm.gguf"
            m2, mm2 = d / "2b.gguf", d / "2b-mm.gguf"
            m2.write_bytes(b"x"); mm2.write_bytes(b"x")
            cfg = {"model": str(m8), "mmproj": str(mm8), "cpu_model": str(m2), "cpu_mmproj": str(mm2)}
            # 8B missing -> falls back to 2B even on GPU 1
            self.assertEqual(G.select_model_files(cfg, "gpu1"), (m2, mm2))
            self.assertEqual(G.select_model_files(cfg, "cpu"), (m2, mm2))
            # 8B present -> 8B on GPU 1, 2B on CPU
            m8.write_bytes(b"x"); mm8.write_bytes(b"x")
            self.assertEqual(G.select_model_files(cfg, "gpu1"), (m8, mm8))
            self.assertEqual(G.select_model_files(cfg, "cpu"), (m2, mm2))

    def test_router_release_gui_agent_gpu_guards_pid(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "almond_router", (Path(__file__).resolve().parents[2] / "tools") / "router/almond_router.py"
        )
        router = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(router)
        m = router.Models.__new__(router.Models)
        with tempfile.TemporaryDirectory() as td:
            st_dir = Path(td) / "almond"
            st_dir.mkdir(parents=True)
            st_file = st_dir / "gui-agent.json"
            with mock.patch.dict("os.environ", {"XDG_STATE_HOME": td}):
                # CPU device -> never kills
                st_file.write_text(json.dumps({"pid": 999999, "device": "cpu"}))
                with mock.patch("os.kill") as mk:
                    m._release_gui_agent_gpu()
                    mk.assert_not_called()
                # Non-existent GPU pid -> cleans stale state file safely
                st_file.write_text(json.dumps({"pid": 999999, "device": "gpu1"}))
                m._release_gui_agent_gpu()
                self.assertFalse(st_file.exists())


class TestTaskLoop(unittest.TestCase):
    def test_locate_with_zoom(self):
        agent = G.GuiAgent({"device": "cpu", "max_px": 640, "cpu_max_px": 640, "think": False})
        replies = [
            ('<answer>{"coordinate": [500, 500]}', {"device": "cpu"}),
            ('<answer>{"coordinate": [500, 500]}', {"device": "cpu"}),
        ]
        with mock.patch.object(agent, "_chat", side_effect=replies) as m_chat:
            res = agent.locate("button", _make_png_url(), zoom=True)
        self.assertTrue(res["ok"])
        self.assertTrue(res["zoomed"])
        self.assertEqual(m_chat.call_count, 2)
        self.assertEqual(m_chat.call_args_list[0].kwargs.get("stop"), ["}"])
        self.assertEqual((res["x"], res["y"]), (502, 500))

    def test_locate_skips_reencode_for_jpeg_and_uses_native_crop(self):
        agent = G.GuiAgent({"device": "cpu", "max_px": 1280, "cpu_max_px": 1280, "think": False})
        jpg_url = "data:image/jpeg;base64,/9j/FAKE"
        crop_calls = []

        def fake_crop(x, y, frac, max_px):
            crop_calls.append((x, y, frac, max_px))
            return "data:image/jpeg;base64,/9j/CROP", (600, 300, 1400, 700), (2000, 1000)

        replies = [
            ('<answer>{"coordinate": [500, 500]}', {"device": "gpu1"}),
            ('<answer>{"coordinate": [500, 500]}', {"device": "gpu1"}),
        ]
        with mock.patch.object(agent, "_chat", side_effect=replies) as m_chat:
            res = agent.locate("icon", jpg_url, zoom=True, native_crop_fn=fake_crop)
        self.assertTrue(res["ok"])
        self.assertTrue(res["zoomed"])
        # Passed JPEG directly without decoding/re-encoding
        self.assertEqual(m_chat.call_args_list[0].args[2], jpg_url)
        # Used native full-res crop callback with measured frac=0.40
        self.assertEqual(len(crop_calls), 1)
        self.assertAlmostEqual(crop_calls[0][2], 0.40)
        self.assertEqual((res["x"], res["y"]), (500, 500))

    def test_run_task_terminates_cleanly(self):
        agent = G.GuiAgent({"device": "cpu", "max_px": 640, "cpu_max_px": 640, "max_steps": 5})
        url1 = _make_png_url((10, 20, 30))
        url2 = _make_png_url((40, 50, 60))
        shots = iter([(url1, "640x360"), (url2, "640x360"), (url2, "640x360")])
        replies = [
            ('<tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[100,200]}}</tool_call>', {"device": "cpu"}),
            ('<tool_call>{"name":"mobile_use","arguments":{"action":"terminate","status":"success"}}</tool_call>', {"device": "cpu"}),
        ]
        executed = []
        with mock.patch.object(agent, "ensure_started", return_value=("cpu", 8155)), \
                mock.patch.object(agent, "_chat", side_effect=replies):
            res = agent.run_task(
                "click button",
                shot_fn=lambda px: next(shots),
                exec_fn=lambda a: (executed.append(a), "clicked left")[1],
            )
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["steps"], 1)
        self.assertEqual(len(executed), 1)
        self.assertEqual(executed[0]["action"], "click")

    def test_run_task_detects_stuck_loop(self):
        agent = G.GuiAgent({"device": "cpu", "max_px": 640, "cpu_max_px": 640, "max_steps": 6})
        same = _make_png_url((10, 20, 30))
        reply = ('<tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[100,100]}}</tool_call>', {"device": "cpu"})
        with mock.patch.object(agent, "ensure_started", return_value=("cpu", 8155)), \
                mock.patch.object(agent, "_chat", return_value=reply):
            res = agent.run_task("stuck", shot_fn=lambda px: (same, "640x360"), exec_fn=lambda a: "clicked")
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "stuck")
        self.assertLessEqual(res["steps"], 1)

    def test_run_task_detects_jittered_click_loop(self):
        """Reproduces the 2026-12-23 session loop: (291, 980) -> (291, 981) -> (291, 982) on unchanged screen."""
        agent = G.GuiAgent({"device": "cpu", "max_px": 640, "cpu_max_px": 640, "max_steps": 15})
        same = _make_png_url((10, 20, 30))
        replies = [
            (f'<tool_call>{{"name":"mobile_use","arguments":{{"action":"click","coordinate":[291,{980 + i}]}}}}</tool_call>',
             {"device": "cpu"})
            for i in range(10)
        ]
        with mock.patch.object(agent, "ensure_started", return_value=("cpu", 8155)), \
                mock.patch.object(agent, "_chat", side_effect=replies):
            res = agent.run_task("fill form", shot_fn=lambda px: (same, "640x360"), exec_fn=lambda a: "clicked")
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "stuck")
        self.assertEqual(res["steps"], 1)
        self.assertIn("near-identical", res["note"])

    def test_run_task_detects_unchanged_screen_streak(self):
        agent = G.GuiAgent({"device": "cpu", "max_px": 640, "cpu_max_px": 640, "max_steps": 10})
        same = _make_png_url((10, 20, 30))
        replies = [
            ('<tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[100,100]}}</tool_call>', {"device": "cpu"}),
            ('<tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[400,400]}}</tool_call>', {"device": "cpu"}),
            ('<tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[800,800]}}</tool_call>', {"device": "cpu"}),
            ('<tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[200,700]}}</tool_call>', {"device": "cpu"}),
        ]
        with mock.patch.object(agent, "ensure_started", return_value=("cpu", 8155)), \
                mock.patch.object(agent, "_chat", side_effect=replies):
            res = agent.run_task("stuck far", shot_fn=lambda px: (same, "640x360"), exec_fn=lambda a: "clicked")
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "stuck")
        self.assertEqual(res["steps"], 3)
        self.assertIn("3 consecutive steps", res["note"])


if __name__ == "__main__":
    unittest.main()
