import io
import os
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools" / "cli")))
import almond_cli as ac  # noqa: E402


def load_gui_portal():
    """Load gui_portal.py with minimal gi stubs so unit tests run without a desktop session or PyGObject."""
    gi = types.ModuleType("gi")
    gi.require_version = lambda *a, **kw: None
    repo = types.ModuleType("gi.repository")
    repo.Gio = types.SimpleNamespace(
        BusType=types.SimpleNamespace(SESSION=1),
        DBusCallFlags=types.SimpleNamespace(NONE=0),
        DBusSignalFlags=types.SimpleNamespace(NO_MATCH_RULE=0),
    )

    class FakeGLibError(Exception):
        pass

    repo.GLib = types.SimpleNamespace(
        Error=FakeGLibError,
        usleep=lambda _us: None,
        get_monotonic_time=lambda: 0,
        MainContext=types.SimpleNamespace(default=lambda: types.SimpleNamespace(iteration=lambda _b: None)),
    )
    repo.Gst = types.SimpleNamespace(MapFlags=types.SimpleNamespace(READ=1))
    repo.GstVideo = types.SimpleNamespace(VideoInfo=types.SimpleNamespace(new_from_caps=lambda _c: None))
    orig = {k: sys.modules.get(k) for k in ("gi", "gi.repository", "gui_portal")}
    try:
        sys.modules["gi"] = gi
        sys.modules["gi.repository"] = repo
        sys.modules.pop("gui_portal", None)
        import gui_portal
        return gui_portal
    finally:
        for k, v in orig.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


gp = load_gui_portal()


class GuiCliTests(unittest.TestCase):
    def test_gui_char_keysym(self):
        self.assertEqual(ac.gui_char_keysym("\n"), 0xff0d)
        self.assertEqual(ac.gui_char_keysym("\r"), 0xff0d)
        self.assertEqual(ac.gui_char_keysym("\t"), 0xff09)
        self.assertEqual(ac.gui_char_keysym("a"), ord("a"))
        self.assertEqual(ac.gui_char_keysym("è"), ord("è"))
        self.assertEqual(ac.gui_char_keysym("€"), 0x01000000 + ord("€"))

    def test_send_closes_helper_on_keyboard_interrupt(self):
        g = ac.Gui()
        closed = []

        class InterruptStdout:
            def readline(self):
                raise KeyboardInterrupt()

        g.proc = types.SimpleNamespace(stdin=io.StringIO(), stdout=InterruptStdout(), poll=lambda: None)
        g.close = lambda: closed.append(True)
        with self.assertRaises(KeyboardInterrupt):
            g._send({"op": "ask"})
        self.assertEqual(closed, [True])

    def _make_agent(self):
        ag = object.__new__(ac.Agent)
        ag.gui = True
        ag.gui_actions = 0
        ag.gui_repeat = 0
        ag.gui_last = ""
        ag._gui_allow = lambda *a, **kw: True
        ag._gui_after = lambda did, acted=True: did
        return ag

    def test_type_normalizes_crlf(self):
        ops = []
        orig_gui = ac.GUI
        try:
            ac.GUI = types.SimpleNamespace(
                proc=types.SimpleNamespace(poll=lambda: None),
                do=lambda **kw: ops.append(kw),
            )
            ag = self._make_agent()
            res = ag.t_gui_type("a\r\nb\rc")
            self.assertEqual(res, "typed 5 characters")
            downs = [o["keysym"] for o in ops if o["state"] == 1]
            self.assertEqual(downs, [ord("a"), 0xff0d, ord("b"), 0xff0d, ord("c")])
        finally:
            ac.GUI = orig_gui

    def test_drag_releases_button_on_error(self):
        ops = []
        orig_gui = ac.GUI
        moves = [0]

        def fake_do(**kw):
            ops.append(kw)
            if kw["op"] == "move":
                moves[0] += 1
                if moves[0] == 3:
                    raise OSError("boom")

        try:
            ac.GUI = types.SimpleNamespace(
                proc=types.SimpleNamespace(poll=lambda: None),
                at=lambda x, y: (float(x), float(y)),
                do=fake_do,
            )
            ag = self._make_agent()
            with self.assertRaises(OSError):
                ag.t_gui_drag(0, 0, 100, 100)
            self.assertEqual([o for o in ops if o["op"] == "button"], [
                {"op": "button", "button": "left", "state": 1},
                {"op": "button", "button": "left", "state": 0},
            ])
        finally:
            ac.GUI = orig_gui

    def test_key_releases_pressed_modifiers_in_reverse(self):
        ops = []
        orig_gui = ac.GUI

        def fake_do(**kw):
            ops.append(kw)
            if kw["state"] == 1 and kw["keysym"] == ord("l"):
                raise OSError("boom")

        try:
            ac.GUI = types.SimpleNamespace(
                proc=types.SimpleNamespace(poll=lambda: None),
                do=fake_do,
            )
            ag = self._make_agent()
            with self.assertRaises(OSError):
                ag.t_gui_key("ctrl+shift+l")
            ups = [o["keysym"] for o in ops if o["state"] == 0]
            self.assertEqual(ups, [0xffe1, 0xffe3])
        finally:
            ac.GUI = orig_gui


class PortalTests(unittest.TestCase):
    def test_move_clamps_negative_and_checks_height_scale(self):
        p = object.__new__(gp.Portal)
        p.session = "/s"
        p.node = 1
        p.frame = (2560, 1440)
        p.size = (2048, 1152)
        calls = []
        p.logical = lambda: (2048.0, 1152.0)
        p.call = lambda _i, method, _s, *args: calls.append((method, args))
        p.rel = lambda dx, dy: calls.append(("rel", (dx, dy)))

        p.move(-50, -10)
        self.assertEqual(calls[0], ("NotifyPointerMotionAbsolute", ("/s", {}, 1, 0.0, 0.0)))
        self.assertEqual(len(calls), 1)

        # Past logical edge -> absolute to (2047, 1151) then relative remainder
        calls.clear()
        p.move(2500, 1400)
        self.assertEqual(calls[0], ("NotifyPointerMotionAbsolute", ("/s", {}, 1, 2047.0, 1151.0)))
        self.assertEqual(calls[1][0], "rel")

        # Height-only mismatch triggers restart
        restarted = []
        p.size = (2048, 1000)
        p.restart = lambda: (restarted.append(True), setattr(p, "size", (2048, 1152)))
        p.screenshot = lambda _m: None
        p.move(10, 10)
        self.assertEqual(restarted, [True])

    def test_screenshot_restart_is_bounded(self):
        p = object.__new__(gp.Portal)
        p.frame = (1280, 720)
        restarts = []

        class FakeMap:
            data = bytes(2 * 2 * 3)

        class FakeBuf:
            def map(self, _f):
                return True, FakeMap()

            def unmap(self, _m):
                pass

        class FakeSample:
            def get_caps(self):
                return None

            def get_buffer(self):
                return FakeBuf()

        p.sample = FakeSample()
        p.restart = lambda: restarts.append(True)
        orig_vi = gp.GstVideo.VideoInfo.new_from_caps
        try:
            gp.GstVideo.VideoInfo.new_from_caps = lambda _c: types.SimpleNamespace(width=2, height=2, stride=[6])
            res = p.screenshot(1280)
            self.assertTrue(res["ok"])
            self.assertEqual(restarts, [True])
        finally:
            gp.GstVideo.VideoInfo.new_from_caps = orig_vi


if __name__ == "__main__":
    unittest.main()
