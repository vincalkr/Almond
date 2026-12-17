#!/usr/bin/env python3
"""The desktop's screen and input for `./almond --gui-use`, through the XDG desktop portals (RemoteDesktop with a
ScreenCast source): works on Wayland (GNOME, KDE) without root, uinput or xdotool.  The first start shows the
desktop's own dialog (which monitor, allow control); the answer is kept as a restore token in
$XDG_STATE_HOME/almond/gui-restore-token, so later starts do not ask again until the token is refused.

It runs under the system python3 (it needs PyGObject, GStreamer's pipewiresrc and Pillow, which the CLI's venv lacks),
as a child of the CLI: one JSON request per line on stdin, one JSON answer per line on stdout.

Requests: {"op": "start"} | {"op": "screenshot", "max": 1280} | {"op": "move", "x", "y"} |
{"op": "button", "button": "left|right|middle", "state": 1|0} | {"op": "scroll", "dy": steps, "dx": steps} |
{"op": "keysym", "keysym": int, "state": 1|0} | {"op": "stop"}.  Coordinates are the stream's (the monitor's logical
pixels); the CLI maps the screenshot's pixels to them with the sizes the screenshot answer gives."""

import base64
import io
import json
import os
import sys
import uuid
from pathlib import Path

import gi

gi.require_version("Gst", "1.0")
gi.require_version("GstVideo", "1.0")
from gi.repository import Gio, GLib, Gst, GstVideo  # noqa: E402

BUS, PATH = "org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop"
RD, SC = "org.freedesktop.portal.RemoteDesktop", "org.freedesktop.portal.ScreenCast"
TOKEN_FILE = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "almond/gui-restore-token"
BUTTONS = {"left": 0x110, "right": 0x111, "middle": 0x112}       # evdev BTN_LEFT / BTN_RIGHT / BTN_MIDDLE
DEVICES = 1 | 2                                                   # keyboard | pointer


class Portal:
    def __init__(self):
        self.bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self.sender = self.bus.get_unique_name()[1:].replace(".", "_")
        self.session = None
        self.node = None
        self.size = None                    # the stream's logical size (pointer coordinates)
        self.pipe = None
        self.sample = None

    # -------------------------------------------------------------------------------- portal requests
    def request(self, iface: str, method: str, args: list, sig: str) -> dict:
        """A portal call that answers through a Request object's Response signal: its results, or an error."""
        token = "almond_" + uuid.uuid4().hex[:12]
        path = f"/org/freedesktop/portal/desktop/request/{self.sender}/{token}"
        box = {}

        def on_response(_c, _s, _p, _i, _sig, params):
            box["code"], box["results"] = params.unpack()

        sub = self.bus.signal_subscribe(BUS, "org.freedesktop.portal.Request", "Response", path, None,
                                        Gio.DBusSignalFlags.NO_MATCH_RULE, on_response)
        try:
            opts = args[-1]
            opts["handle_token"] = GLib.Variant("s", token)
            self.bus.call_sync(BUS, PATH, iface, method, GLib.Variant(sig, tuple(args)), None,
                               Gio.DBusCallFlags.NONE, -1, None)
            ctx = GLib.MainContext.default()
            while "code" not in box:
                ctx.iteration(True)
        finally:
            self.bus.signal_unsubscribe(sub)
        if box["code"] == 1:
            raise RuntimeError(f"{method}: refused in the desktop's dialog")
        if box["code"] != 0:
            raise RuntimeError(f"{method}: the portal failed (response {box['code']})")
        return box["results"]

    def call(self, iface: str, method: str, sig: str, *args):
        return self.bus.call_sync(BUS, PATH, iface, method, GLib.Variant(sig, args), None,
                                  Gio.DBusCallFlags.NONE, -1, None)

    def start(self) -> dict:
        if self.session:
            return self.info()
        r = self.request(RD, "CreateSession", [{"session_handle_token": GLib.Variant("s", "almond")}], "(a{sv})")
        self.session = r["session_handle"]
        opts = {"types": GLib.Variant("u", DEVICES), "persist_mode": GLib.Variant("u", 2)}
        token = TOKEN_FILE.read_text().strip() if TOKEN_FILE.is_file() else ""
        if token:
            opts["restore_token"] = GLib.Variant("s", token)
        self.request(RD, "SelectDevices", [self.session, opts], "(oa{sv})")
        self.request(SC, "SelectSources", [self.session, {"types": GLib.Variant("u", 1),
                                                          "multiple": GLib.Variant("b", False),
                                                          "cursor_mode": GLib.Variant("u", 2)}], "(oa{sv})")
        r = self.request(RD, "Start", [self.session, "", {}], "(osa{sv})")
        if not r.get("devices", 0) & 2:
            raise RuntimeError("the pointer was not allowed in the desktop's dialog")
        streams = r.get("streams") or []
        if not streams:
            raise RuntimeError("no monitor was shared in the desktop's dialog")
        self.node, props = streams[0]
        self.size = props.get("size")
        if r.get("restore_token"):
            TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
            TOKEN_FILE.write_text(r["restore_token"])
            TOKEN_FILE.chmod(0o600)
        fds = self.bus.call_with_unix_fd_list_sync(BUS, PATH, SC, "OpenPipeWireRemote",
                                                   GLib.Variant("(oa{sv})", (self.session, {})), None,
                                                   Gio.DBusCallFlags.NONE, -1, None, None)
        fd = fds[1].get(fds[0].unpack()[0])
        self.pipe = Gst.parse_launch(
            f"pipewiresrc fd={fd} path={self.node} always-copy=true ! videoconvert ! video/x-raw,format=RGB ! "
            "appsink name=sink emit-signals=true max-buffers=1 drop=true sync=false")
        self.pipe.get_by_name("sink").connect("new-sample", self.on_sample)
        self.pipe.set_state(Gst.State.PLAYING)
        return self.info()

    def on_sample(self, sink):
        self.sample = sink.emit("pull-sample")
        return Gst.FlowReturn.OK

    def info(self) -> dict:
        return {"ok": True, "size": list(self.size) if self.size else None}

    # -------------------------------------------------------------------------------- screen
    def screenshot(self, most: int) -> dict:
        from PIL import Image
        ctx = GLib.MainContext.default()
        deadline = GLib.get_monotonic_time() + 5_000_000
        while self.sample is None and GLib.get_monotonic_time() < deadline:   # the first frame
            ctx.iteration(False)
            GLib.usleep(10_000)
        sample = self.sample
        if sample is None:
            raise RuntimeError("no frame from the screen cast in 5 s")
        vi = GstVideo.VideoInfo.new_from_caps(sample.get_caps())
        buf = sample.get_buffer()
        ok, m = buf.map(Gst.MapFlags.READ)
        try:
            img = Image.frombuffer("RGB", (vi.width, vi.height), bytes(m.data), "raw", "RGB", vi.stride[0], 1)
        finally:
            buf.unmap(m)
        if max(img.size) > most:
            k = most / max(img.size)
            img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
        out = io.BytesIO()
        img.save(out, "PNG", optimize=True)
        # the pointer's absolute coordinates are the stream's buffer pixels: on GNOME with fractional scaling the
        # stream's "size" is the logical one (2048x1152 for a 2560x1440 monitor at 125%), and a move to its pixels
        # landed at 0.8x (measured 2026-12-17, GNOME 51)
        size = [vi.width, vi.height]
        return {"ok": True, "png": base64.b64encode(out.getvalue()).decode(), "width": img.width,
                "height": img.height, "screen": size}

    # -------------------------------------------------------------------------------- input
    def move(self, x: float, y: float):
        self.call(RD, "NotifyPointerMotionAbsolute", "(oa{sv}udd)", self.session, {}, self.node, float(x), float(y))

    def button(self, name: str, state: int):
        self.call(RD, "NotifyPointerButton", "(oa{sv}iu)", self.session, {}, BUTTONS[name], state)

    def scroll(self, dy: int, dx: int):
        if dy:
            self.call(RD, "NotifyPointerAxisDiscrete", "(oa{sv}ui)", self.session, {}, 0, int(dy))
        if dx:
            self.call(RD, "NotifyPointerAxisDiscrete", "(oa{sv}ui)", self.session, {}, 1, int(dx))

    def keysym(self, sym: int, state: int):
        self.call(RD, "NotifyKeyboardKeysym", "(oa{sv}iu)", self.session, {}, int(sym), state)

    def stop(self):
        if self.pipe:
            self.pipe.set_state(Gst.State.NULL)
        if self.session:
            try:
                self.bus.call_sync(BUS, self.session, "org.freedesktop.portal.Session", "Close", None, None,
                                   Gio.DBusCallFlags.NONE, -1, None)
            except GLib.Error:
                pass


def main():
    Gst.init(None)
    p = Portal()
    for line in sys.stdin:
        try:
            q = json.loads(line)
            op = q.get("op")
            if op == "start":
                a = p.start()
            elif op == "stop":
                p.stop()
                print(json.dumps({"ok": True}), flush=True)
                return
            elif not p.session:
                raise RuntimeError("not started")
            elif op == "screenshot":
                a = p.screenshot(int(q.get("max", 1280)))
            elif op == "move":
                p.move(q["x"], q["y"])
                a = {"ok": True}
            elif op == "button":
                p.button(q["button"], int(q["state"]))
                a = {"ok": True}
            elif op == "scroll":
                p.scroll(int(q.get("dy", 0)), int(q.get("dx", 0)))
                a = {"ok": True}
            elif op == "keysym":
                p.keysym(int(q["keysym"]), int(q["state"]))
                a = {"ok": True}
            else:
                raise ValueError(f"unknown op {op!r}")
        except (RuntimeError, ValueError, KeyError, GLib.Error) as e:
            if isinstance(e, GLib.Error) and "restore" in str(e).lower() and TOKEN_FILE.is_file():
                TOKEN_FILE.unlink()
            a = {"ok": False, "error": str(e)}
        print(json.dumps(a), flush=True)
    p.stop()


if __name__ == "__main__":
    main()
