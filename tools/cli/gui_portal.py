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
import warnings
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

warnings.simplefilter("ignore", DeprecationWarning)   # Atspi's get_text / get_action_name: still the working calls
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
        self.frame = None                   # the frames' size (the screenshot's full pixels)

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
            fd_tok = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd_tok, "w") as fh:
                fh.write(r["restore_token"])
            os.chmod(TOKEN_FILE, 0o600)
        fds = self.bus.call_with_unix_fd_list_sync(BUS, PATH, SC, "OpenPipeWireRemote",
                                                   GLib.Variant("(oa{sv})", (self.session, {})), None,
                                                   Gio.DBusCallFlags.NONE, -1, None, None)
        fd = fds[1].get(fds[0].unpack()[0])
        try:
            pipe = Gst.parse_launch(
                f"pipewiresrc fd={fd} path={self.node} always-copy=true ! videoconvert ! video/x-raw,format=RGB ! "
                "appsink name=sink emit-signals=true max-buffers=1 drop=true sync=false")
            pipe.get_by_name("sink").connect("new-sample", self.on_sample)
            pipe.set_state(Gst.State.PLAYING)
        except Exception:
            os.close(fd)
            raise
        self.pipe = pipe
        return self.info()

    def on_sample(self, sink):
        self.sample = sink.emit("pull-sample")
        return Gst.FlowReturn.OK

    def info(self) -> dict:
        return {"ok": True, "size": list(self.size) if self.size else None}

    # -------------------------------------------------------------------------------- screen
    def _latest_image(self, _retried: bool = False):
        from PIL import Image
        ctx = GLib.MainContext.default()
        # Drain queued PipeWire samples so we capture the freshest frame instead of a stale one.
        while ctx.iteration(False):
            pass
        deadline = GLib.get_monotonic_time() + 5_000_000
        while self.sample is None and GLib.get_monotonic_time() < deadline:   # the first frame
            ctx.iteration(False)
            GLib.usleep(10_000)
        sample = self.sample
        if sample is None:
            raise RuntimeError("no frame from the screen cast in 5 s")
        vi = GstVideo.VideoInfo.new_from_caps(sample.get_caps())
        if self.frame and self.frame != (vi.width, vi.height) and not _retried:
            # the frames changed size (the resolution changed): a new session (the restore token: no dialog)
            self.restart()
            return self._latest_image(_retried=True)
        self.frame = (vi.width, vi.height)
        buf = sample.get_buffer()
        ok, m = buf.map(Gst.MapFlags.READ)
        try:
            raw = bytes(m.data)
            img = Image.frombuffer("RGB", (vi.width, vi.height), raw, "raw", "RGB", vi.stride[0], 1)
        finally:
            buf.unmap(m)
        self._last_native = (raw, vi.width, vi.height, vi.stride[0])
        return img, [vi.width, vi.height]

    def screenshot(self, most: int, _retried: bool = False, fmt: str = "png", quality: int = 85) -> dict:
        from PIL import Image
        img, size = self._latest_image(_retried=_retried)
        use_jpeg = str(fmt or "png").lower() in ("jpg", "jpeg")
        if max(img.size) > most:
            k = most / max(img.size)
            resample = Image.BILINEAR if use_jpeg else Image.LANCZOS
            img = img.resize((round(img.width * k), round(img.height * k)), resample)
        out = io.BytesIO()
        if use_jpeg:
            img.save(out, "JPEG", quality=int(quality), optimize=False)
            mime = "image/jpeg"
        else:
            img.save(out, "PNG", optimize=True)
            mime = "image/png"
        # the pointer's absolute coordinates are the stream's buffer pixels: on GNOME with fractional scaling the
        # stream's "size" is the logical one (2048x1152 for a 2560x1440 monitor at 125%), and a move to its pixels
        # landed at 0.8x (measured 2026-12-17, GNOME 51)
        return {"ok": True, "png": base64.b64encode(out.getvalue()).decode(), "mime": mime,
                "width": img.width, "height": img.height, "screen": size}

    def crop(self, x_1000: float, y_1000: float, frac: float = 0.40, most: int = 960, quality: int = 85) -> dict:
        """Crop directly from the latest full-resolution native frame (true extra sharpness for zoom grounding)."""
        from PIL import Image
        cached = getattr(self, "_last_native", None)
        if cached is not None:
            raw, w, h, stride = cached
            img = Image.frombuffer("RGB", (w, h), raw, "raw", "RGB", stride, 1)
        else:
            img, (w, h) = self._latest_image()
        cw = max(64, int(round(w * float(frac))))
        ch = max(64, int(round(h * float(frac))))
        cx = int(round(max(0.0, min(1000.0, float(x_1000))) / 1000.0 * w))
        cy = int(round(max(0.0, min(1000.0, float(y_1000))) / 1000.0 * h))
        x0 = max(0, min(w - cw, cx - cw // 2))
        y0 = max(0, min(h - ch, cy - ch // 2))
        box = [x0, y0, min(w, x0 + cw), min(h, y0 + ch)]
        sub = img.crop(tuple(box))
        if max(sub.size) > most:
            k = most / max(sub.size)
            sub = sub.resize((round(sub.width * k), round(sub.height * k)), Image.BILINEAR)
        out = io.BytesIO()
        sub.save(out, "JPEG", quality=int(quality), optimize=False)
        return {"ok": True, "data": base64.b64encode(out.getvalue()).decode(), "mime": "image/jpeg",
                "box": box, "screen": [w, h], "width": sub.width, "height": sub.height}

    # -------------------------------------------------------------------------------- input
    def move(self, x: float, y: float):
        """To (x, y) in the frame's pixels.  GNOME 51 with fractional scaling places an absolute move in the frame's
        pixels but refuses one past the stream's logical size ("Invalid position": the right 512 and bottom 288 pixels
        of a 2560x1440 screen at 125%, the dock among them); a relative move goes in logical pixels (200 moved the
        pointer 248 x 244 frame pixels) and is not limited.  So: absolute to the nearest allowed point, then relative
        for the rest (measured 2026-12-17)."""
        lw, lh = self.logical()
        if self.size and (abs(lw - self.size[0]) > 1 or abs(lh - self.size[1]) > 1):
            # the scale changed since the session started: its stream keeps the old mapping (measured 2026-12-17:
            # the new scale read right, the pointer off the spot from then on), a new session maps right.  Not while
            # GNOME is still applying the change (the step right after each change was off): the scale read twice,
            # half a second apart, alike first (5 s at most)
            for _ in range(10):
                GLib.usleep(500_000)
                again = self.logical()
                if abs(again[0] - lw) <= 1 and abs(again[1] - lh) <= 1:
                    break
                lw, lh = again
            self.restart()
            self.screenshot(64)             # its first frame, for the frame's size
            lw, lh = self.logical()
        fw, fh = self.frame or self.size
        fx, fy = max(0.0, float(x)), max(0.0, float(y))
        ax, ay = min(fx, lw - 1), min(fy, lh - 1)
        self.call(RD, "NotifyPointerMotionAbsolute", "(oa{sv}udd)", self.session, {}, self.node, ax, ay)
        if (ax, ay) != (fx, fy):
            self.rel((fx - ax) * lw / fw, (fy - ay) * lh / fh)

    def logical(self) -> tuple:
        """The shared monitor's size in logical pixels now.  The display's scale can change while the session is open
        and the frames keep their size (2560x1440 at 100%, 125% and 166%: measured 2026-12-17), so the scale is read
        at each move from GNOME's DisplayConfig (the logical monitor whose current mode is the frame's size); the
        portal's size, which is the one at the session's start, where that is not there (another desktop)."""
        try:
            r = self.bus.call_sync("org.gnome.Mutter.DisplayConfig", "/org/gnome/Mutter/DisplayConfig",
                                   "org.gnome.Mutter.DisplayConfig", "GetCurrentState", None, None,
                                   Gio.DBusCallFlags.NONE, 500, None).unpack()
            _, monitors, logical, _ = r
            modes = {}
            for spec, ms, _p in monitors:
                for m in ms:
                    if m[6].get("is-current"):
                        modes[spec[0]] = (m[1], m[2])
            fits = [lm for lm in logical if any(modes.get(mm[0]) == tuple(self.frame or ()) for mm in lm[5])]
            if len(fits) == 1:
                k = fits[0][2]
                return self.frame[0] / k, self.frame[1] / k
        except (GLib.Error, TypeError, IndexError, ValueError):
            pass
        return tuple(self.size or self.frame)

    def rel(self, dx: float, dy: float):
        self.call(RD, "NotifyPointerMotion", "(oa{sv}dd)", self.session, {}, float(dx), float(dy))

    def button(self, name: str, state: int):
        self.call(RD, "NotifyPointerButton", "(oa{sv}iu)", self.session, {}, BUTTONS[name], state)

    def scroll(self, dy: int, dx: int):
        if dy:
            self.call(RD, "NotifyPointerAxisDiscrete", "(oa{sv}ui)", self.session, {}, 0, int(dy))
        if dx:
            self.call(RD, "NotifyPointerAxisDiscrete", "(oa{sv}ui)", self.session, {}, 1, int(dx))

    def keysym(self, sym: int, state: int):
        self.call(RD, "NotifyKeyboardKeysym", "(oa{sv}iu)", self.session, {}, int(sym), state)

    def restart(self):
        self.stop()
        self.session = self.node = self.size = self.pipe = self.sample = self.frame = None
        self.start()

    def stop(self):
        if self.pipe:
            self.pipe.set_state(Gst.State.NULL)
        if self.session:
            try:
                self.bus.call_sync(BUS, self.session, "org.freedesktop.portal.Session", "Close", None, None,
                                   Gio.DBusCallFlags.NONE, -1, None)
            except GLib.Error:
                pass


# ------------------------------------------------------------------------------------ the accessibility tree
# AT-SPI: the windows, their elements' roles, names, states and text, and their actions (a button's click, a text
# field's contents) - with no coordinates or focus: on Wayland an element's extents are relative to its window and
# the window's place is not known (GNOME's shell lists its windows' places, but unnamed: matching them by size failed
# for windows of the same size and for the borders each toolkit adds, measured 2026-12-17), so an element is acted on
# through the tree, which works in a window behind the others too.  Needs no portal session.
class Tree:
    ROLES_KEPT = {"push button", "button", "toggle button", "check box", "radio button", "menu item", "check menu item",
                  "radio menu item", "entry", "text", "password text", "combo box", "list item", "table cell", "label",
                  "link", "page tab", "heading", "spin button", "slider", "tree item", "document web", "paragraph",
                  "static", "section"}
    SKIP_APPS = {"gnome-shell", "ibus-extension-gtk3", "xdg-desktop-portal-gtk", "xdg-desktop-portal-gnome",
                 "evolution-alarm-notify", "update-notifier", "gjs", ""}

    def __init__(self):
        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi
        self.A = Atspi
        self.ids = {}                       # id -> accessible, from the latest windows / find / read

    @staticmethod
    def kids(o, most=400):
        try:
            n = min(o.get_child_count(), most)
        except GLib.Error:
            return []
        out = []
        for i in range(n):
            try:
                c = o.get_child_at_index(i)
            except GLib.Error:
                c = None
            if c is not None:
                out.append(c)
        return out

    def windows(self) -> list:
        """[(app name, window accessible)] of the named top-level windows."""
        out = []
        for app in self.kids(self.A.get_desktop(0)):
            try:
                name = app.get_name()
            except GLib.Error:
                continue
            if name in self.SKIP_APPS:
                continue
            for w in self.kids(app):
                try:
                    if w.get_name():
                        out.append((name, w))
                except GLib.Error:
                    pass
        return out

    def window(self, title: str):
        """The window by its title: the exact one, else the app's name, else the one title that contains it."""
        t = (title or "").lower().strip()
        allw = self.windows()
        for test in (lambda a, w: w.get_name().lower() == t, lambda a, w: a.lower() == t,
                     lambda a, w: w.get_name().lower().startswith(t), lambda a, w: t in w.get_name().lower()):
            ws = [(a, w) for a, w in allw if test(a, w)]
            if len(ws) == 1:
                return ws[0]
            if len(ws) > 1:
                raise ValueError(f"{len(ws)} windows match {title!r}: " + "; ".join(
                    json.dumps(w.get_name()[:70], ensure_ascii=False) for _, w in ws[:6]) + " - give more of the title")
        raise ValueError(f"no window whose title or app has {title!r} (gui_windows lists them)")

    def info(self, o) -> dict:
        ss = o.get_state_set()
        st = [s for s, k in (("focused", "FOCUSED"), ("checked", "CHECKED"), ("selected", "SELECTED"),
                             ("disabled", None), ("editable", "EDITABLE"), ("showing", "SHOWING"))
              if (k and ss.contains(getattr(self.A.StateType, k))) or (s == "disabled" and not (
                  ss.contains(self.A.StateType.ENABLED) or ss.contains(self.A.StateType.SENSITIVE)))]
        act = o.get_action_iface()
        acts = []
        if act:
            acts = [act.get_action_name(k) for k in range(act.get_n_actions())]
            acts = [a for a in acts if not a.startswith(("clipboard.", "selection.", "link.copy", "menu.popup"))
                    and not (a == "link.open" and o.get_role_name() != "link")]
        d = {"role": o.get_role_name(), "name": o.get_name() or "", "states": st}
        if acts:
            d["actions"] = acts
        if self.settable(o):
            d["settable"] = True
        t = o.get_text_iface()
        if t:
            text = self.text(t, 401)
            if text:
                d["text"] = text[:400] + ("…" if len(text) > 400 else "")
        return d

    def settable(self, o) -> bool:
        return bool(o.get_editable_text_iface()) and o.get_state_set().contains(self.A.StateType.EDITABLE)

    def text(self, t, most: int) -> str:
        n = self.A.Text.get_character_count(t)
        return self.A.Text.get_text(t, 0, min(n, most)) if n else ""

    def keep(self, o) -> int:
        i = len(self.ids) + 1
        self.ids[i] = o
        return i

    def walk(self, o, depth=0, most=3000, out=None):
        out = [] if out is None else out
        if len(out) >= most or depth > 40:
            return out
        out.append((depth, o))
        for c in self.kids(o):
            self.walk(c, depth + 1, most, out)
        return out

    def op_windows(self) -> dict:
        self.ids = {}
        ws = []
        for app, w in self.windows():
            e = w.get_extents(self.A.CoordType.WINDOW)
            ws.append({"id": self.keep(w), "app": app, "title": w.get_name(), "size": [e.width, e.height],
                       "active": w.get_state_set().contains(self.A.StateType.ACTIVE)})
        return {"ok": True, "windows": ws}

    def op_find(self, query: str, window: str = "", role: str = "", most: int = 30) -> dict:
        q, role = (query or "").lower(), (role or "").lower()
        wins = [self.window(window)] if window else self.windows()
        self.ids = {}
        found = []
        for app, w in wins:
            for _, o in self.walk(w):
                try:
                    r, n = o.get_role_name(), (o.get_name() or "")
                    if role and role not in r:
                        continue
                    hay = n.lower()
                    if q and q not in hay:
                        t = o.get_text_iface()
                        if not (t and q in self.text(t, 2000).lower()):
                            continue
                    if not q and not n and not (role and self.settable(o)):
                        continue
                    d = self.info(o)
                    d["id"], d["window"] = self.keep(o), w.get_name()
                    found.append(d)
                except GLib.Error:
                    continue
                if len(found) >= most:
                    return {"ok": True, "found": found, "more": True}
        return {"ok": True, "found": found}

    def op_read(self, window: str, most: int = 400) -> dict:
        app, w = self.window(window)
        self.ids = {}
        lines, base = [], None
        for depth, o in self.walk(w):
            try:
                r = o.get_role_name()
                if r not in self.ROLES_KEPT:
                    continue
                d = self.info(o)
                if not d["name"] and not d.get("text") and not d.get("settable"):
                    continue
                if "showing" not in d["states"] and r not in ("text", "document web"):
                    continue
                i = self.keep(o)
                bits = [f"[{i}] {r}", json.dumps(d["name"], ensure_ascii=False) if d["name"] else ""]
                if d.get("text") and d["text"] != d["name"]:
                    bits.append("text=" + json.dumps(d["text"], ensure_ascii=False))
                st = [s for s in d["states"] if s != "showing"]
                if st:
                    bits.append("(" + ", ".join(st) + ")")
                if d.get("actions"):
                    bits.append("actions: " + ", ".join(d["actions"]))
                if d.get("settable"):
                    bits.append("text settable" + ("" if d.get("text") else ", empty"))
                base = depth if base is None else min(base, depth)
                lines.append((depth, " ".join(b for b in bits if b)))
            except GLib.Error:
                continue
            if len(lines) >= most:
                lines.append("[... more elements: gui_find narrows]")   # a str: no depth
                break
        lines = [x if isinstance(x, str) else "  " * min(x[0] - base, 6) + x[1] for x in lines]
        return {"ok": True, "app": app, "title": w.get_name(), "lines": lines}

    def op_act(self, id: int, action: str = "", text=None) -> dict:
        o = self.ids.get(int(id))
        if o is None:
            raise ValueError(f"no element {id}: ids come from the latest gui_windows / gui_find / gui_read")
        if text is not None:
            et = o.get_editable_text_iface()
            if not et:
                raise ValueError("this element takes no text")
            if not et.set_text_contents(str(text)):
                raise RuntimeError("the application refused the text")
            return {"ok": True, "did": "text set"}
        act = o.get_action_iface()
        names = [act.get_action_name(k) for k in range(act.get_n_actions())] if act else []
        want = action or next((a for a in names if a in ("click", "press", "activate", "toggle", "jump", "open")),
                              names[0] if names else "")
        if want not in names:
            raise ValueError(f"no action {want!r} here; it has: {', '.join(names) or 'none'}")
        if not act.do_action(names.index(want)):
            raise RuntimeError(f"{want}: the application did not do it")
        return {"ok": True, "did": want}


def ask(title: str, body: str, timeout: float = 300.0) -> dict:
    """A desktop notification with Allow / Always / Deny buttons; -> {"answer": "allow"|"always"|"deny"|None}.
    None: closed without a button, no buttons on this server, or no answer in `timeout` s.  Through D-Bus, not
    notify-send: in a sandboxed shell notify-send said the server had no actions while GNOME lists them.  A click on a
    button moved no window to the front (checked 2026-12-17: the active window the same before and after), unlike an
    answer typed in the terminal, which brought the terminal over the app the model was working in."""
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    try:
        caps = bus.call_sync("org.freedesktop.Notifications", "/org/freedesktop/Notifications",
                             "org.freedesktop.Notifications", "GetCapabilities", None, None,
                             Gio.DBusCallFlags.NONE, 2000, None).unpack()[0]
    except GLib.Error:
        return {"ok": True, "answer": None, "why": "no notification server"}
    if "actions" not in caps:
        return {"ok": True, "answer": None, "why": "the notification server shows no buttons"}
    box = {}

    def on_sig(_c, _s, _p, _i, sig, params):
        v = params.unpack()
        if v[0] != box.get("id"):
            return
        if sig == "ActionInvoked":            # comes before NotificationClosed: keep it
            box["answer"] = v[1]
        elif sig == "NotificationClosed":
            box["closed"] = True
    sub = bus.signal_subscribe("org.freedesktop.Notifications", "org.freedesktop.Notifications", None,
                               "/org/freedesktop/Notifications", None, Gio.DBusSignalFlags.NONE, on_sig)
    try:
        r = bus.call_sync("org.freedesktop.Notifications", "/org/freedesktop/Notifications",
                          "org.freedesktop.Notifications", "Notify",
                          GLib.Variant("(susssasa{sv}i)", ("Almond", 0, "dialog-question", title, body,
                                                           ["allow", "Allow", "always", "Always", "deny", "Deny"],
                                                           {"urgency": GLib.Variant("y", 2)}, 0)),
                          None, Gio.DBusCallFlags.NONE, 5000, None)
        box["id"] = r.unpack()[0]
        ctx, end = GLib.MainContext.default(), GLib.get_monotonic_time() + int(timeout * 1e6)
        while "answer" not in box and "closed" not in box and GLib.get_monotonic_time() < end:
            ctx.iteration(False)
            GLib.usleep(20_000)
        while ctx.pending():                  # a closing signal's ActionInvoked still queued
            ctx.iteration(False)
        if "answer" not in box and "closed" not in box:
            bus.call_sync("org.freedesktop.Notifications", "/org/freedesktop/Notifications",
                          "org.freedesktop.Notifications", "CloseNotification", GLib.Variant("(u)", (box["id"],)),
                          None, Gio.DBusCallFlags.NONE, 2000, None)
    finally:
        bus.signal_unsubscribe(sub)
    a = box.get("answer")
    return {"ok": True, "answer": a if a in ("allow", "always", "deny") else None}


def main():
    Gst.init(None)
    p = Portal()
    tree = None
    for line in sys.stdin:
        try:
            q = json.loads(line)
            op = q.get("op")
            if op == "ask":
                a = ask(str(q.get("title", "")), str(q.get("body", "")), float(q.get("timeout", 300)))
            elif op.startswith("tree_"):
                tree = tree or Tree()
                args = {k: v for k, v in q.items() if k != "op"}
                a = getattr(tree, "op_" + op[5:])(**args)
            elif op == "start":
                a = p.start()
            elif op == "stop":
                p.stop()
                print(json.dumps({"ok": True}), flush=True)
                return
            elif not p.session:
                raise RuntimeError("not started")
            elif op == "screenshot":
                a = p.screenshot(int(q.get("max", 1280)), fmt=str(q.get("fmt", "png")),
                                 quality=int(q.get("quality", 85)))
            elif op == "crop":
                a = p.crop(float(q["x"]), float(q["y"]), frac=float(q.get("frac", 0.40)),
                           most=int(q.get("max", 960)), quality=int(q.get("quality", 85)))
            elif op == "move":
                p.move(q["x"], q["y"])
                a = {"ok": True}
            elif op == "logical":
                a = {"ok": True, "logical": [round(v) for v in p.logical()]}
            elif op == "rel":
                p.rel(q["dx"], q["dy"])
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
        except (RuntimeError, ValueError, KeyError, TypeError, ImportError, GLib.Error) as e:
            if isinstance(e, GLib.Error) and "restore" in str(e).lower() and TOKEN_FILE.is_file():
                TOKEN_FILE.unlink()
            a = {"ok": False, "error": str(e)}
        print(json.dumps(a), flush=True)
    p.stop()


if __name__ == "__main__":
    main()
