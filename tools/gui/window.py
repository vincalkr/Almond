#!/usr/bin/env python3
"""tools/gui/window.py - Native GTK3 + WebKit2GTK 4.1 window wrapper for Almond Desktop GUI.

MUST be run with the system Python (/usr/bin/python3) where PyGObject, Gtk 3.0 and WebKit2 4.1 are installed.
Also supports `--pick-dir [START]` and `--pick-file [START]` modes for native GNOME file/folder dialogs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

_STATE_BASE = Path(os.environ.get("XDG_STATE_HOME") or (Path.home() / ".local" / "state")) / "almond"
STATE_FILE = _STATE_BASE / "gui-window.json"
PREFS_FILE = _STATE_BASE / "gui-prefs.json"


def _load_theme_pref() -> str:
    try:
        data = json.loads(PREFS_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("theme") in ("dark", "light"):
            return str(data["theme"])
    except (OSError, ValueError):
        pass
    return "dark"


def _load_geometry() -> dict:
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_geometry(width: int, height: int, maximized: bool):
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(
            json.dumps({"width": width, "height": height, "maximized": bool(maximized)}, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass


def _run_picker(kind: str, start: str = "", title: str = "") -> int:
    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gtk

    action = Gtk.FileChooserAction.SELECT_FOLDER if kind == "dir" else Gtk.FileChooserAction.OPEN
    dialog_title = title or ("Select Folder" if kind == "dir" else "Select File")
    dlg = Gtk.FileChooserDialog(title=dialog_title, action=action)
    dlg.add_buttons(
        Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL,
        Gtk.STOCK_OPEN, Gtk.ResponseType.OK,
    )
    if start:
        p = Path(os.path.expanduser(start))
        if p.is_dir():
            dlg.set_current_folder(str(p))
        elif p.parent.is_dir():
            dlg.set_current_folder(str(p.parent))
    resp = dlg.run()
    chosen = dlg.get_filename() if resp == Gtk.ResponseType.OK else None
    dlg.destroy()
    while Gtk.events_pending():
        Gtk.main_iteration()
    if chosen:
        print(chosen)
        return 0
    return 1


def _run_window(url: str, icon_path: str = "", title: str = "Almond", devtools: bool = False) -> int:
    import gi
    gi.require_version("Gdk", "3.0")
    gi.require_version("Gtk", "3.0")
    gi.require_version("WebKit2", "4.1")
    from gi.repository import Gdk, GLib, Gtk, WebKit2

    GLib.set_prgname("almond-gui")
    GLib.set_application_name("Almond")

    theme = _load_theme_pref()
    settings_gtk = Gtk.Settings.get_default()
    if settings_gtk is not None:
        settings_gtk.set_property("gtk-application-prefer-dark-theme", theme != "light")

    geom = _load_geometry()
    win = Gtk.Window(title=title)
    win.set_default_size(
        max(900, int(geom.get("width", 1440))),
        max(620, int(geom.get("height", 920))),
    )
    if geom.get("maximized"):
        win.maximize()

    if icon_path and Path(icon_path).is_file():
        try:
            win.set_icon_from_file(icon_path)
        except Exception:
            pass

    parsed_home = urlparse(url)
    home_origin = (parsed_home.scheme, parsed_home.hostname, parsed_home.port)

    webview = WebKit2.WebView()
    rgba = Gdk.RGBA()
    if rgba.parse("#f6f7f9" if theme == "light" else "#0f1115"):
        webview.set_background_color(rgba)

    wsettings = webview.get_settings()
    wsettings.set_enable_javascript(True)
    wsettings.set_enable_html5_local_storage(True)
    wsettings.set_enable_smooth_scrolling(True)
    wsettings.set_enable_media_stream(True)
    wsettings.set_enable_webaudio(True)
    wsettings.set_javascript_can_access_clipboard(True)
    wsettings.set_enable_developer_extras(bool(devtools))

    def _open_external(uri: str):
        try:
            subprocess.Popen(["xdg-open", uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass

    def _on_decide_policy(view, decision, dtype):
        if dtype == WebKit2.PolicyDecisionType.NEW_WINDOW_ACTION:
            req = decision.get_navigation_action().get_request()
            uri = req.get_uri() if req else ""
            if uri:
                _open_external(uri)
            decision.ignore()
            return True
        if dtype == WebKit2.PolicyDecisionType.NAVIGATION_ACTION:
            nav = decision.get_navigation_action()
            req = nav.get_request()
            uri = req.get_uri() if req else ""
            if uri and not uri.startswith(("about:", "blob:", "data:")):
                p = urlparse(uri)
                if (p.scheme, p.hostname, p.port) != home_origin and p.scheme in ("http", "https", "file", "mailto"):
                    _open_external(uri)
                    decision.ignore()
                    return True
        return False

    def _on_permission(view, req):
        # Allow microphone capture inside localhost app (for Whisper voice input)
        if isinstance(req, WebKit2.UserMediaPermissionRequest):
            req.allow()
            return True
        return False

    def _on_delete(widget, event):
        w, h = win.get_size()
        _save_geometry(w, h, win.is_maximized())
        Gtk.main_quit()
        return False

    webview.connect("decide-policy", _on_decide_policy)
    webview.connect("permission-request", _on_permission)
    win.connect("delete-event", _on_delete)

    win.add(webview)
    webview.load_uri(url)
    win.show_all()

    if devtools:
        inspector = webview.get_inspector()
        if inspector is not None:
            inspector.show()

    Gtk.main()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Almond GTK3/WebKit2GTK desktop window")
    ap.add_argument("--url", default="")
    ap.add_argument("--icon", default="")
    ap.add_argument("--title", default="Almond")
    ap.add_argument("--devtools", action="store_true")
    ap.add_argument("--pick-dir", nargs="?", const="", default=None)
    ap.add_argument("--pick-file", nargs="?", const="", default=None)
    args = ap.parse_args(argv)

    if args.pick_dir is not None:
        return _run_picker("dir", start=args.pick_dir, title=args.title if args.title != "Almond" else "")
    if args.pick_file is not None:
        return _run_picker("file", start=args.pick_file, title=args.title if args.title != "Almond" else "")
    if not args.url:
        ap.error("--url is required")
    return _run_window(args.url, icon_path=args.icon, title=args.title, devtools=args.devtools)


if __name__ == "__main__":
    sys.exit(main())
