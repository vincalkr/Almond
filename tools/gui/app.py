"""tools/gui/app.py - Launcher for Almond Desktop GUI.

Starts the local HTTP/SSE bridge (reusing tools/cli/almond_cli.py directly), connects to or launches the router,
and opens the native GTK3/WebKit2GTK window (or browser fallback with --browser).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import webbrowser
from pathlib import Path

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    _MEIPASS = Path(sys._MEIPASS)
    for _p in (str(_MEIPASS / "tools" / "common"), str(_MEIPASS)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import client as _client
    ROOT = _client.resolve_root(__file__, parents=2)
    CLI_DIR = _MEIPASS / "tools" / "cli"
    GUI_DIR = _MEIPASS
    ICON_PATH = _MEIPASS / "assets" / "almond.svg"
    WINDOW_SCRIPT = _MEIPASS / "window.py"
else:
    ROOT = Path(__file__).resolve().parents[2]
    CLI_DIR = ROOT / "tools" / "cli"
    GUI_DIR = ROOT / "tools" / "gui"
    ICON_PATH = GUI_DIR / "assets" / "almond.svg"
    WINDOW_SCRIPT = GUI_DIR / "window.py"


def _ensure_paths():
    extra = [str(CLI_DIR), str(GUI_DIR), str(ROOT / "tools"), str(ROOT / "tools" / "router"), str(ROOT)]
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        mp = Path(sys._MEIPASS)
        extra = [str(mp / "tools" / "cli"), str(mp / "tools" / "common"), str(mp / "tools" / "router"), str(mp / "tools"), str(mp), *extra]
    for d in extra:
        if d not in sys.path:
            sys.path.insert(0, d)


_ADAPTER_MODS = {
    "ds41": "serve.adapters.ds41",
    "glm": "serve.adapters.glm",
    "qwen": "serve.adapters.qwen",
    "qwen27": "serve.adapters.qwen",
    "hy4": "serve.adapters.hy4",
    "glimmer": "serve.adapters.glimmer",
    "mistral": "serve.adapters.mistral",
}


def _dispatch_embedded_server(argv: list[str]) -> int | None:
    """Handle internal embedded-server sub-modes invoked by almond-bridge itself."""
    if not argv:
        return None
    mode = argv[0]
    if mode not in ("--serve-router", "--serve-launch", "--serve-adapter"):
        return None
    _ensure_paths()
    rest = argv[1:]
    if mode == "--serve-router":
        import almond_router
        sys.argv = ["almond_router.py", *rest]
        return int(almond_router.main() or 0)
    if mode == "--serve-launch":
        import launch
        return int(launch.serve(rest) or 0)
    if not rest or rest[0] not in _ADAPTER_MODS:
        print(f"almond-bridge: unknown adapter {rest[:1]}", file=sys.stderr)
        return 2
    import importlib
    mod_name = _ADAPTER_MODS[rest[0]]
    mod = importlib.import_module(mod_name)
    sys.argv = [f"{rest[0]}.py", *rest[1:]]
    return int(mod.S.main() or 0)


def install_desktop_entry() -> int:
    return subprocess.run([str(GUI_DIR / "install.sh")]).returncode


def uninstall_desktop_entry() -> int:
    return subprocess.run([str(GUI_DIR / "uninstall.sh")]).returncode


def _open_browser_app(url: str) -> subprocess.Popen | None:
    for browser in ("google-chrome", "chromium", "chromium-browser", "brave-browser"):
        exe = shutil.which(browser)
        if exe:
            try:
                return subprocess.Popen(
                    [exe, f"--app={url}", "--new-window"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except OSError:
                pass
    webbrowser.open(url)
    return None


def _has_desktop_display() -> bool:
    return os.path.exists("/usr/bin/python3") and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def build_parser(cli) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="./almond-gui",
        description="Almond Desktop GUI (native WebKitGTK window + local Python bridge with full CLI parity)",
    )
    g_gui = ap.add_argument_group("Desktop GUI")
    from version import format_version
    g_gui.add_argument("-V", "--version", action="version", version=format_version("almond-gui"))
    g_gui.add_argument("--browser", action="store_true", help="open in browser (--app mode if available) instead of GTK window")
    g_gui.add_argument("--no-window", action="store_true", help="run bridge server only and print URL (for remote/debug)")
    g_gui.add_argument("--port", type=int, default=0, help="bind bridge to localhost port (default: 0, ephemeral)")
    g_gui.add_argument("--devtools", action="store_true", help="enable WebKit2 inspector")
    g_gui.add_argument("--install-desktop", action="store_true", help="install Almond Desktop Tauri app, icon, and GNOME launcher (runs tools/gui/install.sh)")
    g_gui.add_argument("--uninstall-desktop", action="store_true", help="remove installed Almond Desktop Tauri app, icon, and GNOME launcher (runs tools/gui/uninstall.sh)")

    g_conv = ap.add_argument_group("Conversation & Model")
    g_conv.add_argument("-m", "--model", help="model id or alias (glm, ds41, qwen4, glimmer, ...)")
    g_conv.add_argument("-c", "--resume", nargs="?", const="", default=None, metavar="NAME", help="resume last or named chat")
    g_conv.add_argument("--cwd", metavar="DIR", default=None, help="working directory for the agent")
    g_conv.add_argument("--system", default=None, help="system prompt")
    g_conv.add_argument("--ctx", type=cli.ctx_arg, default=None, metavar="TOKENS", help="context window for started router")
    g_conv.add_argument("--hide-thinking", action="store_true", help="hide thinking block by default")
    g_conv.add_argument("--think-lines", type=int, default=0, help="kept for Chat compatibility (0 = full)")
    g_conv.add_argument("--verbose", action="store_true", default=False, help="enable verbose mode")

    g_think = ap.add_argument_group("Thinking & Sampling")
    t = g_think.add_mutually_exclusive_group()
    t.add_argument("--nothink", action="store_true")
    t.add_argument("--think", action="store_true")
    t.add_argument("--think-max", action="store_true")
    t.add_argument("--think-level", metavar="LEVEL")
    g_think.add_argument("--temp", type=float, default=None)
    g_think.add_argument("--top-p", type=float, default=None)
    g_think.add_argument("--top-k", type=int, default=None)
    g_think.add_argument("--min-p", type=float, default=None)
    g_think.add_argument("--repeat-penalty", type=float, default=None)
    g_think.add_argument("--presence-penalty", type=float, default=None)
    g_think.add_argument("--seed", type=int, default=None)
    g_think.add_argument("--max-tokens", type=int, default=None)

    g_ag = ap.add_argument_group("Agent & Orchestrator")
    g_ag.add_argument("--agent", action="store_true", help="enable agent tools on startup")
    g_ag.add_argument("--gui-use", action="store_true", help="enable desktop computer-use tools")
    g_ag.add_argument("--no-web", action="store_true", help="disable web_search and web_fetch")
    g_ag.add_argument("--tools", metavar="NAMES", default=os.environ.get("ALMOND_TOOLS"))
    g_ag.add_argument("--mcp-config", metavar="FILE", default=os.environ.get("ALMOND_MCP_CONFIG"))
    g_ag.add_argument("--agents-md", action="store_true", default=os.environ.get("ALMOND_AGENTS_MD") == "1")
    g_ag.add_argument("--long-task", action="store_true", default=os.environ.get("ALMOND_LONG_TASK") == "1")
    g_ag.add_argument("--auto-approve", "--yes", dest="yes", action="store_true")
    g_ag.add_argument("--allow-tmp", dest="allow_tmp", action="store_true", default=True)
    g_ag.add_argument("--no-allow-tmp", dest="allow_tmp", action="store_false")
    g_ag.add_argument("--orch", action="store_true")
    g_ag.add_argument("--planner", metavar="MODEL", default=None)
    g_ag.add_argument("--executor", metavar="MODEL", default=None)
    g_ag.add_argument("--planner-think", metavar="LEVEL", default=None)
    g_ag.add_argument("--executor-think", metavar="LEVEL", default=None)
    g_ag.add_argument("--orch-auto", action="store_true")
    g_ag.add_argument("--orch-review", choices=cli.ORCH.REVIEW_MODES, default=None)
    g_ag.add_argument("--orch-rounds", type=int, default=None)

    g_srv = ap.add_argument_group("Server")
    g_srv.add_argument("--url", default=None, help="server URL (overrides saved GUI setting & ALMOND_URL)")
    g_srv.add_argument("--api-key", default=None, help="server API key (overrides saved GUI setting & ALMOND_API_KEY)")
    g_srv.add_argument("--session-log", nargs="?", const="local/session-log", default=None)
    g_srv.add_argument("--no-start", action="store_true", help="never start the router automatically")
    g_srv.add_argument("--keep", action="store_true", help="leave a router started by GUI running on exit")
    g_srv.add_argument("--allow-root", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    embedded_rc = _dispatch_embedded_server(raw_argv)
    if embedded_rc is not None:
        return embedded_rc
    _ensure_paths()
    import almond_cli as cli
    import bridge

    ap = build_parser(cli)
    a = ap.parse_args(raw_argv)

    if a.install_desktop:
        return install_desktop_entry()
    if a.uninstall_desktop:
        return uninstall_desktop_entry()

    if hasattr(os, "geteuid") and os.geteuid() == 0 and not a.allow_root:
        sys.exit("almond-gui: refusing to run as root (pass --allow-root to override).")

    cli.VERBOSE[0] = bool(a.verbose)
    if a.cwd:
        wd = Path(a.cwd).expanduser()
        wd = (Path.cwd() / wd) if not wd.is_absolute() else wd
        wd = wd.resolve()
        if not wd.is_dir():
            raise SystemExit(f"almond-gui: no such directory: {a.cwd}")
        os.chdir(wd)

    import threading
    import time

    saved_srv = bridge.load_server_config()
    env_url = os.environ.get("ALMOND_URL", "").strip()
    env_key = os.environ.get("ALMOND_API_KEY", "").strip()
    if a.url:
        server_url = a.url
        server_source = "cli"
    elif env_url:
        server_url = cli._client.default_url()
        server_source = "env"
    elif saved_srv.get("url"):
        server_url = saved_srv["url"]
        server_source = "saved"
    else:
        server_url = cli._client.default_url()
        server_source = "default"

    if a.api_key is not None:
        server_key = a.api_key
    elif env_key:
        server_key = env_key
    elif server_source == "saved":
        server_key = saved_srv.get("api_key", "")
    else:
        server_key = cli._client.default_api_key()

    api = cli.Api(server_url, server_key)
    chat = cli.Chat(api, a)
    chat.started = None

    token = bridge.make_token()
    session = bridge.GuiSession(chat, cli, token)
    session._server_source = server_source
    server = bridge.create_server(session, port=a.port)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/?token={token}"

    srv_thread = threading.Thread(target=server.serve_forever, daemon=True, name="almond-gui-http")
    srv_thread.start()
    session.start_watcher()

    def _try_start_router(allow_missing_notice: bool = True) -> bool:
        if api.up():
            session._server_reachable = True
            return True
        t0 = time.monotonic()
        prefs = bridge.load_ui_prefs()
        if prefs.get("models_dir"):
            os.environ["ALMOND_MODELS_DIR"] = str(prefs["models_dir"])
        session.runtime_mgr.apply_active_env()
        srv_mode = prefs.get("server_mode") or ("bundled" if getattr(sys, "frozen", False) else "repo")
        auto_start = bool(prefs.get("auto_start_router", True))
        has_router_json = (cli.ROOT / "local" / "router.json").is_file()
        has_launch = (cli.ROOT / "tools" / "cli" / "launch.py").is_file()
        has_engine = session._has_engine()
        if a.no_start or srv_mode == "remote" or not auto_start or api.host not in ("127.0.0.1", "localhost", "::1"):
            session._server_reachable = False
            if allow_missing_notice:
                session.hook.on_say(f"Nothing answers at {api.url}")
            return False
        if srv_mode == "bundled" and not has_router_json:
            session._server_reachable = False
            if allow_missing_notice:
                session.hook.on_say(
                    f"No local/router.json found in {cli.ROOT} — install a runtime in Models & Runtime → Runtime "
                    "or set Data Folder in Settings."
                )
            return False
        if srv_mode == "bundled" and not has_engine:
            session._server_reachable = False
            if allow_missing_notice:
                session.hook.on_say(
                    "No almond-engine runtime installed yet. Open Models & Runtime → Runtime to install one."
                )
            return False
        if srv_mode == "repo" and not has_launch:
            session._server_reachable = False
            if allow_missing_notice:
                session.hook.on_say(
                    f"No local repo found in {cli.ROOT} — set Data Folder or switch to Bundled/Remote mode in Settings."
                )
            return False
        session.set_startup_progress("router", "starting router…", 0.0, done=False)
        try:
            chat.started = cli.start_router(api, api.port, a.ctx, a.session_log, mode=srv_mode)
            session._server_reachable = True
            session.set_startup_progress("router", "", time.monotonic() - t0, done=True)
            session.chat.refresh()
            session.sync_server_state(session.chat)
            session.emit_state()
            return True
        except (SystemExit, Exception) as e:
            session._server_reachable = False
            session.set_startup_progress("router", "failed", time.monotonic() - t0, done=True, error=str(e))
            return False

    session._try_start_router_fn = lambda: _try_start_router(allow_missing_notice=False)

    def _startup_init():
        session._set_busy(True, "starting")
        try:
            if not api.up():
                if not _try_start_router(allow_missing_notice=True):
                    return
            else:
                session._server_reachable = True

            if a.mcp_config:
                try:
                    cli.mcp_start(a.mcp_config)
                except RuntimeError as e:
                    session.hook.on_say(f"error: --mcp-config: {e}")

            if api.up():
                active = session.chat
                active.refresh()
                # Attach an already-loaded model without triggering /models/load.
                # Only auto-load a model when the user explicitly passed -m or --orch.
                loaded = next((x for x in active.models if (x.get("status") or {}).get("value") == "loaded"), None)
                if loaded is not None:
                    active.model = loaded
                if a.model:
                    active.pick(a.model)
                elif active.orch.active and a.resume is None:
                    active.pick(active.orch.cfg.planner)
                    if not (a.nothink or a.think_max or a.think_level) and active.orch.cfg.planner_think:
                        active.set_level(active.orch.cfg.planner_think)
                if active.model is not None:
                    if a.nothink:
                        active.set_level("off")
                    elif a.think_max:
                        active.set_level(active.values()[-1] if active.values() else "max")
                    elif a.think_level:
                        active.set_level(a.think_level)
                session.sync_server_state(active)
                if a.resume is not None:
                    f = active.saved_one(a.resume) if a.resume else next(
                        (f for f, d in active.saved() if not a.model or not active.model or d.get("model") == active.model["id"]), None)
                    if f:
                        session.load_session(f)
        except Exception as e:
            session.hook.on_say(f"error: startup: {e}")
        finally:
            if session._busy_label == "starting":
                session._set_busy(False, "")
            session.emit_messages()
            session.emit_state()

    threading.Thread(target=_startup_init, daemon=True, name="almond-gui-init").start()

    stop_event = threading.Event()

    def _on_sig(signum, frame):
        stop_event.set()

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    win_proc = None
    try:
        if a.no_window:
            print(url, flush=True)
            stop_event.wait()
        elif a.browser or not _has_desktop_display():
            if not a.browser:
                print("almond-gui: no desktop display detected, opening in browser.", file=sys.stderr)
            print(f"Almond Desktop GUI running at: http://127.0.0.1:{port}/", flush=True)
            win_proc = _open_browser_app(url)
            if win_proc is not None:
                while win_proc.poll() is None and not stop_event.is_set():
                    stop_event.wait(0.3)
            else:
                stop_event.wait()
        else:
            t_win = time.monotonic()
            cmd = ["/usr/bin/python3", str(WINDOW_SCRIPT), "--url", url, "--icon", str(ICON_PATH), "--title", "Almond"]
            if a.devtools:
                cmd.append("--devtools")
            win_proc = subprocess.Popen(cmd)
            while win_proc.poll() is None and not stop_event.is_set():
                stop_event.wait(0.3)
            # Fall back to browser if GTK3/WebKit2GTK failed immediately on startup
            if win_proc.returncode not in (None, 0) and (time.monotonic() - t_win) < 1.5 and not stop_event.is_set():
                print("almond-gui: GTK3/WebKit2GTK failed to open, falling back to browser.", file=sys.stderr)
                win_proc = _open_browser_app(url)
                if win_proc is not None:
                    while win_proc.poll() is None and not stop_event.is_set():
                        stop_event.wait(0.3)
                else:
                    stop_event.wait()
            elif win_proc.poll() is None:
                win_proc.terminate()
                try:
                    win_proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    win_proc.kill()
        return 0
    finally:
        session.close()
        try:
            if session._chat_dirty and chat.messages:
                chat.save()
        except OSError:
            pass
        server.shutdown()
        server.server_close()
        try:
            cli.GUI.close()
        except Exception:
            pass
        try:
            cli.GUI_AGENT.close()
        except Exception:
            pass
        if cli.MCP["hub"] is not None:
            cli.MCP["hub"].close()
        st = getattr(chat, "started", None)
        if st is not None and st.poll() is None and not a.keep:
            try:
                os.killpg(st.pid, signal.SIGINT)
                st.wait(timeout=180)
            except Exception:
                try:
                    os.killpg(st.pid, signal.SIGKILL)
                except Exception:
                    pass


if __name__ == "__main__":
    sys.exit(main())
