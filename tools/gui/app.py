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

ROOT = Path(__file__).resolve().parents[2]
CLI_DIR = ROOT / "tools" / "cli"
GUI_DIR = ROOT / "tools" / "gui"
ICON_PATH = GUI_DIR / "assets" / "almond.svg"
WINDOW_SCRIPT = GUI_DIR / "window.py"


def _ensure_paths():
    for d in (str(CLI_DIR), str(GUI_DIR)):
        if d not in sys.path:
            sys.path.insert(0, d)


def install_desktop_entry() -> Path:
    apps_dir = Path.home() / ".local" / "share" / "applications"
    apps_dir.mkdir(parents=True, exist_ok=True)
    legacy = apps_dir / "almond.desktop"
    if legacy.exists():
        legacy.unlink()
    desktop_file = apps_dir / "almond-gui.desktop"
    launcher = ROOT / "almond-gui"
    content = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Almond\n"
        "Comment=Local multi-model AI assistant and coding agent\n"
        f"Exec={launcher}\n"
        f"Icon={ICON_PATH}\n"
        "Terminal=false\n"
        "Categories=Development;Utility;\n"
        "StartupWMClass=almond-gui\n"
    )
    desktop_file.write_text(content, encoding="utf-8")
    desktop_file.chmod(0o755)
    if shutil.which("update-desktop-database"):
        subprocess.run(["update-desktop-database", str(apps_dir)], check=False, capture_output=True)
    return desktop_file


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


def _can_launch_gtk_window() -> bool:
    sys_py = "/usr/bin/python3"
    if not os.path.exists(sys_py):
        return False
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    probe = "import gi; gi.require_version('Gtk', '3.0'); gi.require_version('WebKit2', '4.1')"
    r = subprocess.run([sys_py, "-c", probe], capture_output=True)
    return r.returncode == 0


def build_parser(cli) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="./almond-gui",
        description="Almond Desktop GUI (native WebKitGTK window + local Python bridge with full CLI parity)",
    )
    g_gui = ap.add_argument_group("Desktop GUI")
    g_gui.add_argument("--browser", action="store_true", help="open in browser (--app mode if available) instead of GTK window")
    g_gui.add_argument("--no-window", action="store_true", help="run bridge server only and print URL (for remote/debug)")
    g_gui.add_argument("--port", type=int, default=0, help="bind bridge to localhost port (default: 0, ephemeral)")
    g_gui.add_argument("--devtools", action="store_true", help="enable WebKit2 inspector")
    g_gui.add_argument("--install-desktop", action="store_true", help="install GNOME ~/.local/share/applications/almond-gui.desktop")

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
    g_ag.add_argument("--allow-tmp", dest="allow_tmp", action="store_true")
    g_ag.add_argument("--orch", action="store_true")
    g_ag.add_argument("--planner", metavar="MODEL", default=None)
    g_ag.add_argument("--executor", metavar="MODEL", default=None)
    g_ag.add_argument("--planner-think", metavar="LEVEL", default=None)
    g_ag.add_argument("--executor-think", metavar="LEVEL", default=None)
    g_ag.add_argument("--orch-auto", action="store_true")
    g_ag.add_argument("--orch-review", choices=cli.ORCH.REVIEW_MODES, default=None)
    g_ag.add_argument("--orch-rounds", type=int, default=None)

    g_srv = ap.add_argument_group("Server")
    g_srv.add_argument("--url", default=cli._client.default_url())
    g_srv.add_argument("--api-key", default=cli._client.default_api_key())
    g_srv.add_argument("--session-log", nargs="?", const="local/session-log", default=None)
    g_srv.add_argument("--no-start", action="store_true", help="never start the router automatically")
    g_srv.add_argument("--keep", action="store_true", help="leave a router started by GUI running on exit")
    g_srv.add_argument("--allow-root", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    _ensure_paths()
    import almond_cli as cli
    import bridge

    ap = build_parser(cli)
    a = ap.parse_args(argv)

    if a.install_desktop:
        p = install_desktop_entry()
        print(f"Installed desktop entry: {p}")
        return 0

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

    api = cli.Api(a.url, a.api_key)
    started = None
    if not api.up():
        if a.no_start or api.host not in ("127.0.0.1", "localhost"):
            print(f"almond-gui: warning: nothing answers at {a.url} (--no-start or remote host)")
        else:
            started = cli.start_router(api, api.port, a.ctx, a.session_log)

    if a.mcp_config:
        try:
            cli.mcp_start(a.mcp_config)
        except RuntimeError as e:
            print(f"almond-gui: --mcp-config: {e}", file=sys.stderr)

    chat = cli.Chat(api, a)
    chat.started = started
    if api.up():
        try:
            resume_f = None
            if a.resume is not None and not a.model:
                resume_f = chat.saved_one(a.resume) if a.resume else next((f for f, _ in chat.saved()), None)
                want = json.loads(resume_f.read_text(encoding="utf-8")).get("model") if resume_f else None
                try:
                    chat.pick(want)
                except SystemExit:
                    chat.pick(None)
            elif chat.orch.active and not a.model and a.resume is None:
                chat.pick(chat.orch.cfg.planner)
                if not (a.nothink or a.think_max or a.think_level) and chat.orch.cfg.planner_think:
                    chat.set_level(chat.orch.cfg.planner_think)
            else:
                chat.pick(a.model)
            if a.nothink:
                chat.set_level("off")
            elif a.think_max:
                chat.set_level(chat.values()[-1] if chat.values() else "max")
            elif a.think_level:
                chat.set_level(a.think_level)
            if a.resume is not None:
                f = resume_f or (chat.saved_one(a.resume) if a.resume else next(
                    (f for f, d in chat.saved() if not a.model or d.get("model") == chat.model["id"]), None))
                if f:
                    chat.load(f, keep_model=bool(a.model))
        except Exception as e:
            print(f"almond-gui: startup model note: {e}", file=sys.stderr)

    token = bridge.make_token()
    session = bridge.GuiSession(chat, cli, token)
    server = bridge.create_server(session, port=a.port)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/?token={token}"

    import threading
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True, name="almond-gui-http")
    srv_thread.start()
    session.start_watcher()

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
        elif a.browser or not _can_launch_gtk_window():
            if not a.browser:
                print("almond-gui: GTK3/WebKit2GTK unavailable, opening in browser.", file=sys.stderr)
            print(f"Almond Desktop GUI running at: http://127.0.0.1:{port}/", flush=True)
            win_proc = _open_browser_app(url)
            if win_proc is not None:
                while win_proc.poll() is None and not stop_event.is_set():
                    stop_event.wait(0.3)
            else:
                stop_event.wait()
        else:
            cmd = ["/usr/bin/python3", str(WINDOW_SCRIPT), "--url", url, "--icon", str(ICON_PATH), "--title", "Almond"]
            if a.devtools:
                cmd.append("--devtools")
            win_proc = subprocess.Popen(cmd)
            while win_proc.poll() is None and not stop_event.is_set():
                stop_event.wait(0.3)
            if win_proc.poll() is None:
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
