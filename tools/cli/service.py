#!/usr/bin/env python3
"""tools/cli/service.py - manage Almond's router as a systemd --user service (`./almond service`)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UNIT_NAME = "almond.service"
UNIT_PATH = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "systemd" / "user" / UNIT_NAME


def render_unit(lan: bool = False, port: str = "8150") -> str:
    args = [str(ROOT / "almond"), "serve"]
    if lan:
        args.append("--lan")
    if port and port != "8150":
        args += ["--port", port]
    exec_start = " ".join(args)
    return (
        "[Unit]\n"
        "Description=Almond LLM Router\n"
        "After=network-online.target\n"
        "\n"
        "[Service]\n"
        "Type=simple\n"
        f"WorkingDirectory={ROOT}\n"
        f"ExecStart={exec_start}\n"
        "ExecStop=/bin/kill -INT $MAINPID\n"
        "Restart=on-failure\n"
        "RestartSec=5\n"
        "TimeoutStopSec=60\n"
        "Environment=ALMOND_NO_LOGO=1\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def _run(cmd: list[str], check: bool = True) -> int:
    return subprocess.run(cmd, check=check).returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="./almond service",
        description="Manage Almond's router as a systemd --user service",
    )
    sp = ap.add_subparsers(dest="cmd", required=True)
    pi = sp.add_parser("install", help="write ~/.config/systemd/user/almond.service and enable it")
    pi.add_argument("--lan", action="store_true", help="expose on LAN (--lan with local/api-key.txt)")
    pi.add_argument("--port", default="8150", help="port to listen on (default: 8150)")
    pi.add_argument("--start", action="store_true", help="start the service immediately after installing")
    sp.add_parser("uninstall", help="stop, disable, and remove the unit file")
    sp.add_parser("start", help="start almond.service")
    sp.add_parser("stop", help="stop almond.service")
    sp.add_parser("restart", help="restart almond.service")
    sp.add_parser("status", help="show systemctl --user status")
    pl = sp.add_parser("logs", help="follow journalctl --user logs")
    pl.add_argument("-n", "--lines", default="50", help="initial lines to show (default: 50)")
    a = ap.parse_args(argv)

    if a.cmd == "install":
        if not a.port.isdigit():
            raise SystemExit(f"almond service: --port must be a number (got {a.port!r})")
        UNIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        UNIT_PATH.write_text(render_unit(lan=a.lan, port=a.port), encoding="utf-8")
        print(f"wrote {UNIT_PATH}")
        _run(["systemctl", "--user", "daemon-reload"])
        _run(["systemctl", "--user", "enable", UNIT_NAME])
        if a.start:
            _run(["systemctl", "--user", "start", UNIT_NAME])
        else:
            print("run: ./almond service start  (logs: ./almond service logs)")
        return 0
    if a.cmd == "uninstall":
        _run(["systemctl", "--user", "disable", "--now", UNIT_NAME], check=False)
        if UNIT_PATH.exists():
            UNIT_PATH.unlink()
            print(f"removed {UNIT_PATH}")
        _run(["systemctl", "--user", "daemon-reload"], check=False)
        return 0
    if a.cmd in ("start", "stop", "restart", "status"):
        return _run(["systemctl", "--user", a.cmd, UNIT_NAME], check=False)
    if a.cmd == "logs":
        os.execvp("journalctl", ["journalctl", "--user", "-u", UNIT_NAME, "-n", a.lines, "-f"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
