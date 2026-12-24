"""tools/common/almond_notify.py - a short message when something long ends: on Telegram (the bot of local/telegram.json, to its
first allowed user) and/or on the desktop (notify-send).  Off unless ALMOND_NOTIFY names the channels:

    ALMOND_NOTIFY=telegram           ALMOND_NOTIFY=desktop           ALMOND_NOTIFY=telegram,desktop
    ALMOND_NOTIFY_AFTER=120          the chat: an agent's turn that took at least this many seconds (default 120)

What sends one: the chat's background job that ends, an agent turn that took ALMOND_NOTIFY_AFTER seconds or more
(its answer's first line), a server batch that ends (serve/batches.py), and with --gui-use a turn that acted on the
desktop (on ALMOND_NOTIFY's channels, else the desktop's; ALMOND_GUI_NOTIFY=0 turns it off).  Standard library only; a channel that fails
writes one line to stderr and the work goes on.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ("telegram", "desktop")


def channels() -> list[str]:
    return [c for c in (x.strip() for x in os.environ.get("ALMOND_NOTIFY", "").lower().split(",")) if c in CHANNELS]


def after_s() -> float:
    try:
        return float(os.environ.get("ALMOND_NOTIFY_AFTER", "120"))
    except ValueError:
        return 120.0


def _telegram(title: str, text: str):
    conf = json.loads((ROOT / "local" / "telegram.json").read_text())
    users = conf.get("allowed_users") or []
    if not conf.get("token") or not users:
        raise RuntimeError("local/telegram.json needs token and allowed_users")
    body = json.dumps({"chat_id": users[0], "text": f"🔔 {title}\n{text}"[:4000],
                       "disable_web_page_preview": True}).encode()
    req = urllib.request.Request(f"https://api.telegram.org/bot{conf['token']}/sendMessage", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        if not json.loads(r.read()).get("ok"):
            raise RuntimeError("sendMessage refused")


def _desktop(title: str, text: str):
    subprocess.run(["notify-send", "-a", "Almond", title, text[:500]], timeout=10, check=True,
                   capture_output=True)


def send(title: str, text: str = "", wait: bool = False, chosen: list[str] | None = None) -> list[str]:
    """Send on every channel ALMOND_NOTIFY names, or on `chosen` (in the background unless wait); -> the channels
    tried."""
    chosen = channels() if chosen is None else [c for c in chosen if c in CHANNELS]

    def go():
        for c in chosen:
            try:
                (_telegram if c == "telegram" else _desktop)(title, text)
            except Exception as e:              # a notification must never break the work it reports
                print(f"[almond] notify {c}: {e}", file=sys.stderr, flush=True)
    if chosen:
        if wait:
            go()
        else:
            threading.Thread(target=go, daemon=True, name="almond-notify").start()
    return chosen
