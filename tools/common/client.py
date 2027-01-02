"""tools/common/client.py - shared ALMOND_URL / ALMOND_API_KEY and persistent data-dir defaults."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

DEFAULT_BASE_URL = "http://127.0.0.1:8150"


def default_data_dir() -> Path:
    """Return the persistent per-user Almond data directory for standalone/frozen builds."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Almond"
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "Almond"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "almond"


def default_state_dir() -> Path:
    """Return the persistent per-user Almond GUI state directory (prefs, window, server config)."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Almond" / "state"
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Almond"
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "almond"


def saved_data_dir_pref() -> Path | None:
    """Read optional `data_dir` override from gui-prefs.json without circular imports."""
    prefs = default_state_dir() / "gui-prefs.json"
    try:
        data = json.loads(prefs.read_text(encoding="utf-8"))
        val = str(data.get("data_dir") or "").strip() if isinstance(data, dict) else ""
        if val:
            return Path(os.path.expanduser(val)).resolve()
    except (OSError, ValueError):
        pass
    return None


def resolve_root(file_path: str | Path, parents: int = 2) -> Path:
    """Resolve Almond's data root (where `local/chats/`, `local/jobs/`, etc. live).

    Priority:
      1. `ALMOND_HOME` environment variable (always wins)
      2. When running frozen (PyInstaller standalone): saved `data_dir` in gui-prefs.json,
         falling back to `default_data_dir()` (NEVER the ephemeral `_MEIxxxxxx` temp dir!)
      3. Normal repo checkout: `Path(file_path).resolve().parents[parents]`
    """
    env_home = os.environ.get("ALMOND_HOME", "").strip()
    if env_home:
        return Path(os.path.expanduser(env_home)).resolve()
    if getattr(sys, "frozen", False):
        return saved_data_dir_pref() or default_data_dir()
    return Path(file_path).resolve().parents[parents]


def default_url(v1: bool = False) -> str:
    """Return ALMOND_URL (or default localhost:8150), with or without trailing '/v1'."""
    u = (os.environ.get("ALMOND_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    if v1:
        return u if u.endswith("/v1") else u + "/v1"
    return u[:-3] if u.endswith("/v1") else u


def default_api_key() -> str:
    """Return ALMOND_API_KEY from the environment (empty string when unset)."""
    return os.environ.get("ALMOND_API_KEY", "").strip()
