"""tools/common/client.py - shared ALMOND_URL / ALMOND_API_KEY defaults for Almond CLI tools."""
from __future__ import annotations

import os

DEFAULT_BASE_URL = "http://127.0.0.1:8150"


def default_url(v1: bool = False) -> str:
    """Return ALMOND_URL (or default localhost:8150), with or without trailing '/v1'."""
    u = (os.environ.get("ALMOND_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    if v1:
        return u if u.endswith("/v1") else u + "/v1"
    return u[:-3] if u.endswith("/v1") else u


def default_api_key() -> str:
    """Return ALMOND_API_KEY from the environment (empty string when unset)."""
    return os.environ.get("ALMOND_API_KEY", "").strip()
