#!/usr/bin/env bash
# tools/gui/tauri/build.sh - Thin launcher for the guided cross-platform Tauri builder (build.py).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="python3"
exec "$PY" "$HERE/build.py" "$@"
