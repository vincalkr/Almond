#!/usr/bin/env bash
# tools/gui/uninstall.sh - Uninstall the Almond Desktop Tauri app, icon, and GNOME launcher.
#   ./tools/gui/uninstall.sh                  # per-user uninstall
#   ./tools/gui/uninstall.sh --purge-state    # also remove GUI prefs/window/server state files
#   ./tools/gui/uninstall.sh --purge-runtime  # also remove downloaded runtimes (~/.local/share/almond/runtime/)
#   sudo ./tools/gui/uninstall.sh --system    # system-wide uninstall
set -euo pipefail

MODE="user"
PURGE_STATE=0
PURGE_RUNTIME=0
for arg in "$@"; do
    case "$arg" in
        --system) MODE="system" ;;
        --purge-state) PURGE_STATE=1 ;;
        --purge-runtime) PURGE_RUNTIME=1 ;;
        -h|--help)
            cat <<'EOF'
Usage: ./tools/gui/uninstall.sh [--system] [--purge-state] [--purge-runtime]

Removes the installed Almond Desktop Tauri app, almond-bridge sidecar,
almond-gui launcher, icon, and GNOME desktop entry.
Never deletes saved chats (local/chats/ or ~/.local/share/almond/local/chats/), models, or configs.

Options:
  --system         Uninstall system-wide (/opt/almond-desktop, /usr/local/bin, /usr/share) — requires root
  --purge-state    Also remove GUI state files (gui-window.json, gui-prefs.json, gui-server.json)
  --purge-runtime  Also remove downloaded engine runtimes and extra modules (~/.local/share/almond/runtime/)
  -h, --help       Show this help
EOF
            exit 0
            ;;
        *)
            echo "uninstall.sh: unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

if [ "$MODE" = "user" ]; then
    BIN_DIR="${HOME}/.local/bin"
    APP_LIB_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/almond-desktop"
    APP_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/applications"
    ICON_BASE="${XDG_DATA_HOME:-${HOME}/.local/share}/icons/hicolor"
else
    if [ "$(id -u)" -ne 0 ]; then
        echo "uninstall.sh: --system requires root (use sudo)." >&2
        exit 1
    fi
    BIN_DIR="/usr/local/bin"
    APP_LIB_DIR="/opt/almond-desktop"
    APP_DIR="/usr/share/applications"
    ICON_BASE="/usr/share/icons/hicolor"
fi

ICON_DIR="${ICON_BASE}/scalable/apps"
ICON_PNG_DIR="${ICON_BASE}/256x256/apps"
REMOVED=0

remove_if_exists() {
    local target="$1"
    if [ -e "$target" ] || [ -L "$target" ]; then
        rm -rf "$target"
        echo "  Removed: $target"
        REMOVED=$((REMOVED + 1))
    fi
}

echo "Uninstalling Almond Desktop GUI (${MODE})..."
remove_if_exists "$APP_LIB_DIR"
remove_if_exists "${BIN_DIR}/almond-gui"
remove_if_exists "${APP_DIR}/almond-gui.desktop"
remove_if_exists "${ICON_DIR}/almond-gui.svg"
remove_if_exists "${ICON_PNG_DIR}/almond-gui.png"

LEGACY_DESKTOP="${APP_DIR}/almond.desktop"
if [ -f "$LEGACY_DESKTOP" ] && grep -qE "almond-gui|almond-desktop" "$LEGACY_DESKTOP" 2>/dev/null; then
    remove_if_exists "$LEGACY_DESKTOP"
fi

if [ "$PURGE_STATE" -eq 1 ]; then
    STATE_DIR="${XDG_STATE_HOME:-${HOME}/.local/state}/almond"
    remove_if_exists "${STATE_DIR}/gui-window.json"
    remove_if_exists "${STATE_DIR}/gui-prefs.json"
    remove_if_exists "${STATE_DIR}/gui-server.json"
fi

if [ "$PURGE_RUNTIME" -eq 1 ]; then
    DATA_BASE="${XDG_DATA_HOME:-${HOME}/.local/share}/almond"
    remove_if_exists "${DATA_BASE}/runtime"
fi

if command -v update-desktop-database >/dev/null 2>&1 && [ -d "$APP_DIR" ]; then
    update-desktop-database "$APP_DIR" >/dev/null 2>&1 || true
fi
if [ -f "${ICON_BASE}/.icon-theme.cache" ] && [ ! -f "${ICON_BASE}/index.theme" ]; then
    rm -f "${ICON_BASE}/.icon-theme.cache"
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1 && [ -d "$ICON_BASE" ]; then
    if [ -f "${ICON_BASE}/index.theme" ]; then
        gtk-update-icon-cache -f -t "$ICON_BASE" >/dev/null 2>&1 || true
    else
        gtk-update-icon-cache -f -t --ignore-theme-index "$ICON_BASE" >/dev/null 2>&1 || true
    fi
fi

if [ "$REMOVED" -eq 0 ]; then
    echo "  Nothing to remove (not installed)."
else
    echo "Done. Saved chats, models, and local configs were left untouched."
fi
