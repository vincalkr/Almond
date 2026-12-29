#!/usr/bin/env bash
# tools/gui/uninstall.sh - Uninstall Almond Desktop GUI executable, icon, and GNOME launcher.
#   ./tools/gui/uninstall.sh                  # per-user uninstall
#   ./tools/gui/uninstall.sh --purge-state    # also remove ~/.local/state/almond/gui-window.json
#   sudo ./tools/gui/uninstall.sh --system    # system-wide uninstall
set -euo pipefail

MODE="user"
PURGE_STATE=0
for arg in "$@"; do
    case "$arg" in
        --system) MODE="system" ;;
        --purge-state) PURGE_STATE=1 ;;
        -h|--help)
            cat <<'EOF'
Usage: ./tools/gui/uninstall.sh [--system] [--purge-state]

Removes Almond Desktop GUI executable symlink, icon, and GNOME desktop entry.
Never deletes saved chats (local/chats/), models (models/), or configs (local/).

Options:
  --system       Uninstall system-wide (/usr/local/bin, /usr/share) — requires root
  --purge-state  Also remove saved GUI window geometry (~/.local/state/almond/gui-window.json)
  -h, --help     Show this help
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
    APP_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/applications"
    ICON_BASE="${XDG_DATA_HOME:-${HOME}/.local/share}/icons/hicolor"
else
    if [ "$(id -u)" -ne 0 ]; then
        echo "uninstall.sh: --system requires root (use sudo)." >&2
        exit 1
    fi
    BIN_DIR="/usr/local/bin"
    APP_DIR="/usr/share/applications"
    ICON_BASE="/usr/share/icons/hicolor"
fi

ICON_DIR="${ICON_BASE}/scalable/apps"
ICON_PNG_DIR="${ICON_BASE}/256x256/apps"
REMOVED=0

remove_if_exists() {
    local target="$1"
    if [ -e "$target" ] || [ -L "$target" ]; then
        rm -f "$target"
        echo "  Removed: $target"
        REMOVED=$((REMOVED + 1))
    fi
}

echo "Uninstalling Almond Desktop GUI (${MODE})..."
remove_if_exists "${BIN_DIR}/almond-gui"
remove_if_exists "${APP_DIR}/almond-gui.desktop"
remove_if_exists "${ICON_DIR}/almond-gui.svg"
remove_if_exists "${ICON_PNG_DIR}/almond-gui.png"

LEGACY_DESKTOP="${APP_DIR}/almond.desktop"
if [ -f "$LEGACY_DESKTOP" ] && grep -q "almond-gui" "$LEGACY_DESKTOP" 2>/dev/null; then
    remove_if_exists "$LEGACY_DESKTOP"
fi

if [ "$PURGE_STATE" -eq 1 ]; then
    remove_if_exists "${XDG_STATE_HOME:-${HOME}/.local/state}/almond/gui-window.json"
    remove_if_exists "${XDG_STATE_HOME:-${HOME}/.local/state}/almond/gui-prefs.json"
    remove_if_exists "${XDG_STATE_HOME:-${HOME}/.local/state}/almond/gui-server.json"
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
