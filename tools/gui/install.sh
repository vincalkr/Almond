#!/usr/bin/env bash
# tools/gui/install.sh - Install Almond Desktop GUI executable, icon, and GNOME launcher.
#   ./tools/gui/install.sh            # per-user install (~/.local/bin, ~/.local/share/...)
#   sudo ./tools/gui/install.sh --system  # system-wide install (/usr/local/bin, /usr/share/...)
set -euo pipefail

MODE="user"
for arg in "$@"; do
    case "$arg" in
        --system) MODE="system" ;;
        -h|--help)
            cat <<'EOF'
Usage: ./tools/gui/install.sh [--system]

Installs Almond Desktop GUI:
  - almond-gui executable symlink on PATH
  - scalable SVG icon (hicolor icon theme)
  - GNOME / freedesktop application launcher (almond-gui.desktop)

Options:
  --system   Install system-wide (/usr/local/bin, /usr/share) — requires root
  -h, --help Show this help
EOF
            exit 0
            ;;
        *)
            echo "install.sh: unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

if [ "$MODE" = "user" ]; then
    if [ "$(id -u)" -eq 0 ] && [ "${ALMOND_ALLOW_ROOT_USER_INSTALL:-0}" != "1" ]; then
        echo "install.sh: refusing to run per-user install as root." >&2
        echo "Run as your regular user, or pass --system with sudo." >&2
        exit 1
    fi
    BIN_DIR="${HOME}/.local/bin"
    APP_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/applications"
    ICON_BASE="${XDG_DATA_HOME:-${HOME}/.local/share}/icons/hicolor"
else
    if [ "$(id -u)" -ne 0 ]; then
        echo "install.sh: --system requires root (use sudo)." >&2
        exit 1
    fi
    BIN_DIR="/usr/local/bin"
    APP_DIR="/usr/share/applications"
    ICON_BASE="/usr/share/icons/hicolor"
fi

ICON_DIR="${ICON_BASE}/scalable/apps"
ICON_PNG_DIR="${ICON_BASE}/256x256/apps"
SCRIPT_PATH="$(readlink -f "$0")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/../.." && pwd)"
LAUNCHER_SRC="${REPO_ROOT}/almond-gui"
ICON_SRC="${REPO_ROOT}/tools/gui/assets/almond.svg"

if [ ! -x "$LAUNCHER_SRC" ]; then
    echo "install.sh: missing executable launcher at $LAUNCHER_SRC" >&2
    exit 1
fi
if [ ! -f "$ICON_SRC" ]; then
    echo "install.sh: missing icon at $ICON_SRC" >&2
    exit 1
fi

mkdir -p "$BIN_DIR" "$APP_DIR" "$ICON_DIR" "$ICON_PNG_DIR"

# 1. Executable symlink on PATH
ln -sfn "$LAUNCHER_SRC" "${BIN_DIR}/almond-gui"

# 2. Hicolor scalable SVG icon + 256x256 PNG fallback (best-effort via GdkPixbuf)
install -m 644 "$ICON_SRC" "${ICON_DIR}/almond-gui.svg"
if [ -x /usr/bin/python3 ]; then
    /usr/bin/python3 - "$ICON_SRC" "${ICON_PNG_DIR}/almond-gui.png" <<'PY' >/dev/null 2>&1 || true
import sys, gi
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import GdkPixbuf
pb = GdkPixbuf.Pixbuf.new_from_file_at_size(sys.argv[1], 256, 256)
pb.savev(sys.argv[2], "png", [], [])
PY
fi

# 3. Remove legacy almond.desktop if it belongs to this repo
LEGACY_DESKTOP="${APP_DIR}/almond.desktop"
if [ -f "$LEGACY_DESKTOP" ] && grep -q "almond-gui" "$LEGACY_DESKTOP" 2>/dev/null; then
    rm -f "$LEGACY_DESKTOP"
fi

# 4. Freedesktop / GNOME desktop launcher (absolute Icon path avoids stale icon-theme caches)
DESKTOP_FILE="${APP_DIR}/almond-gui.desktop"
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Almond
GenericName=AI Assistant
Comment=Local multi-model AI assistant and coding agent
Exec=${BIN_DIR}/almond-gui
TryExec=${BIN_DIR}/almond-gui
Icon=${ICON_DIR}/almond-gui.svg
Terminal=false
Categories=Development;
Keywords=AI;LLM;Chat;Agent;Almond;
StartupNotify=true
StartupWMClass=almond-gui
Actions=agent;browser;

[Desktop Action agent]
Name=Open with Agent Mode
Exec=${BIN_DIR}/almond-gui --agent

[Desktop Action browser]
Name=Open in Browser
Exec=${BIN_DIR}/almond-gui --browser
EOF
chmod 644 "$DESKTOP_FILE"
touch "$DESKTOP_FILE"

# 5. Refresh desktop and icon caches (including stale .icon-theme.cache without index.theme)
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APP_DIR" >/dev/null 2>&1 || true
fi
if [ -f "${ICON_BASE}/.icon-theme.cache" ] && [ ! -f "${ICON_BASE}/index.theme" ]; then
    rm -f "${ICON_BASE}/.icon-theme.cache"
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    if [ -f "${ICON_BASE}/index.theme" ]; then
        gtk-update-icon-cache -f -t "$ICON_BASE" >/dev/null 2>&1 || true
    else
        gtk-update-icon-cache -f -t --ignore-theme-index "$ICON_BASE" >/dev/null 2>&1 || true
    fi
fi

echo "Almond Desktop GUI installed (${MODE}):"
echo "  Executable: ${BIN_DIR}/almond-gui -> ${LAUNCHER_SRC}"
echo "  Icon:       ${ICON_DIR}/almond-gui.svg"
if [ -f "${ICON_PNG_DIR}/almond-gui.png" ]; then
    echo "  Icon (PNG): ${ICON_PNG_DIR}/almond-gui.png"
fi
echo "  Launcher:   ${DESKTOP_FILE}"

case ":${PATH}:" in
    *":${BIN_DIR}:"*) ;;
    *)
        echo ""
        echo "Note: ${BIN_DIR} is not currently in PATH."
        echo "Add this to ~/.bashrc or ~/.profile:"
        echo "  export PATH=\"${BIN_DIR}:\$PATH\""
        ;;
esac

if [ -x /usr/bin/python3 ]; then
    if ! /usr/bin/python3 -c "import gi; gi.require_version('Gdk', '3.0'); gi.require_version('Gtk', '3.0'); gi.require_version('WebKit2', '4.1')" >/dev/null 2>&1; then
        echo ""
        echo "Warning: GTK3 / WebKit2GTK 4.1 not detected in /usr/bin/python3."
        echo "almond-gui will fall back to opening in your browser (--browser)."
    fi
fi

echo ""
echo "Launch from terminal with 'almond-gui' or from your GNOME application launcher ('Almond')."
echo "To uninstall: ${REPO_ROOT}/tools/gui/uninstall.sh$([ "$MODE" = "system" ] && printf ' --system')"
