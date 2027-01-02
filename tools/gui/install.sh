#!/usr/bin/env bash
# tools/gui/install.sh - Build (if needed) and install the Almond Desktop Tauri app, icon, and GNOME launcher.
#   ./tools/gui/install.sh                 # per-user install (~/.local/share/almond-desktop, ~/.local/bin/almond-gui)
#   ./tools/gui/install.sh --build         # force rebuild via tools/gui/tauri/build.sh
#   ./tools/gui/install.sh --shell         # build/install lightweight Tauri shell (uses ALMOND_HOME)
#   sudo ./tools/gui/install.sh --system   # system-wide install (/opt/almond-desktop, /usr/local/bin, /usr/share)
set -euo pipefail

MODE="user"
BUILD_MODE="standalone"
FORCE_BUILD=0
NO_BUILD=0
LEGACY=0

for arg in "$@"; do
    case "$arg" in
        --system) MODE="system" ;;
        --build) FORCE_BUILD=1 ;;
        --no-build) NO_BUILD=1 ;;
        --shell) BUILD_MODE="shell" ;;
        --legacy) LEGACY=1 ;;
        -h|--help)
            cat <<'EOF'
Usage: ./tools/gui/install.sh [--system] [--build | --no-build] [--shell] [--legacy]

Installs the Almond Desktop Tauri standalone app:
  - Tauri desktop binary (+ bundled almond-bridge sidecar when available)
  - almond-gui launcher on PATH
  - scalable SVG icon + 256x256 PNG fallback (hicolor icon theme)
  - GNOME / freedesktop application launcher (almond-gui.desktop)

Options:
  --system     Install system-wide (/opt/almond-desktop, /usr/local/bin, /usr/share) — requires root
  --build      Force rebuilding the Tauri app before installing
  --no-build   Do not invoke build.sh if the Tauri binary is missing
  --shell      Install lightweight Tauri shell referencing this repository via ALMOND_HOME
  --legacy     Install legacy Python/GTK symlink launcher instead of Tauri
  -h, --help   Show this help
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
    APP_LIB_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/almond-desktop"
    APP_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/applications"
    ICON_BASE="${XDG_DATA_HOME:-${HOME}/.local/share}/icons/hicolor"
else
    if [ "$(id -u)" -ne 0 ]; then
        echo "install.sh: --system requires root (use sudo)." >&2
        exit 1
    fi
    BIN_DIR="/usr/local/bin"
    APP_LIB_DIR="/opt/almond-desktop"
    APP_DIR="/usr/share/applications"
    ICON_BASE="/usr/share/icons/hicolor"
fi

ICON_DIR="${ICON_BASE}/scalable/apps"
ICON_PNG_DIR="${ICON_BASE}/256x256/apps"
SCRIPT_PATH="$(readlink -f "$0")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/../.." && pwd)"
TAURI_DIR="${REPO_ROOT}/tools/gui/tauri"
SRC_TAURI="${TAURI_DIR}/src-tauri"
LEGACY_LAUNCHER="${REPO_ROOT}/almond-gui"
ICON_SRC="${REPO_ROOT}/tools/gui/assets/almond.svg"

if [ ! -f "$ICON_SRC" ]; then
    echo "install.sh: missing icon at $ICON_SRC" >&2
    exit 1
fi

find_tauri_bin() {
    local cand
    for cand in \
        "${SRC_TAURI}/target/release/almond-desktop" \
        "${SRC_TAURI}/target"/*/release/almond-desktop; do
        if [ -f "$cand" ] && [ -x "$cand" ]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    return 1
}

find_sidecar_bin() {
    local tauri_bin="$1"
    local bin_dir
    bin_dir="$(dirname "$tauri_bin")"
    if [ -f "${bin_dir}/almond-bridge" ] && [ -x "${bin_dir}/almond-bridge" ]; then
        printf '%s\n' "${bin_dir}/almond-bridge"
        return 0
    fi
    local cand
    for cand in "${SRC_TAURI}/binaries"/almond-bridge-*; do
        if [ -f "$cand" ] && [ -x "$cand" ]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    return 1
}

INSTALLED_KIND="tauri"
SIDECAR_INSTALLED=""

if [ "$LEGACY" -eq 1 ]; then
    if [ ! -x "$LEGACY_LAUNCHER" ]; then
        echo "install.sh: missing executable launcher at $LEGACY_LAUNCHER" >&2
        exit 1
    fi
    mkdir -p "$BIN_DIR" "$APP_DIR" "$ICON_DIR" "$ICON_PNG_DIR"
    ln -sfn "$LEGACY_LAUNCHER" "${BIN_DIR}/almond-gui"
    INSTALLED_KIND="legacy"
    WM_CLASS="almond-gui"
else
    TAURI_BIN=""
    if [ "$FORCE_BUILD" -eq 0 ]; then
        TAURI_BIN="$(find_tauri_bin || true)"
    fi

    if [ -z "$TAURI_BIN" ] || [ "$FORCE_BUILD" -eq 1 ]; then
        if [ "$NO_BUILD" -eq 1 ]; then
            echo "install.sh: Tauri binary not found in ${SRC_TAURI}/target/release/." >&2
            echo "Build it first with: ./tools/gui/tauri/build.sh --mode ${BUILD_MODE} --yes" >&2
            exit 1
        fi
        if [ "$(id -u)" -eq 0 ]; then
            echo "install.sh: refusing to build Tauri/PyInstaller as root." >&2
            echo "Build as your regular user first:" >&2
            echo "  ./tools/gui/tauri/build.sh --mode ${BUILD_MODE} --yes" >&2
            echo "Then run: sudo ./tools/gui/install.sh --system --no-build" >&2
            exit 1
        fi
        echo "Building Almond Desktop (Tauri, mode: ${BUILD_MODE})..."
        "${TAURI_DIR}/build.sh" --mode "$BUILD_MODE" --yes
        TAURI_BIN="$(find_tauri_bin || true)"
        if [ -z "$TAURI_BIN" ]; then
            echo "install.sh: build finished but almond-desktop binary was not found." >&2
            exit 1
        fi
    fi

    mkdir -p "$APP_LIB_DIR" "$BIN_DIR" "$APP_DIR" "$ICON_DIR" "$ICON_PNG_DIR"
    install -m 755 "$TAURI_BIN" "${APP_LIB_DIR}/almond-desktop.new"
    mv -f "${APP_LIB_DIR}/almond-desktop.new" "${APP_LIB_DIR}/almond-desktop"

    SIDECAR_SRC="$(find_sidecar_bin "$TAURI_BIN" || true)"
    if [ -n "$SIDECAR_SRC" ]; then
        install -m 755 "$SIDECAR_SRC" "${APP_LIB_DIR}/almond-bridge.new"
        mv -f "${APP_LIB_DIR}/almond-bridge.new" "${APP_LIB_DIR}/almond-bridge"
        SIDECAR_INSTALLED="${APP_LIB_DIR}/almond-bridge"
    fi

    # Install PATH launcher (standalone needs no repo path; --shell exports ALMOND_HOME)
    rm -f "${BIN_DIR}/almond-gui"
    if [ "$BUILD_MODE" = "shell" ] || [ -z "$SIDECAR_SRC" ]; then
        cat > "${BIN_DIR}/almond-gui" <<EOF
#!/bin/sh
export ALMOND_HOME="\${ALMOND_HOME:-${REPO_ROOT}}"
exec "${APP_LIB_DIR}/almond-desktop" "\$@"
EOF
        chmod 755 "${BIN_DIR}/almond-gui"
    else
        ln -sfn "${APP_LIB_DIR}/almond-desktop" "${BIN_DIR}/almond-gui"
    fi
    WM_CLASS="almond-desktop"
fi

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
if [ -f "$LEGACY_DESKTOP" ] && grep -qE "almond-gui|almond-desktop" "$LEGACY_DESKTOP" 2>/dev/null; then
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
Comment=Local and remote multi-model AI assistant and coding agent
Exec=${BIN_DIR}/almond-gui
TryExec=${BIN_DIR}/almond-gui
Icon=${ICON_DIR}/almond-gui.svg
Terminal=false
Categories=Development;
Keywords=AI;LLM;Chat;Agent;Almond;
StartupNotify=true
StartupWMClass=${WM_CLASS}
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

echo "Almond Desktop GUI installed (${MODE}, ${INSTALLED_KIND}):"
if [ "$INSTALLED_KIND" = "tauri" ]; then
    echo "  App dir:    ${APP_LIB_DIR}"
    echo "  Binary:     ${APP_LIB_DIR}/almond-desktop"
    if [ -n "$SIDECAR_INSTALLED" ]; then
        echo "  Sidecar:    ${SIDECAR_INSTALLED}"
    else
        echo "  Sidecar:    (none — using ALMOND_HOME=${REPO_ROOT})"
    fi
    echo "  Launcher:   ${BIN_DIR}/almond-gui"
else
    echo "  Executable: ${BIN_DIR}/almond-gui -> ${LEGACY_LAUNCHER}"
fi
echo "  Icon:       ${ICON_DIR}/almond-gui.svg"
if [ -f "${ICON_PNG_DIR}/almond-gui.png" ]; then
    echo "  Icon (PNG): ${ICON_PNG_DIR}/almond-gui.png"
fi
echo "  Desktop:    ${DESKTOP_FILE}"
echo ""
if ! printf '%s' ":${PATH}:" | grep -q ":${BIN_DIR}:"; then
    echo "Note: ${BIN_DIR} is not currently in your PATH. Add it in ~/.profile or ~/.bashrc."
fi
echo "Open your app launcher (Super key) and search for 'Almond', or run: almond-gui"
