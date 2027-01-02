# Almond Desktop (Tauri v2 cross-platform wrapper)

Cross-platform standalone desktop shell for **Linux**, **macOS**, and **Windows** that reuses
`tools/gui/web/` directly (`frontendDist: "../../web"` — zero duplicated UI code) and launches the
Almond Python bridge (`tools/gui/app.py --no-window --no-start`) as a local child process.

Inside the app, open **Settings** (gear icon in the top bar, clickable connection row in the
sidebar footer, or `Ctrl+K → Server Settings`) to configure:

- **Server URL / Host** (e.g. `http://127.0.0.1` or `https://gpu-box.lan`)
- **Port** (e.g. `8150`)
- **API Key** (optional for localhost, required for LAN/remote servers — stored in
  `~/.local/state/almond/gui-server.json` with `0600` permissions)
- **Test Connection** (`/health` check with latency and version)
- **Data Folder (chats & notes)**: optional persistent base folder where `local/chats/`,
  `local/jobs/`, `local/orchestrator.json`, and `local/doc-index.sqlite` are stored. Defaults to the
  repository root in source checkouts, or the OS data directory in standalone frozen builds:
  - Linux: `~/.local/share/almond`
  - macOS: `~/Library/Application Support/Almond`
  - Windows: `%APPDATA%\Almond`
  Model KV/conversation slots (`local/*-slots/`) always stay on the GPU server machine.

## Architecture

```
Tauri Window (Linux WebKit2GTK / macOS WKWebView / Windows WebView2)
  └── loads local bridge http://127.0.0.1:<ephemeral>/?token=<random>
        └── almond-bridge (PyInstaller bundle of tools/gui/app.py + bridge.py + tools/cli/)
              └── talks to configured Almond server (http(s)://<host>:<port>)
```

## Build prerequisites

- Rust toolchain (`cargo`, `rustc`) — already present on this machine
- Node.js + npm (for `@tauri-apps/cli`)
- On Linux: `libgtk-3-dev`, `libwebkit2gtk-4.1-dev`, `libsoup-3.0-dev`
- Optional for standalone sidecar (no Python required on client PCs): `pyinstaller`

## Guided automatic build (recommended)

Use the cross-platform Python wizard (`build.py`), which works identically on **Linux**, **macOS**,
and **Windows**:

```sh
python3 tools/gui/tauri/build.py           # interactive wizard (detects OS, checks tools, builds)
./tools/gui/tauri/build.sh                 # shortcut on Linux / macOS
```

Non-interactive flags:

```sh
python3 tools/gui/tauri/build.py --check                         # check prerequisites only
python3 tools/gui/tauri/build.py --mode standalone --yes         # PyInstaller sidecar + native installer
python3 tools/gui/tauri/build.py --mode shell --yes              # lightweight Tauri shell only
python3 tools/gui/tauri/build.py --mode dev --yes                # live dev window
python3 tools/gui/tauri/build.py --dry-run --mode standalone -y  # preview exact commands
```

The wizard automatically:
1. Detects OS, CPU architecture, and Rust target triple.
2. Checks prerequisites (`rustc`/`cargo`, `node`/`npm`, GTK3/WebKit2GTK on Linux, Xcode CLT on
   macOS, MSVC/WebView2 note on Windows, `PyInstaller`).
3. Offers to install `PyInstaller` and `@tauri-apps/cli`, never running `sudo` automatically.
4. Packages the standalone `almond-bridge` sidecar into `src-tauri/binaries/almond-bridge-<triple>[.exe]`.
5. Generates native `.png` / `.icns` / `.ico` icons from `tools/gui/assets/almond.svg`.
6. Syncs the version from the repo `VERSION` file and builds native installers (`.AppImage`/`.deb`/`.rpm`,
   `.dmg`, `.msi`/`.exe`).

## Automated CI builds (Linux + macOS + Windows)

Trigger `.github/workflows/gui-tauri.yml` manually (**Actions → Build Desktop GUI (Tauri) → Run
workflow**) or push a `v*` tag to build installers for all three platforms automatically on GitHub
runners without needing a Mac or Windows machine.

## Manual building

1. **Bundle the Python bridge sidecar** (optional when `ALMOND_HOME` is set):

   ```sh
   .venv/bin/pip install pyinstaller
   .venv/bin/pyinstaller --onefile --name almond-bridge \
     --paths tools/cli --paths tools/common --paths tools/gui \
     --add-data "tools/gui/web:web" \
     --add-data "tools/gui/assets:assets" \
     tools/gui/app.py
   ```

   Place the resulting `almond-bridge` (or `almond-bridge.exe` on Windows) next to the built Tauri
   executable (or inside `binaries/`). You can also set `ALMOND_BRIDGE_BIN=/path/to/almond-bridge`
   or `ALMOND_HOME=/path/to/almond`.

2. **Build the Tauri app**:

   ```sh
   cd tools/gui/tauri
   npm install
   npm run build     # produces AppImage/deb (Linux), .dmg (macOS), .msi/.exe (Windows)
   ```

   For local development against an existing Almond checkout:

   ```sh
   ALMOND_HOME=/path/to/almond npm run dev
   ```
   Run `npx tauri icon ../assets/almond.svg` once on your target OS to generate native `.icns`
   (macOS) and `.ico` (Windows) files alongside the existing PNG icons in `src-tauri/icons/`.
