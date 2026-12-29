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

## Building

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
