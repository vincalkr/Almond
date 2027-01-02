# Almond Desktop GUI

A native desktop application (`./almond-gui` or `./almond gui`) wrapping the full CLI engine (`tools/cli/`) in a GTK 3 + WebKit2GTK 4.1 window, with a zero-build modular ES2022 web frontend and a localhost-only HTTP/SSE bridge.

It shares the same saved chats (`local/chats/`), orchestrator defaults (`local/orchestrator.json`), document index (`local/doc-index.sqlite`), and router/server backend as `./almond`.

## Running it

```sh
./almond-gui                        # native GTK3 / WebKit2GTK window (starts router if needed)
./almond gui                        # same launcher via ./almond
./almond-gui -m glm --agent         # start with a model and agent mode enabled
./almond-gui --planner glm --executor qwen4
./almond-gui -c                     # resume the last saved chat
./almond-gui --browser              # open in browser (--app mode if available)
./almond-gui --no-window            # run bridge only and print localhost URL + token
./almond-gui --install-desktop      # same as ./tools/gui/install.sh
./almond-gui --uninstall-desktop    # same as ./tools/gui/uninstall.sh
./almond-gui --devtools             # open with WebKit2 inspector enabled
```

## Installing and uninstalling

`install.sh` and `uninstall.sh` manage the **Tauri standalone app** (`almond-desktop` + bundled
`almond-bridge` sidecar), building it automatically via `tools/gui/tauri/build.sh` if no compiled
binary is present yet.

```sh
./tools/gui/install.sh                  # per-user install (no root):
                                        #   ~/.local/share/almond-desktop/ (almond-desktop + almond-bridge)
                                        #   ~/.local/bin/almond-gui
                                        #   ~/.local/share/icons/hicolor/scalable/apps/almond-gui.svg
                                        #   ~/.local/share/applications/almond-gui.desktop
./tools/gui/install.sh --build          # force rebuilding Tauri app before installing
./tools/gui/install.sh --shell          # install lightweight Tauri shell (uses ALMOND_HOME)
./tools/gui/install.sh --legacy         # install legacy Python/GTK symlink launcher
sudo ./tools/gui/install.sh --system    # system-wide (/opt/almond-desktop, /usr/local/bin, /usr/share)

./tools/gui/uninstall.sh                  # remove installed Tauri app, sidecar, launcher, icon, and .desktop
./tools/gui/uninstall.sh --purge-state    # also remove gui-window.json, gui-prefs.json, gui-server.json
./tools/gui/uninstall.sh --purge-runtime  # also remove downloaded runtimes (~/.local/share/almond/runtime/)
sudo ./tools/gui/uninstall.sh --system    # system-wide uninstall
```

For `--system`, build as your regular user first (`./tools/gui/tauri/build.sh --mode standalone --yes`), then run `sudo ./tools/gui/install.sh --system --no-build`. Uninstall never touches saved chats (`local/chats/` or `~/.local/share/almond/local/chats/`), models (`models/`), or server configs (`local/`).

Common development shortcuts are also available in the root `Makefile` (`make help`): `make gui-build`, `make gui-install`, `make gui-uninstall`, `make gui-uninstall-full`, `make check-js`, `make check-i18n`, `make test-tools`.

All CLI flags for models, thinking levels, sampling, agent, tools, MCP, `--agents-md`, `--long-task`, `--gui-use`, and orchestrator are supported.

## Architecture

- **Bridge (`tools/gui/bridge.py`)**: stdlib `ThreadingHTTPServer` bound strictly to `127.0.0.1` (ephemeral port by default). Reuses `almond_cli.Chat`, `Agent`, `Orchestrator`, `doc_index`, `scheduler`, `gui_portal`, and `gui_agent` directly through opt-in `UI_HOOK[0]` callbacks. When running the terminal CLI, `UI_HOOK[0]` is `None` and terminal behavior is unchanged. While `UI_HOOK[0]` is active, redundant tool-call `say()` lines are suppressed so tool calls appear inline in the chat transcript without duplicate bottom-right toast notifications. Also exposes `GET /api/clipboard/image` (Wayland `wl-paste` / X11 `xclip`, 20 MiB cap) as a fallback when WebKit2GTK omits images from `clipboardData`, and `TerminalManager` (`/api/term/*`) for the integrated POSIX PTY shell (`term_data` events bypass `EventBus._history` so terminal output does not evict chat/tool events).
- **Native window (`tools/gui/window.py` & `tools/gui/tauri/`)**: the legacy wrapper is executed with `/usr/bin/python3` (using system `gi`, `Gtk 3.0`, and `WebKit2 4.1`), opens external links in the default browser via `xdg-open`, and provides `--pick-dir` / `--pick-file` native GNOME dialogs (falls back to `--browser` if GTK3/WebKit2GTK is unavailable). Both wrappers share `~/.local/state/almond/gui-window.json` (`%LOCALAPPDATA%\almond\gui-window.json` on Windows) for persisted `width`, `height`, `maximized`, and `fullscreen` state. On Linux, Tauri reads `gtk_window().size()` and `window-state-event` directly (avoiding GTK3/Wayland CSD shadow growth on `configure_event`) and clamps near-fullscreen restore sizes so Mutter does not auto-maximize the window on launch.
- **Frontend (`tools/gui/web/`)**: zero `node_modules`, zero build step, ES2022 modules:
  - `vendor/`: vendored `xterm.js` (5.5.0), `addon-fit.js` (0.10.0), and `xterm.css` (`296 KB` total) for the integrated terminal panel.
  - `i18n.js`: multilingual UI strings (`it`, `en`, `fr`, `de`, `es`), auto-detected from `navigator.language`, persisted in `localStorage` (`almond_lang`), switchable live from the topbar language selector or Command Palette.
  - `api.js`: auth token handling + REST helpers + auto-reconnecting SSE client.
  - `store.js`: `EventTarget`-based reactive state store with private `#state` field, metric ring buffer, and formatters.
  - `markdown.js`: XSS-safe Markdown renderer, lightweight syntax highlighter, unified diff renderer, and inline artifact preview links (showing the file basename with the full path in the tooltip).
  - `components.js`: message bubbles, thinking accordions, collapsible tool cards, interactive approval/ask_user/plan/orchestrator gates, and SVG sparklines.
  - `inspector.js`: right inspector tabs (`Monitor`, `Agent`, `Orch`, `Diff`, `Git`, `Artifacts`, `Tasks`).
  - `managers.js`: **Models & Runtime** modal controller (Hugging Face GGUF inspector/downloader, local model library, ROCm hardware check, precompiled runtime catalog with SHA-256 verification, version badges, update detection, and rollback).
  - `app.js`: main `AlmondApp` controller, slash command autocomplete, Command Palette, attachments (with Wayland/X11 clipboard image paste fallback), Artifact Viewer (zoom, maximize, 8-edge resize), integrated bottom terminal panel, Whisper recording, TTS playback, and keyboard shortcuts.

## Security model

- The HTTP/SSE bridge binds only to `127.0.0.1`.
- Each launch generates a random session token (`secrets.token_urlsafe(32)`). All `/api/*` endpoints require `X-Almond-Token` (or `?token=` for `EventSource` SSE).
- The browser removes `?token=` from the URL bar immediately after load via `history.replaceState`.
- Static file serving blocks path traversal outside `tools/gui/web/`.
- Markdown rendering escapes all raw HTML before formatting and allows only `http://`, `https://`, `file://`, and `mailto:` links.

## Features

- **Left sidebar**: resizable by dragging its right edge (double-click to reset to default width, persisted across restarts in `~/.local/state/almond/gui-prefs.json` along with theme, language, and right inspector width/state), New Chat, session search, instant session switching (never auto-reloads the model; when you send or retry in a chat saved with a different model on a routed server, a modal lets you load that chat's model, keep the running model, or pick another model), rename/delete (to trash via `gio trash`), Markdown export, working directory picker (`/cd`), and live connection indicator.
- **Top bar**: model selector (with loaded status and live loading progress banner), thinking level selector, mode pills (`Agent`, `Plan`, `Orch`, `Auto`, `GUI`), context/cache pill, Command Palette, language selector, Dark/Light theme toggle, **Models & Runtime** button (also reachable via `Ctrl+K`), **Server Settings** gear button (also reachable by clicking the sidebar connection indicator or via `Ctrl+K`), **Terminal** toggle button (`>_`, `Ctrl+\``), and Inspector toggle.
- **Models & Runtime modal** (`tools/gui/downloads.py`, `models_mgr.py`, `runtime_mgr.py`, `web/managers.js`):
  - **Models**: inspect any Hugging Face GGUF repo (reusing `tools/fetch/hf_fetch.py`), select quantizations and extra files (`mmproj`/`MTP`), download with `aria2c` RPC when installed or resumable stdlib HTTP `Range:` fallback, disk-space check, pause/resume/cancel, optional `hf_token` stored in `gui-server.json` (`0600`, never returned to JS), manage local `models/` folders (router badge, safe delete), and run **Prepare for Almond** (`tools/quant/almond_target.py`) when available in the repo checkout.
  - **Runtime**: detect OS, arch, AMD GPUs (`/sys/class/drm`), and system ROCm shared libraries (`libamdhip64.so.7`, `librocblas.so.5`, `libhipblas.so.3`, `libhipblaslt.so.1`); fetch `runtime-manifest.json` from GitHub Releases (`vincalkr/Almond`); install atomically with mandatory SHA-256 verification and tar/zip path-traversal/symlink guards; activate or roll back via `<data_dir>/runtime/active.json` plus `ALMOND_ENGINE_BIN`, `ALMOND_QWEN4_ENGINE_BIN`, `ALMOND_VISION_BIN`, and `ALMOND_VISION_HY4_BIN` without modifying `local/*.json` or removing `build-hip-fused/`. Both **Installed** and **Available** runtime rows display version badges (`vX.Y.Z` or `local`), and an **Update** button appears when a newer compatible release is available in the catalog. Optional config templates (`local/*-local*.json`, `local/router.json`, `local/rank-1214.bin`, `meta.gguf`) are seeded non-destructively into `<data_dir>/local/`. Optional **Whisper** (`whisper-cli` + libs, `ALMOND_WHISPER_CLI`), **Piper** (relocatable `site-packages`, `ALMOND_PIPER_SITE`), and **MAI-UI** (`llama-server` + libs + `gui-agent.json`, `ALMOND_LLAMA_SERVER`) modules can be packaged and installed independently with `tools/gui/pack_runtime.py` (`--whisper`, `--piper`, `--gui-agent`, `--extras-only`, optional `--include-*-model*`) and `.github/workflows/runtime-release.yml`.
- **Server Settings modal**: choose the runtime **Server Mode** (`Bundled` runs the router and `serve/` adapters embedded inside `almond-bridge` with no `.venv` needed; `Local Repo` runs `tools/cli/launch.py` directly from your repo checkout for development; `Remote` connects over `http://` or `https://` with an optional **API Key** stored in `~/.local/state/almond/gui-server.json` with `0600` permissions). Also configures the **Data Folder**, optional **Models Folder**, **Auto-start local router** (clean `SIGTERM` shutdown on exit), live runtime check badges (`local/router.json`, `almond-engine`, `models/`, `launch.py`), and **Test Connection**. CLI flags (`--url`, `--api-key`) and environment variables (`ALMOND_URL`, `ALMOND_API_KEY`) override saved settings.
- **Cross-platform standalone wrapper (`tools/gui/tauri/`)**: Tauri v2 scaffold for Linux, macOS, and Windows that reuses `tools/gui/web/` directly and runs the Almond Python bridge as a local sidecar (`almond-bridge`). Includes a guided cross-platform builder (`tools/gui/tauri/build.py` / `build.sh`, `--check`, `--dry-run`, `--mode standalone|shell|dev`) and a GitHub Actions matrix workflow (`.github/workflows/gui-tauri.yml`) for automated Linux/macOS/Windows installers. See `tools/gui/tauri/README.md`.
- **Integrated bottom terminal panel** (`TerminalManager` + vendored `xterm.js`): collapsible and vertically resizable bottom panel (drag top edge, double-click to reset height, persisted in `localStorage` `almond_term_h`), toggled from the top bar `>_` icon, `Ctrl+\``, or the Command Palette. Runs a real POSIX PTY shell (`$SHELL -i` in the chat's `cwd`) with full ANSI/truecolor/TUI support, live Dark/Light theme sync, `cd cwd`, **Clear**, **Restart**, and **Close** (keeps the shell alive while hidden). Copy/paste uses `Ctrl+Shift+C` / `Ctrl+Shift+V` (`Ctrl+C` remains SIGINT).
- **Chat workspace**: streaming Markdown with collapsible thinking (live **Show Thinking** toggle plus persisted **Thinking Lines** height limit, `0 = all`, in the Agent tab), compact tool cards (with dedicated formatted **Checklist** cards for `todo_write`, and no duplicate bottom-right tool-call toasts), inline clickable artifact preview links (showing the file basename with the full path in the tooltip and a `Preview` button for backticked paths, `file://`/relative links, and plain prose paths), interactive inline cards for approvals (with plain unified diff previews), `ask_user`, `/plan`, and Orchestrator gates (`approve`, `hand_back`, `review`), collapsible **Todo** dock above the composer (persists at completion with a hide button, paired with a live counter badge on the **Tasks** tab), pinned strip for background `jobs`, `schedule`, and queued messages, drag-and-drop / paste images & documents (with OS clipboard image fallback on Wayland/X11), Whisper audio input/transcription, and TTS playback.
- **Right inspector (7 tabs)**:
  - **Monitor**: live `/metrics` polled only while open (1.2 s), GPU/VRAM/temp/power/PCIe cards, sparklines, host CPU/RAM/disk, expert placement map (when reported), `/tokens` breakdown, Clear KV Cache, and Free GPU (`/free`). Shows a clean waiting / "no model loaded" message instead of raw `503` JSON when no model is loaded.
  - **Agent**: toggles (Agent, Auto-Approve, Plan, Long-Task, Web, Thinking, Verbose, Voice, Computer Use), optional tools checkboxes, Goal loop editor, outside allowed directories (`/allow`, `/tmp`), and MCP config loader.
  - **Orch**: Planner/Executor models and thinking levels, manual/auto mode, review policy (`ask`/`always`/`never`), max rounds (1–10), Save Defaults (`local/orchestrator.json`), and per-role token usage.
  - **Diff**: last-turn unified diff viewer + Revert Last Turn confirmation modal, full history & compaction browser, search, turn recall (`Recall` / `+Tools`), and Compact Now.
  - **Git**: live worktree status (branch, ahead/behind, staged/modified/untracked files with `+add / -del` counts), expandable per-file unified diffs, quick preview trigger, and recent commits.
  - **Artifacts**: lists only files created or edited in the current chat, including files generated by `run_command` (HTML, SVG, images, Markdown, PDF, code/text; survives `/compact` via full history, plus a manual **Open File** picker) with search, filter chips, image thumbnails, inline `Preview` buttons on chat tool cards and artifact path mentions, and a wide **Artifact Viewer** modal (sandboxed HTML iframe with Desktop/Tablet/Mobile viewports and Preview/Source switch, checkerboard image viewer, Markdown renderer, PDF embed, live **50%–200% zoom** via `− % +` / `Ctrl +` / `Ctrl -` / `Ctrl 0` without reloading HTML iframes and persisted in `almond_art_zoom`, **maximize/restore** button and header double-click persisted in `almond_art_max`, **8-edge/corner resizing** persisted in `almond_art_size`, Refresh, Open External, and **Delete** (moves to Trash via `gio trash` when available, with confirmation, in both the list and viewer modal), plus **From chat** / **Attach as reference** (`GET /api/artifacts/all`, `#ref-artifact-modal`) to include artifacts from other saved sessions as composer references (images inline, text/code/docs up to `200 KB` inline, larger files by path reference)).
  - **Tasks**: Todo list, background jobs with live log viewer & Stop, scheduled prompts, document index (`/index` with native folder picker), sampling overrides (`/set`), and system prompt editor.

## Keyboard shortcuts

| Shortcut | Action |
| --- | --- |
| `Ctrl+K` | Open Command Palette |
| `Ctrl+N` | New chat |
| `Ctrl+B` | Toggle left sidebar |
| `Ctrl+I` | Toggle right inspector |
| `Ctrl+\`` | Toggle bottom terminal panel |
| `Ctrl+Shift+C` / `Ctrl+Shift+V` | Copy / paste inside the terminal panel |
| `Ctrl +` / `Ctrl -` / `Ctrl 0` | Zoom in / out / reset inside the Artifact Viewer modal |
| `Enter` / `Shift+Enter` | Send (or queue while busy) / newline |
| `Ctrl+Enter` | Interrupt and send immediately while busy |
| `Escape` | Close modal, hide slash menu, or stop generation |

## Tests

```sh
.venv/bin/python -m unittest tests.tools.test_gui_bridge tests.tools.test_managers
make check-js && make check-i18n
```
