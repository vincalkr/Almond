# Changelog

All notable changes to Almond are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
managed with Git Flow (`main`, `develop`, `feature/*`, `release/*`, `hotfix/*`, and `v*` tags).

## [Unreleased]

## [0.3.0] - 2027-01-02

### Added
- **Read-only pre-compaction chat history in Desktop GUI (`tools/gui/`)**:
  - New cached `GET /api/chat/archived` endpoint (`?images=1` on demand) plus lightweight `compacted_count` / `compacted_sig` fields in `state_snapshot()` so live `/api/messages`, indices, and model context stay completely untouched.
  - Displays messages from `local/chats/compacted/` inline above the summary divider with read-only actions (Copy / Copy code only), Show/Hide toggle, scroll anchoring, base64 image omission by default (`Load images (N)` on demand), tool output truncation at `8,000` chars, and 5-locale translations.
- **GUI-only password lock for saved chats (`tools/gui/`, `tools/cli/almond_cli.py`)**:
  - Per-chat `scrypt` + random 16-byte salt lock stored as `password_lock` in the session JSON (zero new dependencies; `salt` and `hash` never exposed by APIs).
  - Enforced across `load`, `switch-ctx`, `delete`, and `rename` (`423 password_required` / `403 invalid_password`), excluded from cross-session artifact listings, auto-relocked when switching away, and preserved across `Chat.save()` / `Chat.load()`.
  - Sidebar padlock indicator and lock management / unlock modals translated in 5 locales.
- **Persistent per-chat composer drafts (`tools/gui/web/app.js`)**:
  - Automatically saves unsent prompt text per chat in `localStorage` (`almond_drafts_v1`), surviving chat switches and app restarts, clearing on send, moving on rename, and removing on delete.

### Fixed
- **Markdown table word wrapping (`tools/gui/web/styles.css`)**: switched narrow table cells and `.art-md-view.is-fit` to `word-break: normal; overflow-wrap: break-word;` (keeping `overflow-wrap: anywhere` on inline `code` only) so short labels no longer split mid-word.

## [0.2.0] - 2027-01-02

### Added
- **Mistral 5 Flash performance optimizations (`src/mistral/`, `local/mistral-flash-local.json`)**:
  - `ALMOND_MISTRAL_CPU_OPT=1` (`IB_TILE=7`): fused `up -> clamped_relu2 -> packed BF16`, counting sort + LPT scheduling.
  - `ALMOND_MISTRAL_BF16_XFER=1`: halves prefill D2H/H2D PCIe transfers (`T >= 128`, 0 extra VRAM).
  - `ALMOND_MISTRAL_PCIE_STREAM=1` (`PCIE_FRAC=0.80`, `PCIE_DEV1_FRAC=0.45`): dynamic double-buffered PCIe streaming of heavy CPU `IQ2_XXS` experts with direct AoS-to-BF16 GPU dequant (`0` extra VRAM).
  - `ALMOND_MISTRAL_VISION_GPU=1`: full 30-layer Pixtral ViT on GPU Card 0 (`12,327.4 ms -> 4,865.4 ms`, `2.53×` faster, `0` extra VRAM, CPU fallback).
  - Opt-in `ALMOND_MISTRAL_LAZY_MTP=1` and `ALMOND_MISTRAL_ADAPT_DECODE=N`.
  - Measured on `2× RX 7900 XTX`: `16K` prefill **`388.0 -> 554.8 tok/s` (`+43.0%`)**, `cpu_w` `14,552.0 -> 799.1 ms`, `16K` decode `24.65 -> 28.10 tok/s`, `PPL` `6.5477 -> 6.5507` (`4,088` tok).
- **Mistral 5 Nano optimizations (`src/mistral/`, `local/mistral-nano-local.json`)**: zero-loss `COL_DOWN`, `STRIDED_WMMA`, `Q8_FAST`, `FUSE`, and `VEC_PREFILL` (`4K` warm `1,411.0 tok/s`, decode `54.30 tok/s`).
- **`@file` workspace mentions (GUI & CLI)**:
  - Desktop GUI: `@query` autocomplete popover anywhere in the composer, keyboard navigation (`↑`/`↓`/`Tab`/`Enter`/`Esc`), text/image attachment chips via `/api/files/list` and `/api/files/read` with workspace bounds & binary checks.
  - CLI (`tools/cli/almond_cli.py`): `Tab` completion for `@query` and safe pre-send expansion (dedup, skips code fences and non-workspace paths).
- **Desktop GUI enhancements (`tools/gui/`)**:
  - 8 modern themes with visual swatch picker, text size selector, developer info card, and tabbed Appearance / Server Settings.
  - Multi-chat background sessions, live context bar & prefill progress/speed in Monitor, edit earlier message, prompt/tool durations, localized streaming tool labels, autolinked URLs, and clean session titles (stripping leading `YYYYMMDD-HHMM-` prefix in display only).
  - Visible live compaction streaming (`Compattazione` badge, status notes, summary draft), persistent step/goal limit notice cards with **Continue** and **Enable Long (1000 steps) & continue** actions, and persistent **Fit** content toggle (default ON) in the artifact preview modal.
  - `/tmp` access enabled by default in GUI and CLI.

### Fixed
- **Compaction in Desktop GUI (`tools/cli/almond_cli.py`, `serve/adapters/mistral.py`)**: fixed `BrokenPipeError` crash when streaming summary to closed non-TTY stdout, closed `api.live` on stream errors, omitted tool schemas after history shrink, prevented duplicate cascading compaction on hard-limit failure, and fixed Mistral `REASONING_CLOSE`/`REASONING_WRAP_UP` to use `[/THINK]`.
- **Compaction overflow recovery**: accounted for pending `view_image` tokens and added progressive shrink + exact-token recalibration on HTTP `400` context overflows.
- **Hy4.1-flash adapter (`serve/adapters/hy4.py`, `tools/gui/app.py`)**: resolved `HYTK` suffix from `ALMOND_MODELS_DIR` / config directory, rewrote both `:opensource` and `:6124c78e` tag suffixes, and set `sys.argv` before importing adapter modules.
- **GUI loading & layout fixes**: fixed infinite `no model loaded` send loop, synced router/model list when opening chats during startup, showed `loading` instead of `thinking` while switching models on send, wrapped Markdown tables inside `.md-table-wrap`, prevented modal body vertical shrink, and serialized Mistral disk KV restore/run/save.

## [0.1.0] - 2026-12-28

### Added
- **Multi-model C++/HIP engine (`build-hip-fused/almond-engine`)**: supports DeepSeek-V4.1-Flash-1214, GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.8-27B, Hy4.1-flash, Muse Glimmer 1.5, Mistral 5 Nano, and Mistral 5 Flash on AMD RX 7900 XTX GPUs with VRAM / pinned RAM / NVMe expert tiers.
- **OpenAI- and Anthropic-compatible server & router (`serve/`, `tools/router/`)**: single-endpoint routing with on-demand model switching, Prometheus and JSON `/metrics`, `/health`, MCP support, audio transcription/TTS, and document embeddings.
- **Terminal CLI (`./almond`, `tools/cli/`)**: interactive chat with Agent mode, read-only Plan mode, sequential Planner/Executor Orchestrator, Computer Use (`--gui-use`), Whisper voice input, Piper TTS, document indexing, background jobs, scheduled prompts, and Telegram bot support.
- **Native Desktop GUI (`./almond-gui`, `tools/gui/`)**: GTK 3 + WebKit2GTK 4.1 window over a localhost-only HTTP/SSE bridge with a zero-build ES2022 frontend, Dark/Light themes, 5-language i18n (`it`, `en`, `fr`, `de`, `es`), resizable conversations sidebar, lazy model loading, full slash command parity, install/uninstall scripts, and GNOME launcher icon.
- **Companion tools**: `./almond-bench`, `./almond-quant`, `./almond-fetch`, `./almond-tune`, GPU stress test, and disk read speed checker.
- **Unified versioning & Git Flow workflow**: single `VERSION` source of truth (`0.1.0`), `tools/version.py`, `tools/release.py` (`./almond release`), `--version`/`-V` on CLI and GUI, version badge in the GUI sidebar, and `"version"` field on server/router `/health` and `/metrics` endpoints.
