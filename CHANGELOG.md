# Changelog

All notable changes to Almond are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
managed with Git Flow (`main`, `develop`, `feature/*`, `release/*`, `hotfix/*`, and `v*` tags).

## [Unreleased]

## [0.1.0] - 2026-12-28

### Added
- **Multi-model C++/HIP engine (`build-hip-fused/almond-engine`)**: supports DeepSeek-V4.1-Flash-1214, GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.8-27B, Hy4.1-flash, Muse Glimmer 1.5, Mistral 5 Nano, and Mistral 5 Flash on AMD RX 7900 XTX GPUs with VRAM / pinned RAM / NVMe expert tiers.
- **OpenAI- and Anthropic-compatible server & router (`serve/`, `tools/router/`)**: single-endpoint routing with on-demand model switching, Prometheus and JSON `/metrics`, `/health`, MCP support, audio transcription/TTS, and document embeddings.
- **Terminal CLI (`./almond`, `tools/cli/`)**: interactive chat with Agent mode, read-only Plan mode, sequential Planner/Executor Orchestrator, Computer Use (`--gui-use`), Whisper voice input, Piper TTS, document indexing, background jobs, scheduled prompts, and Telegram bot support.
- **Native Desktop GUI (`./almond-gui`, `tools/gui/`)**: GTK 3 + WebKit2GTK 4.1 window over a localhost-only HTTP/SSE bridge with a zero-build ES2022 frontend, Dark/Light themes, 5-language i18n (`it`, `en`, `fr`, `de`, `es`), resizable conversations sidebar, lazy model loading, full slash command parity, install/uninstall scripts, and GNOME launcher icon.
- **Companion tools**: `./almond-bench`, `./almond-quant`, `./almond-fetch`, `./almond-tune`, GPU stress test, and disk read speed checker.
- **Unified versioning & Git Flow workflow**: single `VERSION` source of truth (`0.1.0`), `tools/version.py`, `tools/release.py` (`./almond release`), `--version`/`-V` on CLI and GUI, version badge in the GUI sidebar, and `"version"` field on server/router `/health` and `/metrics` endpoints.
