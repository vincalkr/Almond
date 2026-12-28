# Almond Documentation Index

Overview of the repository layout and every guide, note, and plan in `docs/`.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `./almond` | Main CLI and agent (`serve`, `stop`, `models`, `telegram`, `monitor`, `chats`, `sessions`, plus interactive chat). |
| `./almond-bench`, `./almond-fetch`, `./almond-quant`, `./almond-tune`, `./gguf-inspect` | Companion tools (benchmarks, Hugging Face downloads, quantization recipes, A/B tuning, GGUF inspection). |
| `src/` | C++/HIP engine sources (`core/`, `ds41/`, `exl3/`, `glimmer/`, `glm/`, `grammar/`, `hy4/`, `kernels/`, `mistral/`, `platform/`, `prefill/`, `qwen/`, `qwen35/`). |
| `include/` | Shared C++/HIP headers (`include/almond/`). |
| `serve/` | Shared OpenAI- and Anthropic-compatible HTTP server (`server.py`, `tokens.py`, `start_log.py`, `frontend.py`, MCP, grammar, audio, embeddings, telemetry) and per-model server adapters (`serve/adapters/{ds41,glm,qwen,hy4,glimmer,mistral}.py`). |
| `tools/` | Launchers (`cli/`, `router/`, `telegram/`), companion apps (`bench/`, `fetch/`, `quant/`, `tune/`, `disk/`, `gpu/`), shared helpers (`common/`: `gguf_reader.py`, `vocab_gguf.py`, `_paths.py`, `almond_tokenizer.py`, `almond_notify.py`, `gguf_tui.py`, `gguf_ui.py`), shared ggml patches/cmake (`ggml/`), shared vision encoder (`vision/`), and model-specific pack/eval scripts (`models/{ds41,glm,qwen,hy4}/`). |
| `tests/` | Unit tests separated from runtime code (`tests/serve/`, `tests/cli/`, `tests/tools/`). |
| `local/` | Model configs (`*-local*.json`), `router.json`, setup/fetch scripts, evaluation sets, and runtime state (`archive/` holds old unreferenced logs and sweeps). |
| `models/` | Downloaded model weights, packs, MTP blocks, and vision encoders (gitignored). |
| `third_party/` | Vendored dependencies (`llama.cpp`, `crispasr`, `piper-venv`). |
| `docs/` | All documentation indexed below. |

## Guides & Tools

- [CHAT.md](CHAT.md) — Server, router, terminal chat, agent, MCP, images, speech, embeddings, and conversation caches.
- [GUI.md](GUI.md) — Native desktop GUI (`./almond-gui`, `./almond gui`) with full CLI parity.
- [ORCHESTRATOR.md](ORCHESTRATOR.md) — Sequential planner/executor CLI orchestration (`--planner`, `--executor`, `/orch`).
- [ASSISTANT.md](ASSISTANT.md) — Assistant features (audio transcription, TTS/Voxtral, document search, memory, scheduling).
- [GUI_AGENT.md](GUI_AGENT.md) — Desktop portal GUI use and visual grounding sub-agent.
- [MONITOR.md](MONITOR.md) — Live TUI/plain monitor, expert placement maps, and H2D counters.
- [BENCH.md](BENCH.md) — Quality benchmarks (`./almond-bench`) and KL divergence tools.
- [FETCH.md](FETCH.md) — Hugging Face GGUF downloader (`./almond-fetch`).
- [QUANT.md](QUANT.md) — Per-layer quantization recipes and imatrix workflow (`./almond-quant`).
- [TUNE.md](TUNE.md) — Audit, sweep, and ABBA A/B tuning (`./almond-tune`).
- [DISK.md](DISK.md) — Cold NVMe read speed checks and in-place rewrites.
- [GPU_STRESS.md](GPU_STRESS.md) — GPU VRAM/compute stability testing (`build-gpu/gpu_stress`).

## Models & Engine Notes

- [MODELS.md](MODELS.md) — Supported models, configurations, quantizations, and benchmark numbers.
- **DeepSeek-V4.1-Flash (`src/ds41`)**: [ds4/V41_EXACT_FAST.md](ds4/V41_EXACT_FAST.md), [ds4/AMD_HIP_NOTES.md](ds4/AMD_HIP_NOTES.md), [ds4/ATTN_FUSION_PLAN.md](ds4/ATTN_FUSION_PLAN.md).
- **Hy4-flash (`src/hy4`)**: [hy4/EXL3.md](hy4/EXL3.md), [hy4/EXL3_NATIVE_PLAN.md](hy4/EXL3_NATIVE_PLAN.md), [hy4/GGUF_NOTES.md](hy4/GGUF_NOTES.md), [hy4/SPEED_WORK.md](hy4/SPEED_WORK.md).
- **Muse Glimmer 1.5 (`src/glimmer`)**: [glimmer/NOTES.md](glimmer/NOTES.md).
- **Mistral 5 Nano & Flash (`src/mistral`)**: [mistral/NOTES.md](mistral/NOTES.md).
- **Qwen4-35B-A3B (`src/qwen`)**: [qwen4/PLAN.md](qwen4/PLAN.md).

## Architecture, Performance & Reviews

- [ENGINE_PLAN.md](ENGINE_PLAN.md) — How the model engines were unified into `build-hip-fused/almond-engine`.
- [ENGINE_REVIEW.md](ENGINE_REVIEW.md) — October engine code review (findings cited in source comments).
- [ENGINES_WATCH.md](ENGINES_WATCH.md) — Notes on external engines and ideas tracked.
- [QUANT_ENGINES_PLAN.md](QUANT_ENGINES_PLAN.md) — Plan for quantized engine paths.
- [HIPBLASLT_TUNING.md](HIPBLASLT_TUNING.md) — hipBLASLt tuning notes.
- [OPTIMIZATION_PLAYBOOK.md](OPTIMIZATION_PLAYBOOK.md) — Repeatable optimization methodology and measured wins.
- [SPEED_LEVERS.md](SPEED_LEVERS.md) — Summary of speed levers tested across models.
