# AGENTS.md

Almond is a multi-model engine for AMD RX 7900 XTX cards (ROCm/HIP), for MoE and dense models: the MoE models
DeepSeek-V4.1-Flash-1214 (Unsloth's UD-IQ2_XXS), GLM-5.3-Flash (GSQ-RCO 3.5bit) and Qwen3.8-Flash-Next
(Unsloth UD-Q4_K_XL), their experts across card 0, a second 24 GB card, pinned RAM and NVMe, and the dense Qwen3.8-27B
(GSQ-RCO IQ3_S) on one card. One C++/HIP executable, `build-hip-fused/almond-engine` (DeepSeek's path in `src/ds41`,
GLM's in `src/glm` when its arguments name `--glm-pack`, Qwen's in `src/qwen` when they name `--qwen`, the dense
Qwen3.8-27B's in `src/qwen35` when they name `--qwen35`, the shared libraries in `src/` and `include/`); an OpenAI- and Anthropic-compatible server (`serve/`,
started per model by `serve/adapters/` (`ds41.py`, `glm.py`, `qwen.py`, `hy4.py`, `glimmer.py`, `mistral.py`) through `./almond serve`); the router (`tools/router/almond_router.py`, `./almond
serve --router`);
the terminal chat and agent (`./almond`, `tools/cli/almond_cli.py`); configurations, tools and measurements in
`local/`, `tools/` and `docs/`.

## Running it

- `./almond` alone prints the help; `./almond -m glm` (or any other option) starts the router on `127.0.0.1:8150` if
  nothing answers and chats with that model (default `qwen4-35b-a3b`);
  `./almond serve` the router by default (all models in `local/router.json` on demand; `--router` stays accepted;
  `--lan` for LAN with `local/api-key.txt`; `-m` / `--model` for one model's server, e.g. `-m ds41`, `-m glm`, `-m qwen`).
  `./almond doctor` checks GPUs, binaries, ports, disk, and each model's auto power-tune profile (`full` / `cpu` / `off`,
  letting the SSD sleep when not streaming from disk during decode; `sudo local/install-power-tune.sh` installs `cpu`).
  `./almond switch MODEL`, `./almond service ...` (`systemd --user`), `./almond-bench summary`.
  Never expose a server beyond `127.0.0.1` without `--api-key`. `./stop.sh` stops this folder's server.
  `./almond telegram` the same chat on a Telegram bot (`tools/telegram/almond_telegram.py`, long polling, token and
  allowed user ids in `local/telegram.json`, which git ignores).
- DeepSeek: `local/ds41-local.json` on cards 0 and 1 (`--gpu 0` / `--gpu 1`: `local/ds41-local-1gpu.json`); with the
  image encoder in `models/vision-1214` (`local/fetch.sh deepseek-vision`), the `-vision` configurations (the pack
  carries the image routing bias). Since 2026-12-18 Unsloth's 1214 UD-IQ2_XXS (`models/unsloth-1214-ud-iq2xxs`, six
  shards, 300.5 GB, `local/fetch-unsloth-1214.sh`): llama.cpp's upstream layout read through the geometry overlay
  `local/unsloth-1214-ud-iq2xxs-meta/meta.gguf` (`DS41_META`, `tools/v41/ds41_pack_meta.py`), its IQ1_S / Q3_K experts
  on MMQ in the prompt (`ALMOND_MMQ_IQ1S=1`, `ALMOND_MMQ_Q3K=1`), the Engram rows its own Q5_K table in shard 6; expert
  rank `local/rank-1214.bin`; Lucebox KL 0.158 against AtomicChat's IQ2_XXS's 0.289 (docs/ds4/V41_EXACT_FAST.md, "The
  1214 packs compared"). The 1017 and AtomicChat packs' numbers stay in that file.
- GLM: `local/glm-local.json` (`local/glm-local-vision.json` with its encoder in `models/glm53-vision`).
- Muse Glimmer 1.5 (30B dense): `local/glimmer-local.json` (`./almond -m glimmer`, `./almond serve --model glimmer`):
  Unsloth's UD-Q4_K_XL on card 0, 256K, `q8_0` KV (`1.89 GiB`), `--ubatch 2048` (`16K` pp `954.0 -> 1,024.8 tok/s`,
  `1,018.7 tok/s` with `--mmproj`), native DFlash2 drafter (`--dflash`, `--dflash-n 15`)
  and native 50-layer GPU ViT (`--mmproj`, `MMI1`) inside `build-hip-fused/almond-engine` (`src/glimmer`, `--glimmer`);
  `local/glimmer-q8-local.json` (`./almond -m glimmer-q8`) the Q8_0 on two cards (layer split, optional `--tp`).
  Through the server at 18K-64K: Q4 983-824 tok/s prefill, 60.3-50.1 decode (134.5 on vision); Q8 963-799 prefill,
  47.7-50.3 decode; PPL on 1,024 tokens 9.2544 (Q4), 8.9098 layer / 8.9010 `--tp` (Q8_0). Files in
  `models/muse-glimmer-1.5`; docs/glimmer/NOTES.md.
- The quantization of a model is chosen in `local/fetch.sh` (separate items, each with its configuration and router
  entry); the router leaves out an entry whose files are not downloaded.
- Qwen3.8-27B (dense): `local/qwen27-local.json` (`./almond serve --model qwen27`, `src/qwen35`, `--qwen35`: one
  card, 192K, q8_0 KV, MTP 3; `-vision` with its encoder); `local/qwen27-q8-local.json` the Q8_0 on two cards, 256K (with `--tp`, tensor parallel, docs/MODELS.md) (`./almond -m qwen27-q8`). Files in `models/qwen38-27b` (docs/MODELS.md, "Qwen3.8-27B").
- Hy4.1-flash: `local/hy41-local.json` (128K, `HY4_EXL3_GLOBAL_PROF=1 HY4_EXL3_PEER=1`; `local/hy41-256k-local.json`
  256K, `./almond -m hy4-256k`, `--ubatch 512 --reserve-mib 3600,1600`; `-vision` with its encoder and
  `build-vision-hy4`) (`./almond serve --model hy4`, `src/hy4`, `--hy4`: cards 0 and 1, Engram from SSD,
  `--engram-place ssd`): `Xylolabs/Hy4.1-flash-EXL3-3.0bpw` (`models/hy41-exl3-3.0`, 9 shards + combined `K=4`
  `ngram_embedding.safetensors`, `local/fetch.sh hy4`), official BF16 DFly2.1 drafter (`models/hy41-dfly2`,
  `logit_correction`, `sample_from_anchor=true`, `--mtp-n 2`), metadata/vocab GGUF `hy41-vocab.gguf` (no separate MTP
  block needed), and CPU vision encoder `mmproj-Hy4.1-flash-BF16.gguf`. Reusable EXL3 cache policy in
  `include/almond/exl3/core/exl3_cache_policy.hpp`; docs/hy4/EXL3.md, docs/hy4/EXL3_NATIVE_PLAN.md.
- Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`): `local/mistral-nano-local.json` (`./almond -m mistral`,
  `./almond serve --model mistral`): Unsloth's `UD-Q4_K_XL` (native MXFP4 routed experts + 16-byte aligned SoA `Q8_0`
  dense / `output.weight` / `token_embd.weight`, 49.72 GiB) in `models/mistral-5-nano-q4/UD-Q4_K_XL/` +
  `models/mistral-5-nano/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` + `mmproj-BF16.gguf` (native Pixtral ViT `MMI1`
  vision on CPU, zero VRAM cost) inside `build-hip-fused/almond-engine` (`src/mistral`, `--mistral`), 256K `q8_0` KV
  fully resident in VRAM (`1.49 GiB` total), balanced `--layer-split 22,18 --reserve-gb 0.25 --ubatch 4096` with
  `ALMOND_MISTRAL_MTP_TAIL=1`, batched GPU `MXFP4` BF16 WMMA (`mxfp4` `2,954 -> 1,330 ms`) + Zen 5 AVX-512 BF16 CPU
  MoE (`cpu_w` `3,631 -> 276 ms`), host-RAM GDP checkpoints (up to 32 snapshots
  for lossless agent-turn prefix reuse), fast exact GPU top-64 sampling, MTP + n-gram lookup speculative decoding with
  lossless GDP state rollback. PPL 9.6294 over 511 tokens (7.0269 ref / 7.0279 BF16 over 4,088 tokens); on 4K/16K
  bench: `1,299.5` pp / `50.55` tg (4K), `1,190.5` pp / `74.79` tg (16K), `568.4 pp / 46.5-57.2 tg` live at 9K.
  docs/mistral/NOTES.md.
- Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`): `local/mistral-flash-local.json` (`./almond -m mistral-5-flash`):
  `antirez/mistral-5-flash-gguf` `IQ2_XXS` (`116.16 GiB`, 52 trunk layers + embedded `blk.52` `MXFP4` MTP + `3.16 GiB`
  CPU Pixtral ViT `mmproj`, `BF16` norms widened to `F32` at load) in `models/mistral-5-flash-iq2/` inside
  `build-hip-fused/almond-engine` (`src/mistral`, `--mistral`), 256K `q8_0` KV in VRAM (`1.86 GiB`),
  `--layer-split 27,25 --reserve-gb 0.25 --ubatch 8192 --spec-steps 1`, `ALMOND_MISTRAL_MTP_CPU=1` +
  `ALMOND_MISTRAL_MTP_WEIGHT=0.5` + `ALMOND_MISTRAL_MTP_TAIL=1` + `ALMOND_MISTRAL_GLOBAL_PROF=1` + `ALMOND_MISTRAL_ADAPT=1`
  (`5,777` VRAM + `13,167` CPU experts), `MADV_DONTNEED` on VRAM experts + 8-thread synchronous buffered `pread`
  warm-up (`72.10 GiB` in `3.8 s`), Zen 5 AVX-512 BF16 `4x(1..6)` CPU MoE + parallel `partial_out_` reduction +
  batched GPU `IQ2_XXS` BF16 WMMA (`B<=10`, `T>=512`). PPL `6.5854` ref / `6.5810` `CPU_BF16` / `6.5802` `GPU_WMMA`
  over 4,088 tokens. On bench: `543.5 pp` (4K warm), `492.1 pp / 39.31 tg` (16K), `506.1 pp / 43.66 tg` (32K,
  `78.0%` VRAM hits); live server text + vision verified. docs/mistral/NOTES.md.
- Qwen4-35B-A3B: `local/qwen4-q8-local.json` (one card, 256K); `local/qwen4-q8-1m-local.json` (`./almond -m qwen4-1m`) two cards
  (card 1 as peer device), 1M, the GGUF's own context length (no YaRN), int8 KV with 32K resident, `--peer-prefill-rows 0` (the peer's
  prompt path made prefill 2.8x slower): 3,893 tok/s prefill at 17.6K, 3,154 at 211K (docs/MODELS.md).
- Qwen: `local/qwen-local.json`, Unsloth's UD-Q4_K_XL (Dynamic 3.1) on two cards with at most 56 GiB of experts in
  RAM, images on (the encoder `models/qwen38-q4/mmproj-Qwen3.8-Flash-Next-BF16.gguf`): the GGUF's four shards in
  `models/qwen38-q4`, its pack in `models/qwen38-q4-pack` (`tools/qwen/iq_pack.py`), the MTP block in
  `models/qwen38-mtp` (`tools/qwen/mtp_fetch.py`, `mtp_pack.py`, `mtp_rt.py`); `local/fetch.sh qwen`. The GSQ-RCO
  IQ3_S configurations (one card) were removed on 2026-11-25 to keep one Qwen3.8-Flash profile; their numbers stay in
  docs/MODELS.md.
- `./almond --gui-use` (`/gui on` in the chat): the agent sees the screen and drives the mouse and keyboard through
  the desktop portals (`tools/cli/gui_portal.py`, run under the system python3: PyGObject, GStreamer's pipewiresrc,
  Pillow; the desktop asks once which monitor, then a token in `~/.local/state/almond/gui-restore-token`); needs a
  model that reads images; `gui_windows` / `gui_find` / `gui_read` / `gui_act` read and act through the
  accessibility tree (AT-SPI: no coordinates, works in windows behind others); `gui_click(target=...)` / `gui_locate` /
  `gui_do` delegate visual grounding and loops to `MAI-UI-8B` on free GPU 1 or `MAI-UI-2B` on CPU
  (`tools/cli/gui_agent.py`, `local/fetch.sh gui-agent`, `local/gui-agent.json`, auto GPU release on router switch);
  docs/CHAT.md, docs/GUI_AGENT.md.
- `./almond --planner MODEL --executor MODEL` (`--orch`, `/orch` in the chat): sequential CLI orchestrator
  (`tools/cli/orchestrator.py`, saved defaults in gitignored `local/orchestrator.json`, opt-in, requires the router):
  plans read-only on the main conversation with a larger model, switches via the router to execute in a clean context
  with a faster model (sharing `cwd`, approvals and `/revert` checkpoints, with `hand_back` and optional review /
  re-plan up to `--orch-rounds`); docs/ORCHESTRATOR.md, docs/CHAT.md.
- `./almond-gui` (`./almond gui`, `tools/gui/`): native GTK3 + WebKit2GTK 4.1 desktop GUI over a localhost-only
  HTTP/SSE bridge (`tools/gui/bridge.py`, per-session random `X-Almond-Token`) reusing `tools/cli/` directly via
  opt-in `UI_HOOK[0]` callbacks (zero `node_modules`, ES2022 modular frontend in `tools/gui/web/`, Dark/Light,
  3 collapsible panels, full CLI parity; `--browser`, `--no-window`, `--install-desktop`); docs/GUI.md.
- `./almond --monitor`: the running server's state, hardware, a minute of history, the last requests, the kernel's
  hardware errors since the start and (opt-in, `ALMOND_EXPERT_MAP` in a configuration's `env`) the map of where each
  layer's experts were served from (VRAM, the other card, RAM, file, CPU) and (`ALMOND_H2D_COUNTER`) the host -> card
  bytes the engine copies, as the cards report no PCIe traffic (both on in every configuration since 2026-12-06,
  switched in its `env`: a path on, `""` or `"0"` off); Textual UI, `--plain` the old text;
  docs/MONITOR.md.
- `./almond-bench`: quality benchmarks against the router (MMLU-Pro, GPQA, MATH-500, HumanEval+/MBPP+, IFEval,
  BFCL graded without a judge, Arena-Hard with a judge model, KL divergence from logit dumps), Textual UI;
  `./almond-bench fetch` downloads the missing datasets into `local/bench/data` (`--update` newer revisions; a
  manifest keeps each one's revision and sha256; not committed), `run` works without the UI; docs/BENCH.md.
- `./almond-quant`: per-layer quantization recipes (rules: tensor kinds x layer range -> type) made into a GGUF by
  upstream llama.cpp's `llama-quantize` (`build-llama-latest/build/bin`), plan checked by its `--dry-run`, imatrix,
  HF -> GGUF conversion; Textual UI, `plan` / `run` / `imatrix` / `convert` without it; recipes in
  `local/quant/recipes/`; docs/QUANT.md. Only architectures upstream llama.cpp knows.
  Sources: any model / MTP / mmproj GGUF in `models/`. "Prepare for Almond" (`tools/quant/almond_target.py`, Qwen4-35B
  and Flash-Next shapes): checks the types against the engine's kernels, makes the pack and `local/<name>-local.json`
  plus its router entry.
- `./almond-fetch URL` (`tools/fetch/hf_fetch.py`): lists a Hugging Face GGUF repository's quantizations, a
  checklist to tick one or more (with the mmproj / MTP files apart) and a folder field (default
  `models/<repo-name>/`), downloads them with aria2c (4 connections, resumable) with a progress bar per file; `--list`, `-q QUANT` without the UI; docs/FETCH.md.
- `./almond-tune` (`tools/tune/almond_tune.py`, Textual UI `tools/tune/tune_ui.py`): audits hardware, missing zero-loss
  packs, anti-patterns, and engine logs for any config in `local/`; runs non-destructive server `sweep` and alternated
  2-round ABBA `ab` benchmarks with optional greedy `--parity` check and `--apply`; docs/TUNE.md.
- `build-gpu/gpu_stress` (`tools/gpu/gpu_stress.hip`, built by `./build.sh`): stability test of the cards under
  overclock / undervolt (VRAM patterns, FP32/integer chains, matrix cores, every result checked); docs/GPU_STRESS.md.
- `tools/disk/model_read_check.py`: cold (O_DIRECT) read speed of the model files, `check --rewrite` rewrites the
  slow ones in place (weeks-old files read at 0.5-2 GB/s on this SSD, rewritten 12-13; GLM's cold warm-up 230 s);
  docs/DISK.md.
- The model files live in `models/`, inside this folder (gitignored); `local/fetch.sh` downloads and prepares them,
  `./setup.sh` walks a new installation.

## Working on the code

- `./build.sh`: ggml from the vendored `third_party/llama.cpp/ggml` (its changes also kept as patches in
  `tools/ggml/`) into `third_party/llama.cpp/build-hip`, the engine into `build-hip-fused`, the image encoder (`tools/vision/`)
  into `build-vision`. HIP only.
- Unit tests: `./almond test` (`tests/run_all.sh`, parallel; or `./almond test serve|cli|tools`; no GPU or model needed).
  Single file: `.venv/bin/python -m unittest tests.serve.<file>`.
- How the engines work and every measured number: `docs/ds4/V41_EXACT_FAST.md`, `docs/ds4/AMD_HIP_NOTES.md`,
  `docs/MODELS.md`, `docs/ENGINE_PLAN.md` (how the engines became one), `docs/ENGINE_REVIEW.md` (the October
  review, its findings cited in the code); the state and what is open: `HANDOVER.md`.
- Reproducibility: **a hy4 run repeats exactly** run to run since 2026-11-22 - the indexer's pool pick sorts instead of
  taking `ggml_top_k`'s tied keys as they come (`docs/hy4/SPEED_WORK.md`, "The cause is the pick, not the score
  kernel"). Only with the cards at factory voltage and clocks: an undervolt (-150 mV) or overclock made
  random kernels give different results and NaN (docs/hy4/SPEED_WORK.md, 2026-12-02). The other engines do not: an expert's kernel depends on where it is served from, which depends on timing,
  and `src/ds41/ds41_dense.cpp:741,744` and `src/qwen35/qwen35.cpp:1057` still pick through `ggml_top_k`. Compare
  quality with repeated runs, PPL on fixed documents or the Lucebox set in `local/eval-lucebox/`, not with a diff.
- Keep the docs' style: plain words, measured numbers with what they were measured on, no claims without a
  measurement.
- A new feature is opt-in and the default path stays as it was; change a default only where it measured better, and
  write down the numbers.
- Commit messages in English.
