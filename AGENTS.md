# AGENTS.md

Almond is a multi-model engine for AMD RX 7900 XTX cards (ROCm/HIP), for MoE and dense models: the MoE models
DeepSeek-V4.1-Flash-1214 (Unsloth's UD-IQ2_XXS), GLM-5.3-Flash (GSQ-RCO 3.5bit) and Qwen3.8-Flash-Next
(Unsloth UD-Q4_K_XL), their experts across card 0, a second 24 GB card, pinned RAM and NVMe, and the dense Qwen3.8-27B
(GSQ-RCO IQ3_S) on one card. One C++/HIP executable, `build-hip-fused/almond-engine` (DeepSeek's path in `src/ds41`,
GLM's in `src/glm` when its arguments name `--glm-pack`, Qwen's in `src/qwen` when they name `--qwen`, the dense
Qwen3.8-27B's in `src/qwen35` when they name `--qwen35`, the shared libraries in `src/` and `include/`); an OpenAI- and Anthropic-compatible server (`serve/`,
started per model by `tools/v41/serve/serve_ds41.py`, `tools/glm/serve/serve_glm.py` or
`tools/qwen/serve/serve_qwen.py` through `./almond serve`); the router (`tools/router/almond_router.py`, `./almond
serve --router`);
the terminal chat and agent (`./almond`, `tools/cli/almond_cli.py`); configurations, tools and measurements in
`local/`, `tools/` and `docs/`.

## Running it

- `./almond` alone prints the help; `./almond -m glm` (or any other option) starts the router on `127.0.0.1:8150` if
  nothing answers and chats with that model (default GLM);
  `./almond serve` one model's server (DeepSeek; `--model glm` GLM, `--model qwen` Qwen), `./almond serve --router` all
  of them
  behind one address.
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
  Unsloth's UD-Q4_K_XL on card 0, 256K, q8_0 KV, the DFlash2 drafter (`--spec-type draft-dflash2 --draft-max 15`) and
  the encoder resident on card 0, on `build-llama-rdna/almond-llama` (`src/llama_bridge/almond_llama.cpp`: Almond's serve
  protocol over stew675/llama.cpp `rdna-boosts`); `local/glimmer-q8-local.json` (`./almond -m glimmer-q8`) the Q8_0 on
  two cards (layer split) on `build-llama-latest/almond-llama` (upstream llama.cpp b13501, faster prompt on two cards:
  1,542 tok/s at 18K against 1,137). Through the server at 64K: Q4 963 tok/s prefill, 57.9 decode (47.4 on upstream);
  PPL on the same 1,024 tokens 9.2218 against upstream's 9.2345 (Q4), 8.8914 against 8.9052 (Q8_0). Files in
  `models/muse-glimmer-1.5`, built by `./build.sh` once they are there; docs/glimmer/NOTES.md.
- The quantization of a model is chosen in `local/fetch.sh` (separate items, each with its configuration and router
  entry); the router leaves out an entry whose files are not downloaded.
- Qwen3.8-27B (dense): `local/qwen27-local.json` (`./almond serve --model qwen27`, `src/qwen35`, `--qwen35`: one
  card, 192K, q8_0 KV, MTP 3; `-vision` with its encoder); `local/qwen27-q8-local.json` the Q8_0 on two cards, 256K (with `--tp`, tensor parallel, docs/MODELS.md) (`./almond -m qwen27-q8`). Files in `models/qwen38-27b` (docs/MODELS.md, "Qwen3.8-27B").
- Hy4-flash: `local/hy4-local.json` (128K; `local/hy4-256k-local.json` 256K, `./almond -m hy4-256k`; `-vision` with its encoder and `build-vision-hy4`) (`./almond serve --model hy4`, `src/hy4`, `--hy4`: cards 0 and 1, the experts that
  do not fit in VRAM read from RAM, the Engram table from the SSD or RAM, `--engram-place auto`); since 2026-12-03
  the EXL3 3.0 bpw pack alone (`models/hy4-exl3-3.0`, `-m DIR`: Almond builds the trunk from it with its linears made
  Q8_0 at load, the routed experts from the pack through `--exl3-cache`, Engram from its rings; KL from Q8_0 0.328
  against Maya-S's 0.535, whose files are deleted) with Tencent's MTP block from `models/hy4-mtp` (`--mtp-from`), the
  DFly2 drafter (`--dfly`, `--draft-auto`), the tokenizer from the pack's own files (`tools/hy4/pack_tokenizer.py`) and
  the image encoder in `models/hy4-iq2ah`; images with `build-vision-hy4/bin/almond-vision` (built against the PR's
  mtmd), its text side the tensor-less `models/hy4-exl3-3.0/hy4-vocab.gguf` (`tools/hy4/vocab_gguf.py`);
  docs/hy4/EXL3_NATIVE_PLAN.md, docs/hy4/GGUF_NOTES.md.
- Inkling 2 Mini: `local/inkling-local.json` (`./almond serve --model inkling`, `./almond -m inkling`): Unsloth's
  UD-Q4_K_XL (17.6 GB) on card 0, 256K, q8_0 KV (192K with DSpark; until 2026-11-24 128K F16, the numbers below), on Almond's own engine `build-inkling/almond-inkling-native`
  (`src/inkling/native`, HIP, no ggml; docs/inkling/ENGINE.md): through the server 1,500 tok/s prefill at 5.7K and
  1,047 at 48K, 55-64 tok/s decode, against 553 / 337 and 29 on llama.cpp, KL from Q8_0 0.00557 against 0.00573.
  The llama.cpp path (`build-inkling/almond-inkling`, `src/inkling`) is no longer served (removed as slower; its
  numbers stay in docs/inkling/); files in `models/inkling2-mini` (`local/fetch.sh inkling`), measurements in `local/inkling-measure.sh`
  and docs/inkling/.
  Images: `local/inkling-local-vision.json` (launch.py picks it when the encoder is there): Unsloth's mmproj F32
  (`local/fetch.sh inkling-vision`) through `build-vision-inkling/bin/almond-vision` (built by `./build.sh` against
  `build-inkling/llama.cpp`'s mtmd), the rows read by the native engine (`GENI`); the encoder on card 0 only while a
  request's pictures are encoded, in the experts' memory the engine lends it (`VLEND` / `VRECLAIM`, as GLM; F32
  products and no flash attention, `f32_matmul` / `no_flash_attn`), then the model is back byte for byte; answers
  checked against llama.cpp's server (docs/inkling/ENGINE.md, steps 9-10).
  `local/inkling-1m-local.json` (`./almond -m inkling-1m`, 1M, q8_0, two cards, with DSpark) and `--kv-gpu 1` puts the full attention layers' K/V and attention on card 1 for
  contexts past 128K: logits identical, needle found at 256K (one card) and 512K, decode 28 tok/s at depth 512K, KL from Q8_0 with q8_0 KV 0.00706 against 0.00714 with F16 (docs/inkling/ENGINE.md, step 11).
  `--pf-wq8` (in every Inkling configuration since 2026-11-25, chunks of 64 tokens or more): the q8_0 cache's prompt attention on the matrix cores, prefill
  +37% at 256K (394.5 -> 542.4 tok/s; through the server 501 -> 661 at 189K), KL from Q8_0 0.00619 against 0.00706 (docs/inkling/ENGINE.md, step 12).
  Unsloth's DSpark drafter (`local/fetch.sh inkling-dspark`, `--dspark`, docs/inkling/ENGINE.md step 6) is in the 1M
  configuration only (the one-card one at 256K has 0.02 GiB left with it): through the server on the 1M configuration
  at temperature 0.6 code 91.8-100.2 tok/s against 69.6, prose 64-65 against 70, the same distribution; requests above
  temperature 0.8 are not drafted (no gain at 1.0). The 192K one-card DSpark configurations were removed on 2026-11-25.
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
  accessibility tree (AT-SPI: no coordinates, works in windows behind others); docs/CHAT.md.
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
  upstream llama.cpp's `llama-quantize` (`build-inkling/llama.cpp`), plan checked by its `--dry-run`, imatrix,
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
  `tools/v41/ggml/`) into `third_party/llama.cpp/build-hip`, the engine into `build-hip-fused`, GLM's image encoder
  into `build-vision`. HIP only.
- Server tests: `.venv/bin/python -m unittest discover -s serve -p "test_*.py" -t .` (no GPU or model needed).
  Faster, one process per test file (no pytest-xdist in the venv; 644 tests, 35 files, 2026-12-06):
  `ls serve/test_*.py | xargs -P 16 -I{} sh -c 'f=$(basename {} .py); .venv/bin/python -m unittest serve.$f >/dev/null 2>&1 && echo "OK $f" || echo "FAIL $f"'`
  (a FAIL file: run `.venv/bin/python -m unittest serve.<file>` alone to read its output).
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
