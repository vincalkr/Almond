# Handover

Where Almond stands and what is open. How it runs: [README](README.md); every model's configuration and
measurements: [docs/MODELS.md](docs/MODELS.md) and the per-model pages under `docs/`.

## State (2026-12-24)

- **Machine:** two RX 7900 XTX (card 1 behind two chipset bridges, an effective PCIe x2, ~3.3 GB/s), Ryzen 9 9900X,
  122 GiB RAM, PCIe 5.0 NVMe; Ubuntu 26.10, kernel 7.3.0-11, `iommu=pt`, ROCm 10.2 (`/opt/rocm/core-10.2`, named by
  `/etc/ld.so.conf.d/rocm.conf`). The cards run at factory voltage and clocks: an undervolt or overclock made kernels
  give wrong results and NaN (docs/hy4/SPEED_WORK.md, 2026-12-02; `build-gpu/gpu_stress`, docs/GPU_STRESS.md).
  Power-tune (`local/power-tune.sh`, re-install once with `sudo local/install-power-tune.sh`) selects its profile
  automatically per model config via `tools/cli/launch.py`: `full` (NVMe APST off + C3 off + `performance`) for
  SSD-decode models (`ds41`, `qwen`, `hy4` with `--engram-place ssd`, or `"ssd_decode": true`), `cpu` (NVMe APST
  on so the SSD can sleep + C3 off + `performance`) for VRAM+RAM/CPU MoE (`glm`, `qwen4`, `mistral`), and `off`
  for dense VRAM models (`qwen27`, `glimmer`, or `"dense": true`). Override with `"power_tune"` in the config or
  `ALMOND_POWER_TUNE` / `DS41_POWER_TUNE`.
- **Engines:** `build-hip-fused/almond-engine` (DeepSeek `src/ds41`, GLM `src/glm`, Qwen3.8-Flash-Next `src/qwen`,
  Qwen4-35B-A3B on the same path compiled for its shape in `build-qwen4`, the dense Qwen3.8-27B `src/qwen35`,
  Hy4 `src/hy4`, Muse Glimmer 1.5 `src/glimmer`, Mistral 5 Nano / Flash `src/mistral`) on one vendored ggml
  (`tools/ggml/` patches). The router (`./almond serve`, default `qwen4-35b-a3b`; `--router` stays accepted;
  `--host 0.0.0.0 --api-key KEY` for LAN) serves them at `127.0.0.1:8150`, one loaded at a time, via
  `serve/adapters/`. `./almond` is the terminal chat and agent, `./almond telegram` the same on a bot.
- **Repository layout:** `serve/adapters/` (6 model adapters), `serve/{tokens,start_log}.py` (extracted from
  `server.py`), `tools/common/` (shared GGUF/tokenizer/notify helpers), `tools/ggml/` (patches + cmake),
  `tools/gpu/` (`gpu_stress.hip`, `hip/`, `memguard.sh`), `tools/vision/` (shared encoder build),
  `tools/models/{ds41,glm,qwen,hy4}/`, `tools/cli/{cmd_display,scheduler}.py`, `tests/{serve,cli,tools}/`,
  `docs/README.md` (index), `local/archive/` (gitignored old logs and sweeps).
- **The models** (configurations, router names and numbers: docs/MODELS.md, "The configurations now"):
  - DeepSeek-V4.1-Flash-1214 (since 2026-12-15; 1017 before): since 2026-12-18 Unsloth's UD-IQ2_XXS, exact routing;
    Lucebox against the 1214 teacher ppl 9.54, KL 0.158 (AtomicChat's IQ2_XXS before: 10.61, 0.289, decode 19-21 tok/s).
    Through the server decode 15-17.5 tok/s (~20% below the IQ2_XXS pack), prefill 516-616 tok/s at 18K, 813 at 64K.
  - GLM-5.3-Flash: the GSQ-RCO 3.5bit pack with MTP; 33.8 tok/s, PPL 13.51; hipBLASLt tuning file for ROCm 10.2.
  - Qwen3.8-Flash-Next: Unsloth's UD-Q4_K_XL on two cards, MTP, images on the CPU; 73.5 tok/s; a 1M profile
    (`qwen-1m`, YaRN x4) not measured yet.
  - Qwen4-35B-A3B: Q8_0 on card 0 and RAM (`local/qwen4-q8-local.json`; the UD-Q4_K_XL configuration removed on 2026-12-14), MTP, images; MTP weights of 2026-12-07 (+17% decode, docs/qwen4/PLAN.md).
  - Qwen3.8-27B: IQ3_S on one card (192K) or Q8_0 on two (`--tp`, 256K); several requests at once with `--batch`.
  - Hy4.1-flash: `Xylolabs/Hy4.1-flash-EXL3-3.0bpw` (`models/hy41-exl3-3.0`, combined `K=4` `ngram_embedding.safetensors`),
    official DFly2.1 (`logit_correction`, `--mtp-n 2`), 128K (`HY4_EXL3_GLOBAL_PROF=1 HY4_EXL3_PEER=1`) and 256K
    (`--ubatch 512 --reserve-mib 3600,1600`), vision via `mmproj-Hy4.1-flash-BF16.gguf` (`local/fetch.sh hy4 hy4-vision`).
    Old Hy4.0-flash files and configs were removed on 2026-12-25 (docs/hy4/EXL3.md).
  - Muse Glimmer 1.5 (30B dense): UD-Q4_K_XL on card 0 (256K, `q8_0` KV, DFlash2, GPU ViT) and Q8_0 on two cards
    (`local/glimmer-q8-local.json`, optional `--tp`).
  - Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`): UD-Q4_K_XL (`MXFP4` experts + `Q8_0` dense), 256K/512K,
    MTP + CPU Pixtral ViT (`local/mistral-nano-local.json`, `local/mistral-nano-512k-local.json`).
  - Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`): IQ2_XXS, 256K, embedded MTP + CPU Pixtral ViT
    (`local/mistral-flash-local.json`).
- **Server:** OpenAI and Anthropic APIs, `/v1/completions`, tokenize / detokenize / apply-template, an opt-in Batch API, speech to text (whisper.cpp) and text to speech (Piper), MCP tools for the agent.

## Open

- **DeepSeek's slow file reads during decode: solved 2026-12-09 (a slow evening check was transient, see below).** The SSD reads weeks-old files slowly (docs/DISK.md);
  the four pack shards (2-3 GB/s, zones at 0.3-0.7) and the two Engram tables (~1.2 GB/s, read through the page cache
  every token) rewritten in place with `tools/disk/model_read_check.py rewrite`: 12-13.5 GB/s. The configuration's
  forced runs, 3 rounds: Promessi Sposi 12.0 -> 25.2-25.8 tok/s (the file wait 7.1 -> 0.27 s), 17K 20.3-20.4 tok/s
  (file 1.3-1.5 -> 0.26 s), above October's best (`local/sweep-rewrite2-1209/`). Re-check the files every few weeks
  (`model_read_check.py check`); the data partition is in /etc/fstab since 2026-12-09, so `fstrim.timer` trims it.
  Same evening the shards read at 1.7-5.5 GB/s; the next morning (2026-12-10) 11.1-12.8, the Engram tables 11.6-12.2
  and the GLM GGUF (rewritten 2026-12-07) 11.4: the slow check was transient, right after ~200 GB of writes that day
  (cause not verified). Files never rewritten stay slow (GLM's NextN, 42 days: 0.7-1.8 GB/s). Measure reads only some
  hours after large writes (docs/DISK.md).
- **hipFile** (NVMe straight into VRAM) needs AMD's `amdgpu-dkms`, which did not build on kernel 7.3 (2026-11-28);
  the in-tree amdgpu lacks it (docs/SPEED_LEVERS.md).
- **Card 1's link.** Card 1 sits behind the chipset at ~3.3 GB/s: the Strata fork's BAR1 peer-to-peer probe failed
  here, and the prompt's half on card 1 is slow for short prompts (docs/SPEED_LEVERS.md, item 8; docs/hy4/EXL3.md).
- **Hy4-flash:** the EXL3 prefill is still behind the Strata fork's on the same pack (where the experts run:
  docs/hy4/EXL3.md, 2026-12-05); the speed work and what was tried in docs/hy4/SPEED_WORK.md.
- **Qwen3.8-27B Q8_0 prompt read:** `--tp` costs ~30% of the prompt for ~10% more decode; llama.cpp's pipelined
  ubatches reach 1,889 tok/s at pp4096 against 1,169 with one. A pipelined prompt read over the layer split is the
  lever, not built (docs/MODELS.md, "llama-cpp-rdna-boosts on Qwen3.8-27B Q8_0").
- **Qwen3.8-Flash-Next:** no perplexity on its path (no `LOGP`); the 1M profile not measured.
- **GLM:** an 8K-token `LOGP` on the 3.5bit build stopped in the expert pool's tail (the 180 s watchdog); 12K prompts
  through the server read fine.
- **Long agent sessions:** a client that rewrites the start of its prompt (a plan mode in the system prompt, a
  reasoning level that changes at compaction) makes the engine read the whole conversation again.
- **DeepSeek levers measured and left off:** `--skip-miss 0.15` (+7% decode for +0.6-0.8% PPL), `--skip-miss-from 21`
  (PPL not measured), 4K prompt chunks (not measured) (docs/SPEED_LEVERS.md).
- Other engines and forks for these models, and what is worth taking from them: docs/ENGINES_WATCH.md.

## Constraints

- Never expose a server beyond `127.0.0.1` without `--api-key`.
- A new feature is opt-in; a default changes only where it measured better, with the numbers written down.
- Reproducibility: a hy4 run repeats exactly (at factory clocks); the other engines do not. Compare quality with PPL
  on fixed documents, Lucebox or repeated runs, not with a diff.
- Commit messages in English.
