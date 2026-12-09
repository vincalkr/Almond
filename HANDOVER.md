# Handover

Where Almond stands and what is open. How it runs: [README](README.md); every model's configuration and
measurements: [docs/MODELS.md](docs/MODELS.md) and the per-model pages under `docs/`.

## State (2026-12-06)

- **Machine:** two RX 7900 XTX (card 1 behind two chipset bridges, an effective PCIe x2, ~3.3 GB/s), Ryzen 9 9900X,
  122 GiB RAM, PCIe 5.0 NVMe; Ubuntu 26.10, kernel 7.3.0-11, `iommu=pt`, ROCm 10.2 (`/opt/rocm/core-10.2`, named by
  `/etc/ld.so.conf.d/rocm.conf`). The cards run at factory voltage and clocks: an undervolt or overclock made kernels
  give wrong results and NaN (docs/hy4/SPEED_WORK.md, 2026-12-02; `build-gpu/gpu_stress`, docs/GPU_STRESS.md).
  Power-tune (NVMe APST and CPU C3 off, the `performance` governor) runs with a server.
- **Engines:** `build-hip-fused/almond-engine` (DeepSeek `src/ds41`, GLM `src/glm`, Qwen3.8-Flash-Next `src/qwen`,
  Qwen4-35B-A3B on the same path compiled for its shape in `build-qwen4`, the dense Qwen3.8-27B and SenseNova
  `src/qwen35`, Hy4 `src/hy4`) on one vendored ggml; Inkling on its own engine
  (`build-inkling/almond-inkling-native`). The router (`./almond serve --router`) serves them at `127.0.0.1:8150`,
  one loaded at a time; `./almond` is the terminal chat and agent, `./almond telegram` the same on a bot.
- **The models** (configurations, router names and numbers: docs/MODELS.md, "The configurations now"):
  - DeepSeek-V4.1-Flash-1017: the GSQ-RCO IQ2_XXS pack, exact routing; decode ~18-19 tok/s at 17K, Lucebox ppl 10.37.
  - GLM-5.3-Flash: the GSQ-RCO 3.5bit pack with MTP; 33.8 tok/s, PPL 13.51; hipBLASLt tuning file for ROCm 10.2.
  - Qwen3.8-Flash-Next: Unsloth's UD-Q4_K_XL on two cards, MTP, images on the CPU; 73.5 tok/s; a 1M profile
    (`qwen-1m`, YaRN x4) not measured yet.
  - Qwen4-35B-A3B: UD-Q4_K_XL on card 0, MTP, images; MTP weights of 2026-12-07 (+17% decode, docs/qwen4/PLAN.md).
  - Qwen3.8-27B: IQ3_S on one card (192K) or Q8_0 on two (`--tp`, 256K); several requests at once with `--batch`.
  - SenseNova-Loop-9B: Q8_0, MTP 3 + DFlash2 under `--spec auto`; images since 2026-11-30 (docs/sensenova/NOTES.md).
  - Hy4-flash: the EXL3 3.0 bpw pack read by Almond (`-m DIR`, `--exl3-cache`), MTP + DFly2, 128K by default and a
    256K profile; KL 0.328 from Q8_0 (docs/hy4/EXL3.md). IQ2_AH, Maya-S and Xylolabs' files were measured and
    deleted; their numbers stay in docs/hy4/GGUF_NOTES.md.
  - Inkling 2 Mini: UD-Q4_K_XL on Almond's own engine, 256K on one card or 1M on two with DSpark.
- **Server:** OpenAI and Anthropic APIs, `/v1/completions`, tokenize / detokenize / apply-template, an opt-in Batch API, speech to text (whisper.cpp) and text to speech (Piper), MCP tools for the agent.

## Open

- **DeepSeek's slow file reads during decode: relieved 2026-12-09, not solved (the shards were slow again ~8 h after the rewrite, see below).** The SSD reads weeks-old files slowly (docs/DISK.md);
  the four pack shards (2-3 GB/s, zones at 0.3-0.7) and the two Engram tables (~1.2 GB/s, read through the page cache
  every token) rewritten in place with `tools/disk/model_read_check.py rewrite`: 12-13.5 GB/s. The configuration's
  forced runs, 3 rounds: Promessi Sposi 12.0 -> 25.2-25.8 tok/s (the file wait 7.1 -> 0.27 s), 17K 20.3-20.4 tok/s
  (file 1.3-1.5 -> 0.26 s), above October's best (`local/sweep-rewrite2-1209/`). Re-check the files every few weeks
  (`model_read_check.py check`); the data partition is in /etc/fstab since 2026-12-09, so `fstrim.timer` trims it.
  Same evening `model_read_check.py check` read the four rewritten shards at 1.7-5.5 GB/s (two checks: shard 1 1.72 /
  2.74, shard 2 3.78 / 1.70, shards 3-4 4.18 / 5.53), NAND 49 C, controller 70 C: the speed after a rewrite lasts hours,
  not weeks. Unverified cause: fresh writes in the SLC cache, folded later into TLC that reads slowly on this
  83%-full disk. Next: re-check the shards and the GLM GGUF (rewritten 2026-12-07) the next day; free space; Lexar
  support. Rewriting more files is not worth it until then (docs/DISK.md).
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
