# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)

Native implementation inside Almond's single C++/HIP executable `build-hip-fused/almond-engine` (`--mistral`, `src/mistral/mistral_engine.cpp`, `src/mistral/mistral_kernels.cu`, `src/mistral/mistral_cpu_moe.cpp`, `src/mistral/mistral_model.cpp`, `src/mistral/mistral_vision.cpp`).

Measured on 2x AMD RX 7900 XTX (`gfx1100`, 24 GiB each, factory clocks/voltage; Card 0 PCIe 4.0 x16 ~25 GB/s, Card 1 behind chipset PCIe 4.0 x2 ~3.0 GB/s), Ryzen 9 9900X (12c/24t AVX-512 VNNI), 122.5 GiB RAM, ROCm 10.2.

## Configuration (`local/mistral-nano-local.json`)

- **Model**: Unsloth `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL` (2 shards, 54.04 GiB: native MXFP4 routed experts `44.62 GiB` + BF16 dense `9.22 GiB` + F32 norms `0.17 GiB`) in `models/mistral-5-nano/`.
- **MTP drafter**: `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3.29 GiB), `--spec-steps 2` combined with fast n-gram lookup speculative decoding and lossless in-kernel GDP state rollback.
- **Vision**: `mmproj-BF16.gguf` (3.14 GiB) run in-process on CPU (native Pixtral ViT on Almond's vendored `ggml-cpu`, 12 AVX-512 threads, zero VRAM cost) via `MMI1` protocol (`tools/mistral/serve/serve_mistral.py`).
- **Engine**: `build-hip-fused/almond-engine --mistral`.
- **Context & KV**: `--ctx 262144` with full 256K `q8_0` KV cache resident in VRAM (`1.49 GiB` total across the 8 Sparse MQA + 1 MTP layers).
- **Balanced GPU/CPU placement**: `--layer-split 21,19 --reserve-gb 0.25 --ubatch 256 --threads 12`
  - Card 0 (PCIe 4.0 x16): 21 layers (15 MoE) -> **6,113 VRAM experts + 1,567 CPU experts** (`avail 19.03 GiB`).
  - Card 1 (PCIe 4.0 x2): 19 layers + MTP (14 MoE) -> **5,646 VRAM experts + 1,522 CPU experts** (`avail 17.58 GiB`).
  - Keeping CPU experts balanced ~50/50 across both cards lets 12-thread AVX-512 VNNI (`dot8`, hybrid spin-wait) overlap with GPU VRAM experts on every MoE layer (CPU experts reside in RAM, not behind PCIe x2).
  - All VRAM experts are repacked at load into 16-byte aligned `uint4` SoA layout (`qs` + `e`) for coalesced 4-lanes-per-block wave32 kernels with zero-`ds_bpermute`, zero-`v_cvt_f32` IEEE-754 E2M1 decode (`864.7 GB/s`, 85.4% of the `1,012.1 GB/s` VRAM read roof in micro-benchmark) and 8-token expert-grouped prefill.
  - Host-RAM GDP checkpoints (`32` snapshots, `~31.65 MB` each = `~1.0 GiB` RAM, saved every `2,048` tokens and at every `prompt_end`) give lossless prefix reuse even when an agent turn edits or strips assistant `<think>` / tool-call tokens.
  - Fast exact GPU top-64 candidate sampling (`k_topk_cand_rows`, `~2 KB` D2H instead of `3.15 MB` full logits) with automatic full-logits overflow fallback.
  - Ready in `~10.5 s`.

## Zero-Loss Quality Verification

Evaluated on `docs/OPTIMIZATION_PLAYBOOK.md` (`q8_0` KV):

| Engine | Tokens | PPL | Notes |
|---|---|---:|---|
| **`build-hip-fused/almond-engine --mistral`** | 511 (1x1024) | **9.6042** | Zero loss (reference F16 KV: 9.7202, Q8_0 KV: 9.7311); bit-exact greedy parity |
| **`build-hip-fused/almond-engine --mistral`** | 4,088 (8x1024) | **7.0207** | Evaluated in 35.6 s |

## Measured Throughput (256K ctx, MTP + lookup + GDP checkpoints)

- **Direct `--bench 128` (`1,024`-token prompt, `--layer-split 21,19 --reserve-gb 0.25 --spec-steps 2`)**: **`544.5 tok/s` prefill**, **`43.91 tok/s` decode** (`68/154` drafts accepted; up from `425.5 / 40.72` on `25,15 --reserve-gb 0.5`).
- **Live HTTP server (`serve_mistral.py`, 256K ctx, agent tools active)**:
  - **Turn 1 (`9,071` tok, `temp=1.0`, fresh)**: **`495.9 tok/s` pp / `37.2 tok/s` tg** (up from `381.7 / 33.1` on `25,15`).
  - **Turn 2 (`9,097` tok, edited assistant tail -> GDP snapshot restore, `temp=1.0`)**: **`9,071` tokens reused (`0.17 s` for 26 new tok)**, **`48.2 tok/s` tg**.
  - **Turn 3 (`9,121` tok, edited assistant tail -> GDP snapshot restore, `temp=0.0`)**: **`9,097` tokens reused (`0.16 s` for 24 new tok)**, **`45.7 tok/s` tg** (up from `37.4` on `25,15`).

### Split & Reserve Sweep (`--bench 128`, `1,024`-token prompt, `--spec-steps 2`, balanced)

| Split / Reserve | Card 0 (VRAM / CPU) | Card 1 (VRAM / CPU) | `pp` (tok/s) | `tg` (tok/s) |
|---|---|---|---:|---:|
| `25,15` / `0.50` | 5,778 / 3,438 | 5,632 / 0 | 425.5 | 41.47 |
| `24,16` / `0.25` | 5,920 / 2,784 | 5,839 / 305 | 478.4 | 42.22 |
| `23,17` / `0.25` | 5,981 / 2,211 | 5,778 / 878 | 522.3 | 41.79 |
| `22,18` / `0.25` | 6,073 / 1,607 | 5,687 / 1,481 | 538.6 | 42.58 |
| **`21,19` / `0.25`** | **6,113 / 1,567** | **5,646 / 1,522** | **544.5** | **43.91** |
| `20,20` / `0.25` | 6,174 / 994 | 5,585 / 2,095 | 522.7 | 43.04 |

## Architecture Notes

- 40 hybrid layers (32 GDP P=3 Householder recurrent layers with fused `wq+wk+wv` `[16896, 3072]` + 8 Sparse MQA DSA top-2048 layers with Lightning Indexer and exact parallelized 4-pass MSB radix top-k), 3-stream HyperConnections, 28 Latent-Shortcut MXFP4 MoE layers (`512` experts, top-10, `latent=768`, `exp_ff=4096`, `max(16*tanh(x/16), 0)^2`), 4 dense FFN layers, 8 no-FFN layers, plus `blk.40` MTP.
- Tokenizer and wire protocol (`[THINK]...[/THINK]`, `[TOOL_CALLS]NAME[ARGS]{...}`, `</s>`, `[IMG]`/`[IMG_BREAK]`/`[IMG_END]`) handled by `tools/mistral/serve/serve_mistral.py`, including OpenAI `tools` wrapping and `id`/`tool_call_id` normalization for the Jinja chat template.
