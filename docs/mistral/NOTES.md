# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)

Native implementation inside Almond's single C++/HIP executable `build-hip-fused/almond-engine` (`--mistral`, `src/mistral/mistral_engine.cpp`, `src/mistral/mistral_kernels.cu`, `src/mistral/mistral_cpu_moe.cpp`, `src/mistral/mistral_model.cpp`, `src/mistral/mistral_vision.cpp`).

Measured on 2x AMD RX 7900 XTX (`gfx1100`, 24 GiB each, factory clocks/voltage; Card 0 PCIe 4.0 x16 ~25 GB/s, Card 1 behind chipset PCIe 4.0 x2 ~3.0 GB/s), Ryzen 9 9900X (12c/24t AVX-512 VNNI), 122.5 GiB RAM, ROCm 10.2.

## Configuration (`local/mistral-nano-local.json`)

- **Model**: Unsloth `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (2 shards, `49.72 GiB`: native MXFP4 routed experts `44.62 GiB` + **Q8_0** dense linears, `output.weight` and `token_embd.weight` + F32 norms) in `models/mistral-5-nano-q4/UD-Q4_K_XL/`.
  - All `Q8_0` matrices are repacked at load into 16-byte aligned SoA (`int8_t qs` + `__half d`, zero extra bytes) for coalesced 128-bit `int4` GEMV (`k_gemv_q8_0_soa_exact<1..4>`, `k_gemv_q8_0_soa_batched<8>`) and fast SoA-to-BF16 dequant for `hipblasGemmEx` WMMA prefill.
- **MTP drafter**: `models/mistral-5-nano/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (`3.29 GiB`), `--spec-steps 2` combined with fast n-gram lookup speculative decoding and lossless in-kernel GDP state rollback.
- **Vision**: `models/mistral-5-nano/mmproj-BF16.gguf` (`3.14 GiB`) run in-process on CPU (native Pixtral ViT on Almond's vendored `ggml-cpu`, 12 AVX-512 threads, zero VRAM cost) via `MMI1` protocol (`tools/mistral/serve/serve_mistral.py`).
- **Engine**: `build-hip-fused/almond-engine --mistral`.
- **Context & KV**: `--ctx 262144` with full 256K `q8_0` KV cache resident in VRAM (`1.49 GiB` total across the 8 Sparse MQA + 1 MTP layers).
- **Balanced GPU/CPU placement**: `--layer-split 22,18 --reserve-gb 0.25 --ubatch 256 --threads 12`
  - Card 0 (PCIe 4.0 x16): 22 layers (15 MoE) -> **6,542 VRAM experts + 1,138 CPU experts** (`avail 20.37 GiB`).
  - Card 1 (PCIe 4.0 x2): 18 layers + MTP (14 MoE) -> **6,314 VRAM experts + 854 CPU experts** (`avail 19.66 GiB`).
  - Total: **12,856 VRAM experts (86.6%) + 1,992 CPU experts (13.4%)** — `+1,097` more VRAM experts and `-35.5%` CPU traffic vs `UD-Q8_K_XL`.
  - All VRAM MXFP4 experts are repacked at load into 16-byte aligned `uint4` SoA layout (`qs` + `e`) for coalesced 4-lanes-per-block wave32 kernels with zero-`ds_bpermute`, zero-`v_cvt_f32` IEEE-754 E2M1 decode (`864.7 GB/s`, 85.4% of the `1,012.1 GB/s` VRAM read roof in micro-benchmark) and 8-token expert-grouped prefill.
  - Host-RAM GDP checkpoints (`32` snapshots, `~31.65 MB` each = `~1.0 GiB` RAM, saved every `2,048` tokens and at every `prompt_end`) give lossless prefix reuse even when an agent turn edits or strips assistant `<think>` / tool-call tokens.
  - Fast exact GPU top-64 candidate sampling (`k_topk_cand_rows`, `~2 KB` D2H instead of `3.15 MB` full logits) with automatic full-logits overflow fallback.
  - Ready in `~11.5 s`.

## Quality Verification (`docs/OPTIMIZATION_PLAYBOOK.md`, `q8_0` KV)

| Pack | Tokens | PPL | Notes |
|---|---|---:|---|
| `UD-Q8_K_XL` (BF16 dense, removed) | 511 (1x1024) / 4,088 (8x1024) | 9.6042 / 7.0207 | 35.6 s (8 chunks); reference F16 KV: 9.7202 |
| **`UD-Q4_K_XL` (Q8_0 dense, active)** | 511 (1x1024) / 4,088 (8x1024) | **9.6294 / 7.0325** | 31.2 s (8 chunks); **+0.012 (+0.17%)** vs BF16 dense |

## Measured Throughput Comparison (256K ctx, MTP + lookup + GDP checkpoints)

| Benchmark | `UD-Q8_K_XL` (`21,19`, `r0.25`) | **`UD-Q4_K_XL` (`22,18`, `r0.25`)** | Gain |
|---|---:|---:|---:|
| **`--bench 128` (`1,024`-tok prompt)** | `544.5 pp / 43.91 tg` | **`632.2 pp / 53.82 tg`** | **+16.1% pp, +22.6% tg** |
| **Server Turn 1 (`9K`, `temp=1.0`, fresh)** | `495.9 pp / 37.2 tg` | **`568.4 pp / 46.5 tg`** | **+14.6% pp, +25.0% tg** |
| **Server Turn 2 (`9K`, GDP reuse, `temp=1.0`)** | `9,071 cached / 48.2 tg` | **`9,069 cached / 56.5 tg`** | **+17.2% tg** |
| **Server Turn 3 (`9K`, GDP reuse, `temp=0.0`)** | `9,097 cached / 45.7 tg` | **`9,095 cached / 57.2 tg`** | **+25.2% tg** |

### `UD-Q4_K_XL` Split & Spec Sweep (`--bench 128`, `1,024`-tok prompt, `--reserve-gb 0.25`)

| Split / Spec | Card 0 (VRAM / CPU) | Card 1 (VRAM / CPU) | `pp` (tok/s) | `tg` (tok/s) |
|---|---|---|---:|---:|
| `21,19` / `spec=2` | 6,565 / 1,115 | 6,290 / 878 | 629.8 | 53.49 |
| `21,19` / `spec=3` | 6,565 / 1,115 | 6,290 / 878 | 624.3 | 50.30 |
| `20,20` / `spec=2` | 6,602 / 566 | 6,255 / 1,425 | 586.1 | 52.75 |
| **`22,18` / `spec=2`** | **6,542 / 1,138** | **6,314 / 854** | **632.2** | **53.82** |

## Architecture Notes

- 40 hybrid layers (32 GDP P=3 Householder recurrent layers with fused `wq+wk+wv` `[16896, 3072]` + 8 Sparse MQA DSA top-2048 layers with Lightning Indexer and exact parallelized 4-pass MSB radix top-k), 3-stream HyperConnections, 28 Latent-Shortcut MXFP4 MoE layers (`512` experts, top-10, `latent=768`, `exp_ff=4096`, `max(16*tanh(x/16), 0)^2`), 4 dense FFN layers, 8 no-FFN layers, plus `blk.40` MTP.
- Tokenizer and wire protocol (`[THINK]...[/THINK]`, `[TOOL_CALLS]NAME[ARGS]{...}`, `</s>`, `[IMG]`/`[IMG_BREAK]`/`[IMG_END]`) handled by `tools/mistral/serve/serve_mistral.py`, including OpenAI `tools` wrapping and `id`/`tool_call_id` normalization for the Jinja chat template.
