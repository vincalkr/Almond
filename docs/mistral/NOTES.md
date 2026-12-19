# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)

Native implementation inside Almond's single C++/HIP executable `build-hip-fused/almond-engine` (`--mistral`, `src/mistral/mistral_engine.cpp`, `src/mistral/mistral_kernels.cu`, `src/mistral/mistral_cpu_moe.cpp`, `src/mistral/mistral_model.cpp`, `src/mistral/mistral_vision.cpp`).

Measured on 2x AMD RX 7900 XTX (`gfx1100`, 24 GiB each, factory clocks/voltage; Card 0 PCIe 4.0 x16 ~25 GB/s, Card 1 behind chipset PCIe 4.0 x2 ~3.0 GB/s), Ryzen 9 9900X (12c/24t AVX-512 VNNI), 122.5 GiB RAM, ROCm 10.2.

## Configuration (`local/mistral-nano-local.json`)

- **Model**: Unsloth `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL` (2 shards, 54.04 GiB: native MXFP4 routed experts `44.62 GiB` + BF16 dense `9.22 GiB` + F32 norms `0.17 GiB`) in `models/mistral-5-nano/`.
- **MTP drafter**: `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3.29 GiB), `--spec-steps 2` combined with fast n-gram lookup speculative decoding and lossless in-kernel GDP state rollback.
- **Vision**: `mmproj-BF16.gguf` (3.14 GiB) run in-process on CPU (native Pixtral ViT on Almond's vendored `ggml-cpu`, 12 AVX-512 threads, zero VRAM cost) via `MMI1` protocol (`tools/mistral/serve/serve_mistral.py`).
- **Engine**: `build-hip-fused/almond-engine --mistral`.
- **Context & KV**: `--ctx 262144` with full 256K `q8_0` KV cache resident in VRAM (`1.49 GiB` total across the 8 Sparse MQA + 1 MTP layers).
- **Asymmetric GPU placement**: `--layer-split 25,15 --reserve-gb 0.5 --ubatch 256 --threads 12`
  - Card 1 (PCIe 4.0 x2): 15 layers + MTP -> **5,632 VRAM experts + 0 CPU experts (100% static in VRAM, zero PCIe x2 expert transfers)**.
  - Card 0 (PCIe 4.0 x16): 25 layers -> **5,778 VRAM experts + 3,438 RAM experts** balanced across Card 0's 18 MoE layers so 12-thread AVX-512 VNNI (`dot8`) overlaps with GPU VRAM experts.
  - All VRAM experts are repacked at load into 16-byte aligned `uint4` SoA layout (`qs` + `e`) for coalesced 4-lanes-per-block wave32 kernels with `__shfl` 1-instruction E2M1 decode and 8-token expert-grouped prefill.
  - Ready in `~10.6 s`.

## Zero-Loss Quality Verification

Evaluated on 1,024 tokens of `docs/OPTIMIZATION_PLAYBOOK.md` (511 scored tokens, `q8_0` KV):

| Engine | KV | PPL | Notes |
|---|---|---:|---|
| **`build-hip-fused/almond-engine --mistral`** | **`q8_0`** | **9.6381** | Zero loss (reference F16 KV: 9.7202, Q8_0 KV: 9.7311); bit-exact greedy parity across runs |

## Measured Throughput (256K ctx, MTP + lookup active)

- **Direct `--bench 128` (1,024-token prompt)**: **`428.0 tok/s` prefill**, **`40.27 tok/s` decode** (`68/154` drafts accepted).
- **Live HTTP server (`serve_mistral.py`, `temp=0`, `reasoning_effort=low`, full 256K ctx + in-process CPU Vision)**:
  - **Vision** (224x224 yellow square on blue background): answered `"A yellow square centered on a solid blue square background."` at **`186.7 tok/s` pp / `46.7 tok/s` tg**.
  - **`short`** (30 tok): **`207.0 tok/s` pp / `43.7 tok/s` tg**.
  - **`45k`** (`44,933` prompt tokens): **`330.5 tok/s` pp / `29.8 tok/s` tg**.

## Architecture Notes

- 40 hybrid layers (32 GDP P=3 Householder recurrent layers with fused `wq+wk+wv` `[16896, 3072]` + 8 Sparse MQA DSA top-2048 layers with Lightning Indexer and exact 4-pass MSB radix top-k), 3-stream HyperConnections, 28 Latent-Shortcut MXFP4 MoE layers (`512` experts, top-10, `latent=768`, `exp_ff=4096`, `max(16*tanh(x/16), 0)^2`), 4 dense FFN layers, 8 no-FFN layers, plus `blk.40` MTP.
- Tokenizer and wire protocol (`[THINK]...[/THINK]`, `[TOOL_CALLS]NAME[ARGS]{...}`, `</s>`, `[IMG]`/`[IMG_BREAK]`/`[IMG_END]`) handled by `tools/mistral/serve/serve_mistral.py`.
