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
- **Balanced GPU/CPU placement**: `--layer-split 22,18 --reserve-gb 0.25 --ubatch 4096 --threads 12` (`ALMOND_MISTRAL_MTP_TAIL=1`)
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

## Opt-In Kernel Optimizations (`feature/mistral-nano-tephra-opts`)

Measured on `UD-Q4_K_XL` (`--gpus 0,1 --layer-split 22,18 --reserve-gb 0.25 --ctx 262144 --ubatch 4096 --threads 12 --spec-steps 2`, `ALMOND_MISTRAL_MTP_TAIL=1`, `12,729` VRAM + `2,119` CPU experts). All flags are opt-in and leave the default path unchanged:

- **`ALMOND_MISTRAL_COL_DOWN=1`** (zero quality loss, 0 extra VRAM): bit-exact column-major repack of MXFP4 `down` experts at load (`repack_mxfp4_down_col`), zero-skipping decode/grouped kernels (`k_mxfp4_down_col_soa`, `k_mxfp4_down_col_soa_grouped<4/8>`) exploiting `ReLU^2` sparsity, safe `mxfp4_scale_nib_e8m0` scaling, and 2D-grid `k_dequant_mxfp4_col_batch_to_bf16` directly in `HIPBLAS_OP_N` layout.
- **`ALMOND_MISTRAL_STRIDED_WMMA=1`** (zero quality loss): sorts active prefill experts by pair count `cc` and replaces the serial `hipblasGemmEx` loop inside `launch_mxfp4_moe_vram_soa_wmma` with `hipblasGemmStridedBatchedEx` (up to 16 experts/call) + 3D-grid `k_gather_bf16_strided` / `k_scatter_add_bf16_strided` (no padding corruption).
- **`ALMOND_MISTRAL_Q8_SDOT4=1`** (`+0.014`–`+0.017` PPL, opt-in): quantizes `X` to `Q8_0` (`k_quant_f32_to_q8_soa`) and runs RDNA3 `fast_sdot4` (`k_gemv_q8_0_soa_sudot4_exact<1..4>`, `k_gemv_q8_0_soa_sudot4_batched<8>`) for `Q8_0` SoA dense linears and `output.weight`.
- **`ALMOND_MISTRAL_Q8_FAST=1`** (zero quality loss, opt-in): keeps `X` in exact FP32, factors `d` out of the 16-elem dot product, and uses `R=2, NW=8` for `N >= 32768` (`output.weight`) and `R=1, NW=4` below (`microbench T=3`: `lm_head` `1.171 -> 0.960 ms`, `730.4 -> 891.5 GB/s`, `-18.0%`).
- **`ALMOND_MISTRAL_FUSE=1`** (zero quality loss, opt-in, `-145` launches/step): fuses GDP `wqkv+wgate+ssm_alpha+ssm_beta` (`launch_gdp_proj_fused`), Sparse MQA `wq+wk+wv` (`launch_qkv_fused`), and `ffn_up(+shexp)+clamped_relu2` (`launch_linear_relu2_fused`) for `T=1..4` with exact FP32 `X`. On `24,16` (`PROF=1`, `1K` warm, `drafts 66/155`): `sparse` `161.4 -> 155.2 ms` (`-3.8%`), `shexp` `263.0 -> 256.0 ms` (`-2.7%`), `dense` `63.8 -> 62.5 ms` (`-2.0%`), `post` `208.7 -> 205.8 ms` (`-1.4%`), `PROF=1` `tg` `43.41 -> 44.19 tok/s` (`+1.8%`); non-`PROF` `spec=0` `48.06 -> 48.67 tok/s` (`+1.2%`), `spec=2` `1K` `62.52 tok/s` / `4K` `61.54 tok/s`, **PPL `7.0151`** (`4,088` tok).

| Config | PPL (`4,088` tok) | `1K` warm (`pp / tg`) | `4K` warm (`pp / tg`) | `16K` cold `pp` |
|---|---:|---:|---:|---:|
| Baseline (`0 / 0 / 0`) | `7.0223` (`31.6 s`) | `932.2 / 54.89` (`66/155`) | `1,304.2 / 55.09` (`74/180`) | — |
| `COL_DOWN=1` | `7.0226` (`29.3 s`) | `907.9 / 61.86` (`66/155`) | `1,293.8 / 60.22` (`74/180`) | `1,174.9` |
| **`COL_DOWN=1 STRIDED_WMMA=1`** | **`7.0226`** (`+0.0003`) | **`1,075.1 / 61.74`** (`66/155`) | **`1,348.5 / 62.42`** (`78/183`) | **`1,222.0`** |
| `COL_DOWN=1 STRIDED_WMMA=1 Q8_FAST=1` | **`7.0213`** (`-0.0010`) | `1,078.4 / 61.29` (`66/155`) | `1,358.0 / 61.11` (`74/180`) | — |
| `Q8_SDOT4=1` | `7.0391` (`29.0 s`) | `932.5 / 57.21` (`66/155`) | — | — |
| `COL_DOWN=1 STRIDED_WMMA=1 Q8_SDOT4=1` | `7.0359` (`+0.0136`) | `1,077.5 / 62.09–63.68` | `1,331.5 / 64.02–67.55` | — |

Isolated `ALMOND_MISTRAL_PROF=1` deltas (`1K` warm): `COL_DOWN=1` cut `moe.mxfp4` decode `731.4 -> 488.3–516.0 ms` (`-29%..-33%`); `STRIDED_WMMA=1` cut `moe.mxfp4` prompt `590.9 -> 402.1 ms` (`-31.9%`); `Q8_FAST=1` cut `head` `136.1 -> 120.8 ms` (`-11.2%`) with zero regression on smaller matrices; `Q8_SDOT4=1` cut `head` `135.9 -> 94.3 ms` (`-30.6%`), `gdp_lin` `533.2 -> 485.2 ms` (`-9.0%`), and `dense` `63.4 -> 54.9 ms` (`-13.4%`). On unseen `OPTIMIZATION_PLAYBOOK.md` (`1K`) calibrated from a disjoint `16K`-token profile, `ALMOND_MISTRAL_GLOBAL_PROF=1` raised VRAM expert hits from `86.2%` to `99.53%` (`cpu_w` `529.2 -> 32.6 ms`, `PROF=1` decode `39.93 -> 51.54 tok/s`); non-`PROF` `tg` stayed `~61.7 tok/s` because CPU MoE was already overlapped with GPU execution.

### Split, Spec, and Negative Experiments (`COL_DOWN=1 STRIDED_WMMA=1 Q8_FAST=1`, `1K` warm, non-`PROF`)

| Setup | Load | VRAM / CPU experts | `pp` (tok/s) | `tg` (tok/s) | `drafts` |
|---|---:|---:|---:|---:|---:|
| `1-GPU` (Card 0), `spec=2` | `6.7 s` | `5,338 / 9,510` | `790.3` | `48.81` | `67/153` |
| `2-GPU 22,18`, `spec=0` / `1` / `2` / `3` / `4` | `21.4–21.7 s` | `12,729 / 2,119` | `1,063–1,096` | `46.66 / 59.42 / 62.85 / 54.17 / 46.04` | `0 / 58/123 / 67/156 / 68/204 / 68/249` |
| **`2-GPU 24,16`, `spec=2`** | **`20.8 s`** | **`12,511 / 2,337`** (`0` CPU on Card 1) | **`1,112.6`** (`1,362.4` 4K) | **`63.04`** (`61.87–70.14` 4K) | `66/155` |
| `2-GPU 26,14`, `spec=2` | `19.2 s` | `11,415 / 3,433` (`0` CPU on Card 1) | `1,101.8` | `62.46` | `67/150` |

Discarded after measurement (not merged):
- `MXFP4_GROUPED=1` (host bucketing for `T=2..4` verify): `62.85 -> 51.06 tok/s` (`-18.8%`) due to `ev_d2h` + 5× DMA round-trips per layer outweighing occasional expert collisions across 512 experts.
- `hipGraph` capture of GPU-only GDP+MoE segments on ROCm 10.2 / `gfx1100`: `48.52 -> 41.34 tok/s` (`spec=0`), `63.04 -> 53.97 tok/s` (`spec=2` 1K), `61.87 -> 52.76 tok/s` (`spec=2` 4K), `63.31 -> 55.07 tok/s` (`GLOBAL_PROF=1`) — `-13%..-15%` regression from serialized graph execution.

## Architecture Notes

- 40 hybrid layers (32 GDP P=3 Householder recurrent layers with fused `wq+wk+wv` `[16896, 3072]` + 8 Sparse MQA DSA top-2048 layers with Lightning Indexer and exact parallelized 4-pass MSB radix top-k), 3-stream HyperConnections, 28 Latent-Shortcut MXFP4 MoE layers (`512` experts, top-10, `latent=768`, `exp_ff=4096`, `max(16*tanh(x/16), 0)^2`), 4 dense FFN layers, 8 no-FFN layers, plus `blk.40` MTP.
- Tokenizer and wire protocol (`[THINK]...[/THINK]`, `[TOOL_CALLS]NAME[ARGS]{...}`, `</s>`, `[IMG]`/`[IMG_BREAK]`/`[IMG_END]`) handled by `tools/mistral/serve/serve_mistral.py`, including OpenAI `tools` wrapping and `id`/`tool_call_id` normalization for the Jinja chat template.

---

# Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`)

Shares the exact native `nemochonk` path inside `build-hip-fused/almond-engine` (`--mistral`, `src/mistral/`), generalized for Flash's larger geometry, mixed quantizations, embedded MTP block (`blk.52`), and `BF16` 1D norms (widened to `F32` at load in both trunk and `mmproj`).

## Configuration (`local/mistral-flash-local.json`)

- **Model**: `antirez/mistral-5-flash-gguf` `NemoChonk-Flash-422B-A24B-Preview-IQ2_XXS.gguf` (`116.16 GiB`, 52 trunk layers + embedded `blk.52` MTP, `d=5632`, `moe_latent=1536`, `exp_ff=7168`, `512` experts top-10, 40 GDP `H=40` `C=28160` + 12 Sparse MQA `32Q/1KV/256D` `IH=8` top-2048 layers, `36` `IQ2_XXS` MoE layers `97.45 GiB` + 4 `Q6_K` dense FFN layers `F=22528` + `IQ4_NL` GDP attn + `Q6_K` `output.weight` + `BF16` `token_embd`/`ssm_alpha`/`ssm_beta`/router/indexer/norms, `router_bias_space=logit`).
- **MTP drafter**: embedded `blk.52` (`MXFP4` experts `5.58 GiB`, `BF16` dense `0.50 GiB`, no `ffn_pre_exp_norm.weight` -> falls back to `ffn_norm.weight`), `--spec-steps 1`, `ALMOND_MISTRAL_MTP_WEIGHT=0.5` (includes `blk.52` in Card 1's global hit ranking at 0.5x weight, placing the top **`76` hottest MTP experts** in VRAM = `49.2%` MTP hit rate while keeping `2,750` hot trunk `IQ2_XXS` experts on Card 1; `ALMOND_MISTRAL_MTP_CPU=1` kept as fallback when `GLOBAL_PROF` is off).
- **Vision**: `models/mistral-5-flash-iq2/mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf` (`3.16 GiB`, 30L Pixtral ViT `2048 -> 5632`, `BF16` norms widened to `F32`, CPU 12T, zero VRAM cost).
- **Context & KV**: `--ctx 262144` with full 256K `q8_0` KV cache resident in VRAM (`1.86 GiB` across 12 Sparse MQA + 1 MTP layers).
- **Balanced placement + global expert profile**: `--layer-split 27,25 --reserve-gb 0.25 --ubatch 8192 --threads 12 --spec-steps 1 --expert-profile local/mistral-flash-profile.bin`, `ALMOND_MISTRAL_GLOBAL_PROF=1`:
  - Card 0 (18 MoE layers): **3,213 VRAM + 6,003 CPU experts** (`avail 16.99 GiB`).
  - Card 1 (18 trunk + 1 MTP MoE layers): **2,906 VRAM + 6,822 CPU experts** (`avail 15.37 GiB`).
  - Total: **6,119 VRAM experts (32.3%) + 12,825 CPU experts (67.7%)**, ready in **`~19.3 s`**.
  - Cross-layer greedy-hit assignment (`ALMOND_MISTRAL_GLOBAL_PROF=1`) outperforms equal-per-layer allocation on unseen text (`+6,259` VRAM hits).
  - Diverse calibration profile `local/mistral-flash-profile.bin` (`11,839` tokens spanning `AGENTS.md`, `README.md`, C++/Python code, Italian/English prose, tool JSON; gitignored under `/local/*.bin`).

## Kernel Optimizations (Zero Quality Loss)

- **GPU `IQ2_XXS`**: aligned SoA (`8x uint2` `qs` + `uint16_t` `d`), branchless `iq2xxs_signed_pair()` + RDNA3 hardware **`__builtin_amdgcn_sudot4`** (`v_dot4_i32_iu8`) on quantized `q8` activations.
  - `up` (`latent=1536`, `nb=6`): **16 lanes/row, 2 rows/warp** (`k_iq2xxs_up_soa`, `k_iq2xxs_up_soa_grouped8`) eliminates the 50% idle half-warp on iteration 2 (`0.242 -> 0.163 ms`, `470 -> 698 GB/s`, `-32.6%` decode; grouped `cnt=1/4/8`: `-30.3% / -28.9% / -31.1%`).
  - `down` (`exp_ff=7168`, `nb=28`): 2 KB `__shared__ uint2 s_grid[256]` (+ 8 warps/block for `grouped8`): `0.143 -> 0.136 ms` (`793 -> 838 GB/s`, `-4.9%` decode; grouped `-2.5%..-3.9%`).
- **GPU `IQ4_NL` & `Q6_K`**: `v_perm_b32` codebook decode (`IQ4_NL`) + exact bytewise `q6 - 32` (`Q6_K`) using **`sudot4`** for `T <= 8`, GPU dequant-to-`BF16` + `hipblasGemmEx` WMMA for `T > 8`.
  - **`IQ4_NL` 16B-aligned SoA (`uint4` coalesced, single allocation, 0 extra VRAM)**: repacks all 40 GDP layers (`wqkv`, `wgate`, `wo`, `4.22 GiB`) at load into 16B-aligned `uint4` `qs` + `uint16_t` `d`; `k_gemv_iq4_nl_soa_u4_exact<1..4>` uses 16 lanes/row (100% lane utilization for `K=5632` `nb=176` and `K=2560` `nb=80`) with `int4` q8 activation loads (`k_dequant_iq4_nl_soa_to_bf16` for prefill).
  - **`Q6_K` 16B-aligned SoA (`uint4` coalesced, single allocation, 0 extra VRAM)**: splits each 210 B block at load into `128 B ql / 64 B qh / 16 B sc / 2 B d` inside one `hipMalloc` (keeps all `6,119` VRAM experts on Flash and `12,849` on Nano); `k_gemv_q6_K_soa_u4_exact<1..4>` processes 4 blocks/warp with coalesced `uint4`/`int4` loads (`k_gemv_q6_K_soa_u4_16l<1..4>` with 16 lanes/row for `K=1536` `nb=6` `ffn_latent_up` at 100% lane utilization; `k_dequant_q6_K_soa_to_bf16` for prefill). Cold-VRAM RX 7900 XTX (`20x 33.1 MB`, `K=5632, N=7168, T=4`): `0.131 -> 0.089 ->` **`0.043 ms/mat`** (`252.6 -> 371.1 ->` **`763.6 GB/s`**, **`2.07x`** vs AoS 2-block, **`3.05x`** vs original).
  - Profiled `m_prose.i32` (`ALMOND_MISTRAL_PROF=1`, 32/32 greedy parity vs initial baseline): `shexp` `1,093.8 -> 577.1 -> 470.4 ms`, `dense` `316.3 -> 156.0 -> 109.5 ms`, `head` `385.1 -> 215.7 -> 135.4 ms`, `sparse` `714.2 -> 498.0 -> 374.9 ms`, `gdp_lin` `1,031.8 -> 786.3 ms`, `moe.post` `460.3 -> 295.5 ms`.
- **Pre-attention MoE pre-dispatch + 100% async `CpuMoePool`**: because Nemochonk's routed MoE reads pre-attention `shortcut` on all 36 trunk MoE layers and MTP `blk.52`, `moe_prepare_gpu()` enqueues `router + topk + latent_down + async D2H + ev_d2h` *before* GDP / SparseMQA; while the GPU runs GDP / SparseMQA + shared expert, `CpuMoePool::launch()` returns asynchronously (`seq_cst` deadlock-free wakeups + intra-worker spin barrier between `up` and `down`) so all 12 physical CPU cores overlap completely with attention and GPU MoE.
  - Decode CPU MoE now groups duplicate experts across speculative verify tokens (`T=2..6`) reading DDR5 weights once per unique expert, fuses AVX-512 `q8` quantization directly inside `up`'s 64-row L1 chunks (zero `hidden_buf_` RAM traffic, zero single-threaded quant), and uses `template <CNT>` AVX-512 for MTP `MXFP4`.
  - GPU `IQ2_XXS` grouped kernels now run for any `T >= 2` (compacted `0..n_vram_pairs-1` skips CPU pairs in `k_quant_f32_to_q8_soa`, specialized `MAX_C=2/4/8`, 8 warps/block + 2 KB LDS `s_grid` + 128-bit `int4` activation loads, pinned host group staging).
  - **SparseMQA 4-head LDS sharing**: `k_sparse_mqa_splitk` runs 4 warps/block (4 Q heads) cooperatively loading each `Q8_0` K/V row once into LDS (`4x` less KV cache VRAM traffic).
- **Zero-copy `run_moe` post**: `ffn_latent_up` writes directly into `out_ffn` (removes 37 D2D `hipMemcpyAsync` copies/step).
- **CPU AVX-512 VNNI `IQ2_XXS`**: `-mf16c` hardware `vcvtph2ps`, physical-core pinning (1 thread per physical core via `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`), zero-table branchless even-parity sign bitmask (`iq2xxs_sign_mask_u64`, `max_err = 0.0`), compile-time `template <CNT>` (`1..8`), 256 B-stride full-row prefetch (`_MM_HINT_T0`), fine-grained row-parallel below `24` expert groups. Microbench on Ryzen 9 9900X 12T (vs `59-61 GB/s` DDR5 roof): `c=1` `56.1 -> 60.5 GB/s`, `c=2` `34.3 -> 59.5 GB/s` (`+73.5%`), `c=4` `33.1 -> 55.2 GB/s` (`+66.8%`).
- **Adaptive VRAM expert promotion (`ALMOND_MISTRAL_ADAPT=1`)**: enabled in `local/mistral-flash-local.json`; promotes hottest CPU `IQ2_XXS` experts into coldest VRAM slots between prompt and decode (and every `1,024` prompt tokens) with decayed hit counts, asymmetric caps (`12`/layer on Card 0 x16, `4`/layer on Card 1 x2), and double-buffered pinned ping-pong H2D transfers running in parallel across both GPUs (zero quality loss).
- **Persistent live expert profile (`expert_profile_save`)**: `local/mistral-flash-local.json` sets `"expert_profile_save": "local/mistral-flash-profile-live.bin"` and `"expert_profile_save_every": 5` (atomic `.tmp` + `rename`, merges onto loaded `MEXP` hits instead of overwriting, `serve/server.py` `profile_shape()` recognizes `MEXP`). Restart test (`1,024`-tok `m_code.i32` -> `64` tok, `spec=1`, `MTP_TAIL=1`, `ADAPT=1`): Run 1 `165.2 pp / 22.24 tg` (`4,387,080 -> 4,804,260` hits) -> Run 2 restart **`202.7 pp / 24.97 tg`** (**`+22.7% pp / +12.3% tg`**, `4,804,260 -> 5,221,440` hits, identical `28/91` drafts).

## Quality Verification (`docs/OPTIMIZATION_PLAYBOOK.md`, `q8_0` KV)

| Configuration | Tokens | PPL | Time | Notes |
|---|---:|---:|---:|---|
| Initial F32 `IQ2_XXS`/`IQ4_NL`/`Q6_K` | 511 / 4,088 | 9.2414 / **6.5854** | 255.0 s | vs Nano `UD-Q4_K_XL` `7.0325` (`-0.447`, `-6.4%`) |
| `sudot4` `IQ2_XXS`/`IQ4_NL` + `F16C` CPU | 511 / 4,088 | 9.2046 / **6.5826** | 120.8 s | `-0.0028` vs F32, `2.11x` faster |
| + `Q6_K` `sudot4` + `dot1_opt2`/`dot8_opt2` | 511 / 4,088 | 9.2431 / **6.5917** | 90.7 s | `+0.006` (`+0.09%`), `2.81x` faster |
| + CPU pin/parity/template + GPU 16L `up` / LDS `down` | 511 / 4,088 | 9.2606 / **6.5777** | **87.7 s** | `-0.014` vs prev, `2.91x` faster than F32 |
| + `Q6_K` 32L 2-block + zero-copy `post` | 511 / 4,088 | 9.1879 / **6.5712** | 87.7 s | 32/32 greedy parity |
| + **`Q6_K` 16B SoA (single-alloc)** | 511 / 4,088 | 9.1918 / `6.5693` | `83.6 s` | `3.05x` faster than F32 |
| + **Pre-dispatch MoE + `IQ4_NL` SoA + async CPU + SparseMQA LDS** | 511 / 4,088 | 9.2408 / **`6.5885`** | **`65.4 s`** | **`3.90x`** faster than F32, zero quality loss |

## Measured Throughput (`--bench 128`, `1,024`-tok prompt, 256K ctx)

| Step | Prompt (tok/s) | Decode (tok/s) | VRAM Hits | Notes |
|---|---:|---:|---:|---|
| Baseline (no profile, F32 kernels) | `44.9` | `7.32` | `30.2%` | `cpu_w` 84% of prompt, 59% of decode |
| + `--expert-profile` (in-domain oracle) | `123.0` | `13.83` | `82.1%` | `2.74x` pp / `1.89x` tg |
| + `sudot4` `IQ2_XXS`/`IQ4_NL` + `-mf16c` | `127.5` | `14.67` | `82.2%` | `gdp_lin` decode `1566 -> 985 ms` |
| + AVX-512 `opt2` (`47.4 GB/s`) | `189.5` | `~15.5` | `82.4%` | `cpu_w` prompt `4216 -> 2093 ms` |
| + `Q6_K` `sudot4` + row-parallel `< 24` | `194.0` | `19.82` | `82.1%` | 32/32 greedy parity |
| + `MTP_CPU=1` (`27,25`, `spec=3`, oracle) | `195.4` | `21.39` | `84.4%` | `75/188` drafts accepted (`39.9%`) |
| Diverse profile, **unseen** text, equal-per-layer | `143.4` | `15.11–16.56` | `72.0%` | held-out `OPTIMIZATION_PLAYBOOK.md` |
| Diverse profile, **unseen** text, **`GLOBAL_PROF=1`** | `146.4` | `17.50` | `73.3%` | `+6,259` VRAM hits |
| + CPU/GPU `IQ2_XXS` opts (`ADAPT=0`, unseen prose) | `159.0` | `17.01` | `73.1%` | `ALMOND_MISTRAL_PROF=1`: `10.97 -> 13.04` (`+18.9%`) |
| + `ADAPT=1` (unseen prose rep 1/2, `spec=3`) | `146.6 / 168.7` | `18.90 / 21.77` | `73.8% / 78.3%` | `+18.6%` rep 1 / `+28.0%` rep 2 decode |
| + `Q6_K` 2-block + zero-copy `post` (`spec=3`, prose / code) | `168.8 / 205.1` | `18.14 / 19.61–21.29` | `77.9% / 85.3%` | `ALMOND_MISTRAL_PROF=1`: `10.97 -> 13.88` (**`+26.5%`**) |
| + **`--spec-steps 2`** (unseen prose rep 1/2) | `140.2 / `**`168.6`** | **`19.45 / 20.21`** | `73.8% / 78.0%` | **`+7.6% / +11.4%`** vs `spec=3` |
| + `--spec-steps 2` (code rep 1/2) | `173.6 / 209.8` | `24.74 / 21.90` | `81.4% / 85.5%` | pre-SoA |
| + **Pre-dispatch + `IQ4_NL`/`Q6_K` SoA + `MTP_WEIGHT=0.5`** (`spec=1`, prose rep 1/2) | **`190.4 / 226.3`** | **`31.20 / 31.28`** | `74.6% / 79.1%` | **`+24.5% / +23.2%` pp, `+41.2% / +30.1%` tg** vs pre-opt baseline |
| + **Pre-dispatch + `IQ4_NL`/`Q6_K` SoA + `MTP_WEIGHT=0.5`** (`spec=1`, code rep 1/2) | **`209.8 / 285.0`** | **`27.54 / 31.41`** | `82.5% / 86.8%` | **`+35.8%` pp, `+43.4%` tg** on rep 2 |

### Live Server Smoke Test (`serve_mistral.py`, `local/mistral-flash-local.json`)

- Ready in `20.0 s` (`mistral-5-flash`, `262144` ctx, text + image modalities).
- Text (`temp=0`, `low`): `"La capitale d’Italia è Roma."` (`2.82 s`).
- Vision (`224x224` yellow square on blue background): `"A yellow square centered on a blue background."` (`18.07 s`).
- Multi-turn (`temp=0`, `low`): `"Parigi"` (`6.69 s`).

### Live `--serve` Tuning (`2,803`-tok prompt, `--mmproj`, `temp=1.0`, `top_p=1.0`, `min_p=0.005`, `seed=42`, `ADAPT=1`)

- Intra-prompt `ADAPT` promotes hot experts every `1,024` tokens during long prompts (not only at prompt end); `ALMOND_MISTRAL_MTP_TAIL=1` skips bulk intermediate prompt MTP catch-up and warms only the final `ubatch` (strictly zero quality loss; draft tokens are still verified by the full 52-layer trunk).

| Config | Turn 1 `pp / tg` (`tot`) | Turn 2 `pp / tg` (`tot`) | Drafts T1 / T2 |
|---|---:|---:|---:|
| `spec=2` (end-only adapt, prev default) | `200.3 / 20.19` (`26.63 s`) | `213.2 / 21.37` (`25.08 s`) | `116/367` / `123/330` |
| `spec=1` + intra-prompt adapt (`MTP_TAIL=0`) | `198.9 / 21.81` (`25.78 s`) | `217.9 / `**`22.42`** (`24.24 s`) | `111/305` / `104/315` |
| `spec=1` + intra-prompt adapt + `MTP_TAIL=1` | `222.7 / 22.08` (`24.14 s`) | `254.2 / 20.63` (`23.39 s`) | `110/289` / `94/281` |
| + `Q6_K` 16B SoA (prev active) | `228.5 / 22.25` (`23.73 s`) | `255.5 / 23.13` (`22.00 s`) | `86/293` / `98/347` |
| + **Pre-dispatch + `IQ4_NL` SoA + async CPU (`MTP_CPU=1`, `spec=1`)** | `268.7 / 25.47` (`20.44 s`) | **`313.1`** `/ 25.31` (`19.03 s`) | `100/288` / `81/270` |
| + **Same + `ALMOND_MISTRAL_MTP_WEIGHT=0.5` (`mtp_vram=76`, active)** | **`258.8 / 29.94` (`19.35 s`)** | **`300.3 / 26.41` (`18.99 s`)** | `132/343` / `104/335` |
| + Same + `ALMOND_MISTRAL_MTP_WEIGHT=1.0` (`mtp_vram=181`, `spec=1`) | `171.9* / 26.10` (`26.07 s`) | `298.7 / `**`30.92` (`17.63 s`)** | `101/266` / `130/278` |
| `spec=0` + intra-prompt adapt (no MTP, pre-SoA) | `227.4 / 21.34` (`24.27 s`) | `257.6 / 21.68` (`22.64 s`) | — |

## Prefill Overhaul (`ubatch=8192`, Zen 5 AVX-512 BF16, Batched GPU WMMA, Page-Cache Tuning)

- **Page-cache tuning** (`src/mistral/mistral_engine.cpp`, models `>= 80 GiB`): drops inner pages of VRAM-resident experts via `madvise(MADV_DONTNEED)` (`30.9–32.0 GiB` freed so remaining `~84 GiB` fits in RAM with zero thrashing) and warms CPU-resident expert ranges synchronously in 8 threads via buffered `pread()` (`4 MiB` bounce buffers, opt-out `ALMOND_MISTRAL_ASYNC_PREFETCH=1`): `72.10 GiB` (`7,948` runs) warmed in `3.8 s` (`20.4 GB/s`, `24.8 s` total load; eliminates the `85.4 s` / `48 tok/s` cold first-prompt stall).
- **Dynamic `MAX_UBATCH=8192` (`WORK_UBATCH=256`)** (`src/mistral/mistral_engine.cpp`): non-MoE GPU scratch stays at `256` tokens; MoE / GDP-BF16 / pinned buffers scale strictly to `--ubatch` (zero extra VRAM for Mistral 5 Nano at `--ubatch 256`). Cuts DDR5 expert reads and CPU/GDP dequant by `4x` vs `2048` and `32x` vs `256`.
- **GDP dequant-once-per-ubatch** (`wgate`, `wqkv`, `wo` dequantized once to BF16 per ubatch instead of `T/256` times).
- **Zen 5 AVX-512 BF16 CPU `IQ2_XXS` GEMM** (`src/mistral/mistral_cpu_moe.cpp`, auto-detected `-mavx512bf16`, opt-out `ALMOND_MISTRAL_CPU_NO_BF16=1`): `kGridF32` LUT dequant, templated `4x(1..6)` `_mm512_dpbf16_ps` register tile (full-`K` register accumulation for `up`, `xpack` for `cnt_all >= 18`), plus parallel AVX-512 `partial_out_` reduction in `run_range()`.
- **Batched GPU `IQ2_XXS` BF16 WMMA** (`src/mistral/mistral_kernels.cu`, `T >= 512`, opt-out `ALMOND_MISTRAL_NO_WMMA_MOE=1`, `ALMOND_MISTRAL_NO_BATCH_WMMA=1`): reuses `sc.q8_deq` (0 extra VRAM) and batch-dequantizes up to `B=10` VRAM experts per launch (`moe.mxfp4` `2,723 -> 2,093 ms`, `-23.1%`).
- **`local/mistral-flash-local.json`**: updated `--ubatch` from `1024` to `8192` (`5,777` VRAM + `13,167` CPU experts; `16.28 / 14.66 GiB` avail, `-203` experts vs `ubatch=2048`).

### Disk Check (`tools/disk/model_read_check.py check`, O_DIRECT)

- `NemoChonk-Flash-422B-A24B-Preview-IQ2_XXS.gguf` (`124.7 GB`): `11.43 GB/s` (`min 9.83, max 12.52`, `ok`).
- `mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf` (`3.4 GB`): `12.44 GB/s` (`min 11.75, max 12.75`, `ok`).

### Prefill Quality Verification (`m_ppl_pb.i32`, 4,088 scored tokens, `ALMOND_MISTRAL_PPL_UB`)

| Config | PPL | Time | Notes |
|---|---:|---:|---|
| `ub=64`, `NO_BF16 NO_WMMA` (reference) | `6.5854` | `69.6 s` | matches F32 ref `6.5854` |
| `ub=256`, `CPU_BF16` only | **`6.5810`** | **`43.7 s`** | `-0.0044` PPL (`1.59x` faster) |
| `ub=256`, `GPU_WMMA` only | **`6.5802`** | `55.6 s` | `-0.0052` PPL (`1.25x` faster) |
| `ub=256`, both active | `6.5978` | `54.3 s` | `+0.0124` (`+0.19%`); `use_wmma` raised to `T >= 512` |

### Measured Prefill Throughput (`m_ppl_pb.i32` / `m_prose.i32`, `build-hip-fused/almond-engine`)

| Prompt | Config | Prompt (ms / tok/s) | Decode (tok/s) | Notes |
|---|---|---:|---:|---|
| `4,096` tok | `ubatch=256` (pre-overhaul, warm rep 2) | `19,277.1 ms` / `212.5` | `25.54` | cold rep 1: `79.2 s` (`51.7 tok/s`) |
| `4,096` tok | `ubatch=1024` (old `4x5`, `ADAPT=1`) | `10,970.3 ms` / `373.4` | `32.11` | `+75.7%` vs `256` |
| `4,096` tok | `ubatch=2048` (old `4x5`, `ADAPT=0`) | `9,714.7 ms` / `421.6` | `31.19` | `NO_BF16 NO_WMMA`: `16,553 ms` (`247.4`) |
| `4,096` tok | `ubatch=2048` (new `4x6` + batched WMMA, `ADAPT=0`) | `9,022.7 ms` / `454.0` | `31.21` | `-692 ms` (`+7.7%`) vs old `2048` |
| `4,096` tok | `ubatch=4096` (new `4x6` + batched WMMA, `ADAPT=0`) | **`7,975.2 ms` / `513.6`** | `23.97` | **`2.42x`** vs `ubatch=256` |
| `1,024` tok (`m_prose.i32`) | `ubatch=8192` (`ADAPT=1`, rep 1 / 2) | **`307.8 / 376.9`** | **`30.44 / 32.45`** | vs `190.4 / 226.3` pre-overhaul (`+61.7% / +66.5%` pp) |
| `16,384` tok | `ubatch=4096` (`ADAPT=0`) | `44,218.3 ms` / `370.5` | `33.77` | `8/8` greedy parity with `8192` |
| `16,384` tok | `ubatch=8192` (`ADAPT=0`) | `33,579.4 ms` / `487.9` | `34.89` | `-10.64 s` (`+31.7%`) vs `4096` |
| `16,384` tok | `ubatch=8192` (`ADAPT=1`) | **`33,290.8 ms` / `492.1`** | **`39.31`** | `drafts 7/10` |
| `4,096` tok | `ubatch=8192` + sync `pread` (`ADAPT=1`, rep 1 / 2) | **`9,770 / 7,536 ms` (`419.2 / 543.5`)** | `30.42 / 22.73` | warmed `72.10 GiB` in `3.8 s` (`20.4 GB/s`), 32/32 `ids:` parity |
| `32,768` tok | `ubatch=8192` (`ADAPT=1`) | **`64,740.7 ms` / `506.1`** | **`43.66`** | `drafts 47/80`, `78.0%` VRAM hits (`2.88x` vs live warm `176 tok/s`) |

## Mistral 5 Nano Prefill Overhaul (`MXFP4` GPU WMMA + CPU AVX-512 BF16 + `ubatch=4096`)

- **GPU `MXFP4` batched BF16 WMMA** (`src/mistral/mistral_kernels.cu`, `k_dequant_mxfp4_soa_batch_to_bf16` + `launch_mxfp4_moe_vram_soa_wmma`, `T >= 512`, `B <= 16`, reuses `sc.q8_deq`, 0 extra VRAM, E2M1 exact in BF16): `moe.mxfp4` `2,954.1 -> 1,329.7 ms` (`-55.0%`).
- **CPU `MXFP4` AVX-512 BF16** (`src/mistral/mistral_cpu_moe.cpp`, `mxfp4_bf16_gemm_avx512`, in-register `_mm512_permutexvar_ps` LUT, `4x(1..6)` `_mm512_dpbf16_ps`): `moe.cpu_w` `3,631.3 -> 276.4 ms` (`13.1x` faster!).
- **`local/mistral-nano-local.json`**: updated `--ubatch` `256 -> 4096` and enabled `ALMOND_MISTRAL_MTP_TAIL=1` (`mtp` prompt `258.9 -> 13.5 ms`).
- **PPL** (`m_ppl_pb.i32`, 4,088 scored tokens): `ub=64` (`NO_BF16 NO_WMMA` ref) `7.0269` (`28.3 s`) vs `ub=256` (`MXFP4 CPU BF16`) **`7.0279`** (`+0.0010` / `+0.014%`, `19.5 s`, `1.45x` faster).

| Prompt | Config | Prompt (ms / tok/s) | Decode (tok/s) | Notes |
|---|---|---:|---:|---|
| `4,096` tok | `ubatch=256` (baseline, rep 2) | `7,207.8 ms` / `568.3` | `54.61` | cold rep 1: `15,361 ms` (`266.7 tok/s`) |
| `4,096` tok | `ubatch=1024` (pre-WMMA/BF16, rep 2) | `6,490.8 ms` / `631.0` | `58.24` | `-26` VRAM experts |
| `4,096` tok | `ubatch=2048` (pre-WMMA/BF16, rep 2) | `6,417.6 ms` / `638.2` | `57.99` | `-54` VRAM experts |
| `4,096` tok | `ubatch=2048` + `MXFP4` GPU WMMA + `MTP_TAIL=1` | `5,612.0 ms` / `729.9` | `54.45` | `cpu_w` `3,631 ms` bottleneck |
| `4,096` tok | `ubatch=2048` + `MXFP4` GPU+CPU BF16 + `MTP_TAIL=1` | `3,562.3 ms` / `1,149.8` | `55.66` | **`2.02x`** vs `256`, 32/32 `ids:` parity |
| `4,096` tok | `ubatch=4096` + `MXFP4` GPU+CPU BF16 + `MTP_TAIL=1` | **`3,152.1 ms` / `1,299.5`** | `50.55` | **`2.29x`** vs `256`, 32/32 `ids:` parity |
| `16,384` tok | `ubatch=2048` + `MTP_TAIL=1` (`ADAPT=0 / 1`) | `15,578 / 15,587 ms` / `1,051.7` | `74.81 / 74.38` | `drafts 45/78` |
| `16,384` tok | `ubatch=4096` + `MTP_TAIL=1` (`ADAPT=1`) | **`13,762.2 ms` / `1,190.5`** | **`74.79`** | **`+13.2%`** vs `2048`, 32/32 `ids:` parity |

## Disk Session Persistence (`SAVE` / `RESTORE`) & `min_p` A/B (2026-12-22)

- **Disk `SAVE` / `RESTORE` (`src/mistral/mistral_engine.cpp`, `tools/mistral/serve/serve_mistral.py`, `conversation_dir` 16 GiB on both Nano and Flash)**:
  - Tested live on `mistral-5-flash` (`IQ2_XXS`, 256K ctx, `spec=1`): `SAVED 31` (`66,241,948 B`) in `28.9 ms`, `CONVCLEAR`, `RESTORED 31` in `18.4 ms`, `RESUME 31`, prompt `701.6 -> 91.6 ms` (`7.66x`), **8/8 exact greedy token parity** and identical `4/4` drafts accepted.
- **`min_p` A/B on `mistral-5-flash`** (`temp=1.0`, `top_p=1.0`, `seed=42`, `reasoning_effort="low"`, 12 stratified tasks/suite from `local/bench/data/`):

| `min_p` | `bfcl` | `humaneval+` | `ifeval` | Total | Tokens | Truncated | `bad_json` / `loops` | Time |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.005` | 11/12 (`91.7%`) | 11/12 (`91.7%`) | **9/12** (`75.0%`) | **31/36** (`86.1%`) | `13,027` | `2` | `0 / 0` | `503.8 s` |
| `0.02` | 11/12 (`91.7%`) | 11/12 (`91.7%`) | **9/12** (`75.0%`) | **31/36** (`86.1%`) | `12,952` | `1` | `0 / 0` | `459.8 s` |
| **`0.05`** (default) | 11/12 (`91.7%`) | 11/12 (`91.7%`) | 8/12 (`66.7%`) | 30/36 (`83.3%`) | `13,637` | `3` | `0 / 0` | `482.3 s` |

  - `0.005` (official NemoChonk value) and `0.02` tie at `31/36` (`86.1%`); `0.05` dropped 1 `ifeval` task with more tokens and truncations (`3`).
  - Zero malformed tool calls and zero loops on all three values at short context, confirming the earlier loops/echoes came from very long `IQ2_XXS` context (`159K–227K`) + the fixed `MistralRewriter` / missing `[TOOL_RESULTS]` stop IDs.
  - **Switched default to `min_p: 0.05` on both Nano and Flash (2026-12-22)**: at long context (`111,737` tokens on `mistral-5-nano`), `0.005` let a cross-lingual synonym leak into Italian (`"Non ho执行ato il push."`). This matches `antirez/ds4` (`DS4_DEFAULT_MIN_P 0.05f`, `docs/MODELS.md`: *"cuts down on stray words in other languages, especially in long replies"*). Override per session with `/set min_p 0.005` if needed.

## Vectorized Prefill & Direct BF16 GDP GEMMs (`ALMOND_MISTRAL_VEC_PREFILL=1`, 2026-12-31)

- Opt-in flag `ALMOND_MISTRAL_VEC_PREFILL=1` (`src/mistral/mistral_kernels.cuh`, `src/mistral/mistral_kernels.cu`, `src/mistral/mistral_engine.cpp`), enabled in `local/mistral-nano-local.json` after GPU verification on `2× RX 7900 XTX` (`--layer-split 24,16 --ubatch 4096 --spec-steps 2`, with `MTP_TAIL=1 COL_DOWN=1 STRIDED_WMMA=1 Q8_FAST=1 FUSE=1`).
- Changes (all bit-exact BF16/FP32 equivalents):
  - `k_dequant_q8_0_soa_to_bf16_vec8` (`int2` read + `uint4` store, 8× fewer blocks).
  - `k_f32_to_bf16_vec4` / `k_bf16_to_f32_vec4` wired into `emit_f32_to_bf16` / `emit_bf16_to_f32` (including MXFP4 and IQ2_XXS WMMA paths).
  - `k_clamped_relu2_bf16_inplace_vec8` (`uint4` + sign-bit short-circuit for `<= 0`).
  - `k_gather_bf16_strided_vec8` / `k_scatter_add_bf16_strided_vec8` (`uint4` + skip zero `atomicAdd`).
  - `launch_linear_f32_to_bf16_out`, `launch_linear_bf16_in_f32_out`, and `launch_rms_norm_gated_g64_bf16` (2D grid), removing all 6 redundant `F32 <-> BF16` round-trip passes in GDP prefill.
- Measured A/B (`m_long.i32`, `build-hip-fused/almond-engine`, 32/32 identical greedy `ids:` on 1K, 4K, and 16K):

| Prompt | `VEC_PREFILL=0` (ms / tok/s) | `VEC_PREFILL=1` (ms / tok/s) | Delta |
|---|---:|---:|---:|
| `1K` cold | `1,291.5 ms` / `792.9` | `1,262.6 ms` / `811.0` | `-28.9 ms` (`+2.3%`) |
| `1K` warm | `923.8 ms` / `1,108.5` | `898.6 ms` / `1,139.6` | `-25.2 ms` (`+2.8%`) |
| `4K` cold | `3,315.9 ms` / `1,235.3` | `3,232.0 ms` / `1,267.3` | `-83.9 ms` (`+2.6%`) |
| `4K` warm | `3,018.0 ms` / `1,357.2` | `2,972.6 ms` / `1,377.9` | `-45.4 ms` (`+1.5%`) |
| `16K` | `13,292.4 ms` / `1,232.6` | `12,926.2 ms` / `1,267.5` | `-366.2 ms` (`+2.8%`) |

- `PROF=1` warm (`4K`, `VEC_PREFILL=0 -> 1`): `shexp` `193.5 -> 158.7 ms` (`-18.0%`), `post` `59.4 -> 49.7 ms` (`-16.3%`), `dense` `92.7 -> 84.1 ms` (`-9.3%`), `sparse` `468.0 -> 459.6 ms` (`-1.8%`), `gdp_lin` `927.8 -> 917.3 ms` (`-1.1%`).
- `PPL` (`m_ppl_pb.i32`, 4,088 scored tokens, `--ppl-ctx 1024`): `VEC_PREFILL=0` `7.0221` (`30.6 s`) vs `VEC_PREFILL=1` `7.0223` (`29.0 s`, `+0.0002`, `-5.2%` wall time; first run `7.0333`, within LRU/atomicAdd nondeterminism).

## Mistral 5 Flash Opt-In Ports & GPU Verification (2026-12-31)

- Extended `ALMOND_MISTRAL_STRIDED_WMMA=1` + `ALMOND_MISTRAL_VEC_PREFILL=1` to `IQ2_XXS` (`launch_iq2xxs_moe_vram_soa_wmma`), added opt-in `ALMOND_MISTRAL_Q6K_FAST=1` (`R=2 NW=8` for `N >= 32768`), and extended `ALMOND_MISTRAL_FUSE=1` to `IQ4_NL`/`BF16` GDP projections and `Q6_K` `ffn_up(+shexp)+clamped_relu2` (including `16l` variant for `K=1536`).
- Measured on `2× RX 7900 XTX` (`ubatch=8192`, `spec=1`, `local/mistral-flash-profile.bin`):

| Test | Config | Prompt (ms / tok/s) | Decode (tok/s) | Notes |
|---|---|---:|---:|---|
| `4K` warm (`27,25`, `ADAPT=1`) | `BASE` | `8,731.9 ms` / `469.1` | `23.74` (`24/67`) | cold rep 1: `90.97 s` |
| `4K` warm (`27,25`, `ADAPT=1`) | `+VEC_PREFILL=1` | **`7,458.2 ms` / `549.2`** | `24.01` (`20/67`) | `+17.1%` pp |
| `4K` warm (`27,25`, `ADAPT=1`) | `+FUSE=1` | **`7,435.1 ms` / `550.9`** | **`27.77`** (`20/51`) | `+17.4%` pp |
| `4K` warm (`27,25`, `ADAPT=1`) | `+STRIDED_WMMA=1` | `7,534.6 ms` / `543.6` | `25.47` (`27/59`) | `PROF=1` showed `moe` `+219 ms` |
| `4K` warm (`27,25`, `ADAPT=1`) | `+Q6K_FAST=1` | `7,409.9 ms` / `552.8` | `25.47` (`20/67`) | `PROF=1` `head` `19.0 -> 20.8 ms` |
| `16K` (`27,25`, `ADAPT=1`) | `BASE` | `38,861.3 ms` / `421.6` | `37.29` (`35/49`) | baseline |
| `16K` (`27,25`, `ADAPT=1`) | **`VEC_PREFILL=1` only** | **`31,789.5 ms` / `515.4`** | `38.67` (`35/49`) | **`-7.07 s` (`+22.2%`)** |
| `16K` (`27,25`, `ADAPT=1`) | `VEC+FUSE+Q6K+COL` (`STRIDED=0`) | `34,014.1 ms` / `481.7` | **`42.37`** (`35/49`) | `+14.3%` pp / `+13.6%` tg |
| `16K` (`27,25`, `ADAPT=1`) | `ALL` (`STRIDED=1`) | `31,590.8–31,866.9 ms` / `514.1–518.6` | `31.96–39.18` | `31/32` greedy ids match `BASE` |
| `16K` (`28,24`, `ADAPT=1`) | `ALL` | `31,400.4 ms` / `521.8` | `30.45` (`29/63`) | `mtp_vram=80` |
| `16K` (`29,23`, `ADAPT=1`) | `ALL` | **`31,320.1 ms` / `523.1`** | **`43.13`** (`35/49`) | `mtp_vram=100`, `+1,094` CPU exps on x16 |

- `PROF=1` (`4K`, `ADAPT=0`): `gdp_lin` `1,555.2 -> 1,498.7 ms` (`-56.5 ms`, `-3.6%`), `cpu_w` `3,994.2 -> 3,780.8 ms` (`-213.4 ms`, `-5.3%`), while `IQ2_XXS` `STRIDED_WMMA=1` increased `moe.mxfp4` `2,028.1 -> 2,247.1 ms` (`+219.0 ms`).
- `PPL` (`m_ppl_pb.i32`, 4,088 scored tokens, `--ppl-ctx 1024`, `ADAPT=0`): `BASE` `6.5574` (`84.2 s`) vs `ALL` **`6.5559`** (`74.2 s`, `-0.0015`, `-11.9%` wall time).
- **Config decision (`local/mistral-flash-local.json`)**: enabled `ALMOND_MISTRAL_VEC_PREFILL=1` and `ALMOND_MISTRAL_FUSE=1`; kept `ALMOND_MISTRAL_STRIDED_WMMA=1` and `ALMOND_MISTRAL_Q6K_FAST=1` opt-in. Kept `--layer-split 27,25` so existing disk conversation caches remain valid (`29,23` measured `+1.7%` pp and `43.13 tg`, optional future switch).
- **Nano non-regression** (`4K`, `24,16`, `spec=2`, warm rep 2): `2,983.9 ms` (`1,372.7 tok/s`), exact `32/32` greedy `ids:` parity.

## Mistral 5 Flash CPU MoE Packing, BF16 PCIe Xfer, Dynamic PCIe Streaming & GPU Vision (2027-01-01)

- Implemented opt-in flags on `feature/mistral-flash-pcie-and-cpu-opts` (`079830d`, `13efa0d`), verified on `2× RX 7900 XTX` (`--layer-split 27,25 --ubatch 8192 --threads 12 --spec-steps 1 --expert-profile local/mistral-flash-profile.bin`, `m_long.i32`, `5,777` VRAM + `13,167` CPU experts):
  - `ALMOND_MISTRAL_CPU_OPT=1` (`ALMOND_MISTRAL_IB_TILE=7`, default): fused `up -> clamped_relu2 -> packed BF16 [K32][cnt][32]`, `O(N)` counting sort + LPT descending scheduling, parallel `f32->bf16` input conversion.
  - `ALMOND_MISTRAL_BF16_XFER=1`: halves prefill D2H (`latent_in`) and H2D (`cpu_out`) PCIe transfers (`T >= 128`), reusing `dc.latent_cpu` (`0` extra VRAM).
  - `ALMOND_MISTRAL_PCIE_STREAM=1` (`ALMOND_MISTRAL_PCIE_FRAC=0.80`, `ALMOND_MISTRAL_PCIE_DEV1_FRAC=0.45`): dynamic double-buffered PCIe streaming of heavy CPU `IQ2_XXS` experts (`T >= 512`) via dedicated `copy_stream` + direct AoS 66B -> BF16 dequant (`k_dequant_iq2xxs_aos_to_bf16`) inside `sc.q8_deq` (`0` extra VRAM).
  - `ALMOND_MISTRAL_VISION_GPU=1`: full 30L Pixtral ViT on GPU Card 0 (BF16 WMMA, 2D RoPE, tiled FlashAttention, SwiGLU, 2×2 patch merger, GELU adapter) reusing idle `dc.streams + dc.sc.q8_deq` (`0` extra VRAM, automatic CPU fallback).
  - `ALMOND_MISTRAL_LAZY_MTP=1` and `ALMOND_MISTRAL_ADAPT_DECODE=N`: kept opt-in (no clear win on short 128-token non-lookup decode).

### Measured `4K` warm (`rep 1`, `gen=64`, `ADAPT=1`)

| Config | Prompt (`ms` / `tok/s`) | `cpu_w` (`ms`) | `pcie` (`ms` `[n]`) | Decode (`tok/s`) |
|---|---:|---:|---:|---:|
| `BASE` | `10,977.4 ms` / `373.1` | — | — | `19.05` |
| `BF16_XFER=1` | `10,233.4 ms` / `400.3` (`+7.3%`) | — | — | `20.65` |
| `CPU_OPT=1 IB_TILE=4` | `9,860.0 ms` / `415.4` (`+11.3%`) | — | — | `15.96` |
| `CPU_OPT=1 IB_TILE=7` | `9,810.1 ms` / `417.5` (`+11.9%`) | — | — | `22.14` |
| `CPU_OPT=1 IB_TILE=14` | `9,989.4 ms` / `410.0` (`+9.9%`) | — | — | `24.46` |
| `PCIE_STREAM=0.30` | `9,698.7 ms` / `422.3` (`+13.2%`) | `2,383.7` | `255.7` `[484]` | `19.26` |
| `PCIE_STREAM=0.45` | `9,325.1 ms` / `439.2` (`+17.7%`) | `1,967.4` | `381.3` `[806]` | `21.49` |
| `PCIE_STREAM=0.60` | `9,148.7 ms` / `447.7` (`+20.0%`) | `1,705.0` | `481.3` `[1,168]` | `20.60` |
| `CPU_OPT+BF16_XFER` | `9,554.6 ms` / `428.7` (`+14.9%`) | `2,611.4` | — | `23.58` |
| `ALL P0.60 D1=0.00` | `8,883.6 ms` / `461.1` (`+23.6%`) | `1,702.1` | `439.0` `[1,166]` | `16.97` |
| `ALL P0.75 D1=0.00` | `8,507.3 ms` / `481.5` (`+29.1%`) | `1,328.3` | `437.8` `[1,260]` | `20.32` |
| `ALL P0.75 D1=0.00 MIN_C=24` | `8,498.4 ms` / `482.0` (`+29.2%`) | `1,371.6` | `401.0` `[1,804]` | `24.32` |
| **`ALL P0.75 D1=0.15`** | **`8,159.7 ms` / `502.0` (`+34.5%`)** | **`866.3`** | `683.7` `[1,396]` | `20.90` |

### Measured `16K` (`gen=128`, `ADAPT=1`) & `PPL` (`m_ppl_pb.i32`, `4,088` tok, `ADAPT=0`)

| Config | Prompt (`ms` / `tok/s`) | `cpu_w` (`ms`) | `pcie` (`ms` `[n]`) | Decode (`tok/s`) | `PPL` (`wall`) |
|---|---:|---:|---:|---:|---:|
| `BASE_RECHECK` | `42,224.6 ms` / `388.0` | `14,552.0` | — | `24.65` | `6.5477` (`94.7 s`) |
| `CPU_OPT+BF16_XFER` | `38,383.0 ms` / `426.9` (`+10.0%`) | `11,671.3` | — | `24.98` | `6.5524` (`87.6 s`) / `6.5427` (`92.9 s`) |
| `ALL P0.60 D1=0.00` | `37,579.1 ms` / `436.0` (`+12.4%`) | `10,211.5` | `1,001.0` `[2,225]` | `26.42` | — |
| `ALL P0.75 D1=0.00` | `32,913.3 ms` / `497.8` (`+28.3%`) | `5,851.6` | `1,092.5` `[3,351]` | `25.14` | — |
| `ALL P0.75 D1=0.15` (`BF16_XFER=0`) | `32,305.0 ms` / `507.2` (`+30.7%`) | `4,063.4` | `1,563.5` `[3,578]` | `25.00` | — |
| `ALL P0.75 D1=0.15` | `31,716.1 ms` / `516.6` (`+33.1%`) | `3,901.8` | `1,504.5` `[3,575]` | `24.75` | `6.5629` (`87.0 s`) |
| `ALL P0.75 D1=0.30` | `30,300.5 ms` / `540.7` (`+39.4%`) | `2,222.8` | `2,112.3` `[3,915]` | **`28.18`** | `6.5590` (`93.5 s`, `PCIE_ONLY`) |
| **`ALL P0.80 D1=0.45`** | **`29,531.4 ms` / `554.8` (`+43.0%`)** | **`799.1`** | `2,985.0` `[4,859]` | **`28.10`** | **`6.5507` (`88.1 s`)** |
| `ALL P0.80 D1=0.45 + LAZY_MTP=1` | `29,478.8 ms` / `555.8` | `972.1` | `3,006.9` `[4,858]` | `25.55` | — |
| `ALL P0.80 D1=0.45 + ADAPT_DECODE=256` | `29,481.8 ms` / `555.7` | `835.5` | `2,992.4` `[4,859]` | `27.50` | — |
| `ALL P0.85 D1=0.60` | `29,995.1 ms` / `546.2` | `137.8` | `4,347.9` `[5,936]` | `24.89` | — |
| `ALL P0.90 D1=0.75` | `32,543.1 ms` / `503.5` | `37.4` | `6,985.9` `[7,214]` | `28.09` | — |

- **Vision GPU (`ALMOND_MISTRAL_VISION_GPU=1`)**: on `mgr_models_dark.png` (`1428×896`, `6,528` patches -> `1,632` tokens), CPU encoded in `12,327.4 ms` vs GPU **`4,865.4 ms`** (**`2.53×` faster**, `0` extra VRAM); both correctly identify the screenshot (*"Models & Runtime"* / *"Models &"*).
- **Config decision (`local/mistral-flash-local.json`)**: enabled `ALMOND_MISTRAL_CPU_OPT=1`, `ALMOND_MISTRAL_IB_TILE=7`, `ALMOND_MISTRAL_BF16_XFER=1`, `ALMOND_MISTRAL_PCIE_STREAM=1`, `ALMOND_MISTRAL_PCIE_FRAC=0.80`, `ALMOND_MISTRAL_PCIE_DEV1_FRAC=0.45`, and `ALMOND_MISTRAL_VISION_GPU=1`.
- **Nano non-regression** (`4K`, `24,16`, `spec=2`, warm rep 2): `2,903.0 ms` (`1,411.0 tok/s`), decode `54.30 tok/s` (prior `2,983.9 ms` / `1,372.7 tok/s`).
