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

---

# Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`)

Shares the exact native `nemochonk` path inside `build-hip-fused/almond-engine` (`--mistral`, `src/mistral/`), generalized for Flash's larger geometry, mixed quantizations, embedded MTP block (`blk.52`), and `BF16` 1D norms (widened to `F32` at load in both trunk and `mmproj`).

## Configuration (`local/mistral-flash-local.json`)

- **Model**: `antirez/mistral-5-flash-gguf` `NemoChonk-Flash-422B-A24B-Preview-IQ2_XXS.gguf` (`116.16 GiB`, 52 trunk layers + embedded `blk.52` MTP, `d=5632`, `moe_latent=1536`, `exp_ff=7168`, `512` experts top-10, 40 GDP `H=40` `C=28160` + 12 Sparse MQA `32Q/1KV/256D` `IH=8` top-2048 layers, `36` `IQ2_XXS` MoE layers `97.45 GiB` + 4 `Q6_K` dense FFN layers `F=22528` + `IQ4_NL` GDP attn + `Q6_K` `output.weight` + `BF16` `token_embd`/`ssm_alpha`/`ssm_beta`/router/indexer/norms, `router_bias_space=logit`).
- **MTP drafter**: embedded `blk.52` (`MXFP4` experts `5.58 GiB`, `BF16` dense `0.50 GiB`, no `ffn_pre_exp_norm.weight` -> falls back to `ffn_norm.weight`), `--spec-steps 3`, `ALMOND_MISTRAL_MTP_CPU=1` (frees `5.58 GiB` on Card 1 for **`+1,055` hot trunk `IQ2_XXS` experts**; measured faster than keeping MTP experts in VRAM).
- **Vision**: `models/mistral-5-flash-iq2/mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf` (`3.16 GiB`, 30L Pixtral ViT `2048 -> 5632`, `BF16` norms widened to `F32`, CPU 12T, zero VRAM cost).
- **Context & KV**: `--ctx 262144` with full 256K `q8_0` KV cache resident in VRAM (`1.86 GiB` across 12 Sparse MQA + 1 MTP layers).
- **Balanced placement + global expert profile**: `--layer-split 27,25 --reserve-gb 0.25 --ubatch 256 --threads 12 --spec-steps 3 --expert-profile local/mistral-flash-profile.bin`, `ALMOND_MISTRAL_GLOBAL_PROF=1`:
  - Card 0 (18 MoE layers): **3,213 VRAM + 6,003 CPU experts** (`avail 16.99 GiB`).
  - Card 1 (18 trunk + 1 MTP MoE layers): **2,906 VRAM + 6,822 CPU experts** (`avail 15.37 GiB`).
  - Total: **6,119 VRAM experts (32.3%) + 12,825 CPU experts (67.7%)**, ready in **`~19.3 s`**.
  - Cross-layer greedy-hit assignment (`ALMOND_MISTRAL_GLOBAL_PROF=1`) outperforms equal-per-layer allocation on unseen text (`+6,259` VRAM hits).
  - Diverse calibration profile `local/mistral-flash-profile.bin` (`11,839` tokens spanning `AGENTS.md`, `README.md`, C++/Python code, Italian/English prose, tool JSON; gitignored under `/local/*.bin`).

## Kernel Optimizations (Zero Quality Loss)

- **GPU `IQ2_XXS`**: aligned SoA (`8x uint2` `qs` + `uint16_t` `d`), branchless `iq2xxs_signed_pair()` + RDNA3 hardware **`__builtin_amdgcn_sudot4`** (`v_dot4_i32_iu8`) on quantized `q8` activations.
  - `up` (`latent=1536`, `nb=6`): **16 lanes/row, 2 rows/warp** (`k_iq2xxs_up_soa`, `k_iq2xxs_up_soa_grouped8`) eliminates the 50% idle half-warp on iteration 2 (`0.242 -> 0.163 ms`, `470 -> 698 GB/s`, `-32.6%` decode; grouped `cnt=1/4/8`: `-30.3% / -28.9% / -31.1%`).
  - `down` (`exp_ff=7168`, `nb=28`): 2 KB `__shared__ uint2 s_grid[256]` (+ 8 warps/block for `grouped8`): `0.143 -> 0.136 ms` (`793 -> 838 GB/s`, `-4.9%` decode; grouped `-2.5%..-3.9%`).
- **GPU `IQ4_NL` & `Q6_K`**: `v_perm_b32` codebook decode (`IQ4_NL`, already `1,068 GB/s` L2-hit) + exact bytewise `q6 - 32` (`Q6_K`) using **`sudot4`** for `T <= 8`, GPU dequant-to-`BF16` + `hipblasGemmEx` WMMA for `T > 8`.
  - **`Q6_K` 16B-aligned SoA (`uint4` coalesced, single allocation, 0 extra VRAM)**: splits each 210 B block at load into `128 B ql / 64 B qh / 16 B sc / 2 B d` inside one `hipMalloc` (keeps all `6,119` VRAM experts on Flash and `12,849` on Nano); `k_gemv_q6_K_soa_u4` processes 4 blocks/warp with coalesced `uint4`/`int4` loads (`k_dequant_q6_K_soa_to_bf16` for prefill). Cold-VRAM RX 7900 XTX (`20x 33.1 MB`, `K=5632, N=7168, T=4`): `0.131 -> 0.089 ->` **`0.043 ms/mat`** (`252.6 -> 371.1 ->` **`763.6 GB/s`**, **`2.07x`** vs AoS 2-block, **`3.05x`** vs original).
  - Profiled `m_prose.i32` (`ALMOND_MISTRAL_PROF=1`, 32/32 greedy parity vs initial baseline): `shexp` `1,093.8 -> 577.1 ms` (`-47.2%`), `dense` `316.3 -> 156.0 ms` (`-50.7%`), `head` `385.1 -> 215.7 ms` (`-44.0%`), `sparse` `714.2 -> 498.0 ms` (`-30.3%`), decode `10.97 ->` **`14.78 tok/s`** (**`+34.7%`**).
  - Mistral 5 Nano (`--bench 128`, 512 tok): `76.99 -> 82.18 ->` **`85.75 tok/s`** (**`+11.4%`**, 32/32 `ids:` bit-exact).
- **Zero-copy `run_moe` post**: `ffn_latent_up` writes directly into `out_ffn` (removes 37 D2D `hipMemcpyAsync` copies/step).
- **CPU AVX-512 VNNI `IQ2_XXS`**: `-mf16c` hardware `vcvtph2ps`, physical-core pinning (1 thread per physical core via `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`), zero-table branchless even-parity sign bitmask (`iq2xxs_sign_mask_u64`, `max_err = 0.0`), compile-time `template <CNT>` (`1..8`), 256 B-stride full-row prefetch (`_MM_HINT_T0`), fine-grained row-parallel below `24` tasks. Microbench on Ryzen 9 9900X 12T (vs `59-61 GB/s` DDR5 roof): `c=1` `56.1 -> 60.5 GB/s`, `c=2` `34.3 -> 59.5 GB/s` (`+73.5%`), `c=4` `33.1 -> 55.2 GB/s` (`+66.8%`).
- **Adaptive VRAM expert promotion (`ALMOND_MISTRAL_ADAPT=1`)**: enabled in `local/mistral-flash-local.json`; promotes hottest CPU `IQ2_XXS` experts into coldest VRAM slots between prompt and decode (and every `1,024` prompt tokens) with decayed hit counts and asymmetric caps (`12`/layer on Card 0 x16, `4`/layer on Card 1 x2; synchronous H2D copy, zero quality loss).
- **Persistent live expert profile (`expert_profile_save`)**: `local/mistral-flash-local.json` sets `"expert_profile_save": "local/mistral-flash-profile-live.bin"` and `"expert_profile_save_every": 5` (atomic `.tmp` + `rename`, merges onto loaded `MEXP` hits instead of overwriting, `serve/server.py` `profile_shape()` recognizes `MEXP`). Restart test (`1,024`-tok `m_code.i32` -> `64` tok, `spec=1`, `MTP_TAIL=1`, `ADAPT=1`): Run 1 `165.2 pp / 22.24 tg` (`4,387,080 -> 4,804,260` hits) -> Run 2 restart **`202.7 pp / 24.97 tg`** (**`+22.7% pp / +12.3% tg`**, `4,804,260 -> 5,221,440` hits, identical `28/91` drafts).

## Quality Verification (`docs/OPTIMIZATION_PLAYBOOK.md`, `q8_0` KV)

| Configuration | Tokens | PPL | Time | Notes |
|---|---:|---:|---:|---|
| Initial F32 `IQ2_XXS`/`IQ4_NL`/`Q6_K` | 511 / 4,088 | 9.2414 / **6.5854** | 255.0 s | vs Nano `UD-Q4_K_XL` `7.0325` (`-0.447`, `-6.4%`) |
| `sudot4` `IQ2_XXS`/`IQ4_NL` + `F16C` CPU | 511 / 4,088 | 9.2046 / **6.5826** | 120.8 s | `-0.0028` vs F32, `2.11x` faster |
| + `Q6_K` `sudot4` + `dot1_opt2`/`dot8_opt2` | 511 / 4,088 | 9.2431 / **6.5917** | 90.7 s | `+0.006` (`+0.09%`), `2.81x` faster |
| + CPU pin/parity/template + GPU 16L `up` / LDS `down` | 511 / 4,088 | 9.2606 / **6.5777** | **87.7 s** | `-0.014` vs prev, `2.91x` faster than F32 |
| + `Q6_K` 32L 2-block + zero-copy `post` | 511 / 4,088 | 9.1879 / **6.5712** | 87.7 s | 32/32 greedy parity |
| + **`Q6_K` 16B SoA (single-alloc)** | 511 / 4,088 | 9.1918 / **`6.5693`** | **`83.6 s`** | **lowest PPL measured**, **`3.05x`** faster than F32 |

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
| + **`--spec-steps 2`** (code rep 1/2) | `173.6 / `**`209.8`** | **`24.74 / 21.90`** | `81.4% / `**`85.5%`** | **`+16.2% / +11.7%`** vs `spec=3`, active default |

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
| **`+ Q6_K 16B SoA` (single-alloc, active)** | **`228.5 / 22.25` (`23.73 s`)** | **`255.5 / 23.13` (`22.00 s`)** | `86/293` / `98/347` |
| `spec=0` + intra-prompt adapt (no MTP, pre-SoA) | `227.4 / 21.34` (`24.27 s`) | `257.6 / 21.68` (`22.64 s`) | — |
