# Zero-Loss Inference Optimization Playbook (RX 7900 XTX / ROCm)

The repeatable recipe used on 2026-12-18 to speed up DeepSeek-V4.1-Flash-1214 (`UD-IQ2_XXS`) by **+37-45% in decode**
(`14.7-16.4 -> 21.5-22.5 tok/s`, across two zero-loss passes) with **zero quality loss**, and then applied across the
other Almond engines (Inkling 2 Mini, Hy4-flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen4-35B, Qwen3.8-27B).

Target hardware: 2x AMD RX 7900 XTX (`gfx1100`, 24 GiB each; card 1 behind chipset PCIe 4.0 x2 ~3.3 GB/s), AMD Ryzen 9
9900X (12c/24t Zen 5), 122 GiB RAM (no swap), PCIe 5.0 NVMe, Ubuntu 26.10, ROCm 10.2, factory clocks and voltage.

---

## 1. Ground rules

1. **Zero quality loss:** never alter routing, weights, or quantization grids by default. Every optimization must keep
   the same arithmetic (or identical reduction order / bit-exact parity).
2. **Opt-in in engine code:** every new runtime lever is gated behind an environment flag (default off), so the prior
   path remains reproducible and directly A/B testable.
3. **Measure before changing defaults:** change `local/*-local*.json` only for levers that beat baseline in **2-round
   alternated server A/B** (`local/bench-v41/serve-ab.py`, `power-tune on`, `temperature 0`, `reasoning_effort: none`).
   Reject anything that looks good in microbenchmarks or theory but loses end-to-end.
4. **Always check logs and kernel events:** read second-by-second server logs (`serve-*.log`), engine logs (VRAM free,
   expert counts, seed times, file reads), and `journalctl -k` whenever a single run shows an anomaly (GPU undervolt
   page faults, desktop GPU resets, or Linux `kswapd` / `amdgpu_amdkfd_restore_userptr_worker` memory reclaim stalls
   can easily mask or distort a run; on a wedged RX 7900 XTX queue, `python3 tools/gpu/gpu_reset.py 0 -y` recovers the
   card without rebooting).

---

## 2. Step-by-step recipe

### Step 1: Profile where every millisecond and GiB goes before editing code

- Inspect real session logs (`local/serve-engine.log`) and run a 1-shot instrumented pass (`ALMOND_DEC_PROF=1`,
  `DS4_TIER_PROF=1`, `ALMOND_PEER_PROF=1`) to split decode time into:
  - `begin` / `finish` (embeddings, Engram, LM head)
  - `attn_router` (dense trunk + router readback)
  - `tier` (`gpu launch`, `cpu pool`, `file`, `peer` wait, `sum`)
- Check VRAM free **before and after** long prompts (`18K`, `64K`): on ROCm (`VMM: no`), ggml-cuda's legacy pool keeps
  freed prompt scratch buffers indefinitely unless explicitly flushed.
- Microbenchmark the CPU tier (`bench-cpu-expert-l3`) against DDR5 bandwidth to verify whether CPU experts are compute-
  or memory-bandwidth-bound before spending time on CPU kernels.

### Step 2: Reclaim trapped VRAM after prompts (`ALMOND_CLEAR_POOL=1`)

- **Root cause:** On ROCm with `VMM: no`, `ggml_gallocr_free` returns memory to `ggml_cuda_pool_leg` rather than the OS,
  and `moe_mmq::Context` keeps its scratch pool across requests. On DeepSeek `UD-IQ2_XXS`, this trapped **1.35 GiB**
  after an 18K prompt and up to **4.74 GiB** after a 64K prompt (`1,843 -> 1,310` card 0 experts).
- **Fix:** Add `ggml_backend_cuda_clear_pool(backend)` (`tools/v41/ggml/cuda-pool-stream.patch`) — synchronize, clear
  `ctx->cuda_graphs` (so no captured graph keeps dangling pool pointers), and reset `ctx->pools[device][*]` — plus
  `moe_mmq::Context::clear_pool()`. Call both on `release_pass()` / `free_mmq()` under `ALMOND_CLEAR_POOL=1`.
- **Result:** Card 0 stays at **15.97-15.98 GiB free (`1,843-1,844` experts)** after both 18K and 64K prompts instead of
  dropping to `11.49-14.88 GiB` (`1,310-1,714` experts).

### Step 3: Cut blocking host-GPU syncs and host activation round-trips

- **Root cause:** Calling synchronous `ggml_backend_graph_compute` on decode `begin`, `attn_router`, and `finish`, plus
  blocking `cudaStreamSynchronize` after the MoE expert sum, created **160 blocking host-GPU syncs per decode token**
  (4 per layer x 40 layers). In addition:
  - `ggml_backend_cuda_register_host_buffer` silently returned `false` unless `GGML_CUDA_REGISTER_HOST=1` was set,
    leaving `host_fn`, `host_ids`, and `host_wts` unpinned.
  - Using `hipHostMallocMapped` (write-combined uncached memory on ROCm) slowed CPU reads of `host_fn` during dense
    prefill (`10.4 -> 11.9 s` at 17K).
  - Card 0 re-uploaded `x_host` to VRAM even when `o_fn` already lived in VRAM.
- **Fix:**
  - `ALMOND_ASYNC_GRAPH=1`: use `ggml_backend_graph_compute_async` on decode `begin`, `attn_router`,
    `attn_router_span`, and `finish`.
  - `ALMOND_ASYNC_SUM=1`: expose `ggml_backend_cuda_get_stream(backend)` and order the MoE sum into the dense stream
    via `cudaEventRecord(ev_sum)` + `cudaStreamWaitEvent(s_dense, ev_sum)` (cutting 160 syncs/token down to 40).
  - `ALMOND_DEC_XDEV=1`: pass `o_fn`'s device pointer directly to `native_quantize_q8_1` on card 0 (zero H2D bounce),
    while CPU and card 1 read `x_host`.
  - `ALMOND_PIN_HOST_IO=1`: register `host_fn`, `host_ids`, `host_wts` with cacheable `cudaHostRegisterPortable`
    (`ggml_backend_cuda_pin_host_buffer`).

### Step 4: Overlap CPU arena compute with NVMe reads (`ALMOND_FILE_OVERLAP=1`)

- **Root cause:** Under `--arena-adapt`, every file-tier miss synced card 0's entire compute stream before issuing NVMe
  reads (even when no GPU DMA had touched the host arena), created fresh reader threads per call, and waited for all
  NVMe reads to finish before running arena-resident CPU experts of the same layer.
- **Fix:**
  - Use persistent `ReadPool` worker threads.
  - Track GPU-to/from-arena DMAs with `arena_gpu_dirty` + `ev_bg` and sync `ev_bg` only when dirty.
  - When a layer has both arena-resident CPU experts and file-tier misses, launch the NVMe reads asynchronously and
    compute the arena-resident CPU experts on the CPU pool while the NVMe reads are in flight.

### Step 5: Optimize asymmetric peer-GPU hand-offs (`ALMOND_PEER_FAST=1`, `ALMOND_PEER_GIB=23.4`)

- **Root cause:** Card 1 sits behind a chipset PCIe 4.0 x2 link (~3.3 GB/s) and left ~2 GiB unused under the default
  `22 GiB` cap + `1.0 GiB` margin; every decode hand-off sent activation `x` and grouped metadata in two separate H2D
  transfers.
- **Fix:** Pack `x` + grouped metadata into a single pinned buffer (`ALMOND_PEER_FAST=1`) for one `cudaMemcpyAsync` H2D
  per hand-off, and set `ALMOND_PEER_GIB=23.4` + `ALMOND_PEER_MARGIN_GIB=0.4` (`2,196 -> 2,332` peer experts on card 1).

### Step 6: Replace `ds_bpermute_b32` warp shuffles with RDNA3 DPP

- **Root cause:** On `gfx1100` (RDNA3 wave32), `__shfl_xor` / `__shfl_xor_sync` lowers to `ds_bpermute_b32`, which
  routes through LDS hardware and adds latency inside tight reduction and Hadamard loops.
- **Fix:** On `__GFX11__` / `__GFX12__` (with an opt-out macro `GGML_HIP_NO_DPP` / `ALMOND_HIP_NO_DPP`), replace
  compile-time power-of-two XOR shuffles with:
  - `offset == 16` (`width == 32`): `__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false)`
  - `offset == 8, 4, 2, 1`: `__builtin_amdgcn_update_dpp(0, x, 0x160 | offset, 0xf, 0xf, false)` (`v_mov_b32_dpp`
    `row_xmask`)
- **Applied to:**
  - `third_party/llama.cpp/ggml/src/ggml-cuda/common.cuh` (`tools/v41/ggml/hip-dpp-reduce.patch`) — benefits DeepSeek,
    Hy4-flash, and Qwen3.8-27B.
  - `src/kernels/cuda/iq_kernels.cu`, `src/kernels/cuda/native_mmvq.cu`, `include/almond/hip_compat/intrinsics.hpp` —
    benefits DeepSeek and `src/exl3/`.
  - `src/hy4/hy4_exl3.cu` — Hy4 EXL3 Hadamard + GEMV reductions.
  - `src/glm/include/almond/glm/hip_compat/intrinsics.hpp` — GLM-5.3-Flash kernels.
  - `src/qwen/include/almond/qwen/hip_compat/intrinsics.hpp` — Qwen3.8-Flash-Next and Qwen4-35B kernels.
  - `src/inkling/native/ink_native.hip` — Inkling 2 Mini standalone native HIP engine.

### Step 7: Audit per-layer scratch buffers, host metadata transfers, and VRAM headroom (Hy4-flash)

- **Root cause:**
  - In `src/hy4/hy4_engine.cpp`, `--gather-attn` checked global `dmask.empty()` instead of per-layer `!dfly_layer(il)`,
    silently turning `--gather-attn` off across all 37 non-DFly sparse layers whenever `--dfly` was enabled. That
    bloated ROCm0 compute buffers from `672 MiB` to `2,149 MiB` (-1.44 GiB wasted) and forced full-context attention
    reads on long prompts.
  - In `src/hy4/hy4_exl3.cu`, `card_loop()` allocated two heap `std::vector`s and issued four unpinned
    `hipMemcpyAsync` metadata transfers (`kgroups`, `krows`, `kdst`, `kmats`) on every layer (41 layers/step).
- **Fix:**
  - `HY4_GATHER_NON_DFLY=1` (`src/hy4/hy4_engine.cpp`): enable `--gather-attn` on every sparse layer where
    `!dfly_layer(il)`.
  - `HY4_EXL3_PIN_META=1` (`src/hy4/hy4_exl3.cu`): pack all four EXL3 metadata arrays into one contiguous pinned
    host/device buffer (`hipHostMallocPortable`), cutting 4 unpinned H2D copies + 2 heap allocations down to 1 pinned
    H2D copy per layer.
  - With `1.44 GiB` reclaimed from ROCm0 compute buffers at 128K, lower `--reserve-mib` from `3500,2000` to `1800,1500`
    in `local/hy4-local.json` and `local/hy4-local-vision.json` (leaving `0.95 GiB` free on card 0 and `2.40 GiB` free
    on card 1), growing Card 0 resident EXL3 experts from `177` to `200` per layer (`10,942 -> 11,632` total,
    `52.1% -> 55.4%`). At 256K (`local/hy4-256k-local*.json`), `HY4_GATHER_NON_DFLY=1` drops ROCm0 compute buffers from
    `~4.0 GiB` to `1,148 MiB`, so lowering `--reserve-mib` from `5500,2000` to `2800,2000` grows Card 0 resident EXL3
    experts from `144` to `180` per layer (`9,584 -> 10,700` total, `45.7% -> 51.0%`, keeping `0.77 GiB` free on card 0
    and `1.54 GiB` free on card 1).

### Step 8: Offload asymmetric-PCIe prompt prefill to the waiting GPU (`ALMOND_GLM_PREFILL_CALC=1`, GLM-5.3-Flash)

- **Root cause:** On a 2-GPU split with asymmetric PCIe links (`ROCm0` PCIe 4.0 x16 ~25 GB/s vs `ROCm1` behind chipset
  PCIe 4.0 x2 ~3.0 GB/s), GLM-5.3-Flash prompt prefill was heavily unbalanced: on a 16K prompt (2 chunks of 8K), `ROCm0`
  finished in `10.8 s` and sat idle while `ROCm1` took `23.8 s` (`7.5 s/chunk` PCIe copies + `7.5-8.6 s/chunk` CPU).
  `src/glm/core/glm_prefill.cu` already implemented `ALMOND_GLM_PREFILL_CALC=1` (the waiting GPU computes a share of the
  working GPU's RAM-tier experts over its own PCIe link) for EXL3 packs only, not GGUF/IQ packs (`!Ly.exl3`).
- **Fix (`src/glm/core/glm_prefill.cu`):**
  - Extended `CalcBufs`, `calc_carve()`, `CalcJob`, `prefill_calc()`, and the built-in `ALMOND_GLM_PREFILL_CALC_CHECK=1`
    verifier to GGUF/IQ layers using `mmq::Context` (`cb.xq`, `cb.hq`, `cb.iota`, passing each layer's aligned
    `P.stride` instead of the global max `gstride` so mixed-quant packs stay divisible by `ggml_type_size`).
  - Initialized asymmetric `calc_share` from calibrated PCIe copy times (`pa / (pa + pb)`): fast `ROCm0` starts at
    `0.00` (skips offloading to the 7x slower `ROCm1`), while slow `ROCm1` starts at `0.88` (offloading directly to
    `ROCm0` from layer 1).
  - Replaced multiplicative `sqrt(ta / tb)` updates (which oscillated `0.90 <-> 0.72` between odd and even layers,
    tripling `ROCm1`'s copies every second layer) with the damped closed-form fixed point
    `s* = c_a / (c_a + c_b)` (`c_a = ta / (1 - s)`, `c_b = tb / s`, EMA 0.5), locking `ROCm1` PCIe x2, Ryzen 9 9900X
    CPU, and `ROCm0` PCIe x16 within ~3 ms of each other on every layer.
  - Queued `prestage(next_moe(il + 1))` after the current layer's `cpart_h` upload when `calc_run` is active.
- **Decode kernels on `gfx1100`:** Enabled the existing exact RDNA3 decode kernels (`ALMOND_GLM_MV_RDNA=1`,
  `ALMOND_GLM_DSA_SCORE2=rl2b4`, `ALMOND_GLM_MLA_ATTN2=h64lvc`) plus `ALMOND_GLM_CPU_PIN=1` (pinning each GPU's
  6-thread CPU pool to its own 6-core CCD on the Ryzen 9 9900X).

### Step 9: Back 100% of prompt lendable slots in RAM and enable exact RDNA3 switches (Qwen3.8-Flash-Next & Qwen4-35B)

- **Root cause:**
  - `src/qwen/core/arch_defaults.cpp` enabled 9-19 bitwise-exact prompt/decode switches by default on `gfx12` (RDNA4)
    and `gfx1151` (Strix Halo), but left `gfx1100` (RX 7900 XTX) with **zero** of them enabled.
  - On `local/qwen-local.json` and `local/qwen-1m-local.json` (`Qwen3.8-Flash-Next`), `--resident-budget-gib 56` left
    `4,252` of `4,341` (`98%`) prompt-lendable Card 0 slots unbacked in RAM, forcing disk/file-cache reads during long
    prompts (`460 tok/s` cold 18K, up to `8.5 s` decode file wait).
  - `build-qwen4/almond-engine` had not yet been rebuilt after the RDNA3 DPP intrinsics patch.
- **Fix:**
  - Raised `--resident-budget-gib 56 -> 70` on `local/qwen-local.json` and `local/qwen-1m-local.json` (`4,086 / 4,086`
    lendable slots backed in pinned RAM, `0.0 MB` file reads on 18K/64K, ~28 GiB host RAM still free; context stays
    at 256K / 1M).
  - Enabled the exact bitwise RDNA3 prompt (`GDN_HEAD`, `GDN_PP=2`, `GDN_CONVL2`, `GDN_NOY`, `CVEC_FUSE`, `PF_PAD`,
    `TOPK_REG_MIN_BLOCKS=4096`) and decode (`ATTN_LANECELL`, `ATTN_MERGE_V2`, `TSUM`, `MMVF_ROWS`, `Q6_PACKED`,
    `LFUSE`, `GDN_SPLIT`, `QFUSE`, `PLE_BATCH`, `SH_STREAM`) switches across `qwen-local.json`, `qwen-1m-local.json`,
    `qwen4-q8-local.json`, and `qwen4-q8-1m-local.json`, plus `ALMOND_Q8_PACKED=1` on Flash-Next 2-GPU (kept off on
    Qwen4-35B where `+1.9 GiB` VRAM stole Card 0 expert slots).
  - Rebuilt `build-qwen4/almond-engine` with RDNA3 DPP reductions.
  - Added `./almond-tune` (`tools/tune/almond_tune.py`, Textual TUI `tools/tune/tune_ui.py`, `docs/TUNE.md`) to audit
    hardware/configs/logs and run automated non-destructive sweeps and ABBA A/B + greedy parity checks for any model.

---

## 3. What did NOT win (and why we kept it off)

Measuring every idea end-to-end saved us from several regressions and non-winners that looked promising on paper:

| Idea | Why it looked promising | Measured result | Why it lost |
| --- | --- | --- | --- |
| `ALMOND_PEER_TIER2=1` (DeepSeek) | Moves hot Tier-2 experts from CPU RAM onto card 1 | Decode `17.3-18.0` vs `20.7-21.9 tok/s`; 64K prefill `770.8` vs `891-964 tok/s` | `ALMOND_PEER_ADAPT=1` evicts hot Tier-2 experts from card 1 straight to NVMe (not in RAM), and prefill loses those hot experts from RAM |
| `--arena-gib 88` (DeepSeek) | +8 GiB RAM arena -> ~800 fewer file-tier experts | Decode `20.8-21.9` when smooth, but 4 s decode stalls and 33.6 s VRAM seed stalls after 64K (`851` vs `910-964 tok/s` prefill) | Locking 89 GiB of 122 GiB RAM starves Linux page cache during 64K Engram/expert reads and triggers `amdgpu_amdkfd_restore_userptr_worker` / kernel memory reclaim |
| `--threads 20` (DeepSeek) | Isolated CPU microbenchmark (`bench-cpu-expert-l3`) faster by 5-11% (`207.9 -> 184.3 us`) | Server 18K decode `20.4` vs `20.7-21.1 tok/s`; `short` `16.2` vs `18.1-20.8 tok/s` | SMT threads contend with the 8 NVMe `ReadPool` threads and GPU host thread during `ALMOND_FILE_OVERLAP=1` |
| `GGML_CUDA_Q8_REUSE=1` (Qwen3.8-27B) | Skips duplicate `quantize_row_q8_1` on parallel dense projections | `qwen27` IQ3_S `73.3-74.0` vs `76.0-78.3 tok/s` (-3.5%); `qwen27-q8` `72.6-77.1` vs `77.5-79.9 tok/s` | Interferes with `qwen35`'s single-graph HIP capture / MTP verify loop |
| `ALMOND_HIP_WMMA=1` (Qwen3.8-Flash-Next) | Sped up QSA prompt attention 2.8x on Qwen4-35B | 18K prefill `766-800` vs `900-1476 tok/s`; 64K `1711-2165` vs `1426-2181 tok/s` | On Flash-Next (3:1 GDN:QSA), QSA is small and WMMA staging hurts 18K prefill |
| `GGML_CUDA_GRAPH_CAPTURE_MAX=256` (Hy4-flash) | Allows more HIP graph captures before stopping | Still hit the cap (`257`) on 64K because DFly2's `dmask-25` view changes shape with `pos` | Kept at `128` to bound ROCm's ~2 MiB/capture VRAM leak |
| `ALMOND_PEER_ADAPT_INFLIGHT=1` (DeepSeek) | Prevents 10.8 MB peer admission copies from queueing behind 21 KB activation H2Ds on card 1's PCIe 4.0 x2 link | 2-round A/B vs `INFLIGHT=8`: `short` `20.05` vs `20.95`, `18K` `21.40` vs `21.60`, `64K` `20.65` vs `21.20 tok/s` (`ADAPT=0` dropped 18K to `17.4 tok/s`) | Slows card 1 cache warm-up, adding `+2,800-4,700` extra CPU experts on `short` and `18K`; kept at `INFLIGHT=8` |
| `ALMOND_MMVQ_ROWS_Q6K=1` + `ALMOND_HCPRE_NORM=1` (DeepSeek) | 1-wave/row `Q6_K` MMVQ + fused `DSV4_HC_PRE -> RMS_NORM -> MUL` (80 fewer kernels/tok) cut isolated `attn_router` by `-0.71 ms/tok` (`22.23 -> 21.52 ms`, `0` diffs on Q6_K, `4.85e-7` maxabs on HC-pre-norm) | 2-round server A/B (`INFLIGHT=8`): `short` `20.05` vs `21.65`, `18K` `21.45` vs `22.00`, `64K` `18.90` vs `20.75 tok/s` | `-0.71 ms/tok` is below server run-to-run variance and did not beat `opt2` end-to-end (reverted to keep vendored ggml clean) |
| `ALMOND_MMVQ_ROWS=1` (Qwen3.8-27B `Q8_0` MTP) | 1-wave/row `Q8_0` MMVQ cut DeepSeek 1-token `attn_router` by `-2.0 ms/tok` | `qwen27-q8` (`--mtp 3`, 4-token verify): `WPR=1` 18K `51.5` vs `61.0 tok/s`; `WPR=2` `59.8` vs `61.0 tok/s` | `mul_mat_vec_q8_0_rows` wins on 1-token decode (DeepSeek), not on 4-token MTP verify batches; stays off |
| `ALMOND_Q8_PACKED=1` (Qwen4-35B `Q8_0`) | Packed `Q8_0` decode matrices won `+8.2%` 18K decode on Flash-Next 2-GPU | Qwen4 256K ABBA: `short` prefill `-4.8%`, `18K` decode `-1.8%` (`108.0 -> 106.0`); without `Q8_PACKED`, `18K` decode jumped `+9.1%` (`104.4 -> 113.8`) | `+1.9 GiB` packed weights steal Card 0 expert cache slots (pushing experts to RAM or slow PCIe x2 Card 1); kept on Flash-Next 2-GPU only |

---

## 4. Measured results across models (2026-12-18)

- **DeepSeek-V4.1-Flash-1214 (`UD-IQ2_XXS`, `local/ds41-local.json`):**
  - Pass 1 (`opt80`: pool flush, async decode syncs, NVMe/CPU overlap, fast peer, DPP):
    - `short` `14.7 / 15.7` -> `20.8 / 18.1 tok/s`; `18K` `15.7 / 16.2` -> `21.1 / 20.7 tok/s`; `64K` `15.3 / 16.4` -> `19.4 / 20.5 tok/s`
    - Card 0 VRAM after 64K: `11.49 / 14.88 GiB` (`1,310 / 1,714` experts) -> **`15.97-15.98 GiB` (`1,843-1,844` experts)**
  - Pass 2 (`opt2`: `ALMOND_SHEXP_OVERLAP=1` + `ALMOND_MMVQ_ROWS=1` with DPP + `ALMOND_NORM_ROPE=1` + `GGML_CUDA_ROPE_OFFS_FUSE=1`, 2 rounds alternated against `opt80` at factory clocks):
    - `attn_router` GPU time: `29.16 -> 22.17 ms/token` (**-6.99 ms, -24.0%**, `0` greedy token diffs on `sposi.i32`)
    - `short` decode: `19.1 / 20.6` (`19.85`) -> **`21.7 / 22.3` (`22.00 tok/s`, +10.8% vs `opt80`, +44.7% vs original)**
    - `18K` decode: `20.5 / 18.4` (`19.45`) -> **`22.0 / 22.5` (`22.25 tok/s`, +14.4% vs `opt80`, +39.5% vs original)**
    - `64K` decode: `20.2 / 19.5` (`19.85`) -> **`21.5 / 21.8` (`21.65 tok/s`, +9.1% vs `opt80`, +36.6% vs original)**
  - Parity: 64/64 greedy tokens identical on `huge17k.i32` (pass 1), 65/65 identical on `sposi.i32` (pass 2), all GPU tests and 39/39 `serve/test_*.py` pass.
- **Inkling 2 Mini (`UD-Q4_K_XL`, `build-inkling/almond-inkling-native`, RDNA3 DPP):**
  - 16K prefill (`--kv-q8 --pf-wq8 --ubatch 1024`): `1699.8 / 1698.8` -> **`1791.7 / 1793.6 tok/s`** (**+5.5%**)
  - Decode (depth 1K, 200 tokens): `91.48 / 91.87` -> **`92.88 / 93.20 tok/s`** (**+1.5%**)
  - Parity: PPL identical (`138464.2515` on both).
- **Qwen3.8-27B (`IQ3_S` and `Q8_0 --tp`, RDNA3 DPP via `ggml-cuda/common.cuh`):**
  - Verified clean on server (`77.5-79.9 tok/s` decode, `1046 tok/s` 18K prefill); `GGML_CUDA_Q8_REUSE=1` measured slower and stays off.
- **Qwen3.8-Flash-Next (`UD-Q4_K_XL`, `local/qwen-local.json` & `local/qwen-1m-local.json`, RDNA3 DPP + `--resident-budget-gib 70` + exact RDNA3 prompt/decode switches + `ALMOND_Q8_PACKED=1`):**
  - 2-round ABBA server A/B (`short,18k,64k`, 300 tokens out, `temp=0`, factory clocks/voltage, 2026-12-19):
    - `short` (~132 tok) prefill: `83.5 / 36.0` (`59.8`) -> **`93.7 / 96.2` (`95.0 tok/s`, +58.9%)**
    - `18K` (17,542 tok) prefill: `1572.1 / 1561.7` (`1,566.9`) -> **`1906.3 / 1904.8` (`1,905.6 tok/s`, +21.6%)**; decode `69.3 / 69.0` (`69.2`) -> **`74.6 / 75.0` (`74.8 tok/s`, +8.2%)**
    - `64K` (66,277 tok) prefill: `1701.3 / 1711.4` (`1,706.4`) -> **`1925.4 / 1925.9` (`1,925.7 tok/s`, +12.9%)**; decode `66.4 / 70.1` (`68.3`) -> `65.2 / 69.8` (`67.5 tok/s`, tie)
    - Lendable Card 0 slots in pinned RAM: `89 / 4,341` -> **`4,086 / 4,086` (`100%`, `0.0 MB` file reads, `0` major faults on 18K/64K)**.
  - `ALMOND_HIP_WMMA=1` measured slower at 18K and stays off on Flash-Next.
- **Qwen4-35B-A3B (`Q8_0`, `build-qwen4/almond-engine` rebuilt with RDNA3 DPP + exact zero-VRAM RDNA3 prompt/decode switches, via `./almond-tune ab --rounds 2 --parity`, 2026-12-19):**
  - **256K single-GPU (`local/qwen4-q8-local.json`):** `short` `241.3 / 86.7` -> `240.3 / 86.4` (tie); `18K` prefill `4,131.6` -> **`4,298.9 tok/s` (+4.0%)**, decode `104.4` -> **`113.8 tok/s` (+9.1%)**; `64K` prefill `3,855.9` -> **`4,008.3 tok/s` (+4.0%)**, decode `100.0` -> **`104.0 tok/s` (+4.0%)**; greedy parity **IDENTICAL**.
  - **1M two-GPU (`local/qwen4-q8-1m-local.json`):** `18K` prefill `4,048.8` -> **`4,200.6 tok/s` (+3.8%)**, decode `105.7` -> **`107.5 tok/s` (+1.8%)**; `64K` prefill `3,801.0` -> **`3,943.3 tok/s` (+3.7%)**, decode `91.5` -> **`97.2 tok/s` (+6.1%)** (single noisy `short` decode R2 sample `108.2 / 96.7` vs `109.7 / 103.4`); greedy parity **IDENTICAL**.
- **Hy4-flash (`EXL3 3.0 bpw`, `local/hy4-local.json`, RDNA3 DPP + `HY4_GATHER_NON_DFLY=1` + `HY4_EXL3_PIN_META=1` + `--reserve-mib 1800,1500`):**
  - 2-round alternated server A/B at factory clocks and voltage (`short,18k,64k`, `temp=0`):
    - `short` decode: `22.9 / 23.5` (mean `23.2`) -> **`24.1 / 24.1` (mean `24.1 tok/s`, +3.9%)**
    - `18K` prefill: `483.2 / 481.9` (mean `482.6`) -> **`511.9 / 520.1` (mean `516.0 tok/s`, +6.9%)**
    - `18K` decode: `22.2 / 25.4` (mean `23.8`) -> **`24.7 / 25.8` (mean `25.3 tok/s`, +6.1%)**
    - `64K` prefill: `324.0 / 325.7` (mean `324.9`) -> **`419.7 / 423.5` (mean `421.6 tok/s`, +29.8%)**
    - `64K` decode: `20.3 / 20.1` (mean `20.2`) -> **`23.4 / 25.3` (mean `24.4 tok/s`, +20.5%)**
  - ROCm0 compute buffers: `2,149 -> 672 MiB` (-1.44 GiB); Card 0 EXL3 experts: `177 -> 200` / layer (`10,942 -> 11,632`
    total resident, `52.1% -> 55.4%`).
  - **256K profile (`local/hy4-256k-local.json`, `--reserve-mib 5500,2000 -> 2800,2000` with `HY4_GATHER_NON_DFLY=1`):**
    ROCm0 compute buffers `~4.0 GiB -> 1,148 MiB`, Card 0 EXL3 experts `144 -> 180` / layer (`9,584 -> 10,700`,
    `45.7% -> 51.0%`, `0.77 GiB` free on card 0); 2-round alternated A/B (`short` `21.8 -> 23.2 tok/s` +6.4%, `18K`
    prefill `505.1 -> 514.8 tok/s` +1.9%, `64K` prefill `413.4 -> 418.7 tok/s` +1.3%, `64K` decode `21.75 -> 22.50 tok/s`
    +3.4%).
  - Parity: 64-token greedy 1-shot run (`--temp 0`, without drafters) byte-identical (`0` diff).
- **GLM-5.3-Flash (`GSQ-RCO 3.5bit`, `local/glm-local.json` & `local/glm-local-vision.json`):**
  - RDNA3 DPP (`src/glm/include/almond/glm/hip_compat/intrinsics.hpp`): all 5 XOR masks (`16, 8, 4, 2, 1`) independently
    hardware-verified (`0/32` errors) on `gfx1100`.
  - Pass 2 (`ALMOND_GLM_PREFILL_CALC=1`, `ALMOND_GLM_PREFILL_SERIAL=1`, `ALMOND_GLM_MV_RDNA=1`,
    `ALMOND_GLM_DSA_SCORE2=rl2b4`, `ALMOND_GLM_MLA_ATTN2=h64lvc`, `ALMOND_GLM_CPU_PIN=1`; 2-round ABBA server A/B on
    `short,18k,64k`, 300 tokens out, `temp=0`, factory clocks/voltage, 2026-12-19):
    - `short` (~128 tok) prefill: `62.0 / 61.4` (`61.7`) -> **`74.8 / 75.8` (`75.3 tok/s`, +22.0%)**; decode `30.5 / 28.6` (`29.6`) -> `30.1 / 28.7` (`29.4 tok/s`, tie)
    - `18K` (16,703 tok) prefill: `506.6 / 503.2` (`504.9`) -> **`606.7 / 614.6` (`610.7 tok/s`, +20.9%)**; decode `26.7 / 29.6` (`28.2`) -> **`30.7 / 29.9` (`30.3 tok/s`, +7.6%)**
    - `64K` (61,436 tok) prefill: `578.3 / 564.8` (`571.6`) -> **`679.4 / 672.1` (`675.8 tok/s`, +18.2%, ~20 s saved)**; decode `30.4 / 30.6` (`30.5`) -> **`32.3 / 31.2` (`31.8 tok/s`, +4.1%)**
    - Pure 16K chunk engine wall (`2 x 8,192` tok): `ROCm1` cut from `23.82 s` to `11.77 s` (**2.02x faster**); 317-tok tail `ROCm1` cut from `2,323 ms` to `1,008 ms` (**2.30x faster**).
    - Parity: `ALMOND_GLM_PREFILL_CALC_CHECK=1` verified **100.0000% bit-identical** (`rel L2 0.000e+00`, `worst |diff| 0.000e+00`) across all 21 `ROCm1` MoE layers (`24..44`).
