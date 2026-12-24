# Upstream llama.cpp fixes ported to our vendored ggml (APPLIED 2026-10-14; already in the vendored third_party/llama.cpp/ggml - do not re-apply)

Patch: `tools/v41/ggml/upstream-fixes.patch` — `-p1` relative to `third_party/llama.cpp`.
Source PRs (ggml-org/llama.cpp):
- **#30103** "CUDA/HIP: fix race in flash_attn_ext_f16_process_tile when nbatch_combine != DKQ/2"
  merge `1bb2b9fcbe85c35c4e3b787e1c868ef05ca702f3` (2026-10-10); 1 file, +1/-1.
- **#29953** "CUDA: fix MMQ out-of-bounds reads"
  merge `fc9ce6b9d52a8504edcb262abc92737c2289f96c` (2026-10-08); `mmq.cu` +54/-16, `mmq.cuh` +11/-41.

Our vendored tree (`third_party/llama.cpp`, no `.git`) predates BOTH: it still has
`ggml_cuda_mmq_get_J_max` / `mmq_args::ncols_opt` (removed by #29953) and the bare
`if (np > 1)` sync (changed by #30103). It also predates the `prec_src1` refactor
(`ggml_cuda_mmq_get_config` takes no `prec_src1`), so the #29953 hunks are ported
against our API — the `prec_src1` argument is dropped from the J_best loop. Our local
`dedup_bcast` (gate/up broadcast) path in `mmq.cu` is untouched.

## #30103 — flash-attn tile race
Bug: at the end of the VKQ combine loop the barrier guarding the shared tile buffer was
`if (np > 1)`. When a config has `nbatch_combine != DKQ/2`, the combine writes only part
of the DV buffer per pass and warps can still race on `tile_Q` even with `np == 1` →
a thread reads a half-written tile.
Our path: **D=512 prompt (prefill) flash-attn**, fp16 KV, MMA kernel `fattn-mma-f16.cuh`.
Every DKQ=512 config in our table has `nbatch_combine` 64 or 128 (never DKQ/2 = 256), so
the race is live for all of them. Fix: `if (np > 1 || nbatch_combine != DKQ/2)`.
**md5 drift: PLAUSIBLE primary cause.** A missing barrier in the combine is a genuine
read-after-write race on shared memory — output varies run-to-run at fixed input, exactly
the prefill md5 drift signature.
Rebuild: `fattn.cu.o` + all `template-instances/fattn-mma-f16-instance-*.cu.o` (~22 objects).

## #29953 — MMQ out-of-bounds reads
Bug: MMQ tile loads read up to `J-1` columns past the end of `src1_q8_1` / `ids_dst`. The
old buffers were sized with `ggml_cuda_mmq_get_J_max(...)*sizeof(block_q8_1_mmq)` (a J-size
guess) and `ids_dst` had zero slack. The fix computes `J_best` (and `nthreads_best`) once on
the host, derives an explicit `src1_q8_1_padding`, pads `ids_dst` by `J_best-1`, and drops
the J_max guess. It also caps `J <= 128` in the config macro and de-inverts
`mul_mat_q_case`'s fallback selection (readability — same semantics).
Our path: every CUDA MMQ matmul — our **q8_0, q5_K, q4_K and MXFP4** dense/MoE products.
**md5 drift: WEAKER.** These are OOB *reads* (usually stale scratch, not a value that
changes every run); our `mmq-deterministic.patch` already fixed the stream-k split, which is
the drift cause we saw. Still worth taking: it removes reads of uninitialised scratch and
makes `J_best` deterministic.
Rebuild: `mmq.cu.o` plus every TU that includes `mmq.cuh` — `quantize.cu.o`, `mmvq.cu.o`.

## Residuals
- Not applied — dry-run only. No build, no GPU, nothing under `third_party/` touched.
- Stacking: apply AFTER `dsv41-fuse.patch` (already applied) and alongside
  `mmq-deterministic.patch` (already applied). No shared files with fuse/fake-quant/rank-argsort;
  shares only `mmq.cuh` with mmq-deterministic (separate region — both dry-run clean).
- Verify after applying: rebuild + forced-token md5 A/B, prefill D=512, run-to-run.

## Applied (2026-10-14, session 9)
- Applied with `/usr/bin/patch -p1` (anaconda's `patch` binary is corrupt on this box).
- **Required companion change (80476a58):** #29953 turned `mmq_args`' last field from `ncols_opt` into `J_best`;
  `src/prefill/moe_mmq.cu` builds `mmq_args` positionally, so it must compute `J_best` itself (it now does, same rule
  as ggml's host code) - without it: `GGML_ABORT` "J_best=75" in the MoE prefill.  Identity id buffers +128 ints.
- Verified: 512-token prefill logits bit-identical before/after AND run to run; DSpark decode 256 tokens identical.

## kv-fp4.patch (2026-10-15, session 11) - applied again 2026-12-11 (lost in a ggml update; left out on 2026-12-07, in the two-card configurations with indexer-iu8.patch since 2026-12-11: docs/ds4/V41_EXACT_FAST.md, "FP4 KV caches")
- The `--kv-fp4` caches: CUDA set_rows quantize-on-write for NVFP4 (`quantize_f32_nvfp4_ds41_block`) and MXFP4
  (`quantize_f32_mxfp4_ds41_block`) in `cpy-utils.cuh` - EXACT packers for values already on the DS4.1 fake-quant
  grids (they try the scales the grid admits and verify by multiplication; ggml's own MXFP4/NVFP4 rules differ);
  NVFP4 get_rows (`dequantize_nvfp4`, getrows.cu); MXFP4 K in the lightning indexer on the fp32 vec kernel (never the
  fp16 wmma kernel, so the scores equal the BF16 path's); supports_op entries.  Files: cpy-utils.cuh, set-rows.cu,
  getrows.cu, dequantize.cuh, fattn-common.cuh, lightning-indexer.cu, ggml-cuda.cu.  Apply after the others.
- Verified: `test_ds41_kvfp4 --cuda` (5.2M fake-quantized values through set_rows/get_rows, 0 differ) and the engine
  gate (8000-token prompt, exact routing, `ALMOND_PRESTAGE_GIB=1.5` both arms): last-row logits bitwise identical.

## indexer-iu8.patch (2026-12-11) - applied, after kv-fp4.patch
- `lightning_indexer_kernel_iu8` in `lightning-indexer.cu`: the 32-head x 128 indexer over MXFP4 keys on RDNA3's integer
  WMMA (`v_wmma_i32_16x16x16_iu8_w32`), ported from Maya's `index_score_tc_kernel` (MIT). The FP4_POW2_32 queries and
  the MXFP4 keys are both small integers times a power of two per 32-block, so each block's dot product is exact in
  int32; the block scales, relu, head weights and mask stay in fp32. Two query tokens per block, 128 keys.
- Opt-in: `GGML_HIP_INDEXER_IU8=1` and K MXFP4 (`--kv-fp4`), one stream; otherwise the fp32 vec kernel as before.
- Verified: `test_ds41_indexer_iu8` (37 tokens x 1000 keys, masked rows) worst error / sum|terms| 2.2e-7 against a
  double reference (the vec kernel 3.1e-7), masked scores -inf; `test_ds41_kvfp4 --cuda` 0 differ.

## kv-gather-pf.patch (2026-12-11) - applied, after dsv41-kv-gather.patch
- `GGML_OP_DSV41_KV_GATHER` for n tokens (kv [dh, n], widx / wmask SWA per token, sel / selm K per token; output K
  [dh, m_pad, n] then the masks [m_pad, n]; n = 1 the decode layout as before) and NVFP4 compressed rows (read as
  `dequantize_nvfp4`: ue4m3(d) * kvalues_mxfp4 in float, one round to F16). Files: ggml.c, dsv4-hc.cu, ggml-cuda.cu.
- Verified: `test_ds41_kvgather --cuda` 40 / 40 cases bit-exact (Q8_0, BF16, F16, F32, NVFP4 x 1 and 5 tokens x 0 /
  7 / 512 / 1,000 compressed rows).

## mmq-iq1m.patch (2026-12-14) - applied
- IQ1_M through MMQ: `ggml_cuda_mmq_load_tiles_iq1_m` (mmq-load-tiles.cuh) writes an IQ1_M block in Q6_K's tile layout
  - each value d * (2s+1) * (g - 1 +- 1/8) as the integer 8g - 8 +- 1 in x_qs, the 16 sub-scales 2s+1 in x_sc, d/8 in
  x_df - so Q6_K's products (dp4a and the matrix cores) run it; the same values, no requantization. Registered in every
  mmq-config table (Q6_K's tiles), mmq.cuh, mmq.cu (`ggml_cuda_should_use_mmq` only under `ALMOND_MMQ_IQ1M=1`) and
  template-instances/mmq-instance-iq1_m.cu (a new file: re-run CMake so the glob takes it).
- Verified: `test_ds41_mmq_iq1m` (384 x 2304 x 600, random IQ1_M blocks) error / sum|terms| worst 9.0e-4, mean 1.6e-4,
  the stock path 2.0e-3 / 1.3e-4.

## cuda-pool-stream.patch (2026-12-18) - applied
- Four backend helpers in `ggml/include/ggml-cuda.h` and `ggml/src/ggml-cuda/ggml-cuda.cu`:
  - `ggml_backend_cuda_clear_pool(backend)`: synchronizes the backend, clears `ctx->cuda_graphs` (so no captured graph
    holds stale pool pointers) and resets `ctx->pools[device][*]`. Used by `ALMOND_CLEAR_POOL=1` in `Ds41Dense::release_pass()`
    to return 1.1-4.5 GiB of ROCm legacy-pool (`VMM: no`) prompt scratch VRAM back to the expert cache.
  - `ggml_backend_cuda_get_stream(backend)`: returns the backend's primary stream so `ALMOND_ASYNC_SUM=1` can order
    `Ds41MoeTier`'s expert sum into the dense stream with `cudaStreamWaitEvent` instead of a host sync.
  - `ggml_backend_cuda_pin_host_buffer` / `ggml_backend_cuda_unpin_host_buffer`: cacheable `cudaHostRegisterPortable`
    (independent of `GGML_CUDA_REGISTER_HOST`) for `ALMOND_PIN_HOST_IO=1`.

## hip-dpp-reduce.patch (2026-12-18) - applied
- RDNA3/RDNA4 (`GGML_USE_HIP && (__GFX11__ || __GFX12__) && !GGML_HIP_NO_DPP`) warp reductions in
  `ggml/src/ggml-cuda/common.cuh` (`warp_reduce_sum` for `int`/`float`/`float2`/`half2`, `warp_reduce_max` for `float`)
  and Almond's custom `mul_mat_vec_q8_0_rows` (`mmvq.cu`) / `mul_mat_vec_bf16_rows` (`mmvf.cu`):
  replaces `__shfl_xor_sync` / `__shfl_xor` (`ds_bpermute_b32`, LDS path) with `v_permlanex16` (`offset=16`) and
  `v_mov_b32_dpp` `row_xmask` (`offset=8,4,2,1`), matching the same butterfly reduction order.
- Verified: `test_ds41_kvgather --cuda` (40/40 bit-exact), `test_ds41_indexer_iu8` (worst error 3.10e-7),
  `test_ds41_mmq_iq1m` (0 non-finite), 64/64 greedy decode tokens identical on `huge17k.i32`.
