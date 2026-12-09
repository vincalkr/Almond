# Fusing DeepSeek's decode attention layer: plan (2026-12-09)

Fusion 1 built (step 4), the rest not. What the decode's dense half costs today, which of its kernels can be merged, in what order, and how each
step is measured and gated. Every number marked "measured" is from docs/ds4/V41_EXACT_FAST.md on this box; every
"estimate" says what it is derived from.

## Where the time is (measured)

- The dense compute call (attention + router + shared expert, one token, `ALMOND_ATTN_PROF=1`) takes 22.5-24.5 ms a
  token from 19 to 64K context with `ALMOND_HC_HEAD=1 ALMOND_ROUTER_FUSE=1` (V41_EXACT_FAST.md, "The decode's dense
  half against the context"). It is on the critical path: the CPU and card 1 wait for the router's ids.
- Its weights read in ~7.2 ms a token (`mul_mat_vec_q` at 640-920 GB/s, near the card's ~960).
- The rest is small kernels: before `ALMOND_HC_HEAD`, ~2,500 a token at ~4.7 us each (11.7 ms; rocprofv3 trace,
  2026-11-15). HIP graphs are on, so this is the kernels' own time and the gaps between dependent kernels, not the
  host's launches.
- Already fused: the hyper-connection head (`ALMOND_HC_HEAD`, 2.6 -> 1.0 ms a token), the two mixes
  (`dsv41-fuse.patch`), the router's 11 kernels after its product (`ALMOND_ROUTER_FUSE`), rms_norm + mul (ggml-cuda's
  own fusion).

The goal is the small-kernel share (phase 0 below: ~6.9 ms of kernel time a token plus the gaps between them). Graph-level fusions (below) can take an estimated 4-6 ms of it
(half of the kernels, ~8-10% of a 55-60 ms token); a single hand-written layer kernel would take more and is not in
this plan (the matvecs are already at the memory roof, and the attention over the compressed rows is the hard part).

## Phase 0 - the kernel table of today (measure first)

The 2,500-kernel figure predates `ALMOND_HC_HEAD` and `ALMOND_ROUTER_FUSE`. Before writing a kernel:

1. A rocprofv3 trace of a forced Promessi Sposi run and of the 17K prompt, the configuration's flags
   (`local/bench-v41/trace-summary.py`), card 0's kernels grouped by layer and by the graph node that launched
   them: count, us a call, ms a token.
2. The same table for a kv-source layer, an indexer layer and an Engram layer (1, 14), which run different subgraphs.
3. Decide the order of phases 1-6 by ms a token, not by the order here.

Deliverable: a table in V41_EXACT_FAST.md. Half a day.

### Phase 0 result (2026-12-09)

`local/bench-v41/trace-attn-fusion.sh`: rocprofv3 kernel trace, the configuration's flags (`ALMOND_HC_HEAD=1
ALMOND_ROUTER_FUSE=1`), forced Promessi Sposi, 80 tokens minus 16 (`local/bench-v41/trace-summary.py`,
`local/sweep-attn-trace/`); power-tune on; 11.4 tok/s under the tracer. The 17K pair is not usable for busy time
(the 16-token run's prompt kernels do not cancel: -112 ms a token), only for counts, which match.
The `rocprofv3` on the PATH is ROCm 7.14's (`/etc/alternatives`) and records nothing from an engine on ROCm 10.2:
the script calls `/opt/rocm/core-10.2/bin/rocprofv3`.

Card 0: **2,818 kernels and 23.1 ms busy a token** (card 1: 72, 1.6 ms). By kernel, ms a token (calls a token):

| kernel | ms | calls | what |
| --- | ---: | ---: | --- |
| `mul_mat_vec_q` | 7.91 | 323 | the dense half's quantized products (weights at the roof) |
| expert kernels (`almond::kernels`) | 4.02 | 80 | the routed experts resident on card 0 (the tier, not this plan) |
| `dsv41_hc_head_f32` | 1.61 | 80 | the fused hyper-connection head |
| `__amd_rocclr_copyBuffer` | 1.19 | 377 | device copies (~9 a layer, 3.2 us each): state write-backs not aliased, the tier's copies |
| `flash_attn_tile` + `combine` | 1.04 | 80 | the attention |
| `mul_mat_vec_f` (BF16) | 0.85 | 67 | the router and the indexer's BF16 products |
| `rms_norm_f32` | 0.80 | 171 | |
| `quantize_q8_1` | 0.60 | 323 | one per quantized product: the same input (xn, fn, qr) quantized again for each |
| `concat_cont` | 0.58 | 151 | window ring + new row, K + compressed rows, masks |
| `topk_moe_cuda` | 0.55 | 40 | the fused router |
| `rope_norm` | 0.50 | 136 | |
| `dsv4_hc_pre` / `hc_post` | 0.50 | 161 | |
| `cpy_q_f32`, `set_rows` (q8_0), `cpy` F32->F16 | 0.65 | 176 | the KV ring / compressed rows as q8_0, the F16 casts for flash-attn |
| `lightning_indexer`, `argsort`, `top_k` | 0.42 | 25 | the indexer |
| `fake_quant`, `clamp`, `get_rows`, `pad`, `fill`, `bin_bcast`, swiglu, ... | ~1.1 | ~500 | |

Outside the products, the experts, the hc head and the attention (16.2 ms), **~6.9 ms a token of kernel time is in
~2,200 small kernels and copies**, plus the gaps between them inside the graphs (not in "busy"). That is the pool the
fusions below draw from: an estimated 3-5 ms a token if half of those kernels go.

What the table changes in the order:
- **Copies first** (1.19 ms, 377 a token): find which `ggml_cpy` / write-backs still run as `hipMemcpyAsync`
  device-to-device and alias them (`ALMOND_DENSE_ALIAS` covers only some outputs). No new kernel, bit-exact.
- **Quantize once per input** (0.60 ms, 323 a token): products sharing `xn` (q_a, kv, compressor, indexer.proj) or
  `fn` (shared expert up / gate) each quantize it again; one q8_1 copy per input would remove ~200 of them.
- Then fusions 1 (concat / casts / pad), 3 (rms_norm + rope + set_rows) and 4 (shared expert) as planned.

### Steps 1 and 2: the copies and the repeated quantization (2026-12-09, opt-in, off)

**Where the 377 copies come from.** `ALMOND_COPY_STATS=1` (diagnostic, ds41_dense.cpp `compute`) prints, once per
graph, the copy nodes ggml-cuda runs as a device-to-device memcpy. With rocprofv3's `--memory-copy-trace`
(`local/sweep-attn-copies/`): ~141 a token are the tier's host <-> card copies (66 D2H, 75 H2D: the router's ids, the
state for the CPU pool, inputs), ~120 the attention graph writing the hc head's three outputs (pre, post, comb) into
three state tensors, 40 the finish graph's copy into `x_state`, ~45 the router ids, the indexer's selections and the
Engram layers, the rest the VRAM cache's background promotions. At most ~200 of them can go; at ~3.2 us each plus
the gap after it, ~1-1.5 ms a token.

- `ALMOND_FINISH_ALIAS=1` (with `ALMOND_DENSE_ALIAS=1`): hc_post writes straight into `x_state`'s columns
  (`build_finish`). The finish graph's memcpy is gone in the copy stats; forced Promessi Sposi gives the same tokens.
- `GGML_CUDA_Q8_REUSE=1` (`tools/v41/ggml/q8-reuse.patch`, mmvq.cu): a single-column input read by several
  quantized products of one graph compute (the same tensor object and data) is quantized once into one of 16
  persistent 128 KiB slots; never allocated inside a capture. `quantize_row_q8_1_cuda` ignores src0's type, so the
  bits are the same.

Both on, rocprofv3 as phase 0 (`OUT=local/sweep-attn-q8 PROMPTS=sposi EXTRA=...`): card 0 2,818 -> 2,698 kernels a
token, `quantize_q8_1` 323 -> 243, copies 377 -> 337, busy 23.12 -> 22.76 ms (inside the run-to-run spread).
Only 2 of the ~8 quantizations a layer share an input object (q_a and kv on `xn`); the shared expert's up and gate
read `fn` but run as separate products. Forced Promessi Sposi, 300 tokens, two runs: argmax differences 7 and 5,
the same counts the configuration gives on the same two expert trajectories (55,269 / 55,406 VRAM hits): no change
in the tokens. Too small to see in tok/s; kept off, to be measured together with the next fusions.

### Step 3: the shared expert as one fused mat-vec (2026-12-09, opt-in, off)

`ALMOND_SHEXP_FUSE=1` (build_attn, one token on the card): gate and up are built right before a
`ggml_swiglu_clamp(gate, up, limit)`, the node order ggml-cuda's mat-vec + GLU fusion matches, so the two products,
the two clamps and the swiglu run as one `mul_mat_vec_q` (`ggml_cuda_op_swiglu_clamp_single`: min(gate, limit),
clamp(up, +-limit), silu(gate) * up - the steps the composite takes). rocprofv3 with all three switches
(`local/sweep-attn-shexp/`): 2,698 -> 2,538 kernels a token on card 0, `mul_mat_vec_q` 323 -> 283 calls, the clamps
and the swiglu gone. The busy times of two traces differ by ~7% on every kernel, the ones not touched too (the
card's clock between runs), so the speed is measured below, not from the traces.

**The three switches together** (`GGML_CUDA_Q8_REUSE=1 ALMOND_FINISH_ALIAS=1 ALMOND_SHEXP_FUSE=1`) against the
configuration, `ab-dense-levers.sh`, 3 rounds alternated, power-tune on, `ALMOND_ATTN_PROF=1` (`local/sweep-fuse-1209/`):

| | dense call, ms a token, 17K | Promessi Sposi | tok/s 17K | tok/s Promessi Sposi |
| --- | --- | --- | --- | --- |
| the configuration | 22.50 / 23.05 / 35.04 | 25.37 / 24.51 / 25.90 | 11.90 / 17.22 / 14.35 | 9.28 / 12.42 / 11.58 |
| the three switches | 21.94 / 29.76 / 23.03 | 23.92 / 23.63 / 23.55 | 17.72 / 16.34 / 16.93 | 11.72 / 11.99 / 12.13 |

Medians: 17K 23.05 against 23.03 ms (the same; one disturbed round in each arm), Promessi Sposi 25.37 against 23.63
(-1.7 ms, -7% of the dense call; the two arms' rounds do not overlap). The tok/s follow the file-tier waits more
than the dense half (the configuration's 17K went 11.9 -> 17.2 between rounds). Argmax differences 1 (17K) and 5
(Promessi Sposi) in every one of the 12 runs: the same tokens.

### Step 4: the K / mask assembly as one kernel (fusion 1, 2026-12-09, on in the configurations)

`ALMOND_KV_GATHER=1` (build_attn, one token on the card): `ggml_dsv41_kv_gather` (new op `GGML_OP_DSV41_KV_GATHER`,
`tools/v41/ggml/dsv41-kv-gather.patch`, kernel in ggml-cuda/dsv4-hc.cu) writes the F16 K [DH, M] and the F16 mask
in one launch: the window rows from the q8_0 ring or the new row, the compressed rows by `sel`, the zero pad rows to a
multiple of 256 with mask -inf. It replaces the ring cast, the concat with the new row, the two `get_rows`, the K and
mask concats, `pad`, `fill` and the two F16 casts (about 10 kernels a layer). The arithmetic is the composite's:
float(q) * d for Q8_0 as `dequantize_q8_0`, one round to F16. Caches F32, F16, BF16 and Q8_0; with `--kv-fp4`
(NVFP4 rows) the composite runs.

`test_ds41_kvgather --cuda` (src/ds41): against the composite on the card, 4 cache types x 0 / 7 / 512 / 1,000
compressed rows: K and mask identical bit for bit in 16 of 16 cases.

Against the configuration with steps 1-3 on, `ab-dense-levers.sh`, 3 rounds alternated, power-tune on,
`ALMOND_ATTN_PROF=1` (`local/sweep-kvg-1209/`):

| | dense call, ms a token, 17K | Promessi Sposi | tok/s 17K | tok/s Promessi Sposi |
| --- | --- | --- | --- | --- |
| steps 1-3 | 21.93 / 22.36 / 21.69 | 18.72 / 18.70 / 18.75 | 20.21 / 19.94 / 20.38 | 25.81 / 25.94 / 24.48 |
| + `ALMOND_KV_GATHER` | 20.68 / 22.89 / 20.13 | 17.09 / 17.03 / 17.06 | 16.36 / 20.26 / 20.91 | 25.14 / 21.98 / 27.00 |

Promessi Sposi -1.66 ms a token (-9% of the dense call; the rounds do not overlap), 17K -1.25 ms on the medians (one
disturbed round). The tok/s spread (one slow round in each prompt) is larger than the gain. Argmax differences 1
(17K) and 5 or 7 (Promessi Sposi) in both arms, the counts the reference streams give: the same tokens. Put in
`local/ds41-local*.json`.

### Step 5: rms_norm + mul + rope as one kernel (part of fusion 3, 2026-12-09, opt-in, off: no gain)

ggml-cuda already fuses rms_norm -> mul -> rope (`rms_norm_mul_rope_f32`, the same sum and the same formulas as the
separate kernels) but refused a rope with `ggml_rope_set_offset`, and the engine put a reshape between the mul and the
rope. `GGML_CUDA_ROPE_OFFS_FUSE=1` (`tools/v41/ggml/rope-offs-fuse.patch`: the fused kernel takes the offset, NORMAL
mode, angles from the relative index as `rope_norm`) and `ALMOND_NORM_ROPE=1` (build_attn: the reshape before the
norm, the position views expanded first) fuse the window key (every layer) and the indexer key (kv sources).
`test_ds41_normrope --cuda`: the same output hash with and without the fusion on 8 cases (rows 512 / 128, with and
without YaRN, 1 and 5 tokens); rocprofv3 shows `rms_norm_mul_rope_f32` in place of `rms_norm_f32` + `rope_norm`.

Against the configuration (steps 1-4 on), `ab-dense-levers.sh`, 3 rounds, power-tune on (`local/sweep-nr-1209/`):
dense call Promessi Sposi 17.09 / 17.03 / 17.02 against 17.00 / 17.06 / 17.05 ms a token, 17K 20.05 / 20.14 / 20.25
against 20.98 / 20.98 / 19.99; tok/s within the spread; argmax differences as the reference. No gain (~60 kernels a
token of ~2 us each, inside the noise): kept off, not in the configurations.

## The fusions (each an opt-in ggml op, decode n = 1, HIP only)

Each is a patch in `tools/v41/ggml/` (as `dsv41-hc-head.patch`), applied to the vendored ggml, switched by an
`ALMOND_*` variable, with a CPU reference test in `src/ds41/test_ds41_*.cpp`. The prompt path (n > 1) is not touched.

| # | what it merges (build_attn, ds41_dense.cpp) | kernels now (estimate, to be read off phase 0) | exactness |
| --- | --- | ---: | --- |
| 1 | **K/mask assembly**: window gather (`concat` ring + new row, `get_rows`), compressed rows (`get_rows` by `sel`), `concat` K, `concat` masks, `pad` + `fill`, the two casts to F16 -> one kernel writing F16 K [DH, M] and the F16 mask | ~10 | bit-exact (copies and casts) |
| 2 | **Indexer selection**: the visibility mask (`repeat`, `add`, `step`, `log`, `cast`) computed inside the lightning indexer from `nvis`; `top_k` + `cast` + `argsort` + 2 `get_rows` -> a top-k that writes sorted ids and their mask | ~9 | the same set and order (ids sorted ascending, as now) |
| 3 | **Norm + RoPE epilogues**: `kv` (rms_w, rope, ring `set_rows`), `q` (rope after q_b), the indexer key (rms_w, rope, `set_rows`), the compressed latent (rms_w, rope, `set_rows`) | ~12 | bit-exact if the norm's sum keeps its order |
| 4 | **Shared expert**: gate and up as one product (weights concatenated at load), clamp + clamp + swiglu in one kernel | ~4 -> 2 | bit-exact |
| 5 | **Attention output**: de-RoPE + the permutes around `attn_output_a` | ~3 | bit-exact |
| 6 | **Engram gate** (layers 1 and 14 only): the 14 ops from the two rms_norms to the gated add | ~14 on 2 layers | the sums' order may change |
| 7 | **hc_post -> hc head -> hc_pre -> ffn_norm** chain | ~4 | the sums' order may change |

Order by expected gain a token (phase 0 decides): 1 and 3 run on every layer; 2 on the indexer layers; 6 on two.

## How each step is gated

- **Same arithmetic**: the unit test against ggml's composite on random inputs, every layer kind (kv source,
  indexer, ratio 0/1/2), max abs difference 0 for the bit-exact ones.
- **Same tokens**: forced runs on the reference streams (`local/bench-v41/ab-dense-levers.sh`), argmax differences
  against the configuration's own run-to-run noise (2 / 300 on Promessi Sposi); for steps whose sums change order,
  the five-prompt check used for `ALMOND_HC_HEAD` (926 tokens).
- **Speed**: `ALMOND_ATTN_PROF=1` dense call ms a token, and tok/s at 17K and 64K, 3 rounds alternated, power-tune on.
- Lucebox PPL does not see these (its prompts take the batched path); the decode-path checks above are the gate.
- Each step goes into `local/ds41-local*.json` only if it measured faster, with the numbers in V41_EXACT_FAST.md.

## Risks

- ggml's graph capture keys on node pointers: a new op must keep its params stable between tokens (the window and
  `sel` offsets change every token - pass them as device tensors, not op params), or the graph re-captures each step.
- The flash-attention path wants M a multiple of 256 (the pad); fusion 1 must keep that layout.
- The indexer's top-k must keep the canonical ascending order (ds41_dense.cpp, the argsort after `ggml_top_k`), or
  runs stop being reproducible from the first attended compressed row.
- Several steps may each land inside the run-to-run spread (~1-2 ms); they are measured together as well as alone.

## Effort (estimate)

Phase 0: half a day. Fusions 1-3: 2-3 days each with tests. 4, 5, 7: a day each. 6: a day. Measurement: half a day
a step.
