# Hy4-flash from the EXL3 pack alone: plan (2026-12-03)

Today `--exl3-experts` takes only the routed experts from 0xBakeer's EXL3 3.08 bpw pack and everything else from
Maya-S's GGUF (EXL3.md). The goal: Almond runs Hy4-flash from the pack directory alone, as the Strata fork does,
so `local/fetch.sh` downloads only the pack (plus, for MTP, the one block the pack lacks).

## What the pack holds (inventory, 2026-12-03)

| part | in the pack | today in Almond |
| --- | --- | --- |
| routed experts, 41 layers x 512 (gate / up / down) | EXL3 ~3 bit, 52.3 GiB | from the pack |
| attention: `q_a`, `q_b`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`, `linear_gate` (42 layers) | EXL3 5 bit | Maya-S GGUF |
| shared expert (41 layers), layer 0's dense MLP, `routed_expert_up/down_proj` | EXL3 5 bit | Maya-S GGUF |
| indexer query projection (12 layers) | EXL3 3 bit | Maya-S GGUF |
| rest of the indexer, router (`gate.weight` F16, `e_score_correction_bias`), norms, sinks, hyper-connections | unquantized | Maya-S GGUF |
| `lm_head` | EXL3 5 bit | Maya-S GGUF |
| `embed_tokens` | BF16, 742 MB | Maya-S GGUF |
| Engram modules (layers 1, 11, 21, 31): projections and norms | unquantized | Maya-S GGUF |
| Engram tables | `engram.layers.<i>.safetensors`, 4 x ~9.5 GiB, a "ring" of mul1 trellis rows (K 5, row 96; relative error 0.032-0.041 against the source) | Maya-S GGUF (FP8) |
| DFly2 drafter (5 layers, hidden correction, MTP fusion, confidence head) | EXL3 3 bit | Tencent's BF16 shard, converted |
| image encoder (27 ViT layers) | EXL3 5 bit | the separate BF16 mmproj |
| MTP block (layer 42) | **not in the pack** | Tencent's block from the Maya repository (7.5 GB) |
| tokenizer, chat template | `tokenizer.json`, `chat_template.jinja` | extracted from IQ2_AH's GGUF |

The fork reads all of it with `strata::hy4x::Checkpoint` (`src/program/hy4_exl3.{hpp,cpp}`, MIT): it maps every pack
tensor onto the GGUF name the runner uses, keeps norms and small vectors as F32, splits `kv_b_proj` into the per-head
`attn_k_b` / `attn_v_b`, stacks the Engram projections, decodes Engram rows (`decode_ring`) and reconstructs any trellis
linear to fp16 on the CPU (`reconstruct`, bit-identical to Strata's reference decode). Its header says every tensor was
checked against the split GGUF of the same model. That reader is what Almond would build on.

## Phases

**A. Load the pack (no Maya-S), dense weights reconstructed.** `--hy4 -m DIR` with a directory opens the pack through
the pack reader `Checkpoint` (src/exl3/hy4/pack_reader.cpp); the trunk's non-expert linears are
reconstructed to fp16 at load and kept as Q8_0 on the cards (as `--dense-q8` keeps Maya-S's), the small tensors as F32,
`embed_tokens` as it is; the Engram reader gathers ring rows through `decode_ring` on the host (RAM or SSD, as now); the
tokenizer and chat template from the pack. The graph does not change. Cost: Q8_0's error on top of the 5-bit EXL3
values (small next to EXL3's own); measured by KL from the Q8_0 reference before anything else. CPU only until the first
run. About 2-3 days.

**B. The dense linears on EXL3 kernels.** The projections of phase A stay in the pack's trellis on the cards and run
through EXL3 kernels as `ggml_ext` ops: decode GEMVs and the prompt path's WMMA GEMMs from the fork
(`hy4_gpu.hip`, `hy4_prefill_dense.cuh`), checked shape by shape against the reconstruction. Exact pack weights and
5 bits instead of Q8_0's 8.5 on the cards: room for more resident experts. About 3-5 days, mostly on the cards.

**C. The rest from the pack.** DFly2 from its EXL3 layers instead of Tencent's BF16 shard; the image encoder from the
pack's ViT. The MTP block stays a separate download (the pack has none). About 1-2 days.

Every phase opt-in; `local/hy4-exl3-local.json` and the `hy4-exl3` fetch item move to the pack alone at the end of A.

## Phase A, first steps without the cards

1. Build Strata's `Checkpoint` (and its CPU EXL3 library) into a check tool in `tools/hy4/exl3/`.
2. Reconstruct a few trunk tensors of each kind and compare them with the Q8_0 GGUF's (`models/hy4-q8`), name by name:
   relative error per tensor, to confirm the mapping and the layouts the graph expects.
3. Decode a few Engram rows per module and compare them with the Q8_0 GGUF's Engram rows for the same ids.
4. Then the loader in the engine.

### Step 1-2 done (2026-12-03, CPU only)

`tools/hy4/exl3/exl3_pack_check.cpp` (built by hand, as the layer probe; today against `src/exl3/hy4/pack_reader.cpp` and
`libalmond_exl3_cpu.a`, ggml's CPU library) opens the pack with the fork's
`Checkpoint`, loads layers 0, 1, 2, 11, 41 and the head, and compares every weight the reader gives with the same tensor
of the Q8_0 GGUF: 173 tensors, every name and shape matching the graph's (the reader's `dense` is a MoE layer's shared
expert). Relative L2 from the Q8_0, by kind:

| kind | relative L2 from Q8_0 |
| --- | --- |
| norms, router (F16 in the pack), expert bias, sinks, hc base / scale, indexer norms and APE, Engram vectors | 0 |
| hc `fn`, indexer key / proj / compressor, `engram_kv`, `token_embd` (unquantized in the pack) | 0.005-0.006 (the Q8_0's own rounding) |
| EXL3 5-bit linears: attention `q_a` / `q_b` / `kv_a_mqa` / `gate` / `output`, `attn_k_b` / `attn_v_b` (reconstructed to BF16 by the reader), shared expert, `ffn_routed_up` / `down`, layer 0's MLP, `output` | 0.034-0.046 |
| EXL3 3-bit indexer query (`indexer.attn_q_b`) | 0.152-0.173 |

So the reader gives the graph everything it reads, by the GGUF's names and shapes; the EXL3 rows are the pack's own error
(5 bits against the Q8_0's 8.5). Not checked yet: the Engram table rows (`decode_ring`) against the GGUF's, by hashed id.

### Step 3 done: the Engram rows (2026-12-03, CPU only)

`exl3_pack_check EXL3_DIR REF.gguf --engram GEOM.txt` (GEOM.txt: the GGUF's `ple.head_offsets` and
`ple.head_vocab_sizes`): for each of the 4 modules and 16 heads, 64 random rows of the pack's ring (`decode_ring`)
against the same rows of the Q8_0 GGUF's FP8 table `per_layer_token_embd` (96 x 660,006,416).

- Rows and offsets match exactly: each module's ring has the GGUF's rows for its layer (164,994,380 / 164,999,008 /
  165,004,086 / 165,008,942) and each head starts where the GGUF's head offset, rebased to the module, says.
- The values match up to a scale: RMS-normalized, the pack's rows are 0.0353-0.0362 relative L2 from the GGUF's (the
  pack's own `rfn_vs_target` is 0.032-0.041); their RMS is 0.0051-0.0055 times the FP8 rows'.

Open before phase A uses the ring: which scale the graph expects. It RMS-normalizes each row (`engram_lookup_norm`), so
the scale only matters through the norm's epsilon; the GGUF's FP8 rows are the converter's scaled copy, the pack's are
in the checkpoint's own scale (its target is the source rows). To settle on the first GPU run: Engram from the ring as
it is against the ring rescaled to the FP8 rows' RMS, by KL from the Q8_0.

## Phase A: the loader (design, not written yet)

- `--hy4 -m DIR` with a directory (or `--exl3-pack DIR`): `Hy4Engine::load` opens `strata::hy4x::Checkpoint` instead of
  the GGUF; the geometry (`Hy4Geometry`) from the pack's `Config` and `Engram` (layers, heads, hash multipliers, vocab
  sizes, offsets, token map) instead of the GGUF metadata.
- Weights: for each name the graph's `W()` asks, the reader's tensor; trellis linears reconstructed to fp16 (`reconstruct`)
  and quantized to Q8_0 into the card's buffer (the place `--dense-q8` fills from the GGUF), BF16 / F32 ones copied as the
  GGUF path copies them; the routed experts as now (`--exl3-cache`).
- Engram: the host gather reads ring rows through `decode_ring` (from the mapped `engram.layers.*.safetensors`, RAM or
  SSD as `--engram-place` says) instead of FP8 rows.
- Tokenizer and chat template: from the pack's `tokenizer.json` / `chat_template.jinja` (the server's tokenizer folder).
- MTP: the separate block (`models/hy4-mtp`) as now; DFly2: Tencent's converted GGUF as now (phase C moves both).


## The EXL3 code inside Almond (2026-12-03)

The fork's code Almond uses is now part of the tree, under Almond's names: `include/almond/exl3/` (the EXL3 model and
safetensors readers, the CPU decode, the GPU kernels' header, the HIP shim) and `src/exl3/` (`gpu/exl3.cu`,
`cpu/exl3.cpp`, `cpu/exl3_moe.cpp`, `hy4/pack_reader.cpp` and its headers), 22 files, namespace `almond::exl3`, macros
and environment variables `ALMOND_EXL3_*`; `src/exl3/LICENSE` keeps the original MIT notice, as the license requires.
CMake builds them with `ALMOND_EXL3` (ON by default: libraries `almond_exl3_gpu`, `almond_exl3_cpu`, `hy4_pack`);
`ALMOND_STRATA_DIR` and the external checkout are gone. The engine binary has no reference to the external tree.

## Phase A: the loader, written (2026-12-03, CPU-checked)

`src/hy4/hy4_pack.{hpp,cpp}`: `--hy4 -m DIR` with a pack directory (and `--mtp-from` for the model's metadata) builds the
trunk image in a memfd and the engine opens it as a GGUF; the routed experts default to the same directory
(`--exl3-experts`), the Engram rows come from the rings (`HY4_ENGRAM_RING_SCALE` multiplies them; 1 by default). The
image takes the MTP file's metadata minus its block (block_count 42, nextn 0, per-layer arrays cut), the pack's token
map, chat template and BOS id.

`tools/hy4/exl3/pack_image_check.cpp` (CPU): builds the image (1,256 trunk tensors, 8.00 GiB, 181-192 s), reads its
geometry as the engine does and compares it with the Q8_0's: 42 layers, the same token map (0 entries differ), and all
1,256 tensors present with the reference's names and shapes, none extra; values within Q8_0-of-EXL3 error except the
12 indexer query projections (3-bit EXL3, 0.15-0.17 as measured above). Not run on the cards yet.

### Phase A on the cards: the first run (2026-12-03, factory settings)

`--hy4 -m models/hy4-exl3-3.0 --mtp-from models/hy4-mtp/Hy4-Flash-mtp-BF16.gguf` with the measurement flags of EXL3.md
(`--exl3-cache --exl3-prefetch`, `--ubatch 1024`, `--engram-place ssd`), `--ppl` 16,384 at 8,192 against the Q8_0
(`q8-8192.bin`). No Maya-S file is read. `hy4_generate.cpp` takes the shapes it needs from the `--mtp-from` GGUF when
`-m` is a directory. The image build takes 187-190 s at load.

| | KL from Q8_0 | top-1 | ppl |
| --- | ---: | ---: | ---: |
| the pack alone, Engram rings as they are (`HY4_ENGRAM_RING_SCALE` 1) | 0.3332 | 81.59% | 46.34 |
| the pack alone, rings times 189 (the FP8 rows' RMS) | 0.3312 | 81.62% | 46.84 |
| Maya-S's dense part + the pack's experts (the same day, the same flags) | 0.3208 | 81.76% | 43.31 |
| Maya-S alone | 0.5354 | 75.20% | 40.38 |

The ring scale barely matters (0.6% KL, through the norm's epsilon), so it stays 1. The pack alone is 3.9% further from
the Q8_0 than with Maya-S's dense part: its dense linears are 5-bit EXL3 (0.034-0.046 from the Q8_0, step 2) quantized
again to Q8_0 here, against Maya-S's higher-bit dense tensors. Phase B (those linears on EXL3 kernels, no Q8_0 on top)
removes the second rounding; whether that closes the 3.9% is to be measured.

## Phase B: the dense linears from their trellis (2026-12-03/04)

`--exl3-dense` (with `-m DIR`): the trunk's EXL3 linears (attention `q_a` / `q_b` / `kv_a_mqa` / `gate` / `output`, the
indexer's query, layer 0's MLP, the shared expert, `ffn_routed_up` / `down`; 430 of them, 3.24 GiB) stay in their trellis
on their layer's card, uploaded before the expert cache takes the rest; the image keeps the head, `attn_k_b` / `attn_v_b`
and the unquantized tensors (2.50 GiB, built in 11 s instead of 190). The graph calls them through `mm()`: a
`ggml_ext_moe` of one expert of weight 1 a token. 1-8 tokens run the multi-row trellis GEMV; a prompt step decodes the
codebook values W_hat only (`exl3_decode_what`, added to `src/exl3/gpu/exl3.cu`) and computes
`y = svh . H(W_hat^T . H(suh . x))` (W = diag(suh) H W_hat H diag(svh)) with one hipBLAS GEMM between two 128-block
Hadamard kernels on the activations. `tools/hy4/exl3/dense_check.cpp` checks each against the CPU reference decode:
relative L2 0.0002-0.0004 for 1, 4 and 1,024 tokens (q_a, kv_a with its 576 of 640 outputs, layer 0's ffn_down, the 3-bit
indexer query).

Found on the way: `has_indexer()` read the indexer's query projection from the file, so with it kept in the pack the
12 indexer layers ran as full attention (KL 0.49); it now also looks in the pack. The fork's GPU reconstruction
(`exl3_reconstruct_weight`, two `cudaMalloc` a call and single-thread Hadamard blocks) was the first prompt path: 75.7 s
and an out-of-memory abort at 2,048-token steps; the rotation path replaced it.

`--ppl` 16,384 at 8,192 against the Q8_0:

| | KL | top-1 | time |
| --- | ---: | ---: | ---: |
| `-m DIR`, dense linears as Q8_0 in the image | 0.3332 | 81.59% | 35.0 s |
| `-m DIR --exl3-dense`, prompt through the GPU reconstruction | 0.3198 | 81.68% | 75.7 s |
| `-m DIR --exl3-dense`, rotation GEMM, steps of 2,048 | 0.3200 | 81.78% | 43.0 s |
| `-m DIR --exl3-dense`, rotation GEMM, steps of 1,024 (three runs) | NaN; 0.3203; 0.3213 | 82.03 / 81.61% | 43.3 s |
| Maya-S's dense part + the pack's experts | 0.3208 | 81.76% | |

Caution: after these runs the cards were found undervolted (-150 mV) and overclocked (3,000 / 1,300 MHz) again, the
settings that gave NaN and run-to-run differences on 2026-12-02; when they were switched back is not known, so the NaN
and the spread above are not attributed to the code. The 2,048-step speed (43 s against 35 s with Q8_0 linears) is the
prompt path's cost still open: the W_hat decode runs for each linear at each step.

Repeated with the cards back at factory settings (2,500 / 1,250 MHz, 0 mV), two runs each, every run identical to its
pair:

| `--ppl` 16,384 at 8,192 | KL from Q8_0 | top-1 | time |
| --- | ---: | ---: | ---: |
| `-m DIR`, dense linears as Q8_0 in the image, steps of 1,024 | 0.3282 | 81.90% | 36.9 s |
| `-m DIR --exl3-dense`, steps of 1,024 | 0.3211 | 81.88% | 49.4 / 48.3 s |
| `-m DIR --exl3-dense`, steps of 2,048 | 0.3201 | 81.78% | 48.1 / 47.3 s |

No NaN: the one of the table above was the overclock. `--exl3-dense` is 2.2% closer to the Q8_0 and 30% slower on
prompts (the W_hat decode of each of the 430 linears at each step); decode speed not measured yet.

### Phase B through the server (2026-12-03, factory clocks)

Two fixes before it ran at all: the dense GEMV kept one scratch for both cards (card 1 hung on its first 1-8 token
step; now one per card), and the scheduler could run a dense node on the card that does not hold its trellis (illegal
memory access with `--dfly`; each node is now pinned to its layer's card).

`-m models/hy4-exl3-3.0 --exl3-dense --exl3-cache --exl3-prefetch --ubatch 1024 --dfly ... --mtp-n 3 --draft-auto`,
`local/hy4-exl3-bench.py`, two server starts:

| | decode code | decode prose | prefill 8.5K |
| --- | ---: | ---: | ---: |
| pack alone, `--exl3-dense` | 19.7 / 20.4 tok/s | 13.3 / 13.2 tok/s | 375 tok/s |
| Maya-S trunk + EXL3 experts (same day) | 35.1 / 35.6 | 23.0 / 23.2 | 515 |

Rounds take 127-160 ms against 72-97 ms on the Maya-S runs (engine log, same prompts), with similar acceptance: the 430 dense linears as separate custom-op nodes cost more than
their Q8_0 matrices at decode. Not the default; the configuration stays on the Maya-S trunk.

Decode alone (`--prompt-ids` 69 tokens, `-n 128`, no drafter, same flags): pack with Q8_0 linears 24.3 tok/s, Maya-S
trunk 22.7, `--exl3-dense` 11.7. Each dense node had its own two dummy inputs (860 host copies a step); one pair per
card and token count: 16.9 tok/s. A kernel trace of the `--exl3-dense` decode shows about 760 fp32 hipBLAS GEMMs a
token that the Q8_0 run does not have: the next thing to find.

Where the rest goes (rocprofv3 kernel trace, last 2 s of a 64-token decode, same flags): the EXL3 GEMV kernels
(`rdna_dense_gemv_kernel` + postscale) take about 19 ms a token for the 3.24 GiB of trellis, about 18% of the cards'
bandwidth: the trellis decode is compute-bound at one token. The Q8_0 linears' `mul_mat_vec_q` take about 8.3 ms a
token. The wide linears (`nj >= 512`, the pre-Hadamard variant) average 115 us a call, the others 44 us. So
`--exl3-dense` stays opt-in; the pack alone with its linears made Q8_0 at load (no `--exl3-dense`) decodes at 24.3 tok/s
(Maya-S trunk 22.7) with KL 0.3282 (Maya-S 0.535).

### `--exl3-dense` through the server: kept off (2026-12-14)

`local/hy4-local.json` (two cards, 128K, power-tune on, both PCIe links at their best) against the same with
`--exl3-dense`, arms alternated, 2 rounds; decode = `speed.py`'s three prompts (600 tokens), prefill = one 16,594-token
prompt:

| | decode tok/s | prefill tok/s |
| --- | --- | ---: |
| dense linears as Q8_0 (the configuration) | 26.7 / 28.1 / 26.8 (27.2), 28.0 / 28.4 / 27.8 (28.1) | 543.2, 532.1 |
| `--exl3-dense` | 22.4 / 22.3 / 21.3 (22.0), 20.9 / 21.6 / 22.1 (21.5) | 419.7, 343.0 |

-22% decode and -21 to -36% prefill for KL 0.320-0.321 against 0.328 (above): the Q8_0 linears stay the default,
`--exl3-dense` an option.

### The served configuration: the pack alone (2026-12-03)

`local/hy4-exl3-local.json` now runs `-m models/hy4-exl3-3.0` with its linears made Q8_0 at load (no Maya-S, no
`--exl3-dense`), tokenizer `models/hy4-exl3-3.0/tokenizer` written by `tools/hy4/pack_tokenizer.py` from the pack's
Hugging Face files (byte for byte the tokenizer `tools/almond_tokenizer.py` extracts from Maya-S's GGUF; the chat
template is the pack's own). `tools/hy4/serve/serve_hy4.py` reads the special tokens' suffix from the template
(`:opensource` for Tencent's release, `:6124c78e` for AngelSlim's GGUFs). `local/fetch.sh hy4-exl3` no longer needs
item `hy4`: the pack, Tencent's MTP block and the DFly2 drafter, 105 GB.

Through the server (factory clocks, `local/hy4-exl3-bench.py`, two starts, `--dfly --draft-auto`, ubatch 1024):

| | decode code | decode prose | prefill 8.5K | KL from Q8_0 (16K) |
| --- | ---: | ---: | ---: | ---: |
| pack alone, Q8_0 linears | 33.7 / 34.0 tok/s | 22.5 / 22.4 | 522 tok/s | 0.3282 |
| Maya-S trunk + EXL3 experts (before) | 35.1 / 35.6 | 23.0 / 23.2 | 515 | 0.321* |

\* Maya-S dense with EXL3 experts, measured earlier in this file; Maya-S alone 0.535.

### Maya-S removed (2026-12-03)

`local/hy4-local.json` (and `-vision`) are now the pack-alone configuration above; `local/hy4-exl3-local.json` and
its router entry are gone, and `local/fetch.sh hy4` downloads the pack. The image encoder's text side is
`models/hy4-exl3-3.0/hy4-vocab.gguf` (`tools/hy4/vocab_gguf.py`: the MTP block's metadata plus the pack's tokenizer,
no tensors; `almond-vision` opens it with `vocab_only`): a picture of a red square and a blue circle, greedy, gave the
same answer word for word with Maya-S's shard and with it. Maya-S's files (`models/hy4-maya-s`, 109 GB) moved to the
trash.

## Start time: the trunk image saved on disk (2026-12-03)

The pack's 8 GiB trunk image (linears made Q8_0 on the CPU) was rebuilt on every start. It is now saved beside the
pack as `.almond-trunk-<key>.gguf`, the key a hash of the image's header (so of the flags that shape it) and of the
pack's and MTP GGUF's names, sizes and times; a start reads it back when its size and header match, else rebuilds it
(written to `.part`, renamed when complete; older images of the pack removed). `HY4_PACK_NO_SAVE=1` keeps it in memory
only, as before. Server, `local/hy4-local.json`, factory clocks, time from launch to `/v1/models` answering:

| start | image | experts' arena | upload | ready |
| --- | --- | --- | --- | --- |
| first (built, saved) | 189.2 s | 31.9 s | 34.8 s | 226.6 s |
| second (read back) | 5.7 s | 29.6 s | 35.4 s | 44.3 s |

The ggml message "not capturing this graph any more" is printed once when captures go off for the process
(`tools/v41/ggml/graph-captures-off-said-once.patch`) instead of once per new graph.

## 256K context: the reserve per card (2026-12-04)

At `-c 262144` with `--reserve-mib 2000` card 0 had 0.40 GiB free: the ubatch-1024 compute buffer (3.96 GiB) failed
to allocate, the engine fell back to a 748 MiB one and a 33.5K prompt read at 110 tok/s. `--reserve-mib N,M` now takes
one value per card (in `--gpus` order; one value is every card, as before). Server, 8.5K prompt, cards at 3000 / 1300
MHz and 0 mV (not factory clocks):

| reserve | experts resident (card 0 / card 1) | prefill | decode code | decode prose |
| --- | --- | --- | --- | --- |
| 32K, 2000 | 191 a layer x 31 / 512 x 10 | 522 tok/s | 34.0 | 22.4 |
| 256K, 2000 | 191 x 31 / 512 x 10 | 110 tok/s (33.5K prompt) | - | - |
| 256K, 5500 | 122 x 36 / 512 x 5 | 470.7 tok/s | 28.0 | 20.5 |
| 256K, 5500,2000 | 144 x 31 / 512 x 10 | 513.3 tok/s | 30.1 | 21.3 |

The served configuration is 256K with `--reserve-mib 5500,2000`. With the cards undervolted (-150 mV) the 256K
prompt hung after 1.5-4.6K tokens.

## Garbage after a long prompt: the rings were reused (2026-12-04, factory clocks)

Every answer after a long prompt (8.5K, then a new short conversation) came out as garbage, at 32K as at 256K, with
or without the conversation disk. The server keeps the prefix a new prompt shares with the context (the chat
template's first tokens) and `truncate()` kept those rows; but the sliding layers keep their KV in a ring of `r_swa`
rows and the indexer its token rows in a ring of `r_tok`, and the long prompt had overwritten the rows the kept
positions need. `truncate()` now computes the prefix again (n = 0) when a position written since (`hiw`) reached the
ring rows of the kept prefix's last `swa` (or `2 * kpool`) positions; a conversation that only grows keeps its prefix as
before. The same server sequence (decode, prefill 8.5K, decode) at 32K: before, the answers after the prompt were
garbage; after, code and prose as in the first answers, 30.5 / 23.3 tok/s.

The conversation disk (`local/hy4-slots`) also resumed a conversation by its tokens alone, so a file saved by another
configuration (Maya-S, IQ2_AH, or a broken run) was read into this one. `serve_hy4.py` now keeps each configuration's
conversations in a sub-folder named by a hash of the engine arguments that shape the rows (placement and speed flags
left out); older files stay where they were and are no longer read.

`--kv-lend` (opt-in, with `--exl3-cache`): the full layers' KV rows the context has not reached hold extra resident
expert slots on their card (413 on card 0 at 256K), given back (zeroed) when the context reaches them. Text correct
across the sequence above; speed at 256K, 5500,2000, decode code / prose: 30.3 / 20.5 before the prompt, 27.1 / 21.2
after, against 30.1 / 21.3 without it - no gain measured (the lent slots start empty and fill as decode misses), so
it stays off.

### The rings copied at the end of each prompt (2026-12-05)

With the fix above, a chat recomputed its whole prompt on most turns: the client sends the history back without the
thinking, so the common prefix ends where the last prompt ended, and the answer (more than about 1,000 tokens past it)
had overwritten the rings. Larger rings would slow every token (the sliding layers read their whole ring). Instead the
engine copies the sliding rings and the indexer's token rings at the end of each prompt (`Hy4Engine::mark()`, called by
the server; device to device, about 1.8 MB per sliding layer and 1 MB per indexer layer, counted in the placement
budget), and a request that keeps that prompt as its prefix takes them back; a prefix that runs a few tokens into the
answer is cut back to the prompt's end.

Checked at factory clocks, 256K configuration without the drafters (their verification batches tokens differently in
the two runs, which changes the numerics by itself), greedy: a prompt answered with 3,000 tokens and then a second
question, against the same prompt answered with 1 token and the same second question. Both resumed 79 tokens from
the cache, the first through the copy (`HY4_RING_DEBUG=1`: "rings taken back"); the 300-token answers are identical
byte for byte. With the drafters on, the answers part after about 290 characters at a near tie, both coherent.

## Gather-attn on non-DFly layers, pinned EXL3 metadata, and RDNA3 DPP (2026-12-18, factory clocks)

Three opt-in / zero-loss changes on the 128K EXL3 3.0 bpw path (`local/hy4-local.json`, `local/hy4-local-vision.json`,
and the two env flags on `local/hy4-256k-local*.json`):

1. `HY4_GATHER_NON_DFLY=1` (`src/hy4/hy4_engine.cpp`): `--gather-attn` previously checked global `dmask.empty()`, which
   silently disabled it on all 37 non-DFly sparse layers whenever `--dfly` was passed. Checking `!dfly_layer(il)` drops
   ROCm0 compute buffers from `2,149 MiB` to `672 MiB` (-1.44 GiB).
2. `HY4_EXL3_PIN_META=1` (`src/hy4/hy4_exl3.cu`): packs `kgroups`, `krows`, `kdst`, and `kmats` into one contiguous
   pinned host/device buffer (`hipHostMallocPortable`), replacing 4 unpinned `hipMemcpyAsync` calls and 2 heap
   allocations per layer with 1 pinned copy.
3. RDNA3 DPP warp reductions in `src/hy4/hy4_exl3.cu` and `third_party/llama.cpp/ggml/src/ggml-cuda/common.cuh`
   (opt-out `ALMOND_HIP_NO_DPP` / `GGML_HIP_NO_DPP`).

With 1.44 GiB freed from ROCm0 compute buffers at 128K, `--reserve-mib 1800,1500` (down from `3500,2000`) raises Card 0
EXL3 experts from 177 to 200 per layer (`10,942 -> 11,632` total resident, `52.1% -> 55.4%`) while leaving `0.95 GiB`
free on card 0 and `2.40 GiB` free on card 1.

2-round alternated server A/B (`local/bench-v41/serve-ab.py`, `power-tune on`, `temp=0`, factory clocks and voltage):

| Case | Baseline (`3500,2000`) | Optimized (`1800,1500` + env) | Delta |
| --- | --- | --- | --- |
| `short` decode | 22.9 / 23.5 (mean 23.2 tok/s) | 24.1 / 24.1 (mean 24.1 tok/s) | +3.9% |
| `18K` prefill | 483.2 / 481.9 (mean 482.6 tok/s) | 511.9 / 520.1 (mean 516.0 tok/s) | +6.9% |
| `18K` decode | 22.2 / 25.4 (mean 23.8 tok/s) | 24.7 / 25.8 (mean 25.3 tok/s) | +6.1% |
| `64K` prefill | 324.0 / 325.7 (mean 324.9 tok/s) | 419.7 / 423.5 (mean 421.6 tok/s) | +29.8% |
| `64K` decode | 20.3 / 20.1 (mean 20.2 tok/s) | 23.4 / 25.3 (mean 24.4 tok/s) | +20.5% |

Parity: 64-token greedy 1-shot run (`--temp 0`) with `HY4_GATHER_NON_DFLY=1 HY4_EXL3_PIN_META=1` matches baseline
byte for byte. Note: removing the card undervolt (-150 mV) was required for 18K/64K stability (with undervolt active,
18K prefill hit `amdgpu` page faults and wedged card 0).

On the **256K** profile (`local/hy4-256k-local.json`, `local/hy4-256k-local-vision.json`), `HY4_GATHER_NON_DFLY=1` drops
ROCm0 compute buffers from ~4.0 GiB to `1,148 MiB` (leaving `3.38 GiB` free at `5500,2000`). Lowering `--reserve-mib`
to `2800,2000` grows Card 0 resident EXL3 experts from `144` to `180` per layer (`9,584 -> 10,700` total, `45.7% ->
51.0%`, keeping `0.77 GiB` free on card 0 and `1.54 GiB` free on card 1). 2-round alternated server A/B (`short,18k,64k`,
both arms with `HY4_GATHER_NON_DFLY=1` + `HY4_EXL3_PIN_META=1`):

| Case | `5500,2000` r1 / r2 (mean) | `2800,2000` r1 / r2 (mean) | Delta |
| --- | ---: | ---: | ---: |
| `short` prefill / decode | 81.5 / 89.2 (85.4) · 21.8 / 21.8 (21.8) | **93.0 / 92.7 (92.9)** · **24.3 / 22.1 (23.2)** | +8.8% / +6.4% |
| `18K` prefill / decode | 502.5 / 507.7 (505.1) · 23.0 / 21.0 (22.0) | **515.2 / 514.3 (514.8)** · **23.6 / 20.6 (22.1)** | +1.9% / +0.5% |
| `64K` prefill / decode | 416.4 / 410.4 (413.4) · 21.5 / 22.0 (21.75) | **415.8 / 421.6 (418.7)** · **22.8 / 22.2 (22.50)** | +1.3% / +3.4% |
