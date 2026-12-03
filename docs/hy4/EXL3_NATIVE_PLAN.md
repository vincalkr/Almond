# Hy4-flash from the EXL3 pack alone: plan (2026-12-03)

Today `--exl3-experts` takes only the routed experts from 0xBakeer's EXL3 3.08 bpw pack and everything else from
Maya-S's GGUF (EXL3_STRATA.md). The goal: Almond runs Hy4-flash from the pack directory alone, as the Strata fork does,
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
Strata's `Checkpoint` (built with `ALMOND_STRATA_DIR` as `--exl3-experts` is); the trunk's non-expert linears are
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

`tools/hy4/exl3/exl3_pack_check.cpp` (built by hand, as the layer probe: g++ with `-DSTRATA_HY4_EXL3=1`, the fork's
`src/program/hy4_exl3.cpp` and `libstrata_hy4_exl3cpu.a`, ggml's CPU library) opens the pack with the fork's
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
