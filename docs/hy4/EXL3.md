# Hy4-flash as EXL3 3.08 bpw on the Strata fork, against Almond's Maya-S (2026-11-30)

A Reddit post said Hy4-flash as EXL3 3bpw on two RX 7900 XTX does 60+ tok/s on code and 45+ on prose, and
1,300 tok/s prefill at 8K, with the DFly2 drafter. This page is what it does on this machine, next to Almond's
default Hy4 (peasantsmith's Maya-S, `local/hy4-local.json`).

## What was run

- Machine: Ryzen 9 9900X (12 cores), 122 GiB RAM, two RX 7900 XTX (card 0 on PCIe x16; Strata's own probe reports
  card 1 at an effective x2, about 3 GB/s), ROCm on Linux 7.3. Nothing else on the cards (checked with `rocm-smi`).
- EXL3: [nasone32/Strata-EXL3-fork](https://github.com/nasone32/Strata-EXL3-fork), branch `amd-exl3-community`,
  built outside this repo (`../strata-exl3`, its own venv) as its setup doc says (`strata-hy4`, gfx1100; the host
  compiler has to stay g++: with `amdclang++` for the C++ files `hy4_exl3.cpp` does not build against GCC 15's
  libstdc++). Model `0xBakeer/TandemLLM-Hy4-flash-EXL3-3.0` (3.08 bpw, 103 GB, Engram tables 40.9 GB) in
  `models/hy4-exl3-3.0`, its bundled DFly2 drafter. Served by the fork's `tools/serve_hy4.py` with its defaults:
  `--gpu 0 --peer 1` (two cards) or `--gpu 0` (one), 32K context, expert arena in RAM, `--expert-adapt`, expert cache
  `auto`, `--spec-block auto`; `--no-draft` for the runs without the drafter; `--max-context 81920` for the 64K prompt.
- Maya-S: `local/hy4-local.json` as it is (two cards, 256K, q8_0 KV, MTP from `models/hy4-mtp`), and the same without
  `--mtp` / `--mtp-from` for the runs without a drafter, through `tools/hy4/serve/serve_hy4.py`.
- Both through their own OpenAI server, with the same client, `local/hy4-exl3-bench.py`: 512 greedy tokens, reasoning
  off, a code prompt and a prose prompt; decode tok/s = (tokens - 1) / (last - first streamed token). Prefill: the
  repo's text (the hy4 perplexity corpus) cut to about 8.5K and 67K tokens, a fresh nonce first so no prefix cache
  applies, tok/s = prompt tokens / time to the first token.
- `local/hy4-exl3-measure.sh` runs everything, the two engines alternated (Maya-S, EXL3, Maya-S, EXL3 ...), each
  server started fresh. RAM: EXL3's arena took 52 GiB (MemAvailable 106 -> 53 GiB, staged in 6-8 s); Maya-S keeps the
  59 GiB Engram table and 9 GiB of experts in RAM.

## Speed

Two runs each where two numbers are given; two cards unless it says one.

| | Maya-S (Almond) | EXL3 3.08 bpw (Strata) |
| --- | ---: | ---: |
| decode, code, with the drafter (MTP / DFly2) | 30.81 / 30.54 tok/s | **38.76 / 41.30** tok/s |
| decode, prose, with the drafter | **26.94 / 25.58** tok/s | 19.14 / 19.28 tok/s |
| decode, code, no drafter | **22.78 / 22.84** tok/s | 20.55 / 20.55 tok/s |
| decode, prose, no drafter | **22.73 / 22.90** tok/s | 19.00 / 16.96 tok/s |
| prefill, ~8.5K tokens | 420 / 407 tok/s | **905 / 1,169** tok/s |
| prefill, ~67K tokens | 415 tok/s | **1,013** tok/s |
| one card: decode code / prose with DFly2 | | 24.10 / 13.98 tok/s |
| one card: decode code / prose, no drafter | | 21.62 / 20.20 tok/s |
| one card: prefill ~8.5K | | 743 tok/s |

DFly2 accepted 69-73% of its drafts on the code answer and 22-25% on the prose one (the server's own count); on two
cards 92-93% of the expert calls hit VRAM during decode, on one card 63-64%.

So the post's numbers are not reached here: code 39-41 tok/s (not 60+), prose 19 (not 45+), prefill 0.9-1.2K at 8K
(the 1,300 is close). Its prose number is below the run without the drafter on one card (20.2) - on prose DFly2
costs more than it saves.

## Quality

The fork has no perplexity mode for Hy4, so a measurement-only patch (kept on a local branch of the fork,
`almond-ppl-measure`, not part of Almond) scores the ids as Almond's `hy4 --ppl` does: chunks of N tokens, rows
N/2 .. N-2 each predicting the next id, top-64 log-probs saved in `--ppl-save`'s format. One difference: Almond runs
the whole chunk as one batch; the patch prefills the first N/2+1 tokens and then steps one token at a time, so
EXL3's numbers come from its decode path for the scored rows. The ids are `local/hy4-text-ids.py`'s corpus at commit
8752470 (its first 16,384 tokens), tokenized with Maya-S's GGUF tokenizer; the same Hy4 vocabulary (120,832) as the
EXL3 pack. The text has grown since the Maya-S / IQ2_AH runs, so the Maya-S numbers here are not those of
GGUF_NOTES.md (29.39 / 38.51); compare the two columns only.

| | Maya-S | EXL3 3.08 bpw |
| --- | ---: | ---: |
| perplexity, 2,048-token chunks, first 7 chunks (7,161 rows) | **33.77** | 39.19 |
| perplexity, 8,192-token chunks | **40.38** | 48.97 |
| KL of EXL3 from Maya-S (top-64), top-1 agreement, 2,048 / 8,192 | | 0.457 / 0.512, 73.6% / 73.8% |

The EXL3 run at 2,048 stopped in its 8th chunk: the fork refused a prefill because card 0's free VRAM had crept from
521 to 507 MiB, under its 512 MiB reserve; so both columns are given over the first 7 chunks. The KL is
`local/hy4-topk-kl.py` (the reference's 64 ids renormalized on both sides, as `--ppl-ref`; an id outside EXL3's
top-64 is given EXL3's 64th log-prob, an upper bound, since only the top-64 were saved). It is between the two
quantizations and does not say which is closer to BF16; as with IQ2_AH and Maya-S, a BF16 reference would decide it.

Published KLs from BF16 exist but were not measured here and are not comparable to each other: 0xBakeer's README for
this pack gives 0.099 (wikitext-2 inside a chat turn) and 0.111 (UltraChat), 16 rows of 2,048 tokens against their own
exllamav3 forward of the BF16 checkpoint (their 3.5 bpw pack: 0.065 / 0.073); peasantsmith gives 0.072 for Maya-S on
their own text and method. They point the same way as the perplexity above (Maya-S closer than the 3.0 pack), no
more. A reference run of our own follows.

### Against a Q8_0 reference

BF16 (440 GB) does not fit on this machine, so Xylolabs' Q8_0 (`models/hy4-q8`, two shards, 229 GB) was run as the
reference, on the same ids, with `local/hy4-q8-ref.sh` (2026-11-30): Q8_0 `--ppl --ppl-save`, then Maya-S with
`--ppl-ref` (exact KL, Maya-S's full logits), then EXL3's saved top-64 against the Q8_0's (`local/hy4-topk-kl.py`; the
same approximation, applied to Maya-S's own saved top-64 too, so the last two rows compare like with like).

| | Q8_0 | Maya-S | EXL3 3.08 bpw |
| --- | ---: | ---: | ---: |
| perplexity, 2,048-token chunks, first 7 chunks | 36.25 | 33.77 | 39.19 |
| perplexity, 2,048, all 8 chunks / 8,192 | 38.08 / 45.66 | 34.12 / 40.40 | - / 48.97 |
| KL from Q8_0, exact (`--ppl-ref`), 2,048 / 8,192 | | 0.478 / 0.536 | |
| KL from Q8_0, top-64 files, 2,048 / 8,192 | | 0.428 / 0.461 | **0.240 / 0.291** |
| top-1 agreement with Q8_0, 2,048 / 8,192 | | 75.0% / 75.3% | **81.5% / 81.8%** |

(EXL3 at 2,048 over its 7 chunks, 7,161 rows; the others over 8,184 / 8,190.)

This turns the perplexity reading around: **EXL3 is closer to the Q8_0** (KL about half of Maya-S's, top-1 agreement
81-82% against 75%), while Maya-S's perplexity on this text is *lower than the Q8_0's own* (34.1 against 38.1, 40.4
against 45.7). A quantization cannot be better than its reference at predicting the reference, so the lower
perplexity is Maya-S drifting in a direction that happens to suit this text (the repo's own docs and code), not
fidelity; on fidelity to the full-precision model the Q8_0 says EXL3 3.08 bpw is ahead, which is also what the
published BF16 KLs would suggest once their different methods are set aside. Two caveats: the Q8_0 is itself a
quantization (Q8_0 is usually very close to BF16, but this was not measured here), and EXL3's rows come from its
decode path (see above) while the others are batched. The KLs are large for all of them (0.24-0.54) - this text is
far from what the model was trained on, and the perplexities are high.

The Q8_0 does not fit in RAM + VRAM (10 of 42 layers' experts on the cards, 115 GiB of experts on the CPU); read
through the mapping it did not finish its first chunk in 20 minutes. Two opt-in engine options made it run in 11-12
minutes per pass (about 88 s per 2,048-token chunk), with the bytes unchanged:

- `--ram-experts-gib N`: up to N GiB of the CPU's expert tensors read into anonymous memory with parallel O_DIRECT
  reads of 64 MiB (72 GiB in the runs, 87 GiB measured at 7.1 s; 88 GiB left too little RAM and the machine thrashed);
- `--expert-readahead-gib N`: the expert tensors left in the mapping are read ahead into the page cache by 8 threads
  (32 MiB preads, 1.2 GiB in 0.2-1 s) when the scheduler copies the one before them to a card, and that copy goes
  through a heap buffer: copied straight from the mapping, ROCm kept the source pages locked (as `set_staged` notes),
  RAM filled up and from layer 38 each 1.2 GiB copy took about 50 s. `MADV_WILLNEED` was tried first and read
  nothing (it returned at once).

Command line: `--gpus 0,1 -t 12 --fused-hc --dense-q8 --reserve-mib 2000 --fused-proj --fused-indexer --gather-attn
--kv-q8 --ubatch 1024 --engram-place ssd --ram-experts-gib 72 --expert-readahead-gib 4`. Neither option is in any
configuration; the default path is unchanged.

## Where EXL3's speed comes from

- **Prefill (2.2-2.4x)**: EXL3 prefills 2,048 tokens a chunk through WMMA kernels with the routed experts in VRAM
  caches; the fork lends cache ranks to the prefill workspace. Maya-S at 256K prefills 1,024 at a time with 7 of 42
  layers' experts in RAM.
- **Experts in VRAM by expert, not by layer**: the fork fills both cards with the most-used experts of every layer,
  ranked by a profile shipped with it (`data/hy4-expert-profile.txt`), 171 per layer on card 0 and 216 on card 1,
  75.6% of all experts, and replaces them at run time from the RAM arena (`--expert-adapt`). 92-93% of the expert
  calls were served from VRAM. Almond places whole layers: 35 of 42 in VRAM, the other 7 from RAM. Without a drafter
  this does not make EXL3 faster here (20.6 against 22.8 tok/s on code), so on decode the gain is the drafter.
- **The drafter**: DFly2 drafts blocks of 2..6 tokens with a high acceptance on code, and that is where the 39-41
  tok/s come from; on prose its acceptance falls to about 22% and it is slower than no drafter. Almond's MTP drafts
  one token and gains on both (+34% code, +15% prose here).
- **Context**: the fork ran at 32K (81,920 for the 64K prompt), Maya-S at 256K with a q8_0 cache; at 256K the fork
  would have less VRAM for its expert cache.
- The second card's link (x2 as the fork measures it) limits what moves to card 1 at run time; both engines share it.

## Conclusion

EXL3 on Strata is faster on prompts (2.2-2.4x) and on code with its drafter (+30%), slower on prose (-26% with the
drafters, -17% without) and without a drafter. Its perplexity on our text is higher (39.19 against 33.77 at 2,048, 48.97
against 40.38 at 8,192), but against a Q8_0 reference it is the closer of the two (KL 0.24 / 0.29 against 0.43 / 0.46,
top-1 82% against 75%). So EXL3 3.08 bpw looks more faithful and Maya-S is faster on prose and without a drafter; it is
not better on both speed and quality, and it runs on another engine, so the default stays Maya-S. What would be worth trying in
Almond, measured first: per-expert VRAM caching ranked by usage instead of whole layers (mainly for prefill), and a
multi-token drafter for code used only where its acceptance is high. No code was ported.

The EXL3 pack was deleted after these runs (2026-11-30) to make room for a reference run; its saved top-64 files
(`exl3-2048.bin`, `exl3-8192.bin`, outside the repo in `../hy4-exl3-measure`) gave its KL against the Q8_0 above.

## EXL3 experts inside Almond: a first layer-level measurement

`tools/hy4/exl3/exl3_layer_probe.cpp` (built by hand against the fork's `libstrata_hy4_grouped.a`, both projects MIT)
runs one layer's routed experts from the EXL3 pack through Strata's `exl3_moe_ffn` (one token, k = 16) and the same
experts from the Q8_0 and Maya-S GGUFs on the CPU in float, and gives the relative L2 error of each from the Q8_0's
output and the EXL3 kernel's time. x is a random unit-variance vector and the 16 experts and their weights are drawn at
random, 6 trials per layer (real inputs would differ; the numbers compare the two quantizations, they are not the
model's error). The experts are 1,536 -> 1,536 -> 1,536 (Hy4's routed-expert width), 3 bits each in this pack.

| layer | EXL3 rel L2 from Q8_0 | Maya-S rel L2 from Q8_0 | EXL3 kernel, one token, k 16 |
| --- | ---: | ---: | ---: |
| 10 | **0.221** | 0.589 | 912 us |
| 30 | **0.236** | 0.322 | 908 us |

The experts agree with the KL above: EXL3's are closer to the Q8_0 (Maya-S's layer 10 is one of its low-bit layers).
On speed, 0.91 ms a layer is 38 ms for the 42 layers' experts alone, about 26 tok/s before attention, the rest of the
layer and the drafter; Maya-S does a whole token in 44 ms without a drafter (22.8 tok/s), and the fork itself reached
20.6. So EXL3 experts inside Almond would bring EXL3's quality with Almond's MTP and 256K context, but its decode
without a drafter would be about the fork's, not faster than Maya-S; the 3.08 bpw experts are also larger than Maya-S's,
so fewer fit on the cards.

## EXL3 experts inside Almond: `--exl3-experts` (opt-in, 2026-11-30)

The engine can now run the EXL3 pack's routed experts for the layers whose experts are on the cards, with everything
else (attention, shared expert, routing, Engram, MTP, the layers whose experts are in RAM) from the GGUF as before:

- `ggml_ext_moe` (vendored ggml, `GGML_OP_EXT_MOE`): one MoE layer's routed experts handed to a function of the
  engine on the card's stream; the graphs holding it are not captured as HIP graphs (the function synchronizes).
- `src/hy4/hy4_exl3.cu`: the routes come to the host, x goes to F16, then up to 64 routes (decode, MTP verify) go
  through Strata's `exl3_moe_rows_indexed` in one call and a weighted sum; more (a prompt step) are grouped by expert
  through `exl3_moe_group_wmma` (or `exl3_moe_group_gemm`) and added into their tokens. One workspace per card.
- Built with `-DALMOND_EXL3=ON` (the default since 2026-12-03: the EXL3 code is in `src/exl3`; until then an external
  checkout of the fork and its built library, hipBLAS,
  rocBLAS); without it the option says so. The placement charges each layer the pack's expert bytes (1.36 GB a layer,
  against Maya-S's), so fewer layers' experts fit: 25 of 41 MoE layers at 2,048 context with `--reserve-mib 3000`.

Measured on the Maya-S GGUF with `--exl3-experts models/hy4-exl3-3.0 --ram-experts-gib 24 --engram-place ssd
--reserve-mib 3000` (the Engram table in RAM next to the experts left too little RAM and the machine thrashed):

| | Maya-S | Maya-S + EXL3 experts on 25 layers |
| --- | ---: | ---: |
| KL from Q8_0, 2,048 (exact, `--ppl-ref`) | 0.478 | **0.301** |
| top-1 agreement with Q8_0 | 75.2% | **79.7%** |
| perplexity, 2,048, 8 chunks | 34.12 | 34.77 |
| `--ppl` time for the 8 chunks | **31 s** | 81 s |
| server, 32K, MTP: decode code / prose | **32.6 / 27.2** tok/s | 14.1 / 11.7 tok/s |
| server, 32K, no drafter: decode code / prose | (22.8 / 22.9 at 256K) | 11.1 / 11.1 tok/s |
| server, 32K, MTP: prefill ~8.5K tokens | **451** tok/s | 126 tok/s |

(`local/hy4-exl3-mix-bench.sh`, the same client as above; the answers start the same.) So the quality gain carries
over: two thirds of the experts from EXL3 take the KL from the Q8_0 from 0.48 to 0.30. The speed does not: decode is
2-2.3x slower and prefill 3.6x. What costs, not yet measured one by one: a host round trip per layer and step (the
routes to the host, then a synchronize), the whole step running node by node because the op stops HIP graph capture,
and Strata's kernels at 0.91 ms a layer for one token. Making it fast would need the routes to stay on the card
(device-side expert tables) so the graph can be captured. The default is unchanged.

### Decode without the host round trip, and Strata's Hy4 kernels (2026-11-30)

Two changes to `--exl3-experts`' decode path (up to 64 routes a step), both measured through the server at 32K with the
same client:

1. The routes stay on the card: a kernel gathers each route's three descriptors from the layer's device table and
   Strata's `exl3_moe_rows_masked` reads them there, so there is no synchronize and ggml-cuda captures the step as a
   graph again (it still refuses a graph whose `ggml_ext_moe` has more than 64 routes, the prompt path).
2. Then Strata's own Hy4 expert chain (`src/program/hy4_exl3_hip.hip`, MIT): gate and up in one launch of
   `rdna_k3_grouped_kernel` reading x directly, SwiGLU, down, scatter - for layers whose 512 experts are all K3 mul1
   1,536 x 1,536 (all of this pack's). `HY4_EXL3_NO_K3=1` keeps step 1's path. The chain is called with clamp 0, the
   plain SwiGLU Almond's GGUF path computes (see below).

| decode, tok/s (code / prose) | no drafter | MTP |
| --- | ---: | ---: |
| host round trip (the first version) | 11.1 / 11.1 | 14.1 / 11.7 |
| 1. routes on the card, graphs | 14.0 / 14.0 | 18.5 / 15.9 |
| 2. + Strata's Hy4 K3 chain | **16.6 / 17.1** | **22.8 / 20.3** |
| Maya-S, the same 25 expert layers on the cards (`--expert-layers-gpu 25`) | 19.9 / 19.9 | |
| Maya-S as configured (37 layers on the cards at 32K) | 23.7 / 23.3 | 32.6 / 27.2 |
| EXL3 on Strata (above) | 20.6 / 19.0 | 38.8-41.3 / 19.1 (DFly2) |

The answers start with the same text in every row. Prose with MTP is now above Strata with DFly2 (20.3 against 19.1);
code is not (Strata's DFly2 drafts blocks), and without a drafter it is 16-17 against 20.6. What is left: 16 of the 41
layers' experts stay in RAM as Maya-S's (the pack's experts are 1.36 GB a layer and do not all fit; Strata keeps the
most-used experts of every layer instead), and the prompt path (126 tok/s at 8.5K against Strata's 905-1,169) still
brings the routes to the host and runs exllamav3's group GEMM per expert.

Found on the way: the GGUF has `hy_v4_flash.swiglu_clamp_exp` = 10.0 for every layer (the checkpoint's
`swiglu_limit`), and Strata applies it to the routed experts (`silu(min(g, 10)) * clamp(u, -10, 10)`); Almond's Hy4
graph does not (`ggml_swiglu_split`). Measured on 2026-12-03 (below): a small change, kept opt-in as `--swiglu-clamp 10`.

`--swiglu-clamp L` (opt-in, default off): the routed experts' SwiGLU through `ggml_swiglu_clamp` (silu(min(g, L)) *
clamp(u, -L, L)), in the graph's expert path and `--host-moe`'s card graph (not in `--host-moe`'s CPU experts nor in the
EXL3 kernels). Maya-S and the Q8_0, `--ppl` 16,384 at 2,048 (the hy4-q8-ref.sh flags), cards at factory settings except
the unclamped Q8_0 reference, which is the 2026-11-30 one (taken with the undervolt):

| | ppl | KL from Q8_0 unclamped | KL from Q8_0 clamped | top-1 agreement (unclamped / clamped ref) |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 unclamped / clamped | 38.0782 / 38.0760 | | | |
| Maya-S unclamped | 34.1916 | 0.48005 | 0.47946 | 75.06% / 74.96% |
| Maya-S `--swiglu-clamp 10` | 34.0173 | 0.47706 | 0.47657 | 74.98% / 74.90% |

The clamp barely moves the Q8_0 (the activations reach the limit rarely) and lowers Maya-S's KL by 0.6% against either
reference, with top-1 agreement 0.08 points lower: within what is worth a default change? Not on this alone; with the
minimal flags (`--gpus 0,1 -t 12 --engram-place auto`) its ppl went the other way (34.6852 -> 34.8640). Left opt-in.

### The prompt path: Strata's batched WMMA MoE (2026-11-30)

The prompt path (more than 64 routes) now runs Strata's batched K3 mul1 WMMA MoE (`hy4_prefill_moe.cuh`,
`launch_wmma_moe_batch`, MIT): the routes are grouped by expert on the host, then for each slice of up to 4,096 routes
one launch per projection covers all its experts (gather + Hadamard, WMMA, postscale; SwiGLU in between, clamp 0), each
route's row written to its own slot and the router-weighted sum taken per token - about ten launches a layer instead
of one exllamav3 group GEMM and one scatter per expert (about 480 of each). `HY4_EXL3_NO_PFWMMA=1` keeps the old path.

| | exllamav3 per-expert groups | Strata's batched WMMA |
| --- | ---: | ---: |
| `--ppl` 2,048, 8 chunks, time | 80.1 s (42.3 s in the EXL3 calls) | **45.2 s** |
| KL from Q8_0 / top-1 | 0.301 / 79.7% | 0.295 / 79.7% |
| server, 32K, prefill ~8.5K / ~17.5K tokens | 126 tok/s | **265 / 268** tok/s |
| server, 32K, MTP, decode code / prose | 22.8 / 20.3 | 21.7 / 19.1 (same path; run to run) |

Maya-S alone does 451 tok/s at 8.5K and Strata 905-1,169. What is still between us and the fork is the same thing in
decode and prefill: 16 of the 41 layers' experts stay in RAM (as Maya-S's, on the CPU), where the fork keeps the
most-used experts of every layer in VRAM (75.6% of them, 92-93% of the calls) and brings the rest from a RAM arena.
That is also why DFly2 does not help here: a wide verify reads the union of the RAM layers' experts (measured before,
`SPEED_WORK.md`: never faster than MTP), while the fork's verify reads VRAM.

## Every layer from the pack: `--exl3-cache` (2026-11-30)

`--exl3-experts DIR --exl3-cache [--exl3-profile F]` takes every MoE layer's routed experts from the pack, as the fork
does, instead of the layers that fit whole:

- **Arena**: the 41 layers' 512 experts in pinned host RAM, one 2.67 MB record per expert (gate, up, down: trellis,
  suh, svh), 52.3 GiB read in 12-13 s (16 threads, the pack's ranges resolved first on one thread - its shard table
  opens shards lazily and is not thread-safe).
- **Resident slots**: on each layer's card, what is left after the weights and the reserve (+512 MiB) is shared
  equally by its layers; the initial experts are the most-used by a usage profile (the fork's
  `data/hy4-expert-profile.txt`, copied to `local/hy4-expert-profile.txt`).
- **Placement**: card 1 (PCIe x2, 3.3 GB/s) takes only as many layers as it holds whole (13 at 32K), so it never copies
  an expert; card 0 the other 28 (243 resident a layer). With the first equal split (21 / 20 layers, 342 / 360
  resident) card 1's copies cost 1.5 ms a step and decode fell to 7-13 tok/s.
- **Decode** (up to 64 routes): the card publishes the step's routes to mapped memory and waits on a mapped flag; the
  card's host thread uploads the step's descriptors and copies each missing expert into the layer's least recently
  read slot (adaptation, like the fork's `--expert-adapt`; `HY4_EXL3_NO_ADAPT=1` uses 64 miss slots instead), then
  sets the flag; the step stays one captured graph. Then the K3 chain above.
- **Prompt**: grouped by expert; resident experts read in place, the others staged 96 at a time; the batched WMMA MoE.
- **Copies need `HSA_ENABLE_SDMA=0`** (the engine sets it with `--exl3-cache`, and refuses to load without it): with SDMA
  copies the kernels already queued behind the wait read stale data - the greedy answer changed run to run (from its
  27th byte); with the runtime's blit copies it repeats exactly and is byte-identical to the run without adaptation.
  It costs about 4% of decode (23.1 -> 22.2 tok/s without a drafter).

Measured, two cards, 32K, through the server (`local/hy4-exl3-mix-bench.sh`), and `--ppl` at 2,048 against the Q8_0:

| | Maya-S | Maya-S + EXL3 on 25 layers | **EXL3 every layer, `--exl3-cache`** | EXL3 on Strata |
| --- | ---: | ---: | ---: | ---: |
| KL from Q8_0 (top-1 agreement) | 0.478 (75.2%) | 0.295 (79.7%) | **0.265 (81.4%)** | 0.240 (81.5%), top-64 approximation |
| decode, no drafter, code / prose | **23.7 / 23.3** | 16.6 / 17.1 | 22.2 / 22.2 | 20.6 / 19.0 |
| decode, drafter, code / prose | **32.6 / 27.2** (MTP) | 21.7 / 19.1 (MTP) | 27.5 / 24.8 (MTP) | **38.8-41.3** / 19.1 (DFly2) |
| prefill ~8.5K | **451** | 265 | 261 | 905-1,169 |
| decode routes on a resident expert | | | 92.6% (card 0 78% without adaptation) | 92-93% |

So the whole-pack engine is faster than the fork on prose and without a drafter, and has the pack's quality (the KL
from Q8_0 0.265 here, 0.240 for the fork's own run with a cruder top-64 estimate); what the fork still does better is
code with DFly2 and prefill. Maya-S stays faster on decode and prefill and its quality is the lowest; the default is
unchanged (Maya-S), `--exl3-cache` is opt-in and needs a build with `ALMOND_EXL3` (the default). Not yet measured: the KL of the
decode path itself (the `--ppl` rows go through the prompt path; the decode chain gives the same greedy text as the
masked path in the first 60 bytes and byte-identical text with and without adaptation).

### DFly2 on top of `--exl3-cache` (2026-11-30)

Tencent's DFly2 (`model-00148-of-00148.safetensors` of tencent/Hy4-flash, converted by `tools/hy4/dfly_convert.py`
into `models/hy4-dfly2/hy4-dfly2-bf16.gguf`) needs `--mtp` and the trunk layers it reads (25-41) on the last card; the
placement now keeps them there under `--dfly` (card 1 then holds 17 layers, 406 resident experts a layer, so it copies
some experts over its x2 link: 1,510 copies in a run). The decode path takes up to 128 routes (8 tokens) without a host
round trip, so a check of up to 7 guesses stays a captured graph (`kMissSlots`, `k3::MaxRoutes`, the ggml-cuda graph
gate).

| `--exl3-cache`, server, 32K, code / prose, tok/s | |
| --- | ---: |
| MTP, one guess | **27.5** / **24.8** |
| DFly2, 3 guesses | 27.9 / 19.1 |
| DFly2, 5 guesses | 28.6 / 13.6 |
| the fork, DFly2 | 38.8-41.3 / 19.1 |

95.9% of the decode routes hit a resident expert. DFly2 gains 1-4% on code and loses on prose, as it did against
Maya-S (GGUF_NOTES.md); the fork's 39-41 on code is not reached with it, so MTP stays the drafter. Where the fork's
code number comes from, beyond what was measured here, is still open.

### The prompt path under `--exl3-cache`: where the time goes (2026-11-30)

`--ppl` at 8,192 (16 prompt steps of 1,024 tokens), the cache's own counters and a rocprofv3 kernel trace:

- 47-52 s in all, of which the prompt calls of the experts take 39-41 s; the cards are busy 21 s (card 0 14.1 s, card 1
  6.7 s), the experts' WMMA kernels about 9 s of that.
- Card 1 holds its 13 layers whole: 37-40 ms a layer for 1,024 tokens, close to its kernels' time.
- Card 0 holds 239 of 512 experts a layer, and a 1,024-token step routes to nearly all 512: about 273 experts, 730 MB, are
  copied in per layer and step, about 36 ms at the blit copies' rate against about 13 ms of compute. That is the
  prefill's limit now, not the kernels.

Tried, kept or not:

| change | `--ppl` 8,192 | result |
| --- | ---: | --- |
| none (one WMMA launch per slice) | 52.2-52.5 s, ppl 43.3073-43.3116 | |
| prompt steps of 2,048 tokens | 46.0 s | the engine's ppl changes with the step size by itself (Maya-S alone: 40.38 at 1,024, 38.84 at 2,048), so not a quality comparison |
| one WMMA launch per group-size class (16 / 32 / 64-row tiles) | 49.9 s, ppl 43.3073 | kept; the buffers are cleared first (without that a class read rows the others left and the run gave NaN) |
| the arena in Band-8 (the fork's layout, its kernels' BAND8 variants) | 48.4 s, ppl 43.3073 | kept (identical numbers, no faster) |
| copies of a slice overlapping the previous slice's compute (two staging halves, events) | 46.0 s, NaN | the race: two events re-recorded per slice while waits on them were pending; with a fresh event per slice (a ring of 64) the result is exact (ppl 43.3073) but no faster (48.8 s against 47.7); opt-in, `HY4_EXL3_PF_PIPELINE=1` |
| the arena of the 13 whole layers freed, the Engram table in RAM (`--engram-place ram`) | 47.7 s | kept (16.6 GiB back); the Engram reads were not the cost |

With the copies overlapped and no faster, the rest of the gap is not the experts: Maya-S alone prefills at 451 tok/s
(35.5 s for the same `--ppl`), against the fork's 905-1,169, and in the trace the cards are busy 21 s of 48 - the
same host-side and non-expert time Maya-S has. The EXL3 experts add about 12 s to Maya-S's 35.5 here (card 0's copies
and the WMMA kernels). Bringing the prefill to the fork's is then a matter of Almond's Hy4 prompt path as a whole
(attention, the indexer, the work on the host between ops), for every quantization, not of `--exl3-cache`.

### Two more prefill levers tried, neither kept (2026-12-03, cards at factory settings)

`--ppl` 16,384 at 8,192, steps of 1,024 (the flags of the table above):

| change | Maya-S | `--exl3-cache` |
| --- | --- | --- |
| none | 35.4 s, ppl 40.3826, KL from Q8_0 0.5354, top-1 75.20% | 47.3 s, ppl 43.3073 |
| the 576 / 512 MLA attention on ggml's RDNA3 WMMA kernel (its selection and its device-code guard opened to 576) | 34.4 s, ppl 38.5070, KL 0.5503, top-1 74.98% | |
| the cache's copies through SDMA instead of blit kernels (the loader's `HSA_ENABLE_SDMA=0` check bypassed) | | 45.2-45.5 s, ppl 43.3073 (two runs) |

The WMMA attention is 3% faster and further from the Q8_0; with `--gather-attn` the attention is a small part of a
prompt step. The SDMA copies are exact now (the stale reads that made the loader require blit copies were measured with
the undervolt and overclock on) but only 4% faster: card 0's copies are no longer what limits the prefill. Both reverted.
The gap to the fork (905-1,169 tok/s) stays Almond's Hy4 prompt path as a whole: Maya-S alone takes 35 s here, with
one card busy at a time.

### Strata updated to 2026-12-01, both engines remeasured at factory clocks (2026-12-03)

The fork at `89b9943` ("EXL3 2026.12.01": automatic PCIe BAR1 P2P, Hy4 speedups) built in a worktree of its own
(`strata-exl3-1201`, with the local HY4_PPL_CTX measurement commits on top), the cards at factory voltage and clocks,
the same server measurement as the 2026-11-30 table (`local/hy4-exl3-ref-remeasure.sh` for Strata; Almond's Maya-S
through `serve_hy4.py` with the same two configurations), two runs each, tok/s:

| server, 32K | Maya-S (Almond) | EXL3 3.08 bpw (Strata 2026-12-01) |
| --- | ---: | ---: |
| decode, code, with the drafter (MTP / DFly2) | 31.1-31.3 | **37.4-37.5** |
| decode, prose, with the drafter | **26.2-26.9** | 19.2-21.1 |
| decode, code, no drafter | **22.4-22.6** | 20.1 |
| decode, prose, no drafter | **22.4-22.5** | 20.0-20.6 |
| prefill ~8.5K tokens | 403-407 | **1,177-1,187** |

Against the 2026-11-30 runs (taken with the undervolt and overclock) Maya-S lost 5-10% (prefill 451, code with MTP
32.6); Strata's decode is the same or a little lower and its prefill steadier (905-1,169 then). The new P2P did not
come up here: the fork's startup probe failed ("BAR1 round-trip probe failed or timed out between GPU 0 and GPU 1")
with Resizable BAR on (both cards' BAR 0 is 32 GB) and the IOMMU in passthrough (`iommu=pt`, "Default domain type:
Passthrough"). Card 1 (16:00.0) sits behind two chained chipset bridges (00:02.1 -> ... -> 14-16), the fork author's
second card behind one, x4; P2P would need card 1 in a slot wired to the CPU. The EXL3 pack's Engram tables,
`chat_template.jinja`, `engram_quant.json` and `processor_config.json` were downloaded again (sha256 checked against
the pack's SHA256SUMS): the new `serve_hy4.py` requires the chat template.

### `--exl3-prefetch`, and the cache's copies through SDMA (2026-12-03, cards at factory settings)

Step 1 of the plan to bring `--exl3-cache`'s prompt path closer to the fork's: a 1,024-token prompt step routes to nearly
all 512 experts of a layer, so the experts a card does not hold can be copied for the next layer without knowing its
routes. `--exl3-prefetch` (opt-in, with `--exl3-cache`) gives each card that has non-resident experts two buffers of
`512 - resident` records (card 0: 2 x 293 experts, 1.46 GiB, taken from its resident slots: 219 a layer instead of 239);
a prompt call copies every non-resident expert of the card's next layer into the other buffer on the copy stream while
it computes, and reads its own from the buffer the layer before filled (a fresh event from the ring for every record, as
the slice pipeline needed). The per-slice host waits of the staged path go.

`--ppl` 16,384 at 8,192, steps of 1,024 (the flags of the tables above, `--engram-place ram`), two runs each:

| copies | without `--exl3-prefetch` | with |
| --- | --- | --- |
| blit kernels (`HSA_ENABLE_SDMA=0`, required until now) | 51.4 s, 43.3073; NaN | 49.3 / 50.5 s, 43.3073 |
| SDMA | 45.3 / 45.5 s, 43.3073 | **35.7 / 37.1 s, 43.3073** (35.3 s with the flag) |

Overlapping the copies only pays with SDMA: blit copies are kernels on the same compute units. Greedy text through the
server (32K, MTP, the LRU prompt, 400 tokens): SDMA + prefetch gave the same text on three runs, and so did SDMA
alone, blit + prefetch and a second blit run; one blit run differed in two places. So the cache no longer requires
`HSA_ENABLE_SDMA=0` (that requirement was measured on 2026-11-29/30 with the undervolt and overclock on) and
`--exl3-cache` no longer sets it.

Server, 32K, MTP, one run each, tok/s:

| `--exl3-cache`, SDMA | without `--exl3-prefetch` | with |
| --- | ---: | ---: |
| prefill ~8.5K | 286.6 | **384.9** (+34%) |
| decode, code / prose | 28.6 / 24.8 | 28.2 / 24.3 |

The prefetch buffers cost card 0 twenty resident experts a layer: decode 1.5-2% lower. Not measured: contexts other than
32K, the one-card placement. Next steps of the plan: the two cards on consecutive prompt steps (nothing in a prompt step
waits on the host now but the routes' read-back per layer), and prompt steps of 2,048 tokens.

### Step 3 (prompt steps of 2,048) and the server's prompt pieces (2026-12-03)

`--ppl` 16,384 at 8,192 with `--exl3-cache --exl3-prefetch` and `--ppl-ref q8-8192.bin` (the KL itself adds time to
both rows): `--ubatch 1024` 46.7 s, KL from Q8_0 0.3208, top-1 81.76%; `--ubatch 2048` 36.5 s (-22%), KL 0.3108, top-1
81.62% (card 0 keeps 1.33 GiB free; no lending needed). Through the server the 2,048 steps did not show (374.5 tok/s
against 384.9): **`hy4_serve.cpp` fed every prompt to the engine in fixed pieces of 512 tokens** (one PP progress line
each), so every server prefill measured on Hy4 so far, Maya-S's included, ran as 512-token steps whatever `--ubatch`
said. The pieces now follow the engine's step (`Hy4Engine::n_ubatch()`, at least 512).

Server, 32K, MTP, prefill ~8.5K tokens / decode code / prose, tok/s (two runs where two values):

| | pieces of 512 (before) | pieces of `--ubatch` |
| --- | ---: | ---: |
| Maya-S, `--ubatch 1024` (the configuration of record's flags) | 403-407 / 31.1-31.3 / 26.2-26.9 | 404.5 / 30.3 / 26.2 |
| `--exl3-cache --exl3-prefetch`, `--ubatch 1024` | 384.9 / 28.2 / 24.3 | **513.4 / 518.5** / 24.2-27.0 / 24.6-24.9 |
| `--exl3-cache --exl3-prefetch`, `--ubatch 2048` | 374.5 / 27.4 / 24.3 | 432.3 / 499.6 / 27.6 / 24.2-24.5 |

Maya-S's prefill does not change (its steps cost in proportion to their tokens); the EXL3 cache's does, since each step
copies every non-resident expert once whatever its size: +34% at 1,024. Steps of 2,048 are not faster through the server
(longer attention at 32K, the first layer of each step not prefetched) and vary more, so 1,024 stays. With steps 1 and
3, `--exl3-cache`'s server prefill went from 286.6 to about 515 tok/s (1.8x), against Maya-S's 404 and the fork's
1,177-1,187; the first decode request after start is slower (24.2 on code once).

### Step 4: the drafter, where the rounds go (2026-12-03, factory settings)

`hy4_serve.cpp` now logs each answer's drafting (stderr: rounds, drafts offered and accepted, tokens a round, ms a
round and of it drafting). `--exl3-cache --exl3-prefetch`, `--ubatch 1024`, server at 32K, the LRU code prompt and the
prose prompt, 512 tokens greedy:

| drafter | code: tokens a round, ms a round, tok/s | prose: tokens a round, ms a round, tok/s |
| --- | --- | --- |
| MTP | 1.95, 71.3, 27.4 | 1.63, 67.9, 23.9 |
| `--dfly`, 3 guesses | 3.61, 113.6, 31.7 | 1.86, 98.2, 18.9 |
| `--dfly`, 5 guesses | 4.61, 157.4, 29.3 | 1.84, 129.4, 14.2 |
| the fork, DFly2 auto (2..6) | 3.76 (376 of 468 drafts), ~100, 37.5 | 1.4 (229 of 652), 21.2 |

Almond's DFly2 guesses as well as the fork's or better (4.61 tokens a round at 5) and drafting costs 6-8 ms; what costs
is the check of the drafts: about 22 ms more for each token checked (71 -> 114 -> 157 ms for 2, 4, 6 tokens) against
about 13 in the fork.

First change, kept: the decode step's routes are grouped by expert (`card_loop` sorts them; up to 8 tokens of one expert
in one group of Strata's grouped K3 kernel, which accumulates each row the same way alone or in a group, so the result is
bit-identical; `HY4_EXL3_NO_GROUP=1` keeps one group a route). The same greedy text on MTP and DFly2-3, with and without.

| ms a round, code / prose | one group a route | grouped by expert |
| --- | ---: | ---: |
| MTP | 71.3 / 67.9 (27.4 / 23.9 tok/s) | 70.9 / 66.4 (27.7 / 25.0 tok/s) |
| `--dfly` 3 | 113.6 / 98.2 (31.7 / 18.9) | 109.0 / 90.1 (**33.0** / 20.6) |
| `--dfly` 5 | 157.4 / 129.4 (29.3 / 14.2) | 175.1 / 112.3 (26.3 / 16.3) |

Less than the duplicate reads suggested, so they were not the main cost. The placement is: `--dfly` keeps the 17 trunk
layers its drafter reads (25-41) on card 1, which then holds 389 of each layer's 512 experts instead of 13 layers whole
(512); its misses cross the x2 link (about 0.8 ms an expert) with card 1's host thread waiting on each round: 5,359-5,794
copies and 4.9-8.2 s of host time on card 1 over the two answers, against none without `--dfly`. Card 0's misses take
another 0.5-0.9 ms of host time per layer call. Those waits, not the drafter, are what the check costs; next: serve the
drafter's layers without making card 1 miss, and switch between DFly2 and MTP by acceptance (DFly2 loses on prose).

Second change, kept: with `--exl3-cache --dfly` the experts of the last card's layers that it cannot hold whole go to
card 0's cache (6 of its 17 layers here: card 1 then holds 11 layers' experts whole, card 0 30 layers at 210 resident
experts each); the layers' dense part and caches stay on card 1 for the drafter, and their `ggml_ext_moe` node is pinned
to card 0 (`ggml_backend_sched_set_tensor_backend`), so only the activations cross the x2 link. `HY4_DFLY_EXPERTS_LAST=1`
keeps the old placement. The same greedy text (DFly2-3).

| `--dfly`, tok/s code / prose (ms a round) | experts with their layer | 6 layers' experts on card 0 |
| --- | ---: | ---: |
| 3 guesses | 33.0 / 20.6 (109.0 / 90.1) | **36.3** / **21.6** (99.2 / 86.0) |
| 5 guesses | 26.3 / 16.3 (175.1 / 112.3) | 34.6 / 16.1 (133.1 / 113.6) |

Card 1 copies no expert any more (0 against 5,359-5,794); card 0 now does all of them (106,480-132,112 copies, 11-14 s of
its host thread's time over the two answers). Against the fork's 37.5 / 19.2-21.1: code 3% short, prose ahead; MTP
stays the better drafter for prose (25.0).

Third change, opt-in: `--draft-auto` (with `--dfly`, the server only): each round drafts with DFly2 or with one MTP
guess, whichever has emitted more tokens a second lately (a moving average of each, kept across answers; the other one
every 16th round). Greedy output cannot change with the drafter and does not (the same text). `--dfly` 3 guesses:

| tok/s, code / prose | DFly2 always | MTP only (its own placement) | `--draft-auto` (two runs) |
| --- | ---: | ---: | ---: |
| `--exl3-cache --exl3-prefetch` | 36.3 / 21.6 | 27.7 / 25.0 | 35.1-35.6 / 23.0-23.2 |

On code it drafts with DFly2 in 141 of 150 rounds, on prose with MTP in 276 of 306. Prose stays under MTP alone: an MTP
round costs 72 ms under `--dfly`'s placement (card 0 holds 210 experts a layer) against 66 without it, plus the DFly2
probes. Against the fork (37.5 / 19.2-21.1): code 5% short, prose 10-20% ahead.

Where `--exl3-cache` stands after steps 1, 3 and 4 (server, 32K, factory settings): prefill ~8.5K about 515 tok/s (fork
1,177-1,187, Maya-S 404), decode with `--dfly 3 --draft-auto` 35.1-35.6 code / 23.0-23.2 prose (fork 37.5 / 19.2-21.1,
Maya-S with MTP 30.3 / 26.2), KL from Q8_0 about 0.3 (Maya-S 0.5).

### The prompt path's host wait per layer, measured (2026-12-04, factory settings)

`--ppl` 16,384 at 8,192, steps of 1,024, the 256K configuration's flags (`--exl3-cache --exl3-prefetch`,
`--reserve-mib 5500,2000`, `--engram-place ssd`) under a rocprofv3 kernel trace: 36.6 s, card 0 busy 17.1 s, card 1
6.9 s. Inside a step the host costs card 0 about 2.0 s: in each of its 464 prompt calls the card sits idle 4.35 ms
on average between the input's conversion and the first expert kernel, while the host issued the next layer's
prefetch (one copy per non-resident expert, about 370 a layer) and then read back this layer's routes and grouped
them. The rest of the idle time is the two cards taking turns (one busy at a time, the step boundaries).

The prefetch now copies each run of consecutive non-resident experts in one call (they are consecutive in the arena
and in the buffer). Same ppl (46.5762, two runs each), card 0's prompt calls 19.07-19.21 -> 18.46-18.60 s, compute
28.03-28.21 -> 27.43-27.59 s (-2%); server, 256K, prefill ~8.5K two runs: 494 / 538 -> 490 / 550 tok/s, inside the
run-to-run spread. What is left of the wait (the routes' read-back and the grouping on the host, about 1.4 s of 37)
would need the grouping and the launches' shapes on the card; at most about 4%, not done. The same runs show the
Engram reads from the SSD waiting 2.2-3.4 s (`--engram-place ssd`).

The same server configuration with `--engram-place ram` (the four Engram tables, 38 GB, read into RAM): prefill ~8.5K
503 / 552 tok/s, decode code 28.6 / prose 20.6 tok/s, against 490 / 550 and 28.5-29.3 / 20.5-20.6 from the SSD. No
gain (the tables are mostly in the page cache, and the reads overlap the step), so the configuration keeps `ssd`.

### Why the fork's prefill is twice as fast: where the experts run (2026-12-05, factory settings)

The same 8,192 tokens (`p16k.ids`' first half), one prompt, each engine on its own:

- Strata (2026-12-01, `--gpu 0 --peer 1`, prompt steps of 2,048): 6.59 s. Its experts are spread **per expert**, not
  per layer: card 0 holds 178 experts of every MoE layer, card 1 216 of every layer, and the rest stay in RAM, where
  the CPU (AVX-512, 12 threads) computes them. Routes of the prompt: 42.0% on card 0, 40.8% on card 1, 17.2% on the
  CPU; every layer runs on all three at once, only the activations cross card 1's x2 link, and no expert is copied
  during the prompt (12 MiB moved in all).
- Almond (`--exl3-cache --exl3-prefetch`, steps of 1,024): compute 14.7 s. Card 1 holds 12 whole layers, card 0 the
  other 29 with 143 experts of each and copies the other ~370 into its prefetch buffer every layer and step; in the
  kernel trace card 0 is busy 7.7 s and card 1 3.5 s of about 15 s, one card at a time.

So the gap is the placement, not single kernels: the fork's three workers share every layer, Almond's cards take
turns and card 0 streams experts. (rocprofv3 recorded no kernels of the fork's process, only its copies; its own
counters above are what it reports.) Bringing Almond there means expert parallelism across card 0, card 1 and the
CPU inside each MoE layer - a new placement for `--exl3-cache`, not done.

Before building that placement, the copies were counted (same trace): during Almond's 8K prompt the host-to-card
copies take 7.5 s of about 15, as long as card 0's kernels (7.7 s), so card 0's layers are bound by copying their
non-resident experts in. Splitting experts per expert across the cards does not change how many experts are copied:
the two cards hold about 10,300 experts either way (card 1's 12 whole layers, or about 190 of every layer), so about
260-370 a layer still come over PCIe each step; it only lets card 1 compute beside card 0 (card 1 busy 3.5 s). The
fork copies few because it holds 41.2 GB of experts on the cards against Almond's 27.4 GB: its trunk is 4.7 GB (EXL3
dense trellis, not Q8_0: Almond's 8 GB image), its context 32K, its reserves 0.5 / 1.7 GB, and it reads prompts in
steps of 2,048 (half the steps, half the copies). So the per-expert placement was not built; the levers are the
memory card 0 gives the experts and the step size.

The EXL3 trunk at 256K (`--exl3-dense` added to the 256K server configuration, factory settings): card 0 takes 30
layers with 162 resident experts each (143 without), card 1 11 whole layers; prefill ~8.5K 382 / 416 tok/s (two
runs), decode code 21.3 / prose 16.4 tok/s, against 490-550 and 28.5-29.3 / 20.5-20.6 with the Q8_0 trunk. The 19
more resident experts a layer do not pay for the slower EXL3 linears; not kept.

Prompt steps of 2,048 at 256K (`--ubatch 2048`, `--reserve-mib 9500,4000` so the 7.6 / 7.0 GiB compute buffers fit;
factory settings): card 0 takes 34 layers with 81 resident experts each, card 1 7; prefill ~8.5K 502 / 544 tok/s,
decode code 21.1 / prose 17.5 tok/s, against 490-550 and 28.5-29.3 / 20.5-20.6 with steps of 1,024. Half the steps,
but the larger buffers leave half the resident experts, so the copies stay; not kept.

Prompt steps of 512 at 256K (`--ubatch 512`, `--reserve-mib 3500,1500`; factory settings): compute buffers 2.1 / 1.8
GiB, card 0 30 layers with 177 resident experts each, card 1 11; prefill ~8.5K 361 / 387 tok/s, decode code 31.9 /
prose 21.3 tok/s (one run each), against 490-550 and 28.5-29.3 / 20.5-20.6 with steps of 1,024. A trade (prompt
-25%, decode +3-10%), so the configuration keeps 1,024.

### Two profiles: 128K by default, 256K on request (2026-12-05, factory settings)

`local/hy4-local.json` (and `-vision`) now runs at 128K with `--reserve-mib 3500,2000`: the compute buffers there are
2.1 / 1.9 GiB (4.0 / 3.5 at 256K), so card 0 keeps 177 resident experts a layer instead of 143. Server, prefill ~8.5K
505 / 564 tok/s, decode code 32.2 / prose 21.8 tok/s, against 490-550 and 28.5-29.3 / 20.5-20.6 at 256K; a 34K prompt
400 tok/s with the full 1,024-token steps. (`3500` is the lowest reserve measured to work: at `2700` card 0 kept 0.33
GiB and the prompts failed.) The 256K configuration is `local/hy4-256k-local.json` (`-vision`), model
`hy4-flash-256k`, `./almond -m hy4-256k`, a router entry of its own.

### Two of the fork's rmtile changes in the prompt kernel (2026-12-05, factory settings)

The fork's commit 1904926 ("Optimize Qwen EXL3 RDNA3 prefill", ideas from adelj88/rmtile) changes its
`routed_wmma_kernel`, which Hy4's prompt path here does not use; two of its ideas apply to Hy4's own
`pf_routed_wmma_k3_kernel` (`src/hy4/hy4_exl3.cu`): the input tile's rows 12 pairs apart (48 bytes, 16-byte aligned)
so each lane reads its eight pairs as two 16-byte loads instead of eight, and each WMMA at wave priority 1
(`s_setprio`) with a `sched_barrier` after it. Neither changes the order of any sum. Not ported: the DPP / permlane
exchanges in place of the lane shuffles, the Qwen attention and the q8_0 dequant.

`--ppl` 16,384 at 8,192, the 128K configuration's flags, two runs each: ppl 46.5762 in all four runs; compute 26.95 /
27.01 s before, 26.62 / 26.63 s with them (-1.3%). Server, 128K configuration, prefill ~8.5K, six requests each:
499.7-567.2 tok/s before, 517.8-573.2 with them, inside the spread. On by default (identical results, measured
faster); `HY4_PF_RMTILE=0` gives the kernel of before.

### Reusable EXL3 cache policy and cross-GPU peer cache (2026-12-25)

Analysis of real session expert maps (`local/expert-map-hy4.json` from 2026-12-18 and `local/expert-map-hy4-vision.json`
from 2026-12-25) showed `local/hy4-expert-profile.txt` hit only 41.4-47.6% of card 0's routes (vs 67.9-75.6% oracle
uniform at 200 slots/layer, and 83.9-88.9% oracle global across all 41 layers).

Added model-agnostic helpers in `include/almond/exl3/core/exl3_cache_policy.hpp` (tested by
`tests/tools/test_exl3_cache_policy.cpp`), safety checks on `hipStreamSynchronize` and `0 <= expert_id < NE` in
`src/hy4/hy4_exl3.cu` (prevents `SIGSEGV` on corrupted GPU expert ids), and four opt-in env flags (default path
unchanged):

- `HY4_EXL3_PROFILE_SAVE=<path>`: merges live route hits atomically into `<path>` at exit.
- `HY4_EXL3_GLOBAL_PROF=1`: greedy cross-layer slot allocation per card respecting double-buffered prefetch capacity.
- `HY4_EXL3_ADAPT_LFU=1`: decayed-frequency victim selection with admission and stale guards.
- `HY4_EXL3_PEER=1` (optional `HY4_EXL3_PEER_C1_OWN=N`): static peer expert donation from card 1's spare VRAM to
  card 0's hottest missing experts; both GPUs execute every card 0 MoE layer in parallel over host-staged activations
  (no P2P required). Default keeps 100% of card 1's own layers resident (zero weight copies over card 1's PCIe 4.0 x2
  link) and reserves ~3.3 GiB free on card 1 for compute buffers and HIP pool.

Measured on a held-out 4,096-token real session slice (2026-12-25, `-n 128 --temp 0`, 128K `local/hy4-local.json`
flags, `--reserve-mib 1800,1500`):

| Configuration | Prefill 4K | Decode 128 | Resident% | Decode copies (c0 / c1) | Staged (pf) | Resident |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` (`hy4-expert-profile.txt`, LRU) | 506.2 / 507.1 tok/s | 26.12 / 26.05 tok/s | 87.8-87.9% | 14,944-15,065 / 0 | 35,532 | 11,632 |
| `lfu` (`hy4-expert-profile.txt`, `ADAPT_LFU=1`) | 538.1 tok/s | 23.84 tok/s | 84.7% | 18,325 / 0 | 35,532 | 11,632 |
| `dec18` (2026-12-18 profile, LRU) | 538.5 tok/s | 26.42 tok/s | 88.3% | 14,469 / 0 | 35,062 | 11,632 |
| `dec18_global_lru` (`GLOBAL_PROF=1`, LRU) | 537.7 tok/s | 26.52 tok/s | 88.3% | 14,470 / 0 | 34,987 | 11,649 |
| `peer` (`PEER=1 GLOBAL_PROF=1`, auto `c1_own=512`) | 491.7 / 482.7 tok/s | **31.70 / 32.74 tok/s** | **88.4%** | **11,517-11,605 / 0** | **32,475** | **12,285** |

Notes:
- `ADAPT_LFU=1` with profile seeding lost ~10% decode (stale seed declined ~9,000 useful swaps); stays off.
- `PEER_C1_OWN=256/320` (evicting card 1's own experts to donate 3,030-3,670 slots) cut card 0 copies by 47-48%
  (14,944 -> 7,709-7,959) and raised hit rate to 90.5-90.6%, but card 1's PCIe 4.0 x2 copies cost 831 us/expert
  (1,368-2,303 ms decode, 6.50-8.45 s prompt) and lowered net speed to 17.7-22.2 tok/s.
- With `c1_own=512` (zero x2 copies), `peer` was deterministic across runs (identical first 32 ids, 38 DFly2 rounds,
  89/114 drafts accepted = 3.34 tok/round vs base's 47 rounds = 2.72 tok/round; ~102-106 ms/round vs 104 ms/round).
- Perplexity & KL over 2,047 scored rows (`-c 4096`): `base` vs `base` and `GLOBAL_PROF=1` vs `base` both give
  `ppl 321.4998`, `KL 0.00000`, `100.00%` top-1. On `peer`, single-layer `L1` output matches `base` to
  `max_diff 6.89-7.55e-6`, `mean_diff 4.35-5.03e-8` (0 rows > `1e-4`), and chunk `ppl` stays flat (`320.79-322.05` vs
  `321.50`), while discrete top-16 tie flips (`28/1024` rows > `1e-3` at `L2`) yield `KL 0.52-0.56` (`80.7-81.1%`
  top-1). Keep `HY4_EXL3_PEER=1` opt-in.

#### 256K follow-up and `HY4_EXL3_PEER_KEEP_MIB` (2026-12-25)

Added `HY4_EXL3_PEER_KEEP_MIB=<mib>` (default `3300`, keeping 128K unchanged) because the 256K KV cache + indexer +
`dmask` (allocated after `exl3_load_cached`) and larger compute buffers (`3506 MiB` vs `~1889 MiB` on card 1 at
`--ubatch 1024`) need more headroom on card 1.

Measured on a 4,096-token real-text prompt (`docs/hy4/EXL3.md`, `GGUF_NOTES.md`, `src/hy4/hy4_engine.cpp`, `-c 262144`,
`-n 128 --temp 0`):

| Configuration | Split c0/c1 | Resident | Prefill 4K | Decode 128 | ms/step | copies/step | Free c0 / c1 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `u1024` `base` (`reserve 2800,2000`) | 31 / 10 | 10,700 (51.0%) | 457.4 tok/s | 21.20 tok/s | 4.14 ms | 12.37 | 0.77 / 1.54 GiB |
| `u1024` `global` (`GLOBAL_PROF=1`) | 31 / 10 | 10,705 (51.0%) | **466.3 tok/s** | 21.52 tok/s | 4.08 ms | 12.30 | 0.73 / 1.54 GiB |
| `u1024` `peer5000` (`KEEP_MIB=5000`) | 31 / 10 | 11,184 (+492) | — | OOM | — | — | 0.75 / 0.29 GiB |
| `u1024` `peer5400` (`KEEP_MIB=5400`) | 31 / 10 | 11,027 (+335) | 445.7 tok/s | 20.89 tok/s | 4.26 ms | 12.36 | 0.75 / 0.68 GiB |
| `u512` `global` (`reserve 2000,1600`) | **30 / 11** | **11,567 (55.1%)** | 398.9 tok/s | 22.32 tok/s | **3.27 ms** | **8.56** | 0.55 / **1.97 GiB** |
| `u512` `peer4000` (`KEEP_MIB=4000`) | **30 / 11** | **11,927 (+373)** | 411.9 tok/s | 34.50 tok/s* | **3.34 ms** | 9.15 | 0.55 / 1.02 GiB |

\*`u512 peer4000` ran 37 DFly2 rounds vs 58 in `u512 global` (`3.34` vs `3.27 ms/step`). Switching `hy4-256k` to
`--ubatch 512 --reserve-mib 2000,1600` + `HY4_EXL3_GLOBAL_PROF=1` shifts one full layer (512 resident experts) to card 1
(`31/10 -> 30/11`), cutting decode step time by 20% and PCIe copies/step by 30% while keeping `1.97 GiB` free on card 1
and exact `KL 0.00000` output (without needing `HY4_EXL3_PEER=1` on 256K).

Local configs updated (2026-12-25): `local/hy4-local*.json` enables `HY4_EXL3_GLOBAL_PROF=1`, `HY4_EXL3_PEER=1`, and
`HY4_EXL3_PROFILE_SAVE=local/hy4-expert-profile-live.txt`; `local/hy4-256k-local*.json` uses `--ubatch 512`,
`--reserve-mib 2000,1600`, `HY4_EXL3_GLOBAL_PROF=1`, and `HY4_EXL3_PROFILE_SAVE=local/hy4-expert-profile-live.txt`.

#### Native hybrid CPU prefill (`HY4_EXL3_CPU_PREFILL=1`, 2026-12-25)

Wired Almond's own built-in AVX-512 VNNI/VBMI EXL3 CPU pool (`src/exl3/cpu/exl3_moe.cpp`, consuming `L->arena`'s
canonical `Band8` layout directly with `set_cache_budget(0)` — zero extra RAM copy, zero external dependencies) into
`src/hy4/hy4_exl3.cu` behind opt-in env flags:

- `HY4_EXL3_CPU_PREFILL=1`: runs non-resident, non-peer prefill experts on the CPU pool in parallel with GPU 0 and
  optional peer GPU 1 (`run_rows_bg` / `run_rows_join`). By default (`HY4_EXL3_CPU_NO_PREFETCH=1`) drops card 0's
  `1.58 GiB` prompt prefetch buffers, reclaiming ~627-642 extra resident VRAM experts on card 0.
- `HY4_EXL3_CPU_MAX_ROWS=N`: hybrid route filter — only missing experts with `<= N` rows go to CPU (avoids
  `Exl3CpuMoe`'s `MAX_M=4` repeated DDR5 scans on busy experts); larger missing experts stay on GPU 0.
- `HY4_EXL3_CPU_THREADS=N`: optional CPU pool thread override (default `0` = all physical cores).

Measured on 8,192 real-text tokens (`-c 131072 --reserve-mib 1800,1500 -n 128 --temp 0`):

| Configuration | Resident | Staged | CPU rows (`trellis`) | CPU wait | Prefill 8K | Decode 128 (`ms/step`, `copies/step`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` (`u1024`, prefetch) | 11,632 (55.4%) | 68,885 | 0 | — | 458.3 tok/s (17.87 s) | 23.32 (3.48 ms, 9.91) |
| **`peer`** (`GLOBAL_PROF=1 PEER=1`) | 12,283 (58.5%) | 63,752 | 0 | — | **546.1 tok/s (15.00 s)** | **31.95** (3.48 ms, 8.60) |
| `cpu_pf` (`max_rows=0`, drop pf) | 12,278 (58.5%) | 0 | 1,900,021 (1,328.4 GB) | 18.33 s | 213.4 tok/s (38.39 s) | 26.00 (3.62 ms, 10.45) |
| `peer+cpu` `max_rows=0` (drop pf) | 12,910 (61.5%) | 0 | 1,727,279 (1,208.5 GB) | 16.26 s | 220.3 tok/s (37.18 s) | 23.21 (3.66 ms, 9.99) |
| `peer+cpu` `max_rows=4` (drop pf) | 12,910 (61.5%) | 46,399 | 28,880 (33.2 GB) | 0.00 s | 349.9 tok/s (23.41 s) | 32.56 (3.32 ms, 7.55) |
| `peer+cpu` `max_rows=8` (drop pf) | 12,910 (61.5%) | 38,437 | 79,778 (75.5 GB) | 0.00 s | 430.2 tok/s (19.04 s) | 22.69 (3.47 ms, 9.09) |
| `peer+cpu` `max_rows=16` (drop pf) | **12,910 (61.5%)** | **27,735** | **210,031 (173.4 GB)** | **0.00 s** | 456.0 tok/s (17.96 s) | **33.76 (3.13 ms, 6.47)** |
| `peer+cpu` `max_rows=24` (drop pf) | 12,910 (61.5%) | 20,810 | 350,043 (273.4 GB) | 0.46 s | 404.9 tok/s (20.23 s) | 22.53 (3.55 ms, 7.60) |
| `peer+cpu` `max_rows=32` (drop pf) | 12,910 (61.5%) | 15,855 | 489,862 (371.2 GB) | 1.93 s | 434.1 tok/s (18.87 s) | 25.33 (3.48 ms, 8.64) |
| `peer+cpu` `max_rows=16` (keep pf) | 12,274 (58.5%) | 30,857 | 224,654 (184.7 GB) | 1.90 s | 423.7 tok/s (19.33 s) | 25.03 (3.24 ms, 8.42) |

Key takeaways:
- `peer` (no CPU prefill) wins prefill by a wide margin (`546.1 tok/s`, **+19.2% vs `base`**) and keeps decode fast
  (`31.95 tok/s`, **-36.2% copies vs `base`**).
- `HY4_EXL3_CPU_PREFILL=1` stays opt-in: with `max_rows=0`, `Exl3CpuMoe`'s `MAX_M=4` chunks re-stream busy experts from
  DDR5 (`1.3 TB` for 8K). With `max_rows=16` and `drop_prefetch=1`, CPU wait is `0.00 s` and reclaimed VRAM pushes
  resident experts to `12,910` (61.5%, `92.6%` decode resident, `3.13 ms/step`), trading prefill (`546 -> 456 tok/s`,
  same as `base`) because per-slice fallback staging to `pfst` synchronizes each slice.
- Reaching Strata-class prefill (`6.59 s` on 8K) still requires changing placement itself from the `30/11` layer split
  to a uniform per-expert split across card 0 + card 1 + CPU across all 41 MoE layers.

#### Global 41-layer `HY4_EXL3_SPLIT_ALL=1` with card 1 CPU overflow (2026-12-25)

Added opt-in `HY4_EXL3_SPLIT_ALL=1` in `src/hy4/hy4_exl3.cu` (implies `HY4_EXL3_PEER=1`, optional
`HY4_EXL3_PEER_C1_OWN=N`). Instead of pinning 100% of card 1's 11 layers (`512/512`), card 1 keeps only the globally
hottest experts of its layers (with `adapt=false`, **zero PCIe x2 weight copies**), donates all freed slots
(`2,051-3,013` experts = `5.11-7.50 GiB`) to card 0's hottest missing experts, and serves card 1's cold-tail misses
in parallel on Almond's built-in AVX-512 VNNI/VBMI CPU pool (`run_rows_bg` / `run_rows_join`).

Measured on 8,192 real-text tokens (`-c 131072 --reserve-mib 1800,1500 -n 128 --temp 0`, `hy4-expert-profile.txt`):

| Configuration | c1 own / peer donated | c0 decode copies (host ms) | c1 CPU dec join | c0 pf / c1 pf | Prefill 8K | Decode 128 (`ms/step`) |
| --- | :---: | ---: | ---: | :---: | ---: | ---: |
| **`peer`** *(active on `hy4`)* | **512 / 647** | 10,058 (1,051 ms) | 0 ms | **8.91 s / 3.12 s** | **441.5 tok/s (18.55 s)** | **33.49 tok/s (3.32 ms)** |
| `split_384` | 384 / 2,051 | 11,277 (1,291 ms) | 308 ms | 9.27 s / 5.25 s | 382.5 tok/s (21.41 s) | 23.43 tok/s (3.82 ms) |
| `split_320` | 320 / 2,755 | **5,782 (712 ms)** | 366 ms | 9.44 s / 8.20 s | 331.3 tok/s (24.73 s) | 27.89 tok/s (3.67 ms) |
| `split_auto` | 278-311 / 3,013 | **6,378 (768 ms)** | 486 ms | 9.44 s / 8.56 s | 330.4 tok/s (24.80 s) | 25.99 tok/s (3.62 ms) |

Conclusion: on this machine (card 0 x16, card 1 x2, 12-core Zen 5 DDR5, 38.2 vs 52.3 GiB pinned RAM), `SPLIT_ALL` cuts
card 0's decode copies by 37-43%, but card 1's CPU overflow costs more (`366-486 ms` decode, `+2.1-5.4 s` prefill)
than it saves, so `peer` (`c1_own=512`, `0` x2 copies) stays the best setting and `SPLIT_ALL` remains opt-in.
(Note: our offline simulation on real Dec 18 -> Dec 25 maps showed `SPLIT_ALL` rises from `64.45%` to `68.63%` static
VRAM hit rate — worth re-testing once `local/hy4-expert-profile-live.txt` replaces the older `hy4-expert-profile.txt`.)

#### Combined `ngram_embedding.safetensors` support (Hy4.1-flash EXL3, 2026-12-25)

Extended `open_engram()` in `src/exl3/hy4/pack_reader.cpp` to also read the single-file 4-ring
`ngram_embedding.safetensors` layout used by `Xylolabs/Hy4.1-flash-EXL3-3.0bpw` (`K=4`, 30.73 GiB) and
`Honkware/Hy4.1-flash-exl3-3.0bpw` (`K=3`, 23.36 GiB, includes `mtp.safetensors` 0.47 GiB), alongside the existing
4-file `engram.layers.{1,11,21,31}.safetensors` layout (`0xBakeer`). All metadata, tensor names
(`model.layers.<il>.engram_layer.multi_head_embedding.embedding.*`), row sums, and `config.json` moduli are verified
identically; the combined file is opened once and shared across all 4 Engram rings.

Also handled the three remaining layout differences in `Xylolabs/Hy4.1-flash-EXL3-3.0bpw` (`src/exl3/hy4/pack_reader.cpp`):
- unquantized `self_attn.kv_b_proj.weight` (`F16 [heads * (NoR + V), Kr]`), split directly into BF16 `k_b` / `v_b`;
- `F16` `compressed_indexer.{token_key_projection,head_weight_projection}.weight` (converted to BF16 via `direct_bf16()`);
- stacked `engram_layer.*` tensors (`key_proj.{weight,bias}`, `value_proj.{weight,bias}` F16, `norm_key.weight`,
  `norm_query.weight`, `head_norm.weight`, `branch_scales`).

Verified end-to-end (2026-12-25, `local/hy41-local.json`, `-c 131072`, no MTP/DFly2.1/profile yet):
`models/hy41-exl3-3.0` built its `8.00 GiB` Q8_0 trunk image in `188.3 s` (read back in `1.6 s`), loaded in `29.2 s`
(`12,424 / 20,992` experts resident = `59.2%`, `28` layers at `206` on card 0, `13` layers at `512` on card 1,
`35.7 GiB` kept RAM, `0.79 / 2.88 GiB` free), and generated coherent text at `24.31 tok/s` (`89.8%` decode resident,
`0` copies on card 1) on `"The capital of France is"` -> `" Paris. The capital of Germany is Berlin. The capital of France is Paris."`.

#### Official DFly2.1 (`logit_correction`, `sample_from_anchor=true`) + peer optimization (2026-12-25)

Downloaded Tencent's official BF16 DFly2.1 shard (`tencent/Hy4.1-flash/model-00132-of-00132.safetensors`, `1.59 GiB`),
extended `tools/models/hy4/dfly_convert.py` (`logit_correction.*` -> `dfly.lcorr.*`, optional `mtp_fusion.gate1/gate2`),
and converted it to `models/hy41-dfly2/hy41-dfly2-bf16.gguf` (`92` tensors, `1.6 GiB`).

Added native DFly2.1 support in `src/hy4/hy4_engine.cpp`:
- `fuse012` optional `gate1` / `gate2` projection into draft slots 1 and 2;
- `sample_from_anchor=true` (slots `0..nt-2` instead of DFly2's `1..nt-1`);
- low-rank `logit_correction`: `logits = output.weight @ h + slot_scale[step] * (out_proj @ down_proj @ swiglu(norm(h) :: norm(prev)))`.

Also generated `models/hy41-exl3-3.0/hy41-vocab.gguf`, created `local/hy41-local-vision.json`, and captured
`local/hy41-expert-profile.txt`. Measured with `HY4_EXL3_GLOBAL_PROF=1 HY4_EXL3_PEER=1` (`-c 131072 --reserve-mib 1800,1500 --temp 0`):

| Workload | Config | Drafts accepted | tok/round | Decode tok/s | Prefill |
| --- | --- | ---: | ---: | ---: | ---: |
| Coding (192 tok) | `nodraft + peer` | — | 1.00 | 25.37 tok/s | — |
| Coding (192 tok) | `dfly21 n=3` (before `sample_from_anchor` fix) | 79 / 339 (23.3%) | 1.70 | 20.82 tok/s | — |
| Coding (192 tok) | `dfly21 n=7 + peer` | 125 / 469 (26.7%) | 2.87 | 22.06 tok/s | — |
| Coding (192 tok) | `dfly21 n=5 + peer` | 112 / 395 (28.4%) | 2.42 | 22.93 tok/s | — |
| Coding (192 tok) | `dfly21 n=3 + peer` | 109 / 246 (44.3%) | 2.33 | 27.50 tok/s | — |
| **Coding (192 tok)** | **`dfly21 n=2 + peer`** | **107 / 168 (63.7%)** | **2.27** | **31.39 tok/s** | — |
| 8K (128 tok) | `nodraft` (no profile) | — | 1.00 | 18.39 tok/s | 552.3 tok/s |
| 8K (128 tok) | `dfly21 n=3 + peer` | 73 / 162 (45.1%) | 2.35 | 20.51 tok/s | 518.6 tok/s |
| **8K (128 tok)** | **`dfly21 n=2 + peer`** | **73 / 112 (65.2%)** | **2.30** | **22.42 tok/s** | **519.6 tok/s** |

`local/hy41-local.json` and `local/hy41-local-vision.json` now use `--dfly models/hy41-dfly2/hy41-dfly2-bf16.gguf --mtp-n 2`,
`--exl3-profile local/hy41-expert-profile.txt`, `HY4_EXL3_GLOBAL_PROF=1`, and `HY4_EXL3_PEER=1` (`645` peer experts
on card 1, `0` copies on card 1, `0.87 / 0.76 GiB` free).

256K (`local/hy41-256k-local.json` / `-vision`): `--ubatch 512 --reserve-mib 3600,1600`, DFly2.1 `--mtp-n 2`,
`HY4_EXL3_GLOBAL_PROF=1` (no `PEER=1`). Verified: `ROCm0 2123 MiB ROCm1 1778 MiB`, `0.62 / 1.97 GiB` free,
`10,882 / 20,992` experts resident (`51.8%`), `loaded in 36.3 s`, DFly2.1 `18 / 30` accepted (`60.0%`, `2.20 tok/round`,
`27.05 tok/s`). Vision encoder (`mmproj-Hy4.1-flash-BF16.gguf` + `hy41-vocab.gguf`) verified on CPU (`READY 3072`,
`OK 56 56 1 861`). Old Hy4.0-flash files (`models/hy4-exl3-3.0`, `models/hy4-dfly2`, `models/hy4-iq2ah`, ~114 GB)
and configs were removed on 2026-12-25; `models/hy4-mtp/Hy4-Flash-mtp-BF16.gguf` is retained as the `--mtp-from`
metadata source (`local/fetch.sh hy4 hy4-vision` fetches the complete Hy4.1-flash setup on a new machine).



