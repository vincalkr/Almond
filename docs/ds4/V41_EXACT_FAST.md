# DeepSeek-V4.1-Flash-1017 with exact routing on this box

The model is DeepSeek-V4.1-Flash-1017 as the
[ISTA-DASLab GSQ-RCO IQ2_XXS pack](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF), run with
the model's own routing (`--route-bias 0 --route-bias-file 0`): every expert the router picks is computed, wherever it
is. The box: two RX 7900 XTX (`gfx1100`, 24 GB; card 1 behind a PCIe 4.0 x2 chipset link), Ryzen 9 9900X (12 cores,
AVX-512), 122 GiB RAM, the pack on a PCIe 5.0 NVMe (ext4), ROCm 7.14. Every number below was measured on this box with
this pack; one-shot runs are greedy and, unless they say otherwise, forced on one reference token stream
(`ALMOND_FORCE_IDS`, `ALMOND_DEC_MARGIN=1` counting the positions whose argmax differs) so that the arms of a
comparison decode the same text.

## The pack

Four shards, 138.2 GB: per layer, gate/up IQ1_M, IQ2_XXS or IQ2_XS and down IQ1_M, IQ2_XXS or IQ2_XS - eight
(gate, down) classes over the 40 layers (14 all IQ1_M, 9 IQ2_XXS/IQ1_M, 5 IQ2_XS/IQ1_M, 5 IQ2_XXS/IQ2_XXS,
3 IQ2_XXS/IQ2_XS, 2 IQ1_M/IQ2_XXS, 1 IQ2_XS/IQ2_XS, 1 IQ2_XS/IQ2_XXS); experts 132.1 GB, a mean expert blob of
8,598,528 bytes; the dense half 5.2 GB, Q5_K except `attn_q_a` and `attn_kv` (Q8_0) and the BF16 router, indexer and
Engram q/k.

Its GGUF carries llama.cpp metadata, not the `deepseek41.*` keys this engine reads. `tools/v41/ds41_pack_meta.py`
writes them into a 511 KB overlay (`local/rco-iq2xxs-meta/meta.gguf`, read through `DS41_META`): geometry and the
config JSON from `local/rco-iq2xxs-meta/geometry-keys.json` (68 keys of the checkpoint, 8 KB, in the repo), compress
ratios and kv / index source layers derived from which compressor tensors the pack holds, and the Engram token map,
primes and multipliers read from the pack's own I32/I64 tensors (129,280 map ids; the primes must tile the two Engram
tables' 384,006,168 and 384,016,682 rows exactly, so a wrong read fails at once). Rebuilt from the JSON alone it is
byte-identical to the one in use. In the engine: expert blobs are read from whichever shard holds their stacked
tensor (one buffered and one `O_DIRECT` descriptor per shard); the Engram tensors `engram_q` / `engram_k` /
`engram_wkv` are stored BF16 and Q5_K and re-typed to F32 at load (on the CPU path too: ggml-cpu has no f32 x bf16
binary op); `attn_output_a` is stored flattened; the embedding rows are Q5_K and go through the type traits; the VL
router bias `exp_probs_b_vl.bias` is not in this pack: `DS41_VL_BIAS` adds it from `local/rco-iq2xxs-meta/vl-bias.gguf`
(the checkpoint's `ffn.gate.bias_vl`; the pack's text bias is bit-identical to the checkpoint's, 2026-10-28).
`test_ds41_geometry <shard 1>` passes with the overlay.

## Where an expert is computed

| tier | what | experts |
| --- | --- | ---: |
| card 0's VRAM | the ranked head, then an LRU cache with background promotion (`ALMOND_VRAM_BG`) | ~2,100-2,200 |
| card 1's VRAM | `--peer-device 1`: a 22 GiB store (`ALMOND_PEER_GIB=22`) of ranked experts the arena does not hold (`ALMOND_PEER_DISJOINT=1`), adaptive (`ALMOND_PEER_ADAPT=1`); a miss it holds is computed there and only n_embd floats cross the link | ~2,750 |
| CPU | the RAM arena: `--arena-gib 80` of pinned RAM with the ranking past the VRAM head (`--arena-skip-vram`); a file-tier read takes a slot (`--arena-adapt`), an expert card 1 holds first (`ALMOND_ARENA_EVICT_PEER=1`); 12 threads compute those experts' rows (`--threads 12`, the physical cores) | ~10,000 |
| NVMe | everything else, read when routed | ~3,100-3,400 |

The order the tiers are filled in is the rank (`local/rank.bin`; `local/update-rank.sh` rebuilds it, below).

## The configuration (`local/ds41-local.json`)

Flags: `--backend cuda --experts gpu --threads 12 --ctx 262144 --kv-q8 --prompt-batch 8192 --arena-gib 80
--arena-skip-vram --arena-adapt --vram-margin 0.5 --peer-device 1 --pf-b 0 --pcie 0 --route-bias 0
--route-bias-file 0`, the Engram tables, the rank, `--dump-routes local/routes-rco` and the conversation pool and
disk store (below). `--pf-b 0` turns the predicted-expert prefetch off and `--pcie 0` the PCIe-staged compute of
misses: a miss outside the cards is computed by the CPU from the arena. `--vram-margin 0.5` leaves 0.5 GiB of card 0
free beside the expert cache. `--kv-q8` keeps the compressed KV and the indexer keys in q8_0. Prompts of more than 2560
tokens skip layers 21-39 for all but their last 2560 tokens (enc-skip, on by default): those layers see earlier
tokens only through layer 20's compressed KV and index keys, and the last row is byte-identical to the full pass.

Environment: `ALMOND_DENSE_REQUANT=q6_K` (the 84 Q8_0 dense matrices to q6_K, below), `ALMOND_DENSE_NOCONT=1` (no
`ggml_cont` of an already contiguous tensor), `ALMOND_DENSE_ALIAS=1` (results written straight into the persistent
state tensors), `ALMOND_SUM_ZEROCOPY=1` (the weighted sum of a layer's experts reads the CPU's and card 1's rows from
their pinned host buffers), `ALMOND_PRESTAGE_GIB=1.5` / `ALMOND_PRESTAGE_MIN=512` (a device region the prompt path
stages the next layer's experts into), `ALMOND_VRAM_BG=1`, `ALMOND_PF_NO_DUMMY=1`, `ALMOND_NO_LARGEPAGES=1`, the
peer switches above, `ALMOND_SERVE_STEP_MAX=96` (up to 96 new prompt tokens run as decode passes, more as a batch),
`ALMOND_SERVE_BATCH_KEEP=1024` (a batch of up to 1,024 new tokens keeps the VRAM cache, lending its tail: docs/SPEED_LEVERS.md, 2026-11-11),
`ALMOND_SERVE_PASS_BATCH=1`, `ALMOND_SERVE_PASS_BIAS=0`.
Since 2026-12-09 also `ALMOND_SHEXP_FUSE=1`, `ALMOND_FINISH_ALIAS=1` and `GGML_CUDA_Q8_REUSE=1` (the shared expert as
one fused mat-vec, the finish graph writing x_state in place, one q8_1 quantization per shared input): the decode's
dense call 25.37 -> 23.63 ms a token on Promessi Sposi, the same at 17K, the same tokens
(docs/ds4/ATTN_FUSION_PLAN.md, steps 1-3). Since the same day `ALMOND_KV_GATHER=1` (the attention's K and mask
assembled in one kernel): dense call 18.72 -> 17.06 ms a token on Promessi Sposi, 21.93 -> 20.68 at 17K (medians of
3), the same tokens (ATTN_FUSION_PLAN.md, step 4).

## Card 0's promotion window (2026-12-09)

`ALMOND_DEC_ROUTE_LOG=<file>` (diagnostic, ds41_moe.cpp): every decode call's routed experts and where each was
served from. Forced runs, the configuration (`local/sweep-route-1209/`): at 17K card 0 serves 56.5%, card 1 14.0%,
RAM 26.3%, the file 3.2%; Promessi Sposi 77.2 / 8.0 / 12.8 / 1.9%. The VRAM share rises through the decode (17K by
quarters 56 -> 72 -> 73 -> 81%, Promessi Sposi 77 -> 86 -> 89 -> 90%): the cache adapts, slowly. Of the rows served
from RAM or the file, 53% (17K) / 45% are an expert's first miss and 35% / 32% its second: `ALMOND_VRAM_BG=1` promoted
only an expert that missed again within 4 calls of its layer (`ALMOND_VRAM_BG_WIN`, default 4). The decode's own
working set fits: its 4,861 most used experts would serve 97.6% / 98.6% of the rows.

`ab-dense-levers.sh`, power-tune on, ms a token from `ALMOND_DEC_PROF` (begin + attention + tier + finish), medians;
3 rounds (`local/sweep-vbg-1209/`) and the first round or two of a 5-round run stopped early (`local/sweep-vbg5-1209/`):

| | 17K total | 17K tier | Promessi Sposi total | Promessi Sposi tier |
| --- | ---: | ---: | ---: | ---: |
| the configuration (`ALMOND_VRAM_BG=1`, window 4), 5 runs | 52.4 | 27.6 | 37.7 | 15.4 |
| `ALMOND_VRAM_BG=2`, window 16, 4 runs | 51.0 | 24.7 | 40.8 | 13.7 |
| `ALMOND_VRAM_BG_WIN=64`, 4 runs | 49.6 | 24.1 | 35.9 | 13.5 |

The tier per run: the configuration 26.3-27.6 at 17K (and 33.5, 45.5 disturbed), 14.7-15.5 on Promessi Sposi (18.8);
window 64 23.8-24.3 (31.9), 13.1-13.5 (15.2). Two promotions a call lowered the tier as much but two of its Promessi
Sposi runs had a slow attention or begin step. Argmax differences as the reference in every run: the same tokens.
On these forced runs window 64 was -2.8 ms a token at 17K (-5%), -1.8 on Promessi Sposi (-5%), and it went into
`local/ds41-local*.json` the same day. Through the server it did not hold (`ab-vram-conv.py 2 4,64` with
`KNOB=ALMOND_VRAM_BG_WIN`, the dev-code review and three follow-ups, 128 tokens each, `local/sweep-win-serve-1209/`):
window 4 19.7 / 19.4 / 23.3 / 23.5 and 20.5 / 22.7 / 24.4 / 20.7 tok/s (mean 21.8), window 64 20.0 / 20.8 / 20.6 /
23.4 and 19.4 / 19.9 / 22.7 / 22.8 (mean 21.2), hit rates 0.69-0.83 in both. Taken out of the configurations again: the
default window 4 stays. A forced run continues its prompt's text, so cache measurements on it overstate what a real
answer gets (see also the next section); check them through the server.

## Both cards seeded from the prompt's routing: one-shot faster, server not; opt-in, off (2026-12-09)

After a batch prompt card 0's cache opens in the rank's order (`local/rank.bin`, the same for every prompt) and card 1
(`ALMOND_PEER_DISJOINT`) takes the rank's tail, the experts the RAM arena does not hold. Offline, on the 17K forced
run's routing (`local/sweep-route-1209/`), the share of the decode's rows the two cards would hold from the first
token: the rank 47% (card 0 alone 22%), the prompt's own counts 93% (68%), the decode's own best 98% (81%).

`ALMOND_VRAM_CONV=1000` (card 0 from the conversation's counts, the existing switch) with `ALMOND_PEER_CONV=1` (new,
ds41_moe.cpp `peer_seed`: card 1 takes the next most-routed experts card 0 does not hold, those the arena does not
hold first, from the arena or the model file, then the rule above).

Forced one-shot runs, `ab-dense-levers.sh`, 3 rounds, power-tune on (`local/sweep-seed-1209/`, the first version of
the switch, card 1's picks most-used first wherever they were): 17K 21.51 / 20.95 / 17.85 -> 22.99 / 22.40 / 22.34
tok/s, Promessi Sposi 26.20 / 26.02 / 23.86 -> 27.27 / 27.31 / 27.39; VRAM 67.5% -> 84.8% of the rows at 17K; the same
tokens.

Through the server (`local/bench-v41/ab-vram-conv.py 2 0,1000` with `PEER_CONV=1`: the dev-code review, 16,701
tokens, and three ~400-token follow-ups, 128 tokens each, greedy; `local/sweep-seed-serve-1209/`,
`local/sweep-seed-serve2-1209/`): no gain. The first version, first turn 19.4 / 19.8 -> 16.8 / 16.8 tok/s (736 file
reads against 115: card 1 had given up the file-only experts); the arena-misses-first order, the four turns 17.1 /
20.2, 20.1 / 20.0, 21.9 / 20.5, 23.2 / 21.5 off against 15.7 / 19.5, 21.5 / 21.2, 22.0 / 21.5, 20.6 / 20.3 on, hit rate
0.70-0.72 in both. The forced run continues the prompt's own text, so its decode routes like its prompt; the model's
own answer (a review of the code it read) does not. Off; card 1 is seeded once per server start in any case.

## Speed (2026-10-26)

One-shot, the configuration's flags, power-tune on (`local/power-tune.sh`: NVMe APST and CPU C3 off, `performance`
governor), 3 runs each (`local/bench-v41/ab-rco-requant.sh`, `ab-rco-levers.sh`; `local/sweep-rco-rq`,
`local/sweep-rco-lev`):

| | tok/s |
| --- | ---: |
| decode, Promessi Sposi (19-token prompt, 300 tokens) | 23.2-23.7 |
| decode at 17K context (128 tokens; one-shot with the server's elastic state columns, `ALMOND_ELASTIC_COLS=1`) | 18.4-19.2 |
| prompt from scratch, 8,192 tokens | 371-414 |
| prompt from scratch, 17,349 tokens | 433-459 |
| prompt from scratch, 25,500 tokens | 458-484 |

A from-scratch 123,416-token prompt read at 483-493 tok/s (`local/bench-v41/repro-mmq-crash.py`, 2026-10-27).
Through the server, in a coding-agent session at 120-190K context: 16-20 tok/s decode, a turn's new tokens (tens to
~1,500) resumed on the saved conversation in 0.6-10.5 s (`local/serve-engine.log`, 2026-10-27).

## Quality (2026-10-26)

Lucebox's held-out set (8 x 1024 tokens; `local/eval-lucebox/run-eval.sh`, one card, arena 75 GiB, ctx 4096,
`--kv-q8`, 12 threads; `--against` scores one run's logits against another's):

| run | ppl | own top-1 | against | KL | same top-1 |
| --- | ---: | ---: | --- | ---: | ---: |
| the pack's iq4_nl Engram table (`rco-iq2xxs-iq4eng`) | 10.334 | 50.6% | | | |
| the checkpoint's FP8 Engram rows (`rco-iq2xxs-fp8eng`) | 10.369 | 50.7% | iq4_nl | 0.026 | 93.6% |
| FP8 rows, repeated (`rco-iq2xxs-fp8eng-rep`) | 10.369 | 50.7% | FP8 | 0.000 | 100% |
| FP8 rows + `ALMOND_DENSE_REQUANT=q6_K` (`rco-iq2xxs-fp8eng-q6k`) | 10.372 | 50.7% | FP8 | 0.018 | 94.7% |

The one-card eval is deterministic (the repeat is bit-identical), so the two small KLs are real; neither moves the
ppl. The FP8 1017 checkpoint itself reads ppl 8.56 on this set.

antirez's Q2 (`antirez/deepseek-v4.1-flash-gguf`, `DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf`, 365.7 GB
with its FP8 Engram rows; routed gate/up IQ2_XXS, down Q2_K, attention / shared experts / output Q8_0, imatrix on 8,192
tokens; main weights 151.77 GiB against the pack's 138.2 GB) carries the `deepseek41.*` keys, so it runs without
`DS41_META`. Same script and settings, the checkpoint's FP8 Engram rows (2026-12-12, the file on a USB disk):

| run | ppl | own top-1 |
| --- | ---: | ---: |
| GSQ-RCO pack, FP8 rows (`rco-iq2xxs-fp8eng`) | 10.369 | 50.7% |
| antirez Q2, FP8 rows (`antirez-q2-fp8eng`) | 9.822 | 51.2% |

From the FP8 checkpoint's 8.56: +1.26 against +1.81, 30% less loss for 25 GB more experts (which on two cards stay
in RAM or on the SSD).

Speed through the server (2026-12-12): `local/ds41-local.json` against the same with antirez's file without its
Engram tensors (`local/ds41-antirez-local.json`, 162.96 GB, `DS41_META` empty, Engram from `models/engram-1017`;
seq 0 of Lucebox gives the same ppl as the full file), two cards, one after the other, two rounds each; decode is the
mean of `speed.py`'s three prompts (600 tokens, thinking low, temperature 0):

| | decode tok/s | prefill 16.8K tok/s | prefill 67.6K tok/s |
| --- | ---: | ---: | ---: |
| GSQ-RCO pack | 24.1 | 507 | 654 |
| antirez Q2 | 20.1 (-17%) | 397 (-22%) | 511 (-22%) |

The configuration's `ALMOND_DENSE_REQUANT=q6_K` re-types antirez's Q8_0 matrices too, so the served model is not
exactly the one whose ppl is above.

Where the gap is: antirez's experts are 9.9 MB against 8.6, and its dense half is Q8_0, so 1,651 experts fit in VRAM
against 2,083 and the 67.6K prompt reads 29,314 experts from the file against 23,763 (+23%, the prefill's -22%). Not
the CPU arithmetic: ggml-cpu's single-token `vec_dot` on one 9900X core (random rows) is 0.014 ns a weight for Q2_K
(n 2304, 24 GB/s) against 0.033-0.038 for IQ1_M / IQ2_XXS / IQ2_XS (6.6-7.6 GB/s), so its Q2_K down rows are the
cheapest of all.

Is a faster CPU kernel for the IQ formats worth it? Computing every CPU expert twice (a throwaway switch, 2026-12-12,
the GSQ-RCO configuration, `speed.py` three rounds each): 23.9 -> 22.3 tok/s, -6.7%. So the CPU experts' time on the
critical path is about 7% of the decode; a kernel bound by RAM bandwidth (about 48 GB/s now, 70-80 at most) would win
about 2%. Not written.

## The q6_K dense requant

On this pack it re-types the 84 Q8_0 matrices (`attn_q_a`, `attn_kv`; 0.39 -> 0.30 GB). Speed, arms alternated:

| | q6_K | the pack's own types |
| --- | --- | --- |
| Promessi Sposi | 20.99 / 22.97 / 23.20 | 23.61 / 23.26 / 23.30 |
| 17K context | 17.66 / 18.30 / 18.32 | 15.11 / 17.88 / 18.30 / 18.33 |
| prompt 8,192 | 379.1 / 392.3 / 371.2 | 413.7 / 384.7 / 378.6 |
| prompt 17,349 | 436.1 / 433.4 / 450.0 | 435.3 / 459.2 / 447.5 |
| prompt 25,500 | 482.2 / 483.5 / 470.5 | 460.3 / 458.3 / 477.3 |

The same within the spread, ppl +0.003: the configuration keeps it (0.09 GB of VRAM).

Taken out of every DeepSeek configuration on 2026-12-12: no speed gain was measured (the table above), it frees
0.09 GB (about 10 of 2,083 experts) and it costs KL 0.018 / 94.7% the same top-1 on Lucebox. It stays an opt-in
switch. On antirez's Q2 it re-typed 321 matrices (7.59 -> 5.86 GB), so its speed above was measured with it on.

## Where a token goes (2026-10-26)

`ALMOND_DEC_PROF=1` / `DS4_TIER_PROF=1` / `ALMOND_POOL_PROF=1`, ms per token (`local/sweep-prof-rco/`):

| | begin | attention + router | tier | finish | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Promessi Sposi | 1.0 | 24.8 | 14.7 | 1.4 | 23.6 |
| 17K context | 0.5 | 27.8 | 27.5 | 1.6 | 18.4 |

In the tier: the CPU pool 7.4 ms (35 experts a token) / 16.8 ms (74), reading at 47 GB/s - the RAM's limit with
power-tune on (`local/ram-bench.sh`: 61-62 GB/s streaming); waiting for card 1's rows and the sum 6.2 / 7.1 ms. Card
0's kernel trace (`rocprofv3`, 64 Promessi Sposi tokens): 3,378 kernels and 19.9 ms busy a token (`mul_mat_vec_q` 7.2
ms, the expert kernels 3.6 ms). Of its idle time, 8.6 ms a token is the gap between its own expert kernels and the
sum (waiting for the CPU's rows) and ~6 ms is spread over the 40 per-layer host round trips (router readback, the
tier's decision, the next graph). Neither is a kernel cost: fusing the dense half's small kernels cannot remove them.
Routing on the card would remove a round trip only where all six of a layer's experts are on the card - ~35% of
layers on short prompts, ~6% at 17K (from the measured hit rates) - so it was not built.

Card 0's idle time by gap length (2026-11-06, rocprofv3 on one 400-token answer to a 43-token prompt, 18.5 tok/s
traced against 21.4-23.6 without the profiler - the trace itself costs ~10 ms a token, ~3 us on each of the 3,360
kernels): idle 32.6 ms a token, of it 10.7 ms in 3,085 gaps of 2-10 us (mostly the profiler's own cost), 11.0 ms in
250 gaps of 10-200 us (the host round trips) and 10.9 ms in 21 gaps of 0.2 ms or more (5.8 ms before the sum of the
CPU's rows, 3.2 ms before a copy). Fewer launches would win at most the few ms of the small gaps the profiler does
not add; the rest is the CPU's experts and the round trips, as above. GLM, traced the same way (29.7 tok/s): 508
kernels a token on card 0 and 378 on card 1, about 60 of them under 5 us - its time is in the experts read from RAM
(`moe_fetch`, 9.4 ms a token), the dense products (12.8 ms) and the wait for the CPU (5.4 ms), not in launches.

**HIP graphs in the decode are already on** (2026-11-07). The decode's graphs (`begin`, each layer's attention + router
keyed by layer and compressed-row capacity, the shared `finish`) are built once and stamped with a uid
(`Ds41Dense::Impl::Allo`), so ggml's HIP backend captures each one and launches it again: `GGML_CUDA_GRAPH_STATS=1`
(a counter added to ggml, `tools/v41/ggml/graph-stats.patch`), Promessi Sposi 300 tokens, 24,576 graph computes:
23,927 launched as a captured graph, 252 captured, 397 run directly (a new graph's first call), 286 graphs. Graphs on
against `GGML_CUDA_DISABLE_GRAPHS=1`, the configuration's flags, forced, 3 rounds alternated: 20.68 / 18.09 / 19.71
against 20.47 / 18.64 / 18.95 tok/s, attention + router 25.1 / 25.2 / 31.9 against 26.2 / 30.5 / 34.2 ms a token,
argmax differences 2 / 2 / 2 against 5 / 5 / 5 (the same text either way). The launches are therefore not the cost:

- `ALMOND_ATTN_PROF=1` (adds a sync before and after each layer's attention graph): wait before 0.00 ms a token, the
  compute call 22.5 ms (24.1 with graphs off), left on the card after it 0.00 - the call returns when the card is
  done, and nothing queued before it is still running.
- rocprofv3, 40 Promessi Sposi tokens, graphs on: `hipGraphLaunch` 22 us on average; an attention graph is 73
  kernels (54 of them under 5 us), 407 us of kernel time, of it 176 us in the 8 `mul_mat_vec_q` (the weights read),
  25 us `mul_mat_vec_f`, 18 us flash attention, 15 us argsort; consecutive kernels inside a graph are ~3.5 us apart
  under the profiler (which adds ~3 us a kernel).

So of the ~0.56 ms a layer's attention takes, ~0.4 ms is kernel time and ~0.15 ms the card's own gap between
dependent kernels - ~6 ms a token over 40 layers, the most that fusing the attention's small kernels could win.

**The router in one kernel: opt-in, off** (`ALMOND_ROUTER_FUSE=1`, 2026-11-07). After the router's product a layer ran
11 small kernels (softplus, sqrt, the two bias adds, argsort, the id copy, get_rows, sum, the 1e-20 guard, div,
scale). ggml-cuda already fuses DeepSeek-V4's `sqrt(softplus)` routing (`topk_moe`) when the graph has its node order
and a power-of-two expert count; with the flag the engine builds that order (only where the selection-only bias is all
zero, no image rows and no `ALMOND_RB_*`), and `tools/v41/ggml/topk-moe-384.patch` adds the 384-expert case. Same
top-k; the weights are normalised as `w * (1 / max(sum, 1e-20))` instead of `w / (sum + 1e-20)`, the same up to the
last bit. Promessi Sposi 300 tokens, forced, the configuration's flags, 3 rounds alternated (`ALMOND_ATTN_PROF=1`):

| | the attention's compute call, ms a token | tok/s | argmax differences |
| --- | --- | --- | --- |
| the configuration | 22.40 / 22.59 / 22.45 | 20.67 / 18.90 / 18.34 | 2 / 2 / 2 |
| `ALMOND_ROUTER_FUSE=1` | 21.07 / 21.15 / 21.16 | 19.79 / 20.82 / 18.62 | 7 / 7 / 7 |

1.3 ms a token fewer in the attention (10 kernels a layer, ~3 us each), the size predicted above; the tok/s spread
of a run (18.3-20.8 on the same flags) is larger than that, so the end-to-end gain is not measurable with these runs.
The extra argmax differences fall on the same fragile steps as `GGML_CUDA_DISABLE_GRAPHS=1`'s 5 (steps 91, 102, 178,
277, gaps 0.1-1.1). Lucebox (one card, `ALMOND_DENSE_REQUANT=q6_K`): ppl 10.368 against 10.372 for the configuration
repeated (`rco-iq2xxs-fp8eng-q6k-base2`, bit-identical to the earlier run), KL 0.014 and 94.9% the same top-1
against it (`rco-iq2xxs-fp8eng-q6k-routerfuse`). Off: the rest of the attention's small kernels (the K / V gather
before the flash attention, ~10 a layer, and the shared expert's clamps) would each win about as much, ~1 ms a token,
inside the same spread; not built.

**The expert kernels on the cards are not bound by VRAM bandwidth** (2026-11-10). A rocprofv3 kernel trace of the
configuration (Promessi Sposi, 80 tokens forced, medians per kernel; one kernel of the run lasted 1.08 s, a wait
caught by the profiler, so per-token sums of that trace are not used) gives the bytes of the pack over each kernel's
time. ggml's Q5_K products on card 0 read at 670-920 GB/s (`output` 455 MB in 496 us, 917; `attn_output_b` 28.8 MB
in 35 us, ~820; `attn_q_b` ~735; `attn_output_a` ~720; the shared expert ~665-700). The engine's
`native_gu_multi_kernel` / `native_down_multi_kernel`, 1-6 experts a launch, read less:

| on card 0 | IQ1_M | IQ2_XXS | IQ2_XS |
| --- | ---: | ---: | ---: |
| gate + up | 305-481 GB/s | 417-489 | 434-512 |
| down | 213-359 GB/s | 273-328 | 323-359 |

(card 1, 1-2 experts a launch: 105-217 GB/s.) Whether that is the layout of the blocks (llama.cpp gfx906 forks
repack K-quant blocks at load for coalesced reads, 58% -> 89% of HBM on an MI50) or the arithmetic was settled
without hardware counters: on gfx1100 rocprofv3 returns 0 for every SQ, GL2C and MemUnit counter (only
`SQ_BUSY_CYCLES` reads), and the `FETCH_SIZE` pass aborted. `local/bench-v41/bench-expert-hotcold.sh` runs
`native_expert_grouped` on the pack's blobs, one decode token's call (6 experts, one entry each), with the weights
hot (the same 6 experts every call, 50-60 MB, inside the 96 MB Infinity Cache) or cold (48 experts rotated, ~430 MB,
from VRAM), 300 calls each, card 0, 3 rounds with the order of the arms alternated (the first round's first arm
paid the clock ramp and is left out):

| gate+up / down | gu hot | gu cold | down hot | down cold | cold / hot |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ2_XXS / IQ2_XXS | 81 us | 84-94 us | 54 us | 55-56 us | 1.00-1.15 |
| IQ2_XS / IQ2_XS | 85 us | 88-91 us | 55 us | 56-57 us | 1.01-1.07 |
| IQ1_M / IQ1_M | 62-63 us | 68 us | 40-41 us | 42-43 us | 1.02-1.10 |

(the other 13 format classes the same; gu includes the SwiGLU and q8_1 kernels.) Weights read from the cache are
1-15% faster, so the kernels are bound by their arithmetic and latency, not by the reads: a repacked layout would win
little here. The time follows the format more than the bytes (down: IQ1_M 15.5 MB in 40 us, IQ2_XXS 18 MB in 55 us).
At DeepSeek's shapes both kernels take the generic path, a 32-lane warp per row; down's rows are 72 items, so the
last of three rounds keeps 8 of 32 lanes busy (75% on average). The 16- and 8-lane sub-warp paths exist only for
Qwen's shapes (n_embd 2560, n_ff 640). The ceiling of any of this: the experts keep card 0 busy ~3.9 ms a token and
card 1 ~1.1 ms (same trace), so a faster kernel wins at most ~1-2 ms a token, 2-4% of the decode. Not built.

**The IQ2 expert kernels with packed sign expansion** (2026-11-15, default). On AMD `__vcmpne4` / `__vsub4` are
emulated byte by byte; the IQ2_XXS / IQ2_XS / IQ3_XXS blocks' signed grid words now come from project-maya's packed
sign expansion (a multiply spreads four sign bits into four bytes, a negative byte is `(g ^ 0xFF) + 1` with one word
add: no carry crosses a byte since every grid byte is nonzero), which GLM's kernels already had. The same signed
bytes, so the same results bit for bit: `bench-expert-hotcold.sh` with `HASH=1` hashes a full call's output per
format class, identical for the old and new kernels in all 6 runs (`ALMOND_HIP_SIGNS_LEGACY` at build time keeps the
old form). The bench, card 0, the two builds alternated three times, medians (`local/sweep-signs/`):

| gate+up / down | gu, old -> new (cold) | down, old -> new (cold) |
| --- | ---: | ---: |
| IQ2_XXS / IQ2_XXS | 83.9 -> 62.8 us (-25%) | 55.2 -> 44.2 us (-20%) |
| IQ2_XXS / IQ2_XS | 82.7 -> 60.4 us (-27%) | 56.8 -> 45.9 us (-19%) |
| IQ2_XS / IQ2_XS | 87.5 -> 67.3 us (-23%) | 56.8 -> 45.8 us (-19%) |
| IQ1_M / IQ1_M | 68.0 -> 67.9 us (the same: no sign bits) | 42.5 -> 42.3 us |

26 of the 40 layers have an IQ2 gate/up or down. With the expert kernels at ~3.9 ms a token on card 0 and ~1.1 on
card 1 (above), this is about 1 ms a token, 2-3% of the decode. The end-to-end A/B (the configuration's flags, 3
rounds alternated) did not resolve it: the box was short of RAM during it (24 GiB available, kswapd busy) and both
builds fell round by round (Promessi Sposi 20.1 -> 8.6 tok/s), far more than the difference sought. Run again with 105 GiB available (2026-11-15), tok/s per round, old / new:

| prompt | round 1 | round 2 | round 3 | median |
|---|---:|---:|---:|---:|
| huge17k, 128 tokens | 17.88 / 15.77 | 16.16 / 18.45 | 18.16 / 18.31 | 17.88 / 18.31 |
| Promessi Sposi, 300 tokens | 20.16 / 19.82 | 19.07 / 9.52 | 18.57 / 18.29 | 19.07 / 18.29 |

The spread between rounds of one build (up to 15%, one run at half speed) is larger than the 2-3% expected, so the
end-to-end gain is still not measured; the kernel numbers above stand, and the outputs are the same bit for bit.

### Card 0's decode kernels by time, and the wide hyper-connection product: opt-in, off (2026-11-15)

A rocprofv3 kernel trace of a forced Promessi Sposi run, 220 tokens minus 20 (so the prompt and warm-up drop out),
the configuration's flags: card 0 runs ~23 ms of kernels a token, card 1 ~1.6. The quantized products of the dense
half (q_b, output_a/b, the shared expert, the vocabulary head) read their weights at 640-870 GB/s, near the card's
~960; the rest is ~2,500 small kernels a token at ~4.7 us each (11.7 ms), and three kernels well under bandwidth:

| kernel | ms a token | why |
| --- | ---: | --- |
| the hyper-connection mixes, F32 24 x 20480, 80 a token | 1.10 | 24 rows = 24 blocks of 256 threads, ~143 GB/s |
| the router, BF16 384 x 5120, 40 a token | 0.57 | ~280 GB/s |
| argsort for the top-k, 40 a token | 0.59 | sorts all 384 scores |

`ALMOND_MMVF_WIDE=1` (`tools/v41/ggml/mmvf-wide.patch`) runs a single-token float product with rows of 8192 or more
and at most 4 blocks per compute unit with 1024 threads a row instead of 256: the mixes drop from 13.7 to 5.6 us a
call, 1.10 -> 0.44 ms a token. The router does not gain (1024 threads: 0.82 ms against 0.69), so it is left out; the
argsort is what `ALMOND_ROUTER_FUSE=1` (above) already removes. The sum's order changes, so the last bits do: forced
Promessi Sposi, 300 tokens, 2 rounds alternated, 5 / 2 argmax differences off and 4 / 4 on, tok/s 19.48 / 18.57 off
and 19.36 / 18.77 on - 0.66 ms a token is ~1.3% of the decode, inside the spread. The Lucebox PPL does not see it
(its prompt runs take the batched product). The default stays off.

**One token's hyper-connection head in one kernel: opt-in, off** (`ALMOND_HC_HEAD=1`, `tools/v41/ggml/dsv41-hc-head.patch`,
2026-11-15). Each of the 80 `hc_mixes` a token ran the flat rms_norm (one block over 20,480 values, 8.5 us), the 24-row
product (13.7 us), the pre / post mixes (2.0 us) and the comb's Sinkhorn (8.5 us): ~2.6 ms a token. `ggml_dsv41_hc_head`
(GGML_OP_DSV41_HC_MIXES with op_params[1] = 1, CUDA only, one token) does all four: 80 blocks each sum their slice of
the row (the 24 dot products and the sum of squares, the norm applied after as one factor), the last block to finish
adds the partials and computes the 24 outputs, the Sinkhorn on 16 lanes. The kernel trace: 12.5 us a call, 1.00 ms a
token. Two things that cost time on the way: the last block's sum of the 80 partials as one serial chain of loads
(22.7 us a call) and 4 x 80 blocks of 6 rows each (1.30 ms a token). The sums run in another order, so the last bits
change. Promessi Sposi 300 tokens, forced, 3 rounds alternated, `ALMOND_ATTN_PROF=1` (round 2 was disturbed for both,
the dense call at 53.5 / 69.3 ms):

| | dense compute call, ms a token | tok/s | argmax differences |
| --- | --- | --- | --- |
| the configuration | 25.38 / 53.51 / 25.00 | 17.74 / 15.54 / 17.35 | 2 / 2 / 2 |
| `ALMOND_HC_HEAD=1` | 23.35 / 69.29 / 23.46 | 18.55 / 13.95 / 17.59 | 5 / 5 / 5 |

~1.8 ms a token less in the dense half (-7%) on the clean rounds, +1.4-4.6% tok/s. The three extra differences are
fragile steps (gaps 0.12-0.48 at steps 83, 102, 133) and the text reads the same.

A longer check, four more prompts forced on a first run of the configuration, a second run of it as the noise (the
model ended `circles` at 58 tokens and `huge17k` at once, so 926 tokens in all):

| prompt, tokens | argmax differences, configuration again / `ALMOND_HC_HEAD=1` | dense call, ms a token | tok/s |
| --- | --- | --- | --- |
| code-en, 125 | 1 / 1 (the same step, gaps 0.017 / 0.074) | 25.36 / 24.46 | 16.87 / 16.76 |
| code_review, 243 | 1 / 2 (the same step 206, gaps 0.088 / 0.39; step 94, 0.001) | 25.93 / 24.13 | 16.56 / 16.25 |
| circles, 58 | 0 / 0 | - | - |
| long-it, 500 | 0 / 1 (step 10, gap 0.19) | 25.62 / 22.84 | 20.73 / 22.78 |

2 differences against 4 on 926 tokens, all at gaps under 0.4 logits; the dense half 0.9-2.8 ms a token faster.

### The decode's dense half against the context: almost flat, no indexer kernel needed (2026-11-15)

Xolotl (on the V4 build) found its lightning indexer's cost growing with the context (attention + router 15.9 ms a
token at 600 tokens, 48 at 131K, 17-19 after a fused indexer kernel). Here, the configuration's flags with
`ALMOND_HC_HEAD=1 ALMOND_ROUTER_FUSE=1 ALMOND_ATTN_PROF=1`, 128 tokens after each prompt (17K and 64K forced on a
continuation, the model ended them at once), one run each:

| context | dense compute call, ms a token | tok/s |
| --- | ---: | ---: |
| 19 tokens (Promessi Sposi) | 22.52 | 15.62 |
| 17,349 | 23.85 | 15.91 |
| 25,500 | 22.82 | 19.84 |
| 63,613 | 24.45 | 16.10 |

+2 ms a token at 64K, so a fused indexer could win at most that there; not built.

### One card against two, with card 1 on its x2 link (2026-11-15)

Does card 1's PCIe 4.0 x2 link cost more than it gives? The configuration's flags with `ALMOND_HC_HEAD=1
ALMOND_ROUTER_FUSE=1`, two cards (card 1 holding ~2,750 experts) against `HIP_VISIBLE_DEVICES=0` without the peer
flags (`local/ds41-local-1gpu.json`), forced, 2 rounds alternated, tok/s and the decode's CPU / file time:

| prompt | two cards | one card |
| --- | --- | --- |
| Promessi Sposi, 300 | 18.13 / 17.47 (cpu 1.95-1.99 s, file 2.98-3.09 s) | 16.77 / 11.46 (cpu 2.56-2.64 s, file 3.88-4.00 s) |
| long-it, 500 | 23.21 / 22.84 (cpu 3.20-3.25 s, file 1.83-2.11 s) | 21.36 / 14.72 (cpu 4.55-4.58 s, file 3.16-3.44 s) |

Two cards are faster on every run (+8% on the first round; the second round's one-card runs were slower still):
without card 1 its experts fall to the CPU and the NVMe. The x2 link carries a few KB of rows a layer, not the
experts. The default stays two cards.

### A rotated-INT4 copy of the experts for prompts: not built (2026-11-06)

RDNA3's `v_wmma_i32_16x16x16_iu4` runs at twice the rate of the INT8 instruction ggml's MMQ uses; a block-Hadamard
rotation plus symmetric GPTQ INT4 (an fp16 scale per 32 weights, ~4.5 bits a weight) makes that path usable, and on
dense models on one card it has been reported at about 2x the prefill of MMQ with a KL of 0.018 (activations in two
INT4 passes) or 0.057 (activations in one) against BF16. Our prompts are not bound by that arithmetic:

- GLM, every prompt chunk of 4,000 tokens or more in `local/serve-glm-engine.log` (5.9M tokens): card 0's copy lane
  busy 88% of its wall time (31.5 TB over PCIe, 27.3 of it from RAM), card 1's 98% (17.7 TB) - card 1 is the slower
  half (571 tok/s against 1,135) and its expert kernels already run under the copies.
- DeepSeek, a 181,644-token prompt from scratch: 417 s, of it 255 s dense (attention and the dense products) and
  159 s experts; the experts come from the RAM arena over PCIe, so only part of those 159 s is arithmetic.

The most a faster expert kernel could win is the share not hidden under the copies: about 2% of a GLM prompt and well
under the 38% expert phase of a DeepSeek one. A second copy in INT4 would make the copies larger, not smaller: ~4.5
bits a weight against IQ2_XXS's ~2.06 (DeepSeek, 138.2 GB pack: x2.2) and GLM's 3.5-bit pack (141.7 GB: x1.3) -
more than another 100 GB of RAM or disk, and more PCIe traffic a chunk. Its quality was therefore not measured.

Card 1's link: a hand-off moves a few KB each way, so it is latency-bound, not bandwidth-bound; a wider link would
not change it.

## Levers measured and not taken (2026-10-26)

`local/bench-v41/ab-rco-levers.sh`, 3 rounds alternated, tok/s (VRAM hits):

| | 17K, 128 tokens | Promessi Sposi, 300 tokens |
| --- | --- | --- |
| the configuration | 17.67 / 16.69 / 18.50 (62.7%) | 23.69 / 23.31 / 23.68 (84.0%) |
| the configuration again (a third arm; see below) | 18.44 / 18.33 / 18.28 | 23.55 / 23.65 / 23.74 |
| `--rank local/rank-rco-calib.bin` (the pack's byte-correct order over the calibration corpus) | 18.92 / 18.45 / 18.39 (62.6-64.9%) | 23.88 / 22.97 / 23.79 (84.2%) |

The rank is inside the spread, with the configuration's argmax counts. The third arm was meant to put the pack's
IQ2_XXS / IQ2_XS / IQ1_M down rows on the AMD expert layouts, but those layouts are not compiled for gfx1100
(`ALMOND_EXP_LAYOUTS` is 0 there), so it ran the default kernels: it is a repeat of the configuration, and the switch
was removed. A release of
ggml's device memory pool after the prompt gave back 0.22 GiB and was removed. A one-shot run keeps the prompt's 8192
state columns (~2.5 GiB) after the prompt where the server gives them back (`elastic_cols`); `ALMOND_ELASTIC_COLS=1`
lets a one-shot run do as the server does (2,176 experts on card 0 after the 17K prompt instead of 1,594).

**Misses split between the CPU and card 0** (`--pcie F`: a share F of the misses outside the cards is copied from the
arena over PCIe x16 and computed on card 0 while the CPU computes the rest; `local/bench-v41/ab-rco-pcie.sh`, the
configuration's flags with `ALMOND_ELASTIC_COLS=1`, 2 rounds alternated, 2026-10-27, tok/s):

| `--pcie` | 17K context, 128 tokens | Promessi Sposi, 300 tokens | CPU-computed experts (17K / Sposi) |
| --- | --- | --- | --- |
| 0 (the configuration) | 15.29 (first run) / 18.71 | 22.96 / 23.29 | 8,950 / 10,590 |
| 0.15 | 19.09 / 19.03 | 23.01 / 23.12 | 7,650 / 9,080 |
| 0.3 | 18.89 / 18.12 | 22.87 / 22.92 | 6,360 / 7,480 |

The CPU computes 15-30% fewer experts and its time goes down by as much (1.73 -> 1.39 s on the 17K run), but the
decode does not move beyond the spread: each expert card 0 takes costs it a copy of ~8 MB over PCIe in the same
window. `--pcie 0` stays.

## Lookup drafts: measured, opt-in, off (2026-10-27)

`ALMOND_LOOKUP=K` (one-shot, greedy): after each token the last `ALMOND_LOOKUP_NGRAM` (default 3) tokens are looked up
in the prompt and the text so far; where they occurred before, the up to K tokens that followed are verified with the
token in one pass (`pass_v`) and the leading ones the model's argmax agrees with are emitted - the same tokens as
plain decoding (the outputs below are identical to a plain run's, and where a run differs from the plain one, a second
plain run differs at the same token: a near-tie). The width adapts by default (`ALMOND_LOOKUP_ADAPT`): a fully
accepted draft doubles the next, a rejection shrinks it. After a rejection a feed at an odd position re-feeds the last
accepted token, as for any verify pass.

One-shot, the configuration's flags with `ALMOND_ELASTIC_COLS=1`, power-tune on, 400 tokens, tok/s
(`local/sweep-lookup`):

| | `dev-code` (a review with a patch) | `dev-edit` (a 1.7K-token header rewritten with one rename) |
| --- | ---: | ---: |
| plain | 21.77 / 22.75 | 21.17 |
| K 8 | 16.41 (2.53 of 5.8 accepted a pass) | 23.65 (7.82 of 8) |
| K 12 | | 26.43 (11.84 of 11.84) |
| K 12, n-gram 8 | 19.55 (3.50 of 7.7) | 25.87 |
| K 12, n-gram 6, adaptive | 19.34 (1.22 of 2.6) | 24.09 |
| K 8, misses on the CPU (`ALMOND_TIER_BATCH_PCIE=0`) | 14.72 | 19.16 |

A verified token costs about what a plain step costs here (a 13-token pass 480 ms, 37 ms a token, against 46 ms a
plain step): each token routes its own experts and the CPU computes them at the RAM's limit, so a verify pass shares
little. Even text copied whole gains only 14-25%, and a review that writes new text loses 10-25%; the server keeps
plain decoding.

## The VRAM cache seeded by the conversation: measured, opt-in, off (2026-10-27)

The VRAM cache re-opens after every turn that runs as a batch (its slots give the prompt's buffers their VRAM), and
re-opens in the rank's order. `ALMOND_VRAM_CONV=<per mille>` gives that share of its byte budget first to the experts
this conversation routed most (prompt and decode counts, times `ALMOND_VRAM_CONV_DECAY`, default 0.9, at every
release), then the rank. Routing is unchanged; only which experts sit in VRAM changes.

Through the server (`local/bench-v41/ab-vram-conv.py`, `local/sweep-vram-conv`): the configuration without the
conversation disk, the `dev-code` review (16,709 tokens) and three ~400-token follow-ups, 128 tokens each, greedy,
3 runs interleaved, tok/s:

| turn | off | `ALMOND_VRAM_CONV=500` (~1,000 experts, 7.6-8.5 GiB, from the conversation) |
| --- | ---: | ---: |
| after the prompt | 15.2 / 18.5 / 18.9 | 17.9 / 18.1 / 18.2 |
| +365 tokens | 16.9 / 17.2 / 17.3 | 15.0 / 16.8 / 17.1 |
| +400 tokens | 17.4 / 19.3 / 18.8 | 16.2 / 16.6 / 19.1 |
| +361 tokens | 18.6 / 18.9 / 18.7 | 19.9 / 19.4 / 19.3 |
| mean of all 12 | 17.98 | 17.80 |

The hit rate rises a little on the last turn (0.70-0.79 off, 0.76-0.79 on), the speed does not: card 0's VRAM holds
2,128 experts, card 1 2,754 more and the RAM arena 10,001, so an expert the seed moves into VRAM was mostly in a fast
tier already. The default stays off.

## DSpark on the GSQ-RCO pack: slower, off (2026-10-28)

`ALMOND_SERVE_DSPARK` (the checkpoint's mtp.0-2 drafter, `V41-MTP-Vision-1017.Q2_K.gguf` from
kaushikvira/DeepSeek-V4.1-Flash-1017-GSQ-agentic-almond, 5.66 GB, kept in `models/dspark-1017`) now loads on this pack:
the drafter read its embedding rows as F16 only, and the pack's `token_embd` is quantized; it now decodes the rows
with their type's `to_float`, as the trunk does. Drafts never change the output (each is verified), only the speed.

Through the server (`local/bench-v41/ab-dspark.py`, `local/sweep-dspark/summary-rco.txt`): the configuration without
the conversation disk, the `dev-code` review (16,709 tokens), three ~500-token follow-ups and an Italian prose request,
256 tokens each, greedy, one run each, tok/s:

| turn | off | conf 0.6, depth 4 | conf 0.6, depth 2 |
| --- | ---: | ---: | ---: |
| after the prompt | 17.6 | 12.5 | 14.8 |
| +493 tokens | 18.6 | 10.8 | 12.5 |
| +528 tokens | 17.8 | 15.2 | 16.4 |
| +489 tokens | 18.3 | 11.9 | 12.8 |
| prose, +309 tokens | 18.0 | 13.6 | 15.7 |

The drafter takes 5.14 GB of card 0 (its VRAM cache holds 1,525 experts instead of ~2,128), but the first turn's hit
rate is the same (0.753 against 0.752) and the speed still drops: the verify pass reads the experts of every drafted
token, which at exact routing are mostly different experts, from the peer card, RAM and NVMe. Engines that report a
gain from DSpark on this model pair it with a route bias toward cached experts (the drafted tokens then share
experts), which changes the output. The default stays off.

Short chats, for comparison (`local/bench-v41/short-chat.py`, `local/sweep-short/summary.txt`, the default
configuration, 256 tokens greedy, 3 runs): a 48-token question 17.6-19.8 tok/s, follow-ups at 322 and 601 tokens
16.1-19.2, a fresh 1,464-token prompt 15.0-19.0. The decode speed barely depends on the context length here; it is set
by the expert reads (hit rate 0.76-0.81).

## Idle time between the card and the CPU: measured (2026-10-28)

A decode token alternates: card 0 runs a layer's attention while the CPU and the RAM wait, then card 0 waits for the
CPU's experts. Two ways to use that time were measured before building anything.

**Experts in L3.** `local/bench-v41/bench-cpu-expert-l3.sh` runs the engine's native CPU kernels the way the pool does
(fixed row slices per thread, a barrier between gate/up and down), two experts a layer, on the pack's bytes; cold =
new experts every layer (from DRAM), hot = the same two (from L3), `local/sweep-cpu-l3/summary.txt`:

| gate/up / down | 12 threads, cold | 12 threads, hot | hot / cold | 6 threads, hot / cold |
| --- | ---: | ---: | ---: | ---: |
| IQ1_M / IQ1_M (7.74 MB) | 189 us (41.0 GB/s) | 134 us (57.9 GB/s) | 1.41x | 0.98x |
| IQ2_XXS / IQ1_M (8.66 MB) | 210 us (41.3 GB/s) | 134 us (64.6 GB/s) | 1.56x | 1.05x |
| IQ2_XS / IQ1_M (9.40 MB) | 216 us (43.5 GB/s) | 148 us (63.5 GB/s) | 1.46x | 1.09x |

With 12 threads the kernels' own ceiling is ~58-65 GB/s, so an expert already in L3 computes 1.4-1.6x faster; with
6 the arithmetic is the limit. (The IQ2_XXS / IQ2_XXS case hung in the bench's barrier and was not measured; the barrier is fixed, see "An L3 prefetch of the CPU's experts, measured again".)

**How well the next layer's experts are predicted.** `ALMOND_FILE_PRED=1` now also scores the experts the CPU
computes (in the arena, not in card 0's VRAM) against `Ds41Dense::predict` from the state entering the layer (k=0,
what `finish_predict` gives for free) and one layer earlier (k=1); one-shot, forced, `local/sweep-cpu-pred`:

| | CPU-computed routes | top 4 | top 6 | top 8 | top 12 | top 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Promessi Sposi, k=0 | 13,179 | 45.9% | 63.6% | 71.6% | 78.6% | 82.1% |
| Promessi Sposi, k=1 | 12,363 | 42.2% | 56.3% | 63.7% | 71.3% | 75.3% |
| 17K context, k=0 | 11,007 | 42.2% | 52.5% | 59.2% | 68.4% | 74.1% |
| 17K context, k=1 | 10,511 | 34.9% | 42.8% | 47.9% | 56.2% | 62.0% |

Together: an L3 prefetch of the predicted CPU experts during the attention would serve ~60-70% of them from L3, a
third faster each - about 2-3.5 ms of the CPU's 7-17 ms a token, +3-6% decode. Not built: it is at the size of the
run-to-run spread.

**Spinning host synchronizations** (`ALMOND_HIP_SPIN=1`, opt-in: `hipDeviceScheduleSpin` on both cards;
`local/bench-v41/ab-hip-spin.sh`, power-tune on, 3 rounds alternated, `local/sweep-hip-spin`, tok/s):

| | 17K context, 128 tokens | Promessi Sposi, 300 tokens |
| --- | --- | --- |
| the configuration | 19.11 / 18.69 / 19.21 | 23.65 / 23.24 / 19.10 |
| `ALMOND_HIP_SPIN=1` | 18.96 / 19.15 / 19.43 | 19.30 / 23.51 / 23.72 |

The same (one run in each arm drops to ~19 on Promessi Sposi, either arm): the ~6 ms of per-layer round trips are not
the thread's wake-up. Off.

**The context the engine is started with** (2026-11-07): does the decode pay for the 262,144 positions it allocates
when a conversation uses a few hundred? Through the server, `local/glm-ref/speed.py` (three short prompts, 600 tokens,
temperature 0), the configuration against the same with `--ctx 32768`, two rounds alternated, mean tok/s: 262,144
20.9 / 20.8, 32,768 18.7 / 20.9. The same: the attention works on the positions in use, not on the allocation.

## An L3 prefetch of the CPU's experts, measured again: not built (2026-12-17)

The estimate above (+3-6%) took the "hot" arm of `bench-cpu-expert-l3`, where every thread computes the same rows
every layer. The pool does not: its tasks are claimed by whichever thread is free, and the 9900X has two CCDs of six
cores, each with its own 32 MB L3. `local/bench-v41/bench-cpu-expert-l3pf.cpp` measures the prefetch the engine
would issue under the attention: each layer, a prefetch phase (not timed) in which thread t reads the rows that
thread map(t) will compute of the layer's new (cold) experts, then the compute phase, timed. The 1214 IQ2_XXS pack's
bytes (shard 4), 12 threads, 2 experts a layer, 1,500 layers (`local/sweep-cpu-l3pf/summary.txt`; a download was
running, so the RAM gave 26-27 GB/s against the 41 of October: the ratios hold, the absolute numbers do not):

| gate/up / down | no prefetch | the thread itself | a thread of the same CCD | a thread of the other CCD |
| --- | ---: | ---: | ---: | ---: |
| IQ2_XXS / IQ1_M | 318 us an expert | 280 (x1.14) | 262 (x1.22) | 339 (x0.94) |
| IQ1_M / IQ1_M | 298 | 272 (x1.10) | 270 (x1.10) | 296 (x1.01) |

A prefetch from the other CCD gains nothing. With today's claiming about half of the rows would land there, and the
prediction finds 60-70% of the CPU's experts, so the CPU tier would gain ~3-5% of its 7-17 ms a token: ~1% of the
decode. Tying rows to a CCD (a change to the pool's claiming; same results) would give ~10-14% of the CPU's time,
~2-4% of the decode - under the run-to-run spread (up to 15%). Not built.

The October bench reset neither its barrier counter nor its generation between arms, so threads could run through
the barrier: that was its hang on IQ2_XXS / IQ2_XXS. Both benches now reset them per run.

## The Engram tables, in either form

The Engram rows come as the pack's own iq4_nl GGUF (`DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`, 110.6 GB, one tensor a
layer, 144 bytes a row read in one pread) or as the checkpoint's FP8 rows (two safetensors a layer, F8_E4M3 weights
and F8_E8M0 scales, 256 + 8 bytes a row in two preads; 203 GB in `models/engram-1017`). `--engram` takes either.
iq4_nl is not linear: `ds41_dequant_iq4_nl_row` is ggml's `block_iq4_nl` arithmetic, gated by
`src/ds41/test_ds41_engram.cpp` (1,028,096 of 1,028,096 values bit-identical to ggml's `to_float`).

Rows per second of the batched reader (`build-hip-fused/bench_ds41_engram`, 4096-token sequence, 16 threads, internal
NVMe; cold = `drop_cache` between reps):

| pass | FP8 warm | iq4_nl warm | FP8 cold | iq4_nl cold |
|---|---:|---:|---:|---:|
| 1 token | 592,878 | 2,466,598 | 577,617 | 2,671,119 |
| 512 tokens | 3,014,128 | 7,001,799 | 1,962,231 | 7,464,885 |
| 4096 tokens | 5,630,238 | 5,951,369 | 5,062,294 | 7,150,841 |

Quality: the Lucebox table above. The configuration names the FP8 rows; where they are missing the engine uses the
iq4_nl table beside the pack and prints that it does. Two guards against a table cut short by a crash (a
`truncate()`-reserved file keeps its size and reads as zeros): the extractor writes `.part`, renames after `fsync` and
samples 256 rows, and the engine samples 512 rows at open (`ALMOND_ENGRAM_NO_ZERO_CHECK=1` skips it).

## CPU expert rows: IQ1_M in AVX-512

`src/kernels/cpu/iq_avx512.cpp` computes IQ1_M rows (and IQ2_XXS / IQ2_XS / IQ3_XXS / IQ3_S / IQ2_S) for several
tokens at once: it decodes a block once and applies it to every token. Real rows of the pack, one core, ns per
row-token against ggml-cpu's dispatched dot (`local/bench-v41/fmt-cost/fmt_cost.cpp`):

| rows | ggml-cpu | kernel, 4 tokens | kernel, 8 tokens |
|---|---:|---:|---:|
| IQ1_M gate/up @5120 | 168.00 | 150.23 (1.12x) | 138.86 |
| IQ1_M down @2304 | 78.53 | 67.51 (1.16x) | 61.54 |
| IQ2_XXS gate/up @5120 | 83.25 | 38.28 (2.17x) | 38.32 |
| IQ2_XS gate/up @5120 | 198.60 | 89.97 (2.21x) | 93.06 |

IQ1_M rows are bit-exact against ggml's generic dot (680 / 680 at eight tokens). Below four tokens ggml-cpu is faster
(`native_gu_mt_min` = 4 for IQ1_M), and decode hands the CPU pool one token at a time, so the kernel serves only
multi-token groups; in decode it is not on the path (`ALMOND_NO_IQ512=1` decodes the same).

## Conversations

Every conversation a request does not continue is kept in a 4 GiB pool of pinned RAM
(`--conversation-cache-mib 4096`) and on disk (`--conversation-disk local/conv-cache-rco --conversation-disk-gib 32`,
saved in the background after each answer); a request resumes the longest saved prefix it shares. Resuming is exact:
a resume a few tokens before a saved end (a client that re-renders the tail of the last turn) re-feeds from the even
position `ps = lcp & ~1` after `restore()`, only when `P - ps <= 16` (the window ring's reach), for the live and for a
parked conversation, and the Engram history of the first new positions is rewritten.
`tools/v41/check_conv_reuse.py --scenario single` (a re-render 12 tokens back, resumed at 298 of 310) is
bit-exact against a fresh prefill on the CPU backend. A client that cuts the middle of a conversation is read again
from the cut: there is no state to resume from there. `ALMOND_SERVE_LIVE_PARTIAL=0` turns the live-conversation
partial resume off.

## Fixed: the prompt MMQ read past its id buffer (2026-10-27)

The MMQ product reads up to J_best - 1 (<= 127) ids past a run's last row; the down product took them from a buffer
allocated to exactly n x top_k entries, so the last run of a batch read past it - a GPU page fault ("chunk sync: an
illegal memory access") on a 3,918-token batch over a 123K conversation. Reproduced at 8,000 + 3,918 and 123,416 +
3,918 tokens (`local/bench-v41/repro-mmq-crash.py`); with 128 ints of slack on those buffers both run through three
turns, at the same prompt speed.

## The expert rank

`local/update-rank.sh` adds the chat's own routing counts (`local/routes-rco`, written by `--dump-routes`) to the
calibration corpus's (`local/calib/stats-merged`), ranks the experts per byte with the pack's formats
(`local/rco-iq2xxs-map.json`), measures the candidate against the rank in use on a code review and a documentation
prompt (`local/make-dev-prompts.py`: `dev-code`, 16.7K tokens of C++, and `dev-docs`, 10.8K tokens of docs) and
applies it only if it is at least 1% faster with neither prompt more than 2% slower.

Run on 2026-10-27 (the chat's 41.4M routed selections against the corpus's 2.0M, 3 runs a side, power-tune on;
`local/sweep-rank`): rank in use 19.15 / 19.77 / 19.56 on `dev-code` and 16.79 / 17.99 / 16.42 on `dev-docs`, the
candidate 19.68 / 17.20 / 17.36 and 19.14 / 18.00 / 18.92 - code -7%, docs +9%: kept.

## Reproduce

```
./build.sh
./almond serve                                         # the server, local/ds41-local.json
bash local/bench-v41/ab-rco-requant.sh           # decode and prompt speed (server stopped)
bash local/eval-lucebox/run-eval.sh TAG          # quality; MODEL / RANK / ENGRAM as in the table above
```

## Gate

`test_ds41_geometry <shard 1>` with the overlay, `test_ds41_engram`, `test_ds41_dense <shard 1> --engram <tables>` on
the CPU, `bench_ds41_engram ... --check 200`, the server tests (`.venv/bin/python -m unittest discover -s serve -p
"test_*.py" -t .`) and `check_conv_reuse.py` for anything that touches conversation reuse.

## Skipping light misses in decode (`--skip-miss`, 2026-11-02)

exllamav3-rocm-moe skips the CPU-resident experts a token ranks lowest ("tail skip": +24% code decode on Qwen3.8-Flash-
Next there). This engine's equivalent is `--skip-miss F`: a routed expert that is not in VRAM and weighs under F of the
token's six weights is not computed (its share dropped). `local/bench-v41/ab-skip-miss.sh`, two cards, the chat flags,
forced on one reference stream with the decode NLL (`ALMOND_DEC_NLL`), Promessi Sposi 300 tokens, two rounds (the first
base run cold):

| | s, rounds 1 / 2 | tok/s (round 2) | decode PPL of the forced text | argmax differs |
| --- | ---: | ---: | ---: | ---: |
| exact | 16.58 (cold) / 14.13 | 21.2 | 1.0905 / 1.0932 | 5 / 6 |
| `--skip-miss 0.05` | 14.59 / 14.19 | 21.1 | 1.0995 | 7 |
| `--skip-miss 0.10` | 14.45 / 13.81 | 21.7 | 1.1094 | 6 |
| `--skip-miss 0.15` | 13.11 / 13.29 | 22.6 | 1.0996 | 11 |

+7% at 0.15 for +0.6-0.8% decode PPL and twice the changed argmaxes: with 84% of the picks in VRAM the CPU is a small
part of a token here. Off, as before.

`--skip-miss-from N` (2026-11-02) applies the skip only from layer N on, as GLM's option does. On DeepSeek the late
layers take it worse, not better (`ARMS=... ab-skip-miss.sh`, `local/sweep-skip-from`, two rounds, same session):

| | s, rounds 1 / 2 | decode PPL | argmax differs |
| --- | ---: | ---: | ---: |
| exact | 15.96 / 15.86 | 1.0932 | 6 |
| 0.15, every layer | 11.82 / 11.82 | 1.0996 | 11 |
| 0.15 from layer 20 | 13.29 / 14.07 | 1.1170 | 11 |
| 0.25 from layer 20 | 13.48 / 13.09 | 1.1832 | 12 |
| 0.25 from layer 30 | 15.35 / 14.32 | 1.1230-1.1277 | 11-12 |

0.15 on every layer read 25.4 against 18.9 tok/s in this session and 22.6 against 21.2 in the one above: the forced
one-shot runs vary too much between sessions to settle it; a server A/B was not run. Both stay off.

### Late shared expert (measured, not kept)

The shared expert's four matmuls were moved out of the cached attention graph into their own graph, launched async
after the router's readback, so card 0 would run it while the CPU experts are computed (`ALMOND_SHEXP_LATE=1`).
Forced-ids A/B (`local/bench-v41/ab-dense-levers.sh`, chat configuration, power-tune on, 3 rounds, 2026-11-26):

| prompt | base tok/s | late tok/s |
|---|---|---|
| 17K context, 128 tokens | 18.72 / 15.64 / 16.37 | 19.29 / 17.74 / 14.52 |
| Promessi Sposi, 300 tokens | 17.45 / 14.94 / 15.18 | 15.88 / 15.35 / 14.52 |

Same text (diff counts 1 and 4-6 in both arms). Means 16.9 against 17.2 and 15.9 against 15.3: no gain beyond the
run-to-run spread, which follows the NVMe reads (file time 0.8 -> 1.8 s across rounds). The code was removed.

## FP4 KV caches (`--kv-fp4`) against `--kv-q8` (2026-12-07, not kept then; kept with the integer indexer on 2026-12-11, below)

`--kv-fp4` stores the compressed KV as NVFP4 and the indexer keys as MXFP4, the grids the model already rounds them
to. It needs `tools/v41/ggml/kv-fp4.patch`, which the vendored ggml had lost (the engine aborted with "set-rows.cu:
unsupported type nvfp4"); the patch still applies cleanly, it was applied for this test and taken out again.

Quality, Lucebox held-out set (`local/eval-lucebox/run-eval.sh`, 8 x 1024 tokens, exact routing, one card,
`ALMOND_DENSE_REQUANT=q6_K ALMOND_ROUTER_FUSE=1 ALMOND_HC_HEAD=1`):

| | ppl | top-1 | against the q8 run: KL / same top-1 |
| --- | ---: | ---: | ---: |
| `--kv-q8` | 10.364 | 0.5055 | |
| `--kv-fp4` | 10.336 | 0.5057 | 0.0127 / 95.1% |

Two unchanged runs of the configuration gave 0.0142 / 94.9%, so the difference is within the engine's run-to-run spread.

Speed, the server on `local/ds41-local.json` (two cards) with and without `--kv-fp4`, alternated base / fp4 / base /
fp4, one server start each, 200 tokens at temperature 0 after a 18,960-token prompt and then a 76,017-token one
(18,944 from the cache):

| | VRAM free -> experts on card 0 | prefill 19K | decode 19K | prefill 57K | decode 57K |
| --- | ---: | ---: | ---: | ---: | ---: |
| `--kv-q8`, round 1 / 2 | 17.03 GiB -> 2061 | 235.5 / 243.4 | 11.7 / 12.4 | 291.5 / 276.8 | 10.6 / 10.0 |
| `--kv-fp4`, round 1 / 2 | 17.22 GiB -> 2086 | 225.7 / 197.7 | 12.7 / 12.4 | 289.3 / 257.7 | 8.5 / 0.65 |

The compressed KV is already small at 8 bits: FP4 frees 0.19 GiB, 25 more experts (~1%). Prefill was slower in all
four pairs (the MXFP4 indexer keys run on the fp32 vec kernel), and the second fp4 decode at 76K stalled (200 tokens
in 304 s, expert hits and memory normal; not repeated). Not kept: no measurable gain, a prefill cost and an unexplained
stall. `test_ds41_kvfp4 --cuda` did not run either (it printed its usage line: no CUDA backend found).

## Card 1's rows summed on card 1 (2026-12-11, measured, not built)

The idea (from Maya's GLM expert helper): card 1 sums its weighted expert rows and sends one vector per layer instead
of its rows. Measured first with `ALMOND_PEER_PROF=1`, a one-shot run with the configuration's flags
(`local/ds41-local.json`), an 18,447-token prompt, 40 decode tokens (the model stopped there), 12.05 tok/s:

| | |
| --- | ---: |
| hand-offs (layers that used card 1) | 849, ~21 a token |
| card 1 rows per hand-off | 1,185 / 849 = 1.4 |
| card 0 ready after the issue | 0.527 ms on average |
| issue -> card 1 done, when late | 0.453 ms |
| card 1 late | 521 of 849 (61.4%) |
| card 0 waiting on card 1 | 109.0 ms in all, 0.128 ms a hand-off (max 3.84), ~2.7 ms a token |

Summing on card 1 would save 0.4 rows of 16 KB a hand-off on the 3.3 GB/s link, a few microseconds, and change the
sum's order (no longer bit-exact). The ~2.7 ms a token are card 1's compute latency, not bytes; not built. Through
the server the same day: 20.3 tok/s at 18,453 tokens, 22.7 on a 160-token prompt (200 tokens, temperature 0).

## Wider prompt batches: the cap made a whole number of sub-batches (2026-12-11)

A prompt runs in layer-major batches of `--prompt-batch` tokens (8192); every batch walks the 40 layers, so each
layer's experts are copied to the card again per batch and the file-tier ones (~3,200) read from the NVMe again: an
18,447-token prompt made 9,960 file reads (one-shot, the configuration's flags, 429-435 tok/s: dense 18.6-19.3 s,
experts 20.9-22.7 s of which 8.9-9.9 s file wait). `ALMOND_PRESTAGE_GIB=3.5` (a whole layer's arena experts staged
during the dense half) gave nothing (434.0 / 369.5 against 435.0 / 429.1); `--prompt-batch` 16384 or 20000 does not
fit one-shot (the expert cache keeps its VRAM there; a 2.3 GB graph buffer failed).

Through the server the cache is lent for the batch and the width is capped by the free VRAM. With `--prompt-batch
20000` the cap gave 13,581 and the second batch failed (`graph allocation failed`, the request answered 400):
enc-skip split the first batch into 13,312 + a 269-column phase B, whose graph buffer (2.35 GiB) did not fit.
`ALMOND_VRAM_TRACE=1` at 12288 and 10240 (multiples of the 512-token sub-batch, phase B 0): both fit, the lowest
free 2.86 / 4.18 GiB. `ds41_generate.cpp` now rounds a reduced cap down to a multiple of the sub-batch.

Through the server, `--prompt-batch` 8192 against 16384 (capped to 13,312 at 18K and 12,288 at 64K), one server start
each, alternated, two rounds, fresh prompts (a random first line, nothing reused):

| prompt | 8192: tok/s | file reads | 16384: tok/s | file reads |
| --- | ---: | ---: | ---: | ---: |
| 18,451 tokens | 456.8 / 439.3 | 9,292 / 9,327 | 486.6 / 488.1 | 6,337 / 6,296 |
| 63,594 tokens | 522.7 / 520.1 | 19,392 / 19,380 | 519.0 / 500.1 | 16,309 / 16,381 |

+8.8% at 18K (two batches instead of three); at 64K nothing (the dense half is 64-67 of 122-127 s there, and 6 batches
against 8 only cut the file reads 16%). Reading each layer's experts once per prompt (all batches of a layer before
the next layer) would cut the copies and file reads to one pass at any length; not built.
The two-card configurations took `--prompt-batch 16384` on 2026-12-11 and went back to 8192 the same day: after 4 of
13 prompts read with a 12,288-13,312 batch through the server the expert cache came back with 10.7-12.8 GiB free
(1,267-1,536 experts in VRAM, decode after it 14-16 tok/s) instead of 17.0-17.2 (~2,060); with 8192 every prompt of
the day came back to 17.0. Not found why.

## The indexer on the matrix cores over FP4 keys (2026-12-11, in the two-card configurations)

With `--kv-fp4` the indexer queries (FP4_POW2_32) and keys (MXFP4) are small integers times a power of two per
32-block, so each block's dot product is exact on RDNA3's integer WMMA; `GGML_HIP_INDEXER_IU8=1` runs it there
(`tools/v41/ggml/indexer-iu8.patch`, ported from Maya's `index_score_tc_kernel`, MIT) instead of the fp32 vec kernel.
`test_ds41_indexer_iu8`: worst error / sum|terms| 2.2e-7 against a double reference, the vec kernel 3.1e-7. Quality of
`--kv-fp4` itself: the Lucebox table above (ppl 10.336 against 10.364, KL 0.0127 within the run-to-run 0.0142).

One-shot engine, 63,580-token prompt, `--prompt-batch 8192`, two runs each (prompt tok/s, dense part):

| | prompt | dense |
| --- | ---: | ---: |
| `--kv-q8` | 510.1 / 527.3 | 66.0 / 65.4 s |
| `--kv-fp4`, vec kernel | 529.9 / 519.6 | 63.9 / 67.1 s |
| `--kv-fp4` + IU8 | 560.4 / 579.8 | 58.1 / 55.2 s |

Through the server on `local/ds41-local.json`, 63,602-token prompt then 200 tokens at temperature 0, one server start
each, every run with the expert cache full (2,061 experts with q8, 2,086 with fp4):

| | prefill tok/s | decode tok/s |
| --- | ---: | ---: |
| `--kv-q8` | 511.1, 540.0, 533.9, 547.1 | 18.1, 20.9, 20.7, 21.1 |
| `--kv-fp4`, vec kernel | 505.5, 538.9 | 19.8, 19.1 |
| `--kv-fp4` + IU8 | 553.0, 589.2, 587.1 (443.9) | 19.8, 18.2, 19.8, 20.7 |

The 443.9 was the first run after a reboot (expert seed 24.7 s against 10-12.7, the files cold on the SSD). Prefill at
64K +7-10%; at 18K no change (dense 20.3-22.0 s either way); decode within the 1-3 tok/s spread run to run. The stall
of 2026-12-07 did not come back in 10 fp4 decodes at 64K. Both two-card configurations take `--kv-fp4` and
`GGML_HIP_INDEXER_IU8=1`; the one-card ones keep `--kv-q8`.

## The prompt's K / mask assembly as one kernel (2026-12-11, in the two-card configurations)

A 63,613-token prompt traced with rocprofv3 (the configuration's flags, `--kv-fp4` + IU8 indexer, one-shot): of the
dense part's ~52 s, the per-token K / mask assembly of the attention - `pad_f32` 5.2 s, `concat_cont` 3.9 s, the F32 ->
F16 casts 3.4 s, the NVFP4 `get_rows` 2.9 s - took ~15 s, the work `ALMOND_KV_GATHER` already does in one kernel for a
decode token. (The `__amd_rocclr_fillBufferUnAligned` 9 s of the earlier 64K trace, with `--kv-q8`, is gone with
`--kv-fp4` + IU8; the indexer itself 0.9 s against 11.5.) `ALMOND_KV_GATHER_PF=1` (with `ALMOND_KV_GATHER=1`) runs
that kernel for a prompt pass's n tokens, and it now reads NVFP4 compressed rows, so with `--kv-fp4` the decode takes
it again too (`tools/v41/ggml/kv-gather-pf.patch`). `test_ds41_kvgather --cuda`: 40 / 40 cases bit-exact. Lucebox
(one card, `--kv-q8`, `ALMOND_KV_GATHER=1`): ppl 10.3637 both, KL 0.0 and top-1 agreement 1.0 against the run
without it - the same logits.

One-shot, two cards, the configuration's flags, two runs each:

| | 17K prompt | dense | 64K prompt | dense |
| --- | ---: | ---: | ---: | ---: |
| without | 496.9 / 483.2 tok/s | 16.3 / 17.0 s | 574.8 / 578.5 tok/s | 55.3 / 55.4 s |
| `ALMOND_KV_GATHER_PF=1` | 512.9 / 561.8 tok/s | 11.8 / 11.8 s | 664.4 / 665.8 tok/s | 40.8 / 40.3 s |

Through the server on `local/ds41-local.json`, alternated without / with, one server start each, a 18,459-token then
a 63,602-token prompt, 200 tokens at temperature 0, every run with 2,085 experts in VRAM:

| | prefill 18K | decode 18K | prefill 64K | decode 64K |
| --- | ---: | ---: | ---: | ---: |
| without | 470.2 / 467.1 | 21.0 / 20.2 | 589.8 / 594.4 | 20.4 / 19.4 |
| `ALMOND_KV_GATHER_PF=1` | 537.7 / 539.8 | 21.4 / 20.8 | 675.9 / 675.3 | 20.2 / 19.9 |

Prefill +15% at both lengths, decode the same. Both two-card configurations take it; the one-card ones are not measured and keep the composite.

## The prompt attention on ggml's WMMA flash-attention kernel (2026-12-11, measured, slower, not kept)

After the K / mask gather the prompt's attention (`flash_attn_tile<512, 512, 1, 8>`) is the largest dense kernel left
(~11 s at 64K). ggml-cuda sends head size 512 to the tile kernel on RDNA3: its MMA kernel compiles to `NO_DEVICE_CODE`
for `DKQ > 256` on AMD WMMA (a call traps with an HSA hardware exception). With that guard lifted for 512 and the
kernel selected for it, one-shot, the configuration's flags: dense 15.0 s at 17K (12.0 with the tile kernel) and 55.0
s at 64K (38.7), prefill 477.1 against 510.5 and 571.8 against 668.6 tok/s. Each query here has its own ~768 keys
(K [DH, M, 1, n]), so the MMA kernel's 16-column tiles hold one query's 8 heads and half of each tile is idle; not
kept. A kernel shaped for this attention (one token's 64 heads against its own keys) is not built.

## Wide prompt batches (`ALMOND_WIDE_PROMPT`, 2026-12-14, opt-in, off: no gain here)

Ported from Xolotl's `STRATA_WIDE_PROMPT` (rb9, the engine this one comes from): the FFN's hc state (`hap`) lives in
the `x_state` columns it replaces, the MoE input stays on the card (`Ds41MoeTier::run_chunk_xdev` reads the dense
half's `o_fn`; no host copy, no `c_x` / `c_out` / landing pad, the MMVQ buffers only for a call with an MMVQ launch),
every batch is one tier call per layer, and a batch that is not the last ends on a sub-batch boundary and before the
enc-skip replay window. Unlike Xolotl, `ALMOND_DENSE_ALIAS` / `ALMOND_FINISH_ALIAS` compute hc_post in place, and with
`hap` = `x_state` an in-place hc_post would read HC rows it already wrote: in this mode the attention's h and the
finish go through a copy. On Xolotl's PC (RTX 5090, the prompt bound by the drive's sweeps) a 60K prompt went 48.3 ->
32.1 s. Here this pack's IQ1_M classes stay on MMVQ, whose scratch (~0.18 MiB a column) stays: a column is ~0.83 MiB
instead of ~0.95 (an estimate; the serve's width line uses it in this mode).

Quality, Lucebox (one card, 1024-token batches): two runs without it KL 0.00174 from each other (the eval no longer
repeats bit for bit, as it did on 2026-12-11), with it 0.00157 from the first (ppl 10.336 / 10.346 / 10.336): within
the spread.

Speed, one-shot, the configuration's flags, the 63,613-token prompt, tok/s (experts s, file reads):

| | round 1 | round 2 |
| --- | --- | --- |
| off, `--prompt-batch 8192` | 736.3 (51.3 s, 11,004) | 713.7 (54.2 s, 11,011) |
| on, 8192 | 743.7 (50.6 s, 11,222) | 751.4 (51.0 s, 11,190) |
| on, 12288 | 724.4 (52.6 s, 9,005) | 719.7 (53.9 s, 8,962) |
| on, 16384 | 709.3 (55.0 s, 7,024) | |

Wider batches cut the file reads (11,000 -> 7,000, the wait 10.7 -> 6.7 s) but not the time: the prompt here is bound
by the expert kernels on card 0 (`native_gu_multi` + `native_down_multi`, ~51 s of the 86 at 64K), with the reads
already overlapped. At 8192 the mode is +1-4% (no fn round trip through the host), at the edge of the spread. Off; the
lever for long prompts is those kernels.

## The prompt's experts on MMQ with IQ1_M (`ALMOND_MMQ_IQ1M`, 2026-12-14, in the two-card configurations)

Every expert class of the GSQ-RCO pack has an IQ1_M matrix (gate/up/down types 16/16/29, 17/17/29, 29/29/16,
29/29/29), and ggml's MMQ had no IQ1_M, so `mmq_plan` left every class on the MMVQ expert kernels: at 64K
`native_gu_multi` + `native_down_multi` were ~51 s of the 86 (rocprofv3), MMQ 0.56 s. `tools/v41/ggml/mmq-iq1m.patch`
adds IQ1_M to MMQ in Q6_K's tile layout (the values exactly, times 8, with d/8; no requantization) and
`src/prefill/moe_mmq.cu` takes it under `ALMOND_MMQ_IQ1M=1`: every class then runs gate, up and down on MMQ.

Correctness: `test_ds41_mmq_iq1m` (random IQ1_M blocks, 384 x 2304 x 600) error / sum|terms| worst 9.0e-4 against
the stock path's 2.0e-3. In the engine, `ALMOND_CHUNK_CHECK=<layer>` (diagnostic) compares the first 16 tokens' expert
outputs (before the weighted sum) with a double-precision host reference (the pack's bytes dequantized by ggml's
to_float, the activations not quantized, the SwiGLU clamped), 17K prompt, cards at factory settings:

| relative L2 error, 96 expert rows | mean | max |
| --- | ---: | ---: |
| layer 3, MMVQ (before) | 1.0177e-2 | 1.1746e-2 |
| layer 3, MMQ | 1.0137e-2 | 1.1282e-2 |
| layer 30, MMVQ | 1.0971e-2 | 1.2312e-2 |
| layer 30, MMQ | 1.1065e-2 | 1.2161e-2 |

Both paths are ~1% from the exact arithmetic (the 8-bit activations both use), within 1% of each other. They round
differently, so the results differ: Lucebox (one card, factory settings, where two runs without it are bit-identical,
KL 0.0): ppl 10.3394 -> 10.3593 (+0.19%), KL 0.0168, same top-1 95.0%. Kept on the evidence of the table above.

Speed, one-shot, the configuration's flags, cards at factory voltage and clocks, 2 runs each (tok/s, experts s):

| | 17K prompt | 64K prompt |
| --- | ---: | ---: |
| MMVQ | 525.3 / 510.5 (20.8 / 19.1 s) | 640.7 / 637.0 (59.7 / 59.8 s) |
| `ALMOND_MMQ_IQ1M=1` | 547.0 / 544.2 (19.1 / 19.1 s) | 758.9 / 710.7 (44.3 / 48.8 s) |

+5% at 17K, +11-19% at 64K. (First measured with the cards overclocked, see the note below: 64K 730 -> 840, 17K
588 -> 643.) `ALMOND_WIDE_PROMPT` on top of it, 64K, factory clocks, 2 rounds: batch 8192 without it 785.5 / 781.4,
with it at 8192 782.0 / 795.1, 12288 783.5 / 791.9, 16384 746.0 / 796.8 tok/s - the file reads 11,000 -> 7,000, the
time the same: still off. Both two-card configurations take `ALMOND_MMQ_IQ1M`.

Note (2026-12-14): until this morning the cards ran with a -150 mV undervolt, a 3000 MHz clock limit and memory at
1300 MHz; Lucebox then differed run to run (KL 0.0004-0.0017). At factory voltage and clocks it repeats bit for bit
again. The `ALMOND_WIDE_PROMPT` section's measurements and the IQ1_M Lucebox run with KL 0.0168 were taken before
the reset; the IQ1_M Lucebox result was repeated at factory settings (the numbers above).

## DeepSeek-V4.1-Flash-1214 (2026-12-15, `local/ds41-1214-local.json`)

DeepSeek's update of 2026-12-14: the same `config.json` (same hash) and tokenizer, new weights and a chat template whose
tool results may carry image blocks. No ISTA-DASLab pack yet; AtomicChat's GSQ-RCO IQ2_XXS
(`AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`, 249 GB with the IQ4_NL Engram table in shard 3,
`models/rco-1214-iq2xxs`) uses the October RCO layouts with a 1214 importance matrix: the same tensor types as the 1017
pack, layer by layer (`test_ds41_geometry`'s tier map identical). It is in llama.cpp's upstream layout, which the engine
now reads (ported from Xolotl 51a4b712e): `tools/v41/ds41_pack_meta.py` takes the Engram arrays from the `ple.*`
metadata (`local/rco-1214-meta/meta.gguf`, identical to the 1017 overlay but for its name), `engram_gate` stands for
q_norm * k_norm, and `Ds41Engram` reads the stacked `per_layer_token_embd` table (`--engram` = shard 3).

Quality, Lucebox (one card), against Lucebox's 1214 teacher on the same tokens (`TEACHER=local/eval-lucebox/
teacher_8x1024-1214.npz`, the teacher's ppl 8.73): ppl 10.612, KL top-256 0.289, top-1 agreement 77.1%. The 1017 pack
against its own teacher: 10.34-10.37 against 8.56, the same loss.

Speed through the server, the 1017 configuration's flags, cards at factory settings, 300 tokens at temperature 0, two
rounds alternated (tok/s):

| | short, decode | 18K prefill / decode | 64K prefill / decode |
| --- | ---: | ---: | ---: |
| 1017 pack | 21.3 / 21.0 | 543.9 / 571.3, 19.5 / 19.8 | 748.7 / 745.7, 20.8 / 19.6 |
| 1214 pack, the 1017 rank | 20.5 / 20.0 | 600.6 / 610.1, 20.3 / 20.9 | 774.8 / 794.3, 20.5 / 21.4 |
| 1214 pack, the 1017 rank (again) | 17.1 / 19.3 | 603.2 / 599.8, 21.1 / 21.0 | 788.3 / 780.7, 19.8 / 21.3 |
| 1214 pack, `local/rank-1214.bin` | 20.1 / 18.7 | 663.2 / 633.9, 20.2 / 21.2 | 755.5 / 809.2, 20.9 / 21.1 |

`local/rank-1214.bin`: the calibration corpus run through the 1214 pack (`local/calib/stats-merged-1214`) plus the
12.5 M selections the server routed in these runs (`local/routes-1214`), ranked per byte with the 1017 pack's format
map. 18K prefill +7%, 64K the same, decode the same: the 1214 configuration takes it. (The short answers' decode
spread follows their length: 104-148 tokens.)

## The 1214 packs compared; Unsloth's UD-IQ2_XXS the default (2026-12-17/18)

Four 1214 packs on Lucebox (one card, `local/eval-lucebox/run-eval.sh`, against the 1214 teacher, its ppl 8.73) and,
for three of them, through the server (`local/ds41-local.json`'s flags, two cards, two rounds alternated with the
AtomicChat IQ2_XXS pack, 300 tokens at temperature 0, `local/bench-v41/serve-ab.py`). "Weights" is the experts and
the dense half, without the Engram table (on the SSD, read a row at a time: it does not weigh on the decode).

| pack | weights | ppl | KL top-256 | same top-1 | decode | prefill 18K | prefill 64K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AtomicChat GSQ-RCO IQ2_XXS (default until now) | 138.4 GB | 10.61 | 0.289 | 77.1% | 19.6-21.6 | 544-649 | 765-867 |
| Unsloth UD-IQ1_M | 139.8 GB | 10.01 | 0.220 | 80.2% | 20.0-21.0 | 553-610 | 784-804 |
| **Unsloth UD-IQ2_XXS** (the default now) | 165.3 GB | **9.54** | **0.158** | **83.0%** | 14.8-17.5 | 516-616 | 813 |
| AtomicChat GSQ-RCO IQ2_XS, `ALMOND_MMQ_Q3K=1` | 181.6 GB | 9.51 | 0.156 | 83.5% | 15.3-16.7 | 483-524 | 696-717 |

Every pack is better than the IQ2_XXS one on all 8 sequences. Their tensors (read from the files):

| | RCO IQ2_XXS | RCO IQ2_XS | UD-IQ1_M | UD-IQ2_XXS |
| --- | --- | --- | --- | --- |
| experts gate / up | IQ2_XXS, IQ1_M, IQ2_XS | IQ2_XXS, IQ2_XS, IQ2_S | IQ1_S x20 layers, IQ2_XXS, IQ2_XS | IQ2_XXS, IQ2_S, IQ1_S x10 |
| experts down | IQ1_M x28, IQ2_XXS, IQ2_XS | Q3_K | IQ2_XXS, IQ2_S, IQ2_XS, IQ1_S x5 | IQ3_XXS x15, IQ2_S x15, IQ2_XS, IQ2_XXS, Q2_K |
| attention q_b / output_a / output_b | Q5_K | Q5_K | Q6_K | Q8_0 x27 layers, Q6_K x13 |
| attention q_a / kv | Q8_0 | Q8_0 | Q6_K | Q8_0 x27 layers, Q6_K x13 |
| shared expert, embeddings | Q5_K | Q5_K | Q8_0 x27 / Q5_K x13, Q8_0 | Q8_0 x27 / Q5_K x13, Q8_0 |
| Engram table | IQ4_NL 110.6 GB | the same bytes | the same bytes | Q5_K 135.2 GB |

The UD-IQ2_XXS has the RCO IQ2_XS's quality with 16 GB less weight and decodes like it, ~20% below the IQ2_XXS pack
(2026-12-18, `local/ds41-local.json`, one pack at a time: short 17.2 / 17.5, 18K 16.5 and 14.8-16.9, 64K 15.8 tok/s);
its prefill stays in the IQ2_XXS pack's range. A rank built with its own layer sizes (`local/rebuild-rank.sh` with
`local/unsloth-1214-ud-iq2xxs-map.json`; 75% of the first 1,600 experts the same as `local/rank-1214.bin`) measured
the same at 18K, two rounds alternated: prefill 616.0 / 516.5 against 590.8 / 556.3, decode 16.0 / 16.9 against
16.9 / 14.8; the configurations keep `local/rank-1214.bin`. antirez's 1214 Q2
(162.3 GB of weights, the checkpoint's FP8 Engram table) was not run: on the 1017 checkpoint it lost 30% less than
the RCO pack and decoded 17% slower (above).

What the engine needed for them (all opt-in except the reader fixes, which change nothing for the other packs):

- `include/almond/artifact/gguf_reader.hpp`: the IQ1_S block size (256 values in 50 bytes), and a split's first shard
  with metadata only may end before its aligned data start (as `src/qwen`'s reader already allowed).
- `src/kernels/cuda/iq_kernels.cu`, `fork/fork_fmt.cuh`: IQ1_S in the decode's grouped expert kernels (`Fmt<19>`, ggml's
  `vec_dot_iq1_s_q8_1` and its dequantization). Checked: on 256 tokens the token-by-token path and the batched one
  differ by 1.2% in ppl on the UD-IQ1_M pack, against 3.0% on the RCO pack's already-checked kernels.
- `src/prefill/moe_mmq.cu`, `CMakeLists.txt`: the prompt's experts on ggml's MMQ for Q2_K / Q3_K (`ALMOND_MMQ_Q3K=1`)
  and IQ1_S (`ALMOND_MMQ_IQ1S=1`). An expert runs on MMQ only when all three of its matrices do: without Q3_K, every
  expert of the IQ2_XS pack ran on MMVQ and its prompt's expert time tripled (64K: 31-33 -> 97-98 s; prefill 465 ->
  717 tok/s with it). Lucebox on that pack: ppl 9.495 -> 9.514, KL 0.1556 -> 0.1560 (the sums' order).
- `src/ds41/ds41_engram.cpp`: a Q5_K Engram table (`ds41_dequant_q5_k_row`, ggml's `dequantize_row_q5_K`;
  `test_ds41_engram`: 1,024,000 of 1,024,000 values bit-identical to ggml's `to_float`).
- `tools/v41/gguf_tokenizer.py`: the server's tokenizer from a GGUF's metadata and the checkpoint's `tokenizer.json`
  (identical files to the ones in use); `local/fetch-unsloth-1214.sh` downloads the pack, checks every shard against
  the Hub's SHA256 and writes the tokenizer and the overlay (`local/unsloth-1214-ud-iq2xxs-meta/meta.gguf`).
- `tools/v41/v41_rank.py`: IQ1_S's size, and IQ2_S / IQ3_XXS / IQ3_S had each other's block sizes (82 / 98 / 110
  bytes); no pack ranked so far had them. `local/unsloth-1214-ud-iq2xxs-map.json` is the new pack's format map
  (`local/rebuild-rank.sh`'s default); the configurations keep `local/rank-1214.bin` (a rank built for the IQ2_XS
  pack's sizes measured the same as or slower than the old one).

**IQ1_S in the decode-once kernels** (2026-12-18, `Split<19>` in `src/kernels/cuda/iq_kernels.cu`, the grid table
staged in LDS as IQ1_M's): ggml's IQ1_S dot split into the block's decode, once a row, and its dot with each column,
the same operations in the same order. Logits of 255 tokens fed one at a time (the decode path) on the UD-IQ2_XXS
pack, against `ALMOND_OLD_IQ_MMVQ=1` (the per-column dot): identical byte for byte, ppl 11.4680 both.
`local/bench-v41/bench-expert-hotcold.sh` (6 experts, one token, card 0; the second of two rounds, the first paid the
clock ramp): IQ1_S gate/up 59.9-60.0 -> 50.6-50.9 us cold (-15%), 55.3-55.6 -> 42.8-43.2 us hot (-22%); the other
classes the same. IQ1_S gate/up is in 10 of the 40 layers: about 0.1 ms a token, under what a decode run can show.
It is the path every build takes (the same bits).

The configurations (`local/ds41-local*.json`) run the UD-IQ2_XXS with `ALMOND_MMQ_IQ1S=1 ALMOND_MMQ_Q3K=1`; checked
through the server with text and an image (the pack carries `exp_probs_b_vl`). The other packs were deleted; their
Lucebox runs stay in `local/eval-lucebox/`.

### Official ISTA-DASLab 1214 GSQ-RCO packs (2026-12-23)

Two builds from `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (shards 1-5 only, reusing Unsloth's `Q5_K` Engram
table in shard 6; all 51 `deepseek41.*` metadata keys matched Unsloth's overlay; `IQ1_S` uses 52 `Q1_0` tensors, which
the engine does not implement) measured on Lucebox (one card, teacher 1214 ppl 8.73, 8,184 tokens) and through the
server (`local/ds41-local.json`'s flags, current engine build, two cards at `-200 mV` / `2500 MHz` SCLK / `1300 MHz`
MCLK, `local/bench-v41/serve-ab.py`, 300 tokens at temperature 0, thinking off):

| pack | weights | RAM / file tier | load | ppl | KL top-256 | same top-1 | short dec | 18K pp / dec | 64K pp / dec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unsloth `UD-IQ2_XXS` (default) | 165.3 GB | 8,552 / 4,935 | 23.0 s | **9.5353** | **0.1578** | **83.00%** | 22.3 | 576.0 / 20.4 | 865.7 / 21.7 |
| ISTA-DASLab `GSQ-RCO IQ2_XXS` | 138.8 GB | 9,969 / 3,176 | 17.3 s | 9.9302 | 0.2199 | 80.38% | 23.5-25.2 | 565.6-570.1 / **25.1-25.7** | 731.9-742.2 / **23.7-25.0** |
| ISTA-DASLab `GSQ-RCO IQ1_M` | 121.0 GB | 11,465 / 1,325 | 18.5 s | 10.6507 | 0.3036 | 76.55% | 23.3-24.0 | **644.0-702.1** / 24.7-25.3 | **912.3-926.8** / 23.3-24.7 |

The official ISTA-DASLab search beats AtomicChat's October-layout pack per byte (`IQ1_M` at 121.0 GB matches AtomicChat
`IQ2_XXS` at 138.4 GB: KL 0.3036 vs 0.2889; ISTA-DASLab `IQ2_XXS` at 138.8 GB cuts KL from 0.2889 to 0.2199, tying
Unsloth `UD-IQ1_M`'s 0.2197 at 139.8 GB). Against Unsloth `UD-IQ2_XXS` (165.3 GB), both remain behind on quality
(`+0.39` / `+1.12` ppl, `+39%` / `+92%` KL). ISTA-DASLab `IQ2_XXS`'s 64K prefill drops to 732-742 tok/s because 4
`IQ1_M` layers (0, 6, 16, 32) stay on MMVQ; decode rises to 23.5-25.7 tok/s (+9-26% over Unsloth's 20.4-22.3).
Unsloth `UD-IQ2_XXS` stays the default (`local/fetch-ista-1214.sh` fetches either variant); `IQ1_M` was removed after
its runs.

### Decode sync, VRAM pool flush and zero-loss stack (2026-12-18)

All changes below are opt-in in the engine (except the RDNA3 DPP warp butterfly, which runs the same reduction order
with `!GGML_HIP_NO_DPP`), keeping the default path unchanged when unset and zero quality loss:

- `ALMOND_CLEAR_POOL=1` (`tools/v41/ggml/cuda-pool-stream.patch`, `include/almond/prefill/moe_mmq.hpp`,
  `src/prefill/moe_mmq.cu`, `src/ds41/ds41_dense.cpp`, `src/ds41/ds41_moe.cpp`): flushes ggml-cuda's legacy device
  scratch pool (`VMM: no` on ROCm) and `moe_mmq`'s pool on `release_pass()` / `free_mmq()`. Previously 1.35 GiB after
  18K and up to 4.74 GiB after 64K stayed trapped in the scratch pool, shrinking card 0's expert cache from 1,843 down
  to 1,714 (18K) and 1,310 (64K); with `ALMOND_CLEAR_POOL=1` card 0 stays at 15.97-15.98 GiB free (1,843-1,844 experts)
  after both 18K and 64K prompts.
- `ALMOND_ASYNC_GRAPH=1`, `ALMOND_ASYNC_SUM=1`, `ALMOND_DEC_XDEV=1`, `ALMOND_PIN_HOST_IO=1` (`src/ds41/ds41_dense.cpp`,
  `src/ds41/ds41_moe.cpp`, `src/ds41/ds41_generate.cpp`): runs decode `begin` / `attn_router` / `finish` with
  `ggml_backend_graph_compute_async`, hands the expert sum to the dense stream via `cudaEventRecord` +
  `cudaStreamWaitEvent` instead of a host sync (cutting 160 host-GPU syncs/token to 40), quantizes card 0's activation
  directly from `o_fn` in VRAM without a host round-trip, and pins `host_fn` / `host_ids` / `host_wts` with cacheable
  `cudaHostRegisterPortable` (upstream `ggml_backend_cuda_register_host_buffer` silently returned false without
  `GGML_CUDA_REGISTER_HOST`).
- `ALMOND_FILE_OVERLAP=1` (`src/ds41/ds41_moe.cpp`): uses persistent `ReadPool` threads, tracks `arena_gpu_dirty` +
  `ev_bg` so `arena-adapt` does not sync card 0's hit kernels before issuing NVMe reads when no GPU DMA touched the
  arena, and overlaps arena-resident CPU experts with in-flight NVMe reads when a layer has both.
- `ALMOND_PEER_FAST=1`, `ALMOND_PEER_GIB=23.4`, `ALMOND_PEER_MARGIN_GIB=0.4` (`src/ds41/ds41_moe.cpp`): packs card 1's
  activation and grouped metadata into a single H2D copy over the PCIe 4.0 x2 link and uses 23.40 GiB of card 1's
  23.95 GiB free VRAM (2,332 experts vs 2,196).
- RDNA3 DPP warp reductions (`tools/v41/ggml/hip-dpp-reduce.patch`, `src/kernels/cuda/iq_kernels.cu`,
  `src/kernels/cuda/native_mmvq.cu`): replaces `__shfl_xor_sync` (`ds_bpermute_b32`) with `v_permlanex16` +
  `v_mov_b32_dpp` `row_xmask` on `gfx1100`.

Parity checks on `UD-IQ2_XXS`:
- 1-shot `huge17k.i32` (64 greedy tokens, `--temp 0`, `--ctx 24576`, `ALMOND_ELASTIC_COLS=1`, no power-tune): 64/64
  tokens identical; decode `11.03 -> 12.49 tok/s` (+13.2%), tier `1.328 -> 1.060 ms/call` (-20.2%).
- Unit tests: `test_ds41_kvgather --cuda` (40/40 bit-exact), `test_ds41_indexer_iu8` (worst error 3.10e-7),
  `test_ds41_mmq_iq1m` (0 non-finite), `test_ds41_engram`, `test_ds41_geometry`, and all 39 `serve/test_*.py` suites
  pass.

Server A/B (`local/bench-v41/serve-ab.py`, power-tune on, `UD-IQ2_XXS`, 300 tokens out, `temperature 0`, thinking off,
same `--arena-gib 80 --conversation-cache-mib 4096 --threads 12` unless noted):

| configuration | short decode | 18K prefill | 18K decode | 64K prefill | 64K decode | VRAM free after 64K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (`local/ds41-local.json` before) r1 / r2 | 14.7 / 15.7 | 531.5 / 642.5 | 15.7 / 16.2 | 891.2 / 955.1 | 15.3 / 16.4 | 11.49 / 14.88 GiB (1,310 / 1,714) |
| **stack (`opt80`, now default)** r1 / r2 / r3 (18K,64K) | **20.8 / 18.1** | 586.6 / 628.6 / 572.1 | **21.1 / 20.7** / 18.0* | **963.8 / 909.8 / 891.0** | (15.8†) / **19.4 / 20.5** | **15.97-15.98 GiB (1,843-1,844)** |
| stack + `--arena-gib 88 --conversation-cache-mib 1024` r1 / r2 | 21.1 / 15.5‡ | 628.9 / 654.3 | 21.9 / 20.8 | 880.3 / 851.3 | 21.1 / 20.7 | 15.97 GiB (1,843) |
| stack + `ALMOND_PEER_TIER2=1` (`arena 88`) r1 | 17.7 | 534.6 | 17.3 | 770.8 | 18.0 | 15.97 GiB (1,843) |
| stack + `--arena-gib 83 --conversation-cache-mib 1024 --threads 20` r1 | 16.2 | 660.4 | 20.4 | 953.4 | 20.0 | 15.97 GiB (1,843) |

*`opt80` r3 ran `18k,64k` only, so 18K was the first request with a cold peer cache.
†`opt80` r1 64K ran at 20.2 tok/s through token 202 before a 4 s external desktop GPU context reset (`rustdesk` on
`0000:03:00.0`).
‡`arena 88` locked 89 GiB of 122 GiB RAM, leaving too little page cache during 64K and triggering Linux memory reclaim
stalls (4 s on short r2, 33.6 s VRAM seed after 64K r2 vs 1.5-2.3 s at `arena 80`).

What stays off in `local/ds41-local*.json`:
- `ALMOND_PEER_TIER2=1` (opt-in, kept in code): slower than keeping hot non-VRAM experts in the RAM arena (`17.3-18.0`
  vs `20.7-21.9 tok/s` decode, `770.8` vs `851-964 tok/s` 64K prefill), because `ALMOND_PEER_ADAPT=1` evicts hot Tier-2
  experts from card 1 straight to NVMe and prefill loses those hot experts from RAM.
- `--arena-gib 88` and `--threads 20`: `arena 80` keeps full 4 GiB conversation RAM caching and avoids kernel reclaim
  stalls; `--threads 20` improved isolated CPU expert benchmarks (`207.9 -> 184.3 us` on `IQ2_XXS/IQ3_XXS`) but did not
  beat `--threads 12` end-to-end (`20.4` vs `20.7-21.1 tok/s` at 18K).

`local/ds41-local.json` and `local/ds41-local-vision.json` enable the full `opt80` stack; `local/ds41-local-1gpu.json`
and `local/ds41-local-1gpu-vision.json` enable the single-GPU subset (`ALMOND_CLEAR_POOL`, `ALMOND_PIN_HOST_IO`,
`ALMOND_ASYNC_GRAPH`, `ALMOND_ASYNC_SUM`, `ALMOND_DEC_XDEV`, `ALMOND_FILE_OVERLAP`).

## Second zero-loss pass: shared-expert overlap and Q8_0 row MMVQ (+9-14% more decode, 2026-12-18)

Profiling `opt80` on `UD-IQ2_XXS` (`ALMOND_ATTN_PROF=1`) showed `attn_router` taking `29.16 ms/token` on card 0 while
card 0 sat idle during most of the CPU / peer / NVMe MoE tier. Unsloth's `UD-IQ2_XXS` also uses `Q8_0` for 27 of its 40
dense layers (attention + shared experts) and `output.weight`, where stock `mul_mat_vec_q` runs 8 waves/row with a
shared-memory reduction.

Three zero-loss levers (all opt-in, enabled in `local/ds41-local*.json`):

- `ALMOND_SHEXP_OVERLAP=1` (`src/ds41/ds41_dense.cpp`, `src/ds41/ds41_dense.hpp`, `src/ds41/moe_trunk.hpp`,
  `src/ds41/ds41_generate.cpp`): splits the FFN `hc_mixes` and `shared expert` (`~1.33 GB`/token of `Q8_0`/`Q5_K`
  weights) out of `build_attn` into a cached decode graph (`build_shexp`, `shexp_async(l)`), launched asynchronously on
  the non-blocking dense stream right after `attn_router` reads back `o_fn`/`o_ids`/`o_wts`. CPU / card 1 / NVMe start
  `4.90 ms/token` sooner while `shexp` + `hc_mixes` run completely hidden behind the tier window before `finish`.
- `ALMOND_MMVQ_ROWS=1` (`third_party/llama.cpp/ggml/src/ggml-cuda/mmvq.cu`, upgraded with `warp_reduce_sum<32>` RDNA3
  DPP, as well as `mul_mat_vec_bf16_rows` in `mmvf.cu`): 1 wave/row on `Q8_0` decode mat-vecs (`-2.00 ms/token` on top
  of `ALMOND_SHEXP_OVERLAP=1`).
- `ALMOND_NORM_ROPE=1` + `GGML_CUDA_ROPE_OFFS_FUSE=1` (`src/ds41/ds41_dense.cpp`): fuses `rms_norm -> mul -> rope` on
  `kv` and `ik` (`-0.09 ms/token`).

Isolated `attn_router` GPU time and greedy parity (`sposi.i32`, 65 tokens, `--temp 0`, `--ctx 4096`):
- `opt80` base: `29.16 ms/token`
- `+ ALMOND_SHEXP_OVERLAP=1`: **`24.26 ms/token`** (`-4.90 ms`, `0` token diffs)
- `+ ALMOND_MMVQ_ROWS=1`: **`22.26 ms/token`** (`-6.90 ms`, `0` token diffs)
- `+ ALMOND_NORM_ROPE=1 GGML_CUDA_ROPE_OFFS_FUSE=1`: **`22.17 ms/token`** (`-6.99 ms`, `-24.0%`, `0` token diffs)

Server A/B (`local/bench-v41/serve-ab.py`, power-tune on, `UD-IQ2_XXS`, 2 rounds alternated, 300 tokens out, `temp=0`,
thinking off, factory clocks and voltage):

| configuration | short decode | 18K prefill | 18K decode | 64K prefill | 64K decode | VRAM free after 64K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `opt80` r1 / r2 (mean) | 19.1 / 20.6 (19.85) | 586.0 / 576.5 | 20.5 / 18.4 (19.45) | 854.4 / 836.3 | 20.2 / 19.5 (19.85) | 15.97-15.98 GiB (1,843-1,844) |
| **`opt2` (now default)** r1 / r2 (mean) | **21.7 / 22.3 (22.00)** | 581.2 / 588.2 | **22.0 / 22.5 (22.25)** | 857.3 / 822.4 | **21.5 / 21.8 (21.65)** | **15.97-15.98 GiB (1,843-1,844)** |

Gain over `opt80`: **+10.8% short**, **+14.4% 18K**, **+9.1% 64K** (cumulative vs original pre-session baseline
`14.7-16.4 tok/s`: **+37-45%**, taking `UD-IQ2_XXS` to **`21.5-22.5 tok/s`** at zero quality loss).
